"""Background repairs and replayable, independent event subscriptions."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field

from fastapi import HTTPException
from openai import AsyncOpenAI
from sse_starlette import ServerSentEvent
from sse_starlette.event import JSONServerSentEvent

from repo_healer.config import Settings
from repo_healer.graph import AgentState, RepairEngine
from repo_healer.graph.runtime import Event
from repo_healer.observability import TraceStore
from repo_healer.retrieval import EmbedderProtocol

type Operation = Callable[[RepairEngine], Awaitable[AgentState]]


@dataclass
class Job:
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] = field(init=False)
    rejected: HTTPException | None = None

    def notify(self, event: Event) -> None:
        if event["type"] in {"started", "resumed"}:
            self.ready.set()
        self.wake()

    def wake(self) -> None:
        self.changed.set()
        self.changed = asyncio.Event()


class RunManager:
    def __init__(
        self, settings: Settings, client: AsyncOpenAI | None, embedder: EmbedderProtocol | None
    ):
        self.settings = settings
        self.client = client
        self.embedder = embedder
        self.jobs: dict[str, Job] = {}

    async def start(self, uid: str, operation: Operation) -> None:
        if uid in self.jobs:
            raise HTTPException(409, "Task is already running")
        job = self.jobs[uid] = Job()
        job.task = asyncio.create_task(self._work(uid, job, operation), name=f"repair-{uid}")
        # Respond after run registration or the atomic resume claim. Indexing and model
        # requests proceed independently of this request and all SSE connections.
        await job.ready.wait()
        if job.rejected:
            raise job.rejected

    async def _work(self, uid: str, job: Job, operation: Operation) -> None:
        try:
            engine = RepairEngine(
                self.settings, client=self.client, embedder=self.embedder, on_event=job.notify
            )
            await operation(engine)
        except (Exception, asyncio.CancelledError) as exc:
            if not job.ready.is_set():
                if isinstance(exc, ValueError):
                    job.rejected = HTTPException(409, str(exc))
                else:
                    job.rejected = HTTPException(500, "Failed to start repair")
            else:
                # A failure outside the graph (e.g. closing the workspace) must also
                # terminate the timeline. Never expose an SDK exception body.
                summary = {"failure_reason": "runtime_error", "error": type(exc).__name__}
                logging.getLogger(__name__).error("Repair %s stopped: %s", uid, type(exc).__name__)
                async with TraceStore(self.settings.trace_db_path) as store:
                    await store.update_run(uid, status="failed", summary=summary)
                    await store.append_event(
                        {
                            "type": "finished",
                            "run_id": uid,
                            "status": "failed",
                            **summary,
                        }
                    )
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            self.jobs.pop(uid, None)
            job.ready.set()
            job.wake()

    async def close(self) -> None:
        tasks = [job.task for job in self.jobs.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def stream(self, uid: str, after: int) -> AsyncIterator[ServerSentEvent]:
        async with TraceStore(self.settings.trace_db_path) as store:
            while True:
                # Take the notification handle before reading. No gap between replay
                # and live updates and no queue shared by competing subscribers.
                job = self.jobs.get(uid)
                changed = job.changed if job else None
                batch = await store.get_events(uid, after, limit=64)
                for event in batch:
                    after = event["id"]
                    yield JSONServerSentEvent(event, event=event["type"], id=str(after))
                if batch:
                    continue
                if changed:
                    await changed.wait()
                else:
                    # A CLI or separate server process may own this run.
                    run = await store.get_run(uid)
                    if not run or run["status"] != "running":
                        return
                    await asyncio.sleep(0.5)
