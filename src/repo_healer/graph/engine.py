"""Lifecycle of one isolated, resumable repair run."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from openai import AsyncOpenAI

from repo_healer.config import ExperimentConfig, Settings
from repo_healer.graph.builder import build_graph
from repo_healer.graph.nodes import Nodes
from repo_healer.graph.runtime import EventSink, Runtime, publish
from repo_healer.graph.state import AgentState, Backend, ReviewDecision
from repo_healer.graph.workspace import discard, snapshot
from repo_healer.llm import ModelRouter, RunUsageAccumulator
from repo_healer.mcp_servers import MCPToolset, create_repo_intel_server, create_sandbox_exec_server
from repo_healer.observability import TraceStore
from repo_healer.retrieval import EmbedderProtocol, HybridCodeRetriever
from repo_healer.sandbox import DockerSandboxBackend, LocalSubprocessSandbox, SandboxBackend
from repo_healer.sandbox.backend import workspace_io


def _summary(s: AgentState) -> dict[str, Any]:
    return {
        key: s[key]
        for key in (
            "phase",
            "steps",
            "patch_retries",
            "syntax_retries",
            "reproduced",
            "candidate_files",
            "initial_candidates",
            "total_tokens",
            "prompt_tokens",
            "completion_tokens",
            "cache_hit_tokens",
            "cache_hit_rate",
            "cost_cny",
            "model_calls",
            "decision",
            "failure_reason",
            "error",
        )
    }


class RepairEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: AsyncOpenAI | None = None,
        embedder: EmbedderProtocol | None = None,
        on_event: EventSink | None = None,
        sandbox_factory: Callable[[Path, ExperimentConfig], SandboxBackend] | None = None,
        parent_span_id: str | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.client = client
        self.embedder = embedder
        self.on_event = on_event
        self.sandbox_factory = sandbox_factory
        self.parent_span_id = parent_span_id

    async def run(
        self,
        repo_path: Path,
        issue: str,
        *,
        config: ExperimentConfig | None = None,
        backend: Backend = "docker",
        regression_command: str | None = None,
        run_id: str | None = None,
    ) -> AgentState:
        source = Path(repo_path).resolve()
        if not source.is_dir() or not issue.strip() or backend not in ("docker", "local"):
            raise ValueError("Provide a repository directory, non-empty issue and valid backend")
        if not self.settings.llm_api_key.strip() and self.client is None:
            raise ValueError("Set REPO_HEALER_LLM_API_KEY in .env to run the model")
        uid = run_id or uuid4().hex
        cfg = ExperimentConfig.model_validate(
            (config or ExperimentConfig.preset("exp3")).model_dump()
        )
        initial: AgentState = {
            "run_id": uid,
            "thread_id": uid,
            "root_span_id": "",
            "repo_path": str(source),
            "issue": issue,
            "backend": backend,
            "regression_command": regression_command,
            "config": cfg.model_dump(),
            "phase": "locate",
            "status": "running",
            "failure_reason": "",
            "error": "",
            "repo_map": "",
            "candidate_files": [],
            "initial_candidates": [],
            "evidence": "",
            "repro_path": f"test_repo_healer_{uid[:12]}.py",
            "repro_content": "",
            "reproduced": False,
            "repro_output": "",
            "repro_baseline": {},
            "patch_diff": "",
            "attempts": [],
            "reflections": [],
            "relocate": False,
            "steps": 0,
            "patch_retries": 0,
            "syntax_retries": 0,
            "decision": None,
            "feedback": "",
            "usage_calls": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cache_hit_tokens": 0,
            "cache_hit_rate": 0.0,
            "cost_cny": 0.0,
            "model_calls": {},
        }
        return await self._dispatch(uid, initial=initial)

    async def resume(
        self,
        thread_id: str,
        decision: ReviewDecision,
        feedback: str = "",
    ) -> AgentState:
        if decision not in ("approve", "revise", "abort"):
            raise ValueError("Unknown review decision")
        if decision == "revise" and not feedback.strip():
            raise ValueError("Revisions require feedback")
        return await self._dispatch(thread_id, review={"decision": decision, "feedback": feedback})

    async def _dispatch(
        self,
        uid: str,
        *,
        initial: AgentState | None = None,
        review: dict[str, str] | None = None,
    ) -> AgentState:
        if not re.fullmatch("[a-f0-9]{32}", uid):
            raise ValueError("Invalid thread ID")
        settings = self.settings
        root = settings.data_dir.resolve()
        folder = root / "runs" / uid
        workspace = folder / "workspace"
        if workspace.resolve() != workspace:
            raise ValueError("Unexpected workspace link")
        if initial is not None and folder.exists():
            raise ValueError("Run directory already exists")
        settings.ensure_data_dir()
        async with (
            TraceStore(settings.trace_db_path, otlp_endpoint=settings.otlp_endpoint) as store,
            AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver,
        ):
            if initial is not None:
                state = initial
                if self.parent_span_id is None:
                    await store.start_run(
                        uid,
                        repo_path=state["repo_path"],
                        issue=state["issue"],
                        config=state["config"],
                        backend=state["backend"],
                    )
                elif not await store.get_run(uid):
                    raise ValueError("The parent must open the trace before running the graph")
            else:
                saved = await saver.aget_tuple({"configurable": {"thread_id": uid}})
                if not saved or saved.checkpoint["channel_values"].get("status") != "paused":
                    raise ValueError("No paused checkpoint for this thread")
                values = saved.checkpoint["channel_values"]
                values.setdefault("initial_candidates", values["candidate_files"][:5])
                values.setdefault("repro_baseline", {})
                state = cast(AgentState, {key: values[key] for key in AgentState.__annotations__})
                if not await store.claim_resume(uid):
                    raise ValueError("Review already processed or in progress")

            async def emit(event: dict[str, Any]) -> None:
                saved_event = await store.append_event(event)
                await publish(self.on_event, saved_event)

            async with store.span(
                uid,
                "repair.resume" if review else "repair.run",
                parent_span_id=state["root_span_id"] or self.parent_span_id,
            ) as span:
                if not review:
                    state["root_span_id"] = span.span_id
                try:
                    await emit(
                        {
                            "run_id": uid,
                            "type": "resumed" if review else "started",
                            "status": "running",
                            "steps": state["steps"],
                            "phase": "human_review" if review else "locate",
                            **(review or {}),
                        }
                    )
                    if not review:
                        folder.mkdir(parents=True, exist_ok=False)
                        await workspace_io(snapshot, Path(state["repo_path"]), workspace, root)
                    elif not (workspace / ".git").is_dir():
                        raise ValueError("Missing paused run workspace")
                    state = await self._invoke(
                        state, review, store, saver, workspace, span.span_id, emit
                    )
                except (Exception, asyncio.CancelledError) as exc:
                    state["status"] = "failed"
                    state["failure_reason"] = "runtime_error"
                    state["error"] = (
                        str(exc)
                        if isinstance(exc, (ValueError, RuntimeError))
                        else type(exc).__name__
                    )
                    if isinstance(exc, asyncio.CancelledError):
                        if self.parent_span_id is None:
                            await store.update_run(uid, status="failed", summary=_summary(state))
                        raise
                finally:
                    if state["status"] != "paused":
                        await workspace_io(discard, workspace)
                artifact = folder / "patch.diff"
                if state["status"] in {"succeeded", "patched", "paused"}:
                    artifact.write_text(state["patch_diff"], encoding="utf-8", newline="")
                else:
                    state["patch_diff"] = ""
                    artifact.unlink(missing_ok=True)
                if state["status"] == "failed":
                    span.status = "ERROR"
                span.add_event(state["status"], _summary(state))

            summary = _summary(state)
            # In a nested run the caller owns the final verdict and completion event.
            if self.parent_span_id is not None:
                return state
            await store.update_run(uid, status=state["status"], summary=summary)
            await emit(
                {
                    "type": "paused" if state["status"] == "paused" else "finished",
                    "run_id": uid,
                    "status": state["status"],
                    "patch_diff": state["patch_diff"],
                    **summary,
                },
            )
            return state

    async def _invoke(
        self,
        state: AgentState,
        review: dict[str, str] | None,
        store: TraceStore,
        saver: AsyncSqliteSaver,
        workspace: Path,
        parent_id: str,
        emit: EventSink,
    ) -> AgentState:
        cfg = ExperimentConfig.model_validate(state["config"])
        sb: SandboxBackend
        if self.sandbox_factory:
            sb = self.sandbox_factory(workspace, cfg)
        elif state["backend"] == "docker":
            sb = DockerSandboxBackend(
                workspace,
                image=self.settings.sandbox_image,
                mem_limit=self.settings.sandbox_memory_limit,
                cpu_quota=self.settings.sandbox_cpu_quota,
                output_max_chars=cfg.tool_output_max_chars,
            )
        else:
            sb = LocalSubprocessSandbox(workspace, output_max_chars=cfg.tool_output_max_chars)

        async with AsyncExitStack() as stack:
            await stack.enter_async_context(sb)
            # A lost response may already have been billed. Do not replay it under a batch cap.
            capped_batch = self.parent_span_id and self.settings.eval_total_budget_cny is not None
            router = ModelRouter(
                self.settings, cfg, client=self.client, max_api_retries=0 if capped_batch else 3
            )
            stack.push_async_callback(router.close)
            router.usage = RunUsageAccumulator.model_validate({"calls": state["usage_calls"]})
            retriever = HybridCodeRetriever(
                workspace,
                embedder=self.embedder,
                embedding_model_name=self.settings.embedding_model_name,
                rrf_k=cfg.rrf_k,
                rrf_weights=cfg.rrf_weights,
            )
            tools = MCPToolset()
            stack.push_async_callback(tools.close)
            tools.register_inprocess(create_repo_intel_server(retriever))
            tools.register_inprocess(
                create_sandbox_exec_server(sb, default_timeout_sec=cfg.sandbox_timeout_sec)
            )
            await tools.discover_tools()

            runtime = Runtime(cfg, router, tools, store, parent_id, emit)
            graph = build_graph(Nodes(runtime, retriever), saver)
            result = await graph.ainvoke(
                Command(resume=review) if review else state,
                config={
                    "configurable": {"thread_id": state["thread_id"]},
                    "recursion_limit": cfg.max_steps + 5,
                },
                durability="sync",
            )
            if result.pop("__interrupt__", None):
                result["phase"] = "human_review"
                result["status"] = "paused"
            return result
