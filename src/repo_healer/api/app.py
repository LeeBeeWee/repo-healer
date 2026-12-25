"""Local-only HTTP surface for the checkpointed repair engine."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, get_args
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, DirectoryPath, Field, field_validator, model_validator
from sse_starlette import EventSourceResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from repo_healer.api.runs import RunManager
from repo_healer.config import ExperimentConfig, PresetName, RetrievalMode, Settings
from repo_healer.graph.state import Backend, ReviewDecision
from repo_healer.observability import TraceStore
from repo_healer.retrieval import EmbedderProtocol

STATIC = Path(__file__).with_name("static")
MAX_EVENT_ID = 2**63 - 1


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    repo_path: DirectoryPath
    issue: str = Field(min_length=1, max_length=64_000)
    preset: PresetName = "exp3"
    backend: Backend = "docker"
    retrieval_mode: RetrievalMode | None = None
    enable_model_routing: bool | None = None
    uniform_model_override: str | None = Field(default=None, min_length=1, max_length=128)
    enable_hitl: bool = False

    @field_validator("repo_path", mode="before")
    @classmethod
    def explicit_directory(cls, value):
        if isinstance(value, str) and not value.strip():
            raise ValueError("Enter a repository path")
        return value

    @model_validator(mode="after")
    def routing(self):
        if self.enable_model_routing and self.uniform_model_override:
            raise ValueError("Select automatic routing or a single model")
        return self

    def experiment(self) -> ExperimentConfig:
        cfg = ExperimentConfig.preset(self.preset)
        cfg.enable_hitl = self.enable_hitl
        if self.retrieval_mode:
            cfg.retrieval_mode = self.retrieval_mode
        if self.enable_model_routing is not None:
            cfg.enable_model_routing = self.enable_model_routing
            if self.enable_model_routing:
                cfg.uniform_model_override = None
        if self.uniform_model_override:
            cfg.enable_model_routing = False
            cfg.uniform_model_override = self.uniform_model_override
        return cfg


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: ReviewDecision
    feedback: str = Field(default="", max_length=8000)

    @model_validator(mode="after")
    def require_feedback(self):
        if self.decision == "revise" and not self.feedback:
            raise ValueError("Revision instructions are required")
        return self


async def same_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(403, "Cross-origin access is disabled")
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Cross-site access is disabled")


def span_tree(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    nodes = {s["span_id"]: {**s, "children": []} for s in spans}
    roots = []
    for node in nodes.values():
        parent = nodes.get(node["parent_span_id"])
        # Active parent spans may still be open and absent from SQLite.
        (parent["children"] if parent else roots).append(node)
    return roots


def create_app(
    settings: Settings | None = None,
    *,
    client: AsyncOpenAI | None = None,
    embedder: EmbedderProtocol | None = None,
) -> FastAPI:
    settings = settings or Settings()
    manager = RunManager(settings, client, embedder)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            await manager.close()

    app = FastAPI(title="RepoHealer", lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "::1", "testserver"]
    )
    api = APIRouter(prefix="/api", dependencies=[Depends(same_origin)])

    async def lookup(store: TraceStore, uid: str) -> dict[str, Any]:
        run = await store.get_run(uid)
        if not run:
            raise HTTPException(404, "Unknown run")
        return run

    @api.get("/presets")
    async def presets():
        return {
            "presets": {name: ExperimentConfig.preset(name) for name in get_args(PresetName)},
            "fast_model": settings.fast_model,
            "strong_model": settings.strong_model,
            "configured": client is not None or bool(settings.llm_api_key.strip()),
        }

    @api.post("/runs", status_code=202)
    async def start(body: RunRequest):
        if client is None and not settings.llm_api_key.strip():
            raise HTTPException(503, "请在 .env 中设置 REPO_HEALER_LLM_API_KEY 并重启服务。")
        uid = uuid4().hex
        await manager.start(
            uid,
            lambda engine: engine.run(
                body.repo_path,
                body.issue,
                config=body.experiment(),
                backend=body.backend,
                run_id=uid,
            ),
        )
        return {"run_id": uid, "status": "running"}

    @api.get("/runs")
    async def history():
        async with TraceStore(settings.trace_db_path) as store:
            return await store.list_runs()

    @api.get("/runs/{run_id}/events")
    async def events(
        run_id: str,
        last_event_id: Annotated[int, Header(ge=0, le=MAX_EVENT_ID)] = 0,
        after: Annotated[int, Query(ge=0, le=MAX_EVENT_ID)] = 0,
    ):
        async with TraceStore(settings.trace_db_path) as store:
            await lookup(store, run_id)
        return EventSourceResponse(
            manager.stream(run_id, max(last_event_id, after)),
            ping=15,
            send_timeout=30,
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @api.post("/runs/{run_id}/resume", status_code=202)
    async def resume(run_id: str, body: ReviewRequest):
        async with TraceStore(settings.trace_db_path) as store:
            run = await lookup(store, run_id)
        if run["status"] != "paused":
            raise HTTPException(409, "This run is not waiting for review")
        if (
            body.decision == "revise"
            and run["summary"]["patch_retries"] >= run["config"]["max_patch_retries"]
        ):
            raise HTTPException(409, "已达到补丁重试上限，请批准或中止。")
        await manager.start(
            run_id,
            lambda engine: engine.resume(
                run_id,
                decision=body.decision,
                feedback=body.feedback,
            ),
        )
        return {"run_id": run_id, "status": "running"}

    @api.get("/runs/{run_id}/trace")
    async def trace(run_id: str):
        async with TraceStore(settings.trace_db_path) as store:
            run = await lookup(store, run_id)
            spans = await store.get_spans(run_id)
            timeline = await store.get_events(run_id)
        artifact = settings.data_dir / "runs" / run_id / "patch.diff"
        patch = next(
            (event["patch_diff"] for event in reversed(timeline) if "patch_diff" in event), ""
        )
        if not timeline and artifact.is_file() and not artifact.is_symlink():
            with artifact.open(encoding="utf-8", newline="") as saved:
                patch = saved.read()
        return {
            "run": run,
            "spans": spans,
            "tree": span_tree(spans),
            "events": timeline,
            "patch_diff": patch,
        }

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(
            STATIC / "index.html",
            headers={
                "Cache-Control": "no-cache",
                "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
            },
        )

    app.include_router(api)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
