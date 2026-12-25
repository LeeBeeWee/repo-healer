"""Async SQLite trace storage shared by CLI, interactive runs and batch evaluations."""

from __future__ import annotations

import json
import re
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiosqlite

_SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS runs (
    trace_id TEXT PRIMARY KEY,
    repo_path TEXT NOT NULL,
    issue TEXT NOT NULL,
    config_json TEXT NOT NULL,
    backend TEXT NOT NULL,
    start_time_ns INTEGER NOT NULL,
    end_time_ns INTEGER,
    status TEXT NOT NULL,
    summary_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS runs_by_time ON runs(start_time_ns);
CREATE TABLE IF NOT EXISTS spans (
    trace_id TEXT NOT NULL REFERENCES runs(trace_id),
    span_id TEXT NOT NULL,
    parent_span_id TEXT,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_time_ns INTEGER NOT NULL,
    end_time_ns INTEGER NOT NULL,
    status TEXT NOT NULL,
    attributes_json TEXT NOT NULL,
    events_json TEXT NOT NULL,
    phase TEXT,
    model TEXT,
    prompt_tokens INTEGER,
    cache_hit_tokens INTEGER,
    cache_hit_rate REAL,
    completion_tokens INTEGER,
    cost_cny REAL,
    tool_name TEXT,
    sandbox_exit_code INTEGER,
    prefix_hash TEXT,
    PRIMARY KEY (trace_id, span_id)
);
CREATE INDEX IF NOT EXISTS spans_by_time ON spans(trace_id, start_time_ns);
CREATE TABLE IF NOT EXISTS run_events (
    id INTEGER PRIMARY KEY,
    trace_id TEXT NOT NULL REFERENCES runs(trace_id),
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_by_run ON run_events(trace_id, id);
"""


@dataclass
class Span:
    """Mutable local span. Child spans link to the caller's ID even before it closes."""

    trace_id: str
    name: str
    kind: str
    parent_span_id: str | None
    attributes: dict[str, Any]
    span_id: str = field(default_factory=lambda: secrets.token_hex(8))
    start_time_ns: int = field(default_factory=time.time_ns)
    status: str = "OK"
    events: list[dict[str, Any]] = field(default_factory=list)

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append(
            {"time_ns": time.time_ns(), "name": name, "attributes": attributes or {}}
        )


def _decode(row: aiosqlite.Row, *fields: str) -> dict[str, Any]:
    record = dict(row)
    for key in fields:
        record[key] = json.loads(record.pop(f"{key}_json"))
    return record


class TraceStore:
    """Each mutation is a single autocommitted statement, including resume arbitration."""

    def __init__(self, db_path: Path, *, otlp_endpoint: str = "") -> None:
        self.db_path = Path(db_path)
        self.otlp_endpoint = otlp_endpoint.strip()
        self._db: aiosqlite.Connection

    async def __aenter__(self) -> TraceStore:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.db_path, isolation_level=None, timeout=10)
        try:
            self._db.row_factory = aiosqlite.Row
            await self._db.executescript(_SCHEMA)
        except BaseException:
            await self._db.close()
            raise
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._db.close()

    async def start_run(
        self,
        run_id: str,
        *,
        repo_path: str,
        issue: str,
        config: dict[str, Any],
        backend: str,
    ) -> None:
        if not re.fullmatch(r"[0-9a-f]{32}", run_id) or not int(run_id, 16):
            raise ValueError("A trace ID must be 32 lowercase hexadecimal digits and nonzero")
        await self._db.execute(
            """INSERT INTO runs
               (trace_id, repo_path, issue, config_json, backend, start_time_ns, status)
               VALUES (?, ?, ?, ?, ?, ?, 'running')""",
            (
                run_id,
                repo_path,
                issue,
                json.dumps(config, ensure_ascii=False),
                backend,
                time.time_ns(),
            ),
        )

    async def claim_resume(self, run_id: str) -> bool:
        """Only one worker can take ownership of a paused checkpoint."""
        async with self._db.execute(
            "UPDATE runs SET status='running' WHERE trace_id=? AND status='paused'", (run_id,)
        ) as cur:
            return cur.rowcount == 1

    async def update_run(self, run_id: str, *, status: str, summary: dict[str, Any]) -> None:
        terminal = status in {"succeeded", "patched", "aborted", "failed"}
        end = time.time_ns() if terminal else None
        async with self._db.execute(
            "UPDATE runs SET status=?, end_time_ns=?, summary_json=? WHERE trace_id=?",
            (status, end, json.dumps(summary, ensure_ascii=False), run_id),
        ) as cur:
            if not cur.rowcount:
                raise KeyError(run_id)
        if self.otlp_endpoint and terminal:
            from repo_healer.observability.otlp_exporter import export_spans

            await export_spans(self.otlp_endpoint, await self.get_spans(run_id))

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        async with self._db.execute(
            "SELECT *, trace_id AS run_id FROM runs WHERE trace_id=?", (run_id,)
        ) as cur:
            row = await cur.fetchone()
        return _decode(row, "config", "summary") if row else None

    async def list_runs(self) -> list[dict[str, Any]]:
        rows = await self._db.execute_fetchall(
            "SELECT *, trace_id AS run_id FROM runs ORDER BY start_time_ns DESC, rowid DESC"
        )
        return [_decode(row, "config", "summary") for row in rows]

    async def get_spans(self, run_id: str) -> list[dict[str, Any]]:
        rows = await self._db.execute_fetchall(
            "SELECT * FROM spans WHERE trace_id=? ORDER BY start_time_ns, end_time_ns DESC, rowid",
            (run_id,),
        )
        return [_decode(row, "attributes", "events") for row in rows]

    async def append_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Commit before notifying subscribers so reconnects can always recover a lost event."""
        payload = {**event, "time_ms": time.time_ns() // 1_000_000}
        async with self._db.execute(
            "INSERT INTO run_events(trace_id, payload) VALUES (?, ?)",
            (event["run_id"], json.dumps(payload, ensure_ascii=False)),
        ) as cur:
            return {**payload, "id": cur.lastrowid}

    async def get_events(
        self, run_id: str, after: int = 0, *, limit: int = -1
    ) -> list[dict[str, Any]]:
        rows = await self._db.execute_fetchall(
            "SELECT id, payload FROM run_events WHERE trace_id=? AND id>? ORDER BY id LIMIT ?",
            (run_id, after, limit),
        )
        return [{**json.loads(row["payload"]), "id": row["id"]} for row in rows]

    @asynccontextmanager
    async def span(
        self,
        run_id: str,
        name: str,
        *,
        kind: str = "INTERNAL",
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> AsyncIterator[Span]:
        span = Span(run_id, name, kind, parent_span_id, dict(attributes or {}))
        try:
            yield span
        except BaseException as exc:
            span.status = "ERROR"
            # Provider exceptions may contain credentials. Persist only the exception class.
            span.add_event("exception", {"exception.type": type(exc).__name__})
            raise
        finally:
            await self._write_span(span, time.time_ns())

    async def _write_span(self, span: Span, end_time_ns: int) -> None:
        attrs = span.attributes
        hits = attrs.get("cache_hit_tokens", attrs.get("prompt_cache_hit_tokens"))
        if hits is not None:
            attrs["cache_hit_tokens"] = attrs["prompt_cache_hit_tokens"] = hits
            prompt = attrs.get("prompt_tokens")
            attrs.setdefault("cache_hit_rate", round(hits / prompt, 4) if prompt else 0.0)

        await self._db.execute(
            """INSERT INTO spans (
                trace_id, span_id, parent_span_id, name, kind, start_time_ns, end_time_ns,
                status, attributes_json, events_json, phase, model, prompt_tokens,
                cache_hit_tokens, cache_hit_rate, completion_tokens, cost_cny, tool_name,
                sandbox_exit_code, prefix_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                span.trace_id,
                span.span_id,
                span.parent_span_id,
                span.name,
                span.kind,
                span.start_time_ns,
                end_time_ns,
                span.status,
                json.dumps(attrs, ensure_ascii=False),
                json.dumps(span.events, ensure_ascii=False),
                attrs.get("phase"),
                attrs.get("model"),
                attrs.get("prompt_tokens"),
                attrs.get("cache_hit_tokens"),
                attrs.get("cache_hit_rate"),
                attrs.get("completion_tokens"),
                attrs.get("cost_cny"),
                attrs.get("tool_name"),
                attrs.get("sandbox_exit_code"),
                attrs.get("prefix_hash"),
            ),
        )
