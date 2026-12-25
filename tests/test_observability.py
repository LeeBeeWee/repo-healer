"""Offline integration checks for SQLite traces, concurrent resumes and OTLP/HTTP."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from repo_healer.observability import TraceStore


async def _start(store: TraceStore) -> str:
    run_id = uuid4().hex
    await store.start_run(
        run_id,
        repo_path="sample",
        issue="修复加法",
        config={"name": "exp3"},
        backend="local",
    )
    return run_id


async def test_trace_store_roundtrip_and_error_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    send = AsyncMock()
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    path = tmp_path / "data" / "traces.db"
    async with TraceStore(path) as store:
        run_id = await _start(store)
        async with store.span(run_id, "patch", attributes={"phase": "patch"}) as parent:
            async with store.span(
                run_id, "llm", kind="CLIENT", parent_span_id=parent.span_id
            ) as llm:
                llm.attributes.update(
                    model="deepseek-reasoner",
                    prompt_tokens=100,
                    prompt_cache_hit_tokens=70,
                    completion_tokens=10,
                    cost_cny=0.000104,
                    prefix_hash="fixed",
                )
                llm.add_event("summary", {"text": "修改加法"})
            with pytest.raises(ValueError, match="sensitive"):
                async with store.span(
                    run_id,
                    "mcp",
                    parent_span_id=parent.span_id,
                    attributes={"tool_name": "run_command", "sandbox_exit_code": 1},
                ):
                    raise ValueError("sensitive")
        await store.update_run(run_id, status="failed", summary={"steps": 3})
        second = await _start(store)

    async with TraceStore(path) as store:
        assert await store.get_run("missing") is None
        run = await store.get_run(run_id)
        assert run["status"] == "failed"
        assert run["run_id"] == run["trace_id"] == run_id
        assert run["summary"] == {"steps": 3}
        assert run["config"] == {"name": "exp3"}
        assert run["issue"] == "修复加法"
        assert [r["run_id"] for r in await store.list_runs()] == [second, run_id]
        assert await store.get_spans(second) == []
        root, model, tool = await store.get_spans(run_id)
        assert root["phase"] == "patch"
        assert root["parent_span_id"] is None
        assert len(root["span_id"]) == 16
        assert tool["parent_span_id"] == model["parent_span_id"] == root["span_id"]
        for span in (root, model, tool):
            assert span["trace_id"] == run_id
            assert (
                run["start_time_ns"]
                <= span["start_time_ns"]
                <= span["end_time_ns"]
                <= run["end_time_ns"]
            )
        assert model["status"] == "OK"
        assert model["cache_hit_tokens"] == model["attributes"]["prompt_cache_hit_tokens"] == 70
        assert model["cache_hit_rate"] == 0.7
        assert model["prefix_hash"] == "fixed"
        assert model["events"][0]["attributes"]["text"] == "修改加法"
        assert tool["status"] == "ERROR"
        assert tool["tool_name"] == "run_command"
        assert tool["sandbox_exit_code"] == 1
        assert tool["events"][0]["attributes"]["exception.type"] == "ValueError"
        assert "sensitive" not in str(tool)
    send.assert_not_awaited()


async def test_only_one_worker_can_claim_resume(tmp_path: Path) -> None:
    path = tmp_path / "traces.db"
    async with TraceStore(path) as first, TraceStore(path) as second:
        run_id = await _start(first)
        assert not await second.claim_resume(run_id)
        await first.update_run(run_id, status="paused", summary={"steps": 1})
        assert (await second.get_run(run_id))["end_time_ns"] is None
        claims = await asyncio.gather(first.claim_resume(run_id), second.claim_resume(run_id))
        assert sorted(claims) == [False, True]
        assert (await first.get_run(run_id))["status"] == "running"
        assert (await second.get_run(run_id))["summary"] == {"steps": 1}


async def test_otlp_export_at_completion_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []

    async def send(self: httpx.AsyncClient, request: httpx.Request, **kwargs) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    endpoint = "http://collector.invalid/v1/traces"
    async with TraceStore(tmp_path / "traces.db", otlp_endpoint=endpoint) as store:
        run_id = await _start(store)
        async with store.span(run_id, "root") as parent:
            parent.add_event("review", {"approved": True})
        await store.update_run(run_id, status="paused", summary={})
        assert not requests
        assert await store.claim_resume(run_id)
        async with store.span(
            run_id,
            "verify",
            parent_span_id=parent.span_id,
            kind="CLIENT",
            attributes={"cost_cny": 0.1, "prompt_tokens": 100, "paths": ["a.py"]},
        ):
            pass
        await store.update_run(run_id, status="succeeded", summary={})

    (request,) = requests
    assert str(request.url) == endpoint
    assert request.method == "POST"
    assert request.headers["content-type"] == "application/json"
    payload = json.loads(request.content)
    root, child = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert root["traceId"] == child["traceId"] == run_id
    assert child["parentSpanId"] == root["spanId"] == parent.span_id
    assert "parentSpanId" not in root
    assert root["kind"] == 1 and child["kind"] == 3
    assert child["status"] == {"code": 1}
    assert root["startTimeUnixNano"] == str(parent.start_time_ns)
    assert root["events"][0]["attributes"][0]["value"] == {"boolValue": True}
    assert {a["key"]: a["value"] for a in child["attributes"]} == {
        "cost_cny": {"doubleValue": 0.1},
        "prompt_tokens": {"intValue": "100"},
        "paths": {"arrayValue": {"values": [{"stringValue": "a.py"}]}},
    }


async def test_unavailable_collector_preserves_local_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        httpx.AsyncClient, "send", AsyncMock(side_effect=httpx.ConnectError("offline"))
    )
    async with TraceStore(
        tmp_path / "traces.db", otlp_endpoint="http://collector.invalid/v1/traces"
    ) as store:
        run_id = await _start(store)
        async with store.span(run_id, "patch"):
            pass
        await store.update_run(run_id, status="patched", summary={})
        assert (await store.get_run(run_id))["status"] == "patched"
        assert len(await store.get_spans(run_id)) == 1
        assert "OTLP export failed" in caplog.text
