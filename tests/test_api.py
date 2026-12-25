"""Offline HTTP integration tests with real SQLite, LangGraph, MCP, Git and pytest."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from html.parser import HTMLParser
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import test_graph_and_cli as graph
from repo_healer.api.app import create_app
from repo_healer.config import ExperimentConfig, Settings

example_repo = graph.repo


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None, data_dir=tmp_path / "data", otlp_endpoint="", llm_api_key=uuid4().hex
    )


@pytest.fixture
def payload(example_repo):
    return {
        "repo_path": str(example_repo),
        "issue": graph.ISSUE,
        "preset": "exp3",
        "backend": "local",
        "enable_hitl": True,
    }


def _app(settings, mock):
    return create_app(settings, client=mock, embedder=graph.OfflineEmbedder())


def _start(http, payload):
    response = http.post("/api/runs", json=payload)
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "running"
    return response.json()["run_id"]


def _events(http, uid, **kwargs):
    response = http.get(f"/api/runs/{uid}/events", **kwargs)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    result = []
    for frame in response.text.replace("\r\n", "\n").split("\n\n"):
        fields = {}
        for line in frame.splitlines():
            key, _, value = line.partition(":")
            if key:  # Ignore SSE heartbeat comments.
                fields[key] = value.lstrip()
        if not fields:
            continue
        data = json.loads(fields["data"])
        assert fields["event"] == data["type"]
        assert data["run_id"] == uid
        assert int(fields["id"]) == data["id"]
        result.append(data)
    ids = [event["id"] for event in result]
    assert ids == sorted(set(ids))
    return result


def _span_ids(tree, parent=None):
    for span in tree:
        assert span["parent_span_id"] == parent
        yield span["span_id"]
        yield from _span_ids(span["children"], span["span_id"])


def test_stream_replay_revision_approval_and_trace_after_restart(settings, payload, example_repo):
    mock = graph.client(graph.reply("calc.product"), graph.repro(), graph.patch("return 6"))
    payload.update(
        retrieval_mode="bm25_ast",
        enable_model_routing=False,
        uniform_model_override="deepseek-chat",
    )
    with TestClient(_app(settings, mock)) as http:
        uid = _start(http, payload)
        first = _events(http, uid)
        assert first[-1]["type"] == "paused", first[-1]
        assert "return 6" in first[-1]["patch_diff"]
        assert [e["phase"] for e in first if e["type"] == "phase"] == [
            "locate",
            "reproduce",
            "patch",
        ]
        search = next(e for e in first if e.get("tool_name") == "hybrid_search")
        assert json.loads(search["arguments"])["mode"] == "bm25_ast"
        assert "calc.py" in search["output"]
        assert next(e for e in first if e["type"] == "llm")["summary"] == "calc.product"
        assert next(e for e in first if e["type"] == "sandbox")["exit_code"] == 1

    revised_client = graph.client(graph.patch())
    with TestClient(_app(settings, revised_client)) as http:
        path = f"/api/runs/{uid}"
        assert _events(http, uid) == first
        assert _events(http, uid, headers={"Last-Event-ID": str(first[-3]["id"])}) == first[-2:]
        assert http.get(path + "/trace").json()["patch_diff"] == first[-1]["patch_diff"]
        assert http.post(path + "/resume", json={"decision": "revise"}).status_code == 422
        feedback = "Avoid hardcoded constants"
        request = {"decision": "revise", "feedback": feedback}
        assert http.post(path + "/resume", json=request).status_code == 202
        second = _events(http, uid, params={"after": first[-1]["id"]})
        assert second[0]["id"] > first[-1]["id"]
        assert second[-1]["type"] == "paused" and second[-1]["patch_retries"] == 1
        changes = [e["patch_diff"] for e in second if e["type"] == "diff"]
        assert changes[0] == "" and "+    return a * b" in changes[-1]
        assert feedback in str(revised_client.chat.completions.create.await_args.kwargs["messages"])

        approve = {"decision": "approve"}
        assert http.post(path + "/resume", json=approve).status_code == 202
        final = _events(http, uid, headers={"Last-Event-ID": str(second[-1]["id"])})
        assert final[-1]["type"] == "finished" and final[-1]["status"] == "succeeded"
        assert [e["exit_code"] for e in final if e["type"] == "sandbox"] == [0, 0]
        assert http.post(path + "/resume", json=approve).status_code == 409
        assert _events(http, uid) == first + second + final
        assert _events(http, uid, params={"after": final[-1]["id"]}) == []

        history = http.get("/api/runs").json()
        trace = http.get(path + "/trace").json()
        assert history[0]["run_id"] == uid and history[0]["status"] == "succeeded"
        assert trace["run"]["summary"] == history[0]["summary"]
        assert trace["events"] == first + second + final
        assert trace["patch_diff"] == changes[-1] == final[-1]["patch_diff"]
        summary = history[0]["summary"]
        assert summary["model_calls"] == {"deepseek-chat": 4}
        assert summary["total_tokens"] == final[-1]["total_tokens"] == 4800
        assert summary["cache_hit_rate"] == 0.5
        assert summary["cost_cny"] == pytest.approx(sum(s["cost_cny"] or 0 for s in trace["spans"]))
        assert len(trace["tree"]) == 1
        assert sorted(_span_ids(trace["tree"])) == sorted(s["span_id"] for s in trace["spans"])
        assert sum(s["name"] == "repair.resume" for s in trace["spans"]) == 2
        exposed = str([first, second, final, history, trace])
        for secret in (settings.llm_api_key, "private-reasoning", "private-fixture"):
            assert secret not in exposed
    assert (example_repo / "calc.py").read_text() == graph.SOURCE


def test_submission_returns_before_model_and_abort_discards_patch(settings, payload):
    started, release = Event(), Event()

    async def wait_for_release(**kwargs):
        started.set()
        assert await asyncio.to_thread(release.wait, 10)
        return graph.patch()

    mock = graph.client()
    mock.chat.completions.create.side_effect = wait_for_release
    app = _app(settings, mock)

    # TestClient buffers the body. Observe a real ASGI chunk before releasing the
    # mock provider to distinguish live delivery from a replay after completion.
    async def observe_live_events(scope, receive, send):
        async def observe(message):
            await send(message)
            if b"event: phase" in message.get("body", b""):
                release.set()

        await app(scope, receive, observe)

    with TestClient(observe_live_events) as http:
        try:
            uid = _start(http, {**payload, "preset": "exp0"})
            assert started.wait(10)
            path = f"/api/runs/{uid}"
            assert http.get(path + "/trace").json()["run"]["status"] == "running"
            assert http.post(path + "/resume", json={"decision": "approve"}).status_code == 409
            first = _events(http, uid)
            assert release.is_set()
        finally:
            release.set()
        assert first[-1]["type"] == "paused"
        assert (
            http.post(
                path + "/resume", json={"decision": "revise", "feedback": "one more attempt"}
            ).status_code
            == 409
        )
        assert http.post(path + "/resume", json={"decision": "abort"}).status_code == 202
        end = _events(http, uid, params={"after": first[-1]["id"]})[-1]
        assert end["type"] == "finished" and end["status"] == "aborted"
        assert not http.get(path + "/trace").json()["patch_diff"]
        assert not (settings.data_dir / "runs" / uid / "workspace").exists()
        mock.chat.completions.create.assert_awaited_once()


def test_provider_exception_does_not_expose_credentials(settings, payload):
    mock = graph.client(RuntimeError(settings.llm_api_key))
    with TestClient(_app(settings, mock)) as http:
        uid = _start(http, {**payload, "enable_hitl": False})
        events = _events(http, uid)
        assert events[-1]["type"] == "finished" and events[-1]["status"] == "failed"
        trace = http.get(f"/api/runs/{uid}/trace").json()
        assert trace["run"]["summary"]["failure_reason"] == "runtime_error"
        assert any(span["status"] == "ERROR" for span in trace["spans"])
        assert settings.llm_api_key not in str([events, trace, http.get("/api/runs").json()])


def test_parallel_runs_have_independent_sse_subscriptions(settings, payload):
    mock = graph.client()
    both_running = asyncio.Event()

    async def overlap(**kwargs):
        if mock.chat.completions.create.await_count == 2:
            both_running.set()
        await asyncio.wait_for(both_running.wait(), timeout=10)
        return graph.patch()

    mock.chat.completions.create.side_effect = overlap
    payload.update(preset="exp0", enable_hitl=False)
    with TestClient(_app(settings, mock)) as http:
        first = _start(http, payload)
        second = _start(http, {**payload, "issue": "product should multiply"})
        assert first != second
        with ThreadPoolExecutor(max_workers=3) as workers:
            one, duplicate, two = workers.map(partial(_events, http), [first, first, second])
        assert one == duplicate
        for stream in (one, two):
            assert stream[-1]["status"] == "patched"
            assert stream[-1]["total_tokens"] == 1200
        assert {run["run_id"] for run in http.get("/api/runs").json()} == {first, second}


def test_static_index_and_preset_configuration(settings):
    element_ids = set()
    icon_refs = set()

    class Index(HTMLParser):
        def handle_starttag(self, tag, attrs):
            attributes = dict(attrs)
            if element_id := attributes.get("id"):
                # Duplicate SVG IDs can silently divert controls to hidden symbols.
                assert element_id not in element_ids
                element_ids.add(element_id)
            if tag == "use":
                icon_refs.add(attributes["href"].removeprefix("#"))

    with TestClient(_app(settings, graph.client())) as http:
        page = http.get("/")
        assert page.status_code == 200 and "text/html" in page.headers["content-type"]
        assert "repohealer" in page.text.lower()
        Index().feed(page.text)
        assert icon_refs <= element_ids
        for asset in ("app.css", "tailwind.css", "mark.svg", "app.js", "sample.js", "views.js"):
            assert http.get("/static/" + asset).status_code == 200
        presets = http.get("/api/presets")
        assert presets.json()["configured"]
        for name in ("exp0", "exp1_vector", "exp1_bm25_ast", "exp1_hybrid", "exp2", "exp3"):
            assert presets.json()["presets"][name] == ExperimentConfig.preset(name).model_dump()
        assert settings.llm_api_key not in page.text + presets.text


def test_missing_credentials_no_provider_call(settings, payload):
    settings.llm_api_key = ""
    with TestClient(create_app(settings)) as http:
        assert not http.get("/api/presets").json()["configured"]
        assert http.post("/api/runs", json=payload).status_code == 503
        assert http.get("/api/runs").json() == []


def test_request_validation_and_unknown_runs(settings, payload, tmp_path):
    mock = graph.client()
    with TestClient(_app(settings, mock)) as http:
        invalid = [
            {"repo_path": " "},
            {"repo_path": str(tmp_path / "missing")},
            {"issue": " "},
            {"preset": "exp9"},
            {"backend": "unknown"},
            {"retrieval_mode": "unknown"},
            {"enable_model_routing": True, "uniform_model_override": "custom"},
            {"regression_command": "echo untrusted"},
        ]
        for options in invalid:
            assert http.post("/api/runs", json={**payload, **options}).status_code == 422
        headers = {"Origin": "https://untrusted.invalid"}
        assert http.post("/api/runs", json=payload, headers=headers).status_code == 403
        assert http.get("/api/runs", headers={"Host": "untrusted.invalid"}).status_code == 400
        assert http.get("/api/runs").json() == []
        missing = f"/api/runs/{uuid4().hex}"
        assert http.get(missing + "/events").status_code == 404
        assert http.get(missing + "/trace").status_code == 404
        assert http.post(missing + "/resume", json={"decision": "abort"}).status_code == 404
        mock.chat.completions.create.assert_not_awaited()
