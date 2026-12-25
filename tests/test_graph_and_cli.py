"""Real LangGraph, MCP, Git and subprocesses. Only provider I/O is simulated."""

import asyncio
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import numpy as np
import pytest
from typer.testing import CliRunner

from repo_healer import cli
from repo_healer.config import ExperimentConfig, Settings
from repo_healer.graph import RepairEngine
from repo_healer.graph.nodes import _pack_evidence
from repo_healer.observability import TraceStore

ISSUE = "calc.product should multiply two numbers"
SOURCE = "def product(a, b):\n    return a + b\n"
REPRO = "from calc import product\n\ndef test_bug():\n    assert product(2, 3) == 6\n"


class OfflineEmbedder:
    def embed(self, texts):
        return np.ones((len(texts), 1), dtype=np.float32)


def tool(name, **args):
    return NS(id=f"call_{name}", function=NS(name=name, arguments=json.dumps(args)))


def reply(content="", *calls, tokens=1000):
    return NS(
        choices=[
            NS(
                message=NS(
                    content=content, tool_calls=calls, reasoning_content="private-reasoning"
                ),
                finish_reason="tool_calls" if calls else "stop",
            )
        ],
        usage=NS(prompt_tokens=tokens, prompt_cache_hit_tokens=tokens // 2, completion_tokens=200),
    )


def patch(text="return a * b"):
    return reply(
        "",
        tool(
            "apply_search_replace", path="calc.py", search_block="return a + b", replace_block=text
        ),
    )


def repro(source=REPRO):
    return reply("", tool("create_repro_test", path="calc.py", content=source))


def client(*responses):
    return NS(chat=NS(completions=NS(create=AsyncMock(side_effect=responses))))


@pytest.fixture
def repo(tmp_path):
    source = tmp_path / "example"
    source.mkdir()
    (source / "calc.py").write_text(SOURCE, encoding="utf-8")
    (source / "test_calc.py").write_text(
        "from calc import product\n\ndef test_regression():\n    assert product(0, 4) == 0\n",
        encoding="utf-8",
    )
    (source / ".env").write_text("SECRET=private-fixture", encoding="utf-8")
    (source / "notes.txt").write_text("untracked", encoding="utf-8")
    return source


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path / "data", otlp_endpoint="", llm_api_key="")


def test_patch_keeps_exact_located_lines_when_file_headers_fill_the_budget():
    target = "# calc.py (lines 200-201 of 400)\n 200 |     return a + b"
    headers = ["h" * 100, "g" * 100, "j" * 100]
    result = _pack_evidence("calc.py", [target, target], headers, 110)
    assert result.count(target) == 1 and result.startswith("calc.py")
    assert len(result) <= 110


async def test_self_heal_tool_scope_cache_trace_and_artifact(repo, settings):
    mock = client(
        reply("", tool("read_file_range", path="calc.py")), reply("calc.py"), repro(), patch()
    )
    stream = asyncio.Queue()
    engine = RepairEngine(settings, client=mock, embedder=OfflineEmbedder(), on_event=stream)
    state = await engine.run(repo, ISSUE, backend="local")
    assert state["status"] == "succeeded", state
    assert state["reproduced"] and state["attempts"][0]["outcome"] == "passed"
    assert state["total_tokens"] == 4800 and state["cache_hit_rate"] == 0.5
    assert state["model_calls"] == {"deepseek-chat": 3, "deepseek-reasoner": 1}
    calls = [c.kwargs for c in mock.chat.completions.create.await_args_list]
    assert calls[0]["messages"][:2] == calls[1]["messages"][:2]
    assert calls[1]["messages"][-1]["role"] == "tool"
    scopes = [{t["function"]["name"] for t in c["tools"]} for c in calls]
    assert (
        scopes[0]
        == scopes[1]
        == {
            "hybrid_search",
            "read_file_range",
            "list_files",
            "get_repo_map",
            "get_symbol_definition",
            "get_symbol_references",
        }
    )
    assert scopes[2:] == [{"create_repro_test"}, {"apply_search_replace"}]
    assert set(calls[2]["tools"][0]["function"]["parameters"]["required"]) == {"path", "content"}
    assert "search_block" in calls[3]["tools"][0]["function"]["parameters"]["required"]
    uid = state["run_id"]
    events = [stream.get_nowait() for _ in range(stream.qsize())]
    assert events[-1]["type"] == "finished"
    assert [e["exit_code"] for e in events if e["type"] == "sandbox"] == [1, 0, 0]
    async with TraceStore(settings.trace_db_path) as store:
        run = await store.get_run(uid)
        spans = await store.get_spans(uid)
    assert run["status"] == "succeeded"
    assert run["summary"]["total_tokens"] == state["total_tokens"]
    assert sum(x["parent_span_id"] is None for x in spans) == 1
    assert all(x["parent_span_id"] in {None, *(p["span_id"] for p in spans)} for x in spans)
    llm = [x for x in spans if x["name"] == "llm.complete"]
    assert llm[0]["prefix_hash"] == llm[1]["prefix_hash"]
    assert sum(x["cost_cny"] for x in llm) == pytest.approx(state["cost_cny"])
    assert all(x["attributes"]["prompt_cache_hit_tokens"] == 500 for x in llm)
    assert "private-reasoning" not in str([spans, events, state])
    assert "private-fixture" not in str([spans, events, state])
    assert (repo / "calc.py").read_text() == SOURCE and (repo / "notes.txt").exists()
    folder = settings.data_dir / "runs" / uid
    assert not (folder / "workspace").exists()
    artifact = folder / "patch.diff"
    assert (
        "+    return a * b" in state["patch_diff"] and "test_repo_healer" not in state["patch_diff"]
    )
    subprocess.run(["git", "apply", "--check", str(artifact)], check=True, cwd=repo)


@pytest.mark.parametrize("when_unavailable", ["pytest.skip('unavailable')", "pytest.xfail('todo')"])
async def test_passed_neighbor_cannot_mask_unfixed_reproducer(repo, settings, when_unavailable):
    # Baseline: target fails, control passes. The invalid patch makes pytest exit
    # zero with only the control passing, and also passes the separate regression.
    source = f"""import pytest
from calc import product

def test_target():
    value = product(2, 3)
    if value is None:
        {when_unavailable}
    assert value == 6

def test_control():
    assert product(0, 0) == 0
"""
    mock = client(reply("calc.product"), repro(source), patch("return 0 if a == 0 else None"))
    cfg = ExperimentConfig(max_patch_retries=0)
    state = await RepairEngine(settings, client=mock, embedder=OfflineEmbedder()).run(
        repo, ISSUE, config=cfg, backend="local"
    )
    target = state["repro_path"] + "::test_target"
    assert state["repro_baseline"][target] == "failed"
    assert state["failure_reason"] == "regression_broken" and not state["patch_diff"]
    assert f"{target}: skipped (expected passed)" in state["attempts"][0]["output"]


async def test_reproducer_keeps_project_plugins_and_ignores_truncated_logs(repo, settings):
    (repo / "pytest.ini").write_text("[pytest]\naddopts = -p myfixtures\n")
    (repo / "myfixtures.py").write_text("import pytest\n@pytest.fixture\ndef answer(): return 6\n")
    source = "from calc import product\ndef test_target(answer): assert product(2, 3) == answer\n"
    mock = client(reply("calc.product"), repro(source), patch())
    cfg = ExperimentConfig(tool_output_max_chars=120)
    state = await RepairEngine(settings, client=mock, embedder=OfflineEmbedder()).run(
        repo, ISSUE, config=cfg, backend="local"
    )
    assert state["status"] == "succeeded", state["error"]
    assert state["repro_baseline"] == {state["repro_path"] + "::test_target": "failed"}


async def test_missing_parameter_cannot_be_replaced_by_passing_parameter(repo, settings):
    source = """import pytest
from calc import product

@pytest.mark.parametrize('x', [0, 2] if product(2, 3) is not None else [0, 1])
def test_product(x):
    assert product(x, 3) == x * 3
"""
    mock = client(reply("calc.product"), repro(source), patch("return None if a == 2 else a*b"))
    state = await RepairEngine(settings, client=mock, embedder=OfflineEmbedder()).run(
        repo, ISSUE, config=ExperimentConfig(max_patch_retries=0), backend="local"
    )
    assert state["failure_reason"] == "regression_broken"
    assert "test_product[2]: missing" in state["attempts"][0]["output"]


async def test_git_timeout_does_not_trigger_model_retry(repo, settings, monkeypatch):
    from repo_healer.sandbox import LocalSubprocessSandbox

    monkeypatch.setattr(LocalSubprocessSandbox, "git_diff", AsyncMock(side_effect=TimeoutError))
    mock = client(patch())
    cfg = ExperimentConfig.preset("exp1_bm25_ast")
    state = await RepairEngine(settings, client=mock).run(repo, ISSUE, config=cfg, backend="local")
    assert state["failure_reason"] == "timeout"
    assert not state["patch_diff"]
    assert mock.chat.completions.create.await_count == 1


async def test_bad_patch_rolls_back_recreates_test_and_relocates(repo, settings):
    mock = client(
        reply("calc"),
        repro(),
        patch("return 6"),
        reply("RELOCATE product"),
        reply("calc.product"),
        patch(),
    )
    events = []
    result = await RepairEngine(
        settings, client=mock, embedder=OfflineEmbedder(), on_event=events.append
    ).run(repo, ISSUE, config=ExperimentConfig.preset("exp2"), backend="local")
    assert result["status"] == "succeeded", result
    assert result["patch_retries"] == 1
    assert result["model_calls"] == {"deepseek-reasoner": 6}
    assert [item["outcome"] for item in result["attempts"]] == ["regression_broken", "passed"]
    assert "test_regression" in result["attempts"][0]["output"]
    assert "return 6" not in result["patch_diff"]
    phases = [e["phase"] for e in events if e["type"] == "phase"]
    assert phases == [
        "locate",
        "reproduce",
        "patch",
        "verify",
        "reflect",
        "locate",
        "patch",
        "verify",
    ]
    names = [e["tool_name"] for e in events if e["type"] == "tool"]
    assert names.count("git_reset_checkpoint") == 1 and names.count("create_repro_test") == 2


async def test_hitl_resume_revise_and_approve_after_reopening_sqlite(repo, settings):
    cfg = ExperimentConfig(retrieval_mode="bm25_ast", enable_hitl=True)
    start = RepairEngine(settings, client=client(reply("calc"), repro(), patch("return 6")))
    first = await start.run(repo, ISSUE, config=cfg, backend="local")
    assert first["status"] == "paused", first
    assert first["repro_baseline"] == {first["repro_path"] + "::test_bug": "failed"}
    uid = first["thread_id"]
    work = settings.data_dir / "runs" / uid / "workspace"
    assert not (work / ".env").exists() and (work / "notes.txt").is_file()
    assert first["attempts"] == [] and "return 6" in first["patch_diff"]
    with pytest.raises(ValueError, match="feedback"):
        await start.resume(uid, "revise")
    next_client = client(patch())
    second = await RepairEngine(settings, client=next_client).resume(
        uid, "revise", "avoid constants"
    )
    assert second["status"] == "paused", second
    assert "avoid constants" in str(
        next_client.chat.completions.create.await_args.kwargs["messages"]
    )
    assert second["total_tokens"] == 4800 and second["patch_retries"] == 1
    assert "return 6" not in second["patch_diff"]
    done = await RepairEngine(settings, client=client()).resume(uid, "approve")
    assert done["status"] == "succeeded" and done["decision"] == "approve", done
    assert done["repro_baseline"] == first["repro_baseline"]
    assert done["total_tokens"] == second["total_tokens"]
    assert [a["outcome"] for a in done["attempts"]] == ["revise", "passed"]
    assert not work.exists()
    with pytest.raises(ValueError, match="paused"):
        await start.resume(uid, "approve")


@pytest.mark.parametrize(
    "preset,mode",
    [
        ("exp0", "keyword"),
        ("exp1_vector", "vector"),
        ("exp1_bm25_ast", "bm25_ast"),
        ("exp1_hybrid", "hybrid_rrf"),
    ],
)
async def test_single_shot_ablations(repo, settings, preset, mode):
    mock = client(
        reply(
            "calc.py\n<<<<<<< SEARCH\n    return a + b\n=======\n    return a * b\n>>>>>>> REPLACE"
        )
    )
    events = []
    state = await RepairEngine(
        settings, client=mock, embedder=OfflineEmbedder(), on_event=events.append
    ).run(repo, ISSUE, backend="local", config=ExperimentConfig.preset(preset))
    assert state["status"] == "patched", state
    assert mock.chat.completions.create.await_count == 1
    assert state["model_calls"] == {"deepseek-chat": 1}
    assert [e["phase"] for e in events if e["type"] == "phase"] == ["locate", "patch"]
    search = next(e for e in events if e.get("tool_name") == "hybrid_search")
    assert json.loads(search["arguments"])["mode"] == mode
    assert not any(e["type"] == "sandbox" for e in events)


@pytest.mark.parametrize(
    "preset,mode",
    [
        ("exp1_vector", "vector"),
        ("exp1_bm25_ast", "bm25_ast"),
        ("exp1_hybrid", "hybrid_rrf"),
    ],
)
async def test_exp1_single_shot_sees_long_constructor(tmp_path, settings, preset, mode):
    repo = tmp_path / "example"
    repo.mkdir()
    issue = "Blueprint should raise ValueError for an empty name."
    # The default 120-line preview ends inside the class documentation.
    header = (
        "class BlueprintSetupState:\n"
        "    def __init__(self, name):\n"
        "        self.default_name = name\n\n"
        + "# Setup helpers\n" * 110
        + 'class Blueprint:\n    """Register a group of routes.\n'
        + "    Routes can share a prefix and default configuration.\n" * 100
        + '    """\n\n'
    )
    line = header.count("\n") + 1
    signature = "    def __init__(self, name):"
    assignment = "        self.name = name"
    (repo / "routes.py").write_text(f"{header}{signature}\n{assignment}\n", encoding="utf-8")

    class ConstructorEmbedder:
        used = False

        def embed(self, texts):
            self.used = True
            return np.array(
                [
                    [1, 0] if text == issue or "Symbol: Blueprint.__init__" in text else [0, 1]
                    for text in texts
                ],
                dtype=np.float32,
            )

    embedder = ConstructorEmbedder()
    edit = tool(
        "apply_search_replace",
        path="routes.py",
        search_block=assignment,
        replace_block="        if not name:\n            raise ValueError\n" + assignment,
    )
    mock = client(reply("", edit))
    events = []
    state = await RepairEngine(
        settings, client=mock, embedder=embedder, on_event=events.append
    ).run(repo, issue, backend="local", config=ExperimentConfig.preset(preset))
    assert state["status"] == "patched", state["error"]
    mock.chat.completions.create.assert_awaited_once()
    request = mock.chat.completions.create.await_args.kwargs
    assert [t["function"]["name"] for t in request["tools"]] == ["apply_search_replace"]
    evidence = request["messages"][-1]["content"]
    assert f"{line:4d} | {signature}\n{line + 1:4d} | {assignment}" in evidence
    assert "Blueprint.__init__" in evidence
    calls = [e for e in events if e["type"] == "tool"]
    (search,) = [json.loads(e["arguments"]) for e in calls if e["tool_name"] == "hybrid_search"]
    assert search["mode"] == mode
    (read,) = [json.loads(e["arguments"]) for e in calls if e["tool_name"] == "read_file_range"]
    assert read["path"] == "routes.py" and read["start_line"] == line
    assert embedder.used == (mode != "bm25_ast")
    assert any(e["tool_name"] == "get_repo_map" for e in calls) == (mode != "vector")


def test_cli_paused_and_abort(repo: Path, settings: Settings, monkeypatch):
    monkeypatch.setattr(cli, "Settings", lambda: settings)
    monkeypatch.setattr(
        cli, "RepairEngine", lambda **kw: RepairEngine(**kw, client=client(patch()))
    )
    runner = CliRunner()
    paused = runner.invoke(
        cli.app,
        [
            "run",
            "--repo",
            str(repo),
            "--issue",
            ISSUE,
            "--backend",
            "local",
            "--preset",
            "exp0",
            "--hitl",
        ],
    )
    assert paused.exit_code == 0 and "status=paused" in paused.output, paused.output
    uid = re.search(r"thread_id=([a-f0-9]{32})", paused.output)[1]
    result = runner.invoke(cli.app, ["resume", uid, "--decision", "abort"])
    assert result.exit_code == 0 and "status=aborted" in result.output, result.output
    assert not (settings.data_dir / "runs" / uid / "patch.diff").exists()


@pytest.mark.parametrize(
    "limits,expected_calls",
    [
        ({"max_steps": 0}, 0),
        ({"max_steps": 1}, 1),
        ({"max_token_budget": 5}, 0),
        ({"max_cost_cny_budget": 0.000001}, 0),
        ({"max_token_budget": 10000}, 1),
        ({"max_cost_cny_budget": 0.01}, 1),
    ],
)
async def test_hard_breakers_persist_and_prevent_further_calls(
    repo, settings, limits, expected_calls
):
    cfg = ExperimentConfig(retrieval_mode="keyword", **limits)
    mock = client(reply("calc.py", tokens=15000), patch())
    state = await RepairEngine(settings, client=mock).run(repo, ISSUE, config=cfg, backend="local")
    assert state["status"] == "failed" and state["failure_reason"] == "budget_exceeded"
    assert state["steps"] <= cfg.max_steps
    assert mock.chat.completions.create.await_count == expected_calls
    assert state["total_tokens"] == 15200 * expected_calls
    assert not state["patch_diff"]
    async with TraceStore(settings.trace_db_path) as store:
        run = await store.get_run(state["run_id"])
        assert run["summary"]["failure_reason"] == "budget_exceeded"
        assert run["status"] == "failed" and run["end_time_ns"]


async def test_rejects_tool_outside_locate_scope(repo, settings):
    mock = client(reply("", tool("run_command", cmd="echo disallowed")))
    events = []
    state = await RepairEngine(settings, client=mock, on_event=events.append).run(
        repo, ISSUE, config=ExperimentConfig(retrieval_mode="keyword"), backend="local"
    )
    assert state["failure_reason"] == "tool_denied"
    assert not any(e.get("tool_name") == "run_command" for e in events)


async def test_review_restores_budget_before_any_new_model_call(repo, settings):
    cfg = ExperimentConfig(
        retrieval_mode="keyword",
        enable_hitl=True,
        enable_reproduce=False,
        max_locate_steps=0,
        max_token_budget=10_000,
    )
    first_patch = patch()
    first_patch.usage.prompt_tokens = 9700
    paused = await RepairEngine(settings, client=client(first_patch)).run(
        repo, ISSUE, config=cfg, backend="local"
    )
    assert paused["status"] == "paused" and paused["total_tokens"] == 9900
    next_client = client(patch())
    done = await RepairEngine(settings, client=next_client).resume(
        paused["thread_id"], "revise", "Add a guard"
    )
    assert done["failure_reason"] == "budget_exceeded"
    assert done["total_tokens"] == 9900 and not done["patch_diff"]
    next_client.chat.completions.create.assert_not_awaited()
    assert not (settings.data_dir / "runs" / paused["run_id"] / "patch.diff").exists()


async def test_unreviewed_workspace_change_cannot_be_approved(repo, settings):
    cfg = ExperimentConfig.preset("exp0")
    cfg.enable_hitl = True
    engine = RepairEngine(settings, client=client(patch()))
    paused = await engine.run(repo, ISSUE, config=cfg, backend="local")
    folder = settings.data_dir / "runs" / paused["thread_id"]
    (folder / "workspace" / "calc.py").write_text(SOURCE, encoding="utf-8")
    done = await engine.resume(paused["thread_id"], "approve")
    assert done["failure_reason"] == "patch_apply_error" and not (folder / "patch.diff").exists()


async def test_local_src_layout_isolated_from_parent_git_and_credentials(
    repo, settings, monkeypatch
):
    (repo / "src").mkdir()
    (repo / "src" / "calc.py").write_bytes((repo / "calc.py").read_bytes())
    (repo / "calc.py").unlink()
    foreign = repo.parent / "foreign.git"
    monkeypatch.setenv("GIT_DIR", str(foreign))
    settings.data_dir = repo / ".repo_healer"
    mock = client(
        reply(
            "",
            tool(
                "apply_search_replace",
                path="src/calc.py",
                search_block="return a + b",
                replace_block="return a * b",
            ),
        )
    )
    cfg = ExperimentConfig(retrieval_mode="keyword", enable_reproduce=False, max_locate_steps=0)
    done = await RepairEngine(settings, client=mock).run(repo, ISSUE, backend="local", config=cfg)
    assert done["status"] == "succeeded", done["error"]
    assert not foreign.exists() and (repo / "src" / "calc.py").read_text() == SOURCE


async def test_syntax_retry_and_bounded_read_loop(repo, settings):
    mock = client(
        reply("", tool("hybrid_search", mode="vector", query="product", top_k=30)),
        patch("return a *"),
        patch(),
    )
    events = []
    cfg = ExperimentConfig(
        retrieval_mode="keyword",
        retrieval_top_k=1,
        max_locate_steps=1,
        max_syntax_retries=1,
        enable_reproduce=False,
    )
    result = await RepairEngine(settings, client=mock, on_event=events.append).run(
        repo, ISSUE, config=cfg, backend="local"
    )
    assert result["status"] == "succeeded", result["error"]
    assert result["syntax_retries"] == 1 and result["patch_retries"] == 0
    searches = [json.loads(e["arguments"]) for e in events if e.get("tool_name") == "hybrid_search"]
    assert len(searches) == 2 and all(q["mode"] == "keyword" and q["top_k"] == 1 for q in searches)
    prompts = [call.kwargs["messages"] for call in mock.chat.completions.create.await_args_list]
    assert "SyntaxError" in str(prompts[-1]) and prompts[-1][:2] == prompts[-2][:2]


async def test_partial_edit_failure_and_retry_cap(repo, settings):
    mock = client(
        reply(
            "",
            tool(
                "apply_search_replace",
                path="calc.py",
                search_block="return a + b",
                replace_block="return a - b",
            ),
            tool(
                "apply_search_replace",
                path="calc.py",
                search_block="no such code",
                replace_block="pass",
            ),
        ),
        patch(),
    )
    cfg = ExperimentConfig(
        retrieval_mode="keyword", max_locate_steps=0, enable_reproduce=False, max_syntax_retries=0
    )
    state = await RepairEngine(settings, client=mock).run(repo, ISSUE, config=cfg, backend="local")
    assert state["failure_reason"] == "patch_apply_error" and not state["patch_diff"]
    assert mock.chat.completions.create.await_count == 1
    assert (repo / "calc.py").read_text() == SOURCE


async def test_patch_retry_limit_and_reflection_route(repo, settings):
    mock = client(
        patch("return 1"), reply("PATCH consider zero inputs"), patch("return 2"), patch()
    )
    cfg = ExperimentConfig(
        retrieval_mode="keyword", max_locate_steps=0, max_patch_retries=1, enable_reproduce=False
    )
    events = []
    state = await RepairEngine(settings, client=mock, on_event=events.append).run(
        repo, ISSUE, config=cfg, backend="local"
    )
    assert state["failure_reason"] == "regression_broken" and "max_patch_retries" in state["error"]
    assert state["patch_retries"] == 1 and len(state["attempts"]) == 2
    assert mock.chat.completions.create.await_count == 3
    assert sum(e.get("tool_name") == "git_reset_checkpoint" for e in events) == 2
    assert sum(e.get("tool_name") == "hybrid_search" for e in events) == 1


@pytest.mark.parametrize(
    "bad_test", ["def test_ok(): assert True", "import missing_dependency_example"]
)
async def test_passing_or_uncollectable_reproducer_does_not_authorize_patch(
    repo, settings, bad_test
):
    mock = client(repro(bad_test), patch())
    state = await RepairEngine(settings, client=mock).run(
        repo,
        ISSUE,
        backend="local",
        config=ExperimentConfig(retrieval_mode="keyword", max_locate_steps=0),
    )
    assert state["failure_reason"] == "repro_failed" and not state["reproduced"]
    assert mock.chat.completions.create.await_count == 1
