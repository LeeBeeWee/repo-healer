"""End-to-end offline ablations and failure isolation."""

import asyncio
import json
import shlex
from collections import Counter
from pathlib import Path

import pytest

from repo_healer.config import Settings
from repo_healer.eval import runner
from repo_healer.eval.dataset import load_dataset
from repo_healer.eval.grading import GradeFailure
from repo_healer.eval.report import BADCASES
from repo_healer.llm import ModelRouter
from repo_healer.observability import TraceStore


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_cpu_comparison_keeps_the_full_loop_and_uses_the_single_shot_retriever():
    settings = Settings(_env_file=None, eval_preset_budgets_cny={"exp3_bm25_ast": 0.88})
    cpu = runner.evaluation_config("exp3_bm25_ast", settings, live=True)
    full = runner.evaluation_config("exp3", settings, live=True)
    single = runner.evaluation_config("exp1_bm25_ast", settings, live=True)
    assert cpu.max_cost_cny_budget == 0.88
    assert cpu.retrieval_mode == single.retrieval_mode == "bm25_ast"
    assert cpu.enable_verify_loop and not single.enable_verify_loop
    exclude = {"max_cost_cny_budget", "name", "retrieval_mode"}
    assert cpu.model_dump(exclude=exclude) == full.model_dump(exclude=exclude)


def test_live_arms_keep_the_model_tier_and_use_their_reserved_budget():
    settings = Settings(
        fast_model="deepseek-flash",
        strong_model="deepseek-v4-pro",
        eval_preset_budgets_cny={"exp0": 0.1, "exp2": 1.3},
        eval_max_cost_cny=1.5,
    )
    for name in ("exp0", "exp1_vector", "exp1_bm25_ast", "exp1_hybrid", "exp2", "exp3"):
        cfg = runner.evaluation_config(name, settings, live=True)
        router = ModelRouter(settings, cfg, client=object())
        assert router.select_model("locate") == (
            settings.strong_model if name == "exp2" else settings.fast_model
        )
        assert router.select_model("patch") == (
            settings.strong_model if name in ("exp2", "exp3") else settings.fast_model
        )
        assert cfg.max_cost_cny_budget == {"exp0": 0.1, "exp2": 1.3}.get(name, 1.5)
        assert cfg.enable_verify_loop == (name in ("exp2", "exp3"))
    assert (
        runner.evaluation_config("exp2", settings, live=False).uniform_model_override
        == "deepseek-reasoner"
    )


async def test_batch_reservation_checks_all_cases_before_live_access(tmp_path, monkeypatch):
    case_ids = [c.instance_id for c in load_dataset("verified")[:2]]
    settings = Settings(
        llm_api_key="mock",
        eval_preset_budgets_cny={"exp0": 0.1, "exp2": 1.3},
        eval_total_budget_cny=2.79,
    )

    def stop(cases, mode):
        raise RuntimeError("reached image preflight")

    monkeypatch.setattr(runner, "select_images", stop)

    async def run():
        await runner.run_evaluation(
            dataset="verified",
            live=True,
            instance_ids=case_ids,
            settings=settings,
            presets=["exp0", "exp2"],
            output_dir=tmp_path,
        )

    with pytest.raises(ValueError, match="exceeds batch limit"):
        await run()
    settings.eval_total_budget_cny = 2.8
    with pytest.raises(RuntimeError, match="reached image preflight"):
        await run()
    assert not list(tmp_path.iterdir())


def test_verified_snapshot_and_localization_metric():
    cases = load_dataset("verified")
    assert Counter(c.repo for c in cases) == {
        "pallets/flask": 1,
        "psf/requests": 1,
        "pytest-dev/pytest": 7,
        "sympy/sympy": 15,
    }
    assert sum(len(c.fail_to_pass) for c in cases) == 34
    assert sum(len(c.pass_to_pass) for c in cases) == 794
    assert all(c.image and len(c.base_commit) == 40 and len(c.test_files) == 1 for c in cases)
    assert all(not c.files and c.test_patch.startswith("diff --git") for c in cases)
    assert load_dataset("verified", ["pallets__flask-5014"]) == cases[:1]
    with pytest.raises(ValueError, match="Unknown instance"):
        load_dataset("verified", ["nonexistent"])
    assert runner.recall_at_5(["a", "a", "b", "c", "d", "e"], ["a", "e"]) == 0.5


@pytest.mark.parametrize(
    ("instance_id", "public", "obsolete"),
    [
        ("sympy__sympy-23950", "test_binary_symbols", "test_as_set"),
        ("pytest-dev__pytest-5840", "test_no_conftest", "test_setinitial_conftest_subdirs"),
    ],
)
def test_in_loop_regression_only_runs_public_pass_to_pass(tmp_path, instance_id, public, obsolete):
    case = load_dataset("verified", [instance_id])[0]
    module = tmp_path / case.test_files[0]
    module.parent.mkdir(parents=True)
    module.write_text(f"def {public}(): pass\ndef {obsolete}(): pass\n")
    args = shlex.split(runner.regression_command(case, tmp_path))
    assert ("pytester" in args) == (case.repo == "pytest-dev/pytest")
    selected = args[args.index("addopts=") + 1 :]
    assert f"{case.test_files[0]}::{public}" in selected
    assert not set(selected).intersection(case.fail_to_pass)
    assert all(
        "test_as_set" not in node and "test_conftest_uppercase" not in node for node in selected
    )
    if instance_id == "pytest-dev__pytest-5840":
        # The very same function has other parameter values that are regression cases.
        assert f"{case.test_files[0]}::{obsolete}[whatever]" in selected


async def test_concurrent_real_micro_graph_and_judge(tmp_path, monkeypatch):
    settings = Settings(
        data_dir=tmp_path / "data", llm_api_key="unused", otlp_endpoint="http://offline.invalid"
    )
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")

    def forbidden(*args, **kwargs):
        pytest.fail("Offline evaluation must not access Docker, providers, or OTLP")

    monkeypatch.setattr(runner, "select_images", forbidden)
    monkeypatch.setattr("repo_healer.llm.router.AsyncOpenAI", forbidden)
    monkeypatch.setattr("repo_healer.observability.otlp_exporter.export_spans", forbidden)
    real_run = runner.RepairEngine.run
    active = peak = 0
    roots = set()
    overlapping = asyncio.Event()

    async def track(self, source, issue, **kwargs):
        nonlocal active, peak
        assert not self.settings.llm_api_key and not self.settings.otlp_endpoint
        assert kwargs["config"].enable_hitl is False
        assert not list(source.rglob("*acceptance*"))
        assert not (source / "_rh_probe.py").exists()
        assert source not in roots
        roots.add(source)
        active += 1
        peak = max(peak, active)
        try:
            if active == 2:
                overlapping.set()
            await asyncio.wait_for(overlapping.wait(), timeout=30)
            return await real_run(self, source, issue, **kwargs)
        finally:
            active -= 1

    monkeypatch.setattr(runner.RepairEngine, "run", track)
    report = await runner.run_evaluation(
        presets=["exp0", "exp3"],
        workers=2,
        settings=settings,
        output_dir=tmp_path,
    )
    rows = _read(report.with_name("results.jsonl"))
    assert len(roots) == len(rows) == len({r["run_id"] for r in rows}) == 6
    assert peak == 2 and active == 0
    assert not any(p.exists() for p in roots)
    markdown = report.read_text(encoding="utf-8")
    assert all(f"| {preset} | 3 | 100.00% | 100.00% |" in markdown for preset in ("exp0", "exp3"))
    assert all(reason in markdown for reason in BADCASES)
    for name in ("exp0", "exp3"):
        predictions = _read(report.with_name(f"predictions-{name}.jsonl"))
        assert len(predictions) == 3
        assert all(p["model_patch"].startswith("diff --git ") for p in predictions)
    async with TraceStore(settings.trace_db_path) as store:
        for row in rows:
            uid = row["run_id"]
            assert row["pass_at_1"] and row["baseline_ok"] and row["badcase"] is None
            assert row["total_tokens"] == row["prompt_tokens"] + row["completion_tokens"] > 0
            assert row["cost_cny"] > 0 and row["latency_sec"] > 0
            assert bool(row["cache_hit_tokens"]) == (row["preset"] == "exp3")
            assert row["agent_status"] == ("patched" if row["preset"] == "exp0" else "succeeded")
            run = await store.get_run(uid)
            assert run["status"] == "succeeded" and run["summary"] == row
            assert not run["config"]["enable_hitl"]
            spans = await store.get_spans(uid)
            (root,) = [s for s in spans if not s["parent_span_id"]]
            assert root["name"] == "eval.run"
            assert {s["name"] for s in spans if s["parent_span_id"] == root["span_id"]} == {
                "eval.baseline",
                "repair.run",
                "eval.grade",
            }
            finished = [e for e in await store.get_events(uid) if e["type"] == "finished"]
            assert len(finished) == 1 and finished[0]["pass_at_1"]
            assert not (settings.data_dir / "runs" / uid / "workspace").exists()


async def test_all_six_badcases_and_partial_progress(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path / "data")
    cases = load_dataset("micro")
    presets = ["exp0", "exp3"]
    failure = dict(
        zip(
            [(p, c.problem_statement) for p in presets for c in cases],
            BADCASES,
            strict=True,
        )
    )

    async def fake_grade(*args, patch=None, **kwargs):
        if patch is not None:
            raise GradeFailure("regression_broken", "changed a known passing test")

    async def fail(self, source, issue, *, config, **kwargs):
        preset = "exp3" if config.enable_verify_loop else "exp0"
        category = failure[(preset, issue)]
        if category == "timeout":
            async with TraceStore(settings.trace_db_path) as store:
                async with store.span(kwargs["run_id"], "mcp.hybrid_search") as span:
                    span.attributes["candidates"] = ["paging.py"]
                async with store.span(kwargs["run_id"], "llm.complete") as span:
                    span.attributes.update(
                        model="deepseek-chat",
                        prompt_tokens=10,
                        completion_tokens=2,
                        cache_hit_tokens=4,
                        cost_cny=0.001,
                    )
            await asyncio.sleep(10)
        if category == "regression_broken":
            return {"status": "succeeded", "patch_diff": "bad patch"}
        return {"status": "failed", "failure_reason": category, "phase": "patch", "error": "failed"}

    monkeypatch.setattr(runner, "grade", fake_grade)
    monkeypatch.setattr(runner.RepairEngine, "run", fail)
    report = await runner.run_evaluation(
        presets=presets,
        workers=4,
        settings=settings,
        output_dir=tmp_path,
        timeout_sec=1,
    )
    rows = _read(report.with_name("results.jsonl"))
    assert Counter(r["badcase"] for r in rows) == Counter(BADCASES)
    assert all(not r["pass_at_1"] for r in rows)
    timed_out = next(r for r in rows if r["badcase"] == "timeout")
    assert timed_out["recall_at_5"] == 1 and timed_out["total_tokens"] == 12
    assert timed_out["cache_hit_rate"] == 0.4 and timed_out["cost_cny"] == 0.001
    assert timed_out["model_calls"] == {"deepseek-chat": 1}
    async with TraceStore(settings.trace_db_path) as store:
        assert all(r["status"] == "failed" for r in await store.list_runs())
    assert "| `timeout` | 0 | 1 |" in report.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"workers": 1},
        {"workers": 5},
        {"timeout_sec": 0},
        {"presets": ["exp0", "exp0"]},
        {"presets": ["unknown"]},
        {"image_mode": "pull"},
        {"dataset": "verified"},
        {"live": True},
        {"dataset": "verified", "live": True},
    ],
)
async def test_validation_before_model_or_image_access(tmp_path, kwargs):
    with pytest.raises(ValueError):
        await runner.run_evaluation(
            settings=Settings(data_dir=tmp_path, llm_api_key=""), output_dir=tmp_path, **kwargs
        )
    assert not list(tmp_path.iterdir())


async def test_baseline_failure_prevents_any_repair(tmp_path, monkeypatch):
    async def bad_environment(*args, **kwargs):
        raise GradeFailure("repro_failed", "test did not fail")

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected model access")

    monkeypatch.setattr(runner, "grade", bad_environment)
    monkeypatch.setattr(runner, "make_client", forbidden)
    report = await runner.run_evaluation(
        settings=Settings(data_dir=tmp_path / "data"),
        output_dir=tmp_path,
        instance_ids=["micro__cart-1"],
    )
    (row,) = _read(report.with_name("results.jsonl"))
    assert row["badcase"] == "repro_failed" and not row["baseline_ok"]
    assert row["cost_cny"] == row["total_tokens"] == 0


async def test_verified_official_contract_with_injected_image_and_model(tmp_path, monkeypatch):
    case = load_dataset("verified", ["sympy__sympy-23950"])[0]
    calls = []

    def select(cases, mode):
        assert cases == [case] and mode == "official"
        return {case.instance_id: case.image}

    async def export(selected, source, image, settings):
        assert selected == case and image == case.image
        path = source / case.test_files[0]
        path.parent.mkdir(parents=True)
        path.write_text("def test_binary_symbols(): pass\n")

    async def judge(selected, source, target, config, factory, *, patch=None):
        assert selected.test_patch == case.test_patch and not config.enable_hitl
        sandbox = factory(target, config)
        assert sandbox.image == case.image and sandbox.network_disabled
        calls.append("before" if patch is None else "after")

    async def repair(self, source, issue, *, backend, regression_command, **kwargs):
        assert backend == "docker" and issue == case.problem_statement
        assert kwargs["config"].max_cost_cny_budget == 2.96
        assert (
            "test_binary_symbols" in regression_command and "test_as_set" not in regression_command
        )
        assert self.sandbox_factory(source, kwargs["config"]).image == case.image
        calls.append("repair")
        return {
            "status": "succeeded",
            "patch_diff": "mock patch",
            "initial_candidates": case.gold_files,
        }

    monkeypatch.setattr(runner, "select_images", select)
    monkeypatch.setattr(runner, "materialize", export)
    monkeypatch.setattr(runner, "grade", judge)
    monkeypatch.setattr(runner.RepairEngine, "run", repair)
    report = await runner.run_evaluation(
        dataset="verified",
        image_mode="official",
        live=True,
        instance_ids=[case.instance_id],
        settings=Settings(
            data_dir=tmp_path / "data", llm_api_key="mock", otlp_endpoint="", eval_max_cost_cny=2.96
        ),
        output_dir=tmp_path,
    )
    (row,) = _read(report.with_name("results.jsonl"))
    assert calls == ["before", "repair", "after"]
    assert row["pass_at_1"] and row["image"] == case.image and row["recall_at_5"] == 1
