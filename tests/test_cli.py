"""CLI validation, failure reporting and optional command dispatch, entirely offline."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from typer.testing import CliRunner

from repo_healer import cli

runner = CliRunner()


@pytest.mark.parametrize(
    "args",
    [
        ["run", "--repo", ".", "--issue", "bug", "--preset", "exp9"],
        ["run", "--repo", ".", "--issue", "bug", "--backend", "unknown"],
        ["run", "--repo", ".", "--issue", " "],
        ["resume", "abc", "--decision", "revise", "--feedback", " "],
        ["resume", "abc", "--decision", "invalid"],
        ["eval", "--workers", "1"],
        ["eval", "--workers", "5"],
        ["eval", "--preset", "exp9"],
        ["eval", "--dataset", "unknown"],
        ["eval", "--image-mode", "remote"],
        ["eval", "--timeout-sec", "0"],
        ["eval", "--live"],
        ["eval", "--dataset", "verified"],
    ],
)
def test_invalid_arguments_do_not_start_work(args: list[str]) -> None:
    with patch.object(cli, "RepairEngine") as engine, patch.object(cli, "_load_module") as load:
        result = runner.invoke(cli.app, args)
    assert result.exit_code == 2, result.output
    engine.assert_not_called()
    load.assert_not_called()


def test_cli_reports_progress_and_failed_run(tmp_path: Path) -> None:
    failure = dict(
        run_id="abc",
        status="failed",
        steps=6,
        total_tokens=300,
        cost_cny=0.001,
        cache_hit_rate=0.5,
        patch_diff="",
        failure_reason="budget_exceeded",
        error="Step limit",
    )
    with patch.object(cli, "RepairEngine") as engine:

        async def run(**kwargs):
            emit = engine.call_args.kwargs["on_event"]
            emit(dict(type="phase", run_id="abc", phase="locate"))
            emit(dict(type="llm", model="fast", total_tokens=300, content="private"))
            emit(dict(type="tool", tool_name="run_command", sandbox_exit_code=1))
            return failure

        engine.return_value.run = AsyncMock(side_effect=run)
        result = runner.invoke(cli.app, ["run", "--repo", str(tmp_path), "--issue", "bug"])
    assert result.exit_code == 1
    assert "budget_exceeded" in result.output and "Step limit" in result.output
    assert "cache=50.0%" in result.output and "0.001000 CNY" in result.output
    assert "locate" in result.output and "fast" in result.output
    assert "run_command (exit 1)" in result.output
    assert "private" not in result.output
    args = engine.return_value.run.await_args.kwargs
    assert args["backend"] == "docker"
    assert args["config"] == cli.ExperimentConfig.preset("exp3")


def test_resume_passes_feedback_and_handles_missing_checkpoint() -> None:
    with patch.object(cli, "RepairEngine") as engine:
        resume = AsyncMock(side_effect=ValueError("Unknown thread"))
        engine.return_value.resume = resume
        result = runner.invoke(
            cli.app, ["resume", "abc", "--decision", "revise", "--feedback", "Handle None"]
        )
    resume.assert_awaited_once_with("abc", decision="revise", feedback="Handle None")
    assert result.exit_code == 1 and "Unknown thread" in result.output


def test_serve_and_eval_dispatch_lazily() -> None:
    api = SimpleNamespace(app=Mock())
    evaluate = AsyncMock(return_value="report.md")
    modules = {
        "repo_healer.api.app": api,
        "repo_healer.eval.runner": SimpleNamespace(run_evaluation=evaluate),
    }
    with patch("uvicorn.run") as serve, patch.object(cli, "import_module", modules.__getitem__):
        assert runner.invoke(cli.app, ["serve", "--port", "9000"]).exit_code == 0
        result = runner.invoke(cli.app, ["eval", "--preset", "exp0", "--preset", "exp2"])
    serve.assert_called_once_with(api.app, host="127.0.0.1", port=9000)
    evaluate.assert_awaited_once_with(
        dataset="micro",
        presets=["exp0", "exp2"],
        workers=2,
        output_dir=Path("eval_outputs"),
        instance_ids=None,
        image_mode="auto",
        timeout_sec=900,
        live=False,
    )
    assert result.exit_code == 0 and "report.md" in result.output


@pytest.mark.parametrize("mode", ["official", "fallback"])
def test_verified_eval_forwards_explicit_options(tmp_path: Path, mode: str) -> None:
    cases = ["pallets__flask-5014", "psf__requests-1142"]
    report = tmp_path / "report.md"
    evaluate = AsyncMock(return_value=report)
    args = [
        "eval",
        "--dataset",
        "verified",
        "--live",
        "--instance-id",
        cases[0],
        "--instance-id",
        cases[1],
        "--workers",
        "4",
        "--image-mode",
        mode,
        "--timeout-sec",
        "150",
        "--output-dir",
        str(tmp_path),
    ]
    with patch.object(cli, "_load_module", return_value=SimpleNamespace(run_evaluation=evaluate)):
        result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert str(report) in result.output
    evaluate.assert_awaited_once_with(
        dataset="verified",
        presets=["exp3"],
        workers=4,
        output_dir=tmp_path,
        instance_ids=cases,
        image_mode=mode,
        timeout_sec=150,
        live=True,
    )


@pytest.mark.parametrize("exception", [ValueError, RuntimeError, OSError])
def test_eval_reports_runner_errors_without_traceback(exception: type[Exception]) -> None:
    evaluate = AsyncMock(side_effect=exception("Cannot start evaluation"))
    with patch.object(cli, "_load_module", return_value=SimpleNamespace(run_evaluation=evaluate)):
        result = runner.invoke(cli.app, ["eval"])
    assert result.exit_code == 1
    assert "Cannot start evaluation" in result.output
    assert "Traceback" not in result.output


def test_optional_command_identifies_unavailable_module() -> None:
    missing = ModuleNotFoundError(name="repo_healer.eval")
    with patch.object(cli, "import_module", side_effect=missing):
        result = runner.invoke(cli.app, ["eval"])
    assert result.exit_code == 1 and "repo_healer.eval.runner" in result.output
