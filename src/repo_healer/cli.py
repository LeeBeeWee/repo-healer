"""Command-line interface for repairs, human review, serving and evaluation."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal, get_args

import typer

from repo_healer.config import ExperimentConfig, PresetName, Settings
from repo_healer.graph import RepairEngine
from repo_healer.graph.state import AgentState, Backend, ReviewDecision

app = typer.Typer(
    name="repo-healer",
    help="Locate, patch and verify repository bugs in a separate workspace.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
    rich_markup_mode=None,
)


def _progress(event: dict[str, Any]) -> None:
    """Render progress without echoing raw model responses or tool arguments."""
    kind = event["type"]
    if kind == "phase":
        typer.echo(f"[{event['run_id']}] {event['phase']}", err=True)
    elif kind == "tool":
        code = event.get("sandbox_exit_code")
        suffix = f" (exit {code})" if code is not None else ""
        typer.echo(f"  {event['tool_name']}{suffix}", err=True)
    elif kind == "llm":
        typer.echo(f"  {event['model']} · {event['total_tokens']} tokens", err=True)


def _execute(operation: Callable[[RepairEngine], Coroutine[Any, Any, AgentState]]) -> None:
    try:
        settings = Settings()
        engine = RepairEngine(settings=settings, on_event=_progress)
        state = asyncio.run(operation(engine))
    except (ValueError, OSError, RuntimeError, LookupError) as exc:
        typer.echo(f"Repair error — {exc}", err=True)
        raise typer.Exit(1) from exc

    run_id, status = state["run_id"], state["status"]
    typer.echo(
        f"thread_id={run_id} status={status} steps={state['steps']} "
        f"tokens={state['total_tokens']} cache={state['cache_hit_rate']:.1%} "
        f"cost={state['cost_cny']:.6f} CNY"
    )
    if state["patch_diff"]:
        path = settings.data_dir / "runs" / run_id / "patch.diff"
        typer.echo(f"Patch saved to {path}")
        typer.echo(state["patch_diff"], color=False)
    if status == "paused":
        typer.echo(f"repo-healer resume {run_id} --decision approve")
        typer.echo('Or use --decision revise --feedback "..." or --decision abort.')
    elif status == "patched":
        typer.echo("Verification was disabled for this run.")
    elif status == "failed":
        typer.echo(f"{state['failure_reason']} — {state['error']}", err=True)
        raise typer.Exit(1)


@app.command()
def run(
    repo: Annotated[Path, typer.Option(exists=True, file_okay=False, resolve_path=True)],
    issue: Annotated[str, typer.Option(help="Describe the bug and expected behavior.")],
    preset: PresetName = "exp3",
    hitl: Annotated[bool, typer.Option("--hitl/--no-hitl", help="Pause for patch review.")] = False,
    backend: Annotated[Backend, typer.Option(help="Use local only for trusted code.")] = "docker",
    regression_command: Annotated[
        str | None, typer.Option(help="Override the regression command in the sandbox.")
    ] = None,
) -> None:
    """Run one repair. The source repository stays unchanged."""
    if not issue.strip():
        raise typer.BadParameter("Describe the bug.", param_hint="--issue")
    config = ExperimentConfig.preset(preset)
    config.enable_hitl = hitl
    _execute(
        lambda engine: engine.run(
            repo_path=repo,
            issue=issue,
            config=config,
            backend=backend,
            regression_command=regression_command,
        )
    )


@app.command()
def resume(
    thread_id: str,
    decision: Annotated[ReviewDecision, typer.Option()],
    feedback: Annotated[str, typer.Option(help="Required when requesting revisions.")] = "",
) -> None:
    """Resume a paused repair using the original data directory and SQLite checkpoint."""
    if decision == "revise" and not feedback.strip():
        raise typer.BadParameter("Provide revision instructions.", param_hint="--feedback")
    _execute(lambda engine: engine.resume(thread_id, decision=decision, feedback=feedback))


def _load_module(name: str) -> ModuleType:
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name not in {name, name.rpartition(".")[0]}:
            raise
        typer.echo(f"This installation does not include {name}.", err=True)
        raise typer.Exit(1) from exc


@app.command()
def serve(
    host: str = "127.0.0.1", port: Annotated[int, typer.Option(min=1, max=65535)] = 8000
) -> None:
    """Start the FastAPI service and Web UI."""
    import uvicorn

    api = _load_module("repo_healer.api.app")
    uvicorn.run(api.app, host=host, port=port)


@app.command("eval")
def evaluate(
    dataset: Literal["micro", "verified"] = "micro",
    preset: Annotated[list[str] | None, typer.Option(help="Repeat to compare presets.")] = None,
    instance_id: Annotated[
        list[str] | None, typer.Option(help="Select a case. Repeat to select multiple cases.")
    ] = None,
    workers: Annotated[int, typer.Option(min=2, max=4)] = 2,
    output_dir: Path = Path("eval_outputs"),
    image_mode: Annotated[
        Literal["auto", "official", "fallback"],
        typer.Option(help="Select installed Verified images. No images will be downloaded."),
    ] = "auto",
    timeout_sec: Annotated[int, typer.Option(min=1, help="Time limit per case in seconds.")] = 900,
    live: Annotated[
        bool, typer.Option("--live", help="Enable billable model calls for Verified only.")
    ] = False,
) -> None:
    """Run the offline micro benchmark or evaluate Verified with --live."""
    for name in preset or []:
        if name not in get_args(PresetName):
            raise typer.BadParameter(f"Unknown preset {name!r}.", param_hint="--preset")
    if live != (dataset == "verified"):
        raise typer.BadParameter(
            "Use --live only together with --dataset verified.", param_hint="--live"
        )
    runner = _load_module("repo_healer.eval.runner")
    try:
        report = asyncio.run(
            runner.run_evaluation(
                dataset=dataset,
                presets=preset or ["exp3"],
                workers=workers,
                output_dir=output_dir,
                instance_ids=instance_id or None,
                image_mode=image_mode,
                timeout_sec=timeout_sec,
                live=live,
            )
        )
    except (ValueError, RuntimeError, OSError) as exc:
        typer.echo(f"Evaluation error — {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Report saved to {report}")


if __name__ == "__main__":
    app()
