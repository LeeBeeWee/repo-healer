"""Bounded, isolated and independently scored ablation runs."""

from __future__ import annotations

import ast
import asyncio
import json
import shlex
import subprocess
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any, get_args
from uuid import uuid4

from repo_healer.config import ExperimentConfig, PresetName, Settings
from repo_healer.eval.dataset import DatasetName, EvalCase, load_dataset
from repo_healer.eval.grading import GradeFailure, grade, pytest_options
from repo_healer.eval.images import ImageMode, materialize, sandbox_for, select_images
from repo_healer.eval.offline import OfflineEmbedder, make_client
from repo_healer.eval.report import BADCASES, render_report
from repo_healer.graph import RepairEngine
from repo_healer.graph.workspace import discard
from repo_healer.observability import TraceStore
from repo_healer.retrieval import FastEmbedder

_METRICS = (
    "steps",
    "total_tokens",
    "prompt_tokens",
    "completion_tokens",
    "cache_hit_tokens",
    "cache_hit_rate",
    "cost_cny",
    "patch_retries",
)


def recall_at_5(candidates: list[str], gold_files: list[str]) -> float:
    gold = set(gold_files)
    return len(gold.intersection(candidates[:5])) / len(gold)


def classify_failure(reason: str, phase: str) -> str:
    if reason in BADCASES:
        return reason
    return {
        "locate": "localization_miss",
        "reproduce": "repro_failed",
        "patch": "patch_apply_error",
        "verify": "regression_broken",
        "reflect": "regression_broken",
    }.get(phase, "repro_failed")


def regression_command(case: EvalCase, source: Path) -> str:
    """Old F2P assertions can contradict the fix. Select only already-public P2P tests."""
    public = {}
    for module in case.test_files:
        path = source / module
        if path.is_file():
            public[module] = {
                node.name
                for node in ast.walk(ast.parse(path.read_bytes()))
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    nodes = []
    for test in case.pass_to_pass:
        node = test if ".py::" in test else f"{case.test_files[0]}::{test}"
        module, _, name = node.partition("::")
        function = name.split("[", 1)[0].split("::")[-1]
        if function in public.get(module, set()):
            nodes.append(node)
    if not nodes:
        raise GradeFailure("repro_failed", "No existing regression tests in the base checkout")
    return f"python -B -m pytest -q {pytest_options(case)} " + shlex.join(nodes)


def evaluation_config(preset: PresetName, settings: Settings, *, live: bool) -> ExperimentConfig:
    cfg = ExperimentConfig.preset(preset)
    cfg.enable_hitl = False
    if live and not cfg.enable_model_routing:
        # Pin the model tier for each arm, using this provider's configured model IDs.
        cfg.uniform_model_override = (
            settings.strong_model if preset == "exp2" else settings.fast_model
        )
    for limit in (settings.eval_max_cost_cny, settings.eval_preset_budgets_cny.get(preset)):
        if limit is not None:
            cfg.max_cost_cny_budget = min(cfg.max_cost_cny_budget, limit)
    return cfg


async def _attempt(
    case: EvalCase,
    preset: PresetName,
    image: str,
    settings: Settings,
    store: TraceStore,
    timeout_sec: int,
) -> tuple[dict, str]:
    uid = uuid4().hex
    cfg = evaluation_config(preset, settings, live=bool(image))
    backend = "docker" if image else "local"
    factory = partial(sandbox_for, image=image, settings=settings)
    row: dict[str, Any] = {
        "run_id": uid,
        "dataset": "verified" if image else "micro",
        "preset": preset,
        "budget_cny": cfg.max_cost_cny_budget,
        "instance_id": case.instance_id,
        "repo": case.repo,
        "base_commit": case.base_commit,
        "image": image,
        "baseline_ok": False,
        "pass_at_1": False,
        "badcase": None,
        "error": "",
        "stage": "baseline",
        "fail_to_pass": len(case.fail_to_pass),
        "pass_to_pass": len(case.pass_to_pass),
    }
    await store.start_run(
        uid,
        repo_path=case.repo,
        issue=case.problem_statement,
        config=cfg.model_dump(),
        backend=backend,
    )
    state: dict[str, Any] = {}
    patch = ""
    started = time.perf_counter()
    async with store.span(
        uid, "eval.run", attributes={"instance_id": case.instance_id, "preset": preset}
    ) as root:
        workspace = Path(tempfile.mkdtemp(prefix="rh-"))
        source = workspace / "base"
        try:
            async with asyncio.timeout(timeout_sec):
                async with store.span(uid, "eval.baseline", parent_span_id=root.span_id):
                    await materialize(case, source, image, settings)
                    await grade(case, source, workspace / "before", cfg, factory)
                    row["baseline_ok"] = True

                row["stage"] = "repair"
                engine = RepairEngine(
                    settings,
                    client=None if image else make_client(case.instance_id),
                    # Bound peak ONNX memory and avoid oversubscribing concurrent workers.
                    embedder=FastEmbedder(settings.embedding_model_name, batch_size=16, threads=3)
                    if image
                    else OfflineEmbedder(),
                    sandbox_factory=factory,
                    parent_span_id=root.span_id,
                )
                regression = (
                    regression_command(case, source) if image and cfg.enable_verify_loop else None
                )
                state = await engine.run(
                    source,
                    case.problem_statement,
                    config=cfg,
                    backend=backend,
                    regression_command=regression,
                    run_id=uid,
                )
                if state["status"] not in ("patched", "succeeded"):
                    raise GradeFailure(
                        classify_failure(state["failure_reason"], state["phase"]), state["error"]
                    )
                patch = state["patch_diff"]
                row["stage"] = "grade"
                async with store.span(uid, "eval.grade", parent_span_id=root.span_id):
                    await grade(case, source, workspace / "after", cfg, factory, patch=patch)
                row["pass_at_1"] = True
        except GradeFailure as exc:
            row.update(badcase=exc.category, error=str(exc)[:1000])
        except (TimeoutError, subprocess.TimeoutExpired):
            row.update(badcase="timeout", error=f"Timeout during {row['stage']}")
        except Exception as exc:
            # Keep the rest of the batch running. Don't persist credentials from SDK exceptions.
            category = "regression_broken" if row["stage"] == "grade" else "repro_failed"
            row.update(badcase=category, error=type(exc).__name__, infrastructure_error=True)
        finally:
            await asyncio.to_thread(discard, workspace)

        if not state and row["stage"] == "repair":
            # A cancelled graph may have already consumed model tokens.
            spans = await store.get_spans(uid)
            calls = [s for s in spans if s["name"] == "llm.complete"]
            for metric in ("prompt_tokens", "completion_tokens", "cache_hit_tokens", "cost_cny"):
                state[metric] = sum(s[metric] or 0 for s in calls)
            state["total_tokens"] = state["prompt_tokens"] + state["completion_tokens"]
            state["cache_hit_rate"] = state["cache_hit_tokens"] / max(state["prompt_tokens"], 1)
            state["steps"] = max((s["attributes"].get("steps", 0) for s in spans), default=0)
            state["model_calls"] = dict(Counter(s["model"] for s in calls if s["model"]))
            for span in spans:
                if span["name"] == "mcp.hybrid_search":
                    state["initial_candidates"] = span["attributes"].get("candidates", [])
                    break

        candidates = state.get("initial_candidates", [])[:5]
        row.update({key: state.get(key, 0) for key in _METRICS})
        row.update(
            initial_candidates=candidates,
            recall_at_5=recall_at_5(candidates, case.gold_files),
            latency_sec=round(time.perf_counter() - started, 4),
            agent_status=state.get("status"),
            model_calls=state.get("model_calls", {}),
            failure_reason=state.get("failure_reason") or row["badcase"] or "",
        )
        root.attributes.update(pass_at_1=row["pass_at_1"], recall_at_5=row["recall_at_5"])
        if not row["pass_at_1"]:
            root.status = "ERROR"
            root.add_event("failure", {"badcase": row["badcase"], "stage": row["stage"]})
    status = "succeeded" if row["pass_at_1"] else "failed"
    await store.append_event({"type": "finished", "status": status, "patch_diff": patch, **row})
    await store.update_run(uid, status=status, summary=row)
    return row, patch


async def run_evaluation(
    *,
    dataset: DatasetName = "micro",
    presets: list[PresetName] | None = None,
    workers: int = 2,
    output_dir: Path = Path("eval_outputs"),
    instance_ids: list[str] | None = None,
    image_mode: ImageMode = "auto",
    timeout_sec: int = 900,
    live: bool = False,
    settings: Settings | None = None,
) -> Path:
    """Write one durable result per trajectory and return the generated Markdown path."""
    if not 2 <= workers <= 4 or timeout_sec <= 0:
        raise ValueError("Use 2 to 4 workers and a positive timeout")
    if image_mode not in get_args(ImageMode):
        raise ValueError(f"Unknown image mode: {image_mode}")
    presets = presets or ["exp3"]
    if len(set(presets)) != len(presets) or set(presets) - set(get_args(PresetName)):
        raise ValueError("Select distinct, known experiment presets")
    cases = load_dataset(dataset, instance_ids)
    if live != (dataset == "verified"):
        raise ValueError("Use --live only together with --dataset verified")
    settings = settings or Settings()
    images = {}
    if live:
        # Reserve each trajectory's full cap before starting any concurrent paid work.
        if settings.eval_total_budget_cny is not None:
            reserved = len(cases) * sum(
                Decimal(str(evaluation_config(name, settings, live=True).max_cost_cny_budget))
                for name in presets
            )
            if reserved > Decimal(str(settings.eval_total_budget_cny)):
                raise ValueError(
                    f"Reserved {reserved} CNY exceeds batch limit {settings.eval_total_budget_cny} CNY"
                )
        if not settings.llm_api_key.strip():
            raise ValueError("Set REPO_HEALER_LLM_API_KEY for live evaluation")
        images = await asyncio.to_thread(select_images, cases, image_mode)
    else:
        settings = settings.model_copy(update={"llm_api_key": "", "otlp_endpoint": ""})

    batch = f"{dataset}-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    folder = Path(output_dir) / batch
    folder.mkdir(parents=True, exist_ok=False)
    slots = asyncio.Semaphore(workers)
    async with TraceStore(settings.trace_db_path, otlp_endpoint=settings.otlp_endpoint) as store:

        async def worker(case: EvalCase, preset: PresetName) -> dict:
            async with slots:
                row, patch = await _attempt(
                    case,
                    preset,
                    images[case.instance_id] if live else "",
                    settings,
                    store,
                    timeout_sec,
                )
                prediction = {
                    "instance_id": case.instance_id,
                    "model_name_or_path": f"repo-healer-{preset}",
                    "model_patch": patch,
                }
                # Each append is one synchronous write on this event loop, closed before yielding.
                for name, record in (("results", row), (f"predictions-{preset}", prediction)):
                    with (folder / f"{name}.jsonl").open(
                        "a", encoding="utf-8", newline="\n"
                    ) as out:
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                return row

        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(worker(case, preset)) for preset in presets for case in cases
            ]
    report = folder / "report.md"
    report.write_text(render_report([task.result() for task in tasks]), encoding="utf-8")
    return report
