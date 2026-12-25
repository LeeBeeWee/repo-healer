"""Check a paired Verified evidence file against the pinned cases, without API calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "src/repo_healer/eval/datasets/verified.jsonl"
METRICS = ("prompt_tokens", "completion_tokens", "cache_hit_tokens", "cost_cny")


def require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(f"Inconsistent evidence for {label}")


def check_usage(run: dict, rates: dict) -> None:
    uid, calls = run["run_id"], run["calls"]
    require(Counter(c["model"] for c in calls) == run["model_calls"], uid)
    for call in calls:
        hit = call["cache_hit_tokens"]
        miss = call["prompt_tokens"] - hit
        out = call["completion_tokens"]
        require(min(hit, miss, out) >= 0, uid)
        a, b, c = map(float, rates[call["model"]])
        cost = round(hit / 1e6 * a + miss / 1e6 * b + out / 1e6 * c, 6)
        require(Decimal(str(cost)) == call["cost_cny"], uid)
    for metric in METRICS:
        require(sum(c[metric] for c in calls) == run[metric], f"{uid} {metric}")
    require(run["total_tokens"] == run["prompt_tokens"] + run["completion_tokens"], uid)
    require(run["cost_cny"] <= run["budget_cny"], uid)


def check_run(run: dict, case: dict, baseline: dict) -> None:
    uid = run["run_id"]
    require(run["base_commit"] == case["base_commit"] and run["repo"] == case["repo"], uid)
    broken, kept = case["FAIL_TO_PASS"], case["PASS_TO_PASS"]
    expected = dict.fromkeys(kept, "passed") | dict.fromkeys(broken, "failed")
    require(run["baseline_ok"] and baseline == expected, f"{uid} baseline")
    require((run["fail_to_pass"], run["pass_to_pass"]) == (len(broken), len(kept)), uid)
    gold = set(case["gold_files"])
    recall = len(gold.intersection(run["initial_candidates"][:5])) / len(gold)
    require(float(run["recall_at_5"]) == recall, f"{uid} Recall@5")
    obs = run["candidate"]
    if obs is None:
        require(run["stage"] == "repair" and run["patch_sha256"] is None, uid)
    else:
        require(run["stage"] == "grade" and bool(run["patch_sha256"]), uid)
        require(run["replay_matches"] is True, f"{uid} replay")
        for nodes, key in [(broken, "fail_to_pass_passed"), (kept, "pass_to_pass_passed")]:
            require(sum(obs.get(n) == "passed" for n in nodes) == run[key], f"{uid} {key}")
    passed = obs == dict.fromkeys(expected, "passed") and run["badcase"] is None
    require(run["pass_at_1"] == passed == (run["category"] == "pass"), f"{uid} verdict")


def verify(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    manifest = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(manifest).hexdigest() == data["dataset_sha256"], "dataset")
    cases = {c["instance_id"]: c for c in map(json.loads, manifest.splitlines())}
    groups = data["summary"]
    runs = data["runs"]
    require(len(cases) == 24 and len(groups) == 2 and len(runs) == 48, "batch size")
    require(len({r["run_id"] for r in runs}) == len(runs), "duplicate runs")
    pairs = {(r["instance_id"], r["preset"]) for r in runs}
    require(pairs == {(cid, g) for cid in cases for g in groups}, "case coverage")
    for row in runs:
        cid = row["instance_id"]
        check_run(row, cases[cid], data["baselines"][cid])
        check_usage(row, data["peak_cny_per_million_hit_miss_output"])
    total = sum(r["cost_cny"] for r in runs)
    require(total == data["estimated_cost_cny"], "batch cost")
    cumulative = total + data["prior_cost_cny"]
    require(cumulative == data["cumulative_estimated_cny"] <= data["limit_cny"], "budget")
    for name, summary in groups.items():
        rows = [r for r in runs if r["preset"] == name]
        passed = sum(r["pass_at_1"] for r in rows)
        cost = sum(r["cost_cny"] for r in rows)
        recall = sum(float(r["recall_at_5"]) for r in rows) / len(rows)
        require(len(rows) == summary["n"] and passed == summary["passed"], name)
        require(float(summary["pass_at_1"]) == passed / len(rows), name)
        require(float(summary["recall_at_5"]) == recall and summary["total_cny"] == cost, name)
        print(f"{name}  {passed}/{len(rows)}  Recall@5 {recall:.2%}  CNY {cost:.6f}")
    print(f"Checked {len(runs)} runs. Batch CNY {total:.6f}, cumulative CNY {cumulative:.6f}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    verify(parser.parse_args().evidence)
