"""Aggregation and attribution checks from synthetic per-instance records."""

from repo_healer.eval.report import BADCASES, render_report


def _row(preset, number, **overrides):
    return {
        "preset": preset,
        "dataset": "micro",
        "instance_id": f"task-{number}",
        "run_id": f"{preset}-{number}",
        "pass_at_1": True,
        "recall_at_5": 1.0,
        "steps": 3,
        "total_tokens": 120,
        "prompt_tokens": 100,
        "cache_hit_tokens": 90,
        "cost_cny": 0.001,
        "latency_sec": 0.5,
        "badcase": None,
        **overrides,
    }


def test_macro_metrics_include_failures_and_cache_rate_weights_prompt_tokens():
    rows = [
        _row("exp3", 1),
        _row("exp0", 1),
        _row(
            "exp3",
            2,
            pass_at_1=False,
            recall_at_5=1 / 3,
            steps=10,
            total_tokens=980,
            prompt_tokens=900,
            cache_hit_tokens=90,
            cost_cny=0.003,
            latency_sec=3.4,
            badcase="timeout",
        ),
    ]
    report = render_report(rows)
    # Hit rates of 90% and 10% represent 180 hits for 1,000 prompt tokens.
    exp3 = "| exp3 | 2 | 50.00% | 66.67% | 6.50 | 550.0 | 18.00% | 0.002000 | 1.95 |"
    exp0 = "| exp0 | 1 | 100.00% | 100.00% | 3.00 | 120.0 | 90.00% | 0.001000 | 0.50 |"
    assert report.index(exp3) < report.index(exp0)
    assert "| 失败归因（题数） | exp3 | exp0 |" in report
    assert "| `timeout` | 1 | 0 |" in report
    assert "实际 API 费用为 0 元" in report and "Verified" not in report


def test_badcase_counts_and_zero_usage():
    reasons = (
        "localization_miss",
        "repro_failed",
        "patch_apply_error",
        "regression_broken",
        "budget_exceeded",
        "timeout",
    )
    assert reasons == BADCASES
    rows = [
        _row(
            "exp2",
            number,
            pass_at_1=False,
            badcase=reason,
            steps=0,
            recall_at_5=0,
            prompt_tokens=0,
            cache_hit_tokens=0,
            total_tokens=0,
            cost_cny=0,
        )
        for number, reason in enumerate((*reasons, "timeout"))
    ]
    report = render_report(rows)
    assert "| exp2 | 7 | 0.00% | 0.00% | 0.00 | 0.0 | 0.00% | 0.000000 |" in report
    for reason in reasons:
        assert f"| `{reason}` | {2 if reason == 'timeout' else 1} |" in report


def test_mixed_datasets_keep_simulated_and_verified_scores_separate():
    verified = _row("exp2", 1, dataset="verified", pass_at_1=False, badcase="regression_broken")
    report = render_report([verified, _row("exp2", 2)])
    assert "| verified / exp2 | 1 | 0.00% |" in report
    assert "| micro / exp2 | 1 | 100.00% |" in report
    assert "| `regression_broken` | 1 | 0 |" in report
    official = render_report([verified])
    assert "FAIL_TO_PASS" in official and "PASS_TO_PASS" in official
    assert "官方排行榜" in official and "模拟值" not in official
    assert "暂无评测结果" in render_report([])
