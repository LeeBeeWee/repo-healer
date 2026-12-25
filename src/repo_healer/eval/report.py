"""Render a README-ready summary from individual evaluation trajectories."""

from collections import Counter
from statistics import fmean

BADCASES = (
    "localization_miss",
    "repro_failed",
    "patch_apply_error",
    "regression_broken",
    "budget_exceeded",
    "timeout",
)


def _metrics(label: str, cases: list[dict]) -> str:
    def mean(key: str) -> float:
        return fmean(case[key] for case in cases)

    prompts = sum(case["prompt_tokens"] for case in cases)
    hits = sum(case["cache_hit_tokens"] for case in cases)
    cache_rate = hits / prompts if prompts else 0.0
    return (
        f"| {label} | {len(cases)} | {mean('pass_at_1'):.2%} | {mean('recall_at_5'):.2%} "
        f"| {mean('steps'):.2f} | {mean('total_tokens'):.1f} | {cache_rate:.2%} "
        f"| {mean('cost_cny'):.6f} | {mean('latency_sec'):.2f} |"
    )


def render_report(rows: list[dict]) -> str:
    """Group in first-seen order and keep synthetic and Verified scores separate."""
    lines = ["## RepoHealer 消融对比", ""]
    if not rows:
        return "\n".join([*lines, "暂无评测结果。", ""])

    datasets = {row["dataset"] for row in rows}
    if "micro" in datasets:
        lines.append(
            "- micro 使用脚本模拟模型。Token、缓存和成本均为模拟值，实际 API 费用为 0 元。"
        )
    if "verified" in datasets:
        lines.append(
            "- 独立验收 SWE-bench Verified 子集时，FAIL_TO_PASS 须从失败转为通过，PASS_TO_PASS 须保持通过。"
            "结果仅供本地对比，不代表官方排行榜成绩。"
        )

    groups: dict[str, list[dict]] = {}
    for row in rows:
        label = row["preset"]
        if len(datasets) > 1:
            label = f"{row['dataset']} / {label}"
        groups.setdefault(label, []).append(row)

    lines.extend(
        [
            "",
            "| 预设 | 题数 | Pass@1 | Localization Recall@5 | 平均步数 | 平均 Token "
            "| DeepSeek 缓存命中率 | 平均成本（元） | 平均延迟（秒） |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *(_metrics(label, cases) for label, cases in groups.items()),
            "",
            "| 失败归因（题数） | " + " | ".join(groups) + " |",
            "| --- |" + " ---: |" * len(groups),
        ]
    )
    counts = [Counter(case["badcase"] for case in cases) for cases in groups.values()]
    for reason in BADCASES:
        lines.append(f"| `{reason}` | " + " | ".join(str(c[reason]) for c in counts) + " |")

    lines.extend(
        [
            "",
            "- Pass@1 为通过独立验收的题数占比。每题只运行一次修复流程，流程内可按预设重试。",
            "- Recall@5 计算首次 Locate 前五个候选文件对参考修复文件的覆盖率，再按题等权平均。",
            "- 缓存命中率为命中 Token 总数除以 Prompt Token 总数。无输入时记为 0%。",
            "- 延迟包含工作区准备、基线测试、修复和独立验收，不含排队时间。",
            "",
        ]
    )
    return "\n".join(lines)
