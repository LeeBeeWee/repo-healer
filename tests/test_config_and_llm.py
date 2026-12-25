"""Tests for ExperimentConfig presets, ContextManager prefix stability, and ModelRouter."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from repo_healer.config import ExperimentConfig, Settings
from repo_healer.llm.context import ContextManager, estimate_tokens, truncate_tool_output
from repo_healer.llm.router import BudgetExceededError, ModelRouter


def test_experiment_presets_cover_all_ablation_arms() -> None:
    exp0 = ExperimentConfig.preset("exp0")
    exp1_v = ExperimentConfig.preset("exp1_vector")
    exp1_ba = ExperimentConfig.preset("exp1_bm25_ast")
    exp1_h = ExperimentConfig.preset("exp1_hybrid")
    exp2 = ExperimentConfig.preset("exp2")
    exp3 = ExperimentConfig.preset("exp3")

    assert exp0.retrieval_mode == "keyword"
    assert exp0.enable_verify_loop is False
    assert exp1_v.retrieval_mode == "vector"
    assert exp1_ba.retrieval_mode == "bm25_ast"
    assert exp1_h.retrieval_mode == "hybrid_rrf"
    assert exp2.enable_verify_loop is True
    assert exp2.uniform_model_override == "deepseek-reasoner"
    assert exp3.enable_model_routing is True
    assert exp3.enable_prefix_cache_layout is True


def test_truncate_tool_output_preserves_head_and_traceback_tail() -> None:
    header = "=== pytest session starts ===\n"
    middle = ("noisy log line\n") * 500
    tail = "\nAssertionError: expected 42 == 41\nFAILED tests/test_calc.py::test_add"
    raw = header + middle + tail

    truncated = truncate_tool_output(raw, max_chars=500, head_ratio=0.4)
    assert len(truncated) <= 560
    assert "pytest session starts" in truncated
    assert "AssertionError: expected 42 == 41" in truncated
    assert "truncated" in truncated


def test_context_manager_keeps_prefix_hash_stable_across_turns_and_compaction() -> None:
    cm = ContextManager(
        system_prompt="You are RepoHealer.",
        pinned_task_context="Issue: fix divide by zero\nRepoMap: calc.py",
        max_context_tokens=1500,
        enable_prefix_cache_layout=True,
    )
    m1 = cm.build_messages()
    h1 = cm.compute_prefix_hash(m1)

    for i in range(15):
        cm.add_assistant_message(f"Step {i} checking " + ("x" * 200))
        cm.add_user_message(f"Observation {i}: " + ("y" * 200))

    m2 = cm.build_messages()
    h2 = cm.compute_prefix_hash(m2)

    assert h1 == h2
    assert m2[0] == m1[0]
    assert m2[1] == m1[1]
    assert any("Context Compaction Summary" in str(m.get("content", "")) for m in m2)


def test_context_manager_non_cached_ablation_changes_prefix_hash() -> None:
    cm = ContextManager(
        system_prompt="You are RepoHealer.",
        pinned_task_context="Issue: bug",
        enable_prefix_cache_layout=False,
    )
    h1 = cm.compute_prefix_hash(cm.build_messages())
    h2 = cm.compute_prefix_hash(cm.build_messages())
    assert h1 != h2
    assert estimate_tokens("hello world 你好世界") >= 5


def _make_fake_completion(
    content: str = "fixed",
    *,
    prompt_tokens: int = 10_000,
    cache_hit: int = 8_000,
    completion_tokens: int = 1_000,
    reasoning_content: str = "",
) -> SimpleNamespace:
    msg = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=None,
    )
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_cache_hit_tokens=cache_hit,
        prompt_cache_miss_tokens=prompt_tokens - cache_hit,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


async def test_flash_and_pro_use_peak_prices_and_bounded_generation() -> None:
    settings = Settings(fast_model="deepseek-flash", strong_model="deepseek-v4-pro")
    cfg = ExperimentConfig.preset("exp3")
    create = AsyncMock(return_value=_make_fake_completion())
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    router = ModelRouter(settings, cfg, client=client)
    messages = [{"role": "user", "content": "Test"}]
    fast = await router.complete(phase="locate", messages=messages)
    assert fast.usage.cost_cny == pytest.approx(0.01232)
    assert create.call_args.kwargs["extra_body"]["thinking"]["type"] == "disabled"
    strong = await router.complete(phase="patch", messages=messages)
    assert strong.usage.cost_cny == pytest.approx(0.0474)
    assert "temperature" not in create.call_args.kwargs
    cfg.max_cost_cny_budget = router.usage.total_cost_cny + 0.027
    assert 0 < router.completion_limit("patch", messages, tools=None) < 1000


async def test_model_router_phase_routing_cache_cost_and_budget_breaker() -> None:
    settings = Settings(llm_api_key="test-key")
    exp3 = ExperimentConfig.preset("exp3")
    exp3.max_token_budget = 20_000

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock(
                    return_value=_make_fake_completion(
                        content="located",
                        prompt_tokens=10_000,
                        cache_hit=8_000,
                        completion_tokens=1_000,
                        reasoning_content="step-by-step",
                    )
                )
            )
        )
    )

    router = ModelRouter(settings, exp3, client=fake_client)
    assert router.select_model("locate") == "deepseek-chat"
    assert router.select_model("patch") == "deepseek-reasoner"

    resp1 = await router.complete(
        phase="locate",
        messages=[{"role": "user", "content": "find bug"}],
    )
    assert resp1.model == "deepseek-chat"
    assert resp1.usage.cache_hit_tokens == 8_000
    assert resp1.usage.cache_hit_rate == pytest.approx(0.8)
    # 8000 hit * 0.2/1M + 2000 miss * 2.0/1M + 1000 out * 3.0/1M = 0.0016 + 0.004 + 0.003 = 0.0086
    assert resp1.usage.cost_cny == pytest.approx(0.0086)

    resp2 = await router.complete(
        phase="patch",
        messages=[{"role": "user", "content": "write patch"}],
    )
    assert resp2.model == "deepseek-reasoner"
    assert resp2.reasoning_content == "step-by-step"
    assert router.usage.total_tokens == 22_000

    # Third call must trip the hard token circuit breaker before calling the API.
    with pytest.raises(BudgetExceededError):
        await router.complete(
            phase="locate",
            messages=[{"role": "user", "content": "should fail"}],
        )
