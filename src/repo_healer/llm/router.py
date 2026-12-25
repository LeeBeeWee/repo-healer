"""Async OpenAI-compatible multi-model router with DeepSeek Prefix Cache & budget tracking."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Literal

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError
from pydantic import BaseModel, Field

from repo_healer.config import (
    DEFAULT_MODEL_PRICING,
    ExperimentConfig,
    ModelPricing,
    Settings,
)
from repo_healer.llm.context import estimate_messages_tokens, estimate_tokens

AgentPhase = Literal["locate", "reproduce", "patch", "reflect", "summarize"]


class BudgetExceededError(RuntimeError):
    """Raised when a run hits the configured token or CNY cost circuit breaker."""


class ToolCallItem(BaseModel):
    """Normalized tool call returned by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = "{}"


class TokenUsageRecord(BaseModel):
    """Per-call token, prefix-cache, latency, and cost telemetry."""

    model: str
    phase: AgentPhase
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    total_tokens: int = 0
    cost_cny: float = 0.0
    latency_ms: float = 0.0

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return round(self.cache_hit_tokens / self.prompt_tokens, 4)


class LLMResponse(BaseModel):
    """Normalized response across chat and reasoning models."""

    model: str
    phase: AgentPhase
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[ToolCallItem] = Field(default_factory=list)
    finish_reason: str = "stop"
    usage: TokenUsageRecord


class RunUsageAccumulator(BaseModel):
    """Cumulative token, cache, and cost metrics across a full agent run."""

    calls: list[TokenUsageRecord] = Field(default_factory=list)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self.calls)

    @property
    def total_completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self.calls)

    @property
    def total_cache_hit_tokens(self) -> int:
        return sum(c.cache_hit_tokens for c in self.calls)

    @property
    def total_tokens(self) -> int:
        return sum(c.total_tokens for c in self.calls)

    @property
    def total_cost_cny(self) -> float:
        return round(sum(c.cost_cny for c in self.calls), 6)

    @property
    def overall_cache_hit_rate(self) -> float:
        if self.total_prompt_tokens <= 0:
            return 0.0
        return round(self.total_cache_hit_tokens / self.total_prompt_tokens, 4)

    @property
    def model_call_distribution(self) -> dict[str, int]:
        dist: dict[str, int] = {}
        for c in self.calls:
            dist[c.model] = dist.get(c.model, 0) + 1
        return dist

    def record(self, usage: TokenUsageRecord) -> None:
        self.calls.append(usage)


class ModelRouter:
    """Routes LLM calls by agent phase, tracks DeepSeek Prefix Cache hits, and enforces budgets."""

    STRONG_PHASES: frozenset[AgentPhase] = frozenset({"patch", "reflect"})

    def __init__(
        self,
        settings: Settings,
        exp_config: ExperimentConfig,
        *,
        client: AsyncOpenAI | None = None,
        pricing_overrides: dict[str, ModelPricing] | None = None,
        max_api_retries: int = 3,
    ) -> None:
        self._settings = settings
        self._exp_config = exp_config
        self._pricing = {**DEFAULT_MODEL_PRICING, **(pricing_overrides or {})}
        self._max_api_retries = max_api_retries
        self._owns_client = client is None
        self.usage = RunUsageAccumulator()

        if client is not None:
            self._client = client
        else:
            api_key = settings.llm_api_key or "missing-api-key"
            self._client = AsyncOpenAI(
                api_key=api_key,
                base_url=settings.llm_base_url,
                timeout=120.0,
                max_retries=0,  # _call_with_retry owns retry limits.
            )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.close()

    def completion_limit(
        self,
        phase: AgentPhase,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> int:
        """Reserve prompt at cache-miss prices and bound generation before dispatch."""
        self.check_budget()
        model = self.select_model(phase, has_tools=bool(tools))
        pricing = self._pricing.get(model) or DEFAULT_MODEL_PRICING["deepseek-chat"]
        prompt = estimate_messages_tokens(messages)
        if tools:
            prompt += estimate_tokens(json.dumps(tools, ensure_ascii=False))
        # Reserve a conservative byte-level bound for billing. The context window
        # still uses the code-aware estimate, independent of the run-wide budget.
        reserve = len(json.dumps([messages, tools], ensure_ascii=False).encode("utf-8"))
        available = min(
            self._exp_config.max_token_budget - self.usage.total_tokens - reserve,
            self._exp_config.max_context_tokens - prompt,
        )
        if available <= 0:
            raise BudgetExceededError("Insufficient token or context budget for the prompt")
        remaining = (self._exp_config.max_cost_cny_budget - self.usage.total_cost_cny) * 1e6
        remaining -= reserve * pricing.input_cache_miss_cny_per_m
        if remaining < pricing.output_cny_per_m:
            raise BudgetExceededError("Insufficient cost budget for the next call")
        if pricing.output_cny_per_m:
            available = min(available, int(remaining / pricing.output_cny_per_m))
        return min(4096, available)

    def select_model(self, phase: AgentPhase, *, has_tools: bool = False) -> str:
        """Select fast vs strong model according to ExperimentConfig routing policy."""
        if self._exp_config.uniform_model_override:
            return self._exp_config.uniform_model_override

        if not self._exp_config.enable_model_routing:
            return self._settings.strong_model

        if phase in self.STRONG_PHASES:
            # DeepSeek chat handles iterative tool loops fastest; reasoner excels at patch synthesis.
            if has_tools and phase == "reflect":
                return self._settings.fast_model
            return self._settings.strong_model

        return self._settings.fast_model

    def check_budget(self) -> None:
        """Enforce hard token and CNY cost circuit breakers."""
        if self.usage.total_tokens >= self._exp_config.max_token_budget:
            raise BudgetExceededError(
                f"Token budget exceeded: {self.usage.total_tokens} >= "
                f"{self._exp_config.max_token_budget}"
            )
        if self.usage.total_cost_cny >= self._exp_config.max_cost_cny_budget:
            raise BudgetExceededError(
                f"Cost budget exceeded: ¥{self.usage.total_cost_cny:.4f} >= "
                f"¥{self._exp_config.max_cost_cny_budget:.4f}"
            )

    def compute_cost_cny(
        self,
        model: str,
        *,
        cache_hit_tokens: int,
        cache_miss_tokens: int,
        completion_tokens: int,
    ) -> float:
        pricing = self._pricing.get(model) or DEFAULT_MODEL_PRICING["deepseek-chat"]
        cost = (
            (cache_hit_tokens / 1_000_000) * pricing.input_cache_hit_cny_per_m
            + (cache_miss_tokens / 1_000_000) * pricing.input_cache_miss_cny_per_m
            + (completion_tokens / 1_000_000) * pricing.output_cny_per_m
        )
        return round(cost, 6)

    async def complete(
        self,
        *,
        phase: AgentPhase,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Execute an async chat completion with routing, retries, and cost/cache telemetry."""
        self.check_budget()
        if self._owns_client and not self._settings.llm_api_key.strip():
            raise ValueError("Missing REPO_HEALER_LLM_API_KEY")
        model = self.select_model(phase, has_tools=bool(tools))

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        # Use Flash as the fast non-thinking route and leave Pro in thinking mode.
        if model == "deepseek-flash":
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        if "reasoner" not in model and model != "deepseek-v4-pro":
            kwargs["temperature"] = temperature
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        raw_response = await self._call_with_retry(kwargs)
        latency_ms = raw_response["_latency_ms"]
        completion = raw_response["completion"]

        choice = completion.choices[0]
        message = choice.message
        content = message.content or ""
        reasoning_content = getattr(message, "reasoning_content", None) or ""

        parsed_tool_calls: list[ToolCallItem] = []
        for tc in getattr(message, "tool_calls", None) or []:
            raw_args = tc.function.arguments or "{}"
            try:
                args_dict = json.loads(raw_args)
                if not isinstance(args_dict, dict):
                    args_dict = {"_raw": args_dict}
            except json.JSONDecodeError:
                args_dict = {"_parse_error": raw_args}
            parsed_tool_calls.append(
                ToolCallItem(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args_dict,
                    raw_arguments=raw_args,
                )
            )

        usage_record = self._extract_usage(
            model=model,
            phase=phase,
            raw_usage=getattr(completion, "usage", None),
            latency_ms=latency_ms,
        )
        self.usage.record(usage_record)

        return LLMResponse(
            model=model,
            phase=phase,
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=parsed_tool_calls,
            finish_reason=choice.finish_reason or "stop",
            usage=usage_record,
        )

    async def _call_with_retry(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self._max_api_retries + 1):
            t0 = time.perf_counter()
            try:
                completion = await self._client.chat.completions.create(**kwargs)
                return {
                    "completion": completion,
                    "_latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_exc = exc
            except APIStatusError as exc:
                if exc.status_code < 500 and exc.status_code != 429:
                    raise
                last_exc = exc

            if attempt < self._max_api_retries:
                backoff = min(8.0, 0.5 * (2**attempt))
                await asyncio.sleep(backoff)

        assert last_exc is not None
        raise last_exc

    def _extract_usage(
        self,
        *,
        model: str,
        phase: AgentPhase,
        raw_usage: Any,
        latency_ms: float,
    ) -> TokenUsageRecord:
        if raw_usage is None:
            return TokenUsageRecord(model=model, phase=phase, latency_ms=latency_ms)

        prompt_tokens = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(raw_usage, "completion_tokens", 0) or 0)
        total_tokens = int(
            getattr(raw_usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
        )

        # Support both DeepSeek-specific fields and OpenAI prompt_tokens_details.cached_tokens.
        cache_hit = getattr(raw_usage, "prompt_cache_hit_tokens", None)
        cache_miss = getattr(raw_usage, "prompt_cache_miss_tokens", None)

        if cache_hit is None:
            details = getattr(raw_usage, "prompt_tokens_details", None)
            cache_hit = getattr(details, "cached_tokens", 0) if details is not None else 0
        cache_hit = int(cache_hit or 0)

        if cache_miss is None:
            cache_miss = max(0, prompt_tokens - cache_hit)
        else:
            cache_miss = int(cache_miss or 0)

        cost_cny = self.compute_cost_cny(
            model,
            cache_hit_tokens=cache_hit,
            cache_miss_tokens=cache_miss,
            completion_tokens=completion_tokens,
        )
        return TokenUsageRecord(
            model=model,
            phase=phase,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_hit_tokens=cache_hit,
            cache_miss_tokens=cache_miss,
            total_tokens=total_tokens,
            cost_cny=cost_cny,
            latency_ms=latency_ms,
        )
