"""Context Engineering: token budgeting, smart head/tail truncation, and Prefix Cache layout."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def estimate_tokens(text: str) -> int:
    """Fast, offline token estimator tuned for code + English + CJK prose."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    # Code/ASCII averages ~3.8-4 chars/token; CJK averages ~1.5 chars/token.
    est = int(ascii_chars / 3.8 + non_ascii_chars / 1.5)
    return max(1, est)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate total tokens across OpenAI-format chat messages."""
    total = 0
    for msg in messages:
        total += 4  # message framing overhead
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_tokens(content)
        elif content is not None:
            total += estimate_tokens(json.dumps(content, ensure_ascii=False))
        if msg.get("reasoning_content"):
            total += estimate_tokens(msg["reasoning_content"])
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            total += estimate_tokens(json.dumps(tool_calls, ensure_ascii=False))
    return total


def truncate_tool_output(
    output: str,
    max_chars: int = 4000,
    head_ratio: float = 0.4,
) -> str:
    """Preserve head (command/context) and tail (tracebacks/assertions), collapsing noisy middle."""
    if max_chars <= 0 or len(output) <= max_chars:
        return output

    head_ratio = min(max(head_ratio, 0.1), 0.9)
    if max_chars < 184:
        marker = "...[truncated]..." if max_chars >= 24 else ""
        usable = max_chars - len(marker)
        head_len = int(usable * head_ratio)
        return output[:head_len] + marker + output[-(usable - head_len):]
    # Reserve space for the marker banner.
    marker_budget = 120
    usable = max(64, max_chars - marker_budget)
    head_len = int(usable * head_ratio)
    tail_len = usable - head_len

    head = output[:head_len].rstrip("\n")
    tail = output[-tail_len:].lstrip("\n") if tail_len > 0 else ""
    omitted = output[head_len : len(output) - tail_len]
    omitted_chars = len(omitted)
    omitted_lines = omitted.count("\n")

    marker = (
        f"\n... [truncated {omitted_chars} chars / ~{omitted_lines} lines "
        f"for context budget] ...\n"
    )
    return f"{head}{marker}{tail}"


class ContextManager:
    """Manages prompt layout for DeepSeek Prefix Cache hits and hard token budgeting.

    When `enable_prefix_cache_layout=True`:
      - Index 0: immutable system prompt (static across all steps in a phase)
      - Index 1: pinned task anchor (issue statement + immutable RepoMap snapshot)
      - Index 2+: append-only dialogue / tool trace
      - On overflow, compacts ONLY middle turns while leaving [0, 1] byte-for-byte untouched,
        preserving KV prefix cache hits on DeepSeek / OpenAI-compatible backends.
    """

    def __init__(
        self,
        *,
        system_prompt: str,
        pinned_task_context: str,
        max_context_tokens: int = 24_000,
        tool_output_max_chars: int = 4000,
        enable_prefix_cache_layout: bool = True,
        initial_step: int = 0,
    ) -> None:
        self._system_prompt = system_prompt
        self._pinned_task_context = pinned_task_context
        self._max_context_tokens = max_context_tokens
        self._tool_output_max_chars = tool_output_max_chars
        self._enable_prefix_cache_layout = enable_prefix_cache_layout
        self._history: list[dict[str, Any]] = []
        self._step_counter = initial_step

    def add_user_message(self, content: str) -> None:
        self._history.append({"role": "user", "content": content})

    def add_assistant_message(
        self,
        content: str | None,
        tool_calls: list[dict[str, Any]] | None = None,
        *,
        reasoning_content: str = "",
    ) -> None:
        msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if tool_calls:
            msg["tool_calls"] = tool_calls
            if reasoning_content:
                # Same-turn tool continuation only. Never included in persisted state or logs.
                msg["reasoning_content"] = reasoning_content
        self._history.append(msg)

    def add_tool_result(self, tool_call_id: str, name: str, output: str) -> None:
        truncated = truncate_tool_output(output, max_chars=self._tool_output_max_chars)
        self._history.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": name,
                "content": truncated,
            }
        )

    def _build_prefix(self) -> list[dict[str, Any]]:
        if self._enable_prefix_cache_layout:
            return [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": self._pinned_task_context},
            ]
        # Non-cached ablation layout: embeds changing step metadata inside system message.
        dynamic_system = (
            f"{self._system_prompt}\n\n"
            f"[Dynamic Runtime Metadata: step={self._step_counter}, "
            f"history_len={len(self._history)}]"
        )
        return [
            {"role": "system", "content": dynamic_system},
            {"role": "user", "content": self._pinned_task_context},
        ]

    def build_messages(self) -> list[dict[str, Any]]:
        """Assemble budget-checked messages ready to send to the LLM."""
        self._step_counter += 1
        prefix = self._build_prefix()
        messages = [*prefix, *self._history]

        if estimate_messages_tokens(messages) <= self._max_context_tokens:
            return messages

        return self._compact_history(prefix)

    def _compact_history(self, prefix: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Compact oldest mutable history turns while keeping prefix [0, 1] strictly immutable."""
        prefix_tokens = estimate_messages_tokens(prefix)
        available = max(1024, self._max_context_tokens - prefix_tokens)

        # Keep the most recent tail turns that fit, preserving assistant+tool pairs cleanly.
        kept_tail: list[dict[str, Any]] = []
        running_tokens = 0
        dropped_summaries: list[str] = []

        # Walk from newest to oldest and group assistant+following tool messages together.
        groups = self._group_turns(self._history)
        kept_groups: list[list[dict[str, Any]]] = []
        summary_reserve = 400

        for group in reversed(groups):
            g_tokens = estimate_messages_tokens(group)
            if running_tokens + g_tokens + summary_reserve <= available or not kept_groups:
                kept_groups.append(group)
                running_tokens += g_tokens
            else:
                dropped_summaries.append(self._summarize_group(group))

        kept_groups.reverse()
        for group in kept_groups:
            kept_tail.extend(group)

        if dropped_summaries:
            dropped_summaries.reverse()
            compaction_note = {
                "role": "user",
                "content": (
                    "[Context Compaction Summary — earlier steps omitted to stay within budget]\n"
                    + "\n".join(dropped_summaries)
                ),
            }
            return [*prefix, compaction_note, *kept_tail]

        return [*prefix, *kept_tail]

    @staticmethod
    def _group_turns(history: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Group assistant tool_call messages with their corresponding tool results."""
        groups: list[list[dict[str, Any]]] = []
        i = 0
        n = len(history)
        while i < n:
            msg = history[i]
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                group = [msg]
                i += 1
                while i < n and history[i].get("role") == "tool":
                    group.append(history[i])
                    i += 1
                groups.append(group)
            else:
                groups.append([msg])
                i += 1
        return groups

    @staticmethod
    def _summarize_group(group: list[dict[str, Any]]) -> str:
        first = group[0]
        role = first.get("role", "unknown")
        if role == "assistant" and first.get("tool_calls"):
            names = [
                tc.get("function", {}).get("name", "tool")
                for tc in first.get("tool_calls", [])
            ]
            return f"- Assistant invoked tools: {', '.join(names)} ({len(group) - 1} outputs)"
        snippet = str(first.get("content", "")).replace("\n", " ")[:120]
        return f"- {role}: {snippet}"

    def compute_prefix_hash(self, messages: list[dict[str, Any]]) -> str:
        """SHA-256 fingerprint of the prefix [0, 1] to verify KV cache prefix stability."""
        prefix_payload = json.dumps(messages[:2], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(prefix_payload.encode("utf-8")).hexdigest()[:16]
