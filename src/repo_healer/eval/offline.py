"""Scripted micro-benchmark provider. Never loads evaluation patches or reference paths."""

import json
import re
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from types import SimpleNamespace
from typing import Any

import numpy as np

from repo_healer.llm import estimate_tokens
from repo_healer.retrieval import code_tokenize


class OfflineEmbedder:
    """L2-normalized token counts in stable buckets, without model downloads."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), 512), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in code_tokenize(text):
                vectors[row, zlib.crc32(token.encode()) % vectors.shape[1]] += 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1)


@dataclass(frozen=True)
class _Script:
    symbol: str
    diagnosis: str
    assertion: str
    before: str
    after: str


_SCRIPTS = {
    "micro__cart-1": _Script(
        "line_total",
        "The coupon is multiplied by the quantity.",
        "line_total(250, 3, 100) == 650",
        "max(0, (unit_cents - discount_cents) * quantity)",
        "max(0, unit_cents * quantity - discount_cents)",
    ),
    "micro__labels-2": _Script(
        "strip_namespace",
        "Splitting at every colon drops nested fields.",
        'strip_namespace("team:camera:iso") == "camera:iso"',
        'label.split(":")[-1]',
        'label.split(":", 1)[-1]',
    ),
    "micro__paging-3": _Script(
        "page_count",
        "Floor division skips a partial final page.",
        "page_count(21, 10) == 3",
        "items // per_page",
        "(items + per_page - 1) // per_page",
    ),
}


def _source(script: _Script, messages: list[dict[str, Any]]) -> str | None:
    """Require the actual numbered read_file_range evidence even in single-shot presets."""
    for message in messages:
        text = message.get("content") or ""
        for path, body in re.findall(
            r"(?m)^# (\S+\.py) \(lines .+\)\n((?: *\d+ \| .*(?:\n|$))+)", text
        ):
            if f"def {script.symbol}(" in body and script.before in body:
                return path
    return None


def _answer(
    script: _Script, messages: list[dict[str, Any]], tools: set[str]
) -> tuple[str, dict[str, str] | None]:
    """Return a tool name and arguments, or a text response and None."""
    if not tools:
        return f"PATCH {script.diagnosis}", None
    path = _source(script, messages)
    if not path:
        return "Target function missing from retrieved code.", None
    if "hybrid_search" in tools:
        if messages[-1]["role"] != "tool":
            if "get_symbol_definition" in tools:
                return "get_symbol_definition", {"symbol_name": script.symbol}
            return "read_file_range", {"path": path}
        if script.symbol not in messages[-1]["content"]:
            return "Could not confirm the function definition.", None
        return f"{path} {script.symbol}. {script.diagnosis}", None
    if "create_repro_test" in tools:
        module = ".".join(PurePosixPath(path).with_suffix("").parts)
        target = re.search(r"\btest_repo_healer_[0-9a-f]+\.py\b", messages[-1]["content"])
        return "create_repro_test", {
            "path": target.group() if target else "test_repro.py",
            "content": (
                f"from {module} import {script.symbol}\n\n\n"
                f"def test_reproduce():\n    assert {script.assertion}\n"
            ),
        }
    if "apply_search_replace" in tools:
        return "apply_search_replace", {
            "path": path,
            "search_block": script.before,
            "replace_block": script.after,
        }
    raise ValueError("Unsupported offline tool set")


def make_client(instance_id: str) -> SimpleNamespace:
    """Build an isolated chat.completions.create stub with simulated per-run cache usage."""
    if instance_id not in _SCRIPTS:
        raise ValueError(f"No offline script for {instance_id}")
    script = _SCRIPTS[instance_id]
    seen: set[str] = set()

    async def create(*, model, messages, tools=None, **kwargs):
        names = {tool["function"]["name"] for tool in tools or []}
        answer, args = _answer(script, messages, names)
        calls = []
        if args is not None:
            function = SimpleNamespace(name=answer, arguments=json.dumps(args))
            calls.append(SimpleNamespace(id=f"call_{answer}", type="function", function=function))

        # Use fixed costs for mutable messages so temporary paths and pytest timings
        # never change the simulated totals. Only exact repeated prefixes get hits.
        prefix = json.dumps([model, tools, messages[:2]], sort_keys=True, ensure_ascii=False)
        pinned = estimate_tokens(prefix)
        hits = pinned if prefix in seen else 0
        seen.add(prefix)
        prompt = pinned + 128 * len(messages[2:])
        completion = estimate_tokens(answer + (json.dumps(args) if args else ""))
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="" if calls else answer, tool_calls=calls),
                    finish_reason="tool_calls" if calls else "stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=prompt,
                prompt_cache_hit_tokens=hits,
                prompt_cache_miss_tokens=prompt - hits,
                completion_tokens=completion,
                total_tokens=prompt + completion,
            ),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
