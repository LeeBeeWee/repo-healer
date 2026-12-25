"""Code-aware BM25 lexical search and naive keyword baseline for Exp 0 / Exp 1 ablations."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "when",
        "where",
        "what",
        "which",
        "should",
        "could",
        "would",
        "have",
        "been",
        "were",
        "they",
        "them",
        "then",
        "than",
        "self",
        "none",
        "true",
        "false",
        "return",
        "def",
        "class",
        "import",
    }
)


def code_tokenize(text: str) -> list[str]:
    """Code-aware tokenizer preserving compound identifiers plus CamelCase/snake_case sub-tokens."""
    raw_parts = re.findall(r"[A-Za-z0-9_]+", text)
    tokens: list[str] = []
    for part in raw_parts:
        low = part.lower()
        if len(low) >= 2 and low not in STOP_WORDS:
            tokens.append(low)
        camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", part)
        sub_parts = camel_split.split("_")
        if len(sub_parts) > 1:
            for sub in sub_parts:
                sub_low = sub.lower()
                if len(sub_low) >= 2 and sub_low not in STOP_WORDS:
                    tokens.append(sub_low)
    return tokens


class BM25CodeIndex:
    """In-memory BM25Okapi index over repository source files."""

    def __init__(self) -> None:
        self._file_paths: list[str] = []
        self._tokenized_docs: list[list[str]] = []
        self._raw_lower_docs: list[str] = []
        self._bm25: BM25Okapi | None = None

    def build(self, file_sources: dict[str, str]) -> None:
        self._file_paths = sorted(file_sources.keys())
        self._tokenized_docs = []
        self._raw_lower_docs = []

        for rel_path in self._file_paths:
            src = file_sources[rel_path]
            # Weight path tokens slightly by repeating the file path header twice.
            doc_text = f"{rel_path}\n{rel_path}\n{src}"
            tokens = code_tokenize(doc_text)
            self._tokenized_docs.append(tokens or ["_empty_"])
            self._raw_lower_docs.append(doc_text.lower())

        self._bm25 = BM25Okapi(self._tokenized_docs) if self._file_paths else None

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Rank repository files using code-aware BM25."""
        if self._bm25 is None or not self._file_paths:
            return []
        q_tokens = code_tokenize(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked = [
            (self._file_paths[idx], float(score))
            for idx, score in enumerate(scores)
            if score > 0.0
        ]
        ranked.sort(key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]

    def naive_keyword_search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Simple exact lowercase word-overlap search used strictly for Exp 0 Baseline."""
        words = {
            w.lower()
            for w in re.findall(r"[A-Za-z0-9_]{3,}", query)
            if w.lower() not in STOP_WORDS
        }
        if not words or not self._file_paths:
            return []

        results: list[tuple[str, float]] = []
        for idx, lower_doc in enumerate(self._raw_lower_docs):
            hits = sum(1 for w in words if w in lower_doc)
            if hits > 0:
                results.append((self._file_paths[idx], float(hits)))
        results.sort(key=lambda kv: (-kv[1], kv[0]))
        return results[:top_k]
