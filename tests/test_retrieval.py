"""Tests for Tree-sitter AST indexing, code-aware BM25, vector search, and RRF hybrid fusion."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from repo_healer.retrieval.bm25_search import code_tokenize
from repo_healer.retrieval.hybrid import HybridCodeRetriever


class DeterministicHashEmbedder:
    """Fast offline bag-of-tokens hash embedder for unit tests (zero HuggingFace downloads)."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in code_tokenize(text):
                idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self.dim
                mat[row, idx] += 1.0
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "tests").mkdir()

    (tmp_path / "pkg" / "parser.py").write_text(
        '''"""URL query string parser."""

class QueryStringParser:
    """Parse HTTP query strings into multi-value dictionaries."""

    def parse_query_params(self, raw_query: str) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        for pair in raw_query.split("&"):
            if "=" in pair:
                key, value = pair.split("=", 1)
                result.setdefault(key, []).append(value)
        return result


def normalize_header_name(name: str) -> str:
    return name.strip().lower()
''',
        encoding="utf-8",
    )

    (tmp_path / "pkg" / "router.py").write_text(
        """from pkg.parser import QueryStringParser

class RequestRouter:
    def dispatch(self, url: str) -> dict[str, list[str]]:
        parser = QueryStringParser()
        query = url.split("?", 1)[1] if "?" in url else ""
        return parser.parse_query_params(query)
""",
        encoding="utf-8",
    )

    (tmp_path / "pkg" / "math_utils.py").write_text(
        """def compute_discount(price: float, rate: float) -> float:
    return price * (1.0 - rate)
""",
        encoding="utf-8",
    )

    (tmp_path / "tests" / "test_parser.py").write_text(
        """from pkg.parser import QueryStringParser

def test_parse_empty() -> None:
    assert QueryStringParser().parse_query_params("") == {}
""",
        encoding="utf-8",
    )
    return tmp_path


def test_code_tokenize_splits_camel_and_snake_case() -> None:
    tokens = code_tokenize("QueryStringParser.parse_query_params")
    assert "querystringparser" in tokens
    assert "query" in tokens
    assert "string" in tokens
    assert "parser" in tokens
    assert "params" in tokens


def test_hybrid_retriever_all_modes_and_symbol_navigation(sample_repo: Path) -> None:
    retriever = HybridCodeRetriever(sample_repo, embedder=DeterministicHashEmbedder())
    retriever.build_index(include_vectors=True)

    # AST symbol definition & cross-file reference lookup
    defs = retriever.get_symbol_definition("QueryStringParser.parse_query_params")
    assert len(defs) == 1
    assert defs[0]["file_path"] == "pkg/parser.py"
    assert "def parse_query_params" in str(defs[0]["code"])

    refs = retriever.get_symbol_references("parse_query_params")
    ref_files = {r["file_path"] for r in refs}
    assert "pkg/router.py" in ref_files

    # Structural & hybrid modes must rank pkg/parser.py #1; vector-only ranks it in top-3.
    issue = "QueryStringParser.parse_query_params drops empty keys in URL query string"
    for mode in ("keyword", "bm25_ast", "hybrid_rrf"):
        hits = retriever.search(issue, top_k=3, mode=mode)  # type: ignore[arg-type]
        assert hits, f"Expected hits for mode={mode}"
        assert hits[0].file_path == "pkg/parser.py", f"Wrong top hit for {mode}: {hits}"

    vector_hits = retriever.search(issue, top_k=3, mode="vector")
    assert any(h.file_path == "pkg/parser.py" for h in vector_hits)

    hybrid_hits = retriever.search(issue, top_k=3, mode="hybrid_rrf")
    assert {"ast", "bm25", "vector"}.issubset(hybrid_hits[0].channel_ranks.keys())

    # Budgeted RepoMap and safe range reading
    repo_map = retriever.get_repo_map(max_tokens=800)
    assert "pkg/parser.py" in repo_map
    assert "QueryStringParser" in repo_map

    snippet = retriever.read_file_range("pkg/parser.py", start_line=3, end_line=8)
    assert "   3 | class QueryStringParser:" in snippet

    with pytest.raises(ValueError, match="escapes repository root"):
        retriever.read_file_range("../outside.py")


def test_focused_reads_preserve_ranks_and_respect_retrieval_channels(sample_repo: Path) -> None:
    issue = "QueryStringParser.parse_query_params"

    class ConflictingEmbedder:
        queries = 0

        def embed(self, texts):
            self.queries += int(texts == [issue])
            return np.array(
                [
                    [1, 0] if t == issue or "Symbol: normalize_header_name" in t else [0, 1]
                    for t in texts
                ],
                dtype=np.float32,
            )

    embedder = ConflictingEmbedder()
    repo = HybridCodeRetriever(sample_repo, embedder=embedder)
    for mode in ("vector", "bm25_ast", "hybrid_rrf"):
        before = repo.search(issue, mode=mode)
        count = embedder.queries
        focused = repo.search(issue, mode=mode, include_focus=True)
        assert embedder.queries - count == int(mode != "bm25_ast")
        assert [h.model_copy(update={"focus": None}) for h in focused] == before
        hit = next(h for h in focused if h.file_path == "pkg/parser.py")
        assert hit.focus is not None
        assert hit.focus.qualname == (
            "normalize_header_name" if mode == "vector" else "QueryStringParser.parse_query_params"
        )
        code = repo.read_file_range(hit.file_path, hit.focus.start_line, hit.focus.end_line)
        assert f"def {hit.focus.qualname.split('.')[-1]}(" in code
    assert all(h.focus is None for h in repo.search(issue, mode="keyword", include_focus=True))
