"""Three-way Hybrid Code Retriever with weighted RRF fusion and safe file range reading."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from repo_healer.config import RetrievalMode
from repo_healer.retrieval.ast_index import ASTSymbolIndex, CodeSymbol
from repo_healer.retrieval.bm25_search import BM25CodeIndex, code_tokenize
from repo_healer.retrieval.vector_search import CodeChunk, EmbedderProtocol, VectorCodeIndex


def _is_test_path(rel_path: str) -> bool:
    norm = f"/{rel_path.lower()}"
    name = Path(rel_path).name.lower()
    return (
        "/tests/" in norm
        or "/test/" in norm
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


class SourceRange(BaseModel):
    """Symbol coordinates only. Source is still read through read_file_range."""

    qualname: str
    start_line: int
    end_line: int


class RetrievalHit(BaseModel):
    """Ranked repository file hit with per-channel rank transparency for ablations."""

    file_path: str
    score: float
    matched_symbols: list[str] = Field(default_factory=list)
    channel_ranks: dict[str, int] = Field(default_factory=dict)
    preview: str = ""
    focus: SourceRange | None = None


class HybridCodeRetriever:
    """Unified repository intelligence engine supporting all Exp 0 - Exp 3 retrieval modes."""

    def __init__(
        self,
        repo_root: Path,
        *,
        embedder: EmbedderProtocol | None = None,
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
        rrf_k: int = 20,
        rrf_weights: dict[str, float] | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.rrf_k = rrf_k
        self.rrf_weights = rrf_weights or {"ast": 0.45, "bm25": 0.35, "vector": 0.20}

        self.ast_index = ASTSymbolIndex(self.repo_root)
        self.bm25_index = BM25CodeIndex()
        self.vector_index = VectorCodeIndex(embedder=embedder, model_name=embedding_model_name)
        self._indexed = False

    def build_index(self, *, include_vectors: bool = False) -> None:
        """Build AST and BM25 indexes immediately; lazily build vectors only when needed."""
        self.ast_index.build()
        self.bm25_index.build(self.ast_index.file_sources)
        self._indexed = True
        if include_vectors:
            self.vector_index.build_from_ast(self.ast_index)

    def _ensure_indexed(self, *, need_vectors: bool = False) -> None:
        if not self._indexed:
            self.build_index(include_vectors=need_vectors)
        elif need_vectors and not self.vector_index.is_built:
            self.vector_index.build_from_ast(self.ast_index)

    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        mode: RetrievalMode = "hybrid_rrf",
        include_focus: bool = False,
    ) -> list[RetrievalHit]:
        """Search repository files using the requested ablation mode."""
        need_vectors = mode in ("vector", "hybrid_rrf")
        self._ensure_indexed(need_vectors=need_vectors)
        fetch_k = max(top_k * 3, 20)

        if mode == "keyword":
            raw = self.bm25_index.naive_keyword_search(query, top_k=top_k)
            return [
                RetrievalHit(
                    file_path=fp,
                    score=round(score, 4),
                    channel_ranks={"keyword": rank},
                    preview=self._file_preview(fp),
                )
                for rank, (fp, score) in enumerate(raw, start=1)
            ]

        if mode == "vector":
            winners = self.vector_index.search_with_chunks(query, top_k=top_k)
            return [
                RetrievalHit(
                    file_path=chunk.file_path,
                    score=round(score, 4),
                    channel_ranks={"vector": rank},
                    preview=self._file_preview(chunk.file_path),
                    focus=(
                        SourceRange.model_validate(chunk, from_attributes=True)
                        if include_focus
                        else None
                    ),
                )
                for rank, (chunk, score) in enumerate(winners, start=1)
            ]

        ast_ranked, matched_syms = self.ast_index.search_files(query, top_k=fetch_k)
        bm25_ranked = self.bm25_index.search(query, top_k=fetch_k)

        channels: dict[str, list[tuple[str, float]]] = {
            "ast": ast_ranked,
            "bm25": bm25_ranked,
        }
        chunks: dict[str, CodeChunk] = {}
        if mode == "hybrid_rrf":
            winners = self.vector_index.search_with_chunks(query, top_k=fetch_k)
            channels["vector"] = [(chunk.file_path, score) for chunk, score in winners]
            chunks = {chunk.file_path: chunk for chunk, _ in winners}

        hits = self._fuse_rrf(
            channels,
            query=query,
            matched_syms=matched_syms,
            top_k=top_k,
        )
        if include_focus:
            for hit in hits:
                hit.focus = self._symbol_focus(hit.file_path, query, chunks.get(hit.file_path))
        return hits

    def _symbol_focus(self, path: str, query: str, vector: CodeChunk | None) -> SourceRange | None:
        """Prefer explicit identifiers, then the vector winner or lexical signature overlap."""
        symbols = self.ast_index.files[path].symbols
        identifiers = set(re.findall(r"\b\w+(?:\.\w+)*\b", query))
        names = {part for identifier in identifiers for part in identifier.split(".")}
        tokens = set(code_tokenize(query))

        def rank(sym: CodeSymbol) -> tuple[int, int]:
            if "." in sym.qualname and sym.qualname in identifiers:
                exact = 3
            elif sym.name in names:
                exact = 2 if sym.kind != "class" else 1
            else:
                exact = 0
            return exact, len(tokens.intersection(code_tokenize(sym.signature)))

        best = max(symbols, key=rank, default=None)
        exact, overlap = rank(best) if best else (0, 0)
        if not exact and vector is not None:
            return SourceRange.model_validate(vector, from_attributes=True)
        if best is None or not (exact or overlap):
            return None
        # A class header can be followed by a long docstring before its first executable code.
        if best.kind == "class":
            constructor = f"{best.qualname}.__init__"
            best = next((sym for sym in symbols if sym.qualname == constructor), best)
        return SourceRange.model_validate(best, from_attributes=True)

    def _fuse_rrf(
        self,
        channels: dict[str, list[tuple[str, float]]],
        *,
        query: str,
        matched_syms: dict[str, list[str]],
        top_k: int,
    ) -> list[RetrievalHit]:
        scores: dict[str, float] = defaultdict(float)
        channel_ranks: dict[str, dict[str, int]] = defaultdict(dict)

        for channel_name, ranked in channels.items():
            weight = self.rrf_weights.get(channel_name, 1.0)
            for rank, (fp, _) in enumerate(ranked, start=1):
                scores[fp] += weight / (self.rrf_k + rank)
                channel_ranks[fp][channel_name] = rank

        # Source-file localization prior: down-weight test files unless the query targets tests.
        q_tokens = set(code_tokenize(query))
        mentions_test = bool({"test", "tests", "pytest", "unittest"} & q_tokens)
        if not mentions_test:
            for fp in list(scores.keys()):
                if _is_test_path(fp):
                    scores[fp] *= 0.65

        fused = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [
            RetrievalHit(
                file_path=fp,
                score=round(score, 6),
                matched_symbols=matched_syms.get(fp, []),
                channel_ranks=channel_ranks[fp],
                preview=self._file_preview(fp),
            )
            for fp, score in fused
        ]

    def get_repo_map(self, max_tokens: int = 1800) -> str:
        self._ensure_indexed(need_vectors=False)
        return self.ast_index.build_repo_map(max_tokens=max_tokens)

    def list_files(self, prefix: str = "", limit: int = 100) -> list[str]:
        """List indexed repository files, optionally filtered by relative path prefix."""
        self._ensure_indexed(need_vectors=False)
        paths = sorted(self.ast_index.files.keys())
        if prefix:
            norm_prefix = prefix.lstrip("./")
            paths = [p for p in paths if p.startswith(norm_prefix)]
        return paths[: max(1, limit)]

    def get_symbol_definition(self, symbol_name: str) -> list[dict[str, object]]:
        self._ensure_indexed(need_vectors=False)
        matches: list[CodeSymbol] = self.ast_index.get_symbol_definition(symbol_name)
        results: list[dict[str, object]] = []
        for sym in matches:
            snippet = self.read_file_range(
                sym.file_path, sym.start_line, min(sym.end_line, sym.start_line + 60)
            )
            results.append(
                {
                    "name": sym.name,
                    "qualname": sym.qualname,
                    "kind": sym.kind,
                    "file_path": sym.file_path,
                    "start_line": sym.start_line,
                    "end_line": sym.end_line,
                    "signature": sym.signature,
                    "code": snippet,
                }
            )
        return results

    def get_symbol_references(self, symbol_name: str, top_k: int = 20) -> list[dict[str, object]]:
        self._ensure_indexed(need_vectors=False)
        return self.ast_index.get_symbol_references(symbol_name, top_k=top_k)

    def read_file_range(
        self,
        rel_path: str,
        start_line: int = 1,
        end_line: int = 120,
        max_lines: int = 250,
    ) -> str:
        """Read a bounded, line-numbered slice of a file with path traversal protection."""
        target = (self.repo_root / rel_path).resolve()
        try:
            target.relative_to(self.repo_root)
        except ValueError as exc:
            raise ValueError(f"Path escapes repository root: {rel_path}") from exc

        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")

        start_line = max(1, start_line)
        end_line = max(start_line, min(end_line, start_line + max_lines - 1))

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        clamped_end = min(end_line, total)
        numbered = [f"{idx:4d} | {lines[idx - 1]}" for idx in range(start_line, clamped_end + 1)]
        header = f"# {target.relative_to(self.repo_root).as_posix()} (lines {start_line}-{clamped_end} of {total})"
        return "\n".join([header, *numbered])

    def _file_preview(self, rel_path: str) -> str:
        record = self.ast_index.files.get(rel_path)
        if record and record.symbols:
            sigs = [f"L{s.start_line} {s.signature}" for s in record.symbols[:4]]
            return " | ".join(sigs)
        src = self.ast_index.file_sources.get(rel_path, "")
        return src.splitlines()[0][:120] if src else ""
