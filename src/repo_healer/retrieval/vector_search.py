"""Lightweight local CPU dense vector search over AST-aligned code chunks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from pydantic import BaseModel

from repo_healer.retrieval.ast_index import ASTSymbolIndex


class EmbedderProtocol(Protocol):
    """Minimal embedding interface enabling fast offline mocks in tests."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an L2-normalized 2D float32 array of shape (len(texts), dim)."""


class FastEmbedder:
    """Lazy-loaded CPU ONNX embedder via fastembed (zero GPU, zero API cost)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        batch_size: int = 256,
        threads: int | None = None,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._threads = threads
        self._model: object | None = None

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self._model_name, threads=self._threads)
        return self._model

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        model = self._get_model()
        vectors = np.asarray(
            list(model.embed(list(texts), batch_size=self._batch_size)), dtype=np.float32
        )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms


class CodeChunk(BaseModel):
    """AST-aligned code chunk embedded for semantic search."""

    file_path: str
    qualname: str
    start_line: int
    end_line: int
    text: str


class VectorCodeIndex:
    """Dense semantic index built on AST symbol chunks rather than arbitrary fixed windows."""

    def __init__(
        self, embedder: EmbedderProtocol | None = None, model_name: str = "BAAI/bge-small-en-v1.5"
    ) -> None:
        self._embedder: EmbedderProtocol = embedder or FastEmbedder(model_name=model_name)
        self._chunks: list[CodeChunk] = []
        self._matrix: np.ndarray | None = None

    @property
    def is_built(self) -> bool:
        return self._matrix is not None

    def build_from_ast(self, ast_index: ASTSymbolIndex, max_chunk_chars: int = 1600) -> None:
        """Create AST-aligned chunks (one per symbol, plus file header fallback) and embed."""
        chunks: list[CodeChunk] = []
        for rel_path, record in sorted(ast_index.files.items()):
            source = ast_index.file_sources.get(rel_path, "")
            lines = source.splitlines()

            if not record.symbols:
                snippet = "\n".join(lines[:80])[:max_chunk_chars]
                chunks.append(
                    CodeChunk(
                        file_path=rel_path,
                        qualname="<module>",
                        start_line=1,
                        end_line=min(len(lines), 80),
                        text=f"File: {rel_path}\n{snippet}",
                    )
                )
                continue

            for sym in record.symbols:
                body_lines = lines[max(0, sym.start_line - 1) : min(len(lines), sym.end_line)]
                body = "\n".join(body_lines)[:max_chunk_chars]
                chunk_text = f"File: {rel_path}\nSymbol: {sym.qualname} ({sym.kind})\n{body}"
                chunks.append(
                    CodeChunk(
                        file_path=rel_path,
                        qualname=sym.qualname,
                        start_line=sym.start_line,
                        end_line=sym.end_line,
                        text=chunk_text,
                    )
                )

        self._chunks = chunks
        if not chunks:
            self._matrix = np.zeros((0, 1), dtype=np.float32)
            return
        self._matrix = self._embedder.embed([c.text for c in chunks])

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Cosine-similarity search aggregated to best matching chunk score per file."""
        return [(chunk.file_path, score) for chunk, score in self.search_with_chunks(query, top_k)]

    def search_with_chunks(self, query: str, top_k: int = 10) -> list[tuple[CodeChunk, float]]:
        """Keep the winning chunk alongside each file score, using one query embedding."""
        if self._matrix is None or len(self._chunks) == 0 or not query.strip():
            return []

        q_vec = self._embedder.embed([query])[0]
        scores = self._matrix @ q_vec

        best_per_file: dict[str, tuple[CodeChunk, float]] = {}
        for chunk, score in zip(self._chunks, scores, strict=True):
            previous = best_per_file.get(chunk.file_path)
            if previous is None or float(score) > previous[1]:
                best_per_file[chunk.file_path] = (chunk, float(score))

        ranked = sorted(best_per_file.values(), key=lambda item: (-item[1], item[0].file_path))
        return ranked[:top_k]
