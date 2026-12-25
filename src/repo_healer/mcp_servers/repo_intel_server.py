"""Standard MCP Server exposing read-only repository intelligence & hybrid retrieval tools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer

from repo_healer.retrieval.hybrid import HybridCodeRetriever


def create_repo_intel_server(retriever: HybridCodeRetriever) -> MCPServer:
    """Create a standard MCPServer for repository understanding and hybrid code search."""
    server = MCPServer(
        name="repo-intel-mcp",
        instructions=(
            "Read-only repository intelligence tools: AST repo map, three-way hybrid search "
            "(Tree-sitter AST + BM25 + local CPU vector RRF), symbol definitions/references, "
            "and bounded line-numbered file reading."
        ),
    )

    @server.tool(
        description=(
            "Return a token-budgeted AST skeleton map of repository files, classes, "
            "and function signatures."
        )
    )
    def get_repo_map(max_tokens: int = 1800) -> str:
        return retriever.get_repo_map(max_tokens=max_tokens)

    @server.tool(
        description=(
            "Search the repository for files relevant to a bug or concept. "
            "Supports modes: 'hybrid_rrf', 'bm25_ast', 'vector', 'keyword'."
        )
    )
    def hybrid_search(
        query: str,
        top_k: int = 8,
        mode: Literal["keyword", "vector", "bm25_ast", "hybrid_rrf"] = "hybrid_rrf",
        include_focus: bool = False,
    ) -> str:
        hits = retriever.search(query, top_k=top_k, mode=mode, include_focus=include_focus)
        return json.dumps(
            [h.model_dump(exclude_none=True) for h in hits], ensure_ascii=False, indent=2
        )

    @server.tool(
        description=(
            "Look up exact class, function, or method AST definitions by name or Class.method."
        )
    )
    def get_symbol_definition(symbol_name: str) -> str:
        defs = retriever.get_symbol_definition(symbol_name)
        return json.dumps(defs, ensure_ascii=False, indent=2)

    @server.tool(
        description="Find cross-file reference lines calling or referencing a given symbol name."
    )
    def get_symbol_references(symbol_name: str, top_k: int = 20) -> str:
        refs = retriever.get_symbol_references(symbol_name, top_k=top_k)
        return json.dumps(refs, ensure_ascii=False, indent=2)

    @server.tool(
        description=(
            "Read a bounded line-numbered range from a repository file (1-indexed, inclusive). "
            "Prevents dumping oversized files into context."
        )
    )
    def read_file_range(path: str, start_line: int = 1, end_line: int = 120) -> str:
        try:
            return retriever.read_file_range(path, start_line=start_line, end_line=end_line)
        except (FileNotFoundError, ValueError) as exc:
            return f"ERROR: {exc}"

    @server.tool(
        description=(
            "List indexed source files in the repository, optionally filtered by path prefix."
        )
    )
    def list_files(prefix: str = "", limit: int = 100) -> str:
        files = retriever.list_files(prefix=prefix, limit=limit)
        return json.dumps(files, ensure_ascii=False, indent=2)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run repo-intel-mcp over stdio.")
    parser.add_argument("--repo", type=Path, required=True, help="Path to target repository")
    args = parser.parse_args()

    retriever = HybridCodeRetriever(args.repo)
    retriever.build_index(include_vectors=False)
    server = create_repo_intel_server(retriever)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
