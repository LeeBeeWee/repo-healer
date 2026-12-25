"""Tree-sitter multi-language AST symbol index, call-graph hints, and budgeted RepoMap."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Literal

import tree_sitter
import tree_sitter_python
from pydantic import BaseModel, Field

from repo_healer.llm.context import estimate_tokens

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "dist",
        "build",
        ".tox",
        ".eggs",
        ".repo_healer",
    }
)

MAX_INDEXABLE_FILE_BYTES = 512_000  # Skip giant generated/minified files


class CodeSymbol(BaseModel):
    """Structured AST symbol extracted from a source file."""

    name: str
    qualname: str
    kind: Literal["class", "function", "method"]
    file_path: str
    start_line: int
    end_line: int
    signature: str
    docstring: str = ""
    calls: list[str] = Field(default_factory=list)


class FileIndexRecord(BaseModel):
    """AST summary for a single source file."""

    file_path: str
    language: str
    line_count: int
    imports: list[str] = Field(default_factory=list)
    symbols: list[CodeSymbol] = Field(default_factory=list)


class BaseLanguageParser(ABC):
    """Abstract extension seam for multi-language Tree-sitter parsing."""

    language_name: str
    extensions: tuple[str, ...]

    @abstractmethod
    def parse_file(self, rel_path: str, source_bytes: bytes) -> FileIndexRecord:
        """Extract symbols, imports, and call hints from a single source file."""


class PythonTreeSitterParser(BaseLanguageParser):
    """Python AST parser powered by tree-sitter-python."""

    language_name = "python"
    extensions = (".py",)

    def __init__(self) -> None:
        self._language = tree_sitter.Language(tree_sitter_python.language())
        self._parser = tree_sitter.Parser(self._language)

    def parse_file(self, rel_path: str, source_bytes: bytes) -> FileIndexRecord:
        tree = self._parser.parse(source_bytes)
        root = tree.root_node
        text_lines = source_bytes.decode("utf-8", errors="replace").splitlines()
        symbols: list[CodeSymbol] = []
        imports: list[str] = []

        self._walk_top_level(root, rel_path, source_bytes, text_lines, symbols, imports)
        return FileIndexRecord(
            file_path=rel_path,
            language=self.language_name,
            line_count=len(text_lines),
            imports=imports,
            symbols=symbols,
        )

    def _walk_top_level(
        self,
        node: tree_sitter.Node,
        rel_path: str,
        source_bytes: bytes,
        text_lines: list[str],
        symbols: list[CodeSymbol],
        imports: list[str],
        parent_class: str | None = None,
    ) -> None:
        for child in node.children:
            target = child
            if child.type == "decorated_definition":
                inner = child.child_by_field_name("definition")
                if inner is not None:
                    target = inner

            if target.type in ("import_statement", "import_from_statement"):
                imp_text = self._node_text(target, source_bytes).strip()
                if imp_text:
                    imports.append(imp_text)
                continue

            if target.type == "class_definition":
                name_node = target.child_by_field_name("name")
                if name_node is None:
                    continue
                cls_name = self._node_text(name_node, source_bytes)
                qualname = f"{parent_class}.{cls_name}" if parent_class else cls_name
                sig = self._extract_signature(target, text_lines)
                doc = self._extract_docstring(target, source_bytes)
                symbols.append(
                    CodeSymbol(
                        name=cls_name,
                        qualname=qualname,
                        kind="class",
                        file_path=rel_path,
                        start_line=child.start_point[0] + 1,
                        end_line=child.end_point[0] + 1,
                        signature=sig,
                        docstring=doc,
                        calls=[],
                    )
                )
                body = target.child_by_field_name("body")
                if body is not None:
                    self._walk_top_level(
                        body,
                        rel_path,
                        source_bytes,
                        text_lines,
                        symbols,
                        imports,
                        parent_class=qualname,
                    )
                continue

            if target.type == "function_definition":
                name_node = target.child_by_field_name("name")
                if name_node is None:
                    continue
                fn_name = self._node_text(name_node, source_bytes)
                qualname = f"{parent_class}.{fn_name}" if parent_class else fn_name
                kind: Literal["function", "method"] = "method" if parent_class else "function"
                sig = self._extract_signature(target, text_lines)
                doc = self._extract_docstring(target, source_bytes)
                calls = self._extract_calls(target, source_bytes)
                symbols.append(
                    CodeSymbol(
                        name=fn_name,
                        qualname=qualname,
                        kind=kind,
                        file_path=rel_path,
                        start_line=child.start_point[0] + 1,
                        end_line=child.end_point[0] + 1,
                        signature=sig,
                        docstring=doc,
                        calls=calls,
                    )
                )

    @staticmethod
    def _node_text(node: tree_sitter.Node, source_bytes: bytes) -> str:
        return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    @staticmethod
    def _extract_signature(node: tree_sitter.Node, text_lines: list[str]) -> str:
        start_idx = node.start_point[0]
        body = node.child_by_field_name("body")
        sig_end_idx = body.start_point[0] if body is not None else start_idx
        sig_end_idx = min(sig_end_idx, start_idx + 4, len(text_lines) - 1)

        parts: list[str] = []
        for idx in range(start_idx, sig_end_idx + 1):
            line = text_lines[idx].strip()
            if idx == sig_end_idx and ":" in line:
                line = line.split(":", 1)[0] + ":"
            parts.append(line)
            if line.endswith(":"):
                break
        return " ".join(parts).strip()

    def _extract_docstring(self, node: tree_sitter.Node, source_bytes: bytes) -> str:
        body = node.child_by_field_name("body")
        if body is None or not body.named_children:
            return ""
        first_stmt = body.named_children[0]
        if first_stmt.type != "expression_statement" or not first_stmt.named_children:
            return ""
        expr = first_stmt.named_children[0]
        if expr.type != "string":
            return ""
        raw = self._node_text(expr, source_bytes).strip()
        cleaned = raw.strip("\"'").strip()
        first_para = cleaned.split("\n\n", 1)[0].replace("\n", " ").strip()
        return first_para[:240]

    def _extract_calls(self, node: tree_sitter.Node, source_bytes: bytes) -> list[str]:
        calls: list[str] = []
        seen: set[str] = set()
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur.type == "call":
                fn = cur.child_by_field_name("function")
                if fn is not None:
                    if fn.type == "attribute":
                        attr = fn.child_by_field_name("attribute")
                        name = self._node_text(attr, source_bytes) if attr else ""
                    else:
                        name = self._node_text(fn, source_bytes)
                    if name and name not in seen and len(name) <= 64:
                        seen.add(name)
                        calls.append(name)
            stack.extend(cur.children)
        return calls[:40]


def _split_ident_tokens(text: str) -> set[str]:
    """Split CamelCase, snake_case, and dotted identifiers into lowercase tokens."""
    parts = re.findall(r"[A-Za-z0-9_]+", text)
    tokens: set[str] = set()
    for part in parts:
        lower = part.lower()
        if len(lower) >= 2:
            tokens.add(lower)
        camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", part)
        for sub in camel_split.split("_"):
            sub_l = sub.lower()
            if len(sub_l) >= 2:
                tokens.add(sub_l)
    return tokens


class ASTSymbolIndex:
    """Repository-wide Tree-sitter symbol index with lightweight call-graph scoring."""

    def __init__(
        self,
        repo_root: Path,
        *,
        parsers: list[BaseLanguageParser] | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self._parsers: dict[str, BaseLanguageParser] = {}
        for parser in parsers or [PythonTreeSitterParser()]:
            for ext in parser.extensions:
                self._parsers[ext.lower()] = parser

        self.files: dict[str, FileIndexRecord] = {}
        self.symbols_by_name: dict[str, list[CodeSymbol]] = defaultdict(list)
        self.symbols_by_qualname: dict[str, list[CodeSymbol]] = defaultdict(list)
        self.file_sources: dict[str, str] = {}
        self._callers_by_symbol: dict[str, set[str]] = defaultdict(set)

    def build(self) -> None:
        """Scan and AST-index all supported source files under repo_root."""
        self.files.clear()
        self.symbols_by_name.clear()
        self.symbols_by_qualname.clear()
        self.file_sources.clear()
        self._callers_by_symbol.clear()

        for path in sorted(self.repo_root.rglob("*")):
            if not path.is_file():
                continue
            if any(part in IGNORED_DIRS for part in path.relative_to(self.repo_root).parts):
                continue
            parser = self._parsers.get(path.suffix.lower())
            if parser is None:
                continue
            try:
                if path.stat().st_size > MAX_INDEXABLE_FILE_BYTES:
                    continue
                raw = path.read_bytes()
            except OSError:
                continue

            rel_path = path.relative_to(self.repo_root).as_posix()
            record = parser.parse_file(rel_path, raw)
            self.files[rel_path] = record
            self.file_sources[rel_path] = raw.decode("utf-8", errors="replace")

            for sym in record.symbols:
                self.symbols_by_name[sym.name].append(sym)
                self.symbols_by_qualname[sym.qualname].append(sym)
                for callee in sym.calls:
                    self._callers_by_symbol[callee].add(rel_path)

    def get_symbol_definition(self, symbol_name: str) -> list[CodeSymbol]:
        """Exact or qualified-name lookup for a class/function/method definition."""
        cleaned = symbol_name.strip()
        if cleaned in self.symbols_by_qualname:
            return list(self.symbols_by_qualname[cleaned])
        if cleaned in self.symbols_by_name:
            return list(self.symbols_by_name[cleaned])

        lower = cleaned.lower()
        matches: list[CodeSymbol] = []
        for rec in self.files.values():
            for sym in rec.symbols:
                if sym.qualname.lower().endswith(f".{lower}") or sym.name.lower() == lower:
                    matches.append(sym)
        return matches

    def get_symbol_references(self, symbol_name: str, top_k: int = 20) -> list[dict[str, object]]:
        """Find cross-file reference lines matching whole-identifier occurrences of symbol_name."""
        target = symbol_name.strip().split(".")[-1]
        if not target:
            return []
        pattern = re.compile(rf"\b{re.escape(target)}\b")
        def_locations = {
            (sym.file_path, sym.start_line) for sym in self.get_symbol_definition(symbol_name)
        }

        refs: list[dict[str, object]] = []
        for rel_path, source in self.file_sources.items():
            for line_no, line in enumerate(source.splitlines(), start=1):
                if (rel_path, line_no) in def_locations:
                    continue
                if pattern.search(line):
                    refs.append(
                        {
                            "file_path": rel_path,
                            "line": line_no,
                            "snippet": line.strip()[:160],
                        }
                    )
                    if len(refs) >= top_k:
                        return refs
        return refs

    def search_files(self, query: str, top_k: int = 10) -> tuple[list[tuple[str, float]], dict[str, list[str]]]:
        """Rank files by AST symbol name/signature/path overlap + 1-hop call-graph boost."""
        query_tokens = _split_ident_tokens(query)
        if not query_tokens:
            return [], {}

        raw_identifiers = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query))
        file_scores: dict[str, float] = defaultdict(float)
        matched_syms: dict[str, list[str]] = defaultdict(list)

        for rel_path, rec in self.files.items():
            path_tokens = _split_ident_tokens(rel_path)
            path_overlap = len(query_tokens & path_tokens)
            if path_overlap:
                file_scores[rel_path] += path_overlap * 1.5

            # Slight down-weight for test files during bug-localization ranking unless query mentions tests.
            is_test_file = "/test" in f"/{rel_path.lower()}" or Path(rel_path).name.startswith("test_")
            mentions_test = "test" in query_tokens or "pytest" in query_tokens

            for sym in rec.symbols:
                sym_score = 0.0
                if sym.name in raw_identifiers or sym.qualname in raw_identifiers:
                    sym_score += 6.0
                else:
                    sym_tokens = _split_ident_tokens(f"{sym.qualname} {sym.signature}")
                    overlap = len(query_tokens & sym_tokens)
                    if overlap:
                        sym_score += overlap * 2.0

                if sym.docstring:
                    doc_overlap = len(query_tokens & _split_ident_tokens(sym.docstring))
                    sym_score += doc_overlap * 0.5

                if sym_score > 0:
                    file_scores[rel_path] += sym_score
                    matched_syms[rel_path].append(sym.qualname)
                    # 1-hop call graph boost: callers of a directly matched symbol are likely related.
                    for caller_file in self._callers_by_symbol.get(sym.name, ()):
                        if caller_file != rel_path:
                            file_scores[caller_file] += min(1.5, sym_score * 0.2)

            if is_test_file and not mentions_test and rel_path in file_scores:
                file_scores[rel_path] *= 0.65

        ranked = sorted(file_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        top_matched = {fp: matched_syms.get(fp, [])[:6] for fp, _ in ranked}
        return ranked, top_matched

    def build_repo_map(self, max_tokens: int = 1800) -> str:
        """Build a compact AST skeleton of the repository strictly within max_tokens."""
        if not self.files:
            return "(empty repository index)"

        # Prioritize source files with more symbols and incoming call references (centrality).
        def centrality(item: tuple[str, FileIndexRecord]) -> tuple[int, int, str]:
            fp, rec = item
            is_test = 1 if ("/test" in f"/{fp.lower()}" or Path(fp).name.startswith("test_")) else 0
            in_degree = sum(len(self._callers_by_symbol.get(s.name, ())) for s in rec.symbols)
            return (is_test, -(in_degree * 2 + len(rec.symbols)), fp)

        ordered = sorted(self.files.items(), key=centrality)
        lines: list[str] = [f"# RepoMap ({len(self.files)} indexed files)"]
        used_tokens = estimate_tokens(lines[0])

        omitted_files = 0
        for rel_path, rec in ordered:
            block = [f"\n## {rel_path} ({rec.line_count}L)"]
            for sym in rec.symbols[:20]:
                indent = "  " if sym.kind == "method" else ""
                block.append(f"{indent}- L{sym.start_line}: {sym.signature}")
            if len(rec.symbols) > 20:
                block.append(f"  - ... (+{len(rec.symbols) - 20} more symbols)")
            block_text = "\n".join(block)
            block_tokens = estimate_tokens(block_text)
            if used_tokens + block_tokens > max_tokens - 40:
                omitted_files += 1
                continue
            lines.append(block_text)
            used_tokens += block_tokens

        if omitted_files > 0:
            lines.append(f"\n... ({omitted_files} additional files omitted for token budget)")
        return "\n".join(lines)
