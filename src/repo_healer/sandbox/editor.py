"""SEARCH/REPLACE code editor with whitespace tolerance, ast.parse pre-check, and diff preview."""

from __future__ import annotations

import ast
import difflib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class EditResult(BaseModel):
    """Structured result returned after attempting a code edit or file creation."""

    ok: bool
    file_path: str
    match_mode: Literal["exact", "whitespace_tolerant", "created", "none"] = "none"
    syntax_valid: bool = True
    message: str
    diff_preview: str = ""


class SearchReplaceEditor:
    """Applies scoped SEARCH/REPLACE edits with pre-write Python AST syntax validation."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()

    def _resolve_safe_path(self, rel_path: str) -> Path:
        target = (self.repo_root / rel_path).resolve()
        try:
            target.relative_to(self.repo_root)
        except ValueError as exc:
            raise ValueError(f"Refused path outside repository root: {rel_path}") from exc
        return target

    @staticmethod
    def _validate_python_syntax(rel_path: str, content: str) -> tuple[bool, str]:
        if not rel_path.lower().endswith(".py"):
            return True, ""
        try:
            ast.parse(content, filename=rel_path)
            return True, ""
        except SyntaxError as exc:
            line_info = f"line {exc.lineno}" if exc.lineno is not None else "unknown line"
            return False, f"Python SyntaxError at {line_info}: {exc.msg}"

    @staticmethod
    def _make_diff(rel_path: str, before: str, after: str) -> str:
        diff_lines = list(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
                n=3,
            )
        )
        return "".join(diff_lines)

    def apply_search_replace(
        self,
        rel_path: str,
        search_block: str,
        replace_block: str,
    ) -> EditResult:
        """Replace an exact (or whitespace-tolerant) block after verifying Python syntax."""
        try:
            target = self._resolve_safe_path(rel_path)
        except ValueError as exc:
            return EditResult(ok=False, file_path=rel_path, message=str(exc))

        if not target.is_file():
            return EditResult(
                ok=False,
                file_path=rel_path,
                message=f"Target file does not exist: {rel_path}",
            )
        if not search_block:
            return EditResult(
                ok=False,
                file_path=rel_path,
                message="search_block must be non-empty.",
            )

        # Universal newlines would silently convert LF to CRLF on Windows.
        try:
            raw_original = target.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            return EditResult(ok=False, file_path=rel_path, message="Expected UTF-8 source.")
        has_crlf = "\r\n" in raw_original
        original = raw_original.replace("\r\n", "\n")
        search_norm = search_block.replace("\r\n", "\n")
        replace_norm = replace_block.replace("\r\n", "\n")

        match_mode: Literal["exact", "whitespace_tolerant", "none"] = "none"
        updated: str | None = None

        # 1. Strict exact match
        exact_count = original.count(search_norm)
        if exact_count == 1:
            updated = original.replace(search_norm, replace_norm, 1)
            match_mode = "exact"
        elif exact_count > 1:
            return EditResult(
                ok=False,
                file_path=rel_path,
                message=(
                    f"Ambiguous SEARCH block matched {exact_count} locations in {rel_path}. "
                    "Include more surrounding context lines to make it unique."
                ),
            )
        else:
            # 2. Line-by-line trailing-whitespace / common-indent tolerant fallback
            updated, tol_error = self._whitespace_tolerant_replace(
                original, search_norm, replace_norm
            )
            if tol_error is not None:
                return EditResult(ok=False, file_path=rel_path, message=tol_error)
            match_mode = "whitespace_tolerant"

        assert updated is not None
        syntax_ok, syntax_err = self._validate_python_syntax(rel_path, updated)
        if not syntax_ok:
            return EditResult(
                ok=False,
                file_path=rel_path,
                match_mode=match_mode,
                syntax_valid=False,
                message=f"Edit rejected before write — {syntax_err}",
            )

        if updated == original:
            return EditResult(
                ok=False,
                file_path=rel_path,
                match_mode=match_mode,
                message=(
                    f"SEARCH matched ({match_mode}) but REPLACE made no change to {rel_path}. "
                    "Provide a replacement that changes the matched code."
                ),
            )

        final_text = updated.replace("\n", "\r\n") if has_crlf else updated
        target.write_text(final_text, encoding="utf-8", newline="")
        diff_preview = self._make_diff(rel_path, original, updated)
        return EditResult(
            ok=True,
            file_path=rel_path,
            match_mode=match_mode,
            syntax_valid=True,
            message=f"Successfully applied {match_mode} edit to {rel_path}.",
            diff_preview=diff_preview,
        )

    def create_repro_test(self, rel_path: str, content: str) -> EditResult:
        """Create or overwrite a reproduction test script after AST syntax validation."""
        try:
            target = self._resolve_safe_path(rel_path)
        except ValueError as exc:
            return EditResult(ok=False, file_path=rel_path, message=str(exc))

        norm_content = content.replace("\r\n", "\n")
        syntax_ok, syntax_err = self._validate_python_syntax(rel_path, norm_content)
        if not syntax_ok:
            return EditResult(
                ok=False,
                file_path=rel_path,
                syntax_valid=False,
                message=f"Repro test rejected before write — {syntax_err}",
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        before = target.read_bytes().decode("utf-8", errors="replace") if target.is_file() else ""
        newline = "\r\n" if "\r\n" in before else "\n"
        target.write_text(norm_content, encoding="utf-8", newline=newline)
        return EditResult(
            ok=True,
            file_path=rel_path,
            match_mode="created",
            syntax_valid=True,
            message=f"Created syntax-verified reproduction test at {rel_path}.",
            diff_preview=self._make_diff(rel_path, before.replace("\r\n", "\n"), norm_content),
        )

    @staticmethod
    def _whitespace_tolerant_replace(
        original: str,
        search_block: str,
        replace_block: str,
    ) -> tuple[str | None, str | None]:
        orig_lines = original.splitlines(keepends=True)
        search_lines = search_block.splitlines()
        if not search_lines:
            return None, "Empty search block."

        stripped_search = [line.strip() for line in search_lines]
        window = len(search_lines)
        match_indices: list[int] = []

        for idx in range(0, len(orig_lines) - window + 1):
            candidate = [orig_lines[idx + off].strip() for off in range(window)]
            if candidate == stripped_search:
                match_indices.append(idx)

        if len(match_indices) > 1:
            return (
                None,
                f"Ambiguous whitespace-tolerant SEARCH match at {len(match_indices)} locations. "
                "Provide more surrounding lines.",
            )
        if not match_indices:
            hint = SearchReplaceEditor._find_closest_line_hint(orig_lines, stripped_search[0])
            return (
                None,
                f"SEARCH block not found in file. {hint}",
            )

        start_idx = match_indices[0]
        # Re-indent replacement block relative to indentation delta of first non-empty line.
        orig_indent = SearchReplaceEditor._leading_spaces(orig_lines[start_idx])
        search_indent = SearchReplaceEditor._leading_spaces(search_lines[0])
        indent_delta = orig_indent - search_indent

        adjusted_replace: list[str] = []
        for line in replace_block.splitlines():
            if not line.strip():
                adjusted_replace.append("\n")
            elif indent_delta > 0:
                adjusted_replace.append((" " * indent_delta) + line + "\n")
            elif indent_delta < 0:
                dedent = min(abs(indent_delta), SearchReplaceEditor._leading_spaces(line))
                adjusted_replace.append(line[dedent:] + "\n")
            else:
                adjusted_replace.append(line + "\n")

        # Preserve lack of trailing newline if original slice was at EOF without trailing newline.
        if (
            start_idx + window == len(orig_lines)
            and not orig_lines[-1].endswith("\n")
            and adjusted_replace
        ):
            adjusted_replace[-1] = adjusted_replace[-1].rstrip("\n")

        new_lines = orig_lines[:start_idx] + adjusted_replace + orig_lines[start_idx + window :]
        return "".join(new_lines), None

    @staticmethod
    def _leading_spaces(line: str) -> int:
        return len(line) - len(line.lstrip(" "))

    @staticmethod
    def _find_closest_line_hint(orig_lines: list[str], first_search_line: str) -> str:
        if not first_search_line:
            return "Double-check read_file_range output before editing."
        stripped_orig = [line.strip() for line in orig_lines]
        close = difflib.get_close_matches(first_search_line, stripped_orig, n=1, cutoff=0.55)
        if not close:
            return "Verify exact lines with read_file_range."
        best = close[0]
        line_no = stripped_orig.index(best) + 1
        return f"Closest line is L{line_no}: `{best[:100]}`."
