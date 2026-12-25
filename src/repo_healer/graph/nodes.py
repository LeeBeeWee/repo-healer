"""Bounded agent turns inside deterministic graph phases."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from repo_healer.graph.runtime import RunFailure, Runtime
from repo_healer.graph.state import AgentState
from repo_healer.llm import LLMResponse, truncate_tool_output
from repo_healer.retrieval import HybridCodeRetriever
from repo_healer.sandbox.pytest_results import prepare_probe, read_results

NO_DIFF = "(no uncommitted changes)"
MAX_CALLS_PER_TURN = 8


def _pack_evidence(diagnosis: str, excerpts: list[str], background: list[str], limit: int) -> str:
    """Keep focused reads intact before filling space with search hits and file headers."""
    ordered = dict.fromkeys([diagnosis, *reversed(excerpts), *background])
    kept = []
    for item in ordered:
        if item and len(item) <= limit:
            kept.append(item)
            limit -= len(item) + 1
    return "\n".join(kept)


def _edits(response: LLMResponse) -> list[dict[str, str]]:
    """Accept MCP function calls or the conventional file/SEARCH/REPLACE text format."""
    if response.tool_calls:
        if any(call.name != "apply_search_replace" for call in response.tool_calls):
            return []
        return [call.arguments for call in response.tool_calls]
    pattern = (
        r"^([^\r\n]+\.py)\n(?:\x60{3}\w*\n)?<<<<<<< SEARCH\n"
        r"(.*?)\n=======\n(.*?)^>>>>>>> REPLACE\s*$"
    )
    return [
        {"path": path.strip(), "search_block": search, "replace_block": replace.removesuffix("\n")}
        for path, search, replace in re.findall(
            pattern, response.content.replace("\r\n", "\n"), flags=re.MULTILINE | re.DOTALL
        )
    ]


class Nodes:
    def __init__(self, runtime: Runtime, retriever: HybridCodeRetriever):
        self.rt = runtime
        self.cfg = runtime.config
        self.repo = retriever

    @property
    def _focused_single_shot(self) -> bool:
        return not self.cfg.enable_verify_loop and self.cfg.retrieval_mode != "keyword"

    async def locate(self, s: AgentState) -> None:
        cfg = self.cfg
        query = s["issue"]
        if s["relocate"]:
            query += "\n" + s["reflections"][-1]
        s["relocate"] = False
        raw = await self.rt.tool(
            s,
            "hybrid_search",
            query=query,
            mode=cfg.retrieval_mode,
            top_k=cfg.retrieval_top_k,
            include_focus=self._focused_single_shot,
        )
        if not raw.startswith("["):
            raise RunFailure("localization_miss", self.rt.clip(raw))
        hits = json.loads(raw)
        s["candidate_files"] = [hit["file_path"] for hit in hits]
        if not s["reflections"]:
            s["initial_candidates"] = s["candidate_files"][:5]
        if (
            not s["repo_map"]
            and cfg.repo_map_max_tokens
            and cfg.retrieval_mode in ("bm25_ast", "hybrid_rrf")
        ):
            s["repo_map"] = await self.rt.tool(
                s, "get_repo_map", max_tokens=cfg.repo_map_max_tokens
            )

        # Single-shot retrieval has no model exploration turn to recover a missed method.
        summary = "\n".join(s["candidate_files"]) if self._focused_single_shot else raw
        evidence = [self.rt.clip(summary)]
        for hit in hits[:3]:
            path = hit["file_path"]
            focus = hit.get("focus")
            if focus:
                start = focus["start_line"]
                text = await self.rt.tool(
                    s,
                    "read_file_range",
                    path=path,
                    start_line=start,
                    end_line=min(focus["end_line"], start + 119),
                )
                text = f"Symbol: {focus['qualname']}\n{text}"
            else:
                text = await self.rt.tool(s, "read_file_range", path=path)
            evidence.append(self.rt.clip(text))

        diagnosis = ""
        excerpts = []
        if cfg.enable_verify_loop:
            ctx = self.rt.context(
                s,
                "Locate the bug. Use read_file_range to inspect a short range around the "
                "specific code to edit, including surrounding lines. Then name the "
                "file, function and cause in a short final answer.",
            )
            ctx.add_user_message("\n".join(evidence))
            for turn in range(cfg.max_locate_steps):
                if turn:
                    self.rt.step(s)
                reply = await self.rt.complete(s, "locate", ctx)
                if not reply.tool_calls:
                    diagnosis = self.rt.clip(reply.content)
                    break
                if len(reply.tool_calls) > MAX_CALLS_PER_TURN:
                    raise RunFailure("localization_miss", "Too many calls in one turn")
                ctx.add_assistant_message(
                    reply.content,
                    [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.raw_arguments},
                        }
                        for tc in reply.tool_calls
                    ],
                    reasoning_content=reply.reasoning_content,
                )
                for tc in reply.tool_calls:
                    observation = await self._explore(s, tc.name, tc.arguments)
                    ctx.add_tool_result(tc.id, tc.name, observation)
                    if tc.name in {
                        "read_file_range",
                        "get_symbol_definition",
                    } and not observation.startswith("ERROR"):
                        excerpts.append(self.rt.clip(observation))
                    else:
                        evidence.append(self.rt.clip(observation))
        if not s["candidate_files"]:
            raise RunFailure("localization_miss", "No relevant source files found")
        s["evidence"] = _pack_evidence(diagnosis, excerpts, evidence, cfg.tool_output_max_chars * 4)

    async def _explore(self, s: AgentState, tool: str, args: dict[str, Any]) -> str:
        if tool not in self.rt.model_tools("locate"):
            raise RunFailure("tool_denied", f"Locate cannot call {tool}")
        args = dict(args)
        if tool == "hybrid_search":
            args.update(mode=self.cfg.retrieval_mode, top_k=self.cfg.retrieval_top_k)
        elif tool == "get_repo_map":
            args["max_tokens"] = self.cfg.repo_map_max_tokens
        elif tool == "read_file_range":
            path = args.get("path")
            if not isinstance(path, str) or path not in self.repo.ast_index.files:
                return "ERROR: Choose an indexed source path."
            if path not in s["candidate_files"]:
                s["candidate_files"] = [*s["candidate_files"], path]
        if {"self", "name", "state"}.intersection(args):
            return "ERROR: Invalid tool arguments"
        result = await self.rt.tool(s, tool, **args)
        if tool in {"hybrid_search", "get_symbol_definition"} and result.startswith("["):
            for hit in json.loads(result):
                path = hit.get("file_path")
                if path in self.repo.ast_index.files and path not in s["candidate_files"]:
                    s["candidate_files"].append(path)
        return result

    @staticmethod
    def _python(s: AgentState) -> str:
        return f'"{sys.executable}"' if s["backend"] == "local" else "python"

    async def _run_repro(self, s: AgentState) -> tuple[dict[str, Any], dict[str, str]]:
        # The mounted workspace is shared with Docker. Use a new directory on each
        # attempt so an interrupted run can never leave a stale passing report.
        with TemporaryDirectory(dir=self.repo.repo_root, prefix=".rh-check-") as tmp:
            root = Path(tmp)
            prepare_probe(root, [s["repro_path"]])
            if s["backend"] == "docker" and sys.platform != "win32":
                # A non-root container needs the same access as to the workspace.
                root.chmod(self.repo.repo_root.stat().st_mode & 0o777)
            result = await self._command(s, f"{self._python(s)} -B {root.name}/_rh_probe.py")
            return result, read_results(root)

    async def _command(self, s: AgentState, cmd: str) -> dict[str, Any]:
        res = await self.rt.structured(
            s, "run_command", cmd=cmd, timeout_sec=self.cfg.sandbox_timeout_sec
        )
        res["output"] = self.rt.clip(res["output"])
        await self.rt.emit(s, "sandbox", command=cmd, **res)
        return res

    async def _write_repro(self, s: AgentState) -> None:
        result = await self.rt.structured(
            s, "create_repro_test", path=s["repro_path"], content=s["repro_content"]
        )
        if not result["ok"]:
            raise RunFailure("repro_failed", result["message"])

    async def reproduce(self, s: AgentState) -> None:
        ctx = self.rt.context(
            s,
            "Call create_repro_test once with the requested path and the complete Python "
            "source in content. Write a self-contained pytest test using the public API "
            "to assert the expected behavior. No shell commands or file writes.",
        )
        ctx.add_user_message(f"Use {s['repro_path']}.\n{s['evidence']}")
        reply = await self.rt.complete(s, "reproduce", ctx)
        if len(reply.tool_calls) != 1 or reply.tool_calls[0].name != "create_repro_test":
            raise RunFailure("repro_failed", "Expected one create_repro_test call")
        content = reply.tool_calls[0].arguments.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RunFailure("repro_failed", "Missing pytest source")
        s["repro_content"] = content.replace("\r\n", "\n")
        await self._write_repro(s)
        result, baseline = await self._run_repro(s)
        s["repro_output"] = result["output"]
        if result["timed_out"]:
            raise RunFailure("timeout", s["repro_output"])
        if (
            result["exit_code"] != 1
            or "failed" not in baseline.values()
            or not set(baseline.values()) <= {"failed", "passed", "skipped"}
        ):
            raise RunFailure("repro_failed", s["repro_output"])
        if await self.rt.tool(s, "git_diff") != NO_DIFF:
            raise RunFailure("repro_failed", "Reproducer changed tracked files")
        s["repro_baseline"] = baseline
        s["reproduced"] = True

    async def _rollback(self, s: AgentState, *, restore_repro: bool = True) -> None:
        result = await self.rt.structured(s, "git_reset_checkpoint")
        if not result["ok"]:
            raise RunFailure("rollback_failed", result["output"])
        s["patch_diff"] = ""
        await self.rt.emit(s, "diff", patch_diff="")
        if restore_repro and s["reproduced"]:
            await self._write_repro(s)

    async def _apply(self, s: AgentState, edits: list[dict[str, str]]) -> str:
        if not 1 <= len(edits) <= MAX_CALLS_PER_TURN:
            return "Expected one to eight apply_search_replace calls."
        for edit in edits:
            if set(edit) != {"path", "search_block", "replace_block"} or not all(
                isinstance(value, str) for value in edit.values()
            ):
                return "Each edit needs path, search_block and replace_block strings."
            path = edit["path"]
            if path == s["repro_path"] or path not in self.repo.ast_index.files:
                return f"Not an indexed source file: {path}"
            result = await self.rt.structured(s, "apply_search_replace", **edit)
            if not result["ok"]:
                return result["message"]
        diff = await self.rt.tool(s, "git_diff")
        if not diff.startswith("diff --git "):
            return "No effective source diff. " + self.rt.clip(diff)
        s["patch_diff"] = diff
        await self.rt.emit(s, "diff", patch_diff=diff)
        return ""

    async def patch(self, s: AgentState) -> None:
        if not self.repo.ast_index.files:  # resuming a revision in a fresh process
            await asyncio.to_thread(self.repo.build_index)
        instruction = (
            "Fix the source bug, preserving public behavior and tests. "
            "Call apply_search_replace for each edit in one response. Use unique literal code "
            "with original indentation and without line numbers. Do not edit tests or include explanations."
        )
        if self._focused_single_shot:
            instruction += (
                " Copy search_block from the shown implementation. Make replace_block different "
                "and change executable behavior. Do not submit unchanged code or docstring-only edits."
            )
        ctx = self.rt.context(s, instruction)
        ctx.add_user_message(
            "\n".join(
                [
                    s["evidence"],
                    s["repro_content"],
                    s["repro_output"],
                    *s["reflections"][-3:],
                ]
            )
        )
        retries = self.cfg.max_syntax_retries if self.cfg.enable_verify_loop else 0
        for attempt in range(retries + 1):
            if attempt:
                self.rt.step(s)
                s["syntax_retries"] += 1
            reply = await self.rt.complete(s, "patch", ctx)
            edits = _edits(reply)
            error = await self._apply(s, edits)
            if not error:
                break
            # A failed later block must not leave earlier edits on disk.
            await self._rollback(s)
            if attempt == retries:
                raise RunFailure("patch_apply_error", error)
            ctx.add_user_message(
                f"All edits rolled back. Correct the following error and resend all edits:\n"
                f"{error}\nRejected edits:\n{self.rt.clip(json.dumps(edits, ensure_ascii=False))}"
            )
        s["decision"] = None
        if self.cfg.enable_hitl:
            if s["steps"] >= self.cfg.max_steps:
                raise RunFailure("budget_exceeded", "max_steps reached before human review")
            s["status"] = "paused"
        elif not self.cfg.enable_verify_loop:
            s["status"] = "patched"

    async def human_review(self, s: AgentState) -> None:
        decision = s["decision"]
        if decision == "approve":
            if s["patch_diff"] != await self.rt.tool(s, "git_diff"):
                raise RunFailure(
                    "patch_apply_error", "Workspace changed after review was requested"
                )
            s["status"] = "running" if self.cfg.enable_verify_loop else "patched"
            return

        s["attempts"] = [
            *s["attempts"],
            {
                "diff": s["patch_diff"],
                "outcome": str(decision),
                "output": s["feedback"],
            },
        ]
        await self._rollback(s, restore_repro=decision == "revise")
        if decision == "abort":
            s["status"] = "aborted"
            return
        self._retry(s)
        s["status"] = "running"
        s["reflections"] = [*s["reflections"], "Reviewer: " + self.rt.clip(s["feedback"])]

    async def verify(self, s: AgentState) -> None:
        pytest = f"{self._python(s)} -B -m pytest -q"
        output = []
        outcome = "passed"
        if s["reproduced"]:
            repro = s["repro_path"]
            path = self.repo.repo_root / repro
            if not path.is_file() or path.read_text(encoding="utf-8") != s["repro_content"]:
                raise RunFailure("repro_failed", "Reproducer changed before verification")
            baseline = s.get("repro_baseline", {})
            if "failed" not in baseline.values():
                raise RunFailure("repro_failed", "Missing per-test baseline. Start a new run.")
            result, observed = await self._run_repro(s)
            # All cases that ran must still run. In particular a skip, xfail or
            # renamed parameter cannot replace the specific failure being fixed.
            missing = [
                f"{node}: {observed.get(node, 'missing')} (expected passed)"
                for node, status in baseline.items()
                if status in {"failed", "passed"} and observed.get(node) != "passed"
            ]
            output.extend(missing[:8])
            output.append(result["output"])
            if result["timed_out"]:
                outcome = "timeout"
            elif result["exit_code"] != 0 or missing:
                outcome = "regression_broken"
            pytest += f" --ignore={repro}"

        if outcome == "passed":
            result = await self._command(s, s["regression_command"] or pytest)
            output.append(result["output"])
            # A project may have no other tests. An explicit command must pass.
            no_other_tests = (
                result["exit_code"] == 5 and not s["regression_command"] and s["reproduced"]
            )
            if result["timed_out"]:
                outcome = "timeout"
            elif result["exit_code"] != 0 and not no_other_tests:
                outcome = "regression_broken"
        if outcome == "passed" and await self.rt.tool(s, "git_diff") != s["patch_diff"]:
            outcome = "regression_broken"
            output.append("Tracked files changed during verification")
        s["attempts"] = [
            *s["attempts"],
            {
                "diff": s["patch_diff"],
                "outcome": outcome,
                "output": self.rt.clip("\n".join(output)),
            },
        ]
        if outcome == "passed":
            s["status"] = "succeeded"

    def _retry(self, s: AgentState) -> None:
        if s["patch_retries"] >= self.cfg.max_patch_retries:
            last = s["attempts"][-1]
            reason = last["outcome"] if last["outcome"] != "revise" else "budget_exceeded"
            raise RunFailure(reason, "max_patch_retries reached. " + last["output"])
        s["patch_retries"] += 1

    async def reflect(self, s: AgentState) -> None:
        await self._rollback(s)
        self._retry(s)
        last = s["attempts"][-1]
        ctx = self.rt.context(
            s,
            "Summarize the root cause and one specific correction in 120 "
            "words or fewer. Start with RELOCATE if the wrong source was selected, otherwise PATCH.",
        )
        ctx.add_user_message(f"{self.rt.clip(last['diff'])}\n{last['output']}")
        reply = await self.rt.complete(s, "reflect", ctx)
        note = truncate_tool_output(reply.content.strip() or last["output"], 1000)
        s["reflections"] = [*s["reflections"], note]
        s["relocate"] = note.upper().startswith("RELOCATE")
