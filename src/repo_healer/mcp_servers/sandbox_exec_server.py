"""Standard MCP Server exposing isolated sandbox execution, safe editing, and git rollback tools."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from repo_healer.sandbox.backend import (
    DockerSandboxBackend,
    LocalSubprocessSandbox,
    SandboxBackend,
)


def create_sandbox_exec_server(
    sandbox: SandboxBackend,
    *,
    default_timeout_sec: int = 120,
) -> MCPServer:
    """Create a standard MCPServer for isolated execution, SEARCH/REPLACE edits, and git rollback."""
    server = MCPServer(
        name="sandbox-exec-mcp",
        instructions=(
            "Sandboxed execution and code editing tools: isolated command execution, "
            "syntax-checked SEARCH/REPLACE code editing, reproduction test creation, "
            "git diff inspection, and clean git checkpoint rollback."
        ),
    )

    @server.tool(
        description=(
            "Execute a shell command inside the isolated sandbox with hard timeout "
            "and head/tail output truncation."
        )
    )
    async def run_command(cmd: str, timeout_sec: int = default_timeout_sec) -> str:
        result = await sandbox.run_command(cmd, timeout_sec=timeout_sec)
        return json.dumps(
            {
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "duration_ms": result.duration_ms,
                "truncated": result.truncated,
                "output": result.format_for_agent(max_chars=sandbox.output_max_chars),
            },
            ensure_ascii=False,
            indent=2,
        )

    @server.tool(
        description=(
            "Apply a targeted SEARCH/REPLACE edit to a repository file. "
            "Runs Python ast.parse syntax verification before writing to disk."
        )
    )
    def apply_search_replace(path: str, search_block: str, replace_block: str) -> str:
        res = sandbox.apply_search_replace(path, search_block, replace_block)
        return json.dumps(res.model_dump(), ensure_ascii=False, indent=2)

    @server.tool(
        description=(
            "Create a minimal reproduction test file after verifying Python syntax with ast.parse."
        )
    )
    def create_repro_test(path: str, content: str) -> str:
        res = sandbox.create_repro_test(path, content)
        return json.dumps(res.model_dump(), ensure_ascii=False, indent=2)

    @server.tool(
        description="Return the unified `git diff` of all uncommitted changes in the repo."
    )
    async def git_diff() -> str:
        try:
            diff = await sandbox.git_diff(timeout_sec=default_timeout_sec)
        except TimeoutError:
            return f"ERROR: git diff timed out after {default_timeout_sec}s"
        return diff or "(no uncommitted changes)"

    @server.tool(
        description=(
            "Rollback all uncommitted edits and untracked temporary files back to the clean "
            "repository checkpoint."
        )
    )
    async def git_reset_checkpoint() -> str:
        res = await sandbox.git_reset_checkpoint(timeout_sec=default_timeout_sec)
        return json.dumps(
            {
                "ok": res.exit_code == 0,
                "timed_out": res.timed_out,
                "exit_code": res.exit_code,
                "output": res.format_for_agent(max_chars=sandbox.output_max_chars),
            },
            ensure_ascii=False,
            indent=2,
        )

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sandbox-exec-mcp over stdio.")
    parser.add_argument("--repo", type=Path, required=True, help="Path to target repository")
    parser.add_argument("--backend", choices=["docker", "local"], default="local")
    parser.add_argument("--image", default="repo-healer-python:3.12")
    args = parser.parse_args()

    sandbox: SandboxBackend
    if args.backend == "docker":
        sandbox = DockerSandboxBackend(args.repo, image=args.image)
    else:
        sandbox = LocalSubprocessSandbox(args.repo)

    asyncio.run(sandbox.start())
    try:
        server = create_sandbox_exec_server(sandbox)
        server.run(transport="stdio")
    finally:
        asyncio.run(sandbox.close())


if __name__ == "__main__":
    main()
