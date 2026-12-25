"""Integration tests verifying official MCP 2.x servers and MCPToolset dispatch."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

from repo_healer.mcp_servers import (
    MCPToolset,
    create_repo_intel_server,
    create_sandbox_exec_server,
)
from repo_healer.retrieval.hybrid import HybridCodeRetriever
from repo_healer.sandbox.backend import CommandResult, LocalSubprocessSandbox


async def test_git_commands_inherit_sandbox_timeout_and_report_expiry(tmp_path: Path):
    sandbox = LocalSubprocessSandbox(tmp_path)
    run = AsyncMock(return_value=CommandResult(command="git", exit_code=124, timed_out=True))
    sandbox.run_command = run
    tools = MCPToolset()
    tools.register_inprocess(create_sandbox_exec_server(sandbox, default_timeout_sec=77))
    try:
        await tools.discover_tools()
        assert await tools.call_tool("git_diff", {}) == "ERROR: git diff timed out after 77s"
        assert json.loads(await tools.call_tool("git_reset_checkpoint", {}))["timed_out"]
        assert [c.kwargs["timeout_sec"] for c in run.await_args_list] == [77, 77]
    finally:
        await tools.close()


async def test_mcp_toolset_discovers_and_executes_all_eleven_tools(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text(
        "def compute_total(price: int, qty: int) -> int:\n"
        "    # Intentional bug: adds instead of multiplying\n"
        "    return price + qty\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "t@t.local"], cwd=tmp_path, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.name", "Tester"], cwd=tmp_path, check=True, capture_output=True
    )
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    retriever = HybridCodeRetriever(tmp_path)
    retriever.build_index(include_vectors=False)

    async with LocalSubprocessSandbox(tmp_path) as sandbox:
        toolset = MCPToolset()
        toolset.register_inprocess(create_repo_intel_server(retriever))
        toolset.register_inprocess(create_sandbox_exec_server(sandbox))

        names = await toolset.discover_tools()
        assert set(names) == {
            "get_repo_map",
            "hybrid_search",
            "get_symbol_definition",
            "get_symbol_references",
            "read_file_range",
            "list_files",  # ← 新增这一行
            "run_command",
            "apply_search_replace",
            "create_repro_test",
            "git_diff",
            "git_reset_checkpoint",
        }

        # Least-privilege allowlist check (Locate phase must only see read-only tools)
        readonly = toolset.openai_tools(
            allowlist={"get_repo_map", "hybrid_search", "read_file_range"}
        )
        assert len(readonly) == 3
        assert all(t["type"] == "function" for t in readonly)

        # End-to-end tool calls through MCP protocol
        search_out = await toolset.call_tool(
            "hybrid_search", {"query": "compute_total price qty", "mode": "bm25_ast", "top_k": 3}
        )
        hits = json.loads(search_out)
        assert hits[0]["file_path"] == "app.py"

        file_out = await toolset.call_tool(
            "read_file_range", {"path": "app.py", "start_line": 1, "end_line": 5}
        )
        assert "return price + qty" in file_out
        files_out = await toolset.call_tool("list_files", {})
        assert json.loads(files_out) == ["app.py"]

        # 顺手验一下 prefix 前缀过滤功能（找不到匹配前缀时返回空列表）
        empty_out = await toolset.call_tool("list_files", {"prefix": "other_dir/"})
        assert json.loads(empty_out) == []

        edit_out = await toolset.call_tool(
            "apply_search_replace",
            {
                "path": "app.py",
                "search_block": "    return price + qty",
                "replace_block": "    return price * qty",
            },
        )
        assert json.loads(edit_out)["ok"] is True

        run_out = await toolset.call_tool(
            "run_command",
            {"cmd": f'"{sys.executable}" -c "import app; assert app.compute_total(4, 5) == 20"'},
        )
        assert json.loads(run_out)["exit_code"] == 0

        diff_out = await toolset.call_tool("git_diff", {})
        assert "+    return price * qty" in diff_out

        reset_out = await toolset.call_tool("git_reset_checkpoint", {})
        assert json.loads(reset_out)["ok"] is True
        assert await toolset.call_tool("git_diff", {}) == "(no uncommitted changes)"


async def test_unknown_tool_returns_error_message() -> None:
    toolset = MCPToolset()
    result = await toolset.call_tool("Teddy", {})  # 空1：随便编一个不存在的工具名
    assert "ERROR: Unknown MCP tool " in result  # 空2：提示去看 client.py 第117行返回了什么关键词


async def test_model_sees_real_mcp_argument_names_and_required_fields(tmp_path: Path) -> None:
    tools = MCPToolset()
    tools.register_inprocess(create_repo_intel_server(HybridCodeRetriever(tmp_path)))
    tools.register_inprocess(create_sandbox_exec_server(LocalSubprocessSandbox(tmp_path)))
    await tools.discover_tools()
    schemas = {
        item["function"]["name"]: item["function"]["parameters"] for item in tools.openai_tools()
    }
    for tool, required in {
        "read_file_range": {"path"},
        "hybrid_search": {"query"},
        "get_symbol_definition": {"symbol_name"},
        "create_repro_test": {"path", "content"},
        "apply_search_replace": {"path", "search_block", "replace_block"},
    }.items():
        assert set(schemas[tool]["required"]) == required
        assert all(schemas[tool]["properties"][key]["type"] == "string" for key in required)
    assert schemas["read_file_range"]["properties"]["start_line"]["type"] == "integer"
    assert schemas["git_diff"]["properties"] == {}
    await tools.close()
