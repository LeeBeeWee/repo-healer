"""Unified MCP toolset adapter supporting in-process MCPServer and stdio ClientSession."""

from __future__ import annotations

import inspect
import json
from contextlib import AsyncExitStack
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver import MCPServer


def _extract_result_text(result: Any) -> str:
    """Normalize MCP CallToolResult (or raw return value) to plain string for LLM consumption."""
    if isinstance(result, str):
        return result
    content = getattr(result, "content", None)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str):
                parts.append(text)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False, indent=2)
    return str(result)


class MCPToolset:
    """Binds one or more MCP servers and exposes OpenAI-compatible tool definitions & dispatch.

    Supports both:
      - `register_inprocess(server)`: calls official `MCPServer.list_tools()` / `call_tool()`
        in-process (zero IPC latency for concurrent eval workers & unit tests).
      - `connect_stdio(params)`: spawns an external MCP server over standard stdio JSON-RPC.
    """

    def __init__(self) -> None:
        self._inprocess_servers: list[MCPServer] = []
        self._stdio_sessions: list[ClientSession] = []
        self._exit_stack: AsyncExitStack | None = None
        self._tool_routes: dict[str, tuple[str, Any]] = {}
        self._tool_schemas: dict[str, dict[str, Any]] = {}

    def register_inprocess(self, server: MCPServer) -> None:
        self._inprocess_servers.append(server)

    async def connect_stdio(self, params: StdioServerParameters) -> None:
        if self._exit_stack is None:
            self._exit_stack = AsyncExitStack()
            await self._exit_stack.__aenter__()
        read_stream, write_stream = await self._exit_stack.enter_async_context(
            stdio_client(params)
        )
        session = await self._exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await session.initialize()
        self._stdio_sessions.append(session)

    async def discover_tools(self) -> list[str]:
        """Query all connected MCP servers and cache tool schemas + dispatch routes."""
        self._tool_routes.clear()
        self._tool_schemas.clear()

        for server in self._inprocess_servers:
            tools_res = server.list_tools()
            tools = await tools_res if inspect.isawaitable(tools_res) else tools_res
            for tool in tools:
                self._register_tool(tool, ("inprocess", server))

        for session in self._stdio_sessions:
            list_res = await session.list_tools()
            for tool in list_res.tools:
                self._register_tool(tool, ("stdio", session))

        return sorted(self._tool_routes.keys())

    def _register_tool(self, tool: Any, route: tuple[str, Any]) -> None:
        name = tool.name
        description = getattr(tool, "description", "") or ""
        # SDK 2.x exposes snake_case Python fields. Older clients use the wire alias.
        input_schema = getattr(tool, "input_schema", None)
        if input_schema is None:
            input_schema = getattr(tool, "inputSchema", None)
        if not isinstance(input_schema, dict) or input_schema.get("type") != "object":
            raise ValueError(f"Missing or invalid input schema for MCP tool {name}")
        self._tool_routes[name] = route
        self._tool_schemas[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": input_schema,
            },
        }

    def openai_tools(self, allowlist: set[str] | None = None) -> list[dict[str, Any]]:
        """Export OpenAI function-calling tool schemas, optionally scoped by least privilege."""
        if allowlist is None:
            return [self._tool_schemas[k] for k in sorted(self._tool_schemas)]
        return [
            self._tool_schemas[k]
            for k in sorted(self._tool_schemas)
            if k in allowlist
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Dispatch a tool call through the bound MCP server or stdio session."""
        if name not in self._tool_routes:
            return f"ERROR: Unknown MCP tool '{name}'."

        mode, target = self._tool_routes[name]
        try:
            if mode == "inprocess":
                res = target.call_tool(name, arguments)
                if inspect.isawaitable(res):
                    res = await res
                return _extract_result_text(res)
            res = await target.call_tool(name, arguments)
            return _extract_result_text(res)
        except Exception as exc:
            return f"ERROR executing MCP tool '{name}': {exc}"

    async def close(self) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
        self._stdio_sessions.clear()
