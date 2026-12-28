"""Allowlisted MCP bridge supporting local registered tools and live MCP SDK v2 stdio."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

LocalToolFn = Callable[[dict[str, Any]], str]


def _default_context_search(args: dict[str, Any]) -> str:
    query = str(args.get("query", "")).strip()
    return json.dumps(
        {
            "source": "contextkit-stub",
            "query": query,
            "citations": ["ctx-rrf-fusion", "ctx-sandbox-policy"],
            "snippet": (
                "Hybrid BM25+vector RRF (k=60) keeps context under budget; "
                "untrusted code executes in --network none sandboxes."
            ),
        },
        ensure_ascii=False,
    )


class MCPBridge:
    """Enforces explicit tool allowlists across local and stdio MCP v2 tool calls."""

    def __init__(self, *, allowlist: set[str] | None = None) -> None:
        self.allowlist: set[str] | None = set(allowlist) if allowlist is not None else None
        self._local_tools: dict[str, LocalToolFn] = {"context_search": _default_context_search}

    def register_tool(self, name: str, fn: LocalToolFn) -> None:
        """Register an in-process MCP-compatible tool handler."""
        self._local_tools[name] = fn

    def _check_allowed(self, tool_name: str) -> None:
        if self.allowlist is not None and tool_name not in self.allowlist:
            raise PermissionError(f"Tool {tool_name!r} is not in the MCP allowlist.")

    def call_local(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Invoke a registered local tool after allowlist verification."""
        self._check_allowed(tool_name)
        if tool_name not in self._local_tools:
            raise KeyError(f"Unknown MCP tool: {tool_name!r}")
        return self._local_tools[tool_name](arguments)

    async def call_stdio_tool(
        self,
        command: str,
        args: list[str],
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:
        """Invoke a tool on a live stdio MCP server via the official MCP SDK v2 client."""
        self._check_allowed(tool_name)
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        params = StdioServerParameters(command=command, args=args)
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                parts: list[str] = []
                for block in result.content:
                    text = getattr(block, "text", None)
                    parts.append(str(text) if text is not None else str(block))
                return "\n".join(parts)
