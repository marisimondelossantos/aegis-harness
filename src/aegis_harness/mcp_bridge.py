"""Fail-closed allowlisted MCP bridge with timeout, isError handling, and 16 KB output cap."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

LocalToolFn = Callable[[dict[str, Any]], str]
_MAX_MCP_OUTPUT_BYTES = 16 * 1024


def _clip_utf8(text: str, limit: int = _MAX_MCP_OUTPUT_BYTES) -> str:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= limit:
        return text
    return raw[:limit].decode("utf-8", errors="replace")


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
    """Enforces explicit tool allowlists (fail-closed by default) across local and stdio MCP."""

    def __init__(
        self,
        *,
        allowlist: set[str] | None = None,
        allow_all: bool = False,
    ) -> None:
        self._allow_all = allow_all
        self.allowlist: set[str] = set(allowlist) if allowlist is not None else set()
        self._local_tools: dict[str, LocalToolFn] = {"context_search": _default_context_search}

    def register_tool(self, name: str, fn: LocalToolFn) -> None:
        """Register an in-process MCP-compatible tool handler."""
        self._local_tools[name] = fn

    def _check_allowed(self, tool_name: str) -> None:
        if self._allow_all:
            return
        if tool_name not in self.allowlist:
            raise PermissionError(f"Tool {tool_name!r} is not in the MCP allowlist.")

    def call_local(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Invoke a registered local tool after allowlist verification."""
        self._check_allowed(tool_name)
        if tool_name not in self._local_tools:
            raise KeyError(f"Unknown MCP tool: {tool_name!r}")
        return _clip_utf8(self._local_tools[tool_name](arguments))

    async def call_stdio_tool(
        self,
        command: str,
        args: list[str],
        tool_name: str,
        arguments: dict[str, Any],
        *,
        timeout_seconds: float = 15.0,
    ) -> str:
        """Invoke a tool on a live stdio MCP server with timeout, isError check, and output cap."""
        self._check_allowed(tool_name)
        if timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive.")

        async def _invoke() -> str:
            from mcp import ClientSession
            from mcp.client.stdio import StdioServerParameters, stdio_client

            params = StdioServerParameters(command=command, args=args)
            is_err = False
            joined = ""
            async with stdio_client(params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments)
                    parts: list[str] = []
                    for block in result.content:
                        text = getattr(block, "text", None)
                        parts.append(str(text) if text is not None else str(block))
                    joined = _clip_utf8("\n".join(parts))
                    is_err = bool(
                        getattr(result, "is_error", False) or getattr(result, "isError", False)
                    )
            if is_err:
                raise RuntimeError(f"MCP tool {tool_name!r} returned error: {joined}")
            return joined

        return await asyncio.wait_for(_invoke(), timeout=timeout_seconds)
