"""Fail-closed MCP bridge with command/tool allowlists, depth limits, and bounded reads."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

LocalToolFn = Callable[[dict[str, Any]], str]
_MAX_MCP_OUTPUT_BYTES = 16 * 1024
_MAX_MCP_BLOCKS = 64
_MAX_ARG_DEPTH = 8


def _validate_depth(value: Any, max_depth: int = _MAX_ARG_DEPTH, _depth: int = 0) -> None:
    if _depth > max_depth:
        raise ValueError(f"MCP argument nesting exceeds maximum depth ({max_depth}).")
    if isinstance(value, dict):
        for v in value.values():
            _validate_depth(v, max_depth, _depth + 1)
    elif isinstance(value, list | tuple):
        for v in value:
            _validate_depth(v, max_depth, _depth + 1)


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
        allowed_commands: set[str] | None = None,
        allow_any_command: bool = False,
    ) -> None:
        self._allow_all = allow_all
        self._allow_any_command = allow_any_command
        self.allowlist: set[str] = set(allowlist) if allowlist is not None else set()
        self.allowed_commands: set[str] = (
            set(allowed_commands) if allowed_commands is not None else set()
        )
        self._local_tools: dict[str, LocalToolFn] = {"context_search": _default_context_search}

    def register_tool(self, name: str, fn: LocalToolFn) -> None:
        """Register an in-process MCP-compatible tool handler."""
        self._local_tools[name] = fn

    def _check_allowed(self, tool_name: str) -> None:
        if self._allow_all:
            return
        if tool_name not in self.allowlist:
            raise PermissionError(f"Tool {tool_name!r} is not in the MCP allowlist.")

    def _check_command_allowed(self, command: str) -> None:
        if self._allow_any_command:
            return
        resolved = str(Path(command))
        basename = Path(command).name.lower()
        for entry in self.allowed_commands:
            if os.sep in entry or "/" in entry:
                if command == entry or resolved == str(Path(entry)):
                    return
            elif basename == entry.lower() or command == entry:
                return
        raise PermissionError(
            f"MCP server command {command!r} is not in allowed_commands."
        )

    def call_local(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Invoke a registered local tool after allowlist and argument depth verification."""
        self._check_allowed(tool_name)
        _validate_depth(arguments)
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
        """Invoke a live stdio MCP server with command/tool allowlists and bounded output."""
        self._check_allowed(tool_name)
        self._check_command_allowed(command)
        _validate_depth(arguments)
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
                    buf = bytearray()
                    for idx, block in enumerate(result.content):
                        if idx >= _MAX_MCP_BLOCKS:
                            break
                        text = getattr(block, "text", None)
                        chunk = (str(text) if text is not None else str(block)).encode(
                            "utf-8", errors="replace"
                        )
                        if buf:
                            if len(buf) + 1 >= _MAX_MCP_OUTPUT_BYTES:
                                break
                            buf.append(ord("\n"))
                        remaining = _MAX_MCP_OUTPUT_BYTES - len(buf)
                        if remaining <= 0:
                            break
                        buf.extend(chunk[:remaining])
                        if len(buf) >= _MAX_MCP_OUTPUT_BYTES:
                            break
                    joined = buf.decode("utf-8", errors="replace")
                    is_err = bool(
                        getattr(result, "is_error", False) or getattr(result, "isError", False)
                    )
            if is_err:
                raise RuntimeError(f"MCP tool {tool_name!r} returned error: {joined}")
            return joined

        return await asyncio.wait_for(_invoke(), timeout=timeout_seconds)
