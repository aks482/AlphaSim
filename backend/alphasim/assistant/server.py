"""Exposes tools.py to the Claude Agent SDK as an in-process tool server named "alphasim"."""

from __future__ import annotations

import asyncio
import json

from claude_agent_sdk import create_sdk_mcp_server, tool

from alphasim.assistant.tools import TOOLS, ToolContext, ToolError, ToolSpec, call

SERVER_NAME = "alphasim"


def tool_name(name: str) -> str:
    """A tool's name as the agent sees it."""
    return f"mcp__{SERVER_NAME}__{name}"


def _wrap(spec: ToolSpec, ctx: ToolContext):
    @tool(spec.name, spec.description, spec.schema)
    async def handler(args: dict) -> dict:
        try:
            # Simulations take seconds and sweeps minutes, so they run off the event loop.
            result = await asyncio.to_thread(call, spec.name, args or {}, ctx)
        except ToolError as exc:
            return {"content": [{"type": "text", "text": str(exc)}], "is_error": True}
        except Exception as exc:  # A bug in a tool is reported to the model, not raised into the SDK.
            return {"content": [{"type": "text", "text": f"{spec.name} failed: {type(exc).__name__}: {exc}"}], "is_error": True}
        return {"content": [{"type": "text", "text": json.dumps(result, default=str)}]}

    return handler


def build_server(ctx: ToolContext):
    """The tool server for one chat. Its tools report events through ctx.emit."""
    return create_sdk_mcp_server(name=SERVER_NAME, version="1.0.0", tools=[_wrap(spec, ctx) for spec in TOOLS])
