"""One chat with the assistant.

A session owns a Claude Agent SDK client and translates between it and the panel:

    browser -> session    start, user message, answer to a permission request, stop, change mode or model
    session -> browser    small JSON events: text as it streams, tool calls and results, simulations the
                          tools ran, permission requests, the turn's cost, errors

Research tools and file reads run without asking. Anything else the agent wants to do (edit a
file, run a command that changes something) is sent to the panel as a permission request and
waits there; closing the panel denies whatever is waiting.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
import warnings
from typing import Any, Awaitable, Callable

from alphasim.assistant import context
from alphasim.assistant.tools import DEFAULT_DATASET, ToolContext
from alphasim.config import data_dir, home

MODES = ("default", "acceptEdits", "plan")
MAX_TURNS = 80
MAX_TEXT = 6000            # Characters of a tool's input or result sent to the panel.
APP_NAME = "alphasim-assistant/0.1"

# Run without asking: the simulator's tools, and reading the project.
AUTO_ALLOWED = ["mcp__alphasim__*", "Read", "Glob", "Grep"]
# Removed or refused outright. Raw data and installed packages are never edited; the rest are
# agent features that need a terminal or a cloud account and make no sense in this panel.
DISALLOWED = [
    "Edit(/data/**)", "Edit(/backend/.venv/**)", "Edit(/frontend/node_modules/**)",
    "AskUserQuestion", "CronCreate", "CronDelete", "CronList", "RemoteTrigger", "PushNotification", "ScheduleWakeup",
    "SendToProject", "SendToProjectContext", "DesignSync", "EnterWorktree", "ExitWorktree", "ReportFindings",
]

Send = Callable[[dict], Awaitable[None]]


# ------------------------------------------------------------------ the assistant's own chats
#
# Claude Code keeps every session for a project folder in one place, including the user's own
# sessions from a terminal or editor. The panel must never list or resume those, so the chats it
# starts are recorded here and nothing else is ever offered or accepted.


def _registry_path():
    return data_dir() / "assistant" / "sessions.json"


def known_sessions() -> dict[str, dict]:
    path = _registry_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def record_session(session_id: str | None, title: str = "") -> None:
    """Note that a chat belongs to the assistant, or that it was just used."""
    if not session_id:
        return
    sessions = known_sessions()
    entry = sessions.get(session_id, {"title": "", "created": time.time()})
    entry["title"] = entry["title"] or " ".join(title.split())[:80]
    entry["modified"] = time.time()
    sessions[session_id] = entry
    path = _registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(sessions, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def project_skills() -> list[str]:
    """Names of the skills in this project's .claude/skills/."""
    folder = home() / ".claude" / "skills"
    if not folder.exists():
        return []
    return sorted(p.name for p in folder.iterdir() if (p / "SKILL.md").exists())


def build_options(ctx: ToolContext, can_use_tool, resume: str | None = None, mode: str = "default", model: str | None = None):
    """The SDK options for one chat."""
    from claude_agent_sdk import ClaudeAgentOptions

    from alphasim.assistant.server import SERVER_NAME, build_server

    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}'. Use one of: {', '.join(MODES)}")
    with warnings.catch_warnings():
        # The SDK warns that auto-allowed tools skip the callback, which is the intent here.
        warnings.simplefilter("ignore")
        return ClaudeAgentOptions(
            system_prompt={"type": "preset", "preset": "claude_code", "append": context.system_append(ctx.load())},
            cwd=str(home()),
            setting_sources=["project"],            # CLAUDE.md and .claude/skills of this project, not the user's own setup.
            skills=project_skills(),
            mcp_servers={SERVER_NAME: build_server(ctx)},
            strict_mcp_config=True,                 # No connectors from the user's Claude account.
            allowed_tools=list(AUTO_ALLOWED),
            disallowed_tools=list(DISALLOWED),
            permission_mode=mode,
            can_use_tool=can_use_tool,
            include_partial_messages=True,
            max_turns=MAX_TURNS,
            resume=resume,
            model=model or None,
            env={"ENABLE_TOOL_SEARCH": "false", "CLAUDE_AGENT_SDK_CLIENT_APP": APP_NAME},
        )


def format_prompt(text: str, app_context: dict | None) -> str:
    """The user's message with what they're looking at in the app, like an editor selection."""
    text = text.strip()
    if not app_context:
        return text
    lines = [f"{key}: {value}" for key, value in app_context.items() if value not in (None, "", {}, [])]
    if not lines:
        return text
    block = "<app_context>\nWhat the user has open in the app right now. Use it if their message refers to it.\n" \
            + "\n".join(lines) + "\n</app_context>"
    # A slash command must start the message, so its context follows it.
    return f"{text}\n\n{block}" if text.startswith("/") else f"{block}\n\n{text}"


def _clip(value: Any) -> Any:
    """Tool inputs and results can be whole files; the panel gets the start of long strings."""
    if isinstance(value, str):
        return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + f"\n… ({len(value) - MAX_TEXT} more characters)"
    if isinstance(value, dict):
        return {k: _clip(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clip(v) for v in value]
    return value


def _result_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for item in content:
        if isinstance(item, dict):
            parts.append(item.get("text") if item.get("type") == "text" else f"[{item.get('type', 'content')}]")
        else:
            parts.append(str(item))
    return "\n".join(p for p in parts if p)


def _blocks(content: Any) -> list[dict]:
    """Content blocks as plain dicts, whether they came from the SDK's classes or a stored transcript."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    out = []
    for block in content or []:
        if isinstance(block, dict):
            out.append(block)
            continue
        name = type(block).__name__
        if name == "TextBlock":
            out.append({"type": "text", "text": block.text})
        elif name == "ToolUseBlock":
            out.append({"type": "tool_use", "id": block.id, "name": block.name, "input": block.input})
        elif name == "ToolResultBlock":
            out.append({"type": "tool_result", "tool_use_id": block.tool_use_id, "content": block.content, "is_error": block.is_error})
    return out


def block_events(role: str, content: Any) -> list[dict]:
    """Panel events for one assistant or user message's content."""
    events = []
    for block in _blocks(content):
        kind = block.get("type")
        if kind == "text" and block.get("text", "").strip():
            events.append({"type": "text" if role == "assistant" else "user", "text": block["text"]})
        elif kind == "tool_use" and role == "assistant":
            events.append({"type": "tool_start", "id": block["id"], "name": block["name"], "input": _clip(block.get("input") or {})})
        elif kind == "tool_result":
            events.append({"type": "tool_result", "id": block.get("tool_use_id"), "ok": not block.get("is_error"),
                           "text": _clip(_result_text(block.get("content")))})
    return events


def translate(message: Any) -> list[dict]:
    """Panel events for one message from the SDK. Unknown message types produce nothing."""
    name = type(message).__name__
    if name == "StreamEvent":
        event = message.event
        if message.parent_tool_use_id is None and event.get("type") == "content_block_delta":
            delta = event.get("delta", {})
            if delta.get("type") == "text_delta" and delta.get("text"):
                return [{"type": "text_delta", "text": delta["text"]}]
        return []
    if name == "AssistantMessage":
        nested = message.parent_tool_use_id is not None      # A subagent's message: show its tools, not its prose.
        events = [e for e in block_events("assistant", message.content) if not (nested and e["type"] == "text")]
        if message.error:
            events.append({"type": "error", "text": f"The model returned an error: {message.error}"})
        return events
    if name == "UserMessage":
        return [e for e in block_events("user", message.content) if e["type"] == "tool_result"]
    if name == "SystemMessage":
        data = message.data or {}
        if message.subtype == "init":
            return [{"type": "init", "session_id": data.get("session_id"), "model": data.get("model"),
                     "mode": data.get("permissionMode")}]
        if message.subtype == "status" and data.get("permissionMode"):
            return [{"type": "mode", "mode": data["permissionMode"]}]
        return []
    if name == "ResultMessage":
        return [{"type": "result", "session_id": message.session_id, "is_error": bool(message.is_error),
                 "subtype": message.subtype, "turns": message.num_turns, "cost_usd": message.total_cost_usd,
                 "duration_ms": message.duration_ms,
                 "text": message.result if message.is_error else None}]
    if name == "RateLimitEvent":
        info = message.rate_limit_info
        if info.status != "allowed":
            return [{"type": "notice", "text": "Your Claude usage limit is close." if info.status == "allowed_warning"
                     else "Your Claude usage limit has been reached.", "resets_at": info.resets_at}]
    return []


def history_events(messages: list) -> list[dict]:
    """Panel events for a stored chat, from the SDK's get_session_messages()."""
    events: list[dict] = []
    for item in messages:
        if item.parent_tool_use_id is not None:
            continue
        content = item.message.get("content") if isinstance(item.message, dict) else None
        for event in block_events(item.type, content):
            if event["type"] == "user":
                # The stored prompt includes the app context block; the panel shows only what was typed.
                text = event["text"]
                if "<app_context>" in text and "</app_context>" in text:
                    text = (text.split("<app_context>")[0] + text.split("</app_context>")[-1]).strip()
                if not text or text.startswith("<"):   # Injected notes such as command output, not something the user typed.
                    continue
                event = {"type": "user", "text": text}
            events.append(event)
    return events


class AssistantSession:
    """One chat. `send` delivers an event to the panel; `client_factory` builds the SDK client (tests pass a fake)."""

    def __init__(self, send: Send, dataset: str = DEFAULT_DATASET, source=None, client_factory=None):
        self._send = send
        self._loop = asyncio.get_running_loop()
        self._client_factory = client_factory
        self._client = None
        self._turn: asyncio.Task | None = None
        self._pending: dict[str, asyncio.Future] = {}
        self._always: set[str] = set()
        self._closed = False
        self._cancel_tools = False
        self._last_notice: str | None = None
        self._stopping = False
        self._title = ""
        self.ctx = ToolContext(emit=self._emit_from_any_thread, dataset=dataset, source=source,
                               cancelled=lambda: self._cancel_tools)

    # ------------------------------------------------------------ events

    def _emit_from_any_thread(self, event: dict) -> None:
        """Tools run on worker threads, so their events are handed to the event loop."""
        if not self._closed:
            self._loop.call_soon_threadsafe(lambda: self._loop.create_task(self._safe_send(event)))

    async def _safe_send(self, event: dict) -> None:
        if self._closed:
            return
        try:
            await self._send(event)
        except Exception:      # The panel went away; the session is closed by its owner.
            self._closed = True

    # ------------------------------------------------------------ lifecycle

    async def start(self, resume: str | None = None, mode: str = "default", model: str | None = None) -> None:
        if resume and resume not in known_sessions():
            raise ValueError("That chat isn't one of the assistant's, so it can't be reopened here.")
        options = build_options(self.ctx, self._can_use_tool, resume, mode, model)
        if self._client_factory is not None:
            self._client = self._client_factory(options)
        else:
            from claude_agent_sdk import ClaudeSDKClient

            self._client = ClaudeSDKClient(options=options)
        await self._client.connect()
        await self._safe_send({"type": "ready", "resumed": resume, "mode": mode, "skills": project_skills()})

    async def close(self) -> None:
        self._closed = True
        self._cancel_tools = True
        for future in self._pending.values():
            if not future.done():
                future.set_result(("deny", "The panel was closed before this was answered."))
        self._pending.clear()
        if self._turn and not self._turn.done():
            self._turn.cancel()
        if self._client is not None:
            try:
                await self._client.disconnect()
            except Exception:
                pass
            self._client = None

    @property
    def busy(self) -> bool:
        return self._turn is not None and not self._turn.done()

    # ------------------------------------------------------------ a turn

    async def user_message(self, text: str, app_context: dict | None = None) -> None:
        if self._client is None:
            await self._safe_send({"type": "error", "text": "The assistant isn't connected. Start a new chat."})
            return
        if self.busy:
            await self._safe_send({"type": "error", "text": "Still working on the previous message. Press Stop to interrupt it."})
            return
        if not text.strip():
            return
        self._cancel_tools = False
        self._stopping = False
        self._title = self._title or text
        self._turn = asyncio.create_task(self._run_turn(format_prompt(text, app_context)))

    async def _run_turn(self, prompt: str) -> None:
        try:
            await self._client.query(prompt)
            async for message in self._client.receive_response():
                for event in translate(message):
                    if event["type"] == "notice":
                        # The SDK repeats a usage warning with every step; the panel shows it when it changes.
                        if event["text"] == self._last_notice:
                            continue
                        self._last_notice = event["text"]
                    elif event["type"] in ("init", "result"):
                        record_session(event["session_id"], self._title)
                        if event["type"] == "result" and self._stopping:
                            # The user pressed Stop; the SDK reports that as an error, which it isn't.
                            event = {**event, "is_error": False, "stopped": True, "text": None}
                    await self._safe_send(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._safe_send({"type": "error", "text": _explain(exc)})
        finally:
            await self._safe_send({"type": "idle"})

    async def interrupt(self) -> None:
        self._cancel_tools = True
        self._stopping = self.busy
        for future in self._pending.values():
            if not future.done():
                future.set_result(("deny", "The user stopped the assistant."))
        if self._client is not None and self.busy:
            await self._client.interrupt()

    async def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            await self._safe_send({"type": "error", "text": f"Unknown mode '{mode}'."})
            return
        if self._client is not None:
            await self._client.set_permission_mode(mode)
        await self._safe_send({"type": "mode", "mode": mode})

    async def set_model(self, model: str | None) -> None:
        if self._client is not None:
            await self._client.set_model(model or None)
        await self._safe_send({"type": "model", "model": model or None})

    # ------------------------------------------------------------ permissions

    async def _can_use_tool(self, tool_name: str, tool_input: dict, permission_context: Any):
        from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

        if tool_name in self._always:
            return PermissionResultAllow(updated_input=tool_input)
        if self._closed:
            return PermissionResultDeny(message="The panel is closed, so nobody can approve this.")
        request_id = uuid.uuid4().hex[:12]
        future: asyncio.Future = self._loop.create_future()
        self._pending[request_id] = future
        await self._safe_send({
            "type": "permission_request", "id": request_id, "tool": tool_name, "input": _clip(tool_input),
            "title": getattr(permission_context, "title", None), "reason": getattr(permission_context, "decision_reason", None),
        })
        try:
            decision, message = await future
        finally:
            self._pending.pop(request_id, None)
        await self._safe_send({"type": "permission_resolved", "id": request_id, "decision": decision})
        if decision == "always":
            self._always.add(tool_name)
        if decision in ("allow", "always"):
            return PermissionResultAllow(updated_input=tool_input)
        return PermissionResultDeny(message=message or "The user denied this.")

    def answer_permission(self, request_id: str, decision: str, message: str = "") -> bool:
        """Resolve a waiting permission request. Returns False if it isn't waiting any more."""
        future = self._pending.get(request_id)
        if future is None or future.done() or decision not in ("allow", "always", "deny"):
            return False
        future.set_result((decision, message))
        return True


def _explain(exc: Exception) -> str:
    name = type(exc).__name__
    if name == "CLINotFoundError":
        return "Claude Code wasn't found on this machine. Install it and sign in, then start a new chat."
    text = str(exc) or name
    if "login" in text.lower() or "authenticat" in text.lower() or "api key" in text.lower():
        return f"Claude isn't signed in on this machine. Run `claude` in a terminal and sign in, or set ANTHROPIC_API_KEY. ({text})"
    return f"The assistant stopped with an error: {text}"


def past_sessions(limit: int = 30) -> list[dict]:
    """The assistant's earlier chats, newest first. Other Claude Code sessions in this project aren't included."""
    chats = [{"id": session_id, "title": entry.get("title") or "Chat", "modified": entry.get("modified", 0)}
             for session_id, entry in known_sessions().items()]
    return sorted(chats, key=lambda chat: -chat["modified"])[:limit]


def session_history(session_id: str) -> list[dict]:
    """A past chat's messages as panel events. Raises KeyError for anything that isn't the assistant's chat."""
    from claude_agent_sdk import get_session_messages

    if session_id not in known_sessions():
        raise KeyError(session_id)
    return history_events(get_session_messages(session_id, directory=str(home())))


def available() -> tuple[bool, str]:
    """Whether the SDK can be used, and if not, what to do about it."""
    try:
        import claude_agent_sdk  # noqa: F401
    except ImportError:
        return False, 'The assistant needs the Claude Agent SDK. In backend/, run: .venv\\Scripts\\pip install -e ".[assistant]"'
    return True, ""


