"""HTTP and WebSocket endpoints for the research assistant panel."""

from __future__ import annotations

from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from alphasim.assistant import memory, session as sessions
from alphasim.assistant.tools import DEFAULT_DATASET, TOOLS

router = APIRouter(prefix="/api/assistant")

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
MODELS = [
    {"id": "", "label": "Default (your Claude setting)"},
    {"id": "claude-fable-5-2", "label": "Fable 5.2 (most capable)"},
    {"id": "claude-opus-5-5", "label": "Opus 5.5"},
    {"id": "claude-sonnet-5-5", "label": "Sonnet 5.5 (faster)"},
    {"id": "claude-haiku-5-5", "label": "Haiku 5.5 (fastest)"},
]
MODE_LABELS = [
    {"id": "default", "label": "Ask before edits"},
    {"id": "acceptEdits", "label": "Accept edits"},
    {"id": "plan", "label": "Plan only"},
]

# Tests replace this to run a session against a fake SDK client.
client_factory = None


def is_local(url_or_host: str | None) -> bool:
    """Whether an Origin or Host header names this machine."""
    if not url_or_host:
        return False
    host = urlsplit(url_or_host if "//" in url_or_host else f"//{url_or_host}").hostname
    return host in LOCAL_HOSTS


def origin_allowed(headers) -> bool:
    """The assistant can edit files and run commands, so only this app's own pages may open a chat.

    A page on another site that connects to this server sends its own Origin and is refused. A
    request with no Origin isn't from a browser page, and a local program needs no permission
    from this check to do what it likes. The Host check stops a foreign name that resolves here.
    """
    origin = headers.get("origin")
    return is_local(headers.get("host")) and (origin is None or is_local(origin))


@router.get("/status")
def status() -> dict:
    ok, reason = sessions.available()
    return {
        "available": ok, "reason": reason, "models": MODELS, "modes": MODE_LABELS,
        "skills": sessions.project_skills(), "tools": [t.name for t in TOOLS],
    }


@router.get("/sessions")
def list_sessions() -> list[dict]:
    return sessions.past_sessions()


@router.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    ok, reason = sessions.available()
    if not ok:
        raise HTTPException(503, reason)
    try:
        return {"id": session_id, "events": sessions.session_history(session_id)}
    except (KeyError, FileNotFoundError, ValueError):
        raise HTTPException(404, "Chat not found") from None


@router.get("/memory")
def get_memory() -> dict:
    return {"learnings": memory.read_learnings(), "journal": memory.journal_entries()[-30:][::-1],
            "journal_entries": len(memory.journal_entries()), "experiments": memory.trial_count()}


@router.websocket("/ws")
async def chat(websocket: WebSocket) -> None:
    if not origin_allowed(websocket.headers):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    ok, reason = sessions.available()
    if not ok and client_factory is None:
        await websocket.send_json({"type": "error", "text": reason})
        await websocket.close()
        return

    current: sessions.AssistantSession | None = None

    async def send(event: dict) -> None:
        await websocket.send_json(event)

    try:
        while True:
            message = await websocket.receive_json()
            kind = message.get("type")
            if kind == "start":
                if current is not None:
                    await current.close()
                current = sessions.AssistantSession(send, dataset=message.get("dataset") or DEFAULT_DATASET,
                                                    client_factory=client_factory)
                try:
                    await current.start(message.get("resume"), message.get("mode") or "default", message.get("model"))
                except ValueError as exc:
                    await send({"type": "error", "text": str(exc)})
                    await current.close()
                    current = None
                except Exception as exc:
                    await send({"type": "error", "text": sessions._explain(exc)})
                    await current.close()
                    current = None
            elif current is None:
                await send({"type": "error", "text": "Start a chat first."})
            elif kind == "user":
                await current.user_message(str(message.get("text") or ""), message.get("context"))
            elif kind == "permission":
                current.answer_permission(str(message.get("id")), str(message.get("decision")), str(message.get("message") or ""))
            elif kind == "interrupt":
                await current.interrupt()
            elif kind == "set_mode":
                await current.set_mode(str(message.get("mode")))
            elif kind == "set_model":
                await current.set_model(message.get("model"))
    except WebSocketDisconnect:
        pass
    finally:
        if current is not None:
            await current.close()
