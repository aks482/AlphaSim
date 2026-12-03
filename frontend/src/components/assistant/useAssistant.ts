import { useCallback, useEffect, useReducer, useRef } from "react";
import type { SimSettings } from "../../types";

export type Decision = "allow" | "always" | "deny";

/** One thing shown in the chat, in order. */
export type Item =
  | { kind: "user"; text: string }
  | { kind: "text"; text: string; streaming: boolean }
  | { kind: "tool"; id: string; name: string; input: Record<string, unknown>; status: "running" | "ok" | "error"; result?: string }
  | { kind: "run"; run_id: string; expression: string; sharpe: number; net_sharpe: number; test_sharpe: number; turnover: number; failed: string[] }
  | { kind: "sweep"; batch_id: string; total: number; done: number; status: string }
  | { kind: "permission"; id: string; tool: string; input: Record<string, unknown>; title: string | null; state: "waiting" | Decision }
  | { kind: "result"; cost_usd: number | null; turns: number; is_error: boolean; stopped: boolean; text: string | null }
  | { kind: "notice"; text: string }
  | { kind: "error"; text: string };

/** An event from the server: backend/alphasim/assistant/session.py translate(). */
export interface ServerEvent {
  type: string;
  [key: string]: unknown;
}

export interface AssistantState {
  items: Item[];
  connection: "off" | "connecting" | "ready" | "closed";
  busy: boolean;
  sessionId: string | null;
  mode: string;
  model: string;
  activeModel: string | null;
  skills: string[];
}

const INITIAL: AssistantState = {
  items: [], connection: "off", busy: false, sessionId: null, mode: "default", model: "", activeModel: null, skills: [],
};

type Action =
  | { type: "event"; event: ServerEvent }
  | { type: "sent"; text: string }
  | { type: "connection"; value: AssistantState["connection"] }
  | { type: "reset"; items?: Item[]; sessionId?: string | null }
  | { type: "mode"; mode: string }
  | { type: "model"; model: string };

function settle(items: Item[]): Item[] {
  return items.map((i) => (i.kind === "text" && i.streaming ? { ...i, streaming: false } : i));
}

/** Applies one server event to the list of chat items. Also used to rebuild a past chat. */
export function applyEvent(items: Item[], e: ServerEvent): Item[] {
  const last = items[items.length - 1];
  switch (e.type) {
    case "user":
      return [...items, { kind: "user", text: String(e.text) }];
    case "text_delta":
      if (last?.kind === "text" && last.streaming) return [...items.slice(0, -1), { ...last, text: last.text + String(e.text) }];
      return [...items, { kind: "text", text: String(e.text), streaming: true }];
    case "text":
      // The finished text replaces what streamed in for the same message.
      if (last?.kind === "text" && last.streaming) return [...items.slice(0, -1), { kind: "text", text: String(e.text), streaming: false }];
      return [...items, { kind: "text", text: String(e.text), streaming: false }];
    case "tool_start":
      return [...settle(items), { kind: "tool", id: String(e.id), name: String(e.name), input: (e.input ?? {}) as Record<string, unknown>, status: "running" }];
    case "tool_result":
      return items.map((i) => (i.kind === "tool" && i.id === e.id ? { ...i, status: e.ok ? "ok" : "error", result: String(e.text ?? "") } : i));
    case "run":
      return [...items, {
        kind: "run", run_id: String(e.run_id), expression: String(e.expression), sharpe: Number(e.sharpe), net_sharpe: Number(e.net_sharpe),
        test_sharpe: Number(e.test_sharpe), turnover: Number(e.turnover), failed: (e.failed ?? []) as string[],
      }];
    case "sweep": {
      const next: Item = { kind: "sweep", batch_id: String(e.batch_id), total: Number(e.total), done: Number(e.done), status: String(e.status) };
      return items.some((i) => i.kind === "sweep" && i.batch_id === next.batch_id)
        ? items.map((i) => (i.kind === "sweep" && i.batch_id === next.batch_id ? next : i))
        : [...items, next];
    }
    case "permission_request":
      return [...settle(items), { kind: "permission", id: String(e.id), tool: String(e.tool), input: (e.input ?? {}) as Record<string, unknown>, title: (e.title as string) ?? null, state: "waiting" }];
    case "permission_resolved":
      return items.map((i) => (i.kind === "permission" && i.id === e.id ? { ...i, state: e.decision as Decision } : i));
    case "result":
      return [...settle(items), { kind: "result", cost_usd: (e.cost_usd as number) ?? null, turns: Number(e.turns), is_error: Boolean(e.is_error), stopped: Boolean(e.stopped), text: (e.text as string) ?? null }];
    case "notice":
      return [...items, { kind: "notice", text: String(e.text) }];
    case "error":
      return [...settle(items), { kind: "error", text: String(e.text) }];
    default:
      return items;
  }
}

function reducer(state: AssistantState, action: Action): AssistantState {
  switch (action.type) {
    case "sent":
      return { ...state, busy: true, items: [...state.items, { kind: "user", text: action.text }] };
    case "connection":
      return {
        ...state, connection: action.value,
        ...(action.value === "closed" || action.value === "off"
          ? { busy: false, items: settle(state.items).map((i) => (i.kind === "permission" && i.state === "waiting" ? { ...i, state: "deny" as const } : i)) }
          : {}),
      };
    case "reset":
      return { ...state, items: action.items ?? [], sessionId: action.sessionId ?? null, busy: false };
    case "mode":
      return { ...state, mode: action.mode };
    case "model":
      return { ...state, model: action.model };
    case "event": {
      const e = action.event;
      const items = applyEvent(state.items, e);
      switch (e.type) {
        case "ready":
          return { ...state, items, connection: "ready", skills: (e.skills ?? []) as string[], mode: String(e.mode ?? state.mode) };
        case "init":
          return { ...state, items, sessionId: (e.session_id as string) ?? state.sessionId, activeModel: (e.model as string) ?? null, mode: String(e.mode ?? state.mode) };
        case "result":
          return { ...state, items, sessionId: (e.session_id as string) ?? state.sessionId };
        case "idle":
          return { ...state, items: settle(items), busy: false };
        case "mode":
          return { ...state, items, mode: String(e.mode) };
        case "error":
          return { ...state, items, busy: state.connection === "ready" ? state.busy : false };
        default:
          return { ...state, items };
      }
    }
  }
}

interface Handlers {
  dataset: string;
  /** The assistant asked the app to load an expression. */
  onOpen: (expression: string, settings: SimSettings) => void;
  /** The assistant changed saved alphas or features. */
  onChanged: (what: string) => void;
}

/** One chat with the assistant over a WebSocket. Connects when `connect` is first called. */
export function useAssistant({ dataset, onOpen, onChanged }: Handlers) {
  const [state, dispatch] = useReducer(reducer, INITIAL);
  const socket = useRef<WebSocket | null>(null);
  const handlers = useRef({ onOpen, onChanged });
  handlers.current = { onOpen, onChanged };
  const current = useRef(state);
  current.current = state;

  const connect = useCallback((resume: string | null = null) => {
    socket.current?.close();
    dispatch({ type: "connection", value: "connecting" });
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/assistant/ws`);
    socket.current = ws;
    ws.onopen = () => ws.send(JSON.stringify({
      type: "start", dataset, resume, mode: current.current.mode, model: current.current.model || null,
    }));
    ws.onmessage = (message) => {
      if (socket.current !== ws) return;
      const event = JSON.parse(message.data) as ServerEvent;
      if (event.type === "open") handlers.current.onOpen(String(event.expression), event.settings as SimSettings);
      else if (event.type === "changed") handlers.current.onChanged(String(event.what));
      else dispatch({ type: "event", event });
    };
    ws.onclose = () => {
      if (socket.current === ws) dispatch({ type: "connection", value: "closed" });
    };
  }, [dataset]);

  useEffect(() => () => {
    const ws = socket.current;
    socket.current = null;
    ws?.close();
  }, []);

  const post = (message: object) => {
    if (socket.current?.readyState === WebSocket.OPEN) socket.current.send(JSON.stringify(message));
  };

  return {
    state,
    connect,
    send: (text: string, context: Record<string, unknown> | null) => {
      dispatch({ type: "sent", text });
      post({ type: "user", text, context });
    },
    stop: () => post({ type: "interrupt" }),
    answer: (id: string, decision: Decision, message = "") => post({ type: "permission", id, decision, message }),
    setMode: (mode: string) => {
      dispatch({ type: "mode", mode });
      post({ type: "set_mode", mode });
    },
    setModel: (model: string) => {
      dispatch({ type: "model", model });
      post({ type: "set_model", model: model || null });
    },
    /** Start an empty chat, or reopen a past one with its earlier messages. */
    open: (sessionId: string | null, events: ServerEvent[] = []) => {
      dispatch({ type: "reset", items: events.reduce(applyEvent, [] as Item[]), sessionId });
      connect(sessionId);
    },
  };
}
