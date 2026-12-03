import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { num, pct } from "../../format";
import type { SimSettings } from "../../types";
import { useAssistant, type Decision, type Item, type ServerEvent } from "./useAssistant";

interface Status {
  available: boolean;
  reason: string;
  models: { id: string; label: string }[];
  modes: { id: string; label: string }[];
  skills: string[];
}

interface PastChat {
  id: string;
  title: string;
  modified: number;
}

interface Memory {
  learnings: string;
  journal: string[];
  journal_entries: number;
  experiments: number;
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error((await response.json().catch(() => null))?.detail ?? `${response.status} ${response.statusText}`);
  return response.json();
}

function Md({ text }: { text: string }) {
  return <div className="md"><Markdown remarkPlugins={[remarkGfm]}>{text}</Markdown></div>;
}

/** A tool's name as people would say it, and the one input worth showing beside it. */
function describe(name: string, input: Record<string, unknown>): { label: string; detail: string } {
  const label = name.startsWith("mcp__alphasim__") ? name.slice("mcp__alphasim__".length).replace(/_/g, " ") : name;
  const first = (...keys: string[]) => {
    for (const key of keys) {
      const value = input[key];
      if (typeof value === "string" && value) return value;
      if (Array.isArray(value) && value.length) return value.map(String).join("  ·  ");
    }
    return "";
  };
  const spec = input.spec as { id?: string } | undefined;
  const detail = first("expression", "templates", "command", "file_path", "pattern", "skill", "name", "search", "title", "text", "query", "description", "ids")
    || spec?.id || "";
  return { label, detail };
}

function ToolLine({ item }: { item: Extract<Item, { kind: "tool" }> }) {
  const { label, detail } = describe(item.name, item.input);
  const mark = item.status === "running" ? "…" : item.status === "ok" ? "✓" : "✕";
  const tone = item.status === "error" ? "var(--critical)" : item.status === "ok" ? "var(--good)" : "var(--ink-3)";
  return (
    <details className="text-xs">
      <summary className="cursor-pointer flex items-baseline gap-1.5 py-0.5" style={{ color: "var(--ink-2)" }}>
        <span style={{ color: tone, width: 10 }} aria-hidden>{mark}</span>
        <span className="font-medium shrink-0">{label}</span>
        <span className="mono truncate" style={{ color: "var(--ink-3)" }} title={detail}>{detail}</span>
        <span className="sr-only">{item.status}</span>
      </summary>
      <div className="pl-4 pb-1 space-y-1">
        <pre className="assistant-pre">{JSON.stringify(item.input, null, 1)}</pre>
        {item.result !== undefined && <pre className="assistant-pre">{item.result || "(no output)"}</pre>}
      </div>
    </details>
  );
}

function RunCard({ item, onOpen }: { item: Extract<Item, { kind: "run" }>; onOpen: (runId: string) => void }) {
  return (
    <div className="card px-2.5 py-2 text-xs">
      <div className="mono truncate" title={item.expression}>{item.expression}</div>
      <div className="flex items-center gap-2 mt-1 tnum" style={{ color: "var(--ink-2)" }}>
        <span>Sharpe <b>{num(item.sharpe)}</b></span>
        <span>after costs <b>{num(item.net_sharpe)}</b></span>
        <span>test {num(item.test_sharpe)}</span>
        <span>turnover {pct(item.turnover, 0)}</span>
        <button className="btn text-xs ml-auto" onClick={() => onOpen(item.run_id)} title="Show this run's full results in the simulator">Open</button>
      </div>
      {item.failed.length > 0 && <div className="mt-0.5" style={{ color: "var(--ink-3)" }}>Failed checks: {item.failed.join(", ")}</div>}
    </div>
  );
}

function SweepCard({ item, onOpen }: { item: Extract<Item, { kind: "sweep" }>; onOpen: (batchId: string) => void }) {
  return (
    <div className="card px-2.5 py-2 text-xs">
      <div className="flex items-center gap-2" style={{ color: "var(--ink-2)" }}>
        <span className="tnum">Sweep: {item.done} of {item.total} simulated{item.status === "running" ? "" : ` · ${item.status}`}</span>
        <button className="btn text-xs ml-auto" onClick={() => onOpen(item.batch_id)} title="Show this sweep's report on the Sweep page">Open</button>
      </div>
      <div className="h-1 rounded mt-1.5" style={{ background: "var(--raised)" }} role="progressbar" aria-valuenow={item.done} aria-valuemin={0} aria-valuemax={item.total}>
        <div className="h-1 rounded" style={{ width: `${item.total ? (item.done / item.total) * 100 : 0}%`, background: "var(--accent)" }} />
      </div>
    </div>
  );
}

function PermissionCard({ item, onAnswer }: { item: Extract<Item, { kind: "permission" }>; onAnswer: (id: string, decision: Decision) => void }) {
  const input = item.input;
  const text = (key: string) => (typeof input[key] === "string" ? (input[key] as string) : "");
  const isPlan = item.tool === "ExitPlanMode";
  let body: ReactNode;
  if (isPlan) body = <Md text={text("plan") || "The assistant has a plan ready."} />;
  else if (text("command")) body = <pre className="assistant-pre">{text("command")}</pre>;
  else if (text("old_string") || text("new_string")) {
    body = (
      <>
        <div className="mono truncate" title={text("file_path")}>{text("file_path")}</div>
        <pre className="assistant-pre" style={{ background: "var(--wash-critical)" }} aria-label="Text to remove">{text("old_string") || "(nothing)"}</pre>
        <pre className="assistant-pre" style={{ background: "rgba(12,163,12,0.10)" }} aria-label="Text to add">{text("new_string") || "(nothing)"}</pre>
      </>
    );
  } else if (text("file_path")) {
    body = (
      <>
        <div className="mono truncate" title={text("file_path")}>{text("file_path")}</div>
        {text("content") && <pre className="assistant-pre">{text("content")}</pre>}
      </>
    );
  } else body = <pre className="assistant-pre">{JSON.stringify(input, null, 1)}</pre>;

  const waiting = item.state === "waiting";
  const { label } = describe(item.tool, input);
  return (
    <div className="card px-2.5 py-2 text-xs space-y-1.5" style={waiting ? { borderColor: "var(--warning)" } : undefined}>
      <div className="font-medium">
        {isPlan ? "Approve this plan?" : item.title || `Allow ${text("command") ? "this command" : text("file_path") ? `${label.toLowerCase()} of this file` : label}?`}
      </div>
      {body}
      {waiting ? (
        <div className="flex flex-wrap gap-1.5 pt-0.5">
          <button className="btn btn-primary text-xs" onClick={() => onAnswer(item.id, "allow")}>{isPlan ? "Approve" : "Allow"}</button>
          {!isPlan && <button className="btn text-xs" onClick={() => onAnswer(item.id, "always")} title={`Don't ask again for ${label} in this chat`}>Always allow {label}</button>}
          <button className="btn text-xs" onClick={() => onAnswer(item.id, "deny")}>{isPlan ? "Keep planning" : "Deny"}</button>
        </div>
      ) : (
        <div style={{ color: "var(--ink-3)" }}>
          <span style={{ color: item.state === "deny" ? "var(--critical)" : "var(--good)" }} aria-hidden>{item.state === "deny" ? "✕ " : "✓ "}</span>
          {item.state === "deny" ? "Denied" : item.state === "always" ? `Allowed, and ${label} won't ask again in this chat` : "Allowed"}
        </div>
      )}
    </div>
  );
}

function Notes({ onClose }: { onClose: () => void }) {
  const [memory, setMemory] = useState<Memory | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    getJson<Memory>("/api/assistant/memory").then(setMemory).catch((e: Error) => setError(e.message));
  }, []);
  return (
    <div className="flex-1 min-h-0 overflow-auto p-3 space-y-3 text-[13px]">
      <div className="flex items-center gap-2">
        <h3 className="font-semibold">Research notes</h3>
        <button className="btn text-xs ml-auto" onClick={onClose}>Back to chat</button>
      </div>
      {error && <p className="text-xs">✕ {error}</p>}
      {memory && (
        <>
          <p className="text-xs" style={{ color: "var(--ink-3)" }}>
            {memory.experiments.toLocaleString("en-IN")} experiments run by the assistant · {memory.journal_entries} journal entries.
            These are the files <span className="mono">research/LEARNINGS.md</span> and <span className="mono">research/JOURNAL.md</span>; edit them freely.
          </p>
          <section>
            <h4 className="text-xs font-medium mb-1" style={{ color: "var(--ink-2)" }}>Learnings, read at the start of every chat</h4>
            {memory.learnings ? <Md text={memory.learnings} /> : <p className="text-xs" style={{ color: "var(--ink-3)" }}>Nothing recorded yet.</p>}
          </section>
          <section>
            <h4 className="text-xs font-medium mb-1" style={{ color: "var(--ink-2)" }}>Journal, newest first</h4>
            {memory.journal.length === 0 && <p className="text-xs" style={{ color: "var(--ink-3)" }}>No entries yet.</p>}
            {memory.journal.map((entry, i) => <div key={i} className="card px-2.5 py-1.5 mb-1.5"><Md text={entry} /></div>)}
          </section>
        </>
      )}
    </div>
  );
}

interface Props {
  dataset: string;
  /** What the user has open in the app, sent along with a message when they leave it switched on. */
  context: Record<string, unknown>;
  contextLabel: string;
  onOpen: (expression: string, settings: SimSettings) => void;
  onOpenRun: (runId: string) => void;
  onOpenSweep: (batchId: string) => void;
  onChanged: (what: string) => void;
  onClose: () => void;
}

const WIDTH_KEY = "alphasim.assistant.width";

export default function Assistant({ dataset, context, contextLabel, onOpen, onOpenRun, onOpenSweep, onChanged, onClose }: Props) {
  const assistant = useAssistant({ dataset, onOpen, onChanged });
  const { state } = assistant;
  const [status, setStatus] = useState<Status | null>(null);
  const [past, setPast] = useState<PastChat[]>([]);
  const [draft, setDraft] = useState("");
  const [useContext, setUseContext] = useState(true);
  const [showNotes, setShowNotes] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [width, setWidth] = useState(() => Number(localStorage.getItem(WIDTH_KEY)) || 440);
  const list = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const started = useRef(false);

  const loadPast = () => getJson<PastChat[]>("/api/assistant/sessions").then(setPast).catch(() => undefined);

  useEffect(() => {
    getJson<Status>("/api/assistant/status")
      .then((s) => {
        setStatus(s);
        if (s.available && !started.current) {
          started.current = true;
          assistant.open(null);
          loadPast();
        }
      })
      .catch((e: Error) => setProblem(e.message));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Follow new output unless the user has scrolled up to read something.
  useEffect(() => {
    const node = list.current;
    if (node && stick.current) node.scrollTop = node.scrollHeight;
  }, [state.items]);

  useEffect(() => {
    if (!state.busy) loadPast();
  }, [state.busy]);

  const send = () => {
    const text = draft.trim();
    if (!text || state.busy || state.connection !== "ready") return;
    stick.current = true;
    assistant.send(text, useContext ? context : null);
    setDraft("");
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  };

  const openPast = async (id: string) => {
    if (!id) return;
    setProblem(null);
    setShowNotes(false);
    try {
      const history = await getJson<{ events: ServerEvent[] }>(`/api/assistant/sessions/${id}`);
      stick.current = true;
      assistant.open(id, history.events);
    } catch (e) {
      setProblem((e as Error).message);
    }
  };

  const startResize = (e: React.PointerEvent) => {
    const from = e.clientX;
    const base = width;
    const move = (m: PointerEvent) => setWidth(Math.min(820, Math.max(320, base + from - m.clientX)));
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };
  useEffect(() => localStorage.setItem(WIDTH_KEY, String(width)), [width]);

  const skillMatches = useMemo(() => {
    if (!draft.startsWith("/") || draft.includes(" ")) return [];
    return state.skills.filter((s) => s.startsWith(draft.slice(1)));
  }, [draft, state.skills]);

  const waiting = state.items.some((i) => i.kind === "permission" && i.state === "waiting");
  // Each result reports the chat's running total, so the latest one is the cost so far.
  const cost = state.items.reduce((latest, i) => (i.kind === "result" && i.cost_usd !== null ? i.cost_usd : latest), 0);

  return (
    <aside className="shrink-0 flex h-full border-l relative" style={{ width, maxWidth: "100vw", background: "var(--surface)", borderColor: "var(--border)" }} aria-label="Research assistant">
      <div onPointerDown={startResize} className="absolute left-0 top-0 h-full cursor-col-resize" style={{ width: 5, marginLeft: -2 }} role="separator" aria-orientation="vertical" aria-label="Resize the assistant panel" />
      <div className="flex flex-col flex-1 min-w-0">
        <header className="flex items-center gap-1.5 px-3 h-10 shrink-0 border-b" style={{ borderColor: "var(--border)" }}>
          <h2 className="font-semibold text-[13px] mr-auto truncate">Research assistant</h2>
          <select className="field text-xs" style={{ width: 118 }} value="" onChange={(e) => openPast(e.target.value)} aria-label="Open a past chat" disabled={state.busy}>
            <option value="">Past chats…</option>
            {past.map((p) => <option key={p.id} value={p.id}>{p.title}</option>)}
          </select>
          <button className="btn text-xs" onClick={() => { setShowNotes(false); stick.current = true; assistant.open(null); }} disabled={state.busy} title="Start a new chat">New</button>
          <button className="btn text-xs" onClick={() => setShowNotes(!showNotes)} aria-pressed={showNotes} title="What the assistant has learned and recorded">Notes</button>
          <button className="btn text-xs" onClick={onClose} title="Hide the panel. The chat is kept.">Hide</button>
        </header>

        {showNotes ? <Notes onClose={() => setShowNotes(false)} /> : (
          <>
            <div ref={list} className="flex-1 min-h-0 overflow-auto px-3 py-2 space-y-2"
              onScroll={(e) => { const n = e.currentTarget; stick.current = n.scrollHeight - n.scrollTop - n.clientHeight < 60; }}>
              {status && !status.available && <p className="text-xs" style={{ color: "var(--ink-2)" }}><span style={{ color: "var(--critical)" }} aria-hidden>✕ </span>{status.reason}</p>}
              {problem && <p className="text-xs" style={{ color: "var(--ink-2)" }}><span style={{ color: "var(--critical)" }} aria-hidden>✕ </span>{problem}</p>}
              {state.items.length === 0 && status?.available && (
                <div className="text-xs space-y-2 pt-2" style={{ color: "var(--ink-3)" }}>
                  <p style={{ color: "var(--ink-2)" }}>Ask for an alpha idea, a review of what’s open, or a parameter sweep. It runs the simulator for you and records what it learns.</p>
                  <ul className="space-y-1">
                    {["Find a momentum alpha that survives costs on TOP500", "Review the alpha I have open", "Which fields cover delivery data, and from when?"].map((s) => (
                      <li key={s}><button className="underline decoration-dotted underline-offset-2 cursor-pointer text-left" onClick={() => setDraft(s)}>{s}</button></li>
                    ))}
                  </ul>
                  {state.skills.length > 0 && <p>Skills: {state.skills.map((s) => `/${s}`).join("  ")}</p>}
                </div>
              )}
              {state.items.map((item, i) => {
                switch (item.kind) {
                  case "user":
                    return <div key={i} className="rounded-md px-2.5 py-1.5 text-[13px] whitespace-pre-wrap" style={{ background: "var(--raised)" }}>{item.text}</div>;
                  case "text":
                    return <div key={i} className="text-[13px]"><Md text={item.text} /></div>;
                  case "tool":
                    return <ToolLine key={i} item={item} />;
                  case "run":
                    return <RunCard key={i} item={item} onOpen={onOpenRun} />;
                  case "sweep":
                    return <SweepCard key={i} item={item} onOpen={onOpenSweep} />;
                  case "permission":
                    return <PermissionCard key={i} item={item} onAnswer={assistant.answer} />;
                  case "result":
                    return (
                      <div key={i} className="text-xs tnum" style={{ color: "var(--ink-3)" }}>
                        {item.is_error && <span style={{ color: "var(--critical)" }}>✕ {item.text || "Stopped with an error."} </span>}
                        {item.stopped ? "Stopped." : `Done in ${item.turns} ${item.turns === 1 ? "step" : "steps"}`}
                      </div>
                    );
                  case "notice":
                    return <p key={i} className="text-xs" style={{ color: "var(--ink-2)" }}><span style={{ color: "var(--warning)" }} aria-hidden>▲ </span>{item.text}</p>;
                  case "error":
                    return <p key={i} className="text-xs" style={{ color: "var(--ink-2)" }}><span style={{ color: "var(--critical)" }} aria-hidden>✕ </span>{item.text}</p>;
                }
              })}
              {state.busy && !waiting && <p className="text-xs" style={{ color: "var(--ink-3)" }}>Working…</p>}
              {state.connection === "connecting" && <p className="text-xs" style={{ color: "var(--ink-3)" }}>Connecting…</p>}
              {state.connection === "closed" && (
                <p className="text-xs" style={{ color: "var(--ink-2)" }}>
                  Disconnected.{" "}
                  <button className="underline cursor-pointer" onClick={() => assistant.connect(state.sessionId)}>Reconnect{state.sessionId ? " and continue this chat" : ""}</button>
                </p>
              )}
            </div>

            <footer className="shrink-0 border-t p-2 space-y-1.5" style={{ borderColor: "var(--border)" }}>
              {skillMatches.length > 0 && (
                <div className="flex flex-wrap gap-1">
                  {skillMatches.map((s) => <button key={s} className="btn text-xs mono" onClick={() => setDraft(`/${s} `)}>/{s}</button>)}
                </div>
              )}
              <textarea className="field text-[13px]" style={{ height: 68, resize: "none" }} value={draft} onChange={(e) => setDraft(e.target.value)} onKeyDown={onKey}
                placeholder={waiting ? "Answer the request above first" : "Ask about alphas, or type / for a skill. Enter to send."} aria-label="Message the assistant" />
              <div className="flex items-center gap-1.5">
                <button className="btn text-xs truncate" style={{ maxWidth: 150, opacity: useContext ? 1 : 0.55 }} aria-pressed={useContext} onClick={() => setUseContext(!useContext)}
                  title={useContext ? `Sent with your message: ${contextLabel}. Click to leave it out.` : "What you have open isn't sent. Click to include it."}>
                  {useContext ? `＋ ${contextLabel}` : "No app context"}
                </button>
                <select className="field text-xs" style={{ width: 112 }} value={state.mode} onChange={(e) => assistant.setMode(e.target.value)} aria-label="How edits are approved"
                  title="Ask before edits: file changes and commands wait for you. Accept edits: file changes apply without asking. Plan only: it proposes a plan and changes nothing.">
                  {(status?.modes ?? []).map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
                </select>
                <select className="field text-xs" style={{ width: 92 }} value={state.model} onChange={(e) => assistant.setModel(e.target.value)} aria-label="Model" title={state.activeModel ? `Now using ${state.activeModel}` : "Model"}>
                  {(status?.models ?? []).map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
                </select>
                <span className="ml-auto" />
                {cost > 0 && <span className="text-xs tnum" style={{ color: "var(--ink-3)" }} title="Cost of this chat at API prices. On a Claude plan it counts against your usage limits instead.">${cost.toFixed(2)}</span>}
                {state.busy
                  ? <button className="btn text-xs" onClick={assistant.stop}>Stop</button>
                  : <button className="btn btn-primary text-xs" onClick={send} disabled={!draft.trim() || state.connection !== "ready"}>Send</button>}
              </div>
            </footer>
          </>
        )}
      </div>
    </aside>
  );
}
