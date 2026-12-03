import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { batchCsvUrl, cancelBatch, fetchBatch, fetchBatches, previewBatch, saveBatchRows, startBatch } from "../api";
import { num, pct } from "../format";
import type { BatchEffect, BatchInfo, BatchRequest, BatchRow, SimSettings, Thresholds } from "../types";
import { bars, ChartCard, color, Plot } from "./Chart";

const STORAGE = "alphasim.batch";
const GRID_KEYS: { key: keyof SimSettings; label: string; hint: string }[] = [
  { key: "universe", label: "Universe", hint: "TOP200, TOP500" },
  { key: "neutralization", label: "Neutralization", hint: "market, sector" },
  { key: "decay", label: "Decay", hint: "0:20:5" },
  { key: "delay", label: "Delay", hint: "1, 0" },
  { key: "truncation", label: "Truncation", hint: "0.02:0.1:0.02" },
  { key: "short_mode", label: "Short mode", hint: "theoretical, fno_only, long_only" },
  { key: "hedge", label: "Hedge", hint: "none, index" },
];

interface Draft {
  templates: string;
  variables: Record<string, string>;
  grid: Record<string, string>;
}

const START: Draft = {
  templates: "rank(ts_delay(close, {skip}) / ts_delay(close, {lookback}) - 1)",
  variables: { skip: "5:25:10", lookback: "log(60, 250, 5)" },
  grid: { decay: "0, 5" },
};

function loadDraft(): Draft {
  try {
    return { ...START, ...JSON.parse(localStorage.getItem(STORAGE) ?? "{}") };
  } catch {
    return START;
  }
}

function placeholders(templates: string): string[] {
  return [...new Set([...templates.matchAll(/\{(\w+)\}/g)].map((m) => m[1]))];
}

type Metric = "sharpe" | "net_sharpe" | "test_sharpe" | "t_stat" | "returns" | "turnover" | "fitness";
const COLUMNS: { key: Metric; label: string; help: string; percent?: boolean }[] = [
  { key: "sharpe", label: "Sharpe", help: "In-sample, before costs" },
  { key: "net_sharpe", label: "After costs", help: "In-sample Sharpe after costs" },
  { key: "test_sharpe", label: "Test", help: "Test-period Sharpe before costs. Not used to rank, so it stays an honest check." },
  { key: "t_stat", label: "t", help: "In-sample mean PnL over its standard error" },
  { key: "returns", label: "Returns", help: "In-sample, annualized, before costs", percent: true },
  { key: "turnover", label: "Turnover", help: "Average daily traded value / book", percent: true },
  { key: "fitness", label: "Fitness", help: "In-sample, before costs" },
];
const MAP_METRICS: { key: Metric; label: string }[] = [
  { key: "sharpe", label: "Sharpe before costs" },
  { key: "net_sharpe", label: "Sharpe after costs" },
  { key: "test_sharpe", label: "Test Sharpe" },
  { key: "turnover", label: "Turnover" },
];

type Level = string | number | boolean;
/** A parameter or varied setting, by a key that keeps the two apart. */
const factorKey = (e: { kind: string; name: string }) => `${e.kind}:${e.name}`;
const factorLabel = (e: { kind: string; name: string }) => (e.kind === "value" ? `{${e.name}}` : e.name);
function level(row: BatchRow, key: string): Level | undefined {
  const [kind, name] = [key.slice(0, key.indexOf(":")), key.slice(key.indexOf(":") + 1)];
  return kind === "value" ? row.params?.[name] : row.varied?.[name];
}

function median(values: number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** Blue above zero, red below, stronger with size. The number is always printed, so color is only an aid. */
function shade(value: number | null, scale: number): string {
  if (value === null || scale <= 0) return "transparent";
  const strength = Math.min(Math.abs(value) / scale, 1) * 0.6;
  return value >= 0 ? `rgba(42,120,214,${strength})` : `rgba(227,73,72,${strength})`;
}

function EffectChart({ effect }: { effect: BatchEffect }) {
  const x = effect.levels.map((l) => String(l.value));
  const data = useMemo(() => [
    bars(x, effect.levels.map((l) => l.sharpe), color.series1(), { name: "Before costs", hovertemplate: "%{y:.2f}" }),
    bars(x, effect.levels.map((l) => l.net_sharpe), color.series2(), { name: "After costs", hovertemplate: "%{y:.2f}" }),
    bars(x, effect.levels.map((l) => l.test_sharpe), color.series3(), { name: "Test period", hovertemplate: "%{y:.2f}" }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
  ], [effect]);
  return (
    <ChartCard
      title={`Sharpe by ${factorLabel(effect)}`}
      subtitle={`Median over the ${effect.levels[0]?.count ?? 0} runs at each value. Moves the median by ${num(effect.spread)}.`}
      table={{
        columns: [factorLabel(effect), "Runs", "Before costs", "After costs", "Test", "Turnover"],
        rows: effect.levels.map((l) => [String(l.value), l.count, num(l.sharpe), num(l.net_sharpe), num(l.test_sharpe), pct(l.turnover)]),
      }}
    >
      <Plot data={data} height={220} label={`Median Sharpe for each value of ${effect.name}`}
        layout={{ barmode: "group", bargap: 0.25, xaxis: { type: "category", title: { text: factorLabel(effect), font: { size: 11 } } }, yaxis: { zeroline: true }, margin: { b: 44 } }} />
    </ChartCard>
  );
}

function HeatMap({ rows, effects }: { rows: BatchRow[]; effects: BatchEffect[] }) {
  const keys = effects.map(factorKey);
  // Until the user picks, show the two parameters that move the result most (effects are ordered by that).
  const [across, setAcross] = useState<string | null>(null);
  const [down, setDown] = useState<string | null>(null);
  const [metric, setMetric] = useState<Metric>("sharpe");
  const chosenDown = down !== null && keys.includes(down) ? down : null;
  const chosenAcross = across !== null && keys.includes(across) && across !== chosenDown ? across : null;
  const d = chosenDown ?? keys.find((k) => k !== chosenAcross)!;
  const a = chosenAcross ?? keys.find((k) => k !== d)!;
  const levelsOf = (key: string) => effects.find((e) => factorKey(e) === key)!.levels.map((l) => l.value);

  const grid = useMemo(() => {
    const cells = new Map<string, number[]>();
    for (const r of rows) {
      if (r.status !== "done") continue;
      const id = `${String(level(r, d))}|${String(level(r, a))}`;
      cells.set(id, [...(cells.get(id) ?? []), r[metric] ?? 0]);
    }
    const values = new Map([...cells].map(([id, list]) => [id, median(list)] as const));
    const scale = Math.max(...[...values.values()].map((v) => Math.abs(v ?? 0)), 0);
    return { values, scale, runs: Math.max(...[...cells.values()].map((l) => l.length), 0) };
  }, [rows, a, d, metric]);

  const label = (key: string) => factorLabel(effects.find((e) => factorKey(e) === key)!);
  const percent = metric === "turnover";
  const pick = (value: string, set: (v: string | null) => void, name: string) => (
    <label className="text-xs" style={{ color: "var(--ink-3)" }}>
      {name}{" "}
      <select className="field inline-block" style={{ width: "auto" }} value={value} onChange={(e) => set(e.target.value)}>
        {keys.map((k) => <option key={k} value={k}>{label(k)}</option>)}
      </select>
    </label>
  );
  return (
    <section className="card p-3 space-y-2 min-w-0">
      <div className="flex flex-wrap items-center gap-3">
        <h3 className="font-semibold text-[13px]">Two parameters together</h3>
        {pick(d, setDown, "Down")}
        {pick(a, setAcross, "Across")}
        <label className="text-xs" style={{ color: "var(--ink-3)" }}>
          Showing{" "}
          <select className="field inline-block" style={{ width: "auto" }} value={metric} onChange={(e) => setMetric(e.target.value as Metric)}>
            {MAP_METRICS.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}
          </select>
        </label>
      </div>
      <div className="overflow-auto">
        <table className="data text-xs" style={{ width: "auto" }}>
          <thead>
            <tr>
              <th>{label(d)} ↓ · {label(a)} →</th>
              {levelsOf(a).map((v) => <th key={String(v)}>{String(v)}</th>)}
            </tr>
          </thead>
          <tbody>
            {levelsOf(d).map((dv) => (
              <tr key={String(dv)}>
                <td className="font-medium">{String(dv)}</td>
                {levelsOf(a).map((av) => {
                  const value = grid.values.get(`${String(dv)}|${String(av)}`) ?? null;
                  return <td key={String(av)} style={{ background: percent ? "transparent" : shade(value, grid.scale) }}>{percent ? pct(value) : num(value)}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs" style={{ color: "var(--ink-3)" }}>
        {grid.runs > 1 ? `Each cell is the median of up to ${grid.runs} runs, over the other parameters.` : "Each cell is one run."}{" "}
        A broad block of similar values is a better sign than one cell that stands out from its neighbours.
      </p>
    </section>
  );
}

interface Props {
  settings: SimSettings;
  thresholds: Thresholds;
  onOpen: (expression: string, settings: SimSettings) => void;
  /** A sweep to show on arrival, such as one the assistant ran. */
  openId?: string | null;
}

export default function Batch({ settings, thresholds, onOpen, openId }: Props) {
  const [draft, setDraft] = useState<Draft>(loadDraft);
  const [preview, setPreview] = useState<{ total: number; sample: string[]; values: Record<string, Level[]> } | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [job, setJob] = useState<BatchInfo | null>(null);
  const [recent, setRecent] = useState<BatchInfo[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [sort, setSort] = useState<{ key: string; down: boolean }>({ key: "sharpe", down: true });
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [saved, setSaved] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const timer = useRef<number | undefined>(undefined);

  const names = useMemo(() => placeholders(draft.templates), [draft.templates]);
  const request = useMemo<BatchRequest>(() => ({
    templates: draft.templates.split("\n").map((t) => t.trim()).filter(Boolean),
    variables: Object.fromEntries(names.map((n) => [n, draft.variables[n] ?? ""])),
    grid: Object.fromEntries(Object.entries(draft.grid).filter(([, v]) => v.trim() !== "")),
    settings,
    thresholds,
  }), [draft, names, settings, thresholds]);

  useEffect(() => {
    localStorage.setItem(STORAGE, JSON.stringify(draft));
  }, [draft]);

  // Count the simulations and expand the ranges as the request is edited, without running any.
  useEffect(() => {
    const id = window.setTimeout(() => {
      previewBatch(request)
        .then((p) => { setPreview(p); setProblem(null); })
        .catch((e: Error) => { setPreview(null); setProblem(e.message); });
    }, 300);
    return () => window.clearTimeout(id);
  }, [request]);

  const loadRecent = useCallback(() => { fetchBatches().then(setRecent).catch(() => undefined); }, []);
  useEffect(loadRecent, [loadRecent]);

  const poll = useCallback((id: string) => {
    window.clearTimeout(timer.current);
    fetchBatch(id)
      .then((info) => {
        setJob(info);
        if (info.status === "running") timer.current = window.setTimeout(() => poll(id), 1000);
        else loadRecent();
      })
      .catch((e: Error) => setError(e.message));
  }, [loadRecent]);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  useEffect(() => {
    if (openId) poll(openId);
  }, [openId, poll]);

  const run = async () => {
    setStarting(true);
    setError(null);
    setSaved(null);
    setSelected(new Set());
    try {
      const info = await startBatch(request);
      setJob({ ...info, rows: [] });
      poll(info.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setStarting(false);
    }
  };

  // One column per parameter and per varied setting, so the table can be sorted by any of them.
  const factors = useMemo(() => {
    const first = job?.rows?.[0];
    if (!first) return [];
    return [
      ...Object.keys(first.params ?? {}).map((name) => ({ kind: "value", name })),
      ...Object.keys(first.varied ?? {}).map((name) => ({ kind: "setting", name })),
    ].filter((f, _, all) => all.length <= 8 || f.kind === "value");
  }, [job]);

  const rows = useMemo(() => {
    const list = [...(job?.rows ?? [])];
    const isMetric = COLUMNS.some((c) => c.key === sort.key);
    const get = (r: BatchRow): Level | undefined => (isMetric ? (r.status === "done" ? r[sort.key as Metric] : undefined) : level(r, sort.key));
    list.sort((x, y) => {
      const a = get(x), b = get(y);
      if (a === undefined || b === undefined) return a === b ? x.index - y.index : a === undefined ? 1 : -1;
      const order = typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b), undefined, { numeric: true });
      return (sort.down ? -order : order) || x.index - y.index;
    });
    return list;
  }, [job, sort]);

  const toggle = (index: number) => setSelected((current) => {
    const next = new Set(current);
    if (next.has(index)) next.delete(index); else next.add(index);
    return next;
  });

  const save = async () => {
    if (!job) return;
    setError(null);
    try {
      const out = await saveBatchRows(job.id, [...selected], ["sweep"]);
      setSaved(`Saved ${out.length} to the library.`);
      setSelected(new Set());
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const sortHeader = (key: string, label: string, help: string, left = false) => (
    <th key={key} className={left ? "left" : undefined} title={help} aria-sort={sort.key === key ? (sort.down ? "descending" : "ascending") : undefined}>
      <button className="cursor-pointer" onClick={() => setSort({ key, down: sort.key === key ? !sort.down : true })}>
        {label}{sort.key === key ? (sort.down ? " ↓" : " ↑") : ""}
      </button>
    </th>
  );
  const expanded = (name: string) => {
    const list = preview?.values[name];
    if (!list || list.length === 0) return null;
    const text = list.length > 12 ? `${list.slice(0, 11).join(", ")}, … ${list[list.length - 1]}` : list.join(", ");
    return <span className="block text-xs tnum truncate pl-0.5" style={{ color: "var(--ink-3)" }} title={list.join(", ")}>{list.length} {list.length === 1 ? "value" : "values"}: {text}</span>;
  };

  const running = job?.status === "running";
  const overall = job?.report?.overall ?? null;
  const effects = job?.report?.effects ?? [];
  const beaten = job && job.luck_sharpe > 0 ? (job.rows ?? []).filter((r) => r.status === "done" && (r.sharpe ?? 0) > job.luck_sharpe).length : 0;

  return (
    <div className="flex flex-1 min-h-0 flex-col lg:flex-row">
      <aside className="lg:w-[380px] shrink-0 overflow-auto p-3 space-y-3 border-r" style={{ background: "var(--surface)", borderColor: "var(--border)" }}>
        <h2 className="font-semibold text-[13px]">Parameter sweep</h2>
        <label className="block">
          <span className="block text-xs mb-0.5" style={{ color: "var(--ink-3)" }}>Expression, with {"{name}"} wherever a value should vary. One per line to sweep several.</span>
          <textarea className="field mono text-xs" style={{ height: 96, resize: "vertical" }} spellCheck={false} value={draft.templates}
            onChange={(e) => setDraft({ ...draft, templates: e.target.value })} />
        </label>
        <section className="space-y-1.5">
          <h3 className="text-xs font-medium" style={{ color: "var(--ink-2)" }}>Values for each parameter</h3>
          <ul className="text-xs space-y-0.5" style={{ color: "var(--ink-3)" }}>
            <li><span className="mono">3, 5, 10</span> a set of values</li>
            <li><span className="mono">5:50:5</span> linear: from 5 to 50 in steps of 5</li>
            <li><span className="mono">lin(5, 50, 10)</span> linear: 10 evenly spaced values</li>
            <li><span className="mono">log(5, 250, 6)</span> non-linear: 6 values, each a fixed multiple of the last</li>
          </ul>
          {names.length === 0 && <p className="text-xs" style={{ color: "var(--ink-3)" }}>No {"{name}"} in the expression yet.</p>}
          {names.map((n) => (
            <div key={n}>
              <label className="flex items-center gap-2">
                <span className="mono text-xs w-24 shrink-0 truncate" title={n}>{`{${n}}`}</span>
                <input className="field mono text-xs" value={draft.variables[n] ?? ""} spellCheck={false}
                  onChange={(e) => setDraft({ ...draft, variables: { ...draft.variables, [n]: e.target.value } })} />
              </label>
              <div className="pl-[104px]">{expanded(n)}</div>
            </div>
          ))}
        </section>
        <section className="space-y-1.5">
          <h3 className="text-xs font-medium" style={{ color: "var(--ink-2)" }}>Settings to sweep (optional)</h3>
          <p className="text-xs" style={{ color: "var(--ink-3)" }}>Same forms as above. Everything else comes from the Simulate page: {settings.dataset}, {settings.universe}, {settings.neutralization}, delay {settings.delay}.</p>
          {GRID_KEYS.map(({ key, label, hint }) => (
            <div key={key}>
              <label className="flex items-center gap-2">
                <span className="text-xs w-24 shrink-0" style={{ color: "var(--ink-3)" }}>{label}</span>
                <input className="field mono text-xs" placeholder={hint} value={draft.grid[key] ?? ""} spellCheck={false}
                  onChange={(e) => setDraft({ ...draft, grid: { ...draft.grid, [key]: e.target.value } })} />
              </label>
              {(draft.grid[key] ?? "").trim() !== "" && <div className="pl-[104px]">{expanded(key)}</div>}
            </div>
          ))}
        </section>

        <button className="btn btn-primary w-full py-1.5" onClick={run} disabled={starting || running || !preview}>
          {running ? "Running…" : preview ? `Run ${preview.total} ${preview.total === 1 ? "simulation" : "simulations"}` : "Run"}
        </button>
        {problem && <p className="text-xs" style={{ color: "var(--ink-2)" }}><span style={{ color: "var(--critical)" }} aria-hidden>✕ </span>{problem}</p>}
        {preview && (
          <div className="text-xs" style={{ color: "var(--ink-3)" }}>
            First few:
            {preview.sample.map((x) => <span key={x} className="mono block truncate" title={x}>{x}</span>)}
          </div>
        )}

        {recent.length > 0 && (
          <section>
            <h3 className="font-semibold text-[13px] mb-1">Recent sweeps</h3>
            <ul className="space-y-0.5">
              {recent.slice(0, 10).map((b) => (
                <li key={b.id}>
                  <button className="w-full text-left rounded px-1.5 py-1 cursor-pointer hover:bg-[var(--raised)]"
                    style={job?.id === b.id ? { background: "var(--raised)" } : undefined}
                    onClick={() => { setSelected(new Set()); setSaved(null); poll(b.id); }}>
                    <span className="mono text-xs block truncate">{b.first}</span>
                    <span className="text-xs tnum" style={{ color: "var(--ink-3)" }}>{b.total} simulations · {b.status} · {b.created.slice(0, 16).replace("T", " ")}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
      </aside>

      <main className="flex-1 min-w-0 overflow-auto p-3 space-y-3">
        {error && <p className="text-xs" style={{ color: "var(--ink-2)" }}><span style={{ color: "var(--critical)" }} aria-hidden>✕ </span>{error}</p>}
        {!job ? (
          <div className="h-[60%] flex items-center justify-center text-center" style={{ color: "var(--ink-3)" }}>
            <div>
              <p className="font-medium" style={{ color: "var(--ink-2)" }}>Run one alpha across many parameter values</p>
              <p className="text-xs mt-1">Every combination of the values you list is simulated, then summarized by parameter.</p>
            </div>
          </div>
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex-1 min-w-48">
                <div className="text-xs tnum mb-1" style={{ color: "var(--ink-2)" }}>
                  {job.done} of {job.total} simulated{job.errors ? `, ${job.errors} with errors` : ""} · {job.status}
                </div>
                <div className="h-1.5 rounded" style={{ background: "var(--raised)" }} role="progressbar" aria-valuenow={job.done} aria-valuemin={0} aria-valuemax={job.total}>
                  <div className="h-1.5 rounded" style={{ width: `${job.total ? (job.done / job.total) * 100 : 0}%`, background: "var(--accent)" }} />
                </div>
              </div>
              {running && <button className="btn text-xs" onClick={() => cancelBatch(job.id).catch((e: Error) => setError(e.message))}>Cancel</button>}
              {!running && <a className="btn text-xs" href={batchCsvUrl(job.id)} download>Download CSV</a>}
              <span className="text-xs" style={{ color: "var(--ink-3)" }}>{selected.size} selected</span>
              <button className="btn text-xs" disabled={selected.size === 0} onClick={save}>Save to library</button>
              {saved && <span className="text-xs" style={{ color: "var(--ink-2)" }}><span style={{ color: "var(--good)" }} aria-hidden>✓ </span>{saved}</span>}
            </div>

            {overall && (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                {[
                  ["Median Sharpe", num(overall.median_sharpe), `after costs ${num(overall.median_net_sharpe)}`],
                  ["Best and worst Sharpe", `${num(overall.best_sharpe)} / ${num(overall.worst_sharpe)}`, "in-sample, before costs"],
                  ["Positive before costs", `${overall.positive} of ${overall.count}`, pct(overall.positive / overall.count, 0)],
                  ["Positive after costs", `${overall.positive_after_costs} of ${overall.count}`, pct(overall.positive_after_costs / overall.count, 0)],
                ].map(([label, value, note]) => (
                  <div key={label} className="card px-3 py-2 min-w-0">
                    <div className="text-xs" style={{ color: "var(--ink-3)" }}>{label}</div>
                    <div className="text-xl font-semibold leading-tight mt-0.5 tnum">{value}</div>
                    <div className="text-xs tnum mt-0.5" style={{ color: "var(--ink-2)" }}>{note}</div>
                  </div>
                ))}
              </div>
            )}

            {job.luck_sharpe > 0 && (
              <p className="text-xs rounded-md px-3 py-1.5" style={{ background: "var(--raised)", color: "var(--ink-2)" }}>
                With {job.done - job.errors} combinations tried, the best would show an in-sample Sharpe of about <b>{num(job.luck_sharpe)}</b> by luck alone, with no real edge.{" "}
                {beaten} {beaten === 1 ? "is" : "are"} above that. Prefer a value in the middle of a good region over the single best row, and check the Test column, which wasn’t used to rank.
              </p>
            )}

            {effects.length > 0 && (
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
                {effects.map((e) => <EffectChart key={factorKey(e)} effect={e} />)}
              </div>
            )}
            {effects.length >= 2 && <HeatMap rows={job.rows ?? []} effects={effects} />}

            <section className="card min-w-0 overflow-auto">
              <table className="data text-xs">
                <thead>
                  <tr>
                    <th style={{ width: 28 }}><span className="sr-only">Select</span></th>
                    <th className="left">Expression</th>
                    {factors.map((f) => sortHeader(factorKey(f), factorLabel(f), f.kind === "value" ? "Parameter value" : "Setting"))}
                    {COLUMNS.map((c) => sortHeader(c.key, c.label, c.help))}
                    <th>Checks</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.index} style={selected.has(r.index) ? { background: "var(--raised)" } : undefined}>
                      <td><input type="checkbox" disabled={r.status !== "done"} checked={selected.has(r.index)} onChange={() => toggle(r.index)} aria-label={`Select ${r.expression}`} /></td>
                      <td className="left mono truncate" style={{ maxWidth: 340 }} title={r.expression}>{r.expression}</td>
                      {factors.map((f) => <td key={factorKey(f)}>{String(level(r, factorKey(f)) ?? "–")}</td>)}
                      {r.status === "done" ? COLUMNS.map((c) => (
                        <td key={c.key}>{c.percent ? pct(r[c.key]) : num(r[c.key], c.key === "t_stat" ? 1 : 2)}</td>
                      )) : (
                        <td colSpan={COLUMNS.length} className="left" style={{ color: "var(--ink-3)", whiteSpace: "normal" }}>
                          {r.status === "error" ? <><span style={{ color: "var(--critical)" }} aria-hidden>✕ </span>{r.error}</> : r.status === "queued" ? "Waiting…" : "Cancelled"}
                        </td>
                      )}
                      <td title={r.failed?.length ? `Failed: ${r.failed.join(", ")}` : ""}>
                        {r.status === "done" && (
                          <><span style={{ color: r.failed?.length ? "var(--critical)" : "var(--good)" }} aria-hidden>{r.failed?.length ? "✕ " : "✓ "}</span>{r.failed?.length ? `${r.failed.length} failed` : "Pass"}</>
                        )}
                      </td>
                      <td>{r.status === "done" && <button className="btn text-xs" onClick={() => onOpen(r.expression, r.settings)} title="Open in the simulator for the full results">Open</button>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          </>
        )}
      </main>
    </div>
  );
}
