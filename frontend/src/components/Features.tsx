import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { fetchFeatures, previewFeature, saveFeature } from "../api";
import { pct } from "../format";
import type { FeatureCheck, FeatureDraft, FeatureItem, FeatureReport, FeatureState, FeatureStats, FieldInfo, OperatorInfo } from "../types";
import { bars, ChartCard, color, line, Plot } from "./Chart";

const Editor = lazy(() => import("./Editor"));

// Mirrors CATEGORIES in backend/alphasim/features/spec.py.
const PREFIX: Record<string, string> = {
  price: "px", volume: "vol", technical: "tech", fundamental: "fund", event: "evt", macro: "macro", other: "misc",
};
const UNITS = ["ratio", "number", "percent", "price", "currency", "shares", "currency_per_share"];

const EMPTY: FeatureDraft = { id: "px_", version: 1, category: "price", description: "", unit: "ratio", expr: "", author: "ui", notes: "" };

const CHECK_ICON: Record<FeatureCheck["status"], { icon: string; color: string; label: string }> = {
  pass: { icon: "✓", color: "var(--good)", label: "Pass" },
  warn: { icon: "▲", color: "var(--warning)", label: "Warn" },
  fail: { icon: "✕", color: "var(--critical)", label: "Fail" },
};

const STATE: Record<FeatureState, { icon: string; color: string; label: string }> = {
  valid: { icon: "✓", color: "var(--good)", label: "Valid" },
  failed: { icon: "✕", color: "var(--critical)", label: "Failed" },
  not_validated: { icon: "–", color: "var(--ink-3)", label: "Not validated" },
  unavailable: { icon: "○", color: "var(--ink-3)", label: "Unavailable here" },
};

/** Compact number for values of any scale: returns, ratios or crores. */
function sig(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "–";
  const size = Math.abs(value);
  if (size !== 0 && (size >= 1e6 || size < 1e-3)) return value.toExponential(2);
  return Number(value.toPrecision(4)).toLocaleString("en-IN", { maximumFractionDigits: 6 });
}

function ChecksTable({ checks }: { checks: FeatureCheck[] }) {
  return (
    <table className="data text-xs">
      <thead>
        <tr><th className="left">Check</th><th className="left">Result</th><th className="left">Detail</th></tr>
      </thead>
      <tbody>
        {checks.map((c) => (
          <tr key={c.name + c.detail}>
            <td className="left whitespace-nowrap">{c.name}</td>
            <td className="left whitespace-nowrap">
              <span style={{ color: CHECK_ICON[c.status].color }} aria-hidden>{CHECK_ICON[c.status].icon} </span>
              {CHECK_ICON[c.status].label}
            </td>
            <td className="left" style={{ whiteSpace: "normal" }}>{c.detail}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="card px-3 py-2 min-w-0">
      <div className="text-xs" style={{ color: "var(--ink-3)" }}>{label}</div>
      <div className="text-lg font-semibold tnum truncate">{value}</div>
    </div>
  );
}

function StatsView({ report, stats }: { report: FeatureReport; stats: FeatureStats }) {
  const s = stats.summary;
  const centers = stats.histogram.edges.slice(0, -1).map((e, i) => (e + stats.histogram.edges[i + 1]) / 2);
  const seriesColors = [color.series1(), color.series2(), color.series3()];
  const coverage = useMemo(
    () => [bars(stats.coverage_by_year.map((r) => String(r.year)), stats.coverage_by_year.map((r) => r.coverage), color.series1(),
      { hovertemplate: "%{x}: %{y:.1%}<extra></extra>" })],
    [stats],
  );
  const histogram = useMemo(
    () => [bars(centers, stats.histogram.counts, color.series1(), { hovertemplate: "%{x:.4g}: %{y} values<extra></extra>" })],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [stats],
  );
  const samples = useMemo(
    () => stats.samples.map((x, i) => line(stats.sample_dates, x.values, x.instrument, seriesColors[i % 3], { connectgaps: false })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [stats],
  );
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
        <Stat label="Coverage of listed stock-days" value={pct(report.coverage)} />
        <Stat label="First value" value={report.first_date ?? "–"} />
        <Stat label="Median" value={sig(s.median)} />
        <Stat label="1st to 99th percentile" value={`${sig(s.p1)} to ${sig(s.p99)}`} />
      </div>
      <div className="grid gap-3 xl:grid-cols-2">
        <ChartCard title="Coverage by year" subtitle="Share of listed stock-days with a value."
          table={{ columns: ["Year", "Coverage"], rows: stats.coverage_by_year.map((r) => [r.year, pct(r.coverage)]) }}>
          <Plot data={coverage} label="Coverage by year" height={200} layout={{ yaxis: { tickformat: ".0%", rangemode: "tozero" }, showlegend: false }} />
        </ChartCard>
        <ChartCard title="Distribution" subtitle="All values, clipped to the 1st and 99th percentiles."
          table={{ columns: ["Bin centre", "Count"], rows: centers.map((c, i) => [sig(c), stats.histogram.counts[i]]) }}>
          <Plot data={histogram} label="Distribution of values" height={200} layout={{ showlegend: false, bargap: 0.1 }} />
        </ChartCard>
      </div>
      <ChartCard title="Sample stocks" subtitle="The most liquid stocks today that have values."
        table={{
          columns: ["Date", ...stats.samples.map((x) => x.instrument)],
          rows: stats.sample_dates.map((d, i) => [d, ...stats.samples.map((x) => sig(x.values[i]))]),
        }}>
        <Plot data={samples} label="Feature values for sample stocks over time" height={240} />
      </ChartCard>
    </div>
  );
}

interface Props {
  dataset: string;
  fields: FieldInfo[];
  operators: OperatorInfo[];
  onSaved: () => void;
}

export default function Features({ dataset, fields, operators, onSaved }: Props) {
  const [items, setItems] = useState<FeatureItem[]>([]);
  const [specErrors, setSpecErrors] = useState<{ file: string; error: string }[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [draft, setDraft] = useState<FeatureDraft>(EMPTY);
  const [preview, setPreview] = useState<{ report: FeatureReport; stats: FeatureStats | null; exists: boolean; key: string } | null>(null);
  const [busy, setBusy] = useState<"check" | "save" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);

  const refresh = useCallback(() => {
    fetchFeatures(dataset).then((r) => { setItems(r.features); setSpecErrors(r.errors); }).catch((e: Error) => setError(e.message));
  }, [dataset]);
  useEffect(refresh, [refresh]);

  const item = items.find((f) => f.id === selected) ?? null;
  const isPython = item?.python != null;
  const key = JSON.stringify(draft);
  const current = preview && preview.key === key ? preview : null;
  const overwrite = selected !== null && selected === draft.id;
  const canSave = current?.report.status === "pass" && (!current.exists || overwrite) && !isPython;

  const edit = (change: Partial<FeatureDraft>) => {
    setSaved(null);
    setDraft((d) => {
      const next = { ...d, ...change };
      if (change.category && change.category !== d.category) {
        const old = PREFIX[d.category] + "_";
        next.id = d.id.startsWith(old) ? PREFIX[change.category] + "_" + d.id.slice(old.length) : d.id;
      }
      return next;
    });
  };

  const open = (f: FeatureItem) => {
    setSelected(f.id);
    setPreview(null);
    setError(null);
    setSaved(null);
    setDraft({ id: f.id, version: f.version, category: f.category, description: f.description, unit: f.unit,
      expr: f.expr ?? "", author: f.author, notes: f.notes });
  };

  const startNew = () => {
    setSelected(null);
    setDraft(EMPTY);
    setPreview(null);
    setError(null);
    setSaved(null);
  };

  const check = useCallback(async () => {
    if (isPython) return;
    setBusy("check");
    setError(null);
    try {
      const result = await previewFeature(draft, dataset);
      setPreview({ ...result, key: JSON.stringify(draft) });
    } catch (e) {
      setPreview(null);
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }, [draft, dataset, isPython]);

  const save = async () => {
    setBusy("save");
    setError(null);
    try {
      await saveFeature(draft, dataset, overwrite);
      setSaved(draft.id);
      setSelected(draft.id);
      refresh();
      onSaved();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const byCategory = useMemo(() => {
    const groups = new Map<string, FeatureItem[]>();
    for (const f of items) groups.set(f.category, [...(groups.get(f.category) ?? []), f]);
    return [...groups.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [items]);

  return (
    <div className="flex flex-1 min-h-0 flex-col lg:flex-row">
      <aside className="lg:w-[320px] shrink-0 overflow-auto p-3 space-y-3 border-r" style={{ background: "var(--surface)", borderColor: "var(--border)" }}>
        <div className="flex items-center justify-between">
          <h2 className="font-semibold text-[13px]">Features on {dataset}</h2>
          <button className="btn text-xs" onClick={startNew}>New feature</button>
        </div>
        <p className="text-xs" style={{ color: "var(--ink-3)" }}>
          Validated features can be used by name in any expression. Files in <span className="mono">features/</span> follow
          <span className="mono"> docs/FEATURE_GUIDELINES.md</span>.
        </p>
        {byCategory.map(([category, list]) => (
          <section key={category}>
            <h3 className="text-xs font-medium mb-1 capitalize" style={{ color: "var(--ink-2)" }}>{category}</h3>
            <ul className="space-y-0.5">
              {list.map((f) => (
                <li key={f.id}>
                  <button
                    className="w-full text-left rounded px-2 py-1 text-xs"
                    style={{ background: f.id === selected ? "var(--raised)" : "transparent" }}
                    onClick={() => open(f)}
                    title={f.reason || f.description}
                  >
                    <span className="flex items-center gap-1.5">
                      <span style={{ color: STATE[f.state].color }} aria-hidden>{STATE[f.state].icon}</span>
                      <span className="mono truncate">{f.id}</span>
                      <span className="ml-auto shrink-0" style={{ color: "var(--ink-3)" }}>{f.python ? "python" : f.author}</span>
                    </span>
                    <span className="sr-only">{STATE[f.state].label}</span>
                    <span className="block truncate" style={{ color: "var(--ink-3)" }}>{f.description}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ))}
        {items.length === 0 && <p className="text-xs" style={{ color: "var(--ink-3)" }}>No features yet.</p>}
        {specErrors.length > 0 && (
          <section>
            <h3 className="text-xs font-medium mb-1" style={{ color: "var(--ink-2)" }}>Spec files with errors</h3>
            {specErrors.map((e) => (
              <p key={e.file} className="text-xs mb-1"><span className="mono">{e.file}</span>: {e.error}</p>
            ))}
          </section>
        )}
      </aside>

      <main className="flex-1 min-w-0 overflow-auto p-4 space-y-3">
        <section className="card p-3 space-y-2" aria-label="Feature definition">
          <h2 className="font-semibold text-[13px]">{selected ? `Feature ${selected}` : "New feature"}</h2>
          {item && (
            <p className="text-xs">
              <span style={{ color: STATE[item.state].color }} aria-hidden>{STATE[item.state].icon} </span>
              {STATE[item.state].label}{item.reason ? `: ${item.reason}` : ""}
            </p>
          )}
          <div className="grid gap-2 md:grid-cols-[1fr_160px_160px_90px]">
            <label className="block min-w-0">
              <span className="block text-xs mb-0.5" style={{ color: "var(--ink-3)" }}>Name (starts with {PREFIX[draft.category]}_)</span>
              <input className="field mono" value={draft.id} disabled={isPython} onChange={(e) => edit({ id: e.target.value })} spellCheck={false} />
            </label>
            <label className="block">
              <span className="block text-xs mb-0.5" style={{ color: "var(--ink-3)" }}>Category</span>
              <select className="field" value={draft.category} disabled={isPython} onChange={(e) => edit({ category: e.target.value })}>
                {Object.keys(PREFIX).map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
            <label className="block" title="The unit of the result. The checker infers it from the expression and must agree.">
              <span className="block text-xs mb-0.5" style={{ color: "var(--ink-3)" }}>Unit</span>
              <select className="field" value={draft.unit} disabled={isPython} onChange={(e) => edit({ unit: e.target.value })}>
                {UNITS.map((u) => <option key={u} value={u}>{u}</option>)}
              </select>
            </label>
            <label className="block" title="Increase when you change what the feature means.">
              <span className="block text-xs mb-0.5" style={{ color: "var(--ink-3)" }}>Version</span>
              <input className="field tnum" type="number" min={1} value={draft.version} disabled={isPython}
                onChange={(e) => e.target.value && edit({ version: Math.max(1, Math.round(Number(e.target.value))) })} />
            </label>
          </div>
          <label className="block">
            <span className="block text-xs mb-0.5" style={{ color: "var(--ink-3)" }}>Description: what it measures, and over what window</span>
            <input className="field" value={draft.description} disabled={isPython} onChange={(e) => edit({ description: e.target.value })} />
          </label>
          {isPython ? (
            <p className="text-xs" style={{ color: "var(--ink-2)" }}>
              Defined in <span className="mono">{item?.python}</span>, reading {item?.inputs.join(", ")}. Python features are edited as files
              and checked with <span className="mono">alphasim feature validate {item?.id}</span>.
            </p>
          ) : (
            <div>
              <span className="block text-xs mb-0.5" style={{ color: "var(--ink-3)" }}>Expression</span>
              <Suspense fallback={<div className="card" style={{ height: 150 }} />}>
                <Editor value={draft.expr} onChange={(v) => edit({ expr: v })} onRun={check} operators={operators} fields={fields}
                  serverErrors={[]} dataset={dataset} />
              </Suspense>
            </div>
          )}
          <label className="block">
            <span className="block text-xs mb-0.5" style={{ color: "var(--ink-3)" }}>Notes (optional): caveats a user should know</span>
            <input className="field" value={draft.notes} disabled={isPython} onChange={(e) => edit({ notes: e.target.value })} />
          </label>
          {!isPython && (
            <div className="flex items-center gap-2 pt-1">
              <button className="btn" onClick={check} disabled={busy !== null || !draft.expr.trim()}>
                {busy === "check" ? "Checking…" : "Check"} <span className="ml-1 text-xs opacity-70">Ctrl+Enter</span>
              </button>
              <button className="btn btn-primary" onClick={save} disabled={busy !== null || !canSave}
                title={canSave ? "" : "Run Check on the current definition first; only passing features can be saved"}>
                {busy === "save" ? "Saving…" : overwrite ? "Save changes" : "Save feature"}
              </button>
              {preview && !current && <span className="text-xs" style={{ color: "var(--ink-3)" }}>Changed since the last check.</span>}
              {current?.exists && !overwrite && (
                <span className="text-xs" style={{ color: "var(--ink-2)" }}>A feature named {draft.id} already exists. Choose another name.</span>
              )}
              {saved && (
                <span className="text-xs" style={{ color: "var(--ink-2)" }}>
                  <span style={{ color: "var(--good)" }} aria-hidden>✓ </span>Saved {saved}. It can now be used in expressions.
                </span>
              )}
            </div>
          )}
          {error && (
            <p className="text-xs" style={{ color: "var(--ink-2)" }}><span style={{ color: "var(--critical)" }} aria-hidden>✕ </span>{error}</p>
          )}
        </section>

        {(current ?? (item && item.checks.length ? { report: { checks: item.checks } } : null)) && (
          <section className="card p-3">
            <h3 className="font-semibold text-[13px] mb-1">
              {current ? (current.report.status === "pass" ? "All checks passed" : "Some checks failed") : "Last validation"}
            </h3>
            <ChecksTable checks={(current ?? { report: { checks: item!.checks } }).report.checks} />
          </section>
        )}
        {current?.stats && <StatsView report={current.report} stats={current.stats} />}
      </main>
    </div>
  );
}
