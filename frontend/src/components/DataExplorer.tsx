import { useEffect, useMemo, useState } from "react";
import { fetchFieldStats } from "../api";
import { pct } from "../format";
import type { FieldInfo, FieldStats, OperatorInfo } from "../types";
import { bars, ChartCard, color, line, Plot } from "./Chart";

function sig(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "–";
  const size = Math.abs(value);
  if (size !== 0 && (size >= 1e6 || size < 1e-3)) return value.toExponential(2);
  return Number(value.toPrecision(4)).toLocaleString("en-IN", { maximumFractionDigits: 6 });
}

function FieldDetail({ dataset, name, onUse }: { dataset: string; name: string; onUse: (text: string) => void }) {
  const [detail, setDetail] = useState<FieldStats | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    setDetail(null);
    setError(null);
    fetchFieldStats(dataset, name).then((d) => !cancelled && setDetail(d)).catch((e: Error) => !cancelled && setError(e.message));
    return () => { cancelled = true; };
  }, [dataset, name]);

  const stats = detail?.stats;
  const coverage = useMemo(() => (stats ? [bars(stats.coverage_by_year.map((r) => String(r.year)), stats.coverage_by_year.map((r) => r.coverage), color.series1(), { hovertemplate: "%{x}: %{y:.1%}<extra></extra>" })] : []), [stats]);
  const centers = useMemo(() => (stats ? stats.histogram.edges.slice(0, -1).map((e, i) => (e + stats.histogram.edges[i + 1]) / 2) : []), [stats]);
  const histogram = useMemo(() => (stats ? [bars(centers, stats.histogram.counts, color.series1(), { hovertemplate: "%{x:.4g}: %{y} values<extra></extra>" })] : []), [stats, centers]);
  const samples = useMemo(() => {
    const palette = [color.series1(), color.series2(), color.series3()];
    return stats ? stats.samples.map((x, i) => line(stats.sample_dates, x.values, x.instrument, palette[i % 3], { connectgaps: false })) : [];
  }, [stats]);

  if (error) return <p className="text-xs" style={{ color: "var(--ink-2)" }}>✕ {error}</p>;
  if (!detail || !stats) return <p className="text-xs" style={{ color: "var(--ink-3)" }}>Loading {name}…</p>;
  const s = stats.summary;
  return (
    <div className="space-y-3">
      <header className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="mono font-semibold text-base">{detail.name}</h2>
        <span className="text-xs" style={{ color: "var(--ink-3)" }}>{detail.category} · {detail.type} · {detail.unit}</span>
        <button className="btn text-xs ml-auto" onClick={() => onUse(detail.name)}>Use in the simulator</button>
      </header>
      <p className="text-[13px]" style={{ color: "var(--ink-2)" }}>{detail.description}</p>
      {detail.definition && <p className="mono text-xs" style={{ color: "var(--ink-3)" }}>{detail.definition}</p>}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
        {[
          ["Coverage of all stock-days", pct(detail.coverage)],
          ["First to last value", `${detail.first_date ?? "–"} to ${detail.last_date ?? "–"}`],
          ["Median", sig(s.median)],
          ["1st to 99th percentile", `${sig(s.p1)} to ${sig(s.p99)}`],
        ].map(([label, value]) => (
          <div key={label} className="card px-3 py-2 min-w-0">
            <div className="text-xs" style={{ color: "var(--ink-3)" }}>{label}</div>
            <div className="text-sm font-semibold tnum truncate" title={value}>{value}</div>
          </div>
        ))}
      </div>
      <div className="grid gap-3 xl:grid-cols-2">
        <ChartCard title="Coverage by year" subtitle="Share of listed stock-days with a value."
          table={{ columns: ["Year", "Coverage"], rows: stats.coverage_by_year.map((r) => [r.year, pct(r.coverage)]) }}>
          <Plot data={coverage} label="Coverage by year" height={200} layout={{ xaxis: { type: "category" }, yaxis: { tickformat: ".0%", rangemode: "tozero" }, showlegend: false, hovermode: "closest" }} />
        </ChartCard>
        <ChartCard title="Distribution" subtitle="All values, clipped to the 1st and 99th percentiles."
          table={{ columns: ["Bin centre", "Count"], rows: centers.map((c, i) => [sig(c), stats.histogram.counts[i]]) }}>
          <Plot data={histogram} label="Distribution of values" height={200} layout={{ showlegend: false, bargap: 0.1, hovermode: "closest" }} />
        </ChartCard>
      </div>
      <ChartCard title="Sample stocks" subtitle="The most liquid stocks today that have values."
        table={{ columns: ["Date", ...stats.samples.map((x) => x.instrument)], rows: stats.sample_dates.map((d, i) => [d, ...stats.samples.map((x) => sig(x.values[i]))]) }}>
        <Plot data={samples} label={`${detail.name} for sample stocks over time`} height={240} />
      </ChartCard>
    </div>
  );
}

function OperatorDetail({ operator, onUse }: { operator: OperatorInfo; onUse: (text: string) => void }) {
  return (
    <div className="space-y-3">
      <header className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="mono font-semibold text-base">{operator.signature}</h2>
        <span className="text-xs" style={{ color: "var(--ink-3)" }}>{operator.category} · returns {operator.returns}</span>
      </header>
      <p className="text-[13px]" style={{ color: "var(--ink-2)", whiteSpace: "pre-wrap" }}>{operator.doc}</p>
      {operator.example && (
        <section className="card p-3">
          <h3 className="text-xs font-medium mb-1" style={{ color: "var(--ink-3)" }}>Example</h3>
          <div className="flex items-center gap-3">
            <code className="mono text-[13px] flex-1 min-w-0 truncate">{operator.example}</code>
            <button className="btn text-xs shrink-0" onClick={() => onUse(operator.example)}>Use in the simulator</button>
          </div>
        </section>
      )}
    </div>
  );
}

interface Props {
  dataset: string;
  fields: FieldInfo[];
  operators: OperatorInfo[];
  onUse: (expression: string) => void;
}

export default function DataExplorer({ dataset, fields, operators, onUse }: Props) {
  const [mode, setMode] = useState<"fields" | "operators">("fields");
  const [filter, setFilter] = useState("");
  const [selected, setSelected] = useState<string | null>(null);

  const words = filter.toLowerCase().split(/\s+/).filter(Boolean);
  const groups = useMemo(() => {
    const items = mode === "fields"
      ? fields.map((f) => ({ name: f.name, category: f.category, text: `${f.name} ${f.description} ${f.category}`, note: pct(f.coverage, 0), help: f.description }))
      : operators.map((o) => ({ name: o.name, category: o.category, text: `${o.name} ${o.doc} ${o.category}`, note: "", help: o.doc }));
    const map = new Map<string, typeof items>();
    for (const item of items) {
      if (!words.every((w) => item.text.toLowerCase().includes(w))) continue;
      map.set(item.category, [...(map.get(item.category) ?? []), item]);
    }
    return [...map.entries()].sort(([a], [b]) => a.localeCompare(b));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, fields, operators, filter]);

  const operator = mode === "operators" ? operators.find((o) => o.name === selected) : undefined;
  const field = mode === "fields" ? fields.find((f) => f.name === selected) : undefined;

  return (
    <div className="flex flex-1 min-h-0 flex-col lg:flex-row">
      <aside className="lg:w-[320px] shrink-0 overflow-auto p-3 space-y-2 border-r" style={{ background: "var(--surface)", borderColor: "var(--border)" }}>
        <div className="seg text-xs w-full" role="group" aria-label="What to browse">
          <button className="flex-1" aria-pressed={mode === "fields"} onClick={() => { setMode("fields"); setSelected(null); }}>Fields ({fields.length})</button>
          <button className="flex-1" aria-pressed={mode === "operators"} onClick={() => { setMode("operators"); setSelected(null); }}>Operators ({operators.length})</button>
        </div>
        <input className="field" placeholder={mode === "fields" ? "Search fields" : "Search operators"} value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Search" />
        {groups.map(([category, list]) => (
          <section key={category}>
            <h3 className="text-xs font-medium mb-0.5 capitalize" style={{ color: "var(--ink-2)" }}>{category} ({list.length})</h3>
            <ul>
              {list.map((item) => (
                <li key={item.name}>
                  <button className="w-full text-left rounded px-2 py-0.5 text-xs flex items-center gap-2 cursor-pointer hover:bg-[var(--raised)]"
                    style={item.name === selected ? { background: "var(--raised)" } : undefined} title={item.help} onClick={() => setSelected(item.name)}>
                    <span className="mono truncate">{item.name}</span>
                    {item.note && <span className="ml-auto shrink-0 tnum" style={{ color: "var(--ink-3)" }}>{item.note}</span>}
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ))}
        {groups.length === 0 && <p className="text-xs" style={{ color: "var(--ink-3)" }}>Nothing matches.</p>}
      </aside>
      <main className="flex-1 min-w-0 overflow-auto p-4">
        {field ? <FieldDetail dataset={dataset} name={field.name} onUse={onUse} />
          : operator ? <OperatorDetail operator={operator} onUse={onUse} />
          : (
            <div className="h-[60%] flex items-center justify-center text-center" style={{ color: "var(--ink-3)" }}>
              <div>
                <p className="font-medium" style={{ color: "var(--ink-2)" }}>{mode === "fields" ? `Fields in ${dataset}` : "Operators"}</p>
                <p className="text-xs mt-1">{mode === "fields" ? "Pick a field to see its coverage, distribution and sample series. The percentage is its coverage." : "Pick an operator to see what it does and an example."}</p>
              </div>
            </div>
          )}
      </main>
    </div>
  );
}
