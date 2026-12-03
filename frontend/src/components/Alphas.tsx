import { useCallback, useEffect, useMemo, useState } from "react";
import { deleteAlpha, fetchAlphas, fetchCorrelation, refreshAlpha, updateAlpha } from "../api";
import { num, pct } from "../format";
import type { AlphaEntry, Basis, CorrelationResult, Period } from "../types";

type SortKey = "name" | "sharpe" | "net_sharpe" | "test_sharpe" | "returns" | "turnover" | "fitness" | "drawdown" | "created";

const COLUMNS: { key: SortKey; label: string; help: string }[] = [
  { key: "sharpe", label: "Sharpe", help: "In-sample, before costs" },
  { key: "net_sharpe", label: "After costs", help: "In-sample Sharpe after costs" },
  { key: "test_sharpe", label: "Test", help: "Test-period Sharpe before costs" },
  { key: "returns", label: "Returns", help: "In-sample, annualized, before costs" },
  { key: "turnover", label: "Turnover", help: "Average daily traded value / book" },
  { key: "fitness", label: "Fitness", help: "In-sample, before costs" },
  { key: "drawdown", label: "Drawdown", help: "In-sample, before costs" },
];

function metric(a: AlphaEntry, period: Period, basis: Basis) {
  return a.metrics[period][basis];
}

function value(a: AlphaEntry, key: SortKey): number | string {
  switch (key) {
    case "name": return a.name.toLowerCase();
    case "created": return a.created;
    case "net_sharpe": return metric(a, "in_sample", "net").sharpe;
    case "test_sharpe": return metric(a, "test", "gross").sharpe;
    default: return metric(a, "in_sample", "gross")[key];
  }
}

/** Blue for positive, red for negative, stronger with size. Text carries the number, so color is only an aid. */
function cellColor(v: number | null): string {
  if (v === null) return "transparent";
  const strength = Math.min(Math.abs(v), 1) * 0.55;
  return v >= 0 ? `rgba(42,120,214,${strength})` : `rgba(227,73,72,${strength})`;
}

function Matrix({ result }: { result: CorrelationResult }) {
  const short = (name: string) => (name.length > 26 ? name.slice(0, 25) + "…" : name);
  return (
    <section className="card p-3 space-y-2">
      <h3 className="font-semibold text-[13px]">Correlation of daily PnL, before costs</h3>
      <div className="overflow-auto">
        <table className="data text-xs" style={{ width: "auto" }}>
          <thead>
            <tr><th></th>{result.names.map((n, i) => <th key={result.ids[i]} title={n}>{i + 1}</th>)}</tr>
          </thead>
          <tbody>
            {result.matrix.map((row, i) => (
              <tr key={result.ids[i]}>
                <td className="mono" title={result.names[i]}>{i + 1}. {short(result.names[i])}</td>
                {row.map((v, j) => <td key={j} style={{ background: cellColor(i === j ? null : v) }}>{i === j ? "–" : num(v)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs" style={{ color: "var(--ink-2)" }}>
        Held together at equal capital over the {result.combined.gross.days.toLocaleString("en-IN")} sessions they share:
        Sharpe <b>{num(result.combined.gross.sharpe)}</b> before costs and <b>{num(result.combined.net.sharpe)}</b> after,
        returns {pct(result.combined.gross.returns)} and {pct(result.combined.net.returns)}.
      </p>
      <p className="text-xs" style={{ color: "var(--ink-3)" }}>
        Each alpha pays its own costs here. A real combined book nets opposite trades first, so the after-cost figure is a lower bound.
      </p>
    </section>
  );
}

interface Props {
  onOpen: (alpha: AlphaEntry) => void;
}

export default function Alphas({ onOpen }: Props) {
  const [items, setItems] = useState<AlphaEntry[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [sort, setSort] = useState<{ key: SortKey; down: boolean }>({ key: "sharpe", down: true });
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [matrix, setMatrix] = useState<CorrelationResult | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  const refresh = useCallback(() => {
    fetchAlphas().then((list) => { setItems(list); setLoaded(true); }).catch((e: Error) => setError(e.message));
  }, []);
  useEffect(refresh, [refresh]);

  const shown = useMemo(() => {
    const words = filter.toLowerCase().split(/\s+/).filter(Boolean);
    const matches = (a: AlphaEntry) => {
      const text = `${a.name} ${a.expression} ${a.tags.join(" ")} ${a.settings.universe} ${a.settings.dataset} ${a.settings.neutralization}`.toLowerCase();
      return words.every((w) => text.includes(w));
    };
    const list = items.filter(matches);
    list.sort((a, b) => {
      if (a.favourite !== b.favourite) return a.favourite ? -1 : 1;
      const x = value(a, sort.key), y = value(b, sort.key);
      const order = x < y ? -1 : x > y ? 1 : 0;
      return sort.down ? -order : order;
    });
    return list;
  }, [items, filter, sort]);

  const act = async (label: string, work: () => Promise<unknown>) => {
    setBusy(label);
    setError(null);
    try {
      await work();
      refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const toggle = (id: string) => {
    setMatrix(null);
    setSelected((current) => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  };

  const compare = () => act("compare", async () => setMatrix(await fetchCorrelation(shown.filter((a) => selected.has(a.id)).map((a) => a.id))));
  const remove = () => act("delete", async () => {
    for (const id of selected) await deleteAlpha(id);
    setSelected(new Set());
    setMatrix(null);
  });
  const header = (key: SortKey, label: string, help: string) => (
    <th key={key} className={key === "name" ? "left" : undefined} title={help} aria-sort={sort.key === key ? (sort.down ? "descending" : "ascending") : undefined}>
      <button className="cursor-pointer" onClick={() => setSort({ key, down: sort.key === key ? !sort.down : true })}>
        {label}{sort.key === key ? (sort.down ? " ↓" : " ↑") : ""}
      </button>
    </th>
  );
  const stale = items.filter((a) => a.stale);

  return (
    <main className="flex-1 min-h-0 overflow-auto p-4 space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="font-semibold text-base mr-2">Alpha library</h2>
        <input className="field" style={{ width: 300 }} placeholder="Filter by name, expression, tag, universe" value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter alphas" />
        <span className="text-xs tnum" style={{ color: "var(--ink-3)" }}>{shown.length} of {items.length}</span>
        <span className="ml-auto" />
        <span className="text-xs" style={{ color: "var(--ink-3)" }}>{selected.size} selected</span>
        <button className="btn text-xs" disabled={selected.size < 2 || busy !== null} onClick={compare} title="Correlation between the selected alphas, and what they earn together">
          {busy === "compare" ? "Comparing…" : "Compare"}
        </button>
        <button className="btn text-xs" disabled={selected.size === 0 || busy !== null} onClick={remove} title="Remove the selected alphas from the library">
          {busy === "delete" ? "Removing…" : "Remove"}
        </button>
      </div>

      {error && <p className="text-xs" style={{ color: "var(--ink-2)" }}><span style={{ color: "var(--critical)" }} aria-hidden>✕ </span>{error}</p>}
      {stale.length > 0 && (
        <p className="text-xs rounded-md px-3 py-1.5" style={{ background: "var(--wash-warning)", color: "var(--ink-2)" }}>
          <span style={{ color: "var(--warning)" }} aria-hidden>▲ </span>
          {stale.length} {stale.length === 1 ? "alpha was" : "alphas were"} last simulated on older data, so {stale.length === 1 ? "its" : "their"} numbers may have changed.{" "}
          <button className="underline cursor-pointer" disabled={busy !== null}
            onClick={() => act("refresh", async () => { for (const a of stale) await refreshAlpha(a.id); })}>
            {busy === "refresh" ? "Simulating again…" : "Simulate again"}
          </button>
        </p>
      )}

      {matrix && <Matrix result={matrix} />}

      {loaded && items.length === 0 ? (
        <div className="card p-6 text-center" style={{ color: "var(--ink-2)" }}>
          <p className="font-medium">No saved alphas yet</p>
          <p className="text-xs mt-1" style={{ color: "var(--ink-3)" }}>
            Simulate an expression and press “Save to library”, or save rows from a batch. Saved alphas are files in <span className="mono">alphas/</span>.
          </p>
        </div>
      ) : (
        <section className="card min-w-0 overflow-auto">
          <table className="data text-xs">
            <thead>
              <tr>
                <th className="left" style={{ width: 28 }}><span className="sr-only">Select</span></th>
                {header("name", "Alpha", "Name and expression")}
                <th className="left">Settings</th>
                {COLUMNS.map((c) => header(c.key, c.label, c.help))}
                <th>Checks</th>
                {header("created", "Saved", "When it was first saved")}
                <th></th>
              </tr>
            </thead>
            <tbody>
              {shown.map((a) => {
                const g = metric(a, "in_sample", "gross");
                return (
                  <tr key={a.id} style={selected.has(a.id) ? { background: "var(--raised)" } : undefined}>
                    <td className="left"><input type="checkbox" checked={selected.has(a.id)} onChange={() => toggle(a.id)} aria-label={`Select ${a.name}`} /></td>
                    <td className="left" style={{ whiteSpace: "normal", minWidth: 260, maxWidth: 420 }}>
                      <button className="mr-1 cursor-pointer" title={a.favourite ? "Remove from favourites" : "Add to favourites"} aria-pressed={a.favourite}
                        style={{ color: a.favourite ? "var(--warning)" : "var(--ink-3)" }}
                        onClick={() => act("fav", () => updateAlpha(a.id, { favourite: !a.favourite }))}>{a.favourite ? "★" : "☆"}</button>
                      <span className="font-medium">{a.name}</span>
                      {a.stale && <span className="ml-1" style={{ color: "var(--warning)" }} title="Simulated on older data">▲</span>}
                      <span className="mono block truncate" style={{ color: "var(--ink-3)" }} title={a.expression}>{a.expression}</span>
                      {a.tags.length > 0 && <span style={{ color: "var(--ink-3)" }}>{a.tags.map((t) => `#${t}`).join(" ")}</span>}
                    </td>
                    <td className="left" style={{ color: "var(--ink-2)" }}>
                      {a.settings.universe} · d{a.settings.delay} · {a.settings.neutralization}
                      {a.settings.decay > 0 ? ` · decay ${a.settings.decay}` : ""}
                      {a.settings.short_mode !== "theoretical" ? ` · ${a.settings.short_mode.replace("_", " ")}` : ""}
                      {a.settings.hedge === "index" ? " · hedged" : ""}
                    </td>
                    <td>{num(g.sharpe)}</td>
                    <td>{num(metric(a, "in_sample", "net").sharpe)}</td>
                    <td>{num(metric(a, "test", "gross").sharpe)}</td>
                    <td>{pct(g.returns)}</td>
                    <td>{pct(g.turnover)}</td>
                    <td>{num(g.fitness)}</td>
                    <td>{pct(g.drawdown)}</td>
                    <td title={a.checks.failed.length ? `Failed: ${a.checks.failed.join(", ")}` : "No failed checks"}>
                      <span style={{ color: a.checks.failed.length ? "var(--critical)" : "var(--good)" }} aria-hidden>{a.checks.failed.length ? "✕ " : "✓ "}</span>
                      {a.checks.failed.length ? `${a.checks.failed.length} failed` : "Pass"}
                    </td>
                    <td>{a.created.slice(0, 10)}</td>
                    <td><button className="btn text-xs" onClick={() => onOpen(a)} title="Load this expression and its settings into the simulator">Open</button></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>
      )}
      <p className="text-xs" style={{ color: "var(--ink-3)" }}>
        Sharpe, returns, fitness and drawdown are in-sample. “Test” is the held-out final period. Select two or more alphas and press Compare.
      </p>
    </main>
  );
}
