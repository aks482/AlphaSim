import { useEffect, useMemo, useState } from "react";
import { saveAlpha } from "../api";
import { inr, num, pct, whole } from "../format";
import type { Basis, Check, Metrics, Period, SimResult } from "../types";
import { bars, ChartCard, color, line, Plot, type TableView } from "./Chart";
import Ledger from "./Ledger";

type Tab = "performance" | "risk" | "signal" | "transactions";

const PERIOD_LABEL: Record<Period, string> = { in_sample: "In-sample", test: "Test", all: "All" };

/** Tables of daily series show one row per month, because thousands of rows help nobody. */
function monthly(dates: string[], columns: Record<string, (number | null)[]>, format: (v: number | null) => string): TableView {
  const names = Object.keys(columns);
  const rows: (string | number)[][] = [];
  dates.forEach((date, i) => {
    const isLast = i === dates.length - 1 || dates[i + 1].slice(0, 7) !== date.slice(0, 7);
    if (isLast) rows.push([date, ...names.map((n) => format(columns[n][i]))]);
  });
  return { columns: ["Date", ...names], rows: rows.reverse() };
}

function Tile({ label, value, other, help }: { label: string; value: string; other: string; help: string }) {
  return (
    <div className="card px-3 py-2 min-w-0" title={help}>
      <div className="text-xs" style={{ color: "var(--ink-3)" }}>{label}</div>
      <div className="text-2xl font-semibold leading-tight mt-0.5">{value}</div>
      <div className="text-xs tnum mt-0.5" style={{ color: "var(--ink-2)" }}>{other}</div>
    </div>
  );
}

const STATUS: Record<Check["status"], { icon: string; label: string; color: string }> = {
  pass: { icon: "✓", label: "Pass", color: "var(--good)" },
  fail: { icon: "✕", label: "Fail", color: "var(--critical)" },
  warn: { icon: "▲", label: "Warn", color: "var(--warning)" },
  not_run: { icon: "–", label: "Not run", color: "var(--ink-3)" },
};

function checkValue(check: Check): string {
  if (check.value === null) return "–";
  if (check.name === "Turnover" || check.name === "Stock weight") return pct(check.value);
  if (check.name === "Units") return whole(check.value);
  return num(check.value);
}

function Checks({ checks }: { checks: Check[] }) {
  return (
    <section className="card p-3">
      <h3 className="font-semibold text-[13px] mb-0.5">Checks</h3>
      <p className="text-xs mb-2" style={{ color: "var(--ink-3)" }}>In-sample, before costs. Limits are editable in the left panel.</p>
      <table className="data text-xs">
        <thead>
          <tr><th>Check</th><th className="left">Result</th><th>Value</th><th>Limit</th></tr>
        </thead>
        <tbody>
          {checks.map((c) => {
            const status = STATUS[c.status];
            return (
              <tr key={c.name} title={`${c.description} ${c.source}.`}>
                <td>{c.name}</td>
                <td className="left">
                  <span style={{ color: status.color }} aria-hidden>{status.icon} </span>
                  {status.label}
                </td>
                <td>{checkValue(c)}</td>
                <td style={{ color: "var(--ink-3)" }}>{c.limit ?? "–"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}

function YearlyTable({ result, basis }: { result: SimResult; basis: Basis }) {
  return (
    <section className="card p-3 min-w-0">
      <h3 className="font-semibold text-[13px] mb-2">By year, {basis === "gross" ? "before" : "after"} costs</h3>
      <div className="overflow-auto">
        <table className="data text-xs">
          <thead>
            <tr>
              <th>Year</th><th>Sharpe</th><th>Returns</th><th>Turnover</th><th>Fitness</th><th>Drawdown</th><th>Margin (bps)</th><th>Long</th><th>Short</th><th>PnL</th>
            </tr>
          </thead>
          <tbody>
            {result.yearly.map((y) => {
              const m = y[basis];
              const test = result.test_start !== null && `${y.year}-12-31` >= result.test_start;
              return (
                <tr key={y.year} style={test ? { background: "var(--test-band)" } : undefined}>
                  <td>{y.year}{test ? " (test)" : ""}</td>
                  <td>{num(m.sharpe)}</td>
                  <td>{pct(m.returns)}</td>
                  <td>{pct(m.turnover)}</td>
                  <td>{num(m.fitness)}</td>
                  <td>{pct(m.drawdown)}</td>
                  <td>{num(m.margin_bps, 1)}</td>
                  <td>{whole(m.long_count)}</td>
                  <td>{whole(m.short_count)}</td>
                  <td>{inr(m.pnl)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function testBand(result: SimResult): object {
  const { dates } = result.series;
  if (!result.test_start || dates.length === 0) return {};
  return {
    shapes: [{
      type: "rect", xref: "x", yref: "paper", x0: result.test_start, x1: dates[dates.length - 1], y0: 0, y1: 1,
      fillcolor: color.band(), line: { width: 0 }, layer: "below",
    }],
    // Above the plot area, so the label never sits on a line.
    annotations: [{
      x: result.test_start, xref: "x", xanchor: "left", y: 1, yref: "paper", yanchor: "bottom", text: "Test period",
      showarrow: false, font: { size: 11, color: color.ink3() },
    }],
    margin: { t: 30 },
  };
}

function Performance({ result, basis }: { result: SimResult; basis: Basis }) {
  const s = result.series;
  const pnl = useMemo(
    () => [line(s.dates, s.cum_pnl_gross, "Before costs", color.series1(), { hovertemplate: "%{y:.1%}" }),
           line(s.dates, s.cum_pnl_net, "After costs", color.series2(), { hovertemplate: "%{y:.1%}" })],
    [s],
  );
  const pnlLayout = useMemo(() => ({ yaxis: { tickformat: ".0%" }, ...testBand(result) }), [result]);
  const yearlySharpe = useMemo(() => {
    const values = result.yearly.map((y) => y[basis].sharpe);
    return [bars(result.yearly.map((y) => String(y.year)), values, values.map((v) => (v >= 0 ? color.positive() : color.negative())), { hovertemplate: "%{x}: %{y:.2f}<extra></extra>" })];
  }, [result, basis]);
  return (
    <div className="space-y-3">
      <ChartCard
        title="Cumulative PnL, as a return on capital"
        subtitle={`Constant book, no compounding. Capital is ${inr(result.capital)}, the larger side of the book.`}
        table={monthly(s.dates, { "Before costs": s.cum_pnl_gross, "After costs": s.cum_pnl_net }, (v) => pct(v))}
      >
        <Plot data={pnl} layout={pnlLayout} height={300} label="Cumulative PnL before and after costs" />
      </ChartCard>
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
        <div className="space-y-3 min-w-0">
          <Checks checks={result.checks} />
          {result.similar && result.similar.length > 0 && (
            <section className="card p-3">
              <h3 className="font-semibold text-[13px] mb-0.5">Most similar saved alphas</h3>
              <p className="text-xs mb-2" style={{ color: "var(--ink-3)" }}>Correlation of daily PnL before costs.</p>
              <table className="data text-xs">
                <thead><tr><th>Alpha</th><th>Correlation</th><th>Its Sharpe</th></tr></thead>
                <tbody>
                  {result.similar.map((m) => (
                    <tr key={m.id}><td className="truncate" style={{ maxWidth: 260 }}>{m.name}</td><td>{num(m.correlation)}</td><td>{num(m.sharpe)}</td></tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}
        </div>
        <ChartCard
          title={`Sharpe by year, ${basis === "gross" ? "before" : "after"} costs`}
          table={{ columns: ["Year", "Sharpe"], rows: result.yearly.map((y) => [y.year, num(y[basis].sharpe)]) }}
        >
          <Plot data={yearlySharpe} layout={{ xaxis: { type: "category", tickangle: -45, automargin: true }, yaxis: { zeroline: true } }} height={280} label="Sharpe ratio by year" />
        </ChartCard>
      </div>
      <YearlyTable result={result} basis={basis} />
    </div>
  );
}

function Risk({ result }: { result: SimResult }) {
  const s = result.series;
  const band = useMemo(() => testBand(result), [result]);
  const dd = useMemo(() => [line(s.dates, s.drawdown, "Drawdown", color.series1(), { fill: "tozeroy", fillcolor: "rgba(42,120,214,0.10)", hovertemplate: "%{y:.1%}<extra></extra>" })], [s]);
  const sharpe = useMemo(() => [line(s.dates, s.rolling_sharpe, "Rolling Sharpe", color.series1(), { hovertemplate: "%{y:.2f}<extra></extra>" })], [s]);
  const turnover = useMemo(() => [line(s.dates, s.turnover, "Turnover", color.series1(), { hovertemplate: "%{y:.1%}<extra></extra>" })], [s]);
  const counts = useMemo(() => [line(s.dates, s.long_count, "Long", color.series1()), line(s.dates, s.short_count, "Short", color.series2())], [s]);
  const net = useMemo(() => [line(s.dates, s.net_exposure, "Net exposure", color.series1(), { hovertemplate: "%{y:.1%}<extra></extra>" })], [s]);
  const concentration = useMemo(() => [
    line(s.dates, s.max_weight, "Largest stock", color.series1(), { hovertemplate: "%{y:.1%}" }),
    line(s.dates, s.top5_weight, "Largest five", color.series2(), { hovertemplate: "%{y:.1%}" }),
  ], [s]);
  const sectors = useMemo(() => {
    const ordered = [...result.sector_exposure].reverse();
    return [bars(ordered.map((r) => r.gross), ordered.map((r) => r.group), color.series1(), { orientation: "h", hovertemplate: "%{y}: %{x:.1%}<extra></extra>" })];
  }, [result]);
  const percent = { yaxis: { tickformat: ".0%" } };
  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
      <ChartCard title="Drawdown" subtitle="Fall from peak cumulative PnL, before costs, on capital." table={monthly(s.dates, { Drawdown: s.drawdown }, (v) => pct(v))}>
        <Plot data={dd} layout={{ ...percent, ...band }} label="Drawdown over time" />
      </ChartCard>
      <ChartCard title="Rolling Sharpe, 6 months" subtitle="Before costs." table={monthly(s.dates, { Sharpe: s.rolling_sharpe }, (v) => num(v))}>
        <Plot data={sharpe} layout={{ yaxis: { zeroline: true }, ...band }} label="Rolling six-month Sharpe" />
      </ChartCard>
      <ChartCard title="Turnover, 1-month average" subtitle="Daily traded value as a share of the book." table={monthly(s.dates, { Turnover: s.turnover }, (v) => pct(v))}>
        <Plot data={turnover} layout={{ ...percent, ...band }} label="Turnover over time" />
      </ChartCard>
      <ChartCard title="Long and short positions" subtitle="1-month average count." table={monthly(s.dates, { Long: s.long_count, Short: s.short_count }, (v) => whole(v))}>
        <Plot data={counts} layout={band} label="Number of long and short positions" />
      </ChartCard>
      <ChartCard title="Net exposure" subtitle={`Share of the book. Beta to the equal-weighted universe: ${num(result.market_beta)}.`} table={monthly(s.dates, { Net: s.net_exposure }, (v) => pct(v))}>
        <Plot data={net} layout={{ ...percent, ...band }} label="Net exposure over time" />
      </ChartCard>
      <ChartCard title="Concentration" subtitle="Share of the gross book." table={monthly(s.dates, { "Largest stock": s.max_weight, "Largest five": s.top5_weight }, (v) => pct(v))}>
        <Plot data={concentration} layout={{ ...percent, ...band }} label="Largest stock and largest five stocks as a share of the book" />
      </ChartCard>
      <ChartCard
        title="Average gross exposure by sector"
        table={{ columns: ["Sector", "Gross", "Net"], rows: result.sector_exposure.map((r) => [r.group, pct(r.gross), pct(r.net)]) }}
      >
        <Plot data={sectors} layout={{ xaxis: { tickformat: ".0%", showgrid: true, gridcolor: "var(--grid)" }, yaxis: { gridcolor: "rgba(0,0,0,0)" }, margin: { l: 150 }, hovermode: "closest" }} height={Math.max(220, result.sector_exposure.length * 26 + 40)} label="Gross exposure by sector" />
      </ChartCard>
      <Contributors result={result} />
    </div>
  );
}

function Contributors({ result }: { result: SimResult }) {
  const rows = useMemo(() => [...result.contributors.bottom.slice().reverse(), ...result.contributors.top.slice().reverse()], [result]);
  const data = useMemo(
    () => [bars(rows.map((r) => r.pnl_on_capital), rows.map((r) => r.instrument), rows.map((r) => (r.pnl >= 0 ? color.positive() : color.negative())), { orientation: "h", hovertemplate: "%{y}: %{x:.1%}<extra></extra>" })],
    [rows],
  );
  return (
    <ChartCard
      title="Largest stock contributors"
      subtitle="Total PnL before costs, on capital."
      table={{ columns: ["Stock", "PnL", "On capital"], rows: rows.slice().reverse().map((r) => [r.instrument, inr(r.pnl), pct(r.pnl_on_capital)]) }}
    >
      <Plot data={data} layout={{ xaxis: { tickformat: ".0%", showgrid: true, zeroline: true }, yaxis: { type: "category", gridcolor: "rgba(0,0,0,0)" }, margin: { l: 96 }, hovermode: "closest", bargap: 0.3 }} height={Math.max(240, rows.length * 18 + 40)} label="Top and bottom stock contributors to PnL" />
    </ChartCard>
  );
}

function Signal({ result }: { result: SimResult }) {
  const s = result.series;
  const decay = useMemo(() => [bars(result.information_decay.map((r) => r.horizon), result.information_decay.map((r) => r.ic), color.series1(), { hovertemplate: "Day %{x}: %{y:.4f}<extra></extra>" })], [result]);
  const quintiles = useMemo(() => {
    const values = result.quantiles.map((q) => q.annual_excess_return);
    return [bars(result.quantiles.map((q) => `Q${q.quantile}`), values, values.map((v) => ((v ?? 0) >= 0 ? color.positive() : color.negative())), { hovertemplate: "%{x}: %{y:.1%}<extra></extra>" })];
  }, [result]);
  const histogram = useMemo(() => {
    const { edges, counts } = result.distribution;
    return [bars(counts.map((_, i) => (edges[i] + edges[i + 1]) / 2), counts, color.series1(), { hovertemplate: "%{x:.0f} bps: %{y} days<extra></extra>", marker: { color: color.series1() } })];
  }, [result]);
  const coverage = useMemo(() => [line(s.dates, s.universe_size, "Universe", color.series1()), line(s.dates, s.coverage, "With an alpha value", color.series2())], [s]);
  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
      <ChartCard
        title="Return by alpha quintile"
        subtitle="Next-day return against the universe, annualized, from raw alpha values. Q5 holds the highest values."
        table={{ columns: ["Quintile", "Excess return"], rows: result.quantiles.map((q) => [`Q${q.quantile}`, pct(q.annual_excess_return)]) }}
      >
        <Plot data={quintiles} layout={{ yaxis: { tickformat: ".0%", zeroline: true }, xaxis: { type: "category" }, hovermode: "closest" }} label="Annualized excess return by alpha quintile" />
      </ChartCard>
      <ChartCard
        title="Signal decay"
        subtitle="Average rank correlation of positions with the return N days ahead. Day 1 is what the book earns."
        table={{ columns: ["Days ahead", "Correlation"], rows: result.information_decay.map((r) => [r.horizon, num(r.ic, 4)]) }}
      >
        <Plot data={decay} layout={{ xaxis: { dtick: 1 }, yaxis: { zeroline: true, tickformat: ".3f" }, hovermode: "closest" }} label="Rank correlation with future returns by horizon" />
      </ChartCard>
      <ChartCard
        title="Daily PnL distribution"
        subtitle="Basis points of capital, before costs. Extremes are clipped into the end bins."
        table={{ columns: ["From (bps)", "To (bps)", "Days"], rows: result.distribution.counts.map((c, i) => [num(result.distribution.edges[i], 0), num(result.distribution.edges[i + 1], 0), c]) }}
      >
        <Plot data={histogram} layout={{ bargap: 0.04, hovermode: "closest", yaxis: { rangemode: "tozero" } }} label="Histogram of daily PnL" />
      </ChartCard>
      <ChartCard title="Signal coverage" subtitle="How many universe stocks have an alpha value each day." table={monthly(s.dates, { Universe: s.universe_size, Covered: s.coverage }, (v) => whole(v))}>
        <Plot data={coverage} layout={{ yaxis: { rangemode: "tozero" } }} label="Alpha coverage against universe size" />
      </ChartCard>
    </div>
  );
}

function headline(metrics: Metrics, other: Metrics, otherLabel: string) {
  return [
    { label: "Sharpe", value: num(metrics.sharpe), other: `${otherLabel} ${num(other.sharpe)} · t ${num(metrics.t_stat, 1)}`, help: "Mean daily PnL / standard deviation × √252. t is the mean over its standard error: below about 2, the result is hard to tell from luck." },
    { label: "Fitness", value: num(metrics.fitness), other: `${otherLabel} ${num(other.fitness)}`, help: "Sharpe × √(|Returns| / max(Turnover, 12.5%))." },
    { label: "Returns", value: pct(metrics.returns), other: `${otherLabel} ${pct(other.returns)}`, help: "Annualized PnL / capital (the larger side of the book)." },
    { label: "Turnover", value: pct(metrics.turnover), other: `${whole(metrics.long_count)} long, ${whole(metrics.short_count)} short`, help: "Average daily traded value / book." },
    { label: "Drawdown", value: pct(metrics.drawdown), other: `${otherLabel} ${pct(other.drawdown)}`, help: "Largest fall in cumulative PnL / capital." },
    { label: "Margin", value: `${num(metrics.margin_bps, 1)} bps`, other: `${otherLabel} ${num(other.margin_bps, 1)} bps`, help: "Total PnL / total traded value." },
  ];
}

function SaveToLibrary({ result }: { result: SimResult }) {
  const [state, setState] = useState<"idle" | "saving" | "saved">("idle");
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { setState("idle"); setError(null); }, [result.run_id]);
  const save = async () => {
    setState("saving");
    setError(null);
    try {
      await saveAlpha(result.expression, result.settings, result.thresholds, "", []);
      setState("saved");
    } catch (e) {
      setError((e as Error).message);
      setState("idle");
    }
  };
  return (
    <span className="flex items-center gap-2">
      {error && <span className="text-xs" style={{ color: "var(--ink-2)" }}>✕ {error}</span>}
      <button className="btn text-xs" onClick={save} disabled={state !== "idle"} title="Keep this alpha in the library, where it can be compared and combined with others">
        {state === "saved" ? "✓ Saved to library" : state === "saving" ? "Saving…" : "Save to library"}
      </button>
    </span>
  );
}

export default function Results({ result }: { result: SimResult }) {
  const [tab, setTab] = useState<Tab>("performance");
  const [basis, setBasis] = useState<Basis>("gross");
  const [period, setPeriod] = useState<Period>("in_sample");
  const metrics = result.summary[period];
  const other: Basis = basis === "gross" ? "net" : "gross";
  const tiles = headline(metrics[basis], metrics[other], other === "net" ? "After costs" : "Before costs");
  const passed = result.checks.filter((c) => c.status === "pass").length;
  const failed = result.checks.filter((c) => c.status === "fail").length;
  const tabs: { id: Tab; label: string }[] = [
    { id: "performance", label: "Performance" },
    { id: "risk", label: "Risk and exposure" },
    { id: "signal", label: "Signal" },
    { id: "transactions", label: "Transactions" },
  ];

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="seg text-xs" role="group" aria-label="Period">
          {(Object.keys(PERIOD_LABEL) as Period[]).map((p) => (
            <button key={p} aria-pressed={period === p} onClick={() => setPeriod(p)}>{PERIOD_LABEL[p]}</button>
          ))}
        </div>
        <div className="seg text-xs" role="group" aria-label="Costs">
          <button aria-pressed={basis === "gross"} onClick={() => setBasis("gross")}>Before costs</button>
          <button aria-pressed={basis === "net"} onClick={() => setBasis("net")}>After costs</button>
        </div>
        <span className="text-xs tnum" style={{ color: "var(--ink-3)" }}>
          {whole(metrics[basis].days)} sessions · from {result.first_active ?? "–"} · {result.settings.universe} · delay {result.settings.delay} · {result.settings.neutralization}{result.settings.short_mode !== "theoretical" ? ` · ${result.settings.short_mode.replace("_", " ")}` : ""}{result.hedge?.mode === "index" ? ` · index hedge ${pct(result.hedge.average_size, 0)} of book` : ""} · costs {num(result.costs_bps.buy, 1)}/{num(result.costs_bps.sell, 1)} bps buy/sell
        </span>
        <span className="text-xs ml-auto" style={{ color: "var(--ink-2)" }}>
          <span style={{ color: failed ? "var(--critical)" : "var(--good)" }} aria-hidden>{failed ? "✕ " : "✓ "}</span>
          {passed} checks passed, {failed} failed
        </span>
        <SaveToLibrary result={result} />
      </div>

      <div className="grid grid-cols-2 md:grid-cols-3 2xl:grid-cols-6 gap-2">
        {tiles.map((t) => <Tile key={t.label} {...t} />)}
      </div>

      {result.warnings.length > 0 && (
        <ul className="text-xs rounded-md px-3 py-2 space-y-0.5" style={{ background: "var(--wash-warning)", color: "var(--ink-2)" }}>
          {result.warnings.map((w, i) => (
            <li key={i}><span style={{ color: "var(--warning)" }} aria-hidden>▲ </span>{w}</li>
          ))}
        </ul>
      )}

      <nav className="flex gap-1 border-b" style={{ borderColor: "var(--border)" }} aria-label="Result views">
        {tabs.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            aria-current={tab === t.id ? "page" : undefined}
            className="px-3 py-1.5 cursor-pointer -mb-px border-b-2"
            style={{
              borderColor: tab === t.id ? "var(--accent)" : "transparent",
              color: tab === t.id ? "var(--ink)" : "var(--ink-3)",
              fontWeight: tab === t.id ? 600 : 400,
            }}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {tab === "performance" && <Performance result={result} basis={basis} />}
      {tab === "risk" && <Risk result={result} />}
      {tab === "signal" && <Signal result={result} />}
      {tab === "transactions" && <Ledger result={result} />}
    </div>
  );
}
