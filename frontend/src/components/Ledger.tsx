import { useEffect, useMemo, useState } from "react";
import { fetchLedger, fetchStock, ledgerCsvUrl, type LedgerQuery } from "../api";
import { inr, num, pct, whole } from "../format";
import type { LedgerRow, SimResult, StockDetail } from "../types";
import { ChartCard, color, line, Plot } from "./Chart";

const PAGE_SIZE = 100;

function StockPanel({ runId, instrument, onClose }: { runId: string; instrument: string; onClose: () => void }) {
  const [detail, setDetail] = useState<StockDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setDetail(null);
    setError(null);
    fetchStock(runId, instrument).then(setDetail).catch((e: Error) => setError(e.message));
  }, [runId, instrument]);
  const pnl = useMemo(() => (detail ? [line(detail.dates, detail.cum_pnl, "PnL", color.series1(), { hovertemplate: "%{y:.2%}<extra></extra>" })] : []), [detail]);
  const weight = useMemo(() => (detail ? [line(detail.dates, detail.position_weight, "Position", color.series1(), { hovertemplate: "%{y:.2%}<extra></extra>" })] : []), [detail]);
  const price = useMemo(() => (detail ? [line(detail.dates, detail.price, "Price", color.series1(), { hovertemplate: "₹%{y:,.2f}<extra></extra>" })] : []), [detail]);
  return (
    <section className="card p-3 space-y-2">
      <header className="flex flex-wrap items-center gap-3">
        <h3 className="font-semibold">{instrument}</h3>
        {detail && (
          <span className="text-xs tnum" style={{ color: "var(--ink-2)" }}>
            Total PnL {inr(detail.total_pnl)} before costs · {whole(detail.trade_count)} trades · {inr(detail.traded_value)} traded
          </span>
        )}
        <button className="btn text-xs ml-auto" onClick={onClose}>Close</button>
      </header>
      {error && <p className="text-xs" style={{ color: "var(--ink-2)" }}>✕ {error}</p>}
      {detail && (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-3">
          <ChartCard title="Contribution to PnL" subtitle="Cumulative, on capital.">
            <Plot data={pnl} layout={{ yaxis: { tickformat: ".1%" } }} height={180} label={`Cumulative PnL from ${instrument}`} />
          </ChartCard>
          <ChartCard title="Position" subtitle="Share of the book. Negative is short.">
            <Plot data={weight} layout={{ yaxis: { tickformat: ".1%", zeroline: true } }} height={180} label={`Position in ${instrument} over time`} />
          </ChartCard>
          <ChartCard title="Price as traded" subtitle="Not adjusted, so splits show as steps.">
            <Plot data={price} height={180} label={`As-traded price of ${instrument}`} />
          </ChartCard>
        </div>
      )}
    </section>
  );
}

export default function Ledger({ result }: { result: SimResult }) {
  const [filters, setFilters] = useState<LedgerQuery>({});
  const [offset, setOffset] = useState(0);
  const [rows, setRows] = useState<LedgerRow[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    fetchLedger(result.run_id, filters, offset, PAGE_SIZE)
      .then((page) => {
        if (cancelled) return;
        setRows(page.rows);
        setTotal(page.total);
      })
      .catch((e: Error) => !cancelled && setError(e.message))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [result.run_id, filters, offset]);

  const update = (change: LedgerQuery) => {
    setOffset(0);
    setFilters({ ...filters, ...change });
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end gap-2">
        <label className="text-xs" style={{ color: "var(--ink-3)" }}>
          Stock
          <select className="field block w-36 mt-0.5" value={filters.instrument ?? ""} onChange={(e) => {
            update({ instrument: e.target.value || undefined });
            setSelected(e.target.value || null);
          }}>
            <option value="">All stocks</option>
            {result.instruments.map((i) => <option key={i} value={i}>{i}</option>)}
          </select>
        </label>
        <label className="text-xs" style={{ color: "var(--ink-3)" }}>
          Side
          <select className="field block w-24 mt-0.5" value={filters.side ?? ""} onChange={(e) => update({ side: e.target.value || undefined })}>
            <option value="">Both</option>
            <option value="BUY">Buy</option>
            <option value="SELL">Sell</option>
          </select>
        </label>
        <label className="text-xs" style={{ color: "var(--ink-3)" }}>
          From
          <input className="field block w-36 mt-0.5" type="date" value={filters.start ?? ""} onChange={(e) => update({ start: e.target.value || undefined })} />
        </label>
        <label className="text-xs" style={{ color: "var(--ink-3)" }}>
          To
          <input className="field block w-36 mt-0.5" type="date" value={filters.end ?? ""} onChange={(e) => update({ end: e.target.value || undefined })} />
        </label>
        <a className="btn text-xs ml-auto" href={ledgerCsvUrl(result.run_id, filters)} download>Download CSV</a>
      </div>

      {selected && <StockPanel runId={result.run_id} instrument={selected} onClose={() => { setSelected(null); update({ instrument: undefined }); }} />}

      <section className="card min-w-0" style={{ opacity: loading ? 0.6 : 1 }}>
        <div className="overflow-auto" style={{ maxHeight: 560 }}>
          <table className="data text-xs">
            <thead className="sticky top-0">
              <tr>
                <th>Date</th><th className="left">Stock</th><th className="left">Side</th><th>Shares</th><th>Price</th><th>Value</th><th>Cost</th><th>Target weight</th><th>Position after</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={`${r.date}-${r.instrument}-${i}`}>
                  <td>{r.date}</td>
                  <td className="left">
                    <button className="underline decoration-dotted underline-offset-2 cursor-pointer" onClick={() => { setSelected(r.instrument); update({ instrument: r.instrument }); }}>
                      {r.instrument}
                    </button>
                  </td>
                  <td className="left">{r.side === "BUY" ? "Buy" : "Sell"}</td>
                  <td>{whole(Math.abs(r.shares))}</td>
                  <td>{num(r.price)}</td>
                  <td>{inr(Math.abs(r.value))}</td>
                  <td>{inr(r.cost)}</td>
                  <td>{pct(r.target_weight, 2)}</td>
                  <td>{inr(r.position)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!loading && rows.length === 0 && !error && <p className="p-4 text-xs" style={{ color: "var(--ink-3)" }}>No trades match these filters.</p>}
          {error && <p className="p-4 text-xs" style={{ color: "var(--ink-2)" }}>✕ {error}</p>}
        </div>
        <footer className="flex items-center gap-2 p-2 text-xs border-t" style={{ borderColor: "var(--border)", color: "var(--ink-2)" }}>
          <span className="tnum">{total === 0 ? "0 trades" : `${whole(offset + 1)}–${whole(Math.min(offset + PAGE_SIZE, total))} of ${whole(total)} trades, newest first`}</span>
          <button className="btn ml-auto" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>Newer</button>
          <button className="btn" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)}>Older</button>
        </footer>
      </section>
      <p className="text-xs" style={{ color: "var(--ink-3)" }}>
        Trades at the close, at the price as actually traded that day. Share counts are notional, not rounded to whole shares, in this single-alpha view.
      </p>
    </div>
  );
}
