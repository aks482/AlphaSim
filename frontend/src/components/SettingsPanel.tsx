import type { ReactNode } from "react";
import type { CostSettings, DatasetInfo, Meta, SimSettings, Thresholds } from "../types";

function Row({ label, help, children }: { label: string; help: string; children: ReactNode }) {
  return (
    <label className="block min-w-0" title={help}>
      <span className="block text-xs mb-0.5" style={{ color: "var(--ink-3)" }}>{label}</span>
      {children}
    </label>
  );
}

function NumberInput({ value, onChange, step = 1, min, max }: { value: number; onChange: (v: number) => void; step?: number; min?: number; max?: number }) {
  return (
    <input
      className="field tnum"
      type="number"
      value={value}
      step={step}
      min={min}
      max={max}
      onChange={(e) => {
        if (e.target.value !== "") onChange(Number(e.target.value));
      }}
    />
  );
}

function Select<T extends string | number>({ value, options, onChange }: { value: T; options: { value: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <select
      className="field"
      value={String(value)}
      onChange={(e) => onChange(options.find((o) => String(o.value) === e.target.value)!.value)}
    >
      {options.map((o) => <option key={String(o.value)} value={String(o.value)}>{o.label}</option>)}
    </select>
  );
}

function onOff(value: boolean, onChange: (v: boolean) => void) {
  return (
    <Select
      value={value ? "on" : "off"}
      options={[{ value: "on", label: "On" }, { value: "off", label: "Off" }]}
      onChange={(v) => onChange(v === "on")}
    />
  );
}

/** Per-side cost in bps, the same formula as CostSettings in backend/alphasim/sim/settings.py. */
function sideCost(c: CostSettings, buy: boolean): number {
  const taxed = c.brokerage_bps + c.exchange_bps + c.sebi_bps;
  return taxed * (1 + c.gst_fraction) + c.stt_bps + c.slippage_bps + (buy ? c.stamp_buy_bps : 0);
}

interface Props {
  meta: Meta;
  datasets: DatasetInfo[];
  onDataset: (name: string) => void;
  settings: SimSettings;
  thresholds: Thresholds;
  onSettings: (s: SimSettings) => void;
  onThresholds: (t: Thresholds) => void;
}

export default function SettingsPanel({ meta, datasets, onDataset, settings, thresholds, onSettings, onThresholds }: Props) {
  const set = <K extends keyof SimSettings>(key: K, value: SimSettings[K]) => onSettings({ ...settings, [key]: value });
  const setCost = <K extends keyof CostSettings>(key: K, value: number) => onSettings({ ...settings, costs: { ...settings.costs, [key]: value } });
  const setLimit = <K extends keyof Thresholds>(key: K, value: number) => onThresholds({ ...thresholds, [key]: value });

  const buy = sideCost(settings.costs, true);
  const sell = sideCost(settings.costs, false);

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-x-2 gap-y-2">
        {datasets.length > 1 && (
          <div className="col-span-2">
            <Row label="Dataset" help="The data the expression runs on. Fields, universes and dates differ between datasets.">
              <Select
                value={settings.dataset}
                options={datasets.map((d) => ({ value: d.name, label: `${d.name} (${d.instruments} stocks, ${d.first_date.slice(0, 4)}–${d.last_date.slice(0, 4)})` }))}
                onChange={onDataset}
              />
            </Row>
          </div>
        )}
        <Row label="Universe" help="Stocks the alpha may hold: the top N by traded value, re-ranked monthly using prior data only. FNO: stocks with F&O that day.">
          <Select
            value={settings.universe}
            options={meta.universes.map((u) => ({ value: u.name, label: `${u.name} (~${Math.round(u.average_size)})` }))}
            onChange={(v) => set("universe", v)}
          />
        </Row>
        <Row label="Delay" help="Delay 1 trades today on data through yesterday's close. Delay 0 trades at today's close on today's data, which is optimistic.">
          <Select
            value={settings.delay}
            options={[{ value: 1, label: "1 day" }, { value: 0, label: "0 days" }]}
            onChange={(v) => set("delay", v as 0 | 1)}
          />
        </Row>
        <Row label="Neutralization" help="Groups: remove the mean within each group every day; a stock alone in its group moves to the next broader level. Risk factors: remove the alpha's exposure to factors each day (definitions in docs/SIMULATION_SEMANTICS.md); this also removes the market.">
          <Select
            value={settings.neutralization}
            options={[
              { value: "none", label: "None" },
              { value: "market", label: "Market" },
              { value: "sector", label: "Sector" },
              { value: "industry", label: "Industry" },
              { value: "subindustry", label: "Subindustry" },
              { value: "slow", label: "Slow factors" },
              { value: "fast", label: "Fast factors" },
              { value: "slow_fast", label: "Slow + fast factors" },
              { value: "reversion_momentum", label: "Reversion & momentum" },
              { value: "crowding", label: "Crowding" },
              { value: "statistical", label: "Statistical (PCA)" },
            ]}
            onChange={(v) => set("neutralization", v)}
          />
        </Row>
        <Row label="Decay (days)" help="Blend the last N days with linearly falling weights to reduce turnover. 0 turns it off.">
          <NumberInput value={settings.decay} min={0} max={512} onChange={(v) => set("decay", Math.round(v))} />
        </Row>
        <Row label="Truncation" help="Largest weight of any one stock, as a fraction of the book. 0 turns it off.">
          <NumberInput value={settings.truncation} step={0.01} min={0} max={1} onChange={(v) => set("truncation", v)} />
        </Row>
        <Row label="Test period (months)" help="The final months, kept separate from the in-sample statistics. Pass/fail checks use only the in-sample period.">
          <NumberInput value={settings.test_period_months} min={0} max={240} onChange={(v) => set("test_period_months", Math.round(v))} />
        </Row>
        <Row label="Pasteurize" help="On: fields are NaN outside the universe, so ranks only compare stocks in the universe. Off: the alpha sees all stocks, but only universe stocks are held.">
          {onOff(settings.pasteurize, (v) => set("pasteurize", v))}
        </Row>
        <Row label="NaN handling" help="On: a stock with no alpha value today keeps its last value while it stays in the universe. Off: it isn't held that day.">
          {onOff(settings.nan_handling, (v) => set("nan_handling", v))}
        </Row>
        <Row label="Start" help="First date simulated. Data before it is still used for lookback windows.">
          <input className="field" type="date" value={settings.start} onChange={(e) => e.target.value && set("start", e.target.value)} />
        </Row>
        <Row label="End" help="Last date simulated. Empty means the latest available.">
          <input className="field" type="date" value={settings.end ?? ""} onChange={(e) => set("end", e.target.value || null)} />
        </Row>
      </div>

      <section>
        <div className="flex items-baseline justify-between gap-2 py-1">
          <h3 className="text-xs font-medium" style={{ color: "var(--ink-2)" }}>Costs per trade</h3>
          <span className="text-xs tnum" style={{ color: "var(--ink-3)" }} title="Buy side plus sell side, in basis points of traded value">
            Round trip {(buy + sell).toFixed(1)} bps (buy {buy.toFixed(1)}, sell {sell.toFixed(1)})
          </span>
        </div>
        <div className="grid grid-cols-2 gap-x-2 gap-y-2">
          <Row label="Slippage (bps)" help="Assumed execution slippage per trade, each side. This is an assumption, not a statutory charge.">
            <NumberInput value={settings.costs.slippage_bps} step={0.5} min={0} onChange={(v) => setCost("slippage_bps", v)} />
          </Row>
          <Row label="Brokerage (bps)" help="Broker's fee per trade. Discount brokers charge nothing on delivery. GST of 18% is added automatically.">
            <NumberInput value={settings.costs.brokerage_bps} step={0.5} min={0} onChange={(v) => setCost("brokerage_bps", v)} />
          </Row>
          <Row label="STT (bps)" help="Securities transaction tax on delivery trades, both sides.">
            <NumberInput value={settings.costs.stt_bps} step={0.1} min={0} onChange={(v) => setCost("stt_bps", v)} />
          </Row>
          <Row label="Stamp duty, buys (bps)" help="Stamp duty on delivery buys.">
            <NumberInput value={settings.costs.stamp_buy_bps} step={0.1} min={0} onChange={(v) => setCost("stamp_buy_bps", v)} />
          </Row>
          <Row label="Exchange (bps)" help="NSE transaction charge. GST of 18% is added automatically.">
            <NumberInput value={settings.costs.exchange_bps} step={0.01} min={0} onChange={(v) => setCost("exchange_bps", v)} />
          </Row>
          <Row label="SEBI fee (bps)" help="SEBI turnover fee: Rs 10 per crore. GST of 18% is added automatically.">
            <NumberInput value={settings.costs.sebi_bps} step={0.01} min={0} onChange={(v) => setCost("sebi_bps", v)} />
          </Row>
        </div>
      </section>

      <details>
        <summary className="cursor-pointer text-xs font-medium py-1" style={{ color: "var(--ink-2)" }}>Shorting and trading</summary>
        <div className="grid grid-cols-2 gap-x-2 gap-y-2 pt-1">
          <Row label="Short mode" help="Indian cash equities generally can't be held short overnight. Theoretical assumes they can, as BRAIN-style research does. F&O only allows shorts where stock futures exist that day and the stock isn't in the ban list.">
            <Select
              value={settings.short_mode}
              options={[
                { value: "theoretical", label: "Theoretical" },
                { value: "fno_only", label: "F&O only" },
                { value: "long_only", label: "Long only" },
              ]}
              onChange={(v) => set("short_mode", v)}
            />
          </Row>
          {meta.benchmark && (
            <Row label="Hedge" help={`Index futures: hold the opposite of the book's net exposure in ${meta.benchmark}, so a long-only or F&O-only book is dollar-neutral. Pays the hedge cost on every change and twice on each monthly roll.`}>
              <Select
                value={settings.hedge}
                options={[{ value: "none", label: "None" }, { value: "index", label: "Index futures" }]}
                onChange={(v) => set("hedge", v)}
              />
            </Row>
          )}
          {meta.benchmark && (
            <Row label="Hedge cost (bps)" help="Cost of each index futures trade, per side: STT on sells, exchange fees and slippage. An assumption; raise it to be safe.">
              <NumberInput value={settings.costs.hedge_bps} step={0.5} min={0} onChange={(v) => setCost("hedge_bps", v)} />
            </Row>
          )}
          <Row label="Max trade (of ADV)" help="Largest daily trade in a stock, as a fraction of its 20-day average traded value. 0 turns it off.">
            <NumberInput value={settings.max_trade} step={0.01} min={0} max={1} onChange={(v) => set("max_trade", v)} />
          </Row>
          <Row label="Book size (₹ crore)" help="Gross book: long plus short. Returns are measured on the larger side: half the book when long and short are equal, all of it when long only.">
            <NumberInput value={settings.booksize / 1e7} min={1} onChange={(v) => set("booksize", Math.max(v, 1) * 1e7)} />
          </Row>
          <Row label="Unit checks" help="Warn when an expression mixes incompatible units, such as price and volume.">
            <Select
              value={settings.unit_handling}
              options={[{ value: "verify", label: "Verify" }, { value: "off", label: "Off" }]}
              onChange={(v) => set("unit_handling", v)}
            />
          </Row>
        </div>
      </details>

      <details>
        <summary className="cursor-pointer text-xs font-medium py-1" style={{ color: "var(--ink-2)" }}>Check limits</summary>
        <div className="grid grid-cols-2 gap-x-2 gap-y-2 pt-1">
          <Row label="Min Sharpe" help="Default was reported for US delay-1 alphas, so treat it as a starting point for India.">
            <NumberInput value={thresholds.min_sharpe} step={0.05} onChange={(v) => setLimit("min_sharpe", v)} />
          </Row>
          <Row label="Min fitness" help="Default was reported for US delay-1 alphas.">
            <NumberInput value={thresholds.min_fitness} step={0.05} onChange={(v) => setLimit("min_fitness", v)} />
          </Row>
          <Row label="Min turnover" help="Default was reported for US delay-1 alphas.">
            <NumberInput value={thresholds.min_turnover} step={0.01} min={0} onChange={(v) => setLimit("min_turnover", v)} />
          </Row>
          <Row label="Max turnover" help="Default was reported for US delay-1 alphas.">
            <NumberInput value={thresholds.max_turnover} step={0.05} min={0} onChange={(v) => setLimit("max_turnover", v)} />
          </Row>
          <Row label="Max stock weight" help="Default was reported for US delay-1 alphas.">
            <NumberInput value={thresholds.max_weight} step={0.01} min={0} onChange={(v) => setLimit("max_weight", v)} />
          </Row>
          <Row label="Min ladder Sharpe" help="Own rule: the worst Sharpe over the last 2 to 5 in-sample years.">
            <NumberInput value={thresholds.min_ladder_sharpe} step={0.05} onChange={(v) => setLimit("min_ladder_sharpe", v)} />
          </Row>
          <Row label="Sub-universe factor" help="Own rule: the sub-universe's Sharpe must reach factor × sqrt(size ratio) × this alpha's Sharpe.">
            <NumberInput value={thresholds.sub_universe_factor} step={0.05} min={0} onChange={(v) => setLimit("sub_universe_factor", v)} />
          </Row>
          <Row label="Min Sharpe after costs" help="Own rule: warns when the in-sample Sharpe after costs is at or below this.">
            <NumberInput value={thresholds.min_net_sharpe} step={0.05} onChange={(v) => setLimit("min_net_sharpe", v)} />
          </Row>
          <Row label="Max self-correlation" help="Fails when daily PnL correlates this much with a saved alpha whose Sharpe this one doesn't beat by 10%.">
            <NumberInput value={thresholds.max_self_correlation} step={0.05} min={0} max={1} onChange={(v) => setLimit("max_self_correlation", v)} />
          </Row>
          <Row label="Min history (years)" help="Own rule: in-sample years in which the alpha actually held positions.">
            <NumberInput value={thresholds.min_history_years} step={0.5} min={0} onChange={(v) => setLimit("min_history_years", v)} />
          </Row>
        </div>
      </details>
    </div>
  );
}
