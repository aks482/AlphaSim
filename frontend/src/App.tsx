import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { ExpressionError, fetchDatasets, fetchFields, fetchMeta, fetchOperators, fetchRecent, fetchRun, simulate } from "./api";
import Alphas from "./components/Alphas";
import Batch from "./components/Batch";
import DataExplorer from "./components/DataExplorer";
import Features from "./components/Features";
import Results from "./components/Results";
import SettingsPanel from "./components/SettingsPanel";
import { num, pct } from "./format";
import { applyTheme, currentTheme, ThemeContext, type Theme } from "./theme";
import type { DatasetInfo, ExprProblem, FieldInfo, Meta, OperatorInfo, RecentRun, SimResult, SimSettings, Thresholds } from "./types";

const Editor = lazy(() => import("./components/Editor"));
const Assistant = lazy(() => import("./components/assistant/Assistant"));
const ASSISTANT_OPEN = "alphasim.assistant.open";

// Each example lists the fields it needs, so only those that work on the current dataset are offered.
const EXAMPLES = [
  { label: "Short-term reversal", expression: "-ts_delta(close, 5) / close", needs: ["close"] },
  { label: "Reversal within sector", expression: "group_neutralize(-ts_mean(returns, 5), sector)", needs: ["returns", "sector"] },
  { label: "Price and volume correlation", expression: "-ts_corr(rank(close), rank(volume), 20)", needs: ["close", "volume"] },
  { label: "Momentum, skipping the last month", expression: "ts_delay(ts_return(close, 120), 20)", needs: ["close"] },
  { label: "Low volatility", expression: "-ts_std_dev(returns, 60)", needs: ["returns"] },
  { label: "Delivery spike", expression: "ts_zscore(delivery_pct, 60)", needs: ["delivery_pct"] },
  { label: "Gap reversal", expression: "-ts_mean(ret_overnight, 5)", needs: ["ret_overnight"] },
  { label: "Earnings yield", expression: "net_profit_a / cap", needs: ["net_profit_a", "cap"] },
  { label: "Fresh quarterly results", expression: "trade_when(days_since_results_q < 30, rank(net_profit_q / cap), -1)", needs: ["days_since_results_q", "net_profit_q"] },
  { label: "EPS surprise", expression: "ts_backfill(eps_surprise_pct, 90)", needs: ["eps_surprise_pct"] },
  { label: "Earnings yield", expression: "net_income_a / cap", needs: ["net_income_a", "cap"] },
  { label: "Trade only on heavy volume", expression: "trade_when(volume > adv20, rank(-returns), -1)", needs: ["volume", "adv20"] },
  { label: "Using variables", expression: "a = ts_rank(close / vwap, 20);\nb = ts_zscore(volume, 60);\ngroup_rank(a * b, sector)", needs: ["vwap", "sector"] },
];

const STORAGE = "alphasim.simulate";

type Page = "simulate" | "alphas" | "batch" | "features" | "data";
const PAGES: { id: Page; label: string }[] = [
  { id: "simulate", label: "Simulate" },
  { id: "alphas", label: "Alphas" },
  { id: "batch", label: "Sweep" },
  { id: "features", label: "Features" },
  { id: "data", label: "Data" },
];

function pageFromHash(): Page {
  const name = location.hash.slice(1);
  return PAGES.some((p) => p.id === name) && name !== "simulate" ? (name as Page) : "simulate";
}

/** Settings saved by an older version lack newer keys, so defaults fill them in, costs included. */
function withDefaults(defaults: SimSettings, saved?: Partial<SimSettings>): SimSettings {
  return { ...defaults, ...saved, costs: { ...defaults.costs, ...saved?.costs } };
}

function loadStored(): { expression?: string; settings?: SimSettings; thresholds?: Thresholds } {
  try {
    return JSON.parse(localStorage.getItem(STORAGE) ?? "{}");
  } catch {
    return {};
  }
}

function DataNotes({ meta, onClose }: { meta: Meta; onClose: () => void }) {
  return (
    <div className="fixed inset-0 z-50 flex justify-end" style={{ background: "rgba(0,0,0,0.3)" }} onClick={onClose}>
      <aside
        className="h-full w-full max-w-md overflow-auto p-5 space-y-3"
        style={{ background: "var(--surface)" }}
        onClick={(e) => e.stopPropagation()}
        aria-label="Data notes"
      >
        <header className="flex items-center justify-between">
          <h2 className="font-semibold text-base">Data notes</h2>
          <button className="btn text-xs" onClick={onClose}>Close</button>
        </header>
        <p className="text-xs" style={{ color: "var(--ink-2)" }}>
          {meta.dataset}, panel {meta.version}. {meta.instruments.length} stocks, {meta.first_date} to {meta.last_date}.
        </p>
        <ul className="space-y-3">
          {meta.notes.map((n) => (
            <li key={n.id} className="text-[13px]">
              <span className="text-xs font-semibold uppercase mr-1.5" style={{ color: "var(--ink-3)" }}>{n.severity}</span>
              {n.text}
            </li>
          ))}
        </ul>
      </aside>
    </div>
  );
}

export default function App() {
  const stored = useMemo(loadStored, []);
  const [theme, setTheme] = useState<Theme>(currentTheme);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [datasetName, setDatasetName] = useState<string | null>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [fields, setFields] = useState<FieldInfo[]>([]);
  const [operators, setOperators] = useState<OperatorInfo[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [expression, setExpression] = useState(stored.expression ?? EXAMPLES[0].expression);
  const [settings, setSettings] = useState<SimSettings | null>(null);
  const [thresholds, setThresholds] = useState<Thresholds | null>(null);
  const [result, setResult] = useState<SimResult | null>(null);
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [problems, setProblems] = useState<ExprProblem[]>([]);
  const [recent, setRecent] = useState<RecentRun[]>([]);
  const [showNotes, setShowNotes] = useState(false);
  const [elapsed, setElapsed] = useState<number | null>(null);
  const [page, setPage] = useState<Page>(pageFromHash);
  const [assistantOpen, setAssistantOpen] = useState(() => localStorage.getItem(ASSISTANT_OPEN) === "1");
  // The panel is created the first time it's opened, then kept while hidden so its chat survives.
  const [assistantStarted, setAssistantStarted] = useState(assistantOpen);
  const [libraryVersion, setLibraryVersion] = useState(0);
  const [featuresVersion, setFeaturesVersion] = useState(0);
  const [sweepToOpen, setSweepToOpen] = useState<string | null>(null);

  const toggleAssistant = () => {
    const next = !assistantOpen;
    setAssistantOpen(next);
    if (next) setAssistantStarted(true);
    localStorage.setItem(ASSISTANT_OPEN, next ? "1" : "0");
  };

  const goTo = (next: Page) => {
    setPage(next);
    if (next !== "simulate") history.replaceState(null, "", `#${next}`);
    else history.replaceState(null, "", result ? `#run=${result.run_id}` : location.pathname);
  };

  useEffect(() => {
    Promise.all([fetchDatasets(), fetchOperators()])
      .then(([list, o]) => {
        if (!list.length) throw new Error("No dataset has been built yet.");
        setDatasets(list);
        setOperators(o.operators);
        setDatasetName((list.find((d) => d.default) ?? list[0]).name);
      })
      .catch((e: Error) => setLoadError(e.message));
    fetchRecent().then(setRecent).catch(() => undefined);
    const id = new URLSearchParams(location.hash.slice(1)).get("run");
    if (id) fetchRun(id).then(setResult).catch(() => undefined);
  }, []);

  // Loading a dataset brings its fields, universes and defaults. Settings carry over, except
  // those that only make sense for one dataset.
  useEffect(() => {
    if (!datasetName) return;
    let cancelled = false;
    Promise.all([fetchMeta(datasetName), fetchFields(datasetName)])
      .then(([m, f]) => {
        if (cancelled) return;
        setMeta(m);
        setFields(f);
        setSettings((current) => {
          const d = m.defaults.settings;
          const base = withDefaults(d, current ?? stored.settings);
          const next = base.dataset === m.dataset ? base : { ...base, dataset: m.dataset, start: d.start, test_period_months: d.test_period_months };
          const fixed = m.benchmark ? next : { ...next, hedge: "none" as const };
          return m.universes.some((u) => u.name === fixed.universe) ? fixed : { ...fixed, universe: d.universe };
        });
        setThresholds((t) => t ?? { ...m.defaults.thresholds, ...stored.thresholds });
      })
      .catch((e: Error) => setLoadError(e.message));
    return () => {
      cancelled = true;
    };
  }, [datasetName, stored]);

  useEffect(() => {
    if (settings && thresholds) localStorage.setItem(STORAGE, JSON.stringify({ expression, settings, thresholds }));
  }, [expression, settings, thresholds]);

  useEffect(() => {
    if (result && page === "simulate") history.replaceState(null, "", `#run=${result.run_id}`);
  }, [result, page]);

  const run = useCallback(async () => {
    if (!settings || !thresholds || !expression.trim()) return;
    setRunning(true);
    setRunError(null);
    setProblems([]);
    const started = performance.now();
    try {
      const output = await simulate(expression, settings, thresholds);
      setResult(output);
      setElapsed(performance.now() - started);
      fetchRecent().then(setRecent).catch(() => undefined);
    } catch (error) {
      if (error instanceof ExpressionError) setProblems(error.problems);
      else setRunError((error as Error).message);
    } finally {
      setRunning(false);
    }
  }, [expression, settings, thresholds]);

  const editExpression = useCallback((value: string) => {
    setExpression(value);
    setProblems([]);
  }, []);

  /** Load an expression and its settings into the simulator, ready to run. */
  const openInSimulator = (nextExpression: string, nextSettings?: SimSettings) => {
    setExpression(nextExpression);
    setProblems([]);
    if (nextSettings) {
      setSettings(nextSettings);
      setDatasetName(nextSettings.dataset);
    }
    setResult(null);
    setPage("simulate");
    history.replaceState(null, "", location.pathname);
  };

  /** Show a stored run, such as one the assistant simulated, with its expression and settings. */
  const openRun = (runId: string) => {
    fetchRun(runId)
      .then((run) => {
        setExpression(run.expression);
        setSettings((current) => (current ? withDefaults(current, run.settings) : run.settings));
        setDatasetName(run.settings.dataset);
        setResult(run);
        setPage("simulate");
        fetchRecent().then(setRecent).catch(() => undefined);
      })
      .catch((e: Error) => setRunError(e.message));
  };

  const openSweep = (batchId: string) => {
    setSweepToOpen(batchId);
    setPage("batch");
    history.replaceState(null, "", "#batch");
  };

  /** The assistant saved an alpha or a feature, so lists showing them are reloaded. */
  const assistantChanged = (what: string) => {
    if (what === "alphas") setLibraryVersion((v) => v + 1);
    if (what === "features" && meta) {
      setFeaturesVersion((v) => v + 1);
      fetchFields(meta.dataset).then(setFields).catch(() => undefined);
    }
  };

  // What's open in the app, sent with a message to the assistant like an editor selection.
  const assistantContext = useMemo(() => {
    const s = settings;
    const run = result?.summary.in_sample;
    return {
      page: PAGES.find((p) => p.id === page)?.label ?? page,
      dataset: meta?.dataset,
      expression: expression.trim(),
      settings: s ? `universe ${s.universe}, delay ${s.delay}, neutralization ${s.neutralization}, decay ${s.decay}, truncation ${s.truncation}, short mode ${s.short_mode}, hedge ${s.hedge}` : undefined,
      open_run: result && run && result.expression.trim() === expression.trim()
        ? `${result.run_id}: in-sample Sharpe ${run.gross.sharpe.toFixed(2)} before costs, ${run.net.sharpe.toFixed(2)} after, turnover ${(run.gross.turnover * 100).toFixed(0)}%`
        : undefined,
    };
  }, [page, meta, expression, settings, result]);

  const openRecent = (item: RecentRun) => {
    setExpression(item.expression);
    setSettings((current) => (current ? withDefaults(current, item.settings) : item.settings));
    setDatasetName(item.settings.dataset);
    fetchRun(item.run_id).then(setResult).catch((e: Error) => setRunError(e.message));
  };

  const toggleTheme = () => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    applyTheme(next);
    setTheme(next);
  };

  const highNote = meta?.notes.find((n) => n.severity === "high");

  if (loadError) {
    return (
      <div className="p-8 max-w-xl">
        <h1 className="font-semibold text-lg mb-2">Alpha Simulator can't reach its data</h1>
        <p style={{ color: "var(--ink-2)" }}>{loadError}</p>
        <p className="mt-2 text-xs" style={{ color: "var(--ink-3)" }}>
          Check that the server is running with <code className="mono">alphasim serve</code>, and that the data is built with <code className="mono">alphasim data build</code>.
        </p>
      </div>
    );
  }

  return (
    <ThemeContext.Provider value={theme}>
      <div className="flex flex-col h-full">
        <header className="flex items-center gap-3 px-4 h-11 shrink-0 border-b" style={{ background: "var(--surface)", borderColor: "var(--border)" }}>
          <h1 className="font-semibold">Alpha Simulator</h1>
          <nav className="seg text-xs" aria-label="Pages">
            {PAGES.map((p) => <button key={p.id} aria-pressed={page === p.id} onClick={() => goTo(p.id)}>{p.label}</button>)}
          </nav>
          {meta && (
            <span className="text-xs tnum truncate" style={{ color: "var(--ink-3)" }}>
              {meta.instruments.length} NSE stocks · {meta.first_date} to {meta.last_date}
            </span>
          )}
          <span className="ml-auto" />
          <button className="btn text-xs" onClick={toggleAssistant} aria-pressed={assistantOpen} title="A chat panel that creates and tests alphas with you"
            style={assistantOpen ? { background: "var(--raised)", color: "var(--ink)", fontWeight: 600 } : undefined}>Assistant</button>
          {meta && <button className="btn text-xs" onClick={() => setShowNotes(true)}>Data notes ({meta.notes.length})</button>}
          <button className="btn text-xs" onClick={toggleTheme}>{theme === "dark" ? "Light" : "Dark"}</button>
        </header>

        <div className="flex flex-1 min-h-0">
        <div className="flex flex-col flex-1 min-w-0 min-h-0">
        {page === "features" && meta && (
          <Features
            key={featuresVersion}
            dataset={meta.dataset}
            fields={fields}
            operators={operators}
            onSaved={() => fetchFields(meta.dataset).then(setFields).catch(() => undefined)}
          />
        )}
        {page === "alphas" && <Alphas key={libraryVersion} onOpen={(a) => openInSimulator(a.expression, a.settings)} />}
        {page === "batch" && settings && thresholds && <Batch settings={settings} thresholds={thresholds} onOpen={openInSimulator} openId={sweepToOpen} />}
        {page === "data" && meta && <DataExplorer dataset={meta.dataset} fields={fields} operators={operators} onUse={(text) => openInSimulator(text)} />}
        <div className="flex flex-1 min-h-0 flex-col lg:flex-row" hidden={page !== "simulate"} style={page !== "simulate" ? { display: "none" } : undefined}>
          <aside className="lg:w-[380px] shrink-0 overflow-auto p-3 space-y-3 border-r" style={{ background: "var(--surface)", borderColor: "var(--border)" }}>
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-semibold text-[13px]">Expression</h2>
              <select
                className="field text-xs w-48"
                value=""
                aria-label="Load an example"
                onChange={(e) => e.target.value && editExpression(e.target.value)}
              >
                <option value="">Load an example…</option>
                {EXAMPLES.filter((x) => x.needs.every((n) => fields.some((f) => f.name === n))).map((x) => (
                  <option key={x.label} value={x.expression}>{x.label}</option>
                ))}
              </select>
            </div>
            {meta ? (
              <Suspense fallback={<div className="card" style={{ height: 150 }} />}>
                <Editor value={expression} onChange={editExpression} onRun={run} operators={operators} fields={fields} serverErrors={problems} dataset={meta.dataset} />
              </Suspense>
            ) : <div className="card" style={{ height: 150 }} />}

            <button className="btn btn-primary w-full py-1.5" onClick={run} disabled={running || !settings || !expression.trim()}>
              {running ? "Simulating…" : "Simulate"}
              <span className="ml-2 text-xs font-normal opacity-80">Ctrl+Enter</span>
            </button>
            {runError && <p className="text-xs" style={{ color: "var(--ink-2)" }}><span style={{ color: "var(--critical)" }} aria-hidden>✕ </span>{runError}</p>}

            {meta && settings && thresholds && (
              <SettingsPanel meta={meta} datasets={datasets} settings={settings} thresholds={thresholds} onSettings={setSettings} onThresholds={setThresholds} onDataset={setDatasetName} />
            )}
            {meta && settings && (
              <button className="btn text-xs" onClick={() => { setSettings(meta.defaults.settings); setThresholds(meta.defaults.thresholds); }}>
                Reset to defaults
              </button>
            )}

            {recent.length > 0 && (
              <section>
                <h2 className="font-semibold text-[13px] mb-1">Recent runs</h2>
                <ul className="space-y-0.5">
                  {recent.slice(0, 12).map((r) => (
                    <li key={r.run_id}>
                      <button
                        className="w-full text-left rounded px-1.5 py-1 cursor-pointer hover:bg-[var(--raised)]"
                        style={result?.run_id === r.run_id ? { background: "var(--raised)" } : undefined}
                        onClick={() => openRecent(r)}
                      >
                        <span className="mono text-xs block truncate">{r.expression}</span>
                        <span className="text-xs tnum" style={{ color: "var(--ink-3)" }}>
                          Sharpe {num(r.sharpe)} · turnover {pct(r.turnover, 0)} · {r.universe}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
            )}
          </aside>

          <main className="flex-1 min-w-0 overflow-auto p-3 space-y-3">
            {highNote && (
              <p className="text-xs rounded-md px-3 py-1.5" style={{ background: "var(--raised)", color: "var(--ink-2)" }}>
                <span style={{ color: "var(--warning)" }} aria-hidden>▲ </span>
                {highNote.text}{" "}
                <button className="underline cursor-pointer" onClick={() => setShowNotes(true)}>All data notes</button>
              </p>
            )}
            {result ? (
              <div style={{ opacity: running ? 0.6 : 1 }}>
                <p className="mono text-xs mb-2 truncate" style={{ color: "var(--ink-2)" }} title={result.expression}>
                  {result.expression}
                  {elapsed !== null && !result.cached && <span className="ml-2" style={{ color: "var(--ink-3)" }}>({(elapsed / 1000).toFixed(1)}s)</span>}
                </p>
                <Results result={result} />
              </div>
            ) : (
              <div className="h-[60%] flex items-center justify-center text-center" style={{ color: "var(--ink-3)" }}>
                <div>
                  <p className="font-medium" style={{ color: "var(--ink-2)" }}>{running ? "Simulating…" : "Write an expression, then press Simulate"}</p>
                  <p className="text-xs mt-1">Type for suggestions, hover over a name for its documentation, or load an example.</p>
                </div>
              </div>
            )}
          </main>
        </div>
        </div>
        {assistantStarted && meta && (
          <div className="min-h-0" style={{ display: assistantOpen ? "flex" : "none" }}>
            <Suspense fallback={null}>
              <Assistant
                dataset={meta.dataset}
                context={assistantContext}
                contextLabel={`${assistantContext.page} page`}
                onOpen={openInSimulator}
                onOpenRun={openRun}
                onOpenSweep={openSweep}
                onChanged={assistantChanged}
                onClose={toggleAssistant}
              />
            </Suspense>
          </div>
        )}
        </div>
      </div>
      {showNotes && meta && <DataNotes meta={meta} onClose={() => setShowNotes(false)} />}
    </ThemeContext.Provider>
  );
}
