export interface CostSettings {
  brokerage_bps: number;
  stt_bps: number;
  exchange_bps: number;
  sebi_bps: number;
  stamp_buy_bps: number;
  gst_fraction: number;
  slippage_bps: number;
  hedge_bps: number;
}

export interface SimSettings {
  dataset: string;
  region: string;
  instrument_type: string;
  universe: string;
  delay: 0 | 1;
  neutralization:
    | "none" | "market" | "sector" | "industry" | "subindustry"
    | "slow" | "fast" | "slow_fast" | "reversion_momentum" | "crowding" | "statistical";
  decay: number;
  truncation: number;
  pasteurize: boolean;
  nan_handling: boolean;
  unit_handling: "verify" | "off";
  max_trade: number;
  test_period_months: number;
  start: string;
  end: string | null;
  booksize: number;
  short_mode: "theoretical" | "fno_only" | "long_only";
  hedge: "none" | "index";
  costs: CostSettings;
}

export interface Thresholds {
  min_sharpe: number;
  min_fitness: number;
  min_turnover: number;
  max_turnover: number;
  max_weight: number;
  sub_universe_factor: number;
  min_ladder_sharpe: number;
  min_history_years: number;
  min_net_sharpe: number;
  max_self_correlation: number;
}

export interface DataNote {
  id: string;
  severity: "high" | "medium" | "low";
  text: string;
}

export interface DatasetInfo {
  name: string;
  first_date: string;
  last_date: string;
  instruments: number;
  default: boolean;
}

export interface Meta {
  dataset: string;
  version: string;
  region: string;
  currency: string;
  first_date: string;
  last_date: string;
  instruments: string[];
  universes: { name: string; average_size: number; max_size: number }[];
  notes: DataNote[];
  benchmark: string | null;
  defaults: { settings: SimSettings; thresholds: Thresholds };
}

export interface FieldInfo {
  name: string;
  type: string;
  category: string;
  unit: string;
  description: string;
  coverage: number;
  first_date: string | null;
  last_date: string | null;
}

export interface OperatorInfo {
  name: string;
  signature: string;
  category: string;
  doc: string;
  example: string;
  returns: string;
}

export interface ExprProblem {
  message: string;
  start: number;
  end: number;
}

export interface Metrics {
  days: number;
  sharpe: number;
  returns: number;
  turnover: number;
  fitness: number;
  drawdown: number;
  margin_bps: number;
  pnl: number;
  long_count: number;
  short_count: number;
  win_rate: number;
  t_stat: number;
}

export type Basis = "gross" | "net";
export type Period = "in_sample" | "test" | "all";
export type PeriodMetrics = Record<Basis, Metrics>;

export interface Check {
  name: string;
  status: "pass" | "fail" | "warn" | "not_run";
  value: number | null;
  limit: string | null;
  description: string;
  source: string;
}

export interface Series {
  dates: string[];
  cum_pnl_gross: (number | null)[];
  cum_pnl_net: (number | null)[];
  drawdown: (number | null)[];
  rolling_sharpe: (number | null)[];
  turnover: (number | null)[];
  long_count: (number | null)[];
  short_count: (number | null)[];
  coverage: number[];
  universe_size: number[];
  gross: (number | null)[];
  net_exposure: (number | null)[];
  max_weight: (number | null)[];
  top5_weight: (number | null)[];
}

export interface Contribution {
  instrument: string;
  pnl: number;
  pnl_on_capital: number;
}

export interface SimResult {
  run_id: string;
  cached?: boolean;
  expression: string;
  settings: SimSettings;
  thresholds: Thresholds;
  panel_version: string;
  instruments: string[];
  warnings: string[];
  summary: Record<Period, PeriodMetrics>;
  yearly: ({ year: number } & PeriodMetrics)[];
  checks: Check[];
  market_beta: number | null;
  capital: number;
  hedge: { mode: "none" | "index"; average_size: number; pnl: number; costs: number };
  similar?: SimilarAlpha[];
  test_start: string | null;
  first_active: string | null;
  costs_bps: { buy: number; sell: number };
  series: Series;
  distribution: { edges: number[]; counts: number[] };
  information_decay: { horizon: number; ic: number | null }[];
  quantiles: { quantile: number; annual_excess_return: number | null }[];
  sector_exposure: { group: string; net: number; gross: number }[];
  contributors: { top: Contribution[]; bottom: Contribution[] };
}

export interface SimilarAlpha {
  id: string;
  name: string;
  correlation: number;
  sharpe: number;
}

export interface AlphaEntry {
  id: string;
  name: string;
  tags: string[];
  notes: string;
  favourite: boolean;
  created: string;
  simulated: string;
  expression: string;
  settings: SimSettings;
  panel_version: string;
  metrics: Record<Period, PeriodMetrics>;
  first_active: string | null;
  market_beta: number | null;
  capital: number;
  checks: { passed: number; failed: string[] };
  stale: boolean;
}

export interface CorrelationResult {
  ids: string[];
  names: string[];
  matrix: (number | null)[][];
  combined: Record<Basis, { sharpe: number; returns: number; days: number }>;
}

export interface BatchRow {
  index: number;
  expression: string;
  settings: SimSettings;
  varied: Record<string, string | number | boolean>;
  params?: Record<string, string | number | boolean>;
  status: "queued" | "done" | "error" | "cancelled";
  error?: string;
  sharpe?: number;
  fitness?: number;
  returns?: number;
  turnover?: number;
  drawdown?: number;
  margin_bps?: number;
  t_stat?: number;
  days?: number;
  net_sharpe?: number;
  net_returns?: number;
  test_sharpe?: number;
  test_net_sharpe?: number;
  failed?: string[];
  warnings?: number;
}

export interface BatchInfo {
  id: string;
  created: string;
  status: "running" | "done" | "cancelled";
  total: number;
  done: number;
  errors: number;
  luck_sharpe: number;
  first: string;
  rows?: BatchRow[];
  report?: { overall: BatchOverall | null; effects: BatchEffect[] };
}

export interface BatchOverall {
  count: number;
  median_sharpe: number;
  median_net_sharpe: number;
  best_sharpe: number;
  worst_sharpe: number;
  positive: number;
  positive_after_costs: number;
}

/** How results depend on one parameter or setting: medians over the runs at each of its values. */
export interface BatchEffect {
  name: string;
  kind: "value" | "setting";
  spread: number;
  levels: { value: string | number | boolean; count: number; sharpe: number; net_sharpe: number; test_sharpe: number; turnover: number }[];
}

export interface BatchRequest {
  templates: string[];
  // A list of values, or text such as "3, 5, 10", "5:50:5" or "log(5, 250, 6)".
  variables: Record<string, (string | number)[] | string>;
  grid: Record<string, (string | number | boolean)[] | string>;
  settings: SimSettings;
  thresholds: Thresholds;
}

export interface FieldStats extends FieldInfo {
  stats: FeatureStats;
  definition?: string;
}

export interface RecentRun {
  run_id: string;
  expression: string;
  universe: string;
  sharpe: number;
  fitness: number;
  turnover: number;
  settings: SimSettings;
}

export interface LedgerRow {
  date: string;
  instrument: string;
  side: "BUY" | "SELL";
  shares: number;
  price: number;
  value: number;
  cost: number;
  target_weight: number;
  position: number;
}

export interface StockDetail {
  instrument: string;
  dates: string[];
  position_weight: (number | null)[];
  cum_pnl: (number | null)[];
  price: (number | null)[];
  total_pnl: number;
  trade_count: number;
  traded_value: number;
}

export interface FeatureCheck {
  name: string;
  status: "pass" | "warn" | "fail";
  detail: string;
}

export interface FeatureReport {
  id: string;
  dataset: string;
  status: "pass" | "fail";
  checks: FeatureCheck[];
  coverage: number;
  first_date: string | null;
  last_date: string | null;
}

export type FeatureState = "valid" | "failed" | "not_validated" | "unavailable";

export interface FeatureItem {
  id: string;
  category: string;
  unit: string;
  description: string;
  author: string;
  version: number;
  expr: string | null;
  python: string | null;
  inputs: string[];
  notes: string;
  state: FeatureState;
  reason: string;
  checks: FeatureCheck[];
  coverage: number | null;
}

export interface FeatureStats {
  coverage_by_year: { year: number; coverage: number }[];
  summary: { mean?: number; std?: number; p1?: number; p25?: number; median?: number; p75?: number; p99?: number; count?: number };
  histogram: { edges: number[]; counts: number[] };
  sample_dates: string[];
  samples: { instrument: string; values: (number | null)[] }[];
}

export interface FeatureDraft {
  id: string;
  version: number;
  category: string;
  description: string;
  unit: string;
  expr: string;
  author: string;
  notes: string;
}
