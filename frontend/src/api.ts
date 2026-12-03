import type {
  AlphaEntry,
  BatchInfo,
  BatchRequest,
  CorrelationResult,
  DatasetInfo,
  FieldStats,
  FeatureDraft,
  FeatureItem,
  FeatureReport,
  FeatureStats,
  ExprProblem,
  FieldInfo,
  LedgerRow,
  Meta,
  OperatorInfo,
  RecentRun,
  SimResult,
  SimSettings,
  StockDetail,
  Thresholds,
} from "./types";

export class ExpressionError extends Error {
  constructor(public problems: ExprProblem[]) {
    super(problems.map((p) => p.message).join("; "));
  }
}

async function readError(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((d: { loc: unknown[]; msg: string }) => `${d.loc.slice(1).join(".")}: ${d.msg}`).join("; ");
    }
  } catch {
    // Fall through to the status text.
  }
  return `${response.status} ${response.statusText}`;
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

const ds = (dataset: string) => `dataset=${encodeURIComponent(dataset)}`;
export const fetchDatasets = () => getJson<DatasetInfo[]>("/api/datasets");
export const fetchMeta = (dataset: string) => getJson<Meta>(`/api/meta?${ds(dataset)}`);
export const fetchFields = (dataset: string) => getJson<FieldInfo[]>(`/api/fields?${ds(dataset)}`);
export const fetchOperators = () => getJson<{ categories: string[]; operators: OperatorInfo[] }>("/api/operators");
export const fetchRecent = () => getJson<RecentRun[]>("/api/runs");
export const fetchRun = (id: string) => getJson<SimResult>(`/api/runs/${id}`);
export const fetchStock = (id: string, instrument: string) =>
  getJson<StockDetail>(`/api/runs/${id}/stocks/${encodeURIComponent(instrument)}`);

export async function validate(
  expression: string,
  dataset: string,
  signal?: AbortSignal,
): Promise<{ valid: boolean; errors: ExprProblem[]; warnings: ExprProblem[] }> {
  const response = await fetch("/api/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ expression, dataset }),
    signal,
  });
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

export async function simulate(expression: string, settings: SimSettings, thresholds: Thresholds): Promise<SimResult> {
  const response = await fetch("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ expression, settings, thresholds }),
  });
  if (response.status === 422) {
    const body = await response.json();
    if (body.errors) throw new ExpressionError(body.errors);
    throw new Error(body.detail?.map?.((d: { loc: unknown[]; msg: string }) => `${d.loc.slice(1).join(".")}: ${d.msg}`).join("; ") ?? "Invalid request");
  }
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

async function sendJson<T>(url: string, method: string, body?: unknown): Promise<T> {
  const response = await fetch(url, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

export const fetchAlphas = () => getJson<AlphaEntry[]>("/api/alphas");
export const saveAlpha = (expression: string, settings: SimSettings, thresholds: Thresholds, name: string, tags: string[]) =>
  sendJson<AlphaEntry>("/api/alphas", "POST", { expression, settings, thresholds, name, tags });
export const updateAlpha = (id: string, changes: Partial<Pick<AlphaEntry, "name" | "tags" | "notes" | "favourite">>) =>
  sendJson<AlphaEntry>(`/api/alphas/${id}`, "PATCH", changes);
export const deleteAlpha = (id: string) => sendJson<{ deleted: string }>(`/api/alphas/${id}`, "DELETE");
export const refreshAlpha = (id: string) => sendJson<AlphaEntry>(`/api/alphas/${id}/refresh`, "POST");
export const fetchCorrelation = (ids: string[]) => sendJson<CorrelationResult>("/api/alphas/correlation", "POST", { ids });

export const previewBatch = (request: BatchRequest) =>
  sendJson<{ total: number; sample: string[]; values: Record<string, (string | number | boolean)[]> }>("/api/batches/preview", "POST", request);
export const batchCsvUrl = (id: string) => `/api/batches/${id}/results.csv`;
export const startBatch = (request: BatchRequest) => sendJson<BatchInfo>("/api/batches", "POST", request);
export const fetchBatches = () => getJson<BatchInfo[]>("/api/batches");
export const fetchBatch = (id: string) => getJson<BatchInfo>(`/api/batches/${id}`);
export const cancelBatch = (id: string) => sendJson<{ cancelled: string }>(`/api/batches/${id}/cancel`, "POST");
export const saveBatchRows = (id: string, indices: number[], tags: string[]) =>
  sendJson<AlphaEntry[]>(`/api/batches/${id}/save`, "POST", { indices, tags });

export const fetchFieldStats = (dataset: string, name: string) =>
  getJson<FieldStats>(`/api/fields/${encodeURIComponent(name)}/stats?${ds(dataset)}`);

export interface LedgerQuery {
  instrument?: string;
  side?: string;
  start?: string;
  end?: string;
}

function query(params: LedgerQuery & { offset?: number; limit?: number }): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") search.set(key, String(value));
  }
  return search.toString();
}

export const fetchLedger = (id: string, params: LedgerQuery, offset: number, limit: number) =>
  getJson<{ total: number; offset: number; rows: LedgerRow[] }>(
    `/api/runs/${id}/ledger?${query({ ...params, offset, limit })}`,
  );

export const ledgerCsvUrl = (id: string, params: LedgerQuery) => `/api/runs/${id}/ledger.csv?${query(params)}`;

export const fetchFeatures = (dataset: string) =>
  getJson<{ features: FeatureItem[]; errors: { file: string; error: string }[] }>(`/api/features?${ds(dataset)}`);

export async function previewFeature(spec: FeatureDraft, dataset: string): Promise<{ report: FeatureReport; stats: FeatureStats | null; exists: boolean }> {
  const response = await fetch("/api/features/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ spec: cleanSpec(spec), dataset }),
  });
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

/** Saves a passing feature. Throws with the server's reason, or with the failing report. */
export async function saveFeature(spec: FeatureDraft, dataset: string, overwrite: boolean): Promise<FeatureReport> {
  const response = await fetch("/api/features", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ spec: cleanSpec(spec), dataset, overwrite }),
  });
  if (response.status === 422) {
    const body = await response.json();
    if (body.report) throw new Error(body.report.checks.filter((c: { status: string }) => c.status === "fail").map((c: { detail: string }) => c.detail).join(" "));
    throw new Error(typeof body.detail === "string" ? body.detail : "Invalid feature");
  }
  if (!response.ok) throw new Error(await readError(response));
  return (await response.json()).report;
}

function cleanSpec(spec: FeatureDraft): Record<string, unknown> {
  const out: Record<string, unknown> = { ...spec, id: spec.id.trim(), description: spec.description.trim(), expr: spec.expr.trim() };
  if (!spec.notes.trim()) delete out.notes;
  return out;
}
