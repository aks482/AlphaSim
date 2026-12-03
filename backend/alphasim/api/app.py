"""FastAPI app. Handlers are plain functions, so simulations run on a worker thread."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from alphasim.alphas import batch, library
from alphasim.api.assistant import router as assistant_router
from alphasim.config import datasets_dir, home, reports_dir
from alphasim.data.panels import Panel
from alphasim.features.workspace import Workspace, load_source
from alphasim.expr import ExprErrors, analyze
from alphasim.operators import OPERATORS
from alphasim.operators.registry import CATEGORIES
from alphasim.sim import run as runs
from alphasim.sim.settings import CheckThresholds, SimSettings

DEFAULT_DATASET = SimSettings.model_fields["dataset"].default
LEDGER_PAGE_LIMIT = 1000

app = FastAPI(title="Alpha Simulator", version="0.1.0")
app.include_router(assistant_router)


class ValidateRequest(BaseModel):
    expression: str
    dataset: str = DEFAULT_DATASET


class SimulateRequest(BaseModel):
    expression: str
    settings: SimSettings = Field(default_factory=SimSettings)
    thresholds: CheckThresholds = Field(default_factory=CheckThresholds)


def _panel(dataset: str = DEFAULT_DATASET) -> Workspace:
    """The dataset's fields plus its validated features."""
    try:
        return load_source(dataset)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from None


def _expression_errors(exc: ExprErrors) -> JSONResponse:
    return JSONResponse({"errors": [e.to_dict() for e in exc.errors]}, status_code=422)


@app.get("/api/meta")
def meta(dataset: str = DEFAULT_DATASET) -> dict:
    panel = _panel(dataset)
    universes = panel.meta["universes"]
    return {
        "dataset": panel.meta["dataset"],
        "version": panel.version,
        "region": panel.meta["region"],
        "currency": panel.meta["currency"],
        "first_date": str(panel.dates[0]),
        "last_date": str(panel.dates[-1]),
        "instruments": panel.instruments,
        "universes": [{"name": n, **universes[n]} for n in sorted(universes, key=lambda n: universes[n]["average_size"])],
        "notes": panel.meta["notes"],
        "benchmark": runs.benchmark_field(panel),
        "defaults": {
            "settings": runs.default_settings(panel).model_dump(mode="json"),
            "thresholds": CheckThresholds().model_dump(),
        },
    }


@app.get("/api/datasets")
def datasets() -> list[dict]:
    """Datasets that have a built panel."""
    out = []
    for manifest in sorted(datasets_dir().glob("*.yaml")):
        try:
            panel = Panel.load(manifest.stem)
        except FileNotFoundError:
            continue
        out.append({"name": manifest.stem, "first_date": str(panel.dates[0]), "last_date": str(panel.dates[-1]),
                    "instruments": len(panel.instruments), "default": manifest.stem == DEFAULT_DATASET})
    return out


@app.get("/api/fields")
def fields(dataset: str = DEFAULT_DATASET) -> list[dict]:
    return [{"name": name, **info} for name, info in sorted(_panel(dataset).fields.items())]


@app.get("/api/fields/{name}/stats")
def field_stats(name: str, dataset: str = DEFAULT_DATASET) -> dict:
    """Coverage by year, distribution and sample series for one field or feature."""
    import numpy as np

    from alphasim.features import preview_stats

    ws = _panel(dataset)
    if name not in ws.fields:
        raise HTTPException(404, f"No field named '{name}'")
    values = np.asarray(ws.field(name), dtype=np.float64)
    if values.ndim == 3:  # Vector field: describe its newest element.
        values = values[:, :, 0]
    return {"name": name, **ws.fields[name], "stats": preview_stats(values, ws)}


@app.get("/api/operators")
def operators() -> dict:
    return {"categories": list(CATEGORIES), "operators": [o.to_dict() for o in OPERATORS.values()]}


@app.post("/api/validate")
def validate(request: ValidateRequest):
    panel = _panel(request.dataset)
    try:
        analysis = analyze(request.expression, runs.catalog_for(panel))
    except ExprErrors as exc:
        return {"valid": False, "errors": [e.to_dict() for e in exc.errors], "warnings": []}
    return {
        "valid": True,
        "errors": [],
        "warnings": [w.to_dict() for w in analysis.warnings],
        "unit": analysis.unit,
        "fields": sorted(analysis.fields_used),
    }


@app.post("/api/simulate")
def simulate(request: SimulateRequest):
    panel = _panel(request.settings.dataset)
    try:
        return runs.simulate(request.expression, request.settings, request.thresholds, source=panel)
    except ExprErrors as exc:
        return _expression_errors(exc)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@app.get("/api/runs")
def recent(limit: int = Query(30, ge=1, le=300)) -> list[dict]:
    return runs.recent_runs(limit)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    try:
        return runs.load_result(run_id)
    except FileNotFoundError:
        raise HTTPException(404, "Run not found") from None


def _ledger(run_id: str, instrument, side, start, end):
    try:
        return runs.ledger(run_id, instrument, side, start, end)
    except FileNotFoundError:
        raise HTTPException(404, "Run or its data not found") from None


@app.get("/api/runs/{run_id}/ledger")
def ledger_page(
    run_id: str,
    instrument: str | None = None,
    side: str | None = None,
    start: str | None = None,
    end: str | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=LEDGER_PAGE_LIMIT),
) -> dict:
    frame = _ledger(run_id, instrument, side, start, end).sort_values(["date", "instrument"], ascending=[False, True])
    page = frame.iloc[offset : offset + limit].round({"shares": 2, "price": 2, "value": 0, "cost": 0, "target_weight": 5, "position": 0})
    return {"total": len(frame), "offset": offset, "rows": page.to_dict("records")}


@app.get("/api/runs/{run_id}/ledger.csv")
def ledger_csv(run_id: str, instrument: str | None = None, side: str | None = None, start: str | None = None, end: str | None = None):
    frame = _ledger(run_id, instrument, side, start, end)
    return Response(
        frame.to_csv(index=False, float_format="%.4f"),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="ledger_{run_id}.csv"'},
    )


@app.get("/api/runs/{run_id}/stocks/{instrument}")
def stock(run_id: str, instrument: str):
    try:
        return runs.stock_detail(run_id, instrument)
    except (FileNotFoundError, KeyError):
        raise HTTPException(404, "Run or stock not found") from None


class FeatureRequest(BaseModel):
    spec: dict
    dataset: str = DEFAULT_DATASET
    overwrite: bool = False


def _parse_feature(data: dict):
    from alphasim.features import SpecError, parse_spec

    try:
        spec = parse_spec({"author": "ui", "version": 1, **data})
    except SpecError as exc:
        raise HTTPException(422, str(exc)) from None
    if spec.python is not None:
        raise HTTPException(422, "Python features are added as files under features/; see docs/FEATURE_GUIDELINES.md")
    return spec


@app.get("/api/features")
def list_features(dataset: str = DEFAULT_DATASET) -> dict:
    ws = _panel(dataset)
    items = []
    for fid, spec in sorted(ws.specs.items()):
        status = ws.status_store.items.get(fid)
        items.append({
            "id": fid, "category": spec.category, "unit": spec.unit, "description": spec.description,
            "author": spec.author, "version": spec.version, "expr": spec.expr, "python": spec.python,
            "inputs": list(spec.inputs), "notes": spec.notes, **ws.state(fid),
            "checks": status["checks"] if status and status.get("hash") == ws.hashes.get(fid) else [],
            "coverage": status.get("coverage") if status else None,
        })
    return {"features": items, "errors": [{"file": f, "error": e} for f, e in sorted(ws.spec_errors.items())]}


@app.post("/api/features/preview")
def preview_feature(request: FeatureRequest) -> dict:
    from alphasim.features import preview_stats, validate

    spec = _parse_feature(request.spec)
    ws = _panel(request.dataset)
    report, values = validate(spec, ws, store=False)
    return {"report": report, "stats": preview_stats(values, ws) if values is not None else None,
            "exists": spec.id in ws.specs}


@app.post("/api/features")
def save_feature(request: FeatureRequest):
    from alphasim.features import save_spec, validate

    spec = _parse_feature(request.spec)
    ws = _panel(request.dataset)
    if spec.id in ws.specs and not request.overwrite:
        raise HTTPException(409, f"A feature named '{spec.id}' already exists")
    report, _ = validate(spec, ws, store=False)
    if report["status"] != "pass":
        return JSONResponse({"report": report}, status_code=422)
    save_spec(spec)
    ws.status_store.put(spec.id, report)
    return {"report": report}


# ------------------------------------------------------------------ alpha library


class SaveAlphaRequest(BaseModel):
    expression: str
    settings: SimSettings = Field(default_factory=SimSettings)
    thresholds: CheckThresholds = Field(default_factory=CheckThresholds)
    name: str = ""
    tags: list[str] | None = None
    notes: str = ""


class UpdateAlphaRequest(BaseModel):
    name: str | None = None
    tags: list[str] | None = None
    notes: str | None = None
    favourite: bool | None = None


class IdsRequest(BaseModel):
    ids: list[str] = Field(min_length=2, max_length=60)


@app.get("/api/alphas")
def list_alphas(dataset: str | None = None) -> list[dict]:
    return library.list_entries(dataset)


@app.post("/api/alphas")
def save_alpha(request: SaveAlphaRequest):
    panel = _panel(request.settings.dataset)
    try:
        # Usually the run was just simulated, so this reads it from the run store.
        computed = runs.simulate_with_pnl(request.expression, request.settings, request.thresholds, source=panel)
        return library.save(request.expression, request.settings, request.name, request.tags, request.notes,
                            computed=computed)
    except ExprErrors as exc:
        return _expression_errors(exc)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@app.post("/api/alphas/correlation")
def alpha_correlation(request: IdsRequest):
    try:
        return library.correlation_matrix(request.ids)
    except KeyError as exc:
        raise HTTPException(404, f"Alpha not found: {exc.args[0]}") from None
    except (ExprErrors, ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from None


@app.patch("/api/alphas/{alpha_id}")
def update_alpha(alpha_id: str, request: UpdateAlphaRequest):
    try:
        return library.update(alpha_id, request.model_dump(exclude_none=True))
    except KeyError:
        raise HTTPException(404, "Alpha not found") from None


@app.delete("/api/alphas/{alpha_id}")
def delete_alpha(alpha_id: str) -> dict:
    try:
        library.delete(alpha_id)
    except KeyError:
        raise HTTPException(404, "Alpha not found") from None
    return {"deleted": alpha_id}


@app.post("/api/alphas/{alpha_id}/refresh")
def refresh_alpha(alpha_id: str):
    try:
        return library.refresh(alpha_id)
    except KeyError:
        raise HTTPException(404, "Alpha not found") from None
    except (ExprErrors, ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, f"This alpha no longer simulates on the current data: {exc}") from None


# ------------------------------------------------------------------ batches


class BatchRequest(BaseModel):
    templates: list[str]
    # Each is a list of values, or text such as "3, 5, 10", "5:50:5" or "log(5, 250, 6)".
    variables: dict[str, list[str | int | float] | str] = Field(default_factory=dict)
    grid: dict[str, list[str | int | float | bool] | str] = Field(default_factory=dict)
    settings: SimSettings = Field(default_factory=SimSettings)
    thresholds: CheckThresholds = Field(default_factory=CheckThresholds)
    workers: int | None = Field(None, ge=1, le=16)


class BatchSaveRequest(BaseModel):
    indices: list[int] = Field(min_length=1)
    tags: list[str] | None = None


@app.post("/api/batches/preview")
def preview_batch(request: BatchRequest) -> dict:
    """How many simulations a request describes, and the first few, without running anything."""
    try:
        tasks = batch.expand(request.templates, request.variables, request.grid, request.settings)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    values = {name: batch.parse_values(spec) for name, spec in {**request.variables, **request.grid}.items()}
    return {"total": len(tasks), "sample": [task.expression for task in tasks[:5]], "values": values}


@app.post("/api/batches")
def start_batch(request: BatchRequest) -> dict:
    _panel(request.settings.dataset)
    try:
        job = batch.start(request.templates, request.variables, request.grid, request.settings, request.thresholds,
                          request.workers)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    return job.view(rows=False)


@app.get("/api/batches")
def list_batches() -> list[dict]:
    return batch.recent()


@app.get("/api/batches/{batch_id}")
def get_batch(batch_id: str) -> dict:
    try:
        return batch.get(batch_id)
    except KeyError:
        raise HTTPException(404, "Batch not found") from None


@app.get("/api/batches/{batch_id}/results.csv")
def batch_csv(batch_id: str):
    try:
        rows = batch.get(batch_id)["rows"]
    except KeyError:
        raise HTTPException(404, "Batch not found") from None
    return Response(batch.results_csv(rows), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="sweep_{batch_id}.csv"'})


@app.post("/api/batches/{batch_id}/cancel")
def cancel_batch(batch_id: str) -> dict:
    try:
        batch.cancel(batch_id)
    except KeyError:
        raise HTTPException(404, "Batch not found, or it already finished") from None
    return {"cancelled": batch_id}


@app.post("/api/batches/{batch_id}/save")
def save_batch_rows(batch_id: str, request: BatchSaveRequest) -> list[dict]:
    try:
        return batch.save_rows(batch_id, request.indices, request.tags)
    except KeyError:
        raise HTTPException(404, "Batch not found") from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@app.get("/api/quality")
def quality(dataset: str = DEFAULT_DATASET):
    path = reports_dir(dataset) / "quality.json"
    if not path.exists():
        raise HTTPException(404, "No quality report. Run: alphasim data build")
    return FileResponse(path, media_type="application/json")


_dist = home() / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="ui")
