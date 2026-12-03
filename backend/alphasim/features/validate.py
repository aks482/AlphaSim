"""Checks a feature must pass before it's exposed. The same code serves the CLI, the UI and tests.

Each check returns pass, warn (exposed, but read this) or fail (not exposed). The rules are
described for authors in docs/FEATURE_GUIDELINES.md.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from alphasim.expr import Catalog, ExprErrors, analyze
from alphasim.expr.check import ANY, CONSTANTS, DIMENSIONLESS, MIXED
from alphasim.features.spec import FeatureSpec
from alphasim.features.workspace import FeatureSource, Workspace, compute, names_used, resolve
from alphasim.operators import OPERATORS

LOOKAHEAD_CUTS = (0.5, 0.75, 0.9)
LOW_COVERAGE = 0.05
DUPLICATE_CORRELATION = 0.999
DUPLICATE_SAMPLE_SESSIONS = 250
DUPLICATE_MIN_PAIRS = 500


class _Report:
    def __init__(self):
        self.checks: list[dict] = []

    def add(self, name: str, status: str, detail: str) -> None:
        self.checks.append({"name": name, "status": status, "detail": detail})

    @property
    def failed(self) -> bool:
        return any(c["status"] == "fail" for c in self.checks)


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    both_nan = np.isnan(a) & np.isnan(b)
    with np.errstate(invalid="ignore"):
        close = np.isclose(a, b, rtol=1e-9, atol=1e-12)
    return both_nan | close


def _lookahead(spec, specs, hashes, panel, full: np.ndarray, report: _Report) -> None:
    """Values up to date T must not change when every input after T is removed."""
    n = len(panel.dates)
    for fraction in LOOKAHEAD_CUTS:
        stop = int(n * fraction)
        if stop < 2:
            continue
        truncated = compute(spec, FeatureSource(panel, specs, hashes, stop=stop, disk_cache=False))
        same = _same(np.asarray(full[:stop]), truncated)
        if not same.all():
            t, j = np.argwhere(~same)[0]
            report.add(
                "Look-ahead", "fail",
                f"Value on {panel.dates[t]} for {panel.instruments[j]} is {full[t, j]:.6g} with all data but "
                f"{truncated[t, j]:.6g} when data after {panel.dates[stop - 1]} is removed, so it uses future data. "
                f"{int((~same).sum())} values differ.",
            )
            return
    cuts = ", ".join(str(panel.dates[int(n * f) - 1]) for f in LOOKAHEAD_CUTS)
    report.add("Look-ahead", "pass", f"Unchanged when data is cut off after {cuts}.")


def _correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < DUPLICATE_MIN_PAIRS:
        return None
    a, b = a[ok], b[ok]
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _duplicates(fid: str, values: np.ndarray, source: FeatureSource, report: _Report) -> None:
    """Same information as an existing field: values AND day-to-day changes correlate perfectly.

    Pooled values alone aren't enough: price levels differ so much between stocks that any
    price-like series correlates with close. Changes tell ts_mean(close, 20) apart from close.
    A series that doesn't change in the sample (e.g. annual fundamentals) is judged on values.
    """
    rows = slice(-DUPLICATE_SAMPLE_SESSIONS, None)
    sample = np.asarray(values[rows])
    sample_changes = np.diff(sample, axis=0)
    for name, info in source.fields.items():
        if name == fid or info.get("type", "matrix") != "matrix":
            continue
        other = np.asarray(source.field(name)[rows], dtype=np.float64)
        r = _correlation(sample, other)
        if r is None or abs(r) <= DUPLICATE_CORRELATION:
            continue
        r_changes = _correlation(sample_changes, np.diff(other, axis=0))
        if r_changes is None or abs(r_changes) > DUPLICATE_CORRELATION:
            report.add("Duplicate", "fail", f"Same information as '{name}' (correlation {r:.4f} over the last "
                       f"{DUPLICATE_SAMPLE_SESSIONS} sessions). Use '{name}' instead.")
            return
    report.add("Duplicate", "pass", "Not a copy of any existing field or feature.")


def validate(spec: FeatureSpec, workspace: Workspace, store: bool = True) -> tuple[dict, np.ndarray | None]:
    """Run every check. Returns the report and the values (None if they couldn't be computed)."""
    panel = workspace.panel
    report = _Report()
    values = None
    base = {
        "id": spec.id, "dataset": workspace.dataset, "panel_version": panel.version, "hash": None,
        "validated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "coverage": 0.0, "first_date": None, "last_date": None,
    }

    def finish() -> tuple[dict, np.ndarray | None]:
        result = {**base, "status": "fail" if report.failed else "pass", "checks": report.checks}
        if store and base["hash"]:
            workspace.status_store.put(spec.id, result)
        return result, values

    # ---------------------------------------------------------------- names and dependencies
    if spec.datasets and workspace.dataset not in spec.datasets:
        report.add("Dataset", "fail", f"Restricted to {', '.join(spec.datasets)}.")
        return finish()
    if spec.id in panel.fields or spec.id in OPERATORS or spec.id in CONSTANTS:
        report.add("Name", "fail", f"'{spec.id}' is already a field, operator or constant.")
        return finish()
    try:
        used = names_used(spec)
    except ExprErrors as exc:
        report.add("Expression", "fail", "; ".join(e.message for e in exc.errors))
        return finish()
    not_valid = sorted(n for n in used if n in workspace.specs and n not in workspace.features and n != spec.id)
    if not_valid:
        report.add("Dependencies", "fail", "Depends on features that aren't valid on this dataset: "
                   + ", ".join(f"{n} ({workspace.state(n)['state']})" for n in not_valid))
        return finish()
    if spec.id in used:
        report.add("Dependencies", "fail", "The feature refers to itself.")
        return finish()
    specs = {**{k: v for k, v in workspace.features.items() if k != spec.id}, spec.id: spec}
    hashes, unavailable = resolve(specs, panel)
    if spec.id in unavailable:
        report.add("Dependencies", "fail", unavailable[spec.id][0].upper() + unavailable[spec.id][1:] + ".")
        return finish()
    base["hash"] = hashes[spec.id]
    deps = sorted(used & set(specs))
    report.add("Dependencies", "pass", f"Reads {', '.join(sorted(used))}" + (f"; features: {', '.join(deps)}." if deps else "."))

    source = FeatureSource(panel, specs, hashes)
    others = {k: v for k, v in source.fields.items() if k != spec.id}

    # ---------------------------------------------------------------- static checks
    if spec.expr is not None:
        try:
            analysis = analyze(spec.expr, Catalog(others))
        except ExprErrors as exc:
            report.add("Expression", "fail", "; ".join(e.message for e in exc.errors))
            return finish()
        if analysis.kind != "matrix":
            report.add("Expression", "fail", f"The result is a {analysis.kind}, not a value per stock and date.")
            return finish()
        for warning in analysis.warnings:
            report.add("Units", "warn", warning.message)
        inferred = analysis.unit
        if inferred == spec.unit:
            report.add("Unit", "pass", f"Declared {spec.unit}, and the expression gives {inferred}.")
        elif inferred == ANY:
            report.add("Unit", "pass", f"The result is built from constants, so any unit fits; declared {spec.unit}.")
        elif inferred == MIXED:
            report.add("Unit", "warn", f"The expression's unit can't be inferred; the declared {spec.unit} is trusted.")
        elif inferred in DIMENSIONLESS and spec.unit in DIMENSIONLESS:
            report.add("Unit", "warn", f"Declared {spec.unit}, but the expression gives {inferred}.")
        else:
            report.add("Unit", "fail", f"Declared {spec.unit}, but the expression gives {inferred}.")
        cross = sorted(o for o in analysis.operators_used if OPERATORS[o].category in ("cross_sectional", "group"))
        if cross:
            report.add("Cross-sectional", "warn",
                       f"Uses {', '.join(cross)}, which compares stocks across the whole dataset, not the alpha's universe. "
                       "Prefer per-stock features and do cross-sectional steps in the alpha.")
    else:
        report.add("Unit", "warn", f"Python feature: the declared unit {spec.unit} can't be checked automatically.")

    # ---------------------------------------------------------------- the values
    try:
        values = np.asarray(source.field(spec.id))
    except Exception as exc:  # The author's code or expression failed on real data.
        report.add("Compute", "fail", f"{type(exc).__name__}: {exc}")
        return finish()
    if np.isinf(values).any():
        report.add("Values", "fail", f"{int(np.isinf(values).sum())} infinite values. Return NaN where a value is undefined.")
        return finish()
    listed = np.asarray(panel.universe("ALL"))
    valid = ~np.isnan(values)
    coverage = float((valid & listed).sum() / max(listed.sum(), 1))
    rows = np.flatnonzero(valid.any(axis=1))
    base.update(coverage=coverage, first_date=str(panel.dates[rows[0]]) if len(rows) else None,
                last_date=str(panel.dates[rows[-1]]) if len(rows) else None)
    if not valid.any():
        report.add("Coverage", "fail", "Every value is NaN.")
        return finish()
    report.add("Coverage", "warn" if coverage < LOW_COVERAGE else "pass",
               f"{coverage:.1%} of listed stock-days have a value, from {base['first_date']}.")
    finite = values[valid]
    if finite.min() == finite.max():
        report.add("Values", "fail", f"Every value is {finite.min():.6g}, so it carries no information.")
        return finish()
    report.add("Values", "pass", "No infinities, and values vary.")

    _lookahead(spec, specs, hashes, panel, values, report)
    _duplicates(spec.id, values, source, report)
    return finish()


def preview_stats(values: np.ndarray, workspace: Workspace) -> dict:
    """What the Feature Builder shows: coverage by year, distribution, summary and sample series."""
    panel = workspace.panel
    dates = pd.DatetimeIndex(panel.dates)
    listed = np.asarray(panel.universe("ALL"))
    valid = ~np.isnan(values)
    by_year = []
    for year in sorted(set(dates.year)):
        rows = dates.year == year
        by_year.append({"year": int(year), "coverage": float((valid[rows] & listed[rows]).sum() / max(listed[rows].sum(), 1))})
    finite = values[valid]
    if len(finite) > 200_000:
        finite = np.random.default_rng(0).choice(finite, 200_000, replace=False)
    summary, histogram = {}, {"edges": [], "counts": []}
    if len(finite):
        q = np.quantile(finite, [0.01, 0.25, 0.5, 0.75, 0.99])
        summary = {"mean": float(finite.mean()), "std": float(finite.std()), "p1": float(q[0]), "p25": float(q[1]),
                   "median": float(q[2]), "p75": float(q[3]), "p99": float(q[4]), "count": int(valid.sum())}
        lo, hi = q[0], q[4]
        if hi > lo:
            counts, edges = np.histogram(np.clip(finite, lo, hi), bins=40, range=(lo, hi))
            histogram = {"edges": edges.tolist(), "counts": counts.tolist()}
    # Samples: the most liquid stocks today that have values.
    universes = workspace.meta["universes"]
    smallest = min(universes, key=lambda n: universes[n]["average_size"])
    members = np.flatnonzero(np.asarray(panel.universe(smallest))[-1] & valid.any(axis=0))
    if len(members) < 3:
        members = np.argsort(-valid.sum(axis=0))[:3]
    step = max(1, len(dates) // 400)
    samples = []
    for j in members[:3]:
        series = values[::step, j]
        samples.append({"instrument": panel.instruments[j],
                        "values": [None if np.isnan(v) else round(float(v), 8) for v in series]})
    return {"coverage_by_year": by_year, "summary": summary, "histogram": histogram,
            "sample_dates": [str(d.date()) for d in dates[::step]], "samples": samples}


def validate_all(workspace_factory, ids: list[str] | None = None, force: bool = False) -> list[dict]:
    """Validate specs in dependency order, rebuilding the workspace after each so dependents see it.

    workspace_factory() returns a fresh Workspace. Without force, only specs that aren't
    currently validated are checked.
    """
    from alphasim.features.workspace import topological

    workspace = workspace_factory()
    wanted = set(ids) if ids else set(workspace.specs)
    unknown = wanted - set(workspace.specs)
    if unknown:
        raise KeyError(f"No spec with id: {', '.join(sorted(unknown))}")
    reports = []
    for fid in topological(workspace.specs, set(workspace.specs)):
        if fid not in wanted:
            continue
        if not force and workspace.state(fid)["state"] in ("valid", "failed"):
            continue
        if fid in workspace.unavailable:
            reports.append({"id": fid, "status": "unavailable", "checks": [
                {"name": "Availability", "status": "fail", "detail": workspace.unavailable[fid]}]})
            continue
        report, _ = validate(workspace.specs[fid], workspace)
        reports.append(report)
        workspace = workspace_factory()
    return reports
