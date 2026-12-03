"""One namespace for expressions: a panel's fields plus its validated features.

A feature is exposed on a dataset only when validate.py has passed it for the current spec,
its dependencies and the current panel build. Values are computed over all instruments with no
universe mask, and cached on disk by a hash of everything that determines them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

from alphasim.config import data_dir
from alphasim.data.panels import Panel
from alphasim.expr import Catalog, EvalContext, analyze, evaluate
from alphasim.expr.check import CONSTANTS
from alphasim.expr.parser import Call, Name, parse
from alphasim.features.spec import FeatureSpec, load_specs
from alphasim.operators import OPERATORS


def feature_data_dir(dataset: str) -> Path:
    return data_dir() / "features" / dataset


def names_used(spec: FeatureSpec) -> set[str]:
    """Fields and features a spec reads: an expression's free names, or a python spec's inputs."""
    if spec.python:
        return set(spec.inputs)
    program = parse(spec.expr)
    assigned = {s.name for s in program.statements}
    found: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, Name):
            if node.name not in assigned and node.name not in CONSTANTS:
                found.add(node.name)
        elif isinstance(node, Call):
            for arg in node.args:
                walk(arg.value)

    for statement in program.statements:
        walk(statement.value)
    walk(program.result)
    return found


class StatusStore:
    """Validation results per dataset: data/features/<dataset>/status.json."""

    def __init__(self, dataset: str):
        self.path = feature_data_dir(dataset) / "status.json"
        self.items: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def current(self, fid: str, digest: str, panel_version: str) -> dict | None:
        item = self.items.get(fid)
        if item and item.get("hash") == digest and item.get("panel_version") == panel_version:
            return item
        return None

    def put(self, fid: str, report: dict) -> None:
        fresh = StatusStore.__new__(StatusStore)  # Re-read, so concurrent saves of other features survive.
        fresh.path = self.path
        fresh.items = json.loads(self.path.read_text()) if self.path.exists() else {}
        fresh.items[fid] = report
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(fresh.items, indent=1, default=str))
        os.replace(tmp, self.path)
        self.items = fresh.items


_MODULES: dict[str, object] = {}


def _python_module(spec: FeatureSpec):
    key = spec.content_hash()
    if key not in _MODULES:
        loader = importlib.util.spec_from_file_location(f"alphasim_feature_{spec.id}_{key}", spec.python_path)
        module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(module)
        if not callable(getattr(module, "compute", None)):
            raise ValueError(f"{spec.python} must define compute(ctx)")
        _MODULES[key] = module
    return _MODULES[key]


class PythonContext:
    """What a python feature's compute(ctx) may use. Fields outside `inputs` are refused."""

    def __init__(self, source, spec: FeatureSpec):
        self._source = source
        self._spec = spec
        self.dates = np.asarray(source.dates)
        self.instruments = list(source.instruments)
        self.shape = (len(self.dates), len(self.instruments))

    def field(self, name: str) -> np.ndarray:
        if name not in self._spec.inputs:
            raise ValueError(f"'{name}' is not listed in this spec's inputs")
        values = np.array(self._source.field(name), dtype=np.float64)
        values.setflags(write=False)
        return values

    def op(self, name: str, *args, **kwargs) -> np.ndarray:
        """Call a registered operator, e.g. ctx.op('ts_mean', x, 20)."""
        operator = OPERATORS.get(name)
        if operator is None or operator.needs_context:
            raise ValueError(f"Operator '{name}' isn't available to python features")
        with np.errstate(all="ignore"):
            return np.asarray(operator.fn(*args, **kwargs), dtype=np.float64)


def compute(spec: FeatureSpec, source) -> np.ndarray:
    """A feature's values over every instrument, with no universe mask. Raises on any failure."""
    shape = (len(source.dates), len(source.instruments))
    if spec.expr is not None:
        analysis = analyze(spec.expr, Catalog(source.fields))
        context = EvalContext(source, np.ones(shape, dtype=bool), pasteurize=False)
        values = evaluate(analysis, context)
    else:
        with np.errstate(all="ignore"):
            values = _python_module(spec).compute(PythonContext(source, spec))
        values = np.asarray(values, dtype=np.float64)
    if values.shape != shape:
        raise ValueError(f"result has shape {values.shape}, expected {shape} (dates x instruments)")
    return values


def feature_meta(spec: FeatureSpec, status: dict | None = None) -> dict:
    status = status or {}
    return {
        "type": "matrix", "category": spec.category, "unit": spec.unit, "description": spec.description,
        "coverage": status.get("coverage", 0.0), "first_date": status.get("first_date"),
        "last_date": status.get("last_date"), "feature": True, "author": spec.author,
        "definition": spec.expr if spec.expr is not None else f"python: {spec.python}",
    }


class FeatureSource:
    """Fields plus features, optionally cut off after `stop` sessions (for the look-ahead test)."""

    def __init__(self, panel: Panel, features: dict[str, FeatureSpec], hashes: dict[str, str],
                 statuses: dict[str, dict] | None = None, stop: int | None = None, disk_cache: bool = True):
        self.panel = panel
        self.features = features
        self.hashes = hashes
        self.stop = stop
        self.disk_cache = disk_cache and stop is None
        self._memo: dict[str, np.ndarray] = {}
        self.fields = {**panel.fields, **{fid: feature_meta(s, (statuses or {}).get(fid)) for fid, s in features.items()}}

    @property
    def dates(self) -> np.ndarray:
        return self.panel.dates if self.stop is None else self.panel.dates[: self.stop]

    @property
    def instruments(self) -> list[str]:
        return self.panel.instruments

    def _cache_path(self, fid: str) -> Path:
        return feature_data_dir(self.panel.meta["dataset"]) / self.panel.version / f"{fid}-{self.hashes[fid]}.npy"

    def field(self, name: str) -> np.ndarray:
        if name not in self.features:
            values = self.panel.field(name)
            return values if self.stop is None else values[: self.stop]
        if name in self._memo:
            return self._memo[name]
        path = self._cache_path(name) if self.disk_cache else None
        if path is not None and path.exists():
            values = np.load(path, mmap_mode="r")
        else:
            values = compute(self.features[name], self)
            values.setflags(write=False)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".tmp")
                with open(tmp, "wb") as f:
                    np.save(f, values)
                os.replace(tmp, path)
        self._memo[name] = values
        return values


class Workspace(FeatureSource):
    """A dataset's panel plus its validated features, used by the API and the simulator."""

    def __init__(self, panel: Panel, root: Path | None = None):
        self.dataset = panel.meta["dataset"]
        self.specs, self.spec_errors = load_specs(root)
        self.status_store = StatusStore(self.dataset)
        self.hashes, self.unavailable = resolve(self.specs, panel)
        exposed: dict[str, FeatureSpec] = {}
        statuses: dict[str, dict] = {}
        # Dependencies first, so a feature is exposed only when everything it reads is.
        for fid in topological(self.specs, set(self.hashes)):
            status = self.status_store.current(fid, self.hashes[fid], panel.version)
            deps = names_used(self.specs[fid]) & set(self.specs)
            if status and status.get("status") == "pass" and deps <= set(exposed):
                exposed[fid] = self.specs[fid]
                statuses[fid] = status
        super().__init__(panel, exposed, self.hashes, statuses)

    # The simulator and API also need these from a panel.
    @property
    def meta(self) -> dict:
        return self.panel.meta

    @property
    def version(self) -> str:
        return self.panel.version

    @property
    def shape(self) -> tuple[int, int]:
        return self.panel.shape

    def universe(self, name: str) -> np.ndarray:
        return self.panel.universe(name)

    def mask(self, name: str):
        return self.panel.mask(name)

    def features_key(self, names: set[str]) -> str:
        """Identifies the exact feature definitions among `names`, for run ids."""
        used = sorted(n for n in names if n in self.features)
        return ",".join(f"{n}={self.hashes[n]}" for n in used)

    def state(self, fid: str) -> dict:
        """Where a spec stands on this dataset: valid, failed, not_validated or unavailable."""
        if fid in self.unavailable:
            return {"state": "unavailable", "reason": self.unavailable[fid]}
        status = self.status_store.current(fid, self.hashes[fid], self.version)
        if status is None:
            return {"state": "not_validated", "reason": "Not validated for the current definition and data"}
        if status["status"] != "pass":
            return {"state": "failed", "reason": "; ".join(c["detail"] for c in status["checks"] if c["status"] == "fail")}
        if fid not in self.features:
            return {"state": "failed", "reason": "A feature it depends on isn't valid"}
        return {"state": "valid", "reason": ""}


def resolve(specs: dict[str, FeatureSpec], panel: Panel) -> tuple[dict[str, str], dict[str, str]]:
    """Effective hash per usable spec (its own hash plus its dependencies'), and why others are unusable."""
    dataset = panel.meta["dataset"]
    hashes: dict[str, str] = {}
    unavailable: dict[str, str] = {}
    visiting: set[str] = set()

    def visit(fid: str, path: tuple[str, ...]) -> str | None:
        if fid in hashes:
            return hashes[fid]
        if fid in unavailable:
            return None
        spec = specs[fid]
        if fid in visiting:
            unavailable[fid] = "circular dependency: " + " -> ".join((*path, fid))
            return None
        if spec.datasets and dataset not in spec.datasets:
            unavailable[fid] = f"restricted to {', '.join(spec.datasets)}"
            return None
        if fid in panel.fields or fid in OPERATORS:
            unavailable[fid] = f"'{fid}' is already a field or operator name"
            return None
        try:
            used = names_used(spec)
        except Exception as exc:  # Validation reports the error with its position.
            unavailable[fid] = f"expression doesn't parse: {exc}"
            return None
        missing = sorted(n for n in used if n not in panel.fields and n not in specs and n not in OPERATORS)
        if missing:
            unavailable[fid] = f"needs fields this dataset doesn't have: {', '.join(missing)}"
            return None
        visiting.add(fid)
        h = hashlib.sha256(spec.content_hash().encode())
        for dep in sorted(used & set(specs)):
            dep_hash = visit(dep, (*path, fid))
            if dep_hash is None:
                visiting.discard(fid)
                unavailable.setdefault(fid, f"depends on '{dep}', which is unavailable: {unavailable.get(dep, '')}")
                return None
            h.update(f"{dep}={dep_hash}".encode())
        visiting.discard(fid)
        hashes[fid] = h.hexdigest()[:16]
        return hashes[fid]

    for fid in specs:
        visit(fid, ())
    return hashes, unavailable


def topological(specs: dict[str, FeatureSpec], ids: set[str]) -> list[str]:
    order: list[str] = []
    seen: set[str] = set()

    def visit(fid: str) -> None:
        if fid in seen or fid not in ids:
            return
        seen.add(fid)
        for dep in sorted(names_used(specs[fid]) & ids):
            visit(dep)
        order.append(fid)

    for fid in sorted(ids):
        visit(fid)
    return order


def load_source(dataset: str) -> Workspace:
    return Workspace(Panel.load(dataset))
