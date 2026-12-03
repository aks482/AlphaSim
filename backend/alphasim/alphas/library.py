"""Saved alphas.

Each alpha is one JSON file in alphas/, holding its expression, settings, labels and the
metrics from when it was last simulated, so the library can be read, diffed and versioned.
Its daily PnL, used for correlation, is derived data: it's cached under data/library/ and
recomputed whenever the dataset's panel changes.

An alpha's id is a hash of its expression and settings, so saving the same alpha twice
updates the one entry.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from alphasim.config import data_dir, home
from alphasim.data.panels import Panel
from alphasim.sim.metrics import sharpe
from alphasim.sim.settings import CheckThresholds, SimSettings

MIN_OVERLAP_DAYS = 60
EDITABLE = ("name", "tags", "notes", "favourite")
SNAPSHOT_KEYS = ("panel_version", "summary", "first_active", "market_beta", "capital", "checks")


def alphas_dir() -> Path:
    return home() / "alphas"


def _cache_dir() -> Path:
    return data_dir() / "library"


def alpha_id(expression: str, settings: SimSettings) -> str:
    payload = json.dumps([expression.strip(), settings.model_dump(mode="json")], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _path(identifier: str) -> Path:
    if not identifier.isalnum():
        raise KeyError(identifier)
    return alphas_dir() / f"{identifier}.json"


def _write(entry: dict) -> None:
    path = _path(entry["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entry, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def get(identifier: str) -> dict:
    path = _path(identifier)
    if not path.exists():
        raise KeyError(identifier)
    return json.loads(path.read_text(encoding="utf-8"))


def _current_version(dataset: str, cache: dict[str, str | None]) -> str | None:
    if dataset not in cache:
        try:
            cache[dataset] = Panel.load(dataset).version
        except FileNotFoundError:
            cache[dataset] = None
    return cache[dataset]


def list_entries(dataset: str | None = None) -> list[dict]:
    """Every saved alpha, newest first. `stale` marks metrics computed on an older panel build."""
    folder = alphas_dir()
    if not folder.exists():
        return []
    versions: dict[str, str | None] = {}
    entries = []
    for path in folder.glob("*.json"):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        name = entry["settings"]["dataset"]
        if dataset and name != dataset:
            continue
        entry["stale"] = entry.get("panel_version") != _current_version(name, versions)
        entries.append(entry)
    return sorted(entries, key=lambda e: e["created"], reverse=True)


def _store_series(identifier: str, series: dict[str, np.ndarray], version: str) -> None:
    folder = _cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{identifier}.tmp.npz"
    np.savez(tmp, dates=series["dates"].astype("datetime64[D]"), gross=series["gross"], net=series["net"],
             version=np.array(version))
    os.replace(tmp, folder / f"{identifier}.npz")


def _load_series(identifier: str, version: str | None) -> dict[str, np.ndarray] | None:
    """The cached daily PnL, if it was computed on this panel version."""
    path = _cache_dir() / f"{identifier}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        if version is None or str(data["version"]) != version:
            return None
        return {"dates": data["dates"], "gross": data["gross"], "net": data["net"]}


def _snapshot(result: dict) -> dict:
    """The part of a simulation result the library keeps."""
    return {
        "panel_version": result["panel_version"],
        "simulated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": result["summary"],
        "first_active": result["first_active"],
        "market_beta": result["market_beta"],
        "capital": result["capital"],
        "checks": {
            "passed": sum(c["status"] == "pass" for c in result["checks"]),
            "failed": [c["name"] for c in result["checks"] if c["status"] == "fail"],
        },
    }


def save(expression: str, settings: SimSettings, name: str = "", tags: list[str] | None = None, notes: str = "",
         thresholds: CheckThresholds | None = None, source=None, computed: tuple[dict, dict] | None = None) -> dict:
    """Add an alpha, or update it if this expression and settings are already saved.

    computed: a (result, daily PnL) pair from a simulation just run, to avoid running it again.
    """
    from alphasim.sim.run import simulate_with_pnl

    expression = expression.strip()
    result, series = computed or simulate_with_pnl(expression, settings, thresholds, source, store=False)
    identifier = alpha_id(expression, settings)
    try:
        entry = get(identifier)
    except KeyError:
        entry = {"id": identifier, "favourite": False, "name": "", "tags": [], "notes": "",
                 "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    entry.update({"expression": expression, "settings": settings.model_dump(mode="json"), **_snapshot(result)})
    entry["name"] = name.strip() or entry["name"] or expression.splitlines()[-1][:60]
    if tags is not None:
        entry["tags"] = sorted({t.strip() for t in tags if t.strip()})
    if notes:
        entry["notes"] = notes
    _write(entry)
    _store_series(identifier, series, result["panel_version"])
    return entry


def update(identifier: str, changes: dict) -> dict:
    entry = get(identifier)
    for key, value in changes.items():
        if key not in EDITABLE:
            raise ValueError(f"'{key}' can't be edited")
        entry[key] = sorted({t.strip() for t in value if t.strip()}) if key == "tags" else value
    _write(entry)
    return entry


def delete(identifier: str) -> None:
    path = _path(identifier)
    if not path.exists():
        raise KeyError(identifier)
    path.unlink()
    (_cache_dir() / f"{identifier}.npz").unlink(missing_ok=True)


def refresh(identifier: str, source=None) -> dict:
    """Simulate a saved alpha again on the current data, and update its metrics and PnL."""
    entry = get(identifier)
    return save(entry["expression"], SimSettings(**entry["settings"]), source=source)


def series(identifier: str, source=None) -> dict[str, np.ndarray]:
    """An alpha's daily PnL on the current data, simulating it again if the cache is out of date."""
    entry = get(identifier)
    dataset = entry["settings"]["dataset"]
    version = source.version if source is not None else Panel.load(dataset).version
    cached = _load_series(identifier, version)
    if cached is not None:
        return cached
    refresh(identifier, source)
    return _load_series(identifier, version)


def _correlation(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float | None:
    """Correlation of daily PnL before costs, over the days both alphas were active."""
    left = pd.Series(a["gross"], index=a["dates"])
    right = pd.Series(b["gross"], index=b["dates"])
    both = pd.concat([left, right], axis=1, join="inner").dropna()
    if len(both) < MIN_OVERLAP_DAYS:
        return None
    value = both.iloc[:, 0].corr(both.iloc[:, 1])
    return None if np.isnan(value) else float(value)


def matches(candidate: dict[str, np.ndarray], dataset: str, version: str, exclude: str | None = None) -> list[dict]:
    """Correlation of a simulation's daily PnL with every saved alpha on the same data.

    Saved alphas whose PnL hasn't been recomputed since the data changed are skipped, so
    this never triggers a simulation.
    """
    out = []
    for entry in list_entries(dataset):
        if entry["id"] == exclude or entry["stale"]:
            continue
        saved = _load_series(entry["id"], version)
        if saved is None:
            continue
        value = _correlation(candidate, saved)
        if value is not None:
            out.append({"id": entry["id"], "name": entry["name"], "correlation": round(value, 4),
                        "sharpe": entry["metrics"]["in_sample"]["gross"]["sharpe"]})
    return out


def correlation_matrix(identifiers: list[str]) -> dict:
    """Pairwise daily PnL correlation, and what the alphas earn together at equal capital.

    The combined figures add up each alpha's return on its own capital with no netting of
    trades between alphas, so its after-cost Sharpe is a lower bound on a real combination.
    """
    entries = [get(i) for i in identifiers]
    datasets = {e["settings"]["dataset"] for e in entries}
    if len(datasets) > 1:
        raise ValueError("Alphas on different datasets can't be compared")
    frames = {"gross": {}, "net": {}}
    for entry in entries:
        data = series(entry["id"])
        capital = get(entry["id"])["capital"]
        for basis in frames:
            frames[basis][entry["id"]] = pd.Series(data[basis] / capital, index=data["dates"])
    gross = pd.DataFrame(frames["gross"])
    correlation = gross.corr(min_periods=MIN_OVERLAP_DAYS)
    matrix = [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in correlation.to_numpy()]

    combined = {}
    for basis, columns in frames.items():
        together = pd.DataFrame(columns).dropna().mean(axis=1)
        combined[basis] = {"sharpe": sharpe(together.to_numpy()), "returns": float(together.mean() * 252) if len(together) else 0.0,
                           "days": int(len(together))}
    return {"ids": [e["id"] for e in entries], "names": [e["name"] for e in entries], "matrix": matrix, "combined": combined}
