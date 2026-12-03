"""Curated tables -> memory-mapped dates x instruments matrices, with universes.

A build lives in data/panels/<dataset>/<version>/ and is immutable. The version hashes
the manifest, curated files and this package's code, so a stored run can always name
exactly the data it used. Worker processes share the same read-only files.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alphasim.config import curated_dir, datasets_dir, home, panels_dir
from alphasim.data.curate import load_manifest

ADV_WINDOW = 20
ADV_MIN_PERIODS = 10
UNIVERSE_RANK_MIN_PERIODS = 40

_BASE_FIELDS = {
    "open": ("price", "price", "Open, adjusted for splits and demergers"),
    "high": ("price", "price", "High, adjusted"),
    "low": ("price", "price", "Low, adjusted"),
    "close": ("price", "price", "Close, adjusted"),
    "volume": ("volume", "shares", "Shares traded, split-adjusted"),
    "dividend": ("price", "price", "Cash dividend per adjusted share going ex on this date"),
}


def _pivot(df: pd.DataFrame, column: str, dates: pd.DatetimeIndex, instruments: list[str]) -> np.ndarray:
    wide = df.pivot(index="date", columns="instrument", values=column)
    return wide.reindex(index=dates, columns=instruments).to_numpy(dtype=np.float64)


def total_returns(close: np.ndarray, dividend: np.ndarray) -> np.ndarray:
    """Close-to-close return including dividends, across gaps from the last valid close.

    A dividend going ex during a gap is included in the return of the next valid bar.
    """
    returns = np.full(close.shape, np.nan)
    for j in range(close.shape[1]):
        valid = np.flatnonzero(~np.isnan(close[:, j]))
        if len(valid) < 2:
            continue
        cumulative = np.nancumsum(dividend[:, j])
        prev, cur = valid[:-1], valid[1:]
        paid = cumulative[cur] - cumulative[prev]
        returns[cur, j] = (close[cur, j] + paid) / close[prev, j] - 1.0
    return returns


def pit_panel(rows: pd.DataFrame, dates: pd.DatetimeIndex, instruments: list[str]) -> np.ndarray:
    """Build one point-in-time field as a step function.

    On each session the value is the row with the latest period_end among rows already
    available, and a restatement of that period replaces it from its own available date.
    A restatement of an older period never overrides newer data. Values expire
    max_age_days after their period_end.
    """
    panel = np.full((len(dates), len(instruments)), np.nan)
    column = {name: j for j, name in enumerate(instruments)}
    for name, group in rows.groupby("instrument", sort=False):
        j = column[name]
        group = group.sort_values(["available_date", "period_end"])
        starts = dates.searchsorted(group["available_date"].to_numpy())  # First session >= available.
        ends = group["period_end"].to_numpy()
        values = group["value"].to_numpy(dtype=float)
        ages = pd.to_timedelta(group["max_age_days"].to_numpy(), unit="D").to_numpy()
        latest_end = None
        active: list[tuple[int, float, np.datetime64]] = []
        for start, end, value, age in zip(starts, ends, values, ages):
            if start >= len(dates) or (latest_end is not None and end < latest_end):
                continue
            latest_end = end
            active.append((int(start), float(value), end + age))
        for k, (start, value, expiry) in enumerate(active):
            stop = active[k + 1][0] if k + 1 < len(active) else len(dates)
            stop = min(stop, int(dates.searchsorted(expiry, side="right")))
            if stop > start:
                panel[start:stop, j] = value
    return panel


def _shares_panel(shares: pd.DataFrame, dates: pd.DatetimeIndex, instruments: list[str]) -> np.ndarray:
    panel = np.full((len(dates), len(instruments)), np.nan)
    column = {name: j for j, name in enumerate(instruments)}
    for name, group in shares.groupby("instrument"):
        if name not in column:
            continue
        group = group.sort_values("date")
        starts = dates.searchsorted(group["date"].to_numpy())
        values = group["shares_adj"].to_numpy(dtype=float)
        stops = np.append(starts[1:], len(dates))
        for start, stop, value in zip(starts, stops, values):
            panel[start:stop, column[name]] = value
    return panel


def _listed_mask(close: np.ndarray) -> np.ndarray:
    """True from an instrument's first to last valid bar, so halts stay in the universe."""
    valid = ~np.isnan(close)
    return np.maximum.accumulate(valid, axis=0) & np.maximum.accumulate(valid[::-1], axis=0)[::-1]


def _top_n_universe(
    turnover: np.ndarray, listed: np.ndarray, dates: pd.DatetimeIndex, size: int, window: int
) -> np.ndarray:
    """Top N by trailing traded value, re-ranked on the first session of each month.

    Ranks use data up to the previous session, so membership contains no same-day data.
    """
    rank_by = (
        pd.DataFrame(turnover)
        .rolling(window, min_periods=UNIVERSE_RANK_MIN_PERIODS)
        .mean()
        .shift(1)
        .to_numpy()
    )
    months = dates.to_period("M")
    rebalance = np.r_[True, months[1:] != months[:-1]]
    mask = np.zeros(turnover.shape, dtype=bool)
    current = np.zeros(turnover.shape[1], dtype=bool)
    for t in range(len(dates)):
        if rebalance[t]:
            scores = np.where(listed[t], rank_by[t], np.nan)
            current = np.zeros_like(current)
            available = np.flatnonzero(~np.isnan(scores))
            if len(available):
                order = available[np.argsort(-scores[available], kind="stable")]
                current[order[:size]] = True
        mask[t] = current & listed[t]
    return mask


def _version(dataset: str) -> str:
    h = hashlib.sha256()
    h.update((datasets_dir() / f"{dataset}.yaml").read_bytes())
    curated = curated_dir(dataset)
    for name in sorted(os.listdir(curated)):
        h.update(name.encode())
        h.update((curated / name).read_bytes())
    groups_file = load_manifest(dataset).get("groups", {}).get("file")
    if groups_file and (home() / groups_file).exists():
        h.update((home() / groups_file).read_bytes())
    code = Path(__file__).parent
    for name in ("curate.py", "panels.py", "daily_panel.py"):
        h.update((code / name).read_bytes())
    return h.hexdigest()[:12]


class FieldSet:
    """Field arrays plus the metadata the catalog, autocomplete and Data Explorer show."""

    def __init__(self, dates: pd.DatetimeIndex):
        self.dates = dates
        self.arrays: dict[str, np.ndarray] = {}
        self.meta: dict[str, dict] = {}

    def add(self, name: str, values: np.ndarray, kind: str, category: str, unit: str, description: str, **extra) -> None:
        if name in self.arrays:
            raise ValueError(f"Duplicate field '{name}'")
        self.arrays[name] = values
        valid = ~np.isnan(values)
        if valid.ndim == 3:  # Vector field: a stock-day has data if any element does.
            valid = valid.any(axis=2)
        rows = np.flatnonzero(valid.any(axis=1))
        self.meta[name] = {
            "type": kind,
            "category": category,
            "unit": unit,
            "description": description,
            "coverage": float(valid.mean()),
            "first_date": str(self.dates[rows[0]].date()) if len(rows) else None,
            "last_date": str(self.dates[rows[-1]].date()) if len(rows) else None,
            **extra,
        }


def write_build(
    dataset: str,
    version: str,
    manifest: dict,
    instruments: list[str],
    fields: FieldSet,
    universes: dict[str, np.ndarray],
    masks: dict[str, np.ndarray] | None = None,
) -> Path:
    """Write a build atomically: everything goes to a temp folder that's renamed at the end."""
    root = panels_dir(dataset)
    target = root / version
    tmp = root / f".{version}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    for sub in ("fields", "universes", "masks"):
        (tmp / sub).mkdir(parents=True)
    for name, values in fields.arrays.items():
        np.save(tmp / "fields" / f"{_safe(name)}.npy", values)
    for name, values in universes.items():
        np.save(tmp / "universes" / f"{name}.npy", values)
    for name, values in (masks or {}).items():
        np.save(tmp / "masks" / f"{name}.npy", values)
    np.save(tmp / "dates.npy", fields.dates.to_numpy().astype("datetime64[D]"))
    (tmp / "meta.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "version": version,
                "region": manifest.get("region"),
                "currency": manifest.get("currency"),
                "defaults": manifest.get("defaults", {}),
                "instruments": instruments,
                "fields": fields.meta,
                "universes": {
                    name: {"average_size": float(mask.sum(axis=1).mean()), "max_size": int(mask.sum(axis=1).max())}
                    for name, mask in universes.items()
                },
                "masks": sorted(masks or {}),
                "notes": manifest.get("notes", []),
            },
            indent=1,
            default=str,
        )
    )
    if target.exists():
        shutil.rmtree(target)
    os.replace(tmp, target)
    (root / "CURRENT").write_text(version)
    return target


def build_panels(dataset: str, force: bool = False) -> Path:
    version = _version(dataset)
    root = panels_dir(dataset)
    target = root / version
    if target.exists() and not force:
        (root / "CURRENT").write_text(version)
        return target

    manifest = load_manifest(dataset)
    if manifest.get("adapter") == "daily_panel":
        from alphasim.data import daily_panel

        return daily_panel.build(dataset, version, manifest)

    curated = curated_dir(dataset)
    prices = pd.read_parquet(curated / "prices.parquet")
    dates = pd.DatetimeIndex(pd.read_parquet(curated / "calendar.parquet")["date"])
    securities = pd.read_parquet(curated / "securities.parquet")
    shares = pd.read_parquet(curated / "shares.parquet")
    fundamentals = pd.read_parquet(curated / "fundamentals.parquet")
    instruments = sorted(prices["instrument"].unique())

    field_set = FieldSet(dates)
    arrays = field_set.arrays
    add = field_set.add

    for name, (category, unit, description) in _BASE_FIELDS.items():
        add(name, _pivot(prices, name, dates, instruments), "matrix", category, unit, description)
    close, high, low, volume = arrays["close"], arrays["high"], arrays["low"], arrays["volume"]
    close_raw = _pivot(prices, "close_raw", dates, instruments)

    prices_table = next(t for t in manifest["tables"].values() if t["kind"] == "prices")
    for name, spec in prices_table.get("extra_fields", {}).items():
        add(name, _pivot(prices, name, dates, instruments), "matrix", spec.get("category", "other"),
            spec.get("unit", "number"), spec.get("description", name))

    add("close_raw", close_raw, "matrix", "price", "price", "Close as actually traded on that date, no adjustments")
    add("returns", total_returns(close, arrays["dividend"]), "matrix", "price", "ratio",
        "Daily total return including dividends, close to close")
    add("vwap", (high + low + close) / 3.0, "matrix", "price", "price",
        "Approximate VWAP: typical price (high + low + close) / 3")
    turnover = close * volume
    add("turnover", turnover, "matrix", "volume", "currency", "Traded value in INR: close x volume")
    add("adv20", pd.DataFrame(turnover).rolling(ADV_WINDOW, min_periods=ADV_MIN_PERIODS).mean().to_numpy(),
        "matrix", "volume", "currency", "Average traded value over the last 20 sessions, in INR")

    if not shares.empty:
        shares_adj = _shares_panel(shares, dates, instruments)
        shares_adj[np.isnan(close)] = np.nan
        add("sharesout", shares_adj, "matrix", "fundamental", "shares",
            "Approximate shares outstanding, on today's split basis")
        add("cap", _market_cap(prices, dates, instruments, shares_adj), "matrix", "fundamental", "currency",
            "Approximate market capitalisation, in INR")

    for name, group in fundamentals.groupby("field", sort=True):
        category = "event" if name.startswith(("eps_reported", "eps_estimate", "eps_surprise")) else "fundamental"
        add(name, pit_panel(group, dates, instruments), "matrix", category, str(group["unit"].iloc[0]),
            _field_description(manifest, name))

    for level in ("sector", "industry", "subindustry"):
        if level in securities:
            labels = securities.set_index("instrument")[level].reindex(instruments).fillna("Unknown").astype(str)
            names = sorted(labels.unique())
            codes = labels.map({n: i for i, n in enumerate(names)}).to_numpy(dtype=np.float64)
            add(level, np.tile(codes, (len(dates), 1)), "group", "group", "group",
                f"Current {level} label applied to all history (not point-in-time)", labels=names)
    add("market", np.zeros((len(dates), len(instruments))), "group", "group", "group", "All instruments in one group",
        labels=["ALL"])

    listed = _listed_mask(close)
    universes = {"ALL": listed}
    for name, spec in manifest.get("universes", {}).items():
        if spec.get("rank_by") != "adv60" or spec.get("rebalance") != "monthly":
            raise ValueError(f"Universe {name}: only rank_by=adv60, rebalance=monthly is supported")
        universes[name] = _top_n_universe(turnover, listed, dates, spec["size"], 60)

    return write_build(dataset, version, manifest, instruments, field_set, universes)


def _market_cap(prices: pd.DataFrame, dates, instruments, shares_adj: np.ndarray) -> np.ndarray:
    """Cap on today's split basis: as-traded close over the split factor, times rebased shares.

    Starts from close_raw because the adjusted close is also scaled for demergers, which
    would understate the market value before the demerger.
    """
    df = prices[["date", "instrument", "split", "close_raw"]].sort_values(["instrument", "date"]).copy()
    df["split"] = df["split"].fillna(1.0)
    df["after"] = (
        df.groupby("instrument")["split"]
        .transform(lambda s: pd.Series(np.r_[np.cumprod(s.to_numpy()[::-1])[::-1][1:], 1.0], index=s.index))
    )
    df["basis_close"] = df["close_raw"] / df["after"]
    return _pivot(df, "basis_close", dates, instruments) * shares_adj


def _field_description(manifest: dict, name: str) -> str:
    for table in manifest["tables"].values():
        fields = table.get("fields", {})
        if name in fields:
            return fields[name].get("description", name)
        for freq, suffix in table.get("suffix", {}).items():
            if name.endswith(suffix) and name[: -len(suffix)] in fields:
                return f"{fields[name[:-len(suffix)]].get('description', name)} ({freq}, point-in-time)"
    return name


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "_-" else "_" for c in name)


@dataclass(frozen=True)
class Panel:
    """Read-only view of one panel build. Arrays are memory-mapped, so loading is cheap."""

    path: Path
    meta: dict
    dates: np.ndarray

    @classmethod
    def load(cls, dataset: str, version: str | None = None) -> "Panel":
        root = panels_dir(dataset)
        if version is None:
            current = root / "CURRENT"
            if not current.exists():
                raise FileNotFoundError(f"No panels for '{dataset}'. Run: alphasim data build")
            version = current.read_text().strip()
        path = root / version
        return cls(path, json.loads((path / "meta.json").read_text()), np.load(path / "dates.npy"))

    @property
    def version(self) -> str:
        return self.meta["version"]

    @property
    def instruments(self) -> list[str]:
        return self.meta["instruments"]

    @property
    def fields(self) -> dict[str, dict]:
        return self.meta["fields"]

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.dates), len(self.instruments)

    def field(self, name: str) -> np.ndarray:
        if name not in self.fields:
            raise KeyError(f"Unknown field '{name}'")
        return np.load(self.path / "fields" / f"{_safe(name)}.npy", mmap_mode="r")

    def universe(self, name: str) -> np.ndarray:
        path = self.path / "universes" / f"{name}.npy"
        if not path.exists():
            raise KeyError(f"Unknown universe '{name}'. Available: {sorted(self.meta['universes'])}")
        return np.load(path, mmap_mode="r")

    def mask(self, name: str) -> np.ndarray | None:
        """An optional boolean dates x instruments mask, such as short_eligible. None if absent."""
        if name not in self.meta.get("masks", []):
            return None
        return np.load(self.path / "masks" / f"{name}.npy", mmap_mode="r")
