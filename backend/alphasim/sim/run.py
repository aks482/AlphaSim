"""Run a simulation end to end and keep its results on disk.

A run's id is a hash of everything that determines it, so an identical request reuses the
stored result, and any stored run can name the exact data and settings behind it.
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

from alphasim.config import data_dir
from alphasim.data.panels import Panel
from alphasim.expr import Catalog, EvalContext, analyze, evaluate
from alphasim.expr.errors import ExprError
from alphasim.sim import analytics, kernels
from alphasim.sim.checks import run_checks
from alphasim.sim.metrics import capital_share, sharpe, summarize
from alphasim.sim.pipeline import target_weights
from alphasim.sim.settings import CheckThresholds, SimSettings

MAX_STORED_RUNS = 200
MIN_TRADE_INR = 1.0


def runs_dir():
    return data_dir() / "runs"


def catalog_for(source) -> Catalog:
    return Catalog(source.fields)


def default_settings(source) -> SimSettings:
    """The dataset's own default settings, with a universe that's sure to exist in it."""
    settings = SimSettings(dataset=source.meta["dataset"], **source.meta.get("defaults", {}))
    universes = source.meta["universes"]
    if settings.universe not in universes:
        largest_top = max((n for n in universes if n != "ALL"), key=lambda n: universes[n]["average_size"], default="ALL")
        settings = settings.model_copy(update={"universe": largest_top})
    return settings


@dataclass
class SimOutput:
    """Everything a run computes, aligned to `dates` (the simulated window only)."""

    dates: np.ndarray
    start_index: int
    weights: np.ndarray
    positions: np.ndarray
    trades: np.ndarray
    stock_pnl: np.ndarray
    costs: np.ndarray              # Per day, stocks and hedge together.
    alpha: np.ndarray
    warnings: list[str]
    capital: float                 # INR that returns and drawdown are measured on.
    hedge_position: np.ndarray     # Index position at each close, INR. Zeros without a hedge.
    hedge_pnl: np.ndarray
    hedge_costs: np.ndarray

    @property
    def pnl(self) -> np.ndarray:
        return self.stock_pnl.sum(axis=1) + self.hedge_pnl


def _window(source, settings: SimSettings) -> tuple[int, int]:
    dates = source.dates
    start = int(np.searchsorted(dates, np.datetime64(settings.start, "D")))
    stop = len(dates) if settings.end is None else int(np.searchsorted(dates, np.datetime64(settings.end, "D"), side="right"))
    if stop - start < 2:
        raise ValueError(f"No sessions between {settings.start} and {settings.end or dates[-1]}")
    return start, stop


def benchmark_field(source) -> str | None:
    """The field holding the dataset's benchmark index level, from the manifest's `benchmark` key."""
    from alphasim.data.curate import load_manifest

    try:
        name = load_manifest(source.meta["dataset"]).get("benchmark")
    except FileNotFoundError:
        return None
    return name if name in source.fields else None


def benchmark_returns(source) -> np.ndarray | None:
    """Daily return of the benchmark index. A day with no index level counts as no change."""
    name = benchmark_field(source)
    if name is None:
        return None
    values = np.asarray(source.field(name), dtype=np.float64)
    valid = ~np.isnan(values)
    # The level is the same for every stock on a date, so the largest valid value is the level.
    level = np.where(valid.any(axis=1), np.where(valid, values, -np.inf).max(axis=1), np.nan)
    return pd.Series(level).ffill().pct_change().fillna(0.0).to_numpy()


def simulate_alpha(alpha: np.ndarray, universe_name: str, settings: SimSettings, source) -> SimOutput:
    """Run the pipeline and book for an already evaluated alpha matrix."""
    universe = np.asarray(source.universe(universe_name))
    target = target_weights(alpha, universe, settings, source)
    start, stop = _window(source, settings)

    close = np.asarray(source.field("close"))
    returns = np.asarray(source.field("returns"))
    adv = np.asarray(source.field("adv20"))
    listed = np.asarray(source.universe("ALL"))
    positions, trades, stock_pnl, costs = kernels.run_book(
        target.weights[start:stop],
        returns[start:stop],
        ~np.isnan(close[start:stop]),
        listed[start:stop],
        settings.booksize,
        adv[start:stop],
        settings.max_trade,
        settings.costs.buy_rate,
        settings.costs.sell_rate,
    )
    dates = source.dates[start:stop]
    hedge_position = hedge_pnl = hedge_costs = np.zeros(len(dates))
    if settings.hedge == "index":
        index_returns = benchmark_returns(source)
        if index_returns is None:
            raise ValueError(f"Dataset '{source.meta['dataset']}' has no benchmark index, so the index hedge isn't available")
        months = np.asarray(dates).astype("datetime64[M]")
        roll = np.r_[False, months[1:] != months[:-1]]
        hedge_position, hedge_pnl, hedge_costs = kernels.index_hedge(
            positions.sum(axis=1), index_returns[start:stop], settings.costs.hedge_bps / 1e4, roll)
        costs = costs + hedge_costs
    capital = settings.booksize * capital_share(target.weights[start:stop])
    return SimOutput(dates, start, target.weights[start:stop], positions, trades, stock_pnl, costs,
                     target.alpha[start:stop], target.warnings, capital, hedge_position, hedge_pnl, hedge_costs)


def _period_metrics(output: SimOutput, mask: np.ndarray, book: float) -> dict:
    pnl = output.pnl[mask]
    traded = np.abs(output.trades[mask]).sum(axis=1)
    longs = (output.positions[mask] > 0).sum(axis=1)
    shorts = (output.positions[mask] < 0).sum(axis=1)
    return {
        "gross": summarize(pnl, traded, longs, shorts, book, output.capital),
        "net": summarize(pnl - output.costs[mask], traded, longs, shorts, book, output.capital),
    }


def _active_mask(output: SimOutput) -> np.ndarray:
    """True from the first day that could earn PnL. Days before an alpha has data don't count."""
    has_book = np.abs(output.positions).sum(axis=1) > 0
    if not has_book.any():
        return np.zeros(len(has_book), dtype=bool)
    first = int(np.argmax(has_book))
    mask = np.zeros(len(has_book), dtype=bool)
    mask[first + 1 :] = True
    return mask


def _test_start(dates: np.ndarray, months: int) -> np.datetime64 | None:
    if months <= 0:
        return None
    last = pd.Timestamp(dates[-1])
    return np.datetime64((last - pd.DateOffset(months=months)).date(), "D")


def _build_result(expression: str, settings: SimSettings, thresholds: CheckThresholds, source, output: SimOutput,
                  analysis_warnings: list[ExprError], sub_universe: dict | None) -> dict:
    book = settings.booksize
    capital = output.capital
    dates = output.dates
    active = _active_mask(output)
    pnl = output.pnl
    net = pnl - output.costs

    test_start = _test_start(dates, settings.test_period_months)
    is_test = dates >= test_start if test_start is not None else np.zeros(len(dates), dtype=bool)
    in_sample = active & ~is_test
    years = pd.DatetimeIndex(dates).year

    yearly = []
    for year in sorted(set(years[active].tolist())):
        row = _period_metrics(output, active & (years == year), book)
        yearly.append({"year": year, **row})

    summary = {
        "all": _period_metrics(output, active, book),
        "in_sample": _period_metrics(output, in_sample, book),
        "test": _period_metrics(output, active & is_test, book),
    }

    universe = np.asarray(source.universe(settings.universe))
    start, stop = output.start_index, output.start_index + len(dates)
    window_universe = universe[start:stop]
    returns = np.asarray(source.field("returns"))[start:stop]

    gross = np.abs(output.positions).sum(axis=1)
    safe_gross = np.where(gross > 0, gross, np.nan)
    with np.errstate(all="ignore"):
        largest = np.abs(output.positions).max(axis=1) / safe_gross
        top_five = -np.sort(-np.abs(output.positions), axis=1)[:, :5].sum(axis=1) / safe_gross
    traded = np.abs(output.trades).sum(axis=1)
    max_weight = float(np.nanmax(np.abs(output.weights))) if output.weights.size else 0.0

    warnings = [w.message for w in analysis_warnings] + list(output.warnings)
    if not active.any():
        warnings.append("The alpha never produced a position. Check that its fields have data in the simulated period.")
    elif in_sample.sum() < 252 * thresholds.min_history_years:
        first = pd.Timestamp(dates[np.argmax(active)]).date()
        warnings.append(f"This alpha only has positions from {first}, which leaves "
                        f"{in_sample.sum() / 252:.1f} in-sample years. Treat its statistics as unreliable.")
    if settings.delay == 0:
        warnings.append("Delay 0 assumes you can act on a day's closing data at that same close, which is optimistic.")
    held = np.abs(output.weights)[output.weights != 0]
    if settings.truncation and held.size and float(np.mean(held >= settings.truncation - 1e-12)) > 0.5:
        warnings.append("Most positions sit at the truncation limit, so the alpha's values barely affect sizing.")

    checks = run_checks(
        summary["in_sample"]["gross"],
        pnl[in_sample],
        max_weight,
        float(window_universe.sum(axis=1).mean()),
        sub_universe,
        len(analysis_warnings),
        thresholds,
        net=summary["in_sample"]["net"],
    )

    sector_exposure: list[dict] = []
    if "sector" in source.fields:
        sector_exposure = analytics.group_exposure(
            output.positions[active], np.asarray(source.field("sector"))[start:stop][active],
            source.fields["sector"]["labels"], book)

    coverage = (~np.isnan(output.alpha)).sum(axis=1)
    return {
        "expression": expression,
        "settings": settings.model_dump(mode="json"),
        "thresholds": thresholds.model_dump(),
        "panel_version": source.version,
        "instruments": list(source.instruments),
        "warnings": warnings,
        "summary": summary,
        "yearly": yearly,
        "checks": checks,
        "market_beta": analytics.beta_to_market(pnl[active], returns[active], window_universe[active], capital) if active.any() else None,
        "capital": capital,
        "hedge": {
            "mode": settings.hedge,
            "average_size": float(np.abs(output.hedge_position[active]).mean() / book) if active.any() else 0.0,
            "pnl": float(output.hedge_pnl[active].sum()),
            "costs": float(output.hedge_costs[active].sum()),
        },
        "test_start": str(test_start) if test_start is not None else None,
        "first_active": str(dates[np.argmax(active)]) if active.any() else None,
        "costs_bps": {"buy": settings.costs.buy_rate * 1e4, "sell": settings.costs.sell_rate * 1e4},
        "series": {
            "dates": [str(d) for d in dates],
            "cum_pnl_gross": analytics.clean(np.cumsum(pnl) / capital, 5),
            "cum_pnl_net": analytics.clean(np.cumsum(net) / capital, 5),
            "drawdown": analytics.clean((np.cumsum(pnl) - np.maximum.accumulate(np.maximum(np.cumsum(pnl), 0))) / capital, 5),
            "rolling_sharpe": analytics.clean(analytics.rolling_sharpe(pnl), 3),
            "turnover": analytics.clean(pd.Series(traded / book).rolling(21, min_periods=5).mean().to_numpy(), 4),
            "long_count": analytics.clean(pd.Series((output.positions > 0).sum(axis=1)).rolling(21, min_periods=1).mean().to_numpy(), 1),
            "short_count": analytics.clean(pd.Series((output.positions < 0).sum(axis=1)).rolling(21, min_periods=1).mean().to_numpy(), 1),
            "coverage": coverage.tolist(),
            "universe_size": window_universe.sum(axis=1).tolist(),
            "gross": analytics.clean(gross / book, 4),
            "net_exposure": analytics.clean((output.positions.sum(axis=1) + output.hedge_position) / book, 4),
            "max_weight": analytics.clean(largest, 4),
            "top5_weight": analytics.clean(top_five, 4),
        },
        "distribution": analytics.histogram(pnl[active] / capital * 1e4),
        "information_decay": analytics.information_decay(output.weights, returns, active) if len(dates) > 20 else [],
        "quantiles": analytics.quantile_returns(output.alpha, returns, window_universe, active),
        "sector_exposure": sector_exposure,
        "contributors": analytics.stock_contributions(output.stock_pnl, list(source.instruments), capital),
    }


def _sub_universe(settings: SimSettings, alpha: np.ndarray, source) -> dict | None:
    """The next-smaller universe, running the same alpha values through the same pipeline."""
    sizes = source.meta["universes"]
    current = sizes[settings.universe]["average_size"]
    smaller = [(info["average_size"], name) for name, info in sizes.items() if info["average_size"] < current]
    if not smaller:
        return None
    size, name = max(smaller)
    output = simulate_alpha(alpha, name, settings, source)
    active = _active_mask(output)
    test_start = _test_start(output.dates, settings.test_period_months)
    if test_start is not None:
        active = active & (output.dates < test_start)
    return {"name": name, "size": size, "sharpe": sharpe(output.pnl[active])}


def _code_hash() -> str:
    """Stored results shouldn't outlive a change to the code that computed them."""
    h = hashlib.sha256()
    package = Path(__file__).resolve().parents[1]
    for folder in ("expr", "operators", "sim", "features"):
        for path in sorted((package / folder).glob("*.py")):
            h.update(path.read_bytes())
    return h.hexdigest()


_CODE_HASH = _code_hash()


def run_id(expression: str, settings: SimSettings, thresholds: CheckThresholds, version: str) -> str:
    payload = json.dumps(
        [expression.strip(), settings.model_dump(mode="json"), thresholds.model_dump(), version, _CODE_HASH],
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _identifier(expression, settings, thresholds, source, fields_used) -> str:
    # A feature's definition is part of what determines the result, so it's part of the id.
    features = source.features_key(fields_used) if hasattr(source, "features_key") else ""
    return run_id(expression, settings, thresholds, f"{source.version}|{features}" if features else source.version)


def compute(expression: str, settings: SimSettings, thresholds: CheckThresholds, source) -> tuple[dict, SimOutput]:
    """Evaluate and simulate one expression, with nothing read from or written to the run store."""
    if settings.universe not in source.meta["universes"]:
        raise ValueError(f"Unknown universe '{settings.universe}'. Available: {sorted(source.meta['universes'])}")
    analysis = analyze(expression, catalog_for(source))
    universe = np.asarray(source.universe(settings.universe))
    alpha = evaluate(analysis, EvalContext(source, universe, settings.pasteurize))
    output = simulate_alpha(alpha, settings.universe, settings, source)
    warnings = analysis.warnings if settings.unit_handling == "verify" else []
    sub = _sub_universe(settings, alpha, source)
    result = _build_result(expression, settings, thresholds, source, output, warnings, sub)
    result["run_id"] = _identifier(expression, settings, thresholds, source, analysis.fields_used)
    result["cached"] = False
    return result, output


def daily_pnl(output: SimOutput) -> dict[str, np.ndarray]:
    """Daily PnL before and after costs, NaN until the alpha's first position can earn."""
    active = _active_mask(output)
    return {"dates": np.asarray(output.dates), "gross": np.where(active, output.pnl, np.nan),
            "net": np.where(active, output.pnl - output.costs, np.nan)}


def _self_correlation(result: dict, series: dict[str, np.ndarray], thresholds: CheckThresholds) -> None:
    """Fill in the self-correlation check. It depends on the library, so it's never taken from a stored run."""
    from alphasim.alphas import library
    from alphasim.sim.checks import self_correlation_check

    settings = SimSettings(**result["settings"])
    matches = library.matches(series, settings.dataset, result["panel_version"],
                              exclude=library.alpha_id(result["expression"], settings))
    check = self_correlation_check(matches, result["summary"]["in_sample"]["gross"]["sharpe"], thresholds)
    result["checks"] = [check if c["name"] == "Self-correlation" else c for c in result["checks"]]
    result["similar"] = sorted(matches, key=lambda m: -m["correlation"])[:5]


def simulate_with_pnl(expression: str, settings: SimSettings | None = None, thresholds: CheckThresholds | None = None,
                      source=None, store: bool = True) -> tuple[dict, dict[str, np.ndarray]]:
    """simulate(), plus the run's daily PnL as daily_pnl() shapes it."""
    settings = settings or SimSettings()
    thresholds = thresholds or CheckThresholds()
    if source is None:
        from alphasim.features.workspace import load_source

        source = load_source(settings.dataset)
    if settings.universe not in source.meta["universes"]:
        raise ValueError(f"Unknown universe '{settings.universe}'. Available: {sorted(source.meta['universes'])}")

    if store:
        analysis = analyze(expression, catalog_for(source))
        identifier = _identifier(expression, settings, thresholds, source, analysis.fields_used)
        path = runs_dir() / identifier / "result.json"
        series = stored_pnl(identifier)
        if path.exists() and series is not None:
            result = json.loads(path.read_text(encoding="utf-8"))
            result["cached"] = True
            _self_correlation(result, series, thresholds)
            return result, series

    result, output = compute(expression, settings, thresholds, source)
    series = daily_pnl(output)
    if store:
        _save(runs_dir() / result["run_id"], result, output)
    _self_correlation(result, series, thresholds)
    return result, series


def simulate(expression: str, settings: SimSettings | None = None, thresholds: CheckThresholds | None = None,
             source=None, store: bool = True) -> dict:
    """Simulate one expression. Raises ExprErrors for a bad expression, ValueError for bad settings."""
    return simulate_with_pnl(expression, settings, thresholds, source, store)[0]


def _save(folder, result: dict, output: SimOutput) -> None:
    root = folder.parent
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f".{folder.name}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    # Only the stocks a run ever touched are stored, which is a small part of a large panel.
    columns = np.flatnonzero((output.positions != 0).any(axis=0) | (output.trades != 0).any(axis=0)
                             | (output.weights != 0).any(axis=0))
    np.save(tmp / "columns.npy", columns)
    np.save(tmp / "positions.npy", output.positions[:, columns])
    np.save(tmp / "trades.npy", output.trades[:, columns])
    np.save(tmp / "stock_pnl.npy", output.stock_pnl[:, columns])
    np.save(tmp / "weights.npy", output.weights[:, columns])
    series = daily_pnl(output)
    np.save(tmp / "pnl.npy", np.stack([series["gross"], series["net"]]))
    (tmp / "result.json").write_text(json.dumps(result), encoding="utf-8")
    if folder.exists():
        shutil.rmtree(tmp)
    else:
        os.replace(tmp, folder)
    _prune(root)


def stored_pnl(identifier: str) -> dict[str, np.ndarray] | None:
    """A stored run's daily PnL, shaped like daily_pnl(). None for a run stored before this was kept."""
    if not identifier.isalnum():
        return None
    path = runs_dir() / identifier / "pnl.npy"
    if not path.exists():
        return None
    gross, net = np.load(path)
    dates = np.array(load_result(identifier)["series"]["dates"], dtype="datetime64[D]")
    return {"dates": dates, "gross": gross, "net": net}


def _prune(root) -> None:
    """Runs are a cache and can be recomputed, so the oldest are removed past the limit."""
    runs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    if len(runs) <= MAX_STORED_RUNS:
        return
    runs.sort(key=lambda p: p.stat().st_mtime)
    for old in runs[: len(runs) - MAX_STORED_RUNS]:
        shutil.rmtree(old, ignore_errors=True)


# ------------------------------------------------------------------ stored run access


def load_result(identifier: str) -> dict:
    if not identifier.isalnum():
        raise FileNotFoundError(identifier)
    path = runs_dir() / identifier / "result.json"
    if not path.exists():
        raise FileNotFoundError(identifier)
    return json.loads(path.read_text(encoding="utf-8"))


def _columns(identifier: str, result: dict) -> np.ndarray:
    """Which instruments a stored run's arrays cover. Runs stored before compaction cover all of them."""
    path = runs_dir() / identifier / "columns.npy"
    return np.load(path) if path.exists() else np.arange(len(result["instruments"]))


def _prices_for(result: dict, length_dates: list[str], columns: np.ndarray) -> np.ndarray:
    panel = Panel.load(result["settings"]["dataset"], result["panel_version"])
    first = int(np.searchsorted(panel.dates, np.datetime64(length_dates[0], "D")))
    raw = np.asarray(panel.field("close_raw"))[: first + len(length_dates)][:, columns]
    return pd.DataFrame(raw).ffill().to_numpy()[first:]


def ledger(identifier: str, instrument: str | None = None, side: str | None = None, start: str | None = None,
           end: str | None = None) -> pd.DataFrame:
    """Every trade: date, stock, side, value, shares at the as-traded price, cost, and resulting position."""
    result = load_result(identifier)
    folder = runs_dir() / identifier
    trades = np.load(folder / "trades.npy", mmap_mode="r")
    positions = np.load(folder / "positions.npy", mmap_mode="r")
    weights = np.load(folder / "weights.npy", mmap_mode="r")
    dates = result["series"]["dates"]
    columns = _columns(identifier, result)
    instruments = np.asarray(result["instruments"])[columns]
    prices = _prices_for(result, dates, columns)
    costs = result["costs_bps"]

    t_index, j_index = np.nonzero(np.abs(trades) >= MIN_TRADE_INR)
    frame = pd.DataFrame({
        "date": np.asarray(dates)[t_index],
        "instrument": instruments[j_index],
        "value": np.asarray(trades)[t_index, j_index],
        "target_weight": np.asarray(weights)[t_index, j_index],
        "position": np.asarray(positions)[t_index, j_index],
        "price": prices[t_index, j_index],
    })
    frame["side"] = np.where(frame["value"] > 0, "BUY", "SELL")
    frame["shares"] = frame["value"] / frame["price"]
    frame["cost"] = frame["value"].abs() * np.where(frame["value"] > 0, costs["buy"], costs["sell"]) / 1e4
    if instrument:
        frame = frame[frame["instrument"] == instrument]
    if side:
        frame = frame[frame["side"] == side.upper()]
    if start:
        frame = frame[frame["date"] >= start]
    if end:
        frame = frame[frame["date"] <= end]
    return frame[["date", "instrument", "side", "shares", "price", "value", "cost", "target_weight", "position"]]


def stock_detail(identifier: str, instrument: str) -> dict:
    result = load_result(identifier)
    if instrument not in result["instruments"]:
        raise KeyError(instrument)
    index = result["instruments"].index(instrument)
    folder = runs_dir() / identifier
    dates = result["series"]["dates"]
    book = result["settings"]["booksize"]
    capital = result.get("capital", book / 2)
    columns = _columns(identifier, result)
    prices = _prices_for(result, dates, np.array([index]))[:, 0]
    where = np.flatnonzero(columns == index)
    if len(where):
        j = int(where[0])
        positions = np.load(folder / "positions.npy", mmap_mode="r")[:, j]
        stock_pnl = np.load(folder / "stock_pnl.npy", mmap_mode="r")[:, j]
        trades = np.load(folder / "trades.npy", mmap_mode="r")[:, j]
    else:  # In the dataset, but this run never held or traded it.
        positions = stock_pnl = trades = np.zeros(len(dates))
    return {
        "instrument": instrument,
        "dates": dates,
        "position_weight": analytics.clean(np.asarray(positions) / book, 5),
        "cum_pnl": analytics.clean(np.cumsum(stock_pnl) / capital, 5),
        "price": analytics.clean(prices, 2),
        "total_pnl": float(np.sum(stock_pnl)),
        "trade_count": int((np.abs(trades) >= MIN_TRADE_INR).sum()),
        "traded_value": float(np.abs(trades).sum()),
    }


def recent_runs(limit: int = 30) -> list[dict]:
    root = runs_dir()
    if not root.exists():
        return []
    folders = sorted((p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
                     key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for folder in folders[:limit]:
        try:
            r = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        gross = r["summary"]["in_sample"]["gross"]
        out.append({"run_id": folder.name, "expression": r["expression"], "universe": r["settings"]["universe"],
                    "sharpe": gross["sharpe"], "fitness": gross["fitness"], "turnover": gross["turnover"],
                    "settings": r["settings"]})
    return out
