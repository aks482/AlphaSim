"""Series and tables behind the result plots, computed only from the simulated window."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphasim.operators.kernels import cs_rank
from alphasim.sim.kernels import row_correlation
from alphasim.sim.metrics import TRADING_DAYS

ROLLING_WINDOW = 126
IC_HORIZONS = 10
QUANTILES = 5


def clean(values, digits: int = 6) -> list:
    """Compact, JSON-safe numbers."""
    return [None if v is None or not np.isfinite(v) else round(float(v), digits) for v in values]


def _row_nanmean(values: np.ndarray) -> np.ndarray:
    """Mean across stocks on each date, NaN for a date with no values."""
    valid = ~np.isnan(values)
    count = valid.sum(axis=1)
    total = np.where(valid, values, 0.0).sum(axis=1)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


def rolling_sharpe(pnl: np.ndarray, window: int = ROLLING_WINDOW) -> np.ndarray:
    series = pd.Series(pnl)
    rolling = series.rolling(window, min_periods=window)
    with np.errstate(all="ignore"):
        return (rolling.mean() / rolling.std() * np.sqrt(TRADING_DAYS)).to_numpy()


def information_decay(weights: np.ndarray, returns: np.ndarray, active: np.ndarray) -> list[dict]:
    """Rank correlation of today's position with the return h sessions ahead.

    h=1 is the return the position actually earns. A fast fall after h=1 means a fast signal.
    """
    signal = cs_rank(np.where(weights != 0, weights, np.nan))
    ranked = cs_rank(returns)
    out = []
    for h in range(1, IC_HORIZONS + 1):
        ic = row_correlation(signal[:-h], ranked[h:])
        ok = active[:-h] & ~np.isnan(ic)
        out.append({"horizon": h, "ic": round(float(ic[ok].mean()), 5) if ok.any() else None})
    return out


def quantile_returns(alpha: np.ndarray, returns: np.ndarray, universe: np.ndarray, active: np.ndarray) -> list[dict]:
    """Next-day return of each alpha quintile, relative to the universe, annualized.

    Uses raw alpha before neutralization. Measuring against the universe removes the
    market's own return, and most of the survivorship bias with it.
    """
    ranks = cs_rank(np.where(universe, alpha, np.nan))
    next_returns = np.full(returns.shape, np.nan)
    next_returns[:-1] = returns[1:]
    next_returns = np.where(~np.isnan(ranks), next_returns, np.nan)
    excess = next_returns - _row_nanmean(next_returns)[:, None]
    out = []
    for q in range(QUANTILES):
        low, high = q / QUANTILES, (q + 1) / QUANTILES
        mask = (ranks >= low) & (ranks <= high if q == QUANTILES - 1 else ranks < high)
        values = excess[active][mask[active]]
        values = values[~np.isnan(values)]
        out.append({"quantile": q + 1, "annual_excess_return": round(float(values.mean()) * TRADING_DAYS, 5) if len(values) else None})
    return out


def histogram(values: np.ndarray, bins: int = 60) -> dict:
    if len(values) == 0:
        return {"edges": [], "counts": []}
    low, high = np.percentile(values, [0.5, 99.5])
    if low == high:
        low, high = low - 1, high + 1
    counts, edges = np.histogram(np.clip(values, low, high), bins=bins, range=(low, high))
    return {"edges": clean(edges, 3), "counts": counts.tolist()}


def group_exposure(positions: np.ndarray, group_codes: np.ndarray, labels: list[str], book: float) -> list[dict]:
    """Average net and gross exposure by group, as a share of the book."""
    rows = []
    for code, label in enumerate(labels):
        mask = group_codes == code
        if not mask.any():
            continue
        selected = np.where(mask, positions, 0.0)
        rows.append({
            "group": label,
            "net": round(float(selected.sum(axis=1).mean()) / book, 5),
            "gross": round(float(np.abs(selected).sum(axis=1).mean()) / book, 5),
        })
    return sorted(rows, key=lambda r: -r["gross"])


def stock_contributions(stock_pnl: np.ndarray, instruments: list[str], capital: float, count: int = 10) -> dict:
    totals = stock_pnl.sum(axis=0)
    order = np.argsort(totals)
    row = lambda j: {"instrument": instruments[j], "pnl": round(float(totals[j]), 0), "pnl_on_capital": round(float(totals[j]) / capital, 4)}
    return {
        "top": [row(j) for j in order[::-1][:count] if totals[j] > 0],
        "bottom": [row(j) for j in order[:count] if totals[j] < 0],
    }


def beta_to_market(pnl: np.ndarray, returns: np.ndarray, universe: np.ndarray, capital: float) -> float | None:
    """Beta of daily PnL on the universe's equal-weighted return. Near 0 for a market-neutral book."""
    market = _row_nanmean(np.where(universe, returns, np.nan))
    ok = ~np.isnan(market)
    if ok.sum() < 20:
        return None
    variance = np.var(market[ok], ddof=1)
    if variance <= 0:
        return None
    return round(float(np.cov(pnl[ok] / capital, market[ok], ddof=1)[0, 1] / variance), 4)
