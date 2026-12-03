"""Performance metrics. All use a constant book: daily PnL isn't reinvested.

    sharpe    mean(daily PnL) / std(daily PnL) * sqrt(252)
    returns   annualized PnL / capital
    turnover  mean(daily traded value) / book
    fitness   sharpe * sqrt(|returns| / max(turnover, 12.5%))
    drawdown  largest peak-to-trough fall in cumulative PnL / capital
    margin    total PnL / total traded value, in basis points
    t_stat    mean(daily PnL) / its standard error, which equals sharpe * sqrt(years)

Capital is the larger side of the book: half of it when long and short are equal (as BRAIN
reports returns), all of it when the book is long only.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

TRADING_DAYS = 252
MIN_FITNESS_TURNOVER = 0.125
EULER_GAMMA = 0.5772156649015329


def sharpe(pnl: np.ndarray) -> float:
    if len(pnl) < 2:
        return 0.0
    deviation = float(np.std(pnl, ddof=1))
    if deviation <= 1e-12 * max(1.0, float(np.abs(pnl).max())):
        return 0.0
    return float(np.mean(pnl) / deviation * math.sqrt(TRADING_DAYS))


def fitness(sharpe_value: float, returns: float, turnover: float) -> float:
    return sharpe_value * math.sqrt(abs(returns) / max(turnover, MIN_FITNESS_TURNOVER))


def max_drawdown(pnl: np.ndarray) -> float:
    """Largest fall in cumulative PnL, as a positive INR amount."""
    if len(pnl) == 0:
        return 0.0
    cumulative = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.maximum(cumulative, 0.0))
    return float((peak - cumulative).max())


def capital_share(weights: np.ndarray) -> float:
    """The larger side's share of the book, averaged over days with positions: 0.5 to 1."""
    long_side = np.where(weights > 0, weights, 0.0).sum(axis=1)
    short_side = -np.where(weights < 0, weights, 0.0).sum(axis=1)
    gross = long_side + short_side
    held = gross > 0
    if not held.any():
        return 0.5
    return float((np.maximum(long_side, short_side)[held] / gross[held]).mean())


def expected_max_sharpe(trials: int, days: int) -> float:
    """The best annualized Sharpe to expect from `trials` alphas that have no edge at all.

    With no edge, a Sharpe estimate is roughly normal with standard error sqrt(252 / days).
    The expected maximum of N such draws uses the extreme-value approximation from the
    deflated Sharpe ratio (Bailey and Lopez de Prado, 2014). Trials are treated as
    independent, so for a batch of similar alphas the bar is somewhat too high.
    """
    if trials < 2 or days < 2:
        return 0.0
    error = math.sqrt(TRADING_DAYS / days)
    normal = NormalDist()
    return error * ((1 - EULER_GAMMA) * normal.inv_cdf(1 - 1 / trials)
                    + EULER_GAMMA * normal.inv_cdf(1 - 1 / (trials * math.e)))


def summarize(pnl: np.ndarray, traded: np.ndarray, longs: np.ndarray, shorts: np.ndarray, book: float,
              capital: float | None = None) -> dict:
    days = len(pnl)
    if days == 0:
        return {"days": 0, "sharpe": 0.0, "returns": 0.0, "turnover": 0.0, "fitness": 0.0, "drawdown": 0.0,
                "margin_bps": 0.0, "pnl": 0.0, "long_count": 0.0, "short_count": 0.0, "win_rate": 0.0, "t_stat": 0.0}
    capital = book / 2.0 if capital is None else capital
    s = sharpe(pnl)
    annual_returns = float(np.mean(pnl)) * TRADING_DAYS / capital
    turnover = float(np.mean(traded)) / book
    total_traded = float(np.sum(traded))
    return {
        "days": days,
        "sharpe": s,
        "returns": annual_returns,
        "turnover": turnover,
        "fitness": fitness(s, annual_returns, turnover),
        "drawdown": max_drawdown(pnl) / capital,
        "margin_bps": float(np.sum(pnl)) / total_traded * 1e4 if total_traded > 0 else 0.0,
        "pnl": float(np.sum(pnl)),
        "long_count": float(np.mean(longs)),
        "short_count": float(np.mean(shorts)),
        "win_rate": float(np.mean(pnl > 0)),
        "t_stat": s * math.sqrt(days / TRADING_DAYS),
    }
