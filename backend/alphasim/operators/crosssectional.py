"""Cross-sectional operators: each date is computed across stocks, ignoring NaNs."""

from __future__ import annotations

import numpy as np

from alphasim.operators import kernels as k
from alphasim.operators.registry import op
from alphasim.operators.timeseries import _inverse_cdf

CAT = "cross_sectional"


def _row_mean_std(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = ~np.isnan(x)
    count = valid.sum(axis=1, keepdims=True)
    total = np.where(valid, x, 0.0).sum(axis=1, keepdims=True)
    mean = np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)
    squares = np.where(valid, (x - mean) ** 2, 0.0).sum(axis=1, keepdims=True)
    std = np.sqrt(np.divide(squares, count - 1, out=np.full(squares.shape, np.nan), where=count > 1))
    return mean, np.where(std > 1e-12 * np.maximum(1.0, np.abs(mean)), std, np.nan)


@op("rank", "x, rate:int=2", CAT, "Rank across stocks: 0 lowest, 1 highest, ties averaged. rate is accepted for compatibility and has no effect.", "rank(returns)")
def rank(x, rate=2):
    return k.cs_rank(x)


@op("zscore", "x", CAT, "(x - mean) / sample standard deviation across stocks.", "zscore(returns)")
def zscore(x):
    mean, std = _row_mean_std(x)
    return (x - mean) / std


@op("scale", "x, scale:number=1, longscale:number=0, shortscale:number=0", CAT,
    "Scale so that sum|x| = scale. If longscale or shortscale is set, longs and shorts scale separately to those totals.",
    "scale(returns, longscale=1, shortscale=1)")
def scale_(x, scale=1.0, longscale=0.0, shortscale=0.0):
    if longscale or shortscale:
        longs = np.where(x > 0, x, 0.0).sum(axis=1, keepdims=True)
        shorts = np.where(x < 0, -x, 0.0).sum(axis=1, keepdims=True)
        up = np.divide(longscale, longs, out=np.zeros(longs.shape), where=longs > 0)
        down = np.divide(shortscale, shorts, out=np.zeros(shorts.shape), where=shorts > 0)
        return np.where(x > 0, x * up, x * down)
    total = np.abs(np.where(np.isnan(x), 0.0, x)).sum(axis=1, keepdims=True)
    return x * np.divide(scale, total, out=np.full(total.shape, np.nan), where=total > 0)


@op("normalize", "x, useStd:bool=false, limit:number=0", CAT, "x minus its mean across stocks. useStd=true also divides by the standard deviation. limit > 0 clips the result to +/-limit.", "normalize(returns, useStd=true, limit=3)")
def normalize(x, useStd=False, limit=0.0):
    mean, std = _row_mean_std(x)
    out = (x - mean) / std if useStd else x - mean
    return np.clip(out, -limit, limit) if limit > 0 else out


@op("quantile", "x, driver:string=gaussian, sigma:number=1", CAT, "Rank passed through an inverse distribution (gaussian, uniform or cauchy), times sigma. Extreme ranks are kept finite.", "quantile(returns)")
def quantile(x, driver="gaussian", sigma=1.0):
    r = k.cs_rank(x)
    count = (~np.isnan(x)).sum(axis=1, keepdims=True).astype(np.float64)
    margin = np.divide(1.0, 2 * count, out=np.full(count.shape, np.nan), where=count > 0)
    return _inverse_cdf(margin + r * (1 - 2 * margin), driver) * sigma


@op("winsorize", "x, std:number=4", CAT, "Clip to mean +/- std standard deviations across stocks.", "winsorize(returns, std=3)", unit="same")
def winsorize(x, std=4.0):
    mean, deviation = _row_mean_std(x)
    return np.where(np.isnan(deviation), x, np.clip(x, mean - std * deviation, mean + std * deviation))


@op("truncate", "x, maxPercent:number=0.01", CAT, "Cap each stock's share of sum|x| at maxPercent (0.01 is 1%).", "truncate(rank(returns) - 0.5, maxPercent=0.08)", unit="same")
def truncate(x, maxPercent=0.01):
    if not 0 < maxPercent <= 1:
        raise ValueError("maxPercent must be between 0 and 1")
    return k.cs_truncate(x, maxPercent)


@op("regression_neut", "y, x", CAT, "Residual of a daily regression of y on x across stocks: y with x's effect removed.", "regression_neut(returns, log(cap))", unit="same")
def regression_neut(y, x):
    return k.cs_regression(y, x, True)


@op("regression_proj", "y, x", CAT, "Fitted value of a daily regression of y on x across stocks.", "regression_proj(returns, log(cap))", unit="same")
def regression_proj(y, x):
    return k.cs_regression(y, x, False)


@op("vector_neut", "x, y", CAT, "x minus its projection onto y across stocks, with no intercept.", "vector_neut(returns, ts_mean(returns, 20))", unit="same")
def vector_neut(x, y):
    return k.cs_vector_projection(x, y, True)


@op("vector_proj", "x, y", CAT, "x's projection onto y across stocks, with no intercept.", "vector_proj(returns, ts_mean(returns, 20))", unit="same")
def vector_proj(x, y):
    return k.cs_vector_projection(x, y, False)


@op("one_side", "x, side:string=long", CAT, "Keep one side: side=long sets negative values to 0, and side=short sets positive values to 0.", "one_side(rank(returns) - 0.5, side='long')", unit="same")
def one_side(x, side="long"):
    if side == "long":
        return np.where(x < 0, 0.0, x)
    if side == "short":
        return np.where(x > 0, 0.0, x)
    raise ValueError("side must be 'long' or 'short'")


# ------------------------------------------------------------ M4 additions


@op("multi_regression", "y, x, *more", CAT, "Residual of a daily regression of y on an intercept and every x across stocks.", "multi_regression(returns, log(cap), ts_mean(returns, 20))", unit="same")
def multi_regression(y, x, *more):
    xs = np.stack([x, *more])
    return k.cs_multi_regression(y, xs, np.zeros(y.shape), True)


@op("rank_by_side", "x, rate:int=2, scale:number=1", CAT, "Ranks positive and negative values separately: positives to (0, scale], negatives to [-scale, 0), larger magnitude further from 0. Zero stays 0.", "rank_by_side(returns)")
def rank_by_side(x, rate=2, scale=1.0):
    positive = np.where(x > 0, x, np.nan)
    negative = np.where(x < 0, -x, np.nan)
    count_pos = (~np.isnan(positive)).sum(axis=1, keepdims=True)
    count_neg = (~np.isnan(negative)).sum(axis=1, keepdims=True)
    # Rank 0..1 within each side, then shift so the smallest magnitude is above 0.
    up = (k.cs_rank(positive) * (count_pos - 1) + 1) / np.maximum(count_pos, 1)
    down = (k.cs_rank(negative) * (count_neg - 1) + 1) / np.maximum(count_neg, 1)
    out = np.where(x > 0, up, np.where(x < 0, -down, np.where(x == 0, 0.0, np.nan)))
    return out * scale


@op("generalized_rank", "x, m:number=1", CAT, "Mean over other stocks of sign(x - other) |x - other|^m. m=0 gives a centred rank; m=1 gives x minus the mean. Slow: compares every pair of stocks each day.", "generalized_rank(returns, m=0.5)")
def generalized_rank(x, m=1.0):
    if m < 0:
        raise ValueError("m can't be negative")
    return k.cs_generalized_rank(x, m)


@op("scale_down", "x, constant:number=0", CAT, "Scale each day to 0..1: (x - min) / (max - min) across stocks, minus constant.", "scale_down(returns)")
def scale_down(x, constant=0.0):
    with np.errstate(all="ignore"):
        low = np.nanmin(np.where(np.isnan(x).all(axis=1, keepdims=True), 0.0, x), axis=1, keepdims=True)
        high = np.nanmax(np.where(np.isnan(x).all(axis=1, keepdims=True), 0.0, x), axis=1, keepdims=True)
    return (x - low) / np.where(high > low, high - low, np.nan) - constant


@op("rank_gmean_amean_diff", "x, y, *more", CAT, "Geometric mean minus arithmetic mean of each input's cross-sectional rank; 0 when the ranks agree.", "rank_gmean_amean_diff(returns, volume)")
def rank_gmean_amean_diff(x, y, *more):
    stack = np.stack([k.cs_rank(v) for v in (x, y, *more)])
    with np.errstate(divide="ignore", invalid="ignore"):
        gmean = np.exp(np.log(stack).mean(axis=0))
    return gmean - stack.mean(axis=0)
