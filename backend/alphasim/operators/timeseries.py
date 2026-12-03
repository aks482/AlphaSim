"""Time-series operators. Windows are in sessions, include today and only look backward.

NaNs inside a window are ignored. Most results need at least half the window to be valid.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from alphasim.operators import kernels as k
from alphasim.operators import kernels as k_  # For functions whose parameters are named k.
from alphasim.operators.kernels import backfill as _backfill
from alphasim.operators.registry import op

CAT = "time_series"


def half(d: int, floor: int = 1) -> int:
    """Minimum valid values for a window of d."""
    return max((d + 1) // 2, floor)


def _shift(x: np.ndarray, d: int) -> np.ndarray:
    out = np.full(x.shape, np.nan)
    if d < len(x):
        out[d:] = x[: len(x) - d]
    return out


@op("ts_mean", "x, d:window", CAT, "Average over the last d sessions.", "ts_mean(close, 20)", unit="same")
def ts_mean(x, d):
    return k.rolling_stat(x, d, half(d), k.MEAN)


@op("ts_sum", "x, d:window", CAT, "Sum over the last d sessions. Missing values are skipped, not counted as 0.", "ts_sum(returns, 5)", unit="same")
def ts_sum(x, d):
    return k.rolling_stat(x, d, half(d), k.SUM)


@op("ts_std_dev", "x, d:window", CAT, "Sample standard deviation over the last d sessions.", "ts_std_dev(returns, 20)", unit="same")
def ts_std_dev(x, d):
    return k.rolling_stat(x, d, half(d, 2), k.STD)


@op("ts_min", "x, d:window", CAT, "Lowest value over the last d sessions.", "ts_min(low, 20)", unit="same")
def ts_min(x, d):
    return k.rolling_stat(x, d, half(d), k.MIN)


@op("ts_max", "x, d:window", CAT, "Highest value over the last d sessions.", "ts_max(high, 20)", unit="same")
def ts_max(x, d):
    return k.rolling_stat(x, d, half(d), k.MAX)


@op("ts_median", "x, d:window", CAT, "Median over the last d sessions.", "ts_median(volume, 20)", unit="same")
def ts_median(x, d):
    return k.rolling_stat(x, d, half(d), k.MEDIAN)


@op("ts_product", "x, d:window", CAT, "Product over the last d sessions.", "ts_product(1 + returns, 5)")
def ts_product(x, d):
    return k.rolling_stat(x, d, half(d), k.PRODUCT)


@op("ts_skewness", "x, d:window", CAT, "Sample skewness over the last d sessions.", "ts_skewness(returns, 60)")
def ts_skewness(x, d):
    return k.rolling_stat(x, d, half(d, 3), k.SKEW)


@op("ts_kurtosis", "x, d:window", CAT, "Excess kurtosis over the last d sessions.", "ts_kurtosis(returns, 60)")
def ts_kurtosis(x, d):
    return k.rolling_stat(x, d, half(d, 4), k.KURT)


@op("ts_count_nans", "x, d:window", CAT, "Number of NaN values in the last d sessions.", "ts_count_nans(volume, 20)")
def ts_count_nans(x, d):
    valid = k.rolling_stat(x, d, 0, k.COUNT)
    window = np.minimum(np.arange(1, len(x) + 1), d)[:, None]
    return window - valid


@op("ts_delay", "x, d:window", CAT, "The value d sessions ago.", "ts_delay(close, 5)", unit="same")
def ts_delay(x, d):
    return _shift(x, d)


@op("ts_delta", "x, d:window", CAT, "Today's value minus the value d sessions ago.", "ts_delta(close, 5)", unit="same")
def ts_delta(x, d):
    return x - _shift(x, d)


@op("ts_return", "x, d:window, mode:int=1", CAT, "Change over d sessions. mode=1 gives x / past - 1, and mode=2 gives log(x / past).", "ts_return(close, 20)")
def ts_return(x, d, mode=1):
    ratio = x / _shift(x, d)
    if mode == 1:
        return ratio - 1.0
    if mode == 2:
        return np.where(ratio > 0, np.log(np.where(ratio > 0, ratio, np.nan)), np.nan)
    raise ValueError("ts_return mode must be 1 or 2")


@op("ts_av_diff", "x, d:window", CAT, "Today's value minus its d-session average.", "ts_av_diff(close, 20)", unit="same")
def ts_av_diff(x, d):
    return x - ts_mean(x, d)


@op("ts_zscore", "x, d:window", CAT, "(x - d-session mean) / d-session standard deviation.", "ts_zscore(close, 60)")
def ts_zscore(x, d):
    return (x - ts_mean(x, d)) / ts_std_dev(x, d)


@op("ts_ir", "x, d:window", CAT, "d-session mean divided by d-session standard deviation.", "ts_ir(returns, 60)")
def ts_ir(x, d):
    return ts_mean(x, d) / ts_std_dev(x, d)


@op("ts_scale", "x, d:window, constant:number=0", CAT, "Today's position in the d-session range, 0 at the low and 1 at the high, plus constant.", "ts_scale(close, 60)")
def ts_scale(x, d, constant=0.0):
    low = ts_min(x, d)
    return (x - low) / (ts_max(x, d) - low) + constant


@op("ts_rank", "x, d:window, constant:number=0", CAT, "Today's rank within the last d sessions, 0 lowest to 1 highest, plus constant. NaN if today is NaN.", "ts_rank(close, 20)")
def ts_rank(x, d, constant=0.0):
    return k.rolling_rank(x, d, half(d, 2)) + constant


def _inverse_cdf(probability: np.ndarray, driver: str) -> np.ndarray:
    drivers = {"gaussian": stats.norm.ppf, "uniform": lambda p: p, "cauchy": stats.cauchy.ppf}
    if driver not in drivers:
        raise ValueError(f"Unknown driver '{driver}'. Use gaussian, uniform or cauchy.")
    return drivers[driver](probability)


@op("ts_quantile", "x, d:window, driver:string=gaussian", CAT, "ts_rank passed through an inverse distribution: gaussian, uniform or cauchy. Extreme ranks are kept finite.", "ts_quantile(returns, 60)")
def ts_quantile(x, d, driver="gaussian"):
    rank = k.rolling_rank(x, d, half(d, 2))
    margin = 1.0 / (2 * d)
    return _inverse_cdf(margin + rank * (1 - 2 * margin), driver)


@op("ts_arg_max", "x, d:window", CAT, "Sessions since the d-session high: 0 means today.", "ts_arg_max(close, 60)")
def ts_arg_max(x, d):
    return k.rolling_arg(x, d, half(d), True)


@op("ts_arg_min", "x, d:window", CAT, "Sessions since the d-session low: 0 means today.", "ts_arg_min(close, 60)")
def ts_arg_min(x, d):
    return k.rolling_arg(x, d, half(d), False)


@op("ts_decay_linear", "x, d:window", CAT, "Weighted average with weights d, d-1, ... 1, heaviest on today.", "ts_decay_linear(returns, 10)", unit="same")
def ts_decay_linear(x, d):
    return k.rolling_weighted(x, d, half(d), 1.0, True)


@op("ts_decay_exp_window", "x, d:window, factor:number=0.5", CAT, "Weighted average over d sessions with weights 1, factor, factor^2, ...", "ts_decay_exp_window(returns, 10, factor=0.7)", unit="same")
def ts_decay_exp_window(x, d, factor=0.5):
    if not 0 < factor < 1:
        raise ValueError("factor must be between 0 and 1")
    return k.rolling_weighted(x, d, half(d), factor, False)


@op("ts_backfill", "x, d:window, k:int=1", CAT, "Today's value, or if NaN, the k-th most recent valid value within d sessions.", "ts_backfill(eps_surprise_pct, 120)", unit="same")
def ts_backfill(x, d, k=1):
    if k < 1:
        raise ValueError("k must be at least 1")
    return _backfill(x, d, k)


@op("ts_corr", "x, y, d:window", CAT, "Correlation of x and y over the last d sessions.", "ts_corr(close, volume, 20)")
def ts_corr(x, y, d):
    return k.rolling_pair(y, x, d, half(d, 2), 0)


@op("ts_covariance", "y, x, d:window", CAT, "Sample covariance of y and x over the last d sessions.", "ts_covariance(returns, volume, 20)")
def ts_covariance(y, x, d):
    return k.rolling_pair(y, x, d, half(d, 2), 1)


_REGRESSION_OUTPUT = {0: 2, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: 10, 9: 11}


@op("ts_regression", "y, x, d:window, lag:int=0, rettype:int=0", CAT,
    "Regress y on x (lagged by lag sessions) over d sessions. rettype: 0 residual, 1 intercept, 2 slope, 3 fitted, 4 SSE, 5 SST, 6 R-squared, 7 MSE, 8 slope std error, 9 intercept std error.",
    "ts_regression(returns, ts_delay(returns, 1), 60, rettype=2)")
def ts_regression(y, x, d, lag=0, rettype=0):
    if rettype not in _REGRESSION_OUTPUT:
        raise ValueError("rettype must be between 0 and 9")
    if lag < 0:
        raise ValueError("lag can't be negative: that would use future data")
    return k.rolling_pair(y, _shift(x, lag) if lag else x, d, half(d, 3), _REGRESSION_OUTPUT[rettype])


@op("hump", "x, hump:number=0.01", CAT, "Reduces turnover: holds yesterday's value until today's differs by more than hump * sum|x| across stocks, then moves by that limit.", "hump(rank(returns), hump=0.001)", unit="same")
def hump_(x, hump=0.01):
    return k.hump(x, hump)


@op("days_from_last_change", "x", CAT, "Sessions since x last changed value.", "days_from_last_change(eps_reported)")
def days_from_last_change(x):
    return k.days_since_change(x)


@op("last_diff_value", "x, d:window", CAT, "The most recent value within d sessions that differs from today's.", "last_diff_value(eps_reported, 200)", unit="same")
def last_diff_value(x, d):
    return k.last_different(x, d)


# ------------------------------------------------------------ M4 additions


@op("ts_moment", "x, d:window, k:int=2", CAT, "k-th central moment over the last d sessions: mean((x - mean)^k).", "ts_moment(returns, 60, k=3)")
def ts_moment(x, d, k=2):
    if k < 1:
        raise ValueError("k must be at least 1")
    return k_.rolling_moment(x, d, half(d, 2), k)


@op("ts_entropy", "x, d:window, buckets:int=10", CAT, "Entropy of the last d values sorted into equal-width buckets: low means concentrated, high means spread out.", "ts_entropy(returns, 60)")
def ts_entropy(x, d, buckets=10):
    if buckets < 2:
        raise ValueError("buckets must be at least 2")
    return k_.rolling_entropy(x, d, half(d, 2), buckets)


@op("ts_percentage", "x, d:window, percentage:number=0.5", CAT, "The given quantile of the last d values: 0.5 is the median, 0.9 the 90th percentile.", "ts_percentage(close, 60, percentage=0.9)", unit="same")
def ts_percentage(x, d, percentage=0.5):
    if not 0 <= percentage <= 1:
        raise ValueError("percentage must be between 0 and 1")
    return k_.rolling_quantile(x, d, half(d), percentage)


@op("ts_weighted_delay", "x, k:number=0.5", CAT, "k x today plus (1 - k) x yesterday: a softer ts_delay(x, 1).", "ts_weighted_delay(close, k=0.3)", unit="same")
def ts_weighted_delay(x, k=0.5):
    if not 0 <= k <= 1:
        raise ValueError("k must be between 0 and 1")
    return k * x + (1 - k) * _shift(x, 1)


@op("ts_step", "k:number=1", CAT, "A counter: k on the first session of the data, 2k on the second, and so on.", "ts_step(1)", needs_context=True)
def ts_step(k=1.0, context=None):
    T, N = context.shape
    return np.tile((np.arange(1, T + 1, dtype=np.float64) * k)[:, None], (1, N))


@op("ts_theilsen", "y, x, d:window", CAT, "Theil-Sen slope of y on x over the last d sessions: the median slope between every pair of points, robust to outliers. d is at most 120. Slow: several seconds on large universes.", "ts_theilsen(returns, ts_delay(returns, 1), 20)", unit="divide")
def ts_theilsen(y, x, d):
    if d > 120:
        raise ValueError("ts_theilsen supports d up to 120: it compares every pair of points")
    return k_.rolling_theilsen(y, x, d, half(d, 3))


@op("ts_poly_regression", "y, x, d:window, k:int=1", CAT, "Today's residual of y from a degree-k polynomial in x fitted over the last d sessions.", "ts_poly_regression(returns, ts_delay(returns, 1), 60, k=2)", unit="same")
def ts_poly_regression(y, x, d, k=1):
    if not 1 <= k <= 5:
        raise ValueError("k must be between 1 and 5")
    return k_.rolling_poly_residual(y, x, d, max(half(d), k + 2), k)


@op("ts_partial_corr", "x, y, z, d:window", CAT, "Correlation of x and y over d sessions after removing the effect of z.", "ts_partial_corr(returns, volume, ts_delay(returns, 1), 60)")
def ts_partial_corr(x, y, z, d):
    rxy, rxz, ryz = ts_corr(x, y, d), ts_corr(x, z, d), ts_corr(y, z, d)
    denominator = np.sqrt((1 - rxz**2) * (1 - ryz**2))
    return (rxy - rxz * ryz) / np.where(denominator > 1e-12, denominator, np.nan)


@op("ts_triple_corr", "x, y, z, d:window", CAT, "Mean of the product of x, y and z standardized over the last d sessions.", "ts_triple_corr(returns, volume, close, 60)")
def ts_triple_corr(x, y, z, d):
    return k_.rolling_triple_corr(x, y, z, d, half(d, 3))


@op("ts_co_skewness", "y, x, d:window", CAT, "Co-skewness: mean of (y - mean y)(x - mean x)^2 / (std y std x^2) over d sessions.", "ts_co_skewness(returns, ts_delay(returns, 1), 60)")
def ts_co_skewness(y, x, d):
    return k_.rolling_comoment(y, x, d, half(d, 3), 2)


@op("ts_co_kurtosis", "y, x, d:window", CAT, "Co-kurtosis: mean of (y - mean y)(x - mean x)^3 / (std y std x^3) over d sessions.", "ts_co_kurtosis(returns, ts_delay(returns, 1), 60)")
def ts_co_kurtosis(y, x, d):
    return k_.rolling_comoment(y, x, d, half(d, 4), 3)


@op("ts_max_diff", "x, d:window", CAT, "x minus its d-session high.", "ts_max_diff(close, 20)", unit="same")
def ts_max_diff(x, d):
    return x - ts_max(x, d)


@op("ts_min_diff", "x, d:window", CAT, "x minus its d-session low.", "ts_min_diff(close, 20)", unit="same")
def ts_min_diff(x, d):
    return x - ts_min(x, d)


@op("ts_min_max_diff", "x, d:window, f:number=0.5", CAT, "x - f (d-session low + d-session high). With f=0.5, distance from the middle of the range.", "ts_min_max_diff(close, 20)", unit="same")
def ts_min_max_diff(x, d, f=0.5):
    return x - f * (ts_min(x, d) + ts_max(x, d))


@op("ts_min_max_cps", "x, d:window, f:number=2", CAT, "(d-session low + d-session high) - f x.", "ts_min_max_cps(close, 20)", unit="same")
def ts_min_max_cps(x, d, f=2.0):
    return ts_min(x, d) + ts_max(x, d) - f * x


def _gmean_amean_diff(ranks: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(ranks)
    with np.errstate(divide="ignore", invalid="ignore"):
        gmean = np.exp(np.log(stack).mean(axis=0))
    return gmean - stack.mean(axis=0)


@op("ts_rank_gmean_amean_diff", "x, y, d:window, *more", CAT, "Geometric mean minus arithmetic mean of each input's ts_rank over d sessions; 0 when the ranks agree. Further inputs go after d.", "ts_rank_gmean_amean_diff(close, volume, 20)")
def ts_rank_gmean_amean_diff(x, y, d, *more):
    return _gmean_amean_diff([ts_rank(v, d) for v in (x, y, *more)])


@op("ts_vector_neut", "x, y, d:window", CAT, "x minus its projection onto y (no intercept) fitted over the last d sessions.", "ts_vector_neut(returns, ts_delay(returns, 1), 60)", unit="same")
def ts_vector_neut(x, y, d):
    return x - ts_vector_proj(x, y, d)


@op("ts_vector_proj", "x, y, d:window", CAT, "Projection of x onto y (no intercept) fitted over the last d sessions: beta x y with beta = sum(xy) / sum(yy).", "ts_vector_proj(returns, ts_delay(returns, 1), 60)", unit="same")
def ts_vector_proj(x, y, d):
    xy = x * y
    yy = np.where(np.isnan(xy), np.nan, y * y)
    syy = k_.rolling_stat(yy, d, half(d), k_.SUM)
    beta = k_.rolling_stat(xy, d, half(d), k_.SUM) / np.where(syy > 0, syy, np.nan)
    return beta * y


@op("kth_element", "x, d:window, k:int=1", CAT, "The k-th most recent valid value within d sessions, counting today as the first. k=1 fills gaps like ts_backfill.", "kth_element(eps_reported, 120, k=2)", unit="same")
def kth_element(x, d, k=1):
    if k < 1:
        raise ValueError("k must be at least 1")
    return k_.kth_valid(x, d, k)


@op("inst_tvr", "x, d:window", CAT, "Per-stock turnover of x over d sessions: sum |daily change| / sum |x|.", "inst_tvr(rank(returns), 20)")
def inst_tvr(x, d):
    change = np.abs(x - _shift(x, 1))
    size = np.where(np.isnan(change), np.nan, np.abs(x))
    total = k_.rolling_stat(size, d, half(d), k_.SUM)
    return k_.rolling_stat(change, d, half(d), k_.SUM) / np.where(total > 0, total, np.nan)


@op("ts_delta_limit", "x, y, limit_volume:number=0.1", CAT, "Follows x, but moves at most limit_volume x |y| per session, e.g. y = adv20 / cap to cap trading.", "ts_delta_limit(rank(returns), volume / adv20, limit_volume=0.05)", unit="same")
def ts_delta_limit(x, y, limit_volume=0.1):
    if limit_volume < 0:
        raise ValueError("limit_volume can't be negative")
    return k_.delta_limit(x, y, limit_volume)


@op("hump_decay", "x, p:number=0", CAT, "Holds the last kept value until x moves by more than p times its size, then takes x. p=0 changes nothing.", "hump_decay(rank(returns), p=0.1)", unit="same")
def hump_decay(x, p=0.0):
    if p < 0:
        raise ValueError("p can't be negative")
    return k_.hump_decay(x, p)


@op("jump_decay", "x, d:window, sensitivity:number=0.5, force:number=0.1", CAT, "Damps jumps: when today's change exceeds sensitivity x the d-session standard deviation, only force x the change is taken.", "jump_decay(returns, 20)", unit="same")
def jump_decay(x, d, sensitivity=0.5, force=0.1):
    previous = _shift(x, 1)
    change = x - previous
    jump = np.abs(change) > sensitivity * ts_std_dev(x, d)
    return np.where(jump, previous + force * change, x)


TARGET_TVR_GRID = 11
TARGET_TVR_WINDOW = 20


def _daily_turnover(w: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(w)
    gross = np.abs(a).sum(axis=1, keepdims=True)
    normalized = np.divide(a, gross, out=np.zeros_like(a), where=gross > 0)
    out = np.full(len(a), np.nan)
    out[1:] = np.abs(np.diff(normalized, axis=0)).sum(axis=1)
    return out


def _pick_by_turnover(candidates: list[np.ndarray], target: float) -> np.ndarray:
    """Each day, the candidate whose trailing turnover, measured up to yesterday, is closest to target.

    Candidates are ordered from most to least smoothing; with no history yet the least smoothed is used.
    """
    if target <= 0:
        raise ValueError("target_tvr must be positive")
    trailing = np.stack([
        pd.Series(_daily_turnover(c)).rolling(TARGET_TVR_WINDOW, min_periods=5).mean().shift(1).to_numpy()
        for c in candidates
    ])
    distance = np.where(np.isnan(trailing), np.inf, np.abs(trailing - target))
    choice = np.where(np.isinf(distance).all(axis=0), len(candidates) - 1, distance.argmin(axis=0))
    stack = np.stack(candidates)
    return stack[choice, np.arange(stack.shape[1])]


def _grid(low: float, high: float) -> np.ndarray:
    if not 0 <= low <= high:
        raise ValueError("need 0 <= lambda_min <= lambda_max")
    return np.linspace(low, high, TARGET_TVR_GRID)


@op("ts_target_tvr_decay", "x, lambda_min:number=0, lambda_max:number=1, target_tvr:number=0.1", CAT,
    "Exponential smoothing with the weight on today chosen daily from [lambda_min, lambda_max] so that the trailing 20-session turnover, measured up to yesterday, is closest to target_tvr.",
    "ts_target_tvr_decay(rank(returns), target_tvr=0.2)", unit="same")
def ts_target_tvr_decay(x, lambda_min=0.0, lambda_max=1.0, target_tvr=0.1):
    weights = np.clip(_grid(lambda_min, lambda_max), 0.01, 1.0)
    return _pick_by_turnover([k_.ema(x, w) for w in weights], target_tvr)


@op("ts_target_tvr_delta_limit", "x, y, lambda_min:number=0, lambda_max:number=1, target_tvr:number=0.1", CAT,
    "ts_delta_limit with the limit chosen daily from [lambda_min, lambda_max] so the trailing turnover is closest to target_tvr.",
    "ts_target_tvr_delta_limit(rank(returns), volume / adv20, target_tvr=0.2)", unit="same")
def ts_target_tvr_delta_limit(x, y, lambda_min=0.0, lambda_max=1.0, target_tvr=0.1):
    return _pick_by_turnover([k_.delta_limit(x, y, limit) for limit in _grid(lambda_min, lambda_max)], target_tvr)


@op("ts_target_tvr_hump", "x, lambda_min:number=0, lambda_max:number=0.1, target_tvr:number=0.1", CAT,
    "hump with its threshold chosen daily from [lambda_min, lambda_max] so the trailing turnover is closest to target_tvr.",
    "ts_target_tvr_hump(rank(returns), target_tvr=0.2)", unit="same")
def ts_target_tvr_hump(x, lambda_min=0.0, lambda_max=0.1, target_tvr=0.1):
    # Larger thresholds smooth more, so order them from most to least smoothing.
    return _pick_by_turnover([k_.hump(x, h) for h in _grid(lambda_min, lambda_max)[::-1]], target_tvr)
