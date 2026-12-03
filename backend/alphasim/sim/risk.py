"""Risk-factor neutralization: remove an alpha's exposure to common factors, every day.

BRAIN's slow, fast, crowding and statistical factors are proprietary. These are this project's
own definitions with the same purpose, built only from fields every dataset has (close, returns,
volume, turnover) and only from data up to each date. docs/SIMULATION_SEMANTICS.md lists them.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np

from alphasim.operators import kernels as k

MODELS = {
    "slow": ("size", "beta", "volatility", "momentum"),
    "fast": ("reversal_5", "return_20", "volume_surprise"),
    "slow_fast": ("size", "beta", "volatility", "momentum", "reversal_5", "return_20", "volume_surprise"),
    "reversion_momentum": ("reversal_5", "return_20", "momentum"),
    "crowding": ("abnormal_volume", "return_60"),
    "statistical": ("pca",),
}
FACTOR_DESCRIPTIONS = {
    "size": "log of 60-session average traded value (a size proxy that works where market cap is missing)",
    "beta": "250-session beta of returns to the universe's equal-weighted return",
    "volatility": "60-session standard deviation of returns",
    "momentum": "return from 250 to 20 sessions ago (12-1 month momentum)",
    "reversal_5": "5-session return",
    "return_20": "20-session return",
    "volume_surprise": "log of today's volume over its 20-session average",
    "abnormal_volume": "log of 5-session over 60-session average volume",
    "return_60": "60-session return",
    "pca": f"loadings on the top {5} principal components of the previous 250 sessions' returns, refitted monthly",
}
PCA_COMPONENTS = 5
PCA_WINDOW = 250
PCA_MIN_WINDOW = 120
PCA_MIN_COVERAGE = 0.8
WINSOR = 3.0

_CACHE: OrderedDict = OrderedDict()
_CACHE_SIZE = 6


def _mean(x: np.ndarray, d: int) -> np.ndarray:
    return k.rolling_stat(x, d, max(d // 2, 1), k.MEAN)


def _past_return(close: np.ndarray, start: int, stop: int = 0) -> np.ndarray:
    """close[t - stop] / close[t - start] - 1."""
    out = np.full(close.shape, np.nan)
    with np.errstate(all="ignore"):
        out[start:] = close[start - stop : len(close) - stop] / close[: len(close) - start] - 1.0
    return out


def _log(x: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)


def _style(name: str, source, universe: np.ndarray) -> np.ndarray:
    close = np.asarray(source.field("close"), dtype=np.float64)
    returns = np.asarray(source.field("returns"), dtype=np.float64)
    volume = np.asarray(source.field("volume"), dtype=np.float64)
    if name == "size":
        return _log(_mean(close * volume, 60))
    if name == "beta":
        inside = np.where(universe, returns, np.nan)
        with np.errstate(all="ignore"):
            market = np.nanmean(np.where(np.isnan(inside).all(axis=1, keepdims=True), 0.0, inside), axis=1)
        market_panel = np.tile(market[:, None], (1, returns.shape[1]))
        return k.rolling_pair(returns, market_panel, 250, 125, 4)  # Slope of returns on the market.
    if name == "volatility":
        return k.rolling_stat(returns, 60, 30, k.STD)
    if name == "momentum":
        return _past_return(close, 250, 20)
    if name == "reversal_5":
        return _past_return(close, 5)
    if name == "return_20":
        return _past_return(close, 20)
    if name == "return_60":
        return _past_return(close, 60)
    if name == "volume_surprise":
        return _log(volume / _mean(volume, 20))
    if name == "abnormal_volume":
        return _log(_mean(volume, 5) / _mean(volume, 60))
    raise ValueError(f"Unknown factor '{name}'")


def _pca(source, universe: np.ndarray) -> list[np.ndarray]:
    """Loadings refitted on the first session of each month from the previous PCA_WINDOW sessions only."""
    returns = np.asarray(source.field("returns"), dtype=np.float64)
    dates = np.asarray(source.dates).astype("datetime64[M]")
    T, N = returns.shape
    loadings = [np.full((T, N), np.nan) for _ in range(PCA_COMPONENTS)]
    starts = [t for t in range(T) if t == 0 or dates[t] != dates[t - 1]] + [T]
    for t0, t1 in zip(starts[:-1], starts[1:]):
        if t0 < PCA_MIN_WINDOW:
            continue
        window = returns[max(0, t0 - PCA_WINDOW) : t0]  # Strictly before the month starts.
        members = np.flatnonzero(universe[t0] & ((~np.isnan(window)).mean(axis=0) >= PCA_MIN_COVERAGE))
        if len(members) <= PCA_COMPONENTS + 1:
            continue
        r = np.nan_to_num(window[:, members])
        r = r - r.mean(axis=0)
        std = r.std(axis=0)
        r = r / np.where(std > 0, std, 1.0)
        _, _, vt = np.linalg.svd(r, full_matrices=False)
        for c in range(min(PCA_COMPONENTS, len(vt))):
            loadings[c][t0:t1, members] = vt[c]
    return loadings


def _standardize(x: np.ndarray, universe: np.ndarray) -> np.ndarray:
    """z-score within the universe each day, clipped at +/-3; missing exposure is 0 (the average)."""
    inside = np.where(universe, x, np.nan)
    with np.errstate(all="ignore"):
        empty = np.isnan(inside).all(axis=1, keepdims=True)
        filled = np.where(empty, 0.0, inside)
        mean = np.nanmean(filled, axis=1, keepdims=True)
        std = np.nanstd(filled, axis=1, keepdims=True)
        z = (inside - mean) / np.where(std > 0, std, np.nan)
    return np.nan_to_num(np.clip(z, -WINSOR, WINSOR))


def exposures(model: str, source, universe: np.ndarray) -> np.ndarray:
    """Factors x dates x instruments, standardized within the universe. Cached per data and universe."""
    if model not in MODELS:
        raise ValueError(f"Unknown risk model '{model}'")
    universe = np.asarray(universe, dtype=bool)
    key = (source.meta.get("dataset"), getattr(source, "version", None), model,
           hashlib.sha1(np.packbits(universe).tobytes()).hexdigest())
    if key[1] is not None and key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    raw = _pca(source, universe) if model == "statistical" else [_style(name, source, universe) for name in MODELS[model]]
    out = np.stack([_standardize(x, universe) for x in raw])
    out.setflags(write=False)
    if key[1] is not None:
        _CACHE[key] = out
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return out


def neutralize(values: np.ndarray, model: str, source, universe: np.ndarray, delay: int = 0) -> np.ndarray:
    """Each day: the residual of values regressed on an intercept and the model's factors.

    Exposures are lagged by `delay`, like the alpha itself: under delay 1, day t's alpha comes from
    data up to t-1, so its factor exposures must too, or today's close would leak into the weights.
    """
    factors = exposures(model, source, universe)
    if delay:
        lagged = np.zeros(factors.shape)
        lagged[:, delay:] = factors[:, :-delay]
        factors = lagged
    out = np.full(values.shape, np.nan)
    for t in range(values.shape[0]):
        members = np.flatnonzero(~np.isnan(values[t]))
        if len(members) < 2:
            continue
        design = np.column_stack([np.ones(len(members)), factors[:, t, members].T])
        design = design[:, np.abs(design).sum(axis=0) > 0]  # Drop factors with no exposure today.
        if len(members) <= design.shape[1]:
            out[t, members] = values[t, members] - values[t, members].mean()
            continue
        coef, *_ = np.linalg.lstsq(design, values[t, members], rcond=None)
        out[t, members] = values[t, members] - design @ coef
    return out
