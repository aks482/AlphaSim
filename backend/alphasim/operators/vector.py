"""Vector operators: reduce a vector field (a short list per stock and date) to one number.

A vector field is a dates x instruments x K array, padded with NaN. Element 0 is the newest
where the list has an order (e.g. the last four published quarters). NaN elements are ignored.
"""

from __future__ import annotations

import warnings

import numpy as np

from alphasim.operators.registry import op

CAT = "vector"


def _quiet(fn):
    """numpy warns on all-NaN slices; those give NaN here, which is the intended result."""

    def wrapped(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return fn(*args, **kwargs)

    wrapped.__name__ = fn.__name__
    wrapped.__doc__ = fn.__doc__
    return wrapped


def _count(v: np.ndarray) -> np.ndarray:
    return (~np.isnan(v)).sum(axis=2)


def _needs(values: np.ndarray, count: np.ndarray, minimum: int) -> np.ndarray:
    return np.where(count >= minimum, values, np.nan)


@op("vec_count", "v:vector", CAT, "Number of valid elements.", "vec_count(eps_estimates)")
def vec_count(v):
    return _count(v).astype(np.float64)


@op("vec_sum", "v:vector", CAT, "Sum of the valid elements; NaN if none.", "vec_sum(eps_estimates)", unit="same")
@_quiet
def vec_sum(v):
    return _needs(np.nansum(v, axis=2), _count(v), 1)


@op("vec_avg", "v:vector", CAT, "Mean of the valid elements.", "vec_avg(eps_estimates)", unit="same")
@_quiet
def vec_avg(v):
    return np.nanmean(v, axis=2)


@op("vec_max", "v:vector", CAT, "Largest element.", "vec_max(eps_estimates)", unit="same")
@_quiet
def vec_max(v):
    return np.nanmax(v, axis=2)


@op("vec_min", "v:vector", CAT, "Smallest element.", "vec_min(eps_estimates)", unit="same")
@_quiet
def vec_min(v):
    return np.nanmin(v, axis=2)


@op("vec_range", "v:vector", CAT, "Largest minus smallest element.", "vec_range(eps_estimates)", unit="same")
@_quiet
def vec_range(v):
    return np.nanmax(v, axis=2) - np.nanmin(v, axis=2)


@op("vec_stddev", "v:vector", CAT, "Sample standard deviation of the elements; needs 2.", "vec_stddev(eps_estimates)", unit="same")
@_quiet
def vec_stddev(v):
    return _needs(np.nanstd(v, axis=2, ddof=1), _count(v), 2)


@op("vec_ir", "v:vector", CAT, "Mean over sample standard deviation of the elements.", "vec_ir(eps_estimates)")
@_quiet
def vec_ir(v):
    std = vec_stddev(v)
    return vec_avg(v) / np.where(std > 0, std, np.nan)


def _standardized(v: np.ndarray):
    n = _count(v).astype(np.float64)
    mean = np.nanmean(v, axis=2, keepdims=True)
    std = np.nanstd(v, axis=2, ddof=1, keepdims=True)
    z = (v - mean) / np.where(std > 0, std, np.nan)
    return n, z


@op("vec_skewness", "v:vector", CAT, "Sample skewness of the elements (bias-adjusted, as pandas); needs 3.", "vec_skewness(eps_estimates)")
@_quiet
def vec_skewness(v):
    n, z = _standardized(v)
    s = np.nansum(z**3, axis=2) * n / ((n - 1) * (n - 2))
    return _needs(s, n, 3)


@op("vec_kurtosis", "v:vector", CAT, "Excess kurtosis of the elements (bias-adjusted, as pandas); needs 4.", "vec_kurtosis(eps_estimates)")
@_quiet
def vec_kurtosis(v):
    n, z = _standardized(v)
    m4 = np.nansum(z**4, axis=2)
    k = n * (n + 1) / ((n - 1) * (n - 2) * (n - 3)) * m4 - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return _needs(k, n, 4)


@op("vec_norm", "v:vector", CAT, "Sum of absolute values of the elements.", "vec_norm(eps_estimates)", unit="same")
@_quiet
def vec_norm(v):
    return _needs(np.nansum(np.abs(v), axis=2), _count(v), 1)


@op("vec_powersum", "v:vector, constant:number=2", CAT, "Sum of each element raised to constant.", "vec_powersum(eps_estimates, constant=2)")
@_quiet
def vec_powersum(v, constant=2.0):
    return _needs(np.nansum(np.power(v, constant), axis=2), _count(v), 1)


@op("vec_percentage", "v:vector, percentage:number=0.5", CAT, "The given quantile of the elements: 0.5 is the median.", "vec_percentage(eps_estimates, percentage=0.75)", unit="same")
@_quiet
def vec_percentage(v, percentage=0.5):
    if not 0 <= percentage <= 1:
        raise ValueError("percentage must be between 0 and 1")
    return np.nanquantile(v, percentage, axis=2)


@op("vec_choose", "v:vector, nth:int=0", CAT, "Element number nth, counting from 0 (the newest where the list is ordered).", "vec_choose(eps_estimates, nth=1)", unit="same")
def vec_choose(v, nth=0):
    if nth < 0:
        raise ValueError("nth must be 0 or more")
    if nth >= v.shape[2]:
        return np.full(v.shape[:2], np.nan)
    return np.array(v[:, :, nth], dtype=np.float64)


@op("vec_filter", "v:vector, value:number=nan", CAT, "The vector with elements equal to value removed (set to NaN). Returns a vector.", "vec_avg(vec_filter(eps_estimates, value=0))", unit="same", returns="vector")
def vec_filter(v, value=float("nan")):
    if np.isnan(value):
        return np.array(v, dtype=np.float64)
    return np.where(v == value, np.nan, v)
