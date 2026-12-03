"""Logical operators. True is 1, false is 0, and a NaN input gives NaN."""

from __future__ import annotations

import numpy as np

from alphasim.operators.registry import op

CAT = "logical"


def _nan_if_either(result, x, y):
    return np.where(np.isnan(x) | np.isnan(y), np.nan, result.astype(np.float64))


def _compare(name: str, symbol: str, ufunc):
    @op(name, "x, y", CAT, f"1 if x {symbol} y, else 0. NaN if either is NaN.", f"{name}(close, open)", unit="compare")
    def compare(x, y):
        return _nan_if_either(ufunc(x, y), x, y)

    return compare


_compare("less", "<", np.less)
_compare("less_equal", "<=", np.less_equal)
_compare("greater", ">", np.greater)
_compare("greater_equal", ">=", np.greater_equal)
_compare("equal", "==", np.equal)
_compare("not_equal", "!=", np.not_equal)


@op("and", "x, y", CAT, "1 if both are positive, else 0. NaN if either is NaN.", "and(close > open, volume > adv20)")
def and_(x, y):
    return _nan_if_either((x > 0) & (y > 0), x, y)


@op("or", "x, y", CAT, "1 if either is positive, else 0. NaN if either is NaN.", "or(close > open, volume > adv20)")
def or_(x, y):
    return _nan_if_either((x > 0) | (y > 0), x, y)


@op("not", "x", CAT, "1 if x is zero or negative, else 0. NaN stays NaN.", "not(close > open)")
def not_(x):
    return np.where(np.isnan(x), np.nan, (x <= 0).astype(np.float64))


@op("if_else", "condition, yes, no", CAT, "yes where condition is positive, otherwise no. NaN where condition is NaN. Also written condition ? yes : no.",
    "if_else(close > open, returns, -returns)", unit="if_else")
def if_else(condition, yes, no):
    return np.where(np.isnan(condition), np.nan, np.where(condition > 0, yes, no))


@op("is_nan", "x", CAT, "1 where x is NaN, else 0. This never returns NaN.", "is_nan(eps_reported)")
def is_nan(x):
    return np.isnan(x).astype(np.float64)
