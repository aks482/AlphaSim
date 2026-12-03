"""Arithmetic operators. Inputs are never modified; the evaluator converts infinities to NaN."""

from __future__ import annotations

import numpy as np

from alphasim.operators.registry import op

CAT = "arithmetic"


def _fold(ufunc, x, y, rest, fill_nan: bool, neutral: float):
    values = [x, y, *rest]
    if fill_nan:
        values = [np.where(np.isnan(v), neutral, v) for v in values]
    out = values[0]
    for v in values[1:]:
        out = ufunc(out, v)
    return out


@op("add", "x, y, *rest, filter:bool=false", CAT, "Sum of inputs. NaN if any input is NaN, unless filter=true treats NaN as 0.",
    "add(close, open)", unit="same_all")
def add(x, y, *rest, filter=False):
    return _fold(np.add, x, y, rest, filter, 0.0)


@op("subtract", "x, y, filter:bool=false", CAT, "x - y. NaN if either is NaN, unless filter=true treats NaN as 0.",
    "subtract(close, open)", unit="same_all")
def subtract(x, y, filter=False):
    return _fold(np.subtract, x, y, (), filter, 0.0)


@op("multiply", "x, y, *rest, filter:bool=false", CAT, "Product of inputs. NaN if any is NaN, unless filter=true treats NaN as 1.",
    "multiply(close, volume)", unit="multiply")
def multiply(x, y, *rest, filter=False):
    return _fold(np.multiply, x, y, rest, filter, 1.0)


@op("divide", "x, y", CAT, "x / y. Division by zero gives NaN.", "divide(close, open)", unit="divide")
def divide(x, y):
    return np.divide(x, y)


@op("power", "x, y", CAT, "x raised to the power y. Invalid results give NaN.", "power(returns, 2)", unit="none")
def power(x, y):
    return np.power(x, y)


@op("signed_power", "x, y", CAT, "sign(x) * |x|^y, which keeps the sign of x.", "signed_power(returns, 0.5)", unit="none")
def signed_power(x, y):
    return np.sign(x) * np.power(np.abs(x), y)


@op("abs", "x", CAT, "Absolute value.", "abs(returns)", unit="same")
def abs_(x):
    return np.abs(x)


@op("sign", "x", CAT, "-1, 0 or 1. NaN stays NaN.", "sign(returns)")
def sign(x):
    return np.sign(x)


@op("sqrt", "x", CAT, "Square root. Negative input gives NaN.", "sqrt(volume)")
def sqrt(x):
    return np.sqrt(x)


@op("log", "x", CAT, "Natural log. Zero or negative input gives NaN.", "log(close)")
def log(x):
    return np.where(x > 0, np.log(np.where(x > 0, x, np.nan)), np.nan)


@op("exp", "x", CAT, "e raised to x.", "exp(returns)")
def exp(x):
    return np.exp(x)


@op("inverse", "x", CAT, "1 / x. Zero gives NaN.", "inverse(close)")
def inverse(x):
    return np.divide(1.0, x)


@op("reverse", "x", CAT, "-x. Unary minus is the same operator.", "reverse(returns)", unit="same")
def reverse(x):
    return -x


@op("max", "x, y, *rest", CAT, "Largest input on each date and stock. NaN if any input is NaN.", "max(open, close)", unit="same_all")
def max_(x, y, *rest):
    return _fold(np.maximum, x, y, rest, False, 0.0)


@op("min", "x, y, *rest", CAT, "Smallest input on each date and stock. NaN if any input is NaN.", "min(open, close)", unit="same_all")
def min_(x, y, *rest):
    return _fold(np.minimum, x, y, rest, False, 0.0)


@op("s_log_1p", "x", CAT, "sign(x) * log(1 + |x|), which compresses large values and keeps the sign.", "s_log_1p(returns)")
def s_log_1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


@op("sigmoid", "x", CAT, "1 / (1 + exp(-x)), which maps to (0, 1).", "sigmoid(returns)")
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@op("tanh", "x", CAT, "Hyperbolic tangent, which maps to (-1, 1).", "tanh(returns)")
def tanh(x):
    return np.tanh(x)


@op("arc_tan", "x", CAT, "Inverse tangent.", "arc_tan(returns)")
def arc_tan(x):
    return np.arctan(x)


@op("round", "x", CAT, "Round to the nearest integer. Halves go to the nearest even number.", "round(close)", unit="same")
def round_(x):
    return np.round(x)


@op("floor", "x", CAT, "Round down.", "floor(close)", unit="same")
def floor(x):
    return np.floor(x)


@op("ceil", "x", CAT, "Round up.", "ceil(close)", unit="same")
def ceil(x):
    return np.ceil(x)


@op("nan_mask", "x, y", CAT, "x, but NaN wherever y is negative or NaN.", "nan_mask(returns, volume - adv20)", unit="same")
def nan_mask(x, y):
    return np.where(y >= 0, x, np.nan)


@op("nan_out", "x, lower:number=-4, upper:number=4", CAT, "x, but NaN outside lower..upper.", "nan_out(returns, lower=-0.1, upper=0.1)", unit="same")
def nan_out(x, lower=-4.0, upper=4.0):
    return np.where((x >= lower) & (x <= upper), x, np.nan)


@op("purify", "x", CAT, "Converts infinities to NaN. Every operator's output already gets this, so it's rarely needed.", "purify(returns)", unit="same")
def purify(x):
    return np.where(np.isinf(x), np.nan, x)


@op("replace", "x, target:number, dest:number", CAT, "Replace value target with dest.", "replace(sign(returns), 0, 1)", unit="same")
def replace(x, target, dest):
    return np.where(x == target, dest, x)


@op("to_nan", "x, value:number=0, reverse:bool=false", CAT, "NaN where x equals value. With reverse=true, NaN everywhere else.", "to_nan(volume)", unit="same")
def to_nan(x, value=0.0, reverse=False):
    return np.where(x != value if reverse else x == value, np.nan, x)


@op("densify", "group:group", CAT, "Renumbers a group's codes 0, 1, 2, ... on each date, keeping only codes that are present.", "group_rank(returns, densify(sector))", returns="group", unit="none")
def densify(group):
    out = np.full(group.shape, np.nan)
    for t in range(group.shape[0]):
        row = group[t]
        valid = ~np.isnan(row)
        if valid.any():
            _, inverse = np.unique(row[valid], return_inverse=True)
            out[t, valid] = inverse
    return out
