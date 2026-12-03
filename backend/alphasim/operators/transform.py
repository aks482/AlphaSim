"""Transformational operators: conditional holding, bucketing and clamping."""

from __future__ import annotations

import numpy as np

from alphasim.operators import kernels as k
from alphasim.operators.registry import op

CAT = "transformational"


@op("trade_when", "enter, alpha, exit", CAT,
    "Trades only on conditions. Where exit is positive the value is NaN (flat). Otherwise where enter is positive it takes today's alpha. Otherwise it holds the last value. Use exit=-1 to never exit.",
    "trade_when(volume > adv20, rank(returns), -1)", unit="alpha")
def trade_when(enter, alpha, exit):
    return k.trade_when(enter, alpha, exit)


def _bucket_edges(range_text: str, buckets_text: str) -> np.ndarray:
    if bool(range_text) == bool(buckets_text):
        raise ValueError('bucket needs exactly one of range="start,end,step" or buckets="e1,e2,..."')
    try:
        if range_text:
            start, end, step = (float(v) for v in range_text.split(","))
            if step <= 0 or end <= start:
                raise ValueError
            count = int(round((end - start) / step))
            return np.linspace(start, end, count + 1)
        edges = np.array([float(v) for v in buckets_text.split(",")])
    except ValueError:
        raise ValueError('bucket: range must be "start,end,step" and buckets must be comma-separated numbers') from None
    if len(edges) < 2 or (np.diff(edges) <= 0).any():
        raise ValueError("bucket: buckets must be at least two increasing numbers")
    return edges


@op("bucket", "x, range:string=, buckets:string=", CAT,
    'Turns values into a group: 0 for the first interval, 1 for the next, and so on. Values outside the edges join the nearest bucket. Usable anywhere a group is expected.',
    'group_rank(returns, bucket(rank(cap), range="0,1,0.25"))', returns="group")
def bucket(x, range="", buckets=""):
    edges = _bucket_edges(range, buckets)
    codes = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2).astype(np.float64)
    return np.where(np.isnan(x), np.nan, codes)


@op("clamp", "x, lower:number=0, upper:number=0, inverse:bool=false", CAT, "Clip to lower..upper. With inverse=true, values inside that range become NaN.", "clamp(returns, lower=-0.05, upper=0.05)", unit="same")
def clamp(x, lower=0.0, upper=0.0, inverse=False):
    if inverse:
        return np.where((x >= lower) & (x <= upper), np.nan, x)
    return np.clip(x, lower, upper)


@op("filter", "x, h:string=1, t:string=", CAT, 'Weighted sum of past values: h="1,0.5" gives x + 0.5 * yesterday\'s x. Needs every lag to be valid. t is not supported.', 'filter(returns, h="0.5,0.3,0.2")', unit="same")
def filter_(x, h="1", t=""):
    if t:
        raise ValueError("filter: t is not supported")
    try:
        weights = np.array([float(v) for v in h.split(",")])
    except ValueError:
        raise ValueError('filter: h must be comma-separated numbers, such as "1,0.5"') from None
    return k.fir_filter(x, weights)


@op("keep", "x, condition, period:window=5", CAT, "x while the condition was positive at some point in the last period sessions, otherwise NaN.", "keep(returns, volume > adv20, period=5)", unit="same")
def keep(x, condition, period=5):
    return k.keep_recent(x, condition, period)


@op("tail", "x, lower:number=0, upper:number=0, newval:number=0", CAT, "Values strictly between lower and upper become newval.", "tail(returns, lower=-0.01, upper=0.01)", unit="same")
def tail(x, lower=0.0, upper=0.0, newval=0.0):
    return np.where((x > lower) & (x < upper), newval, x)


@op("left_tail", "x, maximum:number=0", CAT, "Values above maximum become NaN.", "left_tail(returns, maximum=0)", unit="same")
def left_tail(x, maximum=0.0):
    return np.where(x > maximum, np.nan, x)


@op("right_tail", "x, minimum:number=0", CAT, "Values below minimum become NaN.", "right_tail(returns, minimum=0)", unit="same")
def right_tail(x, minimum=0.0):
    return np.where(x < minimum, np.nan, x)


@op("pasteurize", "x", CAT, "NaN outside the simulation's universe. With the Pasteurize setting on, fields already have this applied.", "pasteurize(returns)", unit="same", needs_context=True)
def pasteurize(x, context):
    return np.where(context.universe_mask, x, np.nan)


@op("convert", "x, mode:string=dollar2share", CAT, "Converts between values in rupees and in shares using close: dollar2share divides by close, share2dollar multiplies.", "convert(adv20)", needs_context=True)
def convert(x, mode="dollar2share", context=None):
    if "close" not in context.field_source.fields:
        raise ValueError("convert needs a close field in this dataset")
    close = context.load("close")
    if mode == "dollar2share":
        return x / np.where(close > 0, close, np.nan)
    if mode == "share2dollar":
        return x * close
    raise ValueError("mode must be dollar2share or share2dollar")
