"""Group operators: each date is computed within groups such as sector."""

from __future__ import annotations

import numpy as np

from alphasim.operators import kernels as k
from alphasim.operators.registry import op

CAT = "group"


def _simple(name: str, kind: int, doc: str, example: str, unit: str = "same"):
    @op(name, "x, group:group", CAT, doc, example, unit=unit)
    def fn(x, group):
        return k.group_stat(x, group, kind)

    return fn


_simple("group_neutralize", k.G_NEUTRAL, "x minus its group's mean.", "group_neutralize(returns, sector)")
_simple("group_rank", k.G_RANK, "Rank within the group: 0 lowest, 1 highest. A group of one gets 0.5.", "group_rank(returns, sector)", unit="none")
_simple("group_zscore", k.G_ZSCORE, "(x - group mean) / group standard deviation. A group of one gets NaN.", "group_zscore(returns, sector)", unit="none")
_simple("group_scale", k.G_SCALE, "x / the group's sum|x|.", "group_scale(returns, sector)", unit="none")
_simple("group_sum", k.G_SUM, "The group's sum.", "group_sum(cap, sector)")
_simple("group_max", k.G_MAX, "The group's highest value.", "group_max(returns, sector)")
_simple("group_min", k.G_MIN, "The group's lowest value.", "group_min(returns, sector)")
_simple("group_median", k.G_MEDIAN, "The group's median.", "group_median(returns, sector)")
_simple("group_std_dev", k.G_STD, "The group's sample standard deviation.", "group_std_dev(returns, sector)")
_simple("group_count", k.G_COUNT, "Number of stocks in the group with a valid x.", "group_count(returns, sector)", unit="none")


@op("group_mean", "x, weight, group:group", CAT, "The group's weighted mean. Use weight=1 for an equal-weighted mean.", "group_mean(returns, cap, sector)", unit="same")
def group_mean(x, weight, group):
    return k.group_weighted_mean(x, weight, group)


@op("group_normalize", "x, group:group, scale:number=1", CAT, "(x - group mean) scaled so each group's sum|x| = scale.", "group_normalize(returns, sector)")
def group_normalize(x, group, scale=1.0):
    return k.group_stat(k.group_stat(x, group, k.G_NEUTRAL), group, k.G_SCALE) * scale


@op("group_backfill", "x, group:group, d:window, std:number=4", CAT, "Fill NaN with the group's winsorized mean over the last d sessions. Valid values are unchanged.", "group_backfill(eps_surprise_pct, sector, 20)", unit="same")
def group_backfill(x, group, d, std=4.0):
    return k.group_backfill(x, group, d, std)


# ------------------------------------------------------------ M4 additions


@op("group_percentage", "x, group:group, percentage:number=0.5", CAT, "The group's quantile of x: 0.5 is the median.", "group_percentage(returns, sector, percentage=0.9)", unit="same")
def group_percentage(x, group, percentage=0.5):
    if not 0 <= percentage <= 1:
        raise ValueError("percentage must be between 0 and 1")
    return k.group_quantile(x, group, percentage)


@op("group_extra", "x, weight, group:group", CAT, "x, with NaN filled by the group's weighted mean of x.", "group_extra(eps_surprise_pct, cap, sector)", unit="same")
def group_extra(x, weight, group):
    return np.where(np.isnan(x), k.group_weighted_mean(x, weight, group), x)


@op("group_vector_neut", "x, y, group:group", CAT, "Within each group, x minus its projection onto y (no intercept).", "group_vector_neut(returns, ts_mean(returns, 20), sector)", unit="same")
def group_vector_neut(x, y, group):
    return k.group_vector_projection(x, y, group, True)


@op("group_vector_proj", "x, y, group:group", CAT, "Within each group, x's projection onto y (no intercept).", "group_vector_proj(returns, ts_mean(returns, 20), sector)", unit="same")
def group_vector_proj(x, y, group):
    return k.group_vector_projection(x, y, group, False)


@op("group_multi_regression", "y, group:group, x, *more", CAT, "Within each group, the residual of y regressed on an intercept and every x.", "group_multi_regression(returns, sector, log(cap))", unit="same")
def group_multi_regression(y, group, x, *more):
    return k.cs_multi_regression(y, np.stack([x, *more]), group, True)


def _codes(g: np.ndarray) -> tuple[np.ndarray, float]:
    finite = g[~np.isnan(g)]
    return g, (float(finite.max()) + 1 if len(finite) else 1.0)


@op("group_coalesce", "group:group, other:group, *more", CAT, "The first group that isn't NaN for each stock. Codes from different inputs never collide.", "group_rank(returns, group_coalesce(bucket(rank(cap), range=\"0.5,1,0.25\"), sector))", returns="group", unit="none")
def group_coalesce(group, other, *more):
    out = np.full(group.shape, np.nan)
    offset = 0.0
    for g in (group, other, *more):
        g, size = _codes(g)
        out = np.where(np.isnan(out) & ~np.isnan(g), g + offset, out)
        offset += size
    return out


@op("group_cartesian_product", "g1:group, g2:group", CAT, "One group for each combination of g1 and g2, e.g. sector by size bucket.", "group_neutralize(returns, group_cartesian_product(sector, bucket(rank(cap), range=\"0,1,0.25\")))", returns="group", unit="none")
def group_cartesian_product(g1, g2):
    _, size = _codes(g2)
    return g1 * size + g2
