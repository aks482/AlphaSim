"""tech_up_streak: consecutive sessions with a positive return (0 after a down or flat day)."""

import numpy as np


def compute(ctx):
    returns = ctx.field("returns")
    out = np.full(ctx.shape, np.nan)
    streak = np.zeros(ctx.shape[1])
    for t in range(ctx.shape[0]):  # Walk forward: row t only reads rows <= t.
        r = returns[t]
        streak = np.where(np.isnan(r), streak, np.where(r > 0, streak + 1, 0.0))
        out[t] = np.where(np.isnan(r), np.nan, streak)
    return out
