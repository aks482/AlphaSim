"""Alpha values -> daily target weights. Each step's meaning is in docs/SIMULATION_SEMANTICS.md."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from alphasim.sim import kernels, risk
from alphasim.sim.settings import SimSettings

_LEVELS = {
    "market": (),
    "sector": ("sector",),
    "industry": ("industry", "sector"),
    "subindustry": ("subindustry", "industry", "sector"),
}


@dataclass
class TargetWeights:
    weights: np.ndarray            # Dates x instruments. sum|w| <= 1 each day.
    alpha: np.ndarray              # After delay and the universe mask, before anything else.
    warnings: list[str] = field(default_factory=list)


def shift_by_delay(alpha: np.ndarray, delay: int) -> np.ndarray:
    """Delay d: the value used on day t was computed from data up to day t-d."""
    if delay == 0:
        return alpha.copy()
    out = np.full(alpha.shape, np.nan)
    out[delay:] = alpha[:-delay]
    return out


def neutralize(values: np.ndarray, level: str, source, universe: np.ndarray | None = None, delay: int = 0) -> tuple[np.ndarray, int]:
    if level == "none":
        return values, 0
    if level in risk.MODELS:
        if universe is None:
            raise ValueError(f"{level} neutralization needs the universe")
        return risk.neutralize(values, level, source, universe, delay), 0
    names = [name for name in _LEVELS[level] if name in source.fields]
    if names:
        levels = np.stack([np.asarray(source.field(name), dtype=np.float64) for name in names])
    else:
        levels = np.zeros((1, *values.shape))  # Market: one group holding every stock.
    return kernels.neutralize_levels(values, levels)


def target_weights(alpha: np.ndarray, universe: np.ndarray, settings: SimSettings, source) -> TargetWeights:
    warnings: list[str] = []
    a = shift_by_delay(alpha, settings.delay)
    a = np.where(universe, a, np.nan)
    masked = a.copy()

    if settings.nan_handling:
        a = kernels.hold_last(a, universe)
    if settings.decay >= 2:
        a = kernels.linear_decay(a, settings.decay)

    a, moved = neutralize(a, settings.neutralization, source, universe, settings.delay)
    if moved:
        share = moved / max(int((~np.isnan(a)).sum()), 1)
        if share > 0.01:
            warnings.append(
                f"{share:.0%} of stock-days had no peers in their {settings.neutralization} group, "
                "so they were neutralized at the next broader level."
            )

    if settings.short_mode == "long_only":
        a = np.where(a > 0, a, np.where(np.isnan(a), np.nan, 0.0))
        if settings.neutralization != "none":
            warnings.append("Long-only with neutralization keeps only stocks above their group's mean. Consider neutralization=none.")
    elif settings.short_mode == "fno_only":
        mask = getattr(source, "mask", lambda name: None)("short_eligible")
        if mask is None:
            warnings.append(
                "fno_only needs F&O membership history, which this dataset doesn't have, so it equals theoretical shorting here."
            )
        else:
            # Shorts only where stock futures exist that day and the stock isn't in the F&O ban.
            blocked = (a < 0) & ~np.asarray(mask, dtype=bool)
            a = np.where(blocked, 0.0, a)

    weights, undeployed = kernels.to_weights(a, settings.truncation)
    if undeployed > 0.05 * max(int((np.abs(weights).sum(axis=1) > 0).sum()), 1):
        warnings.append(
            f"On {undeployed} days there were too few stocks to deploy the full book under the "
            f"{settings.truncation:.0%} truncation limit."
        )
    return TargetWeights(weights, masked, warnings)
