"""Pass/fail checks on the in-sample period, before costs, in the style of BRAIN's alpha tests."""

from __future__ import annotations

import math

import numpy as np

from alphasim.sim.metrics import sharpe
from alphasim.sim.settings import CheckThresholds

LADDER_YEARS = (2, 3, 4, 5)
SOURCE_REPORTED = "Reported BRAIN threshold for US delay-1 alphas, from secondary sources"
SOURCE_OWN = "Own rule modelled on BRAIN's named test; no public number"
SOURCE_CORRELATION = "Community-reported BRAIN rule, unconfirmed"


def _check(name, status, value, limit, description, source) -> dict:
    return {"name": name, "status": status, "value": value, "limit": limit, "description": description, "source": source}


def ladder_sharpes(pnl: np.ndarray) -> dict[int, float]:
    """Sharpe over the trailing 2, 3, 4 and 5 years, where the window has that much history."""
    return {y: sharpe(pnl[-252 * y:]) for y in LADDER_YEARS if len(pnl) >= 252 * y}


def run_checks(
    in_sample: dict,
    in_sample_pnl: np.ndarray,
    max_weight: float,
    universe_size: float,
    sub_universe: dict | None,
    unit_warnings: int,
    thresholds: CheckThresholds,
    net: dict | None = None,
) -> list[dict]:
    t = thresholds
    checks = [
        _check("Sharpe", "pass" if in_sample["sharpe"] > t.min_sharpe else "fail", in_sample["sharpe"],
               f"> {t.min_sharpe:g}", "Risk-adjusted return.", SOURCE_REPORTED),
        _check("Fitness", "pass" if in_sample["fitness"] >= t.min_fitness else "fail", in_sample["fitness"],
               f">= {t.min_fitness:g}", "Sharpe, adjusted for returns and turnover.", SOURCE_REPORTED),
        _check("Turnover", "pass" if t.min_turnover <= in_sample["turnover"] <= t.max_turnover else "fail",
               in_sample["turnover"], f"{t.min_turnover:.0%} to {t.max_turnover:.0%}",
               "Average daily traded value as a share of the book.", SOURCE_REPORTED),
        _check("Stock weight", "pass" if max_weight <= t.max_weight + 1e-9 else "fail", max_weight,
               f"<= {t.max_weight:.0%}", "Largest single-stock share of the book on any day.", SOURCE_REPORTED),
    ]

    if sub_universe is None:
        checks.append(_check("Sub-universe Sharpe", "not_run", None, None, "This is the smallest universe.", SOURCE_OWN))
    else:
        scaled = t.sub_universe_factor * math.sqrt(sub_universe["size"] / max(universe_size, 1.0)) * in_sample["sharpe"]
        limit = max(scaled, 0.0)
        checks.append(_check("Sub-universe Sharpe", "pass" if sub_universe["sharpe"] >= limit else "fail",
                             sub_universe["sharpe"], f">= {limit:.2f}",
                             f"The same alpha on {sub_universe['name']} should keep some of its Sharpe.", SOURCE_OWN))

    ladder = ladder_sharpes(in_sample_pnl)
    if ladder:
        years, worst = min(ladder.items(), key=lambda kv: kv[1])
        checks.append(_check("IS ladder Sharpe", "pass" if worst >= t.min_ladder_sharpe else "fail", worst,
                             f">= {t.min_ladder_sharpe:g}",
                             f"Worst Sharpe over the last 2 to 5 in-sample years (worst: last {years} years).", SOURCE_OWN))
    else:
        checks.append(_check("IS ladder Sharpe", "not_run", None, None, "Needs at least 2 in-sample years.", SOURCE_OWN))

    years = in_sample["days"] / 252
    checks.append(_check("History length", "pass" if years >= t.min_history_years else "fail", years,
                         f">= {t.min_history_years:g} years", "In-sample years in which the alpha actually held positions.", SOURCE_OWN))
    checks.append(_check("Units", "pass" if unit_warnings == 0 else "warn", unit_warnings, "0 warnings",
                         "Whether the expression combines incompatible units, such as price and volume.", SOURCE_OWN))
    if net is not None:
        # A warning, not a failure: an alpha that loses to costs alone can still earn its place in a
        # portfolio, where its trades net against other alphas.
        checks.append(_check("Sharpe after costs", "pass" if net["sharpe"] > t.min_net_sharpe else "warn", net["sharpe"],
                             f"> {t.min_net_sharpe:g}", "In-sample Sharpe after the costs in the settings.", SOURCE_OWN))
    checks.append(self_correlation_check([], in_sample["sharpe"], t))
    return checks


def self_correlation_check(matches: list[dict], sharpe_value: float, thresholds: CheckThresholds) -> dict:
    """Fails when a saved alpha is too correlated, unless this one's Sharpe is at least 10% better.

    matches: saved alphas on the same dataset, each with `name`, `correlation` and `sharpe`.
    """
    limit = f"< {thresholds.max_self_correlation:g}"
    if not matches:
        return _check("Self-correlation", "not_run", None, limit, "No other saved alphas on this dataset to compare with.",
                      SOURCE_CORRELATION)
    blocking = [m for m in matches
                if m["correlation"] >= thresholds.max_self_correlation and sharpe_value < 1.1 * m["sharpe"]]
    if blocking:
        worst = max(blocking, key=lambda m: m["correlation"])
        return _check("Self-correlation", "fail", worst["correlation"], limit,
                      f"Daily PnL correlation with saved alpha '{worst['name']}', whose Sharpe this one doesn't beat by 10%.",
                      SOURCE_CORRELATION)
    top = max(matches, key=lambda m: m["correlation"])
    return _check("Self-correlation", "pass", top["correlation"], limit,
                  f"Highest daily PnL correlation with a saved alpha ('{top['name']}').", SOURCE_CORRELATION)
