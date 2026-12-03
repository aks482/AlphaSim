"""Generates docs/PARITY.md: what this simulator covers of WorldQuant BRAIN, and how it differs.

The operator section is built from the registry, so it can't drift from the code. Run
`alphasim parity` after changing operators; a test fails if the file is out of date.
BRAIN's documentation isn't public, so the list of BRAIN features comes from secondary sources
and memory, and "differs" notes mark definitions written from public descriptions alone.
"""

from __future__ import annotations

from pathlib import Path

from alphasim.config import home
from alphasim.operators import OPERATORS

BRAIN_OPERATORS = {
    "arithmetic": "add subtract multiply divide power signed_power abs sign sqrt log exp inverse reverse max min densify "
                  "s_log_1p sigmoid tanh arc_tan round floor ceil nan_mask nan_out purify replace to_nan",
    "logical": "and or not if_else is_nan",
    "time_series": "ts_mean ts_sum ts_std_dev ts_rank ts_delay ts_delta ts_corr ts_covariance ts_zscore ts_scale ts_quantile "
                   "ts_min ts_max ts_arg_min ts_arg_max ts_product ts_median ts_decay_linear ts_decay_exp_window ts_av_diff "
                   "ts_backfill ts_count_nans ts_regression ts_poly_regression ts_skewness ts_kurtosis ts_moment ts_entropy "
                   "ts_step ts_ir ts_percentage ts_return ts_weighted_delay ts_theilsen ts_partial_corr ts_triple_corr "
                   "ts_co_skewness ts_co_kurtosis ts_max_diff ts_min_diff ts_min_max_diff ts_min_max_cps "
                   "ts_rank_gmean_amean_diff ts_vector_neut ts_vector_proj ts_delta_limit ts_target_tvr_decay "
                   "ts_target_tvr_delta_limit ts_target_tvr_hump hump hump_decay jump_decay kth_element last_diff_value "
                   "days_from_last_change inst_tvr",
    "cross_sectional": "rank zscore scale normalize quantile winsorize truncate regression_neut regression_proj "
                       "multi_regression vector_neut vector_proj rank_by_side generalized_rank one_side scale_down "
                       "rank_gmean_amean_diff",
    "group": "group_neutralize group_rank group_zscore group_scale group_normalize group_mean group_sum group_max group_min "
             "group_median group_std_dev group_count group_percentage group_backfill group_extra group_coalesce "
             "group_cartesian_product group_vector_neut group_vector_proj group_multi_regression",
    "vector": "vec_avg vec_sum vec_max vec_min vec_count vec_stddev vec_range vec_ir vec_skewness vec_kurtosis vec_norm "
              "vec_percentage vec_choose vec_filter vec_powersum",
    "transformational": "trade_when bucket clamp filter keep tail left_tail right_tail pasteurize convert",
}

# Operators whose BRAIN behaviour is known only from short public descriptions. The definition here
# is written down in the operator's doc and tested; BRAIN's may differ in details.
DIFFERS = {
    "rank": "`rate` (BRAIN's approximate-ranking speed setting) is accepted and ignored: ranks are always exact.",
    "filter": "`t` (a second set of weights) isn't supported.",
    "hump": "Threshold is hump × sum|x| across stocks on that day.",
    "hump_decay": "Holds the last kept value until x moves by more than p × |kept value|.",
    "jump_decay": "Today's change is a jump if it exceeds sensitivity × the d-session standard deviation (which includes today).",
    "ts_target_tvr_decay": "Picks the smoothing weight daily from an 11-point grid by trailing 20-session turnover measured up to yesterday, so it can't look ahead. BRAIN's tuning method isn't public.",
    "ts_target_tvr_delta_limit": "Same daily grid choice as ts_target_tvr_decay.",
    "ts_target_tvr_hump": "Same daily grid choice as ts_target_tvr_decay.",
    "ts_delta_limit": "Starts at x's first valid value, then moves at most limit_volume × |y| per session.",
    "ts_step": "A session counter from the start of the data, times k.",
    "ts_theilsen": "Window limited to 120 sessions, because it compares every pair of points.",
    "ts_rank_gmean_amean_diff": "Inputs beyond the second go after d, because the expression language can't put a fixed argument after a variable-length list.",
    "ts_triple_corr": "Mean product of the three standardized series (population standard deviations).",
    "ts_co_skewness": "Uses population standard deviations.",
    "ts_co_kurtosis": "Uses population standard deviations.",
    "ts_entropy": "Equal-width buckets between the window's minimum and maximum; natural log.",
    "ts_poly_regression": "Returns today's residual only; degree 1 to 5.",
    "kth_element": "Counts today as the first value.",
    "inst_tvr": "sum |daily change| / sum |x| over the window, per stock.",
    "generalized_rank": "Mean over other stocks of sign(x − other) × |x − other|^m.",
    "rank_by_side": "Ranks each side separately into (0, scale] and [−scale, 0); `rate` is ignored.",
    "scale_down": "(x − daily min) / (daily max − daily min) − constant.",
    "group_extra": "Fills NaN with the group's weighted mean of x.",
    "group_coalesce": "Takes the first non-NaN group; codes from different inputs are offset so they never collide.",
    "group_multi_regression": "Argument order is (y, group, x, ...more), so any number of regressors can follow.",
    "densify": "Renumbers group codes 0, 1, 2, … per date.",
    "convert": "Uses the dataset's close: dollar2share divides, share2dollar multiplies.",
    "vec_filter": "Removes elements equal to `value` and returns a vector.",
}

OUT_OF_SCOPE = [
    ("Super alphas and combo operators (`combo_a`, `reduce_*`, `stats.*`)",
     "Your decision: the portfolio backtest and optimization lab replace them."),
    ("Consultant programme: payments, competitions, genius levels, Power Pool, forums", "Need WorldQuant's own programme."),
    ("WorldQuant's proprietary datasets", "Bring your own; see docs/DATA_FORMAT.md."),
    ("Regions and instruments other than Indian equities", "The data is NSE only."),
]

SETTINGS = [
    ("Region, instrument type", "Done", "IND equity only."),
    ("Universe", "Done", "TOP50 to TOP1000 and FNO on nse_master, by point-in-time liquidity rank."),
    ("Delay 0 and 1", "Done", "Fill assumptions are in SIMULATION_SEMANTICS.md."),
    ("Decay, truncation, pasteurization, NaN handling, unit handling, max trade, test period", "Done", ""),
    ("Neutralization by market, sector, industry, subindustry", "Done", "Sector and industry are today's Yahoo labels; subindustry equals industry."),
    ("Neutralization by slow, fast, slow + fast, reversion & momentum, crowding, statistical factors", "Differs",
     "Own factor definitions (SIMULATION_SEMANTICS.md); BRAIN's are proprietary."),
    ("Multi-statement expressions with variables", "Done", ""),
    ("Vector data fields", "Done", "Last four published quarters of profit, sales and operating profit."),
    ("Metrics: Sharpe, fitness, returns, turnover, drawdown, margin, PnL, long and short counts", "Done", "By year and in-sample / test, before and after costs."),
    ("Checks: Sharpe, fitness, turnover, weight, sub-universe, IS ladder, units", "Done", "Thresholds are US figures from secondary sources, editable."),
    ("Self-correlation check", "Planned (M5)", "Needs the alpha library."),
    ("Alpha library, batch simulation, correlation matrix, Data Explorer, Operators page, Python SDK", "Planned (M5)", ""),
    ("Portfolio backtest", "Planned (M6)", ""),
    ("Portfolio optimization, including RL", "Planned (M7–M8)", ""),
    ("Indian costs, F&O-only and long-only short modes", "Added", "Not in BRAIN."),
    ("Feature layer with look-ahead validation", "Added", "Not in BRAIN."),
]


def render() -> str:
    implemented = set(OPERATORS)
    planned = {name for names in BRAIN_OPERATORS.values() for name in names.split()}
    done = sum(name in implemented for name in planned)
    lines = [
        "# BRAIN parity",
        "",
        "Generated by `alphasim parity` from the operator registry; don't edit by hand.",
        "",
        "BRAIN's documentation is behind a login, so this list of its features comes from secondary sources and",
        "memory. **Differs** marks an operator written from a short public description: its definition here is",
        "documented and tested, but BRAIN's may differ in details. If you have BRAIN access, comparing its operator",
        "page against this list closes the remaining uncertainty.",
        "",
        f"**Operators:** {done} of {len(planned)} listed BRAIN operators implemented, "
        f"{sum(n in DIFFERS for n in planned if n in implemented)} of them with a noted difference. "
        f"{len(implemented - planned)} more operators are available.",
        "",
        "## Platform and settings",
        "",
        "| Feature | Status | Notes |",
        "|---|---|---|",
    ]
    lines += [f"| {feature} | {status} | {note} |" for feature, status, note in SETTINGS]
    lines += ["", "## Out of scope", "", "| Feature | Why |", "|---|---|"]
    lines += [f"| {feature} | {why} |" for feature, why in OUT_OF_SCOPE]
    for category, names in BRAIN_OPERATORS.items():
        lines += ["", f"## {category.replace('_', ' ').capitalize()} operators", "", "| Operator | Status | Notes |", "|---|---|---|"]
        for name in names.split():
            if name not in implemented:
                lines.append(f"| `{name}` | Missing | |")
            elif name in DIFFERS:
                lines.append(f"| `{OPERATORS[name].signature}` | Differs | {DIFFERS[name]} |")
            else:
                lines.append(f"| `{OPERATORS[name].signature}` | Done | |")
    extra = sorted(implemented - planned)
    if extra:
        lines += ["", "## Additional operators", "", "| Operator | Notes |", "|---|---|"]
        lines += [f"| `{OPERATORS[name].signature}` | {OPERATORS[name].doc} |" for name in extra]
    return "\n".join(lines) + "\n"


def parity_path() -> Path:
    return home() / "docs" / "PARITY.md"


def write() -> Path:
    path = parity_path()
    path.write_text(render(), encoding="utf-8")
    return path
