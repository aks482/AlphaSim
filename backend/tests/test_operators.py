"""Every operator: hand-computed values, pandas cross-checks, and registry-wide guarantees."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from alphasim.expr import Catalog, EvalContext, analyze, evaluate
from alphasim.expr.errors import ExprErrors
from alphasim.operators import OPERATORS
from alphasim.operators.timeseries import half

nan = np.nan


def col(*values):
    """One stock over several dates."""
    return np.array(values, dtype=float)[:, None]


def row(*values):
    """Several stocks on one date."""
    return np.array([values], dtype=float)


def fn(name):
    return OPERATORS[name].fn


def same(actual, expected):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), atol=1e-9, equal_nan=True)


# ------------------------------------------------------------ hand-computed values

TIME_SERIES_CASES = [
    ("ts_mean", (col(1, 2, 3, 4), 2), col(1, 1.5, 2.5, 3.5)),
    ("ts_mean", (col(1, nan, 3, nan), 2), col(1, 1, 3, 3)),
    ("ts_mean", (col(1, 2, 3, 4, 5), 4), col(nan, 1.5, 2, 2.5, 3.5)),
    ("ts_sum", (col(1, 2, 3), 2), col(1, 3, 5)),
    ("ts_std_dev", (col(1, 3, 5), 2), col(nan, np.sqrt(2), np.sqrt(2))),
    ("ts_std_dev", (col(2, 2, 2), 2), col(nan, 0, 0)),
    ("ts_min", (col(3, 1, 2), 2), col(3, 1, 1)),
    ("ts_max", (col(3, 1, 2), 2), col(3, 3, 2)),
    ("ts_median", (col(1, 9, 2), 3), col(nan, 5, 2)),
    ("ts_product", (col(2, 3, 4), 2), col(2, 6, 12)),
    ("ts_count_nans", (col(1, nan, nan, 4), 2), col(0, 1, 2, 1)),
    ("ts_delay", (col(1, 2, 3), 1), col(nan, 1, 2)),
    ("ts_delay", (col(1, 2), 5), col(nan, nan)),
    ("ts_delta", (col(1, 3, 6), 1), col(nan, 2, 3)),
    ("ts_return", (col(100, 110), 1), col(nan, 0.1)),
    ("ts_return", (col(1, np.e), 1, 2), col(nan, 1)),
    ("ts_av_diff", (col(1, 3), 2), col(0, 1)),
    ("ts_zscore", (col(1, 3, 5), 2), col(nan, 1 / np.sqrt(2), 1 / np.sqrt(2))),
    ("ts_zscore", (col(2, 2, 2), 2), col(nan, nan, nan)),
    ("ts_ir", (col(1, 3), 2), col(nan, 2 / np.sqrt(2))),
    ("ts_scale", (col(1, 3, 2), 3), col(nan, 1, 0.5)),
    ("ts_scale", (col(1, 3, 2), 3, 1.0), col(nan, 2, 1.5)),
    ("ts_rank", (col(1, 3, 2), 3), col(nan, 1, 0.5)),
    ("ts_rank", (col(2, 2, 2), 3), col(nan, 0.5, 0.5)),
    ("ts_rank", (col(1, 3, nan), 3), col(nan, 1, nan)),
    ("ts_arg_max", (col(1, 3, 2), 3), col(nan, 0, 1)),
    ("ts_arg_min", (col(3, 1, 2), 3), col(nan, 0, 1)),
    ("ts_arg_max", (col(3, 3), 2), col(0, 0)),
    ("ts_decay_linear", (col(1, 2, 3), 2), col(1, 5 / 3, 8 / 3)),
    ("ts_decay_exp_window", (col(1, 2), 2, 0.5), col(1, 2.5 / 1.5)),
    ("ts_backfill", (col(1, nan, nan, nan), 3), col(1, 1, 1, nan)),
    ("ts_backfill", (col(1, 2, nan), 3, 2), col(1, 2, 1)),
    ("days_from_last_change", (col(5, 5, 6, 6, 6),), col(0, 1, 0, 1, 2)),
    ("days_from_last_change", (col(5, nan, 5, 6),), col(0, nan, 1, 0)),
    ("last_diff_value", (col(1, 1, 2, 2), 4), col(nan, nan, 1, 1)),
    ("last_diff_value", (col(1, 1, 2, 2), 1), col(nan, nan, nan, nan)),
]


@pytest.mark.parametrize("name, args, expected", TIME_SERIES_CASES)
def test_time_series_values(name, args, expected):
    same(fn(name)(*args), expected)


def test_ts_quantile_keeps_extremes_finite():
    out = fn("ts_quantile")(col(1, 2, 3), 3)
    assert np.isfinite(out[1:]).all()
    same(out[2], [stats.norm.ppf(1 - 1 / 6)])


def test_ts_quantile_rejects_unknown_driver():
    with pytest.raises(ValueError, match="driver"):
        fn("ts_quantile")(col(1, 2), 2, "bad")


def test_hump_holds_small_changes_and_limits_large_ones():
    x = np.array([[1.0, 1.0], [1.05, 1.0], [2.0, 1.0]])
    out = fn("hump")(x, 0.1)
    same(out[1], [1.0, 1.0])  # Change of 0.05 is under 0.1 * 2.05.
    same(out[2], [1.3, 1.0])  # Change of 1.0 is limited to 0.1 * 3.


def test_ts_regression_recovers_known_line():
    x = col(1, 2, 3, 4, 5)
    y = 2 * x + 1
    regress = fn("ts_regression")
    same(regress(y, x, 5, 0, 2)[-1], [2.0])
    same(regress(y, x, 5, 0, 1)[-1], [1.0])
    same(regress(y, x, 5, 0, 0)[-1], [0.0])
    same(regress(y, x, 5, 0, 3)[-1], [11.0])
    same(regress(y, x, 5, 0, 6)[-1], [1.0])


def test_ts_regression_statistics_match_scipy():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 1))
    y = 0.5 * x + rng.normal(size=(30, 1))
    fit = stats.linregress(x[:, 0], y[:, 0])
    regress = fn("ts_regression")
    assert regress(y, x, 30, 0, 2)[-1, 0] == pytest.approx(fit.slope)
    assert regress(y, x, 30, 0, 1)[-1, 0] == pytest.approx(fit.intercept)
    assert regress(y, x, 30, 0, 6)[-1, 0] == pytest.approx(fit.rvalue**2)
    assert regress(y, x, 30, 0, 8)[-1, 0] == pytest.approx(fit.stderr)
    assert regress(y, x, 30, 0, 9)[-1, 0] == pytest.approx(fit.intercept_stderr)


def test_ts_regression_rejects_negative_lag():
    with pytest.raises(ValueError, match="future"):
        fn("ts_regression")(col(1, 2), col(1, 2), 2, -1)


ROW = row(1, 2, 3, nan)
CROSS_SECTION_CASES = [
    ("rank", (ROW,), row(0, 0.5, 1, nan)),
    ("rank", (row(1, 1, 2),), row(0.25, 0.25, 1)),
    ("rank", (row(5, nan),), row(0.5, nan)),
    ("zscore", (ROW,), row(-1, 0, 1, nan)),
    ("zscore", (row(2, 2),), row(nan, nan)),
    ("scale", (row(1, -3, nan),), row(0.25, -0.75, nan)),
    ("scale", (row(1, -3), 2.0), row(0.5, -1.5)),
    ("scale", (row(1, 3, -2), 1.0, 2.0, 1.0), row(0.5, 1.5, -1)),
    ("normalize", (ROW,), row(-1, 0, 1, nan)),
    ("normalize", (row(1, 2, 6), True), row(-2 / np.sqrt(7), -1 / np.sqrt(7), 3 / np.sqrt(7))),
    ("normalize", (row(0, 10), False, 1.0), row(-1, 1)),
    ("winsorize", (row(0, 0, 0, 0, 100), 1.0), row(0, 0, 0, 0, 20 + np.std([0, 0, 0, 0, 100], ddof=1))),
    ("one_side", (row(1, -1, nan),), row(1, 0, nan)),
    ("one_side", (row(1, -1), "short"), row(0, -1)),
    ("vector_proj", (row(1, 2), row(1, 1)), row(1.5, 1.5)),
    ("vector_neut", (row(1, 2), row(1, 1)), row(-0.5, 0.5)),
]


@pytest.mark.parametrize("name, args, expected", CROSS_SECTION_CASES)
def test_cross_section_values(name, args, expected):
    np.testing.assert_allclose(fn(name)(*args), expected, atol=1e-3, equal_nan=True)


def test_quantile_is_symmetric_and_finite():
    out = fn("quantile")(row(1, 2, 3, 4))
    assert np.isfinite(out).all()
    assert out[0, 0] == pytest.approx(-out[0, 3])


def test_regression_neut_removes_the_factor():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(1, 40))
    y = 3 * x + rng.normal(size=(1, 40))
    residual = fn("regression_neut")(y, x)
    assert np.corrcoef(residual[0], x[0])[0, 1] == pytest.approx(0, abs=1e-9)
    same(residual + fn("regression_proj")(y, x), y)


def test_truncate_caps_share_of_total():
    out = fn("truncate")(row(10, 1, 1, 1, 1, 1, 1, 1, 1, 1), 0.2)
    assert np.abs(out).max() / np.abs(out).sum() <= 0.2 + 1e-9


G = row(0, 0, 1, 1, nan)
X = row(1, 3, 10, 20, 5)
GROUP_CASES = [
    ("group_neutralize", (X, G), row(-1, 1, -5, 5, nan)),
    ("group_rank", (X, G), row(0, 1, 0, 1, nan)),
    ("group_rank", (row(7, 9), row(0, 1)), row(0.5, 0.5)),
    ("group_zscore", (X, G), row(-1 / np.sqrt(2), 1 / np.sqrt(2), -1 / np.sqrt(2), 1 / np.sqrt(2), nan)),
    ("group_zscore", (row(7, 9), row(0, 1)), row(nan, nan)),
    ("group_scale", (X, G), row(0.25, 0.75, 1 / 3, 2 / 3, nan)),
    ("group_sum", (X, G), row(4, 4, 30, 30, nan)),
    ("group_max", (X, G), row(3, 3, 20, 20, nan)),
    ("group_min", (X, G), row(1, 1, 10, 10, nan)),
    ("group_median", (X, G), row(2, 2, 15, 15, nan)),
    ("group_std_dev", (X, G), row(np.sqrt(2), np.sqrt(2), np.sqrt(50), np.sqrt(50), nan)),
    ("group_count", (X, G), row(2, 2, 2, 2, nan)),
    ("group_mean", (X, np.ones(X.shape), G), row(2, 2, 15, 15, nan)),
    ("group_mean", (row(1, 3), row(3, 1), row(0, 0)), row(1.5, 1.5)),
    ("group_normalize", (X, G), row(-0.5, 0.5, -0.5, 0.5, nan)),
]


@pytest.mark.parametrize("name, args, expected", GROUP_CASES)
def test_group_values(name, args, expected):
    same(fn(name)(*args), expected)


def test_group_backfill_fills_only_gaps():
    x = np.array([[1.0, 3.0, 100.0], [nan, 3.0, 100.0]])
    g = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    out = fn("group_backfill")(x, g, 2, 4.0)
    same(out[0], x[0])
    assert out[1, 0] == pytest.approx(7 / 3)
    same(out[1, 1:], x[1, 1:])


LOGIC_CASES = [
    ("less", (row(1, 2, nan), row(2, 2, 2)), row(1, 0, nan)),
    ("less_equal", (row(1, 2, 3), row(2, 2, 2)), row(1, 1, 0)),
    ("greater", (row(1, 2, nan), row(2, 1, 2)), row(0, 1, nan)),
    ("greater_equal", (row(1, 2), row(2, 2)), row(0, 1)),
    ("equal", (row(1, 2), row(1, 3)), row(1, 0)),
    ("not_equal", (row(1, 2), row(1, 3)), row(0, 1)),
    ("and", (row(1, 1, 0, nan), row(1, 0, 0, 1)), row(1, 0, 0, nan)),
    ("or", (row(1, 1, 0, nan), row(1, 0, 0, 1)), row(1, 1, 0, nan)),
    ("not", (row(1, 0, -1, nan),), row(0, 1, 1, nan)),
    ("if_else", (row(1, 0, nan), row(5, 5, 5), row(9, 9, 9)), row(5, 9, nan)),
    ("is_nan", (row(1, nan),), row(0, 1)),
]


@pytest.mark.parametrize("name, args, expected", LOGIC_CASES)
def test_logic_values(name, args, expected):
    same(fn(name)(*args), expected)


ARITHMETIC_CASES = [
    ("add", (row(1, nan), row(2, 2)), row(3, nan)),
    ("add", (row(1, nan), row(2, 2), row(3, 3)), row(6, nan)),
    ("subtract", (row(5), row(2)), row(3)),
    ("multiply", (row(2, nan), row(3, 3)), row(6, nan)),
    ("divide", (row(6), row(3)), row(2)),
    ("power", (row(2), row(3)), row(8)),
    ("signed_power", (row(-4, 4), row(0.5, 0.5)), row(-2, 2)),
    ("abs", (row(-2),), row(2)),
    ("sign", (row(-2, 0, 3, nan),), row(-1, 0, 1, nan)),
    ("sqrt", (row(9),), row(3)),
    ("log", (row(np.e, 0, -1),), row(1, nan, nan)),
    ("exp", (row(0),), row(1)),
    ("inverse", (row(4),), row(0.25)),
    ("reverse", (row(2),), row(-2)),
    ("max", (row(1, 5), row(3, 2)), row(3, 5)),
    ("min", (row(1, 5), row(3, 2)), row(1, 2)),
    ("s_log_1p", (row(-(np.e - 1), np.e - 1),), row(-1, 1)),
    ("sigmoid", (row(0),), row(0.5)),
    ("tanh", (row(0),), row(0)),
    ("arc_tan", (row(1),), row(np.pi / 4)),
    ("round", (row(1.4, 1.6),), row(1, 2)),
    ("floor", (row(1.6),), row(1)),
    ("ceil", (row(1.1),), row(2)),
    ("nan_mask", (row(1, 2, 3), row(1, -1, nan)), row(1, nan, nan)),
    ("nan_out", (row(-5, 0, 5),), row(nan, 0, nan)),
    ("purify", (row(np.inf, 1),), row(nan, 1)),
    ("replace", (row(1, 2), 1.0, 9.0), row(9, 2)),
    ("to_nan", (row(0, 1),), row(nan, 1)),
    ("to_nan", (row(0, 1), 0.0, True), row(0, nan)),
]


@pytest.mark.parametrize("name, args, expected", ARITHMETIC_CASES)
def test_arithmetic_values(name, args, expected):
    same(fn(name)(*args), expected)


def test_filter_argument_treats_nan_as_neutral():
    same(fn("add")(row(1, nan), row(2, 2), filter=True), row(3, 2))
    same(fn("multiply")(row(2, nan), row(3, 3), filter=True), row(6, 3))
    same(fn("subtract")(row(nan), row(2), filter=True), row(-2))


TRANSFORM_CASES = [
    ("clamp", (row(-5, 0, 5), -1.0, 1.0), row(-1, 0, 1)),
    ("clamp", (row(-5, 0, 5), -1.0, 1.0, True), row(-5, nan, 5)),
    ("tail", (row(-5, 0, 5), -1.0, 1.0, 9.0), row(-5, 9, 5)),
    ("left_tail", (row(-1, 1), 0.0), row(-1, nan)),
    ("right_tail", (row(-1, 1), 0.0), row(nan, 1)),
    ("bucket", (row(0.1, 0.5, 1.0, nan), "0,1,0.5"), row(0, 1, 1, nan)),
    ("bucket", (row(-9, 3, 99), "", "0,2,4,6"), row(0, 1, 2)),
    ("filter", (col(1, 2, 3), "1,0.5"), col(nan, 2.5, 4)),
    ("keep", (col(1, 2, 3, 4), col(1, 0, 0, 0), 2), col(1, 2, nan, nan)),
]


@pytest.mark.parametrize("name, args, expected", TRANSFORM_CASES)
def test_transform_values(name, args, expected):
    same(fn(name)(*args), expected)


def test_trade_when_enters_holds_and_exits():
    enter = col(0, 1, 0, 0, 1)
    alpha = col(10, 20, 30, 40, 50)
    exit_ = col(0, 0, 0, 1, 0)
    same(fn("trade_when")(enter, alpha, exit_), col(nan, 20, 20, nan, 50))


def test_trade_when_never_exits_with_negative_constant():
    same(fn("trade_when")(col(1, 0), col(5, 6), col(-1, -1)), col(5, 5))


def test_bucket_requires_exactly_one_definition():
    with pytest.raises(ValueError, match="exactly one"):
        fn("bucket")(row(1.0))
    with pytest.raises(ValueError, match="increasing"):
        fn("bucket")(row(1.0), "", "3,1")


# ------------------------------------------------------------ pandas and scipy cross-checks


@pytest.fixture(scope="module")
def noisy():
    """60 sessions x 6 stocks of random values with scattered NaNs."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 6))
    x[rng.random(x.shape) < 0.1] = np.nan
    return x


@pytest.mark.parametrize(
    "name, method, floor",
    [
        ("ts_mean", "mean", 1), ("ts_sum", "sum", 1), ("ts_std_dev", "std", 2), ("ts_min", "min", 1), ("ts_max", "max", 1),
        ("ts_median", "median", 1), ("ts_skewness", "skew", 3), ("ts_kurtosis", "kurt", 4),
    ],
)
@pytest.mark.parametrize("d", [2, 5, 20])
def test_rolling_stats_match_pandas(noisy, name, method, floor, d):
    if half(d, floor) > d:  # The window can never hold enough values for this statistic.
        assert np.isnan(fn(name)(noisy, d)).all()
        return
    expected = getattr(pd.DataFrame(noisy).rolling(d, min_periods=half(d, floor)), method)().to_numpy()
    np.testing.assert_allclose(fn(name)(noisy, d), expected, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("d", [5, 20])
def test_rolling_correlation_and_covariance_match_pandas(noisy, d):
    y = noisy[::-1]
    a, b = pd.DataFrame(noisy), pd.DataFrame(y)
    minimum = half(d, 2)
    np.testing.assert_allclose(fn("ts_corr")(noisy, y, d), a.rolling(d, min_periods=minimum).corr(b).to_numpy(), atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(fn("ts_covariance")(y, noisy, d), b.rolling(d, min_periods=minimum).cov(a).to_numpy(), atol=1e-9, equal_nan=True)


def test_ts_rank_matches_pandas(noisy):
    d = 10
    ranks = pd.DataFrame(noisy).rolling(d, min_periods=half(d, 2)).rank()
    counts = pd.DataFrame(noisy).rolling(d, min_periods=half(d, 2)).count()
    np.testing.assert_allclose(fn("ts_rank")(noisy, d), ((ranks - 1) / (counts - 1)).to_numpy(), atol=1e-9, equal_nan=True)


def test_cross_sectional_rank_matches_pandas(noisy):
    frame = pd.DataFrame(noisy)
    expected = ((frame.rank(axis=1) - 1).div(frame.count(axis=1) - 1, axis=0)).to_numpy()
    np.testing.assert_allclose(fn("rank")(noisy), expected, atol=1e-9, equal_nan=True)


def test_zscore_matches_pandas(noisy):
    frame = pd.DataFrame(noisy)
    expected = frame.sub(frame.mean(axis=1), axis=0).div(frame.std(axis=1), axis=0).to_numpy()
    np.testing.assert_allclose(fn("zscore")(noisy), expected, atol=1e-9, equal_nan=True)


def test_group_neutralize_matches_pandas(noisy):
    groups = np.tile(np.array([0.0, 0, 0, 1, 1, 2]), (len(noisy), 1))
    frame = pd.DataFrame(noisy)
    expected = frame.T.groupby(groups[0]).transform(lambda s: s - s.mean()).T.to_numpy()
    np.testing.assert_allclose(fn("group_neutralize")(noisy, groups), expected, atol=1e-9, equal_nan=True)


# ------------------------------------------------------------ guarantees for every operator


class FakeSource:
    """Field access over random data. `future_seed` replaces everything after `cutoff`."""

    NUMERIC = {
        "open": "price", "close": "price", "high": "price", "low": "price", "vwap": "price",
        "volume": "shares", "adv20": "currency", "cap": "currency", "returns": "ratio",
        "eps_reported": "currency_per_share", "eps_surprise_pct": "percent",
    }
    T, N = 80, 12

    def __init__(self, cutoff=None, future_seed=None):
        self.data = {}
        for i, name in enumerate(self.NUMERIC):
            values = self._values(name, 100 + i)
            if cutoff is not None:
                values[cutoff + 1 :] = self._values(name, future_seed + i)[cutoff + 1 :]
            self.data[name] = values
        self.fields = {name: {"type": "matrix", "unit": unit} for name, unit in self.NUMERIC.items()}
        self.fields["sector"] = {"type": "group", "unit": "group"}
        self.data["sector"] = np.tile(np.arange(self.N) % 3, (self.T, 1)).astype(float)
        # A vector field: four values per stock and date, some missing.
        rng = np.random.default_rng(7)
        estimates = rng.normal(1.0, 0.5, (self.T, self.N, 4))
        estimates[rng.random(estimates.shape) < 0.2] = np.nan
        if cutoff is not None:
            future = np.random.default_rng(future_seed).normal(1.0, 0.5, (self.T, self.N, 4))
            estimates[cutoff + 1 :] = future[cutoff + 1 :]
        self.fields["eps_estimates"] = {"type": "vector", "unit": "currency_per_share"}
        self.data["eps_estimates"] = estimates

    def _values(self, name, seed):
        rng = np.random.default_rng(seed)
        values = rng.normal(0.5, 1.0, (self.T, self.N))
        if name in ("close", "open", "high", "low", "vwap", "volume", "adv20", "cap"):
            values = np.abs(values) + 1.0
        values[rng.random(values.shape) < 0.05] = np.nan
        return values

    def field(self, name):
        return self.data[name]


def run_example(name: str, source: FakeSource) -> np.ndarray:
    analysis = analyze(OPERATORS[name].example, Catalog(source.fields))
    context = EvalContext(source, np.ones((source.T, source.N), dtype=bool), pasteurize=False)
    return evaluate(analysis, context)


ALL_OPERATORS = sorted(OPERATORS)


@pytest.mark.parametrize("name", ALL_OPERATORS)
def test_operator_is_documented_with_a_working_example(name):
    operator = OPERATORS[name]
    assert len(operator.doc) > 5
    analysis = analyze(operator.example, Catalog(FakeSource().fields))
    assert name in analysis.operators_used, f"{name}'s example doesn't use {name}"


@pytest.mark.parametrize("name", ALL_OPERATORS)
def test_no_look_ahead(name):
    """Replacing all data after day T must not change any value on or before day T."""
    for cutoff in (20, 40, 60):
        full = run_example(name, FakeSource())
        changed = run_example(name, FakeSource(cutoff=cutoff, future_seed=999))
        np.testing.assert_array_equal(full[: cutoff + 1], changed[: cutoff + 1], err_msg=f"{name} looked ahead at T={cutoff}")


@pytest.mark.parametrize("name", ALL_OPERATORS)
def test_output_shape_and_no_infinities(name):
    source = FakeSource()
    out = run_example(name, source)
    assert out.shape == (source.T, source.N)
    assert not np.isinf(out).any()


@pytest.mark.parametrize("name", ALL_OPERATORS)
def test_inputs_are_not_modified(name):
    source = FakeSource()
    before = {k: v.copy() for k, v in source.data.items()}
    run_example(name, source)
    for key, values in before.items():
        np.testing.assert_array_equal(source.data[key], values, err_msg=f"{name} modified {key}")


@pytest.mark.parametrize("name", ALL_OPERATORS)
def test_all_nan_input_gives_no_crash(name):
    source = FakeSource()
    for key in FakeSource.NUMERIC:
        source.data[key] = np.full((source.T, source.N), np.nan)
    source.data["eps_estimates"] = np.full((source.T, source.N, 4), np.nan)
    assert run_example(name, source).shape == (source.T, source.N)


def test_division_by_zero_is_nan_not_infinity():
    source = FakeSource()
    analysis = analyze("close / (close - close)", Catalog(source.fields))
    out = evaluate(analysis, EvalContext(source, np.ones((source.T, source.N), dtype=bool), pasteurize=False))
    assert np.isnan(out).all()


def test_pasteurize_hides_fields_outside_universe():
    source = FakeSource()
    universe = np.zeros((source.T, source.N), dtype=bool)
    universe[:, :6] = True
    analysis = analyze("close", Catalog(source.fields))
    masked = evaluate(analysis, EvalContext(source, universe, pasteurize=True))
    assert np.isnan(masked[:, 6:]).all()
    raw = evaluate(analysis, EvalContext(source, universe, pasteurize=False))
    assert not np.isnan(raw[:, 6:]).all()


def test_shared_subexpressions_are_computed_once():
    source = FakeSource()
    calls = []
    original = OPERATORS["ts_mean"]
    OPERATORS["ts_mean"] = SimpleNamespace(**{**original.__dict__, "fn": lambda *a: calls.append(1) or original.fn(*a)})
    try:
        analysis = analyze("ts_mean(close, 5) + ts_mean(close, 5)", Catalog(source.fields))
        evaluate(analysis, EvalContext(source, np.ones((source.T, source.N), dtype=bool), pasteurize=False))
    finally:
        OPERATORS["ts_mean"] = original
    assert len(calls) == 1


def test_operator_value_error_points_at_the_call():
    source = FakeSource()
    text = "rank(close) + ts_quantile(close, 5, driver='bad')"
    analysis = analyze(text, Catalog(source.fields))
    with pytest.raises(ExprErrors) as caught:
        evaluate(analysis, EvalContext(source, np.ones((source.T, source.N), dtype=bool), pasteurize=False))
    error = caught.value.errors[0]
    assert text[error.start : error.end].startswith("ts_quantile")


def test_variables_compute_like_their_inline_form():
    source = FakeSource()
    universe = np.ones((source.T, source.N), dtype=bool)
    catalog = Catalog(source.fields)
    inline = evaluate(analyze("rank(close) - rank(volume)", catalog), EvalContext(source, universe, False))
    named = evaluate(analyze("a = rank(close); b = rank(volume); a - b", catalog), EvalContext(source, universe, False))
    np.testing.assert_array_equal(inline, named)
