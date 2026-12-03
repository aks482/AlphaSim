"""Operators added in M4: hand-computed values and cross-checks against numpy, pandas and scipy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from alphasim.expr import Catalog, EvalContext, ExprErrors, analyze, evaluate
from alphasim.operators import OPERATORS

nan = np.nan


def fn(name):
    return OPERATORS[name].fn


def col(*values):
    return np.array(values, dtype=float)[:, None]


def row(*values):
    return np.array([values], dtype=float)


def same(actual, expected):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), atol=1e-9, equal_nan=True)


@pytest.fixture
def noisy():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(120, 5))
    x[rng.random(x.shape) < 0.05] = nan
    return x


# ------------------------------------------------------------ vector


V = np.array([[[1.0, 2.0, 3.0, nan], [nan, nan, nan, nan], [4.0, 0.0, 4.0, 8.0]]])  # 1 date x 3 stocks x 4


@pytest.mark.parametrize(
    "name, args, expected",
    [
        ("vec_count", (), row(3, 0, 4)),
        ("vec_sum", (), row(6, nan, 16)),
        ("vec_avg", (), row(2, nan, 4)),
        ("vec_max", (), row(3, nan, 8)),
        ("vec_min", (), row(1, nan, 0)),
        ("vec_range", (), row(2, nan, 8)),
        ("vec_stddev", (), row(1, nan, np.std([4, 0, 4, 8], ddof=1))),
        ("vec_ir", (), row(2, nan, 4 / np.std([4, 0, 4, 8], ddof=1))),
        ("vec_norm", (), row(6, nan, 16)),
        ("vec_powersum", (2.0,), row(14, nan, 96)),
        ("vec_percentage", (0.5,), row(2, nan, 4)),
        ("vec_choose", (0,), row(1, nan, 4)),
        ("vec_choose", (3,), row(nan, nan, 8)),
        ("vec_choose", (9,), row(nan, nan, nan)),
    ],
)
def test_vector_values(name, args, expected):
    same(fn(name)(V, *args), expected)


def test_vector_moments_match_pandas():
    values = [4.0, 0.0, 4.0, 8.0, 1.0]
    v = np.array(values)[None, None, :]
    same(fn("vec_skewness")(v), [[pd.Series(values).skew()]])
    same(fn("vec_kurtosis")(v), [[pd.Series(values).kurt()]])


def test_vec_filter_drops_a_value():
    same(fn("vec_avg")(fn("vec_filter")(V, 4.0)), row(2, nan, 4))


def test_vector_fields_need_a_vec_operator():
    fields = {"est": {"type": "vector", "unit": "price"}, "close": {"type": "matrix", "unit": "price"}}
    with pytest.raises(ExprErrors, match="Reduce it first"):
        analyze("ts_mean(est, 5)", Catalog(fields))
    with pytest.raises(ExprErrors, match="this is a vector"):
        analyze("vec_filter(est, value=0)", Catalog(fields))
    with pytest.raises(ExprErrors, match="needs a vector field"):
        analyze("vec_avg(close)", Catalog(fields))
    assert analyze("vec_sum(est) / close", Catalog(fields)).unit == "ratio"


def test_pasteurize_masks_vector_fields():
    class Source:
        fields = {"est": {"type": "vector", "unit": "price"}}

        def field(self, name):
            return np.ones((2, 2, 3))

    mask = np.array([[True, False], [True, True]])
    out = evaluate(analyze("vec_sum(est)", Catalog(Source.fields)), EvalContext(Source(), mask, pasteurize=True))
    same(out, [[3, nan], [3, 3]])


# ------------------------------------------------------------ time series


def test_ts_moment_matches_pandas(noisy):
    expected = pd.DataFrame(noisy).rolling(10, min_periods=5).apply(lambda s: ((s - s.mean()) ** 3).mean()).to_numpy()
    same(fn("ts_moment")(noisy, 10, 3), expected)


def test_ts_percentage_matches_pandas(noisy):
    expected = pd.DataFrame(noisy).rolling(10, min_periods=5).quantile(0.8).to_numpy()
    same(fn("ts_percentage")(noisy, 10, 0.8), expected)


def test_ts_entropy_by_hand():
    # [1, 2, 3, 4] in 2 buckets: two values each, entropy ln 2. A constant window has entropy 0.
    same(fn("ts_entropy")(col(1, 2, 3, 4), 4, 2)[-1], [np.log(2)])
    same(fn("ts_entropy")(col(5, 5, 5), 3, 4)[-1], [0])


def test_simple_time_series_by_hand():
    same(fn("ts_weighted_delay")(col(1, 3), 0.25), col(nan, 0.25 * 3 + 0.75 * 1))
    same(fn("ts_max_diff")(col(1, 3, 2), 3), col(nan, 0, -1))
    same(fn("ts_min_diff")(col(1, 3, 2), 3), col(nan, 2, 1))
    same(fn("ts_min_max_diff")(col(1, 3, 2), 3), col(nan, 1, 0))
    same(fn("ts_min_max_cps")(col(1, 3, 2), 3), col(nan, -2, 0))
    same(fn("kth_element")(col(1, nan, 3, nan), 4, 2), col(nan, nan, 1, 1))
    same(fn("kth_element")(col(1, nan, 3), 4, 1), col(1, 1, 3))
    same(fn("inst_tvr")(col(1, 2, 2, 4), 3), col(nan, nan, 1 / 4, 3 / 8))  # Needs 2 valid changes.
    same(fn("hump_decay")(col(10, 10.5, 12, 11.5), 0.1), col(10, 10, 12, 12))
    same(fn("ts_delta_limit")(col(0, 10, 10, 10), col(1, 1, 1, 1), 3), col(0, 3, 6, 9))


def test_ts_step_counts_sessions():
    class Context:
        shape = (3, 2)

    same(fn("ts_step")(2.0, context=Context()), [[2, 2], [4, 4], [6, 6]])


def test_jump_decay_damps_only_jumps():
    x = col(1, 1.1, 0.9, 1.0, 1.05, 5.0)
    out = fn("jump_decay")(x, 5, 0.5, 0.1)
    assert out[-1, 0] == pytest.approx(1.05 + 0.1 * (5.0 - 1.05))
    same(fn("jump_decay")(x, 5, 100.0, 0.1)[1:], x[1:])  # Nothing is a jump at a huge sensitivity.


def test_ts_theilsen_matches_scipy(noisy):
    x, y = noisy[:, 0], noisy[:, 1]
    out = fn("ts_theilsen")(y[:, None], x[:, None], 20)
    for t in (40, 80, 119):
        a, b = y[t - 19 : t + 1], x[t - 19 : t + 1]
        ok = ~np.isnan(a) & ~np.isnan(b)
        assert out[t, 0] == pytest.approx(stats.theilslopes(a[ok], b[ok]).slope)
    with pytest.raises(ValueError, match="up to 120"):
        fn("ts_theilsen")(noisy, noisy, 200)


def test_ts_poly_regression_degree_1_equals_ts_regression(noisy):
    y, x = noisy[:, :2], noisy[:, 2:4]
    same(fn("ts_poly_regression")(y, x, 30, 1)[40:], fn("ts_regression")(y, x, 30)[40:])


def test_ts_poly_regression_fits_a_parabola_exactly():
    x = np.linspace(-1, 2, 40)[:, None]
    y = 3 - 2 * x + 0.5 * x**2
    same(fn("ts_poly_regression")(y, x, 20, 2)[25:], np.zeros((15, 1)))
    assert np.abs(fn("ts_poly_regression")(y, x, 20, 1)[25:]).max() > 1e-3


def test_ts_partial_corr_matches_formula(noisy):
    x, y, z = noisy[:, :1], noisy[:, 1:2], noisy[:, 2:3]
    t = 100
    window = slice(t - 59, t + 1)
    frame = pd.DataFrame({"x": x[window, 0], "y": y[window, 0], "z": z[window, 0]}).dropna()
    residual_x = frame.x - np.polyval(np.polyfit(frame.z, frame.x, 1), frame.z)
    residual_y = frame.y - np.polyval(np.polyfit(frame.z, frame.y, 1), frame.z)
    # Pairwise correlations use pairwise-complete data, so allow a small gap from the joint-sample answer.
    assert fn("ts_partial_corr")(x, y, z, 60)[t, 0] == pytest.approx(np.corrcoef(residual_x, residual_y)[0, 1], abs=0.05)


def test_ts_co_moments_and_triple_corr_by_hand():
    a = np.array([1.0, 2.0, 3.0, 6.0])
    b = np.array([2.0, 1.0, 4.0, 3.0])
    c = np.array([0.0, 1.0, 1.0, 5.0])
    za, zb, zc = ((v - v.mean()) / v.std() for v in (a, b, c))
    same(fn("ts_co_skewness")(a[:, None], b[:, None], 4)[-1], [(za * zb**2).mean()])
    same(fn("ts_co_kurtosis")(a[:, None], b[:, None], 4)[-1], [(za * zb**3).mean()])
    same(fn("ts_triple_corr")(a[:, None], b[:, None], c[:, None], 4)[-1], [(za * zb * zc).mean()])


def test_rank_gmean_amean_diff_is_zero_when_inputs_agree(noisy):
    out = fn("ts_rank_gmean_amean_diff")(noisy, noisy * 2, 10)
    assert np.nanmax(np.abs(out)) < 1e-12
    assert np.nanmin(fn("ts_rank_gmean_amean_diff")(noisy, -noisy, 10)) < 0  # AM-GM: never positive.
    assert np.nanmax(fn("ts_rank_gmean_amean_diff")(noisy, -noisy, 10)) <= 1e-12


def test_ts_vector_proj_by_hand():
    x = col(1, 2, 3)
    y = col(1, 1, 2)
    beta = (1 * 1 + 2 * 1 + 3 * 2) / (1 + 1 + 4)
    same(fn("ts_vector_proj")(x, y, 3)[-1], [beta * 2])
    same(fn("ts_vector_neut")(x, y, 3)[-1], [3 - beta * 2])


def test_target_turnover_operators_respond_to_the_target(noisy):
    signal = np.where(np.isnan(noisy), 0.0, noisy)

    def turnover(w):
        n = w / np.abs(w).sum(axis=1, keepdims=True)
        return np.abs(np.diff(n[40:], axis=0)).sum(axis=1).mean()

    low = fn("ts_target_tvr_decay")(signal, 0, 1, 0.1)
    high = fn("ts_target_tvr_decay")(signal, 0, 1, 1.0)
    assert turnover(low) < turnover(high)
    low = fn("ts_target_tvr_hump")(signal, 0, 0.5, 0.05)
    assert turnover(low) < turnover(signal)
    capped = fn("ts_target_tvr_delta_limit")(signal, np.ones_like(signal), 0, 1, 0.1)
    assert turnover(capped) < turnover(signal)


# ------------------------------------------------------------ cross-sectional


def test_multi_regression_matches_least_squares():
    rng = np.random.default_rng(1)
    x1, x2, noise = rng.normal(size=(3, 1, 30))
    y = 1 + 2 * x1 - x2 + noise
    out = fn("multi_regression")(y, x1, x2)
    design = np.column_stack([np.ones(30), x1[0], x2[0]])
    coef = np.linalg.lstsq(design, y[0], rcond=None)[0]
    same(out[0], y[0] - design @ coef)


def test_rank_by_side_by_hand():
    same(fn("rank_by_side")(row(-3, -1, 0, 2, 5, nan)), row(-1, -0.5, 0, 0.5, 1, nan))


def test_generalized_rank():
    x = row(1, 2, 4)
    same(fn("generalized_rank")(x, 1), (3 * x - x.sum()) / 2)
    same(fn("generalized_rank")(x, 0), row(-1, 0, 1))


def test_scale_down_and_rank_gmean():
    same(fn("scale_down")(row(2, 4, 6, nan)), row(0, 0.5, 1, nan))
    same(fn("scale_down")(row(nan, nan)), row(nan, nan))
    same(fn("rank_gmean_amean_diff")(row(1, 2, 3), row(10, 20, 30)), row(0, 0, 0))


# ------------------------------------------------------------ group

G = row(0, 0, 0, 1, 1)


def test_group_values_by_hand():
    x = row(1, 2, 9, 4, nan)
    same(fn("group_percentage")(x, G, 0.5), row(2, 2, 2, 4, nan))
    same(fn("group_extra")(x, row(1, 1, 1, 1, 1), G), row(1, 2, 9, 4, 4))
    same(fn("group_vector_proj")(row(1, 2, 3, 4, 5), row(1, 1, 1, 2, 1), G), row(2, 2, 2, 5.2, 2.6))
    same(fn("densify")(row(5, 5, 9, nan, 2)), row(1, 1, 2, nan, 0))


def test_group_multi_regression_runs_per_group():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(1, 20))
    y = np.where(np.arange(20) < 10, 1 + 2 * x, -3 + 0.5 * x)
    groups = (np.arange(20) >= 10).astype(float)[None, :]
    same(fn("group_multi_regression")(y, groups, x), np.zeros((1, 20)))
    assert np.abs(fn("multi_regression")(y, x)).max() > 0.1


def test_group_coalesce_and_cartesian_product():
    a = row(0, nan, 1, nan)
    b = row(0, 0, 1, nan)
    out = fn("group_coalesce")(a, b)
    assert out[0, 0] == 0 and out[0, 2] == 1 and np.isnan(out[0, 3])
    assert out[0, 1] not in (0, 1)  # A code from b never collides with a's codes.
    product = fn("group_cartesian_product")(row(0, 0, 1, 1), row(0, 1, 0, 1))
    assert len(set(product[0])) == 4


# ------------------------------------------------------------ transformational


def test_convert_uses_close():
    class Source:
        fields = {"close": {"type": "matrix", "unit": "price"}, "adv20": {"type": "matrix", "unit": "currency"}}

        def field(self, name):
            return np.full((1, 2), 50.0) if name == "close" else np.array([[100.0, 200.0]])

    context = EvalContext(Source(), np.ones((1, 2), dtype=bool), pasteurize=False)
    same(evaluate(analyze("convert(adv20)", Catalog(Source.fields)), context), [[2, 4]])
    same(evaluate(analyze('convert(close, mode="share2dollar")', Catalog(Source.fields)), context), [[2500, 2500]])
