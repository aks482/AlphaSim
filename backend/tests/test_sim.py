"""Simulator correctness: hand-worked accounting, timing, no look-ahead, and known-answer markets."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from alphasim.api.app import app
from alphasim.data.curate import curate
from alphasim.data.panels import Panel, build_panels
from alphasim.data.synthetic import write_synthetic_dataset
from alphasim.expr import Catalog, EvalContext, ExprErrors, analyze, evaluate
from alphasim.sim import kernels
from alphasim.sim.checks import ladder_sharpes, run_checks
from alphasim.sim.metrics import fitness, max_drawdown, sharpe, summarize
from alphasim.sim.pipeline import shift_by_delay
from alphasim.sim.run import ledger, simulate, simulate_alpha, stock_detail
from alphasim.sim.settings import CheckThresholds, CostSettings, SimSettings

nan = np.nan
BASE = dict(dataset="synth", start="2015-01-01", test_period_months=12)


def settings(**changes) -> SimSettings:
    return SimSettings(**{**BASE, **changes})


# ------------------------------------------------------------ metrics by hand


def test_sharpe_by_hand():
    pnl = np.array([1.0, 2.0, 3.0])
    assert sharpe(pnl) == pytest.approx(2.0 / 1.0 * math.sqrt(252))


def test_sharpe_of_constant_pnl_is_zero_not_infinite():
    assert sharpe(np.ones(10)) == 0.0
    assert sharpe(np.array([1.0])) == 0.0


def test_fitness_formula():
    assert fitness(2.0, 0.16, 0.25) == pytest.approx(2.0 * math.sqrt(0.16 / 0.25))
    # Turnover below 12.5% doesn't raise fitness any further.
    assert fitness(2.0, 0.16, 0.01) == pytest.approx(2.0 * math.sqrt(0.16 / 0.125))
    assert fitness(2.0, -0.16, 0.25) == pytest.approx(2.0 * math.sqrt(0.16 / 0.25))


def test_max_drawdown_by_hand():
    assert max_drawdown(np.array([10.0, -3.0, -4.0, 5.0, -1.0])) == pytest.approx(7.0)
    assert max_drawdown(np.array([-5.0, 2.0])) == pytest.approx(5.0)
    assert max_drawdown(np.array([1.0, 1.0])) == 0.0


def test_summarize_by_hand():
    pnl = np.array([100.0, -50.0, 150.0, 0.0])
    traded = np.array([200.0, 100.0, 100.0, 0.0])
    m = summarize(pnl, traded, np.array([2, 2, 2, 2]), np.array([1, 1, 1, 1]), book=1000.0)
    assert m["returns"] == pytest.approx(50.0 * 252 / 500.0)
    assert m["turnover"] == pytest.approx(100.0 / 1000.0)
    assert m["margin_bps"] == pytest.approx(200.0 / 400.0 * 1e4)
    assert m["drawdown"] == pytest.approx(50.0 / 500.0)
    assert m["long_count"] == 2 and m["short_count"] == 1
    assert m["win_rate"] == pytest.approx(0.5)


def test_cost_rates_by_hand():
    c = CostSettings(slippage_bps=0.0)
    common = (0.322 + 0.01) * 1.18 + 10.0
    assert c.sell_rate * 1e4 == pytest.approx(common)
    assert c.buy_rate * 1e4 == pytest.approx(common + 1.5)


def test_ladder_uses_only_windows_with_enough_history():
    assert set(ladder_sharpes(np.random.default_rng(0).normal(size=252 * 3 + 5))) == {2, 3}
    assert ladder_sharpes(np.ones(100)) == {}


# ------------------------------------------------------------ weights


def test_delay_shifts_signal_forward():
    a = np.array([[1.0], [2.0], [3.0]])
    np.testing.assert_array_equal(shift_by_delay(a, 1), [[nan], [1.0], [2.0]])
    np.testing.assert_array_equal(shift_by_delay(a, 0), a)


def test_linear_decay_by_hand():
    a = np.array([[1.0], [2.0], [3.0], [nan]])
    out = kernels.linear_decay(a, 2)
    np.testing.assert_allclose(out[:3, 0], [1.0, 5 / 3, 8 / 3])
    assert np.isnan(out[3, 0])


def test_hold_last_stops_when_leaving_universe():
    a = np.array([[1.0], [nan], [nan], [nan]])
    universe = np.array([[True], [True], [False], [True]])
    np.testing.assert_array_equal(kernels.hold_last(a, universe), [[1.0], [1.0], [nan], [nan]])


def test_to_weights_scales_and_keeps_side_totals():
    w, _ = kernels.to_weights(np.array([[3.0, 1.0, -2.0, -2.0]]), 0.0)
    np.testing.assert_allclose(w, [[0.375, 0.125, -0.25, -0.25]])


def test_to_weights_caps_and_redistributes():
    w, undeployed = kernels.to_weights(np.array([[10.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]]), 0.2)
    assert np.abs(w).max() <= 0.2 + 1e-9
    assert w[w > 0].sum() == pytest.approx(13 / 17)
    assert w[0, 0] == pytest.approx(0.2)
    assert undeployed == 0


def test_to_weights_reports_when_cap_leaves_book_undeployed():
    w, undeployed = kernels.to_weights(np.array([[1.0, 1.0, -1.0, -1.0]]), 0.1)  # 4 stocks * 10% < 100%.
    np.testing.assert_allclose(w, [[0.1, 0.1, -0.1, -0.1]])
    assert undeployed == 1


def test_to_weights_handles_all_nan_and_keeps_zero():
    w, _ = kernels.to_weights(np.array([[nan, nan], [0.0, 0.0]]), 0.1)
    np.testing.assert_array_equal(w, np.zeros((2, 2)))


def neutralize(a, *levels):
    return kernels.neutralize_levels(np.array([a], dtype=float), np.array([[level] for level in levels], dtype=float))


def test_neutralize_within_group():
    out, moved = neutralize([1, 3, 10, 20], [0, 0, 1, 1])
    np.testing.assert_allclose(out, [[-1, 1, -5, 5]])
    assert moved == 0


def test_neutralize_lone_stock_moves_to_next_level():
    # Stock 2 is alone in narrow group 7, so it joins sector 1, where it's alone again.
    # It then falls through to the market step and gets zero.
    out, moved = neutralize([1, 3, 10], [5, 5, 7], [0, 0, 1])
    np.testing.assert_allclose(out, [[-1, 1, 0]])
    assert moved == 2


def test_neutralize_lone_stocks_are_grouped_at_broader_level():
    out, moved = neutralize([1, 3, 10, 20], [5, 5, 6, 7], [0, 0, 1, 1])
    np.testing.assert_allclose(out, [[-1, 1, -5, 5]])
    assert moved == 2


def test_neutralize_skips_nan():
    out, _ = neutralize([1, nan, 3], [0, 0, 0])
    np.testing.assert_allclose(out, [[-1, nan, 1]])


# ------------------------------------------------------------ the book by hand


def book(weights, returns, tradable=None, listed=None, adv=None, max_trade=0.0, buy=0.0, sell=0.0, size=100.0):
    weights = np.array(weights, dtype=float)
    returns = np.array(returns, dtype=float)
    tradable = np.ones(weights.shape, dtype=bool) if tradable is None else np.array(tradable)
    listed = np.ones(weights.shape, dtype=bool) if listed is None else np.array(listed)
    adv = np.full(weights.shape, nan) if adv is None else np.array(adv, dtype=float)
    return kernels.run_book(weights, returns, tradable, listed, size, adv, max_trade, buy, sell)


def test_position_earns_next_days_return_not_todays():
    positions, trades, pnl, _ = book([[1.0], [1.0]], [[0.5], [0.1]])
    assert pnl[0, 0] == 0.0          # Bought at day 0's close, so day 0's return isn't earned.
    assert pnl[1, 0] == pytest.approx(10.0)
    assert positions[0, 0] == 100.0


def test_drift_is_rebalanced_by_trading():
    positions, trades, pnl, _ = book([[1.0], [1.0]], [[0.0], [0.1]])
    assert trades[1, 0] == pytest.approx(-10.0)  # Position drifted to 110, target is 100.
    assert positions[1, 0] == pytest.approx(100.0)


def test_short_position_profits_when_price_falls():
    _, _, pnl, _ = book([[-1.0], [-1.0]], [[0.0], [-0.1]])
    assert pnl[1, 0] == pytest.approx(10.0)


def test_costs_by_side():
    _, _, _, costs = book([[1.0], [0.0]], [[0.0], [0.0]], buy=0.01, sell=0.02)
    assert costs[0] == pytest.approx(1.0)
    assert costs[1] == pytest.approx(2.0)


def test_halted_stock_is_held_and_earns_the_gap_return():
    positions, trades, pnl, _ = book(
        [[1.0], [0.0], [0.0]], [[0.0], [nan], [0.2]], tradable=[[True], [False], [True]]
    )
    assert trades[1, 0] == 0.0 and positions[1, 0] == 100.0
    assert pnl[2, 0] == pytest.approx(20.0)
    assert positions[2, 0] == 0.0 and trades[2, 0] == pytest.approx(-120.0)


def test_delisted_stock_is_closed_out():
    positions, trades, pnl, _ = book(
        [[1.0], [1.0]], [[0.0], [nan]], tradable=[[True], [False]], listed=[[True], [False]]
    )
    assert positions[1, 0] == 0.0
    assert trades[1, 0] == pytest.approx(-100.0)
    assert pnl[1, 0] == 0.0


def test_max_trade_limits_daily_change():
    positions, trades, _, _ = book([[1.0], [1.0], [1.0]], [[0.0]] * 3, adv=[[100.0]] * 3, max_trade=0.3)
    np.testing.assert_allclose(trades[:, 0], [30.0, 30.0, 30.0])
    np.testing.assert_allclose(positions[:, 0], [30.0, 60.0, 90.0])


# ------------------------------------------------------------ against known-answer markets


@pytest.fixture(scope="module")
def panel(synth):
    return synth[1]


@pytest.fixture(scope="module")
def null_panel(tmp_path_factory):
    """Same market, no signal in it at all."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ALPHASIM_HOME", str(tmp_path_factory.mktemp("null_home")))
        write_synthetic_dataset("synth", signal_strength=0.0, seed=11)
        curate("synth")
        build_panels("synth")
        return Panel.load("synth")


def run(source, expression, **changes):
    return simulate(expression, settings(**changes), source=source, store=False)


def is_sharpe(result, period="all"):
    return result["summary"][period]["gross"]["sharpe"]


def test_planted_signal_is_recovered_at_delay_0(panel):
    assert is_sharpe(run(panel, "planted_signal", delay=0, universe="ALL")) > 2.0


def test_same_signal_is_worthless_at_delay_1(panel):
    """The signal only predicts one day ahead. Any leak in the timing would show up here."""
    assert abs(is_sharpe(run(panel, "planted_signal", delay=1, universe="ALL"))) < 1.0


def test_negated_signal_loses_money(panel):
    assert is_sharpe(run(panel, "-planted_signal", delay=0, universe="ALL")) < -2.0


def test_no_signal_market_gives_no_edge(null_panel):
    for expression in ("planted_signal", "rank(returns)", "-rank(returns)", "ts_delta(close, 5)", "rank(volume)"):
        assert abs(is_sharpe(run(null_panel, expression, delay=1, universe="ALL"))) < 1.2, expression


def test_future_returns_are_detected_as_impossibly_good(panel):
    """Sanity check of the harness: a real leak does produce an absurd Sharpe."""
    class Leak:
        def __getattr__(self, name):
            return getattr(panel, name)

        fields = {**panel.fields, "leak": {"type": "matrix", "unit": "number"}}

        def field(self, name):
            if name != "leak":
                return panel.field(name)
            out = np.full(panel.shape, nan)
            out[:-1] = np.asarray(panel.field("returns"))[1:]
            return out

    assert is_sharpe(run(Leak(), "leak", delay=0, universe="ALL")) > 10


class Perturbed:
    """The panel with every data field replaced by noise after day `cutoff`."""

    def __init__(self, panel, cutoff):
        self.panel, self.cutoff = panel, cutoff
        self.fields, self.meta, self.dates = panel.fields, panel.meta, panel.dates
        self.instruments, self.version = panel.instruments, panel.version + "-perturbed"

    def universe(self, name):
        return self.panel.universe(name)

    def field(self, name):
        values = np.array(self.panel.field(name), dtype=np.float64)
        if self.fields[name].get("type") == "group":
            return values
        rng = np.random.default_rng(abs(hash(name)) % 2**32)
        values[self.cutoff + 1 :] *= rng.uniform(0.5, 1.5, values[self.cutoff + 1 :].shape)
        return values


@pytest.mark.parametrize("delay", [0, 1])
@pytest.mark.parametrize(
    "expression",
    [
        "rank(returns)",
        "ts_rank(close, 20) - rank(volume)",
        "group_neutralize(-ts_delta(close, 5), sector)",
        "trade_when(volume > adv20, rank(returns), -1)",
        "sales_q / cap",
        "hump(rank(eps_reported), hump=0.01)",
    ],
)
def test_simulator_has_no_look_ahead(panel, expression, delay):
    """Replacing data after day T can't change positions, trades or PnL on or before day T."""
    cutoff = 800
    s = settings(delay=delay, universe="TOP10", decay=3, neutralization="sector")
    outputs = []
    for source in (panel, Perturbed(panel, cutoff)):
        universe = np.asarray(source.universe("TOP10"))
        alpha = evaluate(analyze(expression, Catalog(source.fields)), EvalContext(source, universe, True))
        outputs.append(simulate_alpha(alpha, "TOP10", s, source))
    a, b = outputs
    last = cutoff - a.start_index
    assert last > 100
    np.testing.assert_array_equal(a.positions[: last + 1], b.positions[: last + 1])
    np.testing.assert_array_equal(a.trades[: last + 1], b.trades[: last + 1])
    np.testing.assert_array_equal(a.stock_pnl[: last + 1], b.stock_pnl[: last + 1])


# ------------------------------------------------------------ accounting


@pytest.fixture(scope="module")
def stored(panel):
    return simulate("rank(-ts_delta(close, 3))", settings(universe="ALL", decay=2), source=panel)


def arrays(source, s, expression="rank(-ts_delta(close, 3))"):
    universe = np.asarray(source.universe(s.universe))
    alpha = evaluate(analyze(expression, Catalog(source.fields)), EvalContext(source, universe, True))
    return simulate_alpha(alpha, s.universe, s, source)


def test_trades_and_returns_reconstruct_every_position(panel):
    s = settings(universe="ALL")
    o = arrays(panel, s)
    returns = np.nan_to_num(np.asarray(panel.field("returns"))[o.start_index : o.start_index + len(o.dates)])
    rebuilt = np.zeros(o.positions.shape[1])
    for t in range(len(o.dates)):
        rebuilt = rebuilt * (1 + returns[t]) + o.trades[t]
        np.testing.assert_allclose(rebuilt, o.positions[t], atol=1e-6)


def test_daily_pnl_reconciles_to_position_changes(panel):
    """Change in position value = PnL + trades, on every day, for the whole book."""
    o = arrays(panel, settings(universe="ALL"))
    change = np.diff(o.positions.sum(axis=1))
    np.testing.assert_allclose(change, o.pnl[1:] + o.trades[1:].sum(axis=1), atol=1e-6)


def test_book_is_fully_invested_and_dollar_neutral(panel):
    s = settings(universe="ALL", truncation=0.1)
    o = arrays(panel, s)
    active = np.abs(o.positions).sum(axis=1) > 0
    gross = np.abs(o.positions[active]).sum(axis=1)
    net = np.abs(o.positions[active].sum(axis=1))
    # A halted stock can't be sold, so it sits on top of the target book for those days.
    assert np.median(gross) == pytest.approx(s.booksize)
    assert np.median(net) < 1e-6 * s.booksize
    assert gross.max() < 1.1 * s.booksize
    assert net.max() <= 0.1 * s.booksize


def test_weights_never_exceed_truncation(panel):
    s = settings(universe="ALL", truncation=0.05)
    assert np.abs(arrays(panel, s).weights).max() <= 0.05 + 1e-9


def test_nothing_is_held_outside_the_universe_except_while_unable_to_trade(panel):
    o = arrays(panel, settings(universe="TOP10"))
    start, stop = o.start_index, o.start_index + len(o.dates)
    outside = ~np.asarray(panel.universe("TOP10"))[start:stop]
    tradable = ~np.isnan(np.asarray(panel.field("close"))[start:stop])
    assert (o.positions[outside & tradable] == 0).all()


def test_ledger_sums_to_the_books_trades(panel, stored):
    frame = ledger(stored["run_id"])
    assert (frame["side"] == "BUY").any() and (frame["side"] == "SELL").any()
    o = arrays(panel, settings(universe="ALL", decay=2))
    assert frame["value"].abs().sum() == pytest.approx(np.abs(o.trades).sum(), rel=1e-6)
    assert frame["cost"].sum() == pytest.approx(o.costs.sum(), rel=1e-3)


def test_ledger_shares_use_the_as_traded_price(panel, stored, synth):
    truth = synth[0]
    when, ratio = truth.split_events["S001"]
    frame = ledger(stored["run_id"], instrument="S001")
    before = frame[pd.to_datetime(frame["date"]) < when].iloc[-1]
    after = frame[pd.to_datetime(frame["date"]) >= when].iloc[0]
    assert before["price"] / after["price"] == pytest.approx(ratio, rel=0.15)
    assert (frame["shares"] * frame["price"]).round(4).equals(frame["value"].round(4)) or np.allclose(frame["shares"] * frame["price"], frame["value"])


def test_ledger_filters(stored):
    assert set(ledger(stored["run_id"], instrument="S001")["instrument"]) == {"S001"}
    assert set(ledger(stored["run_id"], side="sell")["side"]) == {"SELL"}
    dates = ledger(stored["run_id"], start="2016-01-01", end="2016-12-31")["date"]
    assert dates.min() >= "2016-01-01" and dates.max() <= "2016-12-31"


def test_stock_detail_matches_ledger(stored):
    detail = stock_detail(stored["run_id"], "S001")
    assert detail["trade_count"] == len(ledger(stored["run_id"], instrument="S001"))
    with pytest.raises(KeyError):
        stock_detail(stored["run_id"], "NOPE")


def test_net_is_gross_minus_costs(panel):
    r = run(panel, "rank(-ts_delta(close, 3))", universe="ALL")
    gross, net = r["summary"]["all"]["gross"], r["summary"]["all"]["net"]
    assert net["pnl"] < gross["pnl"]
    assert gross["turnover"] == net["turnover"]


# ------------------------------------------------------------ settings and periods


def test_periods_split_on_test_start(panel):
    r = run(panel, "rank(returns)", test_period_months=12, universe="ALL")
    s = r["summary"]
    assert s["in_sample"]["gross"]["days"] + s["test"]["gross"]["days"] == s["all"]["gross"]["days"]
    assert 240 <= s["test"]["gross"]["days"] <= 265


def test_no_test_period(panel):
    r = run(panel, "rank(returns)", test_period_months=0, universe="ALL")
    assert r["summary"]["test"]["gross"]["days"] == 0


def test_yearly_table_adds_up(panel):
    r = run(panel, "rank(returns)", universe="ALL")
    assert sum(y["gross"]["pnl"] for y in r["yearly"]) == pytest.approx(r["summary"]["all"]["gross"]["pnl"], rel=1e-9)


def test_decay_reduces_turnover(panel):
    fast = run(panel, "rank(-returns)", universe="ALL")["summary"]["all"]["gross"]["turnover"]
    slow = run(panel, "rank(-returns)", universe="ALL", decay=10)["summary"]["all"]["gross"]["turnover"]
    assert slow < fast * 0.6


def test_neutralization_removes_market_exposure(panel):
    r = run(panel, "ts_mean(returns, 5) * 0 + rank(returns)", universe="ALL", neutralization="market")
    assert abs(r["market_beta"]) < 0.2
    # Only a halted stock, which can't trade, may leave the book off neutral.
    assert np.quantile(np.abs(r["series"]["net_exposure"][5:]), 0.95) < 0.001


def test_long_only_holds_no_shorts(panel):
    r = run(panel, "rank(returns)", universe="ALL", short_mode="long_only", neutralization="none")
    assert max(r["series"]["short_count"]) == 0
    assert max(r["series"]["long_count"]) > 0


def test_fno_only_says_it_is_an_approximation(panel):
    r = run(panel, "rank(returns)", universe="ALL", short_mode="fno_only")
    assert any("F&O" in w for w in r["warnings"])


def test_sparse_alpha_warns_about_short_history(panel):
    r = run(panel, "ts_delay(rank(returns), 1000)", universe="ALL")
    assert any("in-sample years" in w for w in r["warnings"])
    assert r["first_active"] > "2018-01-01"


def test_alpha_with_no_data_reports_clearly(panel):
    r = run(panel, "nan * close", universe="ALL")
    assert any("never produced a position" in w for w in r["warnings"])
    assert r["summary"]["all"]["gross"]["days"] == 0


def test_unit_warning_reaches_result_and_checks(panel):
    r = run(panel, "close + volume", universe="ALL")
    assert any("different units" in w for w in r["warnings"])
    assert next(c for c in r["checks"] if c["name"] == "Units")["status"] == "warn"
    off = run(panel, "close + volume", universe="ALL", unit_handling="off")
    assert not any("different units" in w for w in off["warnings"])


def test_bad_expression_raises_with_position(panel):
    with pytest.raises(ExprErrors):
        run(panel, "rank(nope)", universe="ALL")


def test_unknown_universe_rejected(panel):
    with pytest.raises(ValueError, match="Unknown universe"):
        run(panel, "rank(returns)", universe="NOPE")


def test_identical_request_reuses_stored_run(panel, stored):
    again = simulate("rank(-ts_delta(close, 3))", settings(universe="ALL", decay=2), source=panel)
    assert again["cached"] is True and again["run_id"] == stored["run_id"]


def test_results_are_reproducible(panel):
    a = run(panel, "rank(returns)", universe="ALL")
    b = run(panel, "rank(returns)", universe="ALL")
    assert a["series"] == b["series"] and a["summary"] == b["summary"]


# ------------------------------------------------------------ checks


def metrics(**changes):
    return {"sharpe": 2.0, "fitness": 1.5, "turnover": 0.3, "days": 1000, **changes}


def statuses(m, weight=0.05, sub=None, unit_warnings=0, pnl=None):
    pnl = np.random.default_rng(0).normal(1, 1, 1000) if pnl is None else pnl
    checks = run_checks(m, pnl, weight, 30.0, sub, unit_warnings, CheckThresholds())
    return {c["name"]: c["status"] for c in checks}


def test_checks_pass_for_a_good_alpha():
    s = statuses(metrics(), sub={"name": "TOP20", "size": 20.0, "sharpe": 1.8})
    assert s["Sharpe"] == s["Fitness"] == s["Turnover"] == s["Stock weight"] == s["Sub-universe Sharpe"] == "pass"
    assert s["Self-correlation"] == "not_run"


@pytest.mark.parametrize(
    "change, name",
    [
        ({"sharpe": 1.0}, "Sharpe"),
        ({"fitness": 0.5}, "Fitness"),
        ({"turnover": 0.8}, "Turnover"),
        ({"turnover": 0.005}, "Turnover"),
        ({"days": 300}, "History length"),
    ],
)
def test_checks_fail_on_limits(change, name):
    assert statuses(metrics(**change))[name] == "fail"


def test_weight_and_sub_universe_failures():
    assert statuses(metrics(), weight=0.2)["Stock weight"] == "fail"
    bad = {"name": "TOP20", "size": 20.0, "sharpe": 0.5}  # Limit is 0.75 * sqrt(20/30) * 2 = 1.22.
    assert statuses(metrics(), sub=bad)["Sub-universe Sharpe"] == "fail"
    assert statuses(metrics())["Sub-universe Sharpe"] == "not_run"


def test_ladder_fails_when_recent_years_are_weak():
    pnl = np.r_[np.random.default_rng(1).normal(2, 1, 1000), np.random.default_rng(2).normal(-0.5, 1, 504)]
    assert statuses(metrics(), pnl=pnl)["IS ladder Sharpe"] == "fail"


def test_thresholds_are_editable():
    loose = CheckThresholds(min_sharpe=0.5)
    checks = run_checks(metrics(sharpe=1.0), np.ones(10), 0.05, 30.0, None, 0, loose)
    assert next(c for c in checks if c["name"] == "Sharpe")["status"] == "pass"


# ------------------------------------------------------------ API


@pytest.fixture(scope="module")
def client(synth):
    return TestClient(app)


PAYLOAD = {"expression": "rank(-returns)", "settings": {**BASE, "universe": "ALL"}}


def test_api_meta_and_catalogs(client):
    meta = client.get("/api/meta", params={"dataset": "synth"}).json()
    assert meta["dataset"] == "synth"
    assert {u["name"] for u in meta["universes"]} == {"ALL", "TOP10"}
    fields = client.get("/api/fields", params={"dataset": "synth"}).json()
    assert any(f["name"] == "close" for f in fields)
    operators = client.get("/api/operators").json()
    assert any(o["name"] == "ts_rank" for o in operators["operators"])


def test_api_validate(client):
    good = client.post("/api/validate", json={"expression": "rank(close)", "dataset": "synth"}).json()
    assert good["valid"] is True
    bad = client.post("/api/validate", json={"expression": "rank(nope)", "dataset": "synth"}).json()
    assert bad["valid"] is False
    assert "nope" in bad["errors"][0]["message"]
    assert bad["errors"][0]["start"] == 5


def test_api_simulate_and_stored_views(client):
    response = client.post("/api/simulate", json=PAYLOAD)
    assert response.status_code == 200
    result = response.json()
    run_id = result["run_id"]
    assert client.get(f"/api/runs/{run_id}").json()["expression"] == "rank(-returns)"
    assert any(r["run_id"] == run_id for r in client.get("/api/runs").json())

    page = client.get(f"/api/runs/{run_id}/ledger", params={"limit": 10}).json()
    assert page["total"] > 10 and len(page["rows"]) == 10
    assert page["rows"][0]["date"] >= page["rows"][-1]["date"]
    csv = client.get(f"/api/runs/{run_id}/ledger.csv", params={"instrument": "S001"})
    assert csv.headers["content-type"].startswith("text/csv")
    assert csv.text.splitlines()[0].startswith("date,instrument,side")
    assert client.get(f"/api/runs/{run_id}/stocks/S001").json()["instrument"] == "S001"


def test_api_result_is_strict_json(client):
    """A NaN would be invalid JSON and break the browser, so none may reach the response."""
    text = client.post("/api/simulate", json=PAYLOAD).text
    assert "NaN" not in text and "Infinity" not in text


def test_api_expression_errors_are_422_with_positions(client):
    response = client.post("/api/simulate", json={**PAYLOAD, "expression": "rank(nope)"})
    assert response.status_code == 422
    assert response.json()["errors"][0]["start"] == 5


@pytest.mark.parametrize(
    "changes",
    [{"delay": 2}, {"neutralization": "bad"}, {"truncation": 2}, {"nonsense": 1}, {"end": "2000-01-01"}],
)
def test_api_rejects_bad_settings(client, changes):
    response = client.post("/api/simulate", json={**PAYLOAD, "settings": {**PAYLOAD["settings"], **changes}})
    assert response.status_code == 422


def test_api_unknown_run_is_404(client):
    assert client.get("/api/runs/abc123").status_code == 404
    assert client.get("/api/runs/..%2F..%2Fetc").status_code == 404
