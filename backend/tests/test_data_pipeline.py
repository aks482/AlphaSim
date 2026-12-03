"""End-to-end checks of the data pipeline against a synthetic dataset's known true values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphasim.config import curated_dir
from alphasim.data.curate import curate
from alphasim.data.panels import _version, build_panels
from alphasim.data.quality import build_report


def series(panel, field, name):
    j = panel.instruments.index(name)
    return pd.Series(np.asarray(panel.field(field))[:, j], index=pd.DatetimeIndex(panel.dates))


def test_returns_equal_true_returns(synth):
    truth, panel = synth
    ours = np.asarray(panel.field("returns"))
    expected = truth.returns.reindex(columns=panel.instruments).to_numpy()
    both = ~np.isnan(ours) & ~np.isnan(expected)
    assert both.sum() > 40_000
    np.testing.assert_allclose(ours[both], expected[both], atol=1e-10)


def test_adjusted_close_recovers_truth_through_splits(synth):
    truth, panel = synth
    for name in truth.split_events:
        pd.testing.assert_series_equal(
            series(panel, "close", name),
            truth.adjusted_close[name],
            check_names=False,
            check_freq=False,
            check_index_type=False,
            rtol=1e-10,
        )


def test_as_traded_close_steps_at_split_but_cap_does_not(synth):
    truth, panel = synth
    when, ratio = truth.split_events["S001"]
    raw = series(panel, "close_raw", "S001")
    t = raw.index.searchsorted(when)
    assert raw.iloc[t] / raw.iloc[t - 1] == pytest.approx(1 / ratio, rel=0.1)
    cap = series(panel, "cap", "S001").dropna()
    assert (cap.pct_change().abs().dropna() < 0.2).all()


def test_padded_market_wide_date_is_not_a_session(synth):
    truth, panel = synth
    assert np.datetime64(truth.filler_date, "D") not in panel.dates
    assert panel.shape[0] == len(truth.dates)


def test_delisted_and_late_listed_stay_in_panel_for_their_life_only(synth):
    truth, panel = synth
    listed = np.asarray(panel.universe("ALL"))
    gone = listed[:, panel.instruments.index(truth.delisted)]
    assert gone[0] and not gone[-1]
    late = listed[:, panel.instruments.index(truth.late_listed)]
    assert not late[0] and late[-1]
    assert truth.delisted in panel.instruments


def test_halted_stock_stays_listed_with_no_bars(synth):
    truth, panel = synth
    j = panel.instruments.index(truth.halted)
    positions = pd.DatetimeIndex(panel.dates).searchsorted(truth.halted_dates)
    assert np.isnan(np.asarray(panel.field("close"))[positions, j]).all()
    assert np.isnan(np.asarray(panel.field("returns"))[positions, j]).all()
    assert np.asarray(panel.universe("ALL"))[positions, j].all()


def test_dividend_lifts_return_above_price_change(synth):
    truth, panel = synth
    close = series(panel, "close", truth.dividend_payer)
    returns = series(panel, "returns", truth.dividend_payer)
    dividend = series(panel, "dividend", truth.dividend_payer)
    days = dividend[dividend > 0].index
    assert len(days) >= 5
    for day in days:
        t = close.index.get_loc(day)
        assert returns.iloc[t] > close.iloc[t] / close.iloc[t - 1] - 1


def test_fundamentals_are_invisible_until_filing_lag(synth):
    _, panel = synth
    sales = series(panel, "sales_q", "S003")
    first = pd.Timestamp("2015-03-31") + pd.Timedelta(days=45)
    assert sales.loc[: first - pd.Timedelta(days=1)].isna().all()
    assert sales.loc[first:].dropna().index[0] == first


def test_usd_statements_are_converted_only_for_that_company(synth):
    truth, panel = synth
    i = int(truth.usd_reporter[1:])
    assert series(panel, "sales_q", truth.usd_reporter).dropna().iloc[0] == pytest.approx(1e9 * (i + 1))
    assert series(panel, "sales_q", "S003").dropna().iloc[0] == pytest.approx(4e9)


def test_restatement_appears_only_from_the_snapshot_that_shows_it(synth):
    truth, panel = synth
    sales = series(panel, "sales_a", truth.restated)
    original = 4e9 * (int(truth.restated[1:]) + 1)
    period_start = truth.restated_period + pd.Timedelta(days=60)
    seen = pd.Timestamp(truth.second_snapshot)
    # 2018's figure was replaced by 2019's before the restatement, so it must not reappear.
    assert sales.loc[period_start : period_start + pd.Timedelta(days=30)].dropna().iloc[0] == pytest.approx(original)
    assert truth.restated_value not in sales.loc[seen:].dropna().to_numpy()
    rows = pd.read_parquet(curated_dir("synth") / "fundamentals.parquet")
    restated = rows[(rows["instrument"] == truth.restated) & (rows["field"] == "sales_a")
                    & (rows["period_end"] == truth.restated_period)].sort_values("available_date")
    assert restated["value"].tolist() == [pytest.approx(original), pytest.approx(truth.restated_value)]
    assert restated["available_date"].iloc[1] == seen


def test_event_is_available_strictly_after_its_date(synth):
    _, panel = synth
    eps = series(panel, "eps_reported", "S003")
    event = pd.Timestamp("2015-03-31") + pd.Timedelta(days=30)
    assert eps.loc[:event].isna().all()
    assert eps.loc[event + pd.Timedelta(days=1):].dropna().index[0] == event + pd.Timedelta(days=1)


def test_scheduled_future_event_is_ignored(synth):
    _, panel = synth
    assert 9.0 not in np.asarray(panel.field("eps_reported"))


def test_planted_signal_is_recoverable(synth):
    """A correctly aligned panel shows the planted edge at lag 1, and none at other lags."""
    _, panel = synth
    signal = np.asarray(panel.field("planted_signal"))
    returns = np.asarray(panel.field("returns"))

    def information_coefficient(lag):
        values = []
        for t in range(50, len(signal) - 5):
            a, b = signal[t], returns[t + lag]
            ok = ~np.isnan(a) & ~np.isnan(b)
            values.append(np.corrcoef(a[ok], b[ok])[0, 1])
        return float(np.mean(values))

    assert information_coefficient(1) > 0.05
    assert abs(information_coefficient(0)) < 0.01
    assert abs(information_coefficient(2)) < 0.01


def test_build_is_deterministic(synth):
    _, panel = synth
    curate("synth")
    assert _version("synth") == panel.version
    assert build_panels("synth").name == panel.version


def test_quality_report_has_no_failures(synth):
    report = build_report("synth")
    failed = [c["name"] for c in report["checks"] if c["status"] == "fail"]
    assert failed == []
    assert report["shape"]["instruments"] == 40
