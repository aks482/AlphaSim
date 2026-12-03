"""Focused tests of the cleaning rules, returns, point-in-time logic and universes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphasim.data.curate import _clean_instrument
from alphasim.data.panels import _top_n_universe, pit_panel, total_returns


def bars(closes, volumes=None, splits=None, dividends=None, opens=None, start="2020-01-01"):
    n = len(closes)
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {
            "instrument": "X",
            "date": pd.bdate_range(start, periods=n),
            "open": closes if opens is None else np.asarray(opens, dtype=float),
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": np.full(n, 100.0) if volumes is None else np.asarray(volumes, dtype=float),
            "dividend": np.zeros(n) if dividends is None else np.asarray(dividends, dtype=float),
            "split": np.ones(n) if splits is None else np.asarray(splits, dtype=float),
        }
    )


class TestPriceBasis:
    def test_raw_basis_adjusts_history_and_keeps_traded_price(self):
        df = _clean_instrument(bars([200, 200, 100, 100], splits=[1, 1, 2, 1]), [], "raw", [])
        assert df["close"].tolist() == [100, 100, 100, 100]
        assert df["close_raw"].tolist() == [200, 200, 100, 100]
        assert df["volume"].tolist() == [200, 200, 100, 100]

    def test_vendor_adjusted_basis_recovers_traded_price(self):
        df = _clean_instrument(bars([100, 100, 100, 100], splits=[1, 1, 2, 1]), [], "split_adjusted", [])
        assert df["close"].tolist() == [100, 100, 100, 100]
        assert df["close_raw"].tolist() == [200, 200, 100, 100]

    def test_both_bases_agree(self):
        raw = _clean_instrument(bars([200, 210, 105, 110], splits=[1, 1, 2, 1]), [], "raw", [])
        vendor = _clean_instrument(bars([100, 105, 105, 110], splits=[1, 1, 2, 1]), [], "split_adjusted", [])
        np.testing.assert_allclose(raw["close"], vendor["close"])
        np.testing.assert_allclose(raw["close_raw"], vendor["close_raw"])

    def test_vendor_zero_means_no_split(self):
        df = _clean_instrument(bars([100, 100], splits=[0, 0]), [], "split_adjusted", [])
        assert df["split"].tolist() == [1.0, 1.0]


class TestPadding:
    def test_zero_volume_unchanged_close_is_not_a_bar(self):
        df = _clean_instrument(bars([10, 10, 11], volumes=[5, 0, 5]), [], "raw", [])
        assert np.isnan(df["close"].iloc[1]) and np.isnan(df["volume"].iloc[1])
        assert df["close"].iloc[2] == 11

    def test_zero_volume_with_moved_close_keeps_price(self):
        df = _clean_instrument(bars([10, 11, 12], volumes=[5, 0, 5]), [], "raw", [])
        assert df["close"].iloc[1] == 11 and np.isnan(df["volume"].iloc[1])

    def test_leading_and_trailing_padding_removed(self):
        df = _clean_instrument(bars([10, 10, 20, 21, 21], volumes=[0, 0, 5, 5, 0]), [], "raw", [])
        assert df["close"].tolist() == [20, 21]

    def test_incomplete_latest_bar_removed(self):
        """Yahoo's newest bar can have open, high and low but no close."""
        df = _clean_instrument(bars([10, 11, np.nan]), [], "split_adjusted", [])
        assert df["close"].tolist() == [10, 11]


class TestCorrections:
    def test_start_at(self):
        when = str(pd.bdate_range("2020-01-01", periods=3)[2].date())
        c = {"action": "start_at", "instrument": "X", "date": when}
        applied = []
        df = _clean_instrument(bars([1, 2, 3, 4]), [c], "raw", applied)
        assert df["close"].tolist() == [3, 4] and applied[0]["rows_affected"] == 2

    def test_rescale_fixes_partial_vendor_adjustment(self):
        """TRENT pattern: history before the date missed a 1.5x bonus adjustment."""
        when = str(pd.bdate_range("2020-01-01", periods=3)[2].date())
        c = {"action": "rescale_before", "instrument": "X", "date": when, "factor": 2 / 3}
        df = _clean_instrument(bars([300, 300, 200, 200], volumes=[10, 10, 15, 15]), [c], "split_adjusted", [])
        np.testing.assert_allclose(df["close"], [200, 200, 200, 200])
        np.testing.assert_allclose(df["volume"], [15, 15, 15, 15])

    def test_demerger_zeroes_gap_but_keeps_traded_price(self):
        when = str(pd.bdate_range("2020-01-01", periods=3)[2].date())
        c = {"action": "demerger", "instrument": "X", "date": when}
        df = _clean_instrument(bars([100, 100, 60, 66]), [c], "raw", [])
        np.testing.assert_allclose(df["close"], [60, 60, 60, 66])
        assert df["close_raw"].tolist() == [100, 100, 60, 66]

    def test_demerger_ignores_bad_open(self):
        """ADANIENT pattern: the ex-date open is a bad tick."""
        when = str(pd.bdate_range("2020-01-01", periods=2)[1].date())
        c = {"action": "demerger", "instrument": "X", "date": when}
        df = _clean_instrument(bars([100, 60], opens=[100, 320]), [c], "raw", [])
        np.testing.assert_allclose(df["close"], [60, 60])

    def test_drop_bar_moves_return_to_next_session(self):
        when = str(pd.bdate_range("2020-01-01", periods=2)[1].date())
        c = {"action": "drop_bar", "instrument": "X", "date": when}
        df = _clean_instrument(bars([100, 50, 103]), [c], "raw", [])
        r = total_returns(df[["close"]].to_numpy(), df[["dividend"]].to_numpy())
        assert np.isnan(r[1, 0])
        assert r[2, 0] == pytest.approx(0.03)

    def test_unknown_action_rejected(self):
        with pytest.raises(ValueError, match="unknown correction"):
            _clean_instrument(bars([1, 2]), [{"action": "typo", "instrument": "X", "date": "2020-01-01"}], "raw", [])

    def test_demerger_on_missing_date_rejected(self):
        c = {"action": "demerger", "instrument": "X", "date": "1999-01-01"}
        with pytest.raises(ValueError, match="not found"):
            _clean_instrument(bars([1, 2]), [c], "raw", [])


class TestTotalReturns:
    def test_includes_dividend(self):
        r = total_returns(np.array([[100.0], [98.0]]), np.array([[0.0], [3.0]]))
        assert r[1, 0] == pytest.approx(0.01)

    def test_gap_measures_from_last_valid_close(self):
        r = total_returns(np.array([[100.0], [np.nan], [110.0]]), np.zeros((3, 1)))
        assert np.isnan(r[0, 0]) and np.isnan(r[1, 0])
        assert r[2, 0] == pytest.approx(0.10)

    def test_dividend_during_gap_is_not_lost(self):
        r = total_returns(np.array([[100.0], [np.nan], [100.0]]), np.array([[0.0], [5.0], [0.0]]))
        assert r[2, 0] == pytest.approx(0.05)

    def test_dividend_before_first_bar_ignored(self):
        r = total_returns(np.array([[np.nan], [100.0], [100.0]]), np.array([[9.0], [0.0], [0.0]]))
        assert r[2, 0] == pytest.approx(0.0)


def rows(*items):
    """Each item: (period_end, available_date, value)."""
    return pd.DataFrame(
        {
            "instrument": "X",
            "period_end": pd.to_datetime([i[0] for i in items]),
            "available_date": pd.to_datetime([i[1] for i in items]),
            "value": [i[2] for i in items],
            "max_age_days": [400] * len(items),
        }
    )


class TestPointInTime:
    dates = pd.bdate_range("2020-01-01", "2021-12-31")

    def at(self, panel, day):
        return panel[self.dates.searchsorted(pd.Timestamp(day)), 0]

    def test_invisible_before_available_date(self):
        p = pit_panel(rows(("2020-03-31", "2020-05-15", 1.0)), self.dates, ["X"])
        assert np.isnan(self.at(p, "2020-05-14"))
        assert self.at(p, "2020-05-15") == 1.0

    def test_available_on_weekend_starts_next_session(self):
        p = pit_panel(rows(("2020-03-31", "2020-05-16", 1.0)), self.dates, ["X"])  # A Saturday.
        assert np.isnan(self.at(p, "2020-05-15"))
        assert self.at(p, "2020-05-18") == 1.0

    def test_restatement_applies_only_from_its_own_date(self):
        p = pit_panel(
            rows(("2020-03-31", "2020-05-15", 1.0), ("2020-03-31", "2020-08-03", 2.0)), self.dates, ["X"]
        )
        assert self.at(p, "2020-07-31") == 1.0
        assert self.at(p, "2020-08-03") == 2.0

    def test_restating_older_period_does_not_replace_newer(self):
        p = pit_panel(
            rows(
                ("2020-03-31", "2020-05-15", 1.0),
                ("2020-06-30", "2020-08-14", 2.0),
                ("2020-03-31", "2020-10-01", 9.0),
            ),
            self.dates,
            ["X"],
        )
        assert self.at(p, "2020-11-02") == 2.0

    def test_value_expires(self):
        p = pit_panel(rows(("2020-03-31", "2020-05-15", 1.0)), self.dates, ["X"])
        assert self.at(p, "2021-05-05") == 1.0  # 400 days after period end.
        assert np.isnan(self.at(p, "2021-05-06"))

    def test_late_rows_never_change_history(self):
        """Look-ahead test: data available after T can't affect any value up to T."""
        rng = np.random.default_rng(0)
        ends = pd.date_range("2019-12-31", periods=8, freq="QE")
        data = rows(*[(e, e + pd.Timedelta(days=45), float(rng.normal())) for e in ends])
        cutoff = pd.Timestamp("2020-12-31")
        full = pit_panel(data, self.dates, ["X"])
        visible = pit_panel(data[data["available_date"] <= cutoff], self.dates, ["X"])
        t = self.dates.searchsorted(cutoff, side="right")
        np.testing.assert_array_equal(full[:t], visible[:t])


class TestUniverse:
    dates = pd.bdate_range("2020-01-01", periods=200)

    def turnover(self, seed=0):
        return np.random.default_rng(seed).lognormal(10, 1, (len(self.dates), 12))

    def test_size_and_monthly_rebalance(self):
        listed = np.ones((200, 12), dtype=bool)
        mask = _top_n_universe(self.turnover(), listed, self.dates, 5, 60)
        months = self.dates.to_period("M")
        assert (mask[60:].sum(axis=1) == 5).all()
        changes = np.flatnonzero((mask[1:] != mask[:-1]).any(axis=1)) + 1
        assert all(months[t] != months[t - 1] for t in changes)

    def test_membership_ignores_same_day_and_future_data(self):
        listed = np.ones((200, 12), dtype=bool)
        turnover = self.turnover()
        base = _top_n_universe(turnover, listed, self.dates, 5, 60)
        t = 120
        changed = turnover.copy()
        changed[t:] = self.turnover(seed=99)[t:]
        np.testing.assert_array_equal(base[: t + 1], _top_n_universe(changed, listed, self.dates, 5, 60)[: t + 1])

    def test_unlisted_never_included(self):
        listed = np.ones((200, 12), dtype=bool)
        listed[:, 0] = False
        turnover = self.turnover()
        turnover[:, 0] *= 1000
        assert not _top_n_universe(turnover, listed, self.dates, 5, 60)[:, 0].any()
