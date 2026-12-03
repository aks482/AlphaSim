"""Regression tests for problems actually found in Yahoo's data. Skipped if it isn't built."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from alphasim.config import reports_dir
from alphasim.data.panels import Panel

DATASET = "yfinance_nse"


@pytest.fixture(scope="module", autouse=True)
def project_home():
    """The synthetic fixture points ALPHASIM_HOME at a temp folder for the whole session."""
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("ALPHASIM_HOME", raising=False)
        yield


@pytest.fixture(scope="module")
def panel(project_home):
    try:
        return Panel.load(DATASET)
    except FileNotFoundError:
        pytest.skip("Real data not built. Run: alphasim data fetch && alphasim data build")


def values(panel, field, name):
    j = panel.instruments.index(name)
    return pd.Series(np.asarray(panel.field(field))[:, j], index=pd.DatetimeIndex(panel.dates))


def test_report_has_no_failures(panel):
    report = json.loads((reports_dir(DATASET) / "quality.json").read_text())
    assert [c["name"] for c in report["checks"] if c["status"] == "fail"] == []


def test_all_fifty_instruments_present(panel):
    assert panel.shape[1] == 50


def test_incomplete_latest_bar_is_not_used(panel):
    assert (~np.isnan(np.asarray(panel.field("close"))[-1])).sum() >= 45


def test_returns_are_bounded(panel):
    """The largest real daily move in this set is about +34%. Anything larger is a data error."""
    returns = np.asarray(panel.field("returns"))
    assert np.nanmax(np.abs(returns)) < 0.40


@pytest.mark.parametrize(
    "name, date",
    [("ADANIENT", "2015-06-03"), ("BAJAJ-AUTO", "2008-05-26"), ("GRASIM", "2010-05-26"), ("TMPV", "2025-10-14")],
)
def test_demerger_gaps_removed(panel, name, date):
    assert values(panel, "returns", name).loc[date] == pytest.approx(0.0, abs=1e-9)


def test_trent_partial_bonus_adjustment_fixed(panel):
    assert abs(values(panel, "returns", "TRENT").loc["2026-01-01"]) < 0.02


def test_lt_bad_bar_dropped(panel):
    returns = values(panel, "returns", "LT")
    assert np.isnan(returns.loc["2006-09-27"])
    assert abs(returns.loc["2006-09-28"]) < 0.1


def test_listing_overrides_remove_bad_history(panel):
    assert values(panel, "close", "BAJAJFINSV").dropna().index[0] == pd.Timestamp("2008-05-26")
    assert values(panel, "close", "NESTLEIND").dropna().index[0] == pd.Timestamp("2010-01-08")


def test_reliance_bonus_steps_traded_price_but_not_cap(panel):
    raw = values(panel, "close_raw", "RELIANCE")
    assert raw.loc["2024-10-25"] / raw.loc["2024-10-28"] == pytest.approx(2.0, rel=0.05)
    cap = values(panel, "cap", "RELIANCE")
    assert cap.loc["2024-10-28"] / cap.loc["2024-10-25"] == pytest.approx(1.0, abs=0.05)


def test_usd_label_handled_per_company(panel):
    """INFY is really in USD and needs converting. HCLTECH is labelled USD but is really INR."""
    for name in ("INFY", "HCLTECH", "TCS"):
        sales = values(panel, "sales_a", name).dropna().iloc[-1]
        assert 5e11 < sales < 5e12, f"{name} annual sales of {sales:.3g} are off scale"


def test_mm_has_no_foreign_earnings(panel):
    """yfinance returns Macy's earnings for M&M.NS."""
    assert values(panel, "eps_reported", "M&M").isna().all()
    assert values(panel, "sales_a", "M&M").dropna().iloc[-1] > 1e12


def test_fundamental_fields_are_stepwise_not_daily(panel):
    changes = values(panel, "sales_a", "TCS").dropna().diff().fillna(0).ne(0).sum()
    assert changes <= 6


def test_sectors_cover_every_stock(panel):
    labels = panel.fields["sector"]["labels"]
    assert "Unknown" not in labels
    assert len(labels) >= 8
