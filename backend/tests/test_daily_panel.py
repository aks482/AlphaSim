"""The daily-panel adapter: a hand-made zipped CSV in, hand-checked fields, universes and masks out."""

from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
import pytest
import yaml

from alphasim.config import home
from alphasim.data import daily_panel
from alphasim.data.curate import curate, load_manifest
from alphasim.data.panels import Panel, build_panels
from alphasim.sim.pipeline import target_weights
from alphasim.sim.settings import SimSettings

nan = np.nan
D = ["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-02-05"]

MANIFEST = {
    "id": "tiny",
    "adapter": "daily_panel",
    "region": "IND",
    "currency": "INR",
    "source": {"path": "data/tiny.zip", "member": "tiny.csv", "date": "date", "instrument": "instrument_id", "symbol": "symbol"},
    "defaults": {"universe": "TOP2"},
    "universes": {"rank_column": "univ_liq_rank_prev_me", "sizes": {"TOP1": 1, "TOP2": 2}},
    "short_eligible": {"column": "is_fo", "unless": "in_fo_ban"},
    "groups": {"file": "data/raw/tiny/sectors.parquet"},
    "fields": {
        "close": {"column": "adj_close", "unit": "price", "category": "price"},
        "close_raw": {"column": "close", "unit": "price", "category": "price"},
        "open": {"column": "adj_open", "unit": "price", "category": "price"},
        "high": {"column": "adj_high", "unit": "price", "category": "price"},
        "low": {"column": "adj_low", "unit": "price", "category": "price"},
        "volume": {"column": "adj_volume", "unit": "shares", "category": "volume"},
        "net_profit_a": {"column": "fa_net_profit", "scale": 1.0e7, "unit": "currency", "category": "fundamental"},
    },
}


def _row(date, iid, symbol, close, factor=1.0, rank=nan, fo=False, ban=False, div=0.0, **extra):
    return {
        "date": date, "instrument_id": iid, "isin": iid, "symbol": symbol, "series": "EQ",
        "close": close, "adj_close": close * factor, "adj_open": close * factor, "adj_high": close * factor * 1.01,
        "adj_low": close * factor * 0.99, "volume": 100.0, "adj_volume": 100.0 / factor,
        "traded_value": 100.0 * close, "tr_1d": 0.01, "div_ps": div,
        "shares_outstanding": nan, "mcap_inr": nan, "shares_screener_pit": extra.pop("shares", nan),
        "univ_liq_rank_prev_me": rank, "is_fo": "true" if fo else "false", "in_fo_ban": "true" if ban else "false",
        "fa_net_profit": extra.pop("fa_net_profit", nan), "fa_available_date": extra.pop("fa_available_date", ""),
        "fq_available_date": "", "fa_period": "", "fq_period": "", "fa_pub_source": "", "fq_pub_source": "",
        "target_rank_t5_all": 0.5,  # A target column the manifest doesn't name: must not become a field.
        **extra,
    }


def _rows() -> list[dict]:
    rows = []
    for k, d in enumerate(D):
        jan = d.startswith("2024-01")
        # A: a 2-for-1 split on Feb 1 (earlier prices x 0.5), a dividend on Jan 31, F&O banned on Feb 2.
        rows.append(_row(d, "A", "AAA", 200.0 if jan else 100.0, factor=0.5 if jan else 1.0, rank=1 if jan else 3,
                         fo=True, ban=(d == "2024-02-02"), div=2.0 if d == "2024-01-31" else 0.0, shares=1000.0,
                         fa_net_profit=100.0, fa_available_date="2024-01-15"))
        # B: rank 3 in January, 1 in February; no row on Feb 2 (a halt), so February's rank carries.
        if d != "2024-02-02":
            rows.append(_row(d, "B", "BBB", 50.0, rank=3 if jan else 1, fo=True))
        # C: rank 2 in January; no row on Feb 1, so January's rank must not carry into February.
        if d != "2024-02-01":
            rows.append(_row(d, "C", "CCC", 20.0, rank=2 if jan else 3))
    return rows


def _write(home_dir, rows) -> None:
    (home_dir / "datasets").mkdir(exist_ok=True)
    (home_dir / "datasets" / "tiny.yaml").write_text(yaml.safe_dump(MANIFEST))
    (home_dir / "data" / "raw" / "tiny").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"instrument_id": ["A", "B"], "symbol": ["AAA", "BBB"], "sector": ["Tech", "Tech"],
                  "industry": ["Software", ""]}).to_parquet(home_dir / "data" / "raw" / "tiny" / "sectors.parquet")
    with zipfile.ZipFile(home_dir / "data" / "tiny.zip", "w") as z:
        z.writestr("tiny.csv", pd.DataFrame(rows).to_csv(index=False))


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHASIM_HOME", str(tmp_path))
    _write(tmp_path, _rows())
    curate("tiny")
    build_panels("tiny")
    return Panel.load("tiny")


def col(panel: Panel, name: str, instrument: str) -> np.ndarray:
    return np.asarray(panel.field(name))[:, panel.instruments.index(instrument)]


def test_shape_names_and_only_declared_columns(tiny):
    assert tiny.instruments == ["AAA", "BBB", "CCC"]
    assert [str(d) for d in tiny.dates] == D
    assert "target_rank_t5_all" not in tiny.fields
    assert tiny.meta["defaults"] == {"universe": "TOP2"}


def test_derived_fields_by_hand(tiny):
    np.testing.assert_allclose(col(tiny, "close", "AAA"), [100, 100, 100, 100, 100])
    np.testing.assert_allclose(col(tiny, "close_raw", "AAA"), [200, 200, 100, 100, 100])
    # The Rs 2 dividend on Jan 31 is Rs 1 per share on today's basis.
    np.testing.assert_allclose(col(tiny, "dividend", "AAA"), [0, 1, 0, 0, 0])
    # VWAP = traded value / raw volume, then adjusted: 200 x 0.5 in January.
    np.testing.assert_allclose(col(tiny, "vwap", "AAA"), [100, 100, 100, 100, 100])
    np.testing.assert_allclose(col(tiny, "sharesout", "AAA"), [2000, 2000, 1000, 1000, 1000])
    np.testing.assert_allclose(col(tiny, "cap", "AAA"), [200_000, 200_000, 100_000, 100_000, 100_000])
    np.testing.assert_allclose(col(tiny, "net_profit_a", "AAA"), [1e9] * 5)
    np.testing.assert_allclose(col(tiny, "days_since_results_a", "AAA"), [15, 16, 17, 18, 21])
    assert np.isnan(col(tiny, "close", "BBB")[3])  # Halted: no bar.


def test_groups_with_unknown_labels_are_nan(tiny):
    sector = np.asarray(tiny.field("sector"))[0]
    assert sector[0] == sector[1] and np.isnan(sector[2])
    industry = np.asarray(tiny.field("industry"))[0]
    assert not np.isnan(industry[0]) and np.isnan(industry[1]) and np.isnan(industry[2])


def test_universes_follow_rank_within_the_month_only(tiny):
    top2 = np.asarray(tiny.universe("TOP2"))
    a, b, c = (tiny.instruments.index(s) for s in ("AAA", "BBB", "CCC"))
    assert top2[:2, a].all() and top2[:2, c].all() and not top2[:2, b].any()   # January: ranks 1, 3, 2.
    assert top2[2, b] and top2[3, b]       # Halted on Feb 2: February's rank carries, so B stays in.
    assert not top2[2, c]                  # No row on Feb 1: January's rank 2 must not carry.
    assert top2[4, b] and not top2[4, c] and not top2[4, a]
    assert np.asarray(tiny.universe("ALL")).all()


def test_short_eligible_mask_and_fno_universe(tiny):
    mask = np.asarray(tiny.mask("short_eligible"))
    a, b, c = (tiny.instruments.index(s) for s in ("AAA", "BBB", "CCC"))
    np.testing.assert_array_equal(mask[:, a], [True, True, True, False, True])  # Banned on Feb 2.
    assert not mask[:, c].any()
    assert not mask[3, b]  # No row, so no evidence it was shortable.
    assert np.asarray(tiny.universe("FNO"))[:, c].sum() == 0


def test_fno_only_blocks_shorts_where_not_eligible(tiny):
    alpha = np.tile([1.0, 0.5, -1.0], (5, 1))  # Wants to short C, which has no F&O.
    universe = np.ones((5, 3), dtype=bool)
    s = SimSettings(dataset="tiny", universe="ALL", delay=0, neutralization="none", truncation=0)
    theoretical = target_weights(alpha, universe, s, tiny).weights
    fno = target_weights(alpha, universe, s.model_copy(update={"short_mode": "fno_only"}), tiny).weights
    assert (theoretical[:, 2] < 0).all()
    assert (fno[:, 2] == 0).all() and (fno >= 0).all()
    assert not target_weights(alpha, universe, s.model_copy(update={"short_mode": "fno_only"}), tiny).warnings


def test_duplicate_rows_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHASIM_HOME", str(tmp_path))
    rows = _rows()
    _write(tmp_path, rows + [rows[0]])
    with pytest.raises(ValueError, match="duplicate"):
        curate("tiny")


def test_fundamentals_before_publication_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHASIM_HOME", str(tmp_path))
    rows = _rows()
    rows[0]["fa_available_date"] = "2024-02-01"  # Value shown on Jan 30, published Feb 1.
    _write(tmp_path, rows)
    with pytest.raises(ValueError, match="before their publication date"):
        curate("tiny")


def test_curate_skips_an_unchanged_source(tiny):
    stamp = home() / "data" / "curated" / "tiny" / "rows.parquet"
    before = stamp.stat().st_mtime_ns
    curate("tiny")
    assert stamp.stat().st_mtime_ns == before
    assert daily_panel._columns(load_manifest("tiny"))[0] == "date"


# ------------------------------------------------------------ the real NSE master build, if present


@pytest.fixture
def nse(monkeypatch):
    monkeypatch.delenv("ALPHASIM_HOME", raising=False)
    try:
        return Panel.load("nse_master")
    except FileNotFoundError:
        pytest.skip("nse_master is not built")


def test_nse_universe_sizes_never_exceed_their_rank_limit(nse):
    for name, size in {"TOP50": 50, "TOP200": 200, "TOP1000": 1000}.items():
        sizes = np.asarray(nse.universe(name)).sum(axis=1)
        assert sizes.max() <= size
        assert np.median(sizes) == size


def test_nse_exposes_no_look_ahead_columns(nse):
    for name in nse.fields:
        assert not name.startswith(("fwd_", "target_", "adj_")) and not name.endswith("_z") and "asof" not in name
