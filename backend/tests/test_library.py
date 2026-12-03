"""Capital, the index hedge, the alpha library, self-correlation and batches."""

from __future__ import annotations

import math

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from alphasim.alphas import batch, library
from alphasim.api.app import app
from alphasim.config import datasets_dir
from alphasim.sim import kernels
from alphasim.sim.checks import run_checks, self_correlation_check
from alphasim.sim.metrics import capital_share, expected_max_sharpe, summarize
from alphasim.sim.run import benchmark_returns, ledger, simulate, simulate_with_pnl, stock_detail
from alphasim.sim.settings import CheckThresholds, SimSettings

BASE = dict(dataset="synth", start="2015-01-01", test_period_months=12, universe="ALL")
REVERSAL = "rank(-ts_delta(close, 3))"


def settings(**changes) -> SimSettings:
    return SimSettings(**{**BASE, **changes})


@pytest.fixture(scope="module")
def panel(synth):
    return synth[1]


# ------------------------------------------------------------ capital and significance


def test_capital_share_by_hand():
    assert capital_share(np.array([[0.5, -0.5]])) == pytest.approx(0.5)      # Equal sides: half the book.
    assert capital_share(np.array([[0.6, 0.4]])) == pytest.approx(1.0)       # Long only: all of it.
    assert capital_share(np.array([[0.75, -0.25], [0.0, 0.0]])) == pytest.approx(0.75)  # Empty days don't count.
    assert capital_share(np.zeros((2, 2))) == 0.5


def test_long_only_returns_are_measured_on_the_whole_book(panel):
    s = settings(short_mode="long_only", neutralization="none")
    r = simulate("rank(returns)", s, source=panel, store=False)
    assert r["capital"] == pytest.approx(s.booksize)
    m = r["summary"]["all"]["gross"]
    assert m["returns"] == pytest.approx(m["pnl"] / m["days"] * 252 / s.booksize)
    neutral = simulate("rank(returns)", settings(), source=panel, store=False)
    assert neutral["capital"] == pytest.approx(s.booksize / 2, rel=1e-6)


def test_t_stat_is_sharpe_times_root_years():
    pnl = np.random.default_rng(0).normal(1, 5, 504)
    m = summarize(pnl, np.ones(504), np.ones(504), np.ones(504), 100.0)
    assert m["t_stat"] == pytest.approx(m["sharpe"] * math.sqrt(2))
    assert m["t_stat"] == pytest.approx(pnl.mean() / (pnl.std(ddof=1) / math.sqrt(504)))


def test_expected_max_sharpe_grows_with_trials_and_shrinks_with_history():
    assert expected_max_sharpe(1, 1000) == 0.0
    assert 0 < expected_max_sharpe(10, 1000) < expected_max_sharpe(100, 1000)
    assert expected_max_sharpe(100, 2000) < expected_max_sharpe(100, 1000)


def test_expected_max_sharpe_matches_simulated_luck():
    """The best of 50 no-edge alphas over 4 years, averaged over many worlds."""
    rng = np.random.default_rng(1)
    days, trials = 1008, 50
    pnl = rng.normal(0, 1, (400, trials, days))
    best = (pnl.mean(axis=2) / pnl.std(axis=2, ddof=1) * math.sqrt(252)).max(axis=1).mean()
    assert expected_max_sharpe(trials, days) == pytest.approx(best, rel=0.06)


def test_sharpe_after_costs_warns_but_never_fails():
    gross = {"sharpe": 2.0, "fitness": 1.5, "turnover": 0.3, "days": 1000}
    pnl = np.random.default_rng(0).normal(1, 1, 1000)
    check = lambda net: next(c for c in run_checks(gross, pnl, 0.05, 30.0, None, 0, CheckThresholds(), net=net)
                             if c["name"] == "Sharpe after costs")
    assert check({"sharpe": -1.0})["status"] == "warn"
    assert check({"sharpe": 0.4})["status"] == "pass"


# ------------------------------------------------------------ index hedge


def test_index_hedge_by_hand():
    net = np.array([100.0, 100.0, 50.0])
    index = np.array([0.0, 0.10, -0.02])
    position, pnl, costs = kernels.index_hedge(net, index, 0.01, np.array([False, False, False]))
    np.testing.assert_allclose(position, [-100.0, -100.0, -50.0])
    # Day 1: short 100 loses 10 and drifts to -110, then 10 is bought back. Day 2: -100 earns +2, drifts to -98.
    np.testing.assert_allclose(pnl, [0.0, -10.0, 2.0])
    np.testing.assert_allclose(costs, [1.0, 0.1, 0.48])


def test_index_hedge_pays_twice_the_position_on_a_roll():
    _, _, costs = kernels.index_hedge(np.array([100.0, 100.0]), np.zeros(2), 0.01, np.array([False, True]))
    np.testing.assert_allclose(costs, [1.0, 2.0])


@pytest.fixture()
def hedged_panel(synth):
    """The synthetic dataset with a benchmark declared, pointing at a field that's the same for every stock."""
    path = datasets_dir() / "synth.yaml"
    original = path.read_text(encoding="utf-8")
    manifest = yaml.safe_load(original)
    manifest["benchmark"] = "close"
    path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    class OneIndex:
        """Every stock reports the first stock's close, standing in for an index level."""

        def __getattr__(self, name):
            return getattr(synth[1], name)

        def field(self, name):
            values = np.asarray(synth[1].field(name))
            return np.repeat(values[:, :1], values.shape[1], axis=1) if name == "close" else values

    yield OneIndex()
    path.write_text(original, encoding="utf-8")


def test_hedge_needs_a_benchmark(panel):
    with pytest.raises(ValueError, match="no benchmark"):
        simulate("rank(returns)", settings(hedge="index"), source=panel, store=False)


def test_benchmark_returns_come_from_the_index_level(hedged_panel, panel):
    close = np.asarray(panel.field("close"))[:, 0]
    valid = np.flatnonzero(~np.isnan(close))
    expected = close[valid[1:]] / close[valid[:-1]] - 1
    np.testing.assert_allclose(benchmark_returns(hedged_panel)[valid[1:]], expected, rtol=1e-12)


def test_hedge_makes_a_long_only_book_dollar_neutral(hedged_panel):
    plain = simulate("rank(returns)", settings(short_mode="long_only", neutralization="none"), source=hedged_panel, store=False)
    hedged = simulate("rank(returns)", settings(short_mode="long_only", neutralization="none", hedge="index"),
                      source=hedged_panel, store=False)
    assert np.nanmedian(np.abs(plain["series"]["net_exposure"][5:])) > 0.9
    assert np.nanmax(np.abs(hedged["series"]["net_exposure"][5:])) < 1e-3
    assert hedged["hedge"]["average_size"] == pytest.approx(1.0, abs=0.02)
    # The hedge costs money, so net falls further below gross than without it.
    gap = lambda r: r["summary"]["all"]["gross"]["pnl"] - r["summary"]["all"]["net"]["pnl"]
    assert gap(hedged) == pytest.approx(gap(plain) + hedged["hedge"]["costs"], rel=1e-6)
    assert hedged["hedge"]["costs"] > 0


def test_hedge_pnl_is_part_of_total_pnl(hedged_panel):
    s = settings(short_mode="long_only", neutralization="none")
    plain = simulate("rank(returns)", s, source=hedged_panel, store=False)
    hedged = simulate("rank(returns)", s.model_copy(update={"hedge": "index"}), source=hedged_panel, store=False)
    total = lambda r: r["summary"]["all"]["gross"]["pnl"]
    # Totals differ only by the first active day, which the statistics skip.
    assert total(hedged) - total(plain) == pytest.approx(hedged["hedge"]["pnl"], rel=1e-9)


def test_hedge_does_nothing_to_an_already_neutral_book(hedged_panel):
    r = simulate("rank(returns)", settings(hedge="index"), source=hedged_panel, store=False)
    assert r["hedge"]["average_size"] < 0.02


# ------------------------------------------------------------ run storage


def test_stored_run_keeps_only_touched_stocks_and_reads_back_the_same(panel):
    r = simulate(REVERSAL, settings(universe="TOP10"), source=panel)
    from alphasim.sim.run import runs_dir

    columns = np.load(runs_dir() / r["run_id"] / "columns.npy")
    assert 0 < len(columns) < len(panel.instruments)
    frame = ledger(r["run_id"])
    assert set(frame["instrument"]) <= {panel.instruments[j] for j in columns}
    untouched = next(name for j, name in enumerate(panel.instruments) if j not in set(columns.tolist()))
    detail = stock_detail(r["run_id"], untouched)
    assert detail["trade_count"] == 0 and detail["total_pnl"] == 0.0
    held = stock_detail(r["run_id"], panel.instruments[int(columns[0])])
    assert held["trade_count"] == len(frame[frame["instrument"] == held["instrument"]])


def test_stored_run_returns_the_same_pnl_as_a_fresh_one(panel):
    first, fresh = simulate_with_pnl(REVERSAL, settings(decay=3), source=panel)
    again, stored = simulate_with_pnl(REVERSAL, settings(decay=3), source=panel)
    assert again["cached"] is True
    np.testing.assert_array_equal(fresh["gross"], stored["gross"])
    np.testing.assert_array_equal(fresh["net"], stored["net"])


# ------------------------------------------------------------ library


@pytest.fixture()
def lib(tmp_path, monkeypatch, panel):
    monkeypatch.setattr(library, "alphas_dir", lambda: tmp_path / "alphas")
    monkeypatch.setattr(library, "_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(batch, "batches_dir", lambda: tmp_path / "batches")
    return panel


def test_save_list_update_delete(lib):
    entry = library.save(REVERSAL, settings(), name="reversal", tags=["a", " b ", "a"], source=lib)
    assert entry["name"] == "reversal" and entry["tags"] == ["a", "b"]
    assert entry["metrics"]["in_sample"]["gross"]["days"] > 0
    listed = library.list_entries("synth")
    assert [e["id"] for e in listed] == [entry["id"]] and listed[0]["stale"] is False
    assert library.list_entries("other") == []

    assert library.update(entry["id"], {"favourite": True, "notes": "keep"})["favourite"] is True
    with pytest.raises(ValueError):
        library.update(entry["id"], {"expression": "rank(close)"})
    library.delete(entry["id"])
    assert library.list_entries() == []
    with pytest.raises(KeyError):
        library.get(entry["id"])


def test_saving_the_same_alpha_twice_updates_one_entry(lib):
    first = library.save(REVERSAL, settings(), name="one", source=lib)
    second = library.save(f"  {REVERSAL}  ", settings(), source=lib)
    assert second["id"] == first["id"] and second["name"] == "one" and second["created"] == first["created"]
    assert len(library.list_entries()) == 1
    assert library.save(REVERSAL, settings(decay=5), source=lib)["id"] != first["id"]


def test_ids_that_are_not_plain_are_refused(lib):
    for bad in ("../x", "a/b", ""):
        with pytest.raises(KeyError):
            library.get(bad)


def test_correlation_matrix_by_construction(lib):
    a = library.save(REVERSAL, settings(), source=lib)
    b = library.save(f"-{REVERSAL}", settings(), source=lib)       # The exact opposite book.
    c = library.save("rank(volume)", settings(), source=lib)
    out = library.correlation_matrix([a["id"], b["id"], c["id"]])
    m = out["matrix"]
    assert m[0][0] == 1.0 and m[0][1] == pytest.approx(-1.0, abs=1e-3)
    assert m[0][2] == m[2][0] and abs(m[0][2]) < 0.5
    # Opposite books cancel before costs, and both pay costs.
    pair = library.correlation_matrix([a["id"], b["id"]])["combined"]
    assert abs(pair["gross"]["returns"]) < 1e-6
    assert pair["net"]["returns"] < 0


def test_combined_matches_the_average_of_daily_returns(lib):
    a = library.save(REVERSAL, settings(), source=lib)
    c = library.save("rank(volume)", settings(), source=lib)
    out = library.correlation_matrix([a["id"], c["id"]])["combined"]["gross"]
    x, y = library.series(a["id"], lib), library.series(c["id"], lib)
    both = ~np.isnan(x["gross"]) & ~np.isnan(y["gross"])
    together = (x["gross"][both] / a["capital"] + y["gross"][both] / c["capital"]) / 2
    assert out["days"] == both.sum()
    assert out["returns"] == pytest.approx(together.mean() * 252)


def test_self_correlation_check_rules():
    t = CheckThresholds()
    assert self_correlation_check([], 2.0, t)["status"] == "not_run"
    low = [{"name": "x", "correlation": 0.3, "sharpe": 3.0}]
    assert self_correlation_check(low, 1.0, t)["status"] == "pass"
    high = [{"name": "x", "correlation": 0.9, "sharpe": 2.0}]
    assert self_correlation_check(high, 2.1, t)["status"] == "fail"    # Not 10% better.
    assert self_correlation_check(high, 2.3, t)["status"] == "pass"    # Better enough to replace it.
    assert self_correlation_check(high, 2.1, CheckThresholds(max_self_correlation=0.95))["status"] == "pass"


def test_simulation_is_checked_against_the_library(lib):
    before = simulate(REVERSAL, settings(), source=lib, store=False)
    assert next(c for c in before["checks"] if c["name"] == "Self-correlation")["status"] == "not_run"
    saved = library.save(REVERSAL, settings(), name="saved one", source=lib)

    same = simulate(REVERSAL, settings(), source=lib, store=False)   # Itself: not compared with itself.
    assert next(c for c in same["checks"] if c["name"] == "Self-correlation")["status"] == "not_run"

    near = simulate(REVERSAL, settings(decay=2), source=lib, store=False)
    check = next(c for c in near["checks"] if c["name"] == "Self-correlation")
    assert check["value"] > 0.7 and "saved one" in check["description"]
    assert near["similar"][0]["id"] == saved["id"]


def test_a_stored_run_is_rechecked_when_the_library_changes(lib):
    s = settings(decay=4)
    first = simulate(REVERSAL, s, source=lib)
    assert next(c for c in first["checks"] if c["name"] == "Self-correlation")["status"] == "not_run"
    library.save(REVERSAL, settings(), source=lib)
    again = simulate(REVERSAL, s, source=lib)
    assert again["cached"] is True
    assert next(c for c in again["checks"] if c["name"] == "Self-correlation")["status"] != "not_run"


def test_alpha_saved_on_old_data_is_stale_and_skipped_until_refreshed(lib):
    entry = library.save(REVERSAL, settings(), source=lib)
    stored = library.get(entry["id"])
    stored["panel_version"] = "older"
    library._write(stored)
    assert library.list_entries()[0]["stale"] is True
    candidate = simulate_with_pnl(REVERSAL, settings(decay=2), source=lib, store=False)[1]
    assert library.matches(candidate, "synth", lib.version) == []
    library.refresh(entry["id"], lib)
    assert library.list_entries()[0]["stale"] is False
    assert len(library.matches(candidate, "synth", lib.version)) == 1


# ------------------------------------------------------------ batch


def test_expand_crosses_templates_variables_and_settings():
    tasks = batch.expand(["rank(ts_delta({f}, {d}))", "rank({f})"], {"f": ["close", "open"], "d": [3, 5]},
                         {"decay": [0, 4]}, settings())
    assert len(tasks) == (4 + 2) * 2
    assert tasks[0][0] == "rank(ts_delta(close, 3))" and tasks[0][1].decay == 0 and tasks[-1][1].decay == 4
    assert len({(t.expression, t.settings.decay) for t in tasks}) == len(tasks)
    assert tasks[0].params == {"f": "close", "d": 3} and tasks[-1].params == {"f": "open"}


def test_expand_drops_duplicates_and_blank_lines():
    assert len(batch.expand(["rank(close)", " rank(close) ", ""], {}, {}, settings())) == 1


@pytest.mark.parametrize(
    "templates, variables, grid, message",
    [
        (["rank({f})"], {}, {}, "No values given"),
        (["rank(close)"], {}, {"nonsense": [1]}, "Not a setting"),
        (["rank(close)"], {}, {"delay": [5]}, "Invalid settings"),
        (["rank(close)"], {}, {"decay": []}, "at least one value"),
        ([""], {}, {}, "No expressions"),
        (["rank({d})"], {"d": list(range(batch.MAX_SIMULATIONS + 1))}, {}, "limit"),
    ],
)
def test_expand_rejects_bad_requests(templates, variables, grid, message):
    with pytest.raises(ValueError, match=message):
        batch.expand(templates, variables, grid, settings())


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("3, 5, close", [3, 5, "close"]),
        ([3, 5, "close"], [3, 5, "close"]),
        ("5:25:5", [5, 10, 15, 20, 25]),
        ("5:24:5", [5, 10, 15, 20]),                       # Stops at the last step that fits.
        ("0.05:0.2:0.05", [0.05, 0.1, 0.15, 0.2]),
        ("lin(5, 50, 4)", [5, 20, 35, 50]),
        ("lin(5, 50, 5)", [5, 16, 28, 39, 50]),             # Whole-number ends give whole numbers.
        ("lin(0, 1, 5)", [0.0, 0.25, 0.5, 0.75, 1.0]),      # Unless they're closer than 1 apart.
        ("lin(5.0, 50, 3)", [5.0, 27.5, 50.0]),
        ("log(5, 320, 4)", [5, 20, 80, 320]),
        ("log(0.01, 1, 3)", [0.01, 0.1, 1.0]),
        ("log(1, 4, 6)", [1.0, 1.31951, 1.7411, 2.2974, 3.03143, 4.0]),
        ("2, 4:8:2, log(10, 1000, 3)", [2, 4, 6, 8, 10, 100, 1000]),
        ("3, 3, 1:3:1", [3, 1, 2]),                         # Duplicates are dropped.
        ("true, false", [True, False]),
        (["2:6:2", 9], [2, 4, 6, 9]),
        ("", []),
    ],
)
def test_parse_values(spec, expected):
    out = batch.parse_values(spec)
    assert out == expected
    assert [type(v) for v in out] == [type(v) for v in expected]


def test_log_spacing_has_a_constant_ratio():
    values = batch.parse_values("log(2, 200, 9)")
    ratios = np.diff(np.log(np.array(batch.parse_values("log(2.0, 200, 9)"))))
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-4)
    assert values[0] == 2 and values[-1] == 200 and values == sorted(values)


@pytest.mark.parametrize("spec", ["5:1:1", "1:5:0", "1:5:-1", "log(0, 10, 3)", "log(-1, 10, 3)", "lin(1, 2)", "lin(a, 2, 3)",
                                  "lin(1, 5, 0)", "1:2:x", "1:1000000:1"])
def test_parse_values_rejects_bad_ranges(spec):
    with pytest.raises(ValueError):
        batch.parse_values(spec)


def test_expand_accepts_ranges_for_values_and_settings():
    tasks = batch.expand(["rank(-ts_delta(close, {d}))"], {"d": "2:6:2"}, {"decay": "lin(0, 10, 3)", "truncation": "0.05, 0.1"},
                         settings())
    assert len(tasks) == 3 * 3 * 2
    assert sorted({t.settings.decay for t in tasks}) == [0, 5, 10]
    assert sorted({t.params["d"] for t in tasks}) == [2, 4, 6]
    with pytest.raises(ValueError, match="limit"):
        batch.expand(["rank(ts_delta(close, {a}) + {b})"], {"a": "1:100:1", "b": "1:100:1"}, {}, settings())


def test_report_by_hand():
    row = lambda a, decay, sharpe, net, status="done": {
        "status": status, "params": {"a": a}, "varied": {"decay": decay}, "sharpe": sharpe, "net_sharpe": net,
        "test_sharpe": sharpe / 2, "turnover": 0.1}
    rows = [row(1, 0, 1.0, -1.0), row(1, 5, 3.0, 1.0), row(2, 0, 2.0, 0.5), row(2, 5, 6.0, 2.0),
            row(3, 0, 9.0, 9.0, status="error")]
    out = batch.report(rows)
    assert out["overall"] == {"count": 4, "median_sharpe": 2.5, "best_sharpe": 6.0, "worst_sharpe": 1.0, "positive": 4,
                              "positive_after_costs": 3, "median_net_sharpe": 0.75}
    by_name = {e["name"]: e for e in out["effects"]}
    assert by_name["a"]["kind"] == "value" and by_name["decay"]["kind"] == "setting"
    assert [(l["value"], l["count"], l["sharpe"], l["net_sharpe"]) for l in by_name["a"]["levels"]] == [(1, 2, 2.0, 0.0), (2, 2, 4.0, 1.25)]
    assert [(l["value"], l["sharpe"], l["test_sharpe"]) for l in by_name["decay"]["levels"]] == [(0, 1.5, 0.75), (5, 4.5, 2.25)]
    # The parameter that moves the median most comes first.
    assert [e["name"] for e in out["effects"]] == ["decay", "a"] and by_name["decay"]["spread"] == 3.0


def test_report_skips_parameters_with_one_value_and_empty_batches():
    rows = [{"status": "done", "params": {"a": 1}, "varied": {}, "sharpe": 1.0, "net_sharpe": 0.0, "test_sharpe": 0.0, "turnover": 0.1}]
    assert batch.report(rows)["effects"] == []
    assert batch.report([]) == {"overall": None, "effects": []}


def test_batch_report_and_csv_cover_every_finished_row(lib):
    job = batch.start(["rank(-ts_delta(close, {d}))"], {"d": "2:4:1"}, {"decay": [0, 3]}, settings(), workers=1, source=lib,
                      wait_for=True)
    view = job.view()
    assert view["report"]["overall"]["count"] == 6
    effect = next(e for e in view["report"]["effects"] if e["name"] == "d")
    assert [l["value"] for l in effect["levels"]] == [2, 3, 4] and all(l["count"] == 2 for l in effect["levels"])
    level = next(l for l in effect["levels"] if l["value"] == 3)
    members = [r["sharpe"] for r in view["rows"] if r["params"] == {"d": 3}]
    assert level["sharpe"] == pytest.approx(np.median(members))
    lines = batch.results_csv(view["rows"]).splitlines()
    assert lines[0].split(",")[:4] == ["expression", "status", "d", "setting_decay"] and len(lines) == 7


def test_batch_rows_match_single_simulations(lib):
    job = batch.start(["rank(-ts_delta(close, {d}))", "rank(nope)"], {"d": [3, 5]}, {"decay": [0, 3]}, settings(),
                      workers=1, source=lib, wait_for=True)
    view = job.view()
    assert view["status"] == "done" and view["total"] == 6 and view["done"] == 6 and view["errors"] == 2
    bad = [r for r in view["rows"] if r["status"] == "error"]
    assert all("nope" in r["error"] for r in bad)
    row = next(r for r in view["rows"] if r["expression"] == REVERSAL and r["varied"] == {"decay": 3})
    single = simulate(REVERSAL, settings(decay=3), source=lib, store=False)
    assert row["sharpe"] == pytest.approx(single["summary"]["in_sample"]["gross"]["sharpe"])
    assert row["net_sharpe"] == pytest.approx(single["summary"]["in_sample"]["net"]["sharpe"])
    assert row["test_sharpe"] == pytest.approx(single["summary"]["test"]["gross"]["sharpe"])
    days = int(np.median([r["days"] for r in view["rows"] if r["status"] == "done"]))
    assert view["luck_sharpe"] == pytest.approx(expected_max_sharpe(4, days))
    # A finished batch can be read back from disk, as after a restart.
    batch._JOBS.pop(job.id)
    assert batch.get(job.id)["rows"][0]["expression"] == view["rows"][0]["expression"]
    assert any(b["id"] == job.id and "rows" not in b for b in batch.recent())


def test_batch_rows_save_to_the_library_without_simulating_again(lib, monkeypatch):
    job = batch.start([REVERSAL], {}, {}, settings(), workers=1, source=lib, wait_for=True)
    monkeypatch.setattr("alphasim.sim.run.simulate_with_pnl", lambda *a, **k: pytest.fail("simulated again"))
    saved = batch.save_rows(job.id, [0], tags=["batch"])
    assert saved[0]["tags"] == ["batch"] and saved[0]["expression"] == REVERSAL
    assert saved[0]["metrics"]["in_sample"]["gross"]["sharpe"] == pytest.approx(job.rows[0]["sharpe"])
    assert library.series(saved[0]["id"], lib)["gross"].shape == (len(lib.dates) - np.searchsorted(lib.dates, np.datetime64("2015-01-01")),)
    with pytest.raises(ValueError):
        batch.save_rows(job.id, [5])


def test_cancelled_batch_stops_and_says_so(lib):
    tasks = ["rank(-ts_delta(close, {d}))"]
    job = batch.Job("cancelme", "2026-01-01T00:00:00+00:00", CheckThresholds().model_dump(),
                    [{"index": i, "expression": f"rank(-ts_delta(close, {i + 2}))", "settings": settings().model_dump(mode="json"),
                      "status": "queued", "varied": {}} for i in range(3)])
    job.cancel.set()
    batch._run(job, [batch.Task(r["expression"], settings(), {}) for r in job.rows], 1, lib)
    assert job.status == "cancelled" and all(r["status"] == "cancelled" for r in job.rows)
    assert tasks  # The request itself was valid.


def test_batch_runs_in_worker_processes(lib):
    """Workers load the dataset themselves, so this uses the real process pool."""
    job = batch.start(["rank(-ts_delta(close, {d}))"], {"d": [2, 3, 4]}, {}, settings(), workers=2, wait_for=True)
    view = job.view()
    assert view["errors"] == 0 and view["done"] == 3
    single = simulate("rank(-ts_delta(close, 3))", settings(), source=lib, store=False)
    row = next(r for r in view["rows"] if r["expression"] == "rank(-ts_delta(close, 3))")
    assert row["sharpe"] == pytest.approx(single["summary"]["in_sample"]["gross"]["sharpe"])


# ------------------------------------------------------------ API


@pytest.fixture()
def client(lib):
    return TestClient(app)


def test_api_library_round_trip(client):
    body = {"expression": REVERSAL, "settings": BASE, "name": "api alpha", "tags": ["x"]}
    saved = client.post("/api/alphas", json=body)
    assert saved.status_code == 200
    alpha = saved.json()
    other = client.post("/api/alphas", json={**body, "expression": "rank(volume)", "name": "other"}).json()
    assert {a["id"] for a in client.get("/api/alphas").json()} == {alpha["id"], other["id"]}
    assert client.get("/api/alphas", params={"dataset": "none"}).json() == []

    assert client.patch(f"/api/alphas/{alpha['id']}", json={"favourite": True}).json()["favourite"] is True
    matrix = client.post("/api/alphas/correlation", json={"ids": [alpha["id"], other["id"]]}).json()
    assert matrix["names"] == ["api alpha", "other"] and matrix["matrix"][0][0] == 1.0
    assert client.post(f"/api/alphas/{alpha['id']}/refresh").json()["id"] == alpha["id"]
    assert client.delete(f"/api/alphas/{alpha['id']}").status_code == 200
    assert client.delete(f"/api/alphas/{alpha['id']}").status_code == 404
    assert client.patch("/api/alphas/missing", json={"name": "x"}).status_code == 404
    assert client.post("/api/alphas/correlation", json={"ids": ["missing", other["id"]]}).status_code == 404
    assert client.post("/api/alphas", json={**body, "expression": "rank(nope)"}).status_code == 422


def test_api_batch_round_trip(client):
    request = {"templates": ["rank(-ts_delta(close, {d}))"], "variables": {"d": [3, 5]}, "settings": BASE, "workers": 1}
    assert client.post("/api/batches/preview", json=request).json() == {
        "total": 2, "sample": ["rank(-ts_delta(close, 3))", "rank(-ts_delta(close, 5))"], "values": {"d": [3, 5]}}
    ranged = client.post("/api/batches/preview", json={**request, "variables": {"d": "2:10:2"}, "grid": {"decay": "lin(0, 10, 3)"}})
    assert ranged.json()["total"] == 15 and ranged.json()["values"] == {"d": [2, 4, 6, 8, 10], "decay": [0, 5, 10]}
    assert client.post("/api/batches/preview", json={**request, "variables": {"d": "5:1:1"}}).status_code == 400
    assert client.post("/api/batches/preview", json={**request, "variables": {}}).status_code == 400
    started = client.post("/api/batches", json=request).json()
    batch._JOBS[started["id"]].cancel.wait(0)   # The job runs on a thread; poll until it's done.
    for _ in range(600):
        info = client.get(f"/api/batches/{started['id']}").json()
        if info["status"] != "running":
            break
        import time

        time.sleep(0.05)
    assert info["status"] == "done" and info["errors"] == 0 and len(info["rows"]) == 2
    text = client.get(f"/api/batches/{started['id']}").text
    assert "NaN" not in text and "Infinity" not in text
    saved = client.post(f"/api/batches/{started['id']}/save", json={"indices": [1], "tags": ["b"]}).json()
    assert saved[0]["expression"] == "rank(-ts_delta(close, 5))"
    csv = client.get(f"/api/batches/{started['id']}/results.csv")
    assert csv.headers["content-type"].startswith("text/csv")
    lines = csv.text.splitlines()
    assert lines[0].startswith("expression,status,d,sharpe") and len(lines) == 3 and ",3," in lines[1]
    assert info["report"]["effects"][0]["name"] == "d"
    assert client.get("/api/batches/unknown/results.csv").status_code == 404
    assert client.get("/api/batches/unknown").status_code == 404
    assert client.post("/api/batches/unknown/cancel").status_code == 404
    assert any(b["id"] == started["id"] for b in client.get("/api/batches").json())


def test_api_field_stats_and_benchmark(client):
    stats = client.get("/api/fields/close/stats", params={"dataset": "synth"}).json()
    assert stats["name"] == "close" and stats["stats"]["coverage_by_year"] and stats["stats"]["samples"]
    assert client.get("/api/fields/nope/stats", params={"dataset": "synth"}).status_code == 404
    assert client.get("/api/meta", params={"dataset": "synth"}).json()["benchmark"] is None
    hedged = client.post("/api/simulate", json={"expression": "rank(returns)", "settings": {**BASE, "hedge": "index"}})
    assert hedged.status_code == 400 and "benchmark" in hedged.json()["detail"]
