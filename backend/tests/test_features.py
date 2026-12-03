"""Feature layer: spec rules, every validator check, exposure, dependencies, run ids and the API."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from alphasim.api.app import app
from alphasim.features import SpecError, load_source, load_specs, parse_spec, validate, validate_all
from alphasim.features.workspace import feature_data_dir
from alphasim.sim.run import simulate
from alphasim.sim.settings import SimSettings

GOOD = {"id": "px_ret_mean_5", "version": 1, "category": "price", "description": "Mean return over 5 sessions",
        "unit": "ratio", "expr": "ts_mean(returns, 5)", "author": "llm"}

LEAK_SHIFT = '''
import numpy as np

def compute(ctx):
    r = ctx.field("returns")
    out = np.full(ctx.shape, np.nan)
    out[:-1] = r[1:]          # Tomorrow's return: look-ahead.
    return out
'''

LEAK_FULL_SAMPLE = '''
import numpy as np

def compute(ctx):
    c = ctx.field("close")
    return (c - np.nanmean(c, axis=0)) / np.nanstd(c, axis=0)   # Whole-history statistics.
'''


class Features:
    def __init__(self, root):
        self.root = root

    def write(self, spec: dict, python: str | None = None) -> None:
        folder = self.root / spec["category"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{spec['id']}.yaml").write_text(yaml.safe_dump(spec))
        if python is not None:
            (folder / spec["python"]).write_text(python)

    def python(self, fid: str, code: str, inputs: list[str], unit: str = "number", category: str = "technical") -> dict:
        spec = {"id": fid, "version": 1, "category": category, "description": "test", "unit": unit,
                "python": f"{fid}.py", "inputs": inputs, "author": "llm"}
        self.write(spec, code)
        return spec


@pytest.fixture
def fx(synth, tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHASIM_FEATURES", str(tmp_path / "features"))
    shutil.rmtree(feature_data_dir("synth"), ignore_errors=True)
    return Features(tmp_path / "features")


def ws():
    return load_source("synth")


def check(report: dict, name: str) -> dict:
    return next(c for c in report["checks"] if c["name"] == name)


def run(fid: str) -> dict:
    workspace = ws()
    report, _ = validate(workspace.specs[fid], workspace)
    return report


# ------------------------------------------------------------ spec rules


def test_a_good_spec_parses():
    spec = parse_spec(GOOD)
    assert spec.id == "px_ret_mean_5" and spec.expr == "ts_mean(returns, 5)" and spec.unit == "ratio"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"id": "ret_mean_5"}, "must start with 'px_'"),
        ({"id": "PxRet"}, "snake_case"),
        ({"category": "magic"}, "category must be one of"),
        ({"unit": "dollars"}, "unit must be one of"),
        ({"author": "bot"}, "author must be one of"),
        ({"python": "x.py"}, "exactly one of 'expr' or 'python'"),
        ({"description": ""}, "'description' is required"),
        ({"version": 0}, "version must be"),
        ({"colour": "red"}, "Unknown keys: colour"),
        ({"inputs": ["close"]}, "only for python specs"),
    ],
)
def test_spec_rules(change, message):
    with pytest.raises(SpecError, match=message):
        parse_spec({**GOOD, **change})


def test_python_spec_needs_inputs():
    data = {**GOOD, "id": "tech_x_1", "category": "technical", "python": "tech_x_1.py"}
    del data["expr"]
    with pytest.raises(SpecError, match="must list its 'inputs'"):
        parse_spec(data)


def test_file_location_and_bad_files_dont_hide_others(fx):
    fx.write(GOOD)
    (fx.root / "volume").mkdir()
    (fx.root / "volume" / "px_ret_mean_5.yaml").write_text(yaml.safe_dump(GOOD))  # Wrong folder, same id.
    (fx.root / "price" / "broken.yaml").write_text("id: [unclosed")
    specs, errors = load_specs()
    assert list(specs) == ["px_ret_mean_5"]
    assert "must be in features/price/" in errors["volume/px_ret_mean_5.yaml"]
    assert "price/broken.yaml" in errors


# ------------------------------------------------------------ validation


def test_good_feature_passes_and_is_exposed(fx):
    fx.write(GOOD)
    assert ws().state("px_ret_mean_5")["state"] == "not_validated"
    assert "px_ret_mean_5" not in ws().fields
    report = run("px_ret_mean_5")
    assert report["status"] == "pass", report
    assert {c["name"] for c in report["checks"]} >= {"Dependencies", "Unit", "Coverage", "Values", "Look-ahead", "Duplicate"}
    workspace = ws()
    assert workspace.state("px_ret_mean_5")["state"] == "valid"
    assert workspace.fields["px_ret_mean_5"]["feature"] is True
    direct = np.asarray(workspace.panel.field("returns"))
    expected = np.full(direct.shape, np.nan)
    for t in range(4, len(direct)):
        expected[t] = direct[t - 4 : t + 1].mean(axis=0)
    full = ~np.isnan(expected)  # ts_mean also accepts windows with gaps; compare complete windows.
    np.testing.assert_allclose(np.asarray(workspace.field("px_ret_mean_5"))[full], expected[full], rtol=1e-9)


def test_feature_in_an_alpha_equals_the_inline_expression(fx):
    fx.write(GOOD)
    run("px_ret_mean_5")
    # A feature is computed before the universe mask, like a raw field, so it matches the inline
    # expression exactly with Pasteurize off.
    s = SimSettings(dataset="synth", universe="TOP10", start="2015-01-01", test_period_months=12, pasteurize=False)
    by_feature = simulate("rank(-px_ret_mean_5)", s, store=False)
    inline = simulate("rank(-ts_mean(returns, 5))", s, store=False)
    assert by_feature["summary"]["all"]["gross"]["sharpe"] == pytest.approx(inline["summary"]["all"]["gross"]["sharpe"])


def test_leak_by_shifting_is_rejected(fx):
    fx.python("tech_leak_shift", LEAK_SHIFT, ["returns"])
    report = run("tech_leak_shift")
    assert report["status"] == "fail"
    assert check(report, "Look-ahead")["status"] == "fail"
    assert "uses future data" in check(report, "Look-ahead")["detail"]
    assert "tech_leak_shift" not in ws().fields


def test_leak_by_whole_history_statistics_is_rejected(fx):
    fx.python("tech_leak_norm", LEAK_FULL_SAMPLE, ["close"])
    report = run("tech_leak_norm")
    assert check(report, "Look-ahead")["status"] == "fail"


def test_valid_python_feature_passes(fx):
    code = "import numpy as np\n\ndef compute(ctx):\n    return ctx.op('ts_sum', ctx.field('returns') > 0, 10)\n"
    fx.python("tech_up_days_10", code, ["returns"])
    report = run("tech_up_days_10")
    assert report["status"] == "pass", report
    assert check(report, "Unit")["status"] == "warn"


def test_python_reading_an_undeclared_input_fails(fx):
    code = "def compute(ctx):\n    return ctx.field('close')\n"
    fx.python("tech_sneaky", code, ["returns"])
    detail = check(run("tech_sneaky"), "Compute")["detail"]
    assert "'close' is not listed in this spec's inputs" in detail


def test_infinities_and_wrong_shape_fail(fx):
    fx.python("tech_inf", "import numpy as np\n\ndef compute(ctx):\n    return np.full(ctx.shape, np.inf)\n", ["returns"])
    assert check(run("tech_inf"), "Values")["status"] == "fail"
    fx.python("tech_shape", "import numpy as np\n\ndef compute(ctx):\n    return np.zeros(3)\n", ["returns"])
    assert "expected" in check(run("tech_shape"), "Compute")["detail"]


def test_unit_mismatch_fails(fx):
    fx.write({**GOOD, "unit": "price"})
    report = run("px_ret_mean_5")
    assert check(report, "Unit")["status"] == "fail"
    assert "gives ratio" in check(report, "Unit")["detail"]


def test_constant_indicator_unit_is_accepted(fx):
    fx.write({**GOOD, "id": "evt_up_day", "category": "event", "unit": "number", "expr": "if_else(returns > 0, 1, 0)"})
    report = run("evt_up_day")
    assert check(report, "Unit")["status"] == "pass", report


def test_constant_values_fail(fx):
    fx.write({**GOOD, "id": "misc_one", "category": "other", "unit": "number", "expr": "returns * 0 + 1"})
    assert check(run("misc_one"), "Values")["status"] == "fail"


def test_duplicate_of_a_field_fails(fx):
    fx.write({**GOOD, "id": "px_close_copy", "unit": "price", "expr": "close * 2"})
    result = check(run("px_close_copy"), "Duplicate")
    # The synthetic open tracks the close almost exactly, so either is a correct match.
    assert result["status"] == "fail" and ("'close'" in result["detail"] or "'open'" in result["detail"])


def test_a_smoothed_price_is_not_a_duplicate(fx):
    # Levels correlate almost perfectly across stocks; day-to-day changes don't.
    fx.write({**GOOD, "id": "px_close_mean_20", "unit": "price", "expr": "ts_mean(close, 20)"})
    assert check(run("px_close_mean_20"), "Duplicate")["status"] == "pass"


def test_cross_sectional_operator_warns(fx):
    fx.write({**GOOD, "id": "px_ret_rank_5", "unit": "number", "expr": "rank(ts_mean(returns, 5))"})
    report = run("px_ret_rank_5")
    assert report["status"] == "pass"
    assert check(report, "Cross-sectional")["status"] == "warn"


def test_unknown_field_is_unavailable(fx):
    fx.write({**GOOD, "expr": "ts_mean(delivery_pct, 5)"})
    workspace = ws()
    assert workspace.state("px_ret_mean_5")["state"] == "unavailable"
    assert "delivery_pct" in workspace.state("px_ret_mean_5")["reason"]


def test_dataset_restriction(fx):
    fx.write({**GOOD, "datasets": ["nse_master"]})
    assert "restricted to nse_master" in ws().state("px_ret_mean_5")["reason"]


# ------------------------------------------------------------ dependencies


def test_dependent_needs_its_dependency_validated_first(fx):
    fx.write(GOOD)
    fx.write({**GOOD, "id": "px_ret_mean_5_smooth", "expr": "ts_mean(px_ret_mean_5, 20)"})
    report = run("px_ret_mean_5_smooth")
    assert check(report, "Dependencies")["status"] == "fail"
    reports = validate_all(ws)
    assert [r["id"] for r in reports] == ["px_ret_mean_5", "px_ret_mean_5_smooth"]
    assert all(r["status"] == "pass" for r in reports)
    assert {"px_ret_mean_5", "px_ret_mean_5_smooth"} <= set(ws().fields)


def test_changing_a_dependency_unexposes_its_dependents(fx):
    fx.write(GOOD)
    fx.write({**GOOD, "id": "px_ret_mean_5_smooth", "expr": "ts_mean(px_ret_mean_5, 20)"})
    validate_all(ws)
    fx.write({**GOOD, "version": 2, "expr": "ts_mean(returns, 6)"})
    workspace = ws()
    assert workspace.state("px_ret_mean_5")["state"] == "not_validated"
    assert "px_ret_mean_5_smooth" not in workspace.fields
    validate_all(ws)
    assert "px_ret_mean_5_smooth" in ws().fields


def test_cycles_are_reported(fx):
    fx.write({**GOOD, "id": "px_a_1", "expr": "px_b_1 + returns"})
    fx.write({**GOOD, "id": "px_b_1", "expr": "px_a_1 * 2"})
    workspace = ws()
    assert "circular dependency" in workspace.state("px_a_1")["reason"] + workspace.state("px_b_1")["reason"]


def test_run_id_tracks_the_definition_of_used_features(fx):
    fx.write(GOOD)
    fx.write({**GOOD, "id": "px_other_1", "expr": "ts_mean(returns, 3)"})
    validate_all(ws)
    s = SimSettings(dataset="synth", universe="TOP10", start="2015-01-01")
    first = simulate("rank(px_ret_mean_5)", s, store=False)["run_id"]
    fx.write({**GOOD, "id": "px_other_1", "version": 2, "expr": "ts_mean(returns, 4)"})
    validate_all(ws)
    assert simulate("rank(px_ret_mean_5)", s, store=False)["run_id"] == first  # Unused feature changed.
    fx.write({**GOOD, "version": 2})
    validate_all(ws)
    assert simulate("rank(px_ret_mean_5)", s, store=False)["run_id"] != first


# ------------------------------------------------------------ API


def test_api_preview_save_and_list(fx):
    client = TestClient(app)
    preview = client.post("/api/features/preview", json={"spec": {**GOOD, "author": "ui"}, "dataset": "synth"}).json()
    assert preview["report"]["status"] == "pass"
    assert len(preview["stats"]["samples"]) == 3 and preview["stats"]["histogram"]["counts"]
    assert not (fx.root / "price" / "px_ret_mean_5.yaml").exists()  # Preview never saves.

    saved = client.post("/api/features", json={"spec": {**GOOD, "author": "ui"}, "dataset": "synth"})
    assert saved.status_code == 200
    assert yaml.safe_load((fx.root / "price" / "px_ret_mean_5.yaml").read_text())["author"] == "ui"
    listed = client.get("/api/features", params={"dataset": "synth"}).json()["features"]
    assert listed[0]["id"] == "px_ret_mean_5" and listed[0]["state"] == "valid"
    assert any(f["name"] == "px_ret_mean_5" for f in client.get("/api/fields", params={"dataset": "synth"}).json())

    again = client.post("/api/features", json={"spec": GOOD, "dataset": "synth"})
    assert again.status_code == 409


def test_api_refuses_failing_and_python_features(fx):
    client = TestClient(app)
    bad = client.post("/api/features", json={"spec": {**GOOD, "unit": "price"}, "dataset": "synth"})
    assert bad.status_code == 422 and bad.json()["report"]["status"] == "fail"
    assert not (fx.root / "price" / "px_ret_mean_5.yaml").exists()
    python = {**GOOD, "python": "x.py", "inputs": ["close"]}
    del python["expr"]
    assert client.post("/api/features", json={"spec": python, "dataset": "synth"}).status_code == 422
    assert client.post("/api/features/preview", json={"spec": {**GOOD, "id": "bad"}, "dataset": "synth"}).status_code == 422
