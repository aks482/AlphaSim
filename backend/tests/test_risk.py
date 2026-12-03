"""Risk-factor neutralization: the residual has no factor exposure, nothing looks ahead, signal survives."""

from __future__ import annotations

import numpy as np
import pytest

from alphasim.sim import risk
from alphasim.sim.run import simulate
from alphasim.sim.settings import SimSettings

MODELS = sorted(risk.MODELS)


class Perturbed:
    """The panel with every numeric field changed after `cutoff`."""

    def __init__(self, panel, cutoff):
        self.panel, self.cutoff = panel, cutoff
        self.fields, self.meta, self.dates = panel.fields, panel.meta, panel.dates
        self.instruments, self.version = panel.instruments, panel.version + f"-perturbed-{cutoff}"

    def field(self, name):
        values = np.array(self.panel.field(name), dtype=np.float64)
        if self.fields[name].get("type") != "group":
            rng = np.random.default_rng(abs(hash(name)) % 2**32)
            values[self.cutoff + 1 :] *= rng.uniform(0.5, 1.5, values[self.cutoff + 1 :].shape)
        return values


@pytest.fixture
def panel(synth):
    return synth[1]


@pytest.mark.parametrize("model", MODELS)
def test_residual_has_no_factor_exposure(panel, model):
    universe = np.asarray(panel.universe("ALL"))
    rng = np.random.default_rng(0)
    alpha = np.where(universe, rng.normal(size=universe.shape), np.nan)
    out = risk.neutralize(alpha, model, panel, universe)
    factors = risk.exposures(model, panel, universe)
    for t in range(300, len(alpha), 97):
        members = ~np.isnan(out[t])
        assert abs(out[t, members].sum()) < 1e-8  # Intercept: market neutral.
        for f in factors[:, t, :]:
            assert abs(out[t, members] @ f[members]) < 1e-7


@pytest.mark.parametrize("model", MODELS)
def test_exposures_do_not_look_ahead(panel, model):
    universe = np.asarray(panel.universe("ALL"))
    full = risk.exposures(model, panel, universe)
    for cutoff in (400, 900):
        changed = risk.exposures(model, Perturbed(panel, cutoff), universe)
        np.testing.assert_array_equal(full[:, : cutoff + 1], changed[:, : cutoff + 1], err_msg=f"{model} looked ahead at {cutoff}")


@pytest.mark.parametrize("model", MODELS + ["market", "industry"])
def test_delay_1_weights_use_no_same_day_data(panel, model):
    """Under delay 1, the weights for day T+1 may only depend on data up to day T."""
    from alphasim.sim.pipeline import target_weights

    universe = np.asarray(panel.universe("ALL"))
    s = SimSettings(dataset="synth", universe="ALL", delay=1, neutralization=model)
    alpha = np.asarray(panel.field("returns"), dtype=np.float64)
    full = target_weights(alpha, universe, s, panel).weights
    for cutoff in (500, 1000):
        changed_source = Perturbed(panel, cutoff)
        changed_alpha = changed_source.field("returns")
        changed = target_weights(changed_alpha, universe, s, changed_source).weights
        np.testing.assert_allclose(full[: cutoff + 2], changed[: cutoff + 2], atol=1e-12,
                                   err_msg=f"{model} used same-day data at T+1 = {cutoff + 1}")


def test_a_factor_is_removed_completely(panel):
    universe = np.asarray(panel.universe("ALL"))
    momentum = risk.exposures("slow", panel, universe)[3]
    alpha = np.where(universe, momentum, np.nan)
    out = risk.neutralize(alpha, "slow", panel, universe)
    assert np.nanmax(np.abs(out[300:])) < 1e-8


@pytest.mark.parametrize("model", ["slow", "statistical"])
def test_planted_signal_survives_neutralization(synth, model):
    s = SimSettings(dataset="synth", universe="ALL", start="2015-01-01", delay=0, neutralization=model, test_period_months=12)
    result = simulate("planted_signal", s, store=False)
    assert result["summary"]["all"]["gross"]["sharpe"] > 1.5
    assert not result["warnings"] or all("neutraliz" not in w for w in result["warnings"])


def test_unknown_model_is_rejected(panel):
    with pytest.raises(ValueError, match="Unknown risk model"):
        risk.exposures("magic", panel, np.asarray(panel.universe("ALL")))
