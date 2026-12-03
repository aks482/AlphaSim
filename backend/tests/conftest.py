from __future__ import annotations

import pytest

from alphasim.data.curate import curate
from alphasim.data.panels import Panel, build_panels
from alphasim.data.synthetic import write_synthetic_dataset


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """A synthetic dataset built through the real pipeline, with its known true values."""
    home = tmp_path_factory.mktemp("alphasim_home")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ALPHASIM_HOME", str(home))
        truth = write_synthetic_dataset()
        curate("synth")
        build_panels("synth")
        yield truth, Panel.load("synth")
