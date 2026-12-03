"""docs/PARITY.md must match the operator registry."""

from alphasim import parity
from alphasim.operators import OPERATORS


def test_parity_doc_is_current(monkeypatch):
    monkeypatch.delenv("ALPHASIM_HOME", raising=False)
    assert parity.parity_path().read_text(encoding="utf-8") == parity.render(), "Run: alphasim parity"


def test_every_listed_brain_operator_is_implemented():
    listed = {n for names in parity.BRAIN_OPERATORS.values() for n in names.split()}
    assert not sorted(listed - set(OPERATORS))


def test_difference_notes_name_real_operators():
    assert not sorted(set(parity.DIFFERS) - set(OPERATORS))
