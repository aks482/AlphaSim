"""Errors that carry a source position, so the editor can underline the exact text."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExprError:
    message: str
    start: int
    end: int

    def to_dict(self) -> dict:
        return asdict(self)


class ExprErrors(Exception):
    """One or more problems in an expression."""

    def __init__(self, errors: list[ExprError]):
        super().__init__("; ".join(e.message for e in errors))
        self.errors = errors
