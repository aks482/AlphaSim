"""Importing this package registers every operator."""

from alphasim.operators import arithmetic, crosssectional, group, logical, timeseries, transform, vector  # noqa: F401
from alphasim.operators.registry import OPERATORS, Operator, Param

__all__ = ["OPERATORS", "Operator", "Param"]
