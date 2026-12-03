"""Evaluate a checked expression over a panel. Identical sub-expressions are computed once."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from alphasim.expr.check import CONSTANTS, Analysis
from alphasim.expr.errors import ExprError, ExprErrors
from alphasim.expr.parser import Call, Name, Node, Number, String, canonical
from alphasim.operators import OPERATORS


@dataclass
class EvalContext:
    """Field access for one evaluation.

    field_source: anything with .field(name) and .fields, such as a Panel.
    universe_mask: dates x instruments booleans for the simulation's universe.
    pasteurize: if true, numeric fields are NaN outside the universe when loaded.
    """

    field_source: object
    universe_mask: np.ndarray
    pasteurize: bool = True
    cache: dict[str, object] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.universe_mask.shape

    def load(self, name: str) -> np.ndarray:
        key = f"\0field:{name}"
        if key not in self.cache:
            values = np.asarray(self.field_source.field(name), dtype=np.float64)
            kind = self.field_source.fields[name].get("type")
            if self.pasteurize and kind == "vector":
                values = np.where(self.universe_mask[:, :, None], values, np.nan)
            elif self.pasteurize and kind != "group":
                values = np.where(self.universe_mask, values, np.nan)
            self.cache[key] = values
        return self.cache[key]


class _Evaluator:
    def __init__(self, context: EvalContext):
        self.context = context
        self.locals: dict[str, object] = {}

    def as_matrix(self, value) -> np.ndarray:
        if isinstance(value, np.ndarray):
            return value
        return np.full(self.context.shape, float(value))

    def visit(self, node: Node):
        if isinstance(node, Number):
            return node.value
        if isinstance(node, String):
            return node.value
        if isinstance(node, Name):
            if node.name in self.locals:
                return self.locals[node.name]
            if node.name in CONSTANTS:
                return CONSTANTS[node.name]
            return self.context.load(node.name)
        if isinstance(node, Call):
            return self.call(node)
        raise TypeError(type(node).__name__)

    def call(self, node: Call):
        # Local variables have no global meaning, so calls using them can't share the cache.
        key = canonical(node) if not self.locals else None
        if key is not None and key in self.context.cache:
            return self.context.cache[key]
        operator = OPERATORS[node.name]
        fixed = [p for p in operator.params if not p.variadic]
        positional = []
        for p in operator.params:
            if p.variadic:
                break
            positional.append(p)
        args: list[object] = []
        kwargs: dict[str, object] = {}
        index = 0

        def coerce(param, value):
            if param.kind in ("matrix", "group"):
                return self.as_matrix(value)
            if param.kind == "vector":
                return value
            if param.kind in ("int", "window"):
                return int(value)
            if param.kind == "bool":
                return bool(value)
            return value

        extras: list[object] = []
        for arg in node.args:
            value = self.visit(arg.value)
            if arg.name is not None:
                param = next(p for p in fixed if p.name == arg.name)
                kwargs[param.name] = coerce(param, value)
            elif index < len(positional):
                kwargs[positional[index].name] = coerce(positional[index], value)
                index += 1
            else:
                extras.append(self.as_matrix(value))
        for p in positional:
            if p.name in kwargs:
                args.append(kwargs.pop(p.name))
            else:
                args.append(p.default)
        if operator.needs_context:
            kwargs["context"] = self.context
        try:
            with np.errstate(all="ignore"):
                out = operator.fn(*args, *extras, **kwargs)
        except ValueError as exc:
            raise ExprErrors([ExprError(str(exc), node.start, node.end)]) from None
        out = np.asarray(out, dtype=np.float64)
        # Invalid results are NaN everywhere, so no operator can leak an infinity.
        out = np.where(np.isinf(out), np.nan, out)
        out.setflags(write=False)
        if key is not None:
            self.context.cache[key] = out
        return out


def evaluate(analysis: Analysis, context: EvalContext) -> np.ndarray:
    """Return the alpha as a dates x instruments matrix."""
    evaluator = _Evaluator(context)
    try:
        for statement in analysis.program.statements:
            evaluator.locals[statement.name] = evaluator.visit(statement.value)
        return evaluator.as_matrix(evaluator.visit(analysis.program.result))
    except RecursionError:
        source = analysis.program.source
        raise ExprErrors([ExprError("Expression is too long or deeply nested. Split it with variables.", 0, len(source))]) from None
