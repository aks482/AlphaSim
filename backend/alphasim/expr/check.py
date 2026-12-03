"""Static checks, run before any data is touched: names, argument kinds and units."""

from __future__ import annotations

from dataclasses import dataclass, field

from alphasim.expr.errors import ExprError, ExprErrors
from alphasim.expr.parser import Assign, Call, Name, Node, Number, Program, String, parse
from alphasim.operators import OPERATORS, Operator, Param

DIMENSIONLESS = {"ratio", "percent", "number"}
CONSTANTS = {"nan": float("nan"), "true": 1.0, "false": 0.0}

# Unit of a compound quantity that can no longer be checked.
MIXED = "mixed"
# Unit of a literal number, which is compatible with anything.
ANY = "any"
_PRODUCTS = {
    frozenset({"price", "shares"}): "currency",
    frozenset({"currency_per_share", "shares"}): "currency",
}


@dataclass(frozen=True)
class Catalog:
    """What the expression can refer to. fields maps a name to {'type': ..., 'unit': ...}."""

    fields: dict[str, dict]


@dataclass
class _Value:
    kind: str  # matrix, group, scalar or string
    unit: str = ANY
    const: float | str | None = None


@dataclass
class Analysis:
    program: Program
    kind: str
    unit: str
    warnings: list[ExprError] = field(default_factory=list)
    fields_used: set[str] = field(default_factory=set)
    operators_used: set[str] = field(default_factory=set)


def _compatible(a: str, b: str) -> bool:
    if ANY in (a, b) or MIXED in (a, b):
        return True
    if a in DIMENSIONLESS and b in DIMENSIONLESS:
        return True
    return a == b


class _Checker:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.errors: list[ExprError] = []
        self.warnings: list[ExprError] = []
        self.locals: dict[str, _Value] = {}
        self.fields_used: set[str] = set()
        self.operators_used: set[str] = set()

    def error(self, message: str, node: Node) -> _Value:
        self.errors.append(ExprError(message, node.start, node.end))
        return _Value("matrix", MIXED)

    def visit(self, node: Node) -> _Value:
        if isinstance(node, Number):
            return _Value("scalar", ANY, node.value)
        if isinstance(node, String):
            return _Value("string", ANY, node.value)
        if isinstance(node, Name):
            return self.name(node)
        if isinstance(node, Call):
            return self.call(node)
        raise TypeError(type(node).__name__)

    def name(self, node: Name) -> _Value:
        if node.name in self.locals:
            return self.locals[node.name]
        if node.name in CONSTANTS:
            return _Value("scalar", ANY, CONSTANTS[node.name])
        info = self.catalog.fields.get(node.name)
        if info is None:
            hint = ""
            if node.name in OPERATORS:
                hint = f" {node.name} is an operator: write {OPERATORS[node.name].signature}."
            return self.error(f"Unknown field '{node.name}'.{hint}", node)
        self.fields_used.add(node.name)
        kind = info.get("type") if info.get("type") in ("group", "vector") else "matrix"
        return _Value(kind, info.get("unit", MIXED))

    def bind(self, node: Call, operator: Operator) -> list[tuple[Param, Node | None, _Value | None]] | None:
        """Match call arguments to parameters and report every mismatch."""
        params = list(operator.params)
        bound: dict[str, tuple[Node, _Value]] = {}
        extras: list[tuple[Param, Node, _Value]] = []
        fixed = [p for p in params if not p.variadic]
        variadic = next((p for p in params if p.variadic), None)
        # Parameters that come after a variadic one can only be given by name.
        positional = []
        for p in params:
            if p.variadic:
                break
            positional.append(p)

        ok = True
        index = 0
        for arg in node.args:
            value = self.visit(arg.value)
            if arg.name is not None:
                param = next((p for p in fixed if p.name == arg.name), None)
                if param is None:
                    names = ", ".join(p.name for p in fixed)
                    self.error(f"{operator.name} has no argument '{arg.name}'. It takes: {names}.", arg.value)
                    ok = False
                elif param.name in bound:
                    self.error(f"Argument '{arg.name}' of {operator.name} is given twice.", arg.value)
                    ok = False
                else:
                    bound[param.name] = (arg.value, value)
            elif index < len(positional):
                bound[positional[index].name] = (arg.value, value)
                index += 1
            elif variadic is not None:
                extras.append((variadic, arg.value, value))
            else:
                self.error(f"Too many arguments: {operator.signature}", arg.value)
                ok = False
        missing = [p.name for p in fixed if p.required and p.name not in bound]
        if missing:
            self.error(f"{operator.name} is missing {', '.join(missing)}: {operator.signature}", node)
            ok = False
        if not ok:
            return None
        out: list[tuple[Param, Node | None, _Value | None]] = []
        for p in fixed:
            pair = bound.get(p.name)
            out.append((p, pair[0], pair[1]) if pair else (p, None, None))
        out += [(p, n, v) for p, n, v in extras]
        return out

    def check_kind(self, operator: Operator, param: Param, arg: Node, value: _Value) -> None:
        label = f"'{param.name}' of {operator.name}"
        kind = param.kind
        if kind == "matrix":
            if value.kind == "group":
                self.error(f"{label} needs numbers, but this is a group. Group fields go in group operators such as group_rank.", arg)
            elif value.kind == "vector":
                self.error(f"{label} needs one number per stock, but this is a vector field. Reduce it first, e.g. vec_avg(...).", arg)
            elif value.kind == "string":
                self.error(f"{label} needs numbers, not text.", arg)
        elif kind == "group":
            if value.kind != "group":
                self.error(f"{label} needs a group such as sector, industry or bucket(...).", arg)
        elif kind == "vector":
            if value.kind != "vector":
                self.error(f"{label} needs a vector field.", arg)
        elif kind == "string":
            if value.kind != "string":
                self.error(f"{label} needs text in quotes.", arg)
        else:
            if value.kind != "scalar" or value.const is None:
                self.error(f"{label} must be a constant number.", arg)
                return
            number = float(value.const)
            if kind in ("int", "window") and number != int(number):
                self.error(f"{label} must be a whole number.", arg)
            elif kind == "window" and number < 1:
                self.error(f"{label} must be at least 1.", arg)

    def call(self, node: Call) -> _Value:
        operator = OPERATORS.get(node.name)
        if operator is None:
            for arg in node.args:
                self.visit(arg.value)
            if node.name in self.catalog.fields:
                return self.error(f"'{node.name}' is a field, not an operator, so it can't be called.", node)
            return self.error(f"Unknown operator '{node.name}'.", node)
        self.operators_used.add(node.name)
        bound = self.bind(node, operator)
        if bound is None:
            return _Value(operator.returns, MIXED)
        for param, arg, value in bound:
            if arg is not None and value is not None:
                self.check_kind(operator, param, arg, value)

        result_kind = operator.returns
        if result_kind == "matrix" and all(
            v is not None and v.kind == "scalar" for p, _, v in bound if p.kind == "matrix"
        ) and any(p.kind == "matrix" and v is not None for p, _, v in bound):
            constant = self.fold(node, bound)
            return _Value("scalar", ANY, constant)
        return _Value(result_kind, self.unit(node, operator, bound))

    def fold(self, node: Call, bound) -> float | None:
        """Constant arithmetic, so that windows like `d = 5 * 4` work."""
        values = [v.const for p, _, v in bound if p.kind == "matrix" and v is not None]
        if any(not isinstance(c, float) for c in values):
            return None
        a = values[0]
        b = values[1] if len(values) > 1 else None
        match node.name:
            case "add" if b is not None:
                return a + b
            case "subtract" if b is not None:
                return a - b
            case "multiply" if b is not None:
                return a * b
            case "divide" if b:
                return a / b
            case "power" if b is not None:
                return float(a**b)
            case "reverse":
                return -a
        return None

    def unit(self, node: Call, operator: Operator, bound) -> str:
        matrix = [(n, v) for p, n, v in bound if p.kind in ("matrix", "vector") and v is not None]
        rule = operator.unit
        if rule == "none":
            return "number"
        if not matrix:
            return "number"
        first = matrix[0][1].unit
        if rule == "same":
            return first
        if rule == "alpha":
            by_name = {p.name: v for p, _, v in bound}
            return by_name["alpha"].unit if by_name.get("alpha") else MIXED
        if rule == "if_else":
            yes, no = matrix[1], matrix[2]
            self.warn_if_mismatch(node, operator, [yes, no])
            return yes[1].unit if yes[1].unit != ANY else no[1].unit
        if rule in ("same_all", "compare"):
            self.warn_if_mismatch(node, operator, matrix)
            if rule == "compare":
                return "number"
            known = [v.unit for _, v in matrix if v.unit != ANY]
            return known[0] if known else ANY
        if rule == "multiply":
            return self.combine_product([v.unit for _, v in matrix])
        if rule == "divide":
            top, bottom = matrix[0][1].unit, matrix[1][1].unit
            if top == bottom and top not in (ANY, MIXED):
                return "ratio"
            if bottom == ANY or bottom in DIMENSIONLESS:
                return top
            return MIXED
        raise ValueError(f"Unknown unit rule '{rule}'")

    @staticmethod
    def combine_product(units: list[str]) -> str:
        unit = ANY
        for u in units:
            if unit == ANY or unit in DIMENSIONLESS:
                unit = u if u != ANY else unit
            elif u == ANY or u in DIMENSIONLESS:
                continue
            else:
                unit = _PRODUCTS.get(frozenset({unit, u}), MIXED)
        return unit

    def warn_if_mismatch(self, node: Call, operator: Operator, values) -> None:
        known = [(n, v) for n, v in values if v.unit not in (ANY, MIXED)]
        for (_, a), (n2, b) in zip(known, known[1:]):
            if not _compatible(a.unit, b.unit):
                self.warnings.append(
                    ExprError(f"{operator.name} combines different units: {a.unit} and {b.unit}.", node.start, node.end)
                )
                return

    def statement(self, statement: Assign) -> None:
        if statement.name in OPERATORS or statement.name in CONSTANTS or statement.name in self.catalog.fields:
            what = "an operator" if statement.name in OPERATORS else "a field" if statement.name in self.catalog.fields else "a constant"
            self.errors.append(ExprError(f"'{statement.name}' is {what}, so it can't be used as a variable name.",
                                         statement.start, statement.start + len(statement.name)))
        self.locals[statement.name] = self.visit(statement.value)


def analyze(source: str, catalog: Catalog) -> Analysis:
    """Parse and check. Raises ExprErrors with every problem found."""
    program = parse(source)
    checker = _Checker(catalog)
    try:
        for statement in program.statements:
            checker.statement(statement)
        result = checker.visit(program.result)
    except RecursionError:
        # A long chain like 1+1+1+... is a deep tree even without parentheses.
        raise ExprErrors([ExprError("Expression is too long or deeply nested. Split it with variables.", 0, len(source))]) from None
    if result.kind == "group":
        checker.error("The alpha must be numbers, but this is a group.", program.result)
    elif result.kind == "string":
        checker.error("The alpha must be numbers, not text.", program.result)
    elif result.kind == "vector":
        checker.error("The alpha must be one number per stock, but this is a vector. Reduce it, e.g. vec_avg(...).", program.result)
    if checker.errors:
        raise ExprErrors(checker.errors)
    return Analysis(program, result.kind, result.unit, checker.warnings, checker.fields_used, checker.operators_used)
