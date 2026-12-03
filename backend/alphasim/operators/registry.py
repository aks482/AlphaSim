"""Single source of truth for operators.

Autocomplete, the reference page, argument checking, PARITY.md and the generic look-ahead
test all read this registry, so adding an operator here is enough to wire it in everywhere.

Signature syntax, one comma-separated entry per parameter:
    x                matrix (the default kind); a scalar is broadcast to a matrix
    g:group          group field or a group-returning expression
    v:vector         vector field: a short list of values per stock and date
    d:window         constant integer >= 1, counted in sessions
    k:int            constant integer
    p:number         constant number
    s:string         constant string
    b:bool           constant true or false
    p:number=0.5     optional, with a default
    *rest            any number of further matrices
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

REQUIRED = object()
KINDS = {"matrix", "group", "vector", "window", "int", "number", "string", "bool"}
CATEGORIES = ("arithmetic", "logical", "time_series", "cross_sectional", "group", "vector", "transformational")


@dataclass(frozen=True)
class Param:
    name: str
    kind: str = "matrix"
    default: Any = REQUIRED
    variadic: bool = False

    @property
    def required(self) -> bool:
        return self.default is REQUIRED and not self.variadic


@dataclass(frozen=True)
class Operator:
    name: str
    fn: Callable
    params: tuple[Param, ...]
    category: str
    doc: str
    example: str
    # How the output unit follows from the inputs:
    #   "same" first input; "same_all" all inputs should match; "none" dimensionless;
    #   "multiply" and "divide" combine two inputs.
    unit: str = "none"
    returns: str = "matrix"
    needs_context: bool = False

    @property
    def signature(self) -> str:
        parts = []
        for p in self.params:
            if p.variadic:
                parts.append(f"*{p.name}")
            elif p.required:
                parts.append(p.name)
            elif p.kind == "bool":
                parts.append(f"{p.name}={'true' if p.default else 'false'}")
            elif p.kind == "string":
                parts.append(f'{p.name}="{p.default}"')
            else:
                parts.append(f"{p.name}={p.default}")
        return f"{self.name}({', '.join(parts)})"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "signature": self.signature,
            "category": self.category,
            "doc": self.doc,
            "example": self.example,
            "returns": self.returns,
            "params": [
                {"name": p.name, "kind": p.kind, "required": p.required, "variadic": p.variadic,
                 "default": None if p.default is REQUIRED else p.default}
                for p in self.params
            ],
        }


OPERATORS: dict[str, Operator] = {}


def _parse_signature(signature: str) -> tuple[Param, ...]:
    params = []
    for entry in (e.strip() for e in signature.split(",")) if signature.strip() else ():
        variadic = entry.startswith("*")
        entry = entry.lstrip("*")
        default: Any = REQUIRED
        if "=" in entry:
            entry, raw = entry.split("=", 1)
            default = raw.strip()
        name, _, kind = entry.partition(":")
        kind = kind.strip() or "matrix"
        if kind not in KINDS:
            raise ValueError(f"Unknown parameter kind '{kind}' in '{signature}'")
        if default is not REQUIRED:
            if kind == "number":
                default = float(default)
            elif kind in ("int", "window"):
                default = int(default)
            elif kind == "bool":
                default = default.lower() == "true"
            elif kind == "matrix":
                default = float(default)
        params.append(Param(name.strip(), kind, default, variadic))
    return tuple(params)


def op(
    name: str,
    signature: str,
    category: str,
    doc: str,
    example: str,
    unit: str = "none",
    returns: str = "matrix",
    needs_context: bool = False,
):
    def register(fn: Callable) -> Callable:
        if name in OPERATORS:
            raise ValueError(f"Operator '{name}' is registered twice")
        if category not in CATEGORIES:
            raise ValueError(f"Unknown category '{category}' for {name}")
        OPERATORS[name] = Operator(name, fn, _parse_signature(signature), category, doc, example, unit, returns, needs_context)
        return fn

    return register
