"""Feature specs: one YAML file per feature in features/<category>/<id>.yaml.

A spec defines its value either with `expr` (an expression, the normal case) or with `python`
(a file next to the spec with a pure `compute(ctx)` function). The rules a spec must follow
are in docs/FEATURE_GUIDELINES.md; schema and naming are checked here, data checks in validate.py.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from alphasim.config import home

# Category -> required id prefix.
CATEGORIES = {
    "price": "px",
    "volume": "vol",
    "technical": "tech",
    "fundamental": "fund",
    "event": "evt",
    "macro": "macro",
    "other": "misc",
}
UNITS = ("price", "shares", "currency", "currency_per_share", "ratio", "percent", "number")
AUTHORS = ("ui", "llm", "human")
MAX_ID_LENGTH = 48
_ID = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)+$")
_KEYS = {"id", "version", "category", "description", "unit", "expr", "python", "inputs", "lookback", "author", "datasets", "notes"}


class SpecError(ValueError):
    pass


def features_dir() -> Path:
    env = os.environ.get("ALPHASIM_FEATURES")
    return Path(env) if env else home() / "features"


@dataclass(frozen=True)
class FeatureSpec:
    id: str
    version: int
    category: str
    description: str
    unit: str
    author: str
    expr: str | None = None
    python: str | None = None          # File name, relative to the spec's folder.
    inputs: tuple[str, ...] = ()       # Python specs: the only fields ctx.field() may read.
    lookback: int = 0                  # Sessions of history needed before the first value.
    datasets: tuple[str, ...] = ()     # Empty: any dataset that has the inputs.
    notes: str = ""
    path: Path | None = field(default=None, compare=False)

    @property
    def python_path(self) -> Path | None:
        return self.path.parent / self.python if self.python and self.path else None

    def content_hash(self) -> str:
        """Hash of the spec's own definition. Dependencies are added by the registry."""
        h = hashlib.sha256()
        h.update(repr((self.id, self.version, self.unit, self.expr, self.python, self.inputs)).encode())
        if self.python_path and self.python_path.exists():
            h.update(self.python_path.read_bytes())
        return h.hexdigest()[:16]

    def to_yaml(self) -> str:
        data = {"id": self.id, "version": self.version, "category": self.category, "description": self.description,
                "unit": self.unit}
        if self.expr is not None:
            data["expr"] = self.expr
        if self.python is not None:
            data["python"] = self.python
            data["inputs"] = list(self.inputs)
        if self.lookback:
            data["lookback"] = self.lookback
        data["author"] = self.author
        if self.datasets:
            data["datasets"] = list(self.datasets)
        if self.notes:
            data["notes"] = self.notes
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def parse_spec(data: dict, path: Path | None = None) -> FeatureSpec:
    """Check the schema and naming rules and return the spec, or raise SpecError listing every problem."""
    problems: list[str] = []
    if not isinstance(data, dict):
        raise SpecError("A spec must be a mapping of keys to values")
    unknown = set(data) - _KEYS
    if unknown:
        problems.append(f"Unknown keys: {', '.join(sorted(unknown))}")
    for key in ("id", "category", "description", "unit", "author"):
        if not isinstance(data.get(key), str) or not data.get(key).strip():
            problems.append(f"'{key}' is required and must be text")
    fid, category = data.get("id", ""), data.get("category", "")
    if isinstance(category, str) and category and category not in CATEGORIES:
        problems.append(f"category must be one of: {', '.join(CATEGORIES)}")
    if isinstance(fid, str) and fid:
        if not _ID.match(fid):
            problems.append("id must be snake_case: lowercase letters and digits in at least two parts, e.g. fund_roe_ttm")
        elif category in CATEGORIES and not fid.startswith(CATEGORIES[category] + "_"):
            problems.append(f"id of a {category} feature must start with '{CATEGORIES[category]}_'")
        if len(fid) > MAX_ID_LENGTH:
            problems.append(f"id must be at most {MAX_ID_LENGTH} characters")
        if path is not None and path.stem != fid:
            problems.append(f"file name must match the id: {fid}.yaml")
        if path is not None and category in CATEGORIES and path.parent.name != category:
            problems.append(f"file must be in features/{category}/")
    if data.get("unit") not in UNITS:
        problems.append(f"unit must be one of: {', '.join(UNITS)}")
    if data.get("author") not in AUTHORS:
        problems.append(f"author must be one of: {', '.join(AUTHORS)}")
    version = data.get("version", 1)
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        problems.append("version must be a whole number >= 1")
    expr, python = data.get("expr"), data.get("python")
    if (expr is None) == (python is None):
        problems.append("give exactly one of 'expr' or 'python'")
    if expr is not None and (not isinstance(expr, str) or not expr.strip()):
        problems.append("expr must be a non-empty expression")
    inputs = data.get("inputs", [])
    if python is not None:
        if not isinstance(python, str) or not python.endswith(".py") or "/" in python or "\\" in python:
            problems.append("python must be a .py file name in the same folder as the spec")
        if not isinstance(inputs, list) or not inputs or not all(isinstance(i, str) for i in inputs):
            problems.append("a python spec must list its 'inputs': the fields compute() reads")
    elif "inputs" in data:
        problems.append("'inputs' is only for python specs; an expression's inputs are read from it")
    lookback = data.get("lookback", 0)
    if not isinstance(lookback, int) or isinstance(lookback, bool) or lookback < 0:
        problems.append("lookback must be a whole number of sessions >= 0")
    datasets = data.get("datasets", [])
    if not isinstance(datasets, list) or not all(isinstance(d, str) for d in datasets):
        problems.append("datasets must be a list of dataset ids")
    if problems:
        raise SpecError("; ".join(problems))
    return FeatureSpec(
        id=fid, version=version, category=category, description=data["description"].strip(), unit=data["unit"],
        author=data["author"], expr=expr.strip() if expr else None, python=python, inputs=tuple(inputs or ()),
        lookback=lookback, datasets=tuple(datasets), notes=str(data.get("notes", "")).strip(), path=path,
    )


def load_specs(root: Path | None = None) -> tuple[dict[str, FeatureSpec], dict[str, str]]:
    """Every spec under root. Returns (specs by id, errors by file path) so one bad file can't hide the rest."""
    root = root or features_dir()
    specs: dict[str, FeatureSpec] = {}
    errors: dict[str, str] = {}
    if not root.exists():
        return specs, errors
    for path in sorted(root.rglob("*.yaml")):
        rel = path.relative_to(root).as_posix()
        try:
            spec = parse_spec(yaml.safe_load(path.read_text(encoding="utf-8")), path)
        except (SpecError, yaml.YAMLError) as exc:
            errors[rel] = str(exc)
            continue
        if spec.id in specs:
            errors[rel] = f"duplicate id '{spec.id}' (also in {specs[spec.id].path.relative_to(root).as_posix()})"
            continue
        if spec.python_path and not spec.python_path.exists():
            errors[rel] = f"python file not found: {spec.python}"
            continue
        specs[spec.id] = spec
    return specs, errors


def save_spec(spec: FeatureSpec, root: Path | None = None) -> Path:
    root = root or features_dir()
    path = root / spec.category / f"{spec.id}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(spec.to_yaml(), encoding="utf-8")
    os.replace(tmp, path)
    return path
