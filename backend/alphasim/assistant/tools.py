"""What the assistant can do with the simulator.

Each tool is a plain function `fn(args, ctx) -> dict` over code the app already uses, so a tool
and the page that does the same thing can't disagree. Results are compact: metrics and
verdicts, never daily series, because everything returned is read by the model.

A tool reports a bad request by raising ToolError (or ValueError); the message goes back to
the model, so it says what to do instead.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from alphasim.alphas import batch, library
from alphasim.assistant import memory
from alphasim.expr import ExprErrors, analyze
from alphasim.operators import OPERATORS
from alphasim.sim import run as runs
from alphasim.sim.metrics import expected_max_sharpe
from alphasim.sim.settings import CheckThresholds, SimSettings

DEFAULT_DATASET = SimSettings.model_fields["dataset"].default
MAX_ROWS = 200
SWEEP_TOP_ROWS = 15


class ToolError(Exception):
    """A request the tool can't carry out. The message is shown to the model."""


@dataclass
class ToolContext:
    """What a tool call may use besides its arguments."""

    emit: Callable[[dict], None] = lambda event: None     # Sends an event to the panel. Safe to call from any thread.
    dataset: str = DEFAULT_DATASET
    source: object | None = None                          # A fixed data source; tests pass the synthetic panel.
    workers: int | None = None                            # Sweep worker processes; None for the default.
    cancelled: Callable[[], bool] = lambda: False
    _sources: dict = field(default_factory=dict)

    def load(self, dataset: str | None = None):
        if self.source is not None:
            return self.source
        name = dataset or self.dataset
        if name not in self._sources:
            from alphasim.features.workspace import load_source

            try:
                self._sources[name] = load_source(name)
            except FileNotFoundError as exc:
                raise ToolError(str(exc)) from None
        return self._sources[name]

    def forget(self) -> None:
        """Drop loaded data, after something that changes the available fields."""
        self._sources.clear()


def _round(value, digits: int = 3):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: _round(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v, digits) for v in value]
    return value


def _settings(args: dict, source) -> SimSettings:
    """The dataset's default settings with the caller's changes on top."""
    changes = dict(args.get("settings") or {})
    base = runs.default_settings(source).model_dump(mode="json")
    if "costs" in changes:
        changes["costs"] = {**base["costs"], **changes["costs"]}
    try:
        return SimSettings(**{**base, **changes})
    except ValueError as exc:
        raise ToolError(f"Invalid settings: {exc}") from None


def _changed(settings: SimSettings, source) -> dict:
    """Only the settings that differ from the dataset's defaults."""
    base = runs.default_settings(source).model_dump(mode="json")
    return {k: v for k, v in settings.model_dump(mode="json").items() if v != base[k]}


def _expression_error(exc: ExprErrors) -> ToolError:
    problems = "; ".join(f"{e.message} (characters {e.start}-{e.end})" for e in exc.errors)
    return ToolError(f"The expression doesn't parse: {problems}")


# ------------------------------------------------------------------ data


def data_overview(args: dict, ctx: ToolContext) -> dict:
    source = ctx.load(args.get("dataset"))
    meta = source.meta
    defaults = runs.default_settings(source)
    categories: dict[str, int] = {}
    for info in source.fields.values():
        categories[info["category"]] = categories.get(info["category"], 0) + 1
    return {
        "dataset": meta["dataset"], "first_date": str(source.dates[0]), "last_date": str(source.dates[-1]),
        "sessions": len(source.dates), "stocks": len(source.instruments),
        "universes": {name: round(info["average_size"]) for name, info in meta["universes"].items()},
        "field_categories": categories,
        "benchmark": runs.benchmark_field(source),
        "default_settings": defaults.model_dump(mode="json", exclude={"costs", "region", "instrument_type"}),
        "costs_bps": {"buy": round(defaults.costs.buy_rate * 1e4, 1), "sell": round(defaults.costs.sell_rate * 1e4, 1)},
        "notes": [f"{n['severity']}: {n['text']}" for n in meta.get("notes", [])],
        "saved_alphas": len(library.list_entries(meta["dataset"])),
        "experiments_so_far": memory.trial_count(),
    }


def list_fields(args: dict, ctx: ToolContext) -> dict:
    source = ctx.load(args.get("dataset"))
    words = str(args.get("search") or "").lower().split()
    category = args.get("category")
    rows = []
    for name, info in sorted(source.fields.items()):
        if category and info["category"] != category:
            continue
        if not all(w in f"{name} {info['description']} {info['category']}".lower() for w in words):
            continue
        rows.append({"name": name, "category": info["category"], "type": info["type"], "unit": info["unit"],
                     "coverage": round(info["coverage"], 3), "first_date": info["first_date"],
                     "description": info["description"], **({"feature": True} if info.get("feature") else {})})
    return {"count": len(rows), "fields": rows[:MAX_ROWS],
            "note": "coverage is the share of all stock-days with a value; a stock-day before listing counts as missing"}


def field_stats(args: dict, ctx: ToolContext) -> dict:
    from alphasim.features import preview_stats

    source = ctx.load(args.get("dataset"))
    name = args["name"]
    if name not in source.fields:
        raise ToolError(f"No field named '{name}'. Use list_fields to search.")
    values = np.asarray(source.field(name), dtype=np.float64)
    if values.ndim == 3:
        values = values[:, :, 0]
    stats = preview_stats(values, source)
    info = source.fields[name]
    return _round({
        "name": name, **{k: info[k] for k in ("category", "type", "unit", "description", "coverage", "first_date", "last_date")},
        **({"definition": info["definition"]} if info.get("definition") else {}),
        "summary": stats["summary"],
        "coverage_of_listed_stocks_by_year": {row["year"]: row["coverage"] for row in stats["coverage_by_year"]},
    }, 4)


def list_operators(args: dict, ctx: ToolContext) -> dict:
    name = args.get("name")
    if name:
        if name not in OPERATORS:
            raise ToolError(f"No operator named '{name}'. Call list_operators with a search word.")
        return OPERATORS[name].to_dict()
    words = str(args.get("search") or "").lower().split()
    category = args.get("category")
    rows = []
    for operator in OPERATORS.values():
        if category and operator.category != category:
            continue
        if not all(w in f"{operator.name} {operator.doc} {operator.category}".lower() for w in words):
            continue
        rows.append({"signature": operator.signature, "category": operator.category, "doc": operator.doc.split("\n")[0]})
    return {"count": len(rows), "operators": rows[:MAX_ROWS], "note": "pass name=<operator> for its full documentation"}


def check_expression(args: dict, ctx: ToolContext) -> dict:
    source = ctx.load(args.get("dataset"))
    try:
        analysis = analyze(args["expression"], runs.catalog_for(source))
    except ExprErrors as exc:
        return {"valid": False, "errors": [e.to_dict() for e in exc.errors]}
    return {"valid": True, "unit": analysis.unit, "fields": sorted(analysis.fields_used),
            "warnings": [w.message for w in analysis.warnings]}


# ------------------------------------------------------------------ simulate and sweep


def _luck(days: int) -> dict:
    trials = memory.trial_count()
    return {"experiments_so_far": trials, "sharpe_expected_from_luck": round(expected_max_sharpe(trials, days), 2),
            "note": "the best in-sample Sharpe to expect from this many tries with no real edge; treat anything near or below it as unproven"}


def _experiment(kind: str, expression: str, settings: dict, row: dict, **extra) -> dict:
    keys = ("dataset", "universe", "delay", "neutralization", "decay", "truncation", "short_mode", "hedge")
    return {"kind": kind, "expression": expression, **{k: settings[k] for k in keys},
            **{k: _round(row.get(k)) for k in ("sharpe", "net_sharpe", "test_sharpe", "turnover")}, **extra}


def simulate(args: dict, ctx: ToolContext) -> dict:
    source = ctx.load(args.get("dataset"))
    settings = _settings(args, source)
    expression = args["expression"].strip()
    try:
        result = runs.simulate(expression, settings, CheckThresholds(), source=source)
    except ExprErrors as exc:
        raise _expression_error(exc) from None
    except ValueError as exc:
        raise ToolError(str(exc)) from None

    def brief(period: str) -> dict:
        gross, net = result["summary"][period]["gross"], result["summary"][period]["net"]
        keys = ("sharpe", "returns", "turnover", "fitness", "drawdown", "margin_bps", "t_stat")
        return {"days": gross["days"], "before_costs": {k: gross[k] for k in keys},
                "after_costs": {k: net[k] for k in ("sharpe", "returns", "drawdown")},
                "long_count": round(gross["long_count"]), "short_count": round(gross["short_count"])}

    in_sample = result["summary"]["in_sample"]
    row = {"sharpe": in_sample["gross"]["sharpe"], "net_sharpe": in_sample["net"]["sharpe"],
           "test_sharpe": result["summary"]["test"]["gross"]["sharpe"], "turnover": in_sample["gross"]["turnover"]}
    memory.log_experiments([_experiment("simulate", expression, result["settings"], row, run_id=result["run_id"])])
    ctx.emit({"type": "run", "run_id": result["run_id"], "expression": expression, **_round(row),
              "failed": [c["name"] for c in result["checks"] if c["status"] == "fail"]})
    return _round({
        "run_id": result["run_id"], "expression": expression, "settings_changed_from_default": _changed(settings, source),
        "first_position": result["first_active"], "test_period_starts": result["test_start"],
        "in_sample": brief("in_sample"), "test": brief("test"),
        "checks": [{"name": c["name"], "status": c["status"], "value": c["value"], "limit": c["limit"]} for c in result["checks"]],
        "warnings": result["warnings"],
        "market_beta": result["market_beta"],
        "capital_share_of_book": result["capital"] / settings.booksize,
        "hedge": result["hedge"] if result["hedge"]["mode"] != "none" else None,
        "sharpe_by_year": {y["year"]: {"before_costs": y["gross"]["sharpe"], "after_costs": y["net"]["sharpe"]} for y in result["yearly"]},
        "quintile_excess_returns": [q["annual_excess_return"] for q in result["quantiles"]],
        "most_similar_saved_alphas": result.get("similar", []),
        "luck": _luck(in_sample["gross"]["days"]),
    })


def _finished(rows: list[dict]) -> int:
    """Rows that were simulated, successfully or not. Cancelled rows weren't."""
    return sum(r["status"] in ("done", "error") for r in rows)


def sweep(args: dict, ctx: ToolContext) -> dict:
    source = ctx.load(args.get("dataset"))
    settings = _settings(args, source)
    templates = args["templates"] if isinstance(args["templates"], list) else [args["templates"]]
    try:
        job = batch.start(templates, args.get("variables") or {}, args.get("grid") or {}, settings,
                          workers=ctx.workers, source=source)
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    total = len(job.rows)
    ctx.emit({"type": "sweep", "batch_id": job.id, "total": total, "done": 0, "status": "running"})
    while job.status == "running":
        if ctx.cancelled():
            batch.cancel(job.id)
        time.sleep(0.25)
        ctx.emit({"type": "sweep", "batch_id": job.id, "total": total, "status": "running", "done": _finished(job.rows)})
    view = job.view()
    ctx.emit({"type": "sweep", "batch_id": job.id, "total": total, "done": _finished(view["rows"]), "status": view["status"]})

    done = [r for r in view["rows"] if r["status"] == "done"]
    memory.log_experiments([_experiment("sweep", r["expression"], r["settings"], r, batch_id=job.id) for r in done])
    metrics = ("sharpe", "net_sharpe", "test_sharpe", "t_stat", "returns", "turnover", "fitness")
    top = sorted(done, key=lambda r: -r["sharpe"])[: int(args.get("top") or SWEEP_TOP_ROWS)]
    errors = [{"expression": r["expression"], "error": r["error"]} for r in view["rows"] if r["status"] == "error"]
    return _round({
        "batch_id": job.id, "status": view["status"], "simulations": total, "finished": len(done), "errors": errors[:5],
        "error_count": len(errors),
        "overall": view["report"]["overall"],
        "sharpe_expected_from_luck_in_this_sweep": view["luck_sharpe"],
        "by_parameter": [{"name": e["name"], "kind": e["kind"], "moves_median_sharpe_by": e["spread"],
                          "median_at_each_value": [{"value": l["value"], "runs": l["count"], "sharpe": l["sharpe"],
                                                    "after_costs": l["net_sharpe"], "test": l["test_sharpe"],
                                                    "turnover": l["turnover"]} for l in e["levels"]]}
                         for e in view["report"]["effects"]],
        "top_rows_by_in_sample_sharpe": [{"index": r["index"], "expression": r["expression"], **r.get("params", {}),
                                          **{f"setting_{k}": v for k, v in r["varied"].items()},
                                          **{m: r[m] for m in metrics}, "failed_checks": r["failed"]} for r in top],
        "luck": _luck(int(np.median([r["days"] for r in done])) if done else 0),
        "note": "rank on in-sample figures; the test column wasn't used to rank, so it's the check. "
                "Prefer a value inside a broad good region over the single best row.",
    })


# ------------------------------------------------------------------ library


def _alpha_brief(entry: dict) -> dict:
    s = entry["settings"]
    m = entry["metrics"]
    return _round({
        "id": entry["id"], "name": entry["name"], "tags": entry["tags"], "expression": entry["expression"],
        "settings": f"{s['dataset']} {s['universe']} delay {s['delay']} {s['neutralization']} decay {s['decay']} {s['short_mode']}"
                    + (" hedged" if s.get("hedge") == "index" else ""),
        "sharpe": m["in_sample"]["gross"]["sharpe"], "after_costs": m["in_sample"]["net"]["sharpe"],
        "test": m["test"]["gross"]["sharpe"], "turnover": m["in_sample"]["gross"]["turnover"],
        "failed_checks": entry["checks"]["failed"], "notes": entry.get("notes", ""),
        **({"stale": True} if entry.get("stale") else {}),
    })


def library_list(args: dict, ctx: ToolContext) -> dict:
    words = str(args.get("search") or "").lower().split()
    entries = library.list_entries(args.get("dataset"))
    rows = [_alpha_brief(e) for e in entries
            if all(w in f"{e['name']} {e['expression']} {' '.join(e['tags'])} {e.get('notes', '')}".lower() for w in words)]
    return {"count": len(rows), "alphas": rows[:MAX_ROWS],
            "note": "sharpe, after_costs and turnover are in-sample; stale means simulated on older data"}


def library_save(args: dict, ctx: ToolContext) -> dict:
    source = ctx.load(args.get("dataset"))
    settings = _settings(args, source)
    try:
        computed = runs.simulate_with_pnl(args["expression"], settings, CheckThresholds(), source=source)
        entry = library.save(args["expression"], settings, args.get("name") or "", args.get("tags"), args.get("notes") or "",
                             computed=computed)
    except ExprErrors as exc:
        raise _expression_error(exc) from None
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    ctx.emit({"type": "changed", "what": "alphas"})
    return {"saved": _alpha_brief(entry)}


def library_update(args: dict, ctx: ToolContext) -> dict:
    changes = {k: args[k] for k in ("name", "tags", "notes", "favourite") if args.get(k) is not None}
    if not changes:
        raise ToolError("Give at least one of name, tags, notes or favourite to change.")
    try:
        entry = library.update(args["id"], changes)
    except KeyError:
        raise ToolError(f"No saved alpha with id '{args['id']}'. Use library_list.") from None
    ctx.emit({"type": "changed", "what": "alphas"})
    return {"updated": _alpha_brief(entry)}


def library_compare(args: dict, ctx: ToolContext) -> dict:
    ids = list(args["ids"])
    if len(ids) < 2:
        raise ToolError("Give at least two alpha ids to compare.")
    try:
        result = library.correlation_matrix(ids)
    except KeyError as exc:
        raise ToolError(f"No saved alpha with id '{exc.args[0]}'. Use library_list.") from None
    except (ExprErrors, ValueError, FileNotFoundError) as exc:
        raise ToolError(str(exc)) from None
    return _round({
        "names": result["names"], "correlation_of_daily_pnl_before_costs": result["matrix"],
        "held_together_at_equal_capital": result["combined"],
        "note": "each alpha pays its own costs here with no netting of opposite trades, so the after-cost figure is a lower bound",
    })


# ------------------------------------------------------------------ features


def _feature(args: dict, ctx: ToolContext, save: bool) -> dict:
    from alphasim.features import SpecError, parse_spec, preview_stats, save_spec, validate

    source = ctx.load(args.get("dataset"))
    try:
        spec = parse_spec({"author": "llm", "version": 1, **args["spec"]})
    except SpecError as exc:
        raise ToolError(f"{exc}. The rules are in docs/FEATURE_GUIDELINES.md.") from None
    if spec.python is not None:
        raise ToolError("Python features are files under features/: write the .yaml and .py there, then run "
                        "`alphasim feature validate <id> -v`. This tool handles expression features.")
    if save and spec.id in source.specs and not args.get("overwrite"):
        raise ToolError(f"A feature named '{spec.id}' already exists. Pass overwrite=true to replace it, or choose another id.")
    report, values = validate(spec, source, store=False)
    out = {"id": spec.id, "status": report["status"], "checks": report["checks"], "coverage": round(report["coverage"], 3),
           "first_date": report["first_date"]}
    if values is not None:
        out["summary"] = _round(preview_stats(values, source)["summary"], 4)
    if save:
        if report["status"] != "pass":
            raise ToolError("Not saved, because validation failed: "
                            + "; ".join(c["detail"] for c in report["checks"] if c["status"] == "fail"))
        save_spec(spec)
        source.status_store.put(spec.id, report)
        ctx.forget()
        ctx.emit({"type": "changed", "what": "features"})
        out["saved"] = True
    return out


def feature_check(args: dict, ctx: ToolContext) -> dict:
    return _feature(args, ctx, save=False)


def feature_save(args: dict, ctx: ToolContext) -> dict:
    return _feature(args, ctx, save=True)


# ------------------------------------------------------------------ the app and memory


def open_in_simulator(args: dict, ctx: ToolContext) -> dict:
    source = ctx.load(args.get("dataset"))
    settings = _settings(args, source)
    ctx.emit({"type": "open", "expression": args["expression"], "settings": settings.model_dump(mode="json")})
    return {"opened": True, "note": "the expression and settings are loaded in the Simulate page; the user presses Simulate to run it"}


def journal_add(args: dict, ctx: ToolContext) -> dict:
    return memory.add_journal_entry(args.get("title", ""), args.get("hypothesis", ""), args.get("experiments", ""),
                                    args.get("result", ""), args.get("conclusion", ""), args.get("tags"))


def journal_read(args: dict, ctx: ToolContext) -> dict:
    return memory.read_journal(str(args.get("search") or ""), int(args.get("last") or 5))


def learnings_read(args: dict, ctx: ToolContext) -> dict:
    return {"learnings": memory.read_learnings() or "(nothing recorded yet)"}


def learnings_update(args: dict, ctx: ToolContext) -> dict:
    return memory.update_learnings(args.get("content", ""))


def experiments_search(args: dict, ctx: ToolContext) -> dict:
    return memory.search_experiments(str(args.get("text") or ""), int(args.get("limit") or 20))


# ------------------------------------------------------------------ registry

_STR = {"type": "string"}
_DATASET = {"dataset": {"type": "string", "description": "Defaults to the dataset open in the app."}}
_SETTINGS = {"settings": {
    "type": "object",
    "description": "Changes to the dataset's default simulation settings; omit to use the defaults. Keys: universe, delay (0|1), "
                   "neutralization (none|market|sector|industry|subindustry|slow|fast|slow_fast|reversion_momentum|crowding|statistical), "
                   "decay (days), truncation, short_mode (theoretical|fno_only|long_only), hedge (none|index), nan_handling, "
                   "pasteurize, max_trade, test_period_months, start, end, booksize, costs (object of *_bps values).",
}}
_VALUES = ("a list of values, or text in any of these forms, mixed and comma-separated: `3, 5, 10` (a set), `5:50:5` "
           "(from:to:step), `lin(5, 50, 10)` (10 evenly spaced), `log(5, 250, 6)` (6 values, each a constant multiple of the last)")


def _schema(properties: dict, required: tuple[str, ...] = ()) -> dict:
    return {"type": "object", "properties": properties, "required": list(required)}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict
    fn: Callable[[dict, ToolContext], dict]


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("data_overview", "The dataset: dates, universes and their sizes, data caveats, default settings and costs.",
             _schema(_DATASET), data_overview),
    ToolSpec("list_fields", "Data fields and features usable in expressions, with unit, coverage and first date. "
             "Filter with search words and/or a category (price, volume, fundamental, event, macro, group, technical, other).",
             _schema({"search": _STR, "category": _STR, **_DATASET}), list_fields),
    ToolSpec("field_stats", "One field in detail: coverage by year, distribution summary and, for a feature, its definition. "
             "Check this before relying on a field, especially fundamentals.",
             _schema({"name": _STR, **_DATASET}, ("name",)), field_stats),
    ToolSpec("list_operators", "Operators of the expression language. Search by word or category (arithmetic, logical, time_series, "
             "cross_sectional, group, vector, transformational), or pass name for one operator's full documentation and example.",
             _schema({"search": _STR, "category": _STR, "name": _STR}), list_operators),
    ToolSpec("check_expression", "Parse and type-check an expression without simulating it. Returns errors with positions, unit warnings and the fields it reads.",
             _schema({"expression": _STR, **_DATASET}, ("expression",)), check_expression),
    ToolSpec("simulate", "Simulate one alpha expression and return its metrics before and after costs for the in-sample and test periods, "
             "the pass/fail checks, warnings, Sharpe by year and the most similar saved alphas. The run appears in the app.",
             _schema({"expression": _STR, **_SETTINGS, **_DATASET}, ("expression",)), simulate),
    ToolSpec("sweep", "Simulate every combination of parameter values for one or more expression templates, e.g. template "
             "`rank(-ts_delta(close, {d}))` with variables {\"d\": \"3:15:3\"}. Returns how each parameter moves the result and the top rows. "
             f"Values for each variable or grid setting are {_VALUES}. Limit 2000 simulations; about 1 second each.",
             _schema({"templates": {"type": "array", "items": _STR, "description": "Expressions with {name} placeholders."},
                      "variables": {"type": "object", "description": "Placeholder name -> values."},
                      "grid": {"type": "object", "description": "Setting name (universe, neutralization, decay, delay, truncation, short_mode, hedge) -> values."},
                      "top": {"type": "integer", "description": "How many of the best rows to return. Default 15."},
                      **_SETTINGS, **_DATASET}, ("templates",)), sweep),
    ToolSpec("library_list", "Saved alphas with their in-sample Sharpe before and after costs, test Sharpe, turnover and failed checks.",
             _schema({"search": _STR, **_DATASET}), library_list),
    ToolSpec("library_save", "Save an alpha (expression plus settings) to the library. Saving the same expression and settings again updates the entry.",
             _schema({"expression": _STR, "name": _STR, "tags": {"type": "array", "items": _STR}, "notes": _STR, **_SETTINGS, **_DATASET},
                     ("expression",)), library_save),
    ToolSpec("library_update", "Change a saved alpha's name, tags, notes or favourite flag.",
             _schema({"id": _STR, "name": _STR, "tags": {"type": "array", "items": _STR}, "notes": _STR, "favourite": {"type": "boolean"}},
                     ("id",)), library_update),
    ToolSpec("library_compare", "Correlation of daily PnL between saved alphas, and what they earn held together at equal capital.",
             _schema({"ids": {"type": "array", "items": _STR}}, ("ids",)), library_compare),
    ToolSpec("feature_check", "Validate an expression feature without saving it: naming, units, look-ahead, coverage, duplicates. "
             "spec keys: id, category, description, unit, expr, and optionally version, lookback, notes. Rules: docs/FEATURE_GUIDELINES.md.",
             _schema({"spec": {"type": "object"}, **_DATASET}, ("spec",)), feature_check),
    ToolSpec("feature_save", "Validate an expression feature and, if every check passes, save it so it can be used by name in expressions.",
             _schema({"spec": {"type": "object"}, "overwrite": {"type": "boolean"}, **_DATASET}, ("spec",)), feature_save),
    ToolSpec("open_in_simulator", "Load an expression and settings into the app's Simulate page for the user to look at.",
             _schema({"expression": _STR, **_SETTINGS, **_DATASET}, ("expression",)), open_in_simulator),
    ToolSpec("journal_add", "Record one research idea in research/JOURNAL.md, whether it worked or not. Every part is required.",
             _schema({"title": _STR, "hypothesis": _STR, "experiments": _STR, "result": _STR, "conclusion": _STR,
                      "tags": {"type": "array", "items": _STR}}, ("title", "hypothesis", "experiments", "result", "conclusion")), journal_add),
    ToolSpec("journal_read", "Earlier journal entries, newest last. Filter with search words.",
             _schema({"search": _STR, "last": {"type": "integer"}}), journal_read),
    ToolSpec("learnings_read", "The current research/LEARNINGS.md.", _schema({}), learnings_read),
    ToolSpec("learnings_update", "Replace research/LEARNINGS.md with a revised version. Send the whole document: keep what still holds, "
             f"add what's newly established, remove what was disproved. Limit {memory.MAX_LEARNINGS_CHARS} characters.",
             _schema({"content": _STR}, ("content",)), learnings_update),
    ToolSpec("experiments_search", "Search the log of every simulation and sweep row the assistant has run, best in-sample Sharpe first. "
             "Use it before testing an idea, to avoid repeating work.",
             _schema({"text": _STR, "limit": {"type": "integer"}}), experiments_search),
)
BY_NAME = {spec.name: spec for spec in TOOLS}


def call(name: str, args: dict, ctx: ToolContext) -> dict:
    """Run a tool. Raises ToolError for anything the caller should be told about."""
    spec = BY_NAME[name]
    missing = [key for key in spec.schema["required"] if args.get(key) in (None, "")]
    if missing:
        raise ToolError(f"{name} needs: {', '.join(missing)}")
    try:
        return spec.fn(args, ctx)
    except ToolError:
        raise
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise ToolError(str(exc) or type(exc).__name__) from None
