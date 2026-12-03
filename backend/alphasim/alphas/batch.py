"""Simulate many alphas at once: templates crossed with variable values and settings grids.

    templates   ["rank(-ts_delta({field}, {d}))"]
    variables   {"field": "close, vwap", "d": "3:15:3"}        # or lists; see parse_values
    grid        {"neutralization": ["market", "sector"]}

gives 2 x 5 x 2 = 20 simulations, and a report of how the results depend on each parameter. A job runs on a background thread, spreading simulations
over worker processes that share the memory-mapped panel, and can be polled or cancelled.
Results aren't written to the run store: a batch keeps one summary row per alpha, plus its
daily PnL in memory so a row can be saved to the library without simulating it again.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import threading
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import NamedTuple

import numpy as np

from alphasim.config import data_dir
from alphasim.expr import ExprErrors
from alphasim.sim.metrics import expected_max_sharpe
from alphasim.sim.settings import CheckThresholds, SimSettings

MAX_SIMULATIONS = 2000
DEFAULT_WORKERS = max(1, min(6, (os.cpu_count() or 2) // 2))
_PLACEHOLDER = re.compile(r"\{(\w+)\}")
_SPACED = re.compile(r"^(lin|log)\((.*)\)$")
_TOP_LEVEL_COMMA = re.compile(r",(?![^()]*\))")


def batches_dir():
    return data_dir() / "batches"


class Task(NamedTuple):
    expression: str
    settings: SimSettings
    params: dict          # The placeholder values that produced the expression.


def _number(text: str) -> int | float:
    try:
        return int(text)
    except ValueError:
        return float(text)


def _tidy(values: np.ndarray, whole: bool) -> list:
    """Whole numbers when the range was given in whole numbers, otherwise 6 significant digits."""
    if whole:
        return [int(v) for v in np.rint(values)]
    return [float(f"{v:.6g}") for v in values]


def _expand_item(text: str) -> list:
    """One entry of a value list: a literal, from:to:step, lin(from, to, count) or log(from, to, count)."""
    text = text.strip()
    spaced = _SPACED.match(text)
    try:
        if spaced:
            kind = spaced.group(1)
            parts = [part.strip() for part in spaced.group(2).split(",")]
            if len(parts) != 3:
                raise ValueError
            low, high, count = _number(parts[0]), _number(parts[1]), int(parts[2])
            if count < 1 or count > MAX_SIMULATIONS:
                raise ValueError
            if kind == "log" and (low <= 0 or high <= 0):
                raise ValueError(f"'{text}': log needs both ends above 0")
            values = np.geomspace(low, high, count) if kind == "log" else np.linspace(low, high, count)
            # Whole-number ends give whole-number values (lookback windows), unless they're closer than 1 apart.
            whole = isinstance(low, int) and isinstance(high, int) and abs(high - low) >= count - 1
            return _tidy(values, whole)
        if text.count(":") == 2:
            low, high, step = (_number(part) for part in text.split(":"))
            if step <= 0 or high < low:
                raise ValueError(f"'{text}': use from:to:step with a positive step and to at or above from")
            count = int(np.floor((high - low) / step + 1e-9)) + 1
            if count > MAX_SIMULATIONS:
                raise ValueError(f"'{text}' is {count} values; the limit is {MAX_SIMULATIONS}")
            return _tidy(low + step * np.arange(count), all(isinstance(v, int) for v in (low, high, step)))
    except ValueError as exc:
        raise ValueError(str(exc) or f"Can't read '{text}'. Use from:to:step, lin(from, to, count) or log(from, to, count)") from None
    if text in ("true", "false"):
        return [text == "true"]
    try:
        return [_number(text)]
    except ValueError:
        return [text]


def parse_values(spec) -> list:
    """The values to try for one parameter, from a list or from text such as "3, 5, 10" or "5:50:5, log(60, 250, 4)".

        3, 5, close          those values
        5:50:5               from 5 to 50 in steps of 5
        lin(5, 50, 10)       10 values evenly spaced from 5 to 50
        log(5, 250, 6)       6 values from 5 to 250, each a constant multiple of the last

    Ranges given in whole numbers give whole numbers. Duplicates are dropped.
    """
    if isinstance(spec, str):
        items = [item for item in _TOP_LEVEL_COMMA.split(spec) if item.strip()]
    elif isinstance(spec, list):
        items = spec
    else:
        raise ValueError(f"Can't read values from {spec!r}")
    values: list = []
    for item in items:
        values.extend(_expand_item(item) if isinstance(item, str) else [item])
    return list(dict.fromkeys(values))


def expand(templates: list[str], variables: dict, grid: dict, settings: SimSettings) -> list[Task]:
    """Every simulation a batch describes. Raises ValueError for a bad request."""
    variables = {name: parse_values(spec) for name, spec in variables.items()}
    grid = {name: parse_values(spec) for name, spec in grid.items()}
    for name, values in {**variables, **grid}.items():
        if not values:
            raise ValueError(f"'{name}' needs at least one value")
    unknown = sorted(set(grid) - set(SimSettings.model_fields))
    if unknown:
        raise ValueError(f"Not a setting: {', '.join(unknown)}")

    expressions: dict[str, dict] = {}
    for template in (t.strip() for t in templates):
        if not template:
            continue
        names = list(dict.fromkeys(_PLACEHOLDER.findall(template)))
        missing = [n for n in names if n not in variables]
        if missing:
            raise ValueError(f"No values given for {{{missing[0]}}} in: {template}")
        total = int(np.prod([len(variables[n]) for n in names], dtype=np.int64)) if names else 1
        if total > MAX_SIMULATIONS:
            raise ValueError(f"This is {total} combinations for one expression; the limit is {MAX_SIMULATIONS}")
        for combination in itertools.product(*(variables[n] for n in names)):
            values = dict(zip(names, combination))
            expressions.setdefault(_PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template), values)
    if not expressions:
        raise ValueError("No expressions to simulate")

    base = settings.model_dump(mode="json")
    keys = list(grid)
    tasks: list[Task] = []
    for combination in itertools.product(*(grid[k] for k in keys)):
        try:
            varied = SimSettings(**{**base, **dict(zip(keys, combination))})
        except ValueError as exc:
            raise ValueError(f"Invalid settings {dict(zip(keys, combination))}: {exc}") from None
        tasks.extend(Task(expression, varied, params) for expression, params in expressions.items())
        if len(tasks) > MAX_SIMULATIONS:
            break
    if len(tasks) > MAX_SIMULATIONS:
        raise ValueError(f"This is more than {MAX_SIMULATIONS} simulations, which is the limit")
    return tasks


# ------------------------------------------------------------------ the sweep report

REPORT_METRICS = ("sharpe", "net_sharpe", "test_sharpe", "turnover")


def report(rows: list[dict]) -> dict:
    """How results depend on each parameter and setting that took more than one value.

    For each value of a parameter, the median of each metric over every finished run that
    used it, whatever the other parameters were. A parameter whose medians barely move
    doesn't matter much; one where a single value stands far above its neighbours is more
    likely fitted to noise than one with a broad plateau.
    """
    done = [r for r in rows if r["status"] == "done"]
    groups: dict[tuple[str, str], dict] = {}
    for row in done:
        for kind, source in (("value", row.get("params", {})), ("setting", row.get("varied", {}))):
            for name, value in source.items():
                groups.setdefault((kind, name), {}).setdefault(value, []).append(row)
    effects = []
    for (kind, name), levels in groups.items():
        if len(levels) < 2:
            continue
        table = [{"value": value, "count": len(members),
                  **{metric: float(np.median([m[metric] for m in members])) for metric in REPORT_METRICS}}
                 for value, members in levels.items()]
        medians = [level["sharpe"] for level in table]
        effects.append({"name": name, "kind": kind, "levels": table, "spread": max(medians) - min(medians)})
    effects.sort(key=lambda e: -e["spread"])
    overall = None
    if done:
        sharpes = np.array([r["sharpe"] for r in done])
        net = np.array([r["net_sharpe"] for r in done])
        overall = {"count": len(done), "median_sharpe": float(np.median(sharpes)), "best_sharpe": float(sharpes.max()),
                   "worst_sharpe": float(sharpes.min()), "positive": int((sharpes > 0).sum()),
                   "positive_after_costs": int((net > 0).sum()), "median_net_sharpe": float(np.median(net))}
    return {"overall": overall, "effects": effects}


CSV_METRICS = ("sharpe", "net_sharpe", "test_sharpe", "test_net_sharpe", "t_stat", "returns", "net_returns", "turnover",
               "fitness", "drawdown", "margin_bps", "days")


def results_csv(rows: list[dict]) -> str:
    """One line per simulation: its parameter values, varied settings, metrics, failed checks and any error."""
    import pandas as pd

    params = list(dict.fromkeys(name for r in rows for name in r.get("params", {})))
    varied = list(dict.fromkeys(name for r in rows for name in r.get("varied", {})))
    records = []
    for r in rows:
        record = {"expression": r["expression"], "status": r["status"]}
        record.update({name: r.get("params", {}).get(name) for name in params})
        record.update({f"setting_{name}": r.get("varied", {}).get(name) for name in varied})
        record.update({metric: r.get(metric) for metric in CSV_METRICS})
        record["failed_checks"] = "; ".join(r.get("failed", []))
        record["error"] = r.get("error", "")
        records.append(record)
    return pd.DataFrame(records).to_csv(index=False, float_format="%.6g")


# ------------------------------------------------------------------ one simulation, in a worker

_SOURCES: dict[str, tuple] = {}


def _freshness(dataset: str) -> tuple:
    """Changes whenever the dataset is rebuilt or a feature is added, changed or validated."""
    from alphasim.config import panels_dir
    from alphasim.features.spec import features_dir
    from alphasim.features.workspace import feature_data_dir

    current = panels_dir(dataset) / "CURRENT"
    status = feature_data_dir(dataset) / "status.json"
    specs = features_dir()
    return (current.read_text() if current.exists() else "", status.stat().st_mtime_ns if status.exists() else 0,
            max((p.stat().st_mtime_ns for p in specs.rglob("*.yaml")), default=0) if specs.exists() else 0)


def _source(dataset: str):
    """A worker keeps its dataset loaded between simulations, and reloads it when it has changed."""
    token = _freshness(dataset)
    if dataset not in _SOURCES or _SOURCES[dataset][0] != token:
        from alphasim.features.workspace import load_source

        _SOURCES[dataset] = (token, load_source(dataset))
    return _SOURCES[dataset][1]


def run_one(expression: str, settings: dict, thresholds: dict, source=None) -> dict:
    """Simulate one alpha and return its summary row and daily PnL. Never raises for a bad alpha."""
    from alphasim.alphas import library
    from alphasim.sim.run import compute, daily_pnl

    try:
        parsed = SimSettings(**settings)
        result, output = compute(expression, parsed, CheckThresholds(**thresholds), source or _source(parsed.dataset))
    except ExprErrors as exc:
        return {"status": "error", "error": "; ".join(e.message for e in exc.errors)}
    except (ValueError, KeyError, FileNotFoundError) as exc:
        return {"status": "error", "error": str(exc)}
    in_sample, test = result["summary"]["in_sample"], result["summary"]["test"]
    gross = in_sample["gross"]
    return {
        "status": "done",
        "sharpe": gross["sharpe"], "fitness": gross["fitness"], "returns": gross["returns"], "turnover": gross["turnover"],
        "drawdown": gross["drawdown"], "margin_bps": gross["margin_bps"], "t_stat": gross["t_stat"], "days": gross["days"],
        "net_sharpe": in_sample["net"]["sharpe"], "net_returns": in_sample["net"]["returns"],
        "test_sharpe": test["gross"]["sharpe"], "test_net_sharpe": test["net"]["sharpe"],
        "failed": [c["name"] for c in result["checks"] if c["status"] == "fail"],
        "warnings": len(result["warnings"]),
        # Only what the library keeps, so a large batch stays small in memory.
        "computed": ({k: result[k] for k in library.SNAPSHOT_KEYS}, daily_pnl(output)),
    }


# ------------------------------------------------------------------ jobs


@dataclass
class Job:
    id: str
    created: str
    thresholds: dict
    rows: list[dict]
    status: str = "running"            # running, done or cancelled
    cancel: threading.Event = field(default_factory=threading.Event)
    computed: dict[int, tuple] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def view(self, rows: bool = True) -> dict:
        finished = [r for r in self.rows if r["status"] == "done"]
        days = int(np.median([r["days"] for r in finished])) if finished else 0
        out = {
            "id": self.id, "created": self.created, "status": self.status, "total": len(self.rows),
            "done": sum(r["status"] != "queued" for r in self.rows),
            "errors": sum(r["status"] == "error" for r in self.rows),
            # The best Sharpe to expect from this many alphas with no edge; see metrics.expected_max_sharpe.
            "luck_sharpe": expected_max_sharpe(len(finished), days),
            "first": self.rows[0]["expression"] if self.rows else "",
        }
        if rows:
            out["rows"] = self.rows
            out["report"] = report(self.rows)
        return out


_JOBS: dict[str, Job] = {}
_POOL: ProcessPoolExecutor | None = None
_POOL_SIZE = 0


def _pool(workers: int) -> ProcessPoolExecutor:
    global _POOL, _POOL_SIZE
    if _POOL is None or _POOL_SIZE != workers:
        if _POOL is not None:
            _POOL.shutdown(wait=False, cancel_futures=True)
        _POOL = ProcessPoolExecutor(max_workers=workers)
        _POOL_SIZE = workers
    return _POOL


def _record(job: Job, index: int, outcome: dict) -> None:
    computed = outcome.pop("computed", None)
    with job.lock:
        job.rows[index].update(outcome)
        if computed is not None:
            job.computed[index] = computed


def _finish(job: Job) -> None:
    with job.lock:
        if job.cancel.is_set():
            job.status = "cancelled"
            for row in job.rows:
                if row["status"] == "queued":
                    row["status"] = "cancelled"
        else:
            job.status = "done"
    folder = batches_dir()
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{job.id}.tmp"
    tmp.write_text(json.dumps(job.view()), encoding="utf-8")
    os.replace(tmp, folder / f"{job.id}.json")


def _run(job: Job, tasks: list[Task], workers: int, source) -> None:
    payloads = [(task.expression, task.settings.model_dump(mode="json"), job.thresholds) for task in tasks]
    try:
        if workers <= 1 or len(tasks) == 1:
            for index, payload in enumerate(payloads):
                if job.cancel.is_set():
                    break
                _record(job, index, run_one(*payload, source=source))
        else:
            pool = _pool(workers)
            pending = {pool.submit(run_one, *payload): index for index, payload in enumerate(payloads)}
            while pending:
                finished, _ = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in finished:
                    index = pending.pop(future)
                    try:
                        _record(job, index, future.result())
                    except Exception as exc:  # A crashed worker fails its alpha, not the batch.
                        _record(job, index, {"status": "error", "error": f"{type(exc).__name__}: {exc}"})
                if job.cancel.is_set():
                    for future in pending:
                        future.cancel()
                    # Simulations already running can't be stopped, so their results are dropped.
                    break
    finally:
        _finish(job)


def start(templates: list[str], variables: dict, grid: dict, settings: SimSettings,
          thresholds: CheckThresholds | None = None, workers: int | None = None, source=None, wait_for: bool = False) -> Job:
    """Start a batch. workers=1 runs in this process, which is what tests and small jobs want."""
    tasks = expand(templates, variables, grid, settings)
    rows = []
    for index, task in enumerate(tasks):
        dumped = task.settings.model_dump(mode="json")
        rows.append({"index": index, "expression": task.expression, "settings": dumped, "status": "queued",
                     "params": task.params, "varied": {k: dumped[k] for k in grid}})
    job = Job(uuid.uuid4().hex[:12], datetime.now(timezone.utc).isoformat(timespec="seconds"),
              (thresholds or CheckThresholds()).model_dump(), rows)
    _JOBS[job.id] = job
    thread = threading.Thread(target=_run, args=(job, tasks, workers or DEFAULT_WORKERS, source), daemon=True)
    thread.start()
    if wait_for:
        thread.join()
    return job


def get(identifier: str) -> dict:
    """A batch's state and rows: live if it ran in this process, otherwise as it finished."""
    if identifier in _JOBS:
        return _JOBS[identifier].view()
    path = batches_dir() / f"{identifier}.json"
    if not identifier.isalnum() or not path.exists():
        raise KeyError(identifier)
    return json.loads(path.read_text(encoding="utf-8"))


def cancel(identifier: str) -> None:
    if identifier not in _JOBS:
        raise KeyError(identifier)
    _JOBS[identifier].cancel.set()


def recent(limit: int = 20) -> list[dict]:
    """Recent batches without their rows, newest first."""
    seen = {job.id: job.view(rows=False) for job in _JOBS.values()}
    folder = batches_dir()
    if folder.exists():
        for path in folder.glob("*.json"):
            if path.stem not in seen:
                try:
                    stored = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                stored.pop("rows", None)
                seen[path.stem] = stored
    return sorted(seen.values(), key=lambda b: b["created"], reverse=True)[:limit]


def save_rows(identifier: str, indices: list[int], tags: list[str] | None = None) -> list[dict]:
    """Save a batch's rows to the alpha library, reusing each simulation where it's still in memory."""
    from alphasim.alphas import library

    job = _JOBS.get(identifier)
    rows = job.rows if job else get(identifier)["rows"]
    saved = []
    for index in indices:
        if not 0 <= index < len(rows) or rows[index]["status"] != "done":
            raise ValueError(f"Row {index} has no result to save")
        row = rows[index]
        saved.append(library.save(row["expression"], SimSettings(**row["settings"]), tags=tags,
                                  computed=job.computed.get(index) if job else None))
    return saved
