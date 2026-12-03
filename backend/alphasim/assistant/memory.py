"""What the assistant keeps between chats.

    research/LEARNINGS.md              short, distilled findings; read into every chat's instructions
    research/JOURNAL.md                one dated entry per idea; append-only
    data/assistant/experiments.jsonl   every simulation and sweep row the assistant ran, written automatically

The first two are documents for people as much as for the assistant, so they live in the
project and can be edited by hand. The experiment log is derived data: it exists so work isn't
repeated and so the number of variations tried is counted honestly.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from alphasim.config import data_dir, home

MAX_LEARNINGS_CHARS = 8000
LEARNINGS_HEADER = "# Learnings\n\nWhat research on this simulator has established so far. Kept short; the journal has the detail.\n"
JOURNAL_HEADER = "# Research journal\n\nOne entry per idea, newest last.\n"
_LOCK = threading.Lock()


def research_dir() -> Path:
    return home() / "research"


def learnings_path() -> Path:
    return research_dir() / "LEARNINGS.md"


def journal_path() -> Path:
    return research_dir() / "JOURNAL.md"


def experiments_path() -> Path:
    return data_dir() / "assistant" / "experiments.jsonl"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_learnings() -> str:
    path = learnings_path()
    return path.read_text(encoding="utf-8") if path.exists() else ""


def update_learnings(content: str) -> dict:
    """Replace the learnings document. The previous version is kept beside the experiment log."""
    content = content.strip()
    if not content:
        raise ValueError("Learnings can't be empty. To remove a finding, send the document without it.")
    if len(content) > MAX_LEARNINGS_CHARS:
        raise ValueError(f"Learnings are {len(content)} characters; the limit is {MAX_LEARNINGS_CHARS}. "
                         "Merge or drop entries: this document is read at the start of every chat.")
    with _LOCK:
        previous = read_learnings()
        if previous:
            _write(data_dir() / "assistant" / "LEARNINGS.previous.md", previous)
        _write(learnings_path(), content + "\n")
    return {"saved": True, "characters": len(content)}


def add_journal_entry(title: str, hypothesis: str, experiments: str, result: str, conclusion: str,
                      tags: list[str] | None = None) -> dict:
    """Append one entry. Every part is required, so an entry is useful to someone who wasn't there."""
    parts = {"title": title, "hypothesis": hypothesis, "experiments": experiments, "result": result, "conclusion": conclusion}
    missing = [name for name, value in parts.items() if not str(value or "").strip()]
    if missing:
        raise ValueError(f"A journal entry needs: {', '.join(missing)}")
    date = datetime.now().strftime("%Y-%m-%d")
    lines = [f"\n## {date}: {title.strip()}\n"]
    if tags:
        lines.append("Tags: " + ", ".join(sorted({t.strip() for t in tags if t.strip()})) + "\n")
    for label, key in (("Hypothesis", "hypothesis"), ("Experiments", "experiments"), ("Result", "result"),
                       ("Conclusion", "conclusion")):
        lines.append(f"**{label}.** {parts[key].strip()}\n")
    with _LOCK:
        path = journal_path()
        existing = path.read_text(encoding="utf-8") if path.exists() else JOURNAL_HEADER
        _write(path, existing.rstrip("\n") + "\n" + "\n".join(lines))
    return {"saved": True, "title": title.strip(), "date": date}


def journal_entries() -> list[str]:
    """The journal's entries as text, oldest first."""
    path = journal_path()
    if not path.exists():
        return []
    chunks = path.read_text(encoding="utf-8").split("\n## ")
    return ["## " + chunk.strip() for chunk in chunks[1:]]


def read_journal(search: str = "", last: int = 5) -> dict:
    entries = journal_entries()
    words = search.lower().split()
    matching = [e for e in entries if all(w in e.lower() for w in words)]
    return {"total": len(entries), "matching": len(matching), "entries": matching[-max(1, last):]}


# ------------------------------------------------------------------ experiment log


_KEY = ("expression", "dataset", "universe", "delay", "neutralization", "decay", "truncation", "short_mode", "hedge")


def _key(row: dict) -> tuple:
    return tuple(row.get(name) for name in _KEY)


def log_experiments(rows: list[dict]) -> None:
    """Append rows, each a small dict describing one simulation the assistant ran.

    The same expression with the same settings is one experiment however often it's run, so the
    count of experiments is the count of different things tried.
    """
    if not rows:
        return
    stamp = _now()
    with _LOCK:
        seen = {_key(row) for row in experiments()}
        path = experiments_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for row in rows:
                if _key(row) in seen:
                    continue
                seen.add(_key(row))
                f.write(json.dumps({"time": stamp, **row}) + "\n")


def experiments() -> list[dict]:
    path = experiments_path()
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # A line cut short by a crash loses that row, not the log.
            continue
    return rows


def trial_count() -> int:
    return len(experiments())


def search_experiments(text: str = "", limit: int = 20) -> dict:
    """Earlier experiments whose expression or settings contain every word of `text`, best in-sample Sharpe first."""
    rows = experiments()
    words = text.lower().split()
    matching = [r for r in rows if all(w in json.dumps(r).lower() for w in words)]
    matching.sort(key=lambda r: r.get("sharpe") if r.get("sharpe") is not None else float("-inf"), reverse=True)
    return {"total_experiments": len(rows), "matching": len(matching), "experiments": matching[: max(1, limit)]}
