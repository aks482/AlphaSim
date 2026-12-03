"""What the assistant is told at the start of every chat.

Three parts, appended to the agent's own instructions:

    the simulator brief    generated here from the live dataset and code, so it can't go stale
    the research guide     docs/RESEARCH_GUIDE.md: the method to follow
    the learnings          research/LEARNINGS.md: what earlier chats established

Everything else (each field, each operator, the semantics, the library, the journal) is
looked up with tools when needed, to keep this short.
"""

from __future__ import annotations

from alphasim.assistant import memory
from alphasim.config import home
from alphasim.operators import OPERATORS
from alphasim.operators.registry import CATEGORIES
from alphasim.sim import run as runs
from alphasim.sim.settings import CheckThresholds

MAX_BRIEF_CHARS = 7000
FIELDS_PER_CATEGORY = 14

ROLE = """\
# Your role here

You are the research assistant built into the Alpha Simulator, an app for researching trading signals
("alphas") on Indian (NSE) equities. The user is looking at the app; a panel beside it shows this chat.
Your job is to help them create alphas, test them honestly, and build up research that gets better over time.

Use the `mcp__alphasim__*` tools for anything the simulator does: they run the same code as the app's pages,
and what you simulate, save or open shows up in the app. Don't shell out to `alphasim simulate` or write
scripts for things a tool does. Read project files and docs when a tool doesn't answer the question.
Editing files and running commands needs the user's approval each time, so do it only when the task calls
for it (a Python feature, a fix to the simulator), and say what you're about to change and why.

Replies appear in a narrow panel: keep them short, lead with the finding, and use a small table for numbers.
Give Sharpe after costs alongside Sharpe before costs whenever you report a result.
"""


def _field_lines(source) -> list[str]:
    by_category: dict[str, list[str]] = {}
    for name, info in sorted(source.fields.items()):
        by_category.setdefault(info["category"], []).append(name)
    lines = []
    for category in sorted(by_category):
        names = by_category[category]
        shown = ", ".join(names[:FIELDS_PER_CATEGORY])
        more = f", … {len(names) - FIELDS_PER_CATEGORY} more" if len(names) > FIELDS_PER_CATEGORY else ""
        lines.append(f"- {category} ({len(names)}): {shown}{more}")
    return lines


def _operator_lines() -> list[str]:
    lines = []
    for category in CATEGORIES:
        names = [o.name for o in OPERATORS.values() if o.category == category]
        lines.append(f"- {category} ({len(names)}): {', '.join(names[:10])}{', …' if len(names) > 10 else ''}")
    return lines


def simulator_brief(source) -> str:
    """A short description of the dataset and simulator as they are right now."""
    meta = source.meta
    defaults = runs.default_settings(source)
    limits = CheckThresholds()
    costs = defaults.costs
    universes = ", ".join(f"{name} (~{round(info['average_size'])})"
                          for name, info in sorted(meta["universes"].items(), key=lambda kv: kv[1]["average_size"]))
    benchmark = runs.benchmark_field(source)
    lines = [
        "# The simulator, as it is now",
        "",
        f"**Dataset `{meta['dataset']}`**: {len(source.instruments)} stocks, {len(source.dates)} daily sessions, "
        f"{source.dates[0]} to {source.dates[-1]}.",
        f"**Universes** (average size): {universes}.",
        "**Data caveats:**",
        *[f"- {note['text']}" for note in meta.get("notes", [])],
        "",
        "**Fields by category** (use `list_fields` for descriptions, units and coverage; `field_stats` for one field):",
        *_field_lines(source),
        "",
        f"**Operators** ({len(OPERATORS)}; `list_operators` for documentation):",
        *_operator_lines(),
        "",
        "**Expression syntax:** an expression gives one value per stock per day; higher means hold more. Example: "
        "`rank(-ts_delta(close, 5))`. Statements end with `;` and the last expression is the alpha: "
        "`a = ts_rank(close / vwap, 20); b = ts_zscore(volume, 60); group_rank(a * b, sector)`. "
        "Missing values are NaN and the stock isn't held that day.",
        "",
        f"**Default settings:** universe {defaults.universe}, delay {defaults.delay} (trade today on data through yesterday's "
        f"close), neutralization {defaults.neutralization}, decay {defaults.decay}, truncation {defaults.truncation:g}, "
        f"test period the final {defaults.test_period_months} months, short mode {defaults.short_mode}, hedge {defaults.hedge}.",
        f"**Costs:** {costs.buy_rate * 1e4:.1f} bps per buy and {costs.sell_rate * 1e4:.1f} bps per sell of traded value "
        f"(Indian delivery charges plus {costs.slippage_bps:g} bps slippage), about {(costs.buy_rate + costs.sell_rate) * 1e4:.0f} bps "
        "round trip. Daily turnover above roughly 10% of the book usually loses to costs.",
        "**Shorting:** `theoretical` assumes any stock can be shorted, which Indian cash equities don't allow overnight. "
        "`fno_only` allows shorts only in stocks with futures; `long_only` holds no shorts. "
        + (f"`hedge: index` offsets the book's net exposure with {benchmark} futures." if benchmark
           else "This dataset has no benchmark index, so the index hedge isn't available."),
        "",
        f"**Checks on every simulation** (in-sample, before costs): Sharpe > {limits.min_sharpe:g}, fitness ≥ {limits.min_fitness:g}, "
        f"turnover {limits.min_turnover:.0%} to {limits.max_turnover:.0%}, largest stock weight ≤ {limits.max_weight:.0%}, "
        "sub-universe Sharpe, worst recent-years Sharpe, history length, units, Sharpe after costs (a warning), and "
        f"self-correlation with saved alphas < {limits.max_self_correlation:g}. The Sharpe and fitness limits were reported for "
        "US alphas and are starting points here.",
        "**Metrics:** returns and drawdown are on capital (the larger side of the book); t-stat is Sharpe × √years; "
        "exact definitions are in `docs/SIMULATION_SEMANTICS.md`.",
    ]
    text = "\n".join(lines)
    if len(text) > MAX_BRIEF_CHARS:
        text = text[: MAX_BRIEF_CHARS - 40].rsplit("\n", 1)[0] + "\n(brief cut short; use the tools for the rest)"
    return text


def research_guide() -> str:
    path = home() / "docs" / "RESEARCH_GUIDE.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def system_append(source) -> str:
    """Everything added to the agent's instructions for one chat."""
    learnings = memory.read_learnings().strip()
    parts = [
        ROLE,
        simulator_brief(source),
        research_guide().strip(),
        "# Learnings from earlier research\n\n" + (learnings or "Nothing recorded yet. Record findings with `learnings_update` "
                                                   "once they have held up more than once."),
        f"Experiments run by the assistant so far: {memory.trial_count()}. Journal entries: {len(memory.journal_entries())}.",
    ]
    return "\n\n".join(part for part in parts if part)
