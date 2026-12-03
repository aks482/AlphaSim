"""The research assistant: its tools, memory, context, chat session and endpoints. No model calls."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from alphasim.alphas import batch, library
from alphasim.api import assistant as assistant_api
from alphasim.api.app import app
from alphasim.assistant import context, memory, tools
from alphasim.assistant.tools import ToolContext, ToolError, call
from alphasim.features.workspace import load_source
from alphasim.sim.metrics import expected_max_sharpe
from alphasim.sim.run import simulate
from alphasim.sim.settings import SimSettings

REPO = Path(__file__).resolve().parents[2]
SETTINGS = {"start": "2015-01-01", "universe": "ALL", "test_period_months": 12}
REVERSAL = "rank(-ts_delta(close, 3))"


@pytest.fixture()
def ctx(synth, tmp_path, monkeypatch):
    """A tool context on the synthetic dataset, with the library and memory in a temp folder."""
    monkeypatch.setattr(library, "alphas_dir", lambda: tmp_path / "alphas")
    monkeypatch.setattr(library, "_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(batch, "batches_dir", lambda: tmp_path / "batches")
    monkeypatch.setattr(memory, "research_dir", lambda: tmp_path / "research")
    monkeypatch.setattr(memory, "experiments_path", lambda: tmp_path / "experiments.jsonl")
    monkeypatch.setattr("alphasim.assistant.session._registry_path", lambda: tmp_path / "sessions.json")
    monkeypatch.setenv("ALPHASIM_FEATURES", str(tmp_path / "features"))
    events: list[dict] = []
    context_ = ToolContext(emit=events.append, dataset="synth", workers=1)
    context_.events = events
    return context_


def settings(**changes) -> SimSettings:
    return SimSettings(dataset="synth", **{**SETTINGS, **changes})


# ------------------------------------------------------------ data tools


def test_data_overview_describes_the_dataset(ctx):
    out = call("data_overview", {}, ctx)
    source = load_source("synth")
    assert out["dataset"] == "synth" and out["stocks"] == len(source.instruments)
    assert set(out["universes"]) == set(source.meta["universes"])
    assert out["first_date"] == str(source.dates[0]) and out["benchmark"] is None
    assert out["experiments_so_far"] == 0 and out["saved_alphas"] == 0


def test_list_fields_filters_by_word_and_category(ctx):
    everything = call("list_fields", {}, ctx)
    assert everything["count"] == len(load_source("synth").fields)
    prices = call("list_fields", {"category": "price"}, ctx)["fields"]
    assert prices and all(f["category"] == "price" for f in prices)
    assert [f["name"] for f in call("list_fields", {"search": "planted"}, ctx)["fields"]] == ["planted_signal"]
    assert call("list_fields", {"search": "no such thing"}, ctx)["count"] == 0


def test_field_stats_match_the_data(ctx):
    out = call("field_stats", {"name": "close"}, ctx)
    values = np.asarray(load_source("synth").field("close"))
    assert out["summary"]["count"] == int((~np.isnan(values)).sum())
    assert out["unit"] == "price" and out["coverage_of_listed_stocks_by_year"]
    with pytest.raises(ToolError, match="list_fields"):
        call("field_stats", {"name": "nope"}, ctx)


def test_list_operators_and_one_operators_documentation(ctx):
    found = call("list_operators", {"search": "ts_rank"}, ctx)["operators"]
    assert any(o["signature"].startswith("ts_rank(") for o in found)
    group = call("list_operators", {"category": "group"}, ctx)["operators"]
    assert group and all(o["category"] == "group" for o in group)
    one = call("list_operators", {"name": "ts_mean"}, ctx)
    assert one["name"] == "ts_mean" and one["example"]
    with pytest.raises(ToolError):
        call("list_operators", {"name": "nope"}, ctx)


def test_check_expression_reports_errors_and_warnings(ctx):
    assert call("check_expression", {"expression": "rank(close)"}, ctx)["valid"] is True
    bad = call("check_expression", {"expression": "rank(nope)"}, ctx)
    assert bad["valid"] is False and bad["errors"][0]["start"] == 5
    assert call("check_expression", {"expression": "close + volume"}, ctx)["warnings"]


def test_a_missing_required_argument_is_explained(ctx):
    with pytest.raises(ToolError, match="simulate needs: expression"):
        call("simulate", {}, ctx)


# ------------------------------------------------------------ simulate and sweep


def test_simulate_returns_the_simulators_own_numbers(ctx):
    out = call("simulate", {"expression": REVERSAL, "settings": {**SETTINGS, "decay": 3}}, ctx)
    direct = simulate(REVERSAL, settings(decay=3), source=load_source("synth"), store=False)
    for period in ("in_sample", "test"):
        gross, net = direct["summary"][period]["gross"], direct["summary"][period]["net"]
        assert out[period]["before_costs"]["sharpe"] == pytest.approx(gross["sharpe"], abs=1e-3)
        assert out[period]["after_costs"]["sharpe"] == pytest.approx(net["sharpe"], abs=1e-3)
        assert out[period]["before_costs"]["turnover"] == pytest.approx(gross["turnover"], abs=1e-3)
    assert [c["name"] for c in out["checks"]] == [c["name"] for c in direct["checks"]]
    assert out["settings_changed_from_default"] == {"universe": "ALL", "decay": 3, "start": "2015-01-01", "test_period_months": 12}
    assert out["run_id"] == direct["run_id"]
    # Nothing a model has to read should be a daily series.
    assert len(json.dumps(out)) < 6000


def test_simulate_shows_the_run_in_the_app_and_logs_it_once(ctx):
    first = call("simulate", {"expression": REVERSAL, "settings": SETTINGS}, ctx)
    run = next(e for e in ctx.events if e["type"] == "run")
    assert run["run_id"] == first["run_id"] and run["expression"] == REVERSAL
    assert memory.trial_count() == 1
    logged = memory.experiments()[0]
    assert logged["kind"] == "simulate" and logged["universe"] == "ALL"
    assert logged["sharpe"] == first["in_sample"]["before_costs"]["sharpe"]
    again = call("simulate", {"expression": REVERSAL, "settings": SETTINGS}, ctx)   # Same run: not a new experiment.
    assert memory.trial_count() == 1 and again["luck"]["experiments_so_far"] == 1


def test_simulate_explains_bad_input(ctx):
    with pytest.raises(ToolError, match="doesn't parse.*nope"):
        call("simulate", {"expression": "rank(nope)", "settings": SETTINGS}, ctx)
    with pytest.raises(ToolError, match="Invalid settings"):
        call("simulate", {"expression": REVERSAL, "settings": {"delay": 7}}, ctx)
    with pytest.raises(ToolError, match="Unknown universe"):
        call("simulate", {"expression": REVERSAL, "settings": {"universe": "TOP9999"}}, ctx)
    assert memory.trial_count() == 0


def test_cost_changes_merge_with_the_default_costs(ctx):
    cheap = call("simulate", {"expression": REVERSAL, "settings": {**SETTINGS, "costs": {"slippage_bps": 0}}}, ctx)
    normal = call("simulate", {"expression": REVERSAL, "settings": SETTINGS}, ctx)
    assert cheap["in_sample"]["before_costs"]["sharpe"] == normal["in_sample"]["before_costs"]["sharpe"]
    assert cheap["in_sample"]["after_costs"]["sharpe"] > normal["in_sample"]["after_costs"]["sharpe"]
    assert cheap["settings_changed_from_default"]["costs"]["stt_bps"] == 10.0     # The other charges stayed.


def test_sweep_reports_by_parameter_and_logs_every_row(ctx):
    out = call("sweep", {"templates": ["rank(-ts_delta(close, {d}))"], "variables": {"d": "2:6:2"},
                         "grid": {"decay": [0, 3]}, "settings": SETTINGS, "top": 4}, ctx)
    assert out["status"] == "done" and out["simulations"] == 6 and out["finished"] == 6 and out["error_count"] == 0
    stored = batch.get(out["batch_id"])
    assert out["overall"]["count"] == stored["report"]["overall"]["count"] == 6
    effect = next(e for e in out["by_parameter"] if e["name"] == "d")
    assert [l["value"] for l in effect["median_at_each_value"]] == [2, 4, 6]
    stored_effect = next(e for e in stored["report"]["effects"] if e["name"] == "d")
    assert [l["sharpe"] for l in effect["median_at_each_value"]] == pytest.approx([l["sharpe"] for l in stored_effect["levels"]], abs=1e-3)
    top = out["top_rows_by_in_sample_sharpe"]
    assert len(top) == 4 and top[0]["sharpe"] == max(r["sharpe"] for r in top) and {"d", "setting_decay"} <= set(top[0])
    assert memory.trial_count() == 6 and {e["kind"] for e in memory.experiments()} == {"sweep"}
    assert out["luck"]["sharpe_expected_from_luck"] == pytest.approx(expected_max_sharpe(6, stored["rows"][0]["days"]), abs=0.02)
    progress = [e for e in ctx.events if e["type"] == "sweep"]
    assert progress[0]["status"] == "running" and progress[-1]["status"] == "done" and progress[-1]["done"] == 6


def test_sweep_reports_errors_and_bad_requests(ctx):
    out = call("sweep", {"templates": ["rank({f})"], "variables": {"f": "close, nope"}, "settings": SETTINGS}, ctx)
    assert out["finished"] == 1 and out["error_count"] == 1 and "nope" in out["errors"][0]["error"]
    with pytest.raises(ToolError, match="No values given"):
        call("sweep", {"templates": ["rank({f})"], "settings": SETTINGS}, ctx)


def test_sweep_stops_when_the_user_presses_stop(ctx):
    ctx.cancelled = lambda: True
    out = call("sweep", {"templates": ["rank(-ts_delta(close, {d}))"], "variables": {"d": "2:30:1"}, "settings": SETTINGS}, ctx)
    assert out["status"] == "cancelled" and out["finished"] < out["simulations"]
    last = [e for e in ctx.events if e["type"] == "sweep"][-1]
    assert last["status"] == "cancelled" and last["done"] == out["finished"] + out["error_count"]      # Cancelled rows don't count as simulated.


def test_repeating_an_experiment_does_not_count_it_twice(ctx):
    request = {"templates": ["rank(-ts_delta(close, {d}))"], "variables": {"d": [2, 4]}, "settings": SETTINGS}
    call("sweep", request, ctx)
    call("sweep", {**request, "variables": {"d": [2, 4, 6]}}, ctx)
    call("simulate", {"expression": "rank(-ts_delta(close, 4))", "settings": SETTINGS}, ctx)      # Already tried in the sweep.
    call("simulate", {"expression": "rank(-ts_delta(close, 4))", "settings": {**SETTINGS, "decay": 3}}, ctx)   # Different settings.
    assert memory.trial_count() == 4


# ------------------------------------------------------------ library and features


def test_library_tools_round_trip(ctx):
    saved = call("library_save", {"expression": REVERSAL, "settings": SETTINGS, "name": "rev", "tags": ["a"]}, ctx)["saved"]
    other = call("library_save", {"expression": "rank(volume)", "settings": SETTINGS, "name": "vol"}, ctx)["saved"]
    assert {"type": "changed", "what": "alphas"} in ctx.events
    listed = call("library_list", {}, ctx)
    assert listed["count"] == 2 and call("library_list", {"search": "rev"}, ctx)["alphas"][0]["id"] == saved["id"]
    assert saved["sharpe"] == pytest.approx(library.get(saved["id"])["metrics"]["in_sample"]["gross"]["sharpe"], abs=1e-3)

    updated = call("library_update", {"id": saved["id"], "notes": "keep", "tags": ["b"]}, ctx)["updated"]
    assert updated["notes"] == "keep" and updated["tags"] == ["b"]
    with pytest.raises(ToolError, match="at least one"):
        call("library_update", {"id": saved["id"]}, ctx)
    with pytest.raises(ToolError, match="No saved alpha"):
        call("library_update", {"id": "missing", "notes": "x"}, ctx)

    compared = call("library_compare", {"ids": [saved["id"], other["id"]]}, ctx)
    direct = library.correlation_matrix([saved["id"], other["id"]])
    assert compared["correlation_of_daily_pnl_before_costs"] == [[round(v, 3) for v in row] for row in direct["matrix"]]
    with pytest.raises(ToolError, match="at least two"):
        call("library_compare", {"ids": [saved["id"]]}, ctx)
    with pytest.raises(ToolError, match="No saved alpha"):
        call("library_compare", {"ids": [saved["id"], "missing"]}, ctx)


def test_simulate_names_similar_saved_alphas(ctx):
    call("library_save", {"expression": REVERSAL, "settings": SETTINGS, "name": "rev"}, ctx)
    near = call("simulate", {"expression": REVERSAL, "settings": {**SETTINGS, "decay": 2}}, ctx)
    assert near["most_similar_saved_alphas"][0]["name"] == "rev"
    assert next(c for c in near["checks"] if c["name"] == "Self-correlation")["status"] in ("pass", "fail")


FEATURE = {"id": "px_test_ret_5", "category": "price", "unit": "ratio",
           "description": "Return over the last 5 sessions", "expr": "ts_delta(close, 5) / ts_delay(close, 5)"}


def test_feature_check_then_save_makes_a_usable_field(ctx):
    checked = call("feature_check", {"spec": FEATURE}, ctx)
    assert checked["status"] == "pass" and "saved" not in checked and checked["summary"]["count"] > 0
    assert "px_test_ret_5" not in load_source("synth").fields

    saved = call("feature_save", {"spec": FEATURE}, ctx)
    assert saved["saved"] is True and {"type": "changed", "what": "features"} in ctx.events
    assert call("check_expression", {"expression": "rank(px_test_ret_5)"}, ctx)["valid"] is True     # Reloaded.
    assert call("simulate", {"expression": "rank(-px_test_ret_5)", "settings": SETTINGS}, ctx)["in_sample"]["days"] > 0
    with pytest.raises(ToolError, match="already exists"):
        call("feature_save", {"spec": FEATURE}, ctx)
    assert call("feature_save", {"spec": {**FEATURE, "version": 2}, "overwrite": True}, ctx)["saved"] is True


def test_feature_tools_refuse_leaky_invalid_and_python_features(ctx):
    leaky = {**FEATURE, "id": "px_test_leak", "expr": "ts_delay(close, -1) / close"}
    with pytest.raises(ToolError):
        call("feature_save", {"spec": leaky}, ctx)
    assert "px_test_leak" not in load_source("synth").specs
    with pytest.raises(ToolError, match="FEATURE_GUIDELINES"):
        call("feature_check", {"spec": {**FEATURE, "id": "BadName"}}, ctx)
    with pytest.raises(ToolError, match="Python features are files"):
        call("feature_check", {"spec": {"id": "px_test_py", "category": "price", "unit": "ratio", "description": "x",
                                        "python": "px_test_py.py", "inputs": ["close"]}}, ctx)


def test_open_in_simulator_sends_full_settings_to_the_app(ctx):
    call("open_in_simulator", {"expression": REVERSAL, "settings": {"decay": 4}}, ctx)
    event = next(e for e in ctx.events if e["type"] == "open")
    assert event["expression"] == REVERSAL and event["settings"]["decay"] == 4
    assert SimSettings(**event["settings"]).dataset == "synth"


# ------------------------------------------------------------ memory


def test_journal_entries_are_appended_and_searchable(ctx):
    entry = {"title": "Short reversal", "hypothesis": "Losers bounce", "experiments": "rank(-ts_delta(close, 3))",
             "result": "Sharpe 1.2 before costs, negative after", "conclusion": "Too much turnover", "tags": ["reversal"]}
    call("journal_add", entry, ctx)
    call("journal_add", {**entry, "title": "Delivery spike", "tags": ["volume"]}, ctx)
    text = memory.journal_path().read_text(encoding="utf-8")
    assert text.index("Short reversal") < text.index("Delivery spike") and "**Conclusion.** Too much turnover" in text
    assert call("journal_read", {}, ctx)["total"] == 2
    found = call("journal_read", {"search": "delivery"}, ctx)
    assert found["matching"] == 1 and "Delivery spike" in found["entries"][0]
    with pytest.raises(ToolError, match="conclusion"):
        call("journal_add", {**entry, "conclusion": " "}, ctx)


def test_learnings_are_replaced_whole_with_the_previous_version_kept(ctx):
    assert "nothing recorded" in call("learnings_read", {}, ctx)["learnings"]
    call("learnings_update", {"content": "# Learnings\n- Fast reversal loses to costs."}, ctx)
    call("learnings_update", {"content": "# Learnings\n- Fast reversal loses to costs.\n- Momentum survives costs."}, ctx)
    assert "Momentum survives" in call("learnings_read", {}, ctx)["learnings"]
    from alphasim.config import data_dir

    assert "Momentum" not in (data_dir() / "assistant" / "LEARNINGS.previous.md").read_text(encoding="utf-8")
    with pytest.raises(ToolError, match="limit"):
        call("learnings_update", {"content": "x" * (memory.MAX_LEARNINGS_CHARS + 1)}, ctx)
    with pytest.raises(ToolError, match="empty"):
        call("learnings_update", {"content": "  "}, ctx)
    assert "Momentum survives" in memory.read_learnings()


def test_experiments_search_finds_earlier_work_best_first(ctx):
    call("sweep", {"templates": ["rank(-ts_delta(close, {d}))"], "variables": {"d": [2, 4]}, "settings": SETTINGS}, ctx)
    call("simulate", {"expression": "rank(volume)", "settings": SETTINGS}, ctx)
    found = call("experiments_search", {"text": "ts_delta"}, ctx)
    assert found["total_experiments"] == 3 and found["matching"] == 2
    sharpes = [e["sharpe"] for e in found["experiments"]]
    assert sharpes == sorted(sharpes, reverse=True)
    assert call("experiments_search", {"text": "volume ALL"}, ctx)["matching"] == 1


def test_a_damaged_log_line_loses_only_that_row(ctx):
    memory.log_experiments([{"kind": "simulate", "expression": "a", "sharpe": 1.0}])
    with memory.experiments_path().open("a", encoding="utf-8") as f:
        f.write('{"kind": "simul\n')
    memory.log_experiments([{"kind": "simulate", "expression": "b", "sharpe": 2.0}])
    assert [e["expression"] for e in memory.experiments()] == ["a", "b"]


# ------------------------------------------------------------ context


def test_brief_covers_the_dataset_and_stays_short(ctx):
    source = load_source("synth")
    brief = context.simulator_brief(source)
    assert len(brief) <= context.MAX_BRIEF_CHARS
    for universe in source.meta["universes"]:
        assert universe in brief
    for category in {info["category"] for info in source.fields.values()}:
        assert f"- {category} (" in brief
    assert str(source.dates[0]) in brief and "no benchmark index" in brief
    assert "round trip" in brief and "rank(-ts_delta(close, 5))" in brief


def test_system_instructions_carry_learnings_and_counts(ctx):
    memory.update_learnings("# Learnings\n- Momentum survives costs.")
    memory.log_experiments([{"kind": "simulate", "expression": "a"}])
    text = context.system_append(load_source("synth"))
    assert "Momentum survives costs." in text and "Experiments run by the assistant so far: 1." in text
    assert "mcp__alphasim__" in text and "# The simulator, as it is now" in text


def test_research_guide_is_part_of_the_instructions():
    """Read from the real project, where the guide lives."""
    guide = (REPO / "docs" / "RESEARCH_GUIDE.md").read_text(encoding="utf-8")
    for must in ("after costs", "test period", "journal", "LEARNINGS"):
        assert must in guide


# ------------------------------------------------------------ skills


SKILLS = sorted((REPO / ".claude" / "skills").glob("*/SKILL.md"))


def test_every_planned_skill_exists():
    assert {p.parent.name for p in SKILLS} == {"alpha-research", "parameter-sweep", "alpha-review", "new-feature",
                                               "combine-alphas", "data-check", "research-report"}


@pytest.mark.parametrize("path", SKILLS, ids=lambda p: p.parent.name)
def test_skill_is_well_formed_and_refers_only_to_things_that_exist(path):
    text = path.read_text(encoding="utf-8")
    front = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert front, "needs frontmatter"
    fields = dict(line.split(":", 1) for line in front.group(1).splitlines() if ":" in line)
    assert fields["name"].strip() == path.parent.name
    assert len(fields["description"].strip()) > 40
    for name in re.findall(r"mcp__alphasim__(\w+)", text) + re.findall(r"`(\w+)` tool", text):
        assert name in tools.BY_NAME, f"unknown tool {name}"
    for doc in re.findall(r"`((?:docs|research)/[\w./-]+\.md)`", text):
        assert doc.startswith("research/") or (REPO / doc).exists(), f"missing {doc}"
    for command in re.findall(r"`alphasim ([a-z]+ [a-z]+)", text):
        assert command in {"feature validate", "feature list", "data info", "data build"}, command


# ------------------------------------------------------------ session (needs the SDK's message types)

sdk = pytest.importorskip("claude_agent_sdk")
from alphasim.assistant import session as sessions  # noqa: E402


def assistant(*blocks, parent=None):
    return sdk.AssistantMessage(content=list(blocks), model="m", parent_tool_use_id=parent)


def test_translate_maps_sdk_messages_to_panel_events():
    delta = sdk.StreamEvent(uuid="u", session_id="s", event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}})
    assert sessions.translate(delta) == [{"type": "text_delta", "text": "Hi"}]
    thinking = sdk.StreamEvent(uuid="u", session_id="s", event={"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "…"}})
    assert sessions.translate(thinking) == []

    message = assistant(sdk.TextBlock(text="Running it."), sdk.ToolUseBlock(id="t1", name="mcp__alphasim__simulate", input={"expression": "x"}))
    assert sessions.translate(message) == [
        {"type": "text", "text": "Running it."},
        {"type": "tool_start", "id": "t1", "name": "mcp__alphasim__simulate", "input": {"expression": "x"}}]

    result = sdk.UserMessage(content=[sdk.ToolResultBlock(tool_use_id="t1", content=[{"type": "text", "text": "ok"}], is_error=False)])
    assert sessions.translate(result) == [{"type": "tool_result", "id": "t1", "ok": True, "text": "ok"}]
    failed = sdk.UserMessage(content=[sdk.ToolResultBlock(tool_use_id="t2", content="denied", is_error=True)])
    assert sessions.translate(failed)[0]["ok"] is False

    init = sdk.SystemMessage(subtype="init", data={"session_id": "abc", "model": "m", "permissionMode": "default"})
    assert sessions.translate(init) == [{"type": "init", "session_id": "abc", "model": "m", "mode": "default"}]
    done = sdk.ResultMessage(subtype="success", duration_ms=5, duration_api_ms=4, is_error=False, num_turns=3, session_id="abc",
                             total_cost_usd=0.02, result="fine")
    assert sessions.translate(done) == [{"type": "result", "session_id": "abc", "is_error": False, "subtype": "success",
                                         "turns": 3, "cost_usd": 0.02, "duration_ms": 5, "text": None}]


def test_translate_hides_subagent_prose_and_clips_long_text():
    nested = assistant(sdk.TextBlock(text="thinking aloud"), sdk.ToolUseBlock(id="t", name="Read", input={}), parent="p1")
    assert [e["type"] for e in sessions.translate(nested)] == ["tool_start"]
    big = assistant(sdk.ToolUseBlock(id="t", name="Write", input={"content": "x" * 20000}))
    shown = sessions.translate(big)[0]["input"]["content"]
    assert len(shown) < 7000 and "more characters" in shown


def test_history_shows_what_the_user_typed_without_the_context_block():
    prompt = sessions.format_prompt("Review this", {"page": "simulate", "expression": "rank(close)"})
    stored = [
        sdk.SessionMessage(type="user", uuid="1", session_id="s", message={"content": prompt}, parent_tool_use_id=None),
        sdk.SessionMessage(type="assistant", uuid="2", session_id="s", parent_tool_use_id=None,
                           message={"content": [{"type": "text", "text": "Looks fine."},
                                                {"type": "tool_use", "id": "t", "name": "Read", "input": {}}]}),
        sdk.SessionMessage(type="user", uuid="3", session_id="s", parent_tool_use_id=None,
                           message={"content": [{"type": "tool_result", "tool_use_id": "t", "content": "data"}]}),
        sdk.SessionMessage(type="assistant", uuid="4", session_id="s", parent_tool_use_id="t",
                           message={"content": [{"type": "text", "text": "subagent"}]}),
    ]
    assert sessions.history_events(stored) == [
        {"type": "user", "text": "Review this"}, {"type": "text", "text": "Looks fine."},
        {"type": "tool_start", "id": "t", "name": "Read", "input": {}},
        {"type": "tool_result", "id": "t", "ok": True, "text": "data"}]


def test_prompt_carries_app_context_and_keeps_slash_commands_first():
    plain = sessions.format_prompt("  Improve it ", {"page": "simulate", "expression": "rank(close)", "run_id": None})
    assert plain.startswith("<app_context>") and plain.endswith("Improve it")
    assert "expression: rank(close)" in plain and "run_id" not in plain
    slash = sessions.format_prompt("/alpha-review", {"expression": "rank(close)"})
    assert slash.startswith("/alpha-review") and "rank(close)" in slash
    assert sessions.format_prompt("hello", None) == "hello" and sessions.format_prompt("hello", {"page": ""}) == "hello"


def test_options_allow_research_and_gate_everything_else(ctx):
    async def never(*args):
        raise AssertionError

    options = sessions.build_options(ctx, never, resume="abc", mode="plan", model="claude-haiku-5-5")
    assert "mcp__alphasim__*" in options.allowed_tools
    assert not {"Edit", "Write", "Bash", "PowerShell"} & set(options.allowed_tools)       # These reach the permission prompt.
    assert "Edit(/data/**)" in options.disallowed_tools and "AskUserQuestion" in options.disallowed_tools
    assert options.permission_mode == "plan" and options.resume == "abc" and options.model == "claude-haiku-5-5"
    assert options.setting_sources == ["project"] and options.strict_mcp_config is True
    assert options.can_use_tool is never and "alphasim" in options.mcp_servers
    assert "# The simulator, as it is now" in options.system_prompt["append"]
    with pytest.raises(ValueError, match="Unknown mode"):
        sessions.build_options(ctx, never, mode="bypassPermissions")


class FakeClient:
    """Stands in for ClaudeSDKClient. Each turn it asks permission to write a file, then says what happened."""

    def __init__(self, options):
        self.options = options
        self.calls: list = []
        self.interrupted = asyncio.Event()

    async def connect(self):
        self.calls.append("connect")

    async def query(self, prompt):
        self.calls.append(("query", prompt))

    async def receive_response(self):
        yield sdk.SystemMessage(subtype="init", data={"session_id": "sess-1", "model": "fake", "permissionMode": self.options.permission_mode})
        yield assistant(sdk.ToolUseBlock(id="w1", name="Write", input={"file_path": "notes.md", "content": "hi"}))
        decision = await self.options.can_use_tool("Write", {"file_path": "notes.md", "content": "hi"}, sdk.ToolPermissionContext())
        allowed = decision.behavior == "allow"
        yield sdk.UserMessage(content=[sdk.ToolResultBlock(tool_use_id="w1", content="written" if allowed else decision.message,
                                                           is_error=not allowed)])
        yield assistant(sdk.TextBlock(text="Wrote it." if allowed else "Not written."))
        yield sdk.ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=2,
                                session_id="sess-1", total_cost_usd=0.01)

    async def interrupt(self):
        self.calls.append("interrupt")

    async def set_permission_mode(self, mode):
        self.calls.append(("mode", mode))

    async def set_model(self, model):
        self.calls.append(("model", model))

    async def disconnect(self):
        self.calls.append("disconnect")


def test_a_repeated_usage_warning_is_shown_once(ctx):
    class Warns(FakeClient):
        async def receive_response(self):
            info = sdk.RateLimitInfo(status="allowed_warning", resets_at=1, rate_limit_type="five_hour", utilization=0.9,
                                     overage_status=None, overage_resets_at=None, overage_disabled_reason=None, raw={})
            for _ in range(3):
                yield sdk.RateLimitEvent(rate_limit_info=info, uuid="u", session_id="s")
            yield assistant(sdk.TextBlock(text="Done."))

    async def scenario():
        events: list[dict] = []
        session = sessions.AssistantSession(lambda e: _append(events, e), dataset="synth", client_factory=Warns)
        await session.start()
        for _ in range(2):
            await session.user_message("go")
            await session._turn
        await session.close()
        return events

    events = asyncio.run(scenario())
    assert [e["text"] for e in events if e["type"] == "notice"] == ["Your Claude usage limit is close."]
    assert sum(e["type"] == "text" for e in events) == 2


async def run_turn(ctx, answer, turns=1):
    """Run chat turns against the fake client, answering each permission request with `answer`."""
    events: list[dict] = []
    session = None

    async def send(event):
        events.append(event)
        if event["type"] == "permission_request" and answer is not None:
            session.answer_permission(event["id"], *answer)

    session = sessions.AssistantSession(send, dataset="synth", client_factory=FakeClient)
    await session.start()
    for _ in range(turns):
        await session.user_message("write the notes", {"page": "simulate"})
        await session._turn
    return session, events


def test_allowing_a_permission_request_lets_the_tool_run(ctx):
    session, events = asyncio.run(run_turn(ctx, ("allow", "")))
    kinds = [e["type"] for e in events]
    assert kinds == ["ready", "init", "tool_start", "permission_request", "permission_resolved", "tool_result", "text", "result", "idle"]
    request = events[3]
    assert request["tool"] == "Write" and request["input"] == {"file_path": "notes.md", "content": "hi"}
    assert events[5]["ok"] is True and events[6]["text"] == "Wrote it." and events[7]["cost_usd"] == 0.01
    assert session._client.calls[1][1].endswith("write the notes") and "page: simulate" in session._client.calls[1][1]


def test_denying_blocks_the_tool_and_passes_the_reason_to_the_model(ctx):
    _, events = asyncio.run(run_turn(ctx, ("deny", "Not that file.")))
    result = next(e for e in events if e["type"] == "tool_result")
    assert result["ok"] is False and result["text"] == "Not that file."
    assert next(e for e in events if e["type"] == "text")["text"] == "Not written."


def test_always_allow_asks_once_per_tool_in_a_chat(ctx):
    _, events = asyncio.run(run_turn(ctx, ("always", ""), turns=2))
    assert sum(e["type"] == "permission_request" for e in events) == 1
    assert [e["ok"] for e in events if e["type"] == "tool_result"] == [True, True]


def test_only_the_assistants_own_chats_are_listed_and_reopened(ctx):
    """Claude Code keeps the user's other sessions for this project in the same place; the panel never touches them."""
    async def scenario():
        session, _ = await run_turn(ctx, ("allow", ""))
        await session.close()
        stranger = sessions.AssistantSession(lambda e: _append([], e), dataset="synth", client_factory=FakeClient)
        with pytest.raises(ValueError, match="isn't one of the assistant's"):
            await stranger.start(resume="someone-elses-session")
        again = sessions.AssistantSession(lambda e: _append([], e), dataset="synth", client_factory=FakeClient)
        await again.start(resume="sess-1")
        resumed = again._client.options.resume
        await again.close()
        return resumed

    assert asyncio.run(scenario()) == "sess-1"
    chats = sessions.past_sessions()
    assert [c["id"] for c in chats] == ["sess-1"] and chats[0]["title"] == "write the notes"
    with pytest.raises(KeyError):
        sessions.session_history("someone-elses-session")


def test_stop_is_reported_as_stopped_not_as_an_error(ctx):
    class Interrupted(FakeClient):
        async def receive_response(self):
            yield sdk.SystemMessage(subtype="init", data={"session_id": "sess-2", "model": "fake", "permissionMode": "default"})
            await self.interrupted.wait()
            yield sdk.ResultMessage(subtype="error_during_execution", duration_ms=1, duration_api_ms=1, is_error=True, num_turns=1,
                                    session_id="sess-2", result="aborted")

        async def interrupt(self):
            self.interrupted.set()

    async def scenario():
        events: list[dict] = []
        session = sessions.AssistantSession(lambda e: _append(events, e), dataset="synth", client_factory=Interrupted)
        await session.start()
        await session.user_message("long job")
        while not any(e["type"] == "init" for e in events):
            await asyncio.sleep(0.01)
        await session.interrupt()
        await session._turn
        await session.close()
        return events

    result = next(e for e in asyncio.run(scenario()) if e["type"] == "result")
    assert result["stopped"] is True and result["is_error"] is False and result["text"] is None


def test_closing_the_panel_denies_whatever_is_waiting(ctx):
    async def scenario():
        events: list[dict] = []
        session = sessions.AssistantSession(lambda e: _append(events, e), dataset="synth", client_factory=FakeClient)
        await session.start()
        await session.user_message("write the notes")
        while not any(e["type"] == "permission_request" for e in events):
            await asyncio.sleep(0.01)
        client = session._client
        decision_future = next(iter(session._pending.values()))
        await session.close()
        return decision_future.result(), client.calls, session.answer_permission("gone", "allow")

    (decision, message), calls, answered = asyncio.run(scenario())
    assert decision == "deny" and "closed" in message and calls[-1] == "disconnect" and answered is False


async def _append(events, event):
    events.append(event)


def test_second_message_while_busy_is_refused_and_stop_interrupts(ctx):
    async def scenario():
        events: list[dict] = []
        session = sessions.AssistantSession(lambda e: _append(events, e), dataset="synth", client_factory=FakeClient)
        await session.start()
        await session.user_message("first")
        while not session._pending:
            await asyncio.sleep(0.01)
        await session.user_message("second")
        await session.interrupt()
        await session._turn
        await session.set_mode("acceptEdits")
        await session.set_mode("bypassPermissions")
        await session.set_model("claude-haiku-5-5")
        calls = session._client.calls
        await session.close()
        return events, calls

    events, calls = asyncio.run(scenario())
    assert any(e["type"] == "error" and "Still working" in e["text"] for e in events)
    assert "interrupt" in calls and ("mode", "acceptEdits") in calls and ("mode", "bypassPermissions") not in calls
    assert ("model", "claude-haiku-5-5") in calls
    assert sum(1 for c in calls if isinstance(c, tuple) and c[0] == "query") == 1
    assert next(e for e in events if e["type"] == "tool_result")["text"] == "The user stopped the assistant."


def test_tool_events_from_worker_threads_reach_the_panel(ctx):
    async def scenario():
        events: list[dict] = []
        session = sessions.AssistantSession(lambda e: _append(events, e), dataset="synth", client_factory=FakeClient)
        await asyncio.to_thread(call, "open_in_simulator", {"expression": REVERSAL}, session.ctx)
        await asyncio.sleep(0.05)
        await session.close()
        return events

    assert asyncio.run(scenario())[0]["type"] == "open"


def test_sdk_server_runs_tools_and_reports_errors_as_tool_errors(ctx):
    from alphasim.assistant.server import _wrap, tool_name

    assert tool_name("simulate") == "mcp__alphasim__simulate"
    ok = asyncio.run(_wrap(tools.BY_NAME["check_expression"], ctx).handler({"expression": "rank(close)"}))
    assert json.loads(ok["content"][0]["text"])["valid"] is True and "is_error" not in ok
    bad = asyncio.run(_wrap(tools.BY_NAME["field_stats"], ctx).handler({"name": "nope"}))
    assert bad["is_error"] is True and "list_fields" in bad["content"][0]["text"]


# ------------------------------------------------------------ endpoints


HOST = {"host": "127.0.0.1:8710"}      # The test client otherwise sends its own made-up host name.


@pytest.fixture()
def client(ctx, monkeypatch):
    monkeypatch.setattr(assistant_api, "client_factory", FakeClient)
    return TestClient(app, base_url="http://127.0.0.1:8710")


def test_status_and_memory_endpoints(client):
    status = client.get("/api/assistant/status").json()
    assert status["available"] is True and "simulate" in status["tools"]
    assert [m["id"] for m in status["modes"]] == list(sessions.MODES)
    memory.add_journal_entry("One", "h", "e", "r", "c")
    memory.update_learnings("# Learnings\n- x")
    body = client.get("/api/assistant/memory").json()
    assert body["journal_entries"] == 1 and "One" in body["journal"][0] and "- x" in body["learnings"]
    assert client.get("/api/assistant/sessions").json() == []
    assert client.get("/api/assistant/sessions/someone-elses-session").status_code == 404


def test_websocket_runs_a_chat_with_a_permission_prompt(client):
    with client.websocket_connect("/api/assistant/ws", headers={**HOST, "origin": "http://127.0.0.1:8710"}) as ws:
        ws.send_json({"type": "user", "text": "hello"})
        assert "Start a chat first" in ws.receive_json()["text"]
        ws.send_json({"type": "start", "dataset": "synth", "mode": "default"})
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "user", "text": "write the notes", "context": {"page": "simulate"}})
        seen = []
        while True:
            event = ws.receive_json()
            seen.append(event["type"])
            if event["type"] == "permission_request":
                ws.send_json({"type": "permission", "id": event["id"], "decision": "allow"})
            if event["type"] == "idle":
                break
        assert seen == ["init", "tool_start", "permission_request", "permission_resolved", "tool_result", "text", "result", "idle"]
        ws.send_json({"type": "set_mode", "mode": "plan"})
        assert ws.receive_json() == {"type": "mode", "mode": "plan"}
        ws.send_json({"type": "start", "dataset": "synth", "resume": "someone-elses-session"})
        refused = ws.receive_json()
        assert refused["type"] == "error" and "isn't one of the assistant's" in refused["text"]
    assert [c["id"] for c in client.get("/api/assistant/sessions").json()] == ["sess-1"]


@pytest.mark.parametrize("origin, allowed", [
    ("http://127.0.0.1:8710", True), ("http://localhost:5180", True), (None, True),
    ("https://evil.example", False), ("http://127.0.0.1.evil.example", False), ("null", False),
])
def test_only_this_apps_pages_may_open_a_chat(client, origin, allowed):
    from starlette.websockets import WebSocketDisconnect

    headers = {**HOST, **({"origin": origin} if origin else {})}
    if allowed:
        with client.websocket_connect("/api/assistant/ws", headers=headers) as ws:
            ws.send_json({"type": "start", "dataset": "synth"})
            assert ws.receive_json()["type"] == "ready"
    else:
        with pytest.raises(WebSocketDisconnect) as refused:
            with client.websocket_connect("/api/assistant/ws", headers=headers):
                pass
        assert refused.value.code == 1008


def test_a_foreign_host_name_pointing_here_is_refused(ctx, monkeypatch):
    from starlette.websockets import WebSocketDisconnect

    monkeypatch.setattr(assistant_api, "client_factory", FakeClient)
    with pytest.raises(WebSocketDisconnect) as refused:
        with TestClient(app).websocket_connect("/api/assistant/ws", headers={"host": "attacker.example:8710"}):
            pass
    assert refused.value.code == 1008


def test_assistant_reports_how_to_install_when_the_sdk_is_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def without_sdk(name, *args, **kwargs):
        if name == "claude_agent_sdk":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_sdk)
    ok, reason = sessions.available()
    assert ok is False and "pip install" in reason
