"""Parsing and static checks: syntax, names, argument kinds, units and error positions."""

from __future__ import annotations

import pytest

from alphasim.expr import Catalog, ExprErrors, analyze, parse
from alphasim.expr.parser import Call, Number, canonical

CATALOG = Catalog(
    {
        "close": {"type": "matrix", "unit": "price"},
        "volume": {"type": "matrix", "unit": "shares"},
        "returns": {"type": "matrix", "unit": "ratio"},
        "turnover": {"type": "matrix", "unit": "currency"},
        "sector": {"type": "group", "unit": "group"},
    }
)


def errors_of(source: str) -> list:
    with pytest.raises(ExprErrors) as caught:
        analyze(source, CATALOG)
    return caught.value.errors


def text_of(source: str) -> str:
    return canonical(parse(source).result)


@pytest.mark.parametrize(
    "source, expected",
    [
        ("1 + 2 * 3", "add(1.0,multiply(2.0,3.0))"),
        ("(1 + 2) * 3", "multiply(add(1.0,2.0),3.0)"),
        ("10 - 3 - 2", "subtract(subtract(10.0,3.0),2.0)"),
        ("2 ^ 3 ^ 2", "power(2.0,power(3.0,2.0))"),
        ("-close ^ 2", "reverse(power(close,2.0))"),
        ("close > 1 && volume > 2", "and(greater(close,1.0),greater(volume,2.0))"),
        ("close > 1 || volume > 2 && returns > 3", "or(greater(close,1.0),and(greater(volume,2.0),greater(returns,3.0)))"),
        ("!close", "not(close)"),
        ("close > 1 ? 2 : 3", "if_else(greater(close,1.0),2.0,3.0)"),
        ("close > 1 ? 2 : volume > 2 ? 3 : 4", "if_else(greater(close,1.0),2.0,if_else(greater(volume,2.0),3.0,4.0))"),
        ("+close", "close"),
        ("1e-3", "0.001"),
        (".5", "0.5"),
    ],
)
def test_precedence(source, expected):
    assert text_of(source) == expected


def test_negative_literal_folds_to_number():
    assert isinstance(parse("-5").result, Number)


def test_named_arguments_and_strings():
    call = parse("ts_quantile(returns, 20, driver='cauchy')").result
    assert isinstance(call, Call)
    assert call.args[2].name == "driver"
    assert call.args[2].value.value == "cauchy"


def test_multiple_statements():
    program = parse("a = rank(close); b = rank(volume); a - b")
    assert [s.name for s in program.statements] == ["a", "b"]
    assert canonical(program.result) == "subtract(a,b)"


def test_trailing_semicolon_and_comments():
    assert canonical(parse("rank(close); # done\n").result) == "rank(close)"
    assert canonical(parse("// note\nrank(close)").result) == "rank(close)"


@pytest.mark.parametrize(
    "source, fragment",
    [
        ("", "empty"),
        ("close +", "Expected a value"),
        ("(close", "Expected ')'"),
        ("rank(close", "Expected ',' or ')'"),
        ("close close", "Expected ';'"),
        ("a = 1", "last statement must be the alpha"),
        ("close; volume", "Only the last statement"),
        ("close @ 2", "Unexpected character"),
        ("rank(x=close, returns)", "positional argument"),
    ],
)
def test_syntax_errors(source, fragment):
    with pytest.raises(ExprErrors) as caught:
        parse(source)
    assert fragment in caught.value.errors[0].message


def test_error_position_points_at_the_problem():
    source = "rank(close) + clse"
    error = errors_of(source)[0]
    assert source[error.start : error.end] == "clse"


def test_reports_every_error_at_once():
    assert len(errors_of("rank(clse) + bad_op(volum)")) == 3


def test_expression_length_and_depth_limits():
    with pytest.raises(ExprErrors, match="longer"):
        parse("1+" * 20_000)
    with pytest.raises(ExprErrors, match="nested"):
        parse("(" * 1000 + "1" + ")" * 1000)
    with pytest.raises(ExprErrors, match="nested"):
        parse("-" * 1000 + "close")


def test_long_chain_gives_a_clean_error_not_a_crash():
    with pytest.raises(ExprErrors, match="too long"):
        analyze("+".join(["close"] * 3000), CATALOG)


def test_reasonably_long_expression_is_fine():
    analyze("+".join(["close"] * 50), CATALOG)
    analyze("(" * 50 + "close" + ")" * 50, CATALOG)


def test_no_python_evaluation_possible():
    for attack in ("__import__('os')", "close.__class__", "exec('1')"):
        with pytest.raises(ExprErrors):
            analyze(attack, CATALOG)


@pytest.mark.parametrize(
    "source, fragment",
    [
        ("nope", "Unknown field"),
        ("nope(close)", "Unknown operator"),
        ("rank", "is an operator"),
        ("close(1)", "is a field"),
        ("ts_mean(close)", "missing d"),
        ("ts_mean(close, 5, 6)", "Too many"),
        ("ts_mean(close, volume)", "constant number"),
        ("ts_mean(close, 2.5)", "whole number"),
        ("ts_mean(close, 0)", "at least 1"),
        ("ts_mean(close, d=1, d=2)", "given twice"),
        ("ts_mean(close, e=1)", "no argument 'e'"),
        ("rank(sector)", "is a group"),
        ("group_rank(close, volume)", "needs a group"),
        ("ts_quantile(close, 5, driver=1)", "text in quotes"),
        ("sector", "must be numbers"),
        ("rank = 1; rank", "can't be used as a variable"),
        ("close = 1; close", "can't be used as a variable"),
    ],
)
def test_check_errors(source, fragment):
    assert any(fragment in e.message for e in errors_of(source))


def test_constant_variable_can_be_a_window():
    assert analyze("d = 5 * 4; ts_mean(close, d)", CATALOG).unit == "price"


def test_variables_are_ordered():
    assert any("Unknown field 'b'" in e.message for e in errors_of("a = b; b = 1; a"))


@pytest.mark.parametrize(
    "source, unit",
    [
        ("close", "price"),
        ("close + close", "price"),
        ("close * volume", "currency"),
        ("close / close", "ratio"),
        ("rank(close)", "number"),
        ("ts_mean(close, 5)", "price"),
        ("close * 2", "price"),
        ("close / 2", "price"),
        ("volume * close", "currency"),
        ("close > 1 ? close : close", "price"),
        ("trade_when(1, close, -1)", "price"),
    ],
)
def test_unit_inference(source, unit):
    analysis = analyze(source, CATALOG)
    assert analysis.unit == unit
    assert analysis.warnings == []


@pytest.mark.parametrize("source", ["close + volume", "close > volume", "max(close, volume)", "returns > 0 ? close : volume"])
def test_incompatible_units_warn(source):
    assert len(analyze(source, CATALOG).warnings) == 1


@pytest.mark.parametrize("source", ["close + 1", "rank(close) + returns", "close * volume / turnover + 1", "returns > 0.5"])
def test_compatible_units_do_not_warn(source):
    assert analyze(source, CATALOG).warnings == []


def test_tracks_fields_and_operators():
    analysis = analyze("a = rank(close); group_neutralize(a, sector)", CATALOG)
    assert analysis.fields_used == {"close", "sector"}
    assert analysis.operators_used == {"rank", "group_neutralize"}
