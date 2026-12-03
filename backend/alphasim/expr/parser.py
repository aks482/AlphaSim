"""Hand-written lexer and recursive-descent parser. Nothing is ever passed to eval().

    program   := statement (';' statement)* ';'?       the last statement must be an expression
    statement := NAME '=' expr | expr
    expr      := or ('?' expr ':' expr)?
    or        := and ('||' and)*
    and       := compare ('&&' compare)*
    compare   := add (('<' | '<=' | '>' | '>=' | '==' | '!=') add)*
    add       := multiply (('+' | '-') multiply)*
    multiply  := unary (('*' | '/') unary)*
    unary     := ('-' | '+' | '!') unary | power
    power     := atom ('^' unary)?
    atom      := NUMBER | STRING | NAME | NAME '(' args ')' | '(' expr ')'
    args      := arg (',' arg)*    with arg := (NAME '=')? expr
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from alphasim.expr.errors import ExprError, ExprErrors

MAX_LENGTH = 20_000
MAX_DEPTH = 120  # A parenthesis counts twice and uses ten stack frames. Python's limit is 1000.

_TOKEN = re.compile(
    r"""
    (?P<space>\s+|\#[^\n]*|//[^\n]*)
  | (?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<name>[A-Za-z_][A-Za-z0-9_.]*)
  | (?P<string>"[^"\n]*"|'[^'\n]*')
  | (?P<op><=|>=|==|!=|&&|\|\||[-+*/^<>!?:;,()=])
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    start: int
    end: int


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    position = 0
    while position < len(source):
        match = _TOKEN.match(source, position)
        if match is None:
            raise ExprErrors([ExprError(f"Unexpected character '{source[position]}'", position, position + 1)])
        if match.lastgroup != "space":
            tokens.append(Token(match.lastgroup or "", match.group(), match.start(), match.end()))
        position = match.end()
    tokens.append(Token("end", "", len(source), len(source)))
    return tokens


@dataclass(frozen=True)
class Node:
    start: int
    end: int


@dataclass(frozen=True)
class Number(Node):
    value: float


@dataclass(frozen=True)
class String(Node):
    value: str


@dataclass(frozen=True)
class Name(Node):
    name: str


@dataclass(frozen=True)
class Argument:
    name: str | None
    value: Node


@dataclass(frozen=True)
class Call(Node):
    name: str
    args: tuple[Argument, ...]
    name_end: int = 0


@dataclass(frozen=True)
class Assign:
    name: str
    start: int
    end: int
    value: Node


@dataclass(frozen=True)
class Program:
    statements: tuple[Assign, ...]
    result: Node
    source: str = field(default="", compare=False)


# Infix syntax is shorthand for named operators, so it behaves identically to them.
_BINARY = {
    "+": "add", "-": "subtract", "*": "multiply", "/": "divide", "^": "power",
    "<": "less", "<=": "less_equal", ">": "greater", ">=": "greater_equal",
    "==": "equal", "!=": "not_equal", "&&": "and", "||": "or",
}


class _Parser:
    def __init__(self, source: str):
        self.source = source
        self.tokens = tokenize(source)
        self.i = 0
        self.depth = 0

    @property
    def token(self) -> Token:
        return self.tokens[self.i]

    def advance(self) -> Token:
        token = self.token
        self.i += 1
        return token

    def accept(self, *texts: str) -> Token | None:
        if self.token.kind == "op" and self.token.text in texts:
            return self.advance()
        return None

    def fail(self, message: str, token: Token | None = None) -> ExprErrors:
        token = token or self.token
        return ExprErrors([ExprError(message, token.start, max(token.end, token.start + 1))])

    def describe(self) -> str:
        return "end of expression" if self.token.kind == "end" else f"'{self.token.text}'"

    def program(self) -> Program:
        if self.token.kind == "end":
            raise self.fail("Expression is empty")
        statements: list[Assign] = []
        result: Node | None = None
        while self.token.kind != "end":
            result = None
            next_token = self.tokens[self.i + 1]
            if self.token.kind == "name" and next_token.kind == "op" and next_token.text == "=":
                name = self.advance()
                self.advance()
                value = self.expr()
                statements.append(Assign(name.text, name.start, value.end, value))
            else:
                result = self.expr()
            if self.token.kind == "end":
                break
            if not self.accept(";"):
                raise self.fail(f"Expected ';' or end of expression, found {self.describe()}")
            if result is not None and self.token.kind != "end":
                raise self.fail("Only the last statement can be a bare expression. Assign this one to a name.",
                                Token("", "", result.start, result.end))
        if result is None:
            last = statements[-1]
            raise ExprErrors([ExprError(
                f"The last statement must be the alpha itself, not an assignment. Add '{last.name}' at the end.",
                last.start, last.end,
            )])
        return Program(tuple(statements), result, self.source)

    def expr(self) -> Node:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise self.fail("Expression is nested too deeply")
        try:
            condition = self.binary_level(0)
            if self.accept("?"):
                yes = self.expr()
                if not self.accept(":"):
                    raise self.fail(f"Expected ':' in conditional, found {self.describe()}")
                no = self.expr()
                return self.call("if_else", condition.start, no.end, condition, yes, no)
            return condition
        finally:
            self.depth -= 1

    _LEVELS = (("||",), ("&&",), ("<", "<=", ">", ">=", "==", "!="), ("+", "-"), ("*", "/"))

    def binary_level(self, level: int) -> Node:
        if level == len(self._LEVELS):
            return self.unary()
        left = self.binary_level(level + 1)
        while op := self.accept(*self._LEVELS[level]):
            right = self.binary_level(level + 1)
            left = self.call(_BINARY[op.text], left.start, right.end, left, right)
        return left

    def unary(self) -> Node:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise self.fail("Expression is nested too deeply")
        try:
            if op := self.accept("-", "+", "!"):
                operand = self.unary()
                if op.text == "+":
                    return operand
                if op.text == "-" and isinstance(operand, Number):
                    return Number(op.start, operand.end, -operand.value)
                return self.call("reverse" if op.text == "-" else "not", op.start, operand.end, operand)
            return self.power()
        finally:
            self.depth -= 1

    def power(self) -> Node:
        base = self.atom()
        if self.accept("^"):
            exponent = self.unary()
            return self.call("power", base.start, exponent.end, base, exponent)
        return base

    @staticmethod
    def call(name: str, start: int, end: int, *operands: Node) -> Call:
        return Call(start, end, name, tuple(Argument(None, o) for o in operands), start)

    def atom(self) -> Node:
        token = self.token
        if token.kind == "number":
            self.advance()
            return Number(token.start, token.end, float(token.text))
        if token.kind == "string":
            self.advance()
            return String(token.start, token.end, token.text[1:-1])
        if token.kind == "name":
            self.advance()
            if self.accept("("):
                return self.call_args(token)
            return Name(token.start, token.end, token.text)
        if self.accept("("):
            inner = self.expr()
            if not self.accept(")"):
                raise self.fail(f"Expected ')', found {self.describe()}")
            return inner
        raise self.fail(f"Expected a value, found {self.describe()}")

    def call_args(self, name: Token) -> Call:
        args: list[Argument] = []
        if close := self.accept(")"):
            return Call(name.start, close.end, name.text, (), name.end)
        while True:
            next_token = self.tokens[self.i + 1]
            if self.token.kind == "name" and next_token.kind == "op" and next_token.text == "=":
                keyword = self.advance().text
                self.advance()
                args.append(Argument(keyword, self.expr()))
            else:
                if args and args[-1].name is not None:
                    raise self.fail("A positional argument can't follow a named one")
                args.append(Argument(None, self.expr()))
            if close := self.accept(")"):
                return Call(name.start, close.end, name.text, tuple(args), name.end)
            if not self.accept(","):
                raise self.fail(f"Expected ',' or ')' in call to {name.text}, found {self.describe()}")


def parse(source: str) -> Program:
    if len(source) > MAX_LENGTH:
        raise ExprErrors([ExprError(f"Expression is longer than {MAX_LENGTH} characters", 0, MAX_LENGTH)])
    return _Parser(source).program()


def canonical(node: Node) -> str:
    """Position-free text of a node. Identical sub-expressions share one cache entry."""
    if isinstance(node, Number):
        return repr(node.value)
    if isinstance(node, String):
        return repr(node.value)
    if isinstance(node, Name):
        return node.name
    if isinstance(node, Call):
        parts = [f"{a.name}={canonical(a.value)}" if a.name else canonical(a.value) for a in node.args]
        return f"{node.name}({','.join(parts)})"
    raise TypeError(f"Unknown node {type(node).__name__}")
