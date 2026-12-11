"""Deterministic, bounded domain-specific language (DSL) for rule evaluation and API synthesis.

No Python ``eval`` or ``exec`` is ever invoked. All function definitions and call
trees are parsed into typed AST dataclasses and executed under strict step and
recursion caps. Partial knowledge is modeled explicitly: calling an undefined
function along an unexecuted branch succeeds (deductive short-circuiting),
whereas evaluating an undefined function or lacking a required capability raises
an ``UnknownEvaluation`` / returns ``UNKNOWN``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

# Closed-class structural vocabulary shared across all tasks and domains.
# Open-world domain tokens (values, function names, capability tags) always get
# IDs >= NUM_STRUCT_TOKENS.
STRUCT_TOKENS: Tuple[str, ...] = (
    "PAD",         # 0
    "BOS",         # 1
    "EOS",         # 2
    "UNKNOWN",     # 3
    "DOCS",        # 4
    "DEF",         # 5
    "IF",          # 6
    "THEN",        # 7
    "ELSE",        # 8
    "CASE",        # 9
    "DEFAULT",     # 10
    "GIVEN",       # 11
    "EVAL_QUERY",  # 12
    "SYNTH_TASK",  # 13
    "RETURN",      # 14
    "CAP",         # 15
    "SWAP_ARGS",   # 16
    "KEEP_ARGS",   # 17
    "TIE_ZERO",    # 18
    "TIE_FIRST",   # 19
    "(",           # 20
    ")",           # 21
    "[",           # 22
    "]",           # 23
    ",",           # 24
    ":",           # 25
    ";",           # 26
    "==",          # 27
    "!=",          # 28
    "->",          # 29
    "=>",          # 30 (prompt / answer boundary)
    "|",           # 31
    "X",           # 32
    "Y",           # 33
    "ARG0",        # 34
    "ARG1",        # 35
    "STEP1",       # 36
    "STEP2",       # 37
    "ON",          # 38
)

STRUCT_TOKEN_TO_ID: Dict[str, int] = {tok: idx for idx, tok in enumerate(STRUCT_TOKENS)}
NUM_STRUCT_TOKENS: int = len(STRUCT_TOKENS)
STRUCT_TOKEN_SET = frozenset(STRUCT_TOKENS)

PAD_ID = STRUCT_TOKEN_TO_ID["PAD"]
BOS_ID = STRUCT_TOKEN_TO_ID["BOS"]
EOS_ID = STRUCT_TOKEN_TO_ID["EOS"]
UNKNOWN_ID = STRUCT_TOKEN_TO_ID["UNKNOWN"]
SEP_ID = STRUCT_TOKEN_TO_ID["=>"]


class DSLSyntaxError(ValueError):
    """Raised when a token stream cannot be parsed as a valid DSL definition or program."""


class UnknownEvaluation(Exception):
    """Raised when evaluation strictly depends on a missing function definition."""


class StepLimitExceeded(RuntimeError):
    """Raised when bounded interpretation exceeds the execution budget."""


# ---- AST nodes ----


@dataclass(frozen=True)
class VarExpr:
    name: str  # "X", "Y", "ARG0", "ARG1"


@dataclass(frozen=True)
class LitExpr:
    value: str  # domain literal symbol


@dataclass(frozen=True)
class CallExpr:
    fn_name: str
    args: Tuple["Expr", ...]


Expr = Union[VarExpr, LitExpr, CallExpr]


@dataclass(frozen=True)
class CaseBody:
    var_name: str  # "X" or "Y"
    cases: Tuple[Tuple[str, str], ...]  # ((match_lit, result_lit), ...)
    default_expr: Expr  # LitExpr or VarExpr


@dataclass(frozen=True)
class IfBody:
    lhs: Expr
    op: str  # "==" or "!="
    rhs: Expr
    then_expr: Expr
    else_expr: Expr


@dataclass(frozen=True)
class BinaryApiBody:
    tie_rule: str  # "TIE_ZERO" or "TIE_FIRST"
    tie_zero_val: Optional[str]  # set when tie_rule == "TIE_ZERO"
    case_body: CaseBody


Body = Union[CaseBody, IfBody, BinaryApiBody]


@dataclass(frozen=True)
class FuncDef:
    name: str
    params: Tuple[str, ...]  # ("X",) or ("X", "Y")
    body: Body
    cap_tag: Optional[str] = None
    arg_order: Optional[str] = None  # "KEEP_ARGS" or "SWAP_ARGS"

    def to_tokens(self) -> List[str]:
        """Serialize this function definition into canonical DSL tokens."""
        toks: List[str] = ["DEF", self.name, "("]
        for idx, p in enumerate(self.params):
            if idx > 0:
                toks.append(",")
            toks.append(p)
        toks.append(")")
        if self.cap_tag is not None:
            assert isinstance(self.body, BinaryApiBody)
            assert self.arg_order in ("KEEP_ARGS", "SWAP_ARGS")
            toks.extend(["[", "CAP", self.cap_tag, ",", self.arg_order, ","])
            if self.body.tie_rule == "TIE_ZERO":
                assert self.body.tie_zero_val is not None
                toks.extend(["TIE_ZERO", self.body.tie_zero_val])
            else:
                toks.append("TIE_FIRST")
            toks.append("]")
        toks.append(":")
        toks.extend(body_to_tokens(self.body))
        toks.append(";")
        return toks


def expr_to_tokens(expr: Expr) -> List[str]:
    if isinstance(expr, VarExpr):
        return [expr.name]
    if isinstance(expr, LitExpr):
        return [expr.value]
    toks = [expr.fn_name, "("]
    for idx, arg in enumerate(expr.args):
        if idx > 0:
            toks.append(",")
        toks.extend(expr_to_tokens(arg))
    toks.append(")")
    return toks


def _case_body_to_tokens(body: CaseBody) -> List[str]:
    toks = ["CASE"]
    for idx, (m_lit, r_lit) in enumerate(body.cases):
        if idx > 0:
            toks.append("|")
        toks.extend([body.var_name, "==", m_lit, "->", r_lit])
    if body.cases:
        toks.append("|")
    toks.extend(["DEFAULT", "->"])
    toks.extend(expr_to_tokens(body.default_expr))
    return toks


def body_to_tokens(body: Body) -> List[str]:
    if isinstance(body, CaseBody):
        return _case_body_to_tokens(body)
    if isinstance(body, IfBody):
        return (
            ["IF"]
            + expr_to_tokens(body.lhs)
            + [body.op]
            + expr_to_tokens(body.rhs)
            + ["THEN"]
            + expr_to_tokens(body.then_expr)
            + ["ELSE"]
            + expr_to_tokens(body.else_expr)
        )
    if isinstance(body, BinaryApiBody):
        tie_then = LitExpr(body.tie_zero_val) if body.tie_rule == "TIE_ZERO" else VarExpr("X")
        assert body.tie_zero_val is not None or body.tie_rule == "TIE_FIRST"
        return (
            ["IF", "X", "==", "Y", "THEN"]
            + expr_to_tokens(tie_then)
            + ["ELSE"]
            + _case_body_to_tokens(body.case_body)
        )
    raise TypeError(f"Unsupported body type: {type(body)}")


# ---- Recursive-descent parser ----


class _TokenCursor:
    def __init__(self, tokens: Sequence[str]):
        self.tokens = list(tokens)
        self.pos = 0

    def at_end(self) -> bool:
        return self.pos >= len(self.tokens)

    def peek(self, offset: int = 0) -> Optional[str]:
        idx = self.pos + offset
        if idx < 0 or idx >= len(self.tokens):
            return None
        return self.tokens[idx]

    def consume(self, expected: Optional[str] = None) -> str:
        if self.at_end():
            raise DSLSyntaxError(f"Unexpected end of tokens (expected {expected!r})")
        tok = self.tokens[self.pos]
        if expected is not None and tok != expected:
            raise DSLSyntaxError(f"Expected {expected!r}, got {tok!r} at pos {self.pos}")
        self.pos += 1
        return tok


def _is_domain_ident(tok: str) -> bool:
    return tok not in STRUCT_TOKEN_SET


def parse_expr(cursor: _TokenCursor, allowed_vars: Sequence[str]) -> Expr:
    tok = cursor.peek()
    if tok is None:
        raise DSLSyntaxError("Unexpected EOF while parsing expression")
    if tok in allowed_vars:
        cursor.consume()
        return VarExpr(tok)
    if not _is_domain_ident(tok):
        raise DSLSyntaxError(f"Unexpected structural token {tok!r} in expression")
    name = cursor.consume()
    if cursor.peek() == "(":
        cursor.consume("(")
        args: List[Expr] = [parse_expr(cursor, allowed_vars)]
        while cursor.peek() == ",":
            cursor.consume(",")
            args.append(parse_expr(cursor, allowed_vars))
        cursor.consume(")")
        return CallExpr(fn_name=name, args=tuple(args))
    return LitExpr(name)


def _parse_case_body(cursor: _TokenCursor, allowed_vars: Sequence[str]) -> CaseBody:
    cursor.consume("CASE")
    cases: List[Tuple[str, str]] = []
    var_name: Optional[str] = None
    while cursor.peek() != "DEFAULT":
        v = cursor.consume()
        if v not in allowed_vars:
            raise DSLSyntaxError(f"Invalid CASE variable {v!r}")
        if var_name is None:
            var_name = v
        elif v != var_name:
            raise DSLSyntaxError(f"Mixed CASE variables {var_name!r} and {v!r}")
        cursor.consume("==")
        match_lit = cursor.consume()
        if not _is_domain_ident(match_lit):
            raise DSLSyntaxError(f"Invalid CASE match literal {match_lit!r}")
        cursor.consume("->")
        res_lit = cursor.consume()
        if not _is_domain_ident(res_lit):
            raise DSLSyntaxError(f"Invalid CASE result literal {res_lit!r}")
        cases.append((match_lit, res_lit))
        if cursor.peek() == "|":
            cursor.consume("|")
        elif cursor.peek() != "DEFAULT":
            raise DSLSyntaxError(f"Expected '|' or 'DEFAULT', got {cursor.peek()!r}")
    cursor.consume("DEFAULT")
    cursor.consume("->")
    default_expr = parse_expr(cursor, allowed_vars)
    if isinstance(default_expr, CallExpr):
        raise DSLSyntaxError("CASE DEFAULT expression must be a variable or literal")
    if var_name is None:
        var_name = allowed_vars[0]
    return CaseBody(var_name=var_name, cases=tuple(cases), default_expr=default_expr)


def parse_func_def(cursor: _TokenCursor) -> FuncDef:
    cursor.consume("DEF")
    fn_name = cursor.consume()
    if not _is_domain_ident(fn_name):
        raise DSLSyntaxError(f"Invalid function name {fn_name!r}")
    cursor.consume("(")
    params: List[str] = [cursor.consume()]
    if params[0] != "X":
        raise DSLSyntaxError(f"First param must be 'X', got {params[0]!r}")
    if cursor.peek() == ",":
        cursor.consume(",")
        p2 = cursor.consume()
        if p2 != "Y":
            raise DSLSyntaxError(f"Second param must be 'Y', got {p2!r}")
        params.append(p2)
    cursor.consume(")")

    cap_tag: Optional[str] = None
    arg_order: Optional[str] = None
    tie_rule: Optional[str] = None
    tie_zero_val: Optional[str] = None

    if cursor.peek() == "[":
        cursor.consume("[")
        cursor.consume("CAP")
        cap_tag = cursor.consume()
        if not _is_domain_ident(cap_tag):
            raise DSLSyntaxError(f"Invalid cap tag {cap_tag!r}")
        cursor.consume(",")
        arg_order = cursor.consume()
        if arg_order not in ("KEEP_ARGS", "SWAP_ARGS"):
            raise DSLSyntaxError(f"Invalid arg order {arg_order!r}")
        cursor.consume(",")
        tie_rule = cursor.consume()
        if tie_rule == "TIE_ZERO":
            tie_zero_val = cursor.consume()
            if not _is_domain_ident(tie_zero_val):
                raise DSLSyntaxError(f"Invalid TIE_ZERO literal {tie_zero_val!r}")
        elif tie_rule != "TIE_FIRST":
            raise DSLSyntaxError(f"Invalid tie rule {tie_rule!r}")
        cursor.consume("]")

    cursor.consume(":")
    head = cursor.peek()
    if len(params) == 2:
        if tie_rule is None:
            raise DSLSyntaxError("Binary FuncDef requires metadata header [CAP ...]")
        cursor.consume("IF")
        cursor.consume("X")
        cursor.consume("==")
        cursor.consume("Y")
        cursor.consume("THEN")
        tie_expr = parse_expr(cursor, ("X", "Y"))
        if tie_rule == "TIE_ZERO" and tie_expr != LitExpr(tie_zero_val or ""):
            raise DSLSyntaxError("Binary TIE_ZERO branch mismatch")
        if tie_rule == "TIE_FIRST" and tie_expr != VarExpr("X"):
            raise DSLSyntaxError("Binary TIE_FIRST branch mismatch")
        cursor.consume("ELSE")
        case_body = _parse_case_body(cursor, ("X", "Y"))
        body: Body = BinaryApiBody(tie_rule=tie_rule, tie_zero_val=tie_zero_val, case_body=case_body)
    elif head == "CASE":
        body = _parse_case_body(cursor, ("X",))
    elif head == "IF":
        cursor.consume("IF")
        lhs = parse_expr(cursor, ("X",))
        op = cursor.consume()
        if op not in ("==", "!="):
            raise DSLSyntaxError(f"Expected '==' or '!=', got {op!r}")
        rhs = parse_expr(cursor, ("X",))
        cursor.consume("THEN")
        then_expr = parse_expr(cursor, ("X",))
        cursor.consume("ELSE")
        else_expr = parse_expr(cursor, ("X",))
        body = IfBody(lhs=lhs, op=op, rhs=rhs, then_expr=then_expr, else_expr=else_expr)
    else:
        raise DSLSyntaxError(f"Unexpected body start {head!r}")

    cursor.consume(";")
    return FuncDef(
        name=fn_name,
        params=tuple(params),
        body=body,
        cap_tag=cap_tag,
        arg_order=arg_order,
    )


def parse_docs(tokens: Sequence[str]) -> Dict[str, FuncDef]:
    """Parse a sequence of ``DEF ... ;`` definitions (optionally preceded by ``DOCS``)."""
    cursor = _TokenCursor(tokens)
    if cursor.peek() == "DOCS":
        cursor.consume("DOCS")
    docs: Dict[str, FuncDef] = {}
    while not cursor.at_end() and cursor.peek() == "DEF":
        fdef = parse_func_def(cursor)
        docs[fdef.name] = fdef
    if not cursor.at_end():
        raise DSLSyntaxError(f"Trailing tokens in DOCS: {cursor.tokens[cursor.pos:]!r}")
    return docs


# ---- Safe bounded evaluator ----


@dataclass
class _ExecCounter:
    steps: int = 0
    max_steps: int = 32

    def tick(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise StepLimitExceeded(f"Exceeded max execution steps ({self.max_steps})")


def _eval_case_body(body: CaseBody, env: Dict[str, str]) -> str:
    val = env[body.var_name]
    for match_lit, res_lit in body.cases:
        if val == match_lit:
            return res_lit
    if isinstance(body.default_expr, VarExpr):
        return env[body.default_expr.name]
    if isinstance(body.default_expr, LitExpr):
        return body.default_expr.value
    raise DSLSyntaxError("Unsupported default expr in CASE")


def _eval_expr(
    expr: Expr,
    docs: Dict[str, FuncDef],
    env: Dict[str, str],
    counter: _ExecCounter,
) -> str:
    counter.tick()
    if isinstance(expr, VarExpr):
        if expr.name not in env:
            raise DSLSyntaxError(f"Unbound variable {expr.name!r}")
        return env[expr.name]
    if isinstance(expr, LitExpr):
        return expr.value
    # CallExpr
    fn_def = docs.get(expr.fn_name)
    if fn_def is None:
        raise UnknownEvaluation(f"Missing definition for function {expr.fn_name!r}")
    if len(expr.args) != len(fn_def.params):
        raise DSLSyntaxError(
            f"Arity mismatch for {expr.fn_name!r}: expected {len(fn_def.params)}, got {len(expr.args)}"
        )
    arg_vals = [_eval_expr(a, docs, env, counter) for a in expr.args]
    local_env = dict(zip(fn_def.params, arg_vals))
    return _eval_body(fn_def.body, docs, local_env, counter)


def _eval_body(
    body: Body,
    docs: Dict[str, FuncDef],
    env: Dict[str, str],
    counter: _ExecCounter,
) -> str:
    counter.tick()
    if isinstance(body, CaseBody):
        return _eval_case_body(body, env)
    if isinstance(body, IfBody):
        lhs_val = _eval_expr(body.lhs, docs, env, counter)
        rhs_val = _eval_expr(body.rhs, docs, env, counter)
        cond = (lhs_val == rhs_val) if body.op == "==" else (lhs_val != rhs_val)
        branch = body.then_expr if cond else body.else_expr
        return _eval_expr(branch, docs, env, counter)
    if isinstance(body, BinaryApiBody):
        if env["X"] == env["Y"]:
            if body.tie_rule == "TIE_ZERO":
                assert body.tie_zero_val is not None
                return body.tie_zero_val
            return env["X"]
        return _eval_case_body(body.case_body, env)
    raise TypeError(f"Unknown body node: {type(body)}")


def evaluate_expr(
    expr: Expr,
    docs: Dict[str, FuncDef],
    env: Optional[Dict[str, str]] = None,
    max_steps: int = 32,
) -> str:
    """Safely evaluate ``expr`` under ``docs``, returning ``UNKNOWN`` if an executed branch lacks a definition."""
    counter = _ExecCounter(max_steps=max_steps)
    try:
        return _eval_expr(expr, docs, env or {}, counter)
    except UnknownEvaluation:
        return "UNKNOWN"


def evaluate_query_tokens(
    doc_tokens: Sequence[str],
    query_expr_tokens: Sequence[str],
    max_steps: int = 32,
) -> str:
    """Parse ``DOCS`` and ``EVAL_QUERY`` expression tokens and return the evaluated symbol or ``UNKNOWN``."""
    docs = parse_docs(doc_tokens)
    cursor = _TokenCursor(query_expr_tokens)
    expr = parse_expr(cursor, ())
    if not cursor.at_end():
        raise DSLSyntaxError(f"Trailing tokens in query expr: {cursor.tokens[cursor.pos:]!r}")
    return evaluate_expr(expr, docs, env={}, max_steps=max_steps)


# ---- SYNTH_TASK specification, gold synthesis, and hidden-test verifier ----


@dataclass(frozen=True)
class SynthSpec:
    docs: Dict[str, FuncDef]
    steps: Tuple[str, ...]  # 1 or 2 capability tags (STEP1, optional STEP2)
    test_inputs: Tuple[Tuple[str, str], ...]  # hidden test pairs (ARG0, ARG1)

    @property
    def cap_to_def(self) -> Dict[str, FuncDef]:
        return {
            fdef.cap_tag: fdef
            for fdef in self.docs.values()
            if fdef.cap_tag is not None and len(fdef.params) == 2
        }

    def gold_expr(self) -> Optional[Expr]:
        """Return the canonical gold CallExpr composition, or None if a required capability is missing."""
        cap_map = self.cap_to_def
        if any(cap not in cap_map for cap in self.steps):
            return None

        fn1 = cap_map[self.steps[0]]
        args1: Tuple[Expr, Expr] = (
            (VarExpr("ARG1"), VarExpr("ARG0"))
            if fn1.arg_order == "SWAP_ARGS"
            else (VarExpr("ARG0"), VarExpr("ARG1"))
        )
        expr: Expr = CallExpr(fn_name=fn1.name, args=args1)
        if len(self.steps) == 1:
            return expr

        fn2 = cap_map[self.steps[1]]
        args2: Tuple[Expr, Expr] = (
            (VarExpr("ARG1"), expr)
            if fn2.arg_order == "SWAP_ARGS"
            else (expr, VarExpr("ARG1"))
        )
        return CallExpr(fn_name=fn2.name, args=args2)

    def gold_tokens(self) -> List[str]:
        expr = self.gold_expr()
        if expr is None:
            return ["UNKNOWN", "EOS"]
        return ["RETURN"] + expr_to_tokens(expr) + ["EOS"]


@dataclass(frozen=True)
class SynthVerificationResult:
    all_tests_pass: bool
    passed_count: int
    total_count: int
    error_class: str  # "pass", "syntax_error", "unknown_fn", "wrong_arg_order", "wrong_composition", "wrong_abstention", "timeout"
    detail: str = ""


def parse_synth_prediction(pred_tokens: Sequence[str]) -> Optional[Expr]:
    """Parse ``RETURN <expr> [EOS]`` (returns None if model abstained with ``UNKNOWN``)."""
    toks = list(pred_tokens)
    while toks and toks[-1] in ("EOS", "PAD"):
        toks.pop()
    if toks == ["UNKNOWN"]:
        return None
    if not toks or toks[0] != "RETURN":
        raise DSLSyntaxError(f"Expected 'RETURN' or 'UNKNOWN', got {toks!r}")
    cursor = _TokenCursor(toks[1:])
    expr = parse_expr(cursor, ("ARG0", "ARG1"))
    if not cursor.at_end():
        raise DSLSyntaxError(f"Trailing tokens in prediction: {cursor.tokens[cursor.pos:]!r}")
    if not isinstance(expr, CallExpr):
        raise DSLSyntaxError("Prediction must be a function call expression")
    return expr


def _collect_called_fns(expr: Expr) -> List[str]:
    if not isinstance(expr, CallExpr):
        return []
    out = [expr.fn_name]
    for a in expr.args:
        out.extend(_collect_called_fns(a))
    return out


def verify_synth_prediction(
    pred_tokens: Sequence[str],
    spec: SynthSpec,
    max_steps: int = 32,
) -> SynthVerificationResult:
    """Strictly verify a predicted SYNTH program against hidden test pairs."""
    n_tests = len(spec.test_inputs)
    gold_expr = spec.gold_expr()

    try:
        pred_expr = parse_synth_prediction(pred_tokens)
    except DSLSyntaxError as exc:
        return SynthVerificationResult(False, 0, n_tests, "syntax_error", str(exc))

    # Abstention cases
    if gold_expr is None:
        if pred_expr is None:
            return SynthVerificationResult(True, n_tests, n_tests, "pass")
        return SynthVerificationResult(False, 0, n_tests, "wrong_abstention", "predicted code when capability missing")

    if pred_expr is None:
        return SynthVerificationResult(False, 0, n_tests, "wrong_abstention", "abstained when solvable")

    # Check function availability
    called_fns = _collect_called_fns(pred_expr)
    missing = [fn for fn in called_fns if fn not in spec.docs]
    if missing:
        return SynthVerificationResult(False, 0, n_tests, "unknown_fn", f"unknown functions: {missing}")

    # Run all hidden test pairs
    passed = 0
    for a0, a1 in spec.test_inputs:
        env = {"ARG0": a0, "ARG1": a1}
        try:
            gold_out = _eval_expr(gold_expr, spec.docs, env, _ExecCounter(max_steps=max_steps))
            pred_out = _eval_expr(pred_expr, spec.docs, env, _ExecCounter(max_steps=max_steps))
        except StepLimitExceeded as exc:
            return SynthVerificationResult(False, passed, n_tests, "timeout", str(exc))
        except UnknownEvaluation as exc:
            return SynthVerificationResult(False, passed, n_tests, "unknown_fn", str(exc))
        if pred_out == gold_out:
            passed += 1

    if passed == n_tests:
        return SynthVerificationResult(True, passed, n_tests, "pass")

    # Classify the semantic failure mode cleanly
    cap_map = spec.cap_to_def
    expected_fns = [cap_map[c].name for c in spec.steps]
    # Note: outer call comes first in preorder traversal for 2-step compositions
    expected_preorder = list(reversed(expected_fns))
    if called_fns == expected_preorder:
        err = "wrong_arg_order"
    else:
        err = "wrong_composition"
    return SynthVerificationResult(False, passed, n_tests, err)
