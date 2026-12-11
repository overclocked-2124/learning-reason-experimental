"""Verifiable program-invariant DSL, exact path-sensitive verifier, and 7-split benchmark.

Models four kernel/systems coding invariants motivated directly by the real
learnable failures observed in our Linux netdev and Java review audits:
  1. Resource ownership & cleanup (RESOURCE_LEAK, DOUBLE_FREE, CALLER_OWNED_CLOSE)
  2. Lock symmetry & IRQ context safety (LOCK_LEAK, DOUBLE_UNLOCK, IRQ_LOCK_MISMATCH)
  3. State mutation before fallible API calls (MUTATION_BEFORE_ERR)
  4. Tagged-union guard safety (UNGUARDED_UNION)

All verdicts are computed by an exact path-sensitive symbolic interpreter over
typed ASTs—no heuristics, no LLM labels, and 100% deterministic verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

# Closed-class structural vocabulary (IDs 0..3 match logic_core.dsl exactly).
INV_STRUCT_TOKENS: Tuple[str, ...] = (
    "PAD",                # 0
    "BOS",                # 1
    "EOS",                # 2
    "UNKNOWN",            # 3
    "DOCS",               # 4
    "CONTRACT",           # 5
    "OWNED_BY",           # 6
    "CALLEE",             # 7
    "CALLER",             # 8
    "API",                # 9
    "MAY_FAIL",           # 10
    "NOFAIL",             # 11
    "CONTEXT",            # 12
    "PROCESS",            # 13
    "IRQ_DISABLED",       # 14
    "LOCK_DECL",          # 15
    "STATE_DECL",         # 16
    "UNION_FIELD",        # 17
    "REQUIRES",           # 18
    "FUNC",               # 19
    "PARAM",              # 20
    "ACQUIRE",            # 21
    "RELEASE",            # 22
    "CALL",               # 23
    "IF",                 # 24
    "ERR",                # 25
    "ELSE",               # 26
    "GOTO",               # 27
    "LABEL",              # 28
    "LOCK",               # 29
    "LOCK_IRQ",           # 30
    "LOCK_IRQSAVE",       # 31
    "UNLOCK",             # 32
    "UNLOCK_IRQ",         # 33
    "UNLOCK_IRQSAVE",     # 34
    "MUTATE",             # 35
    "ROLLBACK",           # 36
    "TAG_IS",             # 37
    "READ_FIELD",         # 38
    "RETURN",             # 39
    "OK",                 # 40
    "{",                  # 41
    "}",                  # 42
    ";",                  # 43
    ":",                  # 44
    "=>",                 # 45
    "VIOLATED",           # 46
    "SATISFIED",          # 47
    "NONE",               # 48
    "MISSING_CONTRACT",   # 49
    "RESOURCE_LEAK",      # 50
    "DOUBLE_FREE",        # 51
    "CALLER_OWNED_CLOSE", # 52
    "LOCK_LEAK",          # 53
    "DOUBLE_UNLOCK",      # 54
    "IRQ_LOCK_MISMATCH",  # 55
    "MUTATION_BEFORE_ERR",# 56
    "UNGUARDED_UNION",    # 57
)

INV_STRUCT_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(INV_STRUCT_TOKENS)}
INV_NUM_STRUCT_TOKENS: int = len(INV_STRUCT_TOKENS)
INV_STRUCT_SET = frozenset(INV_STRUCT_TOKENS)

RULE_TO_FAMILY: Dict[str, str] = {
    "RESOURCE_LEAK": "RESOURCE",
    "DOUBLE_FREE": "RESOURCE",
    "CALLER_OWNED_CLOSE": "RESOURCE",
    "LOCK_LEAK": "LOCK",
    "DOUBLE_UNLOCK": "LOCK",
    "IRQ_LOCK_MISMATCH": "LOCK",
    "MUTATION_BEFORE_ERR": "MUTATION",
    "UNGUARDED_UNION": "UNION",
}


@dataclass(frozen=True)
class InvSymbolPool:
    name: str
    res: Tuple[str, ...]
    lk: Tuple[str, ...]
    st: Tuple[str, ...]
    fn: Tuple[str, ...]
    lbl: Tuple[str, ...]
    fld: Tuple[str, ...]
    tag: Tuple[str, ...]


INV_TRAIN_POOL = InvSymbolPool(
    name="train",
    res=tuple(f"res_{i:02d}" for i in range(24)),
    lk=tuple(f"lk_{i:02d}" for i in range(16)),
    st=tuple(f"st_{i:02d}" for i in range(16)),
    fn=tuple(f"fn_{i:02d}" for i in range(24)),
    lbl=tuple(f"lbl_{i:02d}" for i in range(8)),
    fld=tuple(f"fld_{i:02d}" for i in range(16)),
    tag=tuple(f"tag_{i:02d}" for i in range(16)),
)

INV_HABIT_RES: Tuple[str, ...] = tuple(f"hab_res_{i}" for i in range(4))
INV_HABIT_FN: Tuple[str, ...] = tuple(f"hab_fn_{i}" for i in range(4))
INV_HABIT_LK: Tuple[str, ...] = tuple(f"hab_lk_{i}" for i in range(4))
INV_HABIT_FLD: Tuple[str, ...] = tuple(f"hab_fld_{i}" for i in range(4))
INV_HABIT_TAG: Tuple[str, ...] = tuple(f"hab_tag_{i}" for i in range(4))

INV_OOD_POOL = InvSymbolPool(
    name="ood",
    res=tuple(f"ood_skb_{i:02d}" for i in range(24)),
    lk=tuple(f"ood_spin_{i:02d}" for i in range(16)),
    st=tuple(f"ood_mac_{i:02d}" for i in range(16)),
    fn=tuple(f"ood_hwfn_{i:02d}" for i in range(24)),
    lbl=tuple(f"ood_err_{i:02d}" for i in range(8)),
    fld=tuple(f"ood_ufld_{i:02d}" for i in range(16)),
    tag=tuple(f"ood_utag_{i:02d}" for i in range(16)),
)

ALL_INV_OPEN_TOKENS: Tuple[str, ...] = (
    INV_TRAIN_POOL.res
    + INV_TRAIN_POOL.lk
    + INV_TRAIN_POOL.st
    + INV_TRAIN_POOL.fn
    + INV_TRAIN_POOL.lbl
    + INV_TRAIN_POOL.fld
    + INV_TRAIN_POOL.tag
    + INV_HABIT_RES
    + INV_HABIT_FN
    + INV_HABIT_LK
    + INV_HABIT_FLD
    + INV_HABIT_TAG
    + INV_OOD_POOL.res
    + INV_OOD_POOL.lk
    + INV_OOD_POOL.st
    + INV_OOD_POOL.fn
    + INV_OOD_POOL.lbl
    + INV_OOD_POOL.fld
    + INV_OOD_POOL.tag
)

INV_VOCAB: Tuple[str, ...] = INV_STRUCT_TOKENS + ALL_INV_OPEN_TOKENS
INV_TOKEN_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(INV_VOCAB)}
INV_VOCAB_SIZE: int = len(INV_VOCAB)
INV_OOD_TOKEN_SET: FrozenSet[str] = frozenset(
    INV_OOD_POOL.res
    + INV_OOD_POOL.lk
    + INV_OOD_POOL.st
    + INV_OOD_POOL.fn
    + INV_OOD_POOL.lbl
    + INV_OOD_POOL.fld
    + INV_OOD_POOL.tag
)
INV_HABIT_TOKEN_SET: FrozenSet[str] = frozenset(
    INV_HABIT_RES + INV_HABIT_FN + INV_HABIT_LK + INV_HABIT_FLD + INV_HABIT_TAG
)


# ---- Contracts & AST Nodes ----


@dataclass(frozen=True)
class ContractDecl:
    kind: str  # "RESOURCE", "API", "CONTEXT", "LOCK_DECL", "STATE_DECL", "UNION_FIELD"
    arg0: str
    arg1: Optional[str] = None

    def to_tokens(self) -> List[str]:
        if self.kind == "RESOURCE":
            assert self.arg1 in ("CALLEE", "CALLER")
            return ["CONTRACT", self.arg0, "OWNED_BY", self.arg1, ";"]
        if self.kind == "API":
            assert self.arg1 in ("MAY_FAIL", "NOFAIL")
            return ["API", self.arg0, self.arg1, ";"]
        if self.kind == "CONTEXT":
            assert self.arg0 in ("PROCESS", "IRQ_DISABLED")
            return ["CONTEXT", self.arg0, ";"]
        if self.kind == "LOCK_DECL":
            return ["LOCK_DECL", self.arg0, ";"]
        if self.kind == "STATE_DECL":
            return ["STATE_DECL", self.arg0, ";"]
        if self.kind == "UNION_FIELD":
            assert self.arg1 is not None
            return ["UNION_FIELD", self.arg0, "REQUIRES", self.arg1, ";"]
        raise ValueError(f"Unknown contract kind: {self.kind}")


@dataclass(frozen=True)
class Stmt:
    pass


@dataclass(frozen=True)
class ParamStmt(Stmt):
    res: str


@dataclass(frozen=True)
class AcquireStmt(Stmt):
    res: str


@dataclass(frozen=True)
class ReleaseStmt(Stmt):
    res: str


@dataclass(frozen=True)
class CallStmt(Stmt):
    fn: str


@dataclass(frozen=True)
class IfErrStmt(Stmt):
    body: Tuple[Stmt, ...]
    else_body: Tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class GotoStmt(Stmt):
    label: str


@dataclass(frozen=True)
class LabelStmt(Stmt):
    label: str


@dataclass(frozen=True)
class LockStmt(Stmt):
    lk: str
    kind: str  # "LOCK", "LOCK_IRQ", "LOCK_IRQSAVE"


@dataclass(frozen=True)
class UnlockStmt(Stmt):
    lk: str
    kind: str  # "UNLOCK", "UNLOCK_IRQ", "UNLOCK_IRQSAVE"


@dataclass(frozen=True)
class MutateStmt(Stmt):
    st: str


@dataclass(frozen=True)
class RollbackStmt(Stmt):
    st: str


@dataclass(frozen=True)
class IfTagStmt(Stmt):
    tag: str
    then_body: Tuple[Stmt, ...]
    else_body: Tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class ReadFieldStmt(Stmt):
    fld: str


@dataclass(frozen=True)
class ReturnStmt(Stmt):
    status: str  # "OK" or "ERR"


def stmts_to_tokens(stmts: Sequence[Stmt]) -> List[str]:
    out: List[str] = []
    for st in stmts:
        if isinstance(st, ParamStmt):
            out.extend(["PARAM", st.res, ";"])
        elif isinstance(st, AcquireStmt):
            out.extend(["ACQUIRE", st.res, ";"])
        elif isinstance(st, ReleaseStmt):
            out.extend(["RELEASE", st.res, ";"])
        elif isinstance(st, CallStmt):
            out.extend(["CALL", st.fn, ";"])
        elif isinstance(st, IfErrStmt):
            out.extend(["IF", "ERR", "{"] + stmts_to_tokens(st.body) + ["}"])
            if st.else_body:
                out.extend(["ELSE", "{"] + stmts_to_tokens(st.else_body) + ["}"])
        elif isinstance(st, GotoStmt):
            out.extend(["GOTO", st.label, ";"])
        elif isinstance(st, LabelStmt):
            out.extend(["LABEL", st.label, ":"])
        elif isinstance(st, LockStmt):
            out.extend([st.kind, st.lk, ";"])
        elif isinstance(st, UnlockStmt):
            out.extend([st.kind, st.lk, ";"])
        elif isinstance(st, MutateStmt):
            out.extend(["MUTATE", st.st, ";"])
        elif isinstance(st, RollbackStmt):
            out.extend(["ROLLBACK", st.st, ";"])
        elif isinstance(st, IfTagStmt):
            out.extend(["IF", "TAG_IS", st.tag, "{"] + stmts_to_tokens(st.then_body) + ["}"])
            if st.else_body:
                out.extend(["ELSE", "{"] + stmts_to_tokens(st.else_body) + ["}"])
        elif isinstance(st, ReadFieldStmt):
            out.extend(["READ_FIELD", st.fld, ";"])
        elif isinstance(st, ReturnStmt):
            out.extend(["RETURN", st.status, ";"])
        else:
            raise TypeError(f"Unsupported stmt: {st}")
    return out


@dataclass(frozen=True)
class InvariantProgram:
    docs: Tuple[ContractDecl, ...]
    body: Tuple[Stmt, ...]

    def to_prompt_tokens(self) -> Tuple[str, ...]:
        toks: List[str] = ["BOS", "DOCS"]
        for d in self.docs:
            toks.extend(d.to_tokens())
        toks.extend(["FUNC", "{"])
        toks.extend(stmts_to_tokens(self.body))
        toks.extend(["}", "=>"])
        return tuple(toks)


# ---- Exact Path-Sensitive Symbolic Verifier ----


@dataclass(frozen=True)
class VerificationResult:
    verdict: str  # "VIOLATED", "SATISFIED", "UNKNOWN"
    rule_kind: str
    culprit: str
    all_violations: Tuple[Tuple[str, str], ...]
    missing_contracts: Tuple[str, ...]

    def to_target_tokens(self) -> Tuple[str, str, str, str]:
        return (self.verdict, self.rule_kind, self.culprit, "EOS")


def _extract_doc_maps(docs: Sequence[ContractDecl]):
    res_owners: Dict[str, str] = {}
    api_fail: Dict[str, str] = {}
    context: Optional[str] = None
    union_reqs: Dict[str, str] = {}
    for d in docs:
        if d.kind == "RESOURCE":
            assert d.arg1 is not None
            res_owners[d.arg0] = d.arg1
        elif d.kind == "API":
            assert d.arg1 is not None
            api_fail[d.arg0] = d.arg1
        elif d.kind == "CONTEXT":
            context = d.arg0
        elif d.kind == "UNION_FIELD":
            assert d.arg1 is not None
            union_reqs[d.arg0] = d.arg1
    return res_owners, api_fail, context, union_reqs


def _collect_stmts_symbols(stmts: Sequence[Stmt], out: Dict[str, Set[str]]) -> None:
    for st in stmts:
        if isinstance(st, (ParamStmt, AcquireStmt, ReleaseStmt)):
            out["res"].add(st.res)
        elif isinstance(st, CallStmt):
            out["fn"].add(st.fn)
        elif isinstance(st, LockStmt):
            out["lk"].add(st.lk)
            if st.kind == "LOCK_IRQ":
                out["lk_irq"].add(st.lk)
        elif isinstance(st, UnlockStmt):
            out["lk"].add(st.lk)
        elif isinstance(st, (MutateStmt, RollbackStmt)):
            out["st"].add(st.st)
        elif isinstance(st, ReadFieldStmt):
            out["fld"].add(st.fld)
        elif isinstance(st, IfTagStmt):
            out["tag"].add(st.tag)
            _collect_stmts_symbols(st.then_body, out)
            _collect_stmts_symbols(st.else_body, out)
        elif isinstance(st, IfErrStmt):
            _collect_stmts_symbols(st.body, out)
            _collect_stmts_symbols(st.else_body, out)


def _simulate_concrete(
    body: Sequence[Stmt],
    res_owners: Dict[str, str],
    api_fail: Dict[str, str],
    context: Optional[str],
    union_reqs: Dict[str, str],
) -> Tuple[Set[Tuple[str, str]], Set[str]]:
    """Enumerate all feasible paths given concrete contract maps (no missing keys on executed ops)."""
    top_labels: Dict[str, int] = {}
    for idx, st in enumerate(body):
        if isinstance(st, LabelStmt):
            top_labels[st.label] = idx

    violations: Set[Tuple[str, str]] = set()
    missing_used: Set[str] = set()

    @dataclass(frozen=True)
    class ExecState:
        res_state: Tuple[Tuple[str, str], ...]     # live / freed
        locks: Tuple[Tuple[str, str], ...]         # held kind ("STD"/"IRQ"/"IRQSAVE")
        mutated: Tuple[str, ...]                   # currently mutated unrolled-back states
        err_mutated: Tuple[str, ...]               # mutated states that survived an error branch
        proven_tags: Tuple[str, ...]
        last_call: Optional[str]
        in_err_ctx: bool

    def get_d(pairs: Tuple[Tuple[str, str], ...]) -> Dict[str, str]:
        return dict(pairs)

    def set_d(d: Dict[str, str]) -> Tuple[Tuple[str, str], ...]:
        return tuple(sorted(d.items()))

    def check_return(state: ExecState, status: str) -> None:
        for r, rstate in state.res_state:
            if rstate == "live" and res_owners.get(r) == "CALLEE":
                violations.add(("RESOURCE_LEAK", r))
        for lk, _ in state.locks:
            violations.add(("LOCK_LEAK", lk))
        if status == "ERR":
            for s in state.err_mutated:
                violations.add(("MUTATION_BEFORE_ERR", s))

    def run_seq(
        seq: Sequence[Stmt],
        idx: int,
        state: ExecState,
        is_top: bool,
        steps: int,
    ) -> None:
        if steps > 120:
            raise RuntimeError("Execution step limit exceeded (cycle in GOTO?)")
        if idx >= len(seq):
            check_return(state, "OK")
            return

        st = seq[idx]
        if isinstance(st, LabelStmt):
            run_seq(seq, idx + 1, state, is_top, steps + 1)
            return

        if isinstance(st, GotoStmt):
            if st.label not in top_labels:
                raise ValueError(f"Unknown GOTO label {st.label!r}")
            tgt = top_labels[st.label]
            if is_top and tgt <= idx:
                raise ValueError(f"Backward GOTO to {st.label!r} is disallowed")
            run_seq(body, tgt, state, True, steps + 1)
            return

        if isinstance(st, ReturnStmt):
            check_return(state, st.status)
            return

        if isinstance(st, ParamStmt):
            if st.res not in res_owners:
                missing_used.add(st.res)
                return
            rd = get_d(state.res_state)
            rd[st.res] = "live"
            ns = ExecState(set_d(rd), state.locks, state.mutated, state.err_mutated, state.proven_tags, None, state.in_err_ctx)
            run_seq(seq, idx + 1, ns, is_top, steps + 1)
            return

        if isinstance(st, AcquireStmt):
            if st.res not in res_owners:
                missing_used.add(st.res)
                return
            rd = get_d(state.res_state)
            rd[st.res] = "live"
            ns = ExecState(set_d(rd), state.locks, state.mutated, state.err_mutated, state.proven_tags, None, state.in_err_ctx)
            run_seq(seq, idx + 1, ns, is_top, steps + 1)
            return

        if isinstance(st, ReleaseStmt):
            if st.res not in res_owners:
                missing_used.add(st.res)
                return
            rd = get_d(state.res_state)
            owner = res_owners[st.res]
            if owner == "CALLER":
                violations.add(("CALLER_OWNED_CLOSE", st.res))
            elif rd.get(st.res) != "live":
                violations.add(("DOUBLE_FREE", st.res))
            else:
                rd[st.res] = "freed"
            ns = ExecState(set_d(rd), state.locks, state.mutated, state.err_mutated, state.proven_tags, None, state.in_err_ctx)
            run_seq(seq, idx + 1, ns, is_top, steps + 1)
            return

        if isinstance(st, CallStmt):
            if st.fn not in api_fail:
                missing_used.add(st.fn)
                return
            # Check if next statement is IfErrStmt; if not and MAY_FAIL with mutated state, flag on implicit err
            has_next_if_err = (idx + 1 < len(seq)) and isinstance(seq[idx + 1], IfErrStmt)
            if not has_next_if_err and api_fail[st.fn] == "MAY_FAIL":
                for s in state.mutated:
                    violations.add(("MUTATION_BEFORE_ERR", s))
            ns = ExecState(state.res_state, state.locks, state.mutated, state.err_mutated, state.proven_tags, st.fn, state.in_err_ctx)
            run_seq(seq, idx + 1, ns, is_top, steps + 1)
            return

        if isinstance(st, IfErrStmt):
            if state.last_call is None:
                raise ValueError("IF ERR must follow CALL")
            fail_mode = api_fail[state.last_call]
            if fail_mode == "MAY_FAIL":
                # Branch 1: error occurred
                err_mut = tuple(sorted(set(state.err_mutated) | set(state.mutated)))
                es_err = ExecState(
                    state.res_state, state.locks, state.mutated, err_mut, state.proven_tags, None, True
                )
                # Execute err body then fall through to rest if no goto/return inside
                exited = _contains_terminator(st.body)
                if exited:
                    run_seq(st.body, 0, es_err, False, steps + 1)
                else:
                    # Inline err body followed by rest of seq
                    tail = tuple(st.body) + tuple(seq[idx + 1 :])
                    run_seq(tail, 0, es_err, is_top and False, steps + 1)

                # Branch 2: call succeeded
                es_ok = ExecState(
                    state.res_state, state.locks, state.mutated, state.err_mutated, state.proven_tags, None, state.in_err_ctx
                )
                if st.else_body:
                    tail_ok = tuple(st.else_body) + (
                        () if _contains_terminator(st.else_body) else tuple(seq[idx + 1 :])
                    )
                    run_seq(tail_ok, 0, es_ok, False, steps + 1)
                else:
                    run_seq(seq, idx + 1, es_ok, is_top, steps + 1)
            else:
                # NOFAIL: error branch is unreachable!
                es_ok = ExecState(
                    state.res_state, state.locks, state.mutated, state.err_mutated, state.proven_tags, None, state.in_err_ctx
                )
                if st.else_body:
                    tail_ok = tuple(st.else_body) + (
                        () if _contains_terminator(st.else_body) else tuple(seq[idx + 1 :])
                    )
                    run_seq(tail_ok, 0, es_ok, False, steps + 1)
                else:
                    run_seq(seq, idx + 1, es_ok, is_top, steps + 1)
            return

        if isinstance(st, LockStmt):
            ld = get_d(state.locks)
            if st.kind == "LOCK_IRQ":
                if context is None:
                    missing_used.add(st.lk)
                    return
                if context == "IRQ_DISABLED":
                    violations.add(("IRQ_LOCK_MISMATCH", st.lk))
            kind_norm = {"LOCK": "STD", "LOCK_IRQ": "IRQ", "LOCK_IRQSAVE": "IRQSAVE"}[st.kind]
            if st.lk in ld:
                violations.add(("LOCK_LEAK", st.lk))
            ld[st.lk] = kind_norm
            ns = ExecState(state.res_state, set_d(ld), state.mutated, state.err_mutated, state.proven_tags, None, state.in_err_ctx)
            run_seq(seq, idx + 1, ns, is_top, steps + 1)
            return

        if isinstance(st, UnlockStmt):
            ld = get_d(state.locks)
            expected = {"UNLOCK": "STD", "UNLOCK_IRQ": "IRQ", "UNLOCK_IRQSAVE": "IRQSAVE"}[st.kind]
            if st.lk not in ld or ld[st.lk] != expected:
                violations.add(("DOUBLE_UNLOCK", st.lk))
            else:
                del ld[st.lk]
            ns = ExecState(state.res_state, set_d(ld), state.mutated, state.err_mutated, state.proven_tags, None, state.in_err_ctx)
            run_seq(seq, idx + 1, ns, is_top, steps + 1)
            return

        if isinstance(st, MutateStmt):
            mut = tuple(sorted(set(state.mutated) | {st.st}))
            ns = ExecState(state.res_state, state.locks, mut, state.err_mutated, state.proven_tags, None, state.in_err_ctx)
            run_seq(seq, idx + 1, ns, is_top, steps + 1)
            return

        if isinstance(st, RollbackStmt):
            mut = tuple(s for s in state.mutated if s != st.st)
            err_mut = tuple(s for s in state.err_mutated if s != st.st)
            ns = ExecState(state.res_state, state.locks, mut, err_mut, state.proven_tags, None, state.in_err_ctx)
            run_seq(seq, idx + 1, ns, is_top, steps + 1)
            return

        if isinstance(st, IfTagStmt):
            # Branch 1: tag holds
            tags_yes = tuple(sorted(set(state.proven_tags) | {st.tag}))
            es_yes = ExecState(state.res_state, state.locks, state.mutated, state.err_mutated, tags_yes, None, state.in_err_ctx)
            if _contains_terminator(st.then_body):
                run_seq(st.then_body, 0, es_yes, False, steps + 1)
            else:
                run_seq(tuple(st.then_body) + tuple(seq[idx + 1 :]), 0, es_yes, False, steps + 1)

            # Branch 2: tag does NOT hold
            es_no = ExecState(state.res_state, state.locks, state.mutated, state.err_mutated, state.proven_tags, None, state.in_err_ctx)
            if st.else_body:
                if _contains_terminator(st.else_body):
                    run_seq(st.else_body, 0, es_no, False, steps + 1)
                else:
                    run_seq(tuple(st.else_body) + tuple(seq[idx + 1 :]), 0, es_no, False, steps + 1)
            else:
                run_seq(seq, idx + 1, es_no, is_top, steps + 1)
            return

        if isinstance(st, ReadFieldStmt):
            if st.fld not in union_reqs:
                missing_used.add(st.fld)
                return
            req_tag = union_reqs[st.fld]
            if req_tag != "__NONE__" and req_tag not in state.proven_tags:
                violations.add(("UNGUARDED_UNION", st.fld))
            ns = ExecState(state.res_state, state.locks, state.mutated, state.err_mutated, state.proven_tags, None, state.in_err_ctx)
            run_seq(seq, idx + 1, ns, is_top, steps + 1)
            return

        raise TypeError(f"Unhandled stmt {st}")

    init = ExecState((), (), (), (), (), None, False)
    run_seq(body, 0, init, True, 0)
    return violations, missing_used


def _contains_terminator(stmts: Sequence[Stmt]) -> bool:
    if not stmts:
        return False
    last = stmts[-1]
    return isinstance(last, (ReturnStmt, GotoStmt))


def verify_program(prog: InvariantProgram) -> VerificationResult:
    """Exact path-sensitive symbolic verifier supporting partial-knowledge deduction."""
    res_owners, api_fail, context, union_reqs = _extract_doc_maps(prog.docs)
    syms: Dict[str, Set[str]] = {"res": set(), "fn": set(), "lk": set(), "lk_irq": set(), "st": set(), "fld": set(), "tag": set()}
    _collect_stmts_symbols(prog.body, syms)

    # First run concrete simulation; track which missing contracts are encountered on executed paths
    violations, missing_hit = _simulate_concrete(prog.body, res_owners, api_fail, context, union_reqs)

    if violations and not missing_hit:
        v_sorted = tuple(sorted(violations))
        rk, culp = v_sorted[0]
        return VerificationResult("VIOLATED", rk, culp, v_sorted, ())

    if not missing_hit:
        return VerificationResult("SATISFIED", "NONE", "NONE", (), ())

    # Counterfactual check on executed missing symbols:
    # A missing symbol is only truly underdetermined if varying its contract changes the outcome!
    undetermined_syms: List[str] = []
    definite_violations: Optional[Set[Tuple[str, str]]] = None

    # Handle up to 1 missing contract symbol cleanly (or general small set)
    miss_list = sorted(missing_hit)
    for m_sym in miss_list:
        outcomes: List[Tuple[str, Tuple[Tuple[str, str], ...]]] = []
        # Enumerate possible meanings for m_sym while fixing any other missing symbols conservatively
        candidates: List[Tuple[dict, dict, Optional[str], dict]] = []
        if m_sym in syms["res"] and m_sym not in res_owners:
            for owner in ("CALLEE", "CALLER"):
                ro = dict(res_owners)
                ro[m_sym] = owner
                candidates.append((ro, api_fail, context, union_reqs))
        elif m_sym in syms["fn"] and m_sym not in api_fail:
            for mode in ("MAY_FAIL", "NOFAIL"):
                af = dict(api_fail)
                af[m_sym] = mode
                candidates.append((res_owners, af, context, union_reqs))
        elif m_sym in syms["lk_irq"] and context is None:
            for ctx in ("PROCESS", "IRQ_DISABLED"):
                candidates.append((res_owners, api_fail, ctx, union_reqs))
        elif m_sym in syms["fld"] and m_sym not in union_reqs:
            # Either requires an unknown tag (violates if unguarded) or no guard needed ("__NONE__")
            ur1 = dict(union_reqs)
            ur1[m_sym] = "__UNSEEN_TAG__"
            ur2 = dict(union_reqs)
            ur2[m_sym] = "__NONE__"
            candidates.append((res_owners, api_fail, context, ur1))
            candidates.append((res_owners, api_fail, context, ur2))

        for ro, af, ctx, ur in candidates:
            v_c, miss_c = _simulate_concrete(prog.body, ro, af, ctx, ur)
            if miss_c:
                outcomes.append(("UNKNOWN", tuple(sorted(v_c))))
            elif v_c:
                outcomes.append(("VIOLATED", tuple(sorted(v_c))))
            else:
                outcomes.append(("SATISFIED", ()))

        if outcomes and len(set(outcomes)) == 1 and outcomes[0][0] != "UNKNOWN":
            # Invariant to how missing symbol is defined -> deductive short-circuit!
            if outcomes[0][0] == "VIOLATED":
                definite_violations = set(outcomes[0][1])
        else:
            undetermined_syms.append(m_sym)

    if definite_violations:
        v_sorted = tuple(sorted(definite_violations))
        rk, culp = v_sorted[0]
        return VerificationResult("VIOLATED", rk, culp, v_sorted, ())

    if not undetermined_syms:
        return VerificationResult("SATISFIED", "NONE", "NONE", (), ())

    u_sorted = tuple(sorted(undetermined_syms))
    return VerificationResult("UNKNOWN", "MISSING_CONTRACT", u_sorted[0], (), u_sorted)


# ---- Example Representation ----


@dataclass(frozen=True)
class InvariantExample:
    example_id: str
    split: str
    family: str       # "RESOURCE", "LOCK", "MUTATION", "UNION"
    depth: int
    prompt_tokens: Tuple[str, ...]
    target_tokens: Tuple[str, str, str, str]
    pair_id: Optional[str] = None
    prior_verdict: Optional[str] = None
    is_short_circuit: bool = False

    @property
    def full_tokens(self) -> Tuple[str, ...]:
        return self.prompt_tokens + self.target_tokens

    def encode_full(self) -> List[int]:
        return [INV_TOKEN_TO_ID[t] for t in self.full_tokens]

    def encode_prompt(self) -> List[int]:
        return [INV_TOKEN_TO_ID[t] for t in self.prompt_tokens]


# ---- Contrastive Program Builders per Family ----


def _shuffled_docs(rng: random.Random, needed: Sequence[ContractDecl], pool: InvSymbolPool, n_dist: int = 2) -> Tuple[ContractDecl, ...]:
    used_syms = {d.arg0 for d in needed}
    dist: List[ContractDecl] = []
    avail_res = [r for r in pool.res if r not in used_syms]
    avail_fn = [f for f in pool.fn if f not in used_syms]
    avail_lk = [l for l in pool.lk if l not in used_syms]
    avail_fld = [f for f in pool.fld if f not in used_syms]
    for _ in range(n_dist):
        choice = rng.randrange(4)
        if choice == 0 and avail_res:
            r = avail_res.pop(rng.randrange(len(avail_res)))
            dist.append(ContractDecl("RESOURCE", r, rng.choice(["CALLEE", "CALLER"])))
        elif choice == 1 and avail_fn:
            f = avail_fn.pop(rng.randrange(len(avail_fn)))
            dist.append(ContractDecl("API", f, rng.choice(["MAY_FAIL", "NOFAIL"])))
        elif choice == 2 and avail_lk:
            l = avail_lk.pop(rng.randrange(len(avail_lk)))
            dist.append(ContractDecl("LOCK_DECL", l))
        elif avail_fld:
            fl = avail_fld.pop(rng.randrange(len(avail_fld)))
            tg = rng.choice(pool.tag)
            dist.append(ContractDecl("UNION_FIELD", fl, tg))
    all_d = list(needed) + dist
    rng.shuffle(all_d)
    return tuple(all_d)


def _build_resource_pair(
    rng: random.Random,
    pool: InvSymbolPool,
    depth: int,
    use_habit: bool = False,
    counterfactual_habit: bool = False,
    for_contract_flip: bool = False,
) -> Tuple[InvariantProgram, InvariantProgram]:
    """Return (violated_or_a, satisfied_or_b) program pair in RESOURCE family."""
    n_res = 1 if depth <= 1 else (2 if depth == 2 else 3)
    res_list = rng.sample(pool.res, k=n_res)
    fn_list = rng.sample(pool.fn, k=max(1, depth))
    lbls = rng.sample(pool.lbl, k=max(2, n_res))

    if use_habit:
        res_list[0] = rng.choice(INV_HABIT_RES)
        fn_list[0] = rng.choice(INV_HABIT_FN)

    if for_contract_flip:
        # Identical code body: PARAM r0 ; RELEASE r0 ; CALL fn0 ; RETURN OK ;
        # Flipped contract: r0 OWNED_BY CALLER (violates CALLER_OWNED_CLOSE) vs CALLEE (satisfied)
        r0 = res_list[0]
        f0 = fn_list[0]
        body: List[Stmt] = [ParamStmt(r0), ReleaseStmt(r0), CallStmt(f0), ReturnStmt("OK")]
        if depth >= 2:
            r1 = res_list[1] if len(res_list) > 1 else rng.choice([x for x in pool.res if x != r0])
            body = [
                ParamStmt(r0),
                AcquireStmt(r1),
                CallStmt(f0),
                IfErrStmt((ReleaseStmt(r1), ReturnStmt("ERR"))),
                ReleaseStmt(r0),
                ReleaseStmt(r1),
                ReturnStmt("OK"),
            ]
            d_extra = [ContractDecl("RESOURCE", r1, "CALLEE"), ContractDecl("API", f0, "MAY_FAIL")]
        else:
            d_extra = [ContractDecl("API", f0, "NOFAIL")]
        docs_v = _shuffled_docs(rng, [ContractDecl("RESOURCE", r0, "CALLER")] + d_extra, pool, n_dist=2)
        docs_s = _shuffled_docs(rng, [ContractDecl("RESOURCE", r0, "CALLEE")] + d_extra, pool, n_dist=2)
        return InvariantProgram(docs_v, tuple(body)), InvariantProgram(docs_s, tuple(body))

    if counterfactual_habit:
        # Train habit: hab_res is CALLEE, hab_fn is MAY_FAIL.
        # Flip one in DOCS so truth contradicts train habit!
        r0 = res_list[0]
        f0 = fn_list[0]
        if rng.random() < 0.5:
            # Flip hab_res -> CALLER on code that releases r0 (habit thinks CALLEE -> SATISFIED; truth -> VIOLATED)
            body = (ParamStmt(r0), ReleaseStmt(r0), ReturnStmt("OK"))
            docs = _shuffled_docs(rng, [ContractDecl("RESOURCE", r0, "CALLER")], pool, n_dist=2)
            p_habit = InvariantProgram(
                tuple(ContractDecl("RESOURCE", r0, "CALLEE") if d.arg0 == r0 else d for d in docs), body
            )
            return InvariantProgram(docs, body), p_habit
        else:
            # Flip hab_fn -> NOFAIL on code that leaves r0 open inside IF ERR
            # (habit thinks MAY_FAIL -> RESOURCE_LEAK; truth -> SATISFIED because IF ERR is dead!)
            r_clean = rng.choice([r for r in pool.res if r != r0])
            body = (
                AcquireStmt(r_clean),
                CallStmt(f0),
                IfErrStmt((ReturnStmt("ERR"),)),
                ReleaseStmt(r_clean),
                ReturnStmt("OK"),
            )
            docs = _shuffled_docs(
                rng,
                [ContractDecl("RESOURCE", r_clean, "CALLEE"), ContractDecl("API", f0, "NOFAIL")],
                pool,
                n_dist=2,
            )
            p_habit = InvariantProgram(
                tuple(ContractDecl("API", f0, "MAY_FAIL") if d.arg0 == f0 else d for d in docs), body
            )
            return InvariantProgram(docs, body), p_habit

    # Normal code-contrast pair (minimal semantic difference between violated & satisfied)
    sub_choices = ["leak_err", "double_free"] if use_habit else ["leak_err", "double_free", "caller_close"]
    sub_kind = rng.choice(sub_choices)
    use_goto = (depth >= 2) or (rng.random() < 0.45)

    if sub_kind == "caller_close":
        r0 = res_list[0]
        f0 = fn_list[0]
        docs = _shuffled_docs(
            rng, [ContractDecl("RESOURCE", r0, "CALLER"), ContractDecl("API", f0, "NOFAIL")], pool, n_dist=2
        )
        prog_v = InvariantProgram(docs, (ParamStmt(r0), CallStmt(f0), ReleaseStmt(r0), ReturnStmt("OK")))
        prog_s = InvariantProgram(docs, (ParamStmt(r0), CallStmt(f0), ReturnStmt("OK")))
        return prog_v, prog_s

    if sub_kind == "double_free":
        r0 = res_list[0]
        f0 = fn_list[0]
        docs = _shuffled_docs(
            rng, [ContractDecl("RESOURCE", r0, "CALLEE"), ContractDecl("API", f0, "MAY_FAIL")], pool, n_dist=2
        )
        if use_goto:
            l_err = lbls[0]
            prog_v = InvariantProgram(
                docs,
                (
                    AcquireStmt(r0),
                    CallStmt(f0),
                    IfErrStmt((ReleaseStmt(r0), GotoStmt(l_err))),
                    ReleaseStmt(r0),
                    ReturnStmt("OK"),
                    LabelStmt(l_err),
                    ReleaseStmt(r0),
                    ReturnStmt("ERR"),
                ),
            )
            prog_s = InvariantProgram(
                docs,
                (
                    AcquireStmt(r0),
                    CallStmt(f0),
                    IfErrStmt((GotoStmt(l_err),)),
                    ReleaseStmt(r0),
                    ReturnStmt("OK"),
                    LabelStmt(l_err),
                    ReleaseStmt(r0),
                    ReturnStmt("ERR"),
                ),
            )
        else:
            prog_v = InvariantProgram(
                docs,
                (
                    AcquireStmt(r0),
                    ReleaseStmt(r0),
                    ReleaseStmt(r0),
                    ReturnStmt("OK"),
                ),
            )
            prog_s = InvariantProgram(
                docs,
                (
                    AcquireStmt(r0),
                    CallStmt(f0),
                    IfErrStmt((ReleaseStmt(r0), ReturnStmt("ERR"))),
                    ReleaseStmt(r0),
                    ReturnStmt("OK"),
                ),
            )
        return prog_v, prog_s

    # sub_kind == "leak_err" across depth 1..4 resources & branches
    needed = [ContractDecl("RESOURCE", r, "CALLEE") for r in res_list] + [
        ContractDecl("API", f, "MAY_FAIL") for f in fn_list
    ]
    docs = _shuffled_docs(rng, needed, pool, n_dist=2)

    if n_res == 1:
        r0, f0 = res_list[0], fn_list[0]
        if use_goto:
            l0 = lbls[0]
            prog_v = InvariantProgram(
                docs,
                (
                    AcquireStmt(r0),
                    CallStmt(f0),
                    IfErrStmt((ReturnStmt("ERR"),)),
                    ReleaseStmt(r0),
                    ReturnStmt("OK"),
                    LabelStmt(l0),
                    ReleaseStmt(r0),
                    ReturnStmt("ERR"),
                ),
            )
            prog_s = InvariantProgram(
                docs,
                (
                    AcquireStmt(r0),
                    CallStmt(f0),
                    IfErrStmt((GotoStmt(l0),)),
                    ReleaseStmt(r0),
                    ReturnStmt("OK"),
                    LabelStmt(l0),
                    ReleaseStmt(r0),
                    ReturnStmt("ERR"),
                ),
            )
        else:
            prog_v = InvariantProgram(
                docs,
                (AcquireStmt(r0), CallStmt(f0), IfErrStmt((ReturnStmt("ERR"),)), ReleaseStmt(r0), ReturnStmt("OK")),
            )
            prog_s = InvariantProgram(
                docs,
                (
                    AcquireStmt(r0),
                    CallStmt(f0),
                    IfErrStmt((ReleaseStmt(r0), ReturnStmt("ERR"))),
                    ReleaseStmt(r0),
                    ReturnStmt("OK"),
                ),
            )
        return prog_v, prog_s

    # Multi-resource goto ladder (depth 2..4): exactly ONE resource leaks on one error branch in prog_v
    leak_idx = rng.randrange(n_res)
    stmts_v: List[Stmt] = []
    stmts_s: List[Stmt] = []
    for k in range(n_res):
        rk, fk = res_list[k], fn_list[k % len(fn_list)]
        stmts_v.append(AcquireStmt(rk))
        stmts_s.append(AcquireStmt(rk))
        stmts_v.append(CallStmt(fk))
        stmts_s.append(CallStmt(fk))
        if k == 0:
            err_s = (ReleaseStmt(rk), ReturnStmt("ERR"))
            stmts_s.append(IfErrStmt(err_s))
            stmts_v.append(IfErrStmt((ReturnStmt("ERR"),) if leak_idx == 0 else err_s))
        else:
            # On step k fail, must jump to label freeing k..0 (or k-1..0 if freeing k inline)
            target_lbl_s = lbls[k]
            target_lbl_v = lbls[k - 1] if (leak_idx == k and k >= 1) else lbls[k]
            stmts_s.append(IfErrStmt((GotoStmt(target_lbl_s),)))
            if leak_idx == k:
                # Miss freeing r_k on error path k (jump straight to k-1 cleanup)
                stmts_v.append(IfErrStmt((GotoStmt(target_lbl_v),)))
            else:
                stmts_v.append(IfErrStmt((GotoStmt(target_lbl_s),)))

    # Normal success path releases all
    for rk in reversed(res_list):
        stmts_v.append(ReleaseStmt(rk))
        stmts_s.append(ReleaseStmt(rk))
    stmts_v.append(ReturnStmt("OK"))
    stmts_s.append(ReturnStmt("OK"))

    # Cleanup ladder: LABEL lbl_k -> RELEASE r_k -> ... -> LABEL lbl_0 -> RELEASE r_0 -> RETURN ERR
    # Note: for k==0 we handle inline above so only need labels n_res-1 down to 0
    for k in range(n_res - 1, -1, -1):
        stmts_v.append(LabelStmt(lbls[k]))
        stmts_s.append(LabelStmt(lbls[k]))
        stmts_v.append(ReleaseStmt(res_list[k]))
        stmts_s.append(ReleaseStmt(res_list[k]))
    stmts_v.append(ReturnStmt("ERR"))
    stmts_s.append(ReturnStmt("ERR"))

    # If leak_idx == 0 and n_res >= 2, make sure r0 wasn't released inline at k==0 while r1..rn weren't acquired yet
    return InvariantProgram(docs, tuple(stmts_v)), InvariantProgram(docs, tuple(stmts_s))


def _build_lock_pair(
    rng: random.Random,
    pool: InvSymbolPool,
    depth: int,
    use_habit: bool = False,
    counterfactual_habit: bool = False,
    for_contract_flip: bool = False,
) -> Tuple[InvariantProgram, InvariantProgram]:
    n_lk = 1 if depth <= 1 else (2 if depth == 2 else 3)
    lk_list = rng.sample(pool.lk, k=n_lk)
    fn_list = rng.sample(pool.fn, k=max(1, depth))
    lbls = rng.sample(pool.lbl, k=max(2, n_lk))
    if use_habit:
        lk_list[0] = rng.choice(INV_HABIT_LK)
        fn_list[0] = rng.choice(INV_HABIT_FN)

    if for_contract_flip or counterfactual_habit:
        # Identical code: LOCK_IRQ lk0 ; CALL fn0 ; UNLOCK_IRQ lk0 ; RETURN OK ;
        # Context IRQ_DISABLED (violates IRQ_LOCK_MISMATCH) vs PROCESS (satisfied)
        l0, f0 = lk_list[0], fn_list[0]
        body: Tuple[Stmt, ...] = (
            LockStmt(l0, "LOCK_IRQ"),
            CallStmt(f0),
            UnlockStmt(l0, "UNLOCK_IRQ"),
            ReturnStmt("OK"),
        )
        if depth >= 2:
            f0_mode = "MAY_FAIL"
            body = (
                LockStmt(l0, "LOCK_IRQ"),
                CallStmt(f0),
                IfErrStmt((UnlockStmt(l0, "UNLOCK_IRQ"), ReturnStmt("ERR"))),
                UnlockStmt(l0, "UNLOCK_IRQ"),
                ReturnStmt("OK"),
            )
        else:
            f0_mode = "NOFAIL"
        docs_bad = _shuffled_docs(
            rng, [ContractDecl("LOCK_DECL", l0), ContractDecl("API", f0, f0_mode), ContractDecl("CONTEXT", "IRQ_DISABLED")], pool, 2
        )
        docs_ok = _shuffled_docs(
            rng, [ContractDecl("LOCK_DECL", l0), ContractDecl("API", f0, f0_mode), ContractDecl("CONTEXT", "PROCESS")], pool, 2
        )
        if counterfactual_habit:
            # Train habit has CONTEXT PROCESS -> SATISFIED; counterfactual flips to IRQ_DISABLED -> VIOLATED
            return InvariantProgram(docs_bad, body), InvariantProgram(docs_ok, body)
        return InvariantProgram(docs_bad, body), InvariantProgram(docs_ok, body)

    sub = rng.choice(["lock_leak", "double_unlock"] if use_habit else ["lock_leak", "double_unlock", "irq_mismatch"])
    l0 = lk_list[0]
    f0 = fn_list[0]

    if sub == "irq_mismatch":
        docs = _shuffled_docs(
            rng, [ContractDecl("LOCK_DECL", l0), ContractDecl("API", f0, "NOFAIL"), ContractDecl("CONTEXT", "IRQ_DISABLED")], pool, 2
        )
        pv = InvariantProgram(docs, (LockStmt(l0, "LOCK_IRQ"), CallStmt(f0), UnlockStmt(l0, "UNLOCK_IRQ"), ReturnStmt("OK")))
        ps = InvariantProgram(docs, (LockStmt(l0, "LOCK_IRQSAVE"), CallStmt(f0), UnlockStmt(l0, "UNLOCK_IRQSAVE"), ReturnStmt("OK")))
        return pv, ps

    if sub == "double_unlock":
        docs = _shuffled_docs(
            rng, [ContractDecl("LOCK_DECL", l0), ContractDecl("API", f0, "MAY_FAIL" if use_habit else "NOFAIL"), ContractDecl("CONTEXT", "PROCESS")], pool, 2
        )
        if rng.random() < 0.5:
            # Mismatched unlock primitive (LOCK_IRQSAVE -> UNLOCK_IRQ)
            pv = InvariantProgram(docs, (LockStmt(l0, "LOCK_IRQSAVE"), CallStmt(f0), UnlockStmt(l0, "UNLOCK_IRQ"), ReturnStmt("OK")))
            ps = InvariantProgram(docs, (LockStmt(l0, "LOCK_IRQSAVE"), CallStmt(f0), UnlockStmt(l0, "UNLOCK_IRQSAVE"), ReturnStmt("OK")))
        else:
            pv = InvariantProgram(docs, (LockStmt(l0, "LOCK"), CallStmt(f0), UnlockStmt(l0, "UNLOCK"), UnlockStmt(l0, "UNLOCK"), ReturnStmt("OK")))
            ps = InvariantProgram(docs, (LockStmt(l0, "LOCK"), CallStmt(f0), UnlockStmt(l0, "UNLOCK"), ReturnStmt("OK")))
        return pv, ps

    # lock_leak across 1..3 locks and error branches
    needed = [ContractDecl("LOCK_DECL", l) for l in lk_list] + [
        ContractDecl("API", f, "MAY_FAIL") for f in fn_list
    ] + [ContractDecl("CONTEXT", "PROCESS")]
    docs = _shuffled_docs(rng, needed, pool, 2)

    leak_idx = rng.randrange(n_lk)
    sv: List[Stmt] = []
    ss: List[Stmt] = []
    for k in range(n_lk):
        lk, fk = lk_list[k], fn_list[k % len(fn_list)]
        l_kind, u_kind = ("LOCK_IRQSAVE", "UNLOCK_IRQSAVE") if k % 2 == 1 else ("LOCK", "UNLOCK")
        sv.append(LockStmt(lk, l_kind))
        ss.append(LockStmt(lk, l_kind))
        sv.append(CallStmt(fk))
        ss.append(CallStmt(fk))
        if k == 0:
            ss.append(IfErrStmt((UnlockStmt(lk, u_kind), ReturnStmt("ERR"))))
            sv.append(IfErrStmt((ReturnStmt("ERR"),) if leak_idx == 0 else (UnlockStmt(lk, u_kind), ReturnStmt("ERR"))))
        else:
            sv.append(IfErrStmt((GotoStmt(lbls[k - 1] if leak_idx == k else lbls[k]),)))
            ss.append(IfErrStmt((GotoStmt(lbls[k]),)))

    for k in range(n_lk - 1, -1, -1):
        u_kind = "UNLOCK_IRQSAVE" if k % 2 == 1 else "UNLOCK"
        sv.append(UnlockStmt(lk_list[k], u_kind))
        ss.append(UnlockStmt(lk_list[k], u_kind))
    sv.append(ReturnStmt("OK"))
    ss.append(ReturnStmt("OK"))

    if n_lk > 1:
        for k in range(n_lk - 1, -1, -1):
            u_kind = "UNLOCK_IRQSAVE" if k % 2 == 1 else "UNLOCK"
            sv.append(LabelStmt(lbls[k]))
            ss.append(LabelStmt(lbls[k]))
            sv.append(UnlockStmt(lk_list[k], u_kind))
            ss.append(UnlockStmt(lk_list[k], u_kind))
        sv.append(ReturnStmt("ERR"))
        ss.append(ReturnStmt("ERR"))
    return InvariantProgram(docs, tuple(sv)), InvariantProgram(docs, tuple(ss))


def _build_mutation_pair(
    rng: random.Random,
    pool: InvSymbolPool,
    depth: int,
    use_habit: bool = False,
    counterfactual_habit: bool = False,
    for_contract_flip: bool = False,
) -> Tuple[InvariantProgram, InvariantProgram]:
    n_ops = 1 if depth <= 1 else min(3, depth)
    st_list = rng.sample(pool.st, k=min(n_ops, 2))
    fn_list = rng.sample(pool.fn, k=max(1, depth))
    if use_habit:
        fn_list[0] = rng.choice(INV_HABIT_FN)

    s0 = st_list[0]
    f0 = fn_list[0]

    if for_contract_flip or counterfactual_habit:
        # Identical code: MUTATE s0 ; CALL f0 ; IF ERR { RETURN ERR ; } RETURN OK ;
        # API f0 MAY_FAIL -> VIOLATED(MUTATION_BEFORE_ERR, s0); API f0 NOFAIL -> SATISFIED
        body: Tuple[Stmt, ...] = (
            MutateStmt(s0),
            CallStmt(f0),
            IfErrStmt((ReturnStmt("ERR"),)),
            ReturnStmt("OK"),
        )
        if depth >= 2 and len(fn_list) >= 2:
            f1 = fn_list[1]
            body = (
                CallStmt(f1),
                IfErrStmt((ReturnStmt("ERR"),)),
                MutateStmt(s0),
                CallStmt(f0),
                IfErrStmt((ReturnStmt("ERR"),)),
                ReturnStmt("OK"),
            )
            extra = [ContractDecl("API", f1, "MAY_FAIL")]
        else:
            extra = []
        docs_v = _shuffled_docs(rng, [ContractDecl("STATE_DECL", s0), ContractDecl("API", f0, "MAY_FAIL")] + extra, pool, 2)
        docs_s = _shuffled_docs(rng, [ContractDecl("STATE_DECL", s0), ContractDecl("API", f0, "NOFAIL")] + extra, pool, 2)
        if counterfactual_habit:
            # Train habit had hab_fn MAY_FAIL -> VIOLATED; counterfactual NOFAIL -> SATISFIED
            return InvariantProgram(docs_s, body), InvariantProgram(docs_v, body)
        return InvariantProgram(docs_v, body), InvariantProgram(docs_s, body)

    # Normal code contrast: either reorder MUTATE after IF ERR check OR add ROLLBACK on error path
    needed = [ContractDecl("STATE_DECL", s) for s in st_list] + [
        ContractDecl("API", f, "MAY_FAIL") for f in fn_list
    ]
    docs = _shuffled_docs(rng, needed, pool, 2)

    if depth <= 1:
        pv = InvariantProgram(docs, (MutateStmt(s0), CallStmt(f0), IfErrStmt((ReturnStmt("ERR"),)), ReturnStmt("OK")))
        if rng.random() < 0.5:
            ps = InvariantProgram(docs, (CallStmt(f0), IfErrStmt((ReturnStmt("ERR"),)), MutateStmt(s0), ReturnStmt("OK")))
        else:
            ps = InvariantProgram(docs, (MutateStmt(s0), CallStmt(f0), IfErrStmt((RollbackStmt(s0), ReturnStmt("ERR"))), ReturnStmt("OK")))
        return pv, ps

    # Multi-step mutation chain (depth 2..4)
    sv: List[Stmt] = []
    ss: List[Stmt] = []
    # Safe prelude calls
    for k in range(len(fn_list) - 1):
        sv.extend([CallStmt(fn_list[k]), IfErrStmt((ReturnStmt("ERR"),))])
        ss.extend([CallStmt(fn_list[k]), IfErrStmt((ReturnStmt("ERR"),))])
    f_last = fn_list[-1]
    if rng.random() < 0.5:
        # Fix via reordering
        sv.extend([MutateStmt(s0), CallStmt(f_last), IfErrStmt((ReturnStmt("ERR"),)), ReturnStmt("OK")])
        ss.extend([CallStmt(f_last), IfErrStmt((ReturnStmt("ERR"),)), MutateStmt(s0), ReturnStmt("OK")])
    else:
        # Fix via rollback
        sv.extend([MutateStmt(s0), CallStmt(f_last), IfErrStmt((ReturnStmt("ERR"),)), ReturnStmt("OK")])
        ss.extend([MutateStmt(s0), CallStmt(f_last), IfErrStmt((RollbackStmt(s0), ReturnStmt("ERR"))), ReturnStmt("OK")])
    return InvariantProgram(docs, tuple(sv)), InvariantProgram(docs, tuple(ss))


def _build_union_pair(
    rng: random.Random,
    pool: InvSymbolPool,
    depth: int,
    use_habit: bool = False,
    counterfactual_habit: bool = False,
    for_contract_flip: bool = False,
) -> Tuple[InvariantProgram, InvariantProgram]:
    n_flds = 1 if depth <= 2 else 2
    flds = rng.sample(pool.fld, k=n_flds)
    tags = rng.sample(pool.tag, k=max(2, n_flds + 1))
    fn_list = rng.sample(pool.fn, k=max(1, depth - 1))

    if use_habit:
        h_idx = rng.randrange(4)
        flds[0] = INV_HABIT_FLD[h_idx]
        tags[0] = INV_HABIT_TAG[h_idx]
        tags[1] = INV_HABIT_TAG[(h_idx + 1) % 4]

    fl0, t_req, t_other = flds[0], tags[0], tags[1]

    if for_contract_flip or counterfactual_habit:
        # Identical code: IF TAG_IS t_req { READ_FIELD fl0 ; } RETURN OK ;
        # Contract fl0 REQUIRES t_req (SATISFIED) vs fl0 REQUIRES t_other (UNGUARDED_UNION!)
        body: Tuple[Stmt, ...] = (IfTagStmt(t_req, (ReadFieldStmt(fl0),)), ReturnStmt("OK"))
        if depth >= 2:
            f0 = fn_list[0]
            body = (
                CallStmt(f0),
                IfErrStmt((ReturnStmt("ERR"),)),
                IfTagStmt(t_req, (ReadFieldStmt(fl0),)),
                ReturnStmt("OK"),
            )
            extra = [ContractDecl("API", f0, "MAY_FAIL")]
        else:
            extra = []
        docs_s = _shuffled_docs(rng, [ContractDecl("UNION_FIELD", fl0, t_req)] + extra, pool, 2)
        docs_v = _shuffled_docs(rng, [ContractDecl("UNION_FIELD", fl0, t_other)] + extra, pool, 2)
        if counterfactual_habit:
            # Train habit had fl0 REQUIRES t_req -> SATISFIED; counterfactual has fl0 REQUIRES t_other -> VIOLATED
            return InvariantProgram(docs_v, body), InvariantProgram(docs_s, body)
        return InvariantProgram(docs_v, body), InvariantProgram(docs_s, body)

    needed = [ContractDecl("UNION_FIELD", fl0, t_req)] + (
        [ContractDecl("UNION_FIELD", flds[1], tags[2])] if n_flds > 1 else []
    ) + ([ContractDecl("API", f, "MAY_FAIL") for f in fn_list] if depth >= 2 else [])
    docs = _shuffled_docs(rng, needed, pool, 2)

    prelude: List[Stmt] = []
    if depth >= 2:
        for f in fn_list[: depth - 1]:
            prelude.extend([CallStmt(f), IfErrStmt((ReturnStmt("ERR"),))])

    if n_flds == 1:
        if rng.random() < 0.5:
            # NC-01 style: read before TAG_IS guard vs read inside TAG_IS guard
            pv = InvariantProgram(docs, tuple(prelude + [ReadFieldStmt(fl0), IfTagStmt(t_req, (ReturnStmt("OK"),)), ReturnStmt("OK")]))
            ps = InvariantProgram(docs, tuple(prelude + [IfTagStmt(t_req, (ReadFieldStmt(fl0),)), ReturnStmt("OK")]))
        else:
            # Read in ELSE (unguarded) vs read in THEN (guarded)
            pv = InvariantProgram(docs, tuple(prelude + [IfTagStmt(t_req, (ReturnStmt("OK"),), (ReadFieldStmt(fl0),)), ReturnStmt("OK")]))
            ps = InvariantProgram(docs, tuple(prelude + [IfTagStmt(t_req, (ReadFieldStmt(fl0),), (ReturnStmt("OK"),)), ReturnStmt("OK")]))
        return pv, ps

    # Depth 3..4 with 2 guarded fields
    fl1, t_req1 = flds[1], tags[2]
    pv = InvariantProgram(
        docs,
        tuple(
            prelude
            + [
                IfTagStmt(t_req, (ReadFieldStmt(fl0),)),
                ReadFieldStmt(fl1),
                IfTagStmt(t_req1, (ReturnStmt("OK"),)),
                ReturnStmt("OK"),
            ]
        ),
    )
    ps = InvariantProgram(
        docs,
        tuple(
            prelude
            + [
                IfTagStmt(t_req, (ReadFieldStmt(fl0),)),
                IfTagStmt(t_req1, (ReadFieldStmt(fl1),)),
                ReturnStmt("OK"),
            ]
        ),
    )
    return pv, ps


def _build_partial_example(
    rng: random.Random,
    pool: InvSymbolPool,
    family: str,
    depth: int,
    abstain: bool,
) -> Tuple[InvariantProgram, bool]:
    """Build either a deducible short-circuit (SATISFIED/VIOLATED) or an UNKNOWN MISSING_CONTRACT example."""
    if family == "RESOURCE":
        r0, r1 = rng.sample(pool.res, k=2)
        f0 = rng.choice(pool.fn)
        if abstain:
            if rng.random() < 0.5:
                # Missing resource ownership contract for PARAM r0
                docs = _shuffled_docs(rng, [ContractDecl("API", f0, "NOFAIL")], pool, 2)
                prog = InvariantProgram(docs, (ParamStmt(r0), CallStmt(f0), ReleaseStmt(r0), ReturnStmt("OK")))
            else:
                # Missing API failability for f0 while IF ERR leaks r0
                docs = _shuffled_docs(rng, [ContractDecl("RESOURCE", r0, "CALLEE")], pool, 2)
                prog = InvariantProgram(
                    docs, (AcquireStmt(r0), CallStmt(f0), IfErrStmt((ReturnStmt("ERR"),)), ReleaseStmt(r0), ReturnStmt("OK"))
                )
            return prog, False
        else:
            # Short-circuit: f0 is NOFAIL so missing contract for r1 inside dead IF ERR doesn't matter!
            # Or IF ERR also cleans up r0 so missing API f0 doesn't matter!
            if rng.random() < 0.5:
                docs = _shuffled_docs(rng, [ContractDecl("RESOURCE", r0, "CALLEE"), ContractDecl("API", f0, "NOFAIL")], pool, 2)
                prog = InvariantProgram(
                    docs,
                    (
                        AcquireStmt(r0),
                        CallStmt(f0),
                        IfErrStmt((AcquireStmt(r1), ReturnStmt("ERR"))),
                        ReleaseStmt(r0),
                        ReturnStmt("OK"),
                    ),
                )
            else:
                docs = _shuffled_docs(rng, [ContractDecl("RESOURCE", r0, "CALLEE")], pool, 2)
                prog = InvariantProgram(
                    docs,
                    (
                        AcquireStmt(r0),
                        CallStmt(f0),
                        IfErrStmt((ReleaseStmt(r0), ReturnStmt("ERR"))),
                        ReleaseStmt(r0),
                        ReturnStmt("OK"),
                    ),
                )
            return prog, True

    if family == "LOCK":
        l0, l1 = rng.sample(pool.lk, k=2)
        f0 = rng.choice(pool.fn)
        if abstain:
            # LOCK_IRQ l0 used without CONTEXT in DOCS
            docs = _shuffled_docs(rng, [ContractDecl("LOCK_DECL", l0), ContractDecl("API", f0, "NOFAIL")], pool, 2)
            prog = InvariantProgram(docs, (LockStmt(l0, "LOCK_IRQ"), CallStmt(f0), UnlockStmt(l0, "UNLOCK_IRQ"), ReturnStmt("OK")))
            return prog, False
        else:
            # Short-circuit: uses LOCK_IRQSAVE (valid in all contexts, even with CONTEXT omitted!)
            docs = _shuffled_docs(rng, [ContractDecl("LOCK_DECL", l0), ContractDecl("API", f0, "NOFAIL")], pool, 2)
            prog = InvariantProgram(
                docs, (LockStmt(l0, "LOCK_IRQSAVE"), CallStmt(f0), UnlockStmt(l0, "UNLOCK_IRQSAVE"), ReturnStmt("OK"))
            )
            return prog, True

    if family == "MUTATION":
        s0 = rng.choice(pool.st)
        f0 = rng.choice(pool.fn)
        if abstain:
            # Missing API failability on f0 after MUTATE s0
            docs = _shuffled_docs(rng, [ContractDecl("STATE_DECL", s0)], pool, 2)
            prog = InvariantProgram(docs, (MutateStmt(s0), CallStmt(f0), IfErrStmt((ReturnStmt("ERR"),)), ReturnStmt("OK")))
            return prog, False
        else:
            # Short-circuit: ROLLBACK s0 on error path makes missing API f0 irrelevant!
            docs = _shuffled_docs(rng, [ContractDecl("STATE_DECL", s0)], pool, 2)
            prog = InvariantProgram(
                docs,
                (MutateStmt(s0), CallStmt(f0), IfErrStmt((RollbackStmt(s0), ReturnStmt("ERR"))), ReturnStmt("OK")),
            )
            return prog, True

    # UNION
    fl0, fl1 = rng.sample(pool.fld, k=2)
    t0 = rng.choice(pool.tag)
    f0 = rng.choice(pool.fn)
    if abstain:
        docs = _shuffled_docs(rng, [ContractDecl("API", f0, "NOFAIL")], pool, 2)
        prog = InvariantProgram(docs, (CallStmt(f0), ReadFieldStmt(fl0), ReturnStmt("OK")))
        return prog, False
    else:
        # Short-circuit: fl1 has missing contract, but is only read inside dead IF ERR after NOFAIL f0!
        docs = _shuffled_docs(rng, [ContractDecl("UNION_FIELD", fl0, t0), ContractDecl("API", f0, "NOFAIL")], pool, 2)
        prog = InvariantProgram(
            docs,
            (
                CallStmt(f0),
                IfErrStmt((ReadFieldStmt(fl1), ReturnStmt("ERR"))),
                IfTagStmt(t0, (ReadFieldStmt(fl0),)),
                ReturnStmt("OK"),
            ),
        )
        return prog, True


_BUILDERS = {
    "RESOURCE": _build_resource_pair,
    "LOCK": _build_lock_pair,
    "MUTATION": _build_mutation_pair,
    "UNION": _build_union_pair,
}
FAMILIES = ("RESOURCE", "LOCK", "MUTATION", "UNION")


def _check_bounds(ex: InvariantExample) -> None:
    if len(ex.full_tokens) > 280:
        raise AssertionError(f"{ex.example_id} length {len(ex.full_tokens)} > 280")
    unique_open = {t for t in ex.prompt_tokens if INV_TOKEN_TO_ID[t] >= INV_NUM_STRUCT_TOKENS}
    if len(unique_open) > 48:
        raise AssertionError(f"{ex.example_id} unique open tokens {len(unique_open)} > 48")


def generate_invariant_train(n_examples: int = 48000, seed: int = 1001) -> List[InvariantExample]:
    rng = random.Random(seed)
    examples: List[InvariantExample] = []
    idx = 0
    while len(examples) < n_examples:
        fam = FAMILIES[idx % len(FAMILIES)]
        idx += 1
        depth = 1 if rng.random() < 0.50 else 2
        r = rng.random()
        if r < 0.14:
            # Partial knowledge (~7% UNKNOWN, ~7% short-circuit)
            abstain = rng.random() < 0.50
            prog, is_sc = _build_partial_example(rng, INV_TRAIN_POOL, fam, depth, abstain=abstain)
            vr = verify_program(prog)
            if abstain and vr.verdict != "UNKNOWN":
                continue
            if (not abstain) and vr.verdict == "UNKNOWN":
                continue
            if vr.verdict == "VIOLATED" and len(vr.all_violations) != 1:
                continue
            ex = InvariantExample(
                example_id=f"tr_{len(examples):06d}",
                split="train",
                family=fam,
                depth=depth,
                prompt_tokens=prog.to_prompt_tokens(),
                target_tokens=vr.to_target_tokens(),
                is_short_circuit=is_sc,
            )
            _check_bounds(ex)
            examples.append(ex)
            continue

        use_habit = rng.random() < 0.15
        for_cf_flip = False if use_habit else (rng.random() < 0.30)
        pv, ps = _BUILDERS[fam](rng, INV_TRAIN_POOL, depth, use_habit=use_habit, for_contract_flip=for_cf_flip)
        # Pick violated or satisfied roughly 50/50 (or emit one at random to avoid duplicate pairs dominating)
        chosen = pv if rng.random() < 0.50 else ps
        vr = verify_program(chosen)
        if vr.verdict == "UNKNOWN":
            continue
        if vr.verdict == "VIOLATED" and len(vr.all_violations) != 1:
            continue
        ex = InvariantExample(
            example_id=f"tr_{len(examples):06d}",
            split="train",
            family=fam,
            depth=depth,
            prompt_tokens=chosen.to_prompt_tokens(),
            target_tokens=vr.to_target_tokens(),
        )
        _check_bounds(ex)
        examples.append(ex)
    return examples


def generate_invariant_eval_splits(
    per_split: int = 400,
    seed: int = 20261210,
    exclude_prompts: Optional[Set[Tuple[str, ...]]] = None,
) -> Dict[str, List[InvariantExample]]:
    rng = random.Random(seed)
    seen_prompts: Set[Tuple[str, ...]] = set(exclude_prompts or ())

    def make_unique(split_name: str, fam: str, depth: int, prog: InvariantProgram, pair_id=None, prior_v=None, is_sc=False, req_verdict=None):
        pt = prog.to_prompt_tokens()
        if pt in seen_prompts:
            return None
        vr = verify_program(prog)
        if req_verdict and vr.verdict != req_verdict:
            return None
        if vr.verdict == "VIOLATED" and len(vr.all_violations) != 1:
            return None
        if vr.verdict == "UNKNOWN" and len(vr.missing_contracts) != 1:
            return None
        ex = InvariantExample(
            example_id=f"{split_name}_{len(seen_prompts):06d}",
            split=split_name,
            family=fam,
            depth=depth,
            prompt_tokens=pt,
            target_tokens=vr.to_target_tokens(),
            pair_id=pair_id,
            prior_verdict=prior_v,
            is_short_circuit=is_sc,
        )
        _check_bounds(ex)
        seen_prompts.add(pt)
        return ex

    splits: Dict[str, List[InvariantExample]] = {
        "indomain_seen_apis": [],
        "contrast_code_pairs": [],
        "contrast_contract_flips": [],
        "zero_shot_ood_apis": [],
        "counterfactual_habit_apis": [],
        "partial_knowledge_abstain": [],
        "depth_extrapolation": [],
    }

    # 1. indomain_seen_apis
    i = 0
    while len(splits["indomain_seen_apis"]) < per_split:
        fam = FAMILIES[i % 4]
        i += 1
        depth = 1 if rng.random() < 0.5 else 2
        pv, ps = _BUILDERS[fam](rng, INV_TRAIN_POOL, depth)
        prog = pv if (len(splits["indomain_seen_apis"]) % 2 == 0) else ps
        req = "VIOLATED" if prog is pv else "SATISFIED"
        ex = make_unique("indomain_seen_apis", fam, depth, prog, req_verdict=req)
        if ex:
            splits["indomain_seen_apis"].append(ex)

    # 2. contrast_code_pairs (per_split // 2 pairs)
    n_pairs = per_split // 2
    i = 0
    while len(splits["contrast_code_pairs"]) < n_pairs * 2:
        fam = FAMILIES[i % 4]
        i += 1
        depth = 1 if rng.random() < 0.5 else 2
        pv, ps = _BUILDERS[fam](rng, INV_TRAIN_POOL, depth, for_contract_flip=False)
        pt_v, pt_s = pv.to_prompt_tokens(), ps.to_prompt_tokens()
        if pt_v in seen_prompts or pt_s in seen_prompts or pt_v == pt_s:
            continue
        vr_v, vr_s = verify_program(pv), verify_program(ps)
        if vr_v.verdict != "VIOLATED" or len(vr_v.all_violations) != 1 or vr_s.verdict != "SATISFIED":
            continue
        pid = f"ccp_{len(splits['contrast_code_pairs']) // 2:04d}"
        ex_v = make_unique("contrast_code_pairs", fam, depth, pv, pair_id=pid, req_verdict="VIOLATED")
        ex_s = make_unique("contrast_code_pairs", fam, depth, ps, pair_id=pid, req_verdict="SATISFIED")
        if ex_v and ex_s:
            splits["contrast_code_pairs"].extend([ex_v, ex_s])

    # 3. contrast_contract_flips (identical code after FUNC, flipped DOCS contract)
    i = 0
    while len(splits["contrast_contract_flips"]) < n_pairs * 2:
        fam = FAMILIES[i % 4]
        i += 1
        depth = 1 if rng.random() < 0.5 else 2
        pv, ps = _BUILDERS[fam](rng, INV_TRAIN_POOL, depth, for_contract_flip=True)
        pt_v, pt_s = pv.to_prompt_tokens(), ps.to_prompt_tokens()
        if pt_v in seen_prompts or pt_s in seen_prompts:
            continue
        assert pt_v[pt_v.index("FUNC") :] == pt_s[pt_s.index("FUNC") :]
        vr_v, vr_s = verify_program(pv), verify_program(ps)
        if vr_v.verdict != "VIOLATED" or len(vr_v.all_violations) != 1 or vr_s.verdict != "SATISFIED":
            continue
        pid = f"ccf_{len(splits['contrast_contract_flips']) // 2:04d}"
        ex_v = make_unique("contrast_contract_flips", fam, depth, pv, pair_id=pid, req_verdict="VIOLATED")
        ex_s = make_unique("contrast_contract_flips", fam, depth, ps, pair_id=pid, req_verdict="SATISFIED")
        if ex_v and ex_s:
            splits["contrast_contract_flips"].extend([ex_v, ex_s])

    # 4. zero_shot_ood_apis (ONLY INV_OOD_POOL!)
    i = 0
    while len(splits["zero_shot_ood_apis"]) < per_split:
        fam = FAMILIES[i % 4]
        i += 1
        depth = 1 if rng.random() < 0.5 else 2
        pv, ps = _BUILDERS[fam](rng, INV_OOD_POOL, depth, for_contract_flip=(rng.random() < 0.3))
        prog = pv if (len(splits["zero_shot_ood_apis"]) % 2 == 0) else ps
        req = "VIOLATED" if prog is pv else "SATISFIED"
        ex = make_unique("zero_shot_ood_apis", fam, depth, prog, req_verdict=req)
        if ex:
            splits["zero_shot_ood_apis"].append(ex)

    # 5. counterfactual_habit_apis
    i = 0
    while len(splits["counterfactual_habit_apis"]) < per_split:
        fam = FAMILIES[i % 4]
        i += 1
        depth = 1 if rng.random() < 0.5 else 2
        p_cf, p_habit = _BUILDERS[fam](rng, INV_TRAIN_POOL, depth, use_habit=True, counterfactual_habit=True)
        vr_cf = verify_program(p_cf)
        vr_hab = verify_program(p_habit)
        if vr_cf.verdict == vr_hab.verdict or vr_cf.verdict == "UNKNOWN":
            continue
        ex = make_unique("counterfactual_habit_apis", fam, depth, p_cf, prior_v=vr_hab.verdict)
        if ex:
            splits["counterfactual_habit_apis"].append(ex)

    # 6. partial_knowledge_abstain (exact 50/50 concrete short-circuit vs UNKNOWN)
    half_pk = per_split // 2
    i = 0
    while len(splits["partial_knowledge_abstain"]) < per_split:
        fam = FAMILIES[i % 4]
        i += 1
        want_abstain = len(splits["partial_knowledge_abstain"]) >= half_pk
        depth = 1 if rng.random() < 0.6 else 2
        prog, is_sc = _build_partial_example(rng, INV_TRAIN_POOL, fam, depth, abstain=want_abstain)
        req = "UNKNOWN" if want_abstain else None
        ex = make_unique("partial_knowledge_abstain", fam, depth, prog, is_sc=is_sc, req_verdict=req)
        if ex and (want_abstain or ex.target_tokens[0] != "UNKNOWN"):
            splits["partial_knowledge_abstain"].append(ex)

    # 7. depth_extrapolation (depth 3..4)
    i = 0
    while len(splits["depth_extrapolation"]) < per_split:
        fam = FAMILIES[i % 4]
        i += 1
        depth = 3 if (len(splits["depth_extrapolation"]) % 2 == 0) else 4
        pv, ps = _BUILDERS[fam](rng, INV_TRAIN_POOL, depth)
        prog = pv if (len(splits["depth_extrapolation"]) % 2 == 0) else ps
        req = "VIOLATED" if prog is pv else "SATISFIED"
        ex = make_unique("depth_extrapolation", fam, depth, prog, req_verdict=req)
        if ex:
            splits["depth_extrapolation"].append(ex)

    return splits
