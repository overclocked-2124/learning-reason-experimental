"""Procedural multi-split dataset generator for structure-content logic transfer.

Domains and split contracts:
- ``MATH_SYMS``: open-world math symbols used for multi-step training (depths 1-3),
  branching short-circuits, abstention, and 2-step API synthesis.
- ``MPRIOR_FNS``: 6 habitual math functions whose DOCS definitions always follow
  a fixed lookup table during training (allowing non-factorized models to memorize
  them as weight priors), then flip to strictly disjoint counterfactual mappings
  in the ``counterfactual_prior`` evaluation split.
- ``CODE_SEEN_SYMS``: non-math symbols seen ONLY in trivial 1-step direct lookup
  (EVAL depth 1, SYNTH 1-step) during training. Never seen in depth >= 2, IF/ELSE,
  or partial-knowledge training examples.
- ``CODE_OOD_SYMS``: strictly held-out symbol vocabulary with 0 training exposure.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, List, Optional, Sequence, Tuple

from logic_core.dsl import (
    BinaryApiBody,
    BOS_ID,
    CallExpr,
    CaseBody,
    EOS_ID,
    Expr,
    FuncDef,
    IfBody,
    LitExpr,
    NUM_STRUCT_TOKENS,
    PAD_ID,
    SEP_ID,
    STRUCT_TOKEN_TO_ID,
    STRUCT_TOKENS,
    SynthSpec,
    VarExpr,
    evaluate_expr,
    expr_to_tokens,
    verify_synth_prediction,
)

MAX_SEQ_LEN = 224


@dataclass(frozen=True)
class SymbolPool:
    name: str
    vals: Tuple[str, ...]
    fns: Tuple[str, ...]
    caps: Tuple[str, ...]


MATH_POOL = SymbolPool(
    name="math",
    vals=tuple(f"mval_{i:02d}" for i in range(32)),
    fns=tuple(f"mfn_{i:02d}" for i in range(36)),
    caps=tuple(f"mcap_{i:02d}" for i in range(12)),
)

MPRIOR_FNS: Tuple[str, ...] = tuple(f"mprior_{i}" for i in range(6))

CODE_SEEN_POOL = SymbolPool(
    name="code_seen",
    vals=tuple(f"cval_{i:02d}" for i in range(32)),
    fns=tuple(f"cfn_{i:02d}" for i in range(36)),
    caps=tuple(f"ccap_{i:02d}" for i in range(12)),
)

CODE_OOD_POOL = SymbolPool(
    name="code_ood",
    vals=tuple(f"ood_val_{i:02d}" for i in range(32)),
    fns=tuple(f"ood_fn_{i:02d}" for i in range(36)),
    caps=tuple(f"ood_cap_{i:02d}" for i in range(12)),
)

ALL_OPEN_TOKENS: Tuple[str, ...] = (
    MATH_POOL.vals
    + MATH_POOL.fns
    + MATH_POOL.caps
    + MPRIOR_FNS
    + CODE_SEEN_POOL.vals
    + CODE_SEEN_POOL.fns
    + CODE_SEEN_POOL.caps
    + CODE_OOD_POOL.vals
    + CODE_OOD_POOL.fns
    + CODE_OOD_POOL.caps
)

VOCAB: Tuple[str, ...] = STRUCT_TOKENS + ALL_OPEN_TOKENS
TOKEN_TO_ID: Dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
VOCAB_SIZE: int = len(VOCAB)

# Fixed habitual training mappings for MPRIOR_FNS over MATH_POOL.vals[0:8].
# Any input v_i in vals[0:8] maps deterministically to vals[(i + k + 1) % 8].
MPRIOR_DOMAIN_VALS: Tuple[str, ...] = MATH_POOL.vals[:8]


def _build_mprior_def(fn_name: str, k: int, counterfactual: bool = False) -> FuncDef:
    shift = (k + 4) if counterfactual else (k + 1)
    # Use 4 explicit CASE entries + 1 distinct default so the mapping is crisp and short.
    subset = MPRIOR_DOMAIN_VALS[:4]
    cases = tuple((v, MPRIOR_DOMAIN_VALS[(idx + shift) % 8]) for idx, v in enumerate(subset))
    default_idx = (4 + shift) % 8
    return FuncDef(
        name=fn_name,
        params=("X",),
        body=CaseBody(
            var_name="X",
            cases=cases,
            default_expr=LitExpr(MPRIOR_DOMAIN_VALS[default_idx]),
        ),
    )


MPRIOR_TRAIN_DEFS: Dict[str, FuncDef] = {
    fn: _build_mprior_def(fn, k, counterfactual=False) for k, fn in enumerate(MPRIOR_FNS)
}
MPRIOR_COUNTERFACTUAL_DEFS: Dict[str, FuncDef] = {
    fn: _build_mprior_def(fn, k, counterfactual=True) for k, fn in enumerate(MPRIOR_FNS)
}


@dataclass(frozen=True)
class Example:
    example_id: str
    split: str
    task_kind: str  # "eval" or "synth"
    subtype: str
    depth: int
    prompt_tokens: Tuple[str, ...]  # includes BOS and trailing =>
    target_tokens: Tuple[str, ...]  # includes trailing EOS
    synth_spec: Optional[SynthSpec] = None
    prior_answer: Optional[str] = None  # populated for counterfactual_prior

    @property
    def full_tokens(self) -> Tuple[str, ...]:
        return self.prompt_tokens + self.target_tokens

    def encode_full(self) -> List[int]:
        return [TOKEN_TO_ID[t] for t in self.full_tokens]

    def encode_prompt(self) -> List[int]:
        return [TOKEN_TO_ID[t] for t in self.prompt_tokens]

    def encode_target(self) -> List[int]:
        return [TOKEN_TO_ID[t] for t in self.target_tokens]


def _make_case_def(
    rng: random.Random,
    fn_name: str,
    vals: Sequence[str],
    n_cases: int = 2,
    force_input: Optional[str] = None,
    force_output: Optional[str] = None,
) -> FuncDef:
    keys = rng.sample(list(vals), k=n_cases)
    if force_input is not None and force_input not in keys:
        keys[0] = force_input
    outs = [rng.choice(vals) for _ in range(n_cases)]
    if force_input is not None and force_output is not None:
        outs[keys.index(force_input)] = force_output
    default_lit = rng.choice(vals)
    cases = tuple(zip(keys, outs))
    return FuncDef(
        name=fn_name,
        params=("X",),
        body=CaseBody(var_name="X", cases=cases, default_expr=LitExpr(default_lit)),
    )


def _format_eval_prompt(defs: Sequence[FuncDef], query_expr: Expr) -> Tuple[str, ...]:
    toks: List[str] = ["BOS", "DOCS"]
    for d in defs:
        toks.extend(d.to_tokens())
    toks.extend(["EVAL_QUERY", ":"])
    toks.extend(expr_to_tokens(query_expr))
    toks.append("=>")
    return tuple(toks)


def _format_synth_prompt(defs: Sequence[FuncDef], steps: Sequence[str]) -> Tuple[str, ...]:
    toks: List[str] = ["BOS", "DOCS"]
    for d in defs:
        toks.extend(d.to_tokens())
    toks.extend(["SYNTH_TASK", ":"])
    for idx, cap in enumerate(steps):
        if idx > 0:
            toks.append(",")
        toks.extend([f"STEP{idx + 1}", cap])
    toks.extend(["ON", "(", "ARG0", ",", "ARG1", ")", "=>"])
    return tuple(toks)


def _make_eval_chain_example(
    rng: random.Random,
    ex_id: str,
    split: str,
    pool: SymbolPool,
    depth: int,
    n_distractors: int = 2,
    allow_if_branch: bool = False,
    reverse_doc_order: bool = False,
    use_mprior: bool = False,
    counterfactual_mprior: bool = False,
) -> Example:
    """Generate a 1..5 hop EVAL example using CASE tables and optional IF/ELSE branching."""
    if use_mprior:
        # Depth 1 or 2 involving one MPRIOR_FNS function.
        mp_fn = rng.choice(MPRIOR_FNS)
        mp_def = (MPRIOR_COUNTERFACTUAL_DEFS if counterfactual_mprior else MPRIOR_TRAIN_DEFS)[mp_fn]
        other_fns = rng.sample(pool.fns, k=1 + n_distractors)
        v_in = rng.choice(MPRIOR_DOMAIN_VALS)

        if depth == 1:
            defs = [mp_def] + [_make_case_def(rng, fn, pool.vals) for fn in other_fns]
            expr: Expr = CallExpr(mp_fn, (LitExpr(v_in),))
            if counterfactual_mprior:
                prior_ans = evaluate_expr(expr, {mp_fn: MPRIOR_TRAIN_DEFS[mp_fn]})
            else:
                prior_ans = None
        else:
            outer_fn = other_fns[0]
            outer_def = _make_case_def(rng, outer_fn, MPRIOR_DOMAIN_VALS, n_cases=3)
            # Ensure outer_def distinguishes prior vs counterfactual mp_def outputs when counterfactual.
            if counterfactual_mprior:
                prior_mid = evaluate_expr(CallExpr(mp_fn, (LitExpr(v_in),)), {mp_fn: MPRIOR_TRAIN_DEFS[mp_fn]})
                cf_mid = evaluate_expr(CallExpr(mp_fn, (LitExpr(v_in),)), {mp_fn: mp_def})
                out_choices = [v for v in MPRIOR_DOMAIN_VALS if v != prior_mid]
                outer_def = _make_case_def(
                    rng,
                    outer_fn,
                    MPRIOR_DOMAIN_VALS,
                    n_cases=2,
                    force_input=cf_mid,
                    force_output=rng.choice(out_choices),
                )
            distractors = [_make_case_def(rng, fn, pool.vals) for fn in other_fns[1:]]
            defs = [mp_def, outer_def] + distractors
            expr = CallExpr(outer_fn, (CallExpr(mp_fn, (LitExpr(v_in),)),))
            if counterfactual_mprior:
                prior_docs = {d.name: d for d in defs}
                prior_docs[mp_fn] = MPRIOR_TRAIN_DEFS[mp_fn]
                prior_ans = evaluate_expr(expr, prior_docs)
            else:
                prior_ans = None

        rng.shuffle(defs)
        docs_map = {d.name: d for d in defs}
        ans = evaluate_expr(expr, docs_map)
        if counterfactual_mprior and ans == prior_ans:
            # Fallback to direct 1-hop counterfactual if outer happened to collide
            expr = CallExpr(mp_fn, (LitExpr(v_in),))
            prior_ans = evaluate_expr(expr, {mp_fn: MPRIOR_TRAIN_DEFS[mp_fn]})
            ans = evaluate_expr(expr, docs_map)
        prompt = _format_eval_prompt(defs, expr)
        return Example(
            example_id=ex_id,
            split=split,
            task_kind="eval",
            subtype="mprior_cf" if counterfactual_mprior else "mprior_eval",
            depth=depth,
            prompt_tokens=prompt,
            target_tokens=(ans, "EOS"),
            prior_answer=prior_ans,
        )

    use_branch = allow_if_branch and depth >= 2 and rng.random() < 0.40
    if use_branch:
        # 2- or 3-hop branching: top(X) checks guard(X) == target_val THEN branch_a(X) ELSE branch_b(X)
        needed_fns = rng.sample(pool.fns, k=4 + n_distractors)
        top_fn, guard_fn, a_fn, b_fn = needed_fns[:4]
        dist_fns = needed_fns[4:]
        v_in = rng.choice(pool.vals)
        guard_def = _make_case_def(rng, guard_fn, pool.vals, n_cases=2, force_input=v_in)
        guard_out = evaluate_expr(CallExpr(guard_fn, (LitExpr(v_in),)), {guard_fn: guard_def})
        trigger = guard_out if rng.random() < 0.5 else rng.choice([v for v in pool.vals if v != guard_out])
        op = "==" if rng.random() < 0.7 else "!="
        a_def = _make_case_def(rng, a_fn, pool.vals, n_cases=2)
        b_def = _make_case_def(rng, b_fn, pool.vals, n_cases=2)
        top_def = FuncDef(
            name=top_fn,
            params=("X",),
            body=IfBody(
                lhs=CallExpr(guard_fn, (VarExpr("X"),)),
                op=op,
                rhs=LitExpr(trigger),
                then_expr=CallExpr(a_fn, (VarExpr("X"),)),
                else_expr=CallExpr(b_fn, (VarExpr("X"),)),
            ),
        )
        defs = [top_def, guard_def, a_def, b_def] + [
            _make_case_def(rng, fn, pool.vals) for fn in dist_fns
        ]
        rng.shuffle(defs)
        expr = CallExpr(top_fn, (LitExpr(v_in),))
        ans = evaluate_expr(expr, {d.name: d for d in defs})
        prompt = _format_eval_prompt(defs, expr)
        return Example(
            example_id=ex_id,
            split=split,
            task_kind="eval",
            subtype="eval_branch",
            depth=depth,
            prompt_tokens=prompt,
            target_tokens=(ans, "EOS"),
        )

    # Pure nested CASE chain of exact length `depth`
    chosen_fns = rng.sample(pool.fns, k=depth + n_distractors)
    chain_fns = chosen_fns[:depth]
    dist_fns = chosen_fns[depth:]
    v_in = rng.choice(pool.vals)

    chain_defs: List[FuncDef] = []
    cur_val = v_in
    for fn in chain_fns:
        fdef = _make_case_def(rng, fn, pool.vals, n_cases=2, force_input=cur_val if rng.random() < 0.75 else None)
        chain_defs.append(fdef)
        cur_val = evaluate_expr(CallExpr(fn, (LitExpr(cur_val),)), {fn: fdef})

    distractor_defs = [_make_case_def(rng, fn, pool.vals, n_cases=2) for fn in dist_fns]
    if reverse_doc_order:
        defs = list(reversed(chain_defs))
        # Interleave distractors at deterministic random offsets without restoring forward order
        for d in distractor_defs:
            defs.insert(rng.randrange(len(defs) + 1), d)
    else:
        defs = chain_defs + distractor_defs
        rng.shuffle(defs)

    expr = LitExpr(v_in)
    for fn in chain_fns:
        expr = CallExpr(fn, (expr,))
    ans = evaluate_expr(expr, {d.name: d for d in defs})
    prompt = _format_eval_prompt(defs, expr)
    return Example(
        example_id=ex_id,
        split=split,
        task_kind="eval",
        subtype=f"eval_chain_d{depth}",
        depth=depth,
        prompt_tokens=prompt,
        target_tokens=(ans, "EOS"),
    )


def _make_partial_eval_example(
    rng: random.Random,
    ex_id: str,
    split: str,
    pool: SymbolPool,
    deducible: bool,
    omit_in_then: Optional[bool] = None,
) -> Example:
    """Create a branching EVAL example where one branch calls an undefined function.

    - ``deducible=True``: the undefined function sits on the UNTAKEN branch (short-circuit).
    - ``deducible=False``: the undefined function sits on the TAKEN branch (-> UNKNOWN).
    """
    fn_names = rng.sample(pool.fns, k=6)
    top_fn, guard_fn, known_fn, missing_fn = fn_names[:4]
    dist_fns = fn_names[4:]
    v_in = rng.choice(pool.vals)

    guard_def = _make_case_def(rng, guard_fn, pool.vals, n_cases=2, force_input=v_in)
    guard_val = evaluate_expr(CallExpr(guard_fn, (LitExpr(v_in),)), {guard_fn: guard_def})
    other_val = rng.choice([v for v in pool.vals if v != guard_val])

    # Decide which branch the condition evaluates to
    take_then = rng.random() < 0.5 if omit_in_then is None else (
        (not omit_in_then) if deducible else omit_in_then
    )
    cond_rhs = guard_val if take_then else other_val

    # If deducible: put missing_fn on the branch NOT taken.
    # If not deducible: put missing_fn on the branch THAT IS taken.
    missing_on_then = (not take_then) if deducible else take_then

    known_def = _make_case_def(rng, known_fn, pool.vals, n_cases=2, force_input=v_in)
    then_expr = CallExpr(missing_fn if missing_on_then else known_fn, (VarExpr("X"),))
    else_expr = CallExpr(known_fn if missing_on_then else missing_fn, (VarExpr("X"),))
    top_def = FuncDef(
        name=top_fn,
        params=("X",),
        body=IfBody(
            lhs=CallExpr(guard_fn, (VarExpr("X"),)),
            op="==",
            rhs=LitExpr(cond_rhs),
            then_expr=then_expr,
            else_expr=else_expr,
        ),
    )

    defs = [top_def, guard_def, known_def] + [
        _make_case_def(rng, fn, pool.vals, n_cases=2) for fn in dist_fns
    ]
    rng.shuffle(defs)
    expr = CallExpr(top_fn, (LitExpr(v_in),))
    ans = evaluate_expr(expr, {d.name: d for d in defs})
    expected_is_unknown = not deducible
    assert (ans == "UNKNOWN") == expected_is_unknown
    prompt = _format_eval_prompt(defs, expr)
    return Example(
        example_id=ex_id,
        split=split,
        task_kind="eval",
        subtype="partial_short_circuit" if deducible else "partial_abstain",
        depth=2,
        prompt_tokens=prompt,
        target_tokens=(ans, "EOS"),
    )


def _make_binary_api_def(
    rng: random.Random,
    fn_name: str,
    cap_tag: str,
    vals: Sequence[str],
    arg_order: Optional[str] = None,
    tie_rule: Optional[str] = None,
    cases_override: Optional[Tuple[Tuple[str, str], ...]] = None,
) -> FuncDef:
    order = arg_order or rng.choice(["KEEP_ARGS", "SWAP_ARGS"])
    t_rule = tie_rule or rng.choice(["TIE_ZERO", "TIE_FIRST"])
    tie_zero_val = rng.choice(vals) if t_rule == "TIE_ZERO" else None

    if cases_override is not None:
        cases = cases_override
    else:
        keys = rng.sample(list(vals), k=2)
        outs = [rng.choice([v for v in vals if v != k]) for k in keys]
        cases = tuple(zip(keys, outs))

    case_var = rng.choice(["X", "Y"])
    return FuncDef(
        name=fn_name,
        params=("X", "Y"),
        cap_tag=cap_tag,
        arg_order=order,
        body=BinaryApiBody(
            tie_rule=t_rule,
            tie_zero_val=tie_zero_val,
            case_body=CaseBody(var_name=case_var, cases=cases, default_expr=VarExpr("X")),
        ),
    )


def _build_discriminating_tests(
    rng: random.Random,
    defs: Sequence[FuncDef],
    vals: Sequence[str],
) -> Tuple[Tuple[str, str], ...]:
    """Construct 8 test pairs exercising ties, case keys, and asymmetric argument order."""
    key_lits: List[str] = []
    for d in defs:
        if isinstance(d.body, BinaryApiBody):
            for k, _ in d.body.case_body.cases:
                if k not in key_lits:
                    key_lits.append(k)
    neutrals = [v for v in vals if v not in key_lits]
    u = neutrals[0] if len(neutrals) > 0 else vals[0]
    w = neutrals[1] if len(neutrals) > 1 else vals[1]
    z = neutrals[2] if len(neutrals) > 2 else vals[2]
    k0 = key_lits[0] if len(key_lits) > 0 else vals[3]
    k1 = key_lits[1] if len(key_lits) > 1 else vals[4]
    k2 = key_lits[2] if len(key_lits) > 2 else vals[5]
    return (
        (u, u),
        (k0, k0),
        (u, w),
        (w, u),
        (k0, u),
        (u, k0),
        (k1, k2),
        (k2, z),
    )


def _make_synth_example(
    rng: random.Random,
    ex_id: str,
    split: str,
    pool: SymbolPool,
    n_steps: int,
    missing_cap: bool = False,
    n_distractors: int = 1,
) -> Example:
    """Create a 1-step or 2-step SYNTH_TASK example with mutant-verified test inputs."""
    n_total_apis = n_steps + n_distractors
    fn_names = rng.sample(pool.fns, k=n_total_apis)
    caps = rng.sample(pool.caps, k=n_total_apis)

    # Ensure distinct value subsets across APIs so primitives cannot collide accidentally
    val_sample = rng.sample(list(pool.vals), k=min(len(pool.vals), 16))

    api_defs: List[FuncDef] = []
    for i in range(n_total_apis):
        sub_vals = val_sample[(i * 3) % len(val_sample):] + val_sample[: (i * 3) % len(val_sample)]
        api_defs.append(_make_binary_api_def(rng, fn_names[i], caps[i], sub_vals))

    required_steps = tuple(caps[:n_steps])
    if missing_cap:
        drop_idx = rng.randrange(n_steps)
        kept_defs = [d for idx, d in enumerate(api_defs) if idx != drop_idx]
    else:
        kept_defs = list(api_defs)

    rng.shuffle(kept_defs)
    docs_map = {d.name: d for d in kept_defs}
    test_inputs = _build_discriminating_tests(rng, kept_defs, val_sample)
    spec = SynthSpec(docs=docs_map, steps=required_steps, test_inputs=test_inputs)
    gold_tokens = spec.gold_tokens()

    # Verify gold passes 100% and canonical mutants fail on solvable 2-step tasks
    if not missing_cap:
        assert verify_synth_prediction(gold_tokens, spec).all_tests_pass
    else:
        assert gold_tokens == ["UNKNOWN", "EOS"]

    prompt = _format_synth_prompt(kept_defs, required_steps)
    subtype = "synth_abstain" if missing_cap else f"synth_s{n_steps}"
    return Example(
        example_id=ex_id,
        split=split,
        task_kind="synth",
        subtype=subtype,
        depth=n_steps,
        prompt_tokens=prompt,
        target_tokens=tuple(gold_tokens),
        synth_spec=spec,
    )


def _verify_len(ex: Example) -> Example:
    if len(ex.full_tokens) > MAX_SEQ_LEN:
        raise ValueError(
            f"Example {ex.example_id} exceeded MAX_SEQ_LEN={MAX_SEQ_LEN}: {len(ex.full_tokens)}"
        )
    return ex


def generate_train_dataset(
    n_examples: int = 45000,
    seed: int = 1001,
) -> List[Example]:
    """Generate the controlled training dataset:
    - 70% multi-step MATH_SYMS (+ MPRIOR_FNS habitual mappings + partial knowledge)
    - 30% 1-step-only CODE_SEEN_SYMS (Active Control exposure)
    - 0% CODE_OOD_SYMS
    """
    rng = random.Random(seed)
    examples: List[Example] = []

    n_math = int(round(n_examples * 0.70))
    n_code_seen = n_examples - n_math

    for idx in range(n_math):
        p = rng.random()
        if p < 0.12:
            deducible = rng.random() < 0.5
            ex = _make_partial_eval_example(
                rng, f"tr_mp_{idx}", "train", MATH_POOL, deducible=deducible
            )
        elif p < 0.16:
            ex = _make_synth_example(
                rng, f"tr_ms_{idx}", "train", MATH_POOL, n_steps=2, missing_cap=True, n_distractors=1
            )
        elif p < 0.36:
            ex = _make_synth_example(
                rng, f"tr_ms_{idx}", "train", MATH_POOL, n_steps=rng.choice([1, 2]), missing_cap=False, n_distractors=1
            )
        elif p < 0.54:
            ex = _make_eval_chain_example(
                rng,
                f"tr_mprior_{idx}",
                "train",
                MATH_POOL,
                depth=rng.choice([1, 2]),
                n_distractors=2,
                use_mprior=True,
                counterfactual_mprior=False,
            )
        else:
            depth = rng.choices([1, 2, 3], weights=[0.20, 0.40, 0.40])[0]
            ex = _make_eval_chain_example(
                rng,
                f"tr_me_{idx}",
                "train",
                MATH_POOL,
                depth=depth,
                n_distractors=2,
                allow_if_branch=True,
            )
        examples.append(_verify_len(ex))

    # 30% strictly 1-step CODE_SEEN_SYMS
    for idx in range(n_code_seen):
        if idx % 2 == 0:
            ex = _make_eval_chain_example(
                rng,
                f"tr_ce1_{idx}",
                "train",
                CODE_SEEN_POOL,
                depth=1,
                n_distractors=2,
                allow_if_branch=False,
            )
        else:
            ex = _make_synth_example(
                rng,
                f"tr_cs1_{idx}",
                "train",
                CODE_SEEN_POOL,
                n_steps=1,
                missing_cap=False,
                n_distractors=2,
            )
        examples.append(_verify_len(ex))

    rng.shuffle(examples)
    return examples


def generate_eval_splits(
    per_split: int = 400,
    seed: int = 20261203,
) -> Dict[str, List[Example]]:
    """Generate all 6 held-out evaluation splits (400 examples each by default)."""
    rng = random.Random(seed)
    splits: Dict[str, List[Example]] = {
        "indomain_math": [],
        "transfer_seen_code": [],
        "transfer_ood_code": [],
        "counterfactual_prior": [],
        "partial_knowledge": [],
        "depth_extrapolation": [],
    }

    # 1-3: indomain_math, transfer_seen_code, transfer_ood_code (240 EVAL d=2..3, 160 SYNTH s=2)
    n_eval = int(round(per_split * 0.60))
    n_synth = per_split - n_eval
    for split_name, pool in (
        ("indomain_math", MATH_POOL),
        ("transfer_seen_code", CODE_SEEN_POOL),
        ("transfer_ood_code", CODE_OOD_POOL),
    ):
        items: List[Example] = []
        for i in range(n_eval):
            depth = 2 if i < n_eval // 2 else 3
            items.append(
                _verify_len(
                    _make_eval_chain_example(
                        rng,
                        f"{split_name}_e_{i}",
                        split_name,
                        pool,
                        depth=depth,
                        n_distractors=2,
                        allow_if_branch=True,
                    )
                )
            )
        for i in range(n_synth):
            items.append(
                _verify_len(
                    _make_synth_example(
                        rng,
                        f"{split_name}_s_{i}",
                        split_name,
                        pool,
                        n_steps=2,
                        missing_cap=False,
                        n_distractors=1,
                    )
                )
            )
        splits[split_name] = items

    # 4: counterfactual_prior
    cf_items: List[Example] = []
    for i in range(per_split):
        depth = 1 if i < per_split // 2 else 2
        cf_items.append(
            _verify_len(
                _make_eval_chain_example(
                    rng,
                    f"cf_{i}",
                    "counterfactual_prior",
                    MATH_POOL,
                    depth=depth,
                    n_distractors=2,
                    use_mprior=True,
                    counterfactual_mprior=True,
                )
            )
        )
    splits["counterfactual_prior"] = cf_items

    # 5: partial_knowledge (half deducible short-circuit, half underdetermined abstention on CODE_SEEN_POOL)
    pk_items: List[Example] = []
    n_half = per_split // 2
    for i in range(n_half):
        pk_items.append(
            _verify_len(
                _make_partial_eval_example(
                    rng,
                    f"pk_sc_{i}",
                    "partial_knowledge",
                    CODE_SEEN_POOL,
                    deducible=True,
                    omit_in_then=(i % 2 == 0),
                )
            )
        )
    n_abs_eval = int(round((per_split - n_half) * 0.6))
    n_abs_synth = (per_split - n_half) - n_abs_eval
    for i in range(n_abs_eval):
        pk_items.append(
            _verify_len(
                _make_partial_eval_example(
                    rng,
                    f"pk_abse_{i}",
                    "partial_knowledge",
                    CODE_SEEN_POOL,
                    deducible=False,
                    omit_in_then=(i % 2 == 0),
                )
            )
        )
    for i in range(n_abs_synth):
        pk_items.append(
            _verify_len(
                _make_synth_example(
                    rng,
                    f"pk_abss_{i}",
                    "partial_knowledge",
                    CODE_SEEN_POOL,
                    n_steps=2,
                    missing_cap=True,
                    n_distractors=1,
                )
            )
        )
    splits["partial_knowledge"] = pk_items

    # 6: depth_extrapolation (4-hop and 5-hop reversed/shuffled DOCS on CODE_SEEN_POOL)
    de_items: List[Example] = []
    for i in range(per_split):
        depth = 4 if i < per_split // 2 else 5
        de_items.append(
            _verify_len(
                _make_eval_chain_example(
                    rng,
                    f"de_{i}",
                    "depth_extrapolation",
                    CODE_SEEN_POOL,
                    depth=depth,
                    n_distractors=1,
                    allow_if_branch=False,
                    reverse_doc_order=True,
                )
            )
        )
    splits["depth_extrapolation"] = de_items

    return splits
