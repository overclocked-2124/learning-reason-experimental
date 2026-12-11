"""Pre-training verification suite (DSL mutants, split hygiene, causality, OOD invariance)."""

from __future__ import annotations

import copy
import random
import pytest
import torch

from logic_core.dataset import (
    CODE_OOD_POOL,
    CODE_SEEN_POOL,
    MATH_POOL,
    MPRIOR_FNS,
    TOKEN_TO_ID,
    VOCAB_SIZE,
    generate_eval_splits,
    generate_train_dataset,
)
from logic_core.dsl import (
    BinaryApiBody,
    CallExpr,
    CaseBody,
    FuncDef,
    NUM_STRUCT_TOKENS,
    SynthSpec,
    VarExpr,
    evaluate_query_tokens,
    expr_to_tokens,
    parse_docs,
    verify_synth_prediction,
)
from logic_core.models import (
    BrainCore,
    FactorizedSinglePass,
    LoopedTransformer,
    VanillaTransformer,
    generate_greedy_batch,
)


def test_dsl_eval_and_short_circuit() -> None:
    doc_toks = (
        "DOCS DEF f1 ( X ) : CASE X == mval_00 -> mval_01 | DEFAULT -> mval_02 ; "
        "DEF f2 ( X ) : IF f1 ( X ) == mval_01 THEN mval_05 ELSE missing_fn ( X ) ;"
    ).split()
    # Condition true -> short-circuits away from missing_fn -> mval_05
    assert evaluate_query_tokens(doc_toks, "f2 ( mval_00 )".split()) == "mval_05"
    # Condition false -> executes missing_fn -> UNKNOWN
    assert evaluate_query_tokens(doc_toks, "f2 ( mval_03 )".split()) == "UNKNOWN"


def test_synth_gold_and_mutants_kill() -> None:
    rng = random.Random(77)
    d1 = FuncDef(
        name="api_a",
        params=("X", "Y"),
        cap_tag="cap_a",
        arg_order="SWAP_ARGS",
        body=BinaryApiBody(
            tie_rule="TIE_ZERO",
            tie_zero_val="cval_09",
            case_body=CaseBody("X", (("cval_01", "cval_10"), ("cval_02", "cval_11")), VarExpr("X")),
        ),
    )
    d2 = FuncDef(
        name="api_b",
        params=("X", "Y"),
        cap_tag="cap_b",
        arg_order="KEEP_ARGS",
        body=BinaryApiBody(
            tie_rule="TIE_FIRST",
            tie_zero_val=None,
            case_body=CaseBody("Y", (("cval_03", "cval_12"), ("cval_04", "cval_13")), VarExpr("X")),
        ),
    )
    d_dist = FuncDef(
        name="api_dist",
        params=("X", "Y"),
        cap_tag="cap_dist",
        arg_order="KEEP_ARGS",
        body=BinaryApiBody(
            tie_rule="TIE_ZERO",
            tie_zero_val="cval_14",
            case_body=CaseBody("X", (("cval_05", "cval_15"),), VarExpr("X")),
        ),
    )
    del rng
    spec = SynthSpec(
        docs={"api_a": d1, "api_b": d2, "api_dist": d_dist},
        steps=("cap_a", "cap_b"),
        test_inputs=(
            ("cval_00", "cval_00"),
            ("cval_01", "cval_01"),
            ("cval_00", "cval_03"),
            ("cval_03", "cval_00"),
            ("cval_01", "cval_00"),
            ("cval_00", "cval_01"),
            ("cval_01", "cval_03"),
            ("cval_03", "cval_02"),
        ),
    )
    gold = spec.gold_tokens()
    # api_a has SWAP_ARGS so inner call must be api_a(ARG1, ARG0)
    assert gold == "RETURN api_b ( api_a ( ARG1 , ARG0 ) , ARG1 ) EOS".split()
    assert verify_synth_prediction(gold, spec).all_tests_pass

    # Mutant 1: wrong arg order on api_a
    m_arg = "RETURN api_b ( api_a ( ARG0 , ARG1 ) , ARG1 ) EOS".split()
    res_arg = verify_synth_prediction(m_arg, spec)
    assert not res_arg.all_tests_pass
    assert res_arg.error_class == "wrong_arg_order"

    # Mutant 2: wrong arg order on api_b
    m_arg2 = "RETURN api_b ( ARG1 , api_a ( ARG1 , ARG0 ) ) EOS".split()
    res_arg2 = verify_synth_prediction(m_arg2, spec)
    assert not res_arg2.all_tests_pass
    assert res_arg2.error_class == "wrong_arg_order"

    # Mutant 3: wrong composition (swapped steps)
    m_comp = "RETURN api_a ( api_b ( ARG0 , ARG1 ) , ARG1 ) EOS".split()
    res_comp = verify_synth_prediction(m_comp, spec)
    assert not res_comp.all_tests_pass
    assert res_comp.error_class == "wrong_composition"

    # Mutant 4: distractor API
    m_dist = "RETURN api_dist ( api_a ( ARG1 , ARG0 ) , ARG1 ) EOS".split()
    assert not verify_synth_prediction(m_dist, spec).all_tests_pass

    # Mutant 5: syntax error and false abstention
    assert verify_synth_prediction(["RETURN", "api_b", "("], spec).error_class == "syntax_error"
    assert verify_synth_prediction(["UNKNOWN", "EOS"], spec).error_class == "wrong_abstention"


def test_split_hygiene_and_contracts() -> None:
    train = generate_train_dataset(n_examples=2000, seed=1001)
    splits = generate_eval_splits(per_split=80, seed=20261203)

    ood_set = set(CODE_OOD_POOL.vals + CODE_OOD_POOL.fns + CODE_OOD_POOL.caps)
    code_seen_set = set(CODE_SEEN_POOL.vals + CODE_SEEN_POOL.fns + CODE_SEEN_POOL.caps)

    for ex in train:
        tok_set = set(ex.full_tokens)
        # 1. Zero CODE_OOD_SYMS in train
        assert not (tok_set & ood_set), f"OOD symbol leaked into train {ex.example_id}"
        # 2. CODE_SEEN_SYMS appear ONLY in 1-step direct lookup (no depth>=2, no branching EVAL, no UNKNOWN)
        if tok_set & code_seen_set:
            assert ex.depth == 1
            assert ex.subtype in ("eval_chain_d1", "synth_s1")
            if ex.task_kind == "eval":
                assert "IF" not in tok_set
            assert "UNKNOWN" not in tok_set
            assert "STEP2" not in tok_set
        # 3. Every open-world target token appears in its prompt
        prompt_set = set(ex.prompt_tokens)
        for t in ex.target_tokens:
            if TOKEN_TO_ID[t] >= NUM_STRUCT_TOKENS:
                assert t in prompt_set, f"Target {t} missing from prompt in {ex.example_id}"

    # Counterfactual prior answers must strictly differ from training prior answers
    for ex in splits["counterfactual_prior"]:
        assert ex.prior_answer is not None
        assert ex.target_tokens[0] != ex.prior_answer

    # Partial knowledge split must have exact 50/50 concrete vs UNKNOWN
    pk = splits["partial_knowledge"]
    n_unk = sum(1 for ex in pk if ex.target_tokens[0] == "UNKNOWN")
    assert n_unk == len(pk) // 2

    # Depth extrapolation must be 4 or 5 hops
    for ex in splits["depth_extrapolation"]:
        assert ex.depth in (4, 5)


@pytest.mark.parametrize(
    "model_cls",
    [VanillaTransformer, LoopedTransformer, FactorizedSinglePass, BrainCore],
)
def test_causal_masking_no_future_leak(model_cls) -> None:
    """Modifying a future target token must NEVER affect logits for earlier target positions."""
    torch.manual_seed(123)
    if model_cls in (VanillaTransformer, LoopedTransformer):
        model = model_cls(vocab_size=VOCAB_SIZE)
    else:
        model = model_cls(vocab_capacity=512)
    model.eval()

    splits = generate_eval_splits(per_split=10, seed=99)
    synth_ex = next(ex for ex in splits["indomain_math"] if ex.task_kind == "synth")
    ids = torch.tensor([synth_ex.encode_full()], dtype=torch.long)
    plen = torch.tensor([len(synth_ex.prompt_tokens)], dtype=torch.long)
    assert len(synth_ex.target_tokens) >= 4

    # Corrupt target token at prompt_len + 2; check logits at positions [0 .. prompt_len + 1]
    corrupt_pos = int(plen.item()) + 2
    ids_corrupt = ids.clone()
    ids_corrupt[0, corrupt_pos] = TOKEN_TO_ID["UNKNOWN"]

    with torch.no_grad():
        logits_a = model(ids, prompt_lens=plen)["logits"]
        logits_b = model(ids_corrupt, prompt_lens=plen)["logits"]

    diff = (logits_a[:, :corrupt_pos, :] - logits_b[:, :corrupt_pos, :]).abs().max().item()
    assert diff < 1e-5, f"{model_cls.__name__} leaked future token across causality boundary: diff={diff}"


def test_braincore_symbol_renaming_equivariance() -> None:
    """Replacing open-world symbols with unseen OOD symbols yields exact bijective predictions."""
    torch.manual_seed(55)
    model = BrainCore(vocab_capacity=512)
    model.eval()

    splits = generate_eval_splits(per_split=10, seed=11)
    ex_math = next(ex for ex in splits["indomain_math"] if ex.task_kind == "synth")

    # Build a bijection from MATH_POOL symbols in ex_math to unseen CODE_OOD_POOL symbols
    math_open = [t for t in ex_math.prompt_tokens if TOKEN_TO_ID[t] >= NUM_STRUCT_TOKENS]
    unique_math = list(dict.fromkeys(math_open))
    ood_pool = list(CODE_OOD_POOL.vals + CODE_OOD_POOL.fns + CODE_OOD_POOL.caps)
    assert len(unique_math) <= len(ood_pool)
    bijection = dict(zip(unique_math, ood_pool[: len(unique_math)]))

    mapped_prompt = [bijection.get(t, t) for t in ex_math.prompt_tokens]
    p1 = torch.tensor([[TOKEN_TO_ID[t] for t in ex_math.prompt_tokens]], dtype=torch.long)
    p2 = torch.tensor([[TOKEN_TO_ID[t] for t in mapped_prompt]], dtype=torch.long)

    with torch.no_grad():
        out1 = model.generate_greedy(p1, max_new_tokens=16)[0].tolist()
        out2 = model.generate_greedy(p2, max_new_tokens=16)[0].tolist()

    # Map generated open-world tokens from out1 via bijection and compare to out2
    from logic_core.dataset import VOCAB

    str1_mapped = [bijection.get(VOCAB[i], VOCAB[i]) for i in out1]
    str2 = [VOCAB[i] for i in out2]
    assert str1_mapped == str2, f"Bijection equivariance failed: {str1_mapped} != {str2}"


@pytest.mark.parametrize("model_cls", [VanillaTransformer, BrainCore])
def test_batched_greedy_matches_single_item(model_cls) -> None:
    """Right-padded cursor-indexed batch decoding must match single-item greedy decoding."""
    torch.manual_seed(7)
    model = (
        model_cls(vocab_size=VOCAB_SIZE)
        if model_cls is VanillaTransformer
        else model_cls(vocab_capacity=512)
    )
    model.eval()
    splits = generate_eval_splits(per_split=6, seed=321)
    prompts = [ex.encode_prompt() for ex in splits["indomain_math"][:4]]
    assert len({len(p) for p in prompts}) >= 2  # mixed lengths

    batched = generate_greedy_batch(model, prompts, max_new_tokens=14)
    singles = [
        model.generate_greedy(torch.tensor([p], dtype=torch.long), max_new_tokens=14)[0].tolist()
        for p in prompts
    ]
    assert batched == singles
