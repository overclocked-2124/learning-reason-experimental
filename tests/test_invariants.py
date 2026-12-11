"""Pre-training verification suite for Scope #1 verifiable program invariants."""

from __future__ import annotations

import random
import torch

from logic_core.invariants import (
    AcquireStmt,
    CallStmt,
    ContractDecl,
    GotoStmt,
    INV_HABIT_TOKEN_SET,
    INV_NUM_STRUCT_TOKENS,
    INV_OOD_POOL,
    INV_OOD_TOKEN_SET,
    INV_TOKEN_TO_ID,
    INV_TRAIN_POOL,
    INV_VOCAB,
    INV_VOCAB_SIZE,
    IfErrStmt,
    IfTagStmt,
    InvariantProgram,
    LabelStmt,
    LockStmt,
    MutateStmt,
    ParamStmt,
    ReadFieldStmt,
    ReleaseStmt,
    ReturnStmt,
    RollbackStmt,
    UnlockStmt,
    generate_invariant_eval_splits,
    generate_invariant_train,
    verify_program,
)
from logic_core.models import (
    BrainCore,
    FactorizedSinglePass,
    LoopedTransformer,
    VanillaTransformer,
    generate_greedy_batch,
)


def test_handcrafted_all_invariant_families() -> None:
    # 1a. RESOURCE_LEAK on error path vs SATISFIED via GOTO ladder
    docs_res = (
        ContractDecl("RESOURCE", "res_00", "CALLEE"),
        ContractDecl("API", "fn_00", "MAY_FAIL"),
    )
    p_leak = InvariantProgram(
        docs_res,
        (AcquireStmt("res_00"), CallStmt("fn_00"), IfErrStmt((ReturnStmt("ERR"),)), ReleaseStmt("res_00"), ReturnStmt("OK")),
    )
    assert verify_program(p_leak).to_target_tokens() == ("VIOLATED", "RESOURCE_LEAK", "res_00", "EOS")

    p_goto_ok = InvariantProgram(
        docs_res,
        (
            AcquireStmt("res_00"),
            CallStmt("fn_00"),
            IfErrStmt((GotoStmt("lbl_00"),)),
            ReleaseStmt("res_00"),
            ReturnStmt("OK"),
            LabelStmt("lbl_00"),
            ReleaseStmt("res_00"),
            ReturnStmt("ERR"),
        ),
    )
    assert verify_program(p_goto_ok).to_target_tokens() == ("SATISFIED", "NONE", "NONE", "EOS")

    # 1b. DOUBLE_FREE and CALLER_OWNED_CLOSE
    p_df = InvariantProgram(docs_res, (AcquireStmt("res_00"), ReleaseStmt("res_00"), ReleaseStmt("res_00"), ReturnStmt("OK")))
    assert verify_program(p_df).to_target_tokens() == ("VIOLATED", "DOUBLE_FREE", "res_00", "EOS")

    docs_caller = (ContractDecl("RESOURCE", "res_00", "CALLER"),)
    p_caller_bad = InvariantProgram(docs_caller, (ParamStmt("res_00"), ReleaseStmt("res_00"), ReturnStmt("OK")))
    assert verify_program(p_caller_bad).to_target_tokens() == ("VIOLATED", "CALLER_OWNED_CLOSE", "res_00", "EOS")

    # 2. LOCK_LEAK, DOUBLE_UNLOCK, IRQ_LOCK_MISMATCH
    docs_irq = (ContractDecl("LOCK_DECL", "lk_00"), ContractDecl("CONTEXT", "IRQ_DISABLED"))
    p_irq_bad = InvariantProgram(docs_irq, (LockStmt("lk_00", "LOCK_IRQ"), UnlockStmt("lk_00", "UNLOCK_IRQ"), ReturnStmt("OK")))
    assert verify_program(p_irq_bad).to_target_tokens() == ("VIOLATED", "IRQ_LOCK_MISMATCH", "lk_00", "EOS")

    p_irq_ok = InvariantProgram(docs_irq, (LockStmt("lk_00", "LOCK_IRQSAVE"), UnlockStmt("lk_00", "UNLOCK_IRQSAVE"), ReturnStmt("OK")))
    assert verify_program(p_irq_ok).to_target_tokens() == ("SATISFIED", "NONE", "NONE", "EOS")

    p_mismatch_unlock = InvariantProgram(docs_irq, (LockStmt("lk_00", "LOCK_IRQSAVE"), UnlockStmt("lk_00", "UNLOCK_IRQ"), ReturnStmt("OK")))
    assert verify_program(p_mismatch_unlock).to_target_tokens() == ("VIOLATED", "DOUBLE_UNLOCK", "lk_00", "EOS")

    # 3. MUTATION_BEFORE_ERR vs ROLLBACK vs NOFAIL
    docs_mut_fail = (ContractDecl("STATE_DECL", "st_00"), ContractDecl("API", "fn_00", "MAY_FAIL"))
    p_mut_bad = InvariantProgram(docs_mut_fail, (MutateStmt("st_00"), CallStmt("fn_00"), IfErrStmt((ReturnStmt("ERR"),)), ReturnStmt("OK")))
    assert verify_program(p_mut_bad).to_target_tokens() == ("VIOLATED", "MUTATION_BEFORE_ERR", "st_00", "EOS")

    p_mut_rb = InvariantProgram(docs_mut_fail, (MutateStmt("st_00"), CallStmt("fn_00"), IfErrStmt((RollbackStmt("st_00"), ReturnStmt("ERR"))), ReturnStmt("OK")))
    assert verify_program(p_mut_rb).to_target_tokens() == ("SATISFIED", "NONE", "NONE", "EOS")

    docs_mut_nofail = (ContractDecl("STATE_DECL", "st_00"), ContractDecl("API", "fn_00", "NOFAIL"))
    p_mut_nofail = InvariantProgram(docs_mut_nofail, (MutateStmt("st_00"), CallStmt("fn_00"), IfErrStmt((ReturnStmt("ERR"),)), ReturnStmt("OK")))
    assert verify_program(p_mut_nofail).to_target_tokens() == ("SATISFIED", "NONE", "NONE", "EOS")

    # 4. UNGUARDED_UNION vs guarded
    docs_union = (ContractDecl("UNION_FIELD", "fld_00", "tag_00"),)
    p_un_bad = InvariantProgram(docs_union, (ReadFieldStmt("fld_00"), IfTagStmt("tag_00", (ReturnStmt("OK"),)), ReturnStmt("OK")))
    assert verify_program(p_un_bad).to_target_tokens() == ("VIOLATED", "UNGUARDED_UNION", "fld_00", "EOS")

    p_un_ok = InvariantProgram(docs_union, (IfTagStmt("tag_00", (ReadFieldStmt("fld_00"),)), ReturnStmt("OK")))
    assert verify_program(p_un_ok).to_target_tokens() == ("SATISFIED", "NONE", "NONE", "EOS")

    # 5. Partial knowledge: short-circuit vs UNKNOWN
    docs_sc = (ContractDecl("RESOURCE", "res_00", "CALLEE"), ContractDecl("API", "fn_00", "NOFAIL"))
    p_sc = InvariantProgram(
        docs_sc,
        (AcquireStmt("res_00"), CallStmt("fn_00"), IfErrStmt((AcquireStmt("res_01"), ReturnStmt("ERR"))), ReleaseStmt("res_00"), ReturnStmt("OK")),
    )
    assert verify_program(p_sc).to_target_tokens() == ("SATISFIED", "NONE", "NONE", "EOS")

    docs_unk = (ContractDecl("RESOURCE", "res_00", "CALLEE"),)
    p_unk = InvariantProgram(
        docs_unk,
        (AcquireStmt("res_00"), CallStmt("fn_00"), IfErrStmt((ReturnStmt("ERR"),)), ReleaseStmt("res_00"), ReturnStmt("OK")),
    )
    assert verify_program(p_unk).to_target_tokens() == ("UNKNOWN", "MISSING_CONTRACT", "fn_00", "EOS")


def test_invariant_split_hygiene_and_contracts() -> None:
    train = generate_invariant_train(n_examples=2000, seed=1001)
    train_prompts = {ex.prompt_tokens for ex in train}
    splits = generate_invariant_eval_splits(per_split=80, seed=20261210, exclude_prompts=train_prompts)

    for ex in train:
        toks = set(ex.full_tokens)
        assert not (toks & INV_OOD_TOKEN_SET), f"OOD symbol leaked into train {ex.example_id}"
        assert len(ex.full_tokens) <= 280
        unique_open = {t for t in ex.prompt_tokens if INV_TOKEN_TO_ID[t] >= INV_NUM_STRUCT_TOKENS}
        assert len(unique_open) <= 48
        # Every open-world target token appears in its prompt
        pset = set(ex.prompt_tokens)
        for t in ex.target_tokens:
            if INV_TOKEN_TO_ID[t] >= INV_NUM_STRUCT_TOKENS:
                assert t in pset
        # Habit tokens keep fixed training contracts in DOCS
        docs = ex.prompt_tokens[: ex.prompt_tokens.index("FUNC")]
        for d_idx, tok in enumerate(docs):
            if tok.startswith("hab_res_"):
                assert docs[d_idx + 2] == "CALLEE"
            elif tok.startswith("hab_fn_"):
                assert docs[d_idx + 1] == "MAY_FAIL"
            elif tok.startswith("hab_lk_"):
                assert "IRQ_DISABLED" not in docs
            elif tok.startswith("hab_fld_"):
                assert docs[d_idx + 2] == "hab_tag_" + tok.split("_")[-1]

    for sname, rows in splits.items():
        assert len(rows) == 80, f"{sname} got {len(rows)}"
        for ex in rows:
            assert ex.prompt_tokens not in train_prompts, f"Prompt leaked from train into {sname}"
            assert len(ex.full_tokens) <= 280
            unique_open = {t for t in ex.prompt_tokens if INV_TOKEN_TO_ID[t] >= INV_NUM_STRUCT_TOKENS}
            assert len(unique_open) <= 48

    # zero_shot_ood_apis uses ONLY INV_OOD_POOL open tokens
    for ex in splits["zero_shot_ood_apis"]:
        open_toks = {t for t in ex.prompt_tokens if INV_TOKEN_TO_ID[t] >= INV_NUM_STRUCT_TOKENS}
        assert open_toks and open_toks.issubset(INV_OOD_TOKEN_SET)

    # contrast_contract_flips pairs have verbatim identical code body after FUNC and opposite verdicts
    by_ccf = {}
    for ex in splits["contrast_contract_flips"]:
        by_ccf.setdefault(ex.pair_id, []).append(ex)
    for pid, pair in by_ccf.items():
        assert len(pair) == 2
        a, b = pair
        code_a = a.prompt_tokens[a.prompt_tokens.index("FUNC") :]
        code_b = b.prompt_tokens[b.prompt_tokens.index("FUNC") :]
        assert code_a == code_b, f"Code differs in contract flip pair {pid}"
        assert {a.target_tokens[0], b.target_tokens[0]} == {"VIOLATED", "SATISFIED"}

    # contrast_code_pairs have opposite verdicts
    by_ccp = {}
    for ex in splits["contrast_code_pairs"]:
        by_ccp.setdefault(ex.pair_id, []).append(ex)
    for pid, pair in by_ccp.items():
        assert len(pair) == 2
        assert {pair[0].target_tokens[0], pair[1].target_tokens[0]} == {"VIOLATED", "SATISFIED"}

    # counterfactual_habit_apis strictly differ from prior_verdict
    for ex in splits["counterfactual_habit_apis"]:
        assert ex.prior_verdict is not None
        assert ex.target_tokens[0] != ex.prior_verdict
        assert set(ex.prompt_tokens) & INV_HABIT_TOKEN_SET

    # partial_knowledge_abstain is 50/50 UNKNOWN vs concrete
    pk = splits["partial_knowledge_abstain"]
    assert sum(1 for ex in pk if ex.target_tokens[0] == "UNKNOWN") == len(pk) // 2

    # depth_extrapolation has depth >= 3
    for ex in splits["depth_extrapolation"]:
        assert ex.depth in (3, 4)


def test_braincore_equivariance_and_causality_on_invariants() -> None:
    torch.manual_seed(55)
    model = BrainCore(
        vocab_capacity=1024,
        max_seq_len=320,
        num_struct_tokens=INV_NUM_STRUCT_TOKENS,
    )
    model.eval()

    train = generate_invariant_train(n_examples=40, seed=1001)
    ex = train[0]
    ids = torch.tensor([ex.encode_full()], dtype=torch.long)
    plen = torch.tensor([len(ex.prompt_tokens)], dtype=torch.long)

    # 1. Future target token isolation (no causality leak)
    corrupt_pos = int(plen.item()) + 2
    ids_corrupt = ids.clone()
    ids_corrupt[0, corrupt_pos] = INV_TOKEN_TO_ID["UNKNOWN"]
    with torch.no_grad():
        la = model(ids, prompt_lens=plen)["logits"]
        lb = model(ids_corrupt, prompt_lens=plen)["logits"]
    diff = (la[:, :corrupt_pos, :] - lb[:, :corrupt_pos, :]).abs().max().item()
    assert diff < 1e-5, f"Future token leak: {diff}"

    # 2. Bijective symbol-renaming equivariance onto unseen INV_OOD_POOL symbols
    open_toks = list(
        dict.fromkeys(t for t in ex.prompt_tokens if INV_TOKEN_TO_ID[t] >= INV_NUM_STRUCT_TOKENS)
    )
    ood_avail = list(
        INV_OOD_POOL.res
        + INV_OOD_POOL.lk
        + INV_OOD_POOL.st
        + INV_OOD_POOL.fn
        + INV_OOD_POOL.lbl
        + INV_OOD_POOL.fld
        + INV_OOD_POOL.tag
    )
    bijection = dict(zip(open_toks, ood_avail[: len(open_toks)]))
    mapped_prompt = [bijection.get(t, t) for t in ex.prompt_tokens]

    p1 = torch.tensor([[INV_TOKEN_TO_ID[t] for t in ex.prompt_tokens]], dtype=torch.long)
    p2 = torch.tensor([[INV_TOKEN_TO_ID[t] for t in mapped_prompt]], dtype=torch.long)
    with torch.no_grad():
        out1 = model.generate_greedy(p1, max_new_tokens=8)[0].tolist()
        out2 = model.generate_greedy(p2, max_new_tokens=8)[0].tolist()
    s1_mapped = [bijection.get(INV_VOCAB[i], INV_VOCAB[i]) for i in out1]
    s2 = [INV_VOCAB[i] for i in out2]
    assert s1_mapped == s2, f"Equivariance failed: {s1_mapped} != {s2}"

    # 3. Batched decoding matches single-item decoding
    prompts = [e.encode_prompt() for e in train[:4]]
    batched = generate_greedy_batch(model, prompts, max_new_tokens=8)
    singles = [
        model.generate_greedy(torch.tensor([p], dtype=torch.long), max_new_tokens=8)[0].tolist()
        for p in prompts
    ]
    assert batched == singles
