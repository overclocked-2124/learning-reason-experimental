"""Unit and invariance tests for H1 (RoPEHopfieldCore), H2 (BipartiteEntityCore), H3 (NeuralStateMachineCore)."""

from __future__ import annotations

import pytest
import torch

from logic_core.invariants import (
    INV_NUM_STRUCT_TOKENS,
    INV_OOD_POOL,
    INV_TOKEN_TO_ID,
    INV_VOCAB,
    generate_invariant_train,
)
from logic_core.models import count_trainable_parameters
from logic_core.novel_cores import (
    BipartiteEntityCore,
    NeuralStateMachineCore,
    RoPEHopfieldCore,
    generate_greedy_episodic_batch,
)


def _make_model(cls):
    return cls(
        vocab_capacity=1024,
        max_slots=64,
        num_struct_tokens=INV_NUM_STRUCT_TOKENS,
    )


@pytest.mark.parametrize("model_cls", [RoPEHopfieldCore, BipartiteEntityCore, NeuralStateMachineCore])
def test_novel_core_param_budget_and_causality(model_cls) -> None:
    torch.manual_seed(42)
    model = _make_model(model_cls)
    model.eval()
    n_params = count_trainable_parameters(model)
    assert 1_000_000 <= n_params <= 2_200_000, f"{model_cls.name} params={n_params:,} outside [1.0M, 2.2M]"

    train = generate_invariant_train(n_examples=12, seed=1001)
    ex = next(e for e in train if e.target_tokens[0] == "VIOLATED")
    ids = torch.tensor([ex.encode_full()], dtype=torch.long)
    plen = torch.tensor([len(ex.prompt_tokens)], dtype=torch.long)

    # Corrupt future target token at plen + 2; assert logits strictly before corrupt_pos are identical
    corrupt_pos = int(plen.item()) + 2
    ids_corrupt = ids.clone()
    ids_corrupt[0, corrupt_pos] = INV_TOKEN_TO_ID["UNKNOWN"]

    with torch.no_grad():
        la = model(ids, prompt_lens=plen)["logits"]
        lb = model(ids_corrupt, prompt_lens=plen)["logits"]

    diff = (la[:, :corrupt_pos, :] - lb[:, :corrupt_pos, :]).abs().max().item()
    assert diff < 1e-5, f"{model_cls.name} leaked future target token across causality boundary: diff={diff}"


@pytest.mark.parametrize("model_cls", [RoPEHopfieldCore, BipartiteEntityCore, NeuralStateMachineCore])
def test_novel_core_symbol_renaming_equivariance_and_batch_decode(model_cls) -> None:
    torch.manual_seed(77)
    model = _make_model(model_cls)
    model.eval()

    train = generate_invariant_train(n_examples=16, seed=1001)
    ex = train[0]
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
    assert s1_mapped == s2, f"{model_cls.name} OOD bijection failed: {s1_mapped} != {s2}"

    # Verify right-padded batched greedy decoding matches single-item decoding across mixed lengths
    prompts = [e.encode_prompt() for e in train[:6]]
    assert len({len(p) for p in prompts}) >= 2
    batched = generate_greedy_episodic_batch(model, prompts, max_new_tokens=8)
    singles = [
        model.generate_greedy(torch.tensor([p], dtype=torch.long), max_new_tokens=8)[0].tolist()
        for p in prompts
    ]
    assert batched == singles, f"{model_cls.name} batched greedy != singles"


@pytest.mark.parametrize("model_cls", [RoPEHopfieldCore, BipartiteEntityCore, NeuralStateMachineCore])
def test_novel_core_forward_backward_bf16_finite(model_cls) -> None:
    torch.manual_seed(9)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = _make_model(model_cls).to(device)
    model.train()

    train = generate_invariant_train(n_examples=8, seed=1001)
    max_len = max(len(e.encode_full()) for e in train)
    ids = torch.zeros((len(train), max_len), dtype=torch.long, device=device)
    plens = torch.zeros(len(train), dtype=torch.long, device=device)
    for i, e in enumerate(train):
        enc = e.encode_full()
        ids[i, : len(enc)] = torch.tensor(enc, dtype=torch.long)
        plens[i] = len(e.prompt_tokens)

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        loss = model.compute_loss(ids, prompt_lens=plens)
    assert torch.isfinite(loss), f"{model_cls.name} non-finite loss: {loss}"
    loss.backward()
    n_nonzero_grad = sum(
        1 for p in model.parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum().item() > 0
    )
    assert n_nonzero_grad > 10, f"{model_cls.name} too few parameters received nonzero grad ({n_nonzero_grad})"
