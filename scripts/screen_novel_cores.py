#!/home/sumukha/AIML-EL/.venv/bin/python
"""Step 2: Fast 1,500-step head-to-head screen of H1 (RoPEHopfieldCore),
H2 (BipartiteEntityCore), and H3 (NeuralStateMachineCore) on Scope #1 invariants.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from logic_core.invariants import (
    INV_NUM_STRUCT_TOKENS,
    InvariantExample,
    generate_invariant_eval_splits,
    generate_invariant_train,
)
from logic_core.models import count_trainable_parameters
from logic_core.novel_cores import (
    BipartiteEntityCore,
    NeuralStateMachineCore,
    RoPEHopfieldCore,
    generate_greedy_episodic_batch,
)
from run_scope1_invariants import (
    BATCH_SIZE,
    EVAL_SEED,
    LR,
    N_TRAIN,
    PER_EVAL_SPLIT,
    SPLIT_ORDER,
    TRAIN_SEED,
    _collate,
    _ids_to_tokens,
    _lr_mult,
    compute_split_metrics,
    set_seed,
)

OUT_DIR = REPO_ROOT / "runs" / "novel-cores-v3"
SCREEN_CKPT_DIR = OUT_DIR / "screen_checkpoints"
SCREEN_STEPS = 1500
SCREEN_WARMUP = 150
VOCAB_CAPACITY = 1024


def build_novel_model(name: str, device: torch.device) -> nn.Module:
    cls_map = {
        "RoPEHopfieldCore": RoPEHopfieldCore,
        "BipartiteEntityCore": BipartiteEntityCore,
        "NeuralStateMachineCore": NeuralStateMachineCore,
    }
    if name not in cls_map:
        raise ValueError(f"Unknown novel model {name}")
    return cls_map[name](
        vocab_capacity=VOCAB_CAPACITY,
        max_slots=64,
        num_struct_tokens=INV_NUM_STRUCT_TOKENS,
    ).to(device)


@torch.no_grad()
def evaluate_novel_split(
    model: nn.Module,
    examples: Sequence[InvariantExample],
    batch_size: int = 128,
    n_ticks: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[Tuple[str, ...]]]:
    model.eval()
    preds: List[Tuple[str, ...]] = []
    for s in range(0, len(examples), batch_size):
        chunk = examples[s : s + batch_size]
        prompts = [ex.encode_prompt() for ex in chunk]
        pred_seqs = generate_greedy_episodic_batch(model, prompts, max_new_tokens=8, n_ticks=n_ticks)
        preds.extend(_ids_to_tokens(seq) for seq in pred_seqs)
    return compute_split_metrics(examples, preds), preds


def train_and_eval_novel(
    model_name: str,
    train_examples: Sequence[InvariantExample],
    eval_splits: Dict[str, List[InvariantExample]],
    device: torch.device,
    steps: int = SCREEN_STEPS,
    warmup: int = SCREEN_WARMUP,
    seed: int = 42,
    ckpt_dir: Path = SCREEN_CKPT_DIR,
) -> Tuple[nn.Module, Dict[str, Any], Dict[str, List[Tuple[str, ...]]]]:
    set_seed(seed)
    model = build_novel_model(model_name, device)
    n_params = count_trainable_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.01)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    encoded = [(ex.encode_full(), len(ex.prompt_tokens)) for ex in train_examples]
    n_train = len(encoded)
    rng = random.Random(seed)
    order = list(range(n_train))
    rng.shuffle(order)
    cursor = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    loss_hist = []
    running = 0.0

    model.train()
    for step in range(1, steps + 1):
        if cursor + BATCH_SIZE > n_train:
            rng.shuffle(order)
            cursor = 0
        b_idx = order[cursor : cursor + BATCH_SIZE]
        cursor += BATCH_SIZE
        input_ids, plens = _collate([encoded[i] for i in b_idx], device)
        cur_lr = LR * _lr_mult(step - 1, warmup, steps)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss = model.compute_loss(input_ids, prompt_lens=plens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running += float(loss.item())
        if step % 500 == 0 or step == steps:
            denom = 500 if step % 500 == 0 else (step % 500)
            avg_l = running / denom
            running = 0.0
            loss_hist.append((step, round(avg_l, 4)))
            extra = ""
            if step < steps and (step % 1000 == 0 or (steps <= 1500 and step % 500 == 0)):
                m_id, _ = evaluate_novel_split(model, eval_splits["indomain_seen_apis"])
                model.train()
                extra = f" | indomain_exact={m_id['exact_acc']*100:.1f}%"
            print(f"[{model_name}|s={seed}] step {step:4d}/{steps} loss={avg_l:.4f} lr={cur_lr:.2e}{extra}", flush=True)

    train_s = time.perf_counter() - t0
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else 0.0

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"{model_name}_seed{seed}.pt")

    t_inf0 = time.perf_counter()
    split_scores: Dict[str, Any] = {}
    all_preds: Dict[str, List[Tuple[str, ...]]] = {}
    for sname in SPLIT_ORDER:
        sc, pr = evaluate_novel_split(model, eval_splits[sname])
        split_scores[sname] = sc
        all_preds[sname] = pr
    inf_s = time.perf_counter() - t_inf0
    total_eval = sum(len(eval_splits[s]) for s in SPLIT_ORDER)

    print(
        f"[{model_name}|s={seed}] done {train_s:.1f}s | params={n_params:,} | "
        f"indomain={split_scores['indomain_seen_apis']['exact_acc']*100:.1f}% | "
        f"ood={split_scores['zero_shot_ood_apis']['exact_acc']*100:.1f}% | "
        f"flip_pair={split_scores['contrast_contract_flips']['pair_exact_acc']*100:.1f}% | "
        f"cf={split_scores['counterfactual_habit_apis']['exact_acc']*100:.1f}% | "
        f"depth34={split_scores['depth_extrapolation']['exact_acc']*100:.1f}% "
        f"(fam={split_scores['depth_extrapolation']['family_exact_acc']})",
        flush=True,
    )

    payload = {
        "meta": {
            "model": model_name,
            "seed": seed,
            "params": n_params,
            "steps": steps,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "train_wall_s": round(train_s, 2),
            "eval_wall_s": round(inf_s, 2),
            "ms_per_program": round(1000.0 * inf_s / max(1, total_eval), 3),
            "peak_vram_mb": peak_mb,
            "loss_history": loss_hist,
        },
        "splits": split_scores,
    }
    return model, payload, all_preds


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Screen Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    train_examples = generate_invariant_train(n_examples=N_TRAIN, seed=TRAIN_SEED)
    train_prompts = {ex.prompt_tokens for ex in train_examples}
    eval_splits = generate_invariant_eval_splits(
        per_split=PER_EVAL_SPLIT, seed=EVAL_SEED, exclude_prompts=train_prompts
    )

    results: Dict[str, Any] = {}
    for mname in ("RoPEHopfieldCore", "BipartiteEntityCore", "NeuralStateMachineCore"):
        _, payload, _ = train_and_eval_novel(
            mname, train_examples, eval_splits, device, steps=SCREEN_STEPS, warmup=SCREEN_WARMUP, seed=42
        )
        results[mname] = payload

    out_path = OUT_DIR / "screen_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== 1,500-Step Screen Summary ===")
    print(f"{'Model':24s} | {'Params':>7s} | {'ID':>5s} | {'OOD':>5s} | {'FlipPr':>6s} | {'CF':>5s} | {'PK':>5s} | {'D3-4':>5s} | {'CoreAvg':>7s}")
    for mname, res in results.items():
        sp = res["splits"]
        core_avg = (
            sp["zero_shot_ood_apis"]["exact_acc"]
            + sp["contrast_contract_flips"]["pair_exact_acc"]
            + sp["counterfactual_habit_apis"]["exact_acc"]
            + sp["depth_extrapolation"]["exact_acc"]
        ) / 4.0
        print(
            f"{mname:24s} | {res['meta']['params']:7,d} | "
            f"{sp['indomain_seen_apis']['exact_acc']*100:4.1f}% | "
            f"{sp['zero_shot_ood_apis']['exact_acc']*100:4.1f}% | "
            f"{sp['contrast_contract_flips']['pair_exact_acc']*100:5.1f}% | "
            f"{sp['counterfactual_habit_apis']['exact_acc']*100:4.1f}% | "
            f"{sp['partial_knowledge_abstain']['exact_acc']*100:4.1f}% | "
            f"{sp['depth_extrapolation']['exact_acc']*100:4.1f}% | "
            f"{core_avg*100:6.2f}%"
        )
    print(f"Saved screen JSON to {out_path}", flush=True)


if __name__ == "__main__":
    main()
