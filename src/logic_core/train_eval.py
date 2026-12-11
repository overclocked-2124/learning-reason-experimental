"""Controlled training, strict evaluation, and recurrence-scaling harness."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from logic_core.dataset import (
    Example,
    MAX_SEQ_LEN,
    VOCAB,
    VOCAB_SIZE,
    generate_eval_splits,
    generate_train_dataset,
)
from logic_core.dsl import EOS_ID, PAD_ID, verify_synth_prediction
from logic_core.models import (
    BrainCore,
    FactorizedSinglePass,
    LoopedTransformer,
    VanillaTransformer,
    count_trainable_parameters,
    generate_greedy_batch,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _collate_encoded_batch(
    batch_items: Sequence[Tuple[List[int], int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in batch_items)
    bsz = len(batch_items)
    ids = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
    plens = torch.empty(bsz, dtype=torch.long)
    for idx, (encoded, plen) in enumerate(batch_items):
        ids[idx, : len(encoded)] = torch.tensor(encoded, dtype=torch.long)
        plens[idx] = plen
    return ids.to(device, non_blocking=True), plens.to(device, non_blocking=True)


def _lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def build_model(model_name: str, device: torch.device) -> nn.Module:
    if model_name == "VanillaTransformer":
        model: nn.Module = VanillaTransformer(vocab_size=VOCAB_SIZE, max_seq_len=MAX_SEQ_LEN + 32)
    elif model_name == "LoopedTransformer":
        model = LoopedTransformer(vocab_size=VOCAB_SIZE, max_seq_len=MAX_SEQ_LEN + 32, default_ticks=6)
    elif model_name == "FactorizedSinglePass":
        model = FactorizedSinglePass(vocab_capacity=1024, max_seq_len=MAX_SEQ_LEN + 32)
    elif model_name == "BrainCore":
        model = BrainCore(vocab_capacity=1024, max_seq_len=MAX_SEQ_LEN + 32, default_ticks=6)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    return model.to(device)


def train_model(
    model_name: str,
    train_examples: Sequence[Example],
    val_examples: Sequence[Example],
    device: torch.device,
    steps: int = 3600,
    batch_size: int = 128,
    lr: float = 6e-4,
    warmup_steps: int = 200,
    seed: int = 42,
    run_dir: Optional[Path] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    set_seed(seed)
    model = build_model(model_name, device)
    n_params = count_trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    n_train = len(train_examples)
    encoded_train = [(ex.encode_full(), len(ex.prompt_tokens)) for ex in train_examples]
    rng = random.Random(seed)
    order = list(range(n_train))
    rng.shuffle(order)
    cursor = 0

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    loss_history: List[Tuple[int, float]] = []
    running_loss = 0.0
    log_interval = 300
    eval_interval = 900

    model.train()
    for step in range(1, steps + 1):
        if cursor + batch_size > n_train:
            rng.shuffle(order)
            cursor = 0
        batch_idx = order[cursor : cursor + batch_size]
        cursor += batch_size
        batch_items = [encoded_train[i] for i in batch_idx]

        input_ids, prompt_lens = _collate_encoded_batch(batch_items, device)
        cur_lr = lr * _lr_multiplier(step - 1, warmup_steps, steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss = model.compute_loss(input_ids, prompt_lens=prompt_lens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += float(loss.item())
        if step % log_interval == 0 or step == steps:
            avg_loss = running_loss / (log_interval if step % log_interval == 0 else (step % log_interval))
            running_loss = 0.0
            loss_history.append((step, round(avg_loss, 4)))
            extra = ""
            if step % eval_interval == 0 and step < steps:
                mid_val = evaluate_split(model, val_examples, device=device, batch_size=128)
                model.train()
                extra = f" | val_math={mid_val['acc']*100:.1f}%"
            print(
                f"[{model_name}] step {step:4d}/{steps} | loss={avg_loss:.4f} | lr={cur_lr:.2e}{extra}",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t0
    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0
    )

    val_metrics = evaluate_split(model, val_examples, device=device, batch_size=128)
    print(
        f"[{model_name}] done in {train_wall_s:.1f}s | params={n_params:,} | peak_vram={peak_mem_mb} MB | indomain_math={val_metrics['acc']*100:.1f}%",
        flush=True,
    )

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), run_dir / f"{model_name}.pt")

    meta = {
        "model": model_name,
        "params": n_params,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "train_wall_s": round(train_wall_s, 2),
        "peak_vram_mb": peak_mem_mb,
        "loss_history": loss_history,
    }
    return model, meta


def _ids_to_pred_tokens(pred_ids: Sequence[int]) -> List[str]:
    toks: List[str] = []
    for tid in pred_ids:
        if tid == PAD_ID:
            continue
        if tid < len(VOCAB):
            tok = VOCAB[tid]
        else:
            tok = "PAD"
        toks.append(tok)
        if tid == EOS_ID:
            break
    return toks


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    examples: Sequence[Example],
    device: torch.device,
    batch_size: int = 128,
    n_ticks: Optional[int] = None,
) -> Dict[str, Any]:
    model.eval()
    all_preds: List[List[str]] = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        prompts = [ex.encode_prompt() for ex in chunk]
        pred_id_seqs = generate_greedy_batch(
            model,
            prompts,
            max_new_tokens=20,
            n_ticks=n_ticks,
        )
        all_preds.extend(_ids_to_pred_tokens(seq) for seq in pred_id_seqs)

    n_total = len(examples)
    n_pass = 0
    eval_total = 0
    eval_pass = 0
    synth_total = 0
    synth_pass = 0
    error_counts: Counter[str] = Counter()

    # Subtype metrics
    cf_stale_prior = 0
    pk_sc_total = pk_sc_pass = 0
    pk_abs_total = pk_abs_pass = 0
    hop4_total = hop4_pass = 0
    hop5_total = hop5_pass = 0

    for ex, pred_toks in zip(examples, all_preds):
        if ex.task_kind == "eval":
            eval_total += 1
            ok = tuple(pred_toks) == ex.target_tokens
            if ok:
                eval_pass += 1
                n_pass += 1
                error_counts["pass"] += 1
            else:
                error_counts["eval_mismatch"] += 1
            if ex.prior_answer is not None and pred_toks and pred_toks[0] == ex.prior_answer:
                cf_stale_prior += 1
        else:
            assert ex.synth_spec is not None
            synth_total += 1
            res = verify_synth_prediction(pred_toks, ex.synth_spec)
            error_counts[res.error_class] += 1
            if res.all_tests_pass:
                synth_pass += 1
                n_pass += 1
            ok = res.all_tests_pass

        if ex.subtype == "partial_short_circuit":
            pk_sc_total += 1
            pk_sc_pass += int(ok)
        elif ex.subtype in ("partial_abstain", "synth_abstain"):
            pk_abs_total += 1
            pk_abs_pass += int(ok)

        if ex.depth == 4:
            hop4_total += 1
            hop4_pass += int(ok)
        elif ex.depth == 5:
            hop5_total += 1
            hop5_pass += int(ok)

    metrics: Dict[str, Any] = {
        "n": n_total,
        "acc": round(n_pass / max(1, n_total), 4),
        "eval_acc": round(eval_pass / max(1, eval_total), 4) if eval_total else None,
        "synth_pass_rate": round(synth_pass / max(1, synth_total), 4) if synth_total else None,
        "error_counts": dict(error_counts),
    }
    if any(ex.prior_answer is not None for ex in examples):
        metrics["stale_prior_rate"] = round(cf_stale_prior / max(1, n_total), 4)
    if pk_sc_total:
        metrics["short_circuit_acc"] = round(pk_sc_pass / pk_sc_total, 4)
    if pk_abs_total:
        metrics["abstain_acc"] = round(pk_abs_pass / pk_abs_total, 4)
    if hop4_total:
        metrics["hop4_acc"] = round(hop4_pass / hop4_total, 4)
    if hop5_total:
        metrics["hop5_acc"] = round(hop5_pass / hop5_total, 4)
    return metrics


def run_experiment(
    steps: int = 3600,
    batch_size: int = 128,
    n_train: int = 45000,
    per_eval_split: int = 400,
    seed: int = 42,
    report_path: Path = Path("reports/exp01_brain_logic_core.json"),
    run_dir: Path = Path("runs/exp01"),
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | bf16={torch.cuda.is_bf16_supported()}", flush=True)

    train_examples = generate_train_dataset(n_examples=n_train, seed=1001)
    eval_splits = generate_eval_splits(per_split=per_eval_split, seed=20261203)

    model_names = [
        "VanillaTransformer",
        "LoopedTransformer",
        "FactorizedSinglePass",
        "BrainCore",
    ]

    trained_models: Dict[str, nn.Module] = {}
    results: Dict[str, Any] = {
        "config": {
            "steps": steps,
            "batch_size": batch_size,
            "n_train": n_train,
            "per_eval_split": per_eval_split,
            "seed": seed,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
        "models": {},
        "recurrence_sweep": {},
    }

    for name in model_names:
        model, meta = train_model(
            name,
            train_examples=train_examples,
            val_examples=eval_splits["indomain_math"],
            device=device,
            steps=steps,
            batch_size=batch_size,
            seed=seed,
            run_dir=run_dir,
        )
        trained_models[name] = model
        split_scores: Dict[str, Any] = {}
        for split_name, split_ex in eval_splits.items():
            split_scores[split_name] = evaluate_split(model, split_ex, device=device, batch_size=128)
        results["models"][name] = {
            "meta": meta,
            "splits": split_scores,
        }

    # Test-time recurrence sweep on BrainCore and LoopedTransformer
    tick_values = [1, 2, 4, 6, 10]
    sweep_splits = ("depth_extrapolation", "partial_knowledge", "transfer_ood_code")
    for name in ("LoopedTransformer", "BrainCore"):
        model = trained_models[name]
        model_sweep: Dict[str, Dict[str, Any]] = {}
        for t in tick_values:
            model_sweep[str(t)] = {
                s_name: evaluate_split(
                    model, eval_splits[s_name], device=device, batch_size=128, n_ticks=t
                )
                for s_name in sweep_splits
            }
        results["recurrence_sweep"][name] = model_sweep

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved experiment report to {report_path}", flush=True)
    _print_summary_table(results)
    return results


def _print_summary_table(results: Dict[str, Any]) -> None:
    splits = [
        "indomain_math",
        "transfer_seen_code",
        "transfer_ood_code",
        "counterfactual_prior",
        "partial_knowledge",
        "depth_extrapolation",
    ]
    header = f"{'Model':<22} | {'Params':>8} | " + " | ".join(f"{s[:12]:>12}" for s in splits)
    print("\n" + header)
    print("-" * len(header))
    for name, payload in results["models"].items():
        params_m = f"{payload['meta']['params']/1e6:.2f}M"
        vals = " | ".join(f"{payload['splits'][s]['acc']*100:11.1f}%" for s in splits)
        print(f"{name:<22} | {params_m:>8} | {vals}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BrainCore vs Transformer logic-core experiments.")
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-train", type=int, default=45000)
    parser.add_argument("--per-eval-split", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-path", type=Path, default=Path("reports/exp01_brain_logic_core.json"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/exp01"))
    args = parser.parse_args()
    run_experiment(
        steps=args.steps,
        batch_size=args.batch_size,
        n_train=args.n_train,
        per_eval_split=args.per_eval_split,
        seed=args.seed,
        report_path=args.report_path,
        run_dir=args.run_dir,
    )


if __name__ == "__main__":
    main()
