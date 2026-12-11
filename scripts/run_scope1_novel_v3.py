#!/home/sumukha/AIML-EL/.venv/bin/python
"""Step 3: Full 4,000-step 2-seed confirmation + extreme stress evaluation (result-v3 data).

Trains NeuralStateMachineCore (winning architecture from the 1,500-step screen) for 4,000 steps
on seeds 42 and 13 under the exact Scope #1 protocol, then evaluates NSMC and all saved
result-v2 baseline checkpoints (VanillaTransformer, LoopedTransformer, FactorizedSinglePass,
BrainCore) across:
  - Standard 7 Scope #1 splits
  - Extra stress splits: ood_depth34 (OOD symbols at depth 3-4) and depth_5_6_extreme (depth 5-6)
  - Per-depth accuracy curve D in {1, 2, 3, 4, 5, 6}
  - Post-execution settling sweep post_ticks in {1, 2, 4, 6}
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from logic_core.invariants import (
    FAMILIES,
    INV_NUM_STRUCT_TOKENS,
    INV_OOD_POOL,
    INV_TOKEN_TO_ID,
    INV_TRAIN_POOL,
    InvariantExample,
    _BUILDERS,
    generate_invariant_eval_splits,
    generate_invariant_train,
    verify_program,
)
from run_scope1_invariants import (
    EVAL_SEED,
    N_TRAIN,
    PER_EVAL_SPLIT,
    SPLIT_ORDER,
    STEPS,
    TRAIN_SEED,
    WARMUP_STEPS,
    build_model,
    evaluate_model_split,
)
from screen_novel_cores import evaluate_novel_split, train_and_eval_novel

OUT_DIR = REPO_ROOT / "runs" / "novel-cores-v3"
CKPT_DIR = OUT_DIR / "checkpoints"
V2_CKPT_DIR = REPO_ROOT / "runs" / "scope1-invariants" / "checkpoints"
V2_JSON_PATH = REPO_ROOT / "runs" / "scope1-invariants" / "result-v2.json"
SCREEN_JSON_PATH = OUT_DIR / "screen_results.json"


def generate_stress_split(
    name: str,
    pool: Any,
    depths: Sequence[int],
    n_examples: int,
    seed: int,
    exclude_prompts: set[Tuple[str, ...]],
) -> List[InvariantExample]:
    rng = random.Random(seed)
    seen = set(exclude_prompts)
    out: List[InvariantExample] = []
    i = 0
    while len(out) < n_examples:
        fam = FAMILIES[i % 4]
        depth = depths[i % len(depths)]
        want_viol = (len(out) % 2) == 0
        i += 1
        pv, ps = _BUILDERS[fam](rng, pool, depth)
        prog = pv if want_viol else ps
        req = "VIOLATED" if want_viol else "SATISFIED"
        pt = prog.to_prompt_tokens()
        if pt in seen:
            continue
        vr = verify_program(prog)
        if vr.verdict != req:
            continue
        tgt = vr.to_target_tokens()
        if len(pt) + len(tgt) > 280:
            continue
        if len({t for t in pt if INV_TOKEN_TO_ID[t] >= INV_NUM_STRUCT_TOKENS}) > 48:
            continue
        seen.add(pt)
        out.append(
            InvariantExample(
                example_id=f"{name}_{len(out):04d}",
                split=name,
                family=fam,
                depth=depth,
                prompt_tokens=pt,
                target_tokens=tgt,
            )
        )
    return out


def eval_any(
    model_name: str,
    model: torch.nn.Module,
    examples: Sequence[InvariantExample],
    n_ticks: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[Tuple[str, ...]]]:
    if model_name == "NeuralStateMachineCore":
        return evaluate_novel_split(model, examples, n_ticks=n_ticks)
    return evaluate_model_split(model, examples, n_ticks=n_ticks)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Step 3 Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    train_examples = generate_invariant_train(n_examples=N_TRAIN, seed=TRAIN_SEED)
    train_prompts = {ex.prompt_tokens for ex in train_examples}
    eval_splits = generate_invariant_eval_splits(
        per_split=PER_EVAL_SPLIT, seed=EVAL_SEED, exclude_prompts=train_prompts
    )

    seen_all = set(train_prompts)
    for rows in eval_splits.values():
        seen_all.update(ex.prompt_tokens for ex in rows)

    ood_depth34 = generate_stress_split(
        "ood_depth34", INV_OOD_POOL, (3, 4), n_examples=400, seed=3031, exclude_prompts=seen_all
    )
    depth_5_6_extreme = generate_stress_split(
        "depth_5_6_extreme", INV_TRAIN_POOL, (5, 6), n_examples=400, seed=3032, exclude_prompts=seen_all
    )
    depth_curve_splits: Dict[int, List[InvariantExample]] = {}
    for d in (1, 2, 3, 4, 5, 6):
        depth_curve_splits[d] = generate_stress_split(
            f"depth_{d}", INV_TRAIN_POOL, (d,), n_examples=200, seed=4000 + d, exclude_prompts=seen_all
        )
    print(
        f"Stress splits ready: ood_depth34={len(ood_depth34)}, depth_5_6_extreme={len(depth_5_6_extreme)}, "
        f"depth_curve D=1..6 ({sum(len(v) for v in depth_curve_splits.values())} total)",
        flush=True,
    )

    # Full 4,000-step 2-seed confirmation for NeuralStateMachineCore
    nsmc_seeds: Dict[str, Any] = {}
    nsmc_models: Dict[int, torch.nn.Module] = {}
    nsmc_preds_s42: Dict[str, List[Tuple[str, ...]]] = {}
    for seed in (42, 13):
        mdl, payload, pr = train_and_eval_novel(
            "NeuralStateMachineCore",
            train_examples,
            eval_splits,
            device,
            steps=STEPS,
            warmup=WARMUP_STEPS,
            seed=seed,
            ckpt_dir=CKPT_DIR,
        )
        # Score stress splits too
        sc_ood34, _ = evaluate_novel_split(mdl, ood_depth34)
        sc_d56, pr_d56 = evaluate_novel_split(mdl, depth_5_6_extreme)
        payload["stress_splits"] = {
            "ood_depth34": sc_ood34,
            "depth_5_6_extreme": sc_d56,
        }
        nsmc_seeds[str(seed)] = payload
        nsmc_models[seed] = mdl
        if seed == 42:
            nsmc_preds_s42 = dict(pr)
            nsmc_preds_s42["depth_5_6_extreme"] = pr_d56
        print(
            f"[NSMC|s={seed}|stress] ood_depth34={sc_ood34['exact_acc']*100:.1f}% "
            f"depth_5_6_extreme={sc_d56['exact_acc']*100:.1f}%",
            flush=True,
        )

    # Evaluate saved result-v2 baselines on ood_depth34, depth_5_6_extreme, and depth curve
    v2_data = json.loads(V2_JSON_PATH.read_text(encoding="utf-8"))
    screen_data = json.loads(SCREEN_JSON_PATH.read_text(encoding="utf-8")) if SCREEN_JSON_PATH.exists() else {}

    stress_comparison: Dict[str, Any] = {
        "NeuralStateMachineCore": nsmc_seeds["42"]["stress_splits"],
    }
    depth_curve: Dict[str, Dict[str, float]] = {}

    # NSMC depth curve + settling sweep
    depth_curve["NeuralStateMachineCore"] = {}
    for d in (1, 2, 3, 4, 5, 6):
        sc, _ = evaluate_novel_split(nsmc_models[42], depth_curve_splits[d])
        depth_curve["NeuralStateMachineCore"][str(d)] = sc["exact_acc"]

    settling_sweep: Dict[str, Any] = {}
    for ticks in (1, 2, 4, 6):
        sc_34, _ = evaluate_novel_split(nsmc_models[42], eval_splits["depth_extrapolation"], n_ticks=ticks)
        sc_56, _ = evaluate_novel_split(nsmc_models[42], depth_5_6_extreme, n_ticks=ticks)
        settling_sweep[str(ticks)] = {
            "depth_extrapolation": sc_34["exact_acc"],
            "depth_5_6_extreme": sc_56["exact_acc"],
        }

    # Evaluate v2 baselines from saved seed-42 checkpoints
    v2_baseline_names = ("VanillaTransformer", "LoopedTransformer", "FactorizedSinglePass", "BrainCore")
    for mname in v2_baseline_names:
        ckpt_path = V2_CKPT_DIR / f"{mname}_seed42.pt"
        mdl = build_model(mname, device)
        mdl.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        mdl.eval()
        sc_ood34, _ = evaluate_model_split(mdl, ood_depth34)
        sc_d56, _ = evaluate_model_split(mdl, depth_5_6_extreme)
        stress_comparison[mname] = {
            "ood_depth34": sc_ood34,
            "depth_5_6_extreme": sc_d56,
        }
        depth_curve[mname] = {}
        for d in (1, 2, 3, 4, 5, 6):
            sc_d, _ = evaluate_model_split(mdl, depth_curve_splits[d])
            depth_curve[mname][str(d)] = sc_d["exact_acc"]
        print(
            f"[v2-baseline|{mname}] ood_depth34={sc_ood34['exact_acc']*100:.1f}% | "
            f"depth_5_6_extreme={sc_d56['exact_acc']*100:.1f}% | "
            f"curve={[round(depth_curve[mname][str(d)]*100,1) for d in (1,2,3,4,5,6)]}",
            flush=True,
        )

    print(
        f"[NSMC|s=42] depth curve D=1..6={[round(depth_curve['NeuralStateMachineCore'][str(d)]*100,1) for d in (1,2,3,4,5,6)]} | "
        f"settling_sweep={settling_sweep}",
        flush=True,
    )

    # Qualitative examples comparing BrainCore_seed42 vs NeuralStateMachineCore_seed42
    bc_mdl = build_model("BrainCore", device)
    bc_mdl.load_state_dict(torch.load(V2_CKPT_DIR / "BrainCore_seed42.pt", map_location=device, weights_only=True))
    bc_mdl.eval()
    qual_cases = [
        ("counterfactual_habit_apis", "Counterfactual habit override"),
        ("contrast_contract_flips", "Identical code with flipped DOCS contract"),
        ("depth_extrapolation", "Depth 3-4 extrapolation (MUTATION / UNION)"),
        ("depth_5_6_extreme", "Extreme Depth 5-6 extrapolation"),
    ]
    qual_examples: List[Dict[str, Any]] = []
    for sname, desc in qual_cases:
        rows = depth_5_6_extreme if sname == "depth_5_6_extreme" else eval_splits[sname]
        _, bc_pr = evaluate_model_split(bc_mdl, rows)
        nsmc_pr = nsmc_preds_s42[sname]
        pick = 0
        for i, (ex, b, n) in enumerate(zip(rows, bc_pr, nsmc_pr)):
            if n == ex.target_tokens and b != ex.target_tokens:
                pick = i
                break
        ex = rows[pick]
        qual_examples.append(
            {
                "split": sname,
                "description": desc,
                "family": ex.family,
                "depth": ex.depth,
                "prompt": " ".join(ex.prompt_tokens),
                "gold": " ".join(ex.target_tokens),
                "braincore_pred": " ".join(bc_pr[pick]),
                "nsmc_pred": " ".join(nsmc_pr[pick]),
            }
        )

    out_payload = {
        "screen_1500_steps": screen_data,
        "nsmc_4000_steps": nsmc_seeds,
        "v2_baselines_reference": {
            "seed42_models": v2_data["seed42_models"],
            "seed13_confirmation": v2_data["seed13_confirmation"],
        },
        "stress_comparison_seed42": stress_comparison,
        "depth_curve_1_to_6": depth_curve,
        "nsmc_settling_sweep": settling_sweep,
        "qualitative_examples": qual_examples,
    }
    out_path = OUT_DIR / "result-v3.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    sp42 = nsmc_seeds["42"]["splits"]
    victory = (
        sp42["indomain_seen_apis"]["exact_acc"] >= 0.98
        and sp42["zero_shot_ood_apis"]["exact_acc"] >= 0.95
        and sp42["contrast_contract_flips"]["pair_exact_acc"] >= 0.90
        and sp42["counterfactual_habit_apis"]["exact_acc"] >= 0.80
        and sp42["depth_extrapolation"]["exact_acc"] >= 0.80
    )
    print(f"\nVictory Gate Passed: {victory} | Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
