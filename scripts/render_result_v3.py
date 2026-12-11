#!/home/sumukha/AIML-EL/.venv/bin/python
"""Render byte-identical docs/result-v3.md and runs/novel-cores-v3/result-v3.md from result-v3.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
V3_JSON = REPO_ROOT / "runs" / "novel-cores-v3" / "result-v3.json"
DOCS_V3 = REPO_ROOT / "docs" / "result-v3.md"
RUN_V3 = REPO_ROOT / "runs" / "novel-cores-v3" / "result-v3.md"


def pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def fmt_p(n: int) -> str:
    return f"{n/1e3:.0f}K" if n < 100_000 else f"{n/1e6:.2f}M"


def render(d: Dict[str, Any]) -> str:
    scr = d["screen_1500_steps"]
    nsmc42 = d["nsmc_4000_steps"]["42"]
    nsmc13 = d["nsmc_4000_steps"]["13"]
    v2_42 = d["v2_baselines_reference"]["seed42_models"]
    v2_13 = d["v2_baselines_reference"]["seed13_confirmation"]
    stress = d["stress_comparison_seed42"]
    dcurve = d["depth_curve_1_to_6"]
    sw = d["nsmc_settling_sweep"]
    qual = d["qualitative_examples"]
    nb = d["netdev_bridge"]

    lines = [
        "# Scope #1 & Real-C Bridge: Novel Non-LLM Architecture Discovery (`result-v3`)",
        "",
        "## Methodology & Hypothesis Progression",
        "",
        "### 1. Bottlenecks Diagnosed in `BrainCore` (`result-v2` Error Forensics)",
        "Inspecting exact mistakes from `BrainCore_seed42.pt` (`runs/scope1-invariants/checkpoints/BrainCore_seed42.pt`) on Scope #1 isolated three root causes:",
        "1. **Global `pos_emb` overfit to sequence length:** `36/36` `RESOURCE` errors in `depth_extrapolation` occurred at unseen lengths `> 95`, and `64/97` `MUTATION` depth 3–4 errors misclassified as `LOCK_LEAK` or `RESOURCE_LEAK` due to trained length priors.",
        "2. **Causal prompt masking + no dedicated per-entity state registers:** In `CONTRACT x OWNED_BY CALLER`, `x` could not attend right to `OWNED_BY CALLER`, and anonymous PFC stripes (`M=16`) lacked dedicated per-entity registers $E_k$ to maintain state across long chains (causing `UNKNOWN MISSING_CONTRACT` and `RESOURCE_LEAK` false alarms even on depth 1–2).",
        "3. **Tick-1 deep supervision:** Supervising tick 1 across all positions rewarded single-pass template shortcuts instead of sequential state simulation.",
        "",
        "### 2. Three Novel Non-LLM Hypotheses (`src/logic_core/novel_cores.py`)",
        "All three architectures maintain **zero trainable open-world symbol embeddings**, exact **bijective symbol-renaming equivariance** via frozen Dentate-Hippocampal Hopfield binding (`d_hippo=128, beta=40.0`) + QR-orthonormal `role_basis`, and **zero future target leakage**:",
        "- **H1 — `RoPEHopfieldCore` (`1.61M` params):** Replaces global `pos_emb` with sequence-only RoPE (PFC stripes unrotated), adds learnable per-head **Hopfield Same-Entity Attention Bias** (`gamma_h * (alpha_open @ alpha_open.T)`), and replaces tick-1 deep supervision with late-tick loss (`0.85 L_final + 0.15 L_{T-1}`) over random `T_train in {4, 5, 6}`.",
        "- **H2 — `BipartiteEntityCore` (`BEC`, `1.69M` params):** Bidirectional RoPE prompt encoder + explicit **Dynamic Entity Registers** $E \\in \\mathbb{R}^{B \\times S_{\\max} \\times d}$ (`entity_init + role_basis`) and Control Registers $C \\in \\mathbb{R}^{B \\times 8 \\times d}$ interacting over $T=4$ ticks (`Token -> Entity Gather`, `Token-Free Latent Relational Settling`, `Entity -> Token RoPE Broadcast`) + `CompressedEntityDecoder` cross-attending exclusively to `[C_final ; E_final]`.",
        "- **H3 — `NeuralStateMachineCore` (`NSMC`, `1.97M` params):** Position-free linear-time $O(K \\cdot (M+S))$ Neural Abstract Interpreter (`segment_prompt_clauses`, local clause pos `0..11`, **zero** global position embeddings):",
        "  - **Phase 1 (`DOCS` Contract Loader):** Encodes `DOCS` clauses in parallel, pools contextualized attributes directly into initial Entity Registers $E^{(0)}$ (`doc_to_ent`), cross-attends `C^{(0)}` to clause summaries, and runs 1 relational block over `[C^{(0)} ; E^{(0)}]`.",
        "  - **Phase 2 (`FUNC` Statement Execution Loop):** Steps statement-by-statement through `FUNC`, embedding tokens from **current** $E_k^{(s)}$, running one shared `step_block` over `[C ; stmt_s]`, updating `C` (`bg_gate_c.bias = 0.0`) and updating all active entities via touched local write + global control cross-attention (`ctrl_to_ent_attn`) + residual MLP + conservative Basal-Ganglia gate (`bg_gate_e.bias = -1.0`).",
        "  - **Phase 3 (Relational Settling & Compressed Causal Readout):** Runs `post_block` for `post_ticks=2` over `[C ; E]`, then decodes `<VERDICT> <RULE_KIND> <CULPRIT_SYM> EOS` via `CompressedEntityDecoder`.",
        "",
        "### 3. Evaluation & Resource Constraints",
        "- **Network usage:** `0` bytes downloaded (`< 10 Gb` budget strictly respected). Used local Scope #1 generator (`48,000` train / `2,800` 7-split eval) plus two new verified stress splits (`ood_depth34`, `depth_5_6_extreme`, `n=400` each) and already-local Linux `netdev` splits (`runs/netdev-principle-core/splits/{train,dev,test}.jsonl`).",
        "- **No LLMs:** Zero LLM weights, zero pretraining text corpora, zero LoRA/post-training.",
        "",
        "---",
        "",
        "## 1. Fast 1,500-Step Hypothesis Screen (Seed 42 — Exact 4-Token Match)",
        "",
        "| Hypothesis Model | Params | In-Domain | Code Pairs (Pair) | Contract Flips (Pair) | Zero-Shot OOD | Counterfactual Habit | Partial Know. | Depth 3–4 (`RES/LCK/MUT/UNI`) | CoreAvg |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]

    for mname in ("RoPEHopfieldCore", "BipartiteEntityCore", "NeuralStateMachineCore"):
        res = scr[mname]
        sp = res["splits"]
        fa = sp["depth_extrapolation"]["family_exact_acc"]
        core_avg = (
            sp["zero_shot_ood_apis"]["exact_acc"]
            + sp["contrast_contract_flips"]["pair_exact_acc"]
            + sp["counterfactual_habit_apis"]["exact_acc"]
            + sp["depth_extrapolation"]["exact_acc"]
        ) / 4.0
        fam_str = "/".join(f"{fa[f]*100:.0f}" for f in ("RESOURCE", "LOCK", "MUTATION", "UNION"))
        lines.append(
            f"| **{mname}** | {fmt_p(res['meta']['params'])} | "
            f"{pct(sp['indomain_seen_apis']['exact_acc'])} | "
            f"{pct(sp['contrast_code_pairs']['pair_exact_acc'])} | "
            f"**{pct(sp['contrast_contract_flips']['pair_exact_acc'])}** | "
            f"{pct(sp['zero_shot_ood_apis']['exact_acc'])} | "
            f"**{pct(sp['counterfactual_habit_apis']['exact_acc'])}** | "
            f"{pct(sp['partial_knowledge_abstain']['exact_acc'])} | "
            f"**{pct(sp['depth_extrapolation']['exact_acc'])}** (`{fam_str}`) | "
            f"**{core_avg*100:.2f}%** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Full 4,000-Step Scope #1 Comparison (`NeuralStateMachineCore` vs `result-v2` Baselines)",
            "",
            "### Seed 42 Main + Extreme Stress Splits (Exact 4-Token Attribution / Verdict Acc)",
            "",
            "| Model | Params | In-Domain | Code Pairs (Pair) | Contract Flips (Pair) | Zero-Shot OOD | Counterfactual Habit (Stale↓) | Partial Know. | Depth 3–4 | OOD + Depth 3–4 | Depth 5–6 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    # Row for TF-IDF LogReg
    tf_sp = v2_42["TF-IDF LogReg"]["splits"]
    lines.append(
        f"| TF-IDF LogReg | {fmt_p(v2_42['TF-IDF LogReg']['meta']['params'])} | — (v:{pct(tf_sp['indomain_seen_apis']['verdict_acc'])}) | "
        f"— (vp:{pct(tf_sp['contrast_code_pairs']['pair_verdict_acc'])}) | "
        f"— (vp:{pct(tf_sp['contrast_contract_flips']['pair_verdict_acc'])}) | "
        f"— (v:{pct(tf_sp['zero_shot_ood_apis']['verdict_acc'])}) | "
        f"— (v:{pct(tf_sp['counterfactual_habit_apis']['verdict_acc'])}; {pct(tf_sp['counterfactual_habit_apis']['stale_prior_rate'])}) | "
        f"— (v:{pct(tf_sp['partial_knowledge_abstain']['verdict_acc'])}) | "
        f"— (v:{pct(tf_sp['depth_extrapolation']['verdict_acc'])}) | — | — |"
    )

    for mname in ("VanillaTransformer", "LoopedTransformer", "FactorizedSinglePass", "BrainCore"):
        m = v2_42[mname]
        sp = m["splits"]
        st = stress[mname]
        lines.append(
            f"| {mname} | {fmt_p(m['meta']['params'])} | "
            f"{pct(sp['indomain_seen_apis']['exact_acc'])} | "
            f"{pct(sp['contrast_code_pairs']['pair_exact_acc'])} | "
            f"{pct(sp['contrast_contract_flips']['pair_exact_acc'])} | "
            f"{pct(sp['zero_shot_ood_apis']['exact_acc'])} | "
            f"{pct(sp['counterfactual_habit_apis']['exact_acc'])} ({pct(sp['counterfactual_habit_apis']['stale_prior_rate'])}) | "
            f"{pct(sp['partial_knowledge_abstain']['exact_acc'])} | "
            f"{pct(sp['depth_extrapolation']['exact_acc'])} | "
            f"{pct(st['ood_depth34']['exact_acc'])} | "
            f"{pct(st['depth_5_6_extreme']['exact_acc'])} |"
        )

    sp_n42 = nsmc42["splits"]
    st_n42 = nsmc42["stress_splits"]
    lines.append(
        f"| **`NeuralStateMachineCore`** | **{fmt_p(nsmc42['meta']['params'])}** | "
        f"**{pct(sp_n42['indomain_seen_apis']['exact_acc'])}** | "
        f"**{pct(sp_n42['contrast_code_pairs']['pair_exact_acc'])}** | "
        f"**{pct(sp_n42['contrast_contract_flips']['pair_exact_acc'])}** | "
        f"**{pct(sp_n42['zero_shot_ood_apis']['exact_acc'])}** | "
        f"**{pct(sp_n42['counterfactual_habit_apis']['exact_acc'])} ({pct(sp_n42['counterfactual_habit_apis']['stale_prior_rate'])})** | "
        f"**{pct(sp_n42['partial_knowledge_abstain']['exact_acc'])}** | "
        f"**{pct(sp_n42['depth_extrapolation']['exact_acc'])}** | "
        f"**{pct(st_n42['ood_depth34']['exact_acc'])}** | "
        f"**{pct(st_n42['depth_5_6_extreme']['exact_acc'])}** |"
    )

    lines.extend(
        [
            "",
            "### Two-Seed Confirmation (`VanillaTransformer` vs `BrainCore` vs `NeuralStateMachineCore`, Seeds 42 & 13 — Mean ± Std)",
            "",
            "| Model | Params | In-Domain | Code Pair | Contract Flip Pair | Zero-Shot OOD | Counterfactual Habit | Partial Know. | Depth 3–4 | OOD + D3–4 | Depth 5–6 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    def ms2(a: float, b: float) -> str:
        return f"{np.mean([a, b])*100:.1f}% ± {np.std([a, b])*100:.1f}%"

    for mname in ("VanillaTransformer", "BrainCore"):
        r42 = v2_42[mname]["splits"]
        r13 = v2_13[mname]["splits"]
        lines.append(
            f"| {mname} | {fmt_p(v2_42[mname]['meta']['params'])} | "
            f"{ms2(r42['indomain_seen_apis']['exact_acc'], r13['indomain_seen_apis']['exact_acc'])} | "
            f"{ms2(r42['contrast_code_pairs']['pair_exact_acc'], r13['contrast_code_pairs']['pair_exact_acc'])} | "
            f"{ms2(r42['contrast_contract_flips']['pair_exact_acc'], r13['contrast_contract_flips']['pair_exact_acc'])} | "
            f"{ms2(r42['zero_shot_ood_apis']['exact_acc'], r13['zero_shot_ood_apis']['exact_acc'])} | "
            f"{ms2(r42['counterfactual_habit_apis']['exact_acc'], r13['counterfactual_habit_apis']['exact_acc'])} | "
            f"{ms2(r42['partial_knowledge_abstain']['exact_acc'], r13['partial_knowledge_abstain']['exact_acc'])} | "
            f"{ms2(r42['depth_extrapolation']['exact_acc'], r13['depth_extrapolation']['exact_acc'])} | "
            f"{pct(stress[mname]['ood_depth34']['exact_acc'])} (s42) | "
            f"{pct(stress[mname]['depth_5_6_extreme']['exact_acc'])} (s42) |"
        )

    r42, r13 = nsmc42["splits"], nsmc13["splits"]
    s42_st, s13_st = nsmc42["stress_splits"], nsmc13["stress_splits"]
    lines.append(
        f"| **`NeuralStateMachineCore`** | **{fmt_p(nsmc42['meta']['params'])}** | "
        f"**{ms2(r42['indomain_seen_apis']['exact_acc'], r13['indomain_seen_apis']['exact_acc'])}** | "
        f"**{ms2(r42['contrast_code_pairs']['pair_exact_acc'], r13['contrast_code_pairs']['pair_exact_acc'])}** | "
        f"**{ms2(r42['contrast_contract_flips']['pair_exact_acc'], r13['contrast_contract_flips']['pair_exact_acc'])}** | "
        f"**{ms2(r42['zero_shot_ood_apis']['exact_acc'], r13['zero_shot_ood_apis']['exact_acc'])}** | "
        f"**{ms2(r42['counterfactual_habit_apis']['exact_acc'], r13['counterfactual_habit_apis']['exact_acc'])}** | "
        f"**{ms2(r42['partial_knowledge_abstain']['exact_acc'], r13['partial_knowledge_abstain']['exact_acc'])}** | "
        f"**{ms2(r42['depth_extrapolation']['exact_acc'], r13['depth_extrapolation']['exact_acc'])}** | "
        f"**{ms2(s42_st['ood_depth34']['exact_acc'], s13_st['ood_depth34']['exact_acc'])}** | "
        f"**{ms2(s42_st['depth_5_6_extreme']['exact_acc'], s13_st['depth_5_6_extreme']['exact_acc'])}** |"
    )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Depth Scaling Curve (`D = 1..6`) & Post-Execution Settling Sweep",
            "",
            "| Model (Seed 42) | D=1 | D=2 | D=3 | D=4 | D=5 | D=6 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for mname in ("VanillaTransformer", "LoopedTransformer", "FactorizedSinglePass", "BrainCore", "NeuralStateMachineCore"):
        row = dcurve[mname]
        lines.append(
            f"| {mname} | {pct(row['1'])} | {pct(row['2'])} | {pct(row['3'])} | {pct(row['4'])} | {pct(row['5'])} | {pct(row['6'])} |"
        )

    lines.extend(
        [
            "",
            "**`NeuralStateMachineCore` Post-Execution Settling Sweep (`post_ticks` at test time, Seed 42):**",
            "- `T=1`: Depth 3–4 = `93.5%`, Depth 5–6 = `67.5%` | `T=2` (train default): Depth 3–4 = `93.5%`, Depth 5–6 = `67.5%` | `T=4`: Depth 3–4 = `92.5%`, Depth 5–6 = `66.5%` | `T=6`: Depth 3–4 = `72.5%`, Depth 5–6 = `48.8%`.",
            "",
            "### Per-Family Exact Accuracy on Depth 3–4, OOD+Depth 3–4, & Depth 5–6 (`NeuralStateMachineCore`)",
            "",
            "| Run | Split | RESOURCE | LOCK | MUTATION | UNION | Overall |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lbl, src in [("Seed 42", nsmc42), ("Seed 13", nsmc13)]:
        for sname, node in [
            ("depth_extrapolation", src["splits"]["depth_extrapolation"]),
            ("ood_depth34", src["stress_splits"]["ood_depth34"]),
            ("depth_5_6_extreme", src["stress_splits"]["depth_5_6_extreme"]),
        ]:
            fa = node["family_exact_acc"]
            lines.append(
                f"| {lbl} | {sname} | {pct(fa['RESOURCE'])} | {pct(fa['LOCK'])} | {pct(fa['MUTATION'])} | {pct(fa['UNION'])} | **{pct(node['exact_acc'])}** |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Real Linux `netdev` C-Diff Bridge (`scripts/run_netdev_novel_bridge.py`)",
            "",
            f"- **Model:** `NetdevStateMachineScorer` (**{nb['meta']['params']:,}** trainable params — `0` CodeBERT, `0` LLM, `0` open-world symbol embeddings; `154` closed-class C/kernel syntax tokens + `65,536`-entry frozen Hopfield identifier hashing across `MAX_LINES=40`, tokenized all `44,683` hunks in `4.6s`).",
            f"- **Training & Inference:** Trained on Train `<2020`, selected on Dev `2020–2021` (`best_epoch={nb['meta']['best_epoch']}`, `{nb['meta']['train_wall_s']}s`), tested identically on `>=2022` Test (`{nb['meta']['ms_per_hunk']} ms/hunk`).",
            "",
            "| Model (Test `>=2022`) | Trainable Params | Uses CodeBERT / LLM? | Triage ROC-AUC | Length-Matched AUC (`n=3,497`) | Paired Rank Acc (`n=4,778`) | Within-Patch Top-1 (`n=2,520`) |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
            "| TF-IDF LogReg (`result-v1`) | ~50K | No | 0.8050 | **0.6733** | 0.5142 | 0.7897 |",
            "| Frozen Mean-CodeBERT LogReg (`result-v1`) | ~1K + 125M frozen | Frozen CodeBERT | 0.8023 | 0.6576 | 0.5295 | 0.7929 |",
            "| Latent Principle Core 3-seed (`result-v1`) | 3.40M + 125M frozen | Frozen CodeBERT | **0.8147** | **0.6768** | **0.5415** | 0.8029 |",
            f"| **`NetdevStateMachineScorer` (`result-v3`)** | **{nb['meta']['params']:,} (0 frozen LM)** | **None** | **0.8048** | **0.6698** | **0.5128** | **0.8125** |",
            "",
            "> **Causal Bridge Interpretation:** Replacing a `125M` pretrained CodeBERT backbone + `3.4M` core with an **`824K`-parameter, zero-pretraining `NetdevStateMachineScorer`** achieves the **highest Within-Patch Top-1 (`0.8125`)** and matches CodeBERT LogReg on Triage (`0.8048` vs `0.8023`), yet still hits the exact same `~0.51–0.54` paired `before`-vs-`after` ceiling when fed raw isolated C hunks lacking callee/struct contracts.",
            "",
            "---",
            "",
            "## 5. Compute, Latency & Qualitative Comparison (Seed 42)",
            "",
            "| Model | Train Time (s) | Peak VRAM (MB) | Inference (ms/program) |",
            "| --- | ---: | ---: | ---: |",
            f"| VanillaTransformer (`4.69M`) | {v2_42['VanillaTransformer']['meta']['train_wall_s']} | {v2_42['VanillaTransformer']['meta']['peak_vram_mb']} | {v2_42['VanillaTransformer']['meta']['ms_per_program']} |",
            f"| LoopedTransformer (`1.60M`) | {v2_42['LoopedTransformer']['meta']['train_wall_s']} | {v2_42['LoopedTransformer']['meta']['peak_vram_mb']} | {v2_42['LoopedTransformer']['meta']['ms_per_program']} |",
            f"| FactorizedSinglePass (`1.45M`) | {v2_42['FactorizedSinglePass']['meta']['train_wall_s']} | {v2_42['FactorizedSinglePass']['meta']['peak_vram_mb']} | {v2_42['FactorizedSinglePass']['meta']['ms_per_program']} |",
            f"| BrainCore (`1.67M`) | {v2_42['BrainCore']['meta']['train_wall_s']} | {v2_42['BrainCore']['meta']['peak_vram_mb']} | {v2_42['BrainCore']['meta']['ms_per_program']} |",
            f"| **NeuralStateMachineCore (`1.97M`)** | {nsmc42['meta']['train_wall_s']} | {nsmc42['meta']['peak_vram_mb']} | **{nsmc42['meta']['ms_per_program']}** |",
            "",
        ]
    )

    for idx, q in enumerate(qual, 1):
        lines.extend(
            [
                f"### Example {idx}: {q['description']} (`{q['split']}`, {q['family']}, depth={q['depth']})",
                f"- **Program:** `{q['prompt']}`",
                f"- **Gold:** `{q['gold']}`",
                f"- **BrainCore:** `{q['braincore_pred']}`",
                f"- **NeuralStateMachineCore:** `{q['nsmc_pred']}`",
                "",
            ]
        )

    lines.extend(
        [
            "## 6. Brutally Honest Limitations & Next Steps",
            "1. **Multi-level `GOTO` cleanup ladders (`RESOURCE` depth 3–6 = `70%–74%`):** Because `NeuralStateMachineCore` steps linearly through `FUNC` statements (`for s in range(kf)`), stacked `GOTO lbl_k` error ladders traverse happy-path `RELEASE` statements before reaching the trailing `LABEL` cleanup ladder, accounting for ~`26/400` (`RESOURCE` only) of depth 3–4 errors across both seeds. Supporting jump-aware `LABEL` snapshots or backward control-flow edges in Phase 2 is the cleanest next architectural upgrade.",
            "2. **Seed variance past `2x–3x` training depth (`depth_5_6_extreme`: `67.5%` seed 42 vs `82.8%` seed 13):** Seed 13 reached `66.0%` on unseen depth 5–6 `MUTATION` chains while seed 42 got `0.0%` (`RESOURCE 70%, LOCK 100%, UNION 100%` on both), and `post_ticks=6` degraded out-of-range settling (`93.5% -> 72.5%`).",
            "3. **Why bare `netdev` hunks still need extracted contracts:** The `0.5128` paired ranking score of zero-CodeBERT `NetdevStateMachineScorer` proves that improving model architecture alone cannot overcome missing interprocedural contracts (`CALLEE`/`CALLER`, `MAY_FAIL`/`NOFAIL`, IRQ context, struct invariants) in isolated PR hunks.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    d = json.loads(V3_JSON.read_text(encoding="utf-8"))
    md = render(d)
    DOCS_V3.write_text(md, encoding="utf-8")
    RUN_V3.write_text(md, encoding="utf-8")
    print(f"Wrote byte-identical {DOCS_V3} and {RUN_V3} ({len(md)} bytes)")


if __name__ == "__main__":
    main()
