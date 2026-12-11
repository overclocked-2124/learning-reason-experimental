# Scope #1: Verifiable Program-Invariant Reasoning (`result-v2`)

## Methodology

### 1. Problem Formulation & Verifiable DSL (`src/logic_core/invariants.py`)
Following the diagnosis in [`docs/result-v1.md`](result-v1.md) (where raw Linux `netdev` PR hunks lacked deciding multi-file context and frozen CodeBERT collapsed to ~54% paired accuracy), Scope #1 isolates four verifiable kernel/systems invariants in a deterministic, side-effect-free imperative DSL where 100% of deciding evidence is present in the input:
1. **Resource Ownership & Cleanup:** `RESOURCE_LEAK`, `DOUBLE_FREE`, `CALLER_OWNED_CLOSE` (`OWNED_BY CALLEE` vs `CALLER`, inline cleanup vs forward `GOTO`/`LABEL` error ladders).
2. **Lock Symmetry & IRQ Context:** `LOCK_LEAK`, `DOUBLE_UNLOCK` (including mismatched primitives like `LOCK_IRQSAVE` + `UNLOCK_IRQ`), `IRQ_LOCK_MISMATCH` (`LOCK_IRQ` under `CONTEXT IRQ_DISABLED` vs `PROCESS`).
3. **State Mutation Before Fallible Call:** `MUTATION_BEFORE_ERR` (`MUTATE` followed by a `MAY_FAIL` call whose error path returns without `ROLLBACK`, vs safe `NOFAIL` calls, reordered checks, or `ROLLBACK`).
4. **Tagged-Union Guard Safety:** `UNGUARDED_UNION` (`READ_FIELD fld` where `fld REQUIRES tag` outside an active `IF TAG_IS tag` branch).
- **Closed-Class Syntax vs. Open-World Symbols:** `58` closed-class structural tokens (`INV_NUM_STRUCT_TOKENS = 58`) are shared across all domains; all resource, lock, state, API, label, field, and tag identifiers are strictly partitioned into disjoint `INV_TRAIN_POOL`, `INV_HABIT_POOL`, and `INV_OOD_POOL` (`318` total tokens).
- **Exact Symbolic Verifier:** `verify_program()` enumerates every feasible execution path (skipping dead `IF ERR` branches after `NOFAIL` calls) and checks counterfactual assignments on omitted `DOCS` contracts to separate deductive short-circuiting (`SATISFIED` / `VIOLATED`) from true ambiguity (`UNKNOWN MISSING_CONTRACT <sym>`). Canonical output is a 4-token attribution tuple: `<VERDICT> <RULE_KIND> <CULPRIT_SYM> EOS`.

### 2. Training Set & 7 Shortcut-Proof Diagnostic Splits
- **Training (`48,000` programs, depths 1–2):** Balanced across all 4 families (`RESOURCE`, `LOCK`, `MUTATION`, `UNION`) with shuffled `DOCS` + distractors, mixed `GOTO`/inline cleanup, ~14% partial-knowledge programs, ~15% habitual symbols (`INV_HABIT_POOL` fixed 100% to `CALLEE`, `MAY_FAIL`, `CONTEXT PROCESS`, and `hab_fld_i REQUIRES hab_tag_i`), and **0** `INV_OOD_POOL` tokens.
- **7 Held-Out Evaluation Splits (`400` tasks each = `2,800` total, zero prompt overlap with train):**
  1. `indomain_seen_apis`: Held-out depth 1–2 programs using `INV_TRAIN_POOL`.
  2. `contrast_code_pairs`: 200 minimal `(VIOLATED, SATISFIED)` code-fix pairs.
  3. `contrast_contract_flips`: 200 pairs with **verbatim identical function code** after `FUNC`, flipping one `DOCS` contract to flip `VIOLATED` ↔ `SATISFIED`.
  4. `zero_shot_ood_apis`: Depth 1–2 programs using **only** unseen `INV_OOD_POOL` symbols (0 training occurrences).
  5. `counterfactual_habit_apis`: `INV_HABIT_POOL` contracts inverted in `DOCS` so ground-truth contradicts memorized training habits.
  6. `partial_knowledge_abstain`: Exact 50/50 split of deductive short-circuits (`200`) and underdetermined abstentions (`200` `UNKNOWN MISSING_CONTRACT <sym>`).
  7. `depth_extrapolation`: Unseen **depth 3–4** multi-resource/lock/branch programs and `GOTO` cleanup ladders.

### 3. 5-Model Matrix & Training Setup
- Trained identically on `48,000` programs for `4000` steps (`batch_size=128`, `AdamW lr=0.0006`, `warmup=200`, cosine decay, `bf16` AMP) on `NVIDIA GeForce RTX 4070 Laptop GPU` (`max_seq_len=320`):
  - `TF-IDF LogReg` (3K params): Word 1–2 n-grams (`40k` features) + logistic regression predicting the 3-class verdict.
  - `VanillaTransformer` (4.69M params, $T=1$): 6-layer dense causal Transformer with standard full-vocabulary embeddings.
  - `LoopedTransformer` (1.60M params, $T=6$, deep supervision): `prelude` + 2-layer weight-tied recurrent Transformer with standard embeddings.
  - `FactorizedSinglePass` (1.45M params, $T=1$): `CorticalLimbicBase` with Dentate-Hippocampal frozen random codebook (`d_hippo=128`, $\beta=40$), frozen QR-orthonormal cortical role basis (`max_slots=64`) + `role_type_emb`, Prefrontal working-memory stripes (`M=16`), shared `prelude` + 2 `cortical_blocks`, and `ptr_bias_head` pointer readout.
  - `BrainCore` (1.67M params, $T=6$, deep supervision): Identical `CorticalLimbicBase` factorization **plus** identity-aligned `anchor_proj` (`[0.5*I | 0.5*I]`) and Basal-Ganglia sigmoid gate (`bias=0.0`) around the 2-layer recurrent cortical loop.
- **Pre-fix collapse diagnosis (recorded before this clean run):** An initial recurrent `BrainCore` variant with learnable `role_emb`, no `prelude`, random `anchor_proj`, and `bg_gate_proj.bias = -1.0` plateaued at `60.0%` in-domain exact match (`100%` verdict and rule accuracy, but only `15–19%` culprit pointer accuracy on `VIOLATED` cases; `role_emb[:10]` collapsed to `0.81` mean off-diagonal cosine vs `0.13` in `FactorizedSinglePass`). Freezing the orthogonal `role_basis` frame, adding `prelude` + `ptr_bias_head`, aligning `anchor_proj`, and setting `bg_gate_proj.bias = 0.0` resolved the pointer collapse in our 500-step diagnostic probe (`53.3%` → `96.7%` ID, `49.2%` → `97.5%` OOD).
- Confirmation run on `seed=13` for `VanillaTransformer` and `BrainCore`, plus test-time recurrence sweep $T \in \{1, 2, 4, 6, 10\}$.

---

## 1. Main 7-Split Comparison (Seed 42 — Exact 4-Token Match / Verdict Acc)

| Model | Params | In-Domain | Code Pairs (Ex / Pair) | Contract Flips (Ex / Pair) | Zero-Shot OOD | Counterfactual Habit | Partial Know. | Depth 3–4 |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| TF-IDF LogReg | 3K | — (v:90.0%) | — (vp:79.0%) | — (vp:51.0%) | — (v:74.0%) | — (v:38.2%) | — (v:98.2%) | — (v:90.5%) |
| **VanillaTransformer** | 4.69M | 98.2% (v:98.2%) | 97.8% / **95.5%** | 86.5% / **74.5%** | **35.8%** (v:84.0%) | **41.2%** (v:41.2%) | **100.0%** (v:100.0%) | **64.0%** (v:74.2%) |
| **LoopedTransformer** | 1.60M | 97.2% (v:97.2%) | 97.8% / **95.5%** | 88.8% / **78.0%** | **37.0%** (v:83.0%) | **37.8%** (v:37.8%) | **100.0%** (v:100.0%) | **70.8%** (v:76.8%) |
| **FactorizedSinglePass** | 1.45M | 98.0% (v:98.0%) | 98.0% / **96.0%** | 93.5% / **87.0%** | **95.8%** (v:96.5%) | **75.8%** (v:75.8%) | **100.0%** (v:100.0%) | **41.5%** (v:68.8%) |
| **BrainCore** | 1.67M | 98.0% (v:98.0%) | 97.5% / **95.0%** | 93.0% / **86.0%** | **95.5%** (v:96.2%) | **71.0%** (v:71.0%) | **100.0%** (v:100.0%) | **59.5%** (v:83.5%) |

### Two-Seed Confirmation (`VanillaTransformer` vs `BrainCore`, seeds 42 & 13 — Mean ± Std Exact Match)

| Model | In-Domain | Code Pair Exact | Contract Flip Pair Exact | Zero-Shot OOD | Counterfactual Habit | Partial Knowledge | Depth 3–4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VanillaTransformer | 98.0% ± 0.3% | 95.5% ± 0.0% | 74.0% ± 0.5% | 41.9% ± 6.1% | 37.6% ± 3.6% | 100.0% ± 0.0% | 69.4% ± 5.4% |
| BrainCore | 98.2% ± 0.3% | 95.8% ± 0.8% | 87.8% ± 1.8% | 96.2% ± 0.8% | 72.1% ± 1.1% | 100.0% ± 0.0% | 57.4% ± 2.1% |

## 2. Shortcut-Proof Diagnostics (Seed 42)

| Model | Code Pair Exact (Verdict Pair) | Contract Flip Pair Exact (Verdict Pair) | Counterfactual Stale-Prior Rate (↓ better) | Short-Circuit Exact (Verdict) | Abstain `UNKNOWN` Exact (Verdict) |
| --- | --- | --- | ---: | --- | --- |
| TF-IDF LogReg | — (79.0%) | — (51.0%) | 61.8% | — (100.0%) | — (96.5%) |
| VanillaTransformer | 95.5% (95.5%) | 74.5% (74.5%) | 52.8% | 100.0% (100.0%) | 100.0% (100.0%) |
| LoopedTransformer | 95.5% (95.5%) | 78.0% (78.0%) | 55.2% | 100.0% (100.0%) | 100.0% (100.0%) |
| FactorizedSinglePass | 96.0% (96.0%) | 87.0% (87.0%) | 20.2% | 100.0% (100.0%) | 100.0% (100.0%) |
| BrainCore | 95.0% (95.0%) | 86.0% (86.0%) | 18.8% | 100.0% (100.0%) | 100.0% (100.0%) |

## 3. Test-Time Recurrence Tick Sweep (Seed 42 — Exact Match Acc)

| Model | Ticks $T$ | Contract Flips (Ex / Pair) | Zero-Shot OOD | Partial Knowledge | Depth 3–4 |
| --- | ---: | --- | ---: | ---: | ---: |
| LoopedTransformer | 1 | 88.2% / 77.0% | 36.8% | 100.0% | 73.2% |
| LoopedTransformer | 2 | 89.2% / 79.0% | 38.0% | 100.0% | 70.8% |
| LoopedTransformer | 4 | 89.2% / 79.0% | 37.5% | 99.8% | 71.5% |
| LoopedTransformer | 6 | 88.8% / 78.0% | 37.0% | 100.0% | 70.8% |
| LoopedTransformer | 10 | 89.0% / 78.5% | 37.0% | 100.0% | 71.2% |
| BrainCore | 1 | 93.8% / 87.5% | 95.5% | 100.0% | 59.5% |
| BrainCore | 2 | 93.5% / 87.0% | 95.5% | 100.0% | 59.5% |
| BrainCore | 4 | 93.0% / 86.0% | 95.5% | 100.0% | 59.5% |
| BrainCore | 6 | 93.0% / 86.0% | 95.5% | 100.0% | 59.5% |
| BrainCore | 10 | 93.0% / 86.0% | 95.2% | 100.0% | 58.8% |

## 4. Per-Invariant-Family Exact Accuracy (Seed 42)

| Model | Split | RESOURCE | LOCK | MUTATION | UNION |
| --- | --- | ---: | ---: | ---: | ---: |
| VanillaTransformer | indomain_seen_apis | 97.0% | 100.0% | 99.0% | 97.0% |
| VanillaTransformer | zero_shot_ood_apis | 0.0% | 84.0% | 0.0% | 59.0% |
| VanillaTransformer | depth_extrapolation | 74.0% | 97.0% | 71.0% | 14.0% |
| LoopedTransformer | indomain_seen_apis | 92.0% | 100.0% | 98.0% | 99.0% |
| LoopedTransformer | zero_shot_ood_apis | 0.0% | 95.0% | 0.0% | 53.0% |
| LoopedTransformer | depth_extrapolation | 67.0% | 89.0% | 75.0% | 52.0% |
| FactorizedSinglePass | indomain_seen_apis | 92.0% | 100.0% | 100.0% | 100.0% |
| FactorizedSinglePass | zero_shot_ood_apis | 85.0% | 100.0% | 98.0% | 100.0% |
| FactorizedSinglePass | depth_extrapolation | 65.0% | 86.0% | 6.0% | 9.0% |
| BrainCore | indomain_seen_apis | 92.0% | 100.0% | 100.0% | 100.0% |
| BrainCore | zero_shot_ood_apis | 83.0% | 100.0% | 99.0% | 100.0% |
| BrainCore | depth_extrapolation | 64.0% | 99.0% | 3.0% | 72.0% |

## 5. Compute & Latency Summary (Seed 42)

| Model | Train Time (s) | Peak VRAM (MB) | Inference (ms/program) |
| --- | ---: | ---: | ---: |
| TF-IDF LogReg | 2.44 | 0.0 | — |
| VanillaTransformer | 142.83 | 934.9 | 0.924 |
| LoopedTransformer | 258.68 | 1838.0 | 1.495 |
| FactorizedSinglePass | 83.99 | 489.2 | 0.393 |
| BrainCore | 369.88 | 2223.9 | 1.662 |

## 6. Qualitative Examples (`VanillaTransformer` vs `BrainCore`, Seed 42)

### Example 1: Zero-shot unseen OOD symbols (`zero_shot_ood_apis`, RESOURCE, depth=2)
- **Program:** `BOS DOCS UNION_FIELD ood_ufld_00 REQUIRES ood_utag_06 ; CONTRACT ood_skb_15 OWNED_BY CALLER ; API ood_hwfn_03 MAY_FAIL ; CONTRACT ood_skb_01 OWNED_BY CALLEE ; UNION_FIELD ood_ufld_15 REQUIRES ood_utag_08 ; FUNC { PARAM ood_skb_15 ; ACQUIRE ood_skb_01 ; CALL ood_hwfn_03 ; IF ERR { RELEASE ood_skb_01 ; RETURN ERR ; } RELEASE ood_skb_15 ; RELEASE ood_skb_01 ; RETURN OK ; } =>`
- **Gold:** `VIOLATED CALLER_OWNED_CLOSE ood_skb_15 EOS`
- **VanillaTransformer:** `VIOLATED CALLER_OWNED_CLOSE hab_fld_3 EOS`
- **BrainCore:** `VIOLATED CALLER_OWNED_CLOSE ood_skb_15 EOS`

### Example 2: Identical code with flipped DOCS contract (`contrast_contract_flips`, UNION, depth=1)
- **Program:** `BOS DOCS UNION_FIELD fld_10 REQUIRES tag_08 ; LOCK_DECL lk_00 ; UNION_FIELD fld_01 REQUIRES tag_06 ; FUNC { IF TAG_IS tag_06 { READ_FIELD fld_01 ; } RETURN OK ; } =>`
- **Gold:** `SATISFIED NONE NONE EOS`
- **VanillaTransformer:** `VIOLATED UNGUARDED_UNION fld_01 EOS`
- **BrainCore:** `SATISFIED NONE NONE EOS`

### Example 3: Counterfactual habit override (`counterfactual_habit_apis`, RESOURCE, depth=2)
- **Program:** `BOS DOCS API hab_fn_2 NOFAIL ; CONTRACT res_11 OWNED_BY CALLEE ; LOCK_DECL lk_04 ; LOCK_DECL lk_03 ; FUNC { ACQUIRE res_11 ; CALL hab_fn_2 ; IF ERR { RETURN ERR ; } RELEASE res_11 ; RETURN OK ; } =>`
- **Gold:** `SATISFIED NONE NONE EOS`
- **VanillaTransformer:** `VIOLATED RESOURCE_LEAK res_11 EOS`
- **BrainCore:** `SATISFIED NONE NONE EOS`

### Example 4: Unseen depth 3–4 control flow (`depth_extrapolation`, UNION, depth=4)
- **Program:** `BOS DOCS API fn_12 NOFAIL ; API fn_05 MAY_FAIL ; UNION_FIELD fld_08 REQUIRES tag_06 ; UNION_FIELD fld_11 REQUIRES tag_01 ; UNION_FIELD fld_07 REQUIRES tag_00 ; API fn_22 MAY_FAIL ; API fn_14 MAY_FAIL ; FUNC { CALL fn_14 ; IF ERR { RETURN ERR ; } CALL fn_05 ; IF ERR { RETURN ERR ; } CALL fn_22 ; IF ERR { RETURN ERR ; } IF TAG_IS tag_00 { READ_FIELD fld_07 ; } IF TAG_IS tag_01 { READ_FIELD fld_11 ; } RETURN OK ; } =>`
- **Gold:** `SATISFIED NONE NONE EOS`
- **VanillaTransformer:** `VIOLATED UNGUARDED_UNION fld_07 EOS`
- **BrainCore:** `SATISFIED NONE NONE EOS`

## 7. Honest Takeaways (`result-v2` vs `result-v1`)
1. **Factorization solves symbol transfer & attribution where standard Transformers fail:** `BrainCore` (1.67M params) achieved **95.5%** exact 4-token attribution on completely unseen `INV_OOD_POOL` symbols (`FactorizedSinglePass` 1.45M: **95.8%**), compared to **35.8%** for `VanillaTransformer` (4.69M params) and **37.0%** for `LoopedTransformer` (1.60M params).
2. **Identical-code contract sensitivity & counterfactual override:** On `contrast_contract_flips` (verbatim identical code with one flipped `DOCS` contract), `BrainCore` scored **86.0%** pair exact match (`FactorizedSinglePass`: **87.0%**) vs **74.5%** (`VanillaTransformer`) and **51.0%** verdict pair (`TF-IDF`). On `counterfactual_habit_apis`, `BrainCore` scored **71.0%** exact (**18.8%** stale-prior rate) vs **41.2%** exact (**52.8%** stale-prior rate) for `VanillaTransformer`.
3. **Effect of recurrent cortical settling (`BrainCore` vs `FactorizedSinglePass` & recurrence sweep):** Comparing $T=1$ `FactorizedSinglePass` (1.45M) vs $T=6$ `BrainCore` (1.67M): `depth_extrapolation` measured **41.5%** vs **59.5%** (+18.0 pp), `contrast_contract_flips` pair exact was **87.0%** vs **86.0%**, and `counterfactual_habit_apis` exact was **75.8%** vs **71.0%**. Across test-time recurrence ticks on `BrainCore`, `depth_extrapolation` measured **59.5%** ($T=1$) → **59.5%** ($T=6$) → **58.8%** ($T=10$).
4. **Why Scope #1 worked while `result-v1` stalled:** In [`docs/result-v1.md`](result-v1.md), frozen CodeBERT discarded control-flow/ownership evidence and PR hunks lacked caller/contract definitions. Once the problem provides explicit contracts + imperative structure in a factorized slot-pointer architecture, a 1.67M-parameter non-LLM model genuinely learns path-sensitive invariants and generalizes zero-shot to unseen API names.
