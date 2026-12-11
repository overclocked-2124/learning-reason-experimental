# Learning Reason

**Can a tiny, genuinely non-LLM neural model (<2M parameters, zero LLM weights, zero open-world symbol embeddings) learn abstract engineering rules and reason over program invariants?**

This repository documents the complete experimental arc—from a failed attempt on raw Linux kernel mailing-list diffs to discovering **`NeuralStateMachineCore` (`NSMC`)**, a `1.97M`-parameter Structure–Content abstract interpreter that achieves `99.1%` zero-shot generalization to unseen APIs and `92.0%` on unseen APIs at unseen control-flow depths (where a `4.69M` standard Transformer collapses to `17.0%`).

**Project Status:** Concluded & archived as a documented research milestone.

---

## Summary of Findings (`result-v1` → `result-v2` → `result-v3`)

| Phase | Setting & Data | Best Non-LLM Model | Key Verified Result | Main Lesson |
| --- | --- | --- | --- | --- |
| **[`result-v1`](docs/result-v1.md)** | All 5 epochs of `lore.kernel.org/netdev` (`1.32M` commits, `44,683` unique C diff hunks, `train <2020`, `test >=2022`) | Bolt-On Latent Principle Core (`3.40M` params on frozen `CodeBERT` line embeddings) | `0.8147` triage AUC → **`0.6768` length-matched AUC** (vs `0.6733` TF-IDF); **`54.15%` before-vs-after paired rank**; `0.0596` comment routing MRR | Frozen CodeBERT + isolated diff hunks lack callee/struct contracts; length shortcuts inflate raw triage AUC |
| **[`result-v2`](docs/result-v2.md)** | Scope #1: Shortcut-proof imperative DSL (`48,000` train, `2,800` 7-split eval) covering 4 kernel invariants (`RESOURCE`, `LOCK`, `MUTATION`, `UNION`) | `BrainCore` (`1.67M` params: Hopfield binding + QR `role_basis` + PFC + BG-gated recurrence) | **`95.5%` zero-shot OOD** (vs `35.8%` `VanillaTransformer`); **`86.0%` identical-code contract flips**; **`59.5%` depth 3–4** (`3.0%` on `MUTATION`) | Structure–content factorization solves symbol transfer, but global `pos_emb` length overfitting + causal prompt masking break depth extrapolation |
| **[`result-v3`](docs/result-v3.md)** | Scope #1 + Extreme Stress (`ood_depth34`, `depth_5_6_extreme`) + Real-C `netdev` bridge | **`NeuralStateMachineCore`** (`1.97M` params, zero `pos_emb`, linear statement execution) | **`99.0% ± 1.0%` in-domain**, **`99.1% ± 0.9%` OOD**, **`99.5% ± 0.0%` contract flips**, **`100.0% ± 0.0%` counterfactual habit**, **`93.1% ± 0.4%` depth 3–4**, **`92.0% ± 0.8%` OOD+D3–4** | Eliminating global `pos_emb` + stepping statement-by-statement over Hopfield-bound entity/control registers solves OOD + counterfactual + depth generalization |
| **[`netdev` C Bridge](docs/result-v3.md#4-real-linux-netdev-c-diff-bridge-scriptsrun_netdev_novel_bridgepy)** | Real `netdev` `test >=2022` C diffs using only a `154`-token closed-class C syntax lexer | `NetdevStateMachineScorer` (`824,643` params, **zero CodeBERT / LLM**) | **`0.8125` Within-Patch Top-1** (beats all `result-v1` models); `0.8048` triage AUC; **`0.5128` paired rank** | Even an `824K` zero-pretraining model beats CodeBERT localization, confirming `~0.51–0.54` paired ranking is an **input-context wall** (missing 1-hop contracts), not a model wall |

### Brutally Honest Takeaway
- **What worked:** Decoupling closed-class syntax/control logic from open-world identifiers via frozen Dentate-Hippocampal Hopfield binding (`role_basis`) and executing code clause-by-clause (`NeuralStateMachineCore`) genuinely generalizes across unseen symbols, counterfactual contracts, and deeper control flow at `<2M` parameters.
- **Where it stops:** Without an external static analyzer extracting 1-hop callee/ownership/IRQ contracts alongside real-world C diffs, *no* lightweight neural architecture can reliably distinguish buggy revisions from fixed revisions in isolated PR hunks (`51%–54%` paired accuracy). Meanwhile, on clean DSLs where contracts are explicit, a 200-line symbolic verifier already achieves `100%`.

---

## Repository Map

### Documentation & Reports
| File | Contents |
| --- | --- |
| [PRD.md](PRD.md) | Original problem framing, evaluation criteria, and scope |
| [docs/brain-inspired-logic-core.md](docs/brain-inspired-logic-core.md) | Neuro-symbolic / Cortical-Limbic (`BrainCore`) architecture design |
| [docs/result-v1.md](docs/result-v1.md) | Netdev `lore.kernel.org` dataset extraction, 30-sample audit, baselines, `LatentPrincipleCore`, and planted next-gen recommendation |
| [docs/result-v2.md](docs/result-v2.md) | Scope #1 DSL + 5-model `2×2` ablation (`TF-IDF`, `VanillaTransformer`, `LoopedTransformer`, `FactorizedSinglePass`, `BrainCore`) |
| [docs/result-v3.md](docs/result-v3.md) | `RoPEHopfieldCore` vs `BipartiteEntityCore` vs `NeuralStateMachineCore`, 2-seed + depth `1..6` + `ood_depth34` stress tests, and real-C `netdev` bridge |
| [docs/dataset.md](docs/dataset.md), [docs/training-plan.md](docs/training-plan.md), [docs/research-notes.md](docs/research-notes.md), [docs/external-literature-audit-summary.md](docs/external-literature-audit-summary.md) | Initial literature audit, labeling design, and standby repository-specific linter notes |

### Source Code, Tests & Notebooks
| Path | Contents |
| --- | --- |
| [src/logic_core/dsl.py](src/logic_core/dsl.py), [src/logic_core/dataset.py](src/logic_core/dataset.py) | Initial expression/API composition DSL & dataset generator (`exp01`) |
| [src/logic_core/invariants.py](src/logic_core/invariants.py) | Scope #1 kernel/systems invariant DSL (`RESOURCE`, `LOCK`, `MUTATION`, `UNION`), exact path-sensitive symbolic verifier, and 7-split generator |
| [src/logic_core/models.py](src/logic_core/models.py) | `VanillaTransformer`, `LoopedTransformer`, `FactorizedSinglePass`, and `BrainCore` |
| [src/logic_core/novel_cores.py](src/logic_core/novel_cores.py) | `RoPEHopfieldCore` (H1), `BipartiteEntityCore` (H2), and **`NeuralStateMachineCore`** (H3) |
| [src/logic_core/train_eval.py](src/logic_core/train_eval.py) | Shared `exp01` training/evaluation helpers |
| [tests/](tests/) | Unit, causality, OOD symbol-renaming equivariance, and invariant tests (`test_dsl_and_splits.py`, `test_invariants.py`, `test_novel_cores.py`) |
| [notebooks/colab_brain_logic_scaleup.ipynb](notebooks/colab_brain_logic_scaleup.ipynb) | Colab scale-up notebook for `BrainCore` |

### Experiment Scripts & Saved JSON Artifacts
- **`netdev` pipeline (`result-v1`):** [scripts/clone_lore_netdev.py](scripts/clone_lore_netdev.py), [scripts/extract_lore_netdev_hunks.py](scripts/extract_lore_netdev_hunks.py), [scripts/audit_netdev_hunks.py](scripts/audit_netdev_hunks.py), [scripts/run_netdev_baselines.py](scripts/run_netdev_baselines.py), [scripts/train_principle_core.py](scripts/train_principle_core.py), plus earlier exploratory scripts ([collect_netdev_evidence.py](scripts/collect_netdev_evidence.py), [extract_review_training.py](scripts/extract_review_training.py), [train_review_baseline.py](scripts/train_review_baseline.py)).
- **Scope #1 & `NSMC` (`result-v2` & `result-v3`):** [scripts/run_scope1_invariants.py](scripts/run_scope1_invariants.py), [scripts/screen_novel_cores.py](scripts/screen_novel_cores.py), [scripts/run_scope1_novel_v3.py](scripts/run_scope1_novel_v3.py), [scripts/run_netdev_novel_bridge.py](scripts/run_netdev_novel_bridge.py), [scripts/render_result_v3.py](scripts/render_result_v3.py).
- **Structured JSON outputs (`results/`):** [result-v1.json](results/result-v1.json), [netdev_audit_30_verdict.json](results/netdev_audit_30_verdict.json), [netdev_baselines_results.json](results/netdev_baselines_results.json), [result-v2.json](results/result-v2.json), [screen_results.json](results/screen_results.json), [result-v3.json](results/result-v3.json), and [netdev_bridge.json](results/netdev_bridge.json).

---

## Reproducing Tests & Datasets

Large binary artifacts (`data/generated/lore-netdev/` ~4.4 GB, `runs/` model weights, SQLite index, and checkpoints ~3.1 GB) are gitignored; all datasets and metrics are deterministically reproducible from the scripts above:

```bash
# 1. Run all 22 unit, causality, and symbol-renaming equivariance tests
.venv/bin/python -m pytest -q

# 2. Reproduce Scope #1 (48k train + 7 splits + 5-model matrix -> result-v2)
PYTHONPATH=src python scripts/run_scope1_invariants.py

# 3. Reproduce NeuralStateMachineCore 2-seed confirmation + stress splits (-> result-v3)
PYTHONPATH=src python scripts/screen_novel_cores.py
PYTHONPATH=src python scripts/run_scope1_novel_v3.py

# 4. Reproduce Linux netdev corpus (~4.5 GB clone from erol.kernel.org) & C bridge
python scripts/clone_lore_netdev.py
python scripts/extract_lore_netdev_hunks.py
PYTHONPATH=src python scripts/run_netdev_novel_bridge.py
```
