# Brain-Inspired Logic Core (`BrainCore` / CLRC)

> **Question:** Can a tiny neural model store abstract **logic and rule-composition circuits** in its parameters without memorizing domain facts—retrieving definitions at test time from context/RAG, transferring zero-shot to unseen code vocabularies, overriding memorized habits when docs change, and reasoning honestly under **partial knowledge**?

---

## 1. How the Human Brain Separates Logic from Facts

Biological brains avoid cramming every fact into the same synaptic lookup weights as abstract reasoning via three complementary mechanisms established in computational neuroscience:

1. **Structure–Content Factorization (Tolman–Eichenbaum Machine; Whittington & Behrens, *Cell* 2020)**
   - **Medial Entorhinal Cortex (MEC) / Frontoparietal Networks** learn content-free structural schemas and relational transitions (graph roles, ordering, branching).
   - **Dentate Gyrus + Hippocampus (CA3/CA1)** assign sparse, pattern-separated sensory codes and perform rapid **one-shot Hopfield associative binding**, linking arbitrary new symbols or episodes onto structural role slots without rewriting slow cortical weights.

2. **Pointer Indirection & Selective Working-Memory Gating (PBWM; Kriete, Cohen & O'Reilly, *PNAS* 2013; Relational Bottleneck; Altabaa et al., *ICLR* 2024; Russin, O'Reilly & Bengio)**
   - Instead of pushing raw object/token semantics straight into rule-learning MLPs (which causes transformers to overfit to surface token IDs), prefrontal cortex (PFC) "stripes" manipulate **abstract role vectors (`Role_0 .. Role_K`)** and closed-class logical syntax (`IF`, `THEN`, `ELSE`, `==`, `UNKNOWN`), maintaining **pointers** back to hippocampal slots.
   - **Basal Ganglia (striatal) sigmoid gates** control when candidate inferences overwrite working-memory registers (`(1 - g) * h_prev + g * h_cand`), protecting prior constraints across multi-step deductions.

3. **Iterative Thalamocortical Constraint Settling (Handling Partial Knowledge)**
   - Humans reason gracefully with incomplete information in two distinct ways that single-pass next-token prediction routinely confuses:
     - **Deductive short-circuiting:** Given `IF guard(X) == ok THEN fallback ELSE unknown_fn(X)` where `guard(x) == ok`, the missing definition of `unknown_fn` is irrelevant—the answer is deterministically `fallback`.
     - **Epistemic abstention:** When the executed branch strictly depends on an undefined function or missing API capability, the solver detects an ungrounded pointer/dependency and outputs `UNKNOWN` rather than hallucinating a plausible token.
   - Looping a compact cortical relational block $T$ ticks over working-memory stripes propagates constraints across out-of-order rules and multi-hop chains without increasing parameter count.

---

## 2. `BrainCore` (CLRC) Architecture

`BrainCore` (`src/logic_core/models.py`) instantiates this biological loop at **~1.7M trainable parameters**:

1. **Dentate-Hippocampal Episodic Binder (`requires_grad=False` sensory codes):**
   - A frozen random unit-norm codebook $\Phi \in \mathbb{R}^{V_{\max} \times 128}$ provides pattern-separated sensory keys with **zero trainable domain-token embeddings**.
   - Within each episode, unique open-world symbols appearing in the prompt (`< prompt_len`) populate episodic key slots $K_{\text{hippo}} \in \mathbb{R}^{B \times S_{\max} \times 128}$ (slot indices are randomly permuted during training so no slot index carries meaning).
   - Each open-world token $w_i$ queries $K_{\text{hippo}}$ via sharp `float32` Hopfield attention ($\beta = 40.0$):
     $$\alpha_i = \text{softmax}\!\left(\beta\,\phi(w_i) K_{\text{hippo}}^\top\right), \qquad e_{\text{role}}(w_i) = \alpha_i E_{\text{role}} \in \mathbb{R}^{d_{\text{model}}}$$
   - Closed-class structural tokens (`IF`, `THEN`, `ELSE`, `DEF`, `CASE`, `RETURN`, `ARG0`, `ARG1`, `UNKNOWN`, delimiters) use learnable `struct_emb`.

2. **Causal-Safe Prefrontal Working-Memory Stripes ($M = 16$):**
   - Prepends $M = 16$ learnable working-memory stripe registers $W^{(0)} \in \mathbb{R}^{B \times 16 \times d_{\text{model}}}$.
   - **Strict causality boundary:** PFC stripes attend to all PFC stripes and **only prompt tokens (`pos < prompt_len`)**, never to future target tokens (`pos >= prompt_len`). Sequence token $i$ attends to all PFC stripes and causal sequence positions $j \le i$.

3. **Gated Recurrent Cortical Loop ($T$ ticks):**
   - A shared 2-layer `TransformerBlock` core (`d_model = 192, n_heads = 6, d_ff = 768`) iterates $t = 1 \dots T$:
     $$h_{\text{cand}}^{(t)} = \text{Core}\!\left(\text{Anchor}\!\left([h^{(t-1)}; h^{(0)}]\right) + \text{StepEmb}(t)\right)$$
     $$g^{(t)} = \sigma\!\left(W_g [h^{(t-1)}; h_{\text{cand}}^{(t)}] + b_g\right), \qquad h^{(t)} = (1 - g^{(t)}) \odot h^{(t-1)} + g^{(t)} \odot h_{\text{cand}}^{(t)}$$
   - Trained with $T_{\text{train}} = 6$ and deep supervision ($0.75\,\mathcal{L}_{\text{final}} + 0.25\,\bar{\mathcal{L}}_{1..T-1}$).

4. **Episodic Pointer + Syntax Readout:**
   - Outputs logits over `[STRUCT_TOKENS | S_max]`: closed-class syntax logits plus scaled dot-product pointer scores against `role_emb`, masking inactive slots to $-\infty$. Open-world predictions dereference `slot_to_token` in $O(1)$, making `BrainCore` **symbol-renaming equivariant** even on completely unseen token IDs.

---

## 3. Experimental Matrix ($2 \times 2$ Ablation + 6 Diagnostic Splits)

| Model | Factorization & Binder | Recurrent Settling | Trainable Params |
| --- | --- | --- | --- |
| `VanillaTransformer` | Standard full-vocab embeddings | None (6 dense layers, $T=1$) | ~4.5M |
| `LoopedTransformer` | Standard full-vocab embeddings | Weight-tied 2-layer core ($T=6$) | ~1.7M |
| `FactorizedSinglePass` | Dentate-Hippocampal + PFC + Pointer | None ($T=1$) | ~1.6M |
| `BrainCore` (CLRC) | Dentate-Hippocampal + PFC + Pointer | Weight-tied 2-layer core + BG gate ($T=6$) | ~1.7M |

### Training vs. Evaluation Contracts (`src/logic_core/dataset.py`)
- **Training (`45,000` sequences):**
  - `70%` multi-step `MATH_SYMS` (`EVAL` depths 1–3 with `CASE` & `IF/ELSE`, partial-knowledge short-circuit/abstention, 2-step `SYNTH_TASK` API compositions, and habitual `MPRIOR_FNS` tables).
  - `30%` strictly **1-step only** `CODE_SEEN_SYMS` (direct depth-1 `EVAL` & 1-step `SYNTH_TASK`; zero chaining, zero branching, zero `UNKNOWN`).
  - `0%` `CODE_OOD_SYMS`.
- **Six Held-Out Splits (`400` tasks each = `2,400` total):**
  1. `indomain_math`: Held-out depth 2–3 `EVAL` + 2-step `SYNTH` on `MATH_SYMS`.
  2. `transfer_seen_code`: Depth 2–3 `EVAL` + 2-step `SYNTH` on `CODE_SEEN_SYMS` (zero multi-step training exposure on these tokens).
  3. `transfer_ood_code`: Depth 2–3 `EVAL` + 2-step `SYNTH` on completely unseen `CODE_OOD_SYMS`.
  4. `counterfactual_prior`: `DOCS` redefines habitual `MPRIOR_FNS` to strictly disjoint counterfactual outputs (tests whether context overrides weight priors).
  5. `partial_knowledge`: 50% deducible short-circuit (missing `DEF` on untaken branch) + 50% underdetermined abstention (`UNKNOWN`) on `CODE_SEEN_SYMS`.
  6. `depth_extrapolation`: Unseen **4-hop and 5-hop** chains with `DOCS` rules in reverse/shuffled order.

---

## 4. Local RTX 4070 Results (`reports/exp01_brain_logic_core.json`)

*(Results will be populated here immediately after the local RTX 4070 training & evaluation run completes.)*
