# Netdev Bolt-On Latent Principle Core — Final Evaluation Report (`result-v1`)

## Methodology

### 1. Data Source & Corpus
- **Archive:** All 5 epochs (`0`–`4`) of the official Linux `netdev` mailing list public-inbox mirror from `https://erol.kernel.org/netdev/git/{0..4}.git` (fallback `https://lore.kernel.org/netdev/{0..4}`), cloned via [`scripts/clone_lore_netdev.py`](../scripts/clone_lore_netdev.py).
- **Span & Scale:** `1,318,097` commits (`1,318,036` unique email `m` blobs) spanning **2002-03-31 to 2026-12-10** (~4.5 GB across epochs `0`–`4`).

### 2. Two-Pass Hunk-Triplet Extraction & Filtering
Implemented in [`scripts/extract_lore_netdev_hunks.py`](../scripts/extract_lore_netdev_hunks.py):
- **Pass 1 (Streaming SQLite Index):** Streamed `git log --all --raw` and batched `git cat-file --batch` across all 5 epochs in parallel into `pass1.sqlite` (`529,703` kept rows: `350,848` patches and `178,855` flagged replies). Excluded automated bots (`bot`, `syzbot`, `patchwork`, `kbuild`, `0-day`, `lkp@`, `kernelci`, etc.), cover letters (`00/N`), `Re:` replies from patch classification, and non-patch emails (`revert`, `pull request`, `iproute2`, `[RFC]`, `[GIT]`, `[PULL]`). Kept only patches touching network C/H paths (`net/`, `drivers/net/`, `include/{net,linux,uapi}/`, `kernel/bpf/`, `tools/{lib/bpf/,testing/selftests/{net,bpf}/}`).
- **Pass 2 (Exact Hunk Parsing & Triplet Linking):**
  - Parsed unified diffs using `@@ -a,b +c,d @@` line counts (preventing email signatures and mailing-list trailers from leaking into hunks) and kept hunks with `3`–`120` body lines.
  - **`needs_changes` (`label=1`):** Linked `(patch_k, inline third-party reply, patch_next)` where `patch_next` shares `(from_email, norm_title)`, has `version_next > version_k`, and satisfies `patch_k.date < reply.date < patch_next.date <= patch_k.date + 45d`. Extracted `(quoted '+' lines, unquoted reply)` blocks (`len >= 25`), required change-request wording, rejected soft-approval false positives (`looks good`, `lgtm`, etc. without contrast), and rejected style/process-only comments (`reverse christmas-tree`, `curly braces`, `checkpatch`, `whitespace`, `typo`, `rebase`, `fixes tag`, etc.). Verified at least one anchored `+` line from the hunk was removed or rewritten in `patch_next`.
  - **`paired_fixed` (`label=0`):** Located the revised hunk in `patch_next` for each `needs_changes` hunk (where non-empty, `3`–`120` lines, and changed from `hunk_before`).
  - **`untouched_sibling` (`label=0`):** Up to 2 hunks per `needs_changes` patch that had zero inline quotes in any reply and reappeared verbatim in `patch_next`, used for within-patch localization.
  - **`reviewed_clean` (`label=0`):** Sampled up to 2 hunks per patch with no later version within 45 days and no inline-quote replies, prioritizing third-party `Reviewed-by:` replies and supplementing with short maintainer `"Applied"`/`"Queued"` replies (balanced ~1.5x against `needs_changes` per year).
- **Deduplication & Leak-Free Splits:** Deduplicated by `(norm_body_hash, file_path)` keeping the earliest occurrence. Split strictly by timestamp (`train < 2020`, `dev 2020–2021`, `test >= 2022`) and assigned `group_id = sha1(from_email|norm_title)[:16]`, dropping `7` cross-boundary groups so `group_id`s and normalized hunk hashes are 100% disjoint across splits.

### 3. 30-Sample Manual Audit Gate
Before training, [`scripts/audit_netdev_hunks.py`](../scripts/audit_netdev_hunks.py) deterministically sampled (`seed=13`) 15 `needs_changes` triplets and 15 `reviewed_clean` hunks into `audit_30.md`, manually classified into `audit_30_verdict.json`:
- **`needs_changes` (15):** **10/15 (66.7%)** genuine learnable rules/bugs/conventions (e.g., union tag check ordering, mutating `dev->dev_addr` before checking error code, `#if IS_REACHABLE` inside functions, `spin_lock_irqsave`, `BUG_ON` vs `lockdep_assert_held`), **3/15 (20.0%)** external subsystem/design context, **2/15 (13.3%)** style nits, **0/15 (0%)** false positives.
- **`reviewed_clean` (15):** **15/15 (100%)** genuinely clean.

### 4. Frozen Representation & 4 Baselines
Implemented in [`scripts/run_netdev_baselines.py`](../scripts/run_netdev_baselines.py):
- **Contextualized Line-Level & Comment Embeddings:** Encoded all `44,683` unique hunks and `10,456` unique review comments with frozen `microsoft/codebert-base` (cached locally in FP16 on RTX 4070). For hunks exceeding `512` tokens, centered the `510`-content-token window around changed (`+`/`-`) lines; pooled token hidden states per source line (`<= 80` lines/hunk, L2-normalized, packed into float16 ragged arrays with `diff_type` `0=context, 1=removed, 2=added`), alongside mean-pooled `[768]` hunk and comment vectors.
- **Baselines (Train `<2020`, tuned on Dev `2020–2021`, tested on `>=2022`):**
  1. **Metadata LogReg:** Logistic regression (`class_weight="balanced"`) on `[char_len, line_count, n_add, n_rem, n_ctx, is_header, subsystem_onehot]`.
  2. **`checkpatch.pl`:** Local kernel linter (`/usr/src/linux-headers-7.0.0-48/scripts/checkpatch.pl --no-tree --no-signoff --terse -`) run on reconstructed per-hunk patches across Dev & Test (`score = 2*errors + warnings + 0.5*checks`, plus binary `any_issue`).
  3. **TF-IDF LogReg:** Word/diff-sign 1–2 n-grams (`max_features=50000`) + balanced logistic regression.
  4. **Frozen Mean-CodeBERT LogReg + Raw Cosine RAG:** Balanced logistic regression on `[768]` mean-pooled hunk vectors for triage, and raw cosine similarity `cos(mean_hunk_emb, comment_emb)` for principle routing.

### 5. Non-LLM Bolt-On Latent Principle Core
Implemented in [`scripts/train_principle_core.py`](../scripts/train_principle_core.py) (**3,396,353** trainable parameters, zero LLM/tokenizer/decoder, no review comment input at inference):
- **LineEncoder:** Projects `768 -> 256` + `LayerNorm` + `GELU` + `Dropout(0.15)` + `Embedding(3, 256)` (`diff_type`) + learned positional embeddings (`80, 256`) followed by a 1-layer Transformer encoder (`d_model=256, nhead=4, d_ff=512, dropout=0.15`) over lines in the hunk.
- **PrincipleBank & Cross-Attention Core:** `K=64` principle slots initialized via `TruncatedSVD(768 -> 256)` + `MiniBatchKMeans` on Train review comments plus a learnable residual `p_delta`. Two core layers alternate multi-head Cross-Attention (`Q=Principles, K=V=Lines`, saving attention weights for line attribution) and multi-head Self-Attention over the `64` principle slots.
- **Dual Heads (MIL Gate + Violation Vector):**
  - Per-slot risk logit `s_k = Linear(256 -> 1)(P_out)` pooled via smooth-max `s_hunk = tau * logsumexp(s_k / tau)` (`tau = 0.5`).
  - Softmax-weighted principle readout `v = sum_k softmax(s_k) * P_out_k` projected through `MLP(256 -> 512 -> 768)` and L2-normalized to `z_hat_principle`.
- **Objective & Optimization:** Combined loss = class-balanced `BCEWithLogitsLoss(s_hunk)` + pairwise `softplus(1 - (s_before - s_neg))` on matched `(needs_changes, paired_fixed)` and `(needs_changes, untouched_sibling)` pairs (weight `1.0`) + symmetric InfoNCE between `z_hat_principle` and true `z_comment` (`T=0.07`, weight `0.5`) + bank orthogonality penalty (`0.01`). Trained with `AdamW(lr=3e-4, weight_decay=1e-2)`, cosine decay, batch size `128` (with matched pairs included in each batch), up to `30` epochs with early stopping (patience `7`) on Dev `(paired_acc + triage_roc_auc + routing_mrr) / 3`.
- **Runs:** 3 seeds (`13, 37, 53`) plus two seed-13 ablations (`2015–2019` training window only, and `No InfoNCE` with `weight=0.0`).

### 6. Evaluation Protocol
All models are scored on identical `>=2022` Test examples with thresholds calibrated strictly on Dev (`2020–2021`):
- **Triage (`needs_changes` vs `reviewed_clean`):** ROC-AUC, PR-AUC, Clean-Hunk Skip Rate (TNR) at Dev-calibrated 80% and 90% recall, plus ROC-AUC on a 1-to-1 line-count-matched subset (`n=3,497` pairs, `|diff_lines| <= 5`) to separate real signal from hunk-length shortcuts.
- **Paired Discrimination (`n=4,778`):** Ranking accuracy (`score(before) > score(after)`) and both-versions-correct rate at Dev Youden's J threshold.
- **Within-Patch Localization (`n=2,520`):** Tie-aware Top-1 accuracy ranking the flagged hunk above its untouched sibling hunks in the same patch.
- **Bolt-On Principle Routing (`n=5,530`):** Recall@1/5/10 and MRR on 100-candidate test comment pools (`1` true test comment + `99` random test distractors, `seed=13`), plus top-1 retrieved pre-2020 comment cosine similarity to the true test comment.

---

## 1. Dataset & Temporal Split (`train < 2020`, `dev 2020–2021`, `test >= 2022`)
- **Train (`<2020`):** 14,854 hunks (6,138 groups) — {'reviewed_clean': 5450, 'needs_changes': 3444, 'paired_fixed': 2993, 'untouched_sibling': 2967}
- **Dev (`2020–2021`):** 6,383 hunks (2,634 groups) — {'reviewed_clean': 2404, 'needs_changes': 1499, 'paired_fixed': 1283, 'untouched_sibling': 1197}
- **Test (`>=2022`):** 23,446 hunks (9,341 groups) — {'needs_changes': 5530, 'paired_fixed': 4778, 'reviewed_clean': 8713, 'untouched_sibling': 4425}

## 2. Triage, Paired Discrimination & Within-Patch Localization (Test `>=2022`)

| Model | Triage ROC-AUC | Length-Matched AUC | Skip Clean @80%Rec (Test Rec / False-LGTM) | Paired Rank Acc | Within-Patch Top-1 |
| --- | ---: | ---: | --- | ---: | ---: |
| Metadata LogReg | 0.7471 | 0.6428 | 0.546 (0.786 / 0.214) | 0.5239 | 0.7933 |
| checkpatch.pl | 0.5246 | 0.5111 | 0.000 (1.000 / 0.000) | 0.0343 | 0.4402 |
| TF-IDF LogReg | 0.8050 | 0.6733 | 0.646 (0.801 / 0.199) | 0.5142 | 0.7897 |
| Frozen Mean-CodeBERT LogReg | 0.8023 | 0.6576 | 0.646 (0.795 / 0.204) | 0.5295 | 0.7929 |
| **Latent Principle Core (3-seed mean ± std)** | **0.8147 ± 0.0049** | **0.6768** | **0.655 (0.804 / 0.196)** | **0.5415 ± 0.0045** | **0.8029** |
| Ablation: 2015–2019 Train Only (seed 13) | 0.8126 | 0.6699 | 0.671 (0.797 / 0.203) | 0.54 | 0.8052 |
| Ablation: No InfoNCE Loss (seed 13) | 0.8162 | 0.6629 | 0.658 (0.800 / 0.200) | 0.5404 | 0.8107 |

## 3. Bolt-On Principle Routing (100-Candidate Test Comment Pools)

| Method | R@1 | R@5 | R@10 | MRR | Top-1 Train->True Cos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 0.0100 | 0.0500 | 0.1000 | 0.0519 | — |
| Raw CodeBERT Cosine RAG | 0.0195 | 0.0707 | 0.1298 | 0.0665 | 0.9346 |
| **Latent Principle Core (3-seed mean ± std)** | **0.0129** | **0.0617** | **0.1178** | **0.0596 ± 0.0075** | **0.9348** |
| Ablation: 2015–2019 Train Only | 0.0099 | 0.0539 | 0.1043 | 0.0529 | 0.9508 |
| Ablation: No InfoNCE Loss | 0.0092 | 0.0508 | 0.1009 | 0.0517 | 0.9647 |

## 4. Runtime & Hardware Summary
- GPU: NVIDIA GeForce RTX 4070 Laptop GPU
- CodeBERT cache encoding time: 114.89s (peak VRAM 909.7 MiB)
- Seed 13 core training time: 35.26s (params=3,396,353, peak VRAM 728.9 MiB)
- Test inference latency: 0.1051 ms/hunk

## 5. Qualitative Showcase (5 Post-2020 Test Hunks)

### Example 1: `drivers/net/tun.c` (2023)
- **Core risk probability:** 0.4684 (slot #56)
- **Top attended diff line:** `+			if (linear == 0)`
- **Actual reviewer comment:** nit: would you mind changing to !linear instead of linear == 0 ? Also - I don't see linear explicitly getting set to 0. What guarantees that? What's the story there? Otherwise seems reasonable. One more allocation but hopefully nobody will notice.
- **Top-3 retrieved pre-2020 comments:**
  - `(cos=0.0161)` Better to mimick the TCP cwnd validation code, something like: s32 delta = now - hc->tx_lsndtime; while ((delta -= hc->tx_rto) > 0 && cwnd > restart_cwnd) cwnd >>= 1;
  - `(cos=0.0159)` What about changing ipmr_cache_unresolved to take the dev it looked up already and then have ipmr_cache_unresolved reset skb->dev to it (and reset skb->skb_iff to dev->ifindex) when queuing to the unresolved list? Since this path does not have a local delivery
  - `(cos=0.0158)` -CC lkml  (no need to spam lkml for netdev patches ) Why even reading skb_shinfo(skb)->nr_frags to write it again ? I would use something like : diff --git a/net/core/skbuff.c b/net/core/skbuff.c index 8b11341ed69ad97d34dd3e9b73c8c44ef7c452ff..a562b0e61afa3faf

### Example 2: `include/uapi/linux/netdev.h` (2023)
- **Core risk probability:** 0.3315 (slot #56)
- **Top attended diff line:** `+	NETDEV_XDP_RX_METADATA_MASK = 7,`
- **Actual reviewer comment:** Top of this file says: /* Do not edit directly, auto-generated from: */ /*	Documentation/netlink/specs/netdev.yaml */ /* YNL-GEN uapi header */ Please add your new value in Documentation/netlink/specs/netdev.yaml and then run ./tools/net/ynl/ynl-regen.sh
- **Top-3 retrieved pre-2020 comments:**
  - `(cos=0.0202)` ... causes a missed entry when an error happens here idx is only incremented when a neigh has been successfully added to the skb. Your intention is to save a few cycles by making idx an absolute index within the hash bucket and jumping to the next entry to be 
  - `(cos=0.0192)` What about changing ipmr_cache_unresolved to take the dev it looked up already and then have ipmr_cache_unresolved reset skb->dev to it (and reset skb->skb_iff to dev->ifindex) when queuing to the unresolved list? Since this path does not have a local delivery
  - `(cos=0.0181)` -CC lkml  (no need to spam lkml for netdev patches ) Why even reading skb_shinfo(skb)->nr_frags to write it again ? I would use something like : diff --git a/net/core/skbuff.c b/net/core/skbuff.c index 8b11341ed69ad97d34dd3e9b73c8c44ef7c452ff..a562b0e61afa3faf

### Example 3: `drivers/net/virtio_net.c` (2025)
- **Core risk probability:** 0.8095 (slot #18)
- **Top attended diff line:** `+`
- **Actual reviewer comment:** This seems to be still racy? For example, in virtnet_open() we had: static int virtnet_open(struct net_device *dev) { struct virtnet_info *vi = netdev_priv(dev); int i, err; for (i = 0; i < vi->max_queue_pairs; i++) { err = virtnet_enable_queue_pair(vi, i); if (err < 0) goto err_enable_qp; } virtnet
- **Top-3 retrieved pre-2020 comments:**
  - `(cos=0.0132)` There is no way a piece of software state should be system wide, this is a per device instance value.
  - `(cos=0.013)` Use net instead of dev_net(tdev)
  - `(cos=0.0129)` But what happens to this packet ? It seems leaked ?

### Example 4: `drivers/net/wwan/mhi_wwan_mbim.c` (2026)
- **Core risk probability:** 0.6137 (slot #18)
- **Top attended diff line:** `+				u64_stats_inc(&link->rx_errors);`
- **Actual reviewer comment:** We perform the same error handling in the switch cases below, so it would be better to factor it out into a common helper or a shared error path.
- **Top-3 retrieved pre-2020 comments:**
  - `(cos=0.0145)` Better to mimick the TCP cwnd validation code, something like: s32 delta = now - hc->tx_lsndtime; while ((delta -= hc->tx_rto) > 0 && cwnd > restart_cwnd) cwnd >>= 1;
  - `(cos=0.0143)` Try this, simpler and less indentations: rq->xdp_prog = priv->xdp_prog ? bpf_prog_inc(priv->xdp_prog) : NULL; if (IS_ERR(rq->xdp_prog)) { err = PTR_ERR(rq->xdp_prog); rq->xdp_prog = NULL; goto err_rq_wq_destroy; } Saeed.
  - `(cos=0.014)` This goto seems strange and unnecessary.  How about this instead? if (txbd->flags & ENETC_TXBD_FLAGS_W && tx_swbd->do_tstamp) { enetc_get_tx_tstamp(&priv->si->hw, txbd, &tstamp); do_tstamp = true; }

### Example 5: `drivers/net/phy/micrel.c` (2025)
- **Core risk probability:** 0.7866 (slot #18)
- **Top attended diff line:** `+`
- **Actual reviewer comment:** The two functions are identical, maybe you could use only one instead of duplicating the code. Regards,
- **Top-3 retrieved pre-2020 comments:**
  - `(cos=0.0132)` Use net instead of dev_net(tdev)
  - `(cos=0.013)` But what happens to this packet ? It seems leaked ?
  - `(cos=0.0128)` There is no way a piece of software state should be system wide, this is a per device instance value.

## Key Takeaways (`result-v1`)
1. **Un-matched triage (`0.8147` AUC) overstates semantic understanding:** Clean hunks have a median of `9` lines while flagged hunks have `18`–`20` lines (`Metadata LogReg` alone reaches `0.7471`). Once length is controlled (`Length-Matched AUC = 0.6768` vs `TF-IDF 0.6733`) or a buggy hunk is compared directly against its fixed revision (`54.15%` vs `52.95%` Frozen Mean-CodeBERT), the non-LLM Core gains only ~1.2–1.9 points.
2. **Principle routing collapsed (`0.0596` MRR vs `0.0665` Raw CodeBERT RAG and `0.0519` Random):** Frozen CodeBERT places comments in a narrow anisotropic cone (`~0.93` cosine even for unrelated comments), and `best_epoch=1` on 4 of 5 runs shows the frozen line vectors + diff-only input lack the semantic signal needed to predict specific review principles (`No-InfoNCE` achieved `0.8162` triage AUC without comment alignment).
3. **Training window (`2005–2019` vs `2015–2019`) made no meaningful difference:** Restricting training to `2015–2019` (`0.8126` AUC, `0.5400` paired) matched using all `2005–2019` history (`0.8187` AUC, `0.5419` paired on seed 13), indicating the bottleneck is frozen representations and diff-only context rather than dataset size or historical drift.

---

## Recommended Next-Generation Architecture (Planted from `result-v3`)

Follow-up experiments in `docs/result-v3.md` systematically tested three non-LLM replacements for frozen CodeBERT + `BrainCore` (`src/logic_core/novel_cores.py`) and closed the empirical loop back to real `netdev` C diffs (`scripts/run_netdev_novel_bridge.py`). **Any agent picking up `result-v1` should follow the architecture and data-pairing recipe below rather than tuning losses on isolated diff hunks:**

### 1. Recommended Core: `NeuralStateMachineCore` (`src/logic_core/novel_cores.py`)
`NeuralStateMachineCore` (`1.97M` trainable params; zero LLMs, zero CodeBERT weights, zero trainable open-world symbol embeddings, zero global positional embeddings) executes contracts and code in three phases:
1. **Clause-Level Hopfield Entity Binding & `DOCS` Contract Loader:** Hashes arbitrary open-world identifiers onto a frozen Dentate-Hippocampal random unit codebook (`role_basis` QR-orthonormal slots) and loads explicit specification clauses in parallel directly into initial per-entity state registers $E^{(0)}$ and control registers $C^{(0)}$.
2. **Linear-Time $O(K \cdot (M + S))$ Statement Execution Loop:** Steps statement-by-statement through the function body, reading each symbol's **current** state $E_k^{(s)}$, running one shared attention block over $[C^{(s)}; \text{stmt}_s]$, updating control registers $C$, and updating all active entity registers via touched local writes + global control-flow cross-attention (`ctrl_to_ent_attn`) + conservative Basal-Ganglia sigmoid gating (`bg_gate_e.bias = -1.0`).
3. **Post-Execution Relational Settling & Compressed Causal Readout:** Settles $[C; E]$ and decodes verdicts/rule classes/culprit entity pointers exclusively from compressed memory $[C_{\text{final}}; E_{\text{final}}]$.

### 2. Verified Quantitative Edge (`result-v3` Two-Seed & Real-C Results)
- **Scope #1 Program Invariants (2-seed mean ± std across seeds `42, 13`; zero LLM/pretraining):**
  - `indomain_seen_apis`: **`99.0% ± 1.0%`** (seed 13: `100.0%`) vs `98.0% ± 0.3%` (`VanillaTransformer` `4.69M`) and `98.2% ± 0.3%` (`BrainCore` `1.67M`).
  - `zero_shot_ood_apis` (completely unseen symbols): **`99.1% ± 0.9%`** vs `41.9% ± 6.1%` (`VanillaTransformer`) and `96.2% ± 0.8%` (`BrainCore`).
  - `contrast_contract_flips` (verbatim identical code, flipped contract): **`99.5% ± 0.0%`** vs `74.0% ± 0.5%` (`VanillaTransformer`) and `87.8% ± 1.8%` (`BrainCore`).
  - `counterfactual_habit_apis`: **`100.0% ± 0.0%`** (`0.0%` stale-prior rate) vs `37.6% ± 3.6%` (`VanillaTransformer`) and `72.1% ± 1.1%` (`BrainCore`).
  - `depth_extrapolation` (unseen depth 3–4): **`93.1% ± 0.4%`** (`100%` on `MUTATION` and `UNION`) vs `69.4% ± 5.4%` (`VanillaTransformer`) and `57.4% ± 2.1%` (`BrainCore`).
  - `ood_depth34` (unseen OOD symbols at unseen depth 3–4): **`92.0% ± 0.8%`** vs **`17.0%`** (`VanillaTransformer` seed 42) and `58.5%` (`BrainCore` seed 42).
  - `depth_5_6_extreme` (depth 5–6): **`75.1% ± 7.6%`** (`67.5%` seed 42, `82.8%` seed 13) vs `59.0%` (`VanillaTransformer` seed 42) and `46.2%` (`BrainCore` seed 42).
- **Direct Real Linux `netdev` C-Diff Validation (`NetdevStateMachineScorer`, `824,643` params, zero CodeBERT):**
  - On `>=2022` Test using only a `154`-token closed-class C syntax lexer + frozen Hopfield identifier hashing: achieved **`0.8125` Within-Patch Top-1** (beating the `3.40M + 125M` CodeBERT Principle Core's `0.8029` and all `result-v1` baselines) and **`0.8048` Triage ROC-AUC** (`0.6698` length-matched AUC), while still plateauing at **`0.5128` Paired Rank Acc** on isolated diff hunks lacking caller/callee contracts.

### 3. Actionable Blueprint for Improving `netdev` Paired & Principle Accuracy
1. **Supply 1-hop static contract sidecars alongside each diff hunk (mandatory):** The contrast between `51.28%` paired rank accuracy on bare `netdev` hunks and `99.5%` identical-code contract-flip accuracy on Scope #1 proves the primary bottleneck is **missing context**, not model capacity. Parse local tree context at each patch's parent commit (using tree-sitter / ctags / sparse annotations) to prepend structured `DOCS` clauses summarizing callee `MAY_FAIL`/`NOFAIL` status, ownership contracts (`CALLEE`/`CALLER`), IRQ/locking context, and struct tag invariants.
2. **Feed `(DOCS_contracts, hunk_lines)` directly into `NeuralStateMachineCore` (`src/logic_core/novel_cores.py`):** Tokenize with the closed-class C + diff lexer (`DIFF_CTX`, `DIFF_ADD`, `DIFF_REM`) from `scripts/run_netdev_novel_bridge.py` and frozen `sensory_codebook` (`vocab_capacity >= 65536`) so new drivers and subsystems transfer zero-shot.
3. **Add jump-aware `LABEL` snapshots for Linux C `goto err_*;` ladders:** Remaining depth 3–6 errors in `NeuralStateMachineCore` (`RESOURCE` `70–74%`) stem from sequential traversal mixing happy-path `kfree`/`put` calls with `goto` error-exit paths; fork or snapshot register state `[C; E]` at conditional `if (...) goto lbl;` branches and merge into `LABEL lbl:` steps.
4. **Do NOT invest compute in dead ends:** Avoid frozen CodeBERT line pooling (anisotropic routing collapse), dense global `pos_emb` Transformers (overfit to hunk length and fail OOD+depth at `17.0%`), or LLM post-training.
