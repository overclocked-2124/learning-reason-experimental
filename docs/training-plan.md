# Training plan

**Current state:** Documentation and experiment design. The first execution task is the historical review audit. The working scope is Java resource ownership and cleanup, with 400 Colab compute units available for the project and 200 replenished monthly as reported by the owner. The allocation below is a proposed envelope.

## Phase 0: Review audit and fixtures

- **Inputs:** [CROP](https://crop-repo.github.io/) review records and Git snapshot downloads for Java projects. Start with approximately 50 candidate threads across multiple projects. Search decision-relevant terms such as `close`, ownership, resource, and cleanup. Include a small sample outside the keyword hits so the audit can spot retrieval bias.
- **Work:** Reconstruct reviewed and resolving patchsets, pin the cutoff, and record precisely which revisions can be recovered. Audit whether the rule applies, whether the fix is attributable, and whether the candidate snapshot gives enough context. Apply the [dataset contract](dataset.md). Manually build a few cases that include same-code/opposite-ownership, legitimate alternate cleanup, and missing evidence.
- **Outputs:** Versioned source manifest, review ledger with all dispositions, rule definitions, reproducible fixture records, and counts by repository, verdict, and exclusion reason.
- **Exit evidence:** Another reviewer can trace each accepted row to the deciding spans and reproduce the reviewed-to-resolved comparison. The fixtures demonstrate the expected verdict changes. If too few repositories or clear findings survive, test the GitHub route on a small sample or narrow to a reliably adjudicated rule. Treat the audit as a data feasibility check.

## Phase 1: Dataset and Colab smoke run

- **Inputs:** Audited examples, fixtures, source map, and candidate model cards. Expand toward **250–500 adjudicated judgments** as a planning target, tracking unique review groups and synthetic variants separately. A smaller dataset can validate the pipeline and expose shortcuts. It supports weaker conclusions.
- **Work:** Assign whole repository families to train, development, calibration, and test before materializing variants. Record labels and independent evaluation judgments. Pin checkpoint and tokenizer revisions, dependencies, context limits, preprocessing, and seeds. Begin with a modest code encoder such as [CodeBERT](https://huggingface.co/microsoft/codebert-base). A same-family joint reader is a fair starting comparator. Evaluate a code-and-text retrieval encoder such as [BGE-Code](https://huggingface.co/BAAI/bge-code-v1) as a measured upgrade if needed.
- **Colab work:** Run one small encode job on representative patch lengths, then one tiny head fit and replay. Log actual units consumed, examples per second, peak memory, caching behavior, and truncation. Use local CPU for schema checks, lexical baselines, and linear fits where feasible.
- **Outputs:** Split manifests and hashes, dependency and model pins, cached embeddings with IDs, one smoke run manifest, and a measured estimate for the next run.
- **Exit evidence:** The split audit confirms group disjointness. The end-to-end path can read the input fields, fit the head, emit a verdict and permissible span IDs, and reproduce predictions from cached features. Record coverage before scoring a final test. If labels or independent groups are too sparse, continue development and collection.

## Phase 2: Train the frozen verifier

- **Inputs:** Frozen training views, rule bank, pinned encoder outputs, and development/calibration groups.
- **Work:** Fit the lexical and code-only controls, then regularized logistic regression and a small feedforward head. Start with supervised verdict classification. Add a paired ranking loss on verified before/after groups only as an ablation, and add span supervision where checked evidence is available. Compare pooled patch encodings with a few source-linked span embeddings. Use a fixed seed for deterministic steps and record multiple seeds for stochastic runs if feasible.
- **Controls:** Rule ID features, shuffled rule vectors, matched rule swaps, contract removal, and legitimate alternative implementations. For closed-bank comparisons, the rule-ID control sees the same known rules. For the later unseen-family test, provide an explicit unknown-rule handling baseline. Measure static checks on the cases where their assumptions are met.
- **Outputs:** Versioned heads, immutable configuration, predictions and span rankings for development views, per-rule error analysis, and a model choice with a recorded reason.
- **Exit evidence:** The model learns more than lexical or code-only controls on meaningful paired cases. Pick the next experiment based on the observed failure, such as more data, better context, or a better representation. Keep thresholds and architecture choices off the reserved test groups.

| First-fit setting | Starting value to verify on development data |
| --- | --- |
| Input budget | Up to four evidence spans per candidate. Record original lengths and any truncated or excluded spans. Keep the actual visible content matched when comparing dual and joint readers. |
| Feature inputs | Frozen rule and patch vectors, up to four separately encoded evidence spans, and simple interaction features such as element-wise products. Use an explicit mask for absent spans. |
| Lightweight models | Regularized multinomial logistic regression and a one-hidden-layer network with 128 hidden units. For the network, start with AdamW, a learning rate of 0.001, batch size 32, and up to 20 epochs with early stopping on development loss. |
| Run controls | Seed 13 for the smoke run. For a confirmatory stochastic comparison, use seeds 13, 37, and 53 if feasible and report each result. Select and record the model, loss, and threshold before the test run. |

## Phase 3: Compare on identical evidence

- **Inputs:** Candidate head chosen on development data, calibration groups, frozen test manifest, and a small cross-encoder and targeted LLM judge.
- **Work:** Select thresholds on calibration data and record them before opening test results. Compare using identical cases and matched evidence budgets, first with supplied evidence and then with retrieval. Record inference time for retrieval, encoding, and verdict separately, along with total time and hosted usage. Hardware and runtime differences belong in the report.
- **Outputs:** Verdicts, cited spans, evidence recall, precision/recall and abstention results, per-repository intervals where appropriate, and false findings per PR. Report the natural and controlled splits separately.
- **Exit evidence:** State whether the main bottleneck is dataset quality, available evidence, retrieval, or representations. For a rerun after test-driven changes, reserve a fresh confirmatory holdout.

## Phase 4: Expand a supported result

- **If rule vectors add value:** Add distinct rule families, such as caller-owned input mutation and dependency boundaries, and reserve entire families for an unseen-rule evaluation.
- **If retrieval dominates:** Add versioned symbol and caller lookup, then compare evidence recall and end-to-end results using fresh cases.
- **If the joint reader dominates:** Try narrower span embeddings with an evidence scorer or a small amount of encoder adaptation, with a matched baseline.
- **If reranking is justified:** Evaluate a fixed pool containing alternatives judged against the same rule and functional checks. Report selected-candidate success, the fraction of pools with at least one good candidate, and full cost including generation. Larger rule banks and cross-language transfer get separate experiments.

## Proposed Colab allocation

| Work | Compute units |
| --- | ---: |
| Phase 0 audit and fixtures on local CPU | 0 |
| Phase 1 setup, smoke tests, throughput and cache measurement | 20 |
| Phase 2 embedding runs and development comparisons that need a GPU | 60 |
| Phase 3 matched cross-encoder runs and final scoring | 120 |
| Phase 4 targeted expansion or encoder adaptation | 120 |
| Reserve for repeated seeds, runtime interruptions, or a diagnosed bottleneck | 80 |
| **Total** | **400** |

These allocations are planning ceilings. The smoke run measures the actual rate for the available accelerator. Estimate the next job from measured units per processed example for the same input and hardware settings, with room for cold starts and retries. Record any reassignment in the run log. Compute units and hosted API fees are separate expense categories. Checkpoints, predictions, and manifests should persist between notebook sessions because Colab runtimes and available accelerators vary. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

## Run handoff

Each run should preserve the project commit, dataset and split hashes, model and tokenizer revisions, input and output schemas, seed, hyperparameters, hardware, wall time, observed Colab units, cache path, checkpoints, and a command or notebook entry for resuming. Preserve per-case predictions so disagreements and failures can be inspected. Commit reusable scripts, notebook sources, configs, and curated reports as those deliverables are built. Keep generated caches, weights, tokens, and credentials out of Git.

The first notebook should read a pinned manifest, validate it, load or create the embedding cache, fit the chosen lightweight head, and evaluate it on the designated split. Keep dataset preparation runnable separately so a failed Colab session does not require remining the reviews.
