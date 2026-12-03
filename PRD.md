# PRD: Math-to-Code Experiment

**Status:** ready for implementation · **Stage:** experiment design; no results yet

## 1. The question

Can a small language model trained on maths write working code for an API it has never seen, if the API docs are available at inference time? More importantly, does training on multi-step maths help it compose new rules, or does it just get better at copying examples, doing arithmetic, or following a prompt?

“Logic embedding” here is a question about **internal representations**, not a claim that there's a logic vector waiting to be extracted. First establish a behavioural effect. Then test whether a representation of rule composition transfers across domains and whether intervening on it changes behaviour.

## 2. What counts as an answer?

- **Primary hypothesis:** Given the same correct docs, a model trained on multi-step maths passes more unseen multi-step programming tasks than a model trained on matched non-reasoning maths text.
- **Retrieval hypothesis:** The benefit persists with retrieved docs, and performance drops when relevant docs are removed or replaced by topically similar distractors. A gap between oracle and retrieved docs measures the cost of retrieval.
- **Docs-over-prior hypothesis:** When an API version changes semantics, can the model follow the supplied current docs rather than a plausible older rule?
- **Representation hypothesis:** A probe fitted only on maths hidden states predicts rule composition in a held-out code domain beyond lexical controls; an intervention is required before saying the representation contributes to the result.

Non-goals: train a general AI, invent a new architecture or vector database, produce a coding assistant, or infer a clean separation of knowledge and reasoning from one benchmark. A negative result is worth publishing.

## 3. Experiment ladder

| Stage | Model / training | What it can tell us |
| --- | --- | --- |
| A: local pilot | Pin a revision of [Qwen2.5-0.5B base](https://huggingface.co/Qwen/Qwen2.5-0.5B). Compare frozen base, LoRA on multi-step maths, and LoRA on matched maths controls. Same tokenizer, prompts and generation budget. | Whether additional maths training changes performance. The base may already know Python and code; this stage cannot establish coding without prior code exposure. |
| B: clean test | Randomly initialise a small decoder-only transformer (target 20–40M parameters) and train a tokenizer from the training split only; byte fallback or fixed character vocab for novel identifiers. Use the same architecture, initialisation per seed, tokenizer, optimisers and token budget in both arms. No pretrained weights or web-text mixture. | Whether maths-only exposure helps produce programs in a new, documented language. Use a constrained DSL, not Python as the primary endpoint. |
| C: representations | Freeze checkpoints from stages A/B and train small probes on maths activations. Test on code; then run a narrowly scoped intervention on held-out pairs. | Whether something measurable transfers in the representation and, separately, whether it matters causally. |

Optional Stage B follow-up: add the same tiny synthetic Python syntax primer to both arms and run the Python endpoint. Report it explicitly as a shared-priming condition, not “maths only.” Do not treat the DSL result as evidence of general Python fluency.

### Stage A/B training data

- **Maths arm:** Generate natural-language maths tasks with validated, templated solution traces: integer arithmetic, modular rules, inequalities and case splits, function composition, and state transitions. Sample depths 1–4 with controlled operand ranges and edge cases. Use exact evaluators and retain generator versions, seeds and per-family counts.
- **Active control:** Same subject matter, formats, length distribution, symbols/operators, answer lengths and token budget, but train on independent single-step exercises or literal lookup/copy tasks rather than dependent chains. Concatenate valid independent examples to match length. Do not feed deliberately wrong solutions as a control. Match supervised target-token counts and report any residual mismatch.
- **No code or benchmark docs** in either training stream. Use separately sourced and versioned generators. Reject exact and near duplicates, and write tests that catch test-only strings and templates leaking into training or retrieval. “Maths-only” refers to the training corpus, not the evaluation prompt.
- **Defaults to start:** 1k training examples and 50 eval prompts for the plumbing check; for Stage A, target 2M processed training tokens per seed, 512-token context initially, LoRA rank 16, effective batch of 16 sequences, learning rate 2e-4 and 3 training seeds. Shorten the pilot if needed after measuring memory/throughput, but use identical budgets within each comparison. Stage B starts at 10M tokens per seed with owned local compute only; extend only if the model fails to learn the training tasks and the budget allows. Fix tuning decisions on dev before running held-out eval.

## 4. Benchmark: unfamiliar APIs

1. Generate small deterministic APIs for benign toy domains (e.g. token sorting, inventory counters, score transformation). Each has a spec, complete docs, a reference implementation, examples that cover only primitive operations, and hidden tests for compositions. Randomise function and argument names and vary semantics across families; renaming alone doesn't make an API novel.
2. Stage A asks for a single Python function calling an injected toy API; Stage B asks for a short expression in a fixed DSL with only calls, literals, variable references and bounded conditionals. In Stage B include syntax and primitive-call docs for all arms at eval time. Prefer short names that fit the shared vocabulary. Start with three task types: direct use, 2–4 operation compositions, and boundary/branch behaviour.
3. Split by **program template and API family**, not random rows. Start with 3 public dev families (about 90 tasks) for prompts and tuning; target 12 held-out families with 20 multi-step tasks per family plus direct-use controls. Count API families, not mutations, as independent units. Freeze manifests, metrics and run settings before scoring. Keep held-out generators/seeds and gold programs out of retrieval and out of Git until the evaluated models are frozen. Log hashes for auditability; any released test set becomes retrospective only for later experiments.
4. Generate paired variants with identifier permutations and counterfactual API versions (e.g. same function name, opposite boundary behaviour). In the docs-over-prior test, give a v1 usage example explicitly labelled as old, then supply v2 docs; score only cases where v1 and v2 produce different outputs. Compare v2 cases with and without the old example.
5. Example: docs define an unfamiliar API where `naro(x, y)` returns the larger input except on ties, when it returns 0, and `veki(x)` maps negatives to 1 and everything else to 0. Ask for a function applying `veki` to `naro` of two inputs. Hide tests for unequal negatives, mixed signs and ties. Vary semantics in the benchmark so a general-purpose `max` shortcut fails.

### Docs conditions

Run every main arm on the same task IDs with the same prompt format, tokenizer-appropriate context cap and output budget:

| Condition | What the model sees | Purpose |
| --- | --- | --- |
| Oracle | Exact relevant doc chunks, no gold program | Isolate doc use from retrieval errors; primary comparison |
| RAG | Top-k chunks from an index of API docs only, with distractors; start with BM25, k=3 | Measure practical performance without a hosted embedding service |
| No API docs | Task and response-format instructions only, plus the same DSL grammar when applicable | Detect prior knowledge, leakage or shortcuts |
| Distractor docs | Length-matched chunks for other APIs | Control for extra context and spurious retrieval |
| Wrong-version docs | Prior-version docs substituted in a diagnostic subset | Detect whether output semantics track the supplied docs; report both v1 and v2 pass rates |

Measure required-chunk recall@k separately; canonical chunk order for oracle, fixed index/tie order for retrieval. Never index gold outputs or tests. Use greedy first-attempt decoding for the primary metric. No feedback or repair loop.

## 5. Scoring and decision rules

- **Primary:** On multi-step held-out tasks in the oracle condition, report the difference in strict first-attempt pass rate (all hidden tests pass) between maths and active control. Average tasks within each family, then families equally; average the paired per-seed effects and show every seed. Use a paired family bootstrap (10k resamples, fixed analysis seed) over matched API families, preserving task and model pairings. With three training seeds, the interval describes family variation under these seed runs, not strong evidence of robustness to arbitrary training seeds.
- **Pilot decision:** Treat a gain of at least 5 percentage points with a paired 95% interval excluding zero as promising, provided the gain is not confined to arithmetic-only tasks or identifier conventions. Below that, report uncertainty and diagnose the bottleneck; don't retune on the held-out set. This is a practical threshold, not a power guarantee.
- **Secondary:** report frozen baseline, RAG pass rate, recall@3, syntax/parse success, valid API-call rate, no-doc and distractor scores, direct vs multi-step, and version-adherence rates. Show counts, pass-rate deltas, family breakdown, confidence intervals where appropriate, and training compute. The primary contrast is fixed; other comparisons are diagnostic.
- **Decompose failures:** Syntax, unknown API, wrong arguments, incorrect composition, incorrect branch/boundary, and timeout. Compare with deterministic reference solutions, a direct example-copy baseline and known wrong programs (including old-version rules and swapped arguments). If both models can handle direct tasks but fail composition, that constrains the interpretation. If maths improves syntax but not semantic correctness among parseable programs, call it a formatting benefit, not reasoning transfer.
- **Runner boundary:** Prefer a bounded DSL interpreter or an allowlisted Python AST subset interpreted without `exec`/`eval`. No imports, filesystem or network access, reflection, shell, or open-ended loops. Enforce size, execution-step and timeout caps. Gold solutions must pass; known wrong variants must fail. Any future full-Python track requires a separate isolated runner, not execution on the host.

## 6. Follow-up: test the “logic embedding”

1. Define a shared label before looking at activations (e.g. whether solving the task requires a data-dependent branch, or the dependency depth of a composition), independent of operator names and domain. Construct matched pairs that balance vocabulary, prompt lengths, and answer format.
2. Use the last prompt position before generation, same checkpoint and coordinates across maths and code. Cache states at selected layers. Fit a regularised linear probe on maths only, select layer/hyperparameters on maths dev, then score the frozen probe on unseen code families. Report balanced accuracy vs majority, bag-of-tokens, and shuffled-label probes, including identifier and template shifts. Compare probe results within each checkpoint; don't apply a basis learned on one model to an independently initialised one.
3. If evidence survives controls, predeclare one target layer and intervention on development pairs. Patch activations or ablate the probe direction on identical-format minimal pairs; compare counterfactual response shifts against norm-matched random directions, same-label patches and direct-use tasks. Evaluate on held-out pairs. If overall syntax degrades or random controls have the same effect, the intervention is not evidence for transferable logic.
4. Keep claims separate: behavioural transfer, a decodable signal, and evidence for causal use are different results. A probe can read incidental information; none of these outcomes proves “logic” lives in a single vector.

## 7. Implementation handoff

Use Python, PyTorch, [Transformers](https://github.com/huggingface/transformers), [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) and [PEFT LoRA](https://huggingface.co/docs/peft/main/en/developer_guides/lora) for Stage A. Reuse Transformers for the random-init decoder and scikit-learn for probes. Existing harnesses such as [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) are useful references for reproducible evaluation; the custom pieces here are synthetic API families, the bounded program scorer, and the controlled experiment matrix. Start on one CUDA GPU with an 8 GB memory target: batch size 1 and gradient accumulation first; benchmark memory and tokens/sec in a smoke test. If needed, reduce context/batch or switch both trained arms to the same quantised setup and record the change. No paid compute or API dependency.

**Proposed layout (not implemented):**

- `src/math_to_code/data/`: maths/control generator and manifest checks
- `src/math_to_code/bench/`: API specs, doc rendering, benchmark generator, reference and bounded scorer
- `src/math_to_code/{train,retrieval,eval,probes}/`: CLI modules and analysis
- `configs/`: pilot/full configs, pinned model revision, decoding and seed settings
- `tests/`: reference-vs-mutant checks, disjoint split checks, retrieval hygiene and CPU smoke test
- `runs/`: ignored checkpoints, generated data, logs and per-run outputs; publish curated aggregate reports only

**Minimum records:** task JSONL contains `task_id`, `api_family`, `template_id`, `version`, `split`, `difficulty`, prompt, required doc IDs and a hidden-test reference. Training JSONL contains example ID, seed, family, prompt, target and generator version. Predictions contain run/task IDs, docs condition, ranked doc IDs, decoded output, parse status, test pass count and error class. Each run saves commit, dependencies, data/config hashes, model revision & adapter, seed, supervised/processed token counts, hardware, wall time and memory. Pin dependencies after the first successful local run.

| Milestone | Work | Done when |
| --- | --- | --- |
| M0: benchmark first | Implement two dev API families, a DSL scorer, Python AST subset if needed, manifests and mutant fixtures. | Deterministic generation, valid references pass, invalid/mutated programs fail, and leak/split tests run on CPU. |
| M1: measurement plumbing | Add docs conditions, frozen baseline and result aggregation. Create the held-out spec and lock it before final scoring. | Same task IDs across all conditions; reference scores and retrieval recall are checked; 50-prompt dev smoke produces a report. |
| M2: local fine-tuning pilot | Run the matched training arms and score the frozen benchmark. | Three paired seeds, per-family scores, confidence interval, budget report and go/no-go for expansion. |
| M3: strict exposure test | Train the random-init models and evaluate the DSL track. | Exposure/manifests auditable and results reported separately from the pretrained pilot. |
| M4: representation follow-up | Run probes and only then try interventions. | Controls included and the report says what the results do and don't support. |

**Pick-up point:** Do M0 before downloading weights or training anything. Write one deterministic dev family (three primitives), a tiny DSL evaluator, one correct program and two plausible wrong programs. Add tests for ties, argument order and input boundaries. Then add a structurally different family. Start training only after the scorer can reliably tell them apart.
