# Learning Reason PRD

**Direction:** Latent principle verifier for code review

**Status:** Research specification. Implementation, training, and measurements are pending.

## 1. Research question

Can a small model judge whether a candidate patch follows an engineering rule using independently computed, frozen embeddings of the rule, patch, and relevant repository context? Can it reach comparable review quality to a targeted LLM at lower verification cost on repositories held out from training?

An engineering rule states an obligation and the conditions under which it applies. For example, only the owner may close a resource handle, and the owner must release it on applicable exit paths. Testing a rule may require an unchanged caller, a contract, or a test elsewhere in the tree. A historical review and its resolution supply supervision. At inference, the system reads the candidate and evidence available at the candidate's commit.

### Research claims in order

1. **Evidence sufficiency.** The verifier can distinguish a supported finding, an applicable rule that is satisfied, a rule that does not apply, and a case with insufficient evidence.
2. **Representation.** A small head over frozen embeddings can score the judgments above when given the same evidence as a token-level model.
3. **Rule conditioning.** Changing the relevant rule changes the verdict appropriately. Paraphrasing a rule leaves it stable. Training on one family and testing on another is a separate, stronger claim, requiring held-out families.
4. **Practical verification.** Automatically retrieved evidence preserves enough accuracy to deliver useful findings at lower measured cost. Candidate reranking is a downstream experiment after the core verifier is evaluated.

## 2. Scope

| Initial scope | Follow-up |
| --- | --- |
| One language, Java. One rule family for the audit: resource ownership and cleanup. Start with borrowed-resource closure and cleanup on exceptional exits where the repository defines an obligation. | Add rule families with independent evidence, such as mutation of caller-owned input or repository-specific dependency boundaries. |
| Historical open-source review revisions, with a pre-2020 cohort for training and development. Small controlled variants test what changes the verdict. | Separate recent, cross-language, and unseen-rule-family evaluations. |
| Offline rule-by-rule verdicts and located evidence. | Candidate reranking, review of multi-file changes at scale, and measurements as the rule bank grows. |
| Frozen encoders plus a lightweight classifier. A small cross-encoder and an LLM judge provide reference points. | A span-aware attention head or encoder adaptation if the pilot identifies a representation bottleneck. Generator hidden-state steering is a separate research question requiring access to the generator and a validated mapping. |

## 3. Verifier design

1. **Collect evidence.** Pin the candidate and base commits. Gather the candidate diff, changed methods, relevant callers, ownership or API contracts, and nearby tests from the candidate snapshot. Start with path, symbol, and lexical retrieval. Compare against manually supplied spans to measure what retrieval misses.
2. **Encode.** Precompute frozen embeddings for canonical rules and input spans. Cache code by commit, path, range, encoder revision, and preprocessing settings. Compare one pooled patch vector against several separately identified spans. The encoder still reads tokens. The learned head consumes only vectors or derived numerical features.
3. **Score.** Start with a regularized linear classifier and a small feedforward network over rule, patch, and evidence vectors and their interactions. Learn the verdict on one rule at a time. The first evidence scorer can rank the supplied span IDs with the same rule-conditioned representation. Compare a single verdict head with an explicit evidence gate only after establishing a baseline.
4. **Return a verdict.** Return calibrated class scores and cited spans for determinate decisions. Return the missing evidence type when possible for `insufficient_evidence`. Treat low confidence as an operational abstention and record it separately from the semantic label `insufficient_evidence`.
5. **Use the score.** A later generator workflow can rerank the same candidates or ask for a revision using the rule and cited source. A score or embedding displacement alone gives no concrete edit instruction.

The design draws from AIML-EL's SUFFICE-RAG pipeline: gather evidence, derive fixed features, fit a small decision model, and compare with an LLM on shared inputs. Its before-draft gate becomes a check for applicable, adequate evidence on a code candidate. See [research notes](docs/research-notes.md#architecture-precedents) for the mapping and related work.

## 4. Comparisons and evaluation

| Comparison | Question it answers |
| --- | --- |
| Lexical or syntax heuristic and applicable static checker | Does learning improve on available inexpensive checks? |
| Code-only head, fixed rule IDs, and shuffled rule vectors | Do the actual rule embeddings contribute beyond code patterns and rule identity? |
| Frozen embedding head versus small cross-encoder | Does separately embedding the inputs preserve the evidence as well as reading the inputs jointly? Match the pretrained checkpoint family where practical. |
| Targeted LLM judge on the same evidence | How do quality, latency, and cost compare when the judge receives the actual rule and the same code? An LLM with all rules and an LLM with retrieved top rules can be separate later baselines. |
| Supplied evidence versus automatically retrieved evidence | Is failure due to missing evidence at input or incorrect judgment on evidence the model received? |

- **Primary use case:** Flag violations on naturally sampled, independently adjudicated cases from held-out repositories. Report violation recall at a threshold chosen on calibration data for a provisional 90% precision target. Report achieved precision, recall, abstention coverage, and false findings per PR together. If calibration support is too sparse, report the counts and the precision–recall curve as exploratory.
- **Diagnostic endpoints:** Report the verdict confusion matrix, required-evidence recall at a fixed context budget, evidence span hit rate, and matched-pair verdict accuracy. A pair succeeds only when both verdicts are correct. Report score shifts under paraphrases, rule swaps, and removed context. Test selected evidence for containment of the deciding fact, as a correct label can still have the wrong citation.
- **Generalization:** Group by repository family, keep related revisions and variants together, and split before sampling training variants. Keep familiar rules on new repositories separate from held-out rule families and languages. Public benchmark examples and datasets with uncertain overlap are retrospective checks.
- **Costs:** Report cold and warm encoder latency, retrieval and head latency, memory, parameter counts per component, and hosted judge usage on the same inputs. Later reranking reports generation and repair cost as well. Report an oracle over the fixed candidate pool so the reranker is credited only for selection.
- **Confidence:** Report denominators, per-repository results, and uncertainty by repository group when there are enough groups. Compare on the same cases and distinguish natural prevalence from the balanced diagnostic sets.

## 5. Readiness and decision

The [training plan](docs/training-plan.md) defines what evidence must exist before each run. Training begins with independently checked labels, an auditable split, and a baseline that validates the annotation and scoring pipeline.

Advance the embedding design if it beats code-only and lexical controls on the same cases, reacts correctly to matched rule and context changes, and offers a useful cost–quality trade-off against the joint reader and LLM judge. A small pilot is a development decision. Stronger claims require a larger, frozen evaluation. If supplied evidence fixes the problem, prioritize retrieval. If the joint reader consistently beats the pooled head even with equal supplied evidence, prioritize representation. If reviewers disagree or fixes cannot be attributed, improve the data before expanding training.
