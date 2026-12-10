# Research notes

## Why this experiment

A code generator may miss rules that apply to its draft, especially when there are many standing rules. A separate verifier can receive the same candidate and score relevant principles independently of the generator's prompt. The research question is whether the verifier can do that cheaply and reliably using frozen representations. Prompt length effects are a motivation; the study should measure them with concise, retrieved, and larger rule packs where relevant. [Lost in the Middle](https://arxiv.org/abs/2307.03172), [When Instructions Multiply](https://arxiv.org/abs/2509.21051)

The original before/comment/after idea makes a useful mining format. A production verifier sees a live candidate before a reviewer explains the mistake. This design trains on the canonical rule, candidate code, and visible repository evidence. A review and its verified fix annotate what happened, identify useful spans, and can train a ranking signal.

## Architecture precedents

- **SUFFICE-RAG (AIML-EL):** Retrieve evidence, use frozen component models to derive features, fit a cheap combiner, and compare with a judge. The reference implementation is Variant A in `src/suffice_rag/rag/systems.py`, with cached training rows in `rag/training.py` and lightweight models in `gate/combiner.py`. The coding version asks whether a rule applies, whether the needed evidence is present, and whether the candidate complies. Use identical supplied evidence for a controlled scorer comparison, then measure the loss under retrieval. This project needs its own checkpoints, labels, and thresholds.
- **FEVER and FactCC:** FEVER supplies supported, refuted, and insufficient-information verdicts alongside evidence. FactCC uses controlled synthetic corruption and evidence spans. These are precedents for the supervision format and diagnostics in a different domain. [FEVER](https://aclanthology.org/N18-1074/), [FactCC](https://aclanthology.org/2020.emnlp-main.750/)
- **Sentence-BERT and Large Concept Models:** SBERT shows the efficiency of computing separate embeddings. Meta's Large Concept Models predict sentence embeddings in SONAR space. Both motivate the representation experiment. Program control flow and policy satisfaction still need direct evaluation. [Sentence-BERT](https://aclanthology.org/D19-1410/), [Large Concept Models](https://arxiv.org/abs/2412.08821)
- **Code encoders with program structure:** GraphCodeBERT incorporates data-flow relationships. It motivates a later representation comparison if a single pooled vector misses facts about which value is passed or modified. [GraphCodeBERT](https://arxiv.org/abs/2009.08366)

## Closest work on review and principles

| Work | Overlap with Learning Reason |
| --- | --- |
| [CodeReviewer](https://arxiv.org/abs/2203.09095) and [LegoReview](https://arxiv.org/abs/2612.00862) | Code-diff pretraining, review generation and refinement, and reconstruction of verifiable feedback from PR histories. They inform data quality and scope. |
| [Leveraging Code Language Models for Code Smells Detection](https://www.mdpi.com/2076-3417/16/14/7040) and [Concept Bottleneck Models](https://proceedings.mlr.press/v119/koh20a.html) | Learned detection of named smells and concept-level predictions. A verifier with only a fixed rule bank needs an explicit comparison against this kind of supervised classifier. |
| [R3](https://arxiv.org/abs/2505.13388) and [SWE-Gate](https://arxiv.org/abs/2609.04167) | Evaluation conditioned on textual rubrics and assessment of review-derived constraints alongside functional correctness. These are direct conceptual and evaluation precedents. |
| [Coder-Reviewer Reranking](https://proceedings.mlr.press/v202/zhang23av.html) | Generate candidates and select among them with a reviewer. The follow-up here uses rule compliance as part of the selection criterion. |
| [Contrast Sets](https://arxiv.org/abs/2004.02709) and [Rethinking Training Data for Generating Code Review Comments](https://arxiv.org/abs/2607.25851) | Evaluate decisions under small relevant changes and check that review comments are aligned with the code and input scope. |
| [Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) | An example of steering in a generator's own activation space. The external verifier would need a separate mapping and causal test before steering claims. |

The literature surveyed for this plan contains close matches to the component ideas. The intended contribution is a measured comparison of **frozen rule-and-code representations for evidence-grounded compliance**, especially when code, rules, or context change. Priority and performance remain research questions.

## Failure modes and experiments

| Failure mode | Test or design response |
| --- | --- |
| Diff alone omits the caller, contract, or exit path. | Compare diff-only, identical supplied spans, and retrieved spans. Report how often retrieval includes every fact required for the verdict. |
| A pooled embedding treats a fix and its violation as nearly identical. | Use matched variants, compare multiple source-linked span vectors, and run a same-evidence joint reader. Treat cosine as a retrieval signal and train verdicts directly. |
| Model learns `close`, `finally`, identifiers, or common fix shapes. | Include valid and invalid examples with the same language constructs, test the same patch under flipped contracts, and compare against lexical and code-only controls. |
| A later edit or merged PR provides a noisy label. | Reconstruct the reviewed commit and first attributable resolution. Record disagreement and exclusion reasons and avoid treating missing comments as clean labels. |
| Old repository content leaks through pretrained weights or through duplicated patches. | Use repository groups and fresh held-out variants, track encoder provenance, and scope the resulting claim to the evaluation. |
| Many rules produce noisy reviews even with good individual metrics. | Report false findings per PR, performance at matched thresholds, applicability filtering, and targeted text baselines as the bank grows. |
| A fast head saves little across the full workflow. | Measure retrieval and encoder cost on uncached inputs, then track generation and possible repair cost in later end-to-end comparisons. |
| A score is treated as proof of safety or as a repair. | Return a scoped verdict with evidence and abstention. Evaluate proposed repairs with tests and independent rule checks. |

## Standby idea — repository-specific review models

An organization could use an **architecture linter** that checks pull requests against its engineering standards and repository-specific rules. For example, a service might require all database access to go through its repository layer, with a documented exception for migrations. A finding would cite the applicable policy and the code that triggered it.

- **Versioned rule packs.** A shared verifier loads organization-wide rules and approved repository overrides, along with examples and exceptions. Explicit architecture constraints can use deterministic checks where practical.
- **Shared model with a repository-specific head.** Train a small classifier for each repository on top of a shared code encoder. Use accepted and dismissed findings with documented reasons to learn which findings matter to that team.
- **Organization adapter.** Fine-tune a small adapter on approved examples across the organization, then supply repository-specific rules at review time. This gives repositories with little review history a shared starting point.

Keep approved policies in version control so teams can see and revise their standards. If revisited, compare whether learned customization catches more useful findings than rule packs alone at the same false-alarm rate on later pull requests. **Status: Standby.**
