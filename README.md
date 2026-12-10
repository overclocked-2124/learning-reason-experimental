# Learning Reason

Can a small model judge whether a code change follows an engineering rule, using frozen embeddings of the rule, patch, and relevant repository evidence?

Learning Reason proposes a code verifier that scores one rule at a time, cites the code or contract behind its verdict, and abstains when essential context is missing. The first pilot will use Java resource ownership and cleanup cases from historical open-source reviews. It will compare a lightweight embedding scorer, a small model that reads the rule and code together, and a targeted LLM reviewer on the same evidence.

**Status:** Research design and training plan. Dataset reconstruction, model training, and evaluation are pending.

| Document | What it contains |
| --- | --- |
| [PRD](PRD.md) | Research question, verifier architecture, baselines, evaluation, and scope |
| [Dataset and labeling](docs/dataset.md) | Historical sources, annotation rules, complete example, and split policy |
| [Training plan](docs/training-plan.md) | Ordered milestones, Colab budget, outputs, and progression criteria |
| [Research notes](docs/research-notes.md) | Prior work, design decisions, and ways the experiment can fail |
| [External literature audit summary](docs/external-literature-audit-summary.md) | Findings that affect the pilot, including noisy review labels, evidence lost in embeddings, and false alarms on clean PRs |

Start with the [historical review audit](docs/training-plan.md#phase-0-review-audit-and-fixtures) to see how many threads have recoverable revisions and enough evidence to train on. The pilot will test whether the verdict changes when resource ownership changes, stays stable after harmless edits, and avoids false findings on clean pull requests.
