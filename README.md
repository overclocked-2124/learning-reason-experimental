# Learning Reason

Can a small model judge whether a code change follows an engineering rule, using frozen embeddings of the rule, patch, and relevant repository evidence?

Learning Reason is a research project for an evidence-backed code verifier. It scores one rule at a time, cites the code or contract behind the verdict, and can abstain when essential context is missing. The first experiment uses Java resource ownership and cleanup cases mined from historical open-source reviews. It compares a lightweight embedding scorer with a small model that reads the rule and code together and with a targeted LLM reviewer.

**Status:** Research design and training plan. Dataset reconstruction, model training, and evaluation are pending.

| Document | What it contains |
| --- | --- |
| [PRD](PRD.md) | Research question, verifier architecture, baselines, evaluation, and scope |
| [Dataset and labeling](docs/dataset.md) | Historical sources, annotation rules, complete example, and split policy |
| [Training plan](docs/training-plan.md) | Ordered milestones, Colab budget, outputs, and progression criteria |
| [Research notes](docs/research-notes.md) | Prior work, design decisions, and ways the experiment can fail |

Start with the [historical review audit](docs/training-plan.md#phase-0-review-audit-and-fixtures). It determines how many candidate threads have recoverable revisions and enough evidence to train on.
