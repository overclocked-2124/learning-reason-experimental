# Math-to-Code Experiment

Can a small model trained on maths use what it learns to write working code for an API it has never seen, if you give it the docs at test time?

Start with a small pretrained model and compare maths fine-tuning against matched non-reasoning training. Then repeat from random weights to test the stricter version without unknown pretraining exposure. A separate representation study asks whether any transfer is visible in the model's hidden states.

**Status:** Experiment design only. No training runs or benchmark results yet.

**Start here:** [PRD](PRD.md). The first milestone is to build the synthetic API benchmark and prove that its tests distinguish correct programs from plausible wrong ones.
