# Dataset and labeling

The dataset is a collection of engineering-rule judgments tied to specific code snapshots. Store historical review records as provenance. Derive separate model inputs and targets from those records.

## Source order

| Source | Role |
| --- | --- |
| [CROP release and downloads](https://crop-repo.github.io/) · [2018 dataset paper](https://2018.msrconf.org/details/msr-2018-Data-Showcase-Papers/8/CROP-Linking-Code-Reviews-to-Source-Code-Changes) | Start here for Java. CROP links Gerrit reviews to complete code states for patch revisions, including reviewed states that may be absent from normal repository history. Check the actual download and revision coverage for the selected projects during the audit. |
| [Source{d} GitHub ReviewComments](https://github.com/src-d/datasets/blob/master/ReviewComments/README.md) · [GH Archive](https://www.gharchive.org/) · [GitHub review comments API](https://docs.github.com/en/rest/pulls/comments?apiVersion=2022-11-28) | Alternate or scale-up route for historical GitHub examples. The Source{d} index reports 25.3 million review comments from 2015–2018. Use historical events to discover candidates and API fields such as original commit ID and diff hunk to anchor reconstruction. Count successfully reconstructed, attributable cases separately from discovered comments. |
| [LegoReview](https://arxiv.org/abs/2612.00862) · [Tufano et al. replication package](https://zenodo.org/records/5896840) | References for linking comments to revisions, recognizing withdrawals and rejections, and auditing noisy pairs. Any imported examples need timestamp, provenance, and overlap checks. |
| [FineCR](https://arxiv.org/abs/2612.01019) · [SWE-Gate](https://arxiv.org/abs/2609.04167) · [Qodo PR-Review-Bench](https://huggingface.co/datasets/Qodo/PR-Review-Bench) | External checks. FineCR connects manually verified review findings to their resolutions. SWE-Gate supplies functional and compliance tests and supports a later candidate-ranking experiment. Qodo injects findings into real PRs and is useful for secondary review detection. Keep benchmark findings away from model inputs and tune on separate data. |

For the historical cohort, require the reviewed revision, review finding, and verified resolution to predate **2020-01-01 UTC**. Record source, fork lineage, license reference, commit IDs, timestamps, and exclusion reason. Missing timestamps or snapshots make a record unsuitable for this strict cohort. Older review dates constrain the project's training data. Pretrained checkpoints can still contain historical repositories.

## Reconstruct and qualify a case

1. Recover the base or comparison commit, the exact candidate commit the reviewer saw, and the first candidate revision that clearly addresses the individual finding. The base-to-candidate diff represents the original proposal. The reviewed-to-resolved diff identifies what changed during review.
2. Trace the comment to one concrete obligation and record the smallest code and context that establish it. Keep related hunks, caller relationships, and unchanged contracts. Treat a resolved thread, merged PR, or later edit as a screening signal. Confirm the fix and ownership or cleanup obligation from the snapshots.
3. Normalize the finding to reusable rule text, and record its scope and known exceptions. Keep the case-specific wording, reviewer identifiers, fix text for the original side, and verdict outside the model-visible input. A reviewer comment can point at a contract that is absent from the candidate. Such a view may warrant the insufficient-evidence label.
4. Keep naturally compliant and inapplicable cases as well as violations. A silent review is unlabeled. Sample it only if the code can be adjudicated. Retain ambiguous, rejected, unrelated, and unrecoverable cases with disposition and reason in the audit ledger.
5. Create matched variants from clean evidence. Change one decisive fact, such as ownership, exit path, or policy wording. Preserve identifiers and surrounding structure when feasible. Add an equivalent implementation and a context-removed variant. Mark the source of each variant and keep them in one group. Keep naturally sampled cases separate for estimating production-like precision.
6. Independently review the pilot evaluation labels and spans. Record disagreements, the final adjudication, and the supporting source. Where a check or test can establish the fact, store its output as labeling provenance. Output from a checker used to create labels is also a baseline on those cases.

| Verdict | Annotation condition |
| --- | --- |
| `violated` | The obligation applies and the supplied evidence establishes a breach. |
| `satisfied` | The obligation applies and the supplied evidence establishes compliance for the scoped behavior. |
| `insufficient_evidence` | An applicable or potentially applicable rule cannot be decided from the supplied view. Record the missing fact. |
| `inapplicable` | The evidence establishes that the rule is outside the case's scope. |

## Worked training record

The following is an authored example. The rule scopes closure authority, so the fixed row below does not independently certify all cleanup paths.

```json
{
  "case_id": "example-borrowed-reader-before",
  "group_id": "example-reader-ownership",
  "provenance": {
    "source": "authored_fixture",
    "repository": "example/java-reader",
    "review_ref": null,
    "base_ref": "fixture-base",
    "candidate_ref": "fixture-before",
    "resolution_ref": "fixture-after",
    "review_note_for_labeling": "The caller owns this input. It already closes it."
  },
  "input": {
    "rule_id": "resource.owner_may_close",
    "rule": "Only the owner of an input stream may close it.",
    "language": "java",
    "patch": "@@ -12,3 +12,4 @@\n static int read(InputStream input) throws IOException {\n     int value = input.read();\n+    input.close();\n     return value;",
    "spans": [
      {
        "id": "reader-close",
        "path": "Parser.java",
        "start_line": 14,
        "end_line": 14,
        "text": "    input.close();"
      },
      {
        "id": "caller-owner",
        "path": "Loader.java",
        "start_line": 21,
        "end_line": 23,
        "text": "try (InputStream input = Files.newInputStream(path)) {\n    return Parser.read(input);\n}"
      },
      {
        "id": "borrow-contract",
        "path": "Parser.java",
        "start_line": 10,
        "end_line": 10,
        "text": "// The caller retains ownership of input."
      }
    ]
  },
  "target": {
    "verdict": "violated",
    "evidence_span_ids": ["reader-close", "borrow-contract"],
    "missing_evidence": null
  }
}
```

Replace the patch with the version that leaves closure to the caller and keep the contract to get a `satisfied` row. Keeping the original close call but explicitly transferring ownership creates a distinct `satisfied` case. Removing the decisive contract and any caller evidence that settles ownership creates an `insufficient_evidence` view. A patch that only adjusts a pure helper with no resource interaction is a candidate for `inapplicable`.

## Splits and export

- Assign repository families to train, development, calibration, and final test. Treat forks, copied hunks, near duplicates, PR revisions, and generated variants as connected groups. The historical pilot can use grouped development folds while reserving a separate corpus for confirmatory evaluation.
- Prepare supplied-evidence views from spans visible at the candidate commit. Build automatically retrieved views from the same snapshot using only model-visible information. Freeze the evidence budget for every comparison.
- Save a versioned manifest, rejection ledger, split hashes, and per-rule/per-repository counts. Keep source records, model inputs, targets, and predictions in distinct files. Derived data and held-out labels stay out of Git by default; publish only material with documented provenance and release status.
