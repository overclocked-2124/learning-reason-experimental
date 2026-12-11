#!/usr/bin/env python3
"""Run the frozen CodeBERT review-verdict pilot on the edit-signal split."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
import sklearn
import torch
from torch.nn import functional as F
import transformers
from transformers import AutoModel, AutoTokenizer

SPLITS = ("train", "development", "test")
EXPECTED = {"train": 1418, "development": 190, "test": 168}
SEED = 13
BATCH_SIZE = 32
MAX_TOKENS = 512
MIN_CALIBRATION_FINDINGS = 10
CALIBRATION_PRECISION = 0.90
MODEL_REVISION = "3b0952feddeffad0063f274080e3c23d75e7eb39"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_splits(path):
    manifest = json.loads((path / "manifest.json").read_text())
    datasets, hashes = {}, {}
    for split in SPLITS:
        field = f"{split}-edit-signal-examples.jsonl"
        src = path / field
        hashes[split] = sha256(src)
        if hashes[split] != manifest["output_sha256"][field]:
            raise ValueError(f"Unexpected digest for {src}")
        with src.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        pairs = defaultdict(dict)
        for i, row in enumerate(rows):
            version = row["version"]
            if version not in ("reviewed", "revised") or version in pairs[row["group_id"]]:
                raise ValueError(f"Unexpected or repeated version for {row['group_id']}")
            pairs[row["group_id"]][version] = i
        old, new = np.asarray([[p["reviewed"], p["revised"]] for p in pairs.values()]).T
        code = [row["input"]["candidate_code"] for row in rows]
        rule = [row["input"]["rule"] for row in rows]
        y = np.array([int(row["target"]["verdict"] == "violated") for row in rows])
        if (len(rows) != EXPECTED[split] or not (y[old] == 1).all()
                or not (y[new] == 0).all() or not all(rule[a] == rule[b] for a, b in zip(old, new))):
            raise ValueError(f"Unexpected pair structure or labels in {src}")
        datasets[split] = {"rows": rows, "code": code, "rule": rule, "y": y, "old": old, "new": new}
    return datasets, hashes


def embed(datasets, model_dir, model_source, out, split_hashes):
    source = json.loads(model_source.read_text())
    if source["sha"] != MODEL_REVISION:
        raise ValueError("Incorrect CodeBERT revision in upstream metadata")
    weights = next(file for file in source["siblings"] if file["rfilename"] == "pytorch_model.bin")
    expected_hash = weights["lfs"]["sha256"]
    if sha256(model_dir / "pytorch_model.bin") != expected_hash:
        raise ValueError("CodeBERT weights do not match the pinned upstream SHA256")
    input_files = ("config.json", "merges.txt", "vocab.json", "tokenizer_config.json", "special_tokens_map.json")
    key = {"dataset": split_hashes, "model_revision": MODEL_REVISION, "weights": expected_hash,
           "model_files": {name: sha256(model_dir / name) for name in input_files},
           "max_tokens": MAX_TOKENS, "pooling": "masked_mean_l2_fp16_forward", "torch": torch.__version__,
           "transformers": transformers.__version__}
    metadata_path = out / "embedding-run.json"
    cache_path = out / "embeddings.npz"
    if metadata_path.exists() and cache_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["cache_key"] == key and sha256(cache_path) == metadata["cache_sha256"]:
            with np.load(cache_path) as data:
                return {name: data[name] for name in data.files}, metadata
    if not torch.cuda.is_available():
        raise RuntimeError("This pilot requires the requested local CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True,
                                      add_pooling_layer=False, weights_only=True, dtype=torch.float16)
    model = model.eval().to("cuda")
    result, counts = {}, {}
    torch.cuda.reset_peak_memory_stats()
    for field in ("code", "rule"):
        texts = list(dict.fromkeys(text for s in datasets.values() for text in s[field]))
        ids = {text: i for i, text in enumerate(texts)}
        t = time.perf_counter()
        tokens = tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        lengths = [len(seq) for seq in tokens]
        overflow = sum(length > MAX_TOKENS for length in lengths)
        # Retain the final special token when the code is longer than the encoder window.
        tokens = [seq[:MAX_TOKENS - 1] + seq[-1:] if len(seq) > MAX_TOKENS else seq for seq in tokens]
        ordered = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(tokens), BATCH_SIZE):
                indexes = ordered[start:start + BATCH_SIZE]
                batch = tokenizer.pad(
                    [{"input_ids": tokens[i]} for i in indexes],
                    return_attention_mask=True, return_tensors="pt", pad_to_multiple_of=8,
                ).to("cuda")
                hidden = model(**batch).last_hidden_state.float()
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
                vectors[indexes] = F.normalize(pooled, dim=1).cpu().numpy()
        for name, split in datasets.items():
            result[f"{name}_{field}"] = vectors[[ids[text] for text in split[field]]]
        counts[field] = {"unique_inputs": len(texts), "truncated_inputs": overflow,
                         "median_tokens": float(np.median(lengths)), "seconds": time.perf_counter() - t}
        print(f"Encoded {field}: {counts[field]}", flush=True)
    temp = out / "embeddings.tmp.npz"
    np.savez(temp, **result)
    temp.replace(cache_path)
    metadata = {"cache_key": key, "cache_sha256": sha256(cache_path), "counts": counts,
                "gpu": torch.cuda.get_device_name(), "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return result, metadata


def rule_features(code, rule):
    # Multiplicative and difference features let individual rule and code features interact.
    scale = np.sqrt(code.shape[1])
    return np.column_stack((code, rule, np.abs(code - rule), code * rule * scale))


def probabilities(model, features):
    return model.predict_proba(features)[:, 1]


def fit_classifier(x, y):
    model = LogisticRegression(C=1, solver="lbfgs", max_iter=400, random_state=SEED)
    return model.fit(x, y)


def positive_stats(y, scores, threshold):
    predictions = scores >= threshold
    true = int(np.count_nonzero(predictions & (y == 1)))
    false = int(np.count_nonzero(predictions & (y == 0)))
    return {"reported": true + false, "true": true, "false": false,
            "precision": true / (true + false) if true + false else None,
            "recall": true / int(y.sum()), "revised_flag_rate": false / int((y == 0).sum())}


def choose_threshold(split, scores):
    valid = []
    for threshold in np.unique(scores):
        metrics = positive_stats(split["y"], scores, threshold)
        if (metrics["reported"] >= MIN_CALIBRATION_FINDINGS
                and metrics["precision"] >= CALIBRATION_PRECISION):
            valid.append((metrics["recall"], metrics["precision"], float(threshold), metrics))
    if not valid:
        return None
    _, _, threshold, stats = max(valid, key=lambda item: item[:3])
    return {"threshold": threshold, "stats": stats}


def pair_credit(split, scores):
    delta = scores[split["old"]] - scores[split["new"]]
    return (delta > 1e-10).astype(float) + 0.5 * (np.abs(delta) <= 1e-10)


def metrics(split, scores):
    labels = split["y"]
    old, new = split["old"], split["new"]
    fixed = positive_stats(labels, scores, 0.5)
    return {"accuracy": float(np.mean((scores >= 0.5) == labels)),
            "roc_auc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores)),
            "paired_ranking": float(pair_credit(split, scores).mean()),
            "both_versions_correct": float(np.mean((scores[old] >= 0.5) & (scores[new] < 0.5))),
            "at_half": fixed}


def paired_interval(values):
    rng = np.random.default_rng(SEED)
    samples = rng.integers(0, len(values), (10000, len(values)))
    low, high = np.quantile(values[samples].mean(axis=1), (0.025, 0.975))
    return {"point": float(values.mean()), "ci95": [float(low), float(high)]}


def evaluate(datasets, vectors, out):
    tr = datasets["train"]
    t = time.perf_counter()
    lexical = make_pipeline(
        TfidfVectorizer(token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 2),
                        min_df=2, sublinear_tf=True, lowercase=False),
        LogisticRegression(C=1, solver="lbfgs", max_iter=400, random_state=SEED),
    ).fit(tr["code"], tr["y"])
    code_only = make_pipeline(Normalizer(), LogisticRegression(C=1, max_iter=400, random_state=SEED))
    code_only.fit(vectors["train_code"], tr["y"])
    full = fit_classifier(rule_features(vectors["train_code"], vectors["train_rule"]), tr["y"])
    fit_seconds = time.perf_counter() - t

    def score(name):
        split = datasets[name]
        code, rules = vectors[f"{name}_code"], vectors[f"{name}_rule"]
        return {
            "majority": np.full(len(split["y"]), 0.5),
            "lexical_code": probabilities(lexical, split["code"]),
            "codebert_code": probabilities(code_only, code),
            "codebert_rule": probabilities(full, rule_features(code, rules)),
        }

    dev_scores = score("development")
    thresholds = {k: choose_threshold(datasets["development"], v) for k, v in dev_scores.items()}
    test = datasets["test"]
    test_scores = score("test")
    main_credit = pair_credit(test, test_scores["codebert_rule"])
    comparison = {name: paired_interval(main_credit - pair_credit(test, scores))
                  for name, scores in test_scores.items() if name != "codebert_rule"}
    rng = np.random.default_rng(SEED)
    shuffle_scores = []
    old, new = test["old"], test["new"]
    for iteration in range(50):
        order = rng.permutation(len(old))
        # A nonzero cyclic roll assigns both candidates the same review from another pair.
        other = np.empty_like(order)
        other[order] = np.roll(order, 1)
        rules = vectors["test_rule"].copy()
        rules[old] = rules[new] = rules[old[other]]
        shuffled = probabilities(full, rule_features(vectors["test_code"], rules))
        shuffle_scores.append(pair_credit(test, shuffled).mean())
    results = {"fit_seconds_all_classifiers": fit_seconds,
               "development": {k: metrics(datasets["development"], v) for k, v in dev_scores.items()},
               "test": {k: metrics(test, v) for k, v in test_scores.items()},
               "calibrated": {k: (entry | {"test": positive_stats(test["y"], test_scores[k], entry["threshold"])}
                                   if entry is not None else None)
                              for k, entry in thresholds.items()},
               "paired_ranking_gain_vs": comparison,
               "test_rule_shuffle": {"paired_ranking_mean": float(np.mean(shuffle_scores)),
                                     "runs": len(shuffle_scores)},
               "split_rows": {s: len(datasets[s]["y"]) for s in SPLITS}, "sklearn": sklearn.__version__}
    joblib.dump({"model": full, "encoder_revision": MODEL_REVISION, "feature_builder": "rule_features",
                 "threshold": thresholds["codebert_rule"]}, out / "classifier.joblib")
    with (out / "test-predictions.jsonl").open("w") as handle:
        for i, row in enumerate(test["rows"]):
            handle.write(json.dumps({"group_id": row["group_id"], "version": row["version"],
                                      "target": row["target"]["verdict"],
                                      "probability_violated": {k: float(v[i]) for k, v in test_scores.items()}}) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("model_source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    datasets, hashes = load_splits(args.dataset)
    vectors, embed_metrics = embed(datasets, args.model, args.model_source, args.output, hashes)
    result = evaluate(datasets, vectors, args.output)
    result["embeddings"] = embed_metrics
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("fit_seconds_all_classifiers", "test", "calibrated",
                                                   "paired_ranking_gain_vs", "test_rule_shuffle")}, indent=2))


if __name__ == "__main__":
    main()
