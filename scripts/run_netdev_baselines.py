#!/home/sumukha/AIML-EL/.venv/bin/python
"""Step 4: Cache contextualized line-level + comment CodeBERT embeddings and run 4 baselines."""

from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "runs" / "netdev-principle-core"
SPLITS_DIR = OUT_ROOT / "splits"
CACHE_DIR = OUT_ROOT / "cache"
MODEL_DIR = REPO_ROOT / "runs" / "codebert-1418" / "model"
CHECKPATCH = Path("/usr/src/linux-headers-7.0.0-48/scripts/checkpatch.pl")

SEED = 13
MAX_TOKENS = 512
MAX_LINES = 80
BATCH_SIZE = 64
HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def prepare_hunk_lines(hunk_text: str) -> tuple[list[str], list[int]]:
    """Extract <= MAX_LINES code lines centered around changed lines + diff types (0=ctx,1=-,2=+)."""
    raw = hunk_text.splitlines()
    func_line = None
    body = raw
    if raw and raw[0].startswith("@@ "):
        hm = HUNK_HEADER_RE.match(raw[0])
        if hm and hm.group(5).strip():
            func_line = " " + hm.group(5).strip()
        body = raw[1:]

    if len(body) > (MAX_LINES - (1 if func_line else 0)):
        cap = MAX_LINES - (1 if func_line else 0)
        chg_idx = [i for i, ln in enumerate(body) if ln.startswith("+") or ln.startswith("-")]
        center = int(np.median(chg_idx)) if chg_idx else len(body) // 2
        start = max(0, min(len(body) - cap, center - cap // 2))
        body = body[start : start + cap]

    lines = ([func_line] + body) if func_line else list(body)
    types = []
    for ln in lines:
        if ln.startswith("+"):
            types.append(2)
        elif ln.startswith("-"):
            types.append(1)
        else:
            types.append(0)
    return lines, types


def encode_and_cache(splits: dict[str, list[dict]]) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / "meta.json"
    required = [
        meta_path,
        CACHE_DIR / "hunk_mean_embs.npy",
        CACHE_DIR / "flat_line_embs.npy",
        CACHE_DIR / "flat_line_types.npy",
        CACHE_DIR / "hunk_offsets.npy",
        CACHE_DIR / "comment_embs.npy",
        CACHE_DIR / "index.json",
    ]
    if all(p.exists() for p in required):
        print("[Cache] Reusing existing CodeBERT cache.", flush=True)
        return json.loads(meta_path.read_text())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Step 4 encoding")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(
        MODEL_DIR, local_files_only=True, add_pooling_layer=False, weights_only=True, dtype=torch.float16
    ).eval().to("cuda")

    # Collect unique hunks and unique comments across all splits
    unique_hunks = []
    hunk_hash_to_idx = {}
    unique_comments = []
    comment_hash_to_idx = {}

    for sp_name in ("train", "dev", "test"):
        for r in splits[sp_name]:
            hh = sha1_text(r["hunk_text"])
            if hh not in hunk_hash_to_idx:
                hunk_hash_to_idx[hh] = len(unique_hunks)
                unique_hunks.append(r["hunk_text"])
            if r.get("hunk_after"):
                ha = sha1_text(r["hunk_after"])
                if ha not in hunk_hash_to_idx:
                    hunk_hash_to_idx[ha] = len(unique_hunks)
                    unique_hunks.append(r["hunk_after"])
            if r.get("review_comment"):
                ch = sha1_text(r["review_comment"])
                if ch not in comment_hash_to_idx:
                    comment_hash_to_idx[ch] = len(unique_comments)
                    unique_comments.append(r["review_comment"])

    print(
        f"[Cache] Tokenizing {len(unique_hunks)} unique hunks and {len(unique_comments)} unique comments...",
        flush=True,
    )

    # Pre-tokenize hunks & center 510-token window around changed lines
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    max_content = MAX_TOKENS - 2

    tokenized_hunks = []
    truncated_hunks = 0
    for htxt in unique_hunks:
        lines, types = prepare_hunk_lines(htxt)
        line_starts = []
        pos = 0
        for ln in lines:
            line_starts.append(pos)
            pos += len(ln) + 1
        joined = "\n".join(lines)
        enc = tokenizer(joined, return_offsets_mapping=True, add_special_tokens=False, truncation=False)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]

        tok_lines = [bisect_right(line_starts, o[0]) - 1 for o in offs]
        if len(ids) > max_content:
            truncated_hunks += 1
            chg_toks = [ti for ti, li in enumerate(tok_lines) if 0 <= li < len(types) and types[li] in (1, 2)]
            center_tok = int(np.median(chg_toks)) if chg_toks else len(ids) // 2
            w_start = max(0, min(len(ids) - max_content, center_tok - max_content // 2))
            w_end = w_start + max_content
            ids = ids[w_start:w_end]
            tok_lines = tok_lines[w_start:w_end]

        full_ids = [cls_id] + ids + [sep_id]
        # Mark CLS and SEP as -1 so they don't pollute line pools
        full_tok_lines = [-1] + tok_lines + [-1]
        tokenized_hunks.append((full_ids, full_tok_lines, types))

    n_hunks = len(unique_hunks)
    hidden_dim = model.config.hidden_size
    hunk_mean_embs = np.empty((n_hunks, hidden_dim), dtype=np.float16)
    per_hunk_lines = [None] * n_hunks
    per_hunk_types = [None] * n_hunks

    ordered = sorted(range(n_hunks), key=lambda i: len(tokenized_hunks[i][0]))
    torch.cuda.reset_peak_memory_stats()
    t_enc = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, n_hunks, BATCH_SIZE):
            idxs = ordered[start : start + BATCH_SIZE]
            batch = tokenizer.pad(
                [{"input_ids": tokenized_hunks[i][0]} for i in idxs],
                return_attention_mask=True,
                return_tensors="pt",
                pad_to_multiple_of=8,
            ).to("cuda")
            hidden = model(**batch).last_hidden_state.float()  # [B, T, 768]
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            mean_norm = F.normalize(pooled, dim=1).to(torch.float16).cpu().numpy()

            for b_pos, h_idx in enumerate(idxs):
                hunk_mean_embs[h_idx] = mean_norm[b_pos]
                _, full_tok_lines, orig_types = tokenized_hunks[h_idx]
                seq_len = len(full_tok_lines)
                tok_tensor = hidden[b_pos, :seq_len]  # [seq_len, 768]
                tline_arr = torch.tensor(full_tok_lines, device="cuda", dtype=torch.long)

                # Find lines present in window, preserving original order
                valid_mask = tline_arr >= 0
                if not valid_mask.any():
                    # Fallback to CLS vector as single context line
                    vec = F.normalize(tok_tensor[0:1], dim=1).to(torch.float16).cpu().numpy()
                    per_hunk_lines[h_idx] = vec
                    per_hunk_types[h_idx] = np.array([0], dtype=np.uint8)
                    continue

                present_lines = sorted(set(x for x in full_tok_lines if x >= 0))
                remap = {orig_l: new_l for new_l, orig_l in enumerate(present_lines)}
                n_kept = len(present_lines)
                mapped_idx = torch.tensor(
                    [remap.get(x, -1) for x in full_tok_lines], device="cuda", dtype=torch.long
                )
                keep = mapped_idx >= 0
                sums = torch.zeros((n_kept, hidden_dim), device="cuda", dtype=torch.float32)
                cnts = torch.zeros((n_kept, 1), device="cuda", dtype=torch.float32)
                sums.index_add_(0, mapped_idx[keep], tok_tensor[keep])
                ones = torch.ones((int(keep.sum().item()), 1), device="cuda", dtype=torch.float32)
                cnts.index_add_(0, mapped_idx[keep], ones)
                line_vecs = F.normalize(sums / cnts.clamp(min=1.0), dim=1).to(torch.float16).cpu().numpy()
                per_hunk_lines[h_idx] = line_vecs
                per_hunk_types[h_idx] = np.array([orig_types[ol] for ol in present_lines], dtype=np.uint8)

    hunk_enc_sec = time.perf_counter() - t_enc

    # Pack ragged lines
    flat_line_embs = np.concatenate(per_hunk_lines, axis=0)
    flat_line_types = np.concatenate(per_hunk_types, axis=0)
    lengths = [arr.shape[0] for arr in per_hunk_lines]
    hunk_offsets = np.zeros(n_hunks + 1, dtype=np.int64)
    np.cumsum(lengths, out=hunk_offsets[1:])

    # Encode comments
    t_cmt = time.perf_counter()
    n_cmts = len(unique_comments)
    comment_embs = np.empty((n_cmts, hidden_dim), dtype=np.float16)
    cmt_tokens = tokenizer(unique_comments, truncation=True, max_length=MAX_TOKENS, verbose=False)["input_ids"]
    cmt_ordered = sorted(range(n_cmts), key=lambda i: len(cmt_tokens[i]))
    cmt_trunc = sum(len(x) >= MAX_TOKENS for x in cmt_tokens)

    with torch.inference_mode():
        for start in range(0, n_cmts, BATCH_SIZE):
            idxs = cmt_ordered[start : start + BATCH_SIZE]
            batch = tokenizer.pad(
                [{"input_ids": cmt_tokens[i]} for i in idxs],
                return_attention_mask=True,
                return_tensors="pt",
                pad_to_multiple_of=8,
            ).to("cuda")
            hidden = model(**batch).last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            comment_embs[idxs] = F.normalize(pooled, dim=1).to(torch.float16).cpu().numpy()
    cmt_enc_sec = time.perf_counter() - t_cmt

    np.save(CACHE_DIR / "hunk_mean_embs.npy", hunk_mean_embs)
    np.save(CACHE_DIR / "flat_line_embs.npy", flat_line_embs)
    np.save(CACHE_DIR / "flat_line_types.npy", flat_line_types)
    np.save(CACHE_DIR / "hunk_offsets.npy", hunk_offsets)
    np.save(CACHE_DIR / "comment_embs.npy", comment_embs)

    # Save record -> hunk_idx / comment_idx lookup
    rec_map = {}
    for sp_name, rows in splits.items():
        for r in rows:
            rec_map[r["id"]] = {
                "hunk_idx": hunk_hash_to_idx[sha1_text(r["hunk_text"])],
                "after_idx": hunk_hash_to_idx[sha1_text(r["hunk_after"])] if r.get("hunk_after") else None,
                "comment_idx": comment_hash_to_idx[sha1_text(r["review_comment"])]
                if r.get("review_comment")
                else None,
            }
    (CACHE_DIR / "index.json").write_text(
        json.dumps(
            {
                "hunk_hash_to_idx": hunk_hash_to_idx,
                "comment_hash_to_idx": comment_hash_to_idx,
                "records": rec_map,
            }
        )
    )

    meta = {
        "total_seconds": round(time.perf_counter() - t0, 2),
        "hunk_encode_seconds": round(hunk_enc_sec, 2),
        "comment_encode_seconds": round(cmt_enc_sec, 2),
        "unique_hunks": n_hunks,
        "truncated_hunks": truncated_hunks,
        "total_packed_lines": int(flat_line_embs.shape[0]),
        "mean_lines_per_hunk": round(float(flat_line_embs.shape[0]) / max(1, n_hunks), 2),
        "unique_comments": n_cmts,
        "truncated_comments": cmt_trunc,
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[Cache] Done: {json.dumps(meta, indent=2)}", flush=True)
    return meta


def checkpatch_worker(item: tuple[str, str, str]) -> tuple[str, dict]:
    rid, file_path, hunk_text = item
    patch = (
        f"diff --git a/{file_path} b/{file_path}\n"
        f"--- a/{file_path}\n"
        f"+++ b/{file_path}\n"
        f"{hunk_text}\n"
    )
    res = subprocess.run(
        ["perl", str(CHECKPATCH), "--no-tree", "--no-signoff", "--terse", "-"],
        input=patch,
        capture_output=True,
        text=True,
    )
    out = res.stdout + "\n" + res.stderr
    m = re.search(r"total:\s*(\d+)\s+errors?,\s*(\d+)\s+warnings?,\s*(\d+)\s+checks?", out)
    if m:
        errs, warns, chks = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        errs = out.count(": ERROR:")
        warns = out.count(": WARNING:")
        chks = out.count(": CHECK:")
    score = 2.0 * errs + 1.0 * warns + 0.5 * chks
    return rid, {"errors": errs, "warnings": warns, "checks": chks, "score": score, "any": int(score > 0)}


def run_checkpatch_cached(rows: list[dict], name: str) -> dict[str, dict]:
    cpath = CACHE_DIR / f"checkpatch_{name}.json"
    if cpath.exists():
        return json.loads(cpath.read_text())
    t0 = time.perf_counter()
    items = [(r["id"], r["file_path"], r["hunk_text"]) for r in rows]
    out = {}
    with ProcessPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(checkpatch_worker, it) for it in items]
        for fut in as_completed(futs):
            rid, val = fut.result()
            out[rid] = val
    cpath.write_text(json.dumps(out))
    print(f"[checkpatch:{name}] {len(out)} hunks in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def build_metadata_features(rows: list[dict], vec: DictVectorizer | None = None, scaler: StandardScaler | None = None):
    dicts = []
    for r in rows:
        lines = r["hunk_text"].splitlines()[1:]
        n_add = sum(1 for l in lines if l.startswith("+"))
        n_rem = sum(1 for l in lines if l.startswith("-"))
        n_ctx = max(0, len(lines) - n_add - n_rem)
        dicts.append(
            {
                "char_len": float(len(r["hunk_text"])),
                "line_count": float(r["n_lines"]),
                "n_add": float(n_add),
                "n_rem": float(n_rem),
                "n_ctx": float(n_ctx),
                "is_header": float(r["file_path"].endswith(".h")),
                f"sub={r['subsystem']}": 1.0,
            }
        )
    if vec is None:
        vec = DictVectorizer(sparse=False)
        X = vec.fit_transform(dicts)
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        return X, vec, scaler
    X = vec.transform(dicts)
    X = scaler.transform(X)
    return X


def calibrate_threshold_for_recall(y_dev: np.ndarray, scores_dev: np.ndarray, target_recall: float) -> float:
    pos_scores = np.sort(scores_dev[y_dev == 1])
    if len(pos_scores) == 0:
        return 0.5
    # Threshold such that >= target_recall of dev positives are >= threshold
    idx = max(0, int(np.floor((1.0 - target_recall) * len(pos_scores))) - 1)
    if target_recall >= 1.0:
        idx = 0
    return float(pos_scores[idx])


def eval_scores_unified(
    test_rows: list[dict],
    test_scores: np.ndarray,
    dev_rows: list[dict],
    dev_scores: np.ndarray,
    rng_seed: int = SEED,
) -> dict:
    """Compute all triage, length-matched triage, paired, and within-patch metrics."""
    # Dev triage subset: needs_changes vs reviewed_clean
    dev_tri_idx = [i for i, r in enumerate(dev_rows) if r["subtype"] in ("needs_changes", "reviewed_clean")]
    dev_tri_y = np.array([dev_rows[i]["label"] for i in dev_tri_idx])
    dev_tri_s = dev_scores[dev_tri_idx]

    th80 = calibrate_threshold_for_recall(dev_tri_y, dev_tri_s, 0.80)
    th90 = calibrate_threshold_for_recall(dev_tri_y, dev_tri_s, 0.90)
    # Also best balanced F1 / J threshold on dev for both_versions_correct
    best_th, best_j = float(np.median(dev_tri_s)), -1.0
    for th in np.quantile(dev_tri_s, np.linspace(0.05, 0.95, 91)):
        tp = np.mean(dev_tri_s[dev_tri_y == 1] >= th)
        tn = np.mean(dev_tri_s[dev_tri_y == 0] < th)
        j = tp + tn - 1.0
        if j > best_j:
            best_j = j
            best_th = float(th)

    # Test triage subset: needs_changes vs reviewed_clean
    tri_idx = [i for i, r in enumerate(test_rows) if r["subtype"] in ("needs_changes", "reviewed_clean")]
    tri_y = np.array([test_rows[i]["label"] for i in tri_idx])
    tri_s = test_scores[tri_idx]

    roc = float(roc_auc_score(tri_y, tri_s))
    pr = float(average_precision_score(tri_y, tri_s))

    def triage_at_th(th: float) -> dict:
        pred = tri_s >= th
        pos = tri_y == 1
        neg = tri_y == 0
        rec = float(np.mean(pred[pos]))
        clean_skip = float(np.mean(~pred[neg]))
        false_lgtm = float(np.mean(~pred[pos]))
        false_alarm = float(np.mean(pred[neg]))
        return {
            "threshold": round(th, 6),
            "test_recall": round(rec, 4),
            "clean_skip_tnr": round(clean_skip, 4),
            "false_lgtm_rate": round(false_lgtm, 4),
            "false_alarm_fpr": round(false_alarm, 4),
        }

    # Length-matched triage subset (1-to-1 greedy nearest line_count match)
    pos_indices = [i for i in tri_idx if test_rows[i]["label"] == 1]
    neg_indices = [i for i in tri_idx if test_rows[i]["label"] == 0]
    neg_pool = list(neg_indices)
    matched_pos, matched_neg = [], []
    rnd = random.Random(rng_seed)
    rnd.shuffle(pos_indices)
    for pi in pos_indices:
        if not neg_pool:
            break
        plen = test_rows[pi]["n_lines"]
        best_j_idx = min(range(len(neg_pool)), key=lambda j: abs(test_rows[neg_pool[j]]["n_lines"] - plen))
        ni = neg_pool.pop(best_j_idx)
        if abs(test_rows[ni]["n_lines"] - plen) <= 5:
            matched_pos.append(pi)
            matched_neg.append(ni)

    lm_y = np.array([1] * len(matched_pos) + [0] * len(matched_neg))
    lm_s = np.concatenate([test_scores[matched_pos], test_scores[matched_neg]]) if matched_pos else np.array([])
    lm_roc = float(roc_auc_score(lm_y, lm_s)) if len(matched_pos) >= 10 else None

    # Paired discrimination: (needs_changes, paired_fixed) matched by pair_id
    by_pair = {}
    for i, r in enumerate(test_rows):
        if r.get("pair_id"):
            by_pair.setdefault(r["pair_id"], {})[r["subtype"]] = i
    complete_pairs = [(d["needs_changes"], d["paired_fixed"]) for d in by_pair.values() if "needs_changes" in d and "paired_fixed" in d]
    pair_rank_acc = None
    both_correct = None
    if complete_pairs:
        nc_s = np.array([test_scores[a] for a, _ in complete_pairs])
        pf_s = np.array([test_scores[b] for _, b in complete_pairs])
        pair_rank_acc = round(float(np.mean(nc_s > pf_s)), 4)
        both_correct = round(float(np.mean((nc_s >= best_th) & (pf_s < best_th))), 4)

    # Within-patch localization: rank needs_changes above untouched_sibling in same patch_id
    by_patch = {}
    for i, r in enumerate(test_rows):
        if r["subtype"] in ("needs_changes", "untouched_sibling"):
            by_patch.setdefault(r["patch_id"], {"pos": [], "neg": []})
            key = "pos" if r["subtype"] == "needs_changes" else "neg"
            by_patch[r["patch_id"]][key].append(i)
    loc_patches = [v for v in by_patch.values() if v["pos"] and v["neg"]]
    top1_hits = []
    pos_set_cache = None
    for v in loc_patches:
        pos_set = set(v["pos"])
        all_idx = v["pos"] + v["neg"]
        max_s = max(float(test_scores[idx]) for idx in all_idx)
        tied = [idx for idx in all_idx if float(test_scores[idx]) == max_s]
        top1_hits.append(sum(1 for idx in tied if idx in pos_set) / len(tied))
    loc_acc = round(float(np.mean(top1_hits)), 4) if top1_hits else None

    return {
        "triage_n_pos": int(np.sum(tri_y == 1)),
        "triage_n_neg": int(np.sum(tri_y == 0)),
        "triage_roc_auc": round(roc, 4),
        "triage_pr_auc": round(pr, 4),
        "at_dev_recall_80": triage_at_th(th80),
        "at_dev_recall_90": triage_at_th(th90),
        "length_matched_n_pairs": len(matched_pos),
        "length_matched_roc_auc": round(lm_roc, 4) if lm_roc is not None else None,
        "paired_n": len(complete_pairs),
        "paired_ranking_acc": pair_rank_acc,
        "both_versions_correct_at_youden": both_correct,
        "within_patch_n": len(loc_patches),
        "within_patch_top1_acc": loc_acc,
    }


def eval_principle_routing(
    query_vecs: np.ndarray,
    true_cmt_vecs: np.ndarray,
    pool_cmt_vecs: np.ndarray,
    train_cmt_vecs: np.ndarray,
    rng_seed: int = SEED,
    compute_train_nn: bool = True,
) -> dict:
    """Evaluate 100-candidate comment retrieval and nearest-train-comment cosine."""
    # Ensure float32 and normalized
    q = query_vecs.astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True).clip(min=1e-8)
    tc = true_cmt_vecs.astype(np.float32)
    tc /= np.linalg.norm(tc, axis=1, keepdims=True).clip(min=1e-8)
    pc = pool_cmt_vecs.astype(np.float32)
    pc /= np.linalg.norm(pc, axis=1, keepdims=True).clip(min=1e-8)

    rnd = random.Random(rng_seed)
    n = q.shape[0]
    n_pool = pc.shape[0]
    r1, r5, r10, mrr = [], [], [], []
    # 100-candidate pools: true vector + 99 deterministic random test comments (excluding i)
    for i in range(n):
        distractor_idxs = []
        if n_pool > 1:
            while len(distractor_idxs) < 99:
                j = rnd.randrange(n_pool)
                if j != i:
                    distractor_idxs.append(j)
        else:
            distractor_idxs = [0] * 99
        cands = np.vstack([tc[i : i + 1], pc[distractor_idxs]])  # [100, 768]
        sims = cands @ q[i]
        # Rank of index 0 (higher sim = lower rank index, 1-based)
        rank = int(np.sum(sims[1:] >= sims[0])) + 1
        r1.append(int(rank <= 1))
        r5.append(int(rank <= 5))
        r10.append(int(rank <= 10))
        mrr.append(1.0 / rank)

    top1_cos = None
    if compute_train_nn and train_cmt_vecs is not None and len(train_cmt_vecs) > 0:
        trc = train_cmt_vecs.astype(np.float32)
        trc /= np.linalg.norm(trc, axis=1, keepdims=True).clip(min=1e-8)
        # Top-1 retrieved train comment similarity to true test comment
        sim_to_train = q @ trc.T  # [n, N_train_cmts]
        top1_train_idx = np.argmax(sim_to_train, axis=1)
        top1_cos = round(float(np.mean(np.sum(trc[top1_train_idx] * tc, axis=1))), 4)

    return {
        "n_queries": n,
        "recall_at_1": round(float(np.mean(r1)), 4),
        "recall_at_5": round(float(np.mean(r5)), 4),
        "recall_at_10": round(float(np.mean(r10)), 4),
        "mrr": round(float(np.mean(mrr)), 4),
        "top1_train_to_true_cos": top1_cos,
    }


def main():
    splits = {sp: load_jsonl(SPLITS_DIR / f"{sp}.jsonl") for sp in ("train", "dev", "test")}
    meta = encode_and_cache(splits)

    index_data = json.loads((CACHE_DIR / "index.json").read_text())
    rec_map = index_data["records"]
    hunk_mean_embs = np.load(CACHE_DIR / "hunk_mean_embs.npy")
    comment_embs = np.load(CACHE_DIR / "comment_embs.npy")

    train_rows, dev_rows, test_rows = splits["train"], splits["dev"], splits["test"]
    y_train = np.array([r["label"] for r in train_rows])
    y_dev = np.array([r["label"] for r in dev_rows])

    results = {"cache_meta": meta, "baselines": {}}

    # 1. Metadata-only LogisticRegression
    X_tr_m, vec_m, sc_m = build_metadata_features(train_rows)
    X_dv_m = build_metadata_features(dev_rows, vec_m, sc_m)
    X_te_m = build_metadata_features(test_rows, vec_m, sc_m)
    best_c_m, best_auc_m, best_clf_m = 1.0, -1.0, None
    for c in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=500, random_state=SEED).fit(X_tr_m, y_train)
        auc = roc_auc_score(y_dev, clf.predict_proba(X_dv_m)[:, 1])
        if auc > best_auc_m:
            best_auc_m, best_c_m, best_clf_m = auc, c, clf
    results["baselines"]["metadata_logreg"] = {
        "best_C": best_c_m,
        **eval_scores_unified(
            test_rows,
            best_clf_m.predict_proba(X_te_m)[:, 1],
            dev_rows,
            best_clf_m.predict_proba(X_dv_m)[:, 1],
        ),
    }
    print("[Baseline] metadata_logreg:", results["baselines"]["metadata_logreg"], flush=True)

    # 2. checkpatch.pl on Dev & Test
    cp_dev = run_checkpatch_cached(dev_rows, "dev")
    cp_test = run_checkpatch_cached(test_rows, "test")
    cp_dev_s = np.array([cp_dev[r["id"]]["score"] for r in dev_rows], dtype=np.float32)
    cp_test_s = np.array([cp_test[r["id"]]["score"] for r in test_rows], dtype=np.float32)
    cp_res = eval_scores_unified(test_rows, cp_test_s, dev_rows, cp_dev_s)
    tri_idx = [i for i, r in enumerate(test_rows) if r["subtype"] in ("needs_changes", "reviewed_clean")]
    tri_y = np.array([test_rows[i]["label"] for i in tri_idx])
    tri_any = np.array([cp_test[test_rows[i]["id"]]["any"] for i in tri_idx])
    cp_res["binary_any_issue_recall"] = round(float(np.mean(tri_any[tri_y == 1])), 4)
    cp_res["binary_any_issue_clean_skip_tnr"] = round(float(np.mean(1 - tri_any[tri_y == 0])), 4)
    results["baselines"]["checkpatch_pl"] = cp_res
    print("[Baseline] checkpatch_pl:", cp_res, flush=True)

    # 3. TF-IDF + LogisticRegression
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, token_pattern=r"\b\w+\b|[+-]")
    X_tr_t = tfidf.fit_transform([r["hunk_text"] for r in train_rows])
    X_dv_t = tfidf.transform([r["hunk_text"] for r in dev_rows])
    X_te_t = tfidf.transform([r["hunk_text"] for r in test_rows])
    best_c_t, best_auc_t, best_clf_t = 1.0, -1.0, None
    for c in (0.1, 1.0, 5.0, 10.0):
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=500, random_state=SEED).fit(X_tr_t, y_train)
        auc = roc_auc_score(y_dev, clf.predict_proba(X_dv_t)[:, 1])
        if auc > best_auc_t:
            best_auc_t, best_c_t, best_clf_t = auc, c, clf
    results["baselines"]["tfidf_logreg"] = {
        "best_C": best_c_t,
        **eval_scores_unified(
            test_rows,
            best_clf_t.predict_proba(X_te_t)[:, 1],
            dev_rows,
            best_clf_t.predict_proba(X_dv_t)[:, 1],
        ),
    }
    print("[Baseline] tfidf_logreg:", results["baselines"]["tfidf_logreg"], flush=True)

    # 4a. Frozen Mean-Pooled CodeBERT + LogisticRegression
    X_tr_cb = hunk_mean_embs[[rec_map[r["id"]]["hunk_idx"] for r in train_rows]].astype(np.float32)
    X_dv_cb = hunk_mean_embs[[rec_map[r["id"]]["hunk_idx"] for r in dev_rows]].astype(np.float32)
    X_te_cb = hunk_mean_embs[[rec_map[r["id"]]["hunk_idx"] for r in test_rows]].astype(np.float32)
    best_c_cb, best_auc_cb, best_clf_cb = 1.0, -1.0, None
    for c in (0.1, 1.0, 5.0, 10.0):
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=500, random_state=SEED).fit(X_tr_cb, y_train)
        auc = roc_auc_score(y_dev, clf.predict_proba(X_dv_cb)[:, 1])
        if auc > best_auc_cb:
            best_auc_cb, best_c_cb, best_clf_cb = auc, c, clf
    results["baselines"]["mean_codebert_logreg"] = {
        "best_C": best_c_cb,
        **eval_scores_unified(
            test_rows,
            best_clf_cb.predict_proba(X_te_cb)[:, 1],
            dev_rows,
            best_clf_cb.predict_proba(X_dv_cb)[:, 1],
        ),
    }
    print("[Baseline] mean_codebert_logreg:", results["baselines"]["mean_codebert_logreg"], flush=True)

    # 4b. Raw CodeBERT Cosine RAG vs Random routing on Test needs_changes
    te_nc_rows = [r for r in test_rows if r["subtype"] == "needs_changes" and rec_map[r["id"]]["comment_idx"] is not None]
    tr_nc_rows = [r for r in train_rows if r["subtype"] == "needs_changes" and rec_map[r["id"]]["comment_idx"] is not None]
    q_raw = hunk_mean_embs[[rec_map[r["id"]]["hunk_idx"] for r in te_nc_rows]]
    tc_vecs = comment_embs[[rec_map[r["id"]]["comment_idx"] for r in te_nc_rows]]
    tr_cvecs = comment_embs[[rec_map[r["id"]]["comment_idx"] for r in tr_nc_rows]]

    results["routing"] = {
        "raw_codebert_rag": eval_principle_routing(q_raw, tc_vecs, tc_vecs, tr_cvecs),
        "random_baseline": {
            "n_queries": len(te_nc_rows),
            "recall_at_1": 0.01,
            "recall_at_5": 0.05,
            "recall_at_10": 0.10,
            "mrr": 0.0519,
        },
    }
    print("[Routing] raw_codebert_rag:", results["routing"]["raw_codebert_rag"], flush=True)

    (OUT_ROOT / "baselines_results.json").write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_ROOT / 'baselines_results.json'}", flush=True)


if __name__ == "__main__":
    main()
