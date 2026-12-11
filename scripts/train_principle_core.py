#!/home/sumukha/AIML-EL/.venv/bin/python
"""Step 5: Train and evaluate the non-LLM Bolt-On Latent Principle Core on RTX 4070."""

from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_netdev_baselines import (
    CACHE_DIR,
    OUT_ROOT,
    SEED,
    SPLITS_DIR,
    eval_principle_routing,
    eval_scores_unified,
    load_jsonl,
)

K_PRINCIPLES = 64
D_MODEL = 256
N_HEADS = 4
D_FF = 512
MAX_LINES = 80
TAU = 0.5
INFONCE_TEMP = 0.07
EPOCHS = 30
BATCH_SIZE = 128
LR = 3e-4
WEIGHT_DECAY = 1e-2


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CrossAttnLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm4 = nn.LayerNorm(d_model)

    def forward(self, p: torch.Tensor, h: torch.Tensor, h_key_padding_mask: torch.Tensor):
        # Cross-attention: Q=P [B, K, D], K=V=H [B, L, D]
        attn_out, attn_weights = self.cross_attn(
            p, h, h, key_padding_mask=h_key_padding_mask, need_weights=True, average_attn_weights=True
        )
        p = self.norm1(p + attn_out)
        p = self.norm2(p + self.ffn1(p))

        # Self-attention over principles
        sa_out, _ = self.self_attn(p, p, p, need_weights=False)
        p = self.norm3(p + sa_out)
        p = self.norm4(p + self.ffn2(p))
        return p, attn_weights


class LatentPrincipleCore(nn.Module):
    def __init__(self, init_bank: torch.Tensor, k_principles: int = K_PRINCIPLES):
        super().__init__()
        self.k_principles = k_principles
        self.line_proj = nn.Sequential(
            nn.Linear(768, D_MODEL),
            nn.LayerNorm(D_MODEL),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.diff_type_emb = nn.Embedding(3, D_MODEL)
        self.pos_emb = nn.Embedding(MAX_LINES, D_MODEL)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=D_FF,
            dropout=0.15,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.line_transformer = nn.TransformerEncoder(enc_layer, num_layers=1)

        # Principle bank: frozen SVD+KMeans initialization + learnable residual
        self.register_buffer("p_init", init_bank.clone())
        self.p_delta = nn.Parameter(torch.zeros_like(init_bank))

        self.core_layers = nn.ModuleList(
            [CrossAttnLayer(D_MODEL, N_HEADS, D_FF, dropout=0.15) for _ in range(2)]
        )
        self.risk_head = nn.Linear(D_MODEL, 1)
        self.viol_head = nn.Sequential(
            nn.Linear(D_MODEL, 512),
            nn.GELU(),
            nn.Linear(512, 768),
        )

    def get_p0(self) -> torch.Tensor:
        return self.p_init + self.p_delta

    def forward(self, z_lines: torch.Tensor, diff_types: torch.Tensor, line_mask: torch.Tensor):
        # z_lines: [B, L, 768], diff_types: [B, L], line_mask: [B, L] (True = valid, False = pad)
        bsz, seq_len, _ = z_lines.shape
        pos_ids = torch.arange(seq_len, device=z_lines.device).unsqueeze(0).expand(bsz, seq_len)
        h = self.line_proj(z_lines) + self.diff_type_emb(diff_types) + self.pos_emb(pos_ids)
        pad_mask = ~line_mask  # True where padded
        h = self.line_transformer(h, src_key_padding_mask=pad_mask)

        p0 = self.get_p0()
        p = p0.unsqueeze(0).expand(bsz, -1, -1)
        attn_weights = None
        for layer in self.core_layers:
            p, attn_weights = layer(p, h, pad_mask)

        s_k = self.risk_head(p).squeeze(-1)  # [B, K]
        s_hunk = TAU * torch.logsumexp(s_k / TAU, dim=-1)  # [B]
        alpha = F.softmax(s_k, dim=-1)  # [B, K]
        v = torch.einsum("bk,bkd->bd", alpha, p)  # [B, D]
        z_hat = F.normalize(self.viol_head(v), dim=-1)  # [B, 768]
        return s_hunk, z_hat, s_k, attn_weights, p0


class PackedCache:
    def __init__(self, cache_dir: Path):
        self.flat_embs = np.load(cache_dir / "flat_line_embs.npy")
        self.flat_types = np.load(cache_dir / "flat_line_types.npy")
        self.offsets = np.load(cache_dir / "hunk_offsets.npy")
        self.comment_embs = np.load(cache_dir / "comment_embs.npy")
        self.index = json.loads((cache_dir / "index.json").read_text())["records"]

    def make_batch_tensors(self, hunk_idxs: list[int], device: str = "cuda"):
        seqs = []
        types = []
        max_len = 1
        for hi in hunk_idxs:
            s, e = int(self.offsets[hi]), int(self.offsets[hi + 1])
            l = min(e - s, MAX_LINES)
            seqs.append(self.flat_embs[s : s + l])
            types.append(self.flat_types[s : s + l])
            if l > max_len:
                max_len = l
        bsz = len(hunk_idxs)
        z = np.zeros((bsz, max_len, 768), dtype=np.float32)
        dt = np.zeros((bsz, max_len), dtype=np.int64)
        mask = np.zeros((bsz, max_len), dtype=bool)
        for i, (sq, tp) in enumerate(zip(seqs, types)):
            l = sq.shape[0]
            z[i, :l] = sq
            dt[i, :l] = tp
            mask[i, :l] = True
        return (
            torch.from_numpy(z).to(device, non_blocking=True),
            torch.from_numpy(dt).to(device, non_blocking=True),
            torch.from_numpy(mask).to(device, non_blocking=True),
        )


def init_principle_bank(
    train_rows: list[dict], cache: PackedCache, k: int = K_PRINCIPLES, seed: int = SEED
) -> tuple[torch.Tensor, list[list[str]]]:
    """Initialize K principle slots via SVD(768->256) + MiniBatchKMeans on Train comments."""
    nc_rows = [r for r in train_rows if r["subtype"] == "needs_changes" and cache.index[r["id"]]["comment_idx"] is not None]
    c_idxs = [cache.index[r["id"]]["comment_idx"] for r in nc_rows]
    # Deduplicate comments for clustering
    uniq_idx = []
    seen = set()
    uniq_txt = []
    for r, ci in zip(nc_rows, c_idxs):
        if ci not in seen:
            seen.add(ci)
            uniq_idx.append(ci)
            uniq_txt.append(r["review_comment"])
    X = cache.comment_embs[uniq_idx].astype(np.float32)
    n_comp = min(D_MODEL, X.shape[0] - 1, X.shape[1])
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    X_red = svd.fit_transform(X)
    if n_comp < D_MODEL:
        X_red = np.pad(X_red, ((0, 0), (0, D_MODEL - n_comp)))
    norms = np.linalg.norm(X_red, axis=1, keepdims=True).clip(min=1e-8)
    X_red = X_red / norms

    actual_k = min(k, len(uniq_idx))
    km = MiniBatchKMeans(n_clusters=actual_k, random_state=seed, n_init=10, batch_size=512).fit(X_red)
    centers = km.cluster_centers_.astype(np.float32)
    if actual_k < k:
        pad = np.random.RandomState(seed).randn(k - actual_k, D_MODEL).astype(np.float32)
        centers = np.vstack([centers, pad])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True).clip(min=1e-8)

    # Top-5 closest comments per cluster
    top_comments = []
    for ci_k in range(k):
        sims = X_red @ centers[ci_k]
        top_pos = np.argsort(-sims)[:5]
        top_comments.append([uniq_txt[p] for p in top_pos])
    return torch.from_numpy(centers), top_comments


@torch.inference_mode()
def predict_rows(model: LatentPrincipleCore, rows: list[dict], cache: PackedCache, batch_size: int = 128):
    model.eval()
    hunk_idxs = [cache.index[r["id"]]["hunk_idx"] for r in rows]
    scores = np.empty(len(rows), dtype=np.float32)
    z_hats = np.empty((len(rows), 768), dtype=np.float32)
    t0 = time.perf_counter()
    for s in range(0, len(rows), batch_size):
        e = min(len(rows), s + batch_size)
        z_l, dt, mask = cache.make_batch_tensors(hunk_idxs[s:e])
        sh, zh, _, _, _ = model(z_l, dt, mask)
        scores[s:e] = sh.cpu().numpy()
        z_hats[s:e] = zh.cpu().numpy()
    dt_sec = time.perf_counter() - t0
    return scores, z_hats, dt_sec


def build_training_batches(train_rows: list[dict], cache: PackedCache, rng: random.Random):
    """Build paired+clean batches so every batch has matched pairs and negatives."""
    id_to_pos = {r["id"]: i for i, r in enumerate(train_rows)}
    by_pair = defaultdict(dict)
    by_patch_sib = defaultdict(list)
    nc_indices = []
    clean_indices = []

    for i, r in enumerate(train_rows):
        if r["subtype"] == "needs_changes":
            nc_indices.append(i)
            if r.get("pair_id"):
                by_pair[r["pair_id"]]["nc"] = i
        elif r["subtype"] == "paired_fixed":
            if r.get("pair_id"):
                by_pair[r["pair_id"]]["pf"] = i
        elif r["subtype"] == "untouched_sibling":
            by_patch_sib[r["patch_id"]].append(i)
        else:
            clean_indices.append(i)

    rng.shuffle(nc_indices)
    rng.shuffle(clean_indices)
    clean_ptr = 0
    batches = []

    nc_per_batch = 40
    for start in range(0, len(nc_indices), nc_per_batch):
        nc_chunk = nc_indices[start : start + nc_per_batch]
        batch_idx = []
        pair_links = []  # (pos_in_batch_nc, pos_in_batch_neg)
        nc_batch_positions = []
        used = set()

        for ni in nc_chunk:
            r = train_rows[ni]
            p_nc = len(batch_idx)
            batch_idx.append(ni)
            used.add(ni)
            nc_batch_positions.append(p_nc)

            pid = r.get("pair_id")
            if pid and "pf" in by_pair[pid]:
                pfi = by_pair[pid]["pf"]
                if pfi not in used:
                    p_pf = len(batch_idx)
                    batch_idx.append(pfi)
                    used.add(pfi)
                    pair_links.append((p_nc, p_pf))
            sibs = by_patch_sib.get(r["patch_id"], [])
            if sibs:
                si = rng.choice(sibs)
                if si not in used:
                    p_sib = len(batch_idx)
                    batch_idx.append(si)
                    used.add(si)
                    pair_links.append((p_nc, p_sib))

        while len(batch_idx) < BATCH_SIZE and clean_indices:
            ci = clean_indices[clean_ptr % len(clean_indices)]
            clean_ptr += 1
            if ci not in used:
                batch_idx.append(ci)
                used.add(ci)
            if clean_ptr > len(clean_indices) * 2 and len(batch_idx) >= 64:
                break

        batches.append((batch_idx, nc_batch_positions, pair_links))
    return batches


def train_one_run(
    run_name: str,
    train_rows: list[dict],
    dev_rows: list[dict],
    test_rows: list[dict],
    cache: PackedCache,
    seed: int,
    infonce_weight: float = 0.5,
) -> dict:
    set_seed(seed)
    rng = random.Random(seed)
    init_bank, cluster_examples = init_principle_bank(train_rows, cache, K_PRINCIPLES, seed)
    model = LatentPrincipleCore(init_bank.to("cuda"), K_PRINCIPLES).to("cuda")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    n_pos = sum(1 for r in train_rows if r["label"] == 1)
    n_neg = max(1, len(train_rows) - n_pos)
    pos_weight = torch.tensor([n_neg / max(1, n_pos)], device="cuda", dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # Precompute dev helpers
    dv_nc_rows = [r for r in dev_rows if r["subtype"] == "needs_changes" and cache.index[r["id"]]["comment_idx"] is not None]
    dv_nc_pos = [i for i, r in enumerate(dev_rows) if r["subtype"] == "needs_changes" and cache.index[r["id"]]["comment_idx"] is not None]
    dv_tc_vecs = cache.comment_embs[[cache.index[r["id"]]["comment_idx"] for r in dv_nc_rows]]
    tr_nc_rows = [r for r in train_rows if r["subtype"] == "needs_changes" and cache.index[r["id"]]["comment_idx"] is not None]
    tr_cvecs = cache.comment_embs[[cache.index[r["id"]]["comment_idx"] for r in tr_nc_rows]]

    best_score = -1.0
    best_state = None
    best_epoch = 0
    patience = 7
    bad_epochs = 0
    eye_k = torch.eye(K_PRINCIPLES, device="cuda")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        batches = build_training_batches(train_rows, cache, rng)
        ep_loss = 0.0
        for batch_idx, nc_pos, pair_links in batches:
            hunk_idxs = [cache.index[train_rows[i]["id"]]["hunk_idx"] for i in batch_idx]
            y_b = torch.tensor([train_rows[i]["label"] for i in batch_idx], device="cuda", dtype=torch.float32)
            z_l, dt, mask = cache.make_batch_tensors(hunk_idxs)

            optimizer.zero_grad(set_to_none=True)
            s_hunk, z_hat, _, _, p0 = model(z_l, dt, mask)

            l_bce = F.binary_cross_entropy_with_logits(s_hunk, y_b, pos_weight=pos_weight)

            if pair_links:
                pos_i = torch.tensor([a for a, _ in pair_links], device="cuda", dtype=torch.long)
                neg_i = torch.tensor([b for _, b in pair_links], device="cuda", dtype=torch.long)
                l_pair = F.softplus(1.0 - (s_hunk[pos_i] - s_hunk[neg_i])).mean()
            else:
                l_pair = torch.tensor(0.0, device="cuda")

            # InfoNCE over needs_changes items that have comments
            valid_nc = [
                (p, cache.index[train_rows[batch_idx[p]]["id"]]["comment_idx"])
                for p in nc_pos
                if cache.index[train_rows[batch_idx[p]]["id"]]["comment_idx"] is not None
            ]
            if infonce_weight > 0.0 and len(valid_nc) >= 2:
                p_idx = torch.tensor([x[0] for x in valid_nc], device="cuda", dtype=torch.long)
                c_idx = [x[1] for x in valid_nc]
                z_true = F.normalize(
                    torch.from_numpy(cache.comment_embs[c_idx].astype(np.float32)).to("cuda"), dim=-1
                )
                z_pred = z_hat[p_idx]
                logits = (z_pred @ z_true.T) / INFONCE_TEMP
                targets = torch.arange(len(valid_nc), device="cuda")
                l_nce = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
            else:
                l_nce = torch.tensor(0.0, device="cuda")

            p0_norm = F.normalize(p0, dim=-1)
            gram = p0_norm @ p0_norm.T
            l_ortho = 0.01 * torch.sum((gram - eye_k) ** 2) / K_PRINCIPLES

            loss = l_bce + 1.0 * l_pair + infonce_weight * l_nce + l_ortho
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())

        scheduler.step()

        # Dev early stopping metric
        dev_scores, dev_zhats, _ = predict_rows(model, dev_rows, cache)
        dv_metrics = eval_scores_unified(dev_rows, dev_scores, dev_rows, dev_scores, rng_seed=seed)
        dv_route = eval_principle_routing(
            dev_zhats[dv_nc_pos], dv_tc_vecs, dv_tc_vecs, tr_cvecs, rng_seed=seed, compute_train_nn=False
        )
        paired_acc = dv_metrics["paired_ranking_acc"] if dv_metrics["paired_ranking_acc"] is not None else 0.5
        combined = (paired_acc + dv_metrics["triage_roc_auc"] + dv_route["mrr"]) / 3.0

        if combined > best_score:
            best_score = combined
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if epoch % 5 == 0 or epoch == 1 or bad_epochs == 0:
            print(
                f"[{run_name}] ep={epoch:02d} loss={ep_loss/max(1,len(batches)):.3f} "
                f"dev_auc={dv_metrics['triage_roc_auc']:.4f} dev_pair={paired_acc:.4f} "
                f"dev_mrr={dv_route['mrr']:.4f} comb={combined:.4f}",
                flush=True,
            )
        if bad_epochs >= patience:
            print(f"[{run_name}] early stop at ep={epoch} (best ep={best_epoch})", flush=True)
            break

    train_sec = time.perf_counter() - t0
    model.load_state_dict({k: v.to("cuda") for k, v in best_state.items()})

    dev_scores, _, _ = predict_rows(model, dev_rows, cache)
    test_scores, test_zhats, test_inf_sec = predict_rows(model, test_rows, cache)
    test_eval = eval_scores_unified(test_rows, test_scores, dev_rows, dev_scores, rng_seed=SEED)

    te_nc_pos = [i for i, r in enumerate(test_rows) if r["subtype"] == "needs_changes" and cache.index[r["id"]]["comment_idx"] is not None]
    te_nc_rows = [test_rows[i] for i in te_nc_pos]
    te_tc_vecs = cache.comment_embs[[cache.index[r["id"]]["comment_idx"] for r in te_nc_rows]]
    routing_eval = eval_principle_routing(test_zhats[te_nc_pos], te_tc_vecs, te_tc_vecs, tr_cvecs, rng_seed=SEED)

    peak_vram = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    ckpt_dir = OUT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_dir / f"{run_name}.pt")

    return {
        "run_name": run_name,
        "seed": seed,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "train_seconds": round(train_sec, 2),
        "test_inference_seconds": round(test_inf_sec, 3),
        "inference_ms_per_hunk": round(1000.0 * test_inf_sec / max(1, len(test_rows)), 4),
        "peak_vram_mib": peak_vram,
        "eval": test_eval,
        "routing": routing_eval,
        "cluster_examples": cluster_examples,
        "test_scores": test_scores.tolist(),
        "test_zhats_nc": test_zhats[te_nc_pos],
    }


def extract_qualitative_showcase(
    model_path: Path,
    train_rows: list[dict],
    test_rows: list[dict],
    cache: PackedCache,
    cluster_examples: list[list[str]],
    n_show: int = 5,
) -> list[dict]:
    init_bank, _ = init_principle_bank(train_rows, cache, K_PRINCIPLES, SEED)
    model = LatentPrincipleCore(init_bank.to("cuda"), K_PRINCIPLES).to("cuda")
    model.load_state_dict({k: v.to("cuda") for k, v in torch.load(model_path, weights_only=True).items()})
    model.eval()

    tr_nc_rows = [r for r in train_rows if r["subtype"] == "needs_changes" and cache.index[r["id"]]["comment_idx"] is not None]
    tr_cvecs = cache.comment_embs[[cache.index[r["id"]]["comment_idx"] for r in tr_nc_rows]].astype(np.float32)
    tr_cvecs /= np.linalg.norm(tr_cvecs, axis=1, keepdims=True).clip(min=1e-8)

    te_nc = [r for r in test_rows if r["subtype"] == "needs_changes" and cache.index[r["id"]]["comment_idx"] is not None]
    rnd = random.Random(SEED)
    # Pick diverse medium-length examples
    medium = [r for r in te_nc if 6 <= r["n_lines"] <= 35] or te_nc
    chosen = rnd.sample(medium, min(n_show, len(medium)))

    from run_netdev_baselines import prepare_hunk_lines
    showcase = []
    with torch.inference_mode():
        for r in chosen:
            hi = cache.index[r["id"]]["hunk_idx"]
            z_l, dt, mask = cache.make_batch_tensors([hi])
            sh, zh, s_k, attn, _ = model(z_l, dt, mask)
            score = float(torch.sigmoid(sh[0]).item())
            top_p = int(torch.argmax(s_k[0]).item())
            top_l = int(torch.argmax(attn[0, top_p]).item())
            lines, _ = prepare_hunk_lines(r["hunk_text"])
            attended_line = lines[top_l] if top_l < len(lines) else ""

            sims = tr_cvecs @ zh[0].cpu().numpy()
            top3_idx = np.argsort(-sims)[:3]
            top3_principles = [
                {"cos": round(float(sims[j]), 4), "comment": tr_nc_rows[j]["review_comment"][:260]}
                for j in top3_idx
            ]
            showcase.append(
                {
                    "id": r["id"],
                    "year": r["year"],
                    "file_path": r["file_path"],
                    "risk_prob": round(score, 4),
                    "top_principle_slot": top_p,
                    "top_slot_cluster_examples": cluster_examples[top_p][:2],
                    "top_attended_line": attended_line,
                    "true_review_comment": r["review_comment"][:300],
                    "top3_retrieved_pre2020": top3_principles,
                }
            )
    return showcase


def aggregate_3seeds(runs: list[dict]) -> dict:
    def stats(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    return {
        "triage_roc_auc": stats([r["eval"]["triage_roc_auc"] for r in runs]),
        "triage_pr_auc": stats([r["eval"]["triage_pr_auc"] for r in runs]),
        "clean_skip_at_dev80": stats([r["eval"]["at_dev_recall_80"]["clean_skip_tnr"] for r in runs]),
        "test_recall_at_dev80": stats([r["eval"]["at_dev_recall_80"]["test_recall"] for r in runs]),
        "false_lgtm_at_dev80": stats([r["eval"]["at_dev_recall_80"]["false_lgtm_rate"] for r in runs]),
        "clean_skip_at_dev90": stats([r["eval"]["at_dev_recall_90"]["clean_skip_tnr"] for r in runs]),
        "test_recall_at_dev90": stats([r["eval"]["at_dev_recall_90"]["test_recall"] for r in runs]),
        "false_lgtm_at_dev90": stats([r["eval"]["at_dev_recall_90"]["false_lgtm_rate"] for r in runs]),
        "length_matched_roc_auc": stats([r["eval"]["length_matched_roc_auc"] for r in runs]),
        "paired_ranking_acc": stats([r["eval"]["paired_ranking_acc"] for r in runs]),
        "both_versions_correct": stats([r["eval"]["both_versions_correct_at_youden"] for r in runs]),
        "within_patch_top1_acc": stats([r["eval"]["within_patch_top1_acc"] for r in runs]),
        "routing_recall_at_1": stats([r["routing"]["recall_at_1"] for r in runs]),
        "routing_recall_at_5": stats([r["routing"]["recall_at_5"] for r in runs]),
        "routing_recall_at_10": stats([r["routing"]["recall_at_10"] for r in runs]),
        "routing_mrr": stats([r["routing"]["mrr"] for r in runs]),
        "routing_top1_train_to_true_cos": stats([r["routing"]["top1_train_to_true_cos"] for r in runs]),
    }


def write_report(final_data: dict):
    b = final_data["baselines"]["baselines"]
    r_raw = final_data["baselines"]["routing"]["raw_codebert_rag"]
    r_rnd = final_data["baselines"]["routing"]["random_baseline"]
    agg = final_data["core_3seed_summary"]
    w15 = final_data["ablation_2015_2019"]
    no_nce = final_data["ablation_no_infonce"]
    ds = final_data["dataset_summary"]
    cache_meta = final_data["baselines"]["cache_meta"]

    lines = [
        "# Netdev Bolt-On Latent Principle Core — Final Evaluation Report",
        "",
        "## 1. Dataset & Temporal Split (`train < 2020`, `dev 2020–2021`, `test >= 2022`)",
        f"- **Train (`<2020`):** {ds['splits']['train']['total']:,} hunks ({ds['splits']['train']['unique_groups']:,} groups) — {ds['splits']['train']['by_subtype']}",
        f"- **Dev (`2020–2021`):** {ds['splits']['dev']['total']:,} hunks ({ds['splits']['dev']['unique_groups']:,} groups) — {ds['splits']['dev']['by_subtype']}",
        f"- **Test (`>=2022`):** {ds['splits']['test']['total']:,} hunks ({ds['splits']['test']['unique_groups']:,} groups) — {ds['splits']['test']['by_subtype']}",
        "",
        "## 2. Triage, Paired Discrimination & Within-Patch Localization (Test `>=2022`)",
        "",
        "| Model | Triage ROC-AUC | Length-Matched AUC | Skip Clean @80%Rec (Test Rec / False-LGTM) | Paired Rank Acc | Within-Patch Top-1 |",
        "| --- | ---: | ---: | --- | ---: | ---: |",
    ]

    def row_str(name, m):
        s80 = m["at_dev_recall_80"]
        return (
            f"| {name} | {m['triage_roc_auc']:.4f} | {m['length_matched_roc_auc']} | "
            f"{s80['clean_skip_tnr']:.3f} ({s80['test_recall']:.3f} / {s80['false_lgtm_rate']:.3f}) | "
            f"{m['paired_ranking_acc']} | {m['within_patch_top1_acc']} |"
        )

    for bname, label in [
        ("metadata_logreg", "Metadata LogReg"),
        ("checkpatch_pl", "checkpatch.pl"),
        ("tfidf_logreg", "TF-IDF LogReg"),
        ("mean_codebert_logreg", "Frozen Mean-CodeBERT LogReg"),
    ]:
        lines.append(row_str(label, b[bname]))

    lines.append(
        f"| **Latent Principle Core (3-seed mean ± std)** | "
        f"**{agg['triage_roc_auc']['mean']:.4f} ± {agg['triage_roc_auc']['std']:.4f}** | "
        f"**{agg['length_matched_roc_auc']['mean']:.4f}** | "
        f"**{agg['clean_skip_at_dev80']['mean']:.3f} ({agg['test_recall_at_dev80']['mean']:.3f} / {agg['false_lgtm_at_dev80']['mean']:.3f})** | "
        f"**{agg['paired_ranking_acc']['mean']:.4f} ± {agg['paired_ranking_acc']['std']:.4f}** | "
        f"**{agg['within_patch_top1_acc']['mean']:.4f}** |"
    )
    lines.append(row_str("Ablation: 2015–2019 Train Only (seed 13)", w15["eval"]))
    lines.append(row_str("Ablation: No InfoNCE Loss (seed 13)", no_nce["eval"]))

    lines.extend(
        [
            "",
            "## 3. Bolt-On Principle Routing (100-Candidate Test Comment Pools)",
            "",
            "| Method | R@1 | R@5 | R@10 | MRR | Top-1 Train->True Cos |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| Random | {r_rnd['recall_at_1']:.4f} | {r_rnd['recall_at_5']:.4f} | {r_rnd['recall_at_10']:.4f} | {r_rnd['mrr']:.4f} | — |",
            f"| Raw CodeBERT Cosine RAG | {r_raw['recall_at_1']:.4f} | {r_raw['recall_at_5']:.4f} | {r_raw['recall_at_10']:.4f} | {r_raw['mrr']:.4f} | {r_raw['top1_train_to_true_cos']:.4f} |",
            f"| **Latent Principle Core (3-seed mean ± std)** | **{agg['routing_recall_at_1']['mean']:.4f}** | **{agg['routing_recall_at_5']['mean']:.4f}** | **{agg['routing_recall_at_10']['mean']:.4f}** | **{agg['routing_mrr']['mean']:.4f} ± {agg['routing_mrr']['std']:.4f}** | **{agg['routing_top1_train_to_true_cos']['mean']:.4f}** |",
            f"| Ablation: 2015–2019 Train Only | {w15['routing']['recall_at_1']:.4f} | {w15['routing']['recall_at_5']:.4f} | {w15['routing']['recall_at_10']:.4f} | {w15['routing']['mrr']:.4f} | {w15['routing']['top1_train_to_true_cos']:.4f} |",
            f"| Ablation: No InfoNCE Loss | {no_nce['routing']['recall_at_1']:.4f} | {no_nce['routing']['recall_at_5']:.4f} | {no_nce['routing']['recall_at_10']:.4f} | {no_nce['routing']['mrr']:.4f} | {no_nce['routing']['top1_train_to_true_cos']:.4f} |",
            "",
            "## 4. Runtime & Hardware Summary",
            f"- GPU: {cache_meta['gpu']}",
            f"- CodeBERT cache encoding time: {cache_meta['total_seconds']}s (peak VRAM {cache_meta['peak_vram_mib']} MiB)",
            f"- Seed 13 core training time: {final_data['core_3seed_runs'][0]['train_seconds']}s (params={final_data['core_3seed_runs'][0]['n_params']:,}, peak VRAM {final_data['core_3seed_runs'][0]['peak_vram_mib']} MiB)",
            f"- Test inference latency: {final_data['core_3seed_runs'][0]['inference_ms_per_hunk']} ms/hunk",
            "",
            "## 5. Qualitative Showcase (5 Post-2020 Test Hunks)",
            "",
        ]
    )

    for idx, ex in enumerate(final_data["qualitative_showcase"], 1):
        lines.extend(
            [
                f"### Example {idx}: `{ex['file_path']}` ({ex['year']})",
                f"- **Core risk probability:** {ex['risk_prob']} (slot #{ex['top_principle_slot']})",
                f"- **Top attended diff line:** `{ex['top_attended_line']}`",
                f"- **Actual reviewer comment:** {ex['true_review_comment']}",
                f"- **Top-3 retrieved pre-2020 comments:**",
            ]
        )
        for p in ex["top3_retrieved_pre2020"]:
            lines.append(f"  - `(cos={p['cos']})` {p['comment']}")
        lines.append("")

    report_text = "\n".join(lines)
    (OUT_ROOT / "report.md").write_text(report_text, encoding="utf-8")
    (OUT_ROOT / "result-v1.md").write_text(report_text, encoding="utf-8")
    docs_dir = OUT_ROOT.parents[1] / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "result-v1.md").write_text(report_text, encoding="utf-8")


def main():
    train_rows = load_jsonl(SPLITS_DIR / "train.jsonl")
    dev_rows = load_jsonl(SPLITS_DIR / "dev.jsonl")
    test_rows = load_jsonl(SPLITS_DIR / "test.jsonl")
    cache = PackedCache(CACHE_DIR)
    baselines = json.loads((OUT_ROOT / "baselines_results.json").read_text())
    ds_summary = json.loads((OUT_ROOT / "dataset_summary.json").read_text())

    seed_runs = []
    for sd in (13, 37, 53):
        res = train_one_run(f"core_seed_{sd}", train_rows, dev_rows, test_rows, cache, seed=sd, infonce_weight=0.5)
        seed_runs.append(res)

    # Window ablation: 2015-2019 only
    train_15_19 = [r for r in train_rows if r["year"] >= 2015]
    abl_win = train_one_run("core_2015_2019_s13", train_15_19, dev_rows, test_rows, cache, seed=13, infonce_weight=0.5)

    # No-InfoNCE ablation
    abl_nonce = train_one_run("core_no_infonce_s13", train_rows, dev_rows, test_rows, cache, seed=13, infonce_weight=0.0)

    showcase = extract_qualitative_showcase(
        OUT_ROOT / "checkpoints" / "core_seed_13.pt",
        train_rows,
        test_rows,
        cache,
        seed_runs[0]["cluster_examples"],
        n_show=5,
    )

    # Strip heavy arrays before saving JSON
    def strip_run(r):
        return {k: v for k, v in r.items() if k not in ("test_scores", "test_zhats_nc", "cluster_examples")}

    final_data = {
        "dataset_summary": ds_summary,
        "baselines": baselines,
        "core_3seed_summary": aggregate_3seeds(seed_runs),
        "core_3seed_runs": [strip_run(r) for r in seed_runs],
        "ablation_2015_2019": strip_run(abl_win),
        "ablation_no_infonce": strip_run(abl_nonce),
        "qualitative_showcase": showcase,
    }
    final_json = json.dumps(final_data, indent=2)
    (OUT_ROOT / "final_results.json").write_text(final_json)
    (OUT_ROOT / "result-v1.json").write_text(final_json)
    write_report(final_data)
    print(f"Saved result-v1 JSON/MD under {OUT_ROOT} and docs/result-v1.md", flush=True)


if __name__ == "__main__":
    main()
