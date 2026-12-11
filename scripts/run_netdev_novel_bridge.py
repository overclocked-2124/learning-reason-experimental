#!/home/sumukha/AIML-EL/.venv/bin/python
"""Step 4: Real Linux netdev C-diff validation of NeuralStateMachineCore (zero CodeBERT, zero LLM).

Applies Structure-Content Hopfield Entity Registers + line-by-line state transitions
directly to the local netdev train (<2020) / dev (2020-2021) / test (>=2022) splits
and evaluates identically via eval_scores_unified from run_netdev_baselines.py.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from logic_core.models import RMSNorm, SinusoidalStepEmbedding, TransformerBlock, count_trainable_parameters
from logic_core.novel_cores import (
    CrossAttention,
    _compute_hopfield_alpha,
    _make_qr_role_basis,
    _make_sensory_codebook,
)
from run_netdev_baselines import SEED, SPLITS_DIR, eval_scores_unified, load_jsonl, prepare_hunk_lines

OUT_DIR = REPO_ROOT / "runs" / "novel-cores-v3"

# Closed-class C + diff syntax vocabulary (zero driver/variable identifiers)
C_STRUCT_TOKENS: Tuple[str, ...] = (
    "PAD", "BOS", "EOS", "UNKNOWN",
    "DIFF_CTX", "DIFF_ADD", "DIFF_REM", "DIFF_HDR",
    "NUM_LIT", "STR_LIT",
    # C keywords / control flow / qualifiers
    "if", "else", "for", "while", "do", "switch", "case", "default",
    "break", "continue", "return", "goto", "sizeof", "typeof",
    "struct", "union", "enum", "typedef", "const", "static", "inline",
    "extern", "volatile", "void", "char", "short", "int", "long",
    "unsigned", "signed", "bool", "u8", "u16", "u32", "u64",
    "s8", "s16", "s32", "s64", "__u8", "__u16", "__u32", "__u64",
    "size_t", "ssize_t", "NULL", "true", "false", "unlikely", "likely",
    # Closed-class kernel invariant / lifecycle / lock / error primitives
    "IS_ERR", "PTR_ERR", "ERR_PTR", "IS_ERR_OR_NULL",
    "ENOMEM", "EINVAL", "EAGAIN", "EBUSY", "ENODEV", "EOPNOTSUPP",
    "EFAULT", "ETIMEDOUT", "ENOENT", "EPERM",
    "kmalloc", "kzalloc", "kcalloc", "krealloc", "kfree", "kvfree",
    "kfree_skb", "dev_kfree_skb", "dev_kfree_skb_any", "consume_skb",
    "alloc_skb", "netdev_alloc_skb", "GFP_KERNEL", "GFP_ATOMIC",
    "spin_lock", "spin_unlock", "spin_lock_irq", "spin_unlock_irq",
    "spin_lock_irqsave", "spin_unlock_irqrestore", "spin_lock_bh", "spin_unlock_bh",
    "mutex_lock", "mutex_unlock", "rcu_read_lock", "rcu_read_unlock",
    "read_lock", "read_unlock", "write_lock", "write_unlock",
    "rtnl_lock", "rtnl_unlock", "dev_hold", "dev_put",
    "refcount_inc", "refcount_dec_and_test", "lockdep_assert_held",
    # Preprocessor / C punctuation / operators
    "#if", "#ifdef", "#ifndef", "#else", "#endif", "#define",
    "{", "}", "(", ")", "[", "]", ";", ":", ",", ".", "->",
    "=", "==", "!=", "<", "<=", ">", ">=", "&&", "||", "!",
    "&", "|", "^", "~", "+", "-", "*", "/", "%", "++", "--",
    "+=", "-=", "|=", "&=", "?",
)
C_STRUCT_TO_ID = {t: i for i, t in enumerate(C_STRUCT_TOKENS)}
C_NUM_STRUCT = len(C_STRUCT_TOKENS)
DIFF_TYPE_TO_ID = {0: C_STRUCT_TO_ID["DIFF_CTX"], 1: C_STRUCT_TO_ID["DIFF_REM"], 2: C_STRUCT_TO_ID["DIFF_ADD"]}

VOCAB_CAPACITY = 65536
MAX_SLOTS = 96
MAX_LINES = 40
MAX_TOKS_PER_LINE = 18

TOK_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|#[A-Za-z_]+|0x[0-9a-fA-F]+|\d+'
    r"|[A-Za-z_][A-Za-z0-9_]*|->|==|!=|<=|>=|&&|\|\||\+\+|--|\+=|-=|\|=|&="
    r"|[{}()\[\];:,.=<>!&|^~+\-*/%?]"
)


def _hash_open_tok(tok: str) -> int:
    digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
    val = int.from_bytes(digest, "little") % (VOCAB_CAPACITY - C_NUM_STRUCT)
    return C_NUM_STRUCT + val


def tokenize_hunk_clauses(hunk_text: str) -> Tuple[List[List[int]], List[int]]:
    """Convert raw unified diff hunk into (lines_tok_ids, unique_open_slots)."""
    # Strip block/line comments roughly before lexing identifiers
    clean_text = re.sub(r"/\*.*?\*/", " ", hunk_text, flags=re.S)
    lines_raw, types_raw = prepare_hunk_lines(clean_text)

    # Re-center around changes down to MAX_LINES
    if len(lines_raw) > MAX_LINES:
        chg = [i for i, t in enumerate(types_raw) if t in (1, 2)]
        ctr = int(np.median(chg)) if chg else len(lines_raw) // 2
        st = max(0, min(len(lines_raw) - MAX_LINES, ctr - MAX_LINES // 2))
        lines_raw = lines_raw[st : st + MAX_LINES]
        types_raw = types_raw[st : st + MAX_LINES]

    clauses: List[List[int]] = []
    seen_open: List[int] = []
    seen_set = set()

    for li, (ln, dt) in enumerate(zip(lines_raw, types_raw)):
        code = ln[1:] if ln[:1] in " +-" else ln
        code = re.sub(r"//.*", "", code)
        raw_toks = TOK_RE.findall(code)
        if not raw_toks and dt == 0:
            continue
        prefix_id = C_STRUCT_TO_ID["DIFF_HDR"] if (li == 0 and hunk_text.startswith("@@ ") and types_raw[0] == 0) else DIFF_TYPE_TO_ID[dt]
        line_ids = [prefix_id]
        for tk in raw_toks[: MAX_TOKS_PER_LINE - 1]:
            if tk.startswith('"') or tk.startswith("'"):
                line_ids.append(C_STRUCT_TO_ID["STR_LIT"])
            elif tk[0].isdigit():
                line_ids.append(C_STRUCT_TO_ID["NUM_LIT"])
            elif tk in C_STRUCT_TO_ID:
                line_ids.append(C_STRUCT_TO_ID[tk])
            else:
                oid = _hash_open_tok(tk)
                if oid not in seen_set:
                    if len(seen_open) < MAX_SLOTS:
                        seen_set.add(oid)
                        seen_open.append(oid)
                    else:
                        oid = seen_open[-1]
                line_ids.append(oid)
        clauses.append(line_ids)

    if not clauses:
        clauses = [[C_STRUCT_TO_ID["DIFF_CTX"]]]
    return clauses, seen_open


def pack_tokenized_batch(
    items: List[Tuple[List[List[int]], List[int]]],
    device: torch.device,
    permute_slots: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(items)
    max_k = max(1, max(len(cl) for cl, _ in items))
    max_w = max(1, max((len(ln) for cl, _ in items for ln in cl), default=1))

    line_ids = torch.zeros((bsz, max_k, max_w), dtype=torch.long)
    tok_mask = torch.zeros((bsz, max_k, max_w), dtype=torch.bool)
    clause_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
    slot_to_token = torch.full((bsz, MAX_SLOTS), -1, dtype=torch.long)
    slot_mask = torch.zeros((bsz, MAX_SLOTS), dtype=torch.bool)

    for b, (clauses, slots) in enumerate(items):
        for s, cl in enumerate(clauses):
            clause_mask[b, s] = True
            line_ids[b, s, : len(cl)] = torch.tensor(cl, dtype=torch.long)
            tok_mask[b, s, : len(cl)] = True
        if slots:
            if permute_slots:
                perm = torch.randperm(len(slots)).tolist()
                assigned = [slots[i] for i in perm]
            else:
                assigned = slots
            slot_to_token[b, : len(assigned)] = torch.tensor(assigned, dtype=torch.long)
            slot_mask[b, : len(assigned)] = True

    return (
        line_ids.to(device, non_blocking=True),
        tok_mask.to(device, non_blocking=True),
        clause_mask.to(device, non_blocking=True),
        slot_to_token.to(device, non_blocking=True),
        slot_mask.to(device, non_blocking=True),
    )


class NetdevStateMachineScorer(nn.Module):
    """NeuralStateMachineCore state executor adapted directly to C diff classification."""

    def __init__(
        self,
        d_model: int = 160,
        n_heads: int = 4,
        d_ff: int = 320,
        d_hippo: int = 128,
        n_ctrl: int = 8,
        hopfield_beta: float = 40.0,
        post_ticks: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_ctrl = n_ctrl
        self.hopfield_beta = hopfield_beta
        self.post_ticks = post_ticks

        self.register_buffer(
            "sensory_codebook", _make_sensory_codebook(VOCAB_CAPACITY, d_hippo), persistent=True
        )
        self.register_buffer("role_basis", _make_qr_role_basis(d_model, MAX_SLOTS), persistent=True)

        self.struct_emb = nn.Embedding(C_NUM_STRUCT, d_model)
        self.clause_pos_emb = nn.Embedding(MAX_TOKS_PER_LINE, d_model)
        self.entity_init = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.ctrl_init = nn.Parameter(torch.randn(1, n_ctrl, d_model) * 0.02)
        nn.init.normal_(self.struct_emb.weight, std=0.02)
        nn.init.normal_(self.clause_pos_emb.weight, std=0.02)

        # NSMC line-by-line execution loop
        self.step_block = TransformerBlock(d_model, n_heads, d_ff)
        self.bg_gate_c = nn.Linear(2 * d_model, d_model, bias=True)
        nn.init.constant_(self.bg_gate_c.bias, 0.0)

        self.local_write_proj = nn.Linear(d_model, d_model, bias=False)
        self.ent_ctrl_norm = RMSNorm(d_model)
        self.ctrl_to_ent_attn = CrossAttention(d_model, n_heads)
        self.ent_mlp_norm = RMSNorm(d_model)
        self.entity_mlp = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.GELU(),
            nn.Linear(d_ff, d_model, bias=False),
        )
        self.bg_gate_e = nn.Linear(2 * d_model, d_model, bias=True)
        nn.init.constant_(self.bg_gate_e.bias, -1.0)

        # Post-execution settling
        self.post_block = TransformerBlock(d_model, n_heads, d_ff)
        self.post_step_emb = SinusoidalStepEmbedding(d_model)

        # Dual pooled risk heads (Control state + Entity MIL LogSumExp)
        self.out_norm = RMSNorm(d_model)
        self.ctrl_risk_head = nn.Linear(d_model, 1)
        self.ent_risk_head = nn.Linear(d_model, 1)
        self.global_head = nn.Linear(2 * d_model, 1)

    def forward(
        self,
        line_ids: torch.Tensor,
        tok_mask: torch.Tensor,
        clause_mask: torch.Tensor,
        slot_to_token: torch.Tensor,
        slot_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, kf, wf = line_ids.shape
        device = line_ids.device

        alpha_all = _compute_hopfield_alpha(
            line_ids,
            slot_to_token,
            slot_mask,
            self.sensory_codebook,
            self.hopfield_beta,
            C_NUM_STRUCT,
            valid_mask=tok_mask,
        )

        ent = (
            self.entity_init.expand(bsz, MAX_SLOTS, -1)
            + self.role_basis.unsqueeze(0).to(self.entity_init.dtype)
        )
        ctrl = self.ctrl_init.expand(bsz, -1, -1)

        is_struct = line_ids < C_NUM_STRUCT
        struct_all = self.struct_emb(torch.where(is_struct, line_ids, torch.zeros_like(line_ids)))
        pos_all = self.clause_pos_emb(torch.arange(wf, device=device)).view(1, wf, self.d_model).to(ent.dtype)
        alpha_dt = alpha_all.to(ent.dtype)

        ctrl_ones = torch.ones((bsz, self.n_ctrl), dtype=torch.bool, device=device)
        step_eye = torch.eye(self.n_ctrl + wf, dtype=torch.bool, device=device).unsqueeze(0)

        for s in range(kf):
            cl_act = clause_mask[:, s]
            alpha_s = alpha_dt[:, s]
            stmt_ent = torch.bmm(alpha_s, ent)
            stmt_v = torch.where(is_struct[:, s].unsqueeze(-1), struct_all[:, s], stmt_ent) + pos_all

            valid_step = torch.cat([ctrl_ones, tok_mask[:, s]], dim=1)
            step_mask = (valid_step.unsqueeze(2) & valid_step.unsqueeze(1)) | step_eye
            step_out = self.step_block(torch.cat([ctrl, stmt_v], dim=1), step_mask)
            c_cand = step_out[:, : self.n_ctrl]
            stmt_out = step_out[:, self.n_ctrl :]

            g_c = torch.sigmoid(self.bg_gate_c(torch.cat([ctrl, c_cand], dim=-1)))
            c_upd = (1.0 - g_c) * ctrl + g_c * c_cand
            ctrl = torch.where(cl_act.view(bsz, 1, 1), c_upd, ctrl)

            ent_hits = alpha_s.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
            e_local = torch.bmm(alpha_s.transpose(1, 2), stmt_out) / ent_hits
            e_ctrl = self.ctrl_to_ent_attn(self.ent_ctrl_norm(ent), ctrl, ctrl_ones)
            e_cand = ent + self.entity_mlp(self.ent_mlp_norm(ent + self.local_write_proj(e_local) + e_ctrl))

            g_e = torch.sigmoid(self.bg_gate_e(torch.cat([ent, e_cand], dim=-1)))
            e_upd = (1.0 - g_e) * ent + g_e * e_cand
            active_slots = (cl_act.unsqueeze(1) & slot_mask).unsqueeze(-1)
            ent = torch.where(active_slots, e_upd, ent)

        valid_ce = torch.cat([ctrl_ones, slot_mask], dim=1)
        ce_eye = torch.eye(valid_ce.shape[1], dtype=torch.bool, device=device).unsqueeze(0)
        rel_mask = (valid_ce.unsqueeze(2) & valid_ce.unsqueeze(1)) | ce_eye
        ce = torch.cat([ctrl, ent], dim=1)
        for t in range(1, self.post_ticks + 1):
            ce = self.post_block(ce + self.post_step_emb(t, ce.dtype).view(1, 1, -1), rel_mask)

        c_fin = self.out_norm(ce[:, : self.n_ctrl])
        e_fin = self.out_norm(ce[:, self.n_ctrl :])

        tau = 0.5
        s_c = self.ctrl_risk_head(c_fin).squeeze(-1)
        pool_c = tau * torch.logsumexp(s_c / tau, dim=-1)

        s_e = self.ent_risk_head(e_fin).squeeze(-1).masked_fill(~slot_mask, -1e9)
        has_ent = slot_mask.any(dim=-1)
        pool_e = torch.where(
            has_ent,
            tau * torch.logsumexp(s_e / tau, dim=-1),
            torch.zeros(bsz, dtype=s_c.dtype, device=device),
        )
        c_mean = c_fin.mean(dim=1)
        sm_f = slot_mask.to(e_fin.dtype).unsqueeze(-1)
        e_mean = (e_fin * sm_f).sum(dim=1) / sm_f.sum(dim=1).clamp(min=1.0)
        s_glob = self.global_head(torch.cat([c_mean, e_mean], dim=-1)).squeeze(-1)
        return s_glob + 0.5 * pool_c + 0.5 * pool_e


def build_netdev_batches(rows: List[dict], rng: random.Random, batch_size: int = 96):
    by_pair = defaultdict(dict)
    by_patch_sib = defaultdict(list)
    nc_indices, clean_indices = [], []
    for i, r in enumerate(rows):
        if r["subtype"] == "needs_changes":
            nc_indices.append(i)
            if r.get("pair_id"):
                by_pair[r["pair_id"]]["nc"] = i
        elif r["subtype"] == "paired_fixed" and r.get("pair_id"):
            by_pair[r["pair_id"]]["pf"] = i
        elif r["subtype"] == "untouched_sibling":
            by_patch_sib[r["patch_id"]].append(i)
        else:
            clean_indices.append(i)

    rng.shuffle(nc_indices)
    rng.shuffle(clean_indices)
    clean_ptr = 0
    batches = []
    nc_per = 32
    for s in range(0, len(nc_indices), nc_per):
        b_idx, links = [], []
        used = set()
        for ni in nc_indices[s : s + nc_per]:
            p_nc = len(b_idx)
            b_idx.append(ni)
            used.add(ni)
            pid = rows[ni].get("pair_id")
            if pid and "pf" in by_pair[pid]:
                pfi = by_pair[pid]["pf"]
                if pfi not in used:
                    links.append((p_nc, len(b_idx)))
                    b_idx.append(pfi)
                    used.add(pfi)
            sibs = by_patch_sib.get(rows[ni]["patch_id"], [])
            if sibs:
                si = rng.choice(sibs)
                if si not in used:
                    links.append((p_nc, len(b_idx)))
                    b_idx.append(si)
                    used.add(si)
        while len(b_idx) < batch_size and clean_indices:
            ci = clean_indices[clean_ptr % len(clean_indices)]
            clean_ptr += 1
            if ci not in used:
                b_idx.append(ci)
                used.add(ci)
        batches.append((b_idx, links))
    return batches


@torch.inference_mode()
def score_split(
    model: nn.Module,
    tok_rows: List[Tuple[List[List[int]], List[int]]],
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    scores = np.empty(len(tok_rows), dtype=np.float32)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dt = torch.bfloat16 if use_amp else torch.float32
    for s in range(0, len(tok_rows), batch_size):
        e = min(len(tok_rows), s + batch_size)
        l_ids, t_m, c_m, stt, sm = pack_tokenized_batch(tok_rows[s:e], device, permute_slots=False)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
            out = model(l_ids, t_m, c_m, stt, sm)
        scores[s:e] = out.float().cpu().numpy()
    return scores


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Step 4 Netdev C-Bridge Device: {device}", flush=True)

    t0 = time.perf_counter()
    train_rows = load_jsonl(SPLITS_DIR / "train.jsonl")
    dev_rows = load_jsonl(SPLITS_DIR / "dev.jsonl")
    test_rows = load_jsonl(SPLITS_DIR / "test.jsonl")

    tr_toks = [tokenize_hunk_clauses(r["hunk_text"]) for r in train_rows]
    dv_toks = [tokenize_hunk_clauses(r["hunk_text"]) for r in dev_rows]
    te_toks = [tokenize_hunk_clauses(r["hunk_text"]) for r in test_rows]
    print(
        f"Tokenized train={len(tr_toks)} dev={len(dv_toks)} test={len(te_toks)} in {time.perf_counter()-t0:.2f}s",
        flush=True,
    )

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    model = NetdevStateMachineScorer().to(device)
    n_params = count_trainable_parameters(model)
    print(f"NetdevStateMachineScorer trainable params: {n_params:,}", flush=True)

    n_pos = sum(1 for r in train_rows if r["label"] == 1)
    n_neg = max(1, len(train_rows) - n_pos)
    pos_weight = torch.tensor([n_neg / max(1, n_pos)], device=device, dtype=torch.float32)

    epochs = 16
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dt = torch.bfloat16 if use_amp else torch.float32
    rng = random.Random(SEED)

    best_score = -1.0
    best_epoch = 0
    best_state = None
    patience = 5
    bad = 0
    t_tr0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        batches = build_netdev_batches(train_rows, rng, batch_size=96)
        ep_loss = 0.0
        for b_idx, links in batches:
            l_ids, t_m, c_m, stt, sm = pack_tokenized_batch([tr_toks[i] for i in b_idx], device, permute_slots=True)
            y_b = torch.tensor([train_rows[i]["label"] for i in b_idx], device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
                logits = model(l_ids, t_m, c_m, stt, sm)
                l_bce = F.binary_cross_entropy_with_logits(logits.float(), y_b, pos_weight=pos_weight)
                if links:
                    pi = torch.tensor([a for a, _ in links], device=device, dtype=torch.long)
                    ni = torch.tensor([b for _, b in links], device=device, dtype=torch.long)
                    l_pair = F.softplus(1.0 - (logits[pi].float() - logits[ni].float())).mean()
                else:
                    l_pair = torch.tensor(0.0, device=device)
                loss = l_bce + l_pair
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
        sched.step()

        dv_scores = score_split(model, dv_toks, device)
        dv_metrics = eval_scores_unified(dev_rows, dv_scores, dev_rows, dv_scores, rng_seed=SEED)
        comb = 0.5 * (dv_metrics["triage_roc_auc"] + (dv_metrics["paired_ranking_acc"] or 0.5))
        if comb > best_score:
            best_score = comb
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        print(
            f"[Netdev-NSMC] ep={ep:02d} loss={ep_loss/max(1,len(batches)):.3f} "
            f"dev_auc={dv_metrics['triage_roc_auc']:.4f} dev_lm={dv_metrics['length_matched_roc_auc']:.4f} "
            f"dev_pair={dv_metrics['paired_ranking_acc']:.4f} best_ep={best_epoch}",
            flush=True,
        )
        if bad >= patience or (time.perf_counter() - t_tr0) > 420.0:
            break

    train_wall = time.perf_counter() - t_tr0
    assert best_state is not None
    ckpt_dir = OUT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_dir / "NetdevStateMachineScorer_seed13.pt")
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    dv_scores = score_split(model, dv_toks, device)
    t_inf0 = time.perf_counter()
    te_scores = score_split(model, te_toks, device)
    inf_wall = time.perf_counter() - t_inf0
    te_metrics = eval_scores_unified(test_rows, te_scores, dev_rows, dv_scores, rng_seed=SEED)

    out = {
        "meta": {
            "model": "NetdevStateMachineScorer",
            "params": n_params,
            "best_epoch": best_epoch,
            "train_wall_s": round(train_wall, 2),
            "test_infer_s": round(inf_wall, 2),
            "ms_per_hunk": round(1000.0 * inf_wall / len(test_rows), 4),
            "uses_codebert": False,
            "vocab_capacity": VOCAB_CAPACITY,
            "num_struct_tokens": C_NUM_STRUCT,
            "max_lines": MAX_LINES,
            "max_slots": MAX_SLOTS,
        },
        "test_metrics": te_metrics,
    }
    (OUT_DIR / "netdev_bridge.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Merge cleanly into result-v3.json if present
    v3_path = OUT_DIR / "result-v3.json"
    if v3_path.exists():
        v3 = json.loads(v3_path.read_text(encoding="utf-8"))
        v3["netdev_bridge"] = out
        v3_path.write_text(json.dumps(v3, indent=2), encoding="utf-8")

    print(
        f"[Netdev-NSMC Test] AUC={te_metrics['triage_roc_auc']:.4f} | "
        f"LM-AUC={te_metrics['length_matched_roc_auc']:.4f} | "
        f"Paired={te_metrics['paired_ranking_acc']:.4f} | "
        f"WithinPatch={te_metrics['within_patch_top1_acc']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
