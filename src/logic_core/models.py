"""2x2 Neural Architecture Matrix for structure-content logic storage experiments.

Models:
1. VanillaTransformer (~4.5M params): standard 6-layer dense causal Transformer
   with full-vocabulary token embeddings.
2. LoopedTransformer (~1.7M params): Huginn/TRM-lite weight-tied recurrent-depth
   Transformer without structure-content factorization.
3. FactorizedSinglePass (~1.6M params): Dentate-Hippocampal episodic binder +
   PFC working-memory stripes + pointer readout run for T=1 cortical pass.
4. BrainCore / CLRC (~1.7M params): Full brain-inspired Cortical-Limbic
   Reasoning Core combining:
   - Dentate-Hippocampal pattern separation (frozen random unit codes) and
     one-shot Hopfield associative binding onto content-free cortical role slots.
   - Causal-safe Prefrontal (PFC) working-memory stripes (attending strictly to
     prompt tokens, never to future target tokens).
   - Weight-tied Cortical Relational Block looped T ticks with continuous
     sinusoidal step encoding and Basal-Ganglia sigmoid gating.
   - Closed-class syntax + episodic slot-pointer readout.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from logic_core.dsl import EOS_ID, NUM_STRUCT_TOKENS, PAD_ID


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class MultiHeadAttention(nn.Module):
    """Multi-head attention supporting arbitrary boolean/additive attention masks."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if attn_mask.dim() == 3:
            mask = attn_mask.unsqueeze(1)
        else:
            mask = attn_mask

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.GELU(),
            nn.Linear(d_ff, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class SinusoidalStepEmbedding(nn.Module):
    """Continuous sinusoidal embedding for arbitrary recurrence step counts."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        half = d_model // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1))
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model, bias=False),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False),
        )

    def forward(self, step_idx: int, dtype: torch.dtype) -> torch.Tensor:
        angles = float(step_idx) * self.freqs
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        return self.proj(emb.to(dtype))


def build_causal_mask(input_ids: torch.Tensor) -> torch.Tensor:
    """Boolean causal attention mask (B, 1, L, L); each query attends to itself to prevent NaNs on PAD."""
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    not_pad_key = (input_ids != PAD_ID).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(1)
    return (causal.unsqueeze(0).unsqueeze(1) & not_pad_key) | eye


def build_pfc_causal_mask(
    input_ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    n_pfc: int,
) -> torch.Tensor:
    """Build strict non-leaking attention mask over [PFC_0..M-1 | SEQ_0..L-1].

    - PFC stripes attend to all PFC stripes and ONLY prompt tokens (pos < prompt_lens[b]).
      They NEVER attend to target tokens (pos >= prompt_lens[b]).
    - Sequence token i attends to all PFC stripes and causal sequence tokens j <= i (non-PAD).
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    total_len = n_pfc + seq_len

    mask = torch.zeros((bsz, 1, total_len, total_len), dtype=torch.bool, device=device)

    # 1. PFC <-> PFC
    mask[:, :, :n_pfc, :n_pfc] = True

    # 2. PFC -> Prompt tokens only
    pos_idx = torch.arange(seq_len, device=device).unsqueeze(0)  # (1, L)
    is_prompt = (pos_idx < prompt_lens.unsqueeze(1)) & (input_ids != PAD_ID)  # (B, L)
    mask[:, :, :n_pfc, n_pfc:] = is_prompt.unsqueeze(1).unsqueeze(2)

    # 3. Sequence -> all PFC stripes
    mask[:, :, n_pfc:, :n_pfc] = True

    # 4. Sequence -> Causal Sequence
    seq_causal = build_causal_mask(input_ids)
    mask[:, :, n_pfc:, n_pfc:] = seq_causal
    return mask


# ---- Model 1: VanillaTransformer ----


class VanillaTransformer(nn.Module):
    """Standard dense causal decoder Transformer baseline (~4.5M params)."""

    name = "VanillaTransformer"

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int = 256,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 960,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        prompt_lens: Optional[torch.Tensor] = None,
        n_ticks: int = 1,
        return_all_ticks: bool = False,
    ) -> Dict[str, torch.Tensor]:
        del prompt_lens, n_ticks, return_all_ticks
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        mask = build_causal_mask(input_ids)
        for block in self.blocks:
            h = block(h, mask)
        h = self.norm(h)
        logits = F.linear(h, self.tok_emb.weight)
        return {"logits": logits}

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        n_ticks: int = 1,
    ) -> torch.Tensor:
        out = self.forward(input_ids, prompt_lens=prompt_lens, n_ticks=n_ticks)
        return _causal_target_ce_loss(out["logits"], input_ids, prompt_lens)

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 24,
        n_ticks: int = 1,
    ) -> torch.Tensor:
        del n_ticks
        cur = prompt_ids
        bsz = cur.shape[0]
        finished = torch.zeros(bsz, dtype=torch.bool, device=cur.device)
        for _ in range(max_new_tokens):
            logits = self.forward(cur)["logits"][:, -1, :]
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok)
            cur = torch.cat([cur, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == EOS_ID)
            if finished.all():
                break
        return cur[:, prompt_ids.shape[1] :]


# ---- Model 2: LoopedTransformer ----


class LoopedTransformer(nn.Module):
    """Recurrent-depth weight-tied Transformer without structure-content factorization."""

    name = "LoopedTransformer"

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int = 256,
        d_model: int = 192,
        n_heads: int = 6,
        d_ff: int = 768,
        n_core_layers: int = 2,
        default_ticks: int = 6,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.default_ticks = default_ticks
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.prelude = TransformerBlock(d_model, n_heads, d_ff)
        self.core = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_core_layers)]
        )
        self.anchor_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.step_emb = SinusoidalStepEmbedding(d_model)
        self.norm = RMSNorm(d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        prompt_lens: Optional[torch.Tensor] = None,
        n_ticks: Optional[int] = None,
        return_all_ticks: bool = False,
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        del prompt_lens
        ticks = n_ticks or self.default_ticks
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        mask = build_causal_mask(input_ids)

        h_init = self.prelude(self.tok_emb(input_ids) + self.pos_emb(pos), mask)
        h = h_init
        all_logits: List[torch.Tensor] = []

        for t in range(1, ticks + 1):
            step_vec = self.step_emb(t, h.dtype).view(1, 1, -1)
            h_in = self.anchor_proj(torch.cat([h, h_init], dim=-1)) + step_vec
            for block in self.core:
                h_in = block(h_in, mask)
            h = h_in
            if return_all_ticks or t == ticks:
                logits_t = F.linear(self.norm(h), self.tok_emb.weight)
                all_logits.append(logits_t)

        out: Dict[str, torch.Tensor | List[torch.Tensor]] = {"logits": all_logits[-1]}
        if return_all_ticks:
            out["all_logits"] = all_logits
        return out

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        n_ticks: Optional[int] = None,
    ) -> torch.Tensor:
        out = self.forward(input_ids, prompt_lens=prompt_lens, n_ticks=n_ticks, return_all_ticks=True)
        all_logits = out["all_logits"]
        assert isinstance(all_logits, list)
        return _deep_supervision_loss(all_logits, input_ids, prompt_lens)

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 24,
        n_ticks: Optional[int] = None,
    ) -> torch.Tensor:
        cur = prompt_ids
        bsz = cur.shape[0]
        finished = torch.zeros(bsz, dtype=torch.bool, device=cur.device)
        for _ in range(max_new_tokens):
            logits = self.forward(cur, n_ticks=n_ticks)["logits"]
            assert isinstance(logits, torch.Tensor)
            next_tok = logits[:, -1, :].argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok)
            cur = torch.cat([cur, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == EOS_ID)
            if finished.all():
                break
        return cur[:, prompt_ids.shape[1] :]


# ---- Shared Hippocampal-Dentate Episodic Binder ----


def build_episodic_slots(
    input_ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    max_slots: int,
    permute_slots: bool = False,
    num_struct_tokens: int = NUM_STRUCT_TOKENS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather unique open-world tokens (>= num_struct_tokens) from each prompt into episodic slots.

    Returns:
        slot_to_token: LongTensor (B, max_slots), padded with -1.
        slot_mask: BoolTensor (B, max_slots), True for active slots.
    """
    bsz = input_ids.shape[0]
    device = input_ids.device
    slot_to_token = torch.full((bsz, max_slots), -1, dtype=torch.long, device=device)
    slot_mask = torch.zeros((bsz, max_slots), dtype=torch.bool, device=device)

    ids_cpu = input_ids.detach().cpu().tolist()
    plens_cpu = prompt_lens.detach().cpu().tolist()

    for b in range(bsz):
        plen = int(plens_cpu[b])
        seen: List[int] = []
        seen_set = set()
        for tok in ids_cpu[b][:plen]:
            if tok >= num_struct_tokens and tok not in seen_set:
                seen_set.add(tok)
                seen.append(tok)
        if len(seen) > max_slots:
            raise ValueError(
                f"Episode {b} has {len(seen)} unique open-world tokens, exceeding max_slots={max_slots}"
            )
        if seen:
            if permute_slots:
                perm = torch.randperm(len(seen)).tolist()
                assigned = [seen[idx] for idx in perm]
            else:
                assigned = seen
            slot_to_token[b, : len(assigned)] = torch.tensor(assigned, dtype=torch.long, device=device)
            slot_mask[b, : len(assigned)] = True

    return slot_to_token, slot_mask


def map_tokens_to_episodic_targets(
    input_ids: torch.Tensor,
    slot_to_token: torch.Tensor,
    num_struct_tokens: int = NUM_STRUCT_TOKENS,
) -> torch.Tensor:
    """Map global token IDs into readout space [0 .. num_struct_tokens + max_slots - 1]."""
    bsz, seq_len = input_ids.shape
    is_struct = input_ids < num_struct_tokens
    matches = input_ids.unsqueeze(-1) == slot_to_token.unsqueeze(1)  # (B, L, S_max)
    has_match = matches.any(dim=-1)
    slot_idx = matches.float().argmax(dim=-1)  # (B, L)
    # Any structural token keeps its global ID; any open-world token maps to num_struct_tokens + slot_idx.
    # Unseen open-world tokens (impossible in valid tasks, possible on PAD) fall back to PAD_ID safely.
    mapped = torch.where(
        is_struct,
        input_ids,
        torch.where(has_match, num_struct_tokens + slot_idx, torch.full_like(input_ids, PAD_ID)),
    )
    return mapped


class CorticalLimbicBase(nn.Module):
    """Shared base for FactorizedSinglePass and BrainCore."""

    def __init__(
        self,
        vocab_capacity: int = 1024,
        max_seq_len: int = 256,
        max_slots: int = 64,
        d_hippo: int = 128,
        d_model: int = 192,
        n_heads: int = 6,
        d_ff: int = 768,
        n_pfc: int = 16,
        n_cortical_layers: int = 2,
        hopfield_beta: float = 40.0,
        use_recurrence: bool = True,
        default_ticks: int = 6,
        num_struct_tokens: int = NUM_STRUCT_TOKENS,
    ) -> None:
        super().__init__()
        self.vocab_capacity = vocab_capacity
        self.max_slots = max_slots
        self.d_hippo = d_hippo
        self.d_model = d_model
        self.n_pfc = n_pfc
        self.hopfield_beta = hopfield_beta
        self.use_recurrence = use_recurrence
        self.default_ticks = default_ticks
        self.num_struct_tokens = num_struct_tokens

        # Dentate Gyrus pattern separation: frozen random unit-norm codebook.
        # Contains ZERO trained domain-token parameters!
        g = torch.Generator().manual_seed(424242)
        phi = torch.randn((vocab_capacity, d_hippo), generator=g, dtype=torch.float32)
        phi = F.normalize(phi, p=2, dim=-1)
        self.register_buffer("sensory_codebook", phi, persistent=True)

        if max_slots > d_model:
            raise ValueError(
                f"max_slots={max_slots} must not exceed d_model={d_model} for orthonormal role_basis"
            )

        # Learnable embeddings exist ONLY for closed-class syntax and role-type offset.
        # Episodic role slots live in a frozen QR-orthonormal subspace so recurrence cannot collapse them.
        self.struct_emb = nn.Embedding(num_struct_tokens, d_model)
        g_role = torch.Generator().manual_seed(13371337)
        q_role, _ = torch.linalg.qr(
            torch.randn((d_model, max_slots), generator=g_role, dtype=torch.float32)
        )
        self.register_buffer("role_basis", q_role.t().contiguous() * 0.4, persistent=True)
        self.role_type_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.pfc_init = nn.Parameter(torch.randn(1, n_pfc, d_model) * 0.02)

        self.prelude = TransformerBlock(d_model, n_heads, d_ff)
        self.cortical_blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_cortical_layers)]
        )

        if use_recurrence:
            self.anchor_proj = nn.Linear(2 * d_model, d_model, bias=False)
            with torch.no_grad():
                eye = torch.eye(d_model, dtype=self.anchor_proj.weight.dtype)
                self.anchor_proj.weight.copy_(torch.cat([0.5 * eye, 0.5 * eye], dim=1))
            self.step_emb = SinusoidalStepEmbedding(d_model)
            # Basal-Ganglia striatal update gate: bias 0.0 starts balanced (0.5 update rate)
            self.bg_gate_proj = nn.Linear(2 * d_model, d_model, bias=True)
            nn.init.constant_(self.bg_gate_proj.bias, 0.0)

        self.coda_norm = RMSNorm(d_model)
        self.struct_head = nn.Linear(d_model, num_struct_tokens, bias=False)
        self.ptr_proj = nn.Linear(d_model, d_model, bias=False)
        self.ptr_bias_head = nn.Linear(d_model, 1, bias=True)
        self.role_key_norm = RMSNorm(d_model)

        nn.init.normal_(self.struct_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def _encode_inputs(
        self,
        input_ids: torch.Tensor,
        slot_to_token: torch.Tensor,
        slot_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Bind open-world symbols via sharp Hopfield retrieval onto cortical role vectors."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        # Safe clamped structural lookup
        is_struct = input_ids < self.num_struct_tokens
        safe_struct_ids = torch.where(is_struct, input_ids, torch.zeros_like(input_ids))
        struct_vecs = self.struct_emb(safe_struct_ids)

        # Hippocampal Hopfield lookup in fp32 for sharp exact binding under bf16 AMP
        safe_slot_tok = torch.where(slot_mask, slot_to_token, torch.zeros_like(slot_to_token))
        k_hippo = F.embedding(safe_slot_tok, self.sensory_codebook)  # (B, S_max, d_hippo)
        q_hippo = F.embedding(input_ids, self.sensory_codebook)      # (B, L, d_hippo)

        sim = torch.bmm(q_hippo.float(), k_hippo.float().transpose(1, 2)) * self.hopfield_beta
        sim = sim.masked_fill(~slot_mask.unsqueeze(1), -1e9)
        alpha = F.softmax(sim, dim=-1).to(struct_vecs.dtype)  # (B, L, S_max)
        role_basis = self.role_basis.to(struct_vecs.dtype)
        role_vecs = torch.matmul(alpha, role_basis) + self.role_type_emb.to(struct_vecs.dtype)  # (B, L, d_model)

        tok_vecs = torch.where(is_struct.unsqueeze(-1), struct_vecs, role_vecs)
        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        return tok_vecs + self.pos_emb(pos).to(tok_vecs.dtype)

    def _decode_logits(self, h_seq: torch.Tensor, slot_mask: torch.Tensor) -> torch.Tensor:
        """Project cortical hidden states to [STRUCT_TOKENS | EPISODIC_SLOTS] logits."""
        h_norm = self.coda_norm(h_seq)
        struct_logits = self.struct_head(h_norm)
        q_ptr = self.ptr_proj(h_norm)
        k_roles = self.role_key_norm(self.role_basis.to(h_norm.dtype))
        ptr_bias = self.ptr_bias_head(h_norm)
        ptr_logits = torch.matmul(q_ptr, k_roles.t()) / math.sqrt(self.d_model) + ptr_bias
        ptr_logits = ptr_logits.masked_fill(~slot_mask.unsqueeze(1), -1e9)
        return torch.cat([struct_logits, ptr_logits], dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        n_ticks: Optional[int] = None,
        return_all_ticks: bool = False,
        slot_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        bsz, seq_len = input_ids.shape
        if slot_state is None:
            slot_to_token, slot_mask = build_episodic_slots(
                input_ids,
                prompt_lens,
                max_slots=self.max_slots,
                permute_slots=self.training,
                num_struct_tokens=self.num_struct_tokens,
            )
        else:
            slot_to_token, slot_mask = slot_state

        seq_init = self._encode_inputs(input_ids, slot_to_token, slot_mask)
        pfc_init = self.pfc_init.expand(bsz, -1, -1).to(seq_init.dtype)
        h_raw = torch.cat([pfc_init, seq_init], dim=1)  # (B, M + L, D)
        mask = build_pfc_causal_mask(input_ids, prompt_lens, self.n_pfc)
        h_init = self.prelude(h_raw, mask)

        ticks = 1 if not self.use_recurrence else (n_ticks or self.default_ticks)
        h = h_init
        all_logits: List[torch.Tensor] = []

        if not self.use_recurrence:
            for block in self.cortical_blocks:
                h = block(h, mask)
            logits = self._decode_logits(h[:, self.n_pfc :, :], slot_mask)
            all_logits.append(logits)
        else:
            for t in range(1, ticks + 1):
                step_vec = self.step_emb(t, h.dtype).view(1, 1, -1)
                h_cand = self.anchor_proj(torch.cat([h, h_init], dim=-1)) + step_vec
                for block in self.cortical_blocks:
                    h_cand = block(h_cand, mask)
                gate = torch.sigmoid(self.bg_gate_proj(torch.cat([h, h_cand], dim=-1)))
                h = (1.0 - gate) * h + gate * h_cand
                if return_all_ticks or t == ticks:
                    logits_t = self._decode_logits(h[:, self.n_pfc :, :], slot_mask)
                    all_logits.append(logits_t)

        out: Dict[str, torch.Tensor | List[torch.Tensor]] = {
            "logits": all_logits[-1],
            "slot_to_token": slot_to_token,
            "slot_mask": slot_mask,
        }
        if return_all_ticks:
            out["all_logits"] = all_logits
        return out

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        n_ticks: Optional[int] = None,
    ) -> torch.Tensor:
        out = self.forward(
            input_ids,
            prompt_lens=prompt_lens,
            n_ticks=n_ticks,
            return_all_ticks=self.use_recurrence,
        )
        slot_to_token = out["slot_to_token"]
        assert isinstance(slot_to_token, torch.Tensor)
        mapped_targets = map_tokens_to_episodic_targets(
            input_ids, slot_to_token, num_struct_tokens=self.num_struct_tokens
        )
        if self.use_recurrence:
            all_logits = out["all_logits"]
            assert isinstance(all_logits, list)
            return _deep_supervision_loss(all_logits, mapped_targets, prompt_lens)
        logits = out["logits"]
        assert isinstance(logits, torch.Tensor)
        return _causal_target_ce_loss(logits, mapped_targets, prompt_lens)

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 24,
        n_ticks: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressively decode while keeping episodic slots and prompt_lens fixed."""
        bsz, prompt_len = prompt_ids.shape
        prompt_lens = torch.full((bsz,), prompt_len, dtype=torch.long, device=prompt_ids.device)
        slot_state = build_episodic_slots(
            prompt_ids,
            prompt_lens,
            max_slots=self.max_slots,
            permute_slots=False,
            num_struct_tokens=self.num_struct_tokens,
        )
        slot_to_token, _ = slot_state

        cur = prompt_ids
        finished = torch.zeros(bsz, dtype=torch.bool, device=cur.device)
        for _ in range(max_new_tokens):
            out = self.forward(
                cur,
                prompt_lens=prompt_lens,
                n_ticks=n_ticks,
                slot_state=slot_state,
            )
            logits = out["logits"]
            assert isinstance(logits, torch.Tensor)
            pred_idx = logits[:, -1, :].argmax(dim=-1)  # in [0 .. num_struct_tokens + S_max - 1]
            is_struct = pred_idx < self.num_struct_tokens
            safe_slot = torch.clamp(pred_idx - self.num_struct_tokens, min=0, max=self.max_slots - 1)
            deref_tok = slot_to_token.gather(1, safe_slot.unsqueeze(1)).squeeze(1)
            next_tok = torch.where(is_struct, pred_idx, deref_tok)
            next_tok = torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok)
            cur = torch.cat([cur, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == EOS_ID)
            if finished.all():
                break
        return cur[:, prompt_len:]


class FactorizedSinglePass(CorticalLimbicBase):
    """Brain factorization (Dentate-Hippocampal + PFC + Pointer) with T=1 single pass."""

    name = "FactorizedSinglePass"

    def __init__(
        self,
        vocab_capacity: int = 1024,
        max_seq_len: int = 256,
        max_slots: int = 64,
        d_hippo: int = 128,
        d_model: int = 192,
        n_heads: int = 6,
        d_ff: int = 768,
        n_pfc: int = 16,
        n_cortical_layers: int = 2,
        num_struct_tokens: int = NUM_STRUCT_TOKENS,
    ) -> None:
        super().__init__(
            vocab_capacity=vocab_capacity,
            max_seq_len=max_seq_len,
            max_slots=max_slots,
            d_hippo=d_hippo,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_pfc=n_pfc,
            n_cortical_layers=n_cortical_layers,
            use_recurrence=False,
            default_ticks=1,
            num_struct_tokens=num_struct_tokens,
        )


class BrainCore(CorticalLimbicBase):
    """Cortical-Limbic Reasoning Core (CLRC): factorization + gated recurrent cortical loop."""

    name = "BrainCore"

    def __init__(
        self,
        vocab_capacity: int = 1024,
        max_seq_len: int = 256,
        max_slots: int = 64,
        d_hippo: int = 128,
        d_model: int = 192,
        n_heads: int = 6,
        d_ff: int = 768,
        n_pfc: int = 16,
        n_cortical_layers: int = 2,
        default_ticks: int = 6,
        num_struct_tokens: int = NUM_STRUCT_TOKENS,
    ) -> None:
        super().__init__(
            vocab_capacity=vocab_capacity,
            max_seq_len=max_seq_len,
            max_slots=max_slots,
            d_hippo=d_hippo,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_pfc=n_pfc,
            n_cortical_layers=n_cortical_layers,
            use_recurrence=True,
            default_ticks=default_ticks,
            num_struct_tokens=num_struct_tokens,
        )


# ---- Shared loss utilities ----


def _causal_target_ce_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    prompt_lens: torch.Tensor,
) -> torch.Tensor:
    """Compute cross-entropy strictly over answer tokens (positions >= prompt_len, ignoring PAD).

    Logit at position i predicts token at position i + 1, so we score positions
    where ``target_pos >= prompt_len`` and ``target_tok != PAD_ID``.
    """
    bsz, seq_len, vocab_dim = logits.shape
    pred_logits = logits[:, :-1, :].contiguous()
    gold_next = target_ids[:, 1:].contiguous()
    next_pos = torch.arange(1, seq_len, device=logits.device).unsqueeze(0)
    loss_mask = (next_pos >= prompt_lens.unsqueeze(1)) & (gold_next != PAD_ID)
    masked_targets = torch.where(loss_mask, gold_next, torch.full_like(gold_next, -100))
    return F.cross_entropy(pred_logits.view(-1, vocab_dim), masked_targets.view(-1), ignore_index=-100)


def _deep_supervision_loss(
    all_logits: List[torch.Tensor],
    target_ids: torch.Tensor,
    prompt_lens: torch.Tensor,
) -> torch.Tensor:
    """Deep supervision: 0.75 * final tick loss + 0.25 * mean earlier tick losses."""
    if len(all_logits) == 1:
        return _causal_target_ce_loss(all_logits[0], target_ids, prompt_lens)
    final_loss = _causal_target_ce_loss(all_logits[-1], target_ids, prompt_lens)
    early_losses = [_causal_target_ce_loss(lg, target_ids, prompt_lens) for lg in all_logits[:-1]]
    return 0.75 * final_loss + 0.25 * (sum(early_losses) / len(early_losses))


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def generate_greedy_batch(
    model: nn.Module,
    prompt_list: List[List[int]],
    max_new_tokens: int = 24,
    n_ticks: Optional[int] = None,
) -> List[List[int]]:
    """Right-padded cursor-indexed greedy decoding preserving exact pos_emb and causality."""
    if not prompt_list:
        return []
    device = next(model.parameters()).device
    bsz = len(prompt_list)
    prompt_lens_list = [len(p) for p in prompt_list]
    max_p = max(prompt_lens_list)

    buf = torch.full((bsz, max_p + max_new_tokens), PAD_ID, dtype=torch.long, device=device)
    for b, p in enumerate(prompt_list):
        buf[b, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)

    prompt_lens = torch.tensor(prompt_lens_list, dtype=torch.long, device=device)
    cur_lens = prompt_lens.clone()
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    batch_arange = torch.arange(bsz, device=device)

    is_cortical = isinstance(model, CorticalLimbicBase)
    slot_state = (
        build_episodic_slots(
            buf[:, :max_p],
            prompt_lens,
            max_slots=model.max_slots,
            permute_slots=False,
            num_struct_tokens=model.num_struct_tokens,
        )
        if is_cortical
        else None
    )

    for _ in range(max_new_tokens):
        active_len = int(cur_lens.max().item())
        cur_slice = buf[:, :active_len]
        if is_cortical:
            assert isinstance(model, CorticalLimbicBase)
            out = model(
                cur_slice,
                prompt_lens=prompt_lens,
                n_ticks=n_ticks,
                slot_state=slot_state,
            )
            slot_to_token = slot_state[0]
        else:
            out = model(cur_slice, prompt_lens=prompt_lens, n_ticks=n_ticks)
            slot_to_token = None

        logits = out["logits"]
        assert isinstance(logits, torch.Tensor)
        last_pos = cur_lens - 1
        pred_idx = logits[batch_arange, last_pos, :].argmax(dim=-1)

        if is_cortical:
            assert slot_to_token is not None and isinstance(model, CorticalLimbicBase)
            is_struct = pred_idx < model.num_struct_tokens
            safe_slot = torch.clamp(pred_idx - model.num_struct_tokens, min=0, max=model.max_slots - 1)
            deref = slot_to_token.gather(1, safe_slot.unsqueeze(1)).squeeze(1)
            next_tok = torch.where(is_struct, pred_idx, deref)
        else:
            next_tok = pred_idx

        active_mask = ~finished
        write_b = batch_arange[active_mask]
        write_pos = cur_lens[active_mask]
        buf[write_b, write_pos] = next_tok[active_mask]
        cur_lens = cur_lens + active_mask.long()
        finished = finished | (next_tok == EOS_ID)
        if finished.all():
            break

    results: List[List[int]] = []
    cur_lens_cpu = cur_lens.tolist()
    buf_cpu = buf.tolist()
    for b in range(bsz):
        results.append(buf_cpu[b][prompt_lens_list[b] : cur_lens_cpu[b]])
    return results
