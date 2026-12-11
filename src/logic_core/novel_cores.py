"""Novel non-LLM Structure-Content Reasoning Cores (v3 Research Sprint).

All architectures maintain zero trainable open-world symbol embeddings, exact
bijective symbol-renaming equivariance via frozen Dentate-Hippocampal Hopfield
binding, and strict prompt-target causality:

1. RoPEHopfieldCore (H1): Replaces global pos_emb with sequence-only RoPE,
   adds learnable per-head Hopfield Same-Entity Attention Bias connecting
   identical symbols at arbitrary distance, and uses progressive late-tick
   supervision over random T_train in {4, 5, 6}.
2. BipartiteEntityCore (H2 / BEC): Bidirectional RoPE prompt reader + explicit
   Dynamic Entity Registers E and Control Registers C interacting over T ticks
   (Token->Entity Gather -> Latent Relational Settling -> Entity->Token RoPE
   Broadcast) + Compressed-Bottleneck Causal Target Decoder.
3. NeuralStateMachineCore (H3 / NSMC): Position-free linear-time O(K*(M+S))
   abstract interpreter that loads DOCS contracts directly into E^(0)/C^(0),
   steps clause-by-clause through FUNC updates into E and C, settles [C; E],
   and decodes via the same Compressed-Bottleneck Causal Target Decoder.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from logic_core.dsl import EOS_ID, NUM_STRUCT_TOKENS, PAD_ID
from logic_core.models import (
    RMSNorm,
    SinusoidalStepEmbedding,
    TransformerBlock,
    _causal_target_ce_loss,
    build_episodic_slots,
    build_pfc_causal_mask,
    map_tokens_to_episodic_targets,
)


# ---- Shared Hopfield, RoPE & Compressed Target Decoder Utilities ----


def _make_qr_role_basis(d_model: int, max_slots: int, seed: int = 13371337) -> torch.Tensor:
    if max_slots > d_model:
        raise ValueError(f"max_slots={max_slots} must not exceed d_model={d_model}")
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn((d_model, max_slots), generator=g, dtype=torch.float32))
    return q.t().contiguous() * 0.4


def _make_sensory_codebook(vocab_capacity: int, d_hippo: int, seed: int = 424242) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    phi = torch.randn((vocab_capacity, d_hippo), generator=g, dtype=torch.float32)
    return F.normalize(phi, p=2, dim=-1)


def _compute_rope_tables(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, dtype=torch.float32, device=device) / float(max(half, 1)))
    )
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)  # (L, head_dim // 2)
    cos = torch.cos(freqs).to(dtype).view(1, 1, seq_len, half)
    sin = torch.sin(freqs).to(dtype).view(1, 1, seq_len, half)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to (B, H, L, head_dim); head_dim must be even."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack([out1, out2], dim=-1).flatten(-2)


def _compute_hopfield_alpha(
    input_ids: torch.Tensor,
    slot_to_token: torch.Tensor,
    slot_mask: torch.Tensor,
    sensory_codebook: torch.Tensor,
    hopfield_beta: float,
    num_struct_tokens: int,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sharp float32 Hopfield retrieval; returns zero vectors on structural & invalid tokens."""
    safe_slot_tok = torch.where(slot_mask, slot_to_token, torch.zeros_like(slot_to_token))
    k_hippo = F.embedding(safe_slot_tok, sensory_codebook)  # (B, S_max, d_hippo)
    q_hippo = F.embedding(input_ids, sensory_codebook)      # (B, ..., d_hippo)

    # Flatten arbitrary middle dims into (B, N, d_hippo)
    lead_shape = input_ids.shape
    q_flat = q_hippo.view(lead_shape[0], -1, q_hippo.shape[-1])
    sim = torch.bmm(q_flat.float(), k_hippo.float().transpose(1, 2)) * hopfield_beta
    sim = sim.masked_fill(~slot_mask.unsqueeze(1), -1e9)
    alpha = F.softmax(sim, dim=-1).view(*lead_shape, slot_mask.shape[1])

    is_open = (input_ids >= num_struct_tokens) & (input_ids != PAD_ID)
    if valid_mask is not None:
        is_open = is_open & valid_mask
    return torch.where(is_open.unsqueeze(-1), alpha, torch.zeros_like(alpha))


class RoPEMultiHeadAttention(nn.Module):
    """MHA applying RoPE only to sequence tokens after n_prefix unrotated slots."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_prefix: int,
        use_entity_bias: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0 or (d_model // n_heads) % 2 != 0:
            raise ValueError(f"d_model={d_model}, n_heads={n_heads} must give even head_dim")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_prefix = n_prefix
        self.dropout = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.entity_bias_gamma = (
            nn.Parameter(torch.full((n_heads,), 0.5)) if use_entity_bias else None
        )

    def forward(
        self,
        x: torch.Tensor,
        bool_mask: torch.Tensor,
        same_ent_sim: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, total_len, _ = x.shape
        qkv = self.qkv_proj(x).view(bsz, total_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, M+L, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        seq_len = total_len - self.n_prefix
        if seq_len > 0:
            cos, sin = _compute_rope_tables(seq_len, self.head_dim, x.device, q.dtype)
            if self.n_prefix > 0:
                q = torch.cat([q[:, :, : self.n_prefix], _apply_rope(q[:, :, self.n_prefix :], cos, sin)], dim=2)
                k = torch.cat([k[:, :, : self.n_prefix], _apply_rope(k[:, :, self.n_prefix :], cos, sin)], dim=2)
            else:
                q = _apply_rope(q, cos, sin)
                k = _apply_rope(k, cos, sin)

        mask_b = bool_mask.unsqueeze(1) if bool_mask.dim() == 3 else bool_mask
        if self.entity_bias_gamma is not None and same_ent_sim is not None and seq_len > 0:
            bias = torch.zeros((bsz, self.n_heads, total_len, total_len), dtype=q.dtype, device=x.device)
            ent_b = self.entity_bias_gamma.view(1, self.n_heads, 1, 1).to(q.dtype) * same_ent_sim.unsqueeze(1).to(q.dtype)
            bias[:, :, self.n_prefix :, self.n_prefix :] = ent_b
            neg_inf = torch.tensor(float("-inf"), dtype=q.dtype, device=x.device)
            attn_mask = torch.where(mask_b, bias, neg_inf)
        else:
            attn_mask = mask_b

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0, is_causal=False
        )
        out = out.transpose(1, 2).contiguous().view(bsz, total_len, self.d_model)
        return self.out_proj(out)


class RoPETransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with prefix-exempt RoPE and optional entity bias."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_prefix: int,
        use_entity_bias: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = RoPEMultiHeadAttention(
            d_model, n_heads, n_prefix=n_prefix, use_entity_bias=use_entity_bias
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.GELU(),
            nn.Linear(d_ff, d_model, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        bool_mask: torch.Tensor,
        same_ent_sim: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), bool_mask, same_ent_sim=same_ent_sim)
        x = x + self.mlp(self.norm2(x))
        return x


class CrossAttention(nn.Module):
    """Multi-head cross-attention Q(x) -> KV(mem)."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, q_in: torch.Tensor, mem: torch.Tensor, kv_mask: torch.Tensor) -> torch.Tensor:
        bsz, lq, _ = q_in.shape
        lm = mem.shape[1]
        q = self.q_proj(q_in).view(bsz, lq, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(mem).view(bsz, lm, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if kv_mask.dim() == 2:
            mask = kv_mask.unsqueeze(1).unsqueeze(2)
        elif kv_mask.dim() == 3:
            mask = kv_mask.unsqueeze(1)
        else:
            mask = kv_mask
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        return self.out_proj(out.transpose(1, 2).contiguous().view(bsz, lq, self.d_model))


class CrossDecoderBlock(nn.Module):
    """Causal self-attention + cross-attention onto latent memory + FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = RoPEMultiHeadAttention(d_model, n_heads, n_prefix=0, use_entity_bias=False)
        self.norm2 = RMSNorm(d_model)
        self.cross_attn = CrossAttention(d_model, n_heads)
        self.norm3 = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.GELU(),
            nn.Linear(d_ff, d_model, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        self_mask: torch.Tensor,
        mem: torch.Tensor,
        mem_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), self_mask)
        x = x + self.cross_attn(self.norm2(x), mem, mem_mask)
        x = x + self.mlp(self.norm3(x))
        return x


class CompressedEntityDecoder(nn.Module):
    """Causal target decoder cross-attending exclusively to compressed [C_final ; E_final]."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        num_struct_tokens: int,
        max_slots: int,
        hopfield_beta: float,
        max_target_len: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_struct_tokens = num_struct_tokens
        self.max_slots = max_slots
        self.hopfield_beta = hopfield_beta
        self.max_target_len = max_target_len

        self.dec_pos_emb = nn.Embedding(max_target_len, d_model)
        nn.init.normal_(self.dec_pos_emb.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [CrossDecoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.out_norm = RMSNorm(d_model)
        self.struct_head = nn.Linear(d_model, num_struct_tokens, bias=False)
        self.ptr_proj = nn.Linear(d_model, d_model, bias=False)
        self.ptr_bias_head = nn.Linear(d_model, 1, bias=True)
        self.ent_key_norm = RMSNorm(d_model)
        self.ent_key_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        ctrl_states: torch.Tensor,
        ent_states: torch.Tensor,
        slot_to_token: torch.Tensor,
        slot_mask: torch.Tensor,
        sensory_codebook: torch.Tensor,
        struct_emb: nn.Embedding,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        # Target decoding starts at prompt_lens[b] - 1 (the '=>' delimiter)
        dec_starts = (prompt_lens - 1).clamp(min=0)
        dec_lens = (seq_len - dec_starts).clamp(min=1)
        max_dec = min(int(dec_lens.max().item()), self.max_target_len)

        rel_pos = torch.arange(max_dec, device=device).unsqueeze(0)
        gather_idx = dec_starts.unsqueeze(1) + rel_pos
        valid_dec = gather_idx < seq_len
        safe_idx = torch.clamp(gather_idx, max=seq_len - 1)
        dec_ids = torch.where(valid_dec, input_ids.gather(1, safe_idx), torch.full_like(safe_idx, PAD_ID))

        is_struct = dec_ids < self.num_struct_tokens
        safe_struct = torch.where(is_struct, dec_ids, torch.zeros_like(dec_ids))
        struct_vecs = struct_emb(safe_struct)

        alpha_dec = _compute_hopfield_alpha(
            dec_ids,
            slot_to_token,
            slot_mask,
            sensory_codebook,
            self.hopfield_beta,
            self.num_struct_tokens,
            valid_mask=valid_dec & (dec_ids != PAD_ID),
        ).to(struct_vecs.dtype)
        ent_vecs = torch.bmm(alpha_dec, ent_states.to(struct_vecs.dtype))
        x = torch.where(is_struct.unsqueeze(-1), struct_vecs, ent_vecs)
        x = x + self.dec_pos_emb(rel_pos).to(x.dtype)

        causal = torch.tril(torch.ones((max_dec, max_dec), dtype=torch.bool, device=device))
        not_pad = (dec_ids != PAD_ID).unsqueeze(1).unsqueeze(2)
        eye = torch.eye(max_dec, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(1)
        self_mask = (causal.unsqueeze(0).unsqueeze(1) & not_pad) | eye

        mem = torch.cat([ctrl_states.to(x.dtype), ent_states.to(x.dtype)], dim=1)
        ctrl_ok = torch.ones((bsz, ctrl_states.shape[1]), dtype=torch.bool, device=device)
        mem_mask = torch.cat([ctrl_ok, slot_mask], dim=1)

        for blk in self.blocks:
            x = blk(x, self_mask, mem, mem_mask)

        h_norm = self.out_norm(x)
        struct_logits = self.struct_head(h_norm)
        q_ptr = self.ptr_proj(h_norm)
        k_ent = self.ent_key_proj(self.ent_key_norm(ent_states.to(h_norm.dtype)))
        ptr_logits = torch.matmul(q_ptr, k_ent.transpose(1, 2)) / math.sqrt(self.d_model)
        ptr_logits = ptr_logits + self.ptr_bias_head(h_norm)
        ptr_logits = ptr_logits.masked_fill(~slot_mask.unsqueeze(1), -1e9)
        dec_logits = torch.cat([struct_logits, ptr_logits], dim=-1)  # (B, max_dec, V_out)

        # Scatter dec_logits strictly into positions >= prompt_lens - 1 (zero elsewhere; no causal leak)
        full_logits = torch.zeros(
            (bsz, seq_len, dec_logits.shape[-1]), dtype=dec_logits.dtype, device=device
        )
        b_idx = torch.arange(bsz, device=device).unsqueeze(1).expand_as(safe_idx)
        mask_flat = valid_dec
        full_logits[b_idx[mask_flat], safe_idx[mask_flat]] = dec_logits[mask_flat]
        return full_logits


# ---- Model H1: RoPEHopfieldCore ----


class RoPEHopfieldCore(nn.Module):
    """BrainCore upgrade (H1): Sequence-only RoPE + Hopfield Same-Entity Bias + late-tick supervision."""

    name = "RoPEHopfieldCore"

    def __init__(
        self,
        vocab_capacity: int = 1024,
        max_slots: int = 64,
        d_hippo: int = 128,
        d_model: int = 192,
        n_heads: int = 6,
        d_ff: int = 768,
        n_pfc: int = 16,
        n_cortical_layers: int = 2,
        hopfield_beta: float = 40.0,
        default_ticks: int = 6,
        train_ticks: Tuple[int, ...] = (4, 5, 6),
        num_struct_tokens: int = NUM_STRUCT_TOKENS,
    ) -> None:
        super().__init__()
        self.vocab_capacity = vocab_capacity
        self.max_slots = max_slots
        self.d_hippo = d_hippo
        self.d_model = d_model
        self.n_pfc = n_pfc
        self.hopfield_beta = hopfield_beta
        self.default_ticks = default_ticks
        self.train_ticks = train_ticks
        self.num_struct_tokens = num_struct_tokens

        self.register_buffer(
            "sensory_codebook", _make_sensory_codebook(vocab_capacity, d_hippo), persistent=True
        )
        self.register_buffer("role_basis", _make_qr_role_basis(d_model, max_slots), persistent=True)

        self.struct_emb = nn.Embedding(num_struct_tokens, d_model)
        self.role_type_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pfc_init = nn.Parameter(torch.randn(1, n_pfc, d_model) * 0.02)
        nn.init.normal_(self.struct_emb.weight, std=0.02)

        self.prelude = RoPETransformerBlock(
            d_model, n_heads, d_ff, n_prefix=n_pfc, use_entity_bias=True
        )
        self.cortical_blocks = nn.ModuleList(
            [
                RoPETransformerBlock(d_model, n_heads, d_ff, n_prefix=n_pfc, use_entity_bias=True)
                for _ in range(n_cortical_layers)
            ]
        )
        self.anchor_proj = nn.Linear(2 * d_model, d_model, bias=False)
        with torch.no_grad():
            eye = torch.eye(d_model, dtype=self.anchor_proj.weight.dtype)
            self.anchor_proj.weight.copy_(torch.cat([0.5 * eye, 0.5 * eye], dim=1))
        self.step_emb = SinusoidalStepEmbedding(d_model)
        self.bg_gate_proj = nn.Linear(2 * d_model, d_model, bias=True)
        nn.init.constant_(self.bg_gate_proj.bias, 0.0)

        self.coda_norm = RMSNorm(d_model)
        self.struct_head = nn.Linear(d_model, num_struct_tokens, bias=False)
        self.ptr_proj = nn.Linear(d_model, d_model, bias=False)
        self.ptr_bias_head = nn.Linear(d_model, 1, bias=True)
        self.role_key_norm = RMSNorm(d_model)

    def _decode_logits(self, h_seq: torch.Tensor, slot_mask: torch.Tensor) -> torch.Tensor:
        h_norm = self.coda_norm(h_seq)
        struct_logits = self.struct_head(h_norm)
        q_ptr = self.ptr_proj(h_norm)
        k_roles = self.role_key_norm(self.role_basis.to(h_norm.dtype))
        ptr_logits = torch.matmul(q_ptr, k_roles.t()) / math.sqrt(self.d_model)
        ptr_logits = ptr_logits + self.ptr_bias_head(h_norm)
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
        bsz, _ = input_ids.shape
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

        is_struct = input_ids < self.num_struct_tokens
        safe_struct = torch.where(is_struct, input_ids, torch.zeros_like(input_ids))
        struct_vecs = self.struct_emb(safe_struct)

        alpha_open = _compute_hopfield_alpha(
            input_ids,
            slot_to_token,
            slot_mask,
            self.sensory_codebook,
            self.hopfield_beta,
            self.num_struct_tokens,
        )
        same_ent_sim = torch.bmm(alpha_open.float(), alpha_open.float().transpose(1, 2))

        role_vecs = torch.matmul(alpha_open.to(struct_vecs.dtype), self.role_basis.to(struct_vecs.dtype))
        role_vecs = role_vecs + self.role_type_emb.to(struct_vecs.dtype)
        seq_init = torch.where(is_struct.unsqueeze(-1), struct_vecs, role_vecs)

        pfc_init = self.pfc_init.expand(bsz, -1, -1).to(seq_init.dtype)
        h_raw = torch.cat([pfc_init, seq_init], dim=1)
        mask = build_pfc_causal_mask(input_ids, prompt_lens, self.n_pfc)
        h_init = self.prelude(h_raw, mask, same_ent_sim=same_ent_sim)

        ticks = n_ticks or self.default_ticks
        h = h_init
        all_logits: List[torch.Tensor] = []
        for t in range(1, ticks + 1):
            step_vec = self.step_emb(t, h.dtype).view(1, 1, -1)
            h_cand = self.anchor_proj(torch.cat([h, h_init], dim=-1)) + step_vec
            for block in self.cortical_blocks:
                h_cand = block(h_cand, mask, same_ent_sim=same_ent_sim)
            gate = torch.sigmoid(self.bg_gate_proj(torch.cat([h, h_cand], dim=-1)))
            h = (1.0 - gate) * h + gate * h_cand
            if return_all_ticks and t >= max(1, ticks - 1):
                all_logits.append(self._decode_logits(h[:, self.n_pfc :, :], slot_mask))
            elif not return_all_ticks and t == ticks:
                all_logits.append(self._decode_logits(h[:, self.n_pfc :, :], slot_mask))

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
        ticks = n_ticks
        if ticks is None:
            ticks = random.choice(self.train_ticks) if self.training else self.default_ticks
        out = self.forward(
            input_ids, prompt_lens=prompt_lens, n_ticks=ticks, return_all_ticks=True
        )
        slot_to_token = out["slot_to_token"]
        assert isinstance(slot_to_token, torch.Tensor)
        mapped = map_tokens_to_episodic_targets(
            input_ids, slot_to_token, num_struct_tokens=self.num_struct_tokens
        )
        all_logits = out["all_logits"]
        assert isinstance(all_logits, list)
        if len(all_logits) == 1:
            return _causal_target_ce_loss(all_logits[0], mapped, prompt_lens)
        l_final = _causal_target_ce_loss(all_logits[-1], mapped, prompt_lens)
        l_prev = _causal_target_ce_loss(all_logits[-2], mapped, prompt_lens)
        return 0.85 * l_final + 0.15 * l_prev

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 8,
        n_ticks: Optional[int] = None,
    ) -> torch.Tensor:
        return _single_greedy_episodic(self, prompt_ids, max_new_tokens=max_new_tokens, n_ticks=n_ticks)


# ---- Model H2: BipartiteEntityCore (BEC) ----


class BipartiteEntityCore(nn.Module):
    """Bidirectional RoPE prompt encoder + explicit Dynamic Entity/Control Registers (H2)."""

    name = "BipartiteEntityCore"

    def __init__(
        self,
        vocab_capacity: int = 1024,
        max_slots: int = 64,
        d_hippo: int = 128,
        d_model: int = 176,
        n_heads: int = 4,
        d_ff: int = 448,
        dec_d_ff: int = 288,
        n_ctrl: int = 8,
        hopfield_beta: float = 40.0,
        default_ticks: int = 4,
        num_struct_tokens: int = NUM_STRUCT_TOKENS,
        max_target_len: int = 32,
    ) -> None:
        super().__init__()
        self.vocab_capacity = vocab_capacity
        self.max_slots = max_slots
        self.d_hippo = d_hippo
        self.d_model = d_model
        self.n_ctrl = n_ctrl
        self.hopfield_beta = hopfield_beta
        self.default_ticks = default_ticks
        self.num_struct_tokens = num_struct_tokens

        self.register_buffer(
            "sensory_codebook", _make_sensory_codebook(vocab_capacity, d_hippo), persistent=True
        )
        self.register_buffer("role_basis", _make_qr_role_basis(d_model, max_slots), persistent=True)

        self.struct_emb = nn.Embedding(num_struct_tokens, d_model)
        self.entity_init = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.ctrl_init = nn.Parameter(torch.randn(1, n_ctrl, d_model) * 0.02)
        nn.init.normal_(self.struct_emb.weight, std=0.02)

        # Phase A: Token -> Entity Gather
        self.gather_norm_e = RMSNorm(d_model)
        self.gather_norm_x = RMSNorm(d_model)
        self.gather_attn = CrossAttention(d_model, n_heads)
        self.bg_gate_e = nn.Linear(2 * d_model, d_model, bias=True)
        nn.init.constant_(self.bg_gate_e.bias, 0.0)

        # Phase B: Token-Free Latent Relational Settling over [C ; E]
        self.step_emb = SinusoidalStepEmbedding(d_model)
        self.rel_block = TransformerBlock(d_model, n_heads, d_ff)
        self.bg_gate_rel = nn.Linear(2 * d_model, d_model, bias=True)
        nn.init.constant_(self.bg_gate_rel.bias, 0.0)

        # Phase C: Entity -> Token Broadcast + Bidirectional RoPE Prompt Block
        self.broadcast_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope_prompt_block = RoPETransformerBlock(
            d_model, n_heads, d_ff, n_prefix=n_ctrl, use_entity_bias=False
        )

        self.decoder = CompressedEntityDecoder(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=dec_d_ff,
            n_layers=2,
            num_struct_tokens=num_struct_tokens,
            max_slots=max_slots,
            hopfield_beta=hopfield_beta,
            max_target_len=max_target_len,
        )

    def encode_memory(
        self,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        n_ticks: Optional[int] = None,
        slot_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run bidirectional RoPE + T-tick CPU-RAM entity loop strictly on prompt tokens."""
        bsz, _ = input_ids.shape
        device = input_ids.device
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

        max_p = max(1, int(prompt_lens.max().item()))
        p_ids = input_ids[:, :max_p]
        p_pos = torch.arange(max_p, device=device).unsqueeze(0)
        is_p = (p_pos < prompt_lens.unsqueeze(1)) & (p_ids != PAD_ID)
        is_struct_p = p_ids < self.num_struct_tokens

        alpha_open = _compute_hopfield_alpha(
            p_ids,
            slot_to_token,
            slot_mask,
            self.sensory_codebook,
            self.hopfield_beta,
            self.num_struct_tokens,
            valid_mask=is_p,
        )

        # Orthogonal initial entity registers + control registers
        e_init = self.entity_init.expand(bsz, self.max_slots, -1) + self.role_basis.unsqueeze(0).to(
            self.entity_init.dtype
        )
        ctrl = self.ctrl_init.expand(bsz, -1, -1)
        struct_vecs = self.struct_emb(torch.where(is_struct_p, p_ids, torch.zeros_like(p_ids)))
        ent_tok_vecs = torch.matmul(alpha_open.to(struct_vecs.dtype), e_init.to(struct_vecs.dtype))
        h_p = torch.where(is_struct_p.unsqueeze(-1), struct_vecs, ent_tok_vecs)

        # Bidirectional prompt mask over [C ; H_p]
        total_p = self.n_ctrl + max_p
        ctrl_ok = torch.ones((bsz, self.n_ctrl), dtype=torch.bool, device=device)
        valid_pe = torch.cat([ctrl_ok, is_p], dim=1)  # (B, C + L_p)
        p_eye = torch.eye(total_p, dtype=torch.bool, device=device).unsqueeze(0)
        prompt_mask = (valid_pe.unsqueeze(2) & valid_pe.unsqueeze(1)) | p_eye

        # Latent relational mask over [C ; E]
        valid_ce = torch.cat([ctrl_ok, slot_mask], dim=1)  # (B, C + S_max)
        ce_len = valid_ce.shape[1]
        ce_eye = torch.eye(ce_len, dtype=torch.bool, device=device).unsqueeze(0)
        rel_mask = (valid_ce.unsqueeze(2) & valid_ce.unsqueeze(1)) | ce_eye

        # Pre-pass: bidirectional RoPE over [C ; H_p] so every prompt symbol sees its full clause
        ch0 = self.rope_prompt_block(torch.cat([ctrl.to(h_p.dtype), h_p], dim=1), prompt_mask)
        ctrl = ch0[:, : self.n_ctrl]
        h_p = ch0[:, self.n_ctrl :]

        # Gather mask: entity k attends strictly to C and prompt tokens bound to slot k
        gather_tok_mask = (alpha_open.transpose(1, 2) > 0.5) & is_p.unsqueeze(1)  # (B, S_max, L_p)
        gather_ctrl_mask = torch.ones((bsz, self.max_slots, self.n_ctrl), dtype=torch.bool, device=device)
        gather_mask = torch.cat([gather_ctrl_mask, gather_tok_mask], dim=2)  # (B, S_max, C + L_p)

        ent = e_init.to(h_p.dtype)
        ticks = n_ticks or self.default_ticks
        for t in range(1, ticks + 1):
            # Phase A: Token -> Entity Gather
            ch_cur = torch.cat([ctrl.to(h_p.dtype), h_p], dim=1)
            e_msg = self.gather_attn(self.gather_norm_e(ent), self.gather_norm_x(ch_cur), gather_mask)
            e_cand = ent + e_msg
            g_e = torch.sigmoid(self.bg_gate_e(torch.cat([ent, e_cand], dim=-1)))
            ent = (1.0 - g_e) * ent + g_e * e_cand

            # Phase B: Token-Free Latent Relational Settling
            ce_in = torch.cat([ctrl.to(ent.dtype), ent], dim=1)
            step_vec = self.step_emb(t, ce_in.dtype).view(1, 1, -1)
            ce_cand = self.rel_block(ce_in + step_vec, rel_mask)
            g_rel = torch.sigmoid(self.bg_gate_rel(torch.cat([ce_in, ce_cand], dim=-1)))
            ce_next = (1.0 - g_rel) * ce_in + g_rel * ce_cand
            ctrl = ce_next[:, : self.n_ctrl]
            ent = ce_next[:, self.n_ctrl :]

            # Phase C: Entity -> Token Broadcast + RoPE Update
            if t < ticks:
                bcast = self.broadcast_proj(torch.bmm(alpha_open.to(ent.dtype), ent))
                h_p = h_p + torch.where(is_open_or_zero(is_struct_p, is_p).unsqueeze(-1), bcast, torch.zeros_like(bcast))
                ch_next = self.rope_prompt_block(torch.cat([ctrl, h_p], dim=1), prompt_mask)
                ctrl = ch_next[:, : self.n_ctrl]
                h_p = ch_next[:, self.n_ctrl :]

        return ctrl, ent, slot_to_token, slot_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        n_ticks: Optional[int] = None,
        return_all_ticks: bool = False,
        slot_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        del return_all_ticks
        ctrl, ent, slot_to_token, slot_mask = self.encode_memory(
            input_ids, prompt_lens=prompt_lens, n_ticks=n_ticks, slot_state=slot_state
        )
        logits = self.decoder(
            input_ids,
            prompt_lens=prompt_lens,
            ctrl_states=ctrl,
            ent_states=ent,
            slot_to_token=slot_to_token,
            slot_mask=slot_mask,
            sensory_codebook=self.sensory_codebook,
            struct_emb=self.struct_emb,
        )
        return {
            "logits": logits,
            "ctrl_states": ctrl,
            "ent_states": ent,
            "slot_to_token": slot_to_token,
            "slot_mask": slot_mask,
        }

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        n_ticks: Optional[int] = None,
    ) -> torch.Tensor:
        out = self.forward(input_ids, prompt_lens=prompt_lens, n_ticks=n_ticks)
        mapped = map_tokens_to_episodic_targets(
            input_ids, out["slot_to_token"], num_struct_tokens=self.num_struct_tokens
        )
        return _causal_target_ce_loss(out["logits"], mapped, prompt_lens)

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 8,
        n_ticks: Optional[int] = None,
    ) -> torch.Tensor:
        return _single_greedy_episodic(self, prompt_ids, max_new_tokens=max_new_tokens, n_ticks=n_ticks)


def is_open_or_zero(is_struct_p: torch.Tensor, is_p: torch.Tensor) -> torch.Tensor:
    return (~is_struct_p) & is_p


# ---- Model H3: NeuralStateMachineCore (NSMC) ----


def segment_prompt_clauses(
    input_ids_cpu: Sequence[Sequence[int]],
    prompt_lens_cpu: Sequence[int],
    docs_sep_id: int = 19,
    docs_delim_ids: Tuple[int, ...] = (43,),
    func_delim_ids: Tuple[int, ...] = (41, 42, 43, 44),
    skip_ids: Tuple[int, ...] = (1, 4, 45),
    max_clause_len: int = 10,
) -> Tuple[List[List[List[int]]], List[List[List[int]]]]:
    """Segment prompts into padded DOCS clauses and FUNC statements without global positions."""
    skip_set = set(skip_ids)
    docs_d_set = set(docs_delim_ids)
    func_d_set = set(func_delim_ids)

    all_docs: List[List[List[int]]] = []
    all_func: List[List[List[int]]] = []

    for toks, plen in zip(input_ids_cpu, prompt_lens_cpu):
        prompt = [int(t) for t in toks[: int(plen)] if int(t) != PAD_ID]
        if docs_sep_id in prompt:
            sep_idx = prompt.index(docs_sep_id)
            raw_docs = [t for t in prompt[:sep_idx] if t not in skip_set]
            raw_func = [t for t in prompt[sep_idx + 1 :] if t not in skip_set]
        else:
            raw_docs = []
            raw_func = [t for t in prompt if t not in skip_set]

        def chunk_seq(seq: List[int], delims: set[int]) -> List[List[int]]:
            clauses: List[List[int]] = []
            cur: List[int] = []
            for tid in seq:
                cur.append(tid)
                if tid in delims or len(cur) >= max_clause_len:
                    clauses.append(cur)
                    cur = []
            if cur:
                clauses.append(cur)
            return clauses

        d_clauses = chunk_seq(raw_docs, docs_d_set)
        f_clauses = chunk_seq(raw_func, func_d_set)
        if not f_clauses:
            f_clauses = [[EOS_ID]]
        all_docs.append(d_clauses)
        all_func.append(f_clauses)

    return all_docs, all_func


def _pack_clauses(
    clauses_per_ex: List[List[List[int]]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(clauses_per_ex)
    max_k = max(1, max(len(c) for c in clauses_per_ex))
    max_w = max(1, max((len(s) for c in clauses_per_ex for s in c), default=1))
    t_ids = torch.full((bsz, max_k, max_w), PAD_ID, dtype=torch.long)
    tok_mask = torch.zeros((bsz, max_k, max_w), dtype=torch.bool)
    clause_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
    for b, clauses in enumerate(clauses_per_ex):
        for s, cl in enumerate(clauses):
            clause_mask[b, s] = True
            t_ids[b, s, : len(cl)] = torch.tensor(cl, dtype=torch.long)
            tok_mask[b, s, : len(cl)] = True
    return t_ids.to(device), tok_mask.to(device), clause_mask.to(device)


class NeuralStateMachineCore(nn.Module):
    """Position-free Neural Abstract Interpreter (H3): DOCS loader + statement execution loop."""

    name = "NeuralStateMachineCore"

    def __init__(
        self,
        vocab_capacity: int = 1024,
        max_slots: int = 64,
        d_hippo: int = 128,
        d_model: int = 160,
        n_heads: int = 4,
        d_ff: int = 320,
        dec_d_ff: int = 224,
        n_ctrl: int = 8,
        hopfield_beta: float = 40.0,
        num_struct_tokens: int = NUM_STRUCT_TOKENS,
        docs_sep_id: int = 19,
        docs_delim_ids: Tuple[int, ...] = (43,),
        func_delim_ids: Tuple[int, ...] = (41, 42, 43, 44),
        skip_ids: Tuple[int, ...] = (1, 4, 45),
        max_clause_len: int = 12,
        max_target_len: int = 32,
        post_ticks: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_capacity = vocab_capacity
        self.max_slots = max_slots
        self.d_hippo = d_hippo
        self.d_model = d_model
        self.n_ctrl = n_ctrl
        self.hopfield_beta = hopfield_beta
        self.num_struct_tokens = num_struct_tokens
        self.docs_sep_id = docs_sep_id
        self.docs_delim_ids = docs_delim_ids
        self.func_delim_ids = func_delim_ids
        self.skip_ids = skip_ids
        self.max_clause_len = max_clause_len
        self.post_ticks = post_ticks

        self.register_buffer(
            "sensory_codebook", _make_sensory_codebook(vocab_capacity, d_hippo), persistent=True
        )
        self.register_buffer("role_basis", _make_qr_role_basis(d_model, max_slots), persistent=True)

        self.struct_emb = nn.Embedding(num_struct_tokens, d_model)
        self.clause_pos_emb = nn.Embedding(max_clause_len, d_model)
        self.entity_init = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.ctrl_init = nn.Parameter(torch.randn(1, n_ctrl, d_model) * 0.02)
        nn.init.normal_(self.struct_emb.weight, std=0.02)
        nn.init.normal_(self.clause_pos_emb.weight, std=0.02)

        # Phase 1: DOCS Contract Loader
        self.docs_clause_block = TransformerBlock(d_model, n_heads, d_ff)
        self.docs_ctrl_attn = CrossAttention(d_model, n_heads)
        self.docs_ctrl_norm = RMSNorm(d_model)
        self.doc_to_ent = nn.Linear(d_model, d_model, bias=False)
        self.docs_rel_block = TransformerBlock(d_model, n_heads, d_ff)

        # Phase 2: Statement-by-Statement Execution Loop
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

        # Phase 3: Post-Execution Relational Settling (weight-tied T ticks) + Causal Readout
        self.post_block = TransformerBlock(d_model, n_heads, d_ff)
        self.post_step_emb = SinusoidalStepEmbedding(d_model)

        self.decoder = CompressedEntityDecoder(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=dec_d_ff,
            n_layers=2,
            num_struct_tokens=num_struct_tokens,
            max_slots=max_slots,
            hopfield_beta=hopfield_beta,
            max_target_len=max_target_len,
        )

    def encode_memory(
        self,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        n_ticks: Optional[int] = None,
        slot_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, _ = input_ids.shape
        device = input_ids.device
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

        d_clauses, f_clauses = segment_prompt_clauses(
            input_ids.detach().cpu().tolist(),
            prompt_lens.detach().cpu().tolist(),
            docs_sep_id=self.docs_sep_id,
            docs_delim_ids=self.docs_delim_ids,
            func_delim_ids=self.func_delim_ids,
            skip_ids=self.skip_ids,
            max_clause_len=self.max_clause_len,
        )
        d_ids, d_tok_mask, d_cl_mask = _pack_clauses(d_clauses, device)  # (B, Kd, Wd)
        f_ids, f_tok_mask, f_cl_mask = _pack_clauses(f_clauses, device)  # (B, Kf, Wf)

        alpha_docs = _compute_hopfield_alpha(
            d_ids,
            slot_to_token,
            slot_mask,
            self.sensory_codebook,
            self.hopfield_beta,
            self.num_struct_tokens,
            valid_mask=d_tok_mask,
        )
        alpha_func = _compute_hopfield_alpha(
            f_ids,
            slot_to_token,
            slot_mask,
            self.sensory_codebook,
            self.hopfield_beta,
            self.num_struct_tokens,
            valid_mask=f_tok_mask,
        )

        # Phase 1: DOCS Contract Loader
        e_base = self.entity_init.expand(bsz, self.max_slots, -1) + self.role_basis.unsqueeze(0).to(
            self.entity_init.dtype
        )
        ctrl = self.ctrl_init.expand(bsz, -1, -1)

        _, kd, wd = d_ids.shape
        is_struct_d = d_ids < self.num_struct_tokens
        d_struct_v = self.struct_emb(torch.where(is_struct_d, d_ids, torch.zeros_like(d_ids)))
        d_ent_v = torch.matmul(alpha_docs.to(d_struct_v.dtype), e_base.unsqueeze(1).to(d_struct_v.dtype))
        d_pos = torch.arange(wd, device=device).view(1, 1, wd)
        d_tok = torch.where(is_struct_d.unsqueeze(-1), d_struct_v, d_ent_v) + self.clause_pos_emb(d_pos).to(d_struct_v.dtype)

        d_eye = torch.eye(wd, dtype=torch.bool, device=device).view(1, wd, wd)
        d_flat_mask = (d_tok_mask.view(bsz * kd, 1, wd) & d_tok_mask.view(bsz * kd, wd, 1)) | d_eye
        h_d = self.docs_clause_block(d_tok.view(bsz * kd, wd, self.d_model), d_flat_mask).view(
            bsz, kd, wd, self.d_model
        )

        # Pool doc clause token representations directly into bound Entity Registers E^(0)
        alpha_d_dt = alpha_docs.to(h_d.dtype)
        d_ent_hits = alpha_d_dt.sum(dim=(1, 2))  # (B, S_max)
        pooled_e = torch.einsum("bkws,bkwd->bsd", alpha_d_dt, h_d) / d_ent_hits.clamp(min=1.0).unsqueeze(-1)
        has_doc_ref = (d_ent_hits > 0.5) & slot_mask
        ent = e_base.to(h_d.dtype) + torch.where(
            has_doc_ref.unsqueeze(-1), self.doc_to_ent(pooled_e), torch.zeros_like(pooled_e)
        )

        # Pool doc clauses into summary tokens for initial C^(0) (prepend dummy zero key for empty DOCS safety)
        d_tok_f = d_tok_mask.to(h_d.dtype).unsqueeze(-1)
        doc_sums = (h_d * d_tok_f).sum(dim=2) / d_tok_f.sum(dim=2).clamp(min=1.0)  # (B, Kd, D)
        mem_c_d = torch.cat([ctrl.to(h_d.dtype), doc_sums], dim=1)
        c_d_mask = torch.cat(
            [torch.ones((bsz, self.n_ctrl), dtype=torch.bool, device=device), d_cl_mask], dim=1
        )
        ctrl = ctrl.to(h_d.dtype) + self.docs_ctrl_attn(self.docs_ctrl_norm(ctrl.to(h_d.dtype)), mem_c_d, c_d_mask)

        ctrl_ok = torch.ones((bsz, self.n_ctrl), dtype=torch.bool, device=device)
        valid_ce = torch.cat([ctrl_ok, slot_mask], dim=1)
        ce_eye = torch.eye(valid_ce.shape[1], dtype=torch.bool, device=device).unsqueeze(0)
        rel_mask = (valid_ce.unsqueeze(2) & valid_ce.unsqueeze(1)) | ce_eye
        ce_0 = self.docs_rel_block(torch.cat([ctrl, ent], dim=1), rel_mask)
        ctrl, ent = ce_0[:, : self.n_ctrl], ce_0[:, self.n_ctrl :]

        # Phase 2: Statement-by-Statement Execution Loop
        _, kf, wf = f_ids.shape
        is_struct_f = f_ids < self.num_struct_tokens
        f_struct_all = self.struct_emb(torch.where(is_struct_f, f_ids, torch.zeros_like(f_ids)))
        f_pos_all = self.clause_pos_emb(torch.arange(wf, device=device)).view(1, wf, self.d_model).to(ent.dtype)
        alpha_f_all = alpha_func.to(ent.dtype)
        all_ctrl_ones = torch.ones((bsz, self.n_ctrl), dtype=torch.bool, device=device)
        step_len = self.n_ctrl + wf
        step_eye = torch.eye(step_len, dtype=torch.bool, device=device).unsqueeze(0)
        step_kv_ones = ctrl_ok

        for s in range(kf):
            cl_active = f_cl_mask[:, s]
            tok_m_s = f_tok_mask[:, s]
            alpha_s = alpha_f_all[:, s]  # (B, Wf, S_max)

            stmt_ent = torch.bmm(alpha_s, ent)  # Read CURRENT dynamic entity states E^(s)
            stmt_v = torch.where(is_struct_f[:, s].unsqueeze(-1), f_struct_all[:, s], stmt_ent) + f_pos_all

            valid_step = torch.cat([all_ctrl_ones, tok_m_s], dim=1)
            step_mask = (valid_step.unsqueeze(2) & valid_step.unsqueeze(1)) | step_eye
            step_out = self.step_block(torch.cat([ctrl, stmt_v], dim=1), step_mask)
            c_cand = step_out[:, : self.n_ctrl]
            stmt_out = step_out[:, self.n_ctrl :]

            g_c = torch.sigmoid(self.bg_gate_c(torch.cat([ctrl, c_cand], dim=-1)))
            c_upd = (1.0 - g_c) * ctrl + g_c * c_cand
            ctrl = torch.where(cl_active.view(bsz, 1, 1), c_upd, ctrl)

            # Local entity write for touched entities + global control broadcast for IF ERR / RETURN ERR / GOTO
            ent_hits = alpha_s.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
            e_local = torch.bmm(alpha_s.transpose(1, 2), stmt_out) / ent_hits
            e_ctrl = self.ctrl_to_ent_attn(self.ent_ctrl_norm(ent), ctrl, step_kv_ones)
            e_cand = ent + self.entity_mlp(self.ent_mlp_norm(ent + self.local_write_proj(e_local) + e_ctrl))

            g_e = torch.sigmoid(self.bg_gate_e(torch.cat([ent, e_cand], dim=-1)))
            e_upd = (1.0 - g_e) * ent + g_e * e_cand
            active_slots = (cl_active.unsqueeze(1) & slot_mask).unsqueeze(-1)
            ent = torch.where(active_slots, e_upd, ent)

        # Phase 3: Post-Execution Relational Settling (weight-tied T ticks)
        settling_ticks = n_ticks or self.post_ticks
        ce = torch.cat([ctrl, ent], dim=1)
        for t in range(1, settling_ticks + 1):
            step_vec = self.post_step_emb(t, ce.dtype).view(1, 1, -1)
            ce = self.post_block(ce + step_vec, rel_mask)
        ctrl_final, ent_final = ce[:, : self.n_ctrl], ce[:, self.n_ctrl :]
        return ctrl_final, ent_final, slot_to_token, slot_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        n_ticks: Optional[int] = None,
        return_all_ticks: bool = False,
        slot_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        del return_all_ticks
        ctrl, ent, slot_to_token, slot_mask = self.encode_memory(
            input_ids, prompt_lens=prompt_lens, n_ticks=n_ticks, slot_state=slot_state
        )
        logits = self.decoder(
            input_ids,
            prompt_lens=prompt_lens,
            ctrl_states=ctrl,
            ent_states=ent,
            slot_to_token=slot_to_token,
            slot_mask=slot_mask,
            sensory_codebook=self.sensory_codebook,
            struct_emb=self.struct_emb,
        )
        return {
            "logits": logits,
            "ctrl_states": ctrl,
            "ent_states": ent,
            "slot_to_token": slot_to_token,
            "slot_mask": slot_mask,
        }

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        n_ticks: Optional[int] = None,
    ) -> torch.Tensor:
        out = self.forward(input_ids, prompt_lens=prompt_lens, n_ticks=n_ticks)
        mapped = map_tokens_to_episodic_targets(
            input_ids, out["slot_to_token"], num_struct_tokens=self.num_struct_tokens
        )
        return _causal_target_ce_loss(out["logits"], mapped, prompt_lens)

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 8,
        n_ticks: Optional[int] = None,
    ) -> torch.Tensor:
        return _single_greedy_episodic(self, prompt_ids, max_new_tokens=max_new_tokens, n_ticks=n_ticks)


# ---- Shared Episodic Greedy Decoding (Single & Batched) ----


@torch.no_grad()
def _single_greedy_episodic(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 8,
    n_ticks: Optional[int] = None,
) -> torch.Tensor:
    bsz, prompt_len = prompt_ids.shape
    prompt_lens = torch.full((bsz,), prompt_len, dtype=torch.long, device=prompt_ids.device)
    slot_state = build_episodic_slots(
        prompt_ids,
        prompt_lens,
        max_slots=model.max_slots,
        permute_slots=False,
        num_struct_tokens=model.num_struct_tokens,
    )
    slot_to_token, _ = slot_state
    cur = prompt_ids
    finished = torch.zeros(bsz, dtype=torch.bool, device=cur.device)
    for _ in range(max_new_tokens):
        out = model(cur, prompt_lens=prompt_lens, n_ticks=n_ticks, slot_state=slot_state)
        pred_idx = out["logits"][:, -1, :].argmax(dim=-1)
        is_struct = pred_idx < model.num_struct_tokens
        safe_slot = torch.clamp(pred_idx - model.num_struct_tokens, min=0, max=model.max_slots - 1)
        deref = slot_to_token.gather(1, safe_slot.unsqueeze(1)).squeeze(1)
        next_tok = torch.where(is_struct, pred_idx, deref)
        next_tok = torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok)
        cur = torch.cat([cur, next_tok.unsqueeze(1)], dim=1)
        finished = finished | (next_tok == EOS_ID)
        if finished.all():
            break
    return cur[:, prompt_len:]


@torch.no_grad()
def generate_greedy_episodic_batch(
    model: nn.Module,
    prompt_list: List[List[int]],
    max_new_tokens: int = 8,
    n_ticks: Optional[int] = None,
) -> List[List[int]]:
    """Right-padded cursor-indexed greedy decoding for H1/H2/H3 episodic cores."""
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

    slot_state = build_episodic_slots(
        buf[:, :max_p],
        prompt_lens,
        max_slots=model.max_slots,
        permute_slots=False,
        num_struct_tokens=model.num_struct_tokens,
    )
    slot_to_token, slot_mask = slot_state

    # Fast path for H2/H3: prompt memory [C_final ; E_final] depends ONLY on prompt_lens, so cache it once!
    has_encode_memory = hasattr(model, "encode_memory") and hasattr(model, "decoder")
    if has_encode_memory:
        ctrl, ent, _, _ = model.encode_memory(
            buf[:, :max_p], prompt_lens=prompt_lens, n_ticks=n_ticks, slot_state=slot_state
        )

    for _ in range(max_new_tokens):
        active_len = int(cur_lens.max().item())
        cur_slice = buf[:, :active_len]
        if has_encode_memory:
            logits = model.decoder(
                cur_slice,
                prompt_lens=prompt_lens,
                ctrl_states=ctrl,
                ent_states=ent,
                slot_to_token=slot_to_token,
                slot_mask=slot_mask,
                sensory_codebook=model.sensory_codebook,
                struct_emb=model.struct_emb,
            )
        else:
            out = model(cur_slice, prompt_lens=prompt_lens, n_ticks=n_ticks, slot_state=slot_state)
            logits = out["logits"]

        last_pos = cur_lens - 1
        pred_idx = logits[batch_arange, last_pos, :].argmax(dim=-1)
        is_struct = pred_idx < model.num_struct_tokens
        safe_slot = torch.clamp(pred_idx - model.num_struct_tokens, min=0, max=model.max_slots - 1)
        deref = slot_to_token.gather(1, safe_slot.unsqueeze(1)).squeeze(1)
        next_tok = torch.where(is_struct, pred_idx, deref)

        active_mask = ~finished
        write_b = batch_arange[active_mask]
        write_pos = cur_lens[active_mask]
        buf[write_b, write_pos] = next_tok[active_mask]
        cur_lens = cur_lens + active_mask.long()
        finished = finished | (next_tok == EOS_ID)
        if finished.all():
            break

    cur_lens_cpu = cur_lens.tolist()
    buf_cpu = buf.tolist()
    return [buf_cpu[b][prompt_lens_list[b] : cur_lens_cpu[b]] for b in range(bsz)]
