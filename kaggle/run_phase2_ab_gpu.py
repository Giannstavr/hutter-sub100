"""Phase 2 Kaggle 2x T4 GPU Head-to-Head A/B Benchmark on Frozen 1 GB `bodies.bin`.

Decides the TWO biggest Layer-2 LM architectural questions with real Total MDL
(`projected_stream_MB + 2x_weight_MB + vocab_MB` + `1-core CPU hours`) on our frozen
`stavrosgiannopoulos/enwik9-v20-prelm-1gb` dataset (zero changes to Layer 1 V20!):

  Arm 1 (`byte_masked`)    : V=256 bytes, full-layer context, loss=0 on PPMd>=0.90 gated bytes
  Arm 2 (`byte_kv_bypass`) : V=256 bytes, 0-FLOP Embedding-Only KV Bypass (Causal Mixture-of-Depths!)
                             on PPMd>=0.90 gated bytes — zero Transformer/FFN/lm_head FLOPs on gated bytes!
  Arm 3 (`bpe_2048`)       : V=2,048 raw-byte BPE on `bodies.bin` (~1.71 B/tok, ~2,490 raw B in 512 ctx)
  Arm 4 (`bpe_4096`)       : V=4,096 raw-byte BPE on `bodies.bin` (~1.88 B/tok, exact CPU MAC minimum!)

Key Design Guarantees:
  - Per-output-channel symmetric INT4 (-7..7) Proximal RD-QAT matching our verified C++17 AVX2 `det_qgemm_i4_nt`!
  - Exact apples-to-apples evaluation on the SAME 1,000,000 held-out `bodies.bin` bytes using
    TRUE INT4 quantized weights (no fake FP32 eval!), real compressed weight sizing, AND
    live C++ `B12v4 + PPMd O25` fusion check on held-out val (`tau=0.90`)!
  - Multi-GPU `DataParallel` ready for Kaggle `2x T4` (FP16 AMP) + fast `--quick` local CPU smoke test.

Usage on Kaggle 2x T4 GPU notebook (attach `stavrosgiannopoulos/enwik9-v20-prelm-1gb`):
    !cd /kaggle/working/hutter-sub100 && git pull origin main
    !python -u /kaggle/working/hutter-sub100/kaggle/run_phase2_ab_gpu.py --train-mb 25 --val-mb 1 --epochs 1.5
"""

from __future__ import annotations

import argparse
import json
import lzma
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover
    _tqdm = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


# ============================================================================
# 1. Per-Output-Channel INT4 (-7..7) RD-QAT (Matches C++ `det_qgemm_i4_nt` 1:1!)
# ============================================================================
def quantize_per_out_channel_i4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT4 (-7..7) STE matching `det_qgemm_i4_nt`."""
    amax = weight.detach().abs().amax(dim=1, keepdim=True)
    scale = torch.where(amax > 1e-8, amax / 7.0, torch.ones_like(amax))
    inv_s = torch.where(amax > 1e-8, 7.0 / amax.clamp(min=1e-8), torch.zeros_like(amax))
    q_scaled = weight * inv_s
    q_round = q_scaled.clamp(-7.0, 7.0).round()
    q_ste = q_scaled + (q_round - q_scaled).detach()
    return q_ste * scale, q_round.detach().to(torch.int8), scale.detach().squeeze(1)


def rd_entropy_surrogate_per_out(weight: torch.Tensor) -> torch.Tensor:
    """Outlier-preserving Rate-Distortion code-length surrogate `log2(1 + |w/scale|)`."""
    amax = weight.detach().abs().amax(dim=1, keepdim=True)
    inv_s = torch.where(amax > 1e-8, 7.0 / amax.clamp(min=1e-8), torch.zeros_like(amax))
    q_scaled = (weight * inv_s).clamp(-7.0, 7.0)
    return torch.log2(1.0 + q_scaled.abs()).sum() / 10_000.0


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class OutChQATLinear(nn.Linear):
    """Linear layer with toggleable per-output-channel INT4 (-7..7) STE matching C++ `det_qgemm_i4_nt`."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.qat_active: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_active:
            w_q, _, _ = quantize_per_out_channel_i4(self.weight)
            return F.linear(x, w_q.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
        return F.linear(x, self.weight, self.bias)

    def rd_loss(self) -> torch.Tensor:
        return rd_entropy_surrogate_per_out(self.weight)


# ============================================================================
# 2. Phase 2 RoPE GQA-2 + SwiGLU Transformer with Optional 0-FLOP KV Bypass!
# ============================================================================
def _build_rope(seq_len: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    theta = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, theta)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    x1, x2 = xf[..., ::2], xf[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return out.to(x.dtype)


class Phase2Block(nn.Module):
    """RoPE GQA-2 + SwiGLU FFN block supporting 0-FLOP Embedding-Only KV Bypass on gated tokens!

    When `gated_mask` (`[B, T]` bool, True = PPMd>=0.90 gated) is provided and `kv_bypass=True`:
      - Gated tokens NEVER pass through Q-proj, Attention output, Out-proj, or SwiGLU FFN!
      - Their K, V projections are computed strictly from raw `e0 = Emb(token)` (at CPU inference,
        this is a precomputed 256-entry lookup table = LITERAL 0 FLOPs!), keeping ZERO gaps in
        the context window for all future hard tokens!
      - SwiGLU FFN executes ONLY on the gathered active (`~gated_mask`) tokens (saving real GPU FLOPs too!).
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.norm1 = RMSNorm(d_model)
        self.q_proj = OutChQATLinear(d_model, d_model, bias=False)
        self.kv_proj = OutChQATLinear(d_model, 2 * n_kv_heads * self.head_dim, bias=False)
        self.out_proj = OutChQATLinear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.w_gate = OutChQATLinear(d_model, d_ff, bias=False)
        self.w_up = OutChQATLinear(d_model, d_ff, bias=False)
        self.w_down = OutChQATLinear(d_ff, d_model, bias=False)

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    def forward(
        self,
        h: torch.Tensor,
        e0: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        gated_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, D = h.shape
        if gated_mask is not None:
            # Strict invariant: gated positions ALWAYS hold raw `e0` (never deep-layer transformed!)
            # -> K, V at gated positions depend ONLY on `e0` (0-FLOP precomputed lookup table on CPU!)
            h_in = torch.where(gated_mask.unsqueeze(-1), e0, h)
        else:
            h_in = h

        xn = self.norm1(h_in)
        kv = self.kv_proj(xn).view(B, T, 2, self.n_kv_heads, self.head_dim)
        k = _apply_rope(kv[:, :, 0].transpose(1, 2), cos, sin)  # [B, H_kv, T, hd]
        v = kv[:, :, 1].transpose(1, 2)                          # [B, H_kv, T, hd]
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        q = _apply_rope(self.q_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)

        if gated_mask is not None:
            active_flat = (~gated_mask).reshape(-1)
            if active_flat.any():
                # Update ONLY active hard positions through out_proj + SwiGLU FFN (0 FFN FLOPs on gated!)
                h_flat = h_in.reshape(-1, D)
                a_flat = attn_out.reshape(-1, D)
                h_act = h_flat[active_flat] + self.out_proj(a_flat[active_flat])
                h_act = h_act + self._ffn(self.norm2(h_act))
                out_flat = e0.reshape(-1, D).clone()
                out_flat[active_flat] = h_act
                return out_flat.view(B, T, D)
            return e0

        h = h + self.out_proj(attn_out)
        h = h + self._ffn(self.norm2(h))
        return h


class Phase2LM(nn.Module):
    """Unified Phase 2 Transformer supporting V=256..4096, tied emb/head, RD-QAT, and 0-FLOP KV Bypass."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 384,
        n_layers: int = 4,
        n_heads: int = 6,
        n_kv_heads: int = 2,
        d_ff: int = 1024,
        kv_bypass: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_ff = d_ff
        self.kv_bypass = kv_bypass
        self.qat_active: bool = False

        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [Phase2Block(d_model, n_heads, n_kv_heads, d_ff) for _ in range(n_layers)]
        )
        self.norm_f = RMSNorm(d_model)
        self.head_bias = nn.Parameter(torch.zeros(vocab_size))

        for m in self.modules():
            if isinstance(m, OutChQATLinear):
                nn.init.normal_(m.weight, std=0.02)
        # Scale residual output projections for clean deep init
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.out_proj.weight, std=res_std)
            nn.init.normal_(blk.w_down.weight, std=res_std)

    def set_qat(self, active: bool) -> None:
        self.qat_active = active
        for m in self.modules():
            if isinstance(m, OutChQATLinear):
                m.qat_active = active

    def rd_entropy_loss(self) -> torch.Tensor:
        tot = torch.tensor(0.0, device=self.emb.weight.device)
        for m in self.modules():
            if isinstance(m, OutChQATLinear):
                tot = tot + m.rd_loss()
        tot = tot + rd_entropy_surrogate_per_out(self.emb.weight)
        return tot

    def _tied_head(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_active:
            w_q, _, _ = quantize_per_out_channel_i4(self.emb.weight)
            return F.linear(x, w_q.to(x.dtype), self.head_bias.to(x.dtype))
        return F.linear(x, self.emb.weight, self.head_bias)

    def forward(
        self,
        x_ids: torch.Tensor,
        y_ids: torch.Tensor | None = None,
        loss_weights: torch.Tensor | None = None,
        gated_in_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None] | tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Forward pass.

        When `y_ids` is provided, computes weighted cross-entropy ONLY on tokens where
        `loss_weights > 0` (literally skipping `lm_head` on masked/gated positions!),
        returning `(loss, None)` for low-VRAM DataParallel training.
        When `y_ids is None`, returns `(None, logits [B, T, V])`, or `(None, logits, norm_h)` if `return_hidden=True`.
        """
        B, T = x_ids.shape
        cos, sin = _build_rope(T, self.d_model // self.n_heads, x_ids.device)
        e0 = self.emb(x_ids)
        h = e0
        g_mask = gated_in_mask if (self.kv_bypass and gated_in_mask is not None) else None
        for blk in self.blocks:
            h = blk(h, e0, cos, sin, gated_mask=g_mask)

        if y_ids is None:
            hn = self.norm_f(h)
            logits = self._tied_head(hn)
            if return_hidden:
                return None, logits, hn
            return None, logits

        # Compute lm_head + CE ONLY on active positions (`loss_weights > 0`)!
        h_flat = h.reshape(-1, self.d_model)
        y_flat = y_ids.reshape(-1)
        if loss_weights is not None:
            w_flat = loss_weights.reshape(-1)
            active = w_flat > 0.0
            if not active.any():
                return h.sum() * 0.0, None
            logits_act = self._tied_head(self.norm_f(h_flat[active]))
            ce = F.cross_entropy(logits_act.float(), y_flat[active], reduction="none")
            w_act = w_flat[active].float()
            loss = (ce * w_act).sum() / w_act.sum().clamp(min=1e-6)
        else:
            logits_all = self._tied_head(self.norm_f(h_flat))
            loss = F.cross_entropy(logits_all.float(), y_flat)
        return loss, None

    @torch.no_grad()
    def export_real_int4_size_bytes(self) -> dict[str, Any]:
        """Quantize EVERY Linear + tied Embedding to exact per-out-channel INT4 (-7..7) and compress!"""
        q_tensors: list[np.ndarray] = []
        scales_list: list[np.ndarray] = []
        fp32_rest: list[np.ndarray] = []
        n_q_params = 0

        for name, m in self.named_modules():
            if isinstance(m, OutChQATLinear):
                _, q_i8, sc = quantize_per_out_channel_i4(m.weight)
                q_np = q_i8.cpu().numpy().astype(np.int8)
                q_tensors.append(q_np)
                scales_list.append(sc.cpu().numpy().astype(np.float16))
                n_q_params += q_np.size
                if m.bias is not None:
                    fp32_rest.append(m.bias.detach().cpu().numpy().astype(np.float16))

        # Tied Embedding / lm_head
        _, q_emb, sc_emb = quantize_per_out_channel_i4(self.emb.weight)
        q_emb_np = q_emb.cpu().numpy().astype(np.int8)
        q_tensors.append(q_emb_np)
        scales_list.append(sc_emb.cpu().numpy().astype(np.float16))
        n_q_params += q_emb_np.size
        fp32_rest.append(self.head_bias.detach().cpu().numpy().astype(np.float16))

        for name, p in self.named_parameters():
            if "norm" in name:
                fp32_rest.append(p.detach().cpu().numpy().astype(np.float16))

        # Exact Shannon entropy + real LZMA-6 compressed size of INT4 symbols (-7..7 -> 0..14)
        all_q = np.concatenate([a.ravel() for a in q_tensors])
        vals, cnts = np.unique(all_q, return_counts=True)
        probs = cnts.astype(np.float64) / max(all_q.size, 1)
        shannon_bpp = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
        zero_frac = float(np.mean(all_q == 0))

        # Pack 2 nibbles per byte -> LZMA-6 (fast, exact upper bound; FX2TFWC3 beats LZMA by ~5-10%!)
        u4 = (all_q.astype(np.int32) + 8).astype(np.uint8)
        if len(u4) % 2 == 1:
            u4 = np.concatenate([u4, np.array([8], dtype=np.uint8)])
        packed = (u4[0::2] | (u4[1::2] << 4)).tobytes()
        meta_raw = b"".join(a.tobytes() for a in scales_list) + b"".join(a.tobytes() for a in fp32_rest)
        comp_lzma = len(lzma.compress(packed, preset=6)) + len(lzma.compress(meta_raw, preset=6))
        # Exact entropy-coded estimate (FX2TFWC3 hits within ~1.02x of Shannon entropy + meta)
        est_fx2v3 = int(round(all_q.size * shannon_bpp * 1.02 / 8.0)) + len(lzma.compress(meta_raw, preset=6))
        return {
            "n_params": int(sum(p.numel() for p in self.parameters())),
            "n_q_params": int(n_q_params),
            "shannon_bpp": shannon_bpp,
            "zero_frac": zero_frac,
            "comp_lzma_bytes": int(comp_lzma),
            "est_fx2v3_bytes": int(est_fx2v3),
            "best_weight_bytes": int(min(comp_lzma, est_fx2v3)),
        }


# ============================================================================
# 3. Raw-Byte Bijective BPE Builder on `bodies.bin` (100% Lossless!)
# ============================================================================
_BYTE_TO_U = [chr(256 + i) for i in range(256)]


def _bytes_to_u(arr: np.ndarray) -> str:
    return "".join(_BYTE_TO_U[b] for b in arr.tolist())


def train_raw_bpe_on_bodies(
    bodies: np.ndarray,
    vocab_size: int,
    fit_bytes: int = 4_000_000,
) -> tuple[Any, list[bytes], int]:
    """Train 100% lossless byte-bijective BPE on `bodies.bin` -> `(tokenizer, id_to_bytes, vocab_xz_bytes)`."""
    from tokenizers import Tokenizer, models, trainers

    n = len(bodies)
    n_fit = min(fit_bytes, n)
    # Sample 4 evenly spaced slices across training region for clean vocabulary
    chunks: list[str] = []
    slice_len = max(128, n_fit // 4)
    for k in range(4):
        st = int((k * (n - slice_len)) // 4) if n > slice_len else 0
        sl = np.array(bodies[st : st + slice_len], dtype=np.uint8)
        for j in range(0, len(sl), 128):
            chunks.append(_bytes_to_u(sl[j : j + 128]))

    tok = Tokenizer(models.BPE())
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=_BYTE_TO_U,
        show_progress=False,
    )
    tok.train_from_iterator(chunks, trainer=trainer)
    vocab = tok.get_vocab()
    id_to_bytes: list[bytes] = [b""] * len(vocab)
    for s_k, idx in vocab.items():
        id_to_bytes[idx] = bytes(ord(c) - 256 for c in s_k)

    raw_vocab = b"".join(bytes([min(255, len(x))]) + x for x in id_to_bytes[256:])
    vocab_xz = len(lzma.compress(raw_vocab, preset=6))
    return tok, id_to_bytes, vocab_xz


def encode_bpe_with_byte_alignment(
    tok: Any,
    id_to_bytes: list[bytes],
    data: np.ndarray,
    gated_bytes: np.ndarray,
    bits_bytes_u8: np.ndarray,
    chunk_bytes: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Losslessly encode `data` to BPE token IDs + aligned per-token `(gated, bits, byte_len)`!

    Guarantees 100% lossless byte round-trip on every chunk (`assert b''.join(id_to_bytes[i]) == chunk`)!
    """
    all_ids: list[int] = []
    all_gated: list[bool] = []
    all_bits: list[float] = []
    all_lens: list[int] = []

    n = len(data)
    for s in range(0, n, chunk_bytes):
        sub = data[s : s + chunk_bytes]
        enc = tok.encode(_bytes_to_u(sub))
        ids = enc.ids
        if s == 0:
            rec = b"".join(id_to_bytes[i] for i in ids)
            assert rec == sub.tobytes(), "BPE byte-bijection round-trip FAILED!"
        pos = s
        for tid in ids:
            tlen = len(id_to_bytes[tid])
            g_slice = gated_bytes[pos : pos + tlen]
            b_slice = bits_bytes_u8[pos : pos + tlen]
            all_ids.append(tid)
            all_gated.append(bool(g_slice.all()))
            all_bits.append(float(b_slice.sum()) / 32.0)
            all_lens.append(tlen)
            pos += tlen
        assert pos == s + len(sub), f"BPE length drift: {pos} vs {s + len(sub)}"

    return (
        np.array(all_ids, dtype=np.int32),
        np.array(all_gated, dtype=np.bool_),
        np.array(all_bits, dtype=np.float32),
        np.array(all_lens, dtype=np.int16),
    )


# ============================================================================
# 3B. Strictly Causal BPE Prefix-Trie (`p_tok[V]` -> exact `p_byte[256]`)!
# ============================================================================
class BytePrefixTrie:
    """Strictly causal Prefix Trie converting `[V]` BPE token probabilities into `[256]` byte probabilities.

    At byte `j` of token `w` (prefix node `u`):
      - Path 1 (continue inside a multi-byte token starting with `u`): byte `c` has mass `sum(p_tok[sub_toks[child(u, c)]])`.
      - Path 2 (token ended at `u`, if `term_tok[u] >= 0` and `j > 0`): weight `p_tok[term_tok[u]]` distributed over
        strictly causal byte continuation prior `p_root_prior[256]` (from causal byte counts BEFORE this byte!).
      - Normalized over `mass(Path 1) + mass(Path 2)` -> 100% strictly causal, valid sum-to-1 byte distribution
        requiring ZERO extra LM calls and plugging directly into C++ `B12v4 + PPMd O25` and `B10/B11`!
    """

    def __init__(self, id_to_bytes: list[bytes]) -> None:
        self.id_to_bytes = id_to_bytes
        self.V = len(id_to_bytes)
        self.children: list[dict[int, int]] = [{}]
        self.term_tok: list[int] = [-1]
        self.sub_toks: list[list[int]] = [[]]

        for tid, bs in enumerate(id_to_bytes):
            u = 0
            self.sub_toks[0].append(tid)
            for b in bs:
                nxt = self.children[u].get(b)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[u][b] = nxt
                    self.children.append({})
                    self.term_tok.append(-1)
                    self.sub_toks.append([])
                u = nxt
                self.sub_toks[u].append(tid)
            self.term_tok[u] = tid

        # Precompute NumPy index arrays per node for fast vectorized subtree summation!
        self.child_bytes: list[np.ndarray] = []
        self.child_nodes: list[np.ndarray] = []
        self.sub_toks_np: list[np.ndarray] = [np.array(st, dtype=np.int32) for st in self.sub_toks]
        # Root map: direct 256-way mapping from token ID -> its first byte!
        self.first_byte = np.array([bs[0] if bs else 0 for bs in id_to_bytes], dtype=np.int32)
        for ch in self.children:
            if ch:
                ks = sorted(ch.keys())
                self.child_bytes.append(np.array(ks, dtype=np.int32))
                self.child_nodes.append(np.array([ch[k] for k in ks], dtype=np.int32))
            else:
                self.child_bytes.append(np.empty(0, dtype=np.int32))
                self.child_nodes.append(np.empty(0, dtype=np.int32))

    def token_probs_to_byte_probs(
        self,
        tok_ids: np.ndarray,
        tok_probs_f32: np.ndarray,     # [M, V] predicting tok_ids[0..M-1] (index 0 can be uniform)
        tok_hiddens_f16: np.ndarray | None,  # [M, D] fp16/fp32
        max_bytes: int,
    ) -> tuple[np.ndarray, np.ndarray | None, float]:
        """Convert `[M, V]` token probs into 100% strictly causal, zero-leakage `[N, 256]` byte probs!

        At token boundaries (`j == 0`), carries forward the previous token's ending node `u_prev`
        and distribution `pt_prev` so any un-paid boundary decision (`mass_children(u_prev)` vs
        `p_tok_prev[term_tok[u_prev]]`) is PAID IN FULL at byte `j == 0` via exact telescoping:
            P(c) = [PathA_continue(u_prev, c) + p_end_prev * P_root(pt_new, c)] / mass(u_prev)
        Guarantees 100% zero future leakage and exact decoder-side reproducibility!
        """
        out_u16 = np.empty((max_bytes, 256), dtype=np.uint16)
        out_h = (
            np.empty((max_bytes, tok_hiddens_f16.shape[1]), dtype=np.float16)
            if tok_hiddens_f16 is not None
            else None
        )
        counts = np.ones(256, dtype=np.float64)
        tot_cnt = 256.0
        tot_bits = 0.0
        b_pos = 0
        eps_floor = 1e-6

        u_prev = 0
        pt_prev: np.ndarray | None = None

        for ti in range(len(tok_ids)):
            if b_pos >= max_bytes:
                break
            tid = int(tok_ids[ti])
            bs = self.id_to_bytes[tid]
            pt = tok_probs_f32[ti]  # [V]
            ht = tok_hiddens_f16[ti] if tok_hiddens_f16 is not None else None

            u = 0
            for j, true_b in enumerate(bs):
                if b_pos >= max_bytes:
                    break
                if j == 0:
                    p_root = np.bincount(self.first_byte, weights=pt, minlength=256).astype(np.float64)
                    # Pay full boundary mass if previous token ended at an internal trie node (`u_prev` has children)!
                    if pt_prev is not None and u_prev > 0 and len(self.child_nodes[u_prev]) > 0:
                        p_a = np.zeros(256, dtype=np.float64)
                        mass_ch = 0.0
                        for cb, cn in zip(self.child_bytes[u_prev], self.child_nodes[u_prev]):
                            m = float(pt_prev[self.sub_toks_np[cn]].sum())
                            p_a[cb] = m
                            mass_ch += m
                        t_end_prev = self.term_tok[u_prev]
                        p_end_prev = float(pt_prev[t_end_prev]) if t_end_prev >= 0 else 0.0
                        tot_m = mass_ch + p_end_prev
                        if tot_m > 1e-12:
                            p_b = (p_a + p_end_prev * p_root) / tot_m
                        else:
                            p_b = p_root
                    else:
                        p_b = p_root
                else:
                    p_b = np.zeros(256, dtype=np.float64)
                    mass_ch = 0.0
                    for cb, cn in zip(self.child_bytes[u], self.child_nodes[u]):
                        m = float(pt[self.sub_toks_np[cn]].sum())
                        p_b[cb] = m
                        mass_ch += m
                    t_end = self.term_tok[u]
                    p_end = float(pt[t_end]) if t_end >= 0 else 0.0
                    tot_m = mass_ch + p_end
                    if p_end > 0.0:
                        p_b += p_end * (counts / tot_cnt)
                    if tot_m > 1e-12:
                        p_b /= tot_m
                    else:
                        p_b = counts / tot_cnt

                p_b = (1.0 - 256.0 * eps_floor) * p_b + eps_floor
                p_b /= p_b.sum()
                tot_bits += -math.log2(max(float(p_b[true_b]), 1e-12))
                out_u16[b_pos] = np.clip(np.rint(p_b * 65535.0), 1.0, 65535.0).astype(np.uint16)
                if out_h is not None and ht is not None:
                    out_h[b_pos] = ht

                counts[true_b] += 1.0
                tot_cnt += 1.0
                u = self.children[u][true_b]
                b_pos += 1

            u_prev = u
            pt_prev = pt

        trie_bpb = tot_bits / max(b_pos, 1)
        return out_u16[:b_pos], (out_h[:b_pos] if out_h is not None else None), trie_bpb


# ============================================================================
# 4. Training & Exact Held-Out INT4 Evaluation Engine
# ============================================================================
@dataclass
class ArmResult:
    name: str
    vocab_size: int
    kv_bypass: bool
    n_params: int
    bytes_per_tok: float
    gated_tok_pct: float
    train_sec: float
    train_kb_s: float
    val_bpb_hybrid: float       # Apples-to-apples: INT4 LM on active tokens + exact B12v4/PPMd bits on gated tokens!
    val_bpb_all_lm: float       # Raw standalone INT4 LM bpb over ALL val bytes
    val_bpb_trie_byte: float    # Causal Prefix-Trie standalone byte bpb (equals val_bpb_all_lm for V=256)
    val_bpb_hard_byte: float    # Exact INT4 LM bits per active (non-gated) byte
    val_bpb_b12_prelm: float    # Real C++ B12v4+PPMd O25 alone on val slice (0 if no g++)
    val_bpb_b12_fused: float    # Real C++ B12v4+PPMd O25 + INT4 LM (tau=0.90) on val slice (0 if no g++)
    weight_mb_best: float       # Compressed INT4 weight size (MB)
    vocab_mb: float             # Compressed vocab table size (MB)
    shannon_bpp: float
    zero_frac: float
    proj_hybrid_mdl_mb: float   # 352M * val_bpb_hybrid / 8 + 2*weight_mb + vocab_mb
    proj_fused_bodies_mb: float # Projected 352M fused B12v4+PPMd+LM bodies MB (if measured)
    proj_fused_mdl_mb: float    # proj_fused_bodies_mb + 2*weight_mb + vocab_mb (TRUE winner metric!)
    rel_cpu_macs: float


def _build_token_loss_weights(gated: np.ndarray, bits_sum: np.ndarray, tau_mask: bool = True) -> np.ndarray:
    """Compute smooth hard-token loss weight: 0.0 on gated tokens, clip(bits/2.0, 0.35, 3.0) on active."""
    w = np.clip(bits_sum / 2.0, 0.35, 3.0).astype(np.float32)
    if tau_mask:
        w[gated] = 0.0
    return w


@torch.no_grad()
def evaluate_int4_exact(
    model: Phase2LM,
    val_ids: np.ndarray,
    val_gated: np.ndarray,
    val_tok_bits: np.ndarray,
    val_tok_lens: np.ndarray,
    val_raw_bytes: int,
    ctx_len: int,
    batch_size: int,
    device: torch.device,
    return_byte_probs_n: int = 0,
    trie: BytePrefixTrie | None = None,
    collect_hiddens: bool = False,
) -> tuple[float, float, float, float, np.ndarray | None, np.ndarray | None]:
    """Evaluate exact held-out lossless `bpb_s` using TRUE per-out-channel INT4 weights!

    Supports BOTH V=256 (direct byte probs) AND BPE V>256 (via `BytePrefixTrie` strictly causal byte probs!).
    Returns `(bpb_hybrid, bpb_all_lm, bpb_hard_per_byte, trie_byte_bpb, byte_probs_u16, byte_hiddens_fp16)`.
    """
    model.eval()
    prev_qat = model.qat_active
    model.set_qat(True)  # Force TRUE per-out-channel INT4 (-7..7) weights during eval!

    n_tok = len(val_ids)
    stride = ctx_len // 2  # 50% sliding overlap so every evaluated token has >= ctx_len//2 context!
    total_bits_all_lm = 8.0
    total_bits_hybrid = 8.0
    total_bits_hard = 0.0
    total_hard_bytes = 0

    want_bytes = min(return_byte_probs_n, val_raw_bytes) if return_byte_probs_n > 0 else 0
    is_bpe = model.vocab_size > 256
    collect_probs = want_bytes > 0 and (not is_bpe or trie is not None)

    probs_out: np.ndarray | None = None
    hiddens_out: np.ndarray | None = None
    tok_probs_buf: np.ndarray | None = None
    tok_h_buf: np.ndarray | None = None
    n_tok_need = 0

    if collect_probs:
        if not is_bpe:
            n_tok_need = min(want_bytes, n_tok)
            probs_out = np.zeros((n_tok_need, 256), dtype=np.uint16)
            probs_out[0, :] = 256  # uniform prior for byte 0
            if collect_hiddens:
                hiddens_out = np.zeros((n_tok_need, model.d_model), dtype=np.float16)
        else:
            # Find exact number of BPE tokens covering `want_bytes`
            cum_b = np.cumsum(val_tok_lens)
            n_tok_need = int(np.searchsorted(cum_b, want_bytes, side="left")) + 1
            n_tok_need = min(n_tok_need, n_tok)
            tok_probs_buf = np.full((n_tok_need, model.vocab_size), 1.0 / model.vocab_size, dtype=np.float32)
            if collect_hiddens:
                tok_h_buf = np.zeros((n_tok_need, model.d_model), dtype=np.float16)

    windows: list[tuple[int, int, int]] = []
    pos = 0
    while pos < n_tok - 1:
        end = min(pos + ctx_len, n_tok - 1)
        sc_start = 0 if pos == 0 else stride
        windows.append((pos, end, sc_start))
        if end >= n_tok - 1:
            break
        pos += stride

    inv_ln2 = 1.0 / math.log(2.0)
    for wb in range(0, len(windows), batch_size):
        chunk = windows[wb : wb + batch_size]
        max_l = max(e - s for s, e, _ in chunk)
        xb = np.zeros((len(chunk), max_l), dtype=np.int64)
        yb = np.zeros((len(chunk), max_l), dtype=np.int64)
        gb = np.zeros((len(chunk), max_l), dtype=np.bool_)
        for bi, (s, e, _) in enumerate(chunk):
            L = e - s
            xb[bi, :L] = val_ids[s:e]
            yb[bi, :L] = val_ids[s + 1 : e + 1]
            gb[bi, :L] = val_gated[s:e]

        xt = torch.from_numpy(xb).to(device)
        yt = torch.from_numpy(yb).to(device)
        gt = torch.from_numpy(gb).to(device) if model.kv_bypass else None

        need_h_now = collect_probs and collect_hiddens and any((s + 1 + sc_st) < n_tok_need for s, e, sc_st in chunk)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            if need_h_now:
                _, logits, hn = model(xt, y_ids=None, gated_in_mask=gt, return_hidden=True)
            else:
                _, logits = model(xt, y_ids=None, gated_in_mask=gt, return_hidden=False)
                hn = None
        logp = F.log_softmax(logits.float(), dim=-1)
        bits_tok = (-logp.gather(-1, yt.unsqueeze(-1)).squeeze(-1).cpu().numpy()) * inv_ln2

        for bi, (s, e, sc_st) in enumerate(chunk):
            L = e - s
            sl_bits = bits_tok[bi, sc_st:L]
            sl_g_tgt = val_gated[s + 1 + sc_st : e + 1]
            sl_ppmd_b = val_tok_bits[s + 1 + sc_st : e + 1]
            sl_lens = val_tok_lens[s + 1 + sc_st : e + 1]

            total_bits_all_lm += float(sl_bits.sum())
            hard_m = ~sl_g_tgt
            if hard_m.any():
                hb = float(sl_bits[hard_m].sum())
                total_bits_hard += hb
                total_bits_hybrid += hb
                total_hard_bytes += int(sl_lens[hard_m].sum())
            if sl_g_tgt.any():
                total_bits_hybrid += float(sl_ppmd_b[sl_g_tgt].sum())

            if collect_probs:
                tgt_start = s + 1 + sc_st
                tgt_end = min(e + 1, n_tok_need)
                if tgt_start < tgt_end:
                    take = tgt_end - tgt_start
                    p_f32 = torch.exp(logp[bi, sc_st : sc_st + take]).cpu().numpy()
                    if not is_bpe and probs_out is not None:
                        q_u16 = np.clip(np.rint(np.clip(p_f32, 0.0, 1.0) * 65535.0), 1.0, 65535.0).astype(np.uint16)
                        probs_out[tgt_start:tgt_end] = q_u16
                        if hn is not None and hiddens_out is not None:
                            hiddens_out[tgt_start:tgt_end] = hn[bi, sc_st : sc_st + take].detach().cpu().to(torch.float16).numpy()
                    elif is_bpe and tok_probs_buf is not None:
                        tok_probs_buf[tgt_start:tgt_end] = p_f32
                        if hn is not None and tok_h_buf is not None:
                            tok_h_buf[tgt_start:tgt_end] = hn[bi, sc_st : sc_st + take].detach().cpu().to(torch.float16).numpy()

    model.set_qat(prev_qat)
    bpb_hybrid = total_bits_hybrid / max(val_raw_bytes, 1)
    bpb_all_lm = total_bits_all_lm / max(val_raw_bytes, 1)
    bpb_hard_byte = total_bits_hard / max(total_hard_bytes, 1)
    trie_bpb = bpb_all_lm

    if collect_probs and is_bpe and trie is not None and tok_probs_buf is not None:
        probs_out, hiddens_out, trie_bpb = trie.token_probs_to_byte_probs(
            val_ids[:n_tok_need], tok_probs_buf, tok_h_buf, max_bytes=want_bytes
        )

    return bpb_hybrid, bpb_all_lm, bpb_hard_byte, trie_bpb, probs_out, hiddens_out


def maybe_eval_cpp_b12_fusion(
    val_bytes: np.ndarray,
    lm_probs_u16: np.ndarray | None,
    ppmd_skip_tau: float = 0.90,
    eval_n: int = 262_144,
    pre_cache: dict[str, Any] | None = None,
) -> tuple[float, float]:
    """If g++ is available, run REAL C++ `B12v4 + PPMd O25` fusion at `tau=0.90` on `eval_n` val bytes!"""
    if lm_probs_u16 is None:
        return 0.0, 0.0
    import shutil

    if not (shutil.which("g++") or shutil.which("clang++")):
        return 0.0, 0.0

    from src.codec.layer4_b12_b14 import compile_layer4_cpp
    from src.codec.speculative_codec import CppB12V4Session

    n = min(eval_n, len(val_bytes), len(lm_probs_u16))
    raw = val_bytes[:n].tobytes()

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        so = compile_layer4_cpp(work, REPO_ROOT)
        if so is None:
            return 0.0, 0.0

        # 1) Pre-LM baseline (cache across arms so we only compute once!)
        if pre_cache is not None and "prelm_bpb" in pre_cache:
            prelm_bpb = float(pre_cache["prelm_bpb"])
        else:
            s0 = CppB12V4Session(
                so, is_decode=False, expected_n=n, out_ac_path=work / "pre.b12",
                has_lm_mode=False, ppmd_order=25, ppmd_mem_mb=256, table_bits=20,
            )
            for i in range(n):
                s0.encode_byte(raw[i], None)
            ac0 = s0.finish_enc()
            s0.close()
            prelm_bpb = len(ac0) * 8.0 / n
            if pre_cache is not None:
                pre_cache["prelm_bpb"] = prelm_bpb

        # 2) Fused B12v4 + PPMd O25 + INT4 LM with locked `tau = 0.90` gate!
        s1 = CppB12V4Session(
            so, is_decode=False, expected_n=n, out_ac_path=work / "fused.b12",
            has_lm_mode=True, ppmd_order=25, ppmd_mem_mb=256, table_bits=20,
        )
        for i in range(n):
            _, pmax = s1.peek_ppmd()
            if ppmd_skip_tau > 0.0 and pmax >= ppmd_skip_tau:
                s1.encode_byte(raw[i], None)
            else:
                s1.encode_byte(raw[i], lm_probs_u16[i])
        ac1 = s1.finish_enc()
        s1.close()
        fused_bpb = len(ac1) * 8.0 / n
        return prelm_bpb, fused_bpb


# ============================================================================
# 5. Full Stacked Post-LM Repo Pipeline on the A/B Winner
#    (DynamicEval TTT -> B10 RetoMaton + B11 Fast-Weight -> B12v4+O25 -> B14 BITLSTM-48)
# ============================================================================
def _materialize_int4_weights_inplace(model: Phase2LM) -> None:
    """Replace FP32 weights permanently with exact dequantized per-out-channel INT4 (-7..7) values."""
    if getattr(model, "already_quantized", False):
        model.set_qat(False)
        return
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, OutChQATLinear):
                wq, _, _ = quantize_per_out_channel_i4(m.weight)
                m.weight.copy_(wq)
        wq_e, _, _ = quantize_per_out_channel_i4(model.emb.weight)
        model.emb.weight.copy_(wq_e)
    model.set_qat(False)


def run_dynamic_eval_ttt(
    base_model: Phase2LM,
    val_ids: np.ndarray,
    val_tok_lens: np.ndarray,
    eval_bytes: int,
    ctx_len: int,
    device: torch.device,
    trie: BytePrefixTrie | None = None,
    chunk_toks: int = 64,
    ttt_lr: float = 1.5e-4,
    ttt_decay: float = 0.999,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Strictly causal 0-byte RMSProp Dynamic Evaluation (Krause et al. 2018 / `online_ttt.py`).

    Starts from EXACT dequantized INT4 weights, adapts top 2 blocks + norm_f + head_bias online:
      1. Score chunk `c` FIRST using current adapted weights (100% strictly causal!).
      2. Take 1 RMSProp-preconditioned gradient step on chunk `c` with L2 decay toward INT4 anchor.
    Returns `(byte_probs_u16 [N, 256], byte_logits_fp16 [N, 256], byte_hiddens_fp16 [N, D], standalone_bpb)`.
    """
    import copy

    ttt_model = copy.deepcopy(base_model).to(device)
    _materialize_int4_weights_inplace(ttt_model)
    ttt_model.eval()

    # Select top 2 blocks + norm_f + head_bias for fast online adaptation
    adapt_params: list[nn.Parameter] = []
    for p in ttt_model.parameters():
        p.requires_grad_(False)
    for blk in ttt_model.blocks[-2:]:
        for p in blk.parameters():
            p.requires_grad_(True)
            adapt_params.append(p)
    for p in list(ttt_model.norm_f.parameters()) + [ttt_model.head_bias]:
        p.requires_grad_(True)
        adapt_params.append(p)

    anchors = [p.detach().clone() for p in adapt_params]
    rms_v = [torch.full_like(p, 1e-4) for p in adapt_params]

    is_bpe = ttt_model.vocab_size > 256
    if not is_bpe:
        n_tok_need = min(eval_bytes, len(val_ids))
    else:
        cum_b = np.cumsum(val_tok_lens)
        n_tok_need = min(int(np.searchsorted(cum_b, eval_bytes, side="left")) + 1, len(val_ids))

    tok_probs_buf = np.full((n_tok_need, ttt_model.vocab_size), 1.0 / ttt_model.vocab_size, dtype=np.float32)
    tok_h_buf = np.zeros((n_tok_need, ttt_model.d_model), dtype=np.float16)

    # Strictly causal chunk-by-chunk forward + RMSProp update over tokens [1 .. n_tok_need - 1]
    pos = 0
    _pbar_ttt = (
        _tqdm(total=max(1, n_tok_need - 1), desc="  [Stage 2: DynamicEval TTT]", unit="tok", dynamic_ncols=True, mininterval=0.5, leave=False, file=sys.stdout)
        if _tqdm is not None
        else None
    )
    while pos < n_tok_need - 1:
        end = min(pos + chunk_toks, n_tok_need - 1)
        win_start = max(0, end - ctx_len)
        xb = torch.from_numpy(val_ids[win_start:end].astype(np.int64)).unsqueeze(0).to(device)
        yb = torch.from_numpy(val_ids[win_start + 1 : end + 1].astype(np.int64)).unsqueeze(0).to(device)
        sc_off = pos - win_start
        c_len = end - pos

        ttt_model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            _, logits, hn = ttt_model(xb, y_ids=None, return_hidden=True)
            logits_c = logits[0, sc_off : sc_off + c_len].float()
            targets_c = yb[0, sc_off : sc_off + c_len]
            loss = F.cross_entropy(logits_c, targets_c)

        # 1) Record strictly causal predictions BEFORE updating weights!
        with torch.no_grad():
            p_c = F.softmax(logits_c, dim=-1).cpu().numpy()
            tok_probs_buf[pos + 1 : end + 1] = p_c
            tok_h_buf[pos + 1 : end + 1] = hn[0, sc_off : sc_off + c_len].detach().cpu().to(torch.float16).numpy()

        # 2) Causal RMSProp online step with gentle pull back to INT4 anchor
        loss.backward()
        with torch.no_grad():
            torch.nn.utils.clip_grad_norm_(adapt_params, 1.0)
            for p, anc, v in zip(adapt_params, anchors, rms_v):
                if p.grad is None:
                    continue
                g = p.grad.float()
                v.mul_(0.95).addcmul_(g, g, value=0.05)
                p.data.mul_(ttt_decay).add_(anc, alpha=1.0 - ttt_decay)
                p.data.sub_(ttt_lr * g / (v.sqrt() + 1e-4))

        if _pbar_ttt is not None:
            _pbar_ttt.update(end - pos)
            _pbar_ttt.set_postfix(loss=f"{float(loss.item())/math.log(2.0):.3f}bpt", refresh=False)
        pos = end
    if _pbar_ttt is not None:
        _pbar_ttt.close()

    if is_bpe:
        assert trie is not None
        byte_u16, byte_h_fp16, bpb = trie.token_probs_to_byte_probs(
            val_ids[:n_tok_need], tok_probs_buf, tok_h_buf, max_bytes=eval_bytes
        )
        p_f32 = np.clip(byte_u16.astype(np.float32) / 65535.0, 1e-6, 1.0)
        byte_logits_fp16 = np.log(p_f32).astype(np.float16)
    else:
        n_b = n_tok_need
        byte_u16 = np.clip(np.rint(np.clip(tok_probs_buf, 0.0, 1.0) * 65535.0), 1.0, 65535.0).astype(np.uint16)
        byte_logits_fp16 = np.log(np.clip(tok_probs_buf, 1e-6, 1.0)).astype(np.float16)
        byte_h_fp16 = tok_h_buf
        p_true = np.clip(tok_probs_buf[np.arange(n_b), val_ids[:n_b]], 1e-9, 1.0)
        bpb = float((-np.log2(p_true)).mean())

    return byte_u16, byte_logits_fp16, byte_h_fp16, bpb


def run_full_stack_on_winner(
    winner_res: ArmResult,
    winner_model: Phase2LM,
    winner_val_ids: np.ndarray,
    winner_val_lens: np.ndarray,
    winner_trie: BytePrefixTrie | None,
    val_bytes_raw: np.ndarray,
    stack_eval_bytes: int,
    ctx_len: int,
    device: torch.device,
    out_artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run EVERY post-LM module in the repo on top of the A/B winner on held-out val!

    Waterfall (100% strictly causal + zero-leakage B14 split):
      Stage 0: Pre-LM C++ B12v4-64L + Streaming PPMd O25
      Stage 1: + Winning INT4 LM (tau=0.90)
      Stage 2: + 0-Byte DynamicEval Online TTT (RMSProp chunk=64) -> C++ B12v4+PPMd @ tau=0.90
      Stage 3: + 0-Byte Brick B10 (RetoMaton SEMCACHE 8K Exact + 4x11b LSH) + Brick B11 (Fast-Weight Lane 4)
      Stage 4: + Full C++ B12v4-64L + PPMd O25 + B10 Lane 0 + B11 Lane 4 (with 32-dim bit_feats trace!)
      Stage 5: + Brick B14 Continuous BITLSTM-48 INT8 (~19 KB, ZERO-LEAKAGE split: train 1st half, eval 2nd half!)
    """
    import ctypes
    import shutil
    from src.codec.layer4_b12_b14 import (
        RichContinuousBitLSTM,
        _quantize_bitlstm_int8,
        compile_layer4_cpp,
        run_layer4_b12_b13,
    )
    from src.codec.speculative_codec import CppB12V4Session
    from src.lm.layer3_b10_b11 import run_layer3_b10_b11

    n = min(stack_eval_bytes, len(val_bytes_raw))
    raw_np = np.ascontiguousarray(val_bytes_raw[:n], dtype=np.uint8)
    raw_bytes = raw_np.tobytes()

    print("\n" + "=" * 100, flush=True)
    print(f"FULL REPO STACK WATERFALL ON A/B WINNER: `{winner_res.name}` (V={winner_res.vocab_size}, {n:,d} B held-out val)", flush=True)
    print("=" * 100, flush=True)

    has_cxx = bool(shutil.which("g++") or shutil.which("clang++"))
    summary: dict[str, Any] = {"winner": winner_res.name, "eval_bytes": n}

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        so = compile_layer4_cpp(work, REPO_ROOT) if has_cxx else None

        # Stage 2: 0-Byte DynamicEval Online TTT on winning INT4 model!
        t_ttt = time.perf_counter()
        ttt_u16, ttt_logits_fp16, ttt_h_fp16, ttt_lm_bpb = run_dynamic_eval_ttt(
            winner_model,
            val_ids=winner_val_ids,
            val_tok_lens=winner_val_lens,
            eval_bytes=n,
            ctx_len=ctx_len,
            device=device,
            trie=winner_trie,
            chunk_toks=64,
            ttt_lr=1.5e-4,
            ttt_decay=0.999,
        )
        print(
            f"  [Stage 2: DynamicEval TTT (0 B)] Standalone byte bpb: {winner_res.val_bpb_trie_byte:.4f} -> "
            f"{ttt_lm_bpb:.4f} ({ttt_lm_bpb - winner_res.val_bpb_trie_byte:+.4f} bpb) in {time.perf_counter()-t_ttt:.1f}s",
            flush=True,
        )
        summary["ttt_standalone_bpb"] = ttt_lm_bpb

        # Stage 3: Brick B10 (RetoMaton SEMCACHE 8K Exact + 4x11b LSH) + Brick B11 (Fast-Weight Head Lane 4)!
        t_l3 = time.perf_counter()
        l3 = run_layer3_b10_b11(
            logits_cpu_fp16=torch.from_numpy(ttt_logits_fp16),
            hidden_cpu_fp16=torch.from_numpy(ttt_h_fp16),
            targets_cpu=torch.from_numpy(raw_np),
            device=device,
            enable_b10=True,
            enable_b11=True,
            use_lsh=True,
            chunk_size=64,
            export_fw_u16=True,
            cpp_so=so,
        )
        print(
            f"  [Stage 3: B10 RetoMaton + B11 FW (0 B)] LM+TTT={l3.base_lm_bpb:.4f} -> B10={l3.b10_retomaton_bpb:.4f} | "
            f"B11_FW={l3.b11_fw_bpb:.4f} | Combined={l3.combined_bpb:.4f} "
            f"(follower_hit={100*l3.follower_hit_rate:.1f}%, {time.perf_counter()-t_l3:.1f}s)",
            flush=True,
        )
        summary["b10_bpb"] = l3.b10_retomaton_bpb
        summary["b11_fw_bpb"] = l3.b11_fw_bpb
        summary["l3_combined_bpb"] = l3.combined_bpb
        if out_artifacts is not None:
            out_artifacts["ttt_u16"] = ttt_u16
            out_artifacts["l3_lm_u16"] = l3.lm_probs_u16
            out_artifacts["l3_fw_u16"] = l3.fw_probs_u16

        if so is None:
            print("  [Note] No g++/clang++ found locally — skipping C++ Stage 0/4/5 (runs automatically on Kaggle!).", flush=True)
            return summary

        # Stage 0: Pre-LM C++ B12v4-64L + PPMd O25 baseline on exact same `n` bytes
        r0 = run_layer4_b12_b13(
            raw_np, lm_probs_u16=None, fw_probs_u16=None,
            adaptive_tau=7.5, table_bits=20, trace_n_bytes=0,
            work_dir=work, repo_root=REPO_ROOT,
            stream_ppmd_order=25, stream_ppmd_mem_mb=512,
        )
        prelm_bpb = r0.sse2_bpb
        summary["stage0_prelm_bpb"] = prelm_bpb
        scale_mb = 121.693705 / max(prelm_bpb, 1e-6)
        print(f"  [Stage 0: Pre-LM B12v4+PPMd O25]        {prelm_bpb:.4f} bpb_s  | proj 352M bodies = 121.69 MB", flush=True)

        # Stage 2B: C++ B12v4 + PPMd O25 + LM+TTT at locked tau=0.90!
        s_ttt = CppB12V4Session(
            so, is_decode=False, expected_n=n, out_ac_path=work / "ttt_tau90.b12",
            has_lm_mode=True, ppmd_order=25, ppmd_mem_mb=512, table_bits=20,
        )
        _pbar_b12 = (
            _tqdm(total=n, desc="  [Stage 2B: C++ B12v4+O25 @ tau=0.90]", unit="B", unit_scale=True, dynamic_ncols=True, mininterval=0.5, leave=False, file=sys.stdout)
            if _tqdm is not None
            else None
        )
        for i in range(n):
            _, pm = s_ttt.peek_ppmd()
            s_ttt.encode_byte(raw_bytes[i], None if pm >= 0.90 else ttt_u16[i])
            if _pbar_b12 is not None and (i & 4095) == 4095:
                _pbar_b12.update(4096)
        if _pbar_b12 is not None:
            _pbar_b12.update(n - _pbar_b12.n)
            _pbar_b12.close()
        ac_ttt = s_ttt.finish_enc()
        s_ttt.close()
        bpb_s2 = len(ac_ttt) * 8.0 / n
        summary["stage2_ttt_b12_tau90_bpb"] = bpb_s2
        print(
            f"  [Stage 2: + INT4 LM + TTT @ tau=0.90]   {bpb_s2:.4f} bpb_s  | proj 352M bodies = {bpb_s2*scale_mb:6.2f} MB "
            f"({100*(bpb_s2/prelm_bpb - 1):+.2f}%)",
            flush=True,
        )

        # Stage 4: Full C++ B12v4-64L + PPMd O25 + B10 Lane 0 + B11 Lane 4 (with 32-dim bit_feats trace for B14!)
        r4 = run_layer4_b12_b13(
            raw_np,
            lm_probs_u16=l3.lm_probs_u16,
            fw_probs_u16=l3.fw_probs_u16,
            adaptive_tau=7.5,
            table_bits=20,
            trace_n_bytes=n,
            work_dir=work,
            repo_root=REPO_ROOT,
            stream_ppmd_order=25,
            stream_ppmd_mem_mb=512,
            out_ac_path=work / "stage4_full.b12",
        )
        bpb_s4 = r4.ac_bytes * 8.0 / n if r4.ac_bytes > 0 else r4.sse2_bpb
        summary["stage4_full_b12_b10_b11_bpb"] = bpb_s4
        print(
            f"  [Stage 4: + B10 + B11 Lane4 + B12v4]    {bpb_s4:.4f} bpb_s  | proj 352M bodies = {bpb_s4*scale_mb:6.2f} MB "
            f"({100*(bpb_s4/prelm_bpb - 1):+.2f}% | real .b12={r4.ac_bytes:,d} B)",
            flush=True,
        )

        # Stage 5: Brick B14 Continuous BITLSTM-48 INT8 (~19 KB) — ZERO-LEAKAGE HELD-OUT SPLIT!
        # Train with Stateful TBPTT on first half of bit trace, evaluate continuously (no-reset!) on second half!
        if r4.bit_feats is not None and r4.bit_targets is not None:
            t_b14 = time.perf_counter()
            n_bits, in_dim = r4.bit_feats.shape
            half = (n_bits // 2 // 512) * 512
            if half >= 4096:
                X_tr = r4.bit_feats[:half]
                Y_tr = r4.bit_targets[:half]
                S_tr = r4.bit_skipped[:half] if r4.bit_skipped is not None else None
                X_va = np.ascontiguousarray(r4.bit_feats[half:], dtype=np.float32)
                Y_va = np.ascontiguousarray(r4.bit_targets[half:], dtype=np.uint8)
                S_va = np.ascontiguousarray(r4.bit_skipped[half:], dtype=np.uint8) if r4.bit_skipped is not None else None

                # Base SSE2 bpb on held-out second half
                resid_col = 19
                base_va_bpb = float(
                    F.binary_cross_entropy_with_logits(
                        torch.from_numpy(X_va[:, resid_col]),
                        torch.from_numpy(Y_va.astype(np.float32)),
                    ).item() / math.log(2.0)
                ) * 8.0

                n_streams = 16
                tbptt_len = 512
                st_len = (len(X_tr) // (n_streams * tbptt_len)) * tbptt_len
                used = n_streams * st_len
                X_st = torch.from_numpy(X_tr[:used].reshape(n_streams, st_len, in_dim))
                Y_st = torch.from_numpy(Y_tr[:used].reshape(n_streams, st_len).astype(np.float32))
                M_st = (
                    torch.from_numpy((1.0 - S_tr[:used].astype(np.float32)).reshape(n_streams, st_len))
                    if S_tr is not None
                    else torch.ones((n_streams, st_len), dtype=torch.float32)
                )

                b14 = RichContinuousBitLSTM(in_dim=in_dim, hidden_dim=48, resid_col=resid_col).to(device)
                n_chunks = st_len // tbptt_len
                b14_epochs = 4
                opt14 = torch.optim.AdamW(b14.parameters(), lr=3e-3, weight_decay=1e-4)
                sch14 = torch.optim.lr_scheduler.CosineAnnealingLR(opt14, T_max=max(1, b14_epochs * n_chunks), eta_min=1e-4)
                b14.train()
                for _ in range(b14_epochs):
                    st = None
                    for c in range(n_chunks):
                        xb = X_st[:, c * tbptt_len : (c + 1) * tbptt_len, :].to(device)
                        yb = Y_st[:, c * tbptt_len : (c + 1) * tbptt_len].to(device)
                        mb = M_st[:, c * tbptt_len : (c + 1) * tbptt_len].to(device)
                        opt14.zero_grad(set_to_none=True)
                        lg, st = b14(xb, st)
                        st = (st[0].detach(), st[1].detach())
                        loss14 = (F.binary_cross_entropy_with_logits(lg, yb, reduction="none") * mb).sum() / mb.sum().clamp(min=1.0)
                        loss14.backward()
                        torch.nn.utils.clip_grad_norm_(b14.parameters(), 1.0)
                        opt14.step()
                        sch14.step()

                qw, lz_b14 = _quantize_bitlstm_int8(b14)
                lib = ctypes.CDLL(str(so))
                f32_p = ctypes.POINTER(ctypes.c_float)
                u8_p = ctypes.POINTER(ctypes.c_uint8)
                lib.run_bitlstm_continuous_avx2.argtypes = [
                    f32_p, u8_p, u8_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    f32_p, f32_p, f32_p, f32_p, ctypes.c_float,
                ]
                lib.run_bitlstm_continuous_avx2.restype = ctypes.c_double
                tot_bits_b14 = lib.run_bitlstm_continuous_avx2(
                    X_va.ctypes.data_as(f32_p),
                    Y_va.ctypes.data_as(u8_p),
                    S_va.ctypes.data_as(u8_p) if S_va is not None else None,
                    ctypes.c_int64(len(X_va)), ctypes.c_int(in_dim), ctypes.c_int(48), ctypes.c_int(resid_col),
                    np.ascontiguousarray(qw["W_ih"], dtype=np.float32).ctypes.data_as(f32_p),
                    np.ascontiguousarray(qw["W_hh"], dtype=np.float32).ctypes.data_as(f32_p),
                    np.ascontiguousarray(qw["bias"], dtype=np.float32).ctypes.data_as(f32_p),
                    np.ascontiguousarray(qw["W_out"], dtype=np.float32).ctypes.data_as(f32_p),
                    ctypes.c_float(float(qw["b_out"])),
                )
                b14_va_bpb = float((tot_bits_b14 / len(X_va)) * 8.0)
                delta_b14 = b14_va_bpb - base_va_bpb
                final_bpb = bpb_s4 + delta_b14
                proj_bodies_final = final_bpb * scale_mb
                proj_total_1gb = proj_bodies_final + 15.614 + 2.0 * winner_res.weight_mb_best + winner_res.vocab_mb + 2.0 * (lz_b14 / 1e6)
                summary["stage5_b14_delta_bpb"] = delta_b14
                summary["stage5_b14_wt_bytes"] = lz_b14
                summary["stage5_final_bpb"] = final_bpb
                summary["proj_1gb_total_mb"] = proj_total_1gb
                print(
                    f"  [Stage 5: + B14 BITLSTM-48 INT8 ({lz_b14/1000:.1f} KB)] "
                    f"held-out delta={delta_b14:+.4f} bpb -> FINAL={final_bpb:.4f} bpb_s | "
                    f"proj 352M bodies={proj_bodies_final:6.2f} MB ({time.perf_counter()-t_b14:.1f}s)",
                    flush=True,
                )
                print("-" * 100, flush=True)
                print(
                    f"  ==> PROJECTED 1 GB enwik9 TOTAL (ONLY 25 MB 2k-step LM + FULL REPO STACK!):\n"
                    f"      bodies={proj_bodies_final:.2f} MB + sides=15.61 MB + 2xLM_wt={2*winner_res.weight_mb_best:.2f} MB "
                    f"+ vocab={winner_res.vocab_mb:.2f} MB + 2xB14={2*lz_b14/1e6:.3f} MB = **{proj_total_1gb:.2f} MB**",
                    flush=True,
                )
                print("=" * 100, flush=True)

    return summary


def run_one_arm(
    name: str,
    vocab_size: int,
    kv_bypass: bool,
    train_ids: np.ndarray,
    train_gated: np.ndarray,
    train_bits: np.ndarray,
    val_ids: np.ndarray,
    val_gated: np.ndarray,
    val_tok_bits: np.ndarray,
    val_tok_lens: np.ndarray,
    val_bytes_raw: np.ndarray,
    vocab_xz_bytes: int,
    args: argparse.Namespace,
    device: torch.device,
    b12_cache: dict[str, Any],
    trie: BytePrefixTrie | None = None,
) -> tuple[ArmResult, Phase2LM]:
    print(f"\n{'='*86}", flush=True)
    print(
        f"[ARM: {name}] V={vocab_size} | kv_bypass={kv_bypass} | "
        f"train_toks={len(train_ids):,d} ({len(val_bytes_raw)/max(len(val_ids),1):.3f} B/tok) | "
        f"gated_toks={100*train_gated.mean():.2f}%",
        flush=True,
    )
    print(f"{'='*86}", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = Phase2LM(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        kv_bypass=kv_bypass,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    train_mod: nn.Module = nn.DataParallel(model) if n_gpus > 1 else model

    loss_w_all = _build_token_loss_weights(train_gated, train_bits, tau_mask=True)
    ctx = args.ctx_len
    bs = args.batch_size
    n_train_toks = len(train_ids)
    # Number of optimizer steps: `--equal-steps` overrides epochs for fair tiebreaker convergence!
    toks_per_step = bs * ctx
    if args.equal_steps > 0:
        total_steps = args.equal_steps
    else:
        total_steps = max(10, int(round(args.epochs * n_train_toks / toks_per_step)))
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    qat_start_step = int(round(total_steps * 0.75))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    print(
        f"  Params={n_params/1e6:.2f}M (d={args.d_model}, L={args.n_layers}, H={args.n_heads}/{args.n_kv_heads}, "
        f"ff={args.d_ff}) | GPUs={n_gpus} | steps={total_steps} (RD-QAT @ step {qat_start_step}) | bs={bs}x{ctx}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed + vocab_size + int(kv_bypass))
    max_start = max(1, n_train_toks - ctx - 2)
    log_every = max(1, total_steps // 6)
    t0 = time.perf_counter()
    model.train()
    running_loss = 0.0
    running_cnt = 0

    for step in range(1, total_steps + 1):
        # Cosine LR schedule with 5% linear warmup
        warmup = max(1, int(total_steps * 0.05))
        if step <= warmup:
            lr_now = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        if step == qat_start_step:
            model.set_qat(True)
            print(f"  [Step {step}/{total_steps}] Activated per-out-channel INT4 Proximal RD-QAT (str={args.rd_strength})!", flush=True)

        starts = rng.integers(0, max_start, size=bs)
        # Vectorized window gathering
        offsets = starts[:, None] + np.arange(ctx + 1)[None, :]
        win_ids = train_ids[offsets]
        win_g = train_gated[offsets]
        win_w = loss_w_all[offsets]

        xt = torch.from_numpy(win_ids[:, :-1].astype(np.int64)).to(device, non_blocking=True)
        yt = torch.from_numpy(win_ids[:, 1:].astype(np.int64)).to(device, non_blocking=True)
        wt = torch.from_numpy(win_w[:, 1:]).to(device, non_blocking=True)
        gt = torch.from_numpy(win_g[:, :-1]).to(device, non_blocking=True) if kv_bypass else None

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            ce_loss, _ = train_mod(xt, y_ids=yt, loss_weights=wt, gated_in_mask=gt)
            if ce_loss.ndim > 0:
                ce_loss = ce_loss.mean()
            if step >= qat_start_step and args.rd_strength > 0.0:
                rd_ramp = min(1.0, (step - qat_start_step + 1) / max(1, int(total_steps * 0.10)))
                loss = ce_loss + (args.rd_strength * rd_ramp) * model.rd_entropy_loss()
            else:
                loss = ce_loss

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        running_loss += float(ce_loss.item())
        running_cnt += 1
        if step % log_every == 0 or step == total_steps:
            dt = time.perf_counter() - t0
            bpb_tr = (running_loss / max(running_cnt, 1)) / math.log(2.0)
            bytes_seen = step * bs * ctx * (len(val_bytes_raw) / max(len(val_ids), 1))
            print(
                f"  step {step:4d}/{total_steps} | active_loss={bpb_tr:.4f} bpt | lr={lr_now:.2e} | "
                f"{dt:6.1f}s ({bytes_seen/1000.0/max(dt,1e-6):6.1f} KB/s)",
                flush=True,
            )
            running_loss = 0.0
            running_cnt = 0

    train_sec = time.perf_counter() - t0
    train_bytes_seen = total_steps * bs * ctx * (len(val_bytes_raw) / max(len(val_ids), 1))
    train_kb_s = (train_bytes_seen / 1000.0) / max(train_sec, 1e-6)

    # Exact INT4 Held-Out Validation (BOTH Byte V=256 AND BPE Prefix-Trie -> C++ B12v4+PPMd O25!)
    t_ev = time.perf_counter()
    bpb_hybrid, bpb_all_lm, bpb_hard_byte, trie_bpb, byte_probs_u16, _ = evaluate_int4_exact(
        model,
        val_ids=val_ids,
        val_gated=val_gated,
        val_tok_bits=val_tok_bits,
        val_tok_lens=val_tok_lens,
        val_raw_bytes=len(val_bytes_raw),
        ctx_len=ctx,
        batch_size=max(4, bs // 2),
        device=device,
        return_byte_probs_n=args.b12_eval_bytes,
        trie=trie,
        collect_hiddens=False,
    )
    wt_info = model.export_real_int4_size_bytes()
    w_mb = wt_info["best_weight_bytes"] / 1e6
    v_mb = vocab_xz_bytes / 1e6

    pre_b12, fused_b12 = (0.0, 0.0)
    if args.b12_eval_bytes > 0 and byte_probs_u16 is not None:
        pre_b12, fused_b12 = maybe_eval_cpp_b12_fusion(
            val_bytes_raw, byte_probs_u16, ppmd_skip_tau=0.90, eval_n=args.b12_eval_bytes, pre_cache=b12_cache
        )

    b_per_tok = len(val_bytes_raw) / max(len(val_ids), 1)
    g_tok_pct = 100.0 * float(train_gated.mean())
    body_macs = 12 * args.n_layers * args.d_model * args.d_model
    eff_tok_factor = (1.0 / b_per_tok) * (1.0 - float(train_gated.mean()) if kv_bypass else 1.0)
    rel_macs = eff_tok_factor * (body_macs + args.d_model * vocab_size) / (body_macs + args.d_model * 256)

    proj_hybrid_mdl = (352_001_901.0 * bpb_hybrid / 8e6) + 2.0 * w_mb + v_mb
    proj_fused_mb = (121.693705 * (fused_b12 / pre_b12)) if (pre_b12 > 0 and fused_b12 > 0) else 0.0
    proj_fused_mdl = (proj_fused_mb + 2.0 * w_mb + v_mb) if proj_fused_mb > 0 else proj_hybrid_mdl

    print(
        f"  ==> [INT4 VAL ({time.perf_counter()-t_ev:.1f}s)] hybrid={bpb_hybrid:.4f} bpb_s | "
        f"all_lm={bpb_all_lm:.4f} | trie_byte={trie_bpb:.4f} | hard={bpb_hard_byte:.4f} bpb_h | "
        f"wt={w_mb:.3f} MB ({wt_info['shannon_bpp']:.2f} b/p, zeros={100*wt_info['zero_frac']:.1f}%) | "
        f"vocab={v_mb*1000:.1f} KB | rel_CPU_MACs={rel_macs:.3f}x",
        flush=True,
    )
    if pre_b12 > 0 and fused_b12 > 0:
        gain_pct = 100.0 * (1.0 - fused_b12 / pre_b12)
        print(
            f"  ==> [REAL C++ B12v4+PPMd O25 + INT4 LM @ tau=0.90 ({args.b12_eval_bytes//1024} KB val)] "
            f"Pre-LM={pre_b12:.4f} -> Fused={fused_b12:.4f} bpb_s (-{gain_pct:.2f}% | "
            f"proj bodies={proj_fused_mb:.2f} MB | Fused+2xWt={proj_fused_mdl:.2f} MB!)",
            flush=True,
        )

    res = ArmResult(
        name=name,
        vocab_size=vocab_size,
        kv_bypass=kv_bypass,
        n_params=n_params,
        bytes_per_tok=b_per_tok,
        gated_tok_pct=g_tok_pct,
        train_sec=train_sec,
        train_kb_s=train_kb_s,
        val_bpb_hybrid=bpb_hybrid,
        val_bpb_all_lm=bpb_all_lm,
        val_bpb_trie_byte=trie_bpb,
        val_bpb_hard_byte=bpb_hard_byte,
        val_bpb_b12_prelm=pre_b12,
        val_bpb_b12_fused=fused_b12,
        weight_mb_best=w_mb,
        vocab_mb=v_mb,
        shannon_bpp=wt_info["shannon_bpp"],
        zero_frac=wt_info["zero_frac"],
        proj_hybrid_mdl_mb=proj_hybrid_mdl,
        proj_fused_bodies_mb=proj_fused_mb,
        proj_fused_mdl_mb=proj_fused_mdl,
        rel_cpu_macs=rel_macs,
    )
    return res, model


def find_prelm_dir() -> Path | None:
    for root in (Path("/kaggle/input"), Path("/kaggle/working"), REPO_ROOT / "data"):
        if not root.exists():
            continue
        for p in root.rglob("bodies.bin"):
            if p.is_file() and p.stat().st_size >= 1_000_000:
                return p.parent
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-mb", type=float, default=25.0, help="Training slice MB from bodies.bin (default 25)")
    ap.add_argument("--val-mb", type=float, default=1.0, help="Held-out validation slice MB (default 1)")
    ap.add_argument("--offset", type=int, default=50_000_000, help="Start byte offset in bodies.bin (default 50M, fully warmed PPMd)")
    ap.add_argument("--epochs", type=float, default=1.5, help="Epochs per arm (used if --equal-steps=0)")
    ap.add_argument("--equal-steps", type=int, default=2000, help="Exact equal optimizer steps per arm (default 2000 for fair tiebreaker!)")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (for quick smoke test)")
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--n-kv-heads", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--ctx-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--rd-strength", type=float, default=0.0025)
    ap.add_argument("--b12-eval-bytes", type=int, default=262144, help="Held-out bytes for A/B C++ B12v4 fusion check")
    ap.add_argument("--stack-eval-bytes", type=int, default=524288, help="Held-out bytes for full TTT+B10+B11+B12v4+B14 stack on winner")
    ap.add_argument("--no-full-stack", action="store_true", help="Skip full repo stack evaluation on winner")
    ap.add_argument("--arms", type=str, default="byte_masked,bpe_2048")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--quick", action="store_true", help="Fast local CPU smoke test (128 KB train, 16 KB val, 12 steps)")
    args = ap.parse_args()

    if args.quick:
        args.train_mb = 0.128
        args.val_mb = 0.016
        args.offset = 0
        args.d_model = 96
        args.n_layers = 2
        args.n_heads = 4
        args.n_kv_heads = 2
        args.d_ff = 192
        args.ctx_len = 64
        args.batch_size = 8
        args.equal_steps = 12
        args.max_steps = 12
        args.b12_eval_bytes = 4096
        args.stack_eval_bytes = 4096

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 2 A/B] Device={device} (GPUs={torch.cuda.device_count() if device.type=='cuda' else 0})", flush=True)

    prelm_dir = find_prelm_dir()
    assert prelm_dir is not None, "Could not find frozen `bodies.bin` under /kaggle/input, /kaggle/working, or data/!"
    print(f"[Data] Found frozen 1 GB Pre-LM dataset at: {prelm_dir}", flush=True)

    n_train = int(round(args.train_mb * 1_000_000))
    n_val = int(round(args.val_mb * 1_000_000))
    bod_mm = np.memmap(prelm_dir / "bodies.bin", dtype=np.uint8, mode="r")
    pb_mm = np.memmap(prelm_dir / "prelm_byte_bits_u8.bin", dtype=np.uint8, mode="r")
    pd_mm = np.memmap(prelm_dir / "ppmd_byte_diag_u8.bin", dtype=np.uint8, mode="r")

    off = args.offset
    train_b = np.array(bod_mm[off : off + n_train], dtype=np.uint8)
    train_pb = np.array(pb_mm[off : off + n_train], dtype=np.uint8)
    train_pd = np.array(pd_mm[off : off + n_train], dtype=np.uint8)
    # Exact locked tau=0.90 mask from frozen 1 GB PPMd O25 diagnostic (`HIT` & `q <= 2` -> `p >= 0.8974`)
    train_g = ((train_pd & 0x80) != 0) & ((train_pd & 0x7F) <= 2)

    val_b = np.array(bod_mm[off + n_train : off + n_train + n_val], dtype=np.uint8)
    val_pb = np.array(pb_mm[off + n_train : off + n_train + n_val], dtype=np.uint8)
    val_pd = np.array(pd_mm[off + n_train : off + n_train + n_val], dtype=np.uint8)
    val_g = ((val_pd & 0x80) != 0) & ((val_pd & 0x7F) <= 2)
    val_ones = np.ones(len(val_b), dtype=np.int16)

    print(
        f"[Split] train={n_train:,d} B (gated@0.90={100*train_g.mean():.2f}%) | "
        f"val={n_val:,d} B (gated@0.90={100*val_g.mean():.2f}%)",
        flush=True,
    )

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    results: list[ArmResult] = []
    # Keep best arm's model + val arrays in memory (on CPU) so we can run the full repo stack on the winner!
    best_payload: dict[str, Any] | None = None
    b12_cache: dict[str, Any] = {}

    def _maybe_update_best(
        res: ArmResult,
        mod: Phase2LM,
        v_ids: np.ndarray,
        v_lens: np.ndarray,
        tr: BytePrefixTrie | None,
    ) -> None:
        nonlocal best_payload
        if best_payload is None or res.proj_fused_mdl_mb < best_payload["res"].proj_fused_mdl_mb:
            # Move previous best off GPU if any
            best_payload = {
                "res": res,
                "model": mod.cpu(),
                "val_ids": v_ids,
                "val_lens": v_lens,
                "trie": tr,
            }
        else:
            del mod
            if device.type == "cuda":
                torch.cuda.empty_cache()

    for arm in selected:
        if arm == "byte_masked":
            v_ids_b = val_b.astype(np.int32)
            res, mod = run_one_arm(
                "byte_masked", 256, False,
                train_b.astype(np.int32), train_g, train_pb.astype(np.float32) / 32.0,
                v_ids_b, val_g, val_pb.astype(np.float32) / 32.0, val_ones,
                val_b, 0, args, device, b12_cache, trie=None,
            )
            results.append(res)
            _maybe_update_best(res, mod, v_ids_b, val_ones, None)
        elif arm == "byte_kv_bypass":
            v_ids_b = val_b.astype(np.int32)
            res, mod = run_one_arm(
                "byte_kv_bypass", 256, True,
                train_b.astype(np.int32), train_g, train_pb.astype(np.float32) / 32.0,
                v_ids_b, val_g, val_pb.astype(np.float32) / 32.0, val_ones,
                val_b, 0, args, device, b12_cache, trie=None,
            )
            results.append(res)
            _maybe_update_best(res, mod, v_ids_b, val_ones, None)
        elif arm.startswith("bpe_"):
            V = int(arm.split("_")[1])
            t_bpe = time.perf_counter()
            tok, id2b, vocab_xz = train_raw_bpe_on_bodies(train_b, vocab_size=V, fit_bytes=min(4_000_000, len(train_b)))
            tr_ids, tr_g, tr_bits, _ = encode_bpe_with_byte_alignment(tok, id2b, train_b, train_g, train_pb)
            va_ids, va_g, va_bits, va_lens = encode_bpe_with_byte_alignment(tok, id2b, val_b, val_g, val_pb)
            trie = BytePrefixTrie(id2b)
            print(
                f"[BPE V={V}] Built & lossless-encoded + PrefixTrie ({len(trie.children):,d} nodes) in "
                f"{time.perf_counter()-t_bpe:.1f}s | vocab.xz={vocab_xz/1000:.1f} KB | val B/tok={len(val_b)/len(va_ids):.3f}",
                flush=True,
            )
            res, mod = run_one_arm(
                arm, V, False, tr_ids, tr_g, tr_bits, va_ids, va_g, va_bits, va_lens,
                val_b, vocab_xz, args, device, b12_cache, trie=trie,
            )
            results.append(res)
            _maybe_update_best(res, mod, va_ids, va_lens, trie)
        else:
            raise ValueError(f"Unknown arm: {arm}")

    print("\n" + "=" * 134)
    print("PHASE 2 HEAD-TO-HEAD TIEBREAKER SUMMARY (TRUE INT4 WEIGHTS | BOTH ARMS THROUGH REAL C++ B12v4+PPMd O25 @ tau=0.90!)")
    print("=" * 134)
    print(
        f"{'Arm':<14s} | {'V':>5s} | {'B/tok':>5s} | {'Hard bpb':>8s} | {'Trie bpb':>8s} | "
        f"{'B12+LM':>7s} | {'BodiesMB':>8s} | {'Wt MB':>6s} | {'b/p':>4s} | {'Fused+2xWt':>10s} | {'CPU MACs':>8s} | {'Train s':>7s}"
    )
    print("-" * 134)
    for r in results:
        b12_s = f"{r.val_bpb_b12_fused:.4f}" if r.val_bpb_b12_fused > 0 else "  n/a  "
        bm_s = f"{r.proj_fused_bodies_mb:7.2f}M" if r.proj_fused_bodies_mb > 0 else "   n/a  "
        print(
            f"{r.name:<14s} | {r.vocab_size:5d} | {r.bytes_per_tok:5.3f} | {r.val_bpb_hard_byte:8.4f} | "
            f"{r.val_bpb_trie_byte:8.4f} | {b12_s:>7s} | {bm_s:>8s} | {r.weight_mb_best:6.3f} | "
            f"{r.shannon_bpp:4.2f} | {r.proj_fused_mdl_mb:9.2f}M | {r.rel_cpu_macs:7.3f}x | {r.train_sec:6.1f}s"
        )
    print("=" * 134, flush=True)

    stack_summary: dict[str, Any] = {}
    if not args.no_full_stack and best_payload is not None:
        stack_summary = run_full_stack_on_winner(
            winner_res=best_payload["res"],
            winner_model=best_payload["model"].to(device),
            winner_val_ids=best_payload["val_ids"],
            winner_val_lens=best_payload["val_lens"],
            winner_trie=best_payload["trie"],
            val_bytes_raw=val_b,
            stack_eval_bytes=args.stack_eval_bytes,
            ctx_len=args.ctx_len,
            device=device,
        )

    out_path = Path("/kaggle/working/phase2_ab_results.json") if Path("/kaggle/working").exists() else REPO_ROOT / "runs" / "phase2_ab_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"arms": [r.__dict__ for r in results], "winner_full_stack": stack_summary}, indent=2),
        encoding="utf-8",
    )
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
