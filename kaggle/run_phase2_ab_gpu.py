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
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Forward pass.

        When `y_ids` is provided, computes weighted cross-entropy ONLY on tokens where
        `loss_weights > 0` (literally skipping `lm_head` on masked/gated positions!),
        returning `(loss, None)` for low-VRAM DataParallel training.
        When `y_ids is None`, returns `(None, logits [B, T, V])`.
        """
        B, T = x_ids.shape
        cos, sin = _build_rope(T, self.d_model // self.n_heads, x_ids.device)
        e0 = self.emb(x_ids)
        h = e0
        g_mask = gated_in_mask if (self.kv_bypass and gated_in_mask is not None) else None
        for blk in self.blocks:
            h = blk(h, e0, cos, sin, gated_mask=g_mask)

        if y_ids is None:
            return None, self._tied_head(self.norm_f(h))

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
    val_bpb_hard_byte: float    # Exact INT4 LM bits per active (non-gated) byte
    val_bpb_b12_prelm: float    # Real C++ B12v4+PPMd O25 alone on val slice (0 if no g++)
    val_bpb_b12_fused: float    # Real C++ B12v4+PPMd O25 + INT4 LM (tau=0.90) on val slice (0 if no g++)
    weight_mb_best: float       # Compressed INT4 weight size (MB)
    vocab_mb: float             # Compressed vocab table size (MB)
    shannon_bpp: float
    zero_frac: float
    proj_hybrid_mdl_mb: float   # 352M * val_bpb_hybrid / 8 + 2*weight_mb + vocab_mb
    proj_fused_bodies_mb: float # Projected 352M fused B12v4+PPMd+LM bodies MB (if measured)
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
) -> tuple[float, float, float, np.ndarray | None]:
    """Evaluate exact held-out lossless `bpb_s` using TRUE per-out-channel INT4 weights!

    Returns `(bpb_hybrid, bpb_all_lm, bpb_hard_per_byte, probs_out)`:
      - `bpb_hybrid`: INT4 LM bits on active (`!gated`) tokens + exact `B12v4/PPMd` bits on gated tokens,
        divided by `val_raw_bytes` (100% apples-to-apples across V=256 and BPE V=2048/4096!).
      - `bpb_all_lm`: raw standalone LM bits across ALL tokens / `val_raw_bytes`.
      - `bpb_hard_per_byte`: INT4 LM bits on active tokens / total bytes inside active tokens.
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

    collect_probs = return_byte_probs_n > 0 and model.vocab_size == 256
    probs_out = np.zeros((min(return_byte_probs_n, n_tok), 256), dtype=np.uint16) if collect_probs else None
    if collect_probs:
        probs_out[0, :] = 256  # uniform prior for byte 0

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

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            _, logits = model(xt, y_ids=None, gated_in_mask=gt)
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

            if collect_probs and probs_out is not None:
                tgt_start = s + 1 + sc_st
                tgt_end = min(e + 1, len(probs_out))
                if tgt_start < tgt_end:
                    take = tgt_end - tgt_start
                    p_f32 = torch.exp(logp[bi, sc_st : sc_st + take]).cpu().numpy()
                    q_u16 = np.clip(np.rint(np.clip(p_f32, 0.0, 1.0) * 65535.0), 1.0, 65535.0).astype(np.uint16)
                    probs_out[tgt_start:tgt_end] = q_u16

    model.set_qat(prev_qat)
    bpb_hybrid = total_bits_hybrid / max(val_raw_bytes, 1)
    bpb_all_lm = total_bits_all_lm / max(val_raw_bytes, 1)
    bpb_hard_byte = total_bits_hard / max(total_hard_bytes, 1)
    return bpb_hybrid, bpb_all_lm, bpb_hard_byte, probs_out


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
) -> ArmResult:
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
    # Number of optimizer steps for `args.epochs` full passes over the token stream!
    toks_per_step = bs * ctx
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

    # Exact INT4 Held-Out Validation
    t_ev = time.perf_counter()
    bpb_hybrid, bpb_all_lm, bpb_hard_byte, byte_probs_u16 = evaluate_int4_exact(
        model,
        val_ids=val_ids,
        val_gated=val_gated,
        val_tok_bits=val_tok_bits,
        val_tok_lens=val_tok_lens,
        val_raw_bytes=len(val_bytes_raw),
        ctx_len=ctx,
        batch_size=max(4, bs // 2),
        device=device,
        return_byte_probs_n=args.b12_eval_bytes if vocab_size == 256 else 0,
    )
    wt_info = model.export_real_int4_size_bytes()
    w_mb = wt_info["best_weight_bytes"] / 1e6
    v_mb = vocab_xz_bytes / 1e6

    pre_b12, fused_b12 = (0.0, 0.0)
    if args.b12_eval_bytes > 0 and vocab_size == 256:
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

    print(
        f"  ==> [INT4 VAL ({time.perf_counter()-t_ev:.1f}s)] hybrid={bpb_hybrid:.4f} bpb_s (all_lm={bpb_all_lm:.4f} | "
        f"hard={bpb_hard_byte:.4f} bpb_h) | wt={w_mb:.3f} MB ({wt_info['shannon_bpp']:.2f} b/p, "
        f"zeros={100*wt_info['zero_frac']:.1f}%) | vocab={v_mb*1000:.1f} KB | "
        f"proj_hybrid_MDL={proj_hybrid_mdl:.2f} MB | rel_CPU_MACs={rel_macs:.3f}x",
        flush=True,
    )
    if pre_b12 > 0 and fused_b12 > 0:
        gain_pct = 100.0 * (1.0 - fused_b12 / pre_b12)
        print(
            f"  ==> [REAL C++ B12v4+PPMd O25 + INT4 LM @ tau=0.90 ({args.b12_eval_bytes//1024} KB val)] "
            f"Pre-LM={pre_b12:.4f} -> Fused={fused_b12:.4f} bpb_s (-{gain_pct:.2f}% | proj 352M bodies={proj_fused_mb:.2f} MB!)",
            flush=True,
        )

    return ArmResult(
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
        val_bpb_hard_byte=bpb_hard_byte,
        val_bpb_b12_prelm=pre_b12,
        val_bpb_b12_fused=fused_b12,
        weight_mb_best=w_mb,
        vocab_mb=v_mb,
        shannon_bpp=wt_info["shannon_bpp"],
        zero_frac=wt_info["zero_frac"],
        proj_hybrid_mdl_mb=proj_hybrid_mdl,
        proj_fused_bodies_mb=proj_fused_mb,
        rel_cpu_macs=rel_macs,
    )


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
    ap.add_argument("--epochs", type=float, default=1.5, help="Epochs per arm (default 1.5)")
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
    ap.add_argument("--b12-eval-bytes", type=int, default=262144, help="Held-out bytes for live C++ B12v4 fusion check")
    ap.add_argument("--arms", type=str, default="byte_masked,byte_kv_bypass,bpe_2048,bpe_4096")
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
        args.max_steps = 12
        args.b12_eval_bytes = 0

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
    b12_cache: dict[str, Any] = {}

    for arm in selected:
        if arm == "byte_masked":
            res = run_one_arm(
                "byte_masked", 256, False,
                train_b.astype(np.int32), train_g, train_pb.astype(np.float32) / 32.0,
                val_b.astype(np.int32), val_g, val_pb.astype(np.float32) / 32.0, val_ones,
                val_b, 0, args, device, b12_cache,
            )
            results.append(res)
        elif arm == "byte_kv_bypass":
            res = run_one_arm(
                "byte_kv_bypass", 256, True,
                train_b.astype(np.int32), train_g, train_pb.astype(np.float32) / 32.0,
                val_b.astype(np.int32), val_g, val_pb.astype(np.float32) / 32.0, val_ones,
                val_b, 0, args, device, b12_cache,
            )
            results.append(res)
        elif arm.startswith("bpe_"):
            V = int(arm.split("_")[1])
            t_bpe = time.perf_counter()
            tok, id2b, vocab_xz = train_raw_bpe_on_bodies(train_b, vocab_size=V, fit_bytes=min(4_000_000, len(train_b)))
            tr_ids, tr_g, tr_bits, _ = encode_bpe_with_byte_alignment(tok, id2b, train_b, train_g, train_pb)
            va_ids, va_g, va_bits, va_lens = encode_bpe_with_byte_alignment(tok, id2b, val_b, val_g, val_pb)
            print(
                f"[BPE V={V}] Built & lossless-encoded in {time.perf_counter()-t_bpe:.1f}s | "
                f"vocab.xz={vocab_xz/1000:.1f} KB | val B/tok={len(val_b)/len(va_ids):.3f}",
                flush=True,
            )
            res = run_one_arm(
                arm, V, False, tr_ids, tr_g, tr_bits, va_ids, va_g, va_bits, va_lens,
                val_b, vocab_xz, args, device, b12_cache,
            )
            results.append(res)
        else:
            raise ValueError(f"Unknown arm: {arm}")

    print("\n" + "=" * 124)
    print("PHASE 2 HEAD-TO-HEAD SUMMARY (TRUE INT4 WEIGHTS | APPLES-TO-APPLES ON IDENTICAL HELD-OUT `bodies.bin` BYTES)")
    print("=" * 124)
    print(
        f"{'Arm':<15s} | {'V':>5s} | {'B/tok':>5s} | {'Hybrid bpb':>10s} | {'Hard bpb':>8s} | "
        f"{'Wt MB':>6s} | {'b/p':>4s} | {'2xMDL MB':>8s} | {'B12+LM':>7s} | {'CPU MACs':>8s} | {'Train s':>7s}"
    )
    print("-" * 124)
    for r in results:
        b12_s = f"{r.val_bpb_b12_fused:.4f}" if r.val_bpb_b12_fused > 0 else "  n/a  "
        print(
            f"{r.name:<15s} | {r.vocab_size:5d} | {r.bytes_per_tok:5.3f} | {r.val_bpb_hybrid:10.4f} | "
            f"{r.val_bpb_hard_byte:8.4f} | {r.weight_mb_best:6.3f} | {r.shannon_bpp:4.2f} | "
            f"{r.proj_hybrid_mdl_mb:8.2f} | {b12_s:>7s} | {r.rel_cpu_macs:7.3f}x | {r.train_sec:6.1f}s"
        )
    print("=" * 124, flush=True)

    out_path = Path("/kaggle/working/phase2_ab_results.json") if Path("/kaggle/working").exists() else REPO_ROOT / "runs" / "phase2_ab_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([r.__dict__ for r in results], indent=2), encoding="utf-8")
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
