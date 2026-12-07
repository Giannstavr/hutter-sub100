"""Custom Path A Transformer: Bricks B5 + B6 + B7 + B8 + B9.

Implements every Layer-2 Transformer advantage of cmix-neif 2.0 in a clean,
zero-dependency PyTorch module designed for fast GPU training and fast 1-core CPU decoding:
  - B5: Attention Residuals (AttnRes, Kimi Team) — learned softmax depth mix over prior sublayers
  - B6: Value Embeddings (Modded-NanoGPT) + Shared KV (Multi-Query Attention, 1 KV head)
  - B7: Rich Per-Byte Inputs — full 256-way PPMd projection + Match-Channel (byte + length)
  - B8: Hybrid Chunked Gated Linear Attention (KDA-style, O(1) CPU decode) + RoPE MQA Window
  - B9: 2-Phase Proximal RD-QAT (INT4 {-7..7} STE + outlier-preserving entropy loss + real weight sizing)
"""

from __future__ import annotations

import lzma
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantization import Q_MAX, Q_MIN, quantize_per_in_channel, soft_weight_entropy_loss


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class QATLinear(nn.Linear):
    """Fast nn.Linear that toggles symmetric INT4 (-7..7) per-in-channel RD-QAT cleanly."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.qat_active: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_active:
            w_q, _ = quantize_per_in_channel(self.weight)
            return F.linear(x, w_q.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
        return F.linear(x, self.weight, self.bias)

    def rd_entropy_loss(self) -> torch.Tensor:
        return soft_weight_entropy_loss(self.weight)


# ---------------------------------------------------------------------------
# B5: Attention Residuals (AttnRes)
# ---------------------------------------------------------------------------
class DepthQuery(nn.Module):
    """Learned softmax mixture over earlier sublayer outputs (zero-init -> uniform start).

    Uses pre-normalized `sources_normed` so RMS normalization is O(L) instead of O(L^2).
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d_model))

    def forward(self, sources: list[torch.Tensor], sources_normed: list[torch.Tensor] | None = None) -> torch.Tensor:
        # sources: list of K tensors each [B, T, D]
        if len(sources) == 1:
            return sources[0]
        V = torch.stack(sources, dim=0)  # [K, B, T, D]
        if sources_normed is not None:
            V_norm = torch.stack(sources_normed, dim=0)  # [K, B, T, D]
            scores = torch.matmul(V_norm.float(), self.w.float())  # [K, B, T]
        else:
            inv_rms = torch.rsqrt(V.float().pow(2).mean(dim=-1) + 1e-6)  # [K, B, T]
            scores = torch.matmul(V.float(), self.w.float()) * inv_rms  # [K, B, T]
        attn = F.softmax(scores, dim=0).to(V.dtype)  # [K, B, T]
        return (attn.unsqueeze(-1) * V).sum(dim=0)


# ---------------------------------------------------------------------------
# RoPE helpers
# ---------------------------------------------------------------------------
def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    theta = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, theta)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


# ---------------------------------------------------------------------------
# B6: RoPE Multi-Query Attention (Shared 1 KV Head) + Value Embeddings
# ---------------------------------------------------------------------------
class MQARoPEWindowMixer(nn.Module):
    """Grouped-Query Attention (n_kv_heads=2 by default) + Value Embeddings + RoPE."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int = 0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        # Use full MHA at small scale (d<=256) for max capacity, GQA-2 at large scale (d>256) for KV-cache savings
        if n_kv_heads <= 0:
            n_kv_heads = n_heads if d_model <= 256 else 2
        self.n_kv_heads = n_kv_heads if (n_heads % n_kv_heads == 0) else 1
        self.n_rep = n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        self.norm = RMSNorm(d_model)
        self.q_proj = QATLinear(d_model, d_model, bias=False)
        self.kv_proj = QATLinear(d_model, 2 * self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = QATLinear(d_model, d_model, bias=False)
        # B6: Value Embedding (Modded-NanoGPT) — start gate low (-3.0 -> 4.7%) so step 0 stays clean!
        self.val_emb = nn.Embedding(256, self.n_kv_heads * self.head_dim)
        nn.init.normal_(self.val_emb.weight, std=0.02)
        self.ve_gate = nn.Parameter(torch.tensor(-3.0))

    def forward(
        self,
        x: torch.Tensor,
        tok_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        kv = self.kv_proj(h).view(B, T, 2, self.n_kv_heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)  # [B, H_kv, T, D]
        v = kv[:, :, 1].transpose(1, 2)  # [B, H_kv, T, D]

        # Mix learned Value Embedding into KV heads
        g = torch.sigmoid(self.ve_gate)
        ve = self.val_emb(tok_ids).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2).to(v.dtype)
        v = (1.0 - g) * v + g * ve

        q = _apply_rope(q, cos[:, :, :T, :], sin[:, :, :T, :])
        k = _apply_rope(k, cos[:, :, :T, :], sin[:, :, :T, :])
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(y.transpose(1, 2).contiguous().view(B, T, C))


# ---------------------------------------------------------------------------
# B8: Chunked Gated Linear Attention (KDA-style, O(1) CPU decode, fast T4 GPU!)
# ---------------------------------------------------------------------------
class ChunkedGatedLinearMixer(nn.Module):
    """Exact strictly-causal Chunked Gated Linear Attention (C=64).

    Recurrence per head:
        S_t = alpha_t * S_{t-1} + (beta_t * k_t)^T v_t
        o_t = q_t @ S_t
    where alpha_t = exp(log_g_t) in (0, 1) is a data-dependent decay gate.
    Computed exactly in parallel within chunks of C=64 and recurrently across T/C chunks!
    """

    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size

        self.norm = RMSNorm(d_model)
        self.qkv_proj = QATLinear(d_model, 3 * d_model, bias=False)
        # Per-head log-decay gate and write-strength beta
        self.gate_proj = QATLinear(d_model, 2 * n_heads, bias=True)
        # Initialize decay bias positive so initial retention alpha ~ 0.90 (long memory!)
        nn.init.zeros_(self.gate_proj.weight)
        with torch.no_grad():
            self.gate_proj.bias[:n_heads].fill_(2.2)   # sigmoid(2.2) ~ 0.90
            self.gate_proj.bias[n_heads:].fill_(-0.5)  # beta ~ 0.38
        self.out_norm = RMSNorm(d_model)
        self.out_proj = QATLinear(d_model, d_model, bias=False)
        self.register_buffer(
            "_causal_mask",
            torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        cs = self.chunk_size
        orig_dtype = x.dtype

        # Pad T to multiple of chunk_size if needed
        pad = (cs - (T % cs)) % cs
        if pad > 0:
            x = F.pad(x, (0, 0, 0, pad))
        Tp = x.shape[1]
        n_chunks = Tp // cs

        h = self.norm(x)
        qkv = self.qkv_proj(h).view(B, Tp, 3, H, D)
        q, k, v = qkv.unbind(dim=2)  # [B, Tp, H, D]
        # Unit-norm q & k_unit; write key scaled by beta/cs guarantees ||K_write^T @ K_unit||_2 <= 1 (ZERO NaN!)
        q = F.normalize(q.float(), dim=-1)
        k_unit = F.normalize(k.float(), dim=-1)
        v = v.float()

        gb = self.gate_proj(h).float()  # [B, Tp, 2*H]
        log_alpha = F.logsigmoid(gb[..., :H])           # [B, Tp, H] in (-inf, 0)
        beta = torch.sigmoid(gb[..., H:]).unsqueeze(-1) # [B, Tp, H, 1] in (0, 1)
        k_write = k_unit * (beta * (1.0 / float(cs)))
        k_intra = k_unit * (beta * (1.0 / math.sqrt(float(D))))

        # Reshape into [B, H, n_chunks, cs, D]
        q_c = q.transpose(1, 2).view(B, H, n_chunks, cs, D)
        ku_c = k_unit.transpose(1, 2).view(B, H, n_chunks, cs, D)
        kw_c = k_write.transpose(1, 2).view(B, H, n_chunks, cs, D)
        ki_c = k_intra.transpose(1, 2).view(B, H, n_chunks, cs, D)
        v_c = v.transpose(1, 2).view(B, H, n_chunks, cs, D)
        la_c = log_alpha.transpose(1, 2).view(B, H, n_chunks, cs)

        # Cumulative log-decay within each chunk: cum[t] = sum_{i=0..t} log_alpha[i]
        cum = torch.cumsum(la_c, dim=-1)  # [B, H, n_chunks, cs]

        # Intra-chunk causal decay matrix: D[i, j] = exp(cum[i] - cum[j]) for i >= j else 0
        diff = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).clamp(min=-20.0, max=0.0)
        decay_intra = torch.where(self._causal_mask, torch.exp(diff), torch.zeros_like(diff))

        # Intra-chunk causal attention weights on T4 FP16 Tensor Cores (q_c, ki_c are bounded in [-1, 1]!)
        qk_raw = torch.matmul(q_c.to(orig_dtype), ki_c.transpose(-1, -2).to(orig_dtype)).float()
        qk = qk_raw * decay_intra

        # Hoist ALL per-chunk decay multiplies outside the loop + fuse [q_decayed; k_decayed] into 1 matmul!
        chunk_total_decay = torch.exp(cum[..., -1].clamp(min=-20.0)).unsqueeze(-1).unsqueeze(-1)
        q_decay = torch.exp(cum.clamp(min=-20.0)).unsqueeze(-1)
        k_decay = torch.exp((cum[..., -1:] - cum).clamp(min=-20.0, max=0.0)).unsqueeze(-1)
        qk_cat = torch.cat([q_c * q_decay, ku_c * q_decay], dim=-2)  # [B, H, n_chunks, 2*cs, D]
        kw_dec_t = (kw_c * k_decay).transpose(-1, -2)                # [B, H, n_chunks, D, cs]

        # Spectrally-stable inter-chunk Delta-Rule KDA loop (||kwc^T @ kuc||_2 <= 1 guaranteed, S stays FP32!)
        S = torch.zeros(B, H, D, D, device=x.device, dtype=torch.float32)
        o_chunks = []
        for ci in range(n_chunks):
            o_inter, v_pred = torch.matmul(qk_cat[:, :, ci], S).chunk(2, dim=-2)
            v_delta = v_c[:, :, ci] - v_pred
            o_intra_d = torch.matmul(qk[:, :, ci], v_delta)
            o_chunks.append(o_intra_d + o_inter)
            kv_chunk = torch.matmul(kw_dec_t[:, :, ci], v_delta)
            S = S * chunk_total_decay[:, :, ci] + kv_chunk

        out = torch.stack(o_chunks, dim=2).view(B, H, Tp, D).transpose(1, 2).contiguous().view(B, Tp, C)
        if pad > 0:
            out = out[:, :T, :]
        return self.out_proj(self.out_norm(out.to(orig_dtype)))


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.w12 = QATLinear(d_model, 2 * d_mlp, bias=False)
        self.w3 = QATLinear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, g = self.w12(self.norm(x)).chunk(2, dim=-1)
        return self.w3(F.silu(u) * g)


class HybridBlock(nn.Module):
    """Single Transformer block: either KDA Linear Attention (B8) or MQA RoPE Window (B6), + SwiGLU MLP."""

    def __init__(self, d_model: int, n_heads: int, d_mlp: int, is_linear: bool) -> None:
        super().__init__()
        self.is_linear = is_linear
        self.mixer = ChunkedGatedLinearMixer(d_model, n_heads) if is_linear else MQARoPEWindowMixer(d_model, n_heads)
        self.mlp = SwiGLUMLP(d_model, d_mlp)


# ---------------------------------------------------------------------------
# Full B5 + B6 + B7 + B8 + B9 Model
# ---------------------------------------------------------------------------
class HybridLoopedResidualByteLM(nn.Module):
    """Custom Path A Hybrid Looped Byte LM combining Bricks B5, B6, B7, B8, and B9."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        d_mlp: int = 576,
        n_unique_layers: int = 3,
        n_loops: int = 3,
        max_seq_len: int = 1024,
        use_hybrid_kda: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_unique_layers = n_unique_layers
        self.n_loops = n_loops
        self.max_seq_len = max_seq_len

        # B7: Rich Per-Byte Inputs (Token + Full 256-way PPMd + Match Byte + Match Len + Top-2 PPMd Verify)
        self.tok_emb = nn.Embedding(256, d_model)
        self.ppmd_proj = QATLinear(256, d_model, bias=False)
        self.prior_feat_proj = nn.Linear(3, d_model, bias=False)
        self.match_byte_emb = nn.Embedding(256, d_model)
        self.match_len_emb = nn.Embedding(16, d_model)
        nn.init.normal_(self.match_byte_emb.weight, std=0.02)
        nn.init.normal_(self.match_len_emb.weight, std=0.02)
        # Upgrade A: Shared-tok_emb PPMd Top-1/Top-2 Verification Scales (zero-init -> clean start, 0 vocab bloat!)
        self.ppmd_top1_scale = nn.Parameter(torch.zeros(d_model))
        self.ppmd_top2_scale = nn.Parameter(torch.zeros(d_model))

        # B8: True Delta-Rule KDA 3:1 hybrid (3 Delta-KDA layers : 1 RoPE Window layer, exact cmix-neif 2.0 ratio!)
        blocks = []
        for idx in range(n_unique_layers):
            if use_hybrid_kda:
                is_lin = ((idx + 1) % 4 != 0) if n_unique_layers >= 4 else ((idx + 1) % n_unique_layers != 0)
            else:
                is_lin = False
            blocks.append(HybridBlock(d_model, n_heads, d_mlp, is_linear=is_lin))
        self.blocks = nn.ModuleList(blocks)

        # Per-loop conditioning + B5 Gated Attention Residuals (preserves exact identity skip at step 0!)
        n_eff = n_unique_layers * n_loops
        self.loop_emb = nn.Parameter(torch.zeros(n_loops, 1, 1, d_model))
        self.q_mixer = nn.ModuleList([DepthQuery(d_model) for _ in range(n_eff)])
        self.g_mixer = nn.Parameter(torch.zeros(n_eff))
        self.q_final = DepthQuery(d_model)
        self.g_final = nn.Parameter(torch.zeros(1))

        self.final_norm = RMSNorm(d_model)
        self.lm_head = QATLinear(d_model, 256, bias=True)
        # Upgrade A: Per-Byte Dynamic Trust Gate alpha_t (zero-init -> exact alpha_t = 1.0000 at step 0!)
        self.prior_alpha_bias = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.alpha_gate = nn.Linear(d_model + 6, 1, bias=True)
        nn.init.zeros_(self.alpha_gate.weight)
        nn.init.zeros_(self.alpha_gate.bias)

        # Zero-init lm_head so step 0 == exact PPMd!
        nn.init.zeros_(self.lm_head.weight)
        nn.init.zeros_(self.lm_head.bias)

        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None

    def set_qat(self, active: bool) -> None:
        for m in self.modules():
            if isinstance(m, QATLinear):
                m.qat_active = active

    def rd_entropy_loss(self) -> torch.Tensor:
        loss = torch.tensor(0.0, device=self.prior_alpha_bias.device)
        for m in self.modules():
            if isinstance(m, QATLinear):
                loss = loss + m.rd_entropy_loss()
        return loss

    def _get_rope(self, T: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cos is None or self._cos.device != device or self._cos.shape[2] < T:
            self._cos, self._sin = _build_rope_cache(max(T, self.max_seq_len), self.head_dim, device)
        return self._cos, self._sin

    def forward_with_hidden(
        self,
        x: torch.Tensor,
        log_p_prior: torch.Tensor,
        prior_feats: torch.Tensor,
        match_bytes: torch.Tensor,
        match_lens: torch.Tensor,
        return_fw_hidden: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Forward pass returning (logits, h_final) or (logits, h_final, h_fw_4block)."""
        B, T = x.shape
        cos, sin = self._get_rope(T, x.device)
        emb_dtype = self.tok_emb.weight.dtype

        # Upgrade A: Strictly-causal PPMd Top-1 & Top-2 Verification Embeddings (shared tok_emb!)
        top2_ids = torch.topk(log_p_prior, k=2, dim=-1, sorted=True).indices  # [B, T, 2]
        e_top1 = self.tok_emb(top2_ids[..., 0])
        e_top2 = self.tok_emb(top2_ids[..., 1])
        p1 = prior_feats[..., 0:1].to(emb_dtype)
        p2 = prior_feats[..., 1:2].to(emb_dtype)

        # B7: Normalized log-prior input in [-1, 0] projected into d_model + Match channel + PPMd Top-2 Verify
        lp_in = (log_p_prior.clamp(min=-8.0, max=0.0) * (1.0 / 8.0)).to(emb_dtype)
        h0 = (
            self.tok_emb(x)
            + self.ppmd_proj(lp_in)
            + self.prior_feat_proj(prior_feats.to(emb_dtype))
            + self.match_byte_emb(match_bytes)
            + self.match_len_emb(match_lens)
            + (p1 * self.ppmd_top1_scale.to(emb_dtype)) * e_top1
            + (p2 * self.ppmd_top2_scale.to(emb_dtype)) * e_top2
        )

        # B5: Gated Attention Residuals with O(L) cached RMS-normalized sources!
        h = h0
        sources: list[torch.Tensor] = [h0]
        sources_normed: list[torch.Tensor] = [
            h0 * torch.rsqrt(h0.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(h0.dtype)
        ]
        eff_idx = 0
        for lp in range(self.n_loops):
            for blk in self.blocks:
                if len(sources) > 1:
                    h_in = h + self.g_mixer[eff_idx] * (self.q_mixer[eff_idx](sources, sources_normed) - h) + self.loop_emb[lp]
                else:
                    h_in = h + self.loop_emb[lp]
                if blk.is_linear:
                    m_out = blk.mixer(h_in)
                else:
                    m_out = blk.mixer(h_in, x, cos, sin)
                h = h + m_out
                mlp_out = blk.mlp(h)
                h = h + mlp_out
                sources.append(h)
                sources_normed.append(
                    h * torch.rsqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(h.dtype)
                )
                eff_idx += 1

        h_out = h + self.g_final * (self.q_final(sources, sources_normed) - h)
        h_final = self.final_norm(h_out)

        # Upgrade A: Semantic agreement with PPMd Top-1/Top-2 + Per-Byte Dynamic Trust Gate alpha_t!
        h_unit = F.normalize(h_final.float(), dim=-1)
        agree1 = (h_unit * F.normalize(e_top1.float(), dim=-1)).sum(dim=-1, keepdim=True)
        agree2 = (h_unit * F.normalize(e_top2.float(), dim=-1)).sum(dim=-1, keepdim=True)
        ml_f = match_lens.float().unsqueeze(-1) * (1.0 / 15.0)
        gate_in = torch.cat([h_final.float(), prior_feats.float(), agree1, agree2, ml_f], dim=-1)
        alpha_t = F.softplus(self.prior_alpha_bias.float() + self.alpha_gate(gate_in).float()).clamp(min=0.05, max=3.0)

        logits = alpha_t * log_p_prior.float() + self.lm_head(h_final).float()
        if return_fw_hidden:
            # Gap #5: 4-Block Multi-Layer Fast-Weight representation (last 4 blocks averaged & RMS-normed!)
            last4 = sources[-4:] if len(sources) >= 4 else sources
            h_fw = F.normalize(torch.stack(last4, dim=0).mean(dim=0).float(), dim=-1).to(h_final.dtype)
            return logits, h_final, h_fw
        return logits, h_final

    def forward(
        self,
        x: torch.Tensor,
        log_p_prior: torch.Tensor,
        prior_feats: torch.Tensor,
        match_bytes: torch.Tensor,
        match_lens: torch.Tensor,
        targets: torch.Tensor | None = None,
        surprise_beta: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard forward() supporting BOTH inference `(logits, h_final)` AND DataParallel
        in-GPU loss `(train_ce_1d, exact_ce_1d)` (eliminates 40 MB/step GPU1<->GPU0 PCIe logits copy!).
        """
        logits, h_final = self.forward_with_hidden(x, log_p_prior, prior_feats, match_bytes, match_lens)
        if targets is not None:
            per_tok = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1), reduction="none")
            exact_ce = per_tok.mean()
            if surprise_beta > 0.0:
                p1_flat = prior_feats[..., 0].float().reshape(-1).clamp(0.0, 1.0)
                w = 1.0 + float(surprise_beta) * (1.0 - p1_flat)
                train_ce = (per_tok * w).sum() / w.sum().clamp(min=1.0)
            else:
                train_ce = exact_ce
            return train_ce.unsqueeze(0), exact_ce.unsqueeze(0)
        return logits, h_final


# ---------------------------------------------------------------------------
# B9: Exact Measured Compressed Weight Size (Shannon + Real LZMA-9 on INT4)
# ---------------------------------------------------------------------------
@dataclass
class WeightSizeReport:
    total_params: int
    quant_params: int
    fp16_params: int
    shannon_bpb_per_qparam: float
    zero_frac: float
    exact_1x_shannon_bytes: int
    exact_2x_shannon_bytes: int
    exact_1x_lzma_bytes: int
    exact_2x_lzma_bytes: int


def measure_exact_weight_size(model: HybridLoopedResidualByteLM) -> WeightSizeReport:
    """Measure exact real compressed weight size (both Shannon theoretical & actual LZMA-9)."""
    q_chunks: list[np.ndarray] = []
    fp16_bytes = 0
    total_params = 0
    quant_params = 0
    fp16_params = 0

    quant_param_ids: set[int] = set()
    for m in model.modules():
        if isinstance(m, QATLinear):
            quant_param_ids.add(id(m.weight))
            _, q_int = quantize_per_in_channel(m.weight.detach().float())
            q_np = q_int.cpu().numpy().astype(np.int8).ravel()
            q_chunks.append(q_np)
            quant_params += q_np.size
            # Per-input-channel fp16 scale overhead
            fp16_bytes += m.in_features * 2

    for p in model.parameters():
        total_params += p.numel()
        if id(p) not in quant_param_ids:
            fp16_params += p.numel()
            fp16_bytes += p.numel() * 2

    all_q = np.concatenate(q_chunks) if q_chunks else np.zeros(1, dtype=np.int8)
    counts = np.bincount(all_q.astype(np.int32) - Q_MIN, minlength=15).astype(np.float64)
    probs = counts[counts > 0] / counts.sum()
    h_bits = float(-np.sum(probs * np.log2(probs)))
    zero_frac = float(counts[-Q_MIN] / counts.sum())

    shannon_q_bytes = int(math.ceil(quant_params * h_bits / 8.0))
    # Actual lossless LZMA-9 compression of quantized int8 array (+ fp16 params/scales)
    lzma_q_bytes = len(lzma.compress(all_q.tobytes(), preset=9))

    # Also compress fp16 non-quantized params with LZMA-9 (embeddings/norms)
    fp16_blobs = []
    for p in model.parameters():
        if id(p) not in quant_param_ids:
            fp16_blobs.append(p.detach().cpu().to(torch.float16).numpy().tobytes())
    fp16_lzma = len(lzma.compress(b"".join(fp16_blobs), preset=9)) + sum(
        m.in_features * 2 for m in model.modules() if isinstance(m, QATLinear)
    )

    ex_1x_sh = shannon_q_bytes + fp16_lzma
    ex_1x_lz = lzma_q_bytes + fp16_lzma
    return WeightSizeReport(
        total_params=total_params,
        quant_params=quant_params,
        fp16_params=fp16_params,
        shannon_bpb_per_qparam=h_bits,
        zero_frac=zero_frac,
        exact_1x_shannon_bytes=ex_1x_sh,
        exact_2x_shannon_bytes=2 * ex_1x_sh,
        exact_1x_lzma_bytes=ex_1x_lz,
        exact_2x_lzma_bytes=2 * ex_1x_lz,
    )


def export_int4_weights_dict(model: HybridLoopedResidualByteLM) -> dict[str, dict[str, np.ndarray]]:
    """Export exact INT4 (-7..7) per-in-channel quantized weights & fp16 scales for offline C++/PyTorch reuse."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for name, m in model.named_modules():
        if isinstance(m, QATLinear):
            w_fp = m.weight.detach().float()
            _, q_int = quantize_per_in_channel(w_fp)
            # Recover per-in-channel scale s_j = max(|w[:, j]|) / Q_MAX
            scale = w_fp.abs().amax(dim=0).clamp(min=1e-8) / float(Q_MAX)
            out[name] = {
                "q_int8": q_int.cpu().numpy().astype(np.int8),
                "scale_fp16": scale.cpu().to(torch.float16).numpy(),
            }
    return out
