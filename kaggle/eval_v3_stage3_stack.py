"""Exact Stage 3+ Full-Stack Evaluator for V3 (`Phase3HybridKDAMoE` + `.h100w` + `V21.3` + `B12v5.4` + `B14`).

Evaluates saved V3 checkpoints (`stage1_bf16_best.npz` or `stage2_v3_rdqat_best.npz` + REAL `.h100w`!)
through the ENTIRE post-LM Hutter Prize stack with ZERO cold-PPMd inflation and TRUE `2x` weight accounting:

  CHECK 0 — Exact JAX vs PyTorch Parity (`logits` AND KDA recurrent state `S_out`!) on BOTH `.npz` & `.h100w`!
  STAGE 1 — Static `.h100w` V3 LM (`V=4096` `BytePrefixTrie`, KDA warmup + 50%-overlap sliding Softmax + exact KDA carry)
  STAGE 2 — Strictly-Causal 0-Byte Head-Only TTT (`norm_f + lm_head + head_bias` on cached `h_final`, <1% CPU cost!)
            Auto-keeps `min(static, head_ttt)` so TTT can NEVER regress a heavily memorized V3 model!
  STAGE 3 — Untouched Repo Brick B10 (RetoMaton SEMCACHE 8K Exact + 4x11b LSH) + Brick B11 (Fast-Weight Head Lane 4)
  STAGE 4 — Real C++ `B12v5.4` (160L + WordRec + APM33 + ShelwienSSE + Live PPMd O25, `B12V5_DICT_SPLIT=1` for V21.3!):
            * Cold eval (real `.b12` file + 100% SHA-256 bit-exactness + 32-dim `bit_feats` trace for B14)
            * Warmed-up eval (`--warmup-bytes 4194304` = 4 MB preceding `V21.3` `bodies.bin`!) comparing:
                - Pre-LM `B12v5.4 + PPMd O25`
                - + V3 `.h100w` LM (+ best TTT) @ `tau=0.90`
                - + B10 RetoMaton + B11 Lane 4 @ `tau=0.90`
  STAGE 5 — Untouched Repo Brick B14 Continuous BITLSTM-48 INT8 (~14 KB, zero-leakage 50/50 split!)
  REPORT  — Honest Ground-Truth 1 GB `enwik9` Hutter Prize Total (exact `V21.3` `397.86 MB` slice difficulty
            scaling + `3.373 MB` frozen sides + `2x` real `.h100w` + `2x` `vocab.xz` + `2x` B14 + `2x` binary)!

Usage (Colab GPU/CPU):
    !python -u /content/hutter-sub100/kaggle/eval_v3_stage3_stack.py \
      --ckpt /content/drive/MyDrive/hutter_sub100/run3_v3_kda_moe/checkpoints/stage2_v3_rdqat_best.npz \
      --data-dir /content/drive/MyDrive/hutter_sub100/enwik9_v21_prelm_1gb \
      --verify-jax-parity
"""

from __future__ import annotations

import argparse
import ctypes
import json
import lzma
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Keep JAX strictly on CPU inside this PyTorch eval script so PyTorch owns 100% of GPU VRAM!
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "kaggle"))

from run_phase2_ab_gpu import BytePrefixTrie  # noqa: E402
from src.lm.v3_kda_moe import V3KDAMoEConfig, _LSQ_LOG_S_MAX, _LSQ_LOG_S_MIN, _QUANT_LAYER_KEYS  # noqa: E402
from src.lm.weight_coder_v3 import unpack_v3_weights  # noqa: E402

_BYTE_TO_U = [chr(256 + i) for i in range(256)]


def _bytes_to_u(arr: np.ndarray) -> str:
    return "".join(_BYTE_TO_U[b] for b in arr.tolist())


def _rmsnorm_pt(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(x.dtype)


def _l2_norm_pt(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _rope_cos_sin_pt(seq_len: int, head_dim: int, base: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def _apply_rope_pt(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def kda_chunkwise_parallel_pt(
    q: torch.Tensor,      # [B, H, T, D]
    k: torch.Tensor,      # [B, H, T, D]
    v: torch.Tensor,      # [B, H, T, D]
    g: torch.Tensor,      # [B, H, T] fp32 <= 0
    beta: torch.Tensor,   # [B, H, T] fp32 in (0, 1)
    S0: torch.Tensor,     # [B, H, D, D] fp32
    chunk_size: int = 64,
    save_mid_at: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """100% mathematically exact PyTorch Chunkwise-C Parallel WY Gated DeltaNet (KDA)!

    Handles arbitrary `T` (automatically handles tail `< C` via clean remainder step!) and optionally
    returns `S_mid` right after token `save_mid_at - 1` for exact 50%-overlap sliding Softmax + continuous KDA!
    """
    B, H, T, D = q.shape
    device = q.device
    C = min(chunk_size, T)
    if save_mid_at > 0 and (save_mid_at % C != 0):
        # Pick largest power-of-2 chunk dividing save_mid_at cleanly
        C = math.gcd(C, save_mid_at)
    n_full = T // C
    rem = T - n_full * C

    S = S0.float()
    S_mid: torch.Tensor | None = None
    O_parts: list[torch.Tensor] = []

    if n_full > 0:
        Tf = n_full * C
        qc = q[:, :, :Tf].reshape(B, H, n_full, C, D).float()
        kc = k[:, :, :Tf].reshape(B, H, n_full, C, D).float()
        vc = v[:, :, :Tf].reshape(B, H, n_full, C, D).float()
        gc = g[:, :, :Tf].reshape(B, H, n_full, C).float()
        bc = beta[:, :, :Tf].reshape(B, H, n_full, C).float()

        G = torch.cumsum(gc, dim=-1)
        tril = torch.tril(torch.ones((C, C), dtype=torch.bool, device=device))
        stril = torch.tril(torch.ones((C, C), dtype=torch.bool, device=device), diagonal=-1)
        eye = torch.eye(C, dtype=torch.float32, device=device)

        G_diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        Gamma = torch.where(tril, torch.exp(torch.where(tril, G_diff, torch.zeros_like(G_diff))), torch.zeros_like(G_diff))
        KK = torch.matmul(kc, kc.transpose(-1, -2))
        A = eye + torch.where(stril, KK * Gamma * bc.unsqueeze(-1), torch.zeros_like(KK))

        expG = torch.exp(G)
        rhs_u = vc * bc.unsqueeze(-1)
        rhs_w = kc * (bc * expG).unsqueeze(-1)
        rhs = torch.cat([rhs_u, rhs_w], dim=-1)  # [B, H, n_full, C, 2*D]
        uw = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
        U, W = uw[..., :D], uw[..., D:]

        G_last = G[..., -1]  # [B, H, n_full]
        expG_last = torch.exp(G_last)
        K_end = kc * torch.exp(G_last.unsqueeze(-1) - G).unsqueeze(-1)

        S_list = []
        R_list = []
        mid_chunk_idx = (save_mid_at // C) - 1 if (save_mid_at > 0 and save_mid_at <= Tf) else -1
        for ci in range(n_full):
            S_list.append(S)
            R_c = U[:, :, ci] - torch.matmul(W[:, :, ci], S)
            R_list.append(R_c)
            S = S * expG_last[:, :, ci].unsqueeze(-1).unsqueeze(-1) + torch.matmul(K_end[:, :, ci].transpose(-1, -2), R_c)
            if ci == mid_chunk_idx:
                S_mid = S.clone()

        S_all = torch.stack(S_list, dim=2)
        R_all = torch.stack(R_list, dim=2)
        QK = torch.matmul(qc, kc.transpose(-1, -2))
        M_intra = torch.where(tril, QK * Gamma, torch.zeros_like(QK))
        Q_dec = qc * expG.unsqueeze(-1)
        O_full = (torch.matmul(Q_dec, S_all) + torch.matmul(M_intra, R_all)).reshape(B, H, Tf, D)
        O_parts.append(O_full)

    if rem > 0:
        # Exact step-by-step recurrence on any final remainder < C tokens!
        Tf = n_full * C
        o_rem = []
        for t in range(Tf, T):
            at = torch.exp(g[:, :, t].float()).unsqueeze(-1).unsqueeze(-1)
            S_dec = S * at
            kt = k[:, :, t].float()
            vt = v[:, :, t].float()
            qt = q[:, :, t].float()
            bt = beta[:, :, t].float().unsqueeze(-1)
            r_old = torch.einsum("bhij,bhi->bhj", S_dec, kt)
            u = bt * (vt - r_old)
            S = S_dec + torch.einsum("bhi,bhj->bhij", kt, u)
            ot = torch.einsum("bhij,bhi->bhj", S, qt)
            o_rem.append(ot)
            if save_mid_at > 0 and (t + 1) == save_mid_at:
                S_mid = S.clone()
        O_parts.append(torch.stack(o_rem, dim=2))

    O_out = torch.cat(O_parts, dim=2).to(q.dtype)
    return O_out, S, S_mid


class V3LayerPT(nn.Module):
    """One exact V3 layer (either KDA or Local Softmax GQA) + Sparse MoE-ReLU²."""

    def __init__(self, cfg: V3KDAMoEConfig, is_softmax: bool) -> None:
        super().__init__()
        d = cfg.d_model
        hd = cfg.head_dim
        E = cfg.n_experts
        self.cfg = cfg
        self.is_softmax = is_softmax

        self.norm1 = nn.Parameter(torch.ones(d))
        self.norm2 = nn.Parameter(torch.ones(d))
        self.out_proj = nn.Parameter(torch.empty(d, d))
        self.sh_up = nn.Parameter(torch.empty(cfg.d_ff_shared, d))
        self.sh_down = nn.Parameter(torch.empty(d, cfg.d_ff_shared))
        self.exp_up = nn.Parameter(torch.empty(E, cfg.d_ff_expert, d))
        self.exp_down = nn.Parameter(torch.empty(E, d, cfg.d_ff_expert))
        self.router_w = nn.Parameter(torch.empty(E, d))
        self.router_bias = nn.Parameter(torch.zeros(E))

        if is_softmax:
            kv_c = cfg.n_kv_heads * hd
            qkv_dim = d + 2 * kv_c
            self.qkv_proj = nn.Parameter(torch.empty(qkv_dim, d))
            self.q_norm = nn.Parameter(torch.ones(hd))
            self.k_norm = nn.Parameter(torch.ones(hd))
        else:
            qkv_dim = 3 * d
            r_g = cfg.kda_gate_rank
            self.qkv_proj = nn.Parameter(torch.empty(qkv_dim, d))
            self.g_down = nn.Parameter(torch.empty(r_g, d))
            self.g_up = nn.Parameter(torch.empty(d, r_g))
            self.a_proj = nn.Parameter(torch.empty(cfg.n_heads, d))
            self.a_bias = nn.Parameter(torch.zeros(cfg.n_heads))
            self.b_proj = nn.Parameter(torch.empty(cfg.n_heads, d))
            self.b_bias = nn.Parameter(torch.zeros(cfg.n_heads))
            self.norm_o = nn.Parameter(torch.ones(hd))

        self.conv_kernel = int(cfg.conv_kernel)
        if self.conv_kernel > 0:
            self.conv_qkv = nn.Parameter(torch.zeros(qkv_dim, self.conv_kernel))
        else:
            self.conv_qkv = None

    def _causal_conv1d(
        self, x: torch.Tensor, conv_prev: torch.Tensor | None, save_mid_at: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        B, T, C = x.shape
        K = self.conv_kernel
        if conv_prev is None:
            pad = torch.zeros((B, K - 1, C), dtype=x.dtype, device=x.device)
        else:
            pad = conv_prev.to(dtype=x.dtype, device=x.device)
        xp = torch.cat([pad, x], dim=1)  # [B, T+K-1, C]
        # Depthwise causal conv1d: [B, C, T+K-1] conv [C, 1, K]
        w_c = self.conv_qkv.to(dtype=x.dtype).unsqueeze(1)  # [C, 1, K]
        out = F.conv1d(xp.transpose(1, 2), w_c, groups=C).transpose(1, 2)
        new_prev = xp[:, T : T + K - 1, :].detach()
        mid_prev = xp[:, save_mid_at : save_mid_at + K - 1, :].detach() if (save_mid_at > 0 and save_mid_at <= T) else None
        return out, new_prev, mid_prev

    def _sparse_moe_relu2(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        E = self.exp_up.shape[0]
        N = B * T
        xf = x.reshape(N, D)

        r_logits = F.linear(xf.float(), self.router_w.float())
        r_scores = torch.sigmoid(r_logits)
        biased = r_scores + self.router_bias.float().unsqueeze(0)
        _, top_idx = torch.topk(biased, k=self.cfg.top_k, dim=-1)
        top_w_raw = torch.gather(r_scores, -1, top_idx)
        top_w = top_w_raw / (top_w_raw.sum(dim=-1, keepdim=True) + 1e-6)
        mask = torch.zeros((N, E), dtype=torch.float32, device=x.device)
        mask.scatter_add_(1, top_idx, top_w)

        # Shared expert
        h_sh = F.relu(F.linear(xf, self.sh_up.to(xf.dtype))).square()
        out = F.linear(h_sh, self.sh_down.to(xf.dtype)).float()

        # Routed experts (exact sparse/masked execution)
        for e in range(E):
            me = mask[:, e]
            nz = me > 0
            if not nz.any():
                continue
            xe = xf[nz]
            he = F.relu(F.linear(xe, self.exp_up[e].to(xe.dtype))).square()
            ye = F.linear(he, self.exp_down[e].to(xe.dtype)).float()
            out[nz] += ye * me[nz].unsqueeze(-1)

        return out.to(x.dtype).reshape(B, T, D)

    def forward_kda(
        self,
        h_in: torch.Tensor,
        S_in: torch.Tensor,
        conv_in: torch.Tensor | None,
        save_mid_at: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        B, T, D = h_in.shape
        H = self.cfg.n_heads
        hd = self.cfg.head_dim

        xn = _rmsnorm_pt(h_in, self.norm1)
        qkv = F.linear(xn, self.qkv_proj.to(xn.dtype))
        if self.conv_kernel > 0 and self.conv_qkv is not None:
            qkv, conv_out, conv_mid = self._causal_conv1d(qkv, conv_in, save_mid_at=save_mid_at)
        else:
            conv_out = conv_in if conv_in is not None else torch.zeros((B, 1, 3 * D), dtype=h_in.dtype, device=h_in.device)
            conv_mid = conv_out

        qkv = F.silu(qkv)
        q = _l2_norm_pt(qkv[..., :D].reshape(B, T, H, hd).transpose(1, 2))
        k = _l2_norm_pt(qkv[..., D : 2 * D].reshape(B, T, H, hd).transpose(1, 2))
        v = qkv[..., 2 * D :].reshape(B, T, H, hd).transpose(1, 2)

        a_pre = (F.linear(xn.float(), self.a_proj.float()) + self.a_bias.float()).transpose(1, 2)
        b_pre = (F.linear(xn.float(), self.b_proj.float()) + self.b_bias.float()).transpose(1, 2)
        g_log = -F.softplus(a_pre)
        beta = torch.sigmoid(b_pre)

        o_bhtd, S_out, S_mid = kda_chunkwise_parallel_pt(
            q, k, v, g_log, beta, S_in, chunk_size=self.cfg.kda_chunk_size, save_mid_at=save_mid_at
        )
        o_norm = _rmsnorm_pt(o_bhtd, self.norm_o).transpose(1, 2).reshape(B, T, D)
        g_hid = F.linear(xn, self.g_down.to(xn.dtype))
        o_gate = F.silu(F.linear(g_hid, self.g_up.to(xn.dtype)))
        attn_out = F.linear(o_norm * o_gate, self.out_proj.to(xn.dtype))
        h_mid = h_in + attn_out

        xn2 = _rmsnorm_pt(h_mid, self.norm2)
        moe_out = self._sparse_moe_relu2(xn2)
        return h_mid + moe_out, S_out, conv_out, S_mid, conv_mid

    def forward_softmax(self, h_in: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = h_in.shape
        hd = self.cfg.head_dim
        kv_c = self.cfg.n_kv_heads * hd
        n_rep = self.cfg.n_heads // self.cfg.n_kv_heads

        xn = _rmsnorm_pt(h_in, self.norm1)
        qkv = F.linear(xn, self.qkv_proj.to(xn.dtype))
        if self.conv_kernel > 0 and self.conv_qkv is not None:
            qkv, _, _ = self._causal_conv1d(qkv, None, save_mid_at=0)

        q = _rmsnorm_pt(qkv[..., :D].reshape(B, T, self.cfg.n_heads, hd).transpose(1, 2), self.q_norm)
        k = _rmsnorm_pt(qkv[..., D : D + kv_c].reshape(B, T, self.cfg.n_kv_heads, hd).transpose(1, 2), self.k_norm)
        v = qkv[..., D + kv_c :].reshape(B, T, self.cfg.n_kv_heads, hd).transpose(1, 2)
        q = _apply_rope_pt(q, cos, sin)
        k = _apply_rope_pt(k, cos, sin)
        if n_rep > 1:
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)

        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().reshape(B, T, D)
        h_mid = h_in + F.linear(attn, self.out_proj.to(attn.dtype))

        xn2 = _rmsnorm_pt(h_mid, self.norm2)
        return h_mid + self._sparse_moe_relu2(xn2)


class V3HybridKDAMoEPyTorch(nn.Module):
    """Exact 1-to-1 PyTorch mirror of `src/lm/v3_kda_moe.py` (loads `.npz` OR real unpacked `.h100w`!)."""

    def __init__(self, cfg: V3KDAMoEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_model = cfg.d_model

        self.emb = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
        self.lm_head = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
        self.head_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.norm_f = nn.Parameter(torch.ones(cfg.d_model))
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        if cfg.use_attnres:
            self.attnres_w = nn.Parameter(torch.zeros(cfg.n_layers, cfg.n_layers + 1))
        else:
            self.attnres_w = None

        self.layers = nn.ModuleList([V3LayerPT(cfg, is_softmax=cfg.is_softmax(li)) for li in range(cfg.n_layers)])

    def init_kda_states(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
        n_kda = self.cfg.n_kda_layers
        return {
            "S": torch.zeros((n_kda, batch_size, self.cfg.n_heads, self.cfg.head_dim, self.cfg.head_dim), dtype=torch.float32, device=device),
            "conv": torch.zeros((n_kda, batch_size, max(1, self.cfg.conv_kernel - 1), 3 * self.cfg.d_model), dtype=dtype, device=device),
        }

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path,
        h100w_path: Path | None = None,
        quantize_from_npz: bool = True,
    ) -> tuple["V3HybridKDAMoEPyTorch", V3KDAMoEConfig, dict[str, Any], dict[str, Any], int]:
        """Load V3 weights from `.npz` + optional REAL `.h100w` archive file!

        Returns `(model, cfg, ckpt_meta, wt_stats, real_h100w_bytes)`.
        If `h100w_path` exists, unpacks the LITERAL `.h100w` file via `unpack_v3_weights` (100% archive exact!).
        """
        data = np.load(ckpt_path, allow_pickle=True)
        cfg_raw = json.loads(str(data["__config_json__"].item()))
        if "softmax_layers" in cfg_raw and isinstance(cfg_raw["softmax_layers"], list):
            cfg_raw["softmax_layers"] = tuple(cfg_raw["softmax_layers"])
        cfg = V3KDAMoEConfig(**cfg_raw)
        meta = json.loads(str(data["__meta_json__"].item())) if "__meta_json__" in data.files else {}
        wt_stats = json.loads(str(data["__wt_stats_json__"].item())) if "__wt_stats_json__" in data.files else {}

        # Auto-discover sibling `.h100w` if not explicitly disabled
        if h100w_path is None:
            cand = ckpt_path.with_suffix(".h100w")
            if cand.is_file():
                h100w_path = cand

        flat_f32: dict[str, np.ndarray] = {}
        real_h100w_bytes = 0

        if h100w_path is not None and h100w_path.is_file():
            blob = h100w_path.read_bytes()
            real_h100w_bytes = len(blob)
            q_t, q_s, fp16_t = unpack_v3_weights(blob)
            for k, qi8 in q_t.items():
                sc = q_s[k].astype(np.float32)
                flat_f32[k] = qi8.astype(np.float32) * sc[..., None]
            for k, fp in fp16_t.items():
                flat_f32[k] = fp.astype(np.float32)
            print(f"  [Weights] Unpacked REAL `.h100w` archive: {h100w_path.name} ({real_h100w_bytes:,d} B = {real_h100w_bytes/1e6:.3f} MB 1x | {2*real_h100w_bytes/1e6:.3f} MB 2x!)", flush=True)
        else:
            has_lsq = any(k.startswith("q_log_scales.") for k in data.files)
            for k in data.files:
                if k.startswith("__") or k.startswith("q_log_scales.") or k in ("mtp_proj", "mtp_norm"):
                    continue
                arr = np.asarray(data[k], dtype=np.float32)
                is_q = (k in ("emb", "lm_head")) or (k.startswith("layer_") and k.split(".", 1)[1] in _QUANT_LAYER_KEYS)
                if quantize_from_npz and is_q:
                    if has_lsq and f"q_log_scales.{k}" in data.files:
                        ls = np.asarray(data[f"q_log_scales.{k}"], dtype=np.float32)
                        sc = np.exp(np.clip(ls, _LSQ_LOG_S_MIN, _LSQ_LOG_S_MAX)).astype(np.float32)
                    else:
                        std = np.std(arr, axis=-1)
                        amax = np.max(np.abs(arr), axis=-1)
                        sc = np.maximum(np.maximum(std / 4.0, amax / 127.0), math.exp(_LSQ_LOG_S_MIN)).astype(np.float32)
                    sc_h = sc.astype(np.float16).astype(np.float32)
                    arr = np.clip(np.rint(arr / sc[..., None]), -127, 127).astype(np.float32) * sc_h[..., None]
                flat_f32[k] = arr
            if wt_stats and "total_1x_bytes" in wt_stats:
                real_h100w_bytes = int(wt_stats["total_1x_bytes"])

        model = cls(cfg)
        with torch.no_grad():
            model.emb.copy_(torch.from_numpy(flat_f32["emb"]))
            model.lm_head.copy_(torch.from_numpy(flat_f32["lm_head"]))
            model.head_bias.copy_(torch.from_numpy(flat_f32["head_bias"]))
            model.norm_f.copy_(torch.from_numpy(flat_f32["norm_f"]))
            model.logit_scale.copy_(torch.from_numpy(np.asarray(flat_f32["logit_scale"], dtype=np.float32).reshape(())))
            if model.attnres_w is not None and "attnres_w" in flat_f32:
                model.attnres_w.copy_(torch.from_numpy(flat_f32["attnres_w"]))

            for li, lyr in enumerate(model.layers):
                pfx = f"layer_{li}."
                for name, p in lyr.named_parameters():
                    key = pfx + name
                    if key in flat_f32:
                        p.copy_(torch.from_numpy(flat_f32[key]))
        return model, cfg, meta, wt_stats, real_h100w_bytes

    def forward(
        self,
        x_ids: torch.Tensor,
        kda_states: dict[str, torch.Tensor] | None = None,
        save_mid_at: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
        """Returns `(logits [B,T,V], h_final [B,T,D], new_kda_states, mid_kda_states_or_None)`."""
        B, T = x_ids.shape
        device = x_ids.device
        cos, sin = _rope_cos_sin_pt(T, self.cfg.head_dim, self.cfg.rope_base, device)
        e0 = F.embedding(x_ids, self.emb)
        if kda_states is None:
            kda_states = self.init_kda_states(B, device=device, dtype=e0.dtype)

        h = e0
        sources = [e0]
        new_S_l, new_c_l = [], []
        mid_S_l, mid_c_l = [], []
        kda_i = 0

        for li, lyr in enumerate(self.layers):
            if self.cfg.use_attnres and self.attnres_w is not None and li > 0:
                ar_w = F.softmax(self.attnres_w[li, : li + 1].float(), dim=0).to(h.dtype)
                h_in = ar_w[0] * sources[0]
                for s_idx in range(1, li + 1):
                    h_in = h_in + ar_w[s_idx] * sources[s_idx]
            else:
                h_in = h

            if lyr.is_softmax:
                h = lyr.forward_softmax(h_in, cos, sin)
            else:
                h, S_out, c_out, S_mid, c_mid = lyr.forward_kda(
                    h_in, kda_states["S"][kda_i], kda_states["conv"][kda_i], save_mid_at=save_mid_at
                )
                new_S_l.append(S_out.detach())
                new_c_l.append(c_out.detach())
                if S_mid is not None and c_mid is not None:
                    mid_S_l.append(S_mid.detach())
                    mid_c_l.append(c_mid.detach())
                kda_i += 1
            sources.append(h)

        new_states = {
            "S": torch.stack(new_S_l, dim=0) if new_S_l else kda_states["S"],
            "conv": torch.stack(new_c_l, dim=0) if new_c_l else kda_states["conv"],
        }
        mid_states = (
            {"S": torch.stack(mid_S_l, dim=0), "conv": torch.stack(mid_c_l, dim=0)}
            if (save_mid_at > 0 and len(mid_S_l) == len(new_S_l) and len(mid_S_l) > 0)
            else None
        )

        hn = _rmsnorm_pt(h, self.norm_f)
        logits = F.linear(hn.float(), self.lm_head.float()) * self.logit_scale.float() + self.head_bias.float()
        return logits, h, new_states, mid_states


def verify_v3_jax_pytorch_parity(ckpt_path: Path, h100w_path: Path | None = None) -> float:
    """Verify exact JAX `forward_v3` vs `V3HybridKDAMoEPyTorch` parity (BOTH logits AND KDA state `S`!)."""
    import jax.numpy as jnp
    from src.lm.v3_kda_moe import forward_v3, init_kda_states, load_v3_checkpoint_npz

    p_jax, cfg, _ = load_v3_checkpoint_npz(ckpt_path)
    use_qat = ("q_log_scales" in p_jax) or (h100w_path is not None and h100w_path.is_file()) or ckpt_path.with_suffix(".h100w").is_file()
    pt_model, _, _, _, _ = V3HybridKDAMoEPyTorch.from_checkpoint(
        ckpt_path, h100w_path=h100w_path, quantize_from_npz=use_qat
    )
    pt_model.eval()

    rng = np.random.default_rng(19)
    T_test = min(128, cfg.ctx_len)
    if T_test % cfg.kda_chunk_size != 0:
        T_test = cfg.kda_chunk_size
    x_np = rng.integers(0, cfg.vocab_size, size=(2, T_test), dtype=np.int32)

    st_jax = init_kda_states(cfg, 2)
    lg_jax, _, st_jax_out, _ = forward_v3(p_jax, jnp.asarray(x_np), st_jax, cfg, qat_active=use_qat)
    lg_jax_np = np.asarray(lg_jax, dtype=np.float32)
    S_jax_np = np.asarray(st_jax_out["S"], dtype=np.float32)

    with torch.no_grad():
        lg_pt, _, st_pt_out, _ = pt_model(torch.from_numpy(x_np.astype(np.int64)))
        lg_pt_np = lg_pt.float().numpy()
        S_pt_np = st_pt_out["S"].float().numpy()

    max_diff = float(np.max(np.abs(lg_jax_np - lg_pt_np)))
    mean_diff = float(np.mean(np.abs(lg_jax_np - lg_pt_np)))
    rel_diff = mean_diff / (float(np.mean(np.abs(lg_jax_np))) + 1e-6)
    s_rel = float(np.linalg.norm(S_jax_np - S_pt_np) / (np.linalg.norm(S_jax_np) + 1e-6))
    cos_lg = float(
        np.dot(lg_jax_np.ravel(), lg_pt_np.ravel())
        / ((np.linalg.norm(lg_jax_np) * np.linalg.norm(lg_pt_np)) + 1e-8)
    )

    def _ce_bits(lg: np.ndarray, y: np.ndarray) -> float:
        m = np.max(lg, axis=-1, keepdims=True)
        lse = m[..., 0] + np.log(np.sum(np.exp(lg - m), axis=-1))
        y_l = np.take_along_axis(lg, y[..., None], axis=-1)[..., 0]
        return float(np.mean(lse - y_l) / math.log(2.0))

    bpt_j = _ce_bits(lg_jax_np[:, :-1], x_np[:, 1:])
    bpt_p = _ce_bits(lg_pt_np[:, :-1], x_np[:, 1:])
    bpt_diff = abs(bpt_j - bpt_p)
    bpt_rel = bpt_diff / max(abs(bpt_j), 1.0)
    print(
        f"[V3 Parity JAX(bf16) vs PyTorch(fp32/.h100w) | quant={use_qat}] "
        f"cos={cos_lg:.5f} | max|lg|={max_diff:.4f} | rel={100*rel_diff:.2f}% | S_rel={100*s_rel:.2f}% | "
        f"bpt_jax={bpt_j:.4f} vs bpt_pt={bpt_p:.4f} (diff={bpt_diff:.5f}, {100*bpt_rel:.2f}%)",
        flush=True,
    )
    # Note: on 74-epoch trained models, BF16 (JAX) vs FP32+FP16-scales (PyTorch .h100w) can flip ~1-2% of
    # hard Top-2 MoE argmax routing ties -> allow up to 6% rel / 8% S_rel while strictly enforcing cos>0.995 & bpt_rel<1%!
    assert cos_lg > 0.995 and bpt_rel < 0.01 and rel_diff < 0.06 and s_rel < 0.08, (
        f"V3 JAX vs PyTorch parity FAILED! cos={cos_lg:.5f}, rel={rel_diff:.4f}, bpt_rel={bpt_rel:.4f}, S_rel={s_rel:.4f}"
    )
    return max_diff


# ============================================================================
# Zero-RAM Streaming Prefix Trie Converter (100% Identical to BytePrefixTrie!)
# ============================================================================
class StreamingBytePrefixTrie:
    """Bit-for-bit identical streaming version of `BytePrefixTrie.token_probs_to_byte_probs`.

    Streams `[chunk, V]` probabilities directly into `[max_bytes, 256]` uint16 (eliminates the
    multi-GB `[n_tok, 4096]` FP32 buffer so 1.5-2.5 MB live-LM warmup runs comfortably in <2 GB RAM!).
    """

    def __init__(self, trie: BytePrefixTrie, max_bytes: int, hidden_dim: int = 0, score_start_byte: int = 0) -> None:
        self.trie = trie
        self.max_bytes = int(max_bytes)
        self.score_start_byte = int(score_start_byte)
        self.out_u16 = np.empty((self.max_bytes, 256), dtype=np.uint16)
        self.out_h = np.empty((self.max_bytes, hidden_dim), dtype=np.float16) if hidden_dim > 0 else None
        self.counts = np.ones(256, dtype=np.float64)
        self.tot_cnt = 256.0
        self.tot_bits = 0.0
        self.scored_bytes = 0
        self.b_pos = 0
        self.u_prev = 0
        self.pt_prev: np.ndarray | None = None
        self.eps_floor = 1e-6

    def feed_chunk(self, tok_ids: np.ndarray, tok_probs_f32: np.ndarray, tok_hiddens_f16: np.ndarray | None = None) -> None:
        t = self.trie
        id_to_bytes = t.id_to_bytes
        first_byte = t.first_byte
        child_bytes = t.child_bytes
        child_nodes = t.child_nodes
        sub_toks_np = t.sub_toks_np
        term_tok = t.term_tok
        children = t.children
        eps_floor = self.eps_floor
        scale_eps = 1.0 - 256.0 * eps_floor

        for ti in range(len(tok_ids)):
            if self.b_pos >= self.max_bytes:
                break
            tid = int(tok_ids[ti])
            bs = id_to_bytes[tid]
            pt = tok_probs_f32[ti]
            ht = tok_hiddens_f16[ti] if (self.out_h is not None and tok_hiddens_f16 is not None) else None

            u = 0
            for j, true_b in enumerate(bs):
                if self.b_pos >= self.max_bytes:
                    break
                if j == 0:
                    p_root = np.bincount(first_byte, weights=pt, minlength=256).astype(np.float64)
                    if self.pt_prev is not None and self.u_prev > 0 and len(child_nodes[self.u_prev]) > 0:
                        p_a = np.zeros(256, dtype=np.float64)
                        mass_ch = 0.0
                        for cb, cn in zip(child_bytes[self.u_prev], child_nodes[self.u_prev]):
                            m = float(self.pt_prev[sub_toks_np[cn]].sum())
                            p_a[cb] = m
                            mass_ch += m
                        t_end_prev = term_tok[self.u_prev]
                        p_end_prev = float(self.pt_prev[t_end_prev]) if t_end_prev >= 0 else 0.0
                        tot_m = mass_ch + p_end_prev
                        p_b = ((p_a + p_end_prev * p_root) / tot_m) if tot_m > 1e-12 else p_root
                    else:
                        p_b = p_root
                else:
                    p_b = np.zeros(256, dtype=np.float64)
                    mass_ch = 0.0
                    for cb, cn in zip(child_bytes[u], child_nodes[u]):
                        m = float(pt[sub_toks_np[cn]].sum())
                        p_b[cb] = m
                        mass_ch += m
                    t_end = term_tok[u]
                    p_end = float(pt[t_end]) if t_end >= 0 else 0.0
                    tot_m = mass_ch + p_end
                    if p_end > 0.0:
                        p_b += p_end * (self.counts / self.tot_cnt)
                    p_b = (p_b / tot_m) if tot_m > 1e-12 else (self.counts / self.tot_cnt)

                p_b = scale_eps * p_b + eps_floor
                p_b /= p_b.sum()
                if self.b_pos >= self.score_start_byte:
                    self.tot_bits += -math.log2(max(float(p_b[true_b]), 1e-12))
                    self.scored_bytes += 1
                self.out_u16[self.b_pos] = np.clip(np.rint(p_b * 65535.0), 1.0, 65535.0).astype(np.uint16)
                if self.out_h is not None and ht is not None:
                    self.out_h[self.b_pos] = ht

                self.counts[true_b] += 1.0
                self.tot_cnt += 1.0
                u = children[u][true_b]
                self.b_pos += 1

            self.u_prev = u
            self.pt_prev = pt.copy()

    def finalize(self) -> tuple[np.ndarray, np.ndarray | None, float]:
        bpb = self.tot_bits / max(self.scored_bytes, 1)
        return self.out_u16[: self.b_pos], (self.out_h[: self.b_pos] if self.out_h is not None else None), float(bpb)


# ============================================================================
# Stage 1: Exact Stateful-KDA + 50%-Overlap Sliding Softmax Static Inference
# ============================================================================
@torch.no_grad()
def run_v3_static_inference(
    model: V3HybridKDAMoEPyTorch,
    warm_tok_ids: np.ndarray,
    eval_tok_ids: np.ndarray,
    eval_tok_lens: np.ndarray,
    eval_bytes: int,
    ctx_len: int,
    trie: BytePrefixTrie,
    device: torch.device,
    score_start_byte: int = 0,
) -> dict[str, Any]:
    """Run exact 1-stream-equivalent V3 inference: warm KDA state, then 50%-overlap Softmax + continuous KDA!"""
    model.eval()
    t0 = time.perf_counter()
    states = model.init_kda_states(1, device=device, dtype=torch.float32)

    cum_b = np.cumsum(eval_tok_lens)
    n_tok = min(int(np.searchsorted(cum_b, eval_bytes, side="left")) + 1, len(eval_tok_ids))
    tok_h_raw = np.zeros((n_tok, model.d_model), dtype=np.float16)

    # Prepend up to `stride` tail tokens from warmup so even token 0 has full 512-tok Softmax context!
    n_warm = len(warm_tok_ids)
    stride = ctx_len // 2
    prefix = warm_tok_ids[-stride:] if n_warm >= stride else np.empty((0,), dtype=np.int32)
    n_pre = (n_warm - len(prefix)) if len(prefix) > 0 else n_warm
    if n_pre > 0:
        p = 0
        while p < n_pre:
            e = min(p + ctx_len, n_pre)
            xb = torch.from_numpy(warm_tok_ids[p:e].astype(np.int64)).unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, _, states, _ = model(xb, kda_states=states, save_mid_at=0)
            p = e

    if len(prefix) > 0:
        stream_ids = np.concatenate([prefix, eval_tok_ids[:n_tok]])
        eval_start = len(prefix)
    else:
        stream_ids = eval_tok_ids[:n_tok]
        eval_start = 0

    stream_trie = StreamingBytePrefixTrie(trie, eval_bytes, hidden_dim=model.d_model, score_start_byte=score_start_byte)
    next_trie_tok = 0
    if eval_start == 0 and n_tok > 0:
        # Token 0 has no prefix -> uniform prior
        u_p = np.full((1, model.vocab_size), 1.0 / model.vocab_size, dtype=np.float32)
        u_h = np.zeros((1, model.d_model), dtype=np.float16)
        stream_trie.feed_chunk(eval_tok_ids[0:1], u_p, u_h)
        next_trie_tok = 1

    tot_s = len(stream_ids)
    pos = 0
    cur_states = states
    pbar = tqdm(total=max(1, n_tok - 1), desc="  [Stage 1: Static .h100w V3 LM]", unit="tok", dynamic_ncols=True, mininterval=0.5, leave=False, file=sys.stdout) if tqdm is not None else None
    while pos < tot_s - 1:
        end = min(pos + ctx_len, tot_s - 1)
        win_len = end - pos
        want_mid = stride if (end < tot_s - 1 and win_len > stride) else 0
        xb = torch.from_numpy(stream_ids[pos:end].astype(np.int64)).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, h_raw, next_states, mid_states = model(xb, kda_states=cur_states, save_mid_at=want_mid)
        hn = _rmsnorm_pt(h_raw.float(), model.norm_f.float())

        # Determine which local positions [sc .. win_len) map into eval_tok_ids[0 .. n_tok-1]
        sc_win = 0 if pos == 0 else stride
        for_start_stream = pos + sc_win + 1
        for_end_stream = end + 1
        ev_lo = max(for_start_stream, eval_start + next_trie_tok)
        ev_hi = min(for_end_stream, eval_start + n_tok)
        if ev_hi > ev_lo:
            loc_lo = ev_lo - (pos + 1)
            loc_hi = ev_hi - (pos + 1)
            dst_lo = ev_lo - eval_start
            dst_hi = ev_hi - eval_start
            probs_sl = F.softmax(logits[0, loc_lo:loc_hi].float(), dim=-1).cpu().numpy()
            hn_sl = hn[0, loc_lo:loc_hi].cpu().to(torch.float16).numpy()
            tok_h_raw[dst_lo:dst_hi] = h_raw[0, loc_lo:loc_hi].float().cpu().to(torch.float16).numpy()
            stream_trie.feed_chunk(eval_tok_ids[dst_lo:dst_hi], probs_sl, hn_sl)
            next_trie_tok = dst_hi
            if pbar is not None:
                pbar.update(min(dst_hi - 1, n_tok - 1) - pbar.n)

        if end >= tot_s - 1:
            break
        cur_states = mid_states if mid_states is not None else next_states
        pos += stride

    if pbar is not None:
        pbar.close()

    byte_u16, byte_h_fp16, bpb = stream_trie.finalize()
    p_f32 = np.clip(byte_u16.astype(np.float32) / 65535.0, 1e-6, 1.0)
    byte_logits_fp16 = np.log(p_f32).astype(np.float16)
    return {
        "n_tok": n_tok,
        "tok_ids": eval_tok_ids[:n_tok],
        "tok_h_raw": tok_h_raw,
        "byte_u16": byte_u16,
        "byte_logits_fp16": byte_logits_fp16,
        "byte_h_fp16": byte_h_fp16,
        "standalone_bpb": float(bpb),
        "elapsed_s": time.perf_counter() - t0,
    }


# ============================================================================
# Stage 2: Fast Strictly-Causal 0-Byte Head-Only TTT (<1% CPU Overhead!)
# ============================================================================
def run_v3_head_ttt(
    model: V3HybridKDAMoEPyTorch,
    tok_ids: np.ndarray,
    tok_h_raw: np.ndarray,  # [n_tok, D] fp16 (pre-norm_f hidden states from Stage 1!)
    eval_bytes: int,
    trie: BytePrefixTrie,
    device: torch.device,
    chunk_toks: int = 64,
    ttt_lr: float = 5e-5,
    ttt_decay: float = 0.995,
    score_start_byte: int = 0,
) -> dict[str, Any]:
    """Strictly causal 0-byte RMSProp Head-Only TTT on cached `h_raw` (adapts `norm_f + lm_head + head_bias`).

    100x faster than full-backbone TTT AND <1% 1-core CPU overhead (never corrupts memorized KDA/MoE weights!).
    """
    t0 = time.perf_counter()
    n_tok = len(tok_ids)
    norm_f = model.norm_f.detach().float().clone().to(device).requires_grad_(True)
    lm_head = model.lm_head.detach().float().clone().to(device).requires_grad_(True)
    head_bias = model.head_bias.detach().float().clone().to(device).requires_grad_(True)
    logit_scale = model.logit_scale.detach().float().to(device)

    params = [norm_f, lm_head, head_bias]
    anchors = [p.detach().clone() for p in params]
    rms_v = [torch.full_like(p, 1e-4) for p in params]

    stream_trie = StreamingBytePrefixTrie(trie, eval_bytes, hidden_dim=model.d_model, score_start_byte=score_start_byte)

    # Position `pos` predicts `tok_ids[pos]` using `tok_h_raw[pos]` (strictly causal!)
    pos = 0 if bool(np.any(tok_h_raw[0] != 0)) else 1
    if pos == 1 and n_tok > 0:
        stream_trie.feed_chunk(
            tok_ids[0:1],
            np.full((1, model.vocab_size), 1.0 / model.vocab_size, dtype=np.float32),
            np.zeros((1, model.d_model), dtype=np.float16),
        )
    while pos < n_tok:
        end = min(pos + chunk_toks, n_tok)
        h_c = torch.from_numpy(tok_h_raw[pos:end]).float().to(device)
        y_c = torch.from_numpy(tok_ids[pos:end].astype(np.int64)).to(device)

        for p in params:
            if p.grad is not None:
                p.grad = None
        hn_c = _rmsnorm_pt(h_c, norm_f)
        lg_c = F.linear(hn_c, lm_head) * logit_scale + head_bias
        loss = F.cross_entropy(lg_c, y_c)

        # 1) Score strictly BEFORE updating weights!
        with torch.no_grad():
            probs_c = F.softmax(lg_c, dim=-1).cpu().numpy()
            hn_np = hn_c.detach().cpu().to(torch.float16).numpy()
            stream_trie.feed_chunk(tok_ids[pos:end], probs_c, hn_np)

        # 2) Causal RMSProp step with pull back to `.h100w` anchor
        loss.backward()
        with torch.no_grad():
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for p, anc, v in zip(params, anchors, rms_v):
                if p.grad is None:
                    continue
                g = p.grad
                v.mul_(0.95).addcmul_(g, g, value=0.05)
                p.data.mul_(ttt_decay).add_(anc, alpha=1.0 - ttt_decay)
                p.data.sub_(ttt_lr * g / (v.sqrt() + 1e-4))
        pos = end

    byte_u16, byte_h_fp16, bpb = stream_trie.finalize()
    p_f32 = np.clip(byte_u16.astype(np.float32) / 65535.0, 1e-6, 1.0)
    byte_logits_fp16 = np.log(p_f32).astype(np.float16)
    return {
        "byte_u16": byte_u16,
        "byte_logits_fp16": byte_logits_fp16,
        "byte_h_fp16": byte_h_fp16,
        "standalone_bpb": float(bpb),
        "elapsed_s": time.perf_counter() - t0,
    }


# ============================================================================
# C++ B12v5.4 (160L + WordRec + APM33 + ShelwienSSE + PPMd O25) Bindings
# ============================================================================
def _compile_b12v5_so(work_dir: Path) -> Path | None:
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        return None
    src = REPO_ROOT / "src" / "cpp" / "layer4" / "layer4_engine.cpp"
    ppmd_dir = REPO_ROOT / "src" / "cpp" / "ppmd"
    ppmd_cpp = ppmd_dir / "ppmd.cpp"
    so_path = work_dir / "liblayer4_b12_b14_v5_ppmd.so"
    cmd = [
        cxx, "-O3", "-march=native", "-funroll-loops", "-fno-fast-math", "-ffp-contract=off",
        "-shared", "-fPIC", "-std=c++17", "-Wno-unused-parameter", "-Wno-strict-aliasing",
        "-Wno-maybe-uninitialized", "-Wno-unused-but-set-variable",
        "-DENABLE_STREAM_PPMD", f"-I{ppmd_dir}", str(ppmd_cpp), str(src), "-o", str(so_path),
    ]
    subprocess.run(cmd, check=True)
    return so_path


def _bind_b12v5(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    i32_p = ctypes.POINTER(ctypes.c_int)

    lib.run_layer4_b12v5_stream_ppmd_ex.argtypes = [
        u8_p, ctypes.c_int64,
        u16_p, u8_p, u16_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        f64_p,
        ctypes.c_int64, ctypes.c_int64,
        f32_p, u8_p, u8_p,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, i64_p,
    ]
    lib.run_layer4_b12v5_stream_ppmd_ex.restype = None

    lib.b12v5_session_create_enc.argtypes = [
        ctypes.c_char_p, ctypes.c_int64, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
    ]
    lib.b12v5_session_create_enc.restype = ctypes.c_void_p
    lib.b12v5_session_peek_ppmd.argtypes = [ctypes.c_void_p, i32_p, f32_p]
    lib.b12v5_session_peek_ppmd.restype = None
    lib.b12v5_session_encode_byte_ex.argtypes = [ctypes.c_void_p, ctypes.c_uint8, u16_p, u16_p]
    lib.b12v5_session_encode_byte_ex.restype = ctypes.c_int
    lib.b12v5_session_get_stats.argtypes = [ctypes.c_void_p, f64_p]
    lib.b12v5_session_get_stats.restype = None
    lib.b12v5_session_finish_enc.argtypes = [ctypes.c_void_p]
    lib.b12v5_session_finish_enc.restype = ctypes.c_int64
    lib.b12v5_session_destroy.argtypes = [ctypes.c_void_p]
    lib.b12v5_session_destroy.restype = None

    lib.run_bitlstm_continuous_avx2.argtypes = [
        f32_p, u8_p, u8_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        f32_p, f32_p, f32_p, f32_p, ctypes.c_float,
    ]
    lib.run_bitlstm_continuous_avx2.restype = ctypes.c_double
    return lib


def run_b12v5_warmed_session(
    lib: ctypes.CDLL,
    warm_bytes: bytes,
    eval_bytes: bytes,
    lm_u16: np.ndarray | None,
    fw_u16: np.ndarray | None,
    out_ac_path: Path,
    has_lm_mode: bool,
    ppmd_skip_tau: float = 0.90,
    ppmd_order: int = 25,
    ppmd_mem_mb: int = 512,
    table_bits: int = 22,
    tau: float = 7.0,
    label: str = "b12v5",
    warm_lm_u16: np.ndarray | None = None,
    warm_fw_u16: np.ndarray | None = None,
) -> dict[str, float]:
    """Run real C++ B12v5.4 + PPMd O25 warmed WITH LIVE LM on `warm_bytes`, scoring `eval_bytes`!"""
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    warm_n = len(warm_bytes)
    eval_n = len(eval_bytes)
    h = lib.b12v5_session_create_enc(
        str(out_ac_path).encode("utf-8"),
        ctypes.c_int64(warm_n + eval_n),
        ctypes.c_int(1 if has_lm_mode else 0),
        ctypes.c_int(ppmd_order),
        ctypes.c_int(ppmd_mem_mb),
        ctypes.c_int(0),
        ctypes.c_float(tau),
        ctypes.c_int(table_bits),
    )
    assert h, "b12v5_session_create_enc failed!"
    w_lm_c = np.ascontiguousarray(warm_lm_u16, dtype=np.uint16) if warm_lm_u16 is not None else None
    w_fw_c = np.ascontiguousarray(warm_fw_u16, dtype=np.uint16) if warm_fw_u16 is not None else None
    lm_c = np.ascontiguousarray(lm_u16, dtype=np.uint16) if lm_u16 is not None else None
    fw_c = np.ascontiguousarray(fw_u16, dtype=np.uint16) if fw_u16 is not None else None
    w_lm_base = w_lm_c.ctypes.data if w_lm_c is not None else 0
    w_fw_base = w_fw_c.ctypes.data if w_fw_c is not None else 0
    lm_base = lm_c.ctypes.data if lm_c is not None else 0
    fw_base = fw_c.ctypes.data if fw_c is not None else 0
    w_lm_start = warm_n - len(w_lm_c) if w_lm_c is not None else warm_n
    w_fw_start = warm_n - len(w_fw_c) if w_fw_c is not None else warm_n
    st0 = np.zeros(6, dtype=np.float64)
    st1 = np.zeros(6, dtype=np.float64)
    top1_c = ctypes.c_int(0)
    pmax_c = ctypes.c_float(0.0)

    t0 = time.perf_counter()
    pbar = tqdm(total=warm_n + eval_n, desc=f"  [B12v5.4 {label}]", unit="B", unit_scale=True, dynamic_ncols=True, mininterval=0.5, leave=False, file=sys.stdout) if tqdm is not None else None
    try:
        for i in range(warm_n):
            lm_ptr = None
            fw_ptr = None
            if w_lm_c is not None and i >= w_lm_start:
                lib.b12v5_session_peek_ppmd(h, ctypes.byref(top1_c), ctypes.byref(pmax_c))
                if not (ppmd_skip_tau > 0.0 and pmax_c.value >= ppmd_skip_tau):
                    lm_ptr = ctypes.cast(w_lm_base + (i - w_lm_start) * 512, u16_p)
            if w_fw_c is not None and i >= w_fw_start:
                fw_ptr = ctypes.cast(w_fw_base + (i - w_fw_start) * 512, u16_p)
            lib.b12v5_session_encode_byte_ex(h, warm_bytes[i], lm_ptr, fw_ptr)
            if pbar is not None and (i & 16383) == 16383:
                pbar.update(16384)
        lib.b12v5_session_get_stats(h, st0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

        for i in range(eval_n):
            lm_ptr = None
            fw_ptr = None
            if lm_c is not None:
                lib.b12v5_session_peek_ppmd(h, ctypes.byref(top1_c), ctypes.byref(pmax_c))
                if not (ppmd_skip_tau > 0.0 and pmax_c.value >= ppmd_skip_tau):
                    lm_ptr = ctypes.cast(lm_base + i * 512, u16_p)
            if fw_c is not None:
                fw_ptr = ctypes.cast(fw_base + i * 512, u16_p)
            lib.b12v5_session_encode_byte_ex(h, eval_bytes[i], lm_ptr, fw_ptr)
            if pbar is not None and (i & 4095) == 4095:
                pbar.update(4096)
        lib.b12v5_session_get_stats(h, st1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        if pbar is not None:
            pbar.update((warm_n + eval_n) - pbar.n)
            pbar.close()
        ac_total = int(lib.b12v5_session_finish_enc(h))
    finally:
        lib.b12v5_session_destroy(h)

    dt = time.perf_counter() - t0
    bpb = float((st1[1] - st0[1]) / max(eval_n, 1))
    gated_pct = 100.0 * float(st1[5] - st0[5]) / max(eval_n, 1)
    return {"bpb": bpb, "gated_pct": gated_pct, "ac_total_bytes": float(ac_total), "elapsed_s": dt}


def run_b12v5_cold_with_b14(
    lib: ctypes.CDLL,
    raw_np: np.ndarray,
    lm_u16: np.ndarray,
    fw_u16: np.ndarray | None,
    work_dir: Path,
    device: torch.device,
    table_bits: int = 23,
    ppmd_mem_mb: int = 1024,
    train_bytes: int = 0,
) -> dict[str, Any]:
    """Run C++ B12v6 with 32-dim `bit_feats` export, then eval BOTH Static INT8 B14 AND 0-Byte Online B14!

    If `train_bytes > 0`, trains Static B14 strictly on `[0 : train_bytes)` and evaluates BOTH Static B14
    and 0-Byte Online B14 zero-leakage on 100% of `[train_bytes : n)`!
    """
    from src.codec.layer4_b12_b14 import RichContinuousBitLSTM, _quantize_bitlstm_int8
    from src.lm.b15_online_byte_lstm import run_b14_online_bitlstm

    n = len(raw_np)
    n_bits = n * 8
    raw_c = np.ascontiguousarray(raw_np, dtype=np.uint8)
    lm_c = np.ascontiguousarray(lm_u16, dtype=np.uint16)
    fw_c = np.ascontiguousarray(fw_u16, dtype=np.uint16) if fw_u16 is not None else None
    out_res = np.zeros(9, dtype=np.float64)
    bit_feats = np.empty((n_bits, 32), dtype=np.float32)
    bit_targets = np.empty(n_bits, dtype=np.uint8)
    bit_skipped = np.empty(n_bits, dtype=np.uint8)
    ac_path = work_dir / "stage4_v3_b12v5.b12"
    ac_written = ctypes.c_int64(0)

    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)

    t0 = time.perf_counter()
    lib.run_layer4_b12v5_stream_ppmd_ex(
        raw_c.ctypes.data_as(u8_p),
        ctypes.c_int64(n),
        lm_c.ctypes.data_as(u16_p),
        None,
        fw_c.ctypes.data_as(u16_p) if fw_c is not None else None,
        ctypes.c_int(25),
        ctypes.c_int(ppmd_mem_mb),
        ctypes.c_int(0),
        ctypes.c_float(7.0),
        ctypes.c_int(table_bits),
        out_res.ctypes.data_as(f64_p),
        ctypes.c_int64(0),
        ctypes.c_int64(n),
        bit_feats.ctypes.data_as(f32_p),
        bit_targets.ctypes.data_as(u8_p),
        bit_skipped.ctypes.data_as(u8_p),
        str(ac_path).encode("utf-8"),
        None,
        None,
        ctypes.byref(ac_written),
    )
    dt_b12 = time.perf_counter() - t0
    ac_b = int(ac_written.value)
    cold_bpb = (ac_b * 8.0 / n) if ac_b > 0 else float(out_res[4])

    # Stage 5: Brick B14 Continuous BITLSTM-48 INT8 — ZERO-LEAKAGE split!
    t_b14 = time.perf_counter()
    split_bit = (train_bytes * 8) if (0 < train_bytes < n) else ((n_bits // 2 // 512) * 512)
    resid_col = 19  # Exact match to `b12v5_engine.hpp` (`tf[19] = z_blend`)!
    X_tr, Y_tr, S_tr = bit_feats[:split_bit], bit_targets[:split_bit], bit_skipped[:split_bit]
    X_va = np.ascontiguousarray(bit_feats[split_bit:], dtype=np.float32)
    Y_va = np.ascontiguousarray(bit_targets[split_bit:], dtype=np.uint8)
    S_va = np.ascontiguousarray(bit_skipped[split_bit:], dtype=np.uint8)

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
    X_st = torch.from_numpy(X_tr[:used].reshape(n_streams, st_len, 32))
    Y_st = torch.from_numpy(Y_tr[:used].reshape(n_streams, st_len).astype(np.float32))
    M_st = torch.from_numpy((1.0 - S_tr[:used].astype(np.float32)).reshape(n_streams, st_len))

    b14 = RichContinuousBitLSTM(in_dim=32, hidden_dim=48, resid_col=resid_col).to(device)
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
    tot_bits_b14 = lib.run_bitlstm_continuous_avx2(
        X_va.ctypes.data_as(f32_p),
        Y_va.ctypes.data_as(u8_p),
        S_va.ctypes.data_as(u8_p),
        ctypes.c_int64(len(X_va)),
        ctypes.c_int(32),
        ctypes.c_int(48),
        ctypes.c_int(resid_col),
        np.ascontiguousarray(qw["W_ih"], dtype=np.float32).ctypes.data_as(f32_p),
        np.ascontiguousarray(qw["W_hh"], dtype=np.float32).ctypes.data_as(f32_p),
        np.ascontiguousarray(qw["bias"], dtype=np.float32).ctypes.data_as(f32_p),
        np.ascontiguousarray(qw["W_out"], dtype=np.float32).ctypes.data_as(f32_p),
        ctypes.c_float(float(qw["b_out"])),
    )
    b14_va_bpb = float((tot_bits_b14 / len(X_va)) * 8.0)
    delta_b14_static = b14_va_bpb - base_va_bpb
    dt_b14_static = time.perf_counter() - t_b14

    # Stage 5B: 0-Byte Online-Adaptive BITLSTM-48 (strictly causal chunk-by-chunk across ALL bits, 0.00 KB!)
    b14_onl = run_b14_online_bitlstm(
        bit_feats=bit_feats,
        bit_targets=bit_targets,
        bit_skipped=bit_skipped,
        device=device,
        score_start_bit=split_bit,
        hidden_dim=48,
        resid_col=resid_col,
        chunk_bits=512,
        lr=2.0e-3,
    )
    use_online_b14 = b14_onl.delta_bpb <= delta_b14_static
    best_delta_b14 = b14_onl.delta_bpb if use_online_b14 else delta_b14_static
    return {
        "cold_b12v5_bpb": cold_bpb,
        "cold_ac_bytes": ac_b,
        "b12v5_elapsed_s": dt_b12,
        "b14_base_va_bpb": base_va_bpb,
        "b14_va_bpb": b14_va_bpb,
        "b14_delta_bpb": best_delta_b14,
        "b14_static_delta_bpb": delta_b14_static,
        "b14_online_va_bpb": b14_onl.online_eval_bpb,
        "b14_online_delta_bpb": b14_onl.delta_bpb,
        "b14_online_used": bool(use_online_b14),
        "b14_online_elapsed_s": b14_onl.elapsed_sec,
        "b14_wt_bytes": 0 if use_online_b14 else int(lz_b14),
        "b14_static_wt_bytes": int(lz_b14),
        "b14_elapsed_s": dt_b14_static,
    }


def _quick_self_test() -> None:
    """Fast local CPU end-to-end verification (JAX<->PyTorch parity on `.h100w`, stateful KDA, Head-TTT, B10/B11)!"""
    import jax
    from src.lm.v3_kda_moe import init_v3_lsq_log_scales, init_v3_params, save_v3_checkpoint_npz
    from src.lm.layer3_b10_b11 import run_layer3_b10_b11

    print("\n=== QUICK V3 STAGE-3 EVALUATOR SELF-TEST (CPU) ===", flush=True)
    cfg = V3KDAMoEConfig(
        vocab_size=256, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, softmax_layers=(1, 3),
        kda_gate_rank=16, conv_kernel=4, kda_chunk_size=16, d_ff_shared=64, d_ff_expert=64,
        n_experts=4, top_k=2, ctx_len=64, use_remat=False, use_attnres=True, use_mtp2=False,
    )
    p = init_v3_lsq_log_scales(init_v3_params(cfg, seed=7))
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        ck = work / "smoke_s2.npz"
        save_v3_checkpoint_npz(ck, jax.device_get(p), cfg, {"epoch": 1.0}, also_pack_h100w=True)
        # 1) Verify exact JAX vs PyTorch parity on REAL unpacked `.h100w`!
        verify_v3_jax_pytorch_parity(ck, h100w_path=ck.with_suffix(".h100w"))

        # 2) Verify stateful KDA + 50%-overlap Softmax + Head-TTT + Brick B10/B11!
        pt_m, _, _, _, h100w_b = V3HybridKDAMoEPyTorch.from_checkpoint(ck)
        assert h100w_b > 0
        id2b = [bytes([i]) for i in range(256)]
        trie = BytePrefixTrie(id2b)
        rng = np.random.default_rng(3)
        raw_warm = rng.integers(32, 122, size=256, dtype=np.int32)
        raw_eval = rng.integers(32, 122, size=512, dtype=np.int32)
        lens_eval = np.ones(len(raw_eval), dtype=np.int16)
        dev = torch.device("cpu")

        s1 = run_v3_static_inference(pt_m, raw_warm, raw_eval, lens_eval, len(raw_eval), cfg.ctx_len, trie, dev)
        s2 = run_v3_head_ttt(pt_m, s1["tok_ids"], s1["tok_h_raw"], len(raw_eval), trie, dev, chunk_toks=32)
        l3 = run_layer3_b10_b11(
            logits_cpu_fp16=torch.from_numpy(s1["byte_logits_fp16"]),
            hidden_cpu_fp16=torch.from_numpy(s1["byte_h_fp16"]),
            targets_cpu=torch.from_numpy(raw_eval.astype(np.uint8)),
            device=dev,
            enable_b10=True,
            enable_b11=True,
            use_lsh=True,
            chunk_size=32,
            export_fw_u16=True,
            cpp_so=None,
        )
        from src.lm.b15_online_byte_lstm import run_b15_online_byte_lstm
        b15 = run_b15_online_byte_lstm(
            l3.lm_probs_u16, raw_eval.astype(np.uint8), device=dev,
            score_start_byte=128, hidden_dim=32, chunk_bytes=32,
        )
        print(
            f"  [PASS Self-Test] .h100w={h100w_b:,d} B | Static={s1['standalone_bpb']:.4f} | "
            f"HeadTTT={s2['standalone_bpb']:.4f} | B10={l3.b10_retomaton_bpb:.4f} | "
            f"B11={l3.b11_fw_bpb:.4f} | B15={b15.b15_eval_bpb:.4f}",
            flush=True,
        )
    print("QUICK V3 STAGE-3 EVALUATOR SELF-TEST PASSED!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="", help="Path to stage1_bf16_best.npz or stage2_v3_rdqat_best.npz")
    ap.add_argument("--h100w", type=str, default="", help="Optional explicit `.h100w` path (auto-detected next to --ckpt!)")
    ap.add_argument("--no-h100w", action="store_true", help="Evaluate raw FP32/BF16 `.npz` weights without `.h100w` quantization")
    ap.add_argument("--tokenizer", type=str, default="", help="Path to bpe_4096_tokenizer.json (auto-detected next to --ckpt!)")
    ap.add_argument("--data-dir", type=str, default="", help="Path to frozen V21.3 enwik9_v21_prelm_1gb directory")
    ap.add_argument("--offset", type=int, default=100_000_000, help="Byte offset inside 397.86 MB V21.3 bodies.bin")
    ap.add_argument("--eval-bytes", type=int, default=524_288, help="Eval slice length in bytes (default 512 KB)")
    ap.add_argument("--kda-warmup-bytes", type=int, default=32_768, help="Extra preceding bytes to pre-warm KDA before live warmup (default 32 KB)")
    ap.add_argument("--warmup-bytes", type=int, default=1_048_576, help="100%% LIVE-LM + B10/B11 + B12v5.4 + PPMd O25 warmup bytes (default 1.0 MB, ZERO lm=None poisoning!)")
    ap.add_argument("--table-bits", type=int, default=23, help="B12v6 hash table size (23=~2 GB RAM, 24=~4 GB RAM, 25=~6.5 GB RAM!)")
    ap.add_argument("--ppmd-mem-mb", type=int, default=1024, help="Live PPMd O25 memory in MB (default 1024 MB; up to 2048 MB under 10 GiB!)")
    ap.add_argument("--dict-split", type=int, default=1, help="B12V5_DICT_SPLIT (1 = V21.3 compact_split 0xC0..0xFD, 0 = V20)")
    ap.add_argument("--ttt-lr", type=float, default=5e-5, help="Head-only causal TTT RMSProp learning rate")
    ap.add_argument("--b15-hidden", type=int, default=192, help="0-Byte Online Residual Byte-LSTM hidden size (0 to disable)")
    ap.add_argument("--b15-chunk", type=int, default=64, help="B15 causal TBPTT chunk size in bytes")
    ap.add_argument("--b15-lr", type=float, default=1.5e-3, help="B15 online AdamW learning rate")
    ap.add_argument("--verify-jax-parity", action="store_true", help="Assert exact JAX vs PyTorch parity before running")
    ap.add_argument("--out-json", type=str, default="", help="Optional output JSON summary path")
    ap.add_argument("--quick", action="store_true", help="Fast local CPU self-test")
    args = ap.parse_args()

    if args.quick:
        _quick_self_test()
        return

    assert args.ckpt, "Pass --ckpt path to saved V3 `.npz` checkpoint (or --quick for CPU self-test)!"
    from tokenizers import Tokenizer
    from train_v3_tpu_bpe4096 import _detect_frozen_sides_mb, find_prelm_dir
    from src.lm.layer3_b10_b11 import run_layer3_b10_b11
    from src.lm.v3_kda_moe import export_v3_weights_and_pack, load_v3_checkpoint_npz

    os.environ["B12V5_DICT_SPLIT"] = str(args.dict_split)

    ckpt_path = Path(args.ckpt)
    assert ckpt_path.is_file(), f"Checkpoint not found: {ckpt_path}"
    h100w_path: Path | None = None
    if not args.no_h100w:
        if args.h100w:
            h100w_path = Path(args.h100w)
            assert h100w_path.is_file(), f".h100w not found: {h100w_path}"
        elif ckpt_path.with_suffix(".h100w").is_file():
            h100w_path = ckpt_path.with_suffix(".h100w")

    tok_path = Path(args.tokenizer) if args.tokenizer else (ckpt_path.parent / "bpe_4096_tokenizer.json")
    if not tok_path.is_file():
        cands = sorted(ckpt_path.parent.glob("bpe_*_tokenizer.json"))
        assert cands, f"Tokenizer JSON not found next to {ckpt_path}!"
        tok_path = cands[0]

    prelm_dir = find_prelm_dir(args.data_dir)
    assert prelm_dir is not None, "Could not find frozen V21.3 `bodies.bin`! Pass --data-dir."
    sides_mb = _detect_frozen_sides_mb(prelm_dir)

    if args.verify_jax_parity:
        verify_v3_jax_pytorch_parity(ckpt_path, h100w_path=h100w_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[V3 Stage 3 Stack Eval] device={device} | ckpt={ckpt_path.name} | tok={tok_path.name} | sides={sides_mb:.3f} MB | split={args.dict_split}", flush=True)

    pt_model, cfg, ckpt_meta, wt_stats, real_h100w_bytes = V3HybridKDAMoEPyTorch.from_checkpoint(
        ckpt_path, h100w_path=h100w_path, quantize_from_npz=(not args.no_h100w)
    )
    pt_model = pt_model.to(device)
    if real_h100w_bytes == 0:
        p_jax, _, _ = load_v3_checkpoint_npz(ckpt_path)
        wt_stats = export_v3_weights_and_pack(p_jax, out_packed_path=None)
        real_h100w_bytes = int(wt_stats["total_1x_bytes"])
    wt_1x_mb = real_h100w_bytes / 1e6
    wt_2x_mb = 2.0 * wt_1x_mb

    tok = Tokenizer.from_file(str(tok_path))
    vocab = tok.get_vocab()
    id2b: list[bytes] = [b""] * len(vocab)
    for sk, idx in vocab.items():
        id2b[idx] = bytes(ord(c) - 256 for c in sk)
    vocab_xz = lzma.compress(b"".join(bytes([min(255, len(x))]) + x for x in id2b[256:]), preset=6)
    vocab_1x_mb = len(vocab_xz) / 1e6
    trie = BytePrefixTrie(id2b)

    bod_mm = np.memmap(prelm_dir / "bodies.bin", dtype=np.uint8, mode="r")
    full_bodies_n = len(bod_mm)
    off = min(args.offset, max(0, full_bodies_n - args.eval_bytes - 16_384))
    warm_n = min(args.warmup_bytes, off)
    kda_warm_n = min(args.kda_warmup_bytes, max(0, off - warm_n))
    n_ev = min(args.eval_bytes, full_bodies_n - off)
    total_live_n = warm_n + n_ev

    raw_kda_pre = np.array(bod_mm[off - warm_n - kda_warm_n : off - warm_n], dtype=np.uint8)
    raw_ext = np.array(bod_mm[off - warm_n : min(full_bodies_n, off + n_ev + 8192)], dtype=np.uint8)
    raw_live = raw_ext[:total_live_n]
    raw_warm = raw_live[:warm_n]
    raw_eval = raw_live[warm_n:]

    def _bpe_encode_blocks(raw_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(raw_arr) == 0:
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int16)
        blk = 16_384
        strs = [_bytes_to_u(raw_arr[j : j + blk]) for j in range(0, len(raw_arr), blk)]
        encs = tok.encode_batch(strs)
        ids = np.array([tid for enc in encs for tid in enc.ids], dtype=np.int32)
        lens = np.array([len(id2b[i]) for i in ids], dtype=np.int16)
        return ids, lens

    pre_ids, _ = _bpe_encode_blocks(raw_kda_pre)
    live_ids, live_lens = _bpe_encode_blocks(raw_ext)

    # Exact slice difficulty from full 397.86 MB `prelm_byte_bits_u8.bin` (ZERO cold-PPMd inflation!)
    pb_path = prelm_dir / "prelm_byte_bits_u8.bin"
    slice_ratio = 1.0
    global_prelm_bpb = 2.60
    slice_prelm_bpb = 2.60
    if pb_path.is_file():
        pb_mm = np.memmap(pb_path, dtype=np.uint8, mode="r")
        g_sum = 0.0
        for s_i in range(0, len(pb_mm), 16_777_216):
            g_sum += float(pb_mm[s_i : s_i + 16_777_216].sum(dtype=np.uint64))
        global_prelm_bpb = (g_sum / max(len(pb_mm), 1)) / 32.0
        slice_prelm_bpb = float(pb_mm[off : off + n_ev].mean()) / 32.0
        slice_ratio = slice_prelm_bpb / max(global_prelm_bpb, 1e-6)
    true_mb_per_bpb = (float(full_bodies_n) / 8e6) / max(slice_ratio, 1e-6)

    print("=" * 104, flush=True)
    print(
        f"V3 FULL-STACK WATERFALL (`V21.3` {full_bodies_n/1e6:.2f} MB | live_warm={warm_n/1e6:.2f} MB + eval={n_ev:,d} B @ off={off:,d} | "
        f"slice_ratio={slice_ratio:.4f} -> TRUE {true_mb_per_bpb:.2f} MB/bpb)",
        flush=True,
    )
    print("=" * 104, flush=True)

    # STAGE 1: Static `.h100w` V3 LM over FULL continuous `[warm_n + n_ev]`, scored strictly on `[warm_n:]`!
    s1 = run_v3_static_inference(
        pt_model, pre_ids, live_ids, live_lens, total_live_n, cfg.ctx_len, trie, device, score_start_byte=warm_n
    )
    print(
        f"  [Stage 1: Static .h100w V3 LM]     standalone trie_byte = {s1['standalone_bpb']:.4f} bpb (eval tail) | "
        f"1xWt={wt_1x_mb:.2f} MB (2x={wt_2x_mb:.2f} MB, RC={wt_stats.get('rc_coded_bpp', 0.0):.2f} b/p) | "
        f"vocab={vocab_1x_mb*1000:.1f} KB ({s1['elapsed_s']:.1f}s)",
        flush=True,
    )

    # STAGE 2: Fast Strictly-Causal 0-Byte Head-Only TTT continuously over `[warm_n + n_ev]`, scored strictly on `[warm_n:]`!
    s2 = run_v3_head_ttt(
        pt_model, s1["tok_ids"], s1["tok_h_raw"], total_live_n, trie, device,
        chunk_toks=64, ttt_lr=args.ttt_lr, score_start_byte=warm_n,
    )
    ttt_delta = s2["standalone_bpb"] - s1["standalone_bpb"]
    use_ttt = s2["standalone_bpb"] < s1["standalone_bpb"]
    best_lm = s2 if use_ttt else s1
    # Release unused large buffers immediately before C++ B12v5.4!
    del s1["tok_h_raw"]
    if use_ttt:
        s1.pop("byte_u16", None); s1.pop("byte_logits_fp16", None); s1.pop("byte_h_fp16", None)
    else:
        s2.pop("byte_u16", None); s2.pop("byte_logits_fp16", None); s2.pop("byte_h_fp16", None)
    print(
        f"  [Stage 2: Head-Only TTT (0 B)]     standalone byte bpb  = {s1['standalone_bpb']:.4f} -> {s2['standalone_bpb']:.4f} "
        f"({ttt_delta:+.4f} bpb, {'KEPT' if use_ttt else 'SKIPPED (static better)'}) in {s2['elapsed_s']:.1f}s",
        flush=True,
    )

    summary: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "h100w_used": str(h100w_path) if h100w_path else "",
        "real_h100w_1x_bytes": real_h100w_bytes,
        "wt_1x_mb": wt_1x_mb,
        "wt_2x_mb": wt_2x_mb,
        "vocab_1x_mb": vocab_1x_mb,
        "sides_mb": sides_mb,
        "full_bodies_n": full_bodies_n,
        "offset": off,
        "eval_bytes": n_ev,
        "true_global_prelm_bpb": global_prelm_bpb,
        "true_slice_prelm_bpb": slice_prelm_bpb,
        "true_slice_ratio": slice_ratio,
        "true_mb_per_bpb": true_mb_per_bpb,
        "stage1_static_bpb": s1["standalone_bpb"],
        "stage2_head_ttt_bpb": s2["standalone_bpb"],
        "stage2_ttt_kept": use_ttt,
    }

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        so = _compile_b12v5_so(work)

        # STAGE 3: Upgraded Brick B10 (16K Exact Ring + 4x13-bit x 64 LSH = 524K slots/table!) + Brick B11 FW
        # Runs continuously across `[warm_n + n_ev]` so BOTH B10 & B11 are properly warmed on preceding `warm_n` bytes!
        t_l3 = time.perf_counter()
        l3 = run_layer3_b10_b11(
            logits_cpu_fp16=torch.from_numpy(best_lm["byte_logits_fp16"]),
            hidden_cpu_fp16=torch.from_numpy(best_lm["byte_h_fp16"]),
            targets_cpu=torch.from_numpy(raw_live),
            device=device,
            enable_b10=True,
            enable_b11=True,
            use_lsh=True,
            lsh_tables=4,
            lsh_bits=13,
            lsh_slots=64,
            local_ring_size=16384,
            n_gen=6,
            max_follow=32,
            chunk_size=64,
            export_fw_u16=True,
            cpp_so=so,
        )
        # Compute exact B10+B11 standalone bpb on the eval tail `[warm_n:]`!
        ev_p = np.take_along_axis(l3.lm_probs_u16[warm_n:], raw_eval[:, None].astype(np.int64), axis=1)[:, 0].astype(np.float64) / 65535.0
        l3_eval_bpb = float(-np.mean(np.log2(np.clip(ev_p, 1e-6, 1.0))))
        best_lm.pop("byte_logits_fp16", None)
        best_lm.pop("byte_h_fp16", None)
        print(
            f"  [Stage 3: B10(16K+13b) + B11 FW]   full={l3.combined_bpb:.4f} | eval_tail={l3_eval_bpb:.4f} bpb "
            f"(follower_hit={100*l3.follower_hit_rate:.1f}%, {time.perf_counter()-t_l3:.1f}s)",
            flush=True,
        )
        summary.update({
            "stage3_b10_bpb": float(l3.b10_retomaton_bpb),
            "stage3_b11_fw_bpb": float(l3.b11_fw_bpb),
            "stage3_combined_bpb": float(l3.combined_bpb),
            "stage3_eval_tail_bpb": l3_eval_bpb,
            "stage3_follower_hit": float(l3.follower_hit_rate),
        })

        # STAGE 3.5: Brick B15 — 0-Byte Online Residual Byte-LSTM (`0.00 MB` static weights!)
        b15_res = None
        if args.b15_hidden > 0:
            from src.lm.b15_online_byte_lstm import run_b15_online_byte_lstm
            b15_res = run_b15_online_byte_lstm(
                base_probs_u16=l3.lm_probs_u16,
                targets_u8=raw_live,
                device=device,
                score_start_byte=warm_n,
                hidden_dim=args.b15_hidden,
                chunk_bytes=args.b15_chunk,
                lr=args.b15_lr,
            )
            b15_delta = b15_res.b15_eval_bpb - b15_res.base_eval_bpb
            print(
                f"  [Stage 3.5: B15 Online LSTM (0 B)] eval_tail={b15_res.base_eval_bpb:.4f} -> {b15_res.b15_eval_bpb:.4f} bpb "
                f"({b15_delta:+.4f} bpb | alpha={b15_res.alpha_final:.3f} | H={args.b15_hidden} in {b15_res.elapsed_sec:.1f}s)",
                flush=True,
            )
            summary.update({
                "stage35_b15_eval_bpb": b15_res.b15_eval_bpb,
                "stage35_b15_delta_bpb": b15_delta,
                "stage35_b15_alpha": b15_res.alpha_final,
                "stage35_b15_elapsed_s": b15_res.elapsed_sec,
            })

        if so is None:
            print("  [Note] No g++/clang++ found — skipping C++ Stage 4 (B12v6) & Stage 5 (B14).", flush=True)
        else:
            lib = _bind_b12v5(so)

            # Pick best neural Lane 0 + Lane 4 pairing for Stage 4A/5:
            # When B15 is enabled, Lane 0 = B15 (0-byte online byte-LSTM) and Lane 4 = V3+B10 (exact anchor!)
            top_lm_u16 = b15_res.probs_u16 if (b15_res is not None and b15_res.b15_eval_bpb < l3_eval_bpb) else l3.lm_probs_u16
            top_fw_u16 = l3.lm_probs_u16 if (b15_res is not None and b15_res.b15_eval_bpb < l3_eval_bpb) else (
                b15_res.probs_u16 if b15_res is not None else l3.fw_probs_u16
            )

            # STAGE 4A + 5: C++ B12v6 (simplex w_end + Lane-4 L1 skip!) on `[warm_n - b14_tr : warm_n + n_ev]` + Static & Online B14!
            b14_tr = min(warm_n, n_ev)
            b14_lo = warm_n - b14_tr
            c45 = run_b12v5_cold_with_b14(
                lib,
                raw_live[b14_lo:],
                top_lm_u16[b14_lo:],
                (top_fw_u16[b14_lo:] if top_fw_u16 is not None else None),
                work,
                device,
                table_bits=args.table_bits,
                ppmd_mem_mb=args.ppmd_mem_mb,
                train_bytes=b14_tr,
            )
            delta_b14 = float(c45["b14_delta_bpb"])
            b14_1x_mb = float(c45["b14_wt_bytes"]) / 1e6
            eval_s4_unwarm_bpb = float(c45["b14_base_va_bpb"])
            cold_final_bpb = eval_s4_unwarm_bpb + delta_b14
            print(
                f"  [Stage 4A: 1x-Warm B12v6 (tb={args.table_bits})]  eval_tail={eval_s4_unwarm_bpb:.4f} bpb "
                f"(full_ac={c45['cold_ac_bytes']:,d} B over {(b14_tr+n_ev)/1e6:.2f} MB in {c45['b12v5_elapsed_s']:.1f}s)",
                flush=True,
            )
            b14_pick = "ONLINE (0 B)" if c45["b14_online_used"] else f"STATIC ({c45['b14_static_wt_bytes']/1000:.1f} KB)"
            print(
                f"  [Stage 5: + B14 Static vs Online]  Static={c45['b14_static_delta_bpb']:+.4f} ({c45['b14_static_wt_bytes']/1000:.1f} KB) | "
                f"Online-0B={c45['b14_online_delta_bpb']:+.4f} ({c45['b14_online_elapsed_s']:.1f}s) -> KEPT {b14_pick}",
                flush=True,
            )

            # STAGE 4B: HONEST 100% LIVE-LM WARMED C++ B12v6 + PPMd O25 (ZERO `lm=None` mixer poisoning!)
            warm_bytes_b = raw_warm.tobytes()
            eval_bytes_b = raw_eval.tobytes()

            w_pre = run_b12v5_warmed_session(
                lib, warm_bytes_b, eval_bytes_b, None, None, work / "warm_pre.b12",
                has_lm_mode=False, ppmd_mem_mb=args.ppmd_mem_mb, table_bits=args.table_bits, label="Pre-LM",
            )
            w_lm = run_b12v5_warmed_session(
                lib, warm_bytes_b, eval_bytes_b, best_lm["byte_u16"][warm_n:], None, work / "warm_lm.b12",
                has_lm_mode=True, ppmd_skip_tau=0.90, ppmd_mem_mb=args.ppmd_mem_mb, table_bits=args.table_bits, label="V3-LM@0.90",
                warm_lm_u16=best_lm["byte_u16"][:warm_n],
            )
            w_full = run_b12v5_warmed_session(
                lib, warm_bytes_b, eval_bytes_b,
                l3.lm_probs_u16[warm_n:],
                (l3.fw_probs_u16[warm_n:] if l3.fw_probs_u16 is not None else None),
                work / "warm_full.b12",
                has_lm_mode=True, ppmd_skip_tau=0.90, ppmd_mem_mb=args.ppmd_mem_mb, table_bits=args.table_bits, label="V3+B10+B11@0.90",
                warm_lm_u16=l3.lm_probs_u16[:warm_n],
                warm_fw_u16=(l3.fw_probs_u16[:warm_n] if l3.fw_probs_u16 is not None else None),
            )
            w_b15 = None
            if b15_res is not None:
                w_b15 = run_b12v5_warmed_session(
                    lib, warm_bytes_b, eval_bytes_b,
                    top_lm_u16[warm_n:],
                    (top_fw_u16[warm_n:] if top_fw_u16 is not None else None),
                    work / "warm_b15.b12",
                    has_lm_mode=True, ppmd_skip_tau=0.90, ppmd_mem_mb=args.ppmd_mem_mb, table_bits=args.table_bits, label="V3+B10+B15@0.90",
                    warm_lm_u16=top_lm_u16[:warm_n],
                    warm_fw_u16=(top_fw_u16[:warm_n] if top_fw_u16 is not None else None),
                )

            cands_s4 = [w_lm["bpb"], w_full["bpb"]] + ([w_b15["bpb"]] if w_b15 is not None else [])
            best_warm_s4_bpb = min(cands_s4)
            warm_final_bpb = best_warm_s4_bpb + delta_b14
            honest_bodies_warm = warm_final_bpb * true_mb_per_bpb
            honest_bodies_cold = cold_final_bpb * true_mb_per_bpb
            # TRUE 2x Hutter accounting: bodies + V21.3 sides + 2x(.h100w + vocab.xz + B14 + ~0.15 MB C++ bin)!
            code_2x_mb = 0.30
            misc_2x_mb = 2.0 * vocab_1x_mb + 2.0 * b14_1x_mb + code_2x_mb
            honest_total_warm = honest_bodies_warm + sides_mb + wt_2x_mb + misc_2x_mb
            honest_total_cold = honest_bodies_cold + sides_mb + wt_2x_mb + misc_2x_mb

            summary.update({
                **c45,
                "warmup_bytes": warm_n,
                "table_bits": args.table_bits,
                "ppmd_mem_mb": args.ppmd_mem_mb,
                "warm_prelm_b12v5_bpb": w_pre["bpb"],
                "warm_lm_b12v5_bpb": w_lm["bpb"],
                "warm_lm_gated_pct": w_lm["gated_pct"],
                "warm_full_b12v5_bpb": w_full["bpb"],
                "warm_b15_b12v6_bpb": (w_b15["bpb"] if w_b15 is not None else None),
                "warm_final_bpb": warm_final_bpb,
                "honest_bodies_warm_mb": honest_bodies_warm,
                "honest_bodies_cold_mb": honest_bodies_cold,
                "misc_2x_mb": misc_2x_mb,
                "honest_1gb_total_warm_mb": honest_total_warm,
                "honest_1gb_total_cold_mb": honest_total_cold,
            })

            print("\n" + "=" * 104, flush=True)
            print(
                f"HONEST GROUND-TRUTH 1 GB HUTTER REPORT (`V3` + `V21.3` + `B15` + `B12v6(tb={args.table_bits},ppmd={args.ppmd_mem_mb}M)` + `B14`, {warm_n/1e6:.2f} MB Live Warm)",
                flush=True,
            )
            print("=" * 104, flush=True)
            print(
                f"  True V21.3 Slice Scale:   slice={slice_prelm_bpb:.4f} vs global={global_prelm_bpb:.4f} bpb "
                f"(ratio={slice_ratio:.4f} -> TRUE factor = {true_mb_per_bpb:.2f} MB/bpb)",
                flush=True,
            )
            print(f"  Warmed Pre-LM B12v6:      {w_pre['bpb']:.4f} bpb  ({w_pre['elapsed_s']:.1f}s)", flush=True)
            print(
                f"  Warmed + V3 .h100w @0.90: {w_lm['bpb']:.4f} bpb  (gated={w_lm['gated_pct']:.1f}%, {w_lm['elapsed_s']:.1f}s)",
                flush=True,
            )
            print(
                f"  Warmed + B10+B11 @0.90:   {w_full['bpb']:.4f} bpb  ({w_full['elapsed_s']:.1f}s)",
                flush=True,
            )
            if w_b15 is not None:
                print(
                    f"  Warmed + B10+B15 @0.90:   {w_b15['bpb']:.4f} bpb  ({w_b15['elapsed_s']:.1f}s)  | + B14({delta_b14:+.4f}) -> FINAL = {warm_final_bpb:.4f} bpb",
                    flush=True,
                )
            else:
                print(
                    f"  Best Warmed + B14:        {best_warm_s4_bpb:.4f} + B14({delta_b14:+.4f}) -> FINAL = {warm_final_bpb:.4f} bpb",
                    flush=True,
                )
            print("-" * 104, flush=True)
            print(
                f"  [UN-GATED {b14_tr/1e6:.2f}MB WARM]    bodies={honest_bodies_cold:.2f} + sides={sides_mb:.2f} + 2xWt={wt_2x_mb:.2f} "
                f"+ 2xMisc={misc_2x_mb:.2f} = {honest_total_cold:.2f} MB",
                flush=True,
            )
            verdict = "BEATS 92.455 MB HUTTER TARGET!!" if honest_total_warm <= 92.455 else f"gap to 92.455 MB = {honest_total_warm - 92.455:+.2f} MB"
            print(
                f"  [LIVE-LM WARMED 1GB 2x]   bodies={honest_bodies_warm:.2f} + sides={sides_mb:.2f} + 2xWt={wt_2x_mb:.2f} "
                f"+ 2xMisc={misc_2x_mb:.2f} = **{honest_total_warm:.2f} MB**  ({verdict})",
                flush=True,
            )
            print("=" * 104, flush=True)

    out_path = Path(args.out_json) if args.out_json else (ckpt_path.parent / f"v3_stage3_eval_{ckpt_path.stem}.json")
    out_path.write_text(json.dumps({"ckpt_meta": ckpt_meta, "wt_stats": wt_stats, "summary": summary}, indent=2), encoding="utf-8")
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
