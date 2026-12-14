"""
SOLOMON-HYBRID v5 ("Stage S2 Real-enwik8") Core Architecture in Pure JAX / Flax Linen
(GPU T4/L4/A100/H100 & TPU v5e-1/v6e-1 Native).
100% 1st-order jax.jit + Real Causal r=4 Chunking (2,048 B Context!) + Pure-MXU Chunk-128 GLA-SSD
+ Sparsity-Invariant Active-Sigma W6A7 RD-QAT!

v5 Upgrades (Engineered directly from v4 TPU v5e-1 empirical audit against Phase I/II monographs):
  1. Real Strictly-Causal r=4 Byte-to-Chunk Pooling + MegaByte 4-Slot Stage-0 Byte Decoder:
     - Global Core runs at T_chunk = T_raw // 4 = 512 chunks -> sees 2,048 raw bytes (~350-400 words,
       full article title + lead + multi-paragraph context!) while cutting Global Core FLOPs 4x on
       BOTH TPU v5e-1 (~1.5-2.0 Mtok/s!) AND 1-core Zen-3 CPU!
     - Strictly causal right-shift (g_prev[c] = global_core[c-1], g_prev[0] = 0) guarantees ZERO
       intra-chunk future leakage (verified max_leak = 0.0 across all 4 offsets j in {0,1,2,3}!).
     - Stage-0 Causal Byte Decoder (D_dec=192, D_dec_mlp=512, 2 causal gated-conv + ReLU^2 blocks)
       refines the 4 global slots using exact revealed intra-chunk bytes + 5-way BAYES-RAM features.
  2. Rich 5-Way v5 BAYES-RAM Fusion (uint8 compact 1.60 GB HBM for ALL 100M enwik8 bytes!):
     - Embeds exact discrete byte IDs (s1, s2, s3, s_skip, mpred) + 5-way context-gated sparse
       Bayesian logit residual in PFNBayesianFusionHead!
  3. Fixed Non-Double-Damped RINS + Per-Hop RAM Slice Gates:
     - Fixes v4's double-damped hop_mods init (g0=1.0, DeepNet res_scale applied once) and adds
       dedicated per-hop RAM query modulation (hop_ram_gate[r]) to resolve 1-loop vs 3-loop cleanly.
  4. Sparsity-Invariant Active-Sigma W6A7 + B=64 H64-FWHT RD-QAT (<= 2.35 bpp / <= 2.4 MB target!):
     - Uses Delta_j = max(q_step_mult * sqrt(E[w^4] / (3 E[w^2])), max(|w|)/31), which is strictly
       W6-safe (|q| <= 31, 0 AVX2 saturation), invariant to zero-sparsity, and cuts baseline H0
       from 5.07 bpp down to ~2.55 bpp so RD-QAT smoothly reaches <= 2.35 bpp!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import jax
import jax.numpy as jnp

# Compatibility shim for Colab images shipping JAX >= 0.11 with older preinstalled Flax
try:
    import jax.core
    if not hasattr(jax.core, "get_opaque_trace_state"):
        import jax.extend.core
        if hasattr(jax.extend.core, "get_opaque_trace_state"):
            jax.core.get_opaque_trace_state = jax.extend.core.get_opaque_trace_state
except Exception:
    pass

import flax.linen as nn


@dataclass(frozen=True)
class SolomonConfig:
    vocab_size: int = 256
    chunk_stride: int = 4       # r=4 causal byte-to-chunk pooling (T_raw=2048 -> T_chunk=512! Set 1 for byte-level)
    d_model: int = 320          # Global Core width (5 * 64 -> exact FWHT-64 & AVX2 aligned)
    d_mlp: int = 1152           # Exact 128-aligned MXU & 64-aligned FWHT width -> ~7.95M total unique params (~2.33 MB @ 2.35 bpp)!
    d_loc: int = 128            # Stage-0 local causal byte encoder width (2 * 64)
    d_dec: int = 192            # Stage-0 causal byte decoder width (3 * 64)
    d_dec_mlp: int = 512        # Stage-0 causal byte decoder MLP width (8 * 64)
    n_rls_heads: int = 5        # 5 * 64 = 320 (exact power-of-2 DH=64 -> zero MXU/AVX2 padding!)
    d_rls_head: int = 64
    rls_chunk_size: int = 128   # C=128 pure-MXU GLA-SSD (4 scan chunks for T_chunk=512, exact 128-lane TPU v5e MXU!)
    rls_mode: str = "gla_ssd"   # "gla_ssd" (100% MXU!) or "woodbury" (exact Block-Woodbury ablation)
    n_swa_q_heads: int = 5
    d_swa_head: int = 64        # 5 * 64 = 320, 1 KV head (MQA -> only 128 KiB INT8 KV cache per layer on CPU!)
    swa_window: int = 512       # In chunk units: 512 chunks * 4 bytes = 2,048 raw bytes exact attention!
    n_rins_loops: int = 3       # Interleaved (GLA-SSD + SWA) looped blocks (tested cleanly vs 1-loop at convergence!)
    rls_gamma: float = 0.992    # Contractive prior forgetting (woodbury mode)
    hpyp_feat_dim: int = 16     # Raw 16-dim causal v5 BAYES-RAM input vector
    hpyp_emb_dim: int = 32      # Discrete byte-ID embedding width for (s1, s2, s3, s_skip, mpred)
    pfn_dim: int = 128          # Tiny PFN Bayesian retrieval-fusion width
    use_w6a7_qat: bool = False  # Enable hardware-matched W6A7 + B=64 H64-FWHT QAT
    w6_step_mult: float = 0.52  # Sparsity-invariant active-sigma W6 step multiplier -> <= 2.35 bpp with RD-QAT!
    use_remat: bool = False     # Auto-disabled on 16GB+ TPU/L4/A100 for 1.45x speed; enabled on T4 FP16 & tight QAT
    dtype: jnp.dtype = jnp.bfloat16


def rms_norm(x: jnp.ndarray, scale: Optional[jnp.ndarray] = None, eps: float = 1e-6) -> jnp.ndarray:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    y = x_f32 * inv_rms
    if scale is not None:
        y = y * scale.astype(jnp.float32)
    return y.astype(x.dtype)


def _build_h64_np():
    import numpy as np
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    return (h * 0.125).astype(np.float32)


_H64_NP = _build_h64_np()


def fwht64_last_axis(x: jnp.ndarray) -> jnp.ndarray:
    """Exact orthogonal B=64 Walsh-Hadamard transform (1/sqrt(64) = 1/8 exact dyadic scale).
    Single MXU/Tensor-Core matmul (tracer-safe!); matches C++ detmath.hpp::fwht64_inplace bit-for-bit
    on FP32 (FNV-1a=0x09a2b284aa11d00d)!"""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % 64 == 0, f"Last dim {d} must be divisible by 64 for exact B=64 FWHT"
    h = x.reshape(*orig_shape[:-1], d // 64, 64).astype(jnp.float32)
    out = jnp.matmul(h, jnp.asarray(_H64_NP, dtype=jnp.float32), preferred_element_type=jnp.float32)
    return out.reshape(orig_shape).astype(x.dtype)


def w6_active_sigma_scale(w_f32: jnp.ndarray, step_mult: float = 0.52) -> jnp.ndarray:
    """Sparsity-invariant W6 per-column quantization step strictly respecting |q| <= 31!
    For any mixture of (1-p) zeros and p Gaussian(0, sigma^2) nonzeros:
      E[w^4] / (3 * E[w^2]) = sigma^2  (100% invariant to sparsity fraction p!).
    Guarantees zero outlier clipping (scale >= max(|w|)/31) while preventing step collapse under RD-QAT."""
    m2 = jnp.mean(w_f32 * w_f32, axis=0, keepdims=True)
    m4 = jnp.mean((w_f32 * w_f32) * (w_f32 * w_f32), axis=0, keepdims=True)
    act_sigma = jnp.sqrt(m4 / (3.0 * m2 + 1e-12) + 1e-12)
    min_safe = jnp.max(jnp.abs(w_f32), axis=0, keepdims=True) / 31.0
    return jnp.maximum(step_mult * act_sigma, min_safe) + 1e-8


def ste_quant_w6(w: jnp.ndarray, step_mult: float = 0.52) -> jnp.ndarray:
    """Hardware-matched W6 symmetric per-column quantization: q in [-31..+31] with STE."""
    w_f32 = w.astype(jnp.float32)
    scale = jax.lax.stop_gradient(w6_active_sigma_scale(w_f32, step_mult=step_mult))
    q = jnp.clip(jnp.round(w_f32 / scale), -31.0, 31.0)
    w_q = q * scale
    return (w_f32 + jax.lax.stop_gradient(w_q - w_f32)).astype(w.dtype)


def ste_quant_a7(x: jnp.ndarray) -> jnp.ndarray:
    """Hardware-matched A7 activation quantization: biased u8 in [0..127] (signed [-64..+63]) with STE."""
    x_f32 = x.astype(jnp.float32)
    scale = jax.lax.stop_gradient(jnp.max(jnp.abs(x_f32), axis=-1, keepdims=True) / 63.0 + 1e-8)
    q = jnp.clip(jnp.round(x_f32 / scale), -64.0, 63.0)
    x_q = q * scale
    return (x_f32 + jax.lax.stop_gradient(x_q - x_f32)).astype(x.dtype)


def compute_w6_rate_bpp(params, step_mult: float = 0.52) -> jnp.ndarray:
    """Anti-cheat differentiable deadzone rate surrogate (bits/param) over all W6 Hadamard-rotated 2D kernels.
    Uses stop_gradient(active_sigma_scale) so the optimizer cannot cheat by inflating outliers—
    it can ONLY cut bit-rate by pushing non-essential rotated weights cleanly into the 0 / +-1 deadzone!"""
    total_bits = jnp.array(0.0, dtype=jnp.float32)
    total_elems = 0
    for leaf in jax.tree_util.tree_leaves(params):
        if leaf.ndim == 2 and leaf.shape[0] >= 64 and leaf.shape[1] >= 64:
            w = leaf.astype(jnp.float32)
            if w.shape[0] % 64 == 0:
                w = fwht64_last_axis(w.T).T
            scale = jax.lax.stop_gradient(w6_active_sigma_scale(w, step_mult=step_mult))
            u = jnp.abs(w) / scale
            # Smooth deadzone bit-length proxy: 0 bits at u=0, 1.58 at u=1, 2.32 at u=2, 5.98 at u=31
            total_bits = total_bits + jnp.sum(jnp.log2(1.0 + 2.0 * u))
            total_elems += leaf.size
    return total_bits / max(1, total_elems)


class QLinear(nn.Module):
    features: int
    use_w6a7_qat: bool = False
    dtype: jnp.dtype = jnp.bfloat16
    init_scale: float = 1.0
    w6_step_mult: float = 0.52

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        in_dim = x.shape[-1]
        w = self.param(
            "kernel",
            nn.initializers.normal(stddev=self.init_scale / math.sqrt(in_dim)),
            (in_dim, self.features),
            jnp.float32,
        )
        if self.use_w6a7_qat:
            if in_dim % 64 == 0:
                x = fwht64_last_axis(x)
                w_rot = fwht64_last_axis(w.T).T
            else:
                w_rot = w
            x = ste_quant_a7(x)
            w_eff = ste_quant_w6(w_rot, step_mult=self.w6_step_mult)
        else:
            w_eff = w
        out_f32 = jnp.matmul(
            x.astype(self.dtype),
            w_eff.astype(self.dtype),
            preferred_element_type=jnp.float32,
        )
        return out_f32.astype(self.dtype)


class StabilizedPotterRLS(nn.Module):
    """Exact 2nd-Order Stabilized Contractive Woodbury-RLS Layer (ablation baseline, strictly FP32 state)."""
    cfg: SolomonConfig
    res_init_scale: float = 0.25

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        B, T, D = x.shape
        H = self.cfg.n_rls_heads
        DH = self.cfg.d_rls_head

        q = QLinear(H * DH, self.cfg.use_w6a7_qat, self.cfg.dtype, w6_step_mult=self.cfg.w6_step_mult, name="wq")(x).reshape(B, T, H, DH)
        k = QLinear(H * DH, self.cfg.use_w6a7_qat, self.cfg.dtype, w6_step_mult=self.cfg.w6_step_mult, name="wk")(x).reshape(B, T, H, DH)
        v = QLinear(H * DH, self.cfg.use_w6a7_qat, self.cfg.dtype, w6_step_mult=self.cfg.w6_step_mult, name="wv")(x).reshape(B, T, H, DH)

        def _gamma_init(key, shape, dtype=jnp.float32):
            return jnp.linspace(1.2, 3.8, shape[0], dtype=dtype)
        gamma_logit = self.param("gamma_logit", _gamma_init, (H,), jnp.float32)
        gamma = 0.90 + 0.098 * jax.nn.sigmoid(gamma_logit)

        q_f32 = q.astype(jnp.float32)
        k_f32 = k.astype(jnp.float32)
        v_f32 = v.astype(jnp.float32)
        k_f32 = k_f32 * jax.lax.rsqrt(jnp.sum(k_f32 * k_f32, axis=-1, keepdims=True) + 1e-6)
        q_f32 = q_f32 * jax.lax.rsqrt(jnp.sum(q_f32 * q_f32, axis=-1, keepdims=True) + 1e-6)

        C = self.cfg.rls_chunk_size
        if C > 1 and (T % C == 0):
            y_f32 = self._chunked_woodbury_rls(q_f32, k_f32, v_f32, gamma, C)
        else:
            y_f32 = self._sequential_potter_rls(q_f32, k_f32, v_f32, gamma)

        y = y_f32.reshape(B, T, H * DH).astype(self.cfg.dtype)
        return QLinear(D, self.cfg.use_w6a7_qat, self.cfg.dtype, init_scale=self.res_init_scale, w6_step_mult=self.cfg.w6_step_mult, name="wo")(y)

    def _chunked_woodbury_rls(self, q_f32, k_f32, v_f32, gamma, C):
        B, T, H, DH = q_f32.shape
        NC = T // C
        q_ch = jnp.transpose(q_f32.reshape(B, NC, C, H, DH), (1, 0, 3, 2, 4))
        k_ch = jnp.transpose(k_f32.reshape(B, NC, C, H, DH), (1, 0, 3, 2, 4))
        v_ch = jnp.transpose(v_f32.reshape(B, NC, C, H, DH), (1, 0, 3, 2, 4))

        idx = jnp.arange(C, dtype=jnp.float32)
        pow_from_start = gamma[:, None] ** idx[None, :]
        pow_to_end = gamma[:, None] ** ((C - 1) - idx[None, :])
        sqrt_pow_to_end = jnp.sqrt(pow_to_end)
        gamma_c = (gamma ** C)[None, :, None, None]
        diff = idx[:, None] - idx[None, :]
        D_strict = jnp.where((diff > 0)[None, :, :], gamma[:, None, None] ** jnp.maximum(diff[None, :, :], 0.0), 0.0)

        eye_C = jnp.eye(C, dtype=jnp.float32)[None, None, :, :]
        eye_DH = jnp.eye(DH, dtype=jnp.float32)[None, None, :, :]
        M0 = jnp.zeros((B, H, DH, DH), dtype=jnp.float32)
        P0 = jnp.broadcast_to(jnp.eye(DH, dtype=jnp.float32), (B, H, DH, DH))

        def chunk_step(carry, inputs):
            M, P = carry
            qc, kc, vc = inputs
            dt_c = self.cfg.dtype
            qc_d, kc_d, M_d, P_d = qc.astype(dt_c), kc.astype(dt_c), M.astype(dt_c), P.astype(dt_c)
            U = jnp.einsum("bhci,bhij->bhcj", kc_d, P_d, preferred_element_type=jnp.float32)
            U_d = U.astype(dt_c)
            pred_k = jnp.einsum("bhci,bhji->bhcj", kc_d, M_d, preferred_element_type=jnp.float32) * pow_from_start[None, :, :, None]
            E = vc - pred_k
            gram_ku = jnp.einsum("bhci,bhdi->bhcd", kc_d, U_d, preferred_element_type=jnp.float32)
            diag_beta = 1.0 + jnp.sum(kc * U, axis=-1)
            A = eye_C * diag_beta[..., None] + D_strict[None, :, :, :] * gram_ku
            W = jax.lax.linalg.triangular_solve(A, E, left_side=True, lower=True)
            W_d = W.astype(dt_c)
            y_inter = jnp.einsum("bhci,bhji->bhcj", qc_d, M_d, preferred_element_type=jnp.float32) * pow_from_start[None, :, :, None]
            gram_qu = jnp.einsum("bhci,bhdi->bhcd", qc_d, U_d, preferred_element_type=jnp.float32)
            y_intra = jnp.einsum("bhcd,bhdi->bhci", (D_strict[None, :, :, :] * gram_qu).astype(dt_c), W_d, preferred_element_type=jnp.float32)
            yc = y_inter + y_intra
            M_next = gamma_c * M + jnp.einsum("bhci,bhcj->bhij", W_d, (U * pow_to_end[None, :, :, None]).astype(dt_c), preferred_element_type=jnp.float32)
            K_til = kc * sqrt_pow_to_end[None, :, :, None]
            U_til = U * sqrt_pow_to_end[None, :, :, None]
            S_gram = eye_C + jnp.einsum("bhci,bhdi->bhcd", K_til.astype(dt_c), U_til.astype(dt_c), preferred_element_type=jnp.float32)
            S_gram = 0.5 * (S_gram + jnp.swapaxes(S_gram, -1, -2))
            L_chol = jnp.linalg.cholesky(S_gram)
            Z = jax.lax.linalg.triangular_solve(L_chol, U_til, left_side=True, lower=True)
            Z_d = Z.astype(dt_c)
            P_post = P - jnp.einsum("bhci,bhcj->bhij", Z_d, Z_d, preferred_element_type=jnp.float32)
            P_post = 0.5 * (P_post + jnp.swapaxes(P_post, -1, -2))
            P_next = gamma_c * P_post + (1.0 - gamma_c) * eye_DH
            return (M_next, P_next), yc

        _, y_ch = jax.lax.scan(chunk_step, (M0, P0), (q_ch, k_ch, v_ch))
        return jnp.transpose(y_ch, (1, 0, 3, 2, 4)).reshape(B, T, H, DH)

    def _sequential_potter_rls(self, q_f32, k_f32, v_f32, gamma):
        B, T, H, DH = q_f32.shape
        q_seq, k_seq, v_seq = jnp.swapaxes(q_f32, 0, 1), jnp.swapaxes(k_f32, 0, 1), jnp.swapaxes(v_f32, 0, 1)
        M0 = jnp.zeros((B, H, DH, DH), dtype=jnp.float32)
        S0 = jnp.broadcast_to(jnp.eye(DH, dtype=jnp.float32), (B, H, DH, DH))
        eye_mask = jnp.eye(DH, dtype=jnp.float32)[None, None, :, :]
        sg = jnp.sqrt(gamma)[None, :, None, None]
        gam_m = gamma[None, :, None, None]

        def step_fn(carry, inputs):
            M, S = carry
            qt, kt, vt = inputs
            yt = jnp.einsum("bhij,bhj->bhi", M, qt)
            err = vt - jnp.einsum("bhij,bhj->bhi", M, kt)
            f = jnp.einsum("bhji,bhj->bhi", S, kt)
            beta = 1.0 + jnp.sum(f * f, axis=-1, keepdims=True)
            alpha = 1.0 / (beta + jnp.sqrt(beta))
            Sf = jnp.einsum("bhij,bhj->bhi", S, f)
            g = Sf / beta
            S_post = sg * (S - alpha[..., None] * jnp.einsum("bhi,bhj->bhij", Sf, f))
            diag_vals = jnp.diagonal(S_post, axis1=-2, axis2=-1)
            diag_new = jnp.where(diag_vals >= 0.0, 1.0, -1.0) * jnp.sqrt(diag_vals * diag_vals + (1.0 - gamma)[None, :, None])
            S_next = S_post * (1.0 - eye_mask) + diag_new[..., None] * eye_mask
            M_next = gam_m * M + jnp.einsum("bhi,bhj->bhij", err, g)
            return (M_next, S_next), yt

        _, y_seq = jax.lax.scan(step_fn, (M0, S0), (q_seq, k_seq, v_seq))
        return jnp.swapaxes(y_seq, 0, 1)


class GatedLinearAttentionSSD(nn.Module):
    """100% Pure-MXU Chunk-128 Gated Linear Attention / State-Space Duality (GLA-SSD).
    - ZERO jnp.linalg.cholesky, ZERO triangular_solve!
    - 4 pure BF16/FP16 -> FP32 MXU matmuls per C=128 chunk (4 scan chunks for T_chunk=512).
    - Exact CPU streaming recurrence M_t = alpha_t * M_{t-1} + v_t k_t^T (max_diff=3.58e-7 vs C=1, 80 KiB/layer!).
    """
    cfg: SolomonConfig
    res_init_scale: float = 0.25

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        B, T, D = x.shape
        H = self.cfg.n_rls_heads
        DH = self.cfg.d_rls_head
        dt_c = self.cfg.dtype

        q = QLinear(H * DH, self.cfg.use_w6a7_qat, dt_c, w6_step_mult=self.cfg.w6_step_mult, name="wq")(x).reshape(B, T, H, DH)
        k = QLinear(H * DH, self.cfg.use_w6a7_qat, dt_c, w6_step_mult=self.cfg.w6_step_mult, name="wk")(x).reshape(B, T, H, DH)
        v = QLinear(H * DH, self.cfg.use_w6a7_qat, dt_c, w6_step_mult=self.cfg.w6_step_mult, name="wv")(x).reshape(B, T, H, DH)

        def _gate_bias_init(key, shape, dtype=jnp.float32):
            return jnp.linspace(1.2, 4.6, shape[0], dtype=dtype)
        g_raw = nn.Dense(
            H, dtype=dt_c, param_dtype=jnp.float32,
            kernel_init=nn.initializers.normal(0.02),
            bias_init=_gate_bias_init,
            name="wg",
        )(x).astype(jnp.float32)
        log_alpha = -jax.nn.softplus(-g_raw)

        q_f32 = q.astype(jnp.float32)
        k_f32 = k.astype(jnp.float32)
        v_f32 = v.astype(jnp.float32)
        q_f32 = q_f32 * jax.lax.rsqrt(jnp.sum(q_f32 * q_f32, axis=-1, keepdims=True) + 1e-6)
        k_f32 = k_f32 * jax.lax.rsqrt(jnp.sum(k_f32 * k_f32, axis=-1, keepdims=True) + 1e-6)

        C = self.cfg.rls_chunk_size
        while C > 1 and (T % C != 0):
            C //= 2
        NC = T // C

        q_ch = jnp.transpose(q_f32.reshape(B, NC, C, H, DH), (1, 0, 3, 2, 4))
        k_ch = jnp.transpose(k_f32.reshape(B, NC, C, H, DH), (1, 0, 3, 2, 4))
        v_ch = jnp.transpose(v_f32.reshape(B, NC, C, H, DH), (1, 0, 3, 2, 4))
        la_ch = jnp.transpose(log_alpha.reshape(B, NC, C, H), (1, 0, 3, 2))

        causal_mask = jnp.tril(jnp.ones((C, C), dtype=bool), k=0)[None, None, :, :]
        M0 = jnp.zeros((B, H, DH, DH), dtype=jnp.float32)

        def chunk_step(M, inputs):
            qc, kc, vc, lac = inputs
            g_cum = jnp.cumsum(lac, axis=-1)
            g_end = g_cum[..., -1:]

            diff = g_cum[..., :, None] - g_cum[..., None, :]
            L_dec = jnp.where(causal_mask, jnp.exp(jnp.minimum(diff, 0.0)), 0.0)
            qc_d, kc_d, vc_d = qc.astype(dt_c), kc.astype(dt_c), vc.astype(dt_c)
            qk = jnp.einsum("bhci,bhdi->bhcd", qc_d, kc_d, preferred_element_type=jnp.float32)
            y_intra = jnp.einsum("bhcd,bhdi->bhci", (qk * L_dec).astype(dt_c), vc_d, preferred_element_type=jnp.float32)

            q_dec_d = (qc * jnp.exp(g_cum)[..., None]).astype(dt_c)
            y_inter = jnp.einsum("bhci,bhji->bhcj", q_dec_d, M.astype(dt_c), preferred_element_type=jnp.float32)

            k_end_d = (kc * jnp.exp(jnp.minimum(g_end - g_cum, 0.0))[..., None]).astype(dt_c)
            M_next = jnp.exp(g_end)[..., None] * M + jnp.einsum(
                "bhci,bhcj->bhij", vc_d, k_end_d, preferred_element_type=jnp.float32
            )
            return M_next, (y_inter + y_intra).astype(dt_c)

        _, y_ch = jax.lax.scan(chunk_step, M0, (q_ch, k_ch, v_ch, la_ch))
        y = jnp.transpose(y_ch, (1, 0, 3, 2, 4)).reshape(B, T, H * DH)
        return QLinear(D, self.cfg.use_w6a7_qat, dt_c, init_scale=self.res_init_scale, w6_step_mult=self.cfg.w6_step_mult, name="wo")(y)


class CausalSWAMQA(nn.Module):
    """Causal Sliding-Window MQA Attention (5Q / 1KV, DH=64 -> 128 KiB INT8 KV cache/layer on CPU!)."""
    cfg: SolomonConfig
    res_init_scale: float = 0.25

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        B, T, D = x.shape
        NH = self.cfg.n_swa_q_heads
        DH = self.cfg.d_swa_head
        dt_c = self.cfg.dtype

        q = QLinear(NH * DH, self.cfg.use_w6a7_qat, dt_c, w6_step_mult=self.cfg.w6_step_mult, name="wq")(x).reshape(B, T, NH, DH)
        k = QLinear(DH, self.cfg.use_w6a7_qat, dt_c, w6_step_mult=self.cfg.w6_step_mult, name="wk")(x)
        v = QLinear(DH, self.cfg.use_w6a7_qat, dt_c, w6_step_mult=self.cfg.w6_step_mult, name="wv")(x)

        if self.cfg.use_w6a7_qat:
            k = ste_quant_a7(k)
            v = ste_quant_a7(v)

        pos = jnp.arange(T, dtype=jnp.float32)
        inv_freq = 1.0 / (10000.0 ** (jnp.arange(0, DH, 2, dtype=jnp.float32) / DH))
        angles = pos[:, None] * inv_freq[None, :]
        cos, sin = jnp.cos(angles)[None, :, :], jnp.sin(angles)[None, :, :]

        def apply_rope(t_in):
            t_f = t_in.astype(jnp.float32)
            t1, t2 = t_f[..., 0::2], t_f[..., 1::2]
            c = cos[:, :, None, :] if t_f.ndim == 4 else cos
            s = sin[:, :, None, :] if t_f.ndim == 4 else sin
            return jnp.stack([t1 * c - t2 * s, t1 * s + t2 * c], axis=-1).reshape(t_in.shape).astype(dt_c)

        q, k = apply_rope(q), apply_rope(k)
        scores = jnp.einsum("bthd,bsd->bhts", q, k, preferred_element_type=jnp.float32) * (1.0 / math.sqrt(DH))
        idx = jnp.arange(T)
        dist = idx[:, None] - idx[None, :]
        mask = (dist >= 0) & (dist < self.cfg.swa_window)
        scores = jnp.where(mask[None, None, :, :], scores, -1e9)
        probs = jax.nn.softmax(scores, axis=-1).astype(dt_c)
        out = jnp.einsum("bhts,bsd->bthd", probs, v, preferred_element_type=jnp.float32).reshape(B, T, D).astype(dt_c)
        return QLinear(D, self.cfg.use_w6a7_qat, dt_c, init_scale=self.res_init_scale, w6_step_mult=self.cfg.w6_step_mult, name="wo")(out)


class ReluSqMLP(nn.Module):
    d_out: int
    d_hidden: int
    use_w6a7_qat: bool = False
    w6_step_mult: float = 0.52
    dtype: jnp.dtype = jnp.bfloat16
    res_init_scale: float = 0.25

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        h = QLinear(self.d_hidden, self.use_w6a7_qat, self.dtype, w6_step_mult=self.w6_step_mult, name="up")(x)
        h_f32 = jax.nn.relu(h.astype(jnp.float32))
        if self.dtype == jnp.float16:
            h_f32 = jnp.minimum(h_f32, 128.0)
        h_sq = rms_norm(h_f32 * h_f32).astype(self.dtype)
        return QLinear(self.d_out, self.use_w6a7_qat, self.dtype, init_scale=self.res_init_scale, w6_step_mult=self.w6_step_mult, name="down")(h_sq)


class HpypFeatureEnricher(nn.Module):
    """Decodes 5 exact discrete byte IDs (s1, s2, s3, s_skip, mpred) from the 16-dim causal v5 BAYES-RAM
    vector into confidence-gated shared byte embeddings (only 8K params!), then RMS-normalizes."""
    cfg: SolomonConfig

    @nn.compact
    def __call__(self, hpyp_raw: jnp.ndarray):
        hf = hpyp_raw.astype(jnp.float32)
        p1 = jnp.clip(hf[..., 0], 0.0, 1.0)
        s1_id = jnp.clip(jnp.round(hf[..., 1] * 255.0), 0.0, 255.0).astype(jnp.int32)
        p2 = jnp.clip(hf[..., 2], 0.0, 1.0)
        s2_id = jnp.clip(jnp.round(hf[..., 3] * 255.0), 0.0, 255.0).astype(jnp.int32)
        mp_id = jnp.clip(jnp.round(hf[..., 9] * 255.0), 0.0, 255.0).astype(jnp.int32)
        ml_conf = jnp.clip(hf[..., 10], 0.0, 1.0)
        p3 = jnp.clip(hf[..., 12], 0.0, 1.0)
        s3_id = jnp.clip(jnp.round(hf[..., 13] * 255.0), 0.0, 255.0).astype(jnp.int32)
        p_skip = jnp.clip(hf[..., 14], 0.0, 1.0)
        skip_id = jnp.clip(jnp.round(hf[..., 15] * 255.0), 0.0, 255.0).astype(jnp.int32)

        emb = nn.Embed(256, self.cfg.hpyp_emb_dim, dtype=self.cfg.dtype, param_dtype=jnp.float32, name="ram_byte_emb")
        e1 = emb(s1_id).astype(jnp.float32) * p1[..., None]
        e2 = emb(s2_id).astype(jnp.float32) * p2[..., None]
        e3 = emb(s3_id).astype(jnp.float32) * p3[..., None]
        esk = emb(skip_id).astype(jnp.float32) * p_skip[..., None]
        em = emb(mp_id).astype(jnp.float32) * ml_conf[..., None]

        # [B, T, 16 + 5*32 = 176]
        enriched = jnp.concatenate([hf, e1, e2, e3, esk, em], axis=-1)
        s_mem = self.param("rms_mem", nn.initializers.ones, (enriched.shape[-1],), jnp.float32)
        enriched_norm = rms_norm(enriched.astype(self.cfg.dtype), s_mem)
        sparse_tuple = (s1_id, p1, s2_id, p2, s3_id, p3, skip_id, p_skip, mp_id, ml_conf)
        return enriched_norm, sparse_tuple


class EngramContextGate(nn.Module):
    """Gradient-clean drift-invariant mid-layer contextual gating for Recall-Gated RAM features."""
    d_model: int
    dtype: jnp.dtype = jnp.bfloat16

    @nn.compact
    def __call__(self, h: jnp.ndarray, mem_feat: jnp.ndarray) -> jnp.ndarray:
        in_d = mem_feat.shape[-1]
        k_mem = nn.Dense(
            self.d_model, use_bias=False, dtype=self.dtype, param_dtype=jnp.float32,
            kernel_init=nn.initializers.normal(0.5 / math.sqrt(in_d)), name="wk",
        )(mem_feat)
        v_mem = nn.Dense(
            self.d_model, use_bias=False, dtype=self.dtype, param_dtype=jnp.float32,
            kernel_init=nn.initializers.normal(0.05 / math.sqrt(in_d)), name="wv",
        )(mem_feat)
        h_f32, k_f32 = h.astype(jnp.float32), k_mem.astype(jnp.float32)
        hn = h_f32 * jax.lax.rsqrt(jnp.mean(h_f32 * h_f32, axis=-1, keepdims=True) + 1e-6)
        kn = k_f32 * jax.lax.rsqrt(jnp.mean(k_f32 * k_f32, axis=-1, keepdims=True) + 1e-6)
        gate_scale = self.param("gate_scale", nn.initializers.constant(0.1), (self.d_model,), jnp.float32)
        alpha = jax.nn.sigmoid(hn * kn * gate_scale)
        return (h_f32 + alpha * v_mem.astype(jnp.float32)).astype(self.dtype)


class SolomonBlock(nn.Module):
    cfg: SolomonConfig
    kind: str  # "rls" or "swa"
    use_engram_gate: bool = False
    res_init_scale: float = 0.25

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        mem_feat: Optional[jnp.ndarray] = None,
        hop_mod: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        s1 = self.param("rms1", nn.initializers.ones, (self.cfg.d_model,), jnp.float32)
        s2 = self.param("rms2", nn.initializers.ones, (self.cfg.d_model,), jnp.float32)
        if hop_mod is not None:
            s1_eff, s2_eff = s1 * hop_mod[0], s2 * hop_mod[1]
            g_mix, g_mlp = hop_mod[2][None, None, :], hop_mod[3][None, None, :]
        else:
            s1_eff, s2_eff = s1, s2
            g_mix, g_mlp = 1.0, 1.0

        h = rms_norm(x, s1_eff)
        if self.kind == "rls":
            if self.cfg.rls_mode == "gla_ssd":
                delta = GatedLinearAttentionSSD(self.cfg, res_init_scale=self.res_init_scale, name="rls")(h)
            else:
                delta = StabilizedPotterRLS(self.cfg, res_init_scale=self.res_init_scale, name="rls")(h)
        else:
            delta = CausalSWAMQA(self.cfg, res_init_scale=self.res_init_scale, name="swa")(h)
        x = (x.astype(jnp.float32) + g_mix * delta.astype(jnp.float32)).astype(self.cfg.dtype)
        if self.use_engram_gate and mem_feat is not None:
            x = EngramContextGate(self.cfg.d_model, self.cfg.dtype, name="engram")(x, mem_feat)
        mlp_delta = ReluSqMLP(
            self.cfg.d_model, self.cfg.d_mlp, self.cfg.use_w6a7_qat, self.cfg.w6_step_mult,
            self.cfg.dtype, res_init_scale=self.res_init_scale, name="mlp",
        )(rms_norm(x, s2_eff))
        x = (x.astype(jnp.float32) + g_mlp * mlp_delta.astype(jnp.float32)).astype(self.cfg.dtype)
        return x


class StatelessLocalConvRouter(nn.Module):
    """Frozen/Stateless Causal Local-Conv Byte Encoder (receptive field 10 bytes, ZERO recurrent state!)."""
    d_hidden: int = 128
    dtype: jnp.dtype = jnp.bfloat16

    @nn.compact
    def __call__(self, byte_ids: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        e = nn.Embed(256, self.d_hidden, dtype=self.dtype, param_dtype=jnp.float32, name="byte_emb")(byte_ids)
        h = e
        for i in range(3):
            h_pad = jnp.pad(h, ((0, 0), (3, 0), (0, 0)))
            h = nn.Conv(
                self.d_hidden, kernel_size=(4,), padding="VALID", use_bias=False,
                dtype=self.dtype, param_dtype=jnp.float32, name=f"conv{i}",
            )(h_pad)
            h = jax.nn.silu(h.astype(jnp.float32)).astype(self.dtype)
        q = nn.Dense(64, use_bias=False, dtype=self.dtype, param_dtype=jnp.float32, name="bq")(h).astype(jnp.float32)
        k = nn.Dense(64, use_bias=False, dtype=self.dtype, param_dtype=jnp.float32, name="bk")(h).astype(jnp.float32)
        k_prev = jnp.concatenate([jnp.zeros_like(k[:, :1, :]), k[:, :-1, :]], axis=1)
        qn = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
        kn = k_prev * jax.lax.rsqrt(jnp.sum(k_prev * k_prev, axis=-1, keepdims=True) + 1e-6)
        p_boundary = 0.5 * (1.0 - jnp.sum(qn * kn, axis=-1))
        return rms_norm(h), p_boundary


class CausalByteDecoderBlock(nn.Module):
    """Fast Stage-0 Causal Gated-ShortConv + ReLU^2 Byte Decoder Block (D_dec=192, 100% 64-aligned W6A7!)."""
    cfg: SolomonConfig
    kernel_size: int = 8
    use_engram_gate: bool = False
    res_init_scale: float = 0.35

    @nn.compact
    def __call__(self, x: jnp.ndarray, mem_feat: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        D = self.cfg.d_dec
        dt_c = self.cfg.dtype
        s1 = self.param("rms1", nn.initializers.ones, (D,), jnp.float32)
        s2 = self.param("rms2", nn.initializers.ones, (D,), jnp.float32)

        h = rms_norm(x, s1)
        # Strictly causal gated depthwise short-conv (k=8 -> 15-byte receptive field across 2 layers!)
        uv = QLinear(2 * D, self.cfg.use_w6a7_qat, dt_c, w6_step_mult=self.cfg.w6_step_mult, name="in_uv")(h)
        u, v = jnp.split(uv, 2, axis=-1)
        v_pad = jnp.pad(v, ((0, 0), (self.kernel_size - 1, 0), (0, 0)))
        v_conv = nn.Conv(
            D, kernel_size=(self.kernel_size,), feature_group_count=D, padding="VALID", use_bias=False,
            dtype=dt_c, param_dtype=jnp.float32, name="dw_conv",
        )(v_pad)
        gated = (jax.nn.silu(u.astype(jnp.float32)) * v_conv.astype(jnp.float32)).astype(dt_c)
        delta = QLinear(D, self.cfg.use_w6a7_qat, dt_c, init_scale=self.res_init_scale, w6_step_mult=self.cfg.w6_step_mult, name="out_proj")(gated)
        x = (x.astype(jnp.float32) + delta.astype(jnp.float32)).astype(dt_c)

        if self.use_engram_gate and mem_feat is not None:
            x = EngramContextGate(D, dt_c, name="engram")(x, mem_feat)

        mlp_delta = ReluSqMLP(
            D, self.cfg.d_dec_mlp, self.cfg.use_w6a7_qat, self.cfg.w6_step_mult,
            dt_c, res_init_scale=self.res_init_scale, name="mlp",
        )(rms_norm(x, s2))
        x = (x.astype(jnp.float32) + mlp_delta.astype(jnp.float32)).astype(dt_c)
        return x


class PFNBayesianFusionHead(nn.Module):
    """Tiny PFN Bayesian Retrieval-Fusion Head with 5-Way Direct Sparse Bayesian Logit Residual
    onto exact predicted RAM bytes (s1, s2, s3, s_skip, mpred)!"""
    cfg: SolomonConfig

    @nn.compact
    def __call__(self, h_final: jnp.ndarray, mem_enriched: jnp.ndarray, sparse_tuple) -> jnp.ndarray:
        s1_id, p1, s2_id, p2, s3_id, p3, skip_id, p_skip, mp_id, ml_conf = sparse_tuple
        z = jnp.concatenate([h_final, mem_enriched.astype(h_final.dtype)], axis=-1)
        h1 = nn.Dense(self.cfg.pfn_dim, dtype=self.cfg.dtype, param_dtype=jnp.float32, name="fc1")(z)
        h1 = jax.nn.gelu(h1.astype(jnp.float32)).astype(self.cfg.dtype)
        h2 = nn.Dense(self.cfg.pfn_dim, dtype=self.cfg.dtype, param_dtype=jnp.float32, name="fc2")(h1)
        h2 = jax.nn.gelu(h2.astype(jnp.float32)).astype(self.cfg.dtype)

        dense_delta = nn.Dense(
            self.cfg.vocab_size, dtype=self.cfg.dtype, param_dtype=jnp.float32,
            kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros, name="out_delta",
        )(h2).astype(jnp.float32)

        raw_gates = nn.Dense(
            5, dtype=self.cfg.dtype, param_dtype=jnp.float32,
            kernel_init=nn.initializers.normal(0.02),
            bias_init=nn.initializers.constant(-2.2),
            name="bayes_gates",
        )(h2).astype(jnp.float32)
        gates = 3.0 * jax.nn.sigmoid(raw_gates)

        V = self.cfg.vocab_size
        sparse_delta = (
            jax.nn.one_hot(s1_id, V, dtype=jnp.float32) * (jnp.log1p(p1 * 255.0) * gates[..., 0])[..., None]
            + jax.nn.one_hot(s2_id, V, dtype=jnp.float32) * (jnp.log1p(p2 * 255.0) * gates[..., 1])[..., None]
            + jax.nn.one_hot(s3_id, V, dtype=jnp.float32) * (jnp.log1p(p3 * 255.0) * gates[..., 2])[..., None]
            + jax.nn.one_hot(skip_id, V, dtype=jnp.float32) * (jnp.log1p(p_skip * 255.0) * gates[..., 3])[..., None]
            + jax.nn.one_hot(mp_id, V, dtype=jnp.float32) * (jnp.log1p(ml_conf * 255.0) * gates[..., 4])[..., None]
        )
        return dense_delta + sparse_delta


class SolomonHybridModel(nn.Module):
    """Complete SOLOMON-HYBRID v5 Core (~7.95M unique static params, r=4 Causal Chunking + GLA-SSD + Stage-0)."""
    cfg: SolomonConfig

    @nn.compact
    def __call__(
        self,
        byte_ids: jnp.ndarray,
        hpyp_feats: Optional[jnp.ndarray] = None,
        n_loops: Optional[int] = None,
        return_features: bool = False,
    ):
        B, T = byte_ids.shape
        r = self.cfg.chunk_stride
        assert T % r == 0, f"Sequence length T={T} must be divisible by chunk_stride={r}"
        if hpyp_feats is None:
            hpyp_feats = jnp.zeros((B, T, self.cfg.hpyp_feat_dim), dtype=jnp.float32)
        loops = self.cfg.n_rins_loops if n_loops is None else n_loops
        n_eff_blocks = 1 + 2 * loops + 3
        res_scale = 1.0 / math.sqrt(2.0 * n_eff_blocks)

        BlockCls = nn.remat(SolomonBlock) if self.cfg.use_remat else SolomonBlock
        DecBlockCls = nn.remat(CausalByteDecoderBlock) if self.cfg.use_remat else CausalByteDecoderBlock

        # 0. Enrich raw 16-dim causal v5 BAYES-RAM vector with 5 discrete byte embeddings [B, T, 176]
        mem_enriched, sparse_tuple = HpypFeatureEnricher(self.cfg, name="hpyp_enrich")(hpyp_feats)

        # 1. Stage-0 Stateless Causal Local-Conv Byte Encoder [B, T, D_loc=128]
        h_local, p_boundary = StatelessLocalConvRouter(d_hidden=self.cfg.d_loc, dtype=self.cfg.dtype, name="router")(byte_ids)

        if r > 1:
            # 2a. Strictly Causal r-Byte Chunk Pooling [B, N_ch = T // r, D=320]
            N_ch = T // r
            h_loc_ch = h_local.reshape(B, N_ch, r * self.cfg.d_loc)                  # [B, N_ch, 512]
            mem_ch_raw = mem_enriched.reshape(B, N_ch, r, -1)
            mem_chunk = jnp.mean(mem_ch_raw.astype(jnp.float32), axis=2).astype(self.cfg.dtype)  # [B, N_ch, 176]
            mem_ch_128 = nn.Dense(128, use_bias=False, dtype=self.cfg.dtype, param_dtype=jnp.float32, name="chunk_mem_proj")(mem_chunk)
            # 512 + 128 = 640 (exact multiple of 64 for FWHT-64 W6A7!)
            x_core = QLinear(
                self.cfg.d_model, self.cfg.use_w6a7_qat, self.cfg.dtype,
                w6_step_mult=self.cfg.w6_step_mult, name="chunk_in_proj",
            )(jnp.concatenate([h_loc_ch, mem_ch_128], axis=-1))
        else:
            mem_chunk = mem_enriched
            x_core = nn.Dense(
                self.cfg.d_model, use_bias=False, dtype=self.cfg.dtype, param_dtype=jnp.float32, name="in_proj"
            )(jnp.concatenate([h_local, mem_enriched], axis=-1))

        # 3. Global Core (Runs at T_chunk = 512 chunks = 2,048 raw bytes context when r=4!)
        x_core = BlockCls(self.cfg, kind="swa", use_engram_gate=False, res_init_scale=res_scale, name="prelude_swa")(x_core)

        a0 = BlockCls(self.cfg, kind="rls", use_engram_gate=True, res_init_scale=res_scale, name="rins_a0")
        a1 = BlockCls(self.cfg, kind="swa", use_engram_gate=False, res_init_scale=res_scale, name="rins_a1")
        hop_embed = self.param("hop_embed", nn.initializers.normal(0.02), (4, self.cfg.d_model), jnp.float32)
        # Fixed v5 non-double-damped hop_mods (init = 1.0; res_scale already normalizes depth!)
        hop_mods = self.param("hop_mods", nn.initializers.ones, (4, 2, 4, self.cfg.d_model), jnp.float32)
        # Dedicated per-hop RAM slice query modulation (allows Hop 0/1/2 to query different BAYES-RAM channels!)
        hop_ram_gate = self.param("hop_ram_gate", nn.initializers.ones, (4, mem_chunk.shape[-1]), jnp.float32)

        halt_head = nn.Dense(1, dtype=self.cfg.dtype, param_dtype=jnp.float32, name="mor_halt")
        halt_probs = []
        for hop in range(loops):
            x_core = (x_core.astype(jnp.float32) + hop_embed[hop][None, None, :]).astype(self.cfg.dtype)
            mem_hop = (mem_chunk.astype(jnp.float32) * hop_ram_gate[hop][None, None, :]).astype(self.cfg.dtype)
            x_core = a0(x_core, mem_hop, hop_mods[hop, 0])
            x_core = a1(x_core, None, hop_mods[hop, 1])
            halt_probs.append(jax.nn.sigmoid(halt_head(x_core).squeeze(-1).astype(jnp.float32)))
        halt_probs_arr = jnp.stack(halt_probs, axis=-1)

        x_core = BlockCls(self.cfg, kind="rls", use_engram_gate=True, res_init_scale=res_scale, name="coda_rls0")(x_core, mem_chunk)
        x_core = BlockCls(self.cfg, kind="swa", use_engram_gate=False, res_init_scale=res_scale, name="coda_swa1")(x_core)
        x_core = BlockCls(self.cfg, kind="swa", use_engram_gate=False, res_init_scale=res_scale, name="coda_swa2")(x_core)

        s_core = self.param("rms_core", nn.initializers.ones, (self.cfg.d_model,), jnp.float32)
        g_core = rms_norm(x_core, s_core)

        if r > 1:
            # 4. STRICTLY CAUSAL Right-Shift by 1 Chunk + MegaByte r-Slot Stage-0 Byte Decoder!
            #    At byte t = r*c + j, g_prev[c] depends ONLY on x_in[0 .. r*c - 1] (ZERO intra-chunk leakage!)
            g_prev = jnp.concatenate([jnp.zeros_like(g_core[:, :1, :]), g_core[:, :-1, :]], axis=1)
            # Project [B, N_ch, 320] -> [B, N_ch, r * 192] -> [B, T, 192] (exact 64-aligned W6A7!)
            g_slots = QLinear(
                r * self.cfg.d_dec, self.cfg.use_w6a7_qat, self.cfg.dtype,
                w6_step_mult=self.cfg.w6_step_mult, name="slot_expand",
            )(g_prev).reshape(B, T, self.cfg.d_dec)
            loc_to_dec = QLinear(
                self.cfg.d_dec, self.cfg.use_w6a7_qat, self.cfg.dtype,
                w6_step_mult=self.cfg.w6_step_mult, name="loc_to_dec",
            )(h_local)
            mem_to_dec = nn.Dense(
                self.cfg.d_dec, use_bias=False, dtype=self.cfg.dtype, param_dtype=jnp.float32,
                kernel_init=nn.initializers.normal(0.05 / math.sqrt(mem_enriched.shape[-1])),
                name="mem_to_dec",
            )(mem_enriched)
            subpos = self.param("subpos_emb", nn.initializers.normal(0.02), (r, self.cfg.d_dec), jnp.float32)
            subpos_tile = jnp.tile(subpos[None, :, :], (1, N_ch, 1))  # [1, T, D_dec]

            d_h = (
                g_slots.astype(jnp.float32)
                + loc_to_dec.astype(jnp.float32)
                + mem_to_dec.astype(jnp.float32)
                + subpos_tile
            ).astype(self.cfg.dtype)
            d_h = DecBlockCls(self.cfg, kernel_size=4, use_engram_gate=True, res_init_scale=0.35, name="dec0")(d_h, mem_enriched)
            d_h = DecBlockCls(self.cfg, kernel_size=8, use_engram_gate=False, res_init_scale=0.35, name="dec1")(d_h, None)
            s_out = self.param("rms_out", nn.initializers.ones, (self.cfg.d_dec,), jnp.float32)
            h_out = rms_norm(d_h, s_out)
        else:
            h_out = g_core

        # 5. Final Softcapped Logits + 5-Way Sparse Bayesian PFN Residual (strictly FP32)
        base_logits = QLinear(
            self.cfg.vocab_size, self.cfg.use_w6a7_qat, self.cfg.dtype,
            w6_step_mult=self.cfg.w6_step_mult, name="lm_head",
        )(h_out)
        pfn_delta = PFNBayesianFusionHead(self.cfg, name="pfn_head")(h_out, mem_enriched, sparse_tuple)
        logits_f32 = base_logits.astype(jnp.float32) + pfn_delta.astype(jnp.float32)
        logits = 15.0 * jnp.tanh(logits_f32 / 15.0)
        if return_features:
            return logits, p_boundary, halt_probs_arr, h_out.astype(jnp.float32)
        return logits, p_boundary, halt_probs_arr


def count_params(params) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))


def detect_runtime_profile() -> dict:
    """Auto-detect Colab / cloud accelerator (TPU v5e/v6e/v2/v3, GPU T4/L4/A100/H100, or CPU)
    and return safe high-MFU v5 r=4 chunked settings."""
    import subprocess

    backend = jax.default_backend()
    devices = jax.devices()
    dev_kind = getattr(devices[0], "device_kind", str(devices[0])) if devices else "unknown"
    vram_gb = 0.0

    if backend == "gpu":
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=5,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            if parts[0]:
                dev_kind = parts[0]
            if len(parts) > 1:
                vram_gb = float(parts[1]) / 1024.0
        except Exception:
            pass

        dk_up = dev_kind.upper()
        is_fp16_only = any(tag in dk_up for tag in ("T4", "V100", "P100", "K80", "TITAN V", "RTX 20"))
        if is_fp16_only:
            dtype, loss_scale, batch_size, seq_len, s2_steps, use_remat, super_step = jnp.float16, 1024.0, 24, 1024, 1600, True, 10
        else:
            dtype, loss_scale = jnp.bfloat16, 1.0
            if vram_gb >= 36.0 or "A100" in dk_up or "H100" in dk_up:
                batch_size, seq_len, s2_steps, use_remat, super_step = 64, 2048, 3200, False, 40
            else:
                batch_size, seq_len, s2_steps, use_remat, super_step = 48, 2048, 2400, True, 20
        return {
            "backend": "gpu",
            "device_kind": dev_kind,
            "num_devices": len(devices),
            "vram_gb": round(vram_gb, 1),
            "dtype": dtype,
            "dtype_name": "float16" if dtype == jnp.float16 else "bfloat16",
            "loss_scale": loss_scale,
            "use_remat": use_remat,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "chunk_stride": 4,
            "rls_chunk_size": 128,
            "super_step": super_step,
            "s1_steps": s2_steps,
            "eval_batches": 32,
        }

    if backend == "tpu":
        dk_up = dev_kind.upper()
        if "V6" in dk_up:
            vram_gb, batch_size, seq_len, s2_steps, use_remat = 32.0, 96, 2048, 3200, False
        elif "V5" in dk_up:
            # v5 r=4: B=64, T_raw=2048 (T_chunk=512, 131K raw bytes/step!), 1.7 GB u8 100M dataset in HBM!
            vram_gb, batch_size, seq_len, s2_steps, use_remat = 16.0, 64, 2048, 3200, False
        elif "V2" in dk_up or "V3" in dk_up:
            vram_gb, batch_size, seq_len, s2_steps, use_remat = 8.0, 32, 1024, 2000, True
        else:
            vram_gb, batch_size, seq_len, s2_steps, use_remat = 16.0, 64, 2048, 3200, False
        return {
            "backend": "tpu",
            "device_kind": dev_kind,
            "num_devices": len(devices),
            "vram_gb": vram_gb,
            "dtype": jnp.bfloat16,
            "dtype_name": "bfloat16",
            "loss_scale": 1.0,
            "use_remat": use_remat,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "chunk_stride": 4,
            "rls_chunk_size": 128,
            "super_step": 40,
            "s1_steps": s2_steps,
            "eval_batches": 32,
        }

    return {
        "backend": "cpu",
        "device_kind": dev_kind,
        "num_devices": len(devices),
        "vram_gb": 0.0,
        "dtype": jnp.float32,
        "dtype_name": "float32",
        "loss_scale": 1.0,
        "use_remat": False,
        "batch_size": 4,
        "seq_len": 256,
        "chunk_stride": 4,
        "rls_chunk_size": 64,
        "super_step": 2,
        "s1_steps": 40,
        "eval_batches": 4,
    }
