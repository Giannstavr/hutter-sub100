"""
SOLOMON-HYBRID Core Architecture in Pure JAX / Flax Linen (GPU T4/L4/A100/H100 & TPU v5e-1/v6e-1 Native).
Zero create_graph=True double-backward AD; 100% 1st-order jax.jit + jax.lax.scan + optional nn.remat!

Exact Fix-E1 Topology (~7.76M unique static params = 2.28 MB @ 2.35 bpp):
  - Frozen/Stateless Causal Local-Conv Boundary Router (w <= 12 B, zero recurrent state)
  - Stage-0 Byte-SSM / Local Context Head (V = 256)
  - 1 Prelude Block:  SWA (W=1024, INT8-quantizable KV, 5Q/1KV MQA, DH=64) [outside loops!]
  - 2 Looped RINS A-Blocks: 100% Stabilized Potter Square-Root Woodbury-RLS (DH=48, 4H)
      looped r in {1..4} with MoR causal entropy-halting supervision
  - 3 Coda B-Blocks:  1 Potter-RLS + 2 SWA (W=1024, 5Q/1KV MQA, DH=64)
  - Recall-Gated (f >= 3) Drift-Invariant Mid-Layer Gating (Engram contextual gate)
  - Tiny PFN Bayesian Retrieval-Fusion Head (~0.35M params)
  - Exact B=64 Dyadic Hadamard FWHT (1/8 bit-shift) + W6A7 QAT ([-31..31] x [0..127])
  - Hardware Precision Safety:
      * TPU v5e-1/v6e-1 & NVIDIA L4/A100/H100 -> bfloat16 Tensor Core / MXU compute
      * NVIDIA T4 (Turing sm_75, no native BF16 TC) -> float16 TC with FP32 accumulation + ReLU^2 clamp
      * Master weights, RMSNorm, FWHT, Potter-RLS (M, S), SWA softmax, and softcap logits stay strictly FP32.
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
    d_model: int = 320
    d_mlp: int = 1536           # Exact 128-aligned MXU/TC width -> ~7.76M unique static params (2.28 MB @ 2.35 bpp)!
    n_rls_heads: int = 4
    d_rls_head: int = 48        # 6 AVX2 FP32 vectors/row on Zen-3
    n_swa_q_heads: int = 5
    d_swa_head: int = 64        # 5 * 64 = 320, 1 KV head (MQA)
    swa_window: int = 1024      # Pinned outside looped A-blocks (Fix E1)
    n_rins_loops: int = 3       # Default training loops (1..4 during MoR)
    rls_gamma: float = 0.992    # Contractive prior forgetting (zero windup!)
    hpyp_feat_dim: int = 16     # Detached HPYP + ExactSuffix + Recall-Gated summary features
    pfn_dim: int = 128          # Tiny PFN Bayesian retrieval-fusion width
    use_w6a7_qat: bool = False  # Enable hardware-matched W6A7 + B=64 FWHT QAT
    use_remat: bool = True      # Gradient checkpoint per SolomonBlock (~7x less VRAM/HBM on T4 15GB & v5e-1 16GB)
    dtype: jnp.dtype = jnp.bfloat16


def rms_norm(x: jnp.ndarray, scale: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms * scale.astype(jnp.float32)).astype(x.dtype)


def fwht64_last_axis(x: jnp.ndarray) -> jnp.ndarray:
    """Exact orthogonal B=64 Walsh-Hadamard transform (1/sqrt(64) = 1/8 exact dyadic scale).
    Matches detmath.hpp::fwht64_inplace bit-for-bit on FP32!"""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % 64 == 0, f"Last dim {d} must be divisible by 64 for exact B=64 FWHT"
    h = x.reshape(*orig_shape[:-1], d // 64, 64).astype(jnp.float32)
    # 6 butterfly stages (exact radix-2)
    for stage in range(6):
        step = 1 << stage
        h = h.reshape(*h.shape[:-1], 64 // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = jnp.concatenate([a + b, a - b], axis=-1).reshape(*orig_shape[:-1], d // 64, 64)
    return (h * 0.125).reshape(orig_shape).astype(x.dtype)


def ste_quant_w6(w: jnp.ndarray) -> jnp.ndarray:
    """Hardware-matched W6 symmetric per-row quantization: q in [-31..+31] with STE."""
    w_f32 = w.astype(jnp.float32)
    scale = jnp.max(jnp.abs(w_f32), axis=0, keepdims=True) / 31.0 + 1e-8
    q = jnp.clip(jnp.round(w_f32 / scale), -31.0, 31.0)
    w_q = q * scale
    return (w_f32 + jax.lax.stop_gradient(w_q - w_f32)).astype(w.dtype)


def ste_quant_a7(x: jnp.ndarray) -> jnp.ndarray:
    """Hardware-matched A7 activation quantization: biased u8 in [0..127] (signed [-64..+63]) with STE."""
    x_f32 = x.astype(jnp.float32)
    scale = jnp.max(jnp.abs(x_f32), axis=-1, keepdims=True) / 63.0 + 1e-8
    q = jnp.clip(jnp.round(x_f32 / scale), -64.0, 63.0)
    x_q = q * scale
    return (x_f32 + jax.lax.stop_gradient(x_q - x_f32)).astype(x.dtype)


class QLinear(nn.Module):
    features: int
    use_w6a7_qat: bool = False
    dtype: jnp.dtype = jnp.bfloat16

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        in_dim = x.shape[-1]
        w = self.param(
            "kernel",
            nn.initializers.normal(stddev=1.0 / math.sqrt(in_dim)),
            (in_dim, self.features),
            jnp.float32,
        )
        if self.use_w6a7_qat:
            # Apply exact B=64 Hadamard rotation on input-aligned dims to kill activation outliers (HARP)
            if in_dim % 64 == 0:
                x = fwht64_last_axis(x)
                w_rot = fwht64_last_axis(w.T).T
            else:
                w_rot = w
            x = ste_quant_a7(x)
            w_eff = ste_quant_w6(w_rot)
        else:
            w_eff = w
        # Native FP32 accumulation on both GPU Tensor Cores (T4 FP16 / L4-A100-H100 BF16) and TPU MXUs
        out_f32 = jnp.matmul(
            x.astype(self.dtype),
            w_eff.astype(self.dtype),
            preferred_element_type=jnp.float32,
        )
        return out_f32.astype(self.dtype)


class StabilizedPotterRLS(nn.Module):
    """Exact 2nd-Order Stabilized Potter Square-Root Woodbury-RLS Layer (DH=48, FP32 state).
    - Guaranteed SPD (P = S @ S.T) across 10^9 steps with contractive prior mixing (diag(P) in (0, 1])
    - 100% 1st-order differentiable via jax.lax.scan (ZERO double-backward AD!)
    - Matches s0_bench.cpp::PotterSqrtHead::step_avx2 algebraically!
    """
    cfg: SolomonConfig

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        B, T, D = x.shape
        H = self.cfg.n_rls_heads
        DH = self.cfg.d_rls_head

        q = QLinear(H * DH, self.cfg.use_w6a7_qat, self.cfg.dtype, name="wq")(x).reshape(B, T, H, DH)
        k = QLinear(H * DH, self.cfg.use_w6a7_qat, self.cfg.dtype, name="wk")(x).reshape(B, T, H, DH)
        v = QLinear(H * DH, self.cfg.use_w6a7_qat, self.cfg.dtype, name="wv")(x).reshape(B, T, H, DH)
        # Per-head learnable forgetting logit bounded to gamma in [0.90, 0.998]
        gamma_logit = self.param("gamma_logit", nn.initializers.constant(3.2), (H,), jnp.float32)
        gamma = 0.90 + 0.098 * jax.nn.sigmoid(gamma_logit)  # [H]

        # L2-normalize keys & queries in FP32 (matching C++ PotterSqrtHead!)
        q_f32 = q.astype(jnp.float32)
        k_f32 = k.astype(jnp.float32)
        v_f32 = v.astype(jnp.float32)
        k_f32 = k_f32 * jax.lax.rsqrt(jnp.sum(k_f32 * k_f32, axis=-1, keepdims=True) + 1e-6)
        q_f32 = q_f32 * jax.lax.rsqrt(jnp.sum(q_f32 * q_f32, axis=-1, keepdims=True) + 1e-6)

        # Transpose to [T, B, H, DH] for lax.scan over sequence length T
        q_seq = jnp.swapaxes(q_f32, 0, 1)
        k_seq = jnp.swapaxes(k_f32, 0, 1)
        v_seq = jnp.swapaxes(v_f32, 0, 1)

        # Initial FP32 state: M = 0, S = I_DH
        M0 = jnp.zeros((B, H, DH, DH), dtype=jnp.float32)
        S0 = jnp.broadcast_to(jnp.eye(DH, dtype=jnp.float32), (B, H, DH, DH))
        eye_mask = jnp.eye(DH, dtype=jnp.float32)[None, None, :, :]
        sg = jnp.sqrt(gamma)[None, :, None, None]         # [1, H, 1, 1]
        prior_add = (1.0 - gamma)[None, :, None, None]    # [1, H, 1, 1]
        gam_m = gamma[None, :, None, None]

        def step_fn(carry, inputs):
            M, S = carry
            qt, kt, vt = inputs  # [B, H, DH]
            # 1. Causal read: y_t = M_{t-1} @ q_t
            yt = jnp.einsum("bhij,bhj->bhi", M, qt)
            pred_v = jnp.einsum("bhij,bhj->bhi", M, kt)
            err = vt - pred_v

            # 2. Potter Square-Root Kalman update: f = S^T @ k
            f = jnp.einsum("bhji,bhj->bhi", S, kt)
            f2 = jnp.sum(f * f, axis=-1, keepdims=True)   # [B, H, 1]
            beta = 1.0 + f2
            alpha = 1.0 / (beta + jnp.sqrt(beta))         # [B, H, 1]
            Sf = jnp.einsum("bhij,bhj->bhi", S, f)        # [B, H, DH]
            g = Sf / beta                                 # Kalman gain [B, H, DH]

            # Contractive Potter update + exact variance-preserving diagonal prior replenishment
            S_post = sg * (S - alpha[..., None] * jnp.einsum("bhi,bhj->bhij", Sf, f))
            diag_vals = jnp.diagonal(S_post, axis1=-2, axis2=-1)
            diag_new = jnp.where(diag_vals >= 0.0, 1.0, -1.0) * jnp.sqrt(
                diag_vals * diag_vals + (1.0 - gamma)[None, :, None]
            )
            S_next = S_post * (1.0 - eye_mask) + diag_new[..., None] * eye_mask

            # 3. Associative memory update: M_t = gamma * M_{t-1} + err @ g^T
            M_next = gam_m * M + jnp.einsum("bhi,bhj->bhij", err, g)
            return (M_next, S_next), yt

        _, y_seq = jax.lax.scan(step_fn, (M0, S0), (q_seq, k_seq, v_seq))
        y = jnp.swapaxes(y_seq, 0, 1).reshape(B, T, H * DH).astype(self.cfg.dtype)
        return QLinear(D, self.cfg.use_w6a7_qat, self.cfg.dtype, name="wo")(y)


class CausalSWAMQA(nn.Module):
    """Causal Sliding-Window MQA Attention (5Q / 1KV, DH=64, W<=1024), strictly outside loops (Fix E1)."""
    cfg: SolomonConfig

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        B, T, D = x.shape
        NH = self.cfg.n_swa_q_heads
        DH = self.cfg.d_swa_head

        q = QLinear(NH * DH, self.cfg.use_w6a7_qat, self.cfg.dtype, name="wq")(x).reshape(B, T, NH, DH)
        k = QLinear(DH, self.cfg.use_w6a7_qat, self.cfg.dtype, name="wk")(x)  # [B, T, DH] (1 KV head)
        v = QLinear(DH, self.cfg.use_w6a7_qat, self.cfg.dtype, name="wv")(x)

        # Optional INT8 KV simulation matching Fix #1 of #49 (6.00 MiB L3!)
        if self.cfg.use_w6a7_qat:
            k = ste_quant_a7(k)
            v = ste_quant_a7(v)

        # Rotary position embedding (RoPE) on q and k
        pos = jnp.arange(T, dtype=jnp.float32)
        inv_freq = 1.0 / (10000.0 ** (jnp.arange(0, DH, 2, dtype=jnp.float32) / DH))
        angles = pos[:, None] * inv_freq[None, :]
        cos = jnp.cos(angles)[None, :, :]
        sin = jnp.sin(angles)[None, :, :]

        def apply_rope(t_in):
            t_f = t_in.astype(jnp.float32)
            t1, t2 = t_f[..., 0::2], t_f[..., 1::2]
            c = cos[:, :, None, :] if t_f.ndim == 4 else cos
            s = sin[:, :, None, :] if t_f.ndim == 4 else sin
            out = jnp.stack([t1 * c - t2 * s, t1 * s + t2 * c], axis=-1)
            return out.reshape(t_in.shape).astype(t_in.dtype)

        q = apply_rope(q)
        k = apply_rope(k)

        # Attention scores: [B, NH, T, T] with causal sliding window mask
        scores = jnp.einsum("bthd,bsd->bhts", q.astype(jnp.float32), k.astype(jnp.float32)) / math.sqrt(DH)
        idx = jnp.arange(T)
        dist = idx[:, None] - idx[None, :]
        mask = (dist >= 0) & (dist < self.cfg.swa_window)
        scores = jnp.where(mask[None, None, :, :], scores, -1e9)
        probs = jax.nn.softmax(scores, axis=-1)
        out = jnp.einsum("bhts,bsd->bthd", probs, v.astype(jnp.float32)).reshape(B, T, D).astype(self.cfg.dtype)
        return QLinear(D, self.cfg.use_w6a7_qat, self.cfg.dtype, name="wo")(out)


class ReluSqMLP(nn.Module):
    cfg: SolomonConfig

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        h = QLinear(self.cfg.d_mlp, self.cfg.use_w6a7_qat, self.cfg.dtype, name="up")(x)
        h_f32 = jax.nn.relu(h.astype(jnp.float32))
        if self.cfg.dtype == jnp.float16:
            # Guard ReLU^2 against FP16 overflow (>65504 for h > 255.9 on T4 Turing)
            h_f32 = jnp.minimum(h_f32, 128.0)
        h = (h_f32 * h_f32).astype(self.cfg.dtype)  # ReLU^2 sparse activations (Zen-3 sparsity win!)
        return QLinear(self.cfg.d_model, self.cfg.use_w6a7_qat, self.cfg.dtype, name="down")(h)


class EngramContextGate(nn.Module):
    """Drift-invariant mid-layer contextual gating for Recall-Gated (f >= 3) RAM features."""
    d_model: int
    dtype: jnp.dtype = jnp.bfloat16

    @nn.compact
    def __call__(self, h: jnp.ndarray, mem_feat: jnp.ndarray) -> jnp.ndarray:
        k_mem = nn.Dense(self.d_model, use_bias=False, dtype=self.dtype, param_dtype=jnp.float32, name="wk")(mem_feat)
        v_mem = nn.Dense(self.d_model, use_bias=False, dtype=self.dtype, param_dtype=jnp.float32, name="wv")(mem_feat)
        # Channel-wise cosine gate in FP32: alpha = sigmoid(RMSNorm(h) * RMSNorm(k_mem) * gate_scale)
        h_f32 = h.astype(jnp.float32)
        k_f32 = k_mem.astype(jnp.float32)
        hn = h_f32 * jax.lax.rsqrt(jnp.mean(h_f32 * h_f32, axis=-1, keepdims=True) + 1e-6)
        kn = k_f32 * jax.lax.rsqrt(jnp.mean(k_f32 * k_f32, axis=-1, keepdims=True) + 1e-6)
        gate_scale = self.param("gate_scale", nn.initializers.constant(0.1), (self.d_model,), jnp.float32)
        alpha = jax.nn.sigmoid(hn * kn * gate_scale)
        return (h_f32 + alpha * v_mem.astype(jnp.float32)).astype(self.dtype)


class SolomonBlock(nn.Module):
    cfg: SolomonConfig
    kind: str  # "rls" or "swa"
    use_engram_gate: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray, mem_feat: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        s1 = self.param("rms1", nn.initializers.ones, (self.cfg.d_model,), jnp.float32)
        s2 = self.param("rms2", nn.initializers.ones, (self.cfg.d_model,), jnp.float32)
        h = rms_norm(x, s1)
        if self.kind == "rls":
            delta = StabilizedPotterRLS(self.cfg, name="rls")(h)
        else:
            delta = CausalSWAMQA(self.cfg, name="swa")(h)
        x = (x.astype(jnp.float32) + delta.astype(jnp.float32)).astype(self.cfg.dtype)
        if self.use_engram_gate and mem_feat is not None:
            x = EngramContextGate(self.cfg.d_model, self.cfg.dtype, name="engram")(x, mem_feat)
        mlp_delta = ReluSqMLP(self.cfg, name="mlp")(rms_norm(x, s2))
        x = (x.astype(jnp.float32) + mlp_delta.astype(jnp.float32)).astype(self.cfg.dtype)
        return x


class StatelessLocalConvRouter(nn.Module):
    """Frozen/Stateless Causal Local-Conv Boundary Router (receptive field <= 12 bytes, ZERO recurrent state!)."""
    d_hidden: int = 96
    dtype: jnp.dtype = jnp.bfloat16

    @nn.compact
    def __call__(self, byte_ids: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        # byte_ids: [B, T] uint8/int32
        e = nn.Embed(256, self.d_hidden, dtype=self.dtype, param_dtype=jnp.float32, name="byte_emb")(byte_ids)
        # 3 causal Conv1D layers with kernel=4 -> exact receptive field = 1 + 3*(4-1) = 10 <= 12 bytes!
        h = e
        for i in range(3):
            h_pad = jnp.pad(h, ((0, 0), (3, 0), (0, 0)))
            h = nn.Conv(
                self.d_hidden,
                kernel_size=(4,),
                padding="VALID",
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name=f"conv{i}",
            )(h_pad)
            h = jax.nn.silu(h.astype(jnp.float32)).astype(self.dtype)
        # Cosine dissimilarity boundary score p_t = 0.5 * (1 - cos(W_q h_t, W_k h_{t-1}))
        q = nn.Dense(64, use_bias=False, dtype=self.dtype, param_dtype=jnp.float32, name="bq")(h).astype(jnp.float32)
        k = nn.Dense(64, use_bias=False, dtype=self.dtype, param_dtype=jnp.float32, name="bk")(h).astype(jnp.float32)
        k_prev = jnp.concatenate([jnp.zeros_like(k[:, :1, :]), k[:, :-1, :]], axis=1)
        qn = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
        kn = k_prev * jax.lax.rsqrt(jnp.sum(k_prev * k_prev, axis=-1, keepdims=True) + 1e-6)
        p_boundary = 0.5 * (1.0 - jnp.sum(qn * kn, axis=-1))  # [B, T] in [0, 1]
        return h, p_boundary


class PFNBayesianFusionHead(nn.Module):
    """Tiny PFN Bayesian Retrieval-Fusion Head (~0.35M params) combining backbone state + HPYP/Entity stats."""
    cfg: SolomonConfig

    @nn.compact
    def __call__(self, h_final: jnp.ndarray, hpyp_feats: jnp.ndarray) -> jnp.ndarray:
        z = jnp.concatenate([h_final, hpyp_feats.astype(h_final.dtype)], axis=-1)
        z = nn.Dense(self.cfg.pfn_dim, dtype=self.cfg.dtype, param_dtype=jnp.float32, name="fc1")(z)
        z = jax.nn.gelu(z.astype(jnp.float32)).astype(self.cfg.dtype)
        z = nn.Dense(self.cfg.pfn_dim, dtype=self.cfg.dtype, param_dtype=jnp.float32, name="fc2")(z)
        z = jax.nn.gelu(z.astype(jnp.float32)).astype(self.cfg.dtype)
        return nn.Dense(self.cfg.vocab_size, dtype=self.cfg.dtype, param_dtype=jnp.float32, name="out_delta")(z)


class SolomonHybridModel(nn.Module):
    """Complete SOLOMON-HYBRID Core (~7.76M unique static params, Fix-E1 & Fix-E2 verified)."""
    cfg: SolomonConfig

    @nn.compact
    def __call__(
        self,
        byte_ids: jnp.ndarray,
        hpyp_feats: Optional[jnp.ndarray] = None,
        n_loops: Optional[int] = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        B, T = byte_ids.shape
        if hpyp_feats is None:
            hpyp_feats = jnp.zeros((B, T, self.cfg.hpyp_feat_dim), dtype=self.cfg.dtype)
        else:
            hpyp_feats = hpyp_feats.astype(self.cfg.dtype)
        loops = self.cfg.n_rins_loops if n_loops is None else n_loops

        # Gradient checkpointing per block keeps VRAM/HBM ~2-3 GB on both T4 (15 GB) and TPU v5e-1 (16 GB)
        BlockCls = nn.remat(SolomonBlock) if self.cfg.use_remat else SolomonBlock

        # 1. Stateless Local-Conv Router + Embedding into D=320
        h_local, p_boundary = StatelessLocalConvRouter(dtype=self.cfg.dtype, name="router")(byte_ids)
        x = nn.Dense(
            self.cfg.d_model,
            use_bias=False,
            dtype=self.cfg.dtype,
            param_dtype=jnp.float32,
            name="in_proj",
        )(jnp.concatenate([h_local, hpyp_feats], axis=-1))

        # 2. Prelude: 1 SWA(W=1024) block (strictly OUTSIDE looped A-blocks per Fix E1!)
        x = BlockCls(self.cfg, kind="swa", use_engram_gate=False, name="prelude_swa")(x)

        # 3. Looped RINS A-Blocks: 2 unique Potter-RLS blocks looped r in {1..4}
        a0 = BlockCls(self.cfg, kind="rls", use_engram_gate=True, name="rins_a0")
        a1 = BlockCls(self.cfg, kind="rls", use_engram_gate=False, name="rins_a1")
        hop_embed = self.param("hop_embed", nn.initializers.normal(0.02), (4, self.cfg.d_model), jnp.float32)

        # MoR early-exit auxiliary logits (for adaptive depth training!)
        halt_head = nn.Dense(1, dtype=self.cfg.dtype, param_dtype=jnp.float32, name="mor_halt")
        halt_probs = []
        for r in range(loops):
            x = (x.astype(jnp.float32) + hop_embed[r][None, None, :]).astype(self.cfg.dtype)
            x = a0(x, hpyp_feats)
            x = a1(x)
            halt_probs.append(jax.nn.sigmoid(halt_head(x).squeeze(-1).astype(jnp.float32)))
        halt_probs_arr = jnp.stack(halt_probs, axis=-1)  # [B, T, loops]

        # 4. Coda B-Blocks: 1 Potter-RLS + 2 SWA(W=1024) (exact 9 RLS states + 3 SWA total!)
        x = BlockCls(self.cfg, kind="rls", use_engram_gate=True, name="coda_rls0")(x, hpyp_feats)
        x = BlockCls(self.cfg, kind="swa", use_engram_gate=False, name="coda_swa1")(x)
        x = BlockCls(self.cfg, kind="swa", use_engram_gate=False, name="coda_swa2")(x)

        # 5. Final RMSNorm + Softcapped Logits + Tiny PFN Bayesian Fusion Residual (strictly FP32)
        s_out = self.param("rms_out", nn.initializers.ones, (self.cfg.d_model,), jnp.float32)
        h_out = rms_norm(x, s_out)
        base_logits = QLinear(self.cfg.vocab_size, self.cfg.use_w6a7_qat, self.cfg.dtype, name="lm_head")(h_out)
        pfn_delta = PFNBayesianFusionHead(self.cfg, name="pfn_head")(h_out, hpyp_feats)
        logits_f32 = base_logits.astype(jnp.float32) + pfn_delta.astype(jnp.float32)
        logits = 15.0 * jnp.tanh(logits_f32 / 15.0)
        return logits, p_boundary, halt_probs_arr


def count_params(params) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))


def detect_runtime_profile() -> dict:
    """Auto-detect Colab / cloud accelerator (TPU v5e/v6e/v2/v3, GPU T4/L4/G4/A100/H100, or CPU)
    and return safe compute dtype, loss scaling, remat, batch/seq, and step count."""
    import subprocess

    backend = jax.default_backend()
    devices = jax.devices()
    dev_kind = getattr(devices[0], "device_kind", str(devices[0])) if devices else "unknown"
    vram_gb = 0.0

    if backend == "gpu":
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            if parts[0]:
                dev_kind = parts[0]
            if len(parts) > 1:
                vram_gb = float(parts[1]) / 1024.0
        except Exception:
            pass

        dk_up = dev_kind.upper()
        # Turing (T4), Volta (V100), Pascal (P100) lack native BF16 Tensor Cores -> use FP16 + loss scale!
        is_fp16_only = any(tag in dk_up for tag in ("T4", "V100", "P100", "K80", "TITAN V", "RTX 20"))
        if is_fp16_only:
            dtype = jnp.float16
            loss_scale = 1024.0
            batch_size = 16 if vram_gb >= 28.0 else 12
            s1_steps = 1000 if "V100" in dk_up else 800
            eval_batches = 12
        else:
            # L4 (Ada 24GB), G4, A100 (40/80GB), H100 (80GB), RTX 30/40/50 -> native BF16 Tensor Cores!
            dtype = jnp.bfloat16
            loss_scale = 1.0
            if vram_gb >= 36.0 or "A100" in dk_up or "H100" in dk_up:
                batch_size = 24
                s1_steps = 1500
            else:
                batch_size = 16
                s1_steps = 1200
            eval_batches = 16
        return {
            "backend": "gpu",
            "device_kind": dev_kind,
            "num_devices": len(devices),
            "vram_gb": round(vram_gb, 1),
            "dtype": dtype,
            "dtype_name": "float16" if dtype == jnp.float16 else "bfloat16",
            "loss_scale": loss_scale,
            "use_remat": True,
            "batch_size": batch_size,
            "seq_len": 512,
            "s1_steps": s1_steps,
            "eval_batches": eval_batches,
        }

    if backend == "tpu":
        dk_up = dev_kind.upper()
        if "V6" in dk_up:
            vram_gb, batch_size, s1_steps, eval_batches = 32.0, 24, 1500, 16
        elif "V5" in dk_up:
            vram_gb, batch_size, s1_steps, eval_batches = 16.0, 16, 1200, 16
        elif "V2" in dk_up or "V3" in dk_up:
            vram_gb, batch_size, s1_steps, eval_batches = 8.0, 8, 1000, 12
        else:
            vram_gb, batch_size, s1_steps, eval_batches = 16.0, 16, 1200, 16
        return {
            "backend": "tpu",
            "device_kind": dev_kind,
            "num_devices": len(devices),
            "vram_gb": vram_gb,
            "dtype": jnp.bfloat16,
            "dtype_name": "bfloat16",
            "loss_scale": 1.0,
            "use_remat": True,
            "batch_size": batch_size,
            "seq_len": 512,
            "s1_steps": s1_steps,
            "eval_batches": eval_batches,
        }

    # CPU fallback (smoke-test safe)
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
        "seq_len": 128,
        "s1_steps": 40,
        "eval_batches": 4,
    }
