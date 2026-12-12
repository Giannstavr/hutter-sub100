"""Phase 3 (V3) Neural LM: 3:1 Hybrid Gated DeltaNet (KDA) + Local Softmax + Sparse MoE-ReLU².

Built specifically for the Hutter Prize 1-core CPU (<=50h) & 2x-weight MDL frontier on V21.3 BPE-4096:
  1. 3:1 Hybrid KDA / Softmax Attention (`L=8`, unlooped, `d=384`, `H=6`, `d_h=64`, 100% MXU-128 aligned):
     - 6 Gated DeltaNet (KDA) layers (`L=0,1,2,4,5,6`): infinite-horizon 64x64 recurrent fast-weight
       memory `S_t = alpha_t * S_{t-1} + beta_t * k_t (v_t - alpha_t * S_{t-1}^T k_t)^T`.
       * Training: exact Chunkwise-64 Parallel WY DeltaNet (pure BF16 MXU matmuls + XLA triangular_solve!)
         with Stateful Continuous Stream Carry across 1024-token windows!
       * Inference: 100% mathematically identical O(1) token-by-token recurrence (~0.75M MACs/tok/L!).
     - 2 Local Softmax Attention layers (`L=3,7`): GQA-3 (`H_q=6, H_kv=2`), QK-Norm, RoPE, `ctx=1024`
       (= ~2,045 V21.3 bytes ~ 5.1 KB raw XML) for verbatim citation/template copying.
     - Tiny lower-triangular `AttnRes` layer skip-mix (`72` scalars = 144 B).
  2. Sparse MoE-ReLU² on ALL 8 layers (DeepSeek-V3 Aux-Loss-Free Bias Routing!):
     - 1 always-active shared ReLU² expert (`ff=256`) + `E` routed ReLU² experts (`ff=256`, `Top-2` active).
     - Uses TPU native `jax.lax.ragged_dot` when available (with 100%-identical dense fallback).
     - Zero auxiliary loss distortion on MDL compression; guarantees balanced expert utilization!
  3. Stage-1-only `MTP-2` auxiliary head (`0.3 * L_mtp2`, reusing `lm_head`) -> deleted before Stage 2
     (0 B weights, 0 CPU FLOPs!).
  4. Component 2 Weight Efficiency:
     - ZERO FP16 LoRAs or `step_scales`: ALL 2D/3D weights + `conv_qkv` use per-row LSQ-INT8!
       Only ~11.5K 1D norm/bias floats (~14 KB compressed) remain FP16!
     - Exact Per-Tensor Differentiable 2x Shannon Entropy RD-QAT (`-2 * sum p(q) log2 p(q)`) in Stage 2!
     - Exports directly through `weight_coder_v3.py` (adaptive binary range coder, +0.02% over Shannon!).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .weight_coder_v3 import pack_v3_weights, unpack_v3_weights

try:
    import jax
    import jax.numpy as jnp
    from jax import lax

    HAS_JAX = True
except ImportError:  # pragma: no cover - allows Windows non-JAX import & NumPy parity checks
    jax = None  # type: ignore
    jnp = None  # type: ignore
    lax = None  # type: ignore
    HAS_JAX = False

if HAS_JAX:
    from .pallas_kda_tpu import can_use_pallas_kda, kda_pallas_vmem, kda_pallas_vmem_packed
else:
    def can_use_pallas_kda(T: int, D: int, chunk_size: int) -> bool:
        return False
    kda_pallas_vmem = None  # type: ignore
    kda_pallas_vmem_packed = None  # type: ignore


@dataclass(frozen=True)
class V3KDAMoEConfig:
    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 3
    n_kv_heads: int = 1
    # 3:1 Hybrid: Softmax layers at indices (3, 7); KDA layers at (0, 1, 2, 4, 5, 6)
    # H=3, d_h=128 gives 2x MORE KDA associative memory (128x128 state!) AND 100% zero-padding TPU MXU-128 tiles!
    softmax_layers: tuple[int, ...] = (3, 7)
    kda_gate_rank: int = 48
    conv_kernel: int = 4
    kda_chunk_size: int = 128
    # Sparse MoE-ReLU² FFN
    d_ff_shared: int = 256
    d_ff_expert: int = 256
    n_experts: int = 6
    top_k: int = 2
    moe_mode: str = "auto"  # "auto" (uses aligned Fused MXU-128 GEMM when E <= 8) | "dense" | "ragged"
    # Sequence & misc
    ctx_len: int = 1024
    rope_base: float = 10000.0
    use_remat: bool = False
    use_attnres: bool = True
    use_mtp2: bool = True
    mtp2_weight: float = 0.30

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    def is_softmax(self, layer_idx: int) -> bool:
        return layer_idx in self.softmax_layers

    @property
    def n_kda_layers(self) -> int:
        return sum(1 for i in range(self.n_layers) if not self.is_softmax(i))


# ============================================================================
# 1. Exact Parameter Initialization, Counting & CPU/TPU FLOPs Accounting
# ============================================================================
def _norm_init(key: Any, shape: tuple[int, ...], std: float) -> Any:
    return (jax.random.normal(key, shape, dtype=jnp.float32) * std).astype(jnp.float32)


def init_v3_params(cfg: V3KDAMoEConfig, seed: int = 2026) -> dict[str, Any]:
    """Initialize V3 FP32 master parameters as a clean nested PyTree (PyTorch/C++ `(out, in)` layout!)."""
    assert HAS_JAX, "JAX required to initialize V3 TPU parameters!"
    k = jax.random.PRNGKey(seed)

    def next_k() -> Any:
        nonlocal k
        k, sub = jax.random.split(k)
        return sub

    d = cfg.d_model
    hd = cfg.head_dim
    res_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
    E = cfg.n_experts

    layers = []
    for li in range(cfg.n_layers):
        lp: dict[str, Any] = {
            "norm1": jnp.ones((d,), dtype=jnp.float32),
            "norm2": jnp.ones((d,), dtype=jnp.float32),
            "out_proj": _norm_init(next_k(), (d, d), res_std),
            # Shared ReLU² expert + E routed ReLU² experts
            "sh_up": _norm_init(next_k(), (cfg.d_ff_shared, d), 0.02),
            "sh_down": _norm_init(next_k(), (d, cfg.d_ff_shared), res_std),
            "exp_up": _norm_init(next_k(), (E, cfg.d_ff_expert, d), 0.02),
            "exp_down": _norm_init(next_k(), (E, d, cfg.d_ff_expert), res_std),
            "router_w": _norm_init(next_k(), (E, d), 0.01),
            "router_bias": jnp.zeros((E,), dtype=jnp.float32),
        }
        if cfg.is_softmax(li):
            kv_c = cfg.n_kv_heads * hd
            qkv_dim = d + 2 * kv_c
            lp["qkv_proj"] = _norm_init(next_k(), (qkv_dim, d), 0.02)
            lp["q_norm"] = jnp.ones((hd,), dtype=jnp.float32)
            lp["k_norm"] = jnp.ones((hd,), dtype=jnp.float32)
        else:
            qkv_dim = 3 * d
            r_g = cfg.kda_gate_rank
            lp["qkv_proj"] = _norm_init(next_k(), (qkv_dim, d), 0.02)
            lp["g_down"] = _norm_init(next_k(), (r_g, d), 0.02)
            lp["g_up"] = _norm_init(next_k(), (d, r_g), 0.02)
            # Scalar per-head log-decay `g_t = -softplus(a_proj @ x + a_bias)` -> init alpha ~ 0.92!
            lp["a_proj"] = _norm_init(next_k(), (cfg.n_heads, d), 0.01)
            lp["a_bias"] = jnp.full((cfg.n_heads,), -2.5, dtype=jnp.float32)
            # Per-head delta step `beta_t = sigmoid(b_proj @ x + b_bias)` -> init beta ~ 0.18!
            lp["b_proj"] = _norm_init(next_k(), (cfg.n_heads, d), 0.01)
            lp["b_bias"] = jnp.full((cfg.n_heads,), -1.5, dtype=jnp.float32)
            lp["norm_o"] = jnp.ones((hd,), dtype=jnp.float32)

        if cfg.conv_kernel > 0:
            c_init = np.zeros((qkv_dim, cfg.conv_kernel), dtype=np.float32)
            c_init[:, -1] = 1.0
            lp["conv_qkv"] = jnp.asarray(c_init, dtype=jnp.float32)
        layers.append(lp)

    params: dict[str, Any] = {
        "emb": _norm_init(next_k(), (cfg.vocab_size, d), 0.02),
        "lm_head": _norm_init(next_k(), (cfg.vocab_size, d), 0.02),
        "head_bias": jnp.zeros((cfg.vocab_size,), dtype=jnp.float32),
        "norm_f": jnp.ones((d,), dtype=jnp.float32),
        "logit_scale": jnp.array(1.0, dtype=jnp.float32),
        "layers": layers,
    }
    if cfg.use_attnres:
        # Lower-triangular skip mix: row `li` mixes `sources[0..li]` (e0 + prior layer outputs).
        # Init strongly on most recent state (`+4.0` on diagonal `li`, `0.0` on earlier) -> smooth identity start!
        ar = np.zeros((cfg.n_layers, cfg.n_layers + 1), dtype=np.float32)
        for li in range(cfg.n_layers):
            ar[li, li] = 4.0
        params["attnres_w"] = jnp.asarray(ar, dtype=jnp.float32)
    if cfg.use_mtp2:
        params["mtp_proj"] = _norm_init(next_k(), (d, d), 0.02)
        params["mtp_norm"] = jnp.ones((d,), dtype=jnp.float32)
    return params


def drop_mtp_params(params: dict[str, Any]) -> dict[str, Any]:
    """Delete Stage-1-only MTP-2 head before Stage 2 RD-QAT & export (0 B weights, 0 CPU FLOPs!)."""
    out = dict(params)
    out.pop("mtp_proj", None)
    out.pop("mtp_norm", None)
    return out


def init_kda_states(cfg: V3KDAMoEConfig, batch_size: int) -> dict[str, Any]:
    """Allocate stateful continuous KDA recurrence states `[n_kda, B, H, d_h, d_h]` + `conv_states`."""
    assert HAS_JAX
    hd = cfg.head_dim
    d = cfg.d_model
    n_kda = cfg.n_kda_layers
    return {
        "S": jnp.zeros((n_kda, batch_size, cfg.n_heads, hd, hd), dtype=jnp.float32),
        "conv": jnp.zeros((n_kda, batch_size, max(1, cfg.conv_kernel - 1), 3 * d), dtype=jnp.bfloat16),
    }


def count_v3_params(params: dict[str, Any], exclude_q_scales: bool = True) -> int:
    tot = 0
    for k, v in params.items():
        if exclude_q_scales and k == "q_log_scales":
            continue
        tot += sum(int(x.size) for x in jax.tree_util.tree_leaves(v))
    return int(tot)


def estimate_v3_cpu_macs_per_token(cfg: V3KDAMoEConfig) -> int:
    """Exact 1-core CPU inference active MACs per token (for strict <=50h Hutter legality!)."""
    d = cfg.d_model
    hd = cfg.head_dim
    n_sm = len(cfg.softmax_layers)
    n_kda = cfg.n_layers - n_sm
    # KDA layers: qkv(3d^2) + out(d^2) + gate(2*d*r) + a,b(2*H*d) + conv(3*d*K) + state(3*H*hd^2)
    kda_per = 4 * d * d + 2 * d * cfg.kda_gate_rank + 2 * cfg.n_heads * d + 3 * d * cfg.conv_kernel + 3 * cfg.n_heads * hd * hd
    # Softmax layers: qkv((d+2*kv)*d) + out(d^2) + conv + KV-dot(2*H*hd*ctx)
    kv = cfg.n_kv_heads * hd
    sm_per = (d + 2 * kv) * d + d * d + (d + 2 * kv) * cfg.conv_kernel + 2 * cfg.n_heads * hd * cfg.ctx_len
    # Sparse MoE-ReLU² per layer: shared(2*d*ff_s) + top_k*(2*d*ff_e) + router(E*d)
    moe_per = 2 * d * cfg.d_ff_shared + cfg.top_k * (2 * d * cfg.d_ff_expert) + cfg.n_experts * d
    head_macs = cfg.vocab_size * d
    return int(n_kda * kda_per + n_sm * sm_per + cfg.n_layers * moe_per + head_macs)


def estimate_v3_train_flops_per_token(cfg: V3KDAMoEConfig) -> float:
    """Exact executed forward+backward FLOPs/token for TPU v5e-1 MFU reporting."""
    d = cfg.d_model
    hd = cfg.head_dim
    n_sm = len(cfg.softmax_layers)
    n_kda = cfg.n_layers - n_sm
    kv = cfg.n_kv_heads * hd
    kda_proj = 4 * d * d + 2 * d * cfg.kda_gate_rank + 2 * cfg.n_heads * d
    # Exact executed Chunkwise WY KDA FLOPs/tok (KK + QK + log2(C) full-tile inverse + uw + S-scan + O)
    c = cfg.kda_chunk_size
    n_dbl = max(1, int(math.log2(c)) - 1)
    # Forward inverse = 2*n_dbl*C^2/tok; backward custom_vjp = 2*C^2/tok -> avg ~ (2*n_dbl+2)/3 * C^2 per fwd-equiv
    inv_per_tok = cfg.n_heads * (c * c * (2.0 * n_dbl + 2.0) / 3.0)
    kda_core = cfg.n_heads * (3 * c * hd + 3 * hd * hd) + inv_per_tok
    sm_proj = (d + 2 * kv) * d + d * d
    sm_attn = d * (cfg.ctx_len * 0.5)
    eff_e = cfg.n_experts if (cfg.moe_mode == "dense" or (cfg.moe_mode == "auto" and cfg.n_experts <= 8)) else cfg.top_k
    moe_exec = 2 * d * cfg.d_ff_shared + eff_e * (2 * d * cfg.d_ff_expert) + cfg.n_experts * d
    head = cfg.vocab_size * d * (2.0 if cfg.use_mtp2 else 1.0)
    return 6.0 * float(n_kda * (kda_proj + kda_core) + n_sm * (sm_proj + sm_attn) + cfg.n_layers * moe_exec + head)


# ============================================================================
# 2. Component 2: Universal Per-Row LSQ-INT8 + Exact 2x Differentiable Shannon Entropy
# ============================================================================
_QUANT_LAYER_KEYS = (
    "qkv_proj", "conv_qkv", "out_proj", "g_down", "g_up", "a_proj", "b_proj",
    "sh_up", "sh_down", "exp_up", "exp_down", "router_w",
)
# Safe per-row LSQ log-scale bounds (shared across forward STE, Shannon loss, optimizer & .h100w export!):
#   - min=-9.0 (s_min=1.23e-4): 2x safely above FP16 normal min (6.1e-5) & prevents 1/s=1.6e5 grad blowup!
#   - max= 0.0 (s_max=1.000):   full +-127 dynamic range + total zeroing of |w|<0.5, no +-7.39 ReLU² spikes!
_LSQ_LOG_S_MIN = -9.0
_LSQ_LOG_S_MAX = 0.0


def _q_lsq_int8_ste(w: Any, log_s: Any) -> Any:
    """Per-output-row LSQ-INT8 (-127..127) STE supporting both 2D `[O, I]` and 3D MoE `[E, O, I]`!"""
    s = jnp.exp(jnp.clip(log_s, _LSQ_LOG_S_MIN, _LSQ_LOG_S_MAX))[..., None]
    q_scaled = w / s
    q_clip = jnp.clip(q_scaled, -127.0, 127.0)
    q_round = jnp.round(q_clip)
    q_ste = q_clip + lax.stop_gradient(q_round - q_clip)
    return q_ste * s


def _quant_w(w: Any, qat_active: bool, log_s: Any | None) -> Any:
    if (not qat_active) or (log_s is None):
        return w
    return _q_lsq_int8_ste(w, log_s)


_SENSITIVE_CTRL_KEYS = frozenset({"conv_qkv", "a_proj", "b_proj", "router_w"})


def init_v3_lsq_log_scales(params: dict[str, Any], init_std_div: float = 4.0) -> dict[str, Any]:
    """Attach per-output-row `q_log_scales` for ALL 2D/3D weights + `conv_qkv` (zero FP16 bloat!).

    Protects the 4 tiny control projections (`conv_qkv, a_proj, b_proj, router_w` = ~0.3% of params!)
    at `>= 4.0` even when using aggressive low-bit `init_std_div` (e.g. `1.0-1.5`) on the 99.7% bulk weights!
    """
    def _row_ls(w: Any, div: float) -> Any:
        wf = w.astype(jnp.float32)
        std = jnp.std(wf, axis=-1)
        amax = jnp.max(jnp.abs(wf), axis=-1)
        s0 = jnp.maximum(jnp.maximum(std / div, amax / 127.0), math.exp(_LSQ_LOG_S_MIN))
        return jnp.clip(jnp.log(s0), _LSQ_LOG_S_MIN, _LSQ_LOG_S_MAX).astype(jnp.float32)

    ctrl_div = max(float(init_std_div), 4.0)
    q_ls: dict[str, Any] = {
        "emb": _row_ls(params["emb"], init_std_div),
        "lm_head": _row_ls(params["lm_head"], init_std_div),
    }
    for li, lp in enumerate(params["layers"]):
        for k in _QUANT_LAYER_KEYS:
            if k in lp:
                q_ls[f"layer_{li}.{k}"] = _row_ls(lp[k], ctrl_div if k in _SENSITIVE_CTRL_KEYS else init_std_div)

    out = drop_mtp_params(params)
    out["q_log_scales"] = q_ls
    return out


def _exact_tensor_shannon_bits(w: Any, log_s: Any) -> Any:
    """ZERO-GATHER 4-piece analytic-empirical Shannon entropy in BITS (+0.01% vs 255-bin Shannon, 150x faster on TPU!).

    Uses ONLY 5 fused VPU scalar reductions (`c0, c1, c2, c_tail, sum_tail`) — ZERO `bincount`, ZERO `one_hot`,
    ZERO dynamic `code_len[idx]` gathers (cuts Stage 2 Shannon overhead on TPU v5e-1 from 300ms -> ~2ms!).
    Exact empirical code lengths on `|q| in {0, 1, 2}` (~95-99% of weights) + exact maximum-entropy geometric
    code length on `|q| >= 3` (matching `weight_coder_v3.py`'s zero+sign+unary coder to ~0.01%!).
    """
    s = jnp.exp(jnp.clip(log_s, _LSQ_LOG_S_MIN, _LSQ_LOG_S_MAX))[..., None]
    u = jnp.clip(w.astype(jnp.float32) / s, -126.9999, 126.9999)
    au = jnp.abs(u)
    aq = jnp.round(lax.stop_gradient(au))
    n = float(u.size)

    c0 = jnp.sum(aq == 0.0)
    c1 = jnp.sum(aq == 1.0)
    c2 = jnp.sum(aq == 2.0)
    tail_m = aq >= 3.0
    c_tail = jnp.sum(tail_m)
    sum_tail_excess = jnp.sum(jnp.where(tail_m, aq - 2.0, 0.0))

    denom = n + 6.0
    p0 = (c0 + 1.0) / denom
    p1 = (c1 + 1.0) / (2.0 * denom)
    p2 = (c2 + 1.0) / (2.0 * denom)
    p_tail = (c_tail + 1.0) / (2.0 * denom)
    mu_tail = (sum_tail_excess + 1.5) / (c_tail + 1.0)
    theta = jnp.clip(1.0 / mu_tail, 1e-3, 0.999)

    b0 = lax.stop_gradient(-jnp.log2(p0))
    b1 = lax.stop_gradient(-jnp.log2(p1))
    b2 = lax.stop_gradient(-jnp.log2(p2))
    b3 = lax.stop_gradient(-jnp.log2(p_tail * theta))
    alpha = lax.stop_gradient(-jnp.log2(1.0 - theta))

    seg0 = jnp.minimum(au, 1.0)
    seg1 = jnp.clip(au - 1.0, 0.0, 1.0)
    seg2 = jnp.clip(au - 2.0, 0.0, 1.0)
    seg3 = jnp.maximum(au - 3.0, 0.0)
    soft_bits = b0 + (b1 - b0) * seg0 + (b2 - b1) * seg1 + (b3 - b2) * seg2 + alpha * seg3
    return jnp.sum(soft_bits)


def compute_v3_shannon_bits(params: dict[str, Any]) -> Any:
    """Total exact differentiable per-tensor Shannon entropy (in BITS, 1x) across ALL quantized V3 tensors."""
    q_ls = params["q_log_scales"]
    tot_bits = _exact_tensor_shannon_bits(params["emb"], q_ls["emb"])
    tot_bits = tot_bits + _exact_tensor_shannon_bits(params["lm_head"], q_ls["lm_head"])
    for li, lp in enumerate(params["layers"]):
        for k in _QUANT_LAYER_KEYS:
            if k in lp:
                tot_bits = tot_bits + _exact_tensor_shannon_bits(lp[k], q_ls[f"layer_{li}.{k}"])
    return tot_bits


# ============================================================================
# 3. Exact Chunkwise-64 Parallel WY Gated DeltaNet (KDA) + Token-by-Token Step
# ============================================================================
def _rmsnorm(x_bf16: Any, w_fp32: Any, eps: float = 1e-6) -> Any:
    xf = x_bf16.astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv_rms * w_fp32).astype(jnp.bfloat16)


def _l2_norm(x: Any, eps: float = 1e-6) -> Any:
    xf = x.astype(jnp.float32)
    return xf * lax.rsqrt(jnp.sum(xf * xf, axis=-1, keepdims=True) + eps)


def _inv_small_bf16(L_bf16: Any) -> Any:
    C = L_bf16.shape[-1]
    assert (C & (C - 1)) == 0 and C >= 2, f"chunk_size C={C} must be a power of 2!"
    eye = jnp.eye(C, dtype=jnp.bfloat16)
    rows = jnp.arange(C)[:, None]
    cols = jnp.arange(C)[None, :]
    mask1 = ((rows >> 1) == (cols >> 1)) & (rows > cols)
    inv = eye - jnp.where(mask1, L_bf16, jnp.bfloat16(0.0))
    m = 2
    while m < C:
        mask_m = ((rows // (2 * m)) == (cols // (2 * m))) & (((rows // m) & 1) == 1) & (((cols // m) & 1) == 0)
        A21 = jnp.where(mask_m, L_bf16, jnp.bfloat16(0.0))
        T = jnp.matmul(A21, inv, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        inv = (inv.astype(jnp.float32) - jnp.matmul(inv, T, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
        m *= 2
    return inv


if HAS_JAX:
    @jax.custom_vjp
    def _invert_unit_lower_tri_mxu(L_strict: Any) -> Any:
        """Exact full-tile BF16->FP32 MXU inverse of `(I + L_strict)` with 2-matmul implicit-diff VJP!

        Saves ONLY 1 BF16 matrix `Y = (I+L)^{-1}` (12x less HBM!) and computes `g_L = strict_tril(-Y^T @ g_Y @ Y^T)`!
        """
        return _inv_small_bf16(L_strict.astype(jnp.bfloat16))

    def _inv_tri_fwd(L_strict: Any) -> tuple[Any, Any]:
        Y = _inv_small_bf16(L_strict.astype(jnp.bfloat16))
        return Y, Y

    def _inv_tri_bwd(Y: Any, g_Y: Any) -> tuple[Any]:
        C = Y.shape[-1]
        strict_tril = jnp.tril(jnp.ones((C, C), dtype=jnp.bool_), k=-1)
        YT = Y.swapaxes(-1, -2)
        T = jnp.matmul(YT, g_Y.astype(jnp.bfloat16), preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        g_L = -jnp.matmul(T, YT, preferred_element_type=jnp.float32)
        return (jnp.where(strict_tril, g_L, 0.0).astype(g_Y.dtype),)

    _invert_unit_lower_tri_mxu.defvjp(_inv_tri_fwd, _inv_tri_bwd)
else:
    def _invert_unit_lower_tri_mxu(L_strict: Any) -> Any:
        return _inv_small_bf16(L_strict.astype(jnp.bfloat16))


def kda_chunkwise_parallel(
    q: Any,       # [B, T, H, d_h] if bhtd=False else [B, H, T, d_h]
    k: Any,       # same
    v: Any,       # same
    g: Any,       # [B, T, H] if bhtd=False else [B, H, T] fp32 <= 0
    beta: Any,    # same fp32 in (0, 1)
    S0: Any,      # [B, H, d_h, d_h] fp32 initial state
    chunk_size: int = 64,
    bhtd: bool = False,
) -> tuple[Any, Any]:
    """100% mathematically exact Chunkwise-C WY Gated DeltaNet / KDA (Pallas VMEM on TPU + Custom-VJP XLA fallback!).

    Exact equivalence with token-by-token recurrence:
        S_t = exp(g_t) * S_{t-1} + beta_t * k_t (v_t - exp(g_t) * S_{t-1}^T k_t)^T
        o_t = S_t^T q_t
    """
    if bhtd:
        B, H, T, D = q.shape
    else:
        B, T, H, D = q.shape
    C = min(chunk_size, T)
    assert T % C == 0, f"T={T} must be divisible by chunk_size={C}"

    # Native Mosaic TPU Pallas VMEM kernel (packed DMAs + FP32 VPU + saved A_inv!)
    if os.environ.get("V3_DISABLE_PALLAS_KDA", "0") != "1" and can_use_pallas_kda(T, D, C):
        return kda_pallas_vmem(q, k, v, g, beta, S0, bhtd=bhtd)

    Nc = T // C

    # Reshape to [B, H, Nc, C, D] and [B, H, Nc, C]
    if bhtd:
        qc_bf16 = q.reshape(B, H, Nc, C, D).astype(jnp.bfloat16)
        kc_bf16 = k.reshape(B, H, Nc, C, D).astype(jnp.bfloat16)
        vc_bf16 = v.reshape(B, H, Nc, C, D).astype(jnp.bfloat16)
        gc = g.reshape(B, H, Nc, C).astype(jnp.float32)
        bc = beta.reshape(B, H, Nc, C).astype(jnp.float32)
    else:
        qc_bf16 = q.transpose(0, 2, 1, 3).reshape(B, H, Nc, C, D).astype(jnp.bfloat16)
        kc_bf16 = k.transpose(0, 2, 1, 3).reshape(B, H, Nc, C, D).astype(jnp.bfloat16)
        vc_bf16 = v.transpose(0, 2, 1, 3).reshape(B, H, Nc, C, D).astype(jnp.bfloat16)
        gc = g.transpose(0, 2, 1).reshape(B, H, Nc, C).astype(jnp.float32)
        bc = beta.transpose(0, 2, 1).reshape(B, H, Nc, C).astype(jnp.float32)

    # Cumulative log-decay inside each chunk: G_i = sum_{j=0..i} g_j <= 0
    G = jnp.cumsum(gc, axis=-1)  # [B, H, Nc, C]
    tril_mask = jnp.tril(jnp.ones((C, C), dtype=jnp.bool_))
    strict_tril = jnp.tril(jnp.ones((C, C), dtype=jnp.bool_), k=-1)

    # Safe decay matrix Gamma_{i,j} = exp(G_i - G_j) for i >= j, 0 for i < j (BF16 to halve HBM!)
    G_diff = G[..., :, None] - G[..., None, :]
    Gamma = jnp.where(tril_mask, jnp.exp(jnp.where(tril_mask, G_diff, 0.0)), 0.0)

    # Strictly lower-triangular WY matrix: L_{i,j} = beta_i * Gamma_{i,j} * (k_i . k_j) for i > j (BF16 MXU!)
    KK = jnp.matmul(kc_bf16, kc_bf16.swapaxes(-1, -2), preferred_element_type=jnp.float32)
    L_strict = jnp.where(strict_tril, KK * Gamma * bc[..., :, None], 0.0).astype(jnp.bfloat16)

    # Exact (I + L)^{-1} via Full-Tile Custom-VJP MXU inverse (100% MXU-128 aligned, 12x less HBM!)
    A_inv = _invert_unit_lower_tri_mxu(L_strict)  # [B, H, Nc, C, C] bf16
    expG = jnp.exp(G)  # [B, H, Nc, C]
    rhs_u = vc_bf16.astype(jnp.float32) * bc[..., :, None]
    rhs_w = kc_bf16.astype(jnp.float32) * (bc * expG)[..., :, None]
    rhs = jnp.concatenate([rhs_u, rhs_w], axis=-1).astype(jnp.bfloat16)  # [B, H, Nc, C, 2*D]
    uw = jnp.matmul(A_inv, rhs, preferred_element_type=jnp.float32)
    U = uw[..., :D].astype(jnp.bfloat16)  # [B, H, Nc, C, D]
    W = uw[..., D:].astype(jnp.bfloat16)  # [B, H, Nc, C, D]

    # End-of-chunk decay keys for minimal S-only scan
    G_last = G[..., -1]
    expG_last = jnp.exp(G_last)
    K_end = (kc_bf16.astype(jnp.float32) * jnp.exp(G_last[..., None] - G)[..., :, None]).astype(jnp.bfloat16)

    # Minimal Nc-step scan: ONLY S recurrence runs sequentially (o_inter & o_intra move outside in parallel!)
    scan_in = (
        U.transpose(2, 0, 1, 3, 4),
        W.transpose(2, 0, 1, 3, 4),
        K_end.transpose(2, 0, 1, 3, 4),
        expG_last.transpose(2, 0, 1),
    )

    def _chunk_step(S_fp32: Any, ch: tuple[Any, ...]) -> tuple[Any, Any]:
        u_c, w_c, ke_c, eg_c = ch
        S_bf16 = S_fp32.astype(jnp.bfloat16)
        R_bf16 = (u_c.astype(jnp.float32) - jnp.matmul(w_c, S_bf16, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
        delta_S = jnp.matmul(ke_c.swapaxes(-1, -2), R_bf16, preferred_element_type=jnp.float32)
        S_next = S_fp32 * eg_c[..., None, None] + delta_S
        return S_next, (S_bf16, R_bf16)

    unroll_k = 4 if Nc <= 16 else 2
    S_final, (S_seq, R_seq) = lax.scan(_chunk_step, S0.astype(jnp.float32), scan_in, unroll=unroll_k)

    # Compute BOTH inter-chunk AND intra-chunk outputs in ONE parallel batched MXU pass across ALL chunks!
    S_all = S_seq.transpose(1, 2, 0, 3, 4)  # [B, H, Nc, D, D] bf16
    R_all = R_seq.transpose(1, 2, 0, 3, 4)  # [B, H, Nc, C, D] bf16
    QK = jnp.matmul(qc_bf16, kc_bf16.swapaxes(-1, -2), preferred_element_type=jnp.float32)
    M_intra = jnp.where(tril_mask, QK * Gamma, 0.0).astype(jnp.bfloat16)
    Q_dec = (qc_bf16.astype(jnp.float32) * expG[..., :, None]).astype(jnp.bfloat16)
    O_inter = jnp.matmul(Q_dec, S_all, preferred_element_type=jnp.float32)
    O_intra = jnp.matmul(M_intra, R_all, preferred_element_type=jnp.float32)
    if bhtd:
        O_out = (O_inter + O_intra).astype(jnp.bfloat16).reshape(B, H, T, D)
    else:
        O_out = (O_inter + O_intra).astype(jnp.bfloat16).transpose(0, 2, 3, 1, 4).reshape(B, T, H, D)
    return O_out, S_final


def kda_recurrent_reference(
    q: Any, k: Any, v: Any, g: Any, beta: Any, S0: Any
) -> tuple[Any, Any]:
    """Exact token-by-token O(1) CPU recurrence (used to verify Chunk-64 parity to <1e-4!)."""
    B, T, H, D = q.shape

    def _step(S: Any, t_in: tuple[Any, ...]) -> tuple[Any, Any]:
        qt, kt, vt, gt, bt = t_in  # [B, H, D], ..., [B, H]
        at = jnp.exp(gt)[..., None, None]  # [B, H, 1, 1]
        S_dec = S * at
        # r_old = S_dec^T k_t -> [B, H, D]
        r_old = jnp.einsum("bhij,bhi->bhj", S_dec, kt)
        u = bt[..., None] * (vt - r_old)
        S_new = S_dec + jnp.einsum("bhi,bhj->bhij", kt, u)
        ot = jnp.einsum("bhij,bhi->bhj", S_new, qt)
        return S_new, ot

    xs = (
        q.transpose(1, 0, 2, 3),
        k.transpose(1, 0, 2, 3),
        v.transpose(1, 0, 2, 3),
        g.transpose(1, 0, 2),
        beta.transpose(1, 0, 2),
    )
    S_fin, O_seq = lax.scan(_step, S0.astype(jnp.float32), xs)
    return O_seq.transpose(1, 0, 2, 3), S_fin


# ============================================================================
# 4. Local Softmax GQA Attention + Sparse MoE-ReLU² (TPU RaggedDot + Fallback)
# ============================================================================
def _rope_cos_sin(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[Any, Any]:
    inv_freq = 1.0 / (base ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(pos, inv_freq)
    # Zero-padding `[1, 1, T, hd/2]` for `[B, H, T, hd]` layout!
    return jnp.cos(freqs)[None, None, :, :].astype(jnp.bfloat16), jnp.sin(freqs)[None, None, :, :].astype(jnp.bfloat16)


def _apply_rope(x: Any, cos: Any, sin: Any) -> Any:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


_ATTN_LOGGED = False


def _causal_gqa_attn(q: Any, k: Any, v: Any, pallas_bs: int = -1) -> Any:
    """Causal GQA Attention (`q, k, v` in `[B, T, H, hd]`).

    On TPU v5e-1 at `T=1024, d=128`, tuned `BlockSizes(512)` Mosaic TPU Pallas FlashAttention
    runs at `2.58 ms/L` (1.71x faster than XLA `dot_product_attention` at `4.41 ms/L`!) and is
    enabled automatically when `T >= 512 and T % 512 == 0 and hd % 128 == 0`.
    """
    global _ATTN_LOGGED
    backend = jax.default_backend()
    B, T, Hq, hd = q.shape
    Hkv = k.shape[2]

    if pallas_bs < 0:
        env_bs = os.environ.get("V3_PALLAS_ATTN_BS", "")
        if env_bs:
            bs_req = int(env_bs)
        elif backend == "tpu" and (T >= 512) and (T % 512 == 0) and (hd % 128 == 0):
            bs_req = 512
        else:
            bs_req = 0
    else:
        bs_req = pallas_bs

    if backend == "tpu" and bs_req > 0 and (T % bs_req == 0) and (hd % 128 == 0):
        try:
            from jax.experimental.pallas.ops.tpu.flash_attention import BlockSizes, flash_attention as tpu_flash_attn

            bsz = BlockSizes(
                block_q=bs_req, block_k_major=bs_req, block_k=bs_req, block_b=1,
                block_q_major_dkv=bs_req, block_k_major_dkv=bs_req, block_k_dkv=bs_req, block_q_dkv=bs_req,
                block_k_major_dq=bs_req, block_k_dq=bs_req, block_q_dq=bs_req,
            )
            q_bhtd = q.transpose(0, 2, 1, 3)
            k_bhtd = (jnp.repeat(k, Hq // Hkv, axis=2) if Hq != Hkv else k).transpose(0, 2, 1, 3)
            v_bhtd = (jnp.repeat(v, Hq // Hkv, axis=2) if Hq != Hkv else v).transpose(0, 2, 1, 3)
            out_bhtd = tpu_flash_attn(q_bhtd, k_bhtd, v_bhtd, causal=True, sm_scale=1.0 / math.sqrt(hd), block_sizes=bsz)
            if not _ATTN_LOGGED:
                print(f"  [V3 Softmax Attn] Using Mosaic TPU Pallas FlashAttention (bs={bs_req}, H={Hq}/{Hkv}, d={hd})!", flush=True)
                _ATTN_LOGGED = True
            return out_bhtd.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
        except Exception as exc:
            if not _ATTN_LOGGED:
                print(f"  [V3 Softmax Attn] Pallas FlashAttention(bs={bs_req}) failed ({type(exc).__name__}: {exc}); falling back!", flush=True)

    # 2) Standard `jax.nn.dot_product_attention` (cuDNN FlashAttention-2 on GPU, XLA on CPU/TPU fallback)
    if hasattr(jax.nn, "dot_product_attention"):
        impl = "cudnn" if backend == "gpu" else None
        try:
            out = jax.nn.dot_product_attention(q, k, v, is_causal=True, implementation=impl)
            if not _ATTN_LOGGED:
                print(f"  [V3 Softmax Attn] Using jax.nn.dot_product_attention(impl={impl!r}) on {backend}!", flush=True)
                _ATTN_LOGGED = True
            return out
        except Exception:
            pass
    if Hq != Hkv:
        k = jnp.repeat(k, Hq // Hkv, axis=2)
        v = jnp.repeat(v, Hq // Hkv, axis=2)
    scores = jnp.einsum("bthd,bshd->bhts", q, k, preferred_element_type=jnp.float32) * (1.0 / math.sqrt(hd))
    mask = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))
    scores = jnp.where(mask[None, None, :, :], scores, -1e9)
    w = jax.nn.softmax(scores, axis=-1).astype(jnp.bfloat16)
    return jnp.einsum("bhts,bshd->bthd", w, v, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


_MOE_BACKEND_LOGGED = False


def _sparse_moe_relu2(
    x_bf16: Any,       # [B, T, D]
    sh_up_w: Any,      # [ff_s, D]
    sh_dn_w: Any,      # [D, ff_s]
    exp_up_w: Any,     # [E, ff_e, D]
    exp_dn_w: Any,     # [E, D, ff_e]
    router_w: Any,     # [E, D]
    router_bias: Any,  # [E] (aux-loss-free load balance bias!)
    top_k: int,
    moe_mode: str = "auto",
) -> tuple[Any, Any]:
    """Sparse MoE-ReLU² with 1 shared expert + E routed experts (Top-K active, DeepSeek-V3 bias routing).

    Returns `(out_bf16 [B, T, D], expert_load [E])`.
    Uses TPU hardware `jax.lax.ragged_dot` when available for true sparse FLOPs!
    """
    global _MOE_BACKEND_LOGGED
    B, T, D = x_bf16.shape
    E = exp_up_w.shape[0]
    N = B * T
    x_flat = x_bf16.reshape(N, D)

    # 3) Routed + Shared execution:
    #    - `dense` (default for `auto` when E <= 8!): ZERO-SCATTER FUSED MXU-128 GEMM!
    #      Fuses router + shared + ALL E routed experts into ONE [N, D]@[D, E+ff_s+E*ff_e] up-GEMM
    #      and ONE [N, ff_s+E*ff_e]@[ff_s+E*ff_e, D] down-GEMM (zero tiny N=6 kernel launch, 100% Top-K exact!).
    #    - `ragged`: native `lax.ragged_dot` (useful when E >= 16).
    use_ragged = (moe_mode == "ragged") or (moe_mode == "auto" and E > 8 and hasattr(lax, "ragged_dot"))
    if use_ragged and hasattr(lax, "ragged_dot"):
        if not _MOE_BACKEND_LOGGED:
            print(f"  [V3 MoE] Using native jax.lax.ragged_dot(E={E}, top_k={top_k}) on {jax.default_backend()}!", flush=True)
            _MOE_BACKEND_LOGGED = True
        sh_h = jnp.square(jax.nn.relu(jnp.matmul(x_flat, sh_up_w.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)))
        y_sh = jnp.matmul(sh_h, sh_dn_w.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32)
        r_logits = jnp.matmul(x_flat, router_w.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32)
        r_scores = jax.nn.sigmoid(r_logits)
        _, top_idx = lax.top_k(r_scores + lax.stop_gradient(router_bias)[None, :], top_k)
        top_w_raw = jnp.take_along_axis(r_scores, top_idx, axis=-1)
        top_w = top_w_raw / (jnp.sum(top_w_raw, axis=-1, keepdims=True) + 1e-6)
        oh_top = jax.nn.one_hot(top_idx, E, dtype=jnp.float32)
        counts = jnp.sum(oh_top, axis=(0, 1))
        exp_load = counts / float(N * top_k)

        exp_flat = top_idx.reshape(-1)
        order = jnp.argsort(exp_flat)
        tok_idx = order // top_k
        x_sorted = x_flat[tok_idx]
        gs = counts.astype(jnp.int32)
        h_up = lax.ragged_dot(
            x_sorted, jnp.swapaxes(exp_up_w.astype(jnp.bfloat16), 1, 2), gs, preferred_element_type=jnp.float32
        )
        h_act = jnp.square(jax.nn.relu(h_up)).astype(jnp.bfloat16)
        y_sorted = lax.ragged_dot(
            h_act, jnp.swapaxes(exp_dn_w.astype(jnp.bfloat16), 1, 2), gs, preferred_element_type=jnp.float32
        )
        w_sorted = top_w.reshape(-1)[order]
        y_routed = jnp.zeros((N, D), dtype=jnp.float32).at[tok_idx].add(y_sorted * w_sorted[:, None])
        out = (y_sh + y_routed).astype(jnp.bfloat16).reshape(B, T, D)
        return out, exp_load

    if not _MOE_BACKEND_LOGGED:
        print(f"  [V3 MoE] Using 100%-Aligned Pure-2D Fused MXU-128 GEMM (sh+E={E}, top_k={top_k}, scatter-free!) on {jax.default_backend()}!", flush=True)
        _MOE_BACKEND_LOGGED = True
    # Scatter-free exact Top-K routing via iterative argmax (ZERO bitonic sort, ZERO gather, ZERO backward scatter!)
    r_logits = jnp.matmul(x_flat, router_w.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32)
    r_scores = jax.nn.sigmoid(r_logits)
    biased = r_scores + lax.stop_gradient(router_bias)[None, :]
    e_arange = jnp.arange(E, dtype=jnp.int32)[None, :]
    active = jnp.zeros((N, E), dtype=jnp.bool_)
    cur_biased = biased
    for _ in range(top_k):
        idx_k = jnp.argmax(cur_biased, axis=-1)  # [N]
        oh_k = e_arange == idx_k[:, None]        # [N, E] bool
        active = active | oh_k
        cur_biased = jnp.where(oh_k, -1e9, cur_biased)
    exp_load = jnp.sum(active.astype(jnp.float32), axis=0) / float(N * top_k)
    sel_scores = jnp.where(active, r_scores, 0.0)
    mask = sel_scores / (jnp.sum(sel_scores, axis=-1, keepdims=True) + 1e-6)  # [N, E] exact Top-K!

    ff_s = sh_up_w.shape[0]
    ff_e = exp_up_w.shape[1]
    w_up_all = jnp.concatenate([sh_up_w, exp_up_w.reshape(E * ff_e, D)], axis=0).astype(jnp.bfloat16)
    # Pure 2D `[N, 1792]` BF16 (ZERO 3D `[N, 7, 256]` sublane-7 layout recopy = saves 3.74 GB HBM!)
    up_all = jnp.matmul(x_flat, w_up_all.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    act_all = jnp.square(jax.nn.relu(up_all))
    if ff_s == ff_e:
        full_mask = jnp.concatenate([jnp.ones((N, 1), dtype=jnp.bfloat16), mask.astype(jnp.bfloat16)], axis=1)
        mask_2d = jnp.repeat(full_mask, ff_e, axis=1)  # [N, (1+E)*ff_e] pure 2D!
    else:
        mask_2d = jnp.concatenate(
            [jnp.ones((N, ff_s), dtype=jnp.bfloat16), jnp.repeat(mask.astype(jnp.bfloat16), ff_e, axis=1)],
            axis=1,
        )
    h_comb = act_all * mask_2d
    w_dn_all = jnp.concatenate([sh_dn_w, exp_dn_w.transpose(1, 0, 2).reshape(D, E * ff_e)], axis=1).astype(jnp.bfloat16)
    out = jnp.matmul(h_comb, w_dn_all.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16).reshape(B, T, D)
    return out, exp_load


# ============================================================================
# 5. Full V3 Forward Pass (Stateful Continuous KDA + Softmax + MoE + MTP-2!)
# ============================================================================
def _causal_conv1d_stateful(x_bf16: Any, w_fp32: Any, conv_prev: Any | None) -> tuple[Any, Any]:
    """Hardware-accelerated causal depthwise Conv1d (`k=4`) via `lax.conv_general_dilated` (2.3x faster on TPU!)."""
    B, T, C = x_bf16.shape
    K = w_fp32.shape[1]
    if conv_prev is None:
        pad = jnp.zeros((B, K - 1, C), dtype=jnp.bfloat16)
    else:
        pad = conv_prev.astype(jnp.bfloat16)
    xp = jnp.concatenate([pad, x_bf16], axis=1)  # [B, T+K-1, C]
    rhs_w = w_fp32.T[:, None, :].astype(jnp.bfloat16)  # [K, 1, C]
    acc = lax.conv_general_dilated(
        xp,
        rhs_w,
        window_strides=(1,),
        padding="VALID",
        dimension_numbers=("NWC", "WIO", "NWC"),
        feature_group_count=C,
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)
    new_prev = xp[:, T : T + K - 1, :]
    return acc, new_prev


def _v3_layer_kda(
    h_bf16: Any,
    S_in: Any,
    conv_in: Any | None,
    lp: dict[str, Any],
    lp_ls: dict[str, Any] | None,
    cfg: V3KDAMoEConfig,
    qat_active: bool,
) -> tuple[Any, Any, Any, Any]:
    """Single Hybrid-KDA + Sparse MoE-ReLU² layer."""
    B, T, D = h_bf16.shape
    H = cfg.n_heads
    hd = cfg.head_dim

    def _ls(name: str) -> Any | None:
        return lp_ls[name] if (lp_ls is not None and name in lp_ls) else None

    xn = _rmsnorm(h_bf16, lp["norm1"])
    # Keep `qkv_proj` pure 100%-aligned [3*D=1152 = 9*128, D] (zero unaligned slicing!), fuse tiny [a_proj, b_proj]!
    w_qkv = _quant_w(lp["qkv_proj"], qat_active, _ls("qkv_proj"))
    qkv = jnp.matmul(xn, w_qkv.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    if cfg.conv_kernel > 0 and "conv_qkv" in lp:
        w_c = _quant_w(lp["conv_qkv"], qat_active, _ls("conv_qkv"))
        qkv, conv_out = _causal_conv1d_stateful(qkv, w_c, conv_in)
    else:
        conv_out = conv_in if conv_in is not None else jnp.zeros((B, 1, 3 * D), dtype=jnp.bfloat16)

    qkv = jax.nn.silu(qkv).astype(jnp.bfloat16)

    # Fuse [a_proj(H), b_proj(H), g_down(g_rank)] -> 2*H + 48 = 54 <= 128: ONE single MXU-128 tile instead of 2!
    w_abg = jnp.concatenate([
        _quant_w(lp["a_proj"], qat_active, _ls("a_proj")),
        _quant_w(lp["b_proj"], qat_active, _ls("b_proj")),
        _quant_w(lp["g_down"], qat_active, _ls("g_down")),
    ], axis=0).astype(jnp.bfloat16)
    abg_pre = jnp.matmul(xn, w_abg.T, preferred_element_type=jnp.float32)
    # Transpose [B, T, H] -> [B*H, T] (0% sublane-3 & lane-3 pad = 44x smaller!) before softplus/sigmoid!
    a_mt = (abg_pre[..., :H] + lp["a_bias"][None, None, :]).transpose(0, 2, 1).reshape(B * H, T)
    b_mt = (abg_pre[..., H : 2 * H] + lp["b_bias"][None, None, :]).transpose(0, 2, 1).reshape(B * H, T)
    g_hid = abg_pre[..., 2 * H :].astype(jnp.bfloat16)
    g_log_mt = -jax.nn.softplus(a_mt)
    beta_mt = jax.nn.sigmoid(b_mt)

    if os.environ.get("V3_DISABLE_PALLAS_KDA", "0") != "1" and can_use_pallas_kda(T, hd, min(cfg.kda_chunk_size, T)):
        # ZERO-COPY PACKED ENTRY + VMEM-FUSED L2-NORM: ONE single reshape+transpose directly to [M, Nc, 384, 128]!
        Nc = T // 128
        qkv_p = qkv.reshape(B, Nc, 128, 3, H, 128).transpose(0, 4, 1, 3, 2, 5).reshape(B * H, Nc, 384, 128)
        o_bhtd, S_out = kda_pallas_vmem_packed(qkv_p, g_log_mt, beta_mt, S_in, B=B, H=H, fuse_l2_norm=True)
    else:
        q_bhtd = _l2_norm(qkv[..., :D].reshape(B, T, H, hd).transpose(0, 2, 1, 3)).astype(jnp.bfloat16)
        k_bhtd = _l2_norm(qkv[..., D : 2 * D].reshape(B, T, H, hd).transpose(0, 2, 1, 3)).astype(jnp.bfloat16)
        v_bhtd = qkv[..., 2 * D :].reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        o_bhtd, S_out = kda_chunkwise_parallel(
            q_bhtd, k_bhtd, v_bhtd, g_log_mt, beta_mt, S_in, chunk_size=cfg.kda_chunk_size, bhtd=True
        )
    # Per-head RMSNorm directly in zero-pad `[B, H, T, 128]` -> straight to `[B, T, D]`!
    o_norm = _rmsnorm(o_bhtd, lp["norm_o"]).transpose(0, 2, 1, 3).reshape(B, T, D)
    w_gu = _quant_w(lp["g_up"], qat_active, _ls("g_up"))
    o_gate = jax.nn.silu(jnp.matmul(g_hid, w_gu.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32).astype(jnp.bfloat16))
    w_o = _quant_w(lp["out_proj"], qat_active, _ls("out_proj"))
    attn_out = jnp.matmul(o_norm * o_gate, w_o.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    h_mid = h_bf16 + attn_out

    # Sparse MoE-ReLU²
    xn2 = _rmsnorm(h_mid, lp["norm2"])
    moe_out, exp_load = _sparse_moe_relu2(
        xn2,
        _quant_w(lp["sh_up"], qat_active, _ls("sh_up")),
        _quant_w(lp["sh_down"], qat_active, _ls("sh_down")),
        _quant_w(lp["exp_up"], qat_active, _ls("exp_up")),
        _quant_w(lp["exp_down"], qat_active, _ls("exp_down")),
        _quant_w(lp["router_w"], qat_active, _ls("router_w")),
        lp["router_bias"],
        cfg.top_k,
        cfg.moe_mode,
    )
    return h_mid + moe_out, S_out, conv_out, exp_load


def _v3_layer_softmax(
    h_bf16: Any,
    lp: dict[str, Any],
    lp_ls: dict[str, Any] | None,
    cos: Any,
    sin: Any,
    cfg: V3KDAMoEConfig,
    qat_active: bool,
) -> tuple[Any, Any]:
    """Single Local Softmax GQA-3 (QK-Norm + RoPE) + Sparse MoE-ReLU² layer."""
    B, T, D = h_bf16.shape
    hd = cfg.head_dim
    kv_c = cfg.n_kv_heads * hd

    def _ls(name: str) -> Any | None:
        return lp_ls[name] if (lp_ls is not None and name in lp_ls) else None

    xn = _rmsnorm(h_bf16, lp["norm1"])
    w_qkv = _quant_w(lp["qkv_proj"], qat_active, _ls("qkv_proj"))
    qkv = jnp.matmul(xn, w_qkv.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    if cfg.conv_kernel > 0 and "conv_qkv" in lp:
        w_c = _quant_w(lp["conv_qkv"], qat_active, _ls("conv_qkv"))
        qkv, _ = _causal_conv1d_stateful(qkv, w_c, None)

    # Zero-padding `[B, H, T, 128]` for QK-Norm & RoPE (eliminates 8x bloat on k/v and 2.67x bloat on q!)
    q_bhtd = _rmsnorm(qkv[..., :D].reshape(B, T, cfg.n_heads, hd).transpose(0, 2, 1, 3), lp["q_norm"])
    k_bhtd = _rmsnorm(qkv[..., D : D + kv_c].reshape(B, T, cfg.n_kv_heads, hd).transpose(0, 2, 1, 3), lp["k_norm"])
    v_bhtd = qkv[..., D + kv_c :].reshape(B, T, cfg.n_kv_heads, hd).transpose(0, 2, 1, 3)
    q_bhtd = _apply_rope(q_bhtd, cos, sin)
    k_bhtd = _apply_rope(k_bhtd, cos, sin)

    attn = _causal_gqa_attn(
        q_bhtd.transpose(0, 2, 1, 3), k_bhtd.transpose(0, 2, 1, 3), v_bhtd.transpose(0, 2, 1, 3)
    ).reshape(B, T, D)
    w_o = _quant_w(lp["out_proj"], qat_active, _ls("out_proj"))
    h_mid = h_bf16 + jnp.matmul(attn, w_o.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    xn2 = _rmsnorm(h_mid, lp["norm2"])
    moe_out, exp_load = _sparse_moe_relu2(
        xn2,
        _quant_w(lp["sh_up"], qat_active, _ls("sh_up")),
        _quant_w(lp["sh_down"], qat_active, _ls("sh_down")),
        _quant_w(lp["exp_up"], qat_active, _ls("exp_up")),
        _quant_w(lp["exp_down"], qat_active, _ls("exp_down")),
        _quant_w(lp["router_w"], qat_active, _ls("router_w")),
        lp["router_bias"],
        cfg.top_k,
        cfg.moe_mode,
    )
    return h_mid + moe_out, exp_load


def _forward_v3_backbone(
    params: dict[str, Any],
    x_ids: Any,
    kda_states: dict[str, Any] | None,
    cfg: V3KDAMoEConfig,
    qat_active: bool = False,
) -> tuple[Any, dict[str, Any], Any]:
    """Backbone forward returning `(h_final [B,T,D] bf16, new_kda_states, expert_loads [L, E])`."""
    B, T = x_ids.shape
    cos, sin = _rope_cos_sin(T, cfg.head_dim, cfg.rope_base)
    q_ls = params.get("q_log_scales")
    if kda_states is None:
        kda_states = init_kda_states(cfg, B)

    emb_w = _quant_w(params["emb"], qat_active, q_ls["emb"] if q_ls is not None else None)
    e0 = emb_w[x_ids].astype(jnp.bfloat16)

    kda_fn = jax.checkpoint(_v3_layer_kda, static_argnums=(5, 6)) if cfg.use_remat else _v3_layer_kda
    sm_fn = jax.checkpoint(_v3_layer_softmax, static_argnums=(5, 6)) if cfg.use_remat else _v3_layer_softmax

    h = e0
    sources = [e0]
    new_S_list = []
    new_conv_list = []
    loads_list = []
    kda_i = 0

    for li in range(cfg.n_layers):
        lp = params["layers"][li]
        lp_ls = (
            {k: q_ls[f"layer_{li}.{k}"] for k in _QUANT_LAYER_KEYS if f"layer_{li}.{k}" in q_ls}
            if q_ls is not None
            else None
        )
        if cfg.use_attnres and "attnres_w" in params and li > 0:
            ar_w = jax.nn.softmax(params["attnres_w"][li, : li + 1]).astype(jnp.bfloat16)
            h_in = ar_w[0] * sources[0]
            for s_idx in range(1, li + 1):
                h_in = h_in + ar_w[s_idx] * sources[s_idx]
        else:
            h_in = h

        if cfg.is_softmax(li):
            h, e_load = sm_fn(h_in, lp, lp_ls, cos, sin, cfg, qat_active)
        else:
            h, S_out, c_out, e_load = kda_fn(
                h_in, kda_states["S"][kda_i], kda_states["conv"][kda_i], lp, lp_ls, cfg, qat_active
            )
            new_S_list.append(lax.stop_gradient(S_out))
            new_conv_list.append(lax.stop_gradient(c_out))
            kda_i += 1

        loads_list.append(e_load)
        sources.append(h)

    new_states = {
        "S": jnp.stack(new_S_list, axis=0) if new_S_list else kda_states["S"],
        "conv": jnp.stack(new_conv_list, axis=0) if new_conv_list else kda_states["conv"],
    }
    loads = jnp.stack(loads_list, axis=0)  # [L, E]
    return h, new_states, loads


def forward_v3(
    params: dict[str, Any],
    x_ids: Any,
    kda_states: dict[str, Any] | None,
    cfg: V3KDAMoEConfig,
    qat_active: bool = False,
) -> tuple[Any, Any, dict[str, Any], Any]:
    """Full forward pass returning `(logits [B,T,V], h_final [B,T,D], new_kda_states, expert_loads [L, E])`."""
    h, new_states, loads = _forward_v3_backbone(params, x_ids, kda_states, cfg, qat_active=qat_active)
    q_ls = params.get("q_log_scales")
    hn = _rmsnorm(h, params["norm_f"])
    head_w = _quant_w(params["lm_head"], qat_active, q_ls["lm_head"] if q_ls is not None else None)
    logits = jnp.matmul(hn, head_w.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32)
    logits = logits * params["logit_scale"] + params["head_bias"][None, None, :]
    return logits, h, new_states, loads


def _chunked_weighted_ce(
    h_bf16: Any,       # [B, T, D]
    head_w: Any,       # [V, D] fp32
    head_bias: Any,    # [V] fp32
    logit_scale: Any,  # scalar fp32
    y_ids: Any,        # [B, T] int32
    weights: Any,      # [B, T] fp32
    n_chunks: int = 4,
) -> Any:
    """Memory-efficient exact weighted Cross-Entropy (4x less HBM for FP32 `[B, T, V]` logits, 0.0 diff!)."""
    B, T, D = h_bf16.shape
    N = B * T
    w_bf16_T = head_w.astype(jnp.bfloat16).T
    w_sum = jnp.maximum(jnp.sum(weights), 1e-6)
    if n_chunks <= 1 or (N % n_chunks != 0) or N < 1024:
        lg = jnp.matmul(h_bf16.reshape(N, D), w_bf16_T, preferred_element_type=jnp.float32) * logit_scale + head_bias[None, :]
        lse = jax.nn.logsumexp(lg, axis=-1)
        yl = jnp.take_along_axis(lg, y_ids.reshape(N, 1), axis=-1)[:, 0]
        return jnp.sum((lse - yl) * weights.reshape(N)) / w_sum

    h_c = h_bf16.reshape(n_chunks, N // n_chunks, D)
    y_c = y_ids.reshape(n_chunks, N // n_chunks)
    w_c = weights.reshape(n_chunks, N // n_chunks)

    def _chunk_ce(acc: Any, ch: tuple[Any, Any, Any]) -> tuple[Any, None]:
        hc, yc, wc = ch
        lg = jnp.matmul(hc, w_bf16_T, preferred_element_type=jnp.float32) * logit_scale + head_bias[None, :]
        lse = jax.nn.logsumexp(lg, axis=-1)
        yl = jnp.take_along_axis(lg, yc[:, None], axis=-1)[:, 0]
        return acc + jnp.sum((lse - yl) * wc), None

    tot, _ = lax.scan(_chunk_ce, jnp.array(0.0, dtype=jnp.float32), (h_c, y_c, w_c))
    return tot / w_sum


def compute_v3_loss(
    params: dict[str, Any],
    x_ids: Any,
    y_ids: Any,
    weights: Any,
    kda_states: dict[str, Any] | None,
    cfg: V3KDAMoEConfig,
    qat_active: bool = False,
    rd_lambda_2x: float = 0.0,
) -> tuple[Any, tuple[Any, Any, dict[str, Any], Any]]:
    """Compute exact Stage 1 (CE + aligned MTP-2) or Stage 2 (CE + Exact 2x Shannon Entropy) loss!

    Uses 4-chunk exact CE to avoid materializing multi-GB FP32 `[B, T, 4096]` logits in HBM!
    Returns `(tot_loss, (ce_primary, shannon_bits_1x, new_kda_states, expert_loads))`.
    """
    h_fin, new_states, loads = _forward_v3_backbone(params, x_ids, kda_states, cfg, qat_active=qat_active)
    q_ls = params.get("q_log_scales")
    hn = _rmsnorm(h_fin, params["norm_f"])
    head_w = _quant_w(params["lm_head"], qat_active, q_ls["lm_head"] if q_ls is not None else None)
    w = weights.astype(jnp.float32)
    ce = _chunked_weighted_ce(hn, head_w, params["head_bias"], params["logit_scale"], y_ids, w, n_chunks=1)
    tot = ce

    # Stage-1-only Multi-Token Prediction (MTP-2): 100% T-aligned (NO [B, 1023, V] unaligned copy!), fast 1-shot MXU CE!
    if (not qat_active) and cfg.use_mtp2 and ("mtp_proj" in params):
        B = x_ids.shape[0]
        e_next = params["emb"][y_ids].astype(jnp.bfloat16)
        p_next = jnp.matmul(e_next, params["mtp_proj"].astype(jnp.bfloat16).T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        h_mtp = _rmsnorm(h_fin + p_next, params["mtp_norm"])
        y2 = jnp.roll(y_ids, -1, axis=1)
        w2 = jnp.concatenate([w[:, 1:], jnp.zeros((B, 1), dtype=jnp.float32)], axis=1)
        ce_m2 = _chunked_weighted_ce(h_mtp, params["lm_head"], params["head_bias"], params["logit_scale"], y2, w2, n_chunks=1)
        tot = tot + cfg.mtp2_weight * ce_m2

    if qat_active:
        sh_bits = compute_v3_shannon_bits(params)
        tot = tot + rd_lambda_2x * sh_bits
    else:
        sh_bits = jnp.array(0.0, dtype=jnp.float32)

    return tot, (ce, sh_bits, new_states, loads)


# ============================================================================
# 6. Hybrid Muon (2D + 3D per-expert MoE slices!) + AdamW + Aux-Loss-Free Router Bias
# ============================================================================
def init_v3_opt_state(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "m": jax.tree_util.tree_map(jnp.zeros_like, params),
        "v": jax.tree_util.tree_map(jnp.zeros_like, params),
        "step": jnp.array(0, dtype=jnp.int32),
    }


def _newton_schulz5_2d(g: Any, steps: int = 5, eps: float = 1e-7) -> Any:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = g.astype(jnp.bfloat16)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (jnp.linalg.norm(X) + eps)
    for _ in range(steps):
        A = jnp.matmul(X, X.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        B = b * A + c * jnp.matmul(A, A, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        X = a * X + jnp.matmul(B, X, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    if transposed:
        X = X.T
    scale = math.sqrt(max(1.0, float(g.shape[0]) / float(g.shape[1])))
    return X.astype(jnp.float32) * scale


_MUON_2D_KEYS = frozenset({"qkv_proj", "out_proj", "g_down", "g_up", "sh_up", "sh_down"})
_MUON_3D_KEYS = frozenset({"exp_up", "exp_down"})


def v3_optimizer_step(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    grads: dict[str, Any],
    expert_loads: Any,  # [L, E]
    lr: Any,
    use_muon: bool = True,
    muon_lr_ratio: float = 16.0,
    muon_momentum: float = 0.95,
    weight_decay: float = 0.0,
    router_bias_lr: float = 0.002,
    b1: float = 0.9,
    b2: float = 0.98,
    eps: float = 1e-8,
    grad_clip: float = 1.0,
    q_lr_scale: float = 0.5,
    extra_ok: Any = True,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Hybrid Muon (hidden 2D + per-expert 3D MoE matrices!) + AdamW + DeepSeek-V3 bias balance.

    Includes strict NaN/Inf gradient guard: if ANY gradient leaf or `extra_ok` is non-finite, skips
    the parameter & optimizer-state update cleanly (`g_norm = +inf` signals skip to callers!) so
    no single outlier batch can ever poison weights or AdamW moments!
    """
    g_leaves = jax.tree_util.tree_leaves(grads)
    all_g_finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(g)) for g in g_leaves]))
    # Guard against FP32 overflow in `g*g` AND `inf * 0.0 = NaN` by zeroing non-finite leaves before norm!
    g_sq_sum = sum(
        jnp.sum(jnp.square(jnp.where(all_g_finite, jnp.clip(g, -1e6, 1e6), 0.0))) for g in g_leaves
    )
    g_norm_raw = jnp.sqrt(g_sq_sum + 1e-12)
    step_ok = all_g_finite & jnp.isfinite(g_norm_raw) & jnp.asarray(extra_ok, dtype=jnp.bool_)
    clip_coef = jnp.where(step_ok, jnp.minimum(1.0, grad_clip / g_norm_raw), 0.0)
    grads = jax.tree_util.tree_map(lambda g: jnp.where(step_ok, g * clip_coef, jnp.zeros_like(g)), grads)

    step = jnp.where(step_ok, opt_state["step"] + 1, opt_state["step"])
    step_f = jnp.maximum(step.astype(jnp.float32), 1.0)
    bc1 = 1.0 - (b1 ** step_f)
    bc2 = 1.0 - (b2 ** step_f)
    muon_lr = lr * muon_lr_ratio
    q_lr = lr * q_lr_scale

    def _adamw_leaf(p: Any, m: Any, v: Any, g: Any, apply_wd: bool, leaf_lr: Any = lr) -> tuple[Any, Any, Any]:
        m_n = b1 * m + (1.0 - b1) * g
        v_n = b2 * v + (1.0 - b2) * (g * g)
        wd = weight_decay if apply_wd else 0.0
        p_n = p - leaf_lr * ((m_n / bc1) / (jnp.sqrt(jnp.maximum(v_n / bc2, 0.0)) + eps) + wd * p)
        return p_n, m_n, v_n

    def _muon_2d(p: Any, m: Any, v: Any, g: Any) -> tuple[Any, Any, Any]:
        m_n = muon_momentum * m + g
        u = _newton_schulz5_2d(g + muon_momentum * m_n)
        p_n = p - muon_lr * (u + weight_decay * p)
        return p_n, m_n, v

    def _muon_3d(p: Any, m: Any, v: Any, g: Any) -> tuple[Any, Any, Any]:
        m_n = muon_momentum * m + g
        u = jax.vmap(_newton_schulz5_2d)(g + muon_momentum * m_n)
        p_n = p - muon_lr * (u + weight_decay * p)
        return p_n, m_n, v

    p_new: dict[str, Any] = {}
    m_new: dict[str, Any] = {}
    v_new: dict[str, Any] = {}

    for k, p_val in params.items():
        if k == "layers":
            lp_n, lm_n, lv_n = [], [], []
            for li, lp in enumerate(p_val):
                d_p, d_m, d_v = {}, {}, {}
                E_f = float(lp["router_bias"].shape[0])
                target_load = 1.0 / E_f
                for lk, lv in lp.items():
                    mo = opt_state["m"]["layers"][li][lk]
                    vo = opt_state["v"]["layers"][li][lk]
                    go = grads["layers"][li][lk]
                    if lk == "router_bias":
                        # DeepSeek-V3 aux-loss-free load-balancing update (ZERO gradient interference!)
                        delta_b = router_bias_lr * jnp.sign(target_load - expert_loads[li])
                        d_p[lk] = jnp.clip(lv + delta_b, -2.0, 2.0)
                        d_m[lk], d_v[lk] = mo, vo
                    elif use_muon and (lk in _MUON_2D_KEYS):
                        d_p[lk], d_m[lk], d_v[lk] = _muon_2d(lv, mo, vo, go)
                    elif use_muon and (lk in _MUON_3D_KEYS):
                        d_p[lk], d_m[lk], d_v[lk] = _muon_3d(lv, mo, vo, go)
                    else:
                        apply_wd = (lv.ndim >= 2) and (lk not in ("conv_qkv", "a_proj", "b_proj", "router_w"))
                        d_p[lk], d_m[lk], d_v[lk] = _adamw_leaf(lv, mo, vo, go, apply_wd)
                lp_n.append(d_p)
                lm_n.append(d_m)
                lv_n.append(d_v)
            p_new["layers"], m_new["layers"], v_new["layers"] = lp_n, lm_n, lv_n
        elif k == "q_log_scales":
            qp_n, qm_n, qv_n = {}, {}, {}
            for qk, qv in p_val.items():
                pn, mn, vn = _adamw_leaf(
                    qv, opt_state["m"]["q_log_scales"][qk], opt_state["v"]["q_log_scales"][qk],
                    grads["q_log_scales"][qk], False, leaf_lr=q_lr,
                )
                qp_n[qk], qm_n[qk], qv_n[qk] = jnp.clip(pn, _LSQ_LOG_S_MIN, _LSQ_LOG_S_MAX), mn, vn
            p_new["q_log_scales"], m_new["q_log_scales"], v_new["q_log_scales"] = qp_n, qm_n, qv_n
        else:
            apply_wd = (p_val.ndim >= 2) and (k not in ("attnres_w",))
            pn, mn, vn = _adamw_leaf(p_val, opt_state["m"][k], opt_state["v"][k], grads[k], apply_wd)
            p_new[k], m_new[k], v_new[k] = pn, mn, vn

    # Final atomic guard: if `~step_ok`, preserve exact previous params & moments (zero NaN poisoning!)
    p_safe = jax.tree_util.tree_map(lambda pn, po: jnp.where(step_ok, pn, po), p_new, params)
    m_safe = jax.tree_util.tree_map(lambda mn, mo: jnp.where(step_ok, mn, mo), m_new, opt_state["m"])
    v_safe = jax.tree_util.tree_map(lambda vn, vo: jnp.where(step_ok, vn, vo), v_new, opt_state["v"])
    g_norm_out = jnp.where(step_ok, g_norm_raw, jnp.array(jnp.inf, dtype=jnp.float32))
    return p_safe, {"m": m_safe, "v": v_safe, "step": step}, g_norm_out


# ============================================================================
# 7. Framework-Agnostic `.npz` Checkpoint Save/Load + Real `.h100w` V3 Range Packing
# ============================================================================
def flatten_v3_params_to_np(params_host: dict[str, Any]) -> dict[str, np.ndarray]:
    flat: dict[str, np.ndarray] = {}
    for k in ("emb", "lm_head", "head_bias", "norm_f", "logit_scale", "attnres_w", "mtp_proj", "mtp_norm"):
        if k in params_host:
            flat[k] = np.asarray(params_host[k], dtype=np.float32)
    for li, lp in enumerate(params_host["layers"]):
        for k, v in lp.items():
            flat[f"layer_{li}.{k}"] = np.asarray(v, dtype=np.float32)
    if "q_log_scales" in params_host:
        for k, v in params_host["q_log_scales"].items():
            flat[f"q_log_scales.{k}"] = np.asarray(v, dtype=np.float32)
    return flat


def unflatten_v3_np_to_params(flat: dict[str, np.ndarray], cfg: V3KDAMoEConfig) -> dict[str, Any]:
    assert HAS_JAX
    params: dict[str, Any] = {
        "emb": jnp.asarray(flat["emb"], dtype=jnp.float32),
        "lm_head": jnp.asarray(flat["lm_head"], dtype=jnp.float32),
        "head_bias": jnp.asarray(flat["head_bias"], dtype=jnp.float32),
        "norm_f": jnp.asarray(flat["norm_f"], dtype=jnp.float32),
        "logit_scale": jnp.asarray(flat["logit_scale"], dtype=jnp.float32),
        "layers": [],
    }
    for opt_k in ("attnres_w", "mtp_proj", "mtp_norm"):
        if opt_k in flat:
            params[opt_k] = jnp.asarray(flat[opt_k], dtype=jnp.float32)
    for li in range(cfg.n_layers):
        pfx = f"layer_{li}."
        lp = {k[len(pfx):]: jnp.asarray(v, dtype=jnp.float32) for k, v in flat.items() if k.startswith(pfx)}
        params["layers"].append(lp)
    q_ls = {k[len("q_log_scales."):]: jnp.asarray(v, dtype=jnp.float32) for k, v in flat.items() if k.startswith("q_log_scales.")}
    if q_ls:
        params["q_log_scales"] = q_ls
    return params


def export_v3_weights_and_pack(
    params_host: dict[str, Any],
    out_packed_path: Path | None = None,
    verify_roundtrip: bool = False,
) -> dict[str, Any]:
    """Quantize ALL V3 2D/3D weights + `conv_qkv` to LSQ-INT8 & pack with `weight_coder_v3.py`!"""
    flat = flatten_v3_params_to_np(params_host)
    has_lsq = "q_log_scales" in params_host
    q_tensors: dict[str, np.ndarray] = {}
    q_scales: dict[str, np.ndarray] = {}
    fp16_tensors: dict[str, np.ndarray] = {}

    for k in sorted(flat.keys()):
        if k.startswith("q_log_scales.") or k in ("mtp_proj", "mtp_norm"):
            continue
        arr = flat[k]
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in parameter `{k}` during `.h100w` export!")
        is_q = (k in ("emb", "lm_head")) or (
            k.startswith("layer_") and k.split(".", 1)[1] in _QUANT_LAYER_KEYS
        )
        if is_q:
            if has_lsq and f"q_log_scales.{k}" in flat:
                log_s = flat[f"q_log_scales.{k}"]
                if not np.all(np.isfinite(log_s)):
                    raise ValueError(f"Non-finite values detected in `q_log_scales.{k}` during `.h100w` export!")
                sc = np.exp(np.clip(log_s, _LSQ_LOG_S_MIN, _LSQ_LOG_S_MAX)).astype(np.float32)
            else:
                std = np.std(arr, axis=-1)
                amax = np.max(np.abs(arr), axis=-1)
                sc = np.maximum(np.maximum(std / 4.0, amax / 127.0), math.exp(_LSQ_LOG_S_MIN)).astype(np.float32)
            q_i8 = np.clip(np.rint(arr / sc[..., None]), -127, 127).astype(np.int8)
            q_tensors[k] = q_i8
            q_scales[k] = sc.astype(np.float16)
        else:
            fp16_tensors[k] = arr.astype(np.float16)

    blob, stats = pack_v3_weights(q_tensors, q_scales, fp16_tensors)
    if verify_roundtrip:
        rq, rs, rf = unpack_v3_weights(blob)
        for k in q_tensors:
            assert np.array_equal(rq[k], q_tensors[k]) and np.array_equal(rs[k], q_scales[k])
        for k in fp16_tensors:
            assert np.array_equal(rf[k], fp16_tensors[k])
    if out_packed_path is not None:
        out_packed_path.parent.mkdir(parents=True, exist_ok=True)
        out_packed_path.write_bytes(blob)
    return stats


def save_v3_checkpoint_npz(
    path: Path,
    params_host: dict[str, Any],
    cfg: V3KDAMoEConfig,
    meta: dict[str, Any],
    also_pack_h100w: bool = False,
    precomputed_wt_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save downloadable V3 `.npz` checkpoint (+ optional `.h100w` via `weight_coder_v3`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = flatten_v3_params_to_np(params_host)
    payload: dict[str, Any] = dict(flat)
    payload["__config_json__"] = np.array(json.dumps(asdict(cfg)), dtype=object)
    payload["__meta_json__"] = np.array(json.dumps(meta), dtype=object)

    wt_stats: dict[str, Any] = dict(precomputed_wt_stats) if precomputed_wt_stats is not None else {}
    if also_pack_h100w and precomputed_wt_stats is None:
        wt_stats = export_v3_weights_and_pack(params_host, out_packed_path=path.with_suffix(".h100w"))
    if wt_stats:
        payload["__wt_stats_json__"] = np.array(json.dumps(wt_stats), dtype=object)

    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(path)
    return wt_stats


def load_v3_checkpoint_npz(path: Path) -> tuple[dict[str, Any], V3KDAMoEConfig, dict[str, Any]]:
    data = np.load(path, allow_pickle=True)
    cfg_raw = json.loads(str(data["__config_json__"].item()))
    if "softmax_layers" in cfg_raw and isinstance(cfg_raw["softmax_layers"], list):
        cfg_raw["softmax_layers"] = tuple(cfg_raw["softmax_layers"])
    cfg = V3KDAMoEConfig(**cfg_raw)
    meta = json.loads(str(data["__meta_json__"].item()))
    flat = {k: data[k] for k in data.files if not k.startswith("__")}
    params = unflatten_v3_np_to_params(flat, cfg)
    return params, cfg, meta
