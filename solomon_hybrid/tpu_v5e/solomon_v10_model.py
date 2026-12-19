"""SOLOMON-HYBRID v10: 100% Faithful `cmix-neif-2.0` / `beehive` Architecture + TPU v5e-1 Turbo Engine.

Patches EVERY architectural bug/downgrade discovered in our forensic audit of `v9.1` vs `cmix-neif-2.0`:
  1. **TRUE Per-Channel Diagonal-Decay KDA (`12` of `16` layers, `kda_diag_tpu_v10.py`):**
       - `H * K` independent decays per layer (`192` for `d=192`, `256` for `d=256`) via `LowRank(D->K->D)`
         + FP32 `A_log ~ log U(1,16)` + multi-scale `dt_bias = inv_softplus(LogU(0.001, 0.1))`!
       - Exact L2-norm (`eps=1e-6`, `scale=K^-0.5`), exact `FusedRMSNormGated(K, sigmoid, eps=1e-5)`,
         exact `causal_conv1d_silu(W=4)` with per-article `doc_ids` state resets!
       - Separate `(D, D)` `wq/wk/wv` params for exact Muon orthogonalization, fused into ONE `(D, 3*D)` MXU GEMM!
  2. **TRUE Replace-Mode Block-2 Attention Residuals (`33` `DepthQuery` reads, exact `arch.py`!):**
       - NO running `x = x + delta` stream; NO value normalization; NO `1/sqrt(D)` or `+2.0` dampening!
       - `done_blocks = [x0]`, running `partial` flushed every 2 layers; 33 zero-init `w [D]` reads
         (`16 q_mix + 16 q_mlp + 1 q_final`) with keys RMS-normalized and VALUES UNNORMALIZED!
       - Cached `(V_stack, R_stack)` eliminates redundant norm recomputation on TPU v5e-1.
  3. **Exact `ZPaketEmbedding` (`24k` params, ZERO archive bytes!):**
       - `tok [0..263]` (`256` bytes + `8` prompt sentinels) + `X=2` predecessors (`prev1, prev2` w/ `X0ROW=264`,
         zero-init `last_proj`) + 64 MB 4-order Causal Match (`match_byte [0..256]`, `match_len [0..15]`,
         zero-init `match_proj`) + functional unit `rms_norm(x_tok) + rms_norm(prior_emb(priors))`!
  4. **Exact 4-Layer MQA SWA (`layers 3,7,11,15`, `W=2048`, `n_q=3, n_kv=1, d_head=64`):**
       - Per-article `pos_in_doc` RoPE (`base=10,000`), functional `QK-Norm`, 4 dedicated `value_embeddings [256, 64]`
         (`ve_sentinel="clamp"`, `[0.5, 0.5]` scalar mix), `SplashAttention` with hardware `SegmentIds(doc_id)`!
  5. **Exact Shape-Batched FastMuon + AdamW (`cmix-neif-2.0` exact split & `4.0e-3 -> 5e-4 -> 1.25e-5` schedule):**
       - All 2D block matrices grouped by shape into 7 batched 3D Newton-Schulz MXU GEMMs (`match_rms_adamw`,
         `wd_muon=0.1`, `momentum=0.95`, `nesterov=True`); AdamW (`betas=(0.95, 0.99)`, `wd=0.01`) on embs/1D/scales;
         zero gradient clipping!
  6. **Exact Per-Row Fisher Mixed-Precision (`qmax in {1,3,7,15,31}`) + `c1_rate_v2` Soft Pooled Rate QAT
     + `lr=1e-7` FP32 Activation Polish + Honest 6-Pool Container Auditor!**
"""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import flax.linen as nn
from flax.core import lift as _flax_lift
from flax.linen import transforms as _flax_transforms
import jax
import jax.numpy as jnp
import numpy as np
import optax

from kda_diag_tpu_v10 import (
    causal_conv1d_silu_doc,
    fused_rmsnorm_gated_sigmoid,
    kda_diag_chunk64_xla,
)
from pallas_kda_diag_v10 import (
    build_v10_doc_meta,
    can_use_pallas_diag_kda,
    kda_diag_pallas_v10,
)

# Exact constants matching `cmix-neif-2.0`
_SOFTPLUS_INV_1 = 0.5413248546129181
_RMS_EPS = 1e-6
_X0ROW_ID = 264         # 256 real bytes + 8 sentinels -> edge sentinel 264
_N_MATCH_ROWS = 257     # 0..255 real match bytes + 256 = no match
_N_LEN_CLASSES = 16     # 0..15 bytes match length class

# Shared 16-level Full-256 PPMd u4 relative log-prob grid (exact match to `extract_ppmd_byte_v91.cpp`!)
_U_GRID16 = np.arange(16, dtype=np.float32) / 15.0
_GRID16_NP = (-11.0 * (0.65 * _U_GRID16 * _U_GRID16 + 0.35 * _U_GRID16)).astype(np.float32)
_POLY_A_F32 = float(-11.0 * 0.65 / (15.0 * 15.0))
_POLY_B_F32 = float(-11.0 * 0.35 / 15.0)


def compat_nn_remat(target_cls: Any) -> Any:
    """JAX 0.11.2 / 0.12.1 + Flax 0.12.x compatible module remat (NEVER forwards deprecated `concrete=`)!"""
    def _lift_ckpt(fn, variables=True, rngs=True, prevent_cse=False, static_argnums=(), policy=None):
        def inner(scope_fn, repack_fn, variable_groups, rng_groups, *args, **kwargs):
            static_argnums_ = tuple(i + 2 for i in static_argnums) if isinstance(static_argnums, tuple) else (static_argnums + 2,)

            @functools.partial(
                jax.checkpoint,
                static_argnums=static_argnums_,
                prevent_cse=prevent_cse,
                policy=policy,
            )
            @functools.wraps(fn)
            def rematted(vg, rg, *a, **kw):
                scope = scope_fn(vg, rg)
                y = fn(scope, *a, **kw)
                return y, repack_fn(scope)

            return rematted(variable_groups, rng_groups, *args, **kwargs)

        return _flax_lift.pack(
            inner,
            (variables,),
            (variables,),
            (rngs,),
            name="remat",
            enable_kwargs=True,
        )

    return _flax_transforms.lift_transform(_lift_ckpt, target_cls)


def unpack_ppmd_u4_to_probs_and_clp(
    pu4: jnp.ndarray,
    prior_dtype: jnp.dtype = jnp.bfloat16,
    prior_logprob_cap: float = -12.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Zero-gather TPU-VPU unpack of `[B, T, 128]` uint8 split-half `u4` PPMd priors into:
      - `probs`:       `[B, T, 256]` in `prior_dtype` (exact normalized probabilities for `prior_embedding`!)
      - `centered_lp`: `[B, T, 256]` in `float32` (exact `center(clamp(log(probs), min=-12.0))` for logit mixing!)
    Note: all-zero `0x00` rows (used for inserted prompt rows) unpack to `rel_lp = 0` -> exact uniform `1/256`
    and `centered_lp = 0.0`!"""
    q_lo = jnp.bitwise_and(pu4, jnp.uint8(0x0F)).astype(jnp.float32)
    q_hi = jnp.right_shift(pu4, jnp.uint8(4)).astype(jnp.float32)
    q256 = jnp.concatenate([q_lo, q_hi], axis=-1)  # [B, T, 256]
    # Exact 2-FMA quadratic evaluation (zero LUT gather on TPU VPU!)
    rel_lp = (q256 * _POLY_A_F32 + _POLY_B_F32) * q256  # in [-11.0, 0.0]
    log_z = jax.scipy.special.logsumexp(rel_lp, axis=-1, keepdims=True)
    log_p = rel_lp - log_z
    probs = jnp.exp(log_p).astype(prior_dtype)
    clamped = jnp.maximum(log_p, float(prior_logprob_cap))
    centered_lp = clamped - jnp.mean(clamped, axis=-1, keepdims=True)
    return jax.lax.stop_gradient(probs), jax.lax.stop_gradient(centered_lp)


# ============================================================================
# 1. Exact Config & Presets (`v10_16L_D192` == exact `cmix-neif-2.0`!)
# ============================================================================

@dataclass(frozen=True)
class SolomonV10Config:
    vocab_size: int = 256
    n_sentinel: int = 8
    x_last: int = 2
    d_slot: int = 16
    use_last: bool = True
    use_match: bool = True

    d_model: int = 192
    d_mlp: int = 1024
    n_heads: int = 3
    d_head: int = 64
    n_layers: int = 16
    swa_every: int = 4          # 3:1 hybrid -> 12 KDA + 4 SWA at layers 3, 7, 11, 15
    swa_window: int = 2048
    swa_cache_len: int = 1024   # Streaming KV cache length for cross-window long articles (0 = window-local)
    rope_base: float = 10000.0
    attnres_block: int = 2      # Exact Block-2 replace-mode AttnRes (33 reads!)

    logit_softcap: float = 15.0
    prior_logprob_cap: float = -12.0
    use_prior_emb: bool = True
    use_prior_logit_mix: bool = True
    use_value_emb: bool = True

    # TPU v5e-1 Execution & Speed Controls
    dtype_str: str = "bfloat16"       # "bfloat16" (MAIN & QAT) | "float32" (FP32 polish!)
    remat_mode: str = "none"          # "none" (FASTEST BF16!) | "attn_only" | "full" (QAT/FP32)
    attn_impl: str = "auto"           # "auto" | "splash" | "dense"
    splash_block_size: int = 256
    splash_bkv_compute: int = 256
    splash_fused_bwd: bool = True
    splash_pad_head_128: bool = True  # Pad d_head=64->128 inside SplashAttention for 100% Mosaic alignment!
    kda_impl: str = "auto"            # "auto" (Pallas VMEM on TPU BF16) | "pallas" | "xla"
    kda_remat_scan: bool = False

    # Exact `cmix-neif-2.0` QAT / Mixed-Precision Controls
    quant_enabled: bool = False       # False in BF16; True in QAT & FP32 polish!
    default_qmax: int = 7             # Uniform INT4 (15 buckets, -7..7) unless overridden by Fisher `qmax_map`!
    act_q_enabled: bool = True        # INT8 activation quantization (256 buckets, -128..127) when quant_enabled!
    qkv_q_enabled: bool = True        # INT8 Q/K/V quantization in SWA when quant_enabled!

    @property
    def dtype(self) -> jnp.dtype:
        return jnp.float32 if self.dtype_str == "float32" else jnp.bfloat16

    @property
    def v_plus(self) -> int:
        return self.vocab_size + self.n_sentinel

    @property
    def v_last(self) -> int:
        return self.v_plus + 1  # +1 for X0ROW_ID

    def is_swa_layer(self, idx: int) -> bool:
        return ((idx + 1) % self.swa_every == 0) or (idx == self.n_layers - 1)


def make_v10_preset(preset: str, **overrides) -> SolomonV10Config:
    presets: Dict[str, Dict[str, Any]] = {
        # Exact `cmix-neif-beehive` / `cmix-neif-2.0` geometry: 9,327,836 params!
        "v10_16L_D192": dict(
            d_model=192, d_mlp=1024, n_heads=3, d_head=64, n_layers=16,
            swa_every=4, swa_window=2048, swa_cache_len=1024, attnres_block=2,
        ),
        # TPU 128-aligned wider sibling: 4x64 heads, d=256 (~13.4M params) for roofline sweep!
        "v10_16L_D256": dict(
            d_model=256, d_mlp=1024, n_heads=4, d_head=64, n_layers=16,
            swa_every=4, swa_window=2048, swa_cache_len=1024, attnres_block=2,
        ),
        # Compact 12L variant for rapid ablation
        "v10_12L_D192": dict(
            d_model=192, d_mlp=1024, n_heads=3, d_head=64, n_layers=12,
            swa_every=4, swa_window=2048, swa_cache_len=1024, attnres_block=2,
        ),
        # Fast CPU smoke test preset
        "v10_tiny_smoke": dict(
            d_model=64, d_mlp=128, n_heads=2, d_head=32, n_layers=4,
            swa_every=4, swa_window=128, swa_cache_len=64, attnres_block=2,
            attn_impl="dense", splash_pad_head_128=False,
        ),
    }
    if preset not in presets:
        raise ValueError(f"Unknown v10 preset '{preset}'. Choices: {sorted(presets.keys())}")
    kw = dict(presets[preset])
    kw.update(overrides)
    return SolomonV10Config(**kw)


# ============================================================================
# 2. Exact Initializers, Functional Unit RMSNorm, & Per-Row/INT8 Quantizers
# ============================================================================

def kaiming_uniform_init(fan_in: int) -> Callable:
    """Exact PyTorch `kaiming_uniform_(w, a=0)` -> Uniform(-sqrt(6 / fan_in), +sqrt(6 / fan_in))."""
    bound = math.sqrt(6.0 / max(1, int(fan_in)))
    def _init(key, shape, dtype=jnp.float32):
        return jax.random.uniform(key, shape, dtype=dtype, minval=-bound, maxval=bound)
    return _init


def unit_rms_norm(x: jnp.ndarray, eps: float = _RMS_EPS) -> jnp.ndarray:
    """Exact functional parameter-free `torch.nn.functional.rms_norm(x)` (`eps=1e-6`, NO learned gain!)."""
    xf = x.astype(jnp.float32)
    return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype)


def _ste_bf16_scale(s: jnp.ndarray) -> jnp.ndarray:
    """Straight-through BF16 rounding of a learned FP32 scale (matches `scale_dtype=bfloat16` in cmix-neif-2.0!)."""
    s_safe = jnp.maximum(jnp.abs(s), 1e-12)
    s_bf = s_safe.astype(jnp.bfloat16).astype(jnp.float32)
    return s_safe + jax.lax.stop_gradient(s_bf - s_safe)


def ste_quant_weight_per_ch(
    w: jnp.ndarray,            # [d_in, d_out] or [n_rows, d_out] fp32
    scale: jnp.ndarray,        # [1, d_out] (linear) or [n_rows, 1] (embedding) fp32
    qmax: jnp.ndarray | float, # scalar or broadcastable [1, d_out] / [n_rows, 1]
) -> jnp.ndarray:
    """Exact `cmix-neif-2.0` symmetric odd-bucket weight fake-quantizer (`-qmax .. +qmax`, BF16 scale, FP32 STE)."""
    s = _ste_bf16_scale(scale)
    x = w / s
    q_hard = jnp.clip(jnp.round(x), -qmax, qmax)
    # Exact STE: forward = q_hard * s, d/dw = 1 inside [-qmax, qmax], 0 outside; exact LSQ-style d/ds!
    in_range = (x >= -qmax) & (x <= qmax)
    q_ste = jnp.where(in_range, x + jax.lax.stop_gradient(q_hard - x), jax.lax.stop_gradient(q_hard))
    return q_ste * s


def ste_quant_act_int8(x: jnp.ndarray, a_scale: jnp.ndarray) -> jnp.ndarray:
    """Exact `cmix-neif-2.0` INT8 activation quantizer (256 buckets `-128..127`, BF16 learned scalar scale)."""
    dt = x.dtype
    s = _ste_bf16_scale(a_scale)
    xf = x.astype(jnp.float32) / s
    q_hard = jnp.clip(jnp.round(xf), -128.0, 127.0)
    in_range = (xf >= -128.0) & (xf <= 127.0)
    q_ste = jnp.where(in_range, xf + jax.lax.stop_gradient(q_hard - xf), jax.lax.stop_gradient(q_hard))
    return (q_ste * s).astype(dt)


def _resolve_qmax(
    qmax_map: Optional[Mapping[str, Any]],
    path_key: str,
    n_ch: int,
    default_qmax: int,
    axis_shape: Tuple[int, ...],
) -> jnp.ndarray | float:
    if qmax_map is not None and path_key in qmax_map:
        arr = jnp.asarray(qmax_map[path_key], dtype=jnp.float32)
        if arr.size == n_ch:
            return arr.reshape(axis_shape)
    return float(default_qmax)


class QLinearV10(nn.Module):
    """Exact `CastedLinear` with optional per-output-channel mixed-qmax weight QAT + INT8 activation QAT."""
    features: int
    cfg: SolomonV10Config
    init_kind: str = "kaiming_uniform"  # "kaiming_uniform" | "normal" | "zero"
    quantize: bool = True
    quant_act: bool = True
    q_key: str = ""

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        qmax_map: Optional[Mapping[str, Any]] = None,
    ) -> jnp.ndarray:
        in_dim = x.shape[-1]
        dt = self.cfg.dtype
        if self.init_kind == "zero":
            init_fn = nn.initializers.zeros
        elif self.init_kind == "normal":
            init_fn = nn.initializers.normal(stddev=1.0)
        else:
            init_fn = kaiming_uniform_init(in_dim)

        w = self.param("kernel", init_fn, (in_dim, self.features), jnp.float32)

        if self.cfg.quant_enabled and self.quantize:
            if self.quant_act and self.cfg.act_q_enabled:
                a_sc = self.param("a_scale", nn.initializers.constant(0.05), (1,), jnp.float32)
                x = ste_quant_act_int8(x, a_sc)
            w_sc = self.param(
                "w_scale",
                nn.initializers.constant(math.sqrt(6.0 / max(1, in_dim)) / max(1, self.cfg.default_qmax)),
                (self.features,),
                jnp.float32,
            )
            qm = _resolve_qmax(qmax_map, self.q_key, self.features, self.cfg.default_qmax, (1, self.features))
            w_eff = ste_quant_weight_per_ch(w, w_sc[None, :], qm)
        else:
            w_eff = w

        out = jnp.matmul(x.astype(dt), w_eff.astype(dt), preferred_element_type=jnp.float32)
        return out.astype(dt)


class QEmbeddingV10(nn.Module):
    """Exact `CastedEmbedding` with optional per-row mixed-qmax weight QAT."""
    num_embeddings: int
    features: int
    cfg: SolomonV10Config
    init_kind: str = "normal"
    quantize: bool = True
    q_key: str = ""

    @nn.compact
    def __call__(
        self,
        ids: jnp.ndarray,
        qmax_map: Optional[Mapping[str, Any]] = None,
    ) -> jnp.ndarray:
        init_fn = nn.initializers.zeros if self.init_kind == "zero" else nn.initializers.normal(stddev=1.0)
        w = self.param("weight", init_fn, (self.num_embeddings, self.features), jnp.float32)
        if self.cfg.quant_enabled and self.quantize:
            w_sc = self.param(
                "w_scale",
                nn.initializers.constant(3.0 / max(1, self.cfg.default_qmax)),
                (self.num_embeddings,),
                jnp.float32,
            )
            qm = _resolve_qmax(qmax_map, self.q_key, self.num_embeddings, self.cfg.default_qmax, (self.num_embeddings, 1))
            w_eff = ste_quant_weight_per_ch(w, w_sc[:, None], qm)
        else:
            w_eff = w
        return w_eff.astype(self.cfg.dtype)[ids]


# ============================================================================
# 3. Exact `ZPaketEmbedding` (Token + X=2 Predecessor + Causal Match Channel!)
# ============================================================================

class ZPaketEmbeddingV10(nn.Module):
    """100% faithful to `cmix-neif-2.0/training/tf/tree_overlay/zctx/zpmodel.py`:
        x_tok = E_tok[tok] + last_proj([E_last(prev1), E_last(prev2)]) + match_proj([E_match(mb), E_match(257+ml)])
    Both projections are zero-initialized so step 0 is identically the clean token embedding!"""
    cfg: SolomonV10Config

    @nn.compact
    def __call__(
        self,
        tok_in: jnp.ndarray,                      # [B, T] int32 in [0..263]
        prev1: Optional[jnp.ndarray] = None,      # [B, T] int32 in [0..264]
        prev2: Optional[jnp.ndarray] = None,      # [B, T] int32 in [0..264]
        match_byte: Optional[jnp.ndarray] = None, # [B, T] int32 in [0..256]
        match_len: Optional[jnp.ndarray] = None,  # [B, T] int32 in [0..15]
        qmax_map: Optional[Mapping[str, Any]] = None,
    ) -> jnp.ndarray:
        D = self.cfg.d_model
        ds = self.cfg.d_slot
        dt = self.cfg.dtype
        out = QEmbeddingV10(self.cfg.v_plus, D, self.cfg, init_kind="normal", q_key="tok_emb", name="tok_emb")(
            tok_in, qmax_map=qmax_map
        )

        if self.cfg.use_last and prev1 is not None and prev2 is not None:
            v_last = self.cfg.v_last
            ids_last = jnp.stack([prev1, prev2 + v_last], axis=-1)  # [B, T, 2]
            rows_last = QEmbeddingV10(
                self.cfg.x_last * v_last, ds, self.cfg, init_kind="normal", q_key="last_table", name="last_table"
            )(ids_last, qmax_map=qmax_map)
            f_last = rows_last.reshape(tok_in.shape + (self.cfg.x_last * ds,)).astype(dt)
            out = (out.astype(jnp.float32) + QLinearV10(
                D, self.cfg, init_kind="zero", q_key="last_proj", name="last_proj"
            )(f_last, qmax_map=qmax_map).astype(jnp.float32)).astype(dt)

        if self.cfg.use_match and match_byte is not None and match_len is not None:
            ids_m = jnp.stack([match_byte, match_len + _N_MATCH_ROWS], axis=-1)  # [B, T, 2]
            rows_m = QEmbeddingV10(
                _N_MATCH_ROWS + _N_LEN_CLASSES, ds, self.cfg, init_kind="normal", q_key="match_table", name="match_table"
            )(ids_m, qmax_map=qmax_map)
            f_m = rows_m.reshape(tok_in.shape + (2 * ds,)).astype(dt)
            out = (out.astype(jnp.float32) + QLinearV10(
                D, self.cfg, init_kind="zero", q_key="match_proj", name="match_proj"
            )(f_m, qmax_map=qmax_map).astype(jnp.float32)).astype(dt)

        return out


# ============================================================================
# 4. Exact TRUE Per-Channel Diagonal-Decay KDA Layer (`12` of `16` layers!)
# ============================================================================

def _a_log_init(key, shape, dtype=jnp.float32):
    return jnp.log(jax.random.uniform(key, shape, dtype=dtype, minval=1.0, maxval=16.0))


def _dt_bias_init(key, shape, dtype=jnp.float32):
    u = jax.random.uniform(key, shape, dtype=dtype, minval=0.0, maxval=1.0)
    dt = jnp.exp(u * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
    dt = jnp.maximum(dt, 1e-4)
    return dt + jnp.log(-jnp.expm1(-dt))


class TrueKDALayerV10(nn.Module):
    """Exact `cmix-neif-2.0` `KimiLinearAttention` (per-channel diagonal decay + sigmoid norm-gate + doc resets).
    Uses separate `(D, D)` `wq/wk/wv` params so Muon orthogonalizes them identically to PyTorch, while concatenating
    them into ONE `(D, 3*D)` MXU GEMM in forward/backward for peak TPU v5e-1 throughput!"""
    cfg: SolomonV10Config
    layer_idx: int = 0
    return_state: bool = False

    @nn.compact
    def __call__(
        self,
        x_norm: jnp.ndarray,                     # [B, T, D] ALREADY rms_norm(h)
        doc_ids: Optional[jnp.ndarray] = None,   # [B, T] int32
        kda_state: Optional[Tuple[Any, Any, Any]] = None,  # (S [B,H,K,K], conv_state, prev_doc [B])
        qmax_map: Optional[Mapping[str, Any]] = None,
        doc_meta: Optional[jnp.ndarray] = None,
    ):
        B, T, D = x_norm.shape
        H = self.cfg.n_heads
        K = self.cfg.d_head
        dt = self.cfg.dtype
        pfx = f"layer_{self.layer_idx}.kda"

        # Separate (D, D) kernels for exact Muon parity, fused into ONE MXU GEMM!
        wq = self.param("wq", kaiming_uniform_init(D), (D, D), jnp.float32)
        wk = self.param("wk", kaiming_uniform_init(D), (D, D), jnp.float32)
        wv = self.param("wv", kaiming_uniform_init(D), (D, D), jnp.float32)

        if self.cfg.quant_enabled:
            x_q = ste_quant_act_int8(x_norm, self.param("qkv_a_scale", nn.initializers.constant(0.05), (1,), jnp.float32)) if self.cfg.act_q_enabled else x_norm
            sc_init = nn.initializers.constant(math.sqrt(6.0 / D) / max(1, self.cfg.default_qmax))
            wq_e = ste_quant_weight_per_ch(wq, self.param("wq_scale", sc_init, (D,), jnp.float32)[None, :], _resolve_qmax(qmax_map, f"{pfx}.wq", D, self.cfg.default_qmax, (1, D)))
            wk_e = ste_quant_weight_per_ch(wk, self.param("wk_scale", sc_init, (D,), jnp.float32)[None, :], _resolve_qmax(qmax_map, f"{pfx}.wk", D, self.cfg.default_qmax, (1, D)))
            wv_e = ste_quant_weight_per_ch(wv, self.param("wv_scale", sc_init, (D,), jnp.float32)[None, :], _resolve_qmax(qmax_map, f"{pfx}.wv", D, self.cfg.default_qmax, (1, D)))
        else:
            x_q, wq_e, wk_e, wv_e = x_norm, wq, wk, wv

        w_qkv = jnp.concatenate([wq_e, wk_e, wv_e], axis=1).astype(dt)  # [D, 3*D]
        qkv = jnp.matmul(x_q.astype(dt), w_qkv, preferred_element_type=jnp.float32).astype(dt)

        # Separate (D, 4) conv weights for exact Muon parity, fused into ONE causal_conv1d_silu_doc pass!
        cw_q = self.param("conv4_q", kaiming_uniform_init(4), (D, 4), jnp.float32)
        cw_k = self.param("conv4_k", kaiming_uniform_init(4), (D, 4), jnp.float32)
        cw_v = self.param("conv4_v", kaiming_uniform_init(4), (D, 4), jnp.float32)
        cw_all = jnp.concatenate([cw_q, cw_k, cw_v], axis=0)  # [3*D, 4]

        S_in = None if kda_state is None else kda_state[0]
        conv_in = None if kda_state is None else kda_state[1]
        prev_doc = None if kda_state is None else kda_state[2]

        c_out = causal_conv1d_silu_doc(qkv, cw_all, doc_ids=doc_ids, conv_state=conv_in, return_state=self.return_state)
        if self.return_state:
            qkv_act, new_conv = c_out
        else:
            qkv_act, new_conv = c_out, None

        q = qkv_act[..., :D].reshape(B, T, H, K)
        k = qkv_act[..., D : 2 * D].reshape(B, T, H, K)
        v = qkv_act[..., 2 * D :].reshape(B, T, H, K)

        # Exact LowRank(D -> K -> D) per-channel forget gate + LowRank(D -> K -> D) output gate + beta_proj
        g_hid = QLinearV10(K, self.cfg, q_key=f"{pfx}.g_down", name="g_down")(x_norm, qmax_map=qmax_map)
        g_raw = QLinearV10(D, self.cfg, q_key=f"{pfx}.g_up", name="g_up")(g_hid, qmax_map=qmax_map).reshape(B, T, H, K)

        og_hid = QLinearV10(K, self.cfg, q_key=f"{pfx}.og_down", name="og_down")(x_norm, qmax_map=qmax_map)
        o_gate = QLinearV10(D, self.cfg, q_key=f"{pfx}.og_up", name="og_up")(og_hid, qmax_map=qmax_map).reshape(B, T, H, K)

        # beta_projection is NOT quantized in cmix-neif-2.0 (`kimi_linear_beta_projection_quantization=None`)
        beta = jax.nn.sigmoid(
            QLinearV10(H, self.cfg, quantize=False, name="beta_proj")(x_norm).astype(jnp.float32)
        )

        # Exact FP32 per-head A_log and per-channel dt_bias (AdamW 1D params!)
        A_log = self.param("A_log", _a_log_init, (H,), jnp.float32)
        dt_bias = self.param("dt_bias", _dt_bias_init, (H * K,), jnp.float32)

        use_pallas = (
            self.cfg.kda_impl in ("auto", "pallas")
            and self.cfg.dtype_str == "bfloat16"
            and os.environ.get("V10_DISABLE_PALLAS_KDA", "0") != "1"
            and can_use_pallas_diag_kda(T, K, K)
            and (jax.default_backend() == "tpu" or self.cfg.kda_impl == "pallas")
        )
        if use_pallas:
            o_h, S_out = kda_diag_pallas_v10(
                q=q, k=k, v=v, g_raw=g_raw, beta=beta, A_log=A_log, dt_bias=dt_bias,
                doc_ids=doc_ids, S_init=S_in, prev_doc_id=prev_doc, doc_meta=doc_meta,
                force_interpret=(jax.default_backend() != "tpu"),
            )
        else:
            o_h, S_out = kda_diag_chunk64_xla(
                q=q, k=k, v=v, g_raw=g_raw, beta=beta, A_log=A_log, dt_bias=dt_bias,
                doc_ids=doc_ids, S_init=S_in, prev_doc_id=prev_doc,
                matmul_dtype=dt, remat_scan=self.cfg.kda_remat_scan,
            )

        # Exact FusedRMSNormGated(K, activation="sigmoid", eps=1e-5)
        norm_o = self.param("norm_o", nn.initializers.ones, (K,), jnp.float32)
        o_gated = fused_rmsnorm_gated_sigmoid(o_h, o_gate, norm_o, out_dtype=dt).reshape(B, T, D)
        out = QLinearV10(D, self.cfg, q_key=f"{pfx}.wo", name="wo")(o_gated, qmax_map=qmax_map)

        if self.return_state:
            last_doc = doc_ids[:, -1] if doc_ids is not None else jnp.zeros((B,), dtype=jnp.int32)
            return out, (S_out, new_conv, last_doc)
        return out


# ============================================================================
# 5. Exact 4-Layer MQA SWA with `SegmentIds(doc_id)`, Per-Article RoPE & VE!
# ============================================================================

_SPLASH_MQA_V10_CACHE: Dict[Tuple[int, int, int, int, int, int, bool, bool], Any] = {}


def _get_splash_mqa_v10(
    q_len: int,
    kv_len: int,
    window: int,
    n_q_heads: int,
    block_size: int,
    bkv_compute: int,
    fused_bwd: bool,
    interpret: bool,
):
    key = (q_len, kv_len, window, n_q_heads, block_size, bkv_compute, fused_bwd, interpret)
    if key in _SPLASH_MQA_V10_CACHE:
        return _SPLASH_MQA_V10_CACHE[key]
    from jax.experimental.pallas.ops.tpu import splash_attention as sa

    offset = kv_len - q_len
    mask = sa.MultiHeadMask([sa.LocalMask((q_len, kv_len), window_size=(window - 1, 0), offset=offset) for _ in range(n_q_heads)])
    bq = min(block_size, q_len)
    bkv = min(block_size, kv_len)
    bkvc = min(bkv_compute, bkv)
    if fused_bwd:
        bs = sa.BlockSizes(
            block_q=bq,
            block_kv=bkv,
            block_kv_compute=bkvc,
            block_q_dkv=bq,
            block_kv_dkv=bkv,
            block_kv_dkv_compute=bkvc,
            use_fused_bwd_kernel=True,
        )
    else:
        bs = sa.BlockSizes(
            block_q=bq,
            block_kv=bkv,
            block_kv_compute=bkvc,
            block_q_dkv=bq,
            block_kv_dkv=bkv,
            block_kv_dkv_compute=bkvc,
            block_q_dq=bq,
            block_kv_dq=bkv,
            use_fused_bwd_kernel=False,
        )
    with jax.ensure_compile_time_eval():
        kern = sa.make_splash_mqa_single_device(mask, block_sizes=bs, interpret=interpret)
    _SPLASH_MQA_V10_CACHE[key] = kern
    return kern


def _apply_rope_neox(
    x: jnp.ndarray,            # [B, T, H, K] or [B, T, K]
    pos_in_doc: jnp.ndarray,   # [B, T] int32
    rope_base: float,
    dtype: jnp.dtype,
) -> jnp.ndarray:
    """Contiguous half-split NeoX per-article RoPE (orthogonal permutation of interleaved RoPE, zero stride-2 shuffles!)."""
    K = x.shape[-1]
    half = K // 2
    inv_freq = 1.0 / (rope_base ** jnp.linspace(0.0, 1.0, half, dtype=jnp.float32))
    angles = pos_in_doc.astype(jnp.float32)[..., None] * inv_freq[None, None, :]  # [B, T, K/2]
    cos = jnp.cos(angles).astype(dtype)
    sin = jnp.sin(angles).astype(dtype)
    if x.ndim == 4:
        cos = cos[:, :, None, :]
        sin = sin[:, :, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    y0 = x0 * cos + x1 * sin
    y1 = x1 * cos - x0 * sin
    return jnp.concatenate([y0, y1], axis=-1)


class CausalSWAMQAV10(nn.Module):
    """Exact `cmix-neif-2.0` SWA MQA (`n_q=3, n_kv=1, d_head=64, W=2048`):
      - Functional `QK-Norm` (NO learned gain)
      - Dedicated per-SWA-layer `value_embeddings [V, 64]` with `ve_sentinel="clamp"` & `[0.5, 0.5]` scalar mix
      - Exact per-article `pos_in_doc` RoPE + hardware `SegmentIds(doc_id)` in TPU SplashAttention!"""
    cfg: SolomonV10Config
    layer_idx: int = 3
    return_state: bool = False

    @nn.compact
    def __call__(
        self,
        x_norm: jnp.ndarray,                      # [B, T, D] ALREADY rms_norm(h)
        tok_in: jnp.ndarray,                      # [B, T] int32 (clamped to V-1 for VE!)
        doc_ids: Optional[jnp.ndarray] = None,    # [B, T] int32
        pos_in_doc: Optional[jnp.ndarray] = None, # [B, T] int32
        kv_cache: Optional[Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]] = None,  # (k_prev, v_prev, doc_prev)
        qmax_map: Optional[Mapping[str, Any]] = None,
    ):
        B, T, D = x_norm.shape
        NH = self.cfg.n_heads
        DH = self.cfg.d_head
        V = self.cfg.vocab_size
        dt = self.cfg.dtype
        win = self.cfg.swa_window
        pfx = f"layer_{self.layer_idx}.swa"

        # Separate wq (D,D), wk (D,DH), wv (D,DH) for exact Muon parity, fused into ONE MXU GEMM!
        wq = self.param("wq", kaiming_uniform_init(D), (D, D), jnp.float32)
        wk = self.param("wk", kaiming_uniform_init(D), (D, DH), jnp.float32)
        wv = self.param("wv", kaiming_uniform_init(D), (D, DH), jnp.float32)

        if self.cfg.quant_enabled:
            x_q = ste_quant_act_int8(x_norm, self.param("qkv_a_scale", nn.initializers.constant(0.05), (1,), jnp.float32)) if self.cfg.act_q_enabled else x_norm
            sc_init = nn.initializers.constant(math.sqrt(6.0 / D) / max(1, self.cfg.default_qmax))
            wq_e = ste_quant_weight_per_ch(wq, self.param("wq_scale", sc_init, (D,), jnp.float32)[None, :], _resolve_qmax(qmax_map, f"{pfx}.wq", D, self.cfg.default_qmax, (1, D)))
            wk_e = ste_quant_weight_per_ch(wk, self.param("wk_scale", sc_init, (DH,), jnp.float32)[None, :], _resolve_qmax(qmax_map, f"{pfx}.wk", DH, self.cfg.default_qmax, (1, DH)))
            wv_e = ste_quant_weight_per_ch(wv, self.param("wv_scale", sc_init, (DH,), jnp.float32)[None, :], _resolve_qmax(qmax_map, f"{pfx}.wv", DH, self.cfg.default_qmax, (1, DH)))
        else:
            x_q, wq_e, wk_e, wv_e = x_norm, wq, wk, wv

        w_qkv = jnp.concatenate([wq_e, wk_e, wv_e], axis=1).astype(dt)
        qkv = jnp.matmul(x_q.astype(dt), w_qkv, preferred_element_type=jnp.float32).astype(dt)
        q = qkv[..., :D].reshape(B, T, NH, DH)
        k = qkv[..., D : D + DH]
        v = qkv[..., D + DH :]

        # Dedicated Value Embedding (`ve_sentinel="clamp"` -> sentinel tokens clamp to V-1, exact `cmix-neif-2.0`!)
        if self.cfg.use_value_emb:
            tok_clamped = jnp.minimum(tok_in, V - 1)
            ve = QEmbeddingV10(V, DH, self.cfg, init_kind="normal", q_key=f"{pfx}.ve", name="ve")(
                tok_clamped, qmax_map=qmax_map
            )
            ve_coef = self.param(
                "ve_coef", lambda _k, _s, d=jnp.float32: jnp.asarray([0.5, 0.5], dtype=d), (2,), jnp.float32
            ).astype(dt)
            v = (ve_coef[0] * v.astype(jnp.float32) + ve_coef[1] * ve.astype(jnp.float32)).astype(dt)

        # Exact functional unit QK-Norm (NO learned gain!)
        q = unit_rms_norm(q)
        k = unit_rms_norm(k)

        # Exact per-article RoPE (`pos_in_doc`)
        if pos_in_doc is None:
            pos_q = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32)[None, :], (B, T))
        else:
            pos_q = pos_in_doc.astype(jnp.int32)
        q = _apply_rope_neox(q, pos_q, self.cfg.rope_base, dt)
        k = _apply_rope_neox(k, pos_q, self.cfg.rope_base, dt)

        # Optional INT8 Q/K/V activation quantization in QAT/FP32
        if self.cfg.quant_enabled and self.cfg.qkv_q_enabled:
            q = ste_quant_act_int8(q, self.param("q_a_scale", nn.initializers.constant(0.05), (1,), jnp.float32))
            k = ste_quant_act_int8(k, self.param("k_a_scale", nn.initializers.constant(0.05), (1,), jnp.float32))
            v = ste_quant_act_int8(v, self.param("v_a_scale", nn.initializers.constant(0.05), (1,), jnp.float32))

        d_cur = jnp.zeros((B, T), dtype=jnp.int32) if doc_ids is None else doc_ids.astype(jnp.int32)

        if kv_cache is not None:
            k_prev, v_prev, d_prev = kv_cache
            k_cat = jnp.concatenate([k_prev.astype(dt), k], axis=1)
            v_cat = jnp.concatenate([v_prev.astype(dt), v], axis=1)
            d_kv = jnp.concatenate([d_prev.astype(jnp.int32), d_cur], axis=1)
        else:
            k_cat, v_cat, d_kv = k, v, d_cur

        kv_len = k_cat.shape[1]
        use_splash = (
            self.cfg.attn_impl in ("auto", "splash")
            and (jax.default_backend() == "tpu" or self.cfg.attn_impl == "splash")
            and (T % 128 == 0)
            and (kv_len % 128 == 0)
            and (dt in (jnp.bfloat16, jnp.float32))
        )

        scale_q = jnp.asarray(DH ** -0.5, dtype=dt)
        if use_splash:
            from jax.experimental.pallas.ops.tpu import splash_attention as sa

            kern = _get_splash_mqa_v10(
                T, kv_len, win, NH,
                self.cfg.splash_block_size, self.cfg.splash_bkv_compute,
                self.cfg.splash_fused_bwd, interpret=(jax.default_backend() == "cpu"),
            )
            qh = jnp.transpose(q, (0, 2, 1, 3)) * scale_q  # [B, NH, T, DH]
            pad_d = (128 - (DH % 128)) % 128 if self.cfg.splash_pad_head_128 else 0
            if pad_d > 0:
                qh_in = jnp.pad(qh, ((0, 0), (0, 0), (0, 0), (0, pad_d)))
                k_in = jnp.pad(k_cat, ((0, 0), (0, 0), (0, pad_d)))
                v_in = jnp.pad(v_cat, ((0, 0), (0, 0), (0, pad_d)))
            else:
                qh_in, k_in, v_in = qh, k_cat, v_cat

            seg = sa.SegmentIds(q=d_cur, kv=d_kv)
            out_h = jax.vmap(kern)(qh_in, k_in, v_in, seg)
            if pad_d > 0:
                out_h = out_h[..., :DH]
            out = jnp.transpose(out_h, (0, 2, 1, 3)).reshape(B, T, D)
        else:
            # Exact FP32-score dense SWA fallback (CPU unit tests & FP32 polish!)
            offset = kv_len - T
            q_idx = jnp.arange(T, dtype=jnp.int32)[:, None] + offset
            k_idx = jnp.arange(kv_len, dtype=jnp.int32)[None, :]
            dist = q_idx - k_idx
            win_mask = (dist >= 0) & (dist < win)                        # [T, kv_len]
            doc_mask = (d_cur[:, :, None] == d_kv[:, None, :])           # [B, T, kv_len]
            full_mask = win_mask[None, None, :, :] & doc_mask[:, None, :, :]
            scores = jnp.einsum("bthd,bsd->bhts", q.astype(dt), k_cat.astype(dt), preferred_element_type=jnp.float32) * (DH ** -0.5)
            scores = jnp.where(full_mask, scores, -1e9)
            probs = jax.nn.softmax(scores, axis=-1).astype(dt)
            out = jnp.einsum("bhts,bsd->bthd", probs, v_cat.astype(dt), preferred_element_type=jnp.float32).reshape(B, T, D).astype(dt)

        proj = QLinearV10(D, self.cfg, q_key=f"{pfx}.wo", name="wo")(out, qmax_map=qmax_map)

        if self.return_state:
            w_c = self.cfg.swa_cache_len
            if w_c <= 0:
                return proj, None
            if kv_len >= w_c:
                return proj, (k_cat[:, -w_c:, :], v_cat[:, -w_c:, :], d_kv[:, -w_c:])
            pad_l = w_c - kv_len
            new_k = jnp.concatenate([jnp.zeros((B, pad_l, DH), dtype=dt), k_cat], axis=1)
            new_v = jnp.concatenate([jnp.zeros((B, pad_l, DH), dtype=dt), v_cat], axis=1)
            new_d = jnp.concatenate([jnp.full((B, pad_l), -1, dtype=jnp.int32), d_kv], axis=1)
            return proj, (new_k, new_v, new_d)
        return proj


# ============================================================================
# 6. Exact ReLU^2 MLP & Cached Replace-Mode Block-2 Attention Residuals!
# ============================================================================

class ReluSquaredMLPV10(nn.Module):
    cfg: SolomonV10Config
    layer_idx: int = 0

    @nn.compact
    def __call__(self, x_norm: jnp.ndarray, qmax_map: Optional[Mapping[str, Any]] = None) -> jnp.ndarray:
        pfx = f"layer_{self.layer_idx}.mlp"
        h = QLinearV10(self.cfg.d_mlp, self.cfg, q_key=f"{pfx}.up", name="up")(x_norm, qmax_map=qmax_map)
        h = jnp.square(jax.nn.relu(h))
        return QLinearV10(self.cfg.d_model, self.cfg, q_key=f"{pfx}.down", name="down")(h, qmax_map=qmax_map)


def _inv_rms_f32(v: jnp.ndarray) -> jnp.ndarray:
    xf = v.astype(jnp.float32)
    return jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1) + _RMS_EPS)  # [B, T] fp32


def _attnres_read_cached(
    v_stack: jnp.ndarray,             # [K, B, T, D] completed block summaries (UNNORMALIZED!)
    r_stack: jnp.ndarray,             # [K, B, T] cached 1/rms(v_i) fp32
    partial: Optional[jnp.ndarray],   # [B, T, D] current block running partial sum (or None)
    w_query: jnp.ndarray,             # [D] fp32 zero-init query
) -> jnp.ndarray:
    """Exact `cmix-neif-2.0` (`arch.py:71-80`) `BlockStack.mix`:
      - Keys normalized (`(v_i @ w) * inv_rms(v_i)`), NO `1/sqrt(D)`, NO bias!
      - Values summed UNNORMALIZED!"""
    dt = v_stack.dtype
    wd = w_query.astype(dt)
    lb = jnp.einsum("kbtd,d->kbt", v_stack, wd, preferred_element_type=jnp.float32) * r_stack  # [K, B, T]
    if partial is not None:
        lp = jnp.einsum("btd,d->bt", partial, wd, preferred_element_type=jnp.float32) * _inv_rms_f32(partial)
        logits = jnp.concatenate([lb, lp[None, :, :]], axis=0)  # [K+1, B, T]
        p = jax.nn.softmax(logits, axis=0).astype(dt)
        out = jnp.einsum("kbt,kbtd->btd", p[:-1], v_stack, preferred_element_type=jnp.float32)
        out = out + (p[-1][..., None].astype(jnp.float32) * partial.astype(jnp.float32))
        return out.astype(dt)
    p = jax.nn.softmax(lb, axis=0).astype(dt)
    return jnp.einsum("kbt,kbtd->btd", p, v_stack, preferred_element_type=jnp.float32).astype(dt)


def _attnres_read_list(
    done_blocks: List[jnp.ndarray],
    done_inv_rms: List[jnp.ndarray],
    partial: Optional[jnp.ndarray],
    w_query: jnp.ndarray,
) -> jnp.ndarray:
    """Zero-copy exact `cmix-neif-2.0` (`arch.py:175-183`) AttnRes read:
      - ZERO `jnp.concatenate` copies of completed blocks (cuts AttnRes HBM 5x: 45 -> 9 tensors!).
      - Keys normalized (`(v_i @ w) * inv_rms(v_i)`), values summed UNNORMALIZED!"""
    dt = done_blocks[0].dtype
    wd = w_query.astype(dt)
    sources = list(done_blocks)
    logits = [
        jnp.einsum("btd,d->bt", v, wd, preferred_element_type=jnp.float32) * r
        for v, r in zip(done_blocks, done_inv_rms)
    ]
    if partial is not None:
        sources.append(partial)
        logits.append(jnp.einsum("btd,d->bt", partial, wd, preferred_element_type=jnp.float32) * _inv_rms_f32(partial))
    p = jax.nn.softmax(jnp.stack(logits, axis=0), axis=0)  # [K, B, T] fp32
    out = p[0][..., None] * sources[0].astype(jnp.float32)
    for i in range(1, len(sources)):
        out = out + p[i][..., None] * sources[i].astype(jnp.float32)
    return out.astype(dt)


# ============================================================================
# 7. Full `SolomonV10Model` (Exact 9,327,836 Params on `v10_16L_D192`!)
# ============================================================================

class SolomonV10Model(nn.Module):
    cfg: SolomonV10Config

    @nn.compact
    def __call__(
        self,
        tok_in: jnp.ndarray,                       # [B, T] int32 in [0..263]
        pu4: jnp.ndarray,                          # [B, T, 128] uint8 split-half PPMd O25 u4 priors
        prev1: Optional[jnp.ndarray] = None,       # [B, T] int32 in [0..264]
        prev2: Optional[jnp.ndarray] = None,       # [B, T] int32 in [0..264]
        match_byte: Optional[jnp.ndarray] = None,  # [B, T] int32 in [0..256]
        match_len: Optional[jnp.ndarray] = None,   # [B, T] int32 in [0..15]
        doc_ids: Optional[jnp.ndarray] = None,     # [B, T] int32
        pos_in_doc: Optional[jnp.ndarray] = None,  # [B, T] int32
        targets: Optional[jnp.ndarray] = None,     # [B, T] int32 in [0..255]
        loss_mask: Optional[jnp.ndarray] = None,   # [B, T] float32/bool (1=scored real byte, 0=prompt)
        stream_state: Optional[Tuple[Any, ...]] = None,
        return_state: bool = False,
        return_logits: bool = False,
        qmax_map: Optional[Mapping[str, Any]] = None,
    ):
        D = self.cfg.d_model
        V = self.cfg.vocab_size
        dt = self.cfg.dtype
        n_layers = self.cfg.n_layers
        blk_sz = self.cfg.attnres_block

        # 1. Zero-Gather Unpack of Causal Full-256 PPMd O25 Priors (`probs` + `centered_lp`)
        priors_dt, centered_lp = unpack_ppmd_u4_to_probs_and_clp(
            pu4, prior_dtype=dt, prior_logprob_cap=self.cfg.prior_logprob_cap
        )

        # 2. Exact `ZPaketEmbedding` + Functional Unit RMSNorm + Prior Embedding!
        x_tok = ZPaketEmbeddingV10(self.cfg, name="embedding")(
            tok_in, prev1=prev1, prev2=prev2, match_byte=match_byte, match_len=match_len, qmax_map=qmax_map
        )
        x0 = unit_rms_norm(x_tok)
        if self.cfg.use_prior_emb:
            x_pri = QLinearV10(D, self.cfg, init_kind="normal", q_key="prior_emb", name="prior_emb")(
                priors_dt, qmax_map=qmax_map
            )
            x0 = (x0.astype(jnp.float32) + unit_rms_norm(x_pri).astype(jnp.float32)).astype(dt)

        # 3. Exact 16-Layer 3:1 Hybrid KDA/SWA Backbone with Zero-Copy Replace-Mode Block-2 AttnRes (33 Reads!)
        done_blocks: List[jnp.ndarray] = [x0]
        done_inv_rms: List[jnp.ndarray] = [_inv_rms_f32(x0)]
        partial: Optional[jnp.ndarray] = None
        new_states: List[Any] = []

        remat_full = (self.cfg.remat_mode == "full")
        remat_attn = (self.cfg.remat_mode in ("attn_only", "full"))

        KDACls = compat_nn_remat(TrueKDALayerV10) if remat_attn else TrueKDALayerV10
        SWACls = compat_nn_remat(CausalSWAMQAV10) if remat_attn else CausalSWAMQAV10
        MLPCls = compat_nn_remat(ReluSquaredMLPV10) if remat_full else ReluSquaredMLPV10

        use_pallas_shared = (
            self.cfg.kda_impl in ("auto", "pallas")
            and self.cfg.dtype_str == "bfloat16"
            and os.environ.get("V10_DISABLE_PALLAS_KDA", "0") != "1"
            and can_use_pallas_diag_kda(tok_in.shape[1], self.cfg.d_head, self.cfg.d_head)
            and (jax.default_backend() == "tpu" or self.cfg.kda_impl == "pallas")
        )
        shared_dmeta = None
        if use_pallas_shared:
            prev_d0 = None
            if stream_state is not None:
                for _i in range(n_layers):
                    if not self.cfg.is_swa_layer(_i):
                        prev_d0 = stream_state[_i][2]
                        break
            shared_dmeta = build_v10_doc_meta(doc_ids, prev_d0, tok_in.shape[0], self.cfg.n_heads, tok_in.shape[1])

        for idx in range(n_layers):
            if blk_sz > 0 and (idx % blk_sz == 0) and (partial is not None):
                done_blocks.append(partial)
                done_inv_rms.append(_inv_rms_f32(partial))
                partial = None

            # Read 1: Mixer (KDA or SWA) AttnRes query (`q_mix`, zero-init!)
            q_mix = self.param(f"layer_{idx}_q_mix", nn.initializers.zeros, (D,), jnp.float32)
            h_mix = _attnres_read_list(done_blocks, done_inv_rms, partial, q_mix)
            h_mix_norm = unit_rms_norm(h_mix)

            l_st = None if stream_state is None else stream_state[idx]
            if self.cfg.is_swa_layer(idx):
                swa_out = SWACls(self.cfg, layer_idx=idx, return_state=return_state, name=f"layer_{idx}_swa")(
                    h_mix_norm, tok_in, doc_ids=doc_ids, pos_in_doc=pos_in_doc,
                    kv_cache=l_st, qmax_map=qmax_map,
                )
                if return_state:
                    out_m, n_st = swa_out
                    new_states.append(n_st)
                else:
                    out_m = swa_out
            else:
                kda_out = KDACls(self.cfg, layer_idx=idx, return_state=return_state, name=f"layer_{idx}_kda")(
                    h_mix_norm, doc_ids=doc_ids, kda_state=l_st, qmax_map=qmax_map, doc_meta=shared_dmeta,
                )
                if return_state:
                    out_m, n_st = kda_out
                    new_states.append(n_st)
                else:
                    out_m = kda_out

            partial = out_m if partial is None else (partial.astype(jnp.float32) + out_m.astype(jnp.float32)).astype(dt)

            # Read 2: MLP AttnRes query (`q_mlp`, zero-init!)
            q_mlp = self.param(f"layer_{idx}_q_mlp", nn.initializers.zeros, (D,), jnp.float32)
            h_mlp = _attnres_read_list(done_blocks, done_inv_rms, partial, q_mlp)
            out_mlp = MLPCls(self.cfg, layer_idx=idx, name=f"layer_{idx}_mlp")(
                unit_rms_norm(h_mlp), qmax_map=qmax_map
            )
            partial = (partial.astype(jnp.float32) + out_mlp.astype(jnp.float32)).astype(dt)

        # Read 33: Final AttnRes query (`q_final`, zero-init!) -> unit RMSNorm!
        q_final = self.param("q_final", nn.initializers.zeros, (D,), jnp.float32)
        h_final = unit_rms_norm(_attnres_read_list(done_blocks, done_inv_rms, partial, q_final))

        # 4. Exact Untied Unembedding (NO bias, softcap=15.0) + Residual Prior Logit Mixing!
        raw_lg = QLinearV10(V, self.cfg, init_kind="kaiming_uniform", q_key="unemb", name="unemb")(
            h_final, qmax_map=qmax_map
        ).astype(jnp.float32)
        cap = float(self.cfg.logit_softcap)
        logits_nn = (cap * jnp.tanh(raw_lg / cap)) if cap > 0.0 else raw_lg

        if self.cfg.use_prior_logit_mix:
            # Exact `logit_mixing_head`: Linear(D -> 1, zero-init, NOT quantized!)
            head_out = QLinearV10(1, self.cfg, init_kind="zero", quantize=False, name="logit_mixing_head")(
                h_final
            ).astype(jnp.float32)
            prior_w = jax.nn.softplus(head_out + _SOFTPLUS_INV_1)  # == 1.000000 at step 0!
            logits_final = logits_nn + prior_w * centered_lp
        else:
            logits_final = logits_nn

        if targets is not None:
            log_probs = jax.nn.log_softmax(logits_final, axis=-1)
            tgt_lp = jnp.take_along_axis(log_probs, targets[..., None].astype(jnp.int32), axis=-1)[..., 0]
            nll_bits = -tgt_lp / math.log(2.0)  # [B, T]
            if loss_mask is not None:
                m = loss_mask.astype(jnp.float32)
                loss_bpb = jnp.sum(nll_bits * m) / jnp.maximum(jnp.sum(m), 1.0)
            else:
                loss_bpb = jnp.mean(nll_bits)
            if return_state:
                return loss_bpb, tuple(new_states)
            return loss_bpb

        if return_logits:
            return (logits_final, tuple(new_states)) if return_state else logits_final

        log_p_out = jax.nn.log_softmax(logits_final, axis=-1)
        return (log_p_out, tuple(new_states)) if return_state else log_p_out


def init_stream_state_v10(cfg: SolomonV10Config, batch_size: int) -> Tuple[Any, ...]:
    """Allocate exact per-layer streaming state with `-1` initial `doc_id` (clean reset on byte 0!)."""
    states = []
    for idx in range(cfg.n_layers):
        if cfg.is_swa_layer(idx):
            w_c = cfg.swa_cache_len
            if w_c <= 0:
                states.append(None)
            else:
                states.append((
                    jnp.zeros((batch_size, w_c, cfg.d_head), dtype=cfg.dtype),
                    jnp.zeros((batch_size, w_c, cfg.d_head), dtype=cfg.dtype),
                    jnp.full((batch_size, w_c), -1, dtype=jnp.int32),
                ))
        else:
            S_st = jnp.zeros((batch_size, cfg.n_heads, cfg.d_head, cfg.d_head), dtype=jnp.float32)
            conv_st = (
                jnp.zeros((batch_size, 3, 3 * cfg.d_model), dtype=cfg.dtype),
                jnp.full((batch_size, 3), -1, dtype=jnp.int32),
            )
            prev_doc = jnp.full((batch_size,), -1, dtype=jnp.int32)
            states.append((S_st, conv_st, prev_doc))
    return tuple(states)


def count_params_v10(params: Any) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))


# ============================================================================
# 8. Exact Shape-Batched FastMuon + AdamW (`cmix-neif-2.0` Verbatim!)
# ============================================================================

def _newton_schulz_batched(
    X_stack: jnp.ndarray,  # [G, R, C] fp32
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> jnp.ndarray:
    """Exact PyTorch `FastMuon` (`fastmuon.py:67-78`) batched 3D Newton-Schulz orthogonalization in BF16."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = X_stack.astype(jnp.bfloat16)
    transposed = int(x.shape[1]) > int(x.shape[2])
    if transposed:
        x = jnp.swapaxes(x, 1, 2)
    nrm = jnp.sqrt(jnp.sum(x.astype(jnp.float32) ** 2, axis=(1, 2), keepdims=True))
    x = (x.astype(jnp.float32) / jnp.maximum(nrm, eps)).astype(jnp.bfloat16)
    for _ in range(ns_steps):
        gm = jnp.einsum("gij,gkj->gik", x, x, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        gm2 = jnp.einsum("gij,gjk->gik", gm, gm, preferred_element_type=jnp.float32)
        gu = (b * gm.astype(jnp.float32) + c * gm2).astype(jnp.bfloat16)
        x = (a * x.astype(jnp.float32) + jnp.einsum("gij,gjk->gik", gu, x, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
    if transposed:
        x = jnp.swapaxes(x, 1, 2)
    return x.astype(jnp.float32)


def batched_fast_muon_transform(
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    wd: float = 0.1,
    adjust_lr_fn: str = "match_rms_adamw",
) -> optax.GradientTransformation:
    """Exact `cmix-neif-2.0` Shape-Batched `FastMuon` (`fastmuon.py`) in JAX:
      - Groups all 2D matrices by exact `(R, C)` shape -> 7 batched 3D MXU GEMMs instead of ~150 tiny ops!
      - Applies exact PyTorch `match_rms_adamw` scaling (`0.2 * sqrt(max(R, C))`) and decoupled `wd` on base `lr`!"""

    def init_fn(params):
        return jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params)

    def update_fn(updates, state, params=None):
        u_leaves, treedef = jax.tree_util.tree_flatten(updates)
        m_leaves, _ = jax.tree_util.tree_flatten(state)
        p_leaves = jax.tree_util.tree_leaves(params) if params is not None else [None] * len(u_leaves)

        # Group indices by exact 2D shape
        groups: Dict[Tuple[int, ...], List[int]] = {}
        for idx, leaf in enumerate(u_leaves):
            if leaf is not None and getattr(leaf, "ndim", 0) == 2:
                groups.setdefault(tuple(leaf.shape), []).append(idx)

        new_m = list(m_leaves)
        new_u = list(u_leaves)

        for shape, idxs in groups.items():
            g_stack = jnp.stack([u_leaves[i].astype(jnp.float32) for i in idxs], axis=0)
            b_stack = jnp.stack([m_leaves[i].astype(jnp.float32) for i in idxs], axis=0)
            # Exact PyTorch `buf.lerp_(grads, 1 - mom)` -> `mom * buf + (1 - mom) * grads`
            b_next = momentum * b_stack + (1.0 - momentum) * g_stack
            # Exact PyTorch `grads.lerp(buf, mom)` if nesterov else `buf`
            upd_in = (1.0 - momentum) * g_stack + momentum * b_next if nesterov else b_next
            ortho = _newton_schulz_batched(upd_in, ns_steps=ns_steps)

            R, C = int(shape[0]), int(shape[1])
            if adjust_lr_fn == "match_rms_adamw":
                adj_scale = 0.2 * math.sqrt(float(max(R, C)))
            else:
                adj_scale = math.sqrt(max(1.0, float(R) / float(C)))
            step_stack = ortho * adj_scale

            if wd > 0.0 and params is not None:
                p_stack = jnp.stack([p_leaves[i].astype(jnp.float32) for i in idxs], axis=0)
                # Note: downstream `optax.scale(-lr)` multiplies BOTH `step_stack` and `wd * p_stack` by `-lr`
                # -> `p <- p - lr * (adj_scale * ortho + wd * p) = p * (1 - lr * wd) - (lr * adj_scale) * ortho`!
                step_stack = step_stack + wd * p_stack

            for k, orig_i in enumerate(idxs):
                new_m[orig_i] = b_next[k]
                new_u[orig_i] = step_stack[k]

        return treedef.unflatten(new_u), treedef.unflatten(new_m)

    return optax.GradientTransformation(init_fn, update_fn)


def label_params_v10(params: Any) -> Any:
    """Exact `cmix-neif-2.0` (`pysrc/optimizer.py:84-116`) Muon vs AdamW parameter split:
      - `muon` : ALL 2D matrices inside `layer_*` blocks (including KDA `wq/wk/wv/wo/g_down/g_up/og_down/og_up/beta_proj/conv4_*`, SWA `wq/wk/wv/wo`, MLP `up/down`)!
      - `adamw`: `embedding`, `prior_emb`, `value_embeddings` (`ve`), `unemb`, `logit_mixing_head`, ALL 1D params (`q_mix/q_mlp/q_final`, `A_log`, `dt_bias`, `norm_o`, `ve_coef`), and ALL QAT scales!"""
    leaves_with_path, treedef = jax.tree_util.tree_flatten_with_path(params)
    labels = []
    for kp, leaf in leaves_with_path:
        parts = [str(k.key if hasattr(k, "key") else k) for k in kp]
        name = parts[-1]
        in_block = any(p.startswith("layer_") for p in parts)
        is_ve = ("ve" in parts) or ("value_embeddings" in parts)
        is_scale = name.endswith("_scale")
        if in_block and (not is_ve) and (not is_scale) and (getattr(leaf, "ndim", 0) == 2):
            labels.append("muon")
        elif is_scale or (getattr(leaf, "ndim", 0) <= 1):
            labels.append("adamw_nowd")
        else:
            labels.append("adamw")
    return treedef.unflatten(labels)


def build_v10_optimizer(
    params: Any,
    lr: float = 5e-4,
    wd_muon: float = 0.1,
    wd_adam: float = 0.01,
    adam_b1: float = 0.95,
    adam_b2: float = 0.99,
    muon_momentum: float = 0.95,
    use_muon: bool = True,
    clip_norm: float = 0.0,   # 0.0 = ZERO gradient clipping (exact cmix-neif-2.0!)
) -> optax.GradientTransformation:
    """Build exact `cmix-neif-2.0` Shape-Batched FastMuon + AdamW optimizer with dynamic `lr`."""
    labels = label_params_v10(params)

    def _make_tx(lr):
        def _adam(wd_v: float):
            steps = [optax.scale_by_adam(b1=adam_b1, b2=adam_b2, eps=1e-8)]
            if wd_v > 0.0:
                steps.append(optax.add_decayed_weights(wd_v))
            steps.append(optax.scale(-lr))
            return optax.chain(*steps)

        if use_muon:
            muon_tx = optax.chain(
                batched_fast_muon_transform(
                    momentum=muon_momentum, nesterov=True, ns_steps=5,
                    wd=wd_muon, adjust_lr_fn="match_rms_adamw",
                ),
                optax.scale(-lr),
            )
        else:
            muon_tx = _adam(wd_adam)

        tx = optax.multi_transform(
            {
                "muon": muon_tx,
                "adamw": _adam(wd_adam),
                "adamw_nowd": _adam(0.0),
            },
            labels,
        )
        if clip_norm > 0.0:
            return optax.chain(optax.clip_by_global_norm(clip_norm), tx)
        return tx

    return optax.inject_hyperparams(_make_tx)(lr=lr)


def v10_lr_multiplier(
    frac: float,
    mode: str = "cold",
    warmup_frac: float = 0.333,
    warmup_mult: float = 8.0,
    final_mult: float = 0.025,
    rewarm_start: float = 0.1,
    rewarm_frac: float = 0.02,
) -> float:
    """Exact `cmix-neif-2.0` (`tft/runner.py:92-112` & `rx7q.py:264-289`) LR multiplier schedule:
      - `cold`  : starts at `8x` (`4.0e-3` @ `lr=5e-4`), cosine-decays `8x -> 1x` over `warmup_frac`, then `1x -> 0.025x`!
      - `rewarm`: cosine ramp `0.1x -> 1x` over `2%`, then `1x -> 0.025x` (`b1` warmstart!).
      - `cosine`: pure cosine `1x -> 0.025x` (`qat` cooldown!).
      - `flat`  : constant `1.0x` (`b3`!)."""
    f = min(max(float(frac), 0.0), 1.0)
    if mode == "flat":
        return 1.0
    if mode == "cosine":
        t = 0.5 * (math.cos(math.pi * f) + 1.0)
        return t + (1.0 - t) * final_mult
    if mode == "rewarm":
        if rewarm_frac > 0.0 and f < rewarm_frac:
            return rewarm_start + (1.0 - rewarm_start) * 0.5 * (1.0 - math.cos(math.pi * f / rewarm_frac))
        g = (f - rewarm_frac) / max(1e-9, 1.0 - rewarm_frac)
        return final_mult + (1.0 - final_mult) * 0.5 * (1.0 + math.cos(math.pi * g))
    # Default "cold": exact `cosine_multiplier_schedule` (high-start 8x -> 1x -> final_mult)
    if warmup_frac > 0.0 and f < warmup_frac:
        s = f / warmup_frac
        t = 0.5 * (math.cos(math.pi * s) + 1.0)
        return t * warmup_mult + (1.0 - t) * 1.0
    g = (f - warmup_frac) / max(1e-9, 1.0 - warmup_frac)
    t = 0.5 * (math.cos(math.pi * g) + 1.0)
    return t * 1.0 + (1.0 - t) * final_mult


# ============================================================================
# 9. Exact Fisher Mixed-Precision Allocation + `c1_rate_v2` Soft Pooled QAT
#    + Honest 6-Pool Container Auditor!
# ============================================================================

def iter_quantized_weight_specs(params: Any) -> List[Tuple[str, Tuple[Any, ...], jnp.ndarray, jnp.ndarray, int]]:
    """Yield `(q_key, weight_kp, W [n_ch, width], scale [n_ch], ch_axis)` for every quantized 2D weight matrix.
    - For `QLinearV10` (`kernel [d_in, d_out]`, `w_scale [d_out]`): output channels are axis 1 -> transpose to `[d_out, d_in]`!
    - For fused KDA/SWA (`wq/wk/wv [d_in, d_out]`, `wq_scale [d_out]`): output channels are axis 1 -> transpose to `[d_out, d_in]`!
    - For `QEmbeddingV10` (`weight [n_rows, d_out]`, `w_scale [n_rows]`): rows are axis 0 -> `[n_rows, d_out]`!"""
    specs = []
    flat = jax.tree_util.tree_flatten_with_path(params)[0]
    by_path = {"/".join(str(k.key if hasattr(k, "key") else k) for k in kp): (kp, v) for kp, v in flat}

    for path_s, (kp, v) in by_path.items():
        if getattr(v, "ndim", 0) != 2:
            continue
        parts = path_s.split("/")
        leaf_name = parts[-1]
        parent_path = "/".join(parts[:-1])
        # Determine matching scale key & canonical q_key
        if leaf_name == "kernel":
            sc_path = f"{parent_path}/w_scale" if parent_path else "w_scale"
            ch_axis = 1
        elif leaf_name in ("wq", "wk", "wv"):
            sc_path = f"{parent_path}/{leaf_name}_scale" if parent_path else f"{leaf_name}_scale"
            ch_axis = 1
        elif leaf_name == "weight":
            sc_path = f"{parent_path}/w_scale" if parent_path else "w_scale"
            ch_axis = 0
        else:
            continue
        if sc_path not in by_path:
            continue
        sc = by_path[sc_path][1]
        # Canonical q_key matches QLinearV10 / QEmbeddingV10 `q_key`
        q_key = _path_to_qkey(parts)
        specs.append((q_key, kp, v, sc, ch_axis))
    return specs


def _path_to_qkey(parts: List[str]) -> str:
    # Strip leading "params" if present
    ps = parts[1:] if (parts and parts[0] == "params") else list(parts)
    if len(ps) == 2 and ps[0] in ("prior_emb", "unemb"):
        return ps[0]
    if len(ps) == 3 and ps[0] == "embedding":
        return ps[1]  # tok_emb, last_table, last_proj, match_table, match_proj
    if len(ps) >= 2 and ps[0].startswith("layer_"):
        # e.g. layer_0_kda / wq -> layer_0.kda.wq; layer_0_kda / g_down / kernel -> layer_0.kda.g_down
        toks = ps[0].split("_")  # ["layer", "0", "kda"]
        if len(toks) == 3:
            head = f"layer_{toks[1]}.{toks[2]}"
            sub = ps[1]
            return f"{head}.{sub}"
    return ".".join(ps)


def bf16_to_qat_params_v10(
    bf16_params: Any,
    qat_cfg: SolomonV10Config,
    qmax_map: Optional[Mapping[str, np.ndarray]] = None,
    act_scale_init: float = 0.08,
) -> Any:
    """Transfer trained BF16 params into a `quant_enabled=True` QAT parameter tree with EXACT `scaled_max` per-row
    weight scales (`max(|W_ch|) / qmax_ch`) so QAT starts smoothly with zero random scale shock!"""
    assert qat_cfg.quant_enabled, "qat_cfg must have quant_enabled=True"
    dummy_key = jax.random.PRNGKey(0)
    B_d, T_d = 1, 64
    template = SolomonV10Model(qat_cfg).init(
        dummy_key,
        jnp.zeros((B_d, T_d), jnp.int32),
        jnp.zeros((B_d, T_d, 128), jnp.uint8),
        jnp.zeros((B_d, T_d), jnp.int32),
        jnp.zeros((B_d, T_d), jnp.int32),
        jnp.zeros((B_d, T_d), jnp.int32),
        jnp.zeros((B_d, T_d), jnp.int32),
        jnp.zeros((B_d, T_d), jnp.int32),
        jnp.zeros((B_d, T_d), jnp.int32),
    )

    bf_flat = {"/".join(str(k.key if hasattr(k, "key") else k) for k in kp): v
               for kp, v in jax.tree_util.tree_flatten_with_path(bf16_params)[0]}
    tmpl_leaves, treedef = jax.tree_util.tree_flatten_with_path(template)

    new_leaves = []
    for kp, t_val in tmpl_leaves:
        path_s = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        if path_s in bf_flat:
            new_leaves.append(bf_flat[path_s].astype(t_val.dtype))
            continue
        parts = path_s.split("/")
        leaf_name = parts[-1]
        parent_path = "/".join(parts[:-1])
        if leaf_name in ("w_scale", "wq_scale", "wk_scale", "wv_scale"):
            if leaf_name == "w_scale":
                w_cand_1 = f"{parent_path}/kernel" if parent_path else "kernel"
                w_cand_2 = f"{parent_path}/weight" if parent_path else "weight"
                if w_cand_1 in bf_flat:
                    w_arr = np.asarray(bf_flat[w_cand_1], dtype=np.float32)
                    amax = np.max(np.abs(w_arr), axis=0)  # per output channel
                    q_key = _path_to_qkey(w_cand_1.split("/"))
                else:
                    w_arr = np.asarray(bf_flat[w_cand_2], dtype=np.float32)
                    amax = np.max(np.abs(w_arr), axis=1)  # per embedding row
                    q_key = _path_to_qkey(w_cand_2.split("/"))
            else:
                w_name = leaf_name[:-6]  # wq / wk / wv
                w_path = f"{parent_path}/{w_name}"
                w_arr = np.asarray(bf_flat[w_path], dtype=np.float32)
                amax = np.max(np.abs(w_arr), axis=0)
                q_key = _path_to_qkey(w_path.split("/"))
            if qmax_map is not None and q_key in qmax_map:
                qm = np.asarray(qmax_map[q_key], dtype=np.float32).reshape(-1)
            else:
                qm = np.full(amax.shape, float(qat_cfg.default_qmax), dtype=np.float32)
            sc = np.maximum(amax / np.maximum(qm, 1.0), 1e-6).astype(np.float32)
            new_leaves.append(jnp.asarray(sc, dtype=jnp.float32))
        elif leaf_name.endswith("a_scale"):
            new_leaves.append(jnp.full(t_val.shape, float(act_scale_init), dtype=jnp.float32))
        else:
            new_leaves.append(t_val)
    return treedef.unflatten(new_leaves)


def fisher_allocate_qmax_v10(
    bf16_params: Any,
    fisher_tree: Any,
    levels: Tuple[int, ...] = (3, 7, 15),
    budget_mult: float = 1.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Exact `cmix-neif-2.0` (`fisher_alloc_a.py`) per-channel Fisher rate-distortion `qmax` allocator!
    Solves `min_{q_r in levels} sum_r (0.5 * F_r * err_r(q_r) + lambda * R_r(q_r))` via geometric bisection
    to match `budget_mult * R_uniform7`!"""
    flat_p = {"/".join(str(k.key if hasattr(k, "key") else k) for k in kp): v
              for kp, v in jax.tree_util.tree_flatten_with_path(bf16_params)[0]}
    flat_f = {"/".join(str(k.key if hasattr(k, "key") else k) for k in kp): v
              for kp, v in jax.tree_util.tree_flatten_with_path(fisher_tree)[0]}

    # Identify all quantized 2D weight tensors (same filter as QLinearV10/QEmbeddingV10!)
    targets: List[Tuple[str, np.ndarray, np.ndarray]] = []  # (q_key, W [n_ch, width], F [n_ch, width])
    for path_s, w_j in flat_p.items():
        if getattr(w_j, "ndim", 0) != 2:
            continue
        parts = path_s.split("/")
        leaf_name = parts[-1]
        if any(skip in parts for skip in ("beta_proj", "logit_mixing_head")):
            continue
        if leaf_name.startswith("conv4_"):
            continue
        if leaf_name not in ("kernel", "weight", "wq", "wk", "wv"):
            continue
        w_np = np.asarray(w_j, dtype=np.float32)
        f_np = np.asarray(flat_f[path_s], dtype=np.float32)
        if leaf_name != "weight":
            w_np = w_np.T
            f_np = f_np.T
        targets.append((_path_to_qkey(parts), w_np, f_np))

    # Build pooled symbol distributions per candidate level (exact `rate="class"` in fisher_alloc_a.py!)
    pooled = {q: np.ones(2 * q + 1, dtype=np.float64) for q in levels}
    for _, w_np, _ in targets:
        amax = np.maximum(np.max(np.abs(w_np), axis=1, keepdims=True), 1e-30)
        for q in levels:
            sym = np.clip(np.round(w_np / (amax / q)), -q, q).astype(np.int64) + q
            pooled[q] += np.bincount(sym.ravel(), minlength=2 * q + 1)
    logp = {q: -np.log2(pooled[q] / pooled[q].sum()) for q in levels}

    rows_D, rows_R, key_slices = [], [], []
    row_cursor = 0
    for q_key, w_np, f_np in targets:
        n_ch = w_np.shape[0]
        amax = np.maximum(np.max(np.abs(w_np), axis=1, keepdims=True), 1e-30)
        D = np.zeros((n_ch, len(levels)), dtype=np.float64)
        R = np.zeros((n_ch, len(levels)), dtype=np.float64)
        for k, q in enumerate(levels):
            s = amax / q
            sym = np.clip(np.round(w_np / s), -q, q)
            err = (sym * s - w_np) ** 2
            D[:, k] = 0.5 * np.sum(f_np * err, axis=1)
            R[:, k] = np.sum(logp[q][sym.astype(np.int64) + q], axis=1)
        rows_D.append(D)
        rows_R.append(R)
        key_slices.append((q_key, row_cursor, row_cursor + n_ch))
        row_cursor += n_ch

    D_all = np.concatenate(rows_D, axis=0)
    R_all = np.concatenate(rows_R, axis=0)
    base_k = levels.index(7) if 7 in levels else (len(levels) // 2)
    R0 = float(R_all[:, base_k].sum())
    target_R = R0 * float(budget_mult)

    def _pick(lam: float) -> np.ndarray:
        return np.argmin(D_all + lam * R_all, axis=1)

    def _rate(lam: float) -> float:
        idx = _pick(lam)
        return float(R_all[np.arange(len(R_all)), idx].sum())

    hi = 1.0
    while _rate(hi) > target_R and hi < 1e30:
        hi *= 10.0
    lo = hi
    while _rate(lo) <= target_R and lo > 1e-30:
        lo /= 10.0
    for _ in range(120):
        mid = math.sqrt(lo * hi)
        if _rate(mid) > target_R:
            lo = mid
        else:
            hi = mid
    chosen = _pick(hi)
    q_arr = np.asarray(levels, dtype=np.int32)[chosen]
    qmax_map = {qk: q_arr[s:e].copy() for qk, s, e in key_slices}
    R_final = float(R_all[np.arange(len(R_all)), chosen].sum())
    D_final = float(D_all[np.arange(len(D_all)), chosen].sum())
    D0 = float(D_all[:, base_k].sum())
    hist = {int(lv): int(np.sum(q_arr == lv)) for lv in levels}
    summary = {
        "n_matrices": len(targets),
        "n_rows": int(len(q_arr)),
        "R_uniform7_mb": round(R0 / 8e6, 3),
        "R_alloc_mb": round(R_final / 8e6, 3),
        "D_ratio_vs_uniform7": round(D_final / max(D0, 1e-30), 4),
        "level_counts": hist,
    }
    return qmax_map, summary


def compute_c1_soft_rate_bits_v10(
    params: Any,
    qmax_map: Optional[Mapping[str, Any]] = None,
    default_qmax: int = 7,
    tau: float = 0.25,
) -> jnp.ndarray:
    """Exact `cmix-neif-2.0` (`c1_rate_v2.py`) Pooled Soft Weight-Entropy Rate (total bits across all quantized 2D matrices)!
    Uses the exact 6 coder pools (`pool 0` = INT4, `pools 1..5` = `id7` classes `{1, 3, 7, 15, 31}`) and stop-gradients
    `scale` and pool `log2(p)` (exact Envelope Theorem match to `c1_rate_v2.py:108-134`!)."""
    centers = jnp.arange(-31, 32, dtype=jnp.float32)  # [63]
    c_abs = jnp.abs(centers)
    c_sq = centers * centers
    inv_tau = 1.0 / float(tau)

    specs = iter_quantized_weight_specs(params)
    if not specs:
        return jnp.float32(0.0)

    # Pass 1: accumulate soft pool counts `[6, 63]` (with stop_gradient on pool counts & scales -> exact c1_rate_v2!)
    pool_counts = jnp.zeros((6, 63), dtype=jnp.float32)
    pool_sizes = jnp.zeros((6,), dtype=jnp.float32)
    prepared = []

    for q_key, _kp, w, sc, ch_axis in specs:
        w_row = w.T if ch_axis == 1 else w  # [n_ch, width]
        n_ch, width = int(w_row.shape[0]), int(w_row.shape[1])
        s_bf = jax.lax.stop_gradient(jnp.maximum(jnp.abs(sc), 1e-12).astype(jnp.bfloat16).astype(jnp.float32))  # [n_ch]
        if qmax_map is not None and q_key in qmax_map:
            qm = jnp.asarray(qmax_map[q_key], dtype=jnp.float32).reshape(n_ch)
        else:
            qm = jnp.full((n_ch,), float(default_qmax), dtype=jnp.float32)

        # Assign pool IDs per row (exact `c1_rate_v2.py:216`: pool 1..5 for id7 classes 1,3,7,15,31)
        pid = (
            1
            + (qm > 1.5).astype(jnp.int32)
            + (qm > 3.5).astype(jnp.int32)
            + (qm > 7.5).astype(jnp.int32)
            + (qm > 15.5).astype(jnp.int32)
        )  # [n_ch] in {1..5}

        active_row = (s_bf >= 1e-4).astype(jnp.float32)  # Omit collapsed zero-rows (matches c1_rate_v2.py!)
        s_safe = jnp.maximum(s_bf, 1e-4)
        x = w_row.astype(jnp.float32) / s_safe[:, None]  # [n_ch, width]
        # Drop common -x^2 before softmax (derivative cancels!)
        logits = (2.0 * x[..., None] * centers[None, None, :] - c_sq[None, None, :]) * inv_tau
        allowed = c_abs[None, None, :] <= qm[:, None, None]
        a = jax.nn.softmax(jnp.where(allowed, logits, -1e9), axis=-1)  # [n_ch, width, 63]
        row_counts = jnp.sum(a, axis=1) * active_row[:, None]  # [n_ch, 63]
        for p_idx in range(1, 6):
            m = (pid == p_idx).astype(jnp.float32) * active_row
            pool_counts = pool_counts.at[p_idx].add(jax.lax.stop_gradient(jnp.sum(row_counts * m[:, None], axis=0)))
            pool_sizes = pool_sizes.at[p_idx].add(jnp.sum(m) * float(width))
        prepared.append((row_counts, pid))

    probs = pool_counts / jnp.maximum(pool_sizes[:, None], 1.0)
    logp = jax.lax.stop_gradient(jnp.where(probs > 0.0, jnp.log2(jnp.maximum(probs, 1e-38)), 0.0))  # [6, 63]

    # Pass 2: exact soft rate `-sum_{i,c} a_{i,c} * log2(p_{pool(i), c})`!
    # Gradient w.r.t. w matches `c1_rate_v2.py:130`: `(-2/tau) * sum_c a_c (c - E[c]) log2(p_c) / s` IDENTICALLY!
    total_bits = jnp.float32(0.0)
    for row_counts, pid in prepared:
        lp_rows = logp[pid]  # [n_ch, 63]
        total_bits = total_bits - jnp.sum(row_counts * lp_rows)
    return total_bits


def audit_v10_container_6pool(
    params: Any,
    cfg: SolomonV10Config,
    qmax_map: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Honest exact `cmix-neif-2.0` 6-pool (`id7` adaptive rANS) weight container audit (ZERO optimistic handwaving!)."""
    specs = iter_quantized_weight_specs(params)
    q_paths = {kp for _, kp, _, _, _ in specs}

    pool_hists = {p: np.zeros(63, dtype=np.int64) for p in range(1, 6)}
    tot_q_weights = 0
    tot_zeros = 0
    tot_rows = 0
    scale_bytes = 0
    max_abs_q = 0

    for q_key, _kp, w_j, sc_j, ch_axis in specs:
        w = np.asarray(w_j, dtype=np.float32)
        if ch_axis == 1:
            w = w.T
        n_ch, width = w.shape
        sc = np.asarray(jnp.maximum(jnp.abs(sc_j), 1e-12).astype(jnp.bfloat16).astype(jnp.float32))
        if qmax_map is not None and q_key in qmax_map:
            qm = np.asarray(qmax_map[q_key], dtype=np.int32).reshape(n_ch)
        else:
            qm = np.full((n_ch,), int(cfg.default_qmax), dtype=np.int32)
        q_int = np.clip(np.rint(w / sc[:, None]), -qm[:, None], qm[:, None]).astype(np.int32)
        tot_q_weights += q_int.size
        tot_zeros += int(np.sum(q_int == 0))
        tot_rows += n_ch
        scale_bytes += n_ch * 2  # BF16 scale per row
        max_abs_q = max(max_abs_q, int(np.max(np.abs(q_int))))

        row_max = np.max(np.abs(q_int), axis=1)
        for r in range(n_ch):
            rm = int(row_max[r])
            if rm == 0:
                continue  # zero-row skipped in container (1 bit header!)
            p_id = 1 + int(rm > 1) + int(rm > 3) + int(rm > 7) + int(rm > 15)
            pool_hists[p_id] += np.bincount(q_int[r] + 31, minlength=63)

    # Exact pooled order-0 Shannon entropy across the 5 active pools + row-class metadata (~3 bits/row)
    ent_bits = 0.0
    for p_id in range(1, 6):
        c = pool_hists[p_id]
        n = int(c.sum())
        if n > 0:
            pr = c[c > 0] / float(n)
            ent_bits += float(-np.sum(c[c > 0] * np.log2(pr))) + 256.0
    row_class_bytes = (tot_rows * 3 + 7) // 8

    # Count all unquantized params (conv4, beta_proj, logit_mixing_head, 1D params, activation scales) at 2 B (BF16)
    unquant_params = 0
    for kp, leaf in jax.tree_util.tree_flatten_with_path(params)[0]:
        name = str(kp[-1].key if hasattr(kp[-1], "key") else kp[-1])
        if kp in q_paths or name in ("w_scale", "wq_scale", "wk_scale", "wv_scale"):
            continue
        unquant_params += int(leaf.size)
    unquant_bytes = unquant_params * 2
    header_bytes = 4096
    # Exact MLP neuron permutation Lehmer bits-back credit (NP2 in cmix-neif-2.0!)
    lehmer_bytes = int(cfg.n_layers * math.lgamma(cfg.d_mlp + 1) / math.log(2.0) / 8.0)

    raw_container_mb = (ent_bits / 8.0 + scale_bytes + row_class_bytes + unquant_bytes + header_bytes) / 1e6
    np2_container_mb = max(0.0, raw_container_mb - lehmer_bytes / 1e6)

    return {
        "n_quant_matrices": len(specs),
        "q_weights": int(tot_q_weights),
        "unquant_params": int(unquant_params),
        "zero_sparsity_pct": round(100.0 * tot_zeros / max(1, tot_q_weights), 2),
        "max_abs_q": int(max_abs_q),
        "pooled_bpp": round(ent_bits / max(1, tot_q_weights), 3),
        "all_in_bpp": round(np2_container_mb * 8e6 / max(1, tot_q_weights + unquant_params), 3),
        "scale_kb": round(scale_bytes / 1e3, 1),
        "unquant_kb": round(unquant_bytes / 1e3, 1),
        "lehmer_kb": round(lehmer_bytes / 1e3, 1),
        "raw_container_mb": round(raw_container_mb, 3),
        "np2_container_mb": round(np2_container_mb, 3),
    }
