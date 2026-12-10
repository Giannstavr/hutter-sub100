"""Pure-JAX TPU v5e-8 Champion Model: Looped Wide `bpe_2048` + Per-Loop LoRA + AttnRes + GQA-2 + RD-QAT.

Zero external ML dependencies beyond `jax` + `numpy` (no `flax`, no `optax` needed on Kaggle TPU!).
Every Linear weight uses PyTorch/C++ `(out_features, in_features)` layout so saved `.npz` checkpoints
plug 1-to-1 with ZERO transposes into our PyTorch `TTT/B10/B11` stack AND our C++17 AVX2 `det_qgemm_i4_nt`!

Architecture (combines EVERY proven winner from Phases 1 & 2):
  - `bpe_2048` raw-byte bijective tokenization (~1.81 B/tok, -2.98 MB MDL & 1.65x faster CPU vs bytes!)
  - Looped Recurrent-Depth Wide Transformer (`n_unique_layers x n_loops`, e.g., 4x3 = 12 effective layers!)
  - Per-step Rank-8 LoRA adapters on `out_proj` & `w_down` + per-step RMSNorms (`Exp B` winner!)
  - `B5` AttnRes `DepthQuery`: learned softmax depth mix over prior sublayer outputs (zero-init!)
  - `B6` GQA-2 (Shared KV heads) + Value Embeddings + RoPE + SwiGLU FFN
  - Tied Embedding / Output Head (`[V, d_model]`)
  - Exact per-output-channel symmetric INT4 (`-7..7`) STE + outlier-preserving Proximal `RD-QAT`
"""

from __future__ import annotations

import json
import lzma
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax import lax

    HAS_JAX = True
except ImportError:  # pragma: no cover - allows syntax/helper import on Windows without JAX
    jax = None  # type: ignore
    jnp = None  # type: ignore
    lax = None  # type: ignore
    HAS_JAX = False


@dataclass(frozen=True)
class TPULMConfig:
    vocab_size: int = 2048
    d_model: int = 512
    n_unique_layers: int = 4
    n_loops: int = 3
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 1536
    lora_rank: int = 8
    ctx_len: int = 1024
    use_remat: bool = True
    use_attnres: bool = True
    use_val_emb: bool = True
    rope_base: float = 10000.0
    # V2 Architecture Upgrades (default values match Run 1 100% for backward checkpoint compatibility!)
    ffn_type: str = "swiglu"       # "swiglu" (3 mats) or "relu2" (2 mats: max(0, x)^2, +50% neurons at 0 extra params!)
    untie_emb: bool = False        # Separate `lm_head` [V, d] from input `emb` [V, d]
    use_logit_scale: bool = False  # Single unquantized FP32 scalar `logit_scale` (gamma, init=1.0)
    conv_kernel: int = 0           # Causal depthwise Conv1d kernel size after qkv_proj (0=off, 4=Canon 4-gram!)
    use_step_scales: bool = False  # INT4-safe per-step `d_in`/`d_out` scaling vectors on `out_proj` & `w_down`

    @property
    def n_eff_layers(self) -> int:
        return self.n_unique_layers * self.n_loops

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


# ============================================================================
# 1. Pure-JAX Parameter Initialization (PyTorch/C++ `(out, in)` layout!)
# ============================================================================
def _norm_init(key: Any, shape: tuple[int, ...], std: float) -> Any:
    return (jax.random.normal(key, shape, dtype=jnp.float32) * std).astype(jnp.float32)


def init_params(cfg: TPULMConfig, seed: int = 2026) -> dict[str, Any]:
    """Initialize FP32 master parameters as a clean nested dict PyTree."""
    assert HAS_JAX, "JAX is required to initialize TPU model parameters!"
    k = jax.random.PRNGKey(seed)

    def next_k() -> Any:
        nonlocal k
        k, sub = jax.random.split(k)
        return sub

    d = cfg.d_model
    hd = cfg.head_dim
    kv_dim = 2 * cfg.n_kv_heads * hd
    res_std = 0.02 / math.sqrt(2.0 * cfg.n_eff_layers)

    layers = []
    for _ in range(cfg.n_unique_layers):
        lp: dict[str, Any] = {
            # Fused Q+K+V (`[d + 2*n_kv*hd, d]`) -> halves activation VRAM reads!
            "qkv_proj": _norm_init(next_k(), (d + kv_dim, d), 0.02),
            "out_proj": _norm_init(next_k(), (d, d), res_std),
            "w_down": _norm_init(next_k(), (d, cfg.d_ff), res_std),
        }
        if cfg.ffn_type == "relu2":
            # ReLU^2 uses 2 matrices (w_up + w_down) instead of 3 -> +50% neurons at identical params!
            lp["w_up"] = _norm_init(next_k(), (cfg.d_ff, d), 0.02)
        else:
            lp["w_gate_up"] = _norm_init(next_k(), (2 * cfg.d_ff, d), 0.02)
        layers.append(lp)

    steps = []
    qkv_dim = d + kv_dim
    for _ in range(cfg.n_eff_layers):
        st: dict[str, Any] = {
            "norm1": jnp.ones((d,), dtype=jnp.float32),
            "norm2": jnp.ones((d,), dtype=jnp.float32),
        }
        if cfg.lora_rank > 0 and cfg.n_loops > 1:
            r = cfg.lora_rank
            st["lora_o_a"] = _norm_init(next_k(), (r, d), 0.02)
            st["lora_o_b"] = jnp.zeros((d, r), dtype=jnp.float32)
            st["lora_f_a"] = _norm_init(next_k(), (r, cfg.d_ff), 0.02)
            st["lora_f_b"] = jnp.zeros((d, r), dtype=jnp.float32)
        if cfg.use_step_scales:
            # INT4-safe per-step multiplicative scaling vectors (d_out * W_q * d_in + B @ A):
            # Identity init = 1.0 -> zero step-0 disruption and 100% compatible with C++ det_qgemm_i4_nt!
            st["scale_o_in"] = jnp.ones((d,), dtype=jnp.float32)
            st["scale_o_out"] = jnp.ones((d,), dtype=jnp.float32)
            st["scale_f_in"] = jnp.ones((cfg.d_ff,), dtype=jnp.float32)
            st["scale_f_out"] = jnp.ones((d,), dtype=jnp.float32)
        if cfg.conv_kernel > 0:
            # Causal depthwise Conv1d after qkv_proj, exact identity init [0, ..., 0, 1]
            c_init = np.zeros((qkv_dim, cfg.conv_kernel), dtype=np.float32)
            c_init[:, -1] = 1.0
            st["conv_qkv"] = jnp.asarray(c_init, dtype=jnp.float32)
        if cfg.use_attnres:
            st["dq_w"] = jnp.zeros((d,), dtype=jnp.float32)
        if cfg.use_val_emb:
            st["ve_gate"] = jnp.array(-3.0, dtype=jnp.float32)
        steps.append(st)

    params: dict[str, Any] = {
        "emb": _norm_init(next_k(), (cfg.vocab_size, d), 0.02),
        "head_bias": jnp.zeros((cfg.vocab_size,), dtype=jnp.float32),
        "norm_f": jnp.ones((d,), dtype=jnp.float32),
        "layers": layers,
        "steps": steps,
    }
    if cfg.untie_emb:
        params["lm_head"] = _norm_init(next_k(), (cfg.vocab_size, d), 0.02)
    if cfg.use_logit_scale:
        params["logit_scale"] = jnp.array(1.0, dtype=jnp.float32)
    if cfg.use_val_emb:
        params["val_emb"] = _norm_init(next_k(), (cfg.vocab_size, cfg.n_kv_heads * hd), 0.02)
    return params


def count_params(params: dict[str, Any]) -> int:
    return int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params)))


def estimate_flops_per_token(cfg: TPULMConfig) -> float:
    """Exact forward+backward FLOPs per token (`6 * active_matmul_params + attention_flops`)."""
    d = cfg.d_model
    hd = cfg.head_dim
    ffn_mult = 2 if cfg.ffn_type == "relu2" else 3
    per_l = (2 * d * d) + (2 * cfg.n_kv_heads * hd * d) + (ffn_mult * d * cfg.d_ff)
    if cfg.lora_rank > 0 and cfg.n_loops > 1:
        per_l += 2 * cfg.lora_rank * (d + cfg.d_ff)
    total_active_matmul_params = cfg.n_eff_layers * per_l + (cfg.vocab_size * d)
    # Causal attention FLOPs per token across all effective layers (fwd+bwd ~ 6 * n_eff * d * ctx / 2)
    attn_flops = 6.0 * cfg.n_eff_layers * d * (cfg.ctx_len * 0.5)
    return 6.0 * float(total_active_matmul_params) + attn_flops


# ============================================================================
# 2. Per-Output-Channel INT4 (-7..7) & LSQ-INT8 (-127..127) STE + Proximal RD-QAT
#    (Matches C++ AVX2 `det_qgemm_i4_nt` AND `det_qgemm_i8_nt` 1:1!)
# ============================================================================
def _q_int4_ste(w: Any) -> Any:
    """Symmetric per-output-channel INT4 (-7..7) STE matching `det_qgemm_i4_nt`."""
    amax = jnp.max(jnp.abs(lax.stop_gradient(w)), axis=1, keepdims=True)
    scale = jnp.where(amax > 1e-8, amax / 7.0, 1.0)
    inv_s = jnp.where(amax > 1e-8, 7.0 / jnp.maximum(amax, 1e-8), 0.0)
    q_scaled = w * inv_s
    q_round = jnp.round(jnp.clip(q_scaled, -7.0, 7.0))
    q_ste = q_scaled + lax.stop_gradient(q_round - q_scaled)
    return q_ste * scale


def _q_lsq_int8_ste(w: Any, log_s: Any) -> Any:
    """Per-output-channel Learnable-Scale INT8 (-127..127) STE matching `det_qgemm_i8_nt` 1:1!

    Unlike rigid absmax INT4 (where 1 outlier crushes 1,535 normal weights to {-1,0,1}),
    LSQ-INT8 lets outliers sit cleanly at +/-20..127 while normal weights stay sparse in {-3..+3},
    and every output row automatically learns its exact MDL-optimal bit-width via `log_s`!
    """
    s = jnp.exp(jnp.clip(log_s, -12.0, 2.0))[:, None]
    q_scaled = w / s
    q_clip = jnp.clip(q_scaled, -127.0, 127.0)
    q_round = jnp.round(q_clip)
    q_ste = q_clip + lax.stop_gradient(q_round - q_clip)
    return q_ste * s


def _quant_matrix(w: Any, qat_active: bool, log_s: Any | None = None) -> Any:
    if not qat_active:
        return w
    if log_s is not None:
        return _q_lsq_int8_ste(w, log_s)
    return _q_int4_ste(w)


def init_lsq_log_scales(params: dict[str, Any], init_std_div: float = 4.0) -> dict[str, Any]:
    """Attach per-row learnable `q_log_scales` initialized from BF16 weights (`s_i = max(std/4, amax/127)`).

    Guarantees near-zero Step-0 PTQ shock (outliers fit cleanly inside [-127..127] without clipping!)
    while starting normal weights near ~3.5-4.5 bits/param for fast MDL convergence.
    """
    def _row_log_s(w: Any) -> Any:
        wf = w.astype(jnp.float32)
        std = jnp.std(wf, axis=1)
        amax = jnp.max(jnp.abs(wf), axis=1)
        s0 = jnp.maximum(jnp.maximum(std / init_std_div, amax / 127.0), 1e-5)
        return jnp.log(s0).astype(jnp.float32)

    q_ls: dict[str, Any] = {"emb": _row_log_s(params["emb"])}
    if "lm_head" in params:
        q_ls["lm_head"] = _row_log_s(params["lm_head"])
    if "val_emb" in params:
        q_ls["val_emb"] = _row_log_s(params["val_emb"])
    for li, lp in enumerate(params["layers"]):
        for k in ("qkv_proj", "out_proj", "w_gate_up", "w_up", "w_down"):
            if k in lp:
                q_ls[f"layer_{li}.{k}"] = _row_log_s(lp[k])

    out = dict(params)
    out["q_log_scales"] = q_ls
    return out


def _rd_surrogate_matrix(w: Any, log_s: Any | None = None) -> Any:
    """Outlier-preserving Rate-Distortion code-length surrogate `log2(1 + |w/scale|)` (differentiable in BOTH w and log_s!)."""
    if log_s is not None:
        s = jnp.exp(jnp.clip(log_s, -12.0, 2.0))[:, None]
        q_scaled = jnp.clip(w / s, -127.0, 127.0)
        # Smooth L1/log2 code-length penalty -> increasing `s` shrinks |q| and directly lowers Shannon entropy!
        return jnp.sum(jnp.log2(1.0 + jnp.sqrt(q_scaled * q_scaled + 1e-6))) / 10_000.0
    amax = jnp.max(jnp.abs(lax.stop_gradient(w)), axis=1, keepdims=True)
    inv_s = jnp.where(amax > 1e-8, 7.0 / jnp.maximum(amax, 1e-8), 0.0)
    q_scaled = jnp.clip(w * inv_s, -7.0, 7.0)
    return jnp.sum(jnp.log2(1.0 + jnp.abs(q_scaled))) / 10_000.0


def compute_rd_entropy_loss(params: dict[str, Any]) -> Any:
    """Sum outlier-preserving RD-QAT penalty across all quantized 2D weight matrices."""
    q_ls = params.get("q_log_scales")
    tot = _rd_surrogate_matrix(params["emb"], q_ls["emb"] if q_ls is not None else None)
    if "lm_head" in params:
        tot = tot + _rd_surrogate_matrix(params["lm_head"], q_ls["lm_head"] if q_ls is not None else None)
    if "val_emb" in params:
        tot = tot + _rd_surrogate_matrix(params["val_emb"], q_ls["val_emb"] if q_ls is not None else None)
    for li, lp in enumerate(params["layers"]):
        for k in ("qkv_proj", "out_proj", "w_gate_up", "w_up", "w_down"):
            if k in lp:
                ls = q_ls[f"layer_{li}.{k}"] if q_ls is not None else None
                tot = tot + _rd_surrogate_matrix(lp[k], ls)
    return tot


def _linear_bf16(x_bf16: Any, w_fp32: Any, qat_active: bool, log_s: Any | None = None) -> Any:
    w_eff = _quant_matrix(w_fp32, qat_active, log_s)
    return jnp.matmul(x_bf16, w_eff.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _rmsnorm(x_bf16: Any, w_fp32: Any, eps: float = 1e-6) -> Any:
    xf = x_bf16.astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv_rms * w_fp32).astype(jnp.bfloat16)


def _rope_cos_sin(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[Any, Any]:
    inv_freq = 1.0 / (base ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(pos, inv_freq)  # [T, hd/2]
    return jnp.cos(freqs)[None, :, None, :].astype(jnp.bfloat16), jnp.sin(freqs)[None, :, None, :].astype(jnp.bfloat16)


def _apply_rope_bthd(x_bf16: Any, cos: Any, sin: Any) -> Any:
    """Rotate-half RoPE directly in BF16 (zero FP32 upcast/stack traffic!)."""
    half = x_bf16.shape[-1] // 2
    x1, x2 = x_bf16[..., :half], x_bf16[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


_ATTN_BACKEND_LOGGED = False


def _causal_gqa_attention(q: Any, k: Any, v: Any) -> Any:
    """Causal GQA Attention on `[B, T, H_q, hd]` and `[B, T, H_kv, hd]`.

    Explicitly requests `implementation='cudnn'` (FlashAttention-2!) on NVIDIA GPUs
    instead of JAX's slow default `implementation='xla'` O(T^2) materialized path!
    """
    global _ATTN_BACKEND_LOGGED
    if hasattr(jax.nn, "dot_product_attention"):
        backend = jax.default_backend()
        impl = "cudnn" if backend == "gpu" else None
        try:
            out = jax.nn.dot_product_attention(q, k, v, is_causal=True, implementation=impl)
            if not _ATTN_BACKEND_LOGGED:
                print(f"  [Attn] Using jax.nn.dot_product_attention(implementation={impl!r}) on {backend}!", flush=True)
                _ATTN_BACKEND_LOGGED = True
            return out
        except Exception as exc:
            if not _ATTN_BACKEND_LOGGED:
                print(f"  [Attn WARN] dot_product_attention(impl={impl!r}) failed ({exc}); falling back!", flush=True)
                _ATTN_BACKEND_LOGGED = True
    # Fallback: standard causal GQA (BF16 matmul with FP32 softmax)
    B, T, Hq, hd = q.shape
    Hkv = k.shape[2]
    if Hq != Hkv:
        rep = Hq // Hkv
        k = jnp.repeat(k, rep, axis=2)
        v = jnp.repeat(v, rep, axis=2)
    scale = 1.0 / math.sqrt(hd)
    scores = jnp.einsum("bthd,bshd->bhts", q, k, preferred_element_type=jnp.float32) * scale
    mask = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))
    scores = jnp.where(mask[None, None, :, :], scores, -1e9)
    w = jax.nn.softmax(scores, axis=-1).astype(jnp.bfloat16)
    return jnp.einsum("bhts,bshd->bthd", w, v, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


# ============================================================================
# 3. Forward Pass (`Looped Wide + Per-Loop LoRA + AttnRes DepthQuery + GQA-2`)
# ============================================================================
def _single_block(
    h_bf16: Any,
    ve_tok_bf16: Any | None,
    lp: dict[str, Any],
    sp: dict[str, Any],
    lp_ls: dict[str, Any] | None,
    cos: Any,
    sin: Any,
    cfg: TPULMConfig,
    qat_active: bool,
) -> Any:
    B, T, D = h_bf16.shape
    hd = cfg.head_dim
    kv_c = cfg.n_kv_heads * hd

    xn = _rmsnorm(h_bf16, sp["norm1"])
    # 1) Fused Q+K+V matmul (+ optional Causal Depthwise Conv1d Canon 4-gram mixing!)
    qkv = _linear_bf16(xn, lp["qkv_proj"], qat_active, lp_ls["qkv_proj"] if lp_ls is not None else None)
    if cfg.conv_kernel > 0 and "conv_qkv" in sp:
        K = cfg.conv_kernel
        w_c = sp["conv_qkv"].astype(jnp.bfloat16)  # [C, K]
        qkv_pad = jnp.pad(qkv, ((0, 0), (K - 1, 0), (0, 0)))
        acc = qkv_pad[:, K - 1 : K - 1 + T, :] * w_c[None, None, :, K - 1]
        for ki in range(K - 1):
            acc = acc + qkv_pad[:, ki : ki + T, :] * w_c[None, None, :, ki]
        qkv = acc
    q = qkv[..., :D].reshape(B, T, cfg.n_heads, hd)
    k = qkv[..., D : D + kv_c].reshape(B, T, cfg.n_kv_heads, hd)
    v = qkv[..., D + kv_c :].reshape(B, T, cfg.n_kv_heads, hd)

    if cfg.use_val_emb and ve_tok_bf16 is not None:
        g_ve = jax.nn.sigmoid(sp["ve_gate"]).astype(jnp.bfloat16)
        v = v + g_ve * ve_tok_bf16.reshape(B, T, cfg.n_kv_heads, hd)

    q = _apply_rope_bthd(q, cos, sin)
    k = _apply_rope_bthd(k, cos, sin)
    attn = _causal_gqa_attention(q, k, v).reshape(B, T, D)

    # 2) Weight-space merged `d_out * W_o * d_in + B @ A` -> 1 dense BF16 GEMM on GPU, 100% INT4/INT8-safe on C++ CPU!
    w_o = _quant_matrix(lp["out_proj"], qat_active, lp_ls["out_proj"] if lp_ls is not None else None)
    if cfg.use_step_scales and "scale_o_in" in sp:
        w_o = sp["scale_o_out"][:, None] * w_o * sp["scale_o_in"][None, :]
    if "lora_o_a" in sp:
        w_o = w_o + jnp.matmul(sp["lora_o_b"], sp["lora_o_a"])
    o_out = jnp.matmul(attn, w_o.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    h_mid = h_bf16 + o_out

    # 3) FFN (`ReLU^2` 2-matrix OR `SwiGLU` 3-matrix) + weight-merged `d_out * W_down * d_in + B @ A`!
    xn2 = _rmsnorm(h_mid, sp["norm2"])
    if cfg.ffn_type == "relu2":
        u = _linear_bf16(xn2, lp["w_up"], qat_active, lp_ls["w_up"] if lp_ls is not None else None)
        ff_hid = jnp.square(jax.nn.relu(u))
    else:
        gu = _linear_bf16(xn2, lp["w_gate_up"], qat_active, lp_ls["w_gate_up"] if lp_ls is not None else None)
        gate, up = jnp.split(gu, 2, axis=-1)
        ff_hid = jax.nn.silu(gate) * up
    w_dn = _quant_matrix(lp["w_down"], qat_active, lp_ls["w_down"] if lp_ls is not None else None)
    if cfg.use_step_scales and "scale_f_in" in sp:
        w_dn = sp["scale_f_out"][:, None] * w_dn * sp["scale_f_in"][None, :]
    if "lora_f_a" in sp:
        w_dn = w_dn + jnp.matmul(sp["lora_f_b"], sp["lora_f_a"])
    ff_out = jnp.matmul(ff_hid, w_dn.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    return h_mid + ff_out


def forward_logits(
    params: dict[str, Any],
    x_ids: Any,
    cfg: TPULMConfig,
    qat_active: bool = False,
) -> Any:
    """Compute FP32 logits `[B, T, V]` for input token IDs `[B, T]`."""
    B, T = x_ids.shape
    cos, sin = _rope_cos_sin(T, cfg.head_dim, cfg.rope_base)
    q_ls = params.get("q_log_scales")

    emb_w = _quant_matrix(params["emb"], qat_active, q_ls["emb"] if q_ls is not None else None)
    e0 = emb_w[x_ids].astype(jnp.bfloat16)
    if cfg.use_val_emb and "val_emb" in params:
        ve_w = _quant_matrix(params["val_emb"], qat_active, q_ls["val_emb"] if q_ls is not None else None)
        ve_tok = ve_w[x_ids].astype(jnp.bfloat16)
    else:
        ve_tok = None

    block_fn = (
        jax.checkpoint(_single_block, static_argnums=(7, 8))
        if cfg.use_remat
        else _single_block
    )

    h = e0
    if cfg.use_attnres:
        sources = [e0]
        sources_norm_bf16 = [_rmsnorm(e0, jnp.ones((cfg.d_model,), dtype=jnp.float32))]

    for s in range(cfg.n_eff_layers):
        li = s % cfg.n_unique_layers
        lp = params["layers"][li]
        sp = params["steps"][s]
        lp_ls = (
            {k: q_ls[f"layer_{li}.{k}"] for k in lp.keys()}
            if q_ls is not None
            else None
        )

        if cfg.use_attnres and len(sources) > 1:
            dq_bf16 = sp["dq_w"].astype(jnp.bfloat16)
            score_list = [
                jnp.einsum("btd,d->bt", sn, dq_bf16, preferred_element_type=jnp.float32)
                for sn in sources_norm_bf16
            ]
            w_d = jax.nn.softmax(jnp.stack(score_list, axis=0), axis=0).astype(jnp.bfloat16)
            h_in = w_d[0][..., None] * sources[0]
            for ki in range(1, len(sources)):
                h_in = h_in + w_d[ki][..., None] * sources[ki]
        else:
            h_in = h

        h = block_fn(h_in, ve_tok, lp, sp, lp_ls, cos, sin, cfg, qat_active)

        if cfg.use_attnres and ((s + 1) % max(1, cfg.n_unique_layers) == 0 or s == 0):
            sources.append(h)
            sources_norm_bf16.append(_rmsnorm(h, jnp.ones((cfg.d_model,), dtype=jnp.float32)))

    hn = _rmsnorm(h, params["norm_f"])
    if cfg.untie_emb and "lm_head" in params:
        head_w = _quant_matrix(params["lm_head"], qat_active, q_ls["lm_head"] if q_ls is not None else None)
    else:
        head_w = emb_w
    logits = jnp.matmul(hn, head_w.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32)
    if cfg.use_logit_scale and "logit_scale" in params:
        logits = logits * params["logit_scale"]
    logits = logits + params["head_bias"][None, None, :]
    return logits


def compute_weighted_ce_loss(
    params: dict[str, Any],
    x_ids: Any,
    y_ids: Any,
    weights: Any,
    cfg: TPULMConfig,
    qat_active: bool = False,
    rd_strength: float = 0.0,
) -> tuple[Any, Any]:
    """Static-shape weighted cross-entropy using fused logsumexp (no giant log_softmax allocation!)."""
    logits = forward_logits(params, x_ids, cfg, qat_active=qat_active)  # [B, T, V] fp32
    lse = jax.nn.logsumexp(logits, axis=-1)
    y_logit = jnp.take_along_axis(logits, y_ids[..., None], axis=-1)[..., 0]
    nll = lse - y_logit
    w = weights.astype(jnp.float32)
    ce = jnp.sum(nll * w) / jnp.maximum(jnp.sum(w), 1e-6)
    if qat_active:
        tot = ce + rd_strength * compute_rd_entropy_loss(params)
    else:
        tot = ce
    return tot, ce


# ============================================================================
# 4. Pure-JAX Fused AdamW (Zero `optax` Dependency, Weight Decay Only on 2D!)
# ============================================================================
def init_adamw_state(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "m": jax.tree_util.tree_map(jnp.zeros_like, params),
        "v": jax.tree_util.tree_map(jnp.zeros_like, params),
        "step": jnp.array(0, dtype=jnp.int32),
    }


def adamw_step(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    grads: dict[str, Any],
    lr: Any,
    weight_decay: float = 0.01,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
    grad_clip: float = 1.0,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Global-norm clipped AdamW in FP32 with weight decay applied only to 2D matrices."""
    g_leaves = jax.tree_util.tree_leaves(grads)
    g_norm = jnp.sqrt(sum(jnp.sum(g * g) for g in g_leaves) + 1e-12)
    clip_coef = jnp.minimum(1.0, grad_clip / g_norm)
    grads = jax.tree_util.tree_map(lambda g: g * clip_coef, grads)

    step = opt_state["step"] + 1
    bc1 = 1.0 - (b1 ** step.astype(jnp.float32))
    bc2 = 1.0 - (b2 ** step.astype(jnp.float32))

    m_new = jax.tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, opt_state["m"], grads)
    v_new = jax.tree_util.tree_map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), opt_state["v"], grads)

    def _upd_p(p: Any, m: Any, v: Any) -> Any:
        wd = weight_decay if (p.ndim >= 2 and min(p.shape) >= 8) else 0.0
        return p - lr * ((m / bc1) / (jnp.sqrt(v / bc2) + eps) + wd * p)

    p_new = jax.tree_util.tree_map(_upd_p, params, m_new, v_new)
    return p_new, {"m": m_new, "v": v_new, "step": step}, g_norm


def _newton_schulz5(g: Any, steps: int = 5, eps: float = 1e-7) -> Any:
    """5-step quintic Newton-Schulz spectral orthogonalization (Keller Jordan / Muon) in BF16 with FP32 acc."""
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
    # Exact muP aspect-ratio scaling sqrt(max(1, out_dim / in_dim)) so LR transfers across QKV / Out / FFN shapes!
    scale = math.sqrt(max(1.0, float(g.shape[0]) / float(g.shape[1])))
    return X.astype(jnp.float32) * scale


def muon_adamw_step(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    grads: dict[str, Any],
    lr: Any,
    muon_lr_ratio: float = 20.0,
    muon_momentum: float = 0.95,
    weight_decay: float = 0.01,
    b1: float = 0.9,
    b2: float = 0.98,
    eps: float = 1e-8,
    grad_clip: float = 1.0,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Hybrid Muon (hidden 2D layer matrices) + AdamW (embeddings, lm_head, LoRAs, Conv1d, 1D norms/scales)."""
    g_leaves = jax.tree_util.tree_leaves(grads)
    g_norm = jnp.sqrt(sum(jnp.sum(g * g) for g in g_leaves) + 1e-12)
    clip_coef = jnp.minimum(1.0, grad_clip / g_norm)
    grads = jax.tree_util.tree_map(lambda g: g * clip_coef, grads)

    step = opt_state["step"] + 1
    bc1 = 1.0 - (b1 ** step.astype(jnp.float32))
    bc2 = 1.0 - (b2 ** step.astype(jnp.float32))
    muon_lr = lr * muon_lr_ratio

    def _adamw_leaf(p: Any, m: Any, v: Any, g: Any, apply_wd: bool) -> tuple[Any, Any, Any]:
        m_n = b1 * m + (1.0 - b1) * g
        v_n = b2 * v + (1.0 - b2) * (g * g)
        wd = weight_decay if apply_wd else 0.0
        p_n = p - lr * ((m_n / bc1) / (jnp.sqrt(v_n / bc2) + eps) + wd * p)
        return p_n, m_n, v_n

    def _muon_leaf(p: Any, m: Any, v: Any, g: Any) -> tuple[Any, Any, Any]:
        m_n = muon_momentum * m + g
        u = _newton_schulz5(g + muon_momentum * m_n)  # Nesterov orthogonalized direction
        p_n = p - muon_lr * (u + weight_decay * p)
        return p_n, m_n, v  # `v` unused for Muon matrices

    p_new: dict[str, Any] = {}
    m_new: dict[str, Any] = {}
    v_new: dict[str, Any] = {}

    for k, p_val in params.items():
        if k == "layers":
            lp_n, lm_n, lv_n = [], [], []
            for li, lp in enumerate(p_val):
                d_p, d_m, d_v = {}, {}, {}
                for lk, lv in lp.items():
                    pn, mn, vn = _muon_leaf(
                        lv, opt_state["m"]["layers"][li][lk], opt_state["v"]["layers"][li][lk], grads["layers"][li][lk]
                    )
                    d_p[lk], d_m[lk], d_v[lk] = pn, mn, vn
                lp_n.append(d_p)
                lm_n.append(d_m)
                lv_n.append(d_v)
            p_new["layers"], m_new["layers"], v_new["layers"] = lp_n, lm_n, lv_n
        elif k == "steps":
            sp_n, sm_n, sv_n = [], [], []
            for si, sp in enumerate(p_val):
                d_p, d_m, d_v = {}, {}, {}
                for sk, sv in sp.items():
                    # Never apply L2 weight decay to 1D norms/scales OR identity-init depthwise conv_qkv!
                    apply_wd = (sv.ndim >= 2) and (sk != "conv_qkv")
                    pn, mn, vn = _adamw_leaf(
                        sv, opt_state["m"]["steps"][si][sk], opt_state["v"]["steps"][si][sk], grads["steps"][si][sk], apply_wd
                    )
                    d_p[sk], d_m[sk], d_v[sk] = pn, mn, vn
                sp_n.append(d_p)
                sm_n.append(d_m)
                sv_n.append(d_v)
            p_new["steps"], m_new["steps"], v_new["steps"] = sp_n, sm_n, sv_n
        else:
            apply_wd = p_val.ndim >= 2
            pn, mn, vn = _adamw_leaf(p_val, opt_state["m"][k], opt_state["v"][k], grads[k], apply_wd)
            p_new[k], m_new[k], v_new[k] = pn, mn, vn

    return p_new, {"m": m_new, "v": v_new, "step": step}, g_norm


# ============================================================================
# 5. Framework-Agnostic `.npz` Checkpoint Save/Load + Real INT4 Export
# ============================================================================
def flatten_params_to_np(params_host: dict[str, Any]) -> dict[str, np.ndarray]:
    """Flatten nested JAX param dict -> clean string-keyed NumPy dict (loads in JAX, PyTorch, or C++!)."""
    flat: dict[str, np.ndarray] = {}
    for k in ("emb", "lm_head", "head_bias", "norm_f", "logit_scale", "val_emb"):
        if k in params_host:
            flat[k] = np.asarray(params_host[k], dtype=np.float32)
    for li, lp in enumerate(params_host["layers"]):
        for k, v in lp.items():
            flat[f"layer_{li}.{k}"] = np.asarray(v, dtype=np.float32)
    for si, sp in enumerate(params_host["steps"]):
        for k, v in sp.items():
            flat[f"step_{si}.{k}"] = np.asarray(v, dtype=np.float32)
    if "q_log_scales" in params_host:
        for k, v in params_host["q_log_scales"].items():
            flat[f"q_log_scales.{k}"] = np.asarray(v, dtype=np.float32)
    return flat


def unflatten_np_to_params(flat: dict[str, np.ndarray], cfg: TPULMConfig) -> dict[str, Any]:
    """Reconstruct JAX param PyTree from saved `.npz` dict (supports both Run 1 and V2 checkpoints!)."""
    assert HAS_JAX
    params: dict[str, Any] = {
        "emb": jnp.asarray(flat["emb"], dtype=jnp.float32),
        "head_bias": jnp.asarray(flat["head_bias"], dtype=jnp.float32),
        "norm_f": jnp.asarray(flat["norm_f"], dtype=jnp.float32),
        "layers": [],
        "steps": [],
    }
    for opt_top in ("lm_head", "logit_scale", "val_emb"):
        if opt_top in flat:
            params[opt_top] = jnp.asarray(flat[opt_top], dtype=jnp.float32)

    layer_keys = ("qkv_proj", "out_proj", "w_up", "w_down") if cfg.ffn_type == "relu2" else ("qkv_proj", "out_proj", "w_gate_up", "w_down")
    for li in range(cfg.n_unique_layers):
        lp = {}
        for k in layer_keys:
            lp[k] = jnp.asarray(flat[f"layer_{li}.{k}"], dtype=jnp.float32)
        params["layers"].append(lp)

    opt_step_keys = (
        "lora_o_a", "lora_o_b", "lora_f_a", "lora_f_b",
        "scale_o_in", "scale_o_out", "scale_f_in", "scale_f_out",
        "conv_qkv", "dq_w", "ve_gate",
    )
    for si in range(cfg.n_eff_layers):
        sp: dict[str, Any] = {
            "norm1": jnp.asarray(flat[f"step_{si}.norm1"], dtype=jnp.float32),
            "norm2": jnp.asarray(flat[f"step_{si}.norm2"], dtype=jnp.float32),
        }
        for opt_k in opt_step_keys:
            fk = f"step_{si}.{opt_k}"
            if fk in flat:
                sp[opt_k] = jnp.asarray(flat[fk], dtype=jnp.float32)
        params["steps"].append(sp)

    q_ls = {k[len("q_log_scales."):]: jnp.asarray(v, dtype=jnp.float32) for k, v in flat.items() if k.startswith("q_log_scales.")}
    if q_ls:
        params["q_log_scales"] = q_ls
    return params


def export_int4_stats_and_pack(
    params_host: dict[str, Any],
    out_packed_path: Path | None = None,
) -> dict[str, Any]:
    """Quantize all 2D layer + emb/lm_head/val_emb matrices to exact INT4 (-7..7) OR LSQ-INT8 (-127..127) & compute real sizes!"""
    flat = flatten_params_to_np(params_host)
    is_lsq_int8 = "q_log_scales" in params_host
    q_list: list[np.ndarray] = []
    scale_list: list[np.ndarray] = []
    rest_list: list[np.ndarray] = []
    q_names: list[str] = []

    for k in sorted(flat.keys()):
        if k.startswith("q_log_scales."):
            continue
        arr = flat[k]
        is_q = (k in ("emb", "lm_head", "val_emb")) or (k.startswith("layer_") and arr.ndim == 2)
        if is_q:
            if is_lsq_int8:
                log_s = flat[f"q_log_scales.{k}"]
                scale = np.exp(np.clip(log_s, -12.0, 2.0)).astype(np.float32)[:, None]
                q_i8 = np.clip(np.rint(arr / scale), -127, 127).astype(np.int8)
            else:
                amax = np.max(np.abs(arr), axis=1, keepdims=True)
                scale = np.where(amax > 1e-8, amax / 7.0, 1.0).astype(np.float32)
                inv_s = np.where(amax > 1e-8, 7.0 / np.maximum(amax, 1e-8), 0.0).astype(np.float32)
                q_i8 = np.clip(np.rint(arr * inv_s), -7, 7).astype(np.int8)
            q_list.append(q_i8)
            scale_list.append(scale.squeeze(1).astype(np.float16))
            q_names.append(k)
        else:
            rest_list.append(arr.astype(np.float16))

    all_q = np.concatenate([a.ravel() for a in q_list])
    _, cnts = np.unique(all_q, return_counts=True)
    probs = cnts.astype(np.float64) / max(all_q.size, 1)
    shannon_bpp = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
    zero_frac = float(np.mean(all_q == 0))
    max_abs_q = int(np.max(np.abs(all_q))) if all_q.size else 0

    if is_lsq_int8:
        # ZigZag encode signed int8 [-127..127] -> uint8 [0..254] so small magnitudes pack near 0 for LZMA/ANS!
        q32 = all_q.astype(np.int32)
        zz = ((q32 << 1) ^ (q32 >> 31)).astype(np.uint8)
        packed_q = zz.tobytes()
    else:
        u4 = (all_q.astype(np.int32) + 8).astype(np.uint8)
        if len(u4) % 2 == 1:
            u4 = np.concatenate([u4, np.array([8], dtype=np.uint8)])
        packed_q = (u4[0::2] | (u4[1::2] << 4)).tobytes()
    meta_raw = b"".join(a.tobytes() for a in scale_list) + b"".join(a.tobytes() for a in rest_list)

    comp_q = lzma.compress(packed_q, preset=6)
    comp_meta = lzma.compress(meta_raw, preset=6)
    comp_lzma = len(comp_q) + len(comp_meta)
    est_fx2v3 = int(round(all_q.size * shannon_bpp * 1.02 / 8.0)) + len(comp_meta)

    if out_packed_path is not None:
        out_packed_path.parent.mkdir(parents=True, exist_ok=True)
        out_packed_path.write_bytes(comp_q + comp_meta)

    return {
        "quant_mode": "lsq_int8" if is_lsq_int8 else "int4",
        "n_params": int(sum(a.size for k2, a in flat.items() if not k2.startswith("q_log_scales."))),
        "n_q_params": int(all_q.size),
        "n_q_tensors": len(q_names),
        "max_abs_q": max_abs_q,
        "shannon_bpp": shannon_bpp,
        "zero_frac": zero_frac,
        "comp_lzma_bytes": int(comp_lzma),
        "est_fx2v3_bytes": int(est_fx2v3),
        "best_weight_bytes": int(min(comp_lzma, est_fx2v3)),
    }


def save_checkpoint_npz(
    path: Path,
    params_host: dict[str, Any],
    cfg: TPULMConfig,
    meta: dict[str, Any],
    also_save_int4: bool = False,
) -> dict[str, Any]:
    """Save clean downloadable `.npz` checkpoint (+ optional exact INT4 or LSQ-INT8 arrays!)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = flatten_params_to_np(params_host)
    payload: dict[str, Any] = dict(flat)
    payload["__config_json__"] = np.array(json.dumps(asdict(cfg)), dtype=object)
    payload["__meta_json__"] = np.array(json.dumps(meta), dtype=object)

    wt_stats: dict[str, Any] = {}
    if also_save_int4:
        is_lsq_int8 = "q_log_scales" in params_host
        wt_stats = export_int4_stats_and_pack(params_host, out_packed_path=path.with_suffix(".h100w"))
        payload["__wt_stats_json__"] = np.array(json.dumps(wt_stats), dtype=object)
        prefix = "int8" if is_lsq_int8 else "int4"
        for k, arr in flat.items():
            if k.startswith("q_log_scales."):
                continue
            if (k in ("emb", "lm_head", "val_emb")) or (k.startswith("layer_") and arr.ndim == 2):
                if is_lsq_int8:
                    sc = np.exp(np.clip(flat[f"q_log_scales.{k}"], -12.0, 2.0)).astype(np.float32)[:, None]
                    payload[f"{prefix}_q.{k}"] = np.clip(np.rint(arr / sc), -127, 127).astype(np.int8)
                    payload[f"{prefix}_s.{k}"] = sc.squeeze(1)
                else:
                    amax = np.max(np.abs(arr), axis=1, keepdims=True)
                    sc = np.where(amax > 1e-8, amax / 7.0, 1.0).astype(np.float32)
                    inv_s = np.where(amax > 1e-8, 7.0 / np.maximum(amax, 1e-8), 0.0).astype(np.float32)
                    payload[f"{prefix}_q.{k}"] = np.clip(np.rint(arr * inv_s), -7, 7).astype(np.int8)
                    payload[f"{prefix}_s.{k}"] = sc.squeeze(1)

    # Atomic save via temp file so a disconnect NEVER corrupts best/last checkpoint!
    tmp_path = path.with_suffix(".tmp.npz")
    np.savez(tmp_path, **payload)
    tmp_path.replace(path)
    return wt_stats


def load_checkpoint_npz(path: Path) -> tuple[dict[str, Any], TPULMConfig, dict[str, Any]]:
    """Load saved `.npz` checkpoint back into `(params, cfg, meta)`."""
    data = np.load(path, allow_pickle=True)
    cfg = TPULMConfig(**json.loads(str(data["__config_json__"].item())))
    meta = json.loads(str(data["__meta_json__"].item()))
    flat = {k: data[k] for k in data.files if not k.startswith("__") and not k.startswith("int4_") and not k.startswith("int8_")}
    params = unflatten_np_to_params(flat, cfg)
    return params, cfg, meta
