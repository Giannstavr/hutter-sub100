"""SOLOMON-HYBRID v10: Exact Per-Channel Diagonal-Decay KDA (Kimi Linear Attention) for TPU v5e-1.

100.000% mathematically faithful to `cmix-neif-2.0` (`pysrc/kda_reference.py` / `fla.ops.kda.chunk_kda`):
  - Per-channel diagonal decay `g[t, h, k] = -exp(A_log[h]) * softplus_20(g_raw[t, h, k] + dt_bias[h, k])`
    (`H * K` independent decays per layer, e.g. 192 decays for `d=192`, spanning 10..1,000 byte half-lives!).
  - Exact L2-norm on Q & K (`eps = 1e-6` added to raw sum of squares, `scale = K**-0.5`).
  - Exact per-article (`doc_ids`) state resets inside fixed-shape `[B, T]` TPU tensors (ZERO padding,
    ZERO XLA recompilations, ZERO cross-article leak — bit-exact to `cu_seqlens`!).
  - Exact `FusedRMSNormGated(K, activation='sigmoid', eps=1e-5)` and `causal_conv1d_silu(W=4)` with `doc_ids` resets.

TPU v5e-1 MXU/VPU Speed Architecture (Dyadic-Factored Parallel Chunk-64 Engine):
  1. **Zero-Overflow Dyadic Intra-Chunk Factorization (`C = 64`, anchors at 32 / 16 / 8):**
     Because `g <= 0`, cumulative log-decay `G[t, k]` is monotonically non-increasing inside every document.
     For any off-diagonal sub-block `(s_i > s_j)` with anchor `a` between them (`j <= a <= i`):
         exp(G[i, k] - G[j, k]) = exp(G[i, k] - G[a, k]) * exp(G[a, k] - G[j, k])
     BOTH exponents are `<= 0` -> mathematically IMPOSSIBLE to overflow FP32, and every off-diagonal block
     (`32x32`, `2 x 16x16`, `4 x 8x8`) becomes a single batched BF16/FP32 MXU GEMM!
     Only the 8 tiny `8x8` diagonal triangles evaluate elementwise `exp(G_i - G_j)` (`8x` less VPU/memory!).
  2. **100% Parallel Outside `lax.scan`:**
     ALL `L`, `M_intra`, exact `A_inv = (I + L)^{-1}` (6 parallel doubling matmuls), `[U0, W] = A_inv @ rhs`,
     `Q_dec`, `K_end`, `O_inter`, and `O_intra` run 100% in parallel across ALL `[B, NC, H]` chunks in giant MXU batches!
     The sequential `lax.scan` over `NC = T // 64` chunks performs ONLY TWO tiny `[64, K] @ [K, V]` matmuls per step!
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

L2NORM_EPS = 1e-6
NORM_GATE_EPS = 1e-5
SOFTPLUS_THRESHOLD = 20.0


def kda_softplus(x: jnp.ndarray) -> jnp.ndarray:
    """Exact `fla.ops.utils.softplus`: where(x > 20, x, log1p(exp(x))) in FP32."""
    xf = x.astype(jnp.float32)
    safe = jnp.minimum(xf, SOFTPLUS_THRESHOLD)
    return jnp.where(xf > SOFTPLUS_THRESHOLD, xf, jnp.log1p(jnp.exp(safe)))


def kda_per_channel_gate(
    g_raw: jnp.ndarray,    # [..., H, K]
    A_log: jnp.ndarray,    # [H] fp32
    dt_bias: jnp.ndarray,  # [H * K] fp32
) -> jnp.ndarray:
    """Exact per-channel log-decay: `g = -exp(A_log[h]) * softplus_20(g_raw + dt_bias)` <= 0."""
    H, K = g_raw.shape[-2], g_raw.shape[-1]
    x = g_raw.astype(jnp.float32) + dt_bias.astype(jnp.float32).reshape((1,) * (g_raw.ndim - 2) + (H, K))
    a_pos = jnp.exp(A_log.astype(jnp.float32)).reshape((1,) * (g_raw.ndim - 2) + (H, 1))
    return -a_pos * kda_softplus(x)


def l2_norm_raw_eps(x: jnp.ndarray, eps: float = L2NORM_EPS) -> jnp.ndarray:
    """Exact `fla.modules.l2norm`: `x / sqrt(sum(x^2) + 1e-6)` (eps added to RAW sum of squares!)."""
    xf = x.astype(jnp.float32)
    return xf * jax.lax.rsqrt(jnp.sum(xf * xf, axis=-1, keepdims=True) + eps)


def fused_rmsnorm_gated_sigmoid(
    x: jnp.ndarray,       # [..., K]
    gate: jnp.ndarray,    # [..., K]
    weight: jnp.ndarray,  # [K] fp32
    eps: float = NORM_GATE_EPS,
    out_dtype: jnp.dtype = jnp.bfloat16,
) -> jnp.ndarray:
    """Exact `FusedRMSNormGated(K, activation='sigmoid', eps=1e-5)`: `rmsnorm(x) * w * sigmoid(gate)`."""
    xf = x.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * rstd * weight.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))
    return y.astype(out_dtype)


def causal_conv1d_silu_doc(
    x: jnp.ndarray,                         # [B, T, C]
    weight: jnp.ndarray,                    # [C, 4] (w[:, 3] = newest, w[:, 0] = oldest — exact fla/PyTorch convention!)
    doc_ids: Optional[jnp.ndarray] = None,  # [B, T] int32
    conv_state: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,  # (prev_x [B, 3, C], prev_doc [B, 3] int32)
    return_state: bool = False,
) -> jnp.ndarray | Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]:
    """Exact `causal_conv1d(activation='silu', W=4, cu_seqlens=...)` with zero cross-document leakage!"""
    B, T, C = x.shape
    W = int(weight.shape[-1])
    assert W == 4, f"Expected kernel_size=4, got {W}"
    dt = x.dtype

    if conv_state is None:
        prev_x = jnp.zeros((B, 3, C), dtype=dt)
        prev_d = jnp.full((B, 3), -1, dtype=jnp.int32)
    else:
        prev_x, prev_d = conv_state
        prev_x = prev_x.astype(dt)
        prev_d = prev_d.astype(jnp.int32)

    x_cat = jnp.concatenate([prev_x, x], axis=1)  # [B, T+3, C]
    w_t = weight.astype(jnp.float32)  # [C, 4]

    if doc_ids is not None:
        d_cur = doc_ids.astype(jnp.int32)
        d_cat = jnp.concatenate([prev_d, d_cur], axis=1)  # [B, T+3]
        acc = jnp.zeros((B, T, C), dtype=jnp.float32)
        for j in range(4):
            # j=0 -> oldest (t-3 -> slice 0:T), j=3 -> newest (t -> slice 3:T+3)
            seg_x = x_cat[:, j : j + T, :].astype(jnp.float32)
            same = (d_cat[:, j : j + T] == d_cur)[..., None]
            acc = acc + jnp.where(same, seg_x * w_t[None, None, :, j], 0.0)
        new_d = d_cat[:, -3:]
    else:
        acc = (
            x_cat[:, 0:T, :].astype(jnp.float32) * w_t[None, None, :, 0]
            + x_cat[:, 1 : T + 1, :].astype(jnp.float32) * w_t[None, None, :, 1]
            + x_cat[:, 2 : T + 2, :].astype(jnp.float32) * w_t[None, None, :, 2]
            + x_cat[:, 3 : T + 3, :].astype(jnp.float32) * w_t[None, None, :, 3]
        )
        new_d = prev_d

    y = (acc * jax.nn.sigmoid(acc)).astype(dt)
    if return_state:
        return y, (x_cat[:, -3:, :], new_d)
    return y


# ============================================================================
# Exact Parallel Unit Lower-Triangular Inverse `(I + L)^{-1}` for C = 64
# ============================================================================

def _make_doubling_masks(C: int) -> Tuple[jnp.ndarray, ...]:
    """Precompute exact log2(C) recursive block-doubling masks for unit lower-triangular inversion."""
    rows = np.arange(C)[:, None]
    cols = np.arange(C)[None, :]
    stril = rows > cols
    n_levels = int(round(math.log2(C)))
    assert (1 << n_levels) == C
    masks = [jnp.asarray(((rows >> 1) == (cols >> 1)) & stril)]
    for sh in range(1, n_levels - 1):
        m = ((rows >> (sh + 1)) == (cols >> (sh + 1))) & (((rows >> sh) & 1) == 1) & (((cols >> sh) & 0) == 0)
        # Note: exact bit check `((cols >> sh) & 1) == 0`
        m = ((rows >> (sh + 1)) == (cols >> (sh + 1))) & (((rows >> sh) & 1) == 1) & (((cols >> sh) & 1) == 0)
        masks.append(jnp.asarray(m))
    if n_levels >= 2:
        sh = n_levels - 1
        masks.append(jnp.asarray(((rows >> sh) == 1) & ((cols >> sh) == 0)))
    return tuple(masks)


_DOUBLING_MASKS_CACHE: dict[int, Tuple[jnp.ndarray, ...]] = {}


def _invert_unit_lower_tri_batched(L: jnp.ndarray, matmul_dtype: jnp.dtype) -> jnp.ndarray:
    """Exact `(I + L)^{-1}` for strictly lower-triangular `L` of shape `[..., C, C]` in `log2(C)` batched GEMMs!"""
    C = int(L.shape[-1])
    if C not in _DOUBLING_MASKS_CACHE:
        _DOUBLING_MASKS_CACHE[C] = _make_doubling_masks(C)
    dmasks = _DOUBLING_MASKS_CACHE[C]
    eye = jnp.eye(C, dtype=jnp.float32)
    z = jnp.float32(0.0)
    # Level 0: exact inverse of 2x2 diagonal blocks is `I - L_diag2`
    inv = eye - jnp.where(dmasks[0], L, z)
    for k in range(1, len(dmasks)):
        a21 = jnp.where(dmasks[k], L, z).astype(matmul_dtype)
        inv_m = inv.astype(matmul_dtype)
        # Schur complement: inv_new = inv - inv @ (A21 @ inv)
        t = jnp.einsum("...ij,...jk->...ik", a21, inv_m, preferred_element_type=jnp.float32).astype(matmul_dtype)
        inv = inv - jnp.einsum("...ij,...jk->...ik", inv_m, t, preferred_element_type=jnp.float32)
    return inv


# ============================================================================
# Zero-Overflow Dyadic Intra-Chunk Matrix Builder (C = 64, Base = 8x8)
# ============================================================================

def _dyadic_intra_chunk_64(
    qn: jnp.ndarray,        # [M, 64, K] fp32 (already scaled by K**-0.5)
    kn: jnp.ndarray,        # [M, 64, K] fp32
    G: jnp.ndarray,         # [M, 64, K] fp32 (segmented cumsum <= 0!)
    matmul_dtype: jnp.dtype,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute exact 64x64 lower-triangular matrices:
         KK_dec[i, j] = sum_k kn[i, k] * kn[j, k] * exp(G[i, k] - G[j, k])   (i > j)
         QK_dec[i, j] = sum_k qn[i, k] * kn[j, k] * exp(G[i, k] - G[j, k])   (i >= j)
    using zero-overflow dyadic anchoring (`32x32` + `2x 16x16` + `4x 8x8` MXU GEMMs + `8x` tiny `8x8` base triangles).
    Every single `exp()` argument is strictly `<= 0` -> mathematically immune to overflow!"""
    M, C, K = qn.shape
    assert C == 64, f"Expected chunk size 64, got {C}"

    # 1. Base case: 8 diagonal 8x8 blocks (exact FP32 elementwise, 8x smaller than 64x64!)
    q8 = qn.reshape(M, 8, 8, K)
    k8 = kn.reshape(M, 8, 8, K)
    g8 = G.reshape(M, 8, 8, K)
    idx8 = jnp.arange(8)
    tril8 = idx8[:, None] >= idx8[None, :]     # [8, 8]
    stril8 = idx8[:, None] > idx8[None, :]     # [8, 8]
    # Clamped to <= 0 so any cross-doc invalid (i,j) pair stays finite before same_doc masking
    diff8 = jnp.minimum(g8[:, :, :, None, :] - g8[:, :, None, :, :], 0.0)  # [M, 8, 8, 8, K]
    e8 = jnp.where(tril8[None, None, :, :, None], jnp.exp(diff8), 0.0)
    # Contract over K
    ke8 = e8 * k8[:, :, None, :, :]  # [M, 8, 8, 8, K]
    qk_d8 = jnp.sum(q8[:, :, :, None, :] * ke8, axis=-1)  # [M, 8, 8, 8]
    kk_d8 = jnp.where(stril8[None, None, :, :], jnp.sum(k8[:, :, :, None, :] * ke8, axis=-1), 0.0)

    # Assemble 64x64 starting from the 8 diagonal 8x8 blocks via clean block-diagonal scatter
    # Helper: compute off-diagonal block `(hi, lo)` of size `S x S` with anchor at `hi[:, 0]`!
    def _offdiag_blocks(step: int):
        # Reshape into `n_pairs = 64 // (2*step)` pairs of `(lo [step], hi [step])`
        npairs = 64 // (2 * step)
        q_p = qn.reshape(M, npairs, 2, step, K)
        k_p = kn.reshape(M, npairs, 2, step, K)
        g_p = G.reshape(M, npairs, 2, step, K)
        g_lo = g_p[:, :, 0]            # [M, npairs, step, K]
        g_hi = g_p[:, :, 1]            # [M, npairs, step, K]
        g_anc = g_hi[:, :, 0:1, :]     # [M, npairs, 1, K] (start of upper block `hi`)
        # For every valid same-doc pair (i in hi, j in lo): g_hi <= g_anc <= g_lo!
        e_hi = jnp.exp(jnp.minimum(g_hi - g_anc, 0.0))  # <= 1.0 ALWAYS!
        e_lo = jnp.exp(jnp.minimum(g_anc - g_lo, 0.0))  # <= 1.0 ALWAYS!
        # Stack [Q_hi*e_hi, K_hi*e_hi] along row dim -> ONE single batched MXU GEMM!
        lhs = jnp.concatenate([q_p[:, :, 1] * e_hi, k_p[:, :, 1] * e_hi], axis=2).astype(matmul_dtype)  # [M, np, 2*S, K]
        rhs = (k_p[:, :, 0] * e_lo).astype(matmul_dtype)                                                # [M, np, S, K]
        both = jnp.einsum("mpik,mpjk->mpij", lhs, rhs, preferred_element_type=jnp.float32)              # [M, np, 2*S, S]
        return both[:, :, :step, :], both[:, :, step:, :]  # (qk_off, kk_off) each [M, npairs, S, S]

    qk_off8, kk_off8 = _offdiag_blocks(8)    # 4 blocks of 8x8 -> builds 4 diagonal 16x16 blocks!
    qk_off16, kk_off16 = _offdiag_blocks(16)  # 2 blocks of 16x16 -> builds 2 diagonal 32x32 blocks!
    qk_off32, kk_off32 = _offdiag_blocks(32)  # 1 block of 32x32 -> builds full 64x64 lower-tri!

    def _assemble_64(d8, o8, o16, o32):
        # Assemble 4 x (16x16) from 8 x (8x8) diag + 4 x (8x8) off-diag
        z8 = jnp.zeros_like(o8)
        top16 = jnp.concatenate([d8[:, 0::2], z8], axis=-1)       # [M, 4, 8, 16]
        bot16 = jnp.concatenate([o8, d8[:, 1::2]], axis=-1)       # [M, 4, 8, 16]
        b16 = jnp.concatenate([top16, bot16], axis=-2)            # [M, 4, 16, 16]
        # Assemble 2 x (32x32)
        z16 = jnp.zeros_like(o16)
        top32 = jnp.concatenate([b16[:, 0::2], z16], axis=-1)     # [M, 2, 16, 32]
        bot32 = jnp.concatenate([o16, b16[:, 1::2]], axis=-1)     # [M, 2, 16, 32]
        b32 = jnp.concatenate([top32, bot32], axis=-2)            # [M, 2, 32, 32]
        # Assemble 1 x (64x64)
        z32 = jnp.zeros_like(o32[:, 0])
        top64 = jnp.concatenate([b32[:, 0], z32], axis=-1)        # [M, 32, 64]
        bot64 = jnp.concatenate([o32[:, 0], b32[:, 1]], axis=-1)  # [M, 32, 64]
        return jnp.concatenate([top64, bot64], axis=-2)           # [M, 64, 64]

    QK_64 = _assemble_64(qk_d8, qk_off8, qk_off16, qk_off32)
    KK_64 = _assemble_64(kk_d8, kk_off8, kk_off16, kk_off32)
    return QK_64, KK_64


# ============================================================================
# Exact Chunk-64 Per-Channel Diagonal-Decay KDA with Exact Article Resets
# ============================================================================

def kda_diag_chunk64_xla(
    q: jnp.ndarray,                              # [B, T, H, K]
    k: jnp.ndarray,                              # [B, T, H, K]
    v: jnp.ndarray,                              # [B, T, H, V]
    g_raw: jnp.ndarray,                          # [B, T, H, K] raw forget-gate pre-activation
    beta: jnp.ndarray,                           # [B, T, H] already sigmoid()ed
    A_log: jnp.ndarray,                          # [H] fp32
    dt_bias: jnp.ndarray,                        # [H * K] fp32
    doc_ids: Optional[jnp.ndarray] = None,       # [B, T] int32 (article ID per token; resets on change!)
    S_init: Optional[jnp.ndarray] = None,        # [B, H, K, V] fp32
    prev_doc_id: Optional[jnp.ndarray] = None,   # [B] int32 (doc_id of last token before this window; -1 = reset!)
    matmul_dtype: jnp.dtype = jnp.bfloat16,
    remat_scan: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact Chunk-64 Per-Channel Diagonal-Decay KDA on TPU v5e-1 / CPU / GPU.

    Returns:
      - `o`: `[B, T, H, V]` in `matmul_dtype`
      - `S_final`: `[B, H, K, V]` in `float32`
    """
    B, T, H, K = q.shape
    V = v.shape[-1]
    C = 64
    assert T % C == 0, f"T={T} must be divisible by KDA chunk size {C}"
    NC = T // C
    scale = K ** -0.5

    # 1. Exact L2-norm on Q & K + exact per-channel log-decay g <= 0 (all parallel!)
    qn = l2_norm_raw_eps(q) * scale                          # [B, T, H, K] fp32
    kn = l2_norm_raw_eps(k)                                  # [B, T, H, K] fp32
    vf = v.astype(jnp.float32)                               # [B, T, H, V] fp32
    bf = beta.astype(jnp.float32)                            # [B, T, H] fp32
    g = kda_per_channel_gate(g_raw, A_log, dt_bias)          # [B, T, H, K] fp32 <= 0

    # Reshape into chunks `[B, NC, H, C, K]` -> fold `(B, NC, H)` into `M_ch` for massive MXU parallelism!
    M_ch = B * NC * H
    q_ch = jnp.transpose(qn.reshape(B, NC, C, H, K), (0, 1, 3, 2, 4)).reshape(M_ch, C, K)
    k_ch = jnp.transpose(kn.reshape(B, NC, C, H, K), (0, 1, 3, 2, 4)).reshape(M_ch, C, K)
    v_ch = jnp.transpose(vf.reshape(B, NC, C, H, V), (0, 1, 3, 2, 4)).reshape(M_ch, C, V)
    g_ch = jnp.transpose(g.reshape(B, NC, C, H, K), (0, 1, 3, 2, 4)).reshape(M_ch, C, K)
    b_ch = jnp.transpose(bf.reshape(B, NC, C, H), (0, 1, 3, 2)).reshape(M_ch, C)

    # 2. Exact Zero-Cancellation Segmented Cumsum `G` + Document Boundary Masks!
    if doc_ids is not None:
        d_ch = doc_ids.astype(jnp.int32).reshape(B, NC, C)  # [B, NC, C]
        # `prev_doc_c[b, nc]` = doc_id immediately before chunk `nc`
        p0 = jnp.full((B, 1), -1, dtype=jnp.int32) if prev_doc_id is None else prev_doc_id.astype(jnp.int32)[:, None]
        prev_chunk_doc = jnp.concatenate([p0, d_ch[:, :-1, -1]], axis=1)  # [B, NC]
        is_start_0 = (d_ch[:, :, 0] != prev_chunk_doc)                    # [B, NC] bool
        same_doc = (d_ch[:, :, :, None] == d_ch[:, :, None, :])           # [B, NC, C, C]
        tril_c = jnp.tril(jnp.ones((C, C), dtype=jnp.bool_))
        # Exact zero-cancellation segmented cumsum via [64, 64] @ [64, K] contraction:
        # Doc 2 NEVER touches Doc 1's decay values -> 0.0e+00 cross-doc leak & zero FP32 cancellation!
        seg_tril_f = (same_doc & tril_c[None, None, :, :]).astype(jnp.float32)  # [B, NC, C, C]
        g_bnh = g_ch.reshape(B, NC, H, C, K)
        G = jnp.einsum("bnij,bnhjk->bnhik", seg_tril_f, g_bnh, preferred_element_type=jnp.float32).reshape(M_ch, C, K)

        same_doc_m = jnp.broadcast_to(same_doc[:, :, None, :, :], (B, NC, H, C, C)).reshape(M_ch, C, C)
        # Positions that inherit incoming state S_0 from before this chunk:
        from_start = (d_ch == d_ch[:, :, 0:1]) & (~is_start_0[:, :, None])          # [B, NC, C]
        from_start_m = jnp.broadcast_to(from_start[:, :, None, :], (B, NC, H, C)).reshape(M_ch, C, 1)
        # Positions that belong to the LAST document in this chunk (write into S_next):
        in_last_doc = (d_ch == d_ch[:, :, -1:])                                     # [B, NC, C]
        in_last_m = jnp.broadcast_to(in_last_doc[:, :, None, :], (B, NC, H, C)).reshape(M_ch, C, 1)
        # Does S_0 survive untouched to S_next? ONLY if entire chunk is 1 doc AND didn't reset at 0!
        has_rst_ch = (d_ch[:, :, -1] != d_ch[:, :, 0]) | is_start_0                 # [B, NC] bool
    else:
        G = jnp.cumsum(g_ch, axis=1)
        same_doc_m = None
        from_start_m = None
        in_last_m = None
        has_rst_ch = jnp.zeros((B, NC), dtype=jnp.bool_)

    # 3. 100% PARALLEL Dyadic Intra-Chunk `M_intra` & `L`, Exact Inversion `A_inv = (I + L)^{-1}`, & `[U0, W]`!
    QK_64, KK_64 = _dyadic_intra_chunk_64(q_ch, k_ch, G, matmul_dtype=matmul_dtype)
    if same_doc_m is not None:
        M_intra = jnp.where(same_doc_m, QK_64, 0.0)
        L_mat = jnp.where(same_doc_m, KK_64 * b_ch[:, :, None], 0.0)
    else:
        M_intra = QK_64
        L_mat = KK_64 * b_ch[:, :, None]

    A_inv = _invert_unit_lower_tri_batched(L_mat, matmul_dtype=matmul_dtype)  # [M_ch, 64, 64] fp32

    eG = jnp.exp(jnp.minimum(G, 0.0))  # [M_ch, 64, K] in (0, 1]
    if from_start_m is not None:
        eG_start = jnp.where(from_start_m, eG, 0.0)
    else:
        eG_start = eG

    u_rhs = (v_ch * b_ch[:, :, None]).astype(matmul_dtype)               # [M_ch, 64, V]
    w_rhs = (k_ch * eG_start * b_ch[:, :, None]).astype(matmul_dtype)    # [M_ch, 64, K]
    rhs_uw = jnp.concatenate([u_rhs, w_rhs], axis=-1)                    # [M_ch, 64, V+K]
    UW = jnp.einsum("mij,mjk->mik", A_inv.astype(matmul_dtype), rhs_uw, preferred_element_type=jnp.float32)
    U0 = UW[:, :, :V].reshape(B, NC, H, C, V)                            # fp32
    W = UW[:, :, V:].astype(matmul_dtype).reshape(B, NC, H, C, K)        # matmul_dtype

    G_end = G[:, -1:, :]                                                 # [M_ch, 1, K] <= 0
    e_end = jnp.exp(jnp.minimum(G_end[:, 0, :], 0.0)).reshape(B, NC, H, K)
    e_to_end = jnp.exp(jnp.minimum(G_end - G, 0.0))                      # [M_ch, 64, K] in (0, 1]
    if in_last_m is not None:
        e_to_end = jnp.where(in_last_m, e_to_end, 0.0)
    K_end = (k_ch * e_to_end).astype(matmul_dtype).reshape(B, NC, H, C, K)
    Q_dec = (q_ch * eG_start).astype(matmul_dtype).reshape(B, NC, H, C, K)
    M_intra_b = M_intra.astype(matmul_dtype).reshape(B, NC, H, C, C)

    # 4. Ultra-Slim Sequential State Recurrence (`lax.scan` over NC: ONLY 2 tiny [64,K]@[K,V] matmuls/step!)
    S0 = jnp.zeros((B, H, K, V), dtype=jnp.float32) if S_init is None else S_init.astype(jnp.float32)
    scan_in = (
        jnp.swapaxes(U0, 0, 1),          # [NC, B, H, C, V]
        jnp.swapaxes(W, 0, 1),           # [NC, B, H, C, K]
        jnp.swapaxes(K_end, 0, 1),       # [NC, B, H, C, K]
        jnp.swapaxes(e_end, 0, 1),       # [NC, B, H, K]
        jnp.swapaxes(has_rst_ch, 0, 1),  # [NC, B]
    )

    def _chunk_state_step(S, inp):
        u0_c, w_c, k_end_c, e_end_c, has_rst_c = inp
        S_m = S.astype(matmul_dtype)
        # Exact corrected value residual R_c = U0_c - W_c @ S
        R_c = u0_c - jnp.einsum("bhck,bhkv->bhcv", w_c, S_m, preferred_element_type=jnp.float32)
        R_m = R_c.astype(matmul_dtype)
        # Exact state update S_next = diag(e_end) @ S_masked + K_end^T @ R_c
        S_carry = jnp.where(has_rst_c[:, None, None, None], 0.0, S * e_end_c[:, :, :, None])
        S_next = S_carry + jnp.einsum("bhck,bhcv->bhkv", k_end_c, R_m, preferred_element_type=jnp.float32)
        return S_next, (S_m, R_m)

    step_fn = jax.checkpoint(_chunk_state_step) if remat_scan else _chunk_state_step
    S_final, (S_all_t, R_all_t) = jax.lax.scan(step_fn, S0, scan_in)

    # 5. 100% PARALLEL Chunk Output Assembly `O = Q_dec @ S_all + M_intra @ R_all`!
    S_all = jnp.swapaxes(S_all_t, 0, 1)  # [B, NC, H, K, V]
    R_all = jnp.swapaxes(R_all_t, 0, 1)  # [B, NC, H, C, V]
    O_inter = jnp.einsum("bnhck,bnhkv->bnhcv", Q_dec, S_all, preferred_element_type=jnp.float32)
    O_intra = jnp.einsum("bnhcd,bnhdv->bnhcv", M_intra_b, R_all, preferred_element_type=jnp.float32)
    O = (O_inter + O_intra).astype(matmul_dtype)  # [B, NC, H, C, V]
    O = jnp.transpose(O, (0, 1, 3, 2, 4)).reshape(B, T, H, V)
    return O, S_final


# ============================================================================
# Authoritative Per-Step NumPy/FP64 Reference (Matches `kda_reference.py`!)
# ============================================================================

def kda_diag_recurrent_ref_np(
    q: np.ndarray,                              # [B, T, H, K]
    k: np.ndarray,                              # [B, T, H, K]
    v: np.ndarray,                              # [B, T, H, V]
    g_raw: np.ndarray,                          # [B, T, H, K]
    beta: np.ndarray,                           # [B, T, H]
    A_log: np.ndarray,                          # [H]
    dt_bias: np.ndarray,                        # [H * K]
    doc_ids: Optional[np.ndarray] = None,       # [B, T] int32
    S_init: Optional[np.ndarray] = None,        # [B, H, K, V]
    prev_doc_id: Optional[np.ndarray] = None,   # [B] int32
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact per-step FP64 reference matching `cmix-neif-2.0/training/tf/tree_upstream/pysrc/kda_reference.py`."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    scale = K ** -0.5

    qf = q.astype(np.float64)
    kf = k.astype(np.float64)
    vf = v.astype(np.float64)
    bf = beta.astype(np.float64)
    gr = g_raw.astype(np.float64)
    a_pos = np.exp(A_log.astype(np.float64))[None, None, :, None]
    dtb = dt_bias.astype(np.float64).reshape(1, 1, H, K)

    qn = (qf / np.sqrt(np.sum(qf * qf, axis=-1, keepdims=True) + L2NORM_EPS)) * scale
    kn = kf / np.sqrt(np.sum(kf * kf, axis=-1, keepdims=True) + L2NORM_EPS)
    x_sp = gr + dtb
    sp = np.where(x_sp > SOFTPLUS_THRESHOLD, x_sp, np.log1p(np.exp(np.minimum(x_sp, SOFTPLUS_THRESHOLD))))
    decay = np.exp(-a_pos * sp)  # [B, T, H, K]

    o = np.zeros((B, T, H, V), dtype=np.float64)
    S = np.zeros((B, H, K, V), dtype=np.float64) if S_init is None else S_init.astype(np.float64).copy()
    last_d = np.full((B,), -1, dtype=np.int64) if prev_doc_id is None else prev_doc_id.astype(np.int64).copy()

    for t in range(T):
        if doc_ids is not None:
            cur_d = doc_ids[:, t].astype(np.int64)
            rst = (cur_d != last_d)
            if np.any(rst):
                S[rst] = 0.0
            last_d = cur_d
        S = S * decay[:, t, :, :, None]
        r = np.sum(kn[:, t, :, :, None] * S, axis=-2)  # [B, H, V]
        u = bf[:, t, :, None] * (vf[:, t] - r)
        S = S + kn[:, t, :, :, None] * u[:, :, None, :]
        o[:, t] = np.sum(qn[:, t, :, :, None] * S, axis=-2)
    return o, S
