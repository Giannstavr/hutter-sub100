"""Native Pipelined Mosaic TPU Pallas VMEM Kernel for Exact Chunkwise-128 Gated DeltaNet (KDA) — V2 Packed-DMA + VPU.

100% `(8, 128)` / `(128, 128)` Mosaic-TPU sublane-aligned with:
  - **Packed Contiguous DMAs** (`13 -> 5` DMAs in FWD, `18 -> 8` DMAs in BWD):
      * `qkv [M, Nc, 384, 128]` BF16 (1 contiguous 96 KB DMA instead of 3!)
      * `meta [M, Nc, 40, 128]` FP32 (`[G8, b8, eG8, egm8, egl8]`, 1 contiguous 20 KB DMA instead of 5!)
      * `osa [M, Nc, 384, 128]` BF16 (`[O, S_all, A_inv]`, 1 contiguous 96 KB DMA; `sa = osa[:,:,128:]` reused in BWD!)
      * `dqkv [M, Nc, 384, 128]` BF16 & `dgb [M, Nc, 16, 128]` FP32 (2 DMAs instead of 5!)
  - **TRUE Chunk-by-Chunk DMA Pipelining**: `grid=(M, Nc)`, `dimension_semantics=("parallel", "arbitrary")`,
    `pltpu.VMEM((128, 128), fp32)` scratch accumulator -> overlaps HBM DMA of chunk `c+1` with MXU compute of chunk `c`.
  - **ZERO Backward Matrix Inversion**: saves BF16 `A_inv` from Forward (-12 128x128 matmuls per chunk = -36% BWD FLOPs!).
  - **ZERO Padded `(8,128)` MXU Row-Sum Stalls**: uses Google FlashAttention's native FP32 VPU reduction idiom
    (`jnp.sum(m, axis=1)[:, None]` -> `(128, 1)`) accumulated entirely in FP32 on VPU, eliminating all 10 MXU stalls!
  - **ZERO Matmul XLU Transposes**: native MXU contractions (`_dot_nn`, `_dot_nt`, `_dot_tn`).
  - **Zero-Padding `[B, H, T, 128]` Interface (`bhtd=True`)**: avoids TPU `(3, 128) -> (8, 128)` 2.67x sublane bloat!
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    HAS_PALLAS_TPU = True
except Exception:  # pragma: no cover
    pl = None  # type: ignore
    pltpu = None  # type: ignore
    HAS_PALLAS_TPU = False


# ============================================================================
# Native MXU Contractions & Google-Idiom FP32 VPU Reductions
# ============================================================================
def _dot_nn(a: Any, b: Any) -> Any:
    return lax.dot_general(
        a.astype(jnp.bfloat16),
        b.astype(jnp.bfloat16),
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def _dot_nt(a: Any, b: Any) -> Any:
    return lax.dot_general(
        a.astype(jnp.bfloat16),
        b.astype(jnp.bfloat16),
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def _dot_tn(a: Any, b: Any) -> Any:
    return lax.dot_general(
        a.astype(jnp.bfloat16),
        b.astype(jnp.bfloat16),
        (((0,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def _rowsum_col(mat_128x128: Any) -> Any:
    """Native FP32 VPU row sum `sum_j mat[i, j]` -> `(128, 1)` (Google FlashAttention idiom, 0 MXU stall!)."""
    return jnp.sum(mat_128x128, axis=1)[:, None]


def _col128_to_8x128(col_128x1: Any) -> Any:
    """Convert `(128, 1)` FP32 column vector -> `(8, 128)` sublane-8 horizontal tile (1 transpose at end of chunk!)."""
    b128 = lax.broadcast_in_dim(col_128x1, (128, 128), (0, 1))
    return b128.T[0:8, :]


def _colsum_8x128(mat_128x128: Any) -> Any:
    """Native FP32 VPU column sum `sum_i mat[i, j]` -> `(8, 128)` (ZERO transpose, ZERO MXU stall!)."""
    cs = jnp.sum(mat_128x128, axis=0)[None, :]  # (1, 128)
    return lax.broadcast_in_dim(cs, (8, 128), (0, 1))


def _allsum_8x128(mat_128x128: Any) -> Any:
    """Native FP32 VPU total sum `sum_{i,j} mat[i, j]` -> `(8, 128)` (100% sublane-8, ZERO scalar/MXU!)."""
    cs8 = _colsum_8x128(mat_128x128)                # (8, 128)
    s8x1 = jnp.sum(cs8, axis=1)[:, None]            # (8, 1) sublane-8 aligned!
    return lax.broadcast_in_dim(s8x1, (8, 128), (0, 1))


def _make_fwd_masks_128() -> tuple[Any, Any, Any, list[Any]]:
    rows = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    cols = lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    tril = rows >= cols
    stril = rows > cols
    eye = (rows == cols).astype(jnp.bfloat16)
    mask1 = ((rows >> 1) == (cols >> 1)) & stril
    doubling_masks = [mask1]
    for sh in (1, 2, 3, 4, 5):
        m_mask = ((rows >> (sh + 1)) == (cols >> (sh + 1))) & (((rows >> sh) & 1) == 1) & (((cols >> sh) & 1) == 0)
        doubling_masks.append(m_mask)
    doubling_masks.append(((rows >> 6) == 1) & ((cols >> 6) == 0))
    return tril, stril, eye, doubling_masks


def _make_bwd_masks_128() -> tuple[Any, Any, Any]:
    rows = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    cols = lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    tril = rows >= cols
    stril = rows > cols
    last_lane = (lax.broadcasted_iota(jnp.int32, (8, 128), 1) == 127).astype(jnp.float32)
    return tril, stril, last_lane


def _inv_128_vmem(L_bf16: Any, eye: Any, dmasks: list[Any]) -> Any:
    z = jnp.bfloat16(0.0)
    inv = eye - jnp.where(dmasks[0], L_bf16, z)
    for k in range(1, len(dmasks)):
        A21 = jnp.where(dmasks[k], L_bf16, z)
        T = _dot_nn(A21, inv).astype(jnp.bfloat16)
        inv = (inv.astype(jnp.float32) - _dot_nn(inv, T)).astype(jnp.bfloat16)
    return inv


def _tile_8_to_row128(t_8x128: Any) -> Any:
    return jnp.tile(t_8x128, (16, 1))


# ============================================================================
# Exact Single-Chunk Forward & Backward Step (Packed VMEM Tiles + FP32 VPU!)
# ============================================================================
def _kda_chunk_fwd_step(
    q_c: Any, k_c: Any, v_c: Any,
    G_8: Any, b_8: Any, eG_8: Any, egm_8: Any, egl_8: Any,
    S: Any,
    tril: Any, stril: Any, eye: Any, dmasks: list[Any],
) -> tuple[Any, Any, Any, Any]:
    G_row = _tile_8_to_row128(G_8)
    G_col = G_row.T
    b_col = _tile_8_to_row128(b_8).T
    eG_col = _tile_8_to_row128(eG_8).T
    egm_col = _tile_8_to_row128(egm_8).T
    egl_mat = _tile_8_to_row128(egl_8)

    Gamma = jnp.where(tril, jnp.exp(jnp.where(tril, G_col - G_row, 0.0)), 0.0)
    KK = _dot_nt(k_c, k_c)
    L_s = jnp.where(stril, KK * Gamma * b_col, 0.0).astype(jnp.bfloat16)
    A_inv = _inv_128_vmem(L_s, eye, dmasks)

    rhs_u = (v_c.astype(jnp.float32) * b_col).astype(jnp.bfloat16)
    rhs_w = (k_c.astype(jnp.float32) * (b_col * eG_col)).astype(jnp.bfloat16)
    U = _dot_nn(A_inv, rhs_u).astype(jnp.bfloat16)
    W = _dot_nn(A_inv, rhs_w).astype(jnp.bfloat16)

    S_bf16 = S.astype(jnp.bfloat16)
    R = (U.astype(jnp.float32) - _dot_nn(W, S_bf16)).astype(jnp.bfloat16)
    QK = _dot_nt(q_c, k_c)
    M_intra = jnp.where(tril, QK * Gamma, 0.0).astype(jnp.bfloat16)
    Q_dec = (q_c.astype(jnp.float32) * eG_col).astype(jnp.bfloat16)
    O_c = (_dot_nn(Q_dec, S_bf16) + _dot_nn(M_intra, R)).astype(jnp.bfloat16)

    K_end = (k_c.astype(jnp.float32) * egm_col).astype(jnp.bfloat16)
    S_next = S * egl_mat + _dot_tn(K_end, R)
    return O_c, S_bf16, A_inv, S_next


def _kda_chunk_bwd_step(
    q_c: Any, k_c: Any, v_c: Any,
    G_8: Any, b_8: Any, eG_8: Any, egm_8: Any, egl_8: Any,
    S_in: Any, A_inv: Any, dO_c: Any, dS: Any,
    tril: Any, stril: Any, last_lane_8x128: Any,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Single `(128, 128)` chunk backward step — 0 inv, 0 matmul transposes, 0 MXU row-sum stalls!"""
    G_row = _tile_8_to_row128(G_8)
    G_col = G_row.T
    b_col = _tile_8_to_row128(b_8).T
    eG_col = _tile_8_to_row128(eG_8).T
    egm_col = _tile_8_to_row128(egm_8).T
    egl_mat = _tile_8_to_row128(egl_8)
    beG_col = b_col * eG_col

    # 1) Fast VMEM recompute of U, W, R, M_intra (uses saved `A_inv`!)
    Gamma = jnp.where(tril, jnp.exp(jnp.where(tril, G_col - G_row, 0.0)), 0.0)
    KK = _dot_nt(k_c, k_c)
    rhs_u_f = v_c.astype(jnp.float32) * b_col
    rhs_w_f = k_c.astype(jnp.float32) * beG_col
    U = _dot_nn(A_inv, rhs_u_f.astype(jnp.bfloat16)).astype(jnp.bfloat16)
    W = _dot_nn(A_inv, rhs_w_f.astype(jnp.bfloat16)).astype(jnp.bfloat16)
    R = (U.astype(jnp.float32) - _dot_nn(W, S_in)).astype(jnp.bfloat16)

    QK = _dot_nt(q_c, k_c)
    M_intra = jnp.where(tril, QK * Gamma, 0.0).astype(jnp.bfloat16)
    Q_dec = (q_c.astype(jnp.float32) * eG_col).astype(jnp.bfloat16)
    K_end = (k_c.astype(jnp.float32) * egm_col).astype(jnp.bfloat16)

    # 2) Backprop through O_c and S_out — accumulate ALL row sums as FP32 `(128, 1)` on VPU!
    dS_bf16 = dS.astype(jnp.bfloat16)
    dR = (_dot_tn(M_intra, dO_c) + _dot_nn(K_end, dS_bf16)).astype(jnp.bfloat16)

    dM_intra = jnp.where(tril, _dot_nt(dO_c, R), 0.0)
    dQK = (dM_intra * Gamma).astype(jnp.bfloat16)
    dGamma = dM_intra * QK

    dQ_dec = _dot_nt(dO_c, S_in)
    dq_c = _dot_nn(dQK, k_c) + dQ_dec * eG_col
    dG_col = _rowsum_col(dQ_dec * Q_dec.astype(jnp.float32))  # (128, 1) VPU!

    dK_end = _dot_nt(R, dS_bf16)
    dk_c = _dot_tn(dQK, q_c) + dK_end * egm_col
    d_gl_m_g_mat = dK_end * K_end.astype(jnp.float32)
    dG_col = dG_col - _rowsum_col(d_gl_m_g_mat)
    dG_last_8 = _allsum_8x128(dS * S_in.astype(jnp.float32) * egl_mat + d_gl_m_g_mat)

    # 3) Backprop through R = U - W @ S_in
    dU = dR
    dW = (-_dot_nt(dR, S_in)).astype(jnp.bfloat16)
    dS_next = dS * egl_mat + _dot_tn(Q_dec, dO_c) - _dot_tn(W, dR)

    # 4) Exact implicit diff through (I + L) [U, W] = [rhs_u, rhs_w]
    d_rhs_u = _dot_tn(A_inv, dU)
    d_rhs_w = _dot_tn(A_inv, dW)
    dL = jnp.where(
        stril,
        -(_dot_nt(d_rhs_u, U) + _dot_nt(d_rhs_w, W)),
        0.0,
    )

    # 5) Backprop through rhs_u, rhs_w, L, Gamma — ALL pure VPU FP32 `(128, 1)`!
    dv_c = d_rhs_u * b_col
    dk_c = dk_c + d_rhs_w * beG_col
    db_col = _rowsum_col(d_rhs_u * v_c.astype(jnp.float32) + d_rhs_w * (k_c.astype(jnp.float32) * eG_col))
    dG_col = dG_col + _rowsum_col(d_rhs_w * rhs_w_f)

    dKK = dL * (Gamma * b_col)
    dk_c = dk_c + _dot_nn(dKK + dKK.T, k_c)
    dGamma = dGamma + dL * (KK * b_col)
    db_col = db_col + _rowsum_col(dL * KK * Gamma)

    dG_diff = dGamma * Gamma
    dG_col = dG_col + _rowsum_col(dG_diff)

    # Convert final `(128, 1)` accumulators -> `(8, 128)` ONCE per chunk (2 transposes instead of 10 MXU stalls!)
    dG_8 = _col128_to_8x128(dG_col) - _colsum_8x128(dG_diff) + dG_last_8 * last_lane_8x128
    db_8 = _col128_to_8x128(db_col)
    return dq_c.astype(jnp.bfloat16), dk_c.astype(jnp.bfloat16), dv_c.astype(jnp.bfloat16), dG_8, db_8, dS_next


def _kda_single_head_fwd_body(qkv_all, meta_all, S0, Nc: int):
    tril, stril, eye, dmasks = _make_fwd_masks_128()
    S = S0.astype(jnp.float32)
    osa_list = []
    for c in range(Nc):
        qc, kc, vc = qkv_all[c, 0:128], qkv_all[c, 128:256], qkv_all[c, 256:384]
        mc = meta_all[c]
        O_c, S_bf16, A_inv, S = _kda_chunk_fwd_step(
            qc, kc, vc, mc[0:8], mc[8:16], mc[16:24], mc[24:32], mc[32:40],
            S, tril, stril, eye, dmasks,
        )
        osa_list.append(jnp.concatenate([O_c, S_bf16, A_inv], axis=0))
    return jnp.stack(osa_list, axis=0), S


def _kda_single_head_bwd_body(qkv_all, meta_all, sa_all, dO_all, dS_fin, Nc: int):
    tril, stril, last_lane = _make_bwd_masks_128()
    dS = dS_fin.astype(jnp.float32)
    dqkv_l: list[Any] = [None] * Nc
    dgb_l: list[Any] = [None] * Nc
    for c in range(Nc - 1, -1, -1):
        qc, kc, vc = qkv_all[c, 0:128], qkv_all[c, 128:256], qkv_all[c, 256:384]
        mc = meta_all[c]
        dq_c, dk_c, dv_c, dG_8, db_8, dS = _kda_chunk_bwd_step(
            qc, kc, vc, mc[0:8], mc[8:16], mc[16:24], mc[24:32], mc[32:40],
            sa_all[c, 0:128], sa_all[c, 128:256], dO_all[c], dS, tril, stril, last_lane,
        )
        dqkv_l[c] = jnp.concatenate([dq_c, dk_c, dv_c], axis=0)
        dgb_l[c] = jnp.concatenate([dG_8, db_8], axis=0)
    return jnp.stack(dqkv_l, 0), jnp.stack(dgb_l, 0), dS


# ============================================================================
# Native Packed-DMA Pipelined Mosaic TPU `pl.pallas_call` (`grid=(M, Nc)`)
# ============================================================================
def _make_pallas_fwd_fn(Nc: int) -> Any:
    def _fwd_kernel(qkv_ref, meta_ref, s0_ref, osa_ref, sf_ref, s_acc_ref):
        c = pl.program_id(1)
        @pl.when(c == 0)
        def _init_s():
            s_acc_ref[...] = s0_ref[...].astype(jnp.float32)

        tril, stril, eye, dmasks = _make_fwd_masks_128()
        S = s_acc_ref[...]
        O_c, S_bf16, A_inv, S_next = _kda_chunk_fwd_step(
            qkv_ref[0:128, :], qkv_ref[128:256, :], qkv_ref[256:384, :],
            meta_ref[0:8, :], meta_ref[8:16, :], meta_ref[16:24, :], meta_ref[24:32, :], meta_ref[32:40, :],
            S, tril, stril, eye, dmasks,
        )
        osa_ref[0:128, :] = O_c
        osa_ref[128:256, :] = S_bf16
        osa_ref[256:384, :] = A_inv
        s_acc_ref[...] = S_next

        @pl.when(c == Nc - 1)
        def _store_sf():
            sf_ref[...] = S_next

    def _run(qkv, meta, s0):
        M = qkv.shape[0]
        return pl.pallas_call(
            _fwd_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((M, Nc, 384, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((M, 128, 128), jnp.float32),
            ),
            grid=(M, Nc),
            in_specs=(
                pl.BlockSpec((None, None, 384, 128), lambda m, c: (m, c, 0, 0)),
                pl.BlockSpec((None, None, 40, 128), lambda m, c: (m, c, 0, 0)),
                pl.BlockSpec((None, 128, 128), lambda m, c: (m, 0, 0)),
            ),
            out_specs=(
                pl.BlockSpec((None, None, 384, 128), lambda m, c: (m, c, 0, 0)),
                pl.BlockSpec((None, 128, 128), lambda m, c: (m, 0, 0)),
            ),
            scratch_shapes=(pltpu.VMEM((128, 128), jnp.float32),),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        )(qkv, meta, s0)

    return _run


def _make_pallas_bwd_fn(Nc: int) -> Any:
    def _bwd_kernel(qkv_ref, meta_ref, sa_ref, dO_ref, dSf_ref, dqkv_ref, dgb_ref, dS0_ref, ds_acc_ref):
        cr = pl.program_id(1)
        @pl.when(cr == 0)
        def _init_ds():
            ds_acc_ref[...] = dSf_ref[...].astype(jnp.float32)

        tril, stril, last_lane = _make_bwd_masks_128()
        dS = ds_acc_ref[...]
        dq_c, dk_c, dv_c, dG_8, db_8, dS_next = _kda_chunk_bwd_step(
            qkv_ref[0:128, :], qkv_ref[128:256, :], qkv_ref[256:384, :],
            meta_ref[0:8, :], meta_ref[8:16, :], meta_ref[16:24, :], meta_ref[24:32, :], meta_ref[32:40, :],
            sa_ref[0:128, :], sa_ref[128:256, :], dO_ref[...], dS,
            tril, stril, last_lane,
        )
        dqkv_ref[0:128, :] = dq_c
        dqkv_ref[128:256, :] = dk_c
        dqkv_ref[256:384, :] = dv_c
        dgb_ref[0:8, :] = dG_8
        dgb_ref[8:16, :] = db_8
        ds_acc_ref[...] = dS_next

        @pl.when(cr == Nc - 1)
        def _store_ds0():
            dS0_ref[...] = dS_next

    def _run(qkv, meta, sa, dO, dSf):
        M = qkv.shape[0]
        return pl.pallas_call(
            _bwd_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((M, Nc, 384, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((M, Nc, 16, 128), jnp.float32),
                jax.ShapeDtypeStruct((M, 128, 128), jnp.float32),
            ),
            grid=(M, Nc),
            in_specs=(
                pl.BlockSpec((None, None, 384, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((None, None, 40, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((None, None, 256, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((None, None, 128, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((None, 128, 128), lambda m, cr: (m, 0, 0)),
            ),
            out_specs=(
                pl.BlockSpec((None, None, 384, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((None, None, 16, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((None, 128, 128), lambda m, cr: (m, 0, 0)),
            ),
            scratch_shapes=(pltpu.VMEM((128, 128), jnp.float32),),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        )(qkv, meta, sa, dO, dSf)

    return _run


_PALLAS_FWD_CACHE: dict[int, Any] = {}
_PALLAS_BWD_CACHE: dict[int, Any] = {}
_PALLAS_LOGGED = False


def _exec_core_fwd(qkv, meta, s0, use_pallas: bool):
    Nc = qkv.shape[1]
    if use_pallas:
        if Nc not in _PALLAS_FWD_CACHE:
            _PALLAS_FWD_CACHE[Nc] = _make_pallas_fwd_fn(Nc)
        return _PALLAS_FWD_CACHE[Nc](qkv, meta, s0)
    return jax.vmap(lambda *a: _kda_single_head_fwd_body(*a, Nc))(qkv, meta, s0)


def _exec_core_bwd(qkv, meta, sa, dO, dSf, use_pallas: bool):
    Nc = qkv.shape[1]
    if use_pallas:
        if Nc not in _PALLAS_BWD_CACHE:
            _PALLAS_BWD_CACHE[Nc] = _make_pallas_bwd_fn(Nc)
        return _PALLAS_BWD_CACHE[Nc](qkv, meta, sa, dO, dSf)
    return jax.vmap(lambda *a: _kda_single_head_bwd_body(*a, Nc))(qkv, meta, sa, dO, dSf)


@jax.custom_vjp
def _kda_pallas_core_tpu(qkv, meta, s0):
    osa, S_fin = _exec_core_fwd(qkv, meta, s0, use_pallas=True)
    return osa[:, :, 0:128, :], S_fin


def _kda_tpu_fwd(qkv, meta, s0):
    osa, S_fin = _exec_core_fwd(qkv, meta, s0, use_pallas=True)
    return (osa[:, :, 0:128, :], S_fin), (qkv, meta, osa[:, :, 128:384, :])


def _kda_tpu_bwd(res, g_out):
    qkv, meta, sa = res
    dO, dSf = g_out
    dqkv, dgb, dS0 = _exec_core_bwd(qkv, meta, sa, dO, dSf, use_pallas=True)
    # `meta` has `[G8, b8, eG8, egm8, egl8]` where the last 3 are stop_gradient; scale dG8/db8 by 1/8 for repeat-8!
    z_tail = jnp.zeros((meta.shape[0], meta.shape[1], 24, 128), dtype=jnp.float32)
    dmeta = jnp.concatenate([dgb * (1.0 / 8.0), z_tail], axis=2)
    return dqkv, dmeta, dS0


_kda_pallas_core_tpu.defvjp(_kda_tpu_fwd, _kda_tpu_bwd)


@jax.custom_vjp
def _kda_vmap_core_cpu(qkv, meta, s0):
    osa, S_fin = _exec_core_fwd(qkv, meta, s0, use_pallas=False)
    return osa[:, :, 0:128, :], S_fin


def _kda_cpu_fwd(qkv, meta, s0):
    osa, S_fin = _exec_core_fwd(qkv, meta, s0, use_pallas=False)
    return (osa[:, :, 0:128, :], S_fin), (qkv, meta, osa[:, :, 128:384, :])


def _kda_cpu_bwd(res, g_out):
    qkv, meta, sa = res
    dO, dSf = g_out
    dqkv, dgb, dS0 = _exec_core_bwd(qkv, meta, sa, dO, dSf, use_pallas=False)
    z_tail = jnp.zeros((meta.shape[0], meta.shape[1], 24, 128), dtype=jnp.float32)
    dmeta = jnp.concatenate([dgb * (1.0 / 8.0), z_tail], axis=2)
    return dqkv, dmeta, dS0


_kda_vmap_core_cpu.defvjp(_kda_cpu_fwd, _kda_cpu_bwd)


def can_use_pallas_kda(T: int, D: int, chunk_size: int) -> bool:
    if (not HAS_PALLAS_TPU) or (jax.default_backend() != "tpu"):
        return False
    return (D == 128) and (chunk_size == 128) and (T % 128 == 0)


def kda_pallas_vmem(
    q: Any,     # [B, T, H, 128] if bhtd=False else [B, H, T, 128]
    k: Any,     # same
    v: Any,     # same
    g: Any,     # [B, T, H] if bhtd=False else [B, H, T] (fp32 <= 0)
    beta: Any,  # same (fp32 in (0, 1))
    S0: Any,    # [B, H, 128, 128] fp32
    force_cpu_vmap: bool = False,
    bhtd: bool = False,
) -> tuple[Any, Any]:
    """Run exact Chunkwise-128 KDA inside TPU VMEM SRAM (V2 Packed-DMA + FP32 VPU reductions!)."""
    global _PALLAS_LOGGED
    if bhtd:
        B, H, T, D = q.shape
        assert D == 128 and T % 128 == 0
        Nc = T // 128
        M = B * H
        qc = q.reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        kc = k.reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        vc = v.reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        gc = g.reshape(M, Nc, 128).astype(jnp.float32)
        bc = beta.reshape(M, Nc, 128).astype(jnp.float32)
    else:
        B, T, H, D = q.shape
        assert D == 128 and T % 128 == 0
        Nc = T // 128
        M = B * H
        qc = q.transpose(0, 2, 1, 3).reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        kc = k.transpose(0, 2, 1, 3).reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        vc = v.transpose(0, 2, 1, 3).reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        gc = g.transpose(0, 2, 1).reshape(M, Nc, 128).astype(jnp.float32)
        bc = beta.transpose(0, 2, 1).reshape(M, Nc, 128).astype(jnp.float32)

    s0c = S0.reshape(M, 128, 128).astype(jnp.float32)
    qkv_p = jnp.concatenate([qc, kc, vc], axis=2)  # [M, Nc, 384, 128] bf16 (1 contiguous DMA!)

    # Pack [G8, b8, eG8, egm8, egl8] -> [M, Nc, 40, 128] fp32 (1 single 20 KB DMA instead of 5!)
    G = jnp.cumsum(gc, axis=-1)
    G8 = jnp.repeat(G[:, :, None, :], 8, axis=2)
    b8 = jnp.repeat(bc[:, :, None, :], 8, axis=2)
    eG8 = lax.stop_gradient(jnp.repeat(jnp.exp(G)[:, :, None, :], 8, axis=2))
    G_last = G[..., -1:]
    egm8 = lax.stop_gradient(jnp.repeat(jnp.exp(G_last - G)[:, :, None, :], 8, axis=2))
    egl8 = lax.stop_gradient(jnp.repeat(jnp.broadcast_to(jnp.exp(G_last), (M, Nc, 128))[:, :, None, :], 8, axis=2))
    meta_p = jnp.concatenate([G8, b8, eG8, egm8, egl8], axis=2)  # [M, Nc, 40, 128] fp32

    use_tpu = (not force_cpu_vmap) and can_use_pallas_kda(T, D, 128)
    if use_tpu and not _PALLAS_LOGGED:
        print(
            f"  [V3 Pallas KDA] Using V2 PACKED-DMA + FP32-VPU Mosaic TPU kernel (C=128, D=128, grid=({M},{Nc}), 5/8 DMAs)!",
            flush=True,
        )
        _PALLAS_LOGGED = True

    if use_tpu:
        O_all, S_fin = _kda_pallas_core_tpu(qkv_p, meta_p, s0c)
    else:
        O_all, S_fin = _kda_vmap_core_cpu(qkv_p, meta_p, s0c)

    if bhtd:
        O_out = O_all.reshape(B, H, T, 128)
    else:
        O_out = O_all.reshape(B, H, T, 128).transpose(0, 2, 1, 3)
    S_out = S_fin.reshape(B, H, 128, 128)
    return O_out, S_out
