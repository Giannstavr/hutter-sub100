"""Native Pipelined Mosaic TPU Pallas VMEM Kernel for Exact Chunkwise-128 Gated DeltaNet (KDA) — V3 Multi-Head ILP + Fused 128x256 MXU.

Key TPU v5e-1 architectural optimizations:
  - **Multi-Head ILP (`bm=2` or `bm=4` heads interleaved per grid step)**:
      * Breaks the MXU pipeline-latency stall inside `_inv_128_vmem` and the KDA matmul chain by interleaving
        `bm` independent heads across every stage (`grid=(M // bm, Nc)` -> `bm`-times larger contiguous DMA bursts
        and `bm`-times fewer DMA setups + amortized masks!).
  - **Fused `128x256` MXU Matmuls** (doubles systolic-array RHS/LHS reuse & eliminates intermediate FP32 adds):
      * Forward: `A_inv @ [rhs_u, rhs_w]` (1x `128x256` instead of 2x `128x128`),
                 `[Q_dec, M_intra] @ [S; R]` (1x `128x256 @ 256x128` instead of 2x `128x128` + add!).
      * Backward: `A_inv^T @ [dU, dW]` (1x `128x256`),
                  `[d_rhs_u, d_rhs_w] @ [U, W]^T` (1x `128x256 @ 256x128`),
                  `[M_intra^T, K_end] @ [dO; dS]` (1x `128x256 @ 256x128`),
                  `[Q_dec^T, -W^T] @ [dO; dR]` (1x `128x256 @ 256x128`).
  - **Packed Contiguous DMAs** (`5` DMAs in FWD, `8` DMAs in BWD) + **Saved BF16 `A_inv`** (0 backward inversion!).
  - **Native FP32 VPU Row/Col/All Reductions** (Google FlashAttention idiom, 0 MXU row-sum stalls!).
  - **Zero-Padding `[B, H, T, 128]` & `[M, T]` Interface (`bhtd=True`)**.
"""

from __future__ import annotations

import os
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
    return jnp.sum(mat_128x128, axis=1)[:, None]


def _col128_to_8x128(col_128x1: Any) -> Any:
    return lax.broadcast_in_dim(col_128x1, (128, 128), (0, 1)).T[0:8, :]


def _colsum_8x128(mat_128x128: Any) -> Any:
    return lax.broadcast_in_dim(jnp.sum(mat_128x128, axis=0)[None, :], (8, 128), (0, 1))


def _allsum_8x128(mat_128x128: Any) -> Any:
    cs8 = _colsum_8x128(mat_128x128)
    return lax.broadcast_in_dim(jnp.sum(cs8, axis=1)[:, None], (8, 128), (0, 1))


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


def _inv_128_vmem_multi(L_list: list[Any], eye: Any, dmasks: list[Any]) -> list[Any]:
    """Interleaved multi-head `(I + L)^{-1}` across `bm` heads -> breaks MXU pipeline latency bubbles!"""
    z = jnp.bfloat16(0.0)
    invs = [eye - jnp.where(dmasks[0], L, z) for L in L_list]
    for k in range(1, len(dmasks)):
        mk = dmasks[k]
        A21s = [jnp.where(mk, L, z) for L in L_list]
        Ts = [_dot_nn(a21, iv).astype(jnp.bfloat16) for a21, iv in zip(A21s, invs)]
        invs = [(iv.astype(jnp.float32) - _dot_nn(iv, t)).astype(jnp.bfloat16) for iv, t in zip(invs, Ts)]
    return invs


def _tile_8_to_row128(t_8x128: Any) -> Any:
    return jnp.tile(t_8x128, (16, 1))


# ============================================================================
# Interleaved Multi-Head Forward & Backward Chunk Steps (Fused 128x256 MXU!)
# ============================================================================
def _kda_chunk_fwd_multi(
    qs: list[Any], ks: list[Any], vs: list[Any],
    Gs: list[Any], bs: list[Any], eGs: list[Any], egms: list[Any], egls: list[Any],
    Ss: list[Any],
    tril: Any, stril: Any, eye: Any, dmasks: list[Any],
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    bm = len(qs)
    Gammas, b_cols, eG_cols, egm_cols, egl_mats, L_list = [], [], [], [], [], []
    for h in range(bm):
        G_row = _tile_8_to_row128(Gs[h])
        G_col = G_row.T
        b_col = _tile_8_to_row128(bs[h]).T
        eG_col = _tile_8_to_row128(eGs[h]).T
        egm_col = _tile_8_to_row128(egms[h]).T
        egl_mat = _tile_8_to_row128(egls[h])
        Gamma = jnp.where(tril, jnp.exp(jnp.where(tril, G_col - G_row, 0.0)), 0.0)
        KK = _dot_nt(ks[h], ks[h])
        L_s = jnp.where(stril, KK * Gamma * b_col, 0.0).astype(jnp.bfloat16)
        Gammas.append(Gamma)
        b_cols.append(b_col)
        eG_cols.append(eG_col)
        egm_cols.append(egm_col)
        egl_mats.append(egl_mat)
        L_list.append(L_s)

    # Interleaved block-doubling across all `bm` heads simultaneously!
    A_invs = _inv_128_vmem_multi(L_list, eye, dmasks)

    Os, S_bf16s, S_nexts = [], [], []
    for h in range(bm):
        rhs_u = (vs[h].astype(jnp.float32) * b_cols[h]).astype(jnp.bfloat16)
        rhs_w = (ks[h].astype(jnp.float32) * (b_cols[h] * eG_cols[h])).astype(jnp.bfloat16)
        # Fused 128x256 MXU GEMM: A_inv @ [rhs_u, rhs_w] (2x MXU reuse of A_inv!)
        UW = _dot_nn(A_invs[h], jnp.concatenate([rhs_u, rhs_w], axis=1)).astype(jnp.bfloat16)
        U, W = UW[:, 0:128], UW[:, 128:256]

        S_bf16 = Ss[h].astype(jnp.bfloat16)
        R = (U.astype(jnp.float32) - _dot_nn(W, S_bf16)).astype(jnp.bfloat16)
        QK = _dot_nt(qs[h], ks[h])
        M_intra = jnp.where(tril, QK * Gammas[h], 0.0).astype(jnp.bfloat16)
        Q_dec = (qs[h].astype(jnp.float32) * eG_cols[h]).astype(jnp.bfloat16)
        # Fused 128x256 @ 256x128 MXU GEMM: Q_dec @ S + M_intra @ R in ONE matmul!
        O_c = _dot_nn(
            jnp.concatenate([Q_dec, M_intra], axis=1),
            jnp.concatenate([S_bf16, R], axis=0),
        ).astype(jnp.bfloat16)

        K_end = (ks[h].astype(jnp.float32) * egm_cols[h]).astype(jnp.bfloat16)
        S_next = Ss[h] * egl_mats[h] + _dot_tn(K_end, R)
        Os.append(O_c)
        S_bf16s.append(S_bf16)
        S_nexts.append(S_next)
    return Os, S_bf16s, A_invs, S_nexts


def _kda_chunk_bwd_step(
    q_c: Any, k_c: Any, v_c: Any,
    G_8: Any, b_8: Any, eG_8: Any, egm_8: Any, egl_8: Any,
    S_in: Any, A_inv: Any, dO_c: Any, dS: Any,
    tril: Any, stril: Any, last_lane_8x128: Any,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Single `(128, 128)` chunk backward step — Fused `128x256` MXU + 0 inv + FP32 VPU reductions!"""
    G_row = _tile_8_to_row128(G_8)
    G_col = G_row.T
    b_col = _tile_8_to_row128(b_8).T
    eG_col = _tile_8_to_row128(eG_8).T
    egm_col = _tile_8_to_row128(egm_8).T
    egl_mat = _tile_8_to_row128(egl_8)
    beG_col = b_col * eG_col

    # 1) Fast VMEM recompute of U, W, R, M_intra (Fused 128x256!)
    Gamma = jnp.where(tril, jnp.exp(jnp.where(tril, G_col - G_row, 0.0)), 0.0)
    KK = _dot_nt(k_c, k_c)
    rhs_u_f = v_c.astype(jnp.float32) * b_col
    rhs_w_f = k_c.astype(jnp.float32) * beG_col
    UW = _dot_nn(
        A_inv,
        jnp.concatenate([rhs_u_f.astype(jnp.bfloat16), rhs_w_f.astype(jnp.bfloat16)], axis=1),
    ).astype(jnp.bfloat16)
    U, W = UW[:, 0:128], UW[:, 128:256]
    R = (U.astype(jnp.float32) - _dot_nn(W, S_in)).astype(jnp.bfloat16)

    QK = _dot_nt(q_c, k_c)
    M_intra = jnp.where(tril, QK * Gamma, 0.0).astype(jnp.bfloat16)
    Q_dec = (q_c.astype(jnp.float32) * eG_col).astype(jnp.bfloat16)
    K_end = (k_c.astype(jnp.float32) * egm_col).astype(jnp.bfloat16)

    # 2) Backprop through O_c and S_out
    dS_bf16 = dS.astype(jnp.bfloat16)
    dR = (_dot_tn(M_intra, dO_c) + _dot_nn(K_end, dS_bf16)).astype(jnp.bfloat16)

    dM_intra = jnp.where(tril, _dot_nt(dO_c, R), 0.0)
    dQK = (dM_intra * Gamma).astype(jnp.bfloat16)
    dGamma = dM_intra * QK

    dQ_dec = _dot_nt(dO_c, S_in)
    dq_c = _dot_nn(dQK, k_c) + dQ_dec * eG_col
    dG_col = _rowsum_col(dQ_dec * Q_dec.astype(jnp.float32))

    dK_end = _dot_nt(R, dS_bf16)
    dk_c = _dot_tn(dQK, q_c) + dK_end * egm_col
    d_gl_m_g_mat = dK_end * K_end.astype(jnp.float32)
    dG_col = dG_col - _rowsum_col(d_gl_m_g_mat)
    dG_last_8 = _allsum_8x128(dS * S_in.astype(jnp.float32) * egl_mat + d_gl_m_g_mat)

    # 3) Backprop through R = U - W @ S_in
    dU = dR
    dW = (-_dot_nt(dR, S_in)).astype(jnp.bfloat16)
    # Fused 128x256 @ 256x128: Q_dec^T @ dO_c + (-W)^T @ dR -> 1 MXU op!
    dS_next = dS * egl_mat + _dot_tn(
        jnp.concatenate([Q_dec, -W], axis=0),
        jnp.concatenate([dO_c, dR], axis=0),
    )

    # 4) Exact implicit diff through (I + L) [U, W] = [rhs_u, rhs_w] (Fused 128x256!)
    d_rhs_uw = _dot_tn(A_inv, jnp.concatenate([dU, dW], axis=1))
    d_rhs_u = d_rhs_uw[:, 0:128]
    d_rhs_w = d_rhs_uw[:, 128:256]
    # Fused 128x256 @ 256x128: -(d_rhs_u @ U^T + d_rhs_w @ W^T) in ONE MXU op!
    dL = jnp.where(stril, -_dot_nt(d_rhs_uw, UW), 0.0)

    # 5) Backprop through rhs_u, rhs_w, L, Gamma — ALL pure FP32 VPU!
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
        Os, S_bf16s, A_invs, S_nexts = _kda_chunk_fwd_multi(
            [qc], [kc], [vc], [mc[0:8]], [mc[8:16]], [mc[16:24]], [mc[24:32]], [mc[32:40]],
            [S], tril, stril, eye, dmasks,
        )
        S = S_nexts[0]
        osa_list.append(jnp.concatenate([Os[0], S_bf16s[0], A_invs[0]], axis=0))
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
# Native Multi-Head ILP (`bm=1/2/4`) Packed-DMA Mosaic TPU `pl.pallas_call`
# ============================================================================
def _make_pallas_fwd_fn(Nc: int, bm: int) -> Any:
    def _fwd_kernel(qkv_ref, meta_ref, s0_ref, osa_ref, sf_ref, s_acc_ref):
        c = pl.program_id(1)
        @pl.when(c == 0)
        def _init_s():
            for h in range(bm):
                s_acc_ref[h] = s0_ref[h].astype(jnp.float32)

        tril, stril, eye, dmasks = _make_fwd_masks_128()
        qs = [qkv_ref[h, 0:128, :] for h in range(bm)]
        ks = [qkv_ref[h, 128:256, :] for h in range(bm)]
        vs = [qkv_ref[h, 256:384, :] for h in range(bm)]
        Gs = [meta_ref[h, 0:8, :] for h in range(bm)]
        bs = [meta_ref[h, 8:16, :] for h in range(bm)]
        eGs = [meta_ref[h, 16:24, :] for h in range(bm)]
        egms = [meta_ref[h, 24:32, :] for h in range(bm)]
        egls = [meta_ref[h, 32:40, :] for h in range(bm)]
        Ss = [s_acc_ref[h] for h in range(bm)]

        Os, S_bf16s, A_invs, S_nexts = _kda_chunk_fwd_multi(
            qs, ks, vs, Gs, bs, eGs, egms, egls, Ss, tril, stril, eye, dmasks
        )
        for h in range(bm):
            osa_ref[h, 0:128, :] = Os[h]
            osa_ref[h, 128:256, :] = S_bf16s[h]
            osa_ref[h, 256:384, :] = A_invs[h]
            s_acc_ref[h] = S_nexts[h]

        @pl.when(c == Nc - 1)
        def _store_sf():
            for h in range(bm):
                sf_ref[h] = S_nexts[h]

    def _run(qkv, meta, s0):
        M = qkv.shape[0]
        assert M % bm == 0
        return pl.pallas_call(
            _fwd_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((M, Nc, 384, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((M, 128, 128), jnp.float32),
            ),
            grid=(M // bm, Nc),
            in_specs=(
                pl.BlockSpec((bm, None, 384, 128), lambda m, c: (m, c, 0, 0)),
                pl.BlockSpec((bm, None, 40, 128), lambda m, c: (m, c, 0, 0)),
                pl.BlockSpec((bm, 128, 128), lambda m, c: (m, 0, 0)),
            ),
            out_specs=(
                pl.BlockSpec((bm, None, 384, 128), lambda m, c: (m, c, 0, 0)),
                pl.BlockSpec((bm, 128, 128), lambda m, c: (m, 0, 0)),
            ),
            scratch_shapes=(pltpu.VMEM((bm, 128, 128), jnp.float32),),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        )(qkv, meta, s0)

    return _run


def _make_pallas_bwd_fn(Nc: int, bm: int) -> Any:
    def _bwd_kernel(qkv_ref, meta_ref, sa_ref, dO_ref, dSf_ref, dqkv_ref, dgb_ref, dS0_ref, ds_acc_ref):
        cr = pl.program_id(1)
        @pl.when(cr == 0)
        def _init_ds():
            for h in range(bm):
                ds_acc_ref[h] = dSf_ref[h].astype(jnp.float32)

        tril, stril, last_lane = _make_bwd_masks_128()
        dS_nexts = []
        for h in range(bm):
            dq_c, dk_c, dv_c, dG_8, db_8, dS_next = _kda_chunk_bwd_step(
                qkv_ref[h, 0:128, :], qkv_ref[h, 128:256, :], qkv_ref[h, 256:384, :],
                meta_ref[h, 0:8, :], meta_ref[h, 8:16, :], meta_ref[h, 16:24, :], meta_ref[h, 24:32, :], meta_ref[h, 32:40, :],
                sa_ref[h, 0:128, :], sa_ref[h, 128:256, :], dO_ref[h], ds_acc_ref[h],
                tril, stril, last_lane,
            )
            dqkv_ref[h, 0:128, :] = dq_c
            dqkv_ref[h, 128:256, :] = dk_c
            dqkv_ref[h, 256:384, :] = dv_c
            dgb_ref[h, 0:8, :] = dG_8
            dgb_ref[h, 8:16, :] = db_8
            ds_acc_ref[h] = dS_next
            dS_nexts.append(dS_next)

        @pl.when(cr == Nc - 1)
        def _store_ds0():
            for h in range(bm):
                dS0_ref[h] = dS_nexts[h]

    def _run(qkv, meta, sa, dO, dSf):
        M = qkv.shape[0]
        assert M % bm == 0
        return pl.pallas_call(
            _bwd_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((M, Nc, 384, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((M, Nc, 16, 128), jnp.float32),
                jax.ShapeDtypeStruct((M, 128, 128), jnp.float32),
            ),
            grid=(M // bm, Nc),
            in_specs=(
                pl.BlockSpec((bm, None, 384, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, None, 40, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, None, 256, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, None, 128, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, 128, 128), lambda m, cr: (m, 0, 0)),
            ),
            out_specs=(
                pl.BlockSpec((bm, None, 384, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, None, 16, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, 128, 128), lambda m, cr: (m, 0, 0)),
            ),
            scratch_shapes=(pltpu.VMEM((bm, 128, 128), jnp.float32),),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        )(qkv, meta, sa, dO, dSf)

    return _run


_PALLAS_FWD_CACHE: dict[tuple[int, int], Any] = {}
_PALLAS_BWD_CACHE: dict[tuple[int, int], Any] = {}
_PALLAS_LOGGED: set[int] = set()


def _resolve_bm(M: int, bm_override: int = 0) -> int:
    req = bm_override or int(os.environ.get("V3_PALLAS_KDA_BM", "2"))
    for cand in (req, 2, 1):
        if cand >= 1 and (M % cand == 0):
            return cand
    return 1


def _exec_core_fwd(qkv, meta, s0, use_pallas: bool, bm: int):
    Nc = qkv.shape[1]
    if use_pallas:
        key = (Nc, bm)
        if key not in _PALLAS_FWD_CACHE:
            _PALLAS_FWD_CACHE[key] = _make_pallas_fwd_fn(Nc, bm)
        return _PALLAS_FWD_CACHE[key](qkv, meta, s0)
    return jax.vmap(lambda *a: _kda_single_head_fwd_body(*a, Nc))(qkv, meta, s0)


def _exec_core_bwd(qkv, meta, sa, dO, dSf, use_pallas: bool, bm: int):
    Nc = qkv.shape[1]
    if use_pallas:
        key = (Nc, bm)
        if key not in _PALLAS_BWD_CACHE:
            _PALLAS_BWD_CACHE[key] = _make_pallas_bwd_fn(Nc, bm)
        return _PALLAS_BWD_CACHE[key](qkv, meta, sa, dO, dSf)
    return jax.vmap(lambda *a: _kda_single_head_bwd_body(*a, Nc))(qkv, meta, sa, dO, dSf)


def _make_tpu_vjp_fn(bm: int) -> Any:
    @jax.custom_vjp
    def _core(qkv, meta, s0):
        osa, S_fin = _exec_core_fwd(qkv, meta, s0, use_pallas=True, bm=bm)
        return osa[:, :, 0:128, :], S_fin

    def _fwd(qkv, meta, s0):
        osa, S_fin = _exec_core_fwd(qkv, meta, s0, use_pallas=True, bm=bm)
        return (osa[:, :, 0:128, :], S_fin), (qkv, meta, osa[:, :, 128:384, :])

    def _bwd(res, g_out):
        qkv, meta, sa = res
        dO, dSf = g_out
        dqkv, dgb, dS0 = _exec_core_bwd(qkv, meta, sa, dO, dSf, use_pallas=True, bm=bm)
        z_tail = jnp.zeros((meta.shape[0], meta.shape[1], 24, 128), dtype=jnp.float32)
        dmeta = jnp.concatenate([dgb * (1.0 / 8.0), z_tail], axis=2)
        return dqkv, dmeta, dS0

    _core.defvjp(_fwd, _bwd)
    return _core


_TPU_VJP_CACHE: dict[int, Any] = {}


@jax.custom_vjp
def _kda_vmap_core_cpu(qkv, meta, s0):
    osa, S_fin = _exec_core_fwd(qkv, meta, s0, use_pallas=False, bm=1)
    return osa[:, :, 0:128, :], S_fin


def _kda_cpu_fwd(qkv, meta, s0):
    osa, S_fin = _exec_core_fwd(qkv, meta, s0, use_pallas=False, bm=1)
    return (osa[:, :, 0:128, :], S_fin), (qkv, meta, osa[:, :, 128:384, :])


def _kda_cpu_bwd(res, g_out):
    qkv, meta, sa = res
    dO, dSf = g_out
    dqkv, dgb, dS0 = _exec_core_bwd(qkv, meta, sa, dO, dSf, use_pallas=False, bm=1)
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
    g: Any,     # [B, T, H] if bhtd=False else [B, H, T] or [B*H, T]
    beta: Any,  # same
    S0: Any,    # [B, H, 128, 128] fp32
    force_cpu_vmap: bool = False,
    bhtd: bool = False,
    bm: int = 0,
) -> tuple[Any, Any]:
    """Run exact Chunkwise-128 KDA inside TPU VMEM SRAM (V3 Multi-Head ILP + Fused 128x256 MXU!)."""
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
    qkv_p = jnp.concatenate([qc, kc, vc], axis=2)

    G = jnp.cumsum(gc, axis=-1)
    G8 = jnp.repeat(G[:, :, None, :], 8, axis=2)
    b8 = jnp.repeat(bc[:, :, None, :], 8, axis=2)
    eG8 = lax.stop_gradient(jnp.repeat(jnp.exp(G)[:, :, None, :], 8, axis=2))
    G_last = G[..., -1:]
    egm8 = lax.stop_gradient(jnp.repeat(jnp.exp(G_last - G)[:, :, None, :], 8, axis=2))
    egl8 = lax.stop_gradient(jnp.repeat(jnp.broadcast_to(jnp.exp(G_last), (M, Nc, 128))[:, :, None, :], 8, axis=2))
    meta_p = jnp.concatenate([G8, b8, eG8, egm8, egl8], axis=2)

    use_tpu = (not force_cpu_vmap) and can_use_pallas_kda(T, D, 128)
    if use_tpu:
        bm_eff = _resolve_bm(M, bm)
        if bm_eff not in _PALLAS_LOGGED:
            print(
                f"  [V3 Pallas KDA] Using V3 MULTI-HEAD ILP (bm={bm_eff}) + Fused 128x256 MXU Mosaic TPU kernel (grid=({M//bm_eff},{Nc}))!",
                flush=True,
            )
            _PALLAS_LOGGED.add(bm_eff)
        if bm_eff not in _TPU_VJP_CACHE:
            _TPU_VJP_CACHE[bm_eff] = _make_tpu_vjp_fn(bm_eff)
        O_all, S_fin = _TPU_VJP_CACHE[bm_eff](qkv_p, meta_p, s0c)
    else:
        O_all, S_fin = _kda_vmap_core_cpu(qkv_p, meta_p, s0c)

    if bhtd:
        O_out = O_all.reshape(B, H, T, 128)
    else:
        O_out = O_all.reshape(B, H, T, 128).transpose(0, 2, 1, 3)
    S_out = S_fin.reshape(B, H, 128, 128)
    return O_out, S_out
