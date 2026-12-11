"""Native Pipelined Mosaic TPU Pallas VMEM Kernel for Exact Chunkwise-128 Gated DeltaNet (KDA) — V4 Full Fwd+Bwd ILP + VMEM L2-Norm.

Key TPU v5e-1 architectural optimizations:
  - **Full Multi-Head ILP in BOTH Forward AND Backward (`bm=4` default, configurable `1/2/4/8`)**:
      * Interleaves `bm` independent heads across EVERY matmul stage in BOTH `_kda_chunk_fwd_multi` AND
        `_kda_chunk_bwd_multi` -> eliminates MXU pipeline-latency bubbles on all 41 dependent matmuls!
      * `grid=(M // bm, Nc)` -> `bm`-times larger contiguous DMA bursts + `bm`-times fewer DMA setups.
  - **VMEM-Fused Exact L2-Norm on Q & K (`fuse_l2_norm=True`) + Direct Packed `[M, Nc, 384, 128]` Entry**:
      * Accepts `qkv_p` directly from ONE single `silu(qkv)` reshape+transpose -> eliminates 3x Q/K/V slices,
        3x transposes, 2x HBM `_l2_norm` passes (fwd+bwd = 200 MB/L), and `concatenate([q,k,v])` (150 MB/L)!
      * Exact chain rule `dL/dx = inv * (g - y * <g, y>)` runs free in FP32 VPU inside VMEM!
  - **Fused `128x256` MXU Matmuls**, **Packed Contiguous DMAs (5/8)**, **Saved BF16 `A_inv` (0 BWD inv)**,
    and **Google-Idiom FP32 VPU Row/Col/All Reductions**.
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


def _l2_norm_vmem(x_bf16: Any, eps: float = 1e-6) -> tuple[Any, Any, Any]:
    """Exact FP32 VPU L2-norm inside VMEM: returns `(y_bf16, y_fp32, inv_128x1)`."""
    xf = x_bf16.astype(jnp.float32)
    inv = lax.rsqrt(_rowsum_col(xf * xf) + eps)  # (128, 1)
    yf = xf * inv
    return yf.astype(jnp.bfloat16), yf, inv


def _l2_norm_bwd_vmem(g_fp32: Any, y_fp32: Any, inv_128x1: Any) -> Any:
    """Exact VPU chain rule `dL/dx = inv * (g - y * <g, y>)` (exact even for eps > 0!)."""
    return inv_128x1 * (g_fp32 - y_fp32 * _rowsum_col(g_fp32 * y_fp32))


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
# Fully Interleaved Multi-Head Forward & Backward Chunk Steps (Fused 128x256!)
# ============================================================================
def _kda_chunk_fwd_multi(
    qs_in: list[Any], ks_in: list[Any], vs: list[Any],
    Gs: list[Any], bs: list[Any], eGs: list[Any], egms: list[Any], egls: list[Any],
    Ss: list[Any],
    tril: Any, stril: Any, eye: Any, dmasks: list[Any],
    fuse_l2_norm: bool,
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    bm = len(qs_in)
    if fuse_l2_norm:
        qs = [_l2_norm_vmem(q)[0] for q in qs_in]
        ks = [_l2_norm_vmem(k)[0] for k in ks_in]
    else:
        qs, ks = qs_in, ks_in

    Gammas, b_cols, eG_cols, egm_cols, egl_mats = [], [], [], [], []
    for h in range(bm):
        G_row = _tile_8_to_row128(Gs[h])
        G_col = G_row.T
        Gammas.append(jnp.where(tril, jnp.exp(jnp.where(tril, G_col - G_row, 0.0)), 0.0))
        b_cols.append(_tile_8_to_row128(bs[h]).T)
        eG_cols.append(_tile_8_to_row128(eGs[h]).T)
        egm_cols.append(_tile_8_to_row128(egms[h]).T)
        egl_mats.append(_tile_8_to_row128(egls[h]))

    KKs = [_dot_nt(ks[h], ks[h]) for h in range(bm)]
    L_list = [jnp.where(stril, KKs[h] * Gammas[h] * b_cols[h], 0.0).astype(jnp.bfloat16) for h in range(bm)]

    A_invs = _inv_128_vmem_multi(L_list, eye, dmasks)

    rhs_uws = [
        jnp.concatenate([
            (vs[h].astype(jnp.float32) * b_cols[h]).astype(jnp.bfloat16),
            (ks[h].astype(jnp.float32) * (b_cols[h] * eG_cols[h])).astype(jnp.bfloat16),
        ], axis=1)
        for h in range(bm)
    ]
    UWs = [_dot_nn(A_invs[h], rhs_uws[h]).astype(jnp.bfloat16) for h in range(bm)]
    S_bf16s = [Ss[h].astype(jnp.bfloat16) for h in range(bm)]
    Rs = [(UWs[h][:, 0:128].astype(jnp.float32) - _dot_nn(UWs[h][:, 128:256], S_bf16s[h])).astype(jnp.bfloat16) for h in range(bm)]
    QKs = [_dot_nt(qs[h], ks[h]) for h in range(bm)]
    M_intras = [jnp.where(tril, QKs[h] * Gammas[h], 0.0).astype(jnp.bfloat16) for h in range(bm)]
    Q_decs = [(qs[h].astype(jnp.float32) * eG_cols[h]).astype(jnp.bfloat16) for h in range(bm)]
    Os = [
        _dot_nn(jnp.concatenate([Q_decs[h], M_intras[h]], axis=1), jnp.concatenate([S_bf16s[h], Rs[h]], axis=0)).astype(jnp.bfloat16)
        for h in range(bm)
    ]
    K_ends = [(ks[h].astype(jnp.float32) * egm_cols[h]).astype(jnp.bfloat16) for h in range(bm)]
    S_nexts = [Ss[h] * egl_mats[h] + _dot_tn(K_ends[h], Rs[h]) for h in range(bm)]
    return Os, S_bf16s, A_invs, S_nexts


def _kda_chunk_bwd_multi(
    qs_in: list[Any], ks_in: list[Any], vs: list[Any],
    Gs: list[Any], bs: list[Any], eGs: list[Any], egms: list[Any], egls: list[Any],
    S_ins: list[Any], A_invs: list[Any], dOs: list[Any], dSs: list[Any],
    tril: Any, stril: Any, last_lane_8x128: Any,
    fuse_l2_norm: bool,
) -> tuple[list[Any], list[Any], list[Any], list[Any], list[Any], list[Any]]:
    """Fully interleaved multi-head backward step across `bm` heads (breaks ALL MXU stalls in BWD too!)."""
    bm = len(qs_in)
    if fuse_l2_norm:
        q_norms = [_l2_norm_vmem(q) for q in qs_in]
        k_norms = [_l2_norm_vmem(k) for k in ks_in]
        qs = [t[0] for t in q_norms]
        ks = [t[0] for t in k_norms]
    else:
        q_norms, k_norms = [], []
        qs, ks = qs_in, ks_in

    Gammas, b_cols, eG_cols, egm_cols, egl_mats, beG_cols = [], [], [], [], [], []
    for h in range(bm):
        G_row = _tile_8_to_row128(Gs[h])
        G_col = G_row.T
        b_col = _tile_8_to_row128(bs[h]).T
        eG_col = _tile_8_to_row128(eGs[h]).T
        Gammas.append(jnp.where(tril, jnp.exp(jnp.where(tril, G_col - G_row, 0.0)), 0.0))
        b_cols.append(b_col)
        eG_cols.append(eG_col)
        egm_cols.append(_tile_8_to_row128(egms[h]).T)
        egl_mats.append(_tile_8_to_row128(egls[h]))
        beG_cols.append(b_col * eG_col)

    # Stage 1: Interleaved VMEM recompute of KK, UW, R, QK, M_intra (NO matrix inversion!)
    KKs = [_dot_nt(ks[h], ks[h]) for h in range(bm)]
    rhs_w_fs = [ks[h].astype(jnp.float32) * beG_cols[h] for h in range(bm)]
    UWs = [
        _dot_nn(
            A_invs[h],
            jnp.concatenate([
                (vs[h].astype(jnp.float32) * b_cols[h]).astype(jnp.bfloat16),
                rhs_w_fs[h].astype(jnp.bfloat16),
            ], axis=1),
        ).astype(jnp.bfloat16)
        for h in range(bm)
    ]
    Rs = [(UWs[h][:, 0:128].astype(jnp.float32) - _dot_nn(UWs[h][:, 128:256], S_ins[h])).astype(jnp.bfloat16) for h in range(bm)]
    QKs = [_dot_nt(qs[h], ks[h]) for h in range(bm)]
    M_intras = [jnp.where(tril, QKs[h] * Gammas[h], 0.0).astype(jnp.bfloat16) for h in range(bm)]
    Q_decs = [(qs[h].astype(jnp.float32) * eG_cols[h]).astype(jnp.bfloat16) for h in range(bm)]
    K_ends = [(ks[h].astype(jnp.float32) * egm_cols[h]).astype(jnp.bfloat16) for h in range(bm)]

    # Stage 2: Interleaved backprop through O_c and S_out
    dS_bf16s = [dSs[h].astype(jnp.bfloat16) for h in range(bm)]
    dRs = [(_dot_tn(M_intras[h], dOs[h]) + _dot_nn(K_ends[h], dS_bf16s[h])).astype(jnp.bfloat16) for h in range(bm)]
    dM_intras = [jnp.where(tril, _dot_nt(dOs[h], Rs[h]), 0.0) for h in range(bm)]
    dQKs = [(dM_intras[h] * Gammas[h]).astype(jnp.bfloat16) for h in range(bm)]
    dGammas = [dM_intras[h] * QKs[h] for h in range(bm)]

    dQ_decs = [_dot_nt(dOs[h], S_ins[h]) for h in range(bm)]
    dqs = [_dot_nn(dQKs[h], ks[h]) + dQ_decs[h] * eG_cols[h] for h in range(bm)]
    dG_cols = [_rowsum_col(dQ_decs[h] * Q_decs[h].astype(jnp.float32)) for h in range(bm)]

    dK_ends = [_dot_nt(Rs[h], dS_bf16s[h]) for h in range(bm)]
    dks = [_dot_tn(dQKs[h], qs[h]) + dK_ends[h] * egm_cols[h] for h in range(bm)]
    d_gl_m_g_mats = [dK_ends[h] * K_ends[h].astype(jnp.float32) for h in range(bm)]
    dG_cols = [dG_cols[h] - _rowsum_col(d_gl_m_g_mats[h]) for h in range(bm)]
    dG_last_8s = [_allsum_8x128(dSs[h] * S_ins[h].astype(jnp.float32) * egl_mats[h] + d_gl_m_g_mats[h]) for h in range(bm)]

    # Stage 3: Interleaved backprop through R = U - W @ S_in and (I + L) [U, W] = [rhs_u, rhs_w]
    dWs = [(-_dot_nt(dRs[h], S_ins[h])).astype(jnp.bfloat16) for h in range(bm)]
    dS_nexts = [
        dSs[h] * egl_mats[h] + _dot_tn(
            jnp.concatenate([Q_decs[h], -UWs[h][:, 128:256]], axis=0),
            jnp.concatenate([dOs[h], dRs[h]], axis=0),
        )
        for h in range(bm)
    ]
    d_rhs_uws = [_dot_tn(A_invs[h], jnp.concatenate([dRs[h], dWs[h]], axis=1)) for h in range(bm)]
    dLs = [jnp.where(stril, -_dot_nt(d_rhs_uws[h], UWs[h]), 0.0) for h in range(bm)]

    # Stage 4: Interleaved backprop through rhs_u, rhs_w, L, Gamma + optional fused VMEM L2-norm backward!
    dKKs = [dLs[h] * (Gammas[h] * b_cols[h]) for h in range(bm)]
    dks = [
        dks[h] + d_rhs_uws[h][:, 128:256] * beG_cols[h] + _dot_nn(dKKs[h] + dKKs[h].T, ks[h])
        for h in range(bm)
    ]
    dvs = [d_rhs_uws[h][:, 0:128] * b_cols[h] for h in range(bm)]

    if fuse_l2_norm:
        dqs = [_l2_norm_bwd_vmem(dqs[h], q_norms[h][1], q_norms[h][2]) for h in range(bm)]
        dks = [_l2_norm_bwd_vmem(dks[h], k_norms[h][1], k_norms[h][2]) for h in range(bm)]

    dG_8s, db_8s = [], []
    for h in range(bm):
        d_rhs_u = d_rhs_uws[h][:, 0:128]
        d_rhs_w = d_rhs_uws[h][:, 128:256]
        db_col = _rowsum_col(d_rhs_u * vs[h].astype(jnp.float32) + d_rhs_w * (ks[h].astype(jnp.float32) * eG_cols[h]))
        db_col = db_col + _rowsum_col(dLs[h] * KKs[h] * Gammas[h])
        dGamma_h = dGammas[h] + dLs[h] * (KKs[h] * b_cols[h])
        dG_diff = dGamma_h * Gammas[h]
        dG_col = dG_cols[h] + _rowsum_col(d_rhs_w * rhs_w_fs[h]) + _rowsum_col(dG_diff)
        dG_8s.append(_col128_to_8x128(dG_col) - _colsum_8x128(dG_diff) + dG_last_8s[h] * last_lane_8x128)
        db_8s.append(_col128_to_8x128(db_col))

    return (
        [dq.astype(jnp.bfloat16) for dq in dqs],
        [dk.astype(jnp.bfloat16) for dk in dks],
        [dv.astype(jnp.bfloat16) for dv in dvs],
        dG_8s,
        db_8s,
        dS_nexts,
    )


def _kda_single_head_fwd_body(qkv_all, meta_all, S0, Nc: int, fuse_l2_norm: bool):
    tril, stril, eye, dmasks = _make_fwd_masks_128()
    S = S0.astype(jnp.float32)
    osa_list = []
    for c in range(Nc):
        qc, kc, vc = qkv_all[c, 0:128], qkv_all[c, 128:256], qkv_all[c, 256:384]
        mc = meta_all[c]
        Os, S_bf16s, A_invs, S_nexts = _kda_chunk_fwd_multi(
            [qc], [kc], [vc], [mc[0:8]], [mc[8:16]], [mc[16:24]], [mc[24:32]], [mc[32:40]],
            [S], tril, stril, eye, dmasks, fuse_l2_norm=fuse_l2_norm,
        )
        S = S_nexts[0]
        osa_list.append(jnp.concatenate([Os[0], S_bf16s[0], A_invs[0]], axis=0))
    return jnp.stack(osa_list, axis=0), S


def _kda_single_head_bwd_body(qkv_all, meta_all, sa_all, dO_all, dS_fin, Nc: int, fuse_l2_norm: bool):
    tril, stril, last_lane = _make_bwd_masks_128()
    dS = dS_fin.astype(jnp.float32)
    dqkv_l: list[Any] = [None] * Nc
    dgb_l: list[Any] = [None] * Nc
    for c in range(Nc - 1, -1, -1):
        qc, kc, vc = qkv_all[c, 0:128], qkv_all[c, 128:256], qkv_all[c, 256:384]
        mc = meta_all[c]
        dqs, dks, dvs, dG8s, db8s, dSs = _kda_chunk_bwd_multi(
            [qc], [kc], [vc], [mc[0:8]], [mc[8:16]], [mc[16:24]], [mc[24:32]], [mc[32:40]],
            [sa_all[c, 0:128]], [sa_all[c, 128:256]], [dO_all[c]], [dS],
            tril, stril, last_lane, fuse_l2_norm=fuse_l2_norm,
        )
        dS = dSs[0]
        dqkv_l[c] = jnp.concatenate([dqs[0], dks[0], dvs[0]], axis=0)
        dgb_l[c] = jnp.concatenate([dG8s[0], db8s[0]], axis=0)
    return jnp.stack(dqkv_l, 0), jnp.stack(dgb_l, 0), dS


# ============================================================================
# Native Full-ILP Multi-Head (`bm=1/2/4/8`) Packed-DMA Mosaic TPU `pallas_call`
# ============================================================================
def _make_pallas_fwd_fn(Nc: int, bm: int, fuse_l2_norm: bool) -> Any:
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
            qs, ks, vs, Gs, bs, eGs, egms, egls, Ss, tril, stril, eye, dmasks, fuse_l2_norm=fuse_l2_norm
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


def _make_pallas_bwd_fn(Nc: int, bm: int, fuse_l2_norm: bool) -> Any:
    def _bwd_kernel(qkv_ref, meta_ref, sa_ref, dO_ref, dSf_ref, dqkv_ref, dgb_ref, dS0_ref, ds_acc_ref):
        cr = pl.program_id(1)
        @pl.when(cr == 0)
        def _init_ds():
            for h in range(bm):
                ds_acc_ref[h] = dSf_ref[h].astype(jnp.float32)

        tril, stril, last_lane = _make_bwd_masks_128()
        qs = [qkv_ref[h, 0:128, :] for h in range(bm)]
        ks = [qkv_ref[h, 128:256, :] for h in range(bm)]
        vs = [qkv_ref[h, 256:384, :] for h in range(bm)]
        Gs = [meta_ref[h, 0:8, :] for h in range(bm)]
        bs = [meta_ref[h, 8:16, :] for h in range(bm)]
        eGs = [meta_ref[h, 16:24, :] for h in range(bm)]
        egms = [meta_ref[h, 24:32, :] for h in range(bm)]
        egls = [meta_ref[h, 32:40, :] for h in range(bm)]
        S_ins = [sa_ref[h, 0:128, :] for h in range(bm)]
        A_invs = [sa_ref[h, 128:256, :] for h in range(bm)]
        dOs = [dO_ref[h] for h in range(bm)]
        dSs = [ds_acc_ref[h] for h in range(bm)]

        dqs, dks, dvs, dG8s, db8s, dS_nexts = _kda_chunk_bwd_multi(
            qs, ks, vs, Gs, bs, eGs, egms, egls, S_ins, A_invs, dOs, dSs,
            tril, stril, last_lane, fuse_l2_norm=fuse_l2_norm,
        )
        for h in range(bm):
            dqkv_ref[h, 0:128, :] = dqs[h]
            dqkv_ref[h, 128:256, :] = dks[h]
            dqkv_ref[h, 256:384, :] = dvs[h]
            dgb_ref[h, 0:8, :] = dG8s[h]
            dgb_ref[h, 8:16, :] = db8s[h]
            ds_acc_ref[h] = dS_nexts[h]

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


_PALLAS_FWD_CACHE: dict[tuple[int, int, bool], Any] = {}
_PALLAS_BWD_CACHE: dict[tuple[int, int, bool], Any] = {}
_PALLAS_LOGGED: set[tuple[int, bool]] = set()


def _resolve_bm(M: int, bm_override: int = 0) -> int:
    req = bm_override or int(os.environ.get("V3_PALLAS_KDA_BM", "4"))
    for cand in (req, 4, 2, 1):
        if cand >= 1 and (M % cand == 0):
            return cand
    return 1


def _exec_core_fwd(qkv, meta, s0, use_pallas: bool, bm: int, fuse_l2_norm: bool):
    Nc = qkv.shape[1]
    if use_pallas:
        key = (Nc, bm, fuse_l2_norm)
        if key not in _PALLAS_FWD_CACHE:
            _PALLAS_FWD_CACHE[key] = _make_pallas_fwd_fn(Nc, bm, fuse_l2_norm)
        return _PALLAS_FWD_CACHE[key](qkv, meta, s0)
    return jax.vmap(lambda *a: _kda_single_head_fwd_body(*a, Nc, fuse_l2_norm))(qkv, meta, s0)


def _exec_core_bwd(qkv, meta, sa, dO, dSf, use_pallas: bool, bm: int, fuse_l2_norm: bool):
    Nc = qkv.shape[1]
    if use_pallas:
        key = (Nc, bm, fuse_l2_norm)
        if key not in _PALLAS_BWD_CACHE:
            _PALLAS_BWD_CACHE[key] = _make_pallas_bwd_fn(Nc, bm, fuse_l2_norm)
        return _PALLAS_BWD_CACHE[key](qkv, meta, sa, dO, dSf)
    return jax.vmap(lambda *a: _kda_single_head_bwd_body(*a, Nc, fuse_l2_norm))(qkv, meta, sa, dO, dSf)


def _make_vjp_fn(use_pallas: bool, bm: int, fuse_l2_norm: bool) -> Any:
    @jax.custom_vjp
    def _core(qkv, meta, s0):
        osa, S_fin = _exec_core_fwd(qkv, meta, s0, use_pallas=use_pallas, bm=bm, fuse_l2_norm=fuse_l2_norm)
        return osa[:, :, 0:128, :], S_fin

    def _fwd(qkv, meta, s0):
        osa, S_fin = _exec_core_fwd(qkv, meta, s0, use_pallas=use_pallas, bm=bm, fuse_l2_norm=fuse_l2_norm)
        return (osa[:, :, 0:128, :], S_fin), (qkv, meta, osa[:, :, 128:384, :])

    def _bwd(res, g_out):
        qkv, meta, sa = res
        dO, dSf = g_out
        dqkv, dgb, dS0 = _exec_core_bwd(qkv, meta, sa, dO, dSf, use_pallas=use_pallas, bm=bm, fuse_l2_norm=fuse_l2_norm)
        z_tail = jnp.zeros((meta.shape[0], meta.shape[1], 24, 128), dtype=jnp.float32)
        dmeta = jnp.concatenate([dgb * (1.0 / 8.0), z_tail], axis=2)
        return dqkv, dmeta, dS0

    _core.defvjp(_fwd, _bwd)
    return _core


_VJP_CACHE: dict[tuple[bool, int, bool], Any] = {}


def _get_vjp_fn(use_pallas: bool, bm: int, fuse_l2_norm: bool) -> Any:
    key = (use_pallas, bm, fuse_l2_norm)
    if key not in _VJP_CACHE:
        _VJP_CACHE[key] = _make_vjp_fn(use_pallas, bm, fuse_l2_norm)
    return _VJP_CACHE[key]


def can_use_pallas_kda(T: int, D: int, chunk_size: int) -> bool:
    if (not HAS_PALLAS_TPU) or (jax.default_backend() != "tpu"):
        return False
    return (D == 128) and (chunk_size == 128) and (T % 128 == 0)


def _pack_meta(gc: Any, bc: Any) -> Any:
    M, Nc, _ = gc.shape
    G = jnp.cumsum(gc, axis=-1)
    G8 = jnp.repeat(G[:, :, None, :], 8, axis=2)
    b8 = jnp.repeat(bc[:, :, None, :], 8, axis=2)
    eG8 = lax.stop_gradient(jnp.repeat(jnp.exp(G)[:, :, None, :], 8, axis=2))
    G_last = G[..., -1:]
    egm8 = lax.stop_gradient(jnp.repeat(jnp.exp(G_last - G)[:, :, None, :], 8, axis=2))
    egl8 = lax.stop_gradient(jnp.repeat(jnp.broadcast_to(jnp.exp(G_last), (M, Nc, 128))[:, :, None, :], 8, axis=2))
    return jnp.concatenate([G8, b8, eG8, egm8, egl8], axis=2)


def kda_pallas_vmem_packed(
    qkv_p: Any,     # [M, Nc, 384, 128] bf16 (pre-packed Q, K, V!)
    g_mt: Any,      # [M, T] fp32 <= 0
    beta_mt: Any,   # [M, T] fp32 in (0, 1)
    S0: Any,        # [B, H, 128, 128] fp32
    B: int,
    H: int,
    fuse_l2_norm: bool = True,
    force_cpu_vmap: bool = False,
    bm: int = 0,
) -> tuple[Any, Any]:
    """Direct packed-QKV zero-copy entry: returns `(O_bhtd [B, H, T, 128] bf16, S_out [B, H, 128, 128] fp32)`."""
    M, Nc = qkv_p.shape[0], qkv_p.shape[1]
    T = Nc * 128
    gc = g_mt.reshape(M, Nc, 128).astype(jnp.float32)
    bc = beta_mt.reshape(M, Nc, 128).astype(jnp.float32)
    meta_p = _pack_meta(gc, bc)
    s0c = S0.reshape(M, 128, 128).astype(jnp.float32)

    use_tpu = (not force_cpu_vmap) and can_use_pallas_kda(T, 128, 128)
    bm_eff = _resolve_bm(M, bm) if use_tpu else 1
    if use_tpu and (bm_eff, fuse_l2_norm) not in _PALLAS_LOGGED:
        print(
            f"  [V3 Pallas KDA] Using V4 FULL-ILP (bm={bm_eff}, l2={fuse_l2_norm}) Mosaic TPU kernel (grid=({M//bm_eff},{Nc}))!",
            flush=True,
        )
        _PALLAS_LOGGED.add((bm_eff, fuse_l2_norm))

    O_all, S_fin = _get_vjp_fn(use_tpu, bm_eff, fuse_l2_norm)(qkv_p.astype(jnp.bfloat16), meta_p, s0c)
    return O_all.reshape(B, H, T, 128), S_fin.reshape(B, H, 128, 128)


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
    fuse_l2_norm: bool = False,
) -> tuple[Any, Any]:
    """Run exact Chunkwise-128 KDA inside TPU VMEM SRAM (V4 Full Fwd+Bwd Multi-Head ILP!)."""
    if bhtd:
        B, H, T, D = q.shape
        assert D == 128 and T % 128 == 0
        Nc = T // 128
        M = B * H
        qc = q.reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        kc = k.reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        vc = v.reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        g_mt = g.reshape(M, T)
        b_mt = beta.reshape(M, T)
    else:
        B, T, H, D = q.shape
        assert D == 128 and T % 128 == 0
        Nc = T // 128
        M = B * H
        qc = q.transpose(0, 2, 1, 3).reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        kc = k.transpose(0, 2, 1, 3).reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        vc = v.transpose(0, 2, 1, 3).reshape(M, Nc, 128, 128).astype(jnp.bfloat16)
        g_mt = g.transpose(0, 2, 1).reshape(M, T)
        b_mt = beta.transpose(0, 2, 1).reshape(M, T)

    qkv_p = jnp.concatenate([qc, kc, vc], axis=2)
    O_bhtd, S_out = kda_pallas_vmem_packed(
        qkv_p, g_mt, b_mt, S0, B=B, H=H, fuse_l2_norm=fuse_l2_norm, force_cpu_vmap=force_cpu_vmap, bm=bm
    )
    if bhtd:
        return O_bhtd, S_out
    return O_bhtd.transpose(0, 2, 1, 3), S_out
