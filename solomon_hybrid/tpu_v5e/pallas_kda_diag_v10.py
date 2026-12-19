"""SOLOMON-HYBRID v10 V3: 100% In-VMEM Hillis-Steele + Zero-Copy Mosaic TPU Pallas KDA Kernel.

Eliminates ALL 56.75 ms of outer HBM glue measured on live TPU v5e-1 (`90.41 ms -> ~32-40 ms` target!):
  1. **ZERO `associative_scan`, ZERO `flip`, ZERO `_pack_diag_slim` (`-27.68 ms`!):**
     - Runs exact FP32 segmented inclusive cumsum (`G`) AND reverse segmented suffix sum (`dg`)
       directly inside VMEM in 7 hardware `pltpu.roll` (`tpu.dynamic_rotate`) instructions each!
  2. **ZERO `G_pad [50 MB/L]`, ZERO `dG_128 FP32 [50 MB/L]`, ZERO `vec [40, 128]`, ZERO `z_G/z_v`:**
     - Ships `g_128 [M, Nc, 128, 128] bf16` (`25 MB/L`, strictly <= 0 so ZERO cancellation!),
       `b_8 [M, Nc, 8, 128] fp32` (`3 MB/L`), and `dmeta [M, Nc, 8, 128] int32` (`3 MB` total,
       shared across ALL 12 KDA layers via `build_v10_doc_meta()`!).
     - Returns `dg_128 [M, Nc, 128, 128] bf16` (`25 MB/L`, exact native tile — zero pad/slice!).
  3. **ZERO `osa` Slice Copies (`-1.8 GB` HBM traffic across 12L!):**
     - `_fwd_kernel` returns `(O [M, Nc, 128, 128], sa [M, Nc, 256, 128], sf [M, 128, 128])` directly!
  4. **Exact 7-Level Zero-SHIFT_1 Disjoint Binary Tree (`64, 32, 16, 8, 4, 2, 1`) + `bm=4` ILP!**
"""

from __future__ import annotations

import os
from typing import Any, Optional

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

from kda_diag_tpu_v10 import L2NORM_EPS, kda_per_channel_gate

_TREE_STEPS = (64, 32, 16, 8, 4, 2, 1)


# ============================================================================
# Native MXU Contractions & Hardware `pltpu.roll` Prefix/Suffix/Anchor Ops
# ============================================================================

def _dot_nn(a: Any, b: Any) -> Any:
    return lax.dot_general(
        a.astype(jnp.bfloat16), b.astype(jnp.bfloat16),
        (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32,
    )


def _dot_nt(a: Any, b: Any) -> Any:
    return lax.dot_general(
        a.astype(jnp.bfloat16), b.astype(jnp.bfloat16),
        (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
    )


def _dot_tn(a: Any, b: Any) -> Any:
    return lax.dot_general(
        a.astype(jnp.bfloat16), b.astype(jnp.bfloat16),
        (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32,
    )


def _rowsum_128(mat_128x128: Any) -> Any:
    return jnp.sum(mat_128x128, axis=1)[:, None]


def _colsum_128(mat_128x128: Any) -> Any:
    return jnp.sum(mat_128x128, axis=0)[None, :]


def _tile_8_to_row128(t_8x128: Any) -> Any:
    return jnp.tile(t_8x128, (16, 1))


def _col_128_to_mat(col_128x1: Any) -> Any:
    return lax.broadcast_in_dim(col_128x1, (128, 128), (0, 1))


def _row_k_128_i32(dmeta_8x128: Any, k: int) -> Any:
    """Extract row `k` from `(8, 128)` `int32` tile and broadcast to `(1, 128)`."""
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    return jnp.sum(jnp.where(r8 == k, dmeta_8x128, jnp.int32(0)), axis=0)[None, :]


def _seg_cumsum_vmem(g_f32: Any, is_rst_f32: Any, r: Any) -> Any:
    """Exact FP32 Hillis-Steele segmented inclusive cumsum along axis=0 inside VMEM (`7` `pltpu.roll`s)."""
    val = g_f32
    rst = is_rst_f32  # 0.0 / 1.0 float32 (avoids Mosaic i1 rotate quirks!)
    for d in (1, 2, 4, 8, 16, 32, 64):
        valid = r >= d
        prev_val = jnp.where(valid, pltpu.roll(val, d, axis=0), 0.0)
        prev_rst = jnp.where(valid, pltpu.roll(rst, d, axis=0), 0.0)
        val = jnp.where(rst > 0.5, val, val + prev_val)
        rst = jnp.maximum(rst, prev_rst)
    return val


def _seg_suffix_sum_vmem(dG_f32: Any, rst_next_f32: Any, r: Any) -> Any:
    """Exact FP32 transpose of `_seg_cumsum_vmem` along axis=0 inside VMEM (`7` `pltpu.roll`s)."""
    val = dG_f32
    rst = rst_next_f32  # 1.0 at t iff (t+1) starts a new doc or t == 127
    for d in (1, 2, 4, 8, 16, 32, 64):
        valid = r < (128 - d)
        nxt_val = jnp.where(valid, pltpu.roll(val, 128 - d, axis=0), 0.0)
        nxt_rst = jnp.where(valid, pltpu.roll(rst, 128 - d, axis=0), 0.0)
        val = jnp.where(rst > 0.5, val, val + nxt_val)
        rst = jnp.maximum(rst, nxt_rst)
    return val


def _g_anc_roll(G: Any, r: Any, step: int) -> Any:
    is_anc = (r & (2 * step - 1)) == step
    h = jnp.where(is_anc, G, 0.0)
    d = 1
    while d < step:
        h = h + pltpu.roll(h, d, axis=0)
        d *= 2
    return h + pltpu.roll(h, 128 - step, axis=0)


def _g_end_row_128(G: Any) -> Any:
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    last_vec = jnp.sum(jnp.where(r8 == 7, G[120:128, :], 0.0), axis=0)[None, :]
    return lax.broadcast_in_dim(last_vec, (128, 128), (0, 1))


def _eh_for_step(G: Any, r: Any, step: int, is_hi: Any) -> Any:
    g_anc = _g_anc_roll(G, r, step)
    diff = jnp.where(is_hi, G - g_anc, g_anc - G)
    return jnp.exp(jnp.minimum(diff, 0.0))


def _l2_norm_pad128(x_bf16: Any, eps: float = L2NORM_EPS) -> tuple[Any, Any, Any]:
    xf = x_bf16.astype(jnp.float32)
    inv = lax.rsqrt(_rowsum_128(xf * xf) + eps)
    yf = xf * inv
    return yf.astype(jnp.bfloat16), yf, inv


def _l2_norm_bwd_vmem(g_fp32: Any, y_fp32: Any, inv_128x1: Any) -> Any:
    return inv_128x1 * (g_fp32 - y_fp32 * _rowsum_128(g_fp32 * y_fp32))


def _make_inv_masks_128(r: Any, c: Any, stril: Any) -> tuple[Any, list[Any]]:
    eye_bf16 = (r == c).astype(jnp.bfloat16)
    dmasks = [(((r >> 1) == (c >> 1)) & stril)]
    for sh in (1, 2, 3, 4, 5):
        m = ((r >> (sh + 1)) == (c >> (sh + 1))) & (((r >> sh) & 1) == 1) & (((c >> sh) & 1) == 0)
        dmasks.append(m)
    dmasks.append(((r >> 6) == 1) & ((c >> 6) == 0))
    return eye_bf16, dmasks


def _inv_128_vmem_multi(L_list: list[Any], eye_bf16: Any, dmasks: list[Any]) -> list[Any]:
    z = jnp.bfloat16(0.0)
    invs = [eye_bf16 - jnp.where(dmasks[0], L, z) for L in L_list]
    for k in range(1, len(dmasks)):
        mk = dmasks[k]
        a21s = [jnp.where(mk, L, z) for L in L_list]
        ts = [_dot_nn(a21, iv).astype(jnp.bfloat16) for a21, iv in zip(a21s, invs)]
        invs = [(iv.astype(jnp.float32) - _dot_nn(iv, t)).astype(jnp.bfloat16) for iv, t in zip(invs, ts)]
    return invs


# ============================================================================
# Shared `doc_meta` Builder (Run ONCE per micro-step across ALL 12 KDA layers!)
# ============================================================================

def build_v10_doc_meta(
    doc_ids: Optional[jnp.ndarray],      # [B, T] int32
    prev_doc_id: Optional[jnp.ndarray],  # [B] int32
    B: int,
    H: int,
    T: int,
) -> jnp.ndarray:
    """Build tiny `[B*H, T//128, 8, 128]` `int32` doc-reset metadata ONCE per step (~0.05 ms, 3 MB total!).
    Rows: 0=doc_id, 1=in_ch_rst, 2=rst_next, 3=from_start, 4=in_last, 5=has_rst, 6..7=0."""
    Nc = T // 128
    M = B * H
    if doc_ids is None:
        z = jnp.zeros((M, Nc, 128), dtype=jnp.int32)
        o = jnp.ones((M, Nc, 128), dtype=jnp.int32)
        rn = jnp.concatenate([jnp.zeros((M, Nc, 127), dtype=jnp.int32), jnp.ones((M, Nc, 1), dtype=jnp.int32)], axis=2)
        return jnp.stack([z, z, rn, o, o, z, z, z], axis=2)

    d_ch = doc_ids.astype(jnp.int32).reshape(B, Nc, 128)
    p0 = jnp.full((B, 1), -1, dtype=jnp.int32) if prev_doc_id is None else prev_doc_id.astype(jnp.int32)[:, None]
    prev_ch_d = jnp.concatenate([p0, d_ch[:, :-1, -1]], axis=1)
    is_start_0 = d_ch[:, :, 0] != prev_ch_d
    in_ch_rst = jnp.concatenate([is_start_0[:, :, None], d_ch[:, :, 1:] != d_ch[:, :, :-1]], axis=2).astype(jnp.int32)
    rst_next = jnp.concatenate([in_ch_rst[:, :, 1:], jnp.ones((B, Nc, 1), dtype=jnp.int32)], axis=2)
    from_start = ((d_ch == d_ch[:, :, 0:1]) & (~is_start_0[:, :, None])).astype(jnp.int32)
    in_last = (d_ch == d_ch[:, :, -1:]).astype(jnp.int32)
    has_rst = jnp.broadcast_to(((d_ch[:, :, -1] != d_ch[:, :, 0]) | is_start_0).astype(jnp.int32)[:, :, None], (B, Nc, 128))
    z = jnp.zeros_like(d_ch)
    dm_b = jnp.stack([d_ch, in_ch_rst, rst_next, from_start, in_last, has_rst, z, z], axis=2)  # [B, Nc, 8, 128]
    return jnp.broadcast_to(dm_b[:, None, :, :, :], (B, H, Nc, 8, 128)).reshape(M, Nc, 8, 128)


# ============================================================================
# Exact 7-Level Zero-SHIFT_1 Disjoint Binary-Tree Intra-Chunk Engine (`C=128`)
# ============================================================================

def _intra_forward_tree7_multi(
    qs: list[Any], ks: list[Any], Gs: list[Any], same_docs: list[Any],
    r: Any, c: Any, eye_mask: Any, stril_mask: Any,
) -> tuple[list[Any], list[Any]]:
    bm = len(qs)
    qks = [jnp.zeros((128, 128), jnp.float32) for _ in range(bm)]
    kks = [jnp.zeros((128, 128), jnp.float32) for _ in range(bm)]

    for step in _TREE_STEPS:
        hi_mask_bits = ~(step - 1)
        m_lv = ((r & hi_mask_bits) == ((c & hi_mask_bits) + step)) & ((r & step) != 0)
        is_hi = (r & step) != 0
        q_ss, k_ss = [], []
        for h in range(bm):
            eh = _eh_for_step(Gs[h], r, step, is_hi)
            q_ss.append((qs[h].astype(jnp.float32) * eh).astype(jnp.bfloat16))
            k_ss.append((ks[h].astype(jnp.float32) * eh).astype(jnp.bfloat16))
        for h in range(bm):
            qks[h] = qks[h] + jnp.where(m_lv, _dot_nt(q_ss[h], k_ss[h]), 0.0)
            kks[h] = kks[h] + jnp.where(m_lv, _dot_nt(k_ss[h], k_ss[h]), 0.0)

    for h in range(bm):
        d0 = _rowsum_128(qs[h].astype(jnp.float32) * ks[h].astype(jnp.float32))
        qks[h] = qks[h] + jnp.where(eye_mask, _col_128_to_mat(d0), 0.0)

    qks = [jnp.where(same_docs[h], qks[h], 0.0) for h in range(bm)]
    kks = [jnp.where(same_docs[h] & stril_mask, kks[h], 0.0) for h in range(bm)]
    return qks, kks


def _intra_backward_tree7_multi(
    qs: list[Any], ks: list[Any], Gs: list[Any], dMs: list[Any], dKKs: list[Any],
    r: Any, c: Any, eye_mask: Any,
) -> tuple[list[Any], list[Any], list[Any]]:
    bm = len(qs)
    dQm = [jnp.zeros((128, 128), jnp.float32) for _ in range(bm)]
    dKm_col = [jnp.zeros((128, 128), jnp.float32) for _ in range(bm)]
    dKl_row = [jnp.zeros((128, 128), jnp.float32) for _ in range(bm)]
    dKl_col = [jnp.zeros((128, 128), jnp.float32) for _ in range(bm)]

    for step in _TREE_STEPS:
        hi_mask_bits = ~(step - 1)
        m_lv = ((r & hi_mask_bits) == ((c & hi_mask_bits) + step)) & ((r & step) != 0)
        is_hi = (r & step) != 0
        for h in range(bm):
            dm = jnp.where(m_lv, dMs[h], 0.0).astype(jnp.bfloat16)
            dl = jnp.where(m_lv, dKKs[h], 0.0).astype(jnp.bfloat16)
            eh = _eh_for_step(Gs[h], r, step, is_hi)
            q_s = (qs[h].astype(jnp.float32) * eh).astype(jnp.bfloat16)
            k_s = (ks[h].astype(jnp.float32) * eh).astype(jnp.bfloat16)
            dQm[h] = dQm[h] + _dot_nn(dm, k_s) * eh
            dKl_row[h] = dKl_row[h] + _dot_nn(dl, k_s) * eh
            dKm_col[h] = dKm_col[h] + _dot_tn(dm, q_s) * eh
            dKl_col[h] = dKl_col[h] + _dot_tn(dl, k_s) * eh

    for h in range(bm):
        m0 = _col_128_to_mat(_rowsum_128(jnp.where(eye_mask, dMs[h], 0.0)))
        dQm[h] = dQm[h] + m0 * ks[h].astype(jnp.float32)
        dKm_col[h] = dKm_col[h] + m0 * qs[h].astype(jnp.float32)

    dqs = dQm
    dks = [dKm_col[h] + dKl_row[h] + dKl_col[h] for h in range(bm)]
    dGs = [
        (qs[h].astype(jnp.float32) * dQm[h] + ks[h].astype(jnp.float32) * dKl_row[h])
        - (ks[h].astype(jnp.float32) * (dKm_col[h] + dKl_col[h]))
        for h in range(bm)
    ]
    return dqs, dks, dGs


# ============================================================================
# Forward & Backward Multi-Head Pallas VMEM Kernels (ZERO HBM Pre/Post-Pass!)
# ============================================================================

def _unpack_in_vmem(g_ref: Any, b8_ref: Any, dm_ref: Any, r: Any, h: int):
    dm = dm_ref[h]
    d_row = lax.broadcast_in_dim(_row_k_128_i32(dm, 0), (128, 128), (0, 1))
    sdoc = d_row == d_row.T
    rst_f = lax.broadcast_in_dim(_row_k_128_i32(dm, 1).astype(jnp.float32), (128, 128), (0, 1)).T
    rst_next_f = lax.broadcast_in_dim(_row_k_128_i32(dm, 2).astype(jnp.float32), (128, 128), (0, 1)).T
    fs_col = lax.broadcast_in_dim(_row_k_128_i32(dm, 3).astype(jnp.float32), (128, 128), (0, 1)).T > 0.5
    il_col = lax.broadcast_in_dim(_row_k_128_i32(dm, 4).astype(jnp.float32), (128, 128), (0, 1)).T > 0.5
    rst_full = lax.broadcast_in_dim(_row_k_128_i32(dm, 5).astype(jnp.float32), (128, 128), (0, 1)) > 0.5
    G = _seg_cumsum_vmem(g_ref[h].astype(jnp.float32), rst_f, r)
    G_end = _g_end_row_128(G)
    e_end = jnp.exp(jnp.minimum(G_end, 0.0))
    egs_f = jnp.where(fs_col, jnp.exp(jnp.minimum(G, 0.0)), 0.0)
    ete_f = jnp.where(il_col, jnp.exp(jnp.minimum(G_end - G, 0.0)), 0.0)
    b_col = _tile_8_to_row128(b8_ref[h]).T
    return G, b_col, e_end, rst_full, sdoc, egs_f, ete_f, rst_next_f


def _make_pallas_diag_fwd(Nc: int, bm: int, scale_k: float, interpret: bool = False) -> Any:
    def _fwd_kernel(qkv_ref, g_ref, b8_ref, dm_ref, s0_ref, o_ref, sa_ref, sf_ref, s_acc_ref):
        ci = pl.program_id(1)
        @pl.when(ci == 0)
        def _init_s():
            for h in range(bm):
                s_acc_ref[h] = s0_ref[h].astype(jnp.float32)

        r = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
        c = lax.broadcasted_iota(jnp.int32, (128, 128), 1)
        tril_mask = r >= c
        stril_mask = r > c
        eye_mask = r == c
        eye_bf16, dmasks = _make_inv_masks_128(r, c, stril_mask)

        qs = [(_l2_norm_pad128(qkv_ref[h, 0:128, :])[1] * scale_k).astype(jnp.bfloat16) for h in range(bm)]
        ks = [_l2_norm_pad128(qkv_ref[h, 128:256, :])[0] for h in range(bm)]
        vs = [qkv_ref[h, 256:384, :] for h in range(bm)]

        Gs, b_cols, e_ends, rst_fulls, sdocs, eG_ss, e_to_ends, Ss = [], [], [], [], [], [], [], []
        for h in range(bm):
            G, b_col, e_end, rst_full, sdoc, egs_f, ete_f, _ = _unpack_in_vmem(g_ref, b8_ref, dm_ref, r, h)
            Gs.append(G)
            b_cols.append(b_col)
            e_ends.append(e_end)
            rst_fulls.append(rst_full)
            sdocs.append(sdoc)
            eG_ss.append(egs_f)
            e_to_ends.append(ete_f)
            Ss.append(s_acc_ref[h])

        qks, kks = _intra_forward_tree7_multi(qs, ks, Gs, sdocs, r, c, eye_mask, stril_mask)
        Ls = [(kks[h] * b_cols[h]).astype(jnp.bfloat16) for h in range(bm)]
        A_invs = _inv_128_vmem_multi(Ls, eye_bf16, dmasks)

        rhs_uws = [
            jnp.concatenate([
                (vs[h].astype(jnp.float32) * b_cols[h]).astype(jnp.bfloat16),
                (ks[h].astype(jnp.float32) * (b_cols[h] * eG_ss[h])).astype(jnp.bfloat16),
            ], axis=1)
            for h in range(bm)
        ]
        UWs = [_dot_nn(A_invs[h], rhs_uws[h]).astype(jnp.bfloat16) for h in range(bm)]
        S_bf16s = [Ss[h].astype(jnp.bfloat16) for h in range(bm)]
        Rs = [(UWs[h][:, 0:128].astype(jnp.float32) - _dot_nn(UWs[h][:, 128:256], S_bf16s[h])).astype(jnp.bfloat16) for h in range(bm)]
        M_intras = [jnp.where(tril_mask, qks[h], 0.0).astype(jnp.bfloat16) for h in range(bm)]
        Q_decs = [(qs[h].astype(jnp.float32) * eG_ss[h]).astype(jnp.bfloat16) for h in range(bm)]
        Os = [
            _dot_nn(jnp.concatenate([Q_decs[h], M_intras[h]], axis=1), jnp.concatenate([S_bf16s[h], Rs[h]], axis=0)).astype(jnp.bfloat16)
            for h in range(bm)
        ]
        K_ends = [(ks[h].astype(jnp.float32) * e_to_ends[h]).astype(jnp.bfloat16) for h in range(bm)]
        S_nexts = [jnp.where(rst_fulls[h], 0.0, Ss[h] * e_ends[h].T) + _dot_tn(K_ends[h], Rs[h]) for h in range(bm)]

        for h in range(bm):
            o_ref[h] = Os[h]
            sa_ref[h, 0:128, :] = S_bf16s[h]
            sa_ref[h, 128:256, :] = A_invs[h]
            s_acc_ref[h] = S_nexts[h]

        @pl.when(ci == Nc - 1)
        def _store_sf():
            for h in range(bm):
                sf_ref[h] = s_acc_ref[h]

    def _run(qkv, g_128, b8, dmeta, s0):
        M = qkv.shape[0]
        return pl.pallas_call(
            _fwd_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((M, Nc, 128, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((M, Nc, 256, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((M, 128, 128), jnp.float32),
            ),
            grid=(M // bm, Nc),
            in_specs=(
                pl.BlockSpec((bm, None, 384, 128), lambda m, ci: (m, ci, 0, 0)),
                pl.BlockSpec((bm, None, 128, 128), lambda m, ci: (m, ci, 0, 0)),
                pl.BlockSpec((bm, None, 8, 128), lambda m, ci: (m, ci, 0, 0)),
                pl.BlockSpec((bm, None, 8, 128), lambda m, ci: (m, ci, 0, 0)),
                pl.BlockSpec((bm, 128, 128), lambda m, ci: (m, 0, 0)),
            ),
            out_specs=(
                pl.BlockSpec((bm, None, 128, 128), lambda m, ci: (m, ci, 0, 0)),
                pl.BlockSpec((bm, None, 256, 128), lambda m, ci: (m, ci, 0, 0)),
                pl.BlockSpec((bm, 128, 128), lambda m, ci: (m, 0, 0)),
            ),
            scratch_shapes=(pltpu.VMEM((bm, 128, 128), jnp.float32),),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
            interpret=interpret,
        )(qkv, g_128, b8, dmeta, s0)

    return _run


def _make_pallas_diag_bwd(Nc: int, bm: int, scale_k: float, interpret: bool = False) -> Any:
    def _bwd_kernel(qkv_ref, g_ref, b8_ref, dm_ref, sa_ref, dO_ref, dSf_ref, dqkv_ref, dg_ref, db_ref, dS0_ref, ds_acc_ref):
        cr = pl.program_id(1)
        @pl.when(cr == 0)
        def _init_ds():
            for h in range(bm):
                ds_acc_ref[h] = dSf_ref[h].astype(jnp.float32)

        r = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
        c = lax.broadcasted_iota(jnp.int32, (128, 128), 1)
        tril_mask = r >= c
        stril_mask = r > c
        eye_mask = r == c
        last_row_128 = r == 127
        col_k64 = (c < 64).astype(jnp.float32)

        q_norms = [_l2_norm_pad128(qkv_ref[h, 0:128, :]) for h in range(bm)]
        k_norms = [_l2_norm_pad128(qkv_ref[h, 128:256, :]) for h in range(bm)]
        qs = [(t[1] * scale_k).astype(jnp.bfloat16) for t in q_norms]
        ks = [t[0] for t in k_norms]
        vs = [qkv_ref[h, 256:384, :] for h in range(bm)]

        Gs, b_cols, e_ends, rst_fulls, sdocs, eG_ss, e_to_ends, rst_nexts = [], [], [], [], [], [], [], []
        S_ins, A_invs, dOs, dSs = [], [], [], []
        for h in range(bm):
            G, b_col, e_end, rst_full, sdoc, egs_f, ete_f, rn_f = _unpack_in_vmem(g_ref, b8_ref, dm_ref, r, h)
            Gs.append(G)
            b_cols.append(b_col)
            e_ends.append(e_end)
            rst_fulls.append(rst_full)
            sdocs.append(sdoc)
            eG_ss.append(egs_f)
            e_to_ends.append(ete_f)
            rst_nexts.append(rn_f)
            S_ins.append(sa_ref[h, 0:128, :])
            A_invs.append(sa_ref[h, 128:256, :])
            dOs.append(dO_ref[h])
            dSs.append(ds_acc_ref[h])

        qks, kks = _intra_forward_tree7_multi(qs, ks, Gs, sdocs, r, c, eye_mask, stril_mask)
        UWs = [
            _dot_nn(
                A_invs[h],
                jnp.concatenate([
                    (vs[h].astype(jnp.float32) * b_cols[h]).astype(jnp.bfloat16),
                    (ks[h].astype(jnp.float32) * (b_cols[h] * eG_ss[h])).astype(jnp.bfloat16),
                ], axis=1),
            ).astype(jnp.bfloat16)
            for h in range(bm)
        ]
        Rs = [(UWs[h][:, 0:128].astype(jnp.float32) - _dot_nn(UWs[h][:, 128:256], S_ins[h])).astype(jnp.bfloat16) for h in range(bm)]
        M_intras = [jnp.where(tril_mask, qks[h], 0.0).astype(jnp.bfloat16) for h in range(bm)]
        Q_decs = [(qs[h].astype(jnp.float32) * eG_ss[h]).astype(jnp.bfloat16) for h in range(bm)]
        K_ends = [(ks[h].astype(jnp.float32) * e_to_ends[h]).astype(jnp.bfloat16) for h in range(bm)]

        dS_bf16s = [dSs[h].astype(jnp.bfloat16) for h in range(bm)]
        dRs = [(_dot_tn(M_intras[h], dOs[h]) + _dot_nn(K_ends[h], dS_bf16s[h])).astype(jnp.bfloat16) for h in range(bm)]
        dMs = [jnp.where(sdocs[h] & tril_mask, _dot_nt(dOs[h], Rs[h]), 0.0) for h in range(bm)]
        dQ_decs = [_dot_nt(dOs[h], S_ins[h]) for h in range(bm)]
        dK_ends = [_dot_nt(Rs[h], dS_bf16s[h]) for h in range(bm)]

        dUs = [dRs[h] for h in range(bm)]
        dWs = [(-_dot_nt(dRs[h], S_ins[h])).astype(jnp.bfloat16) for h in range(bm)]
        dS_from_R = [-_dot_tn(UWs[h][:, 128:256], dRs[h]) for h in range(bm)]
        dS_from_O = [_dot_tn(Q_decs[h], dOs[h]) for h in range(bm)]
        drhs_uw = [_dot_tn(A_invs[h], jnp.concatenate([dUs[h], dWs[h]], axis=1)) for h in range(bm)]
        dLs = [jnp.where(sdocs[h] & stril_mask, -_dot_nt(drhs_uw[h].astype(jnp.bfloat16), UWs[h]), 0.0) for h in range(bm)]
        dKKs = [dLs[h] * b_cols[h] for h in range(bm)]

        dqs_i, dks_i, dGs_i = _intra_backward_tree7_multi(qs, ks, Gs, dMs, dKKs, r, c, eye_mask)

        for h in range(bm):
            drhs_u = drhs_uw[h][:, 0:128]
            drhs_w = drhs_uw[h][:, 128:256]
            egs_f = eG_ss[h]
            ete_f = e_to_ends[h]
            dv_f = drhs_u * b_cols[h]
            dk_w_f = drhs_w * b_cols[h] * egs_f
            dk_end_f = dK_ends[h] * ete_f
            dq_tot_n = (dqs_i[h] + dQ_decs[h] * egs_f) * scale_k
            dk_tot_n = dks_i[h] + dk_w_f + dk_end_f

            db_row = _rowsum_128(dLs[h] * kks[h] + drhs_u * vs[h].astype(jnp.float32) + drhs_w * ks[h].astype(jnp.float32) * egs_f)
            db8 = lax.broadcast_in_dim(db_row, (128, 128), (0, 1)).T[0:8, :]

            dG_inter = (dQ_decs[h] * Q_decs[h].astype(jnp.float32)) + (drhs_w * ks[h].astype(jnp.float32) * b_cols[h] * egs_f) - (dK_ends[h] * K_ends[h].astype(jnp.float32))
            dG_end_carry = jnp.where(rst_fulls[h], 0.0, dSs[h] * S_ins[h].astype(jnp.float32) * e_ends[h].T)
            dG_end_k = _colsum_128(dK_ends[h] * K_ends[h].astype(jnp.float32)) + _colsum_128(dG_end_carry.T)
            dG_end_128 = jnp.where(last_row_128, jnp.tile(dG_end_k, (128, 1)), 0.0)
            dG_tot = (dGs_i[h] + dG_inter + dG_end_128) * col_k64
            # Exact in-VMEM reverse segmented cumsum (FP32)! Zero HBM flip / scan!
            dg_128 = _seg_suffix_sum_vmem(dG_tot, rst_nexts[h], r) * col_k64

            dq_raw = _l2_norm_bwd_vmem(dq_tot_n, q_norms[h][1], q_norms[h][2]) * col_k64
            dk_raw = _l2_norm_bwd_vmem(dk_tot_n, k_norms[h][1], k_norms[h][2]) * col_k64

            dqkv_ref[h, 0:128, :] = dq_raw.astype(jnp.bfloat16)
            dqkv_ref[h, 128:256, :] = dk_raw.astype(jnp.bfloat16)
            dqkv_ref[h, 256:384, :] = (dv_f * col_k64).astype(jnp.bfloat16)
            dg_ref[h] = dg_128.astype(jnp.bfloat16)
            db_ref[h] = db8.astype(jnp.float32)

            dS_carry = jnp.where(rst_fulls[h], 0.0, dSs[h] * e_ends[h].T)
            ds_acc_ref[h] = dS_carry + dS_from_O[h] + dS_from_R[h]

        @pl.when(cr == Nc - 1)
        def _store_ds0():
            for h in range(bm):
                dS0_ref[h] = ds_acc_ref[h]

    def _run(qkv, g_128, b8, dmeta, sa, dO, dSf):
        M = qkv.shape[0]
        return pl.pallas_call(
            _bwd_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((M, Nc, 384, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((M, Nc, 128, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((M, Nc, 8, 128), jnp.float32),
                jax.ShapeDtypeStruct((M, 128, 128), jnp.float32),
            ),
            grid=(M // bm, Nc),
            in_specs=(
                pl.BlockSpec((bm, None, 384, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, None, 128, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, None, 8, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, None, 8, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, None, 256, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, None, 128, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, 128, 128), lambda m, cr: (m, 0, 0)),
            ),
            out_specs=(
                pl.BlockSpec((bm, None, 384, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, None, 128, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, None, 8, 128), lambda m, cr: (m, Nc - 1 - cr, 0, 0)),
                pl.BlockSpec((bm, 128, 128), lambda m, cr: (m, 0, 0)),
            ),
            scratch_shapes=(pltpu.VMEM((bm, 128, 128), jnp.float32),),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
            interpret=interpret,
        )(qkv, g_128, b8, dmeta, sa, dO, dSf)

    return _run


# ============================================================================
# Public Entry Point + Clean Single-Pass `custom_vjp` (ZERO Dummy Tensors!)
# ============================================================================

_DIAG_FWD_CACHE: dict[tuple[int, int, float, bool], Any] = {}
_DIAG_BWD_CACHE: dict[tuple[int, int, float, bool], Any] = {}
_DIAG_WRAP_CACHE: dict[tuple[int, int, float, bool], Any] = {}
_DIAG_LOGGED: set[tuple[int, int]] = set()


def _get_diag_op(Nc: int, bm: int, scale_k: float, interpret: bool) -> Any:
    key = (Nc, bm, scale_k, interpret)
    if key in _DIAG_WRAP_CACHE:
        return _DIAG_WRAP_CACHE[key]

    fwd_impl = _DIAG_FWD_CACHE.setdefault(key, _make_pallas_diag_fwd(Nc, bm, scale_k, interpret=interpret))
    bwd_impl = _DIAG_BWD_CACHE.setdefault(key, _make_pallas_diag_bwd(Nc, bm, scale_k, interpret=interpret))

    @jax.custom_vjp
    def _op(qkv_w, g_w, b8_w, s0_w, dm_w):
        o, _, sf = fwd_impl(qkv_w, g_w, b8_w, dm_w, s0_w)
        return o, sf

    def _op_fwd(qkv_w, g_w, b8_w, s0_w, dm_w):
        o, sa, sf = fwd_impl(qkv_w, g_w, b8_w, dm_w, s0_w)
        return (o, sf), (qkv_w, g_w, b8_w, dm_w, sa)

    def _op_bwd(res, g_out):
        qkv_w, g_w, b8_w, dm_w, sa = res
        dO, dSf = g_out
        dqkv, dg, db8, dS0 = bwd_impl(
            qkv_w, g_w, b8_w, dm_w, sa, dO.astype(jnp.bfloat16), dSf.astype(jnp.float32)
        )
        # Note: b8 is repeat(b_mnc, 8, axis=2), so cotangent w.r.t. b8 is exact db8 / 8.0 (or slice [0] after sum)!
        return dqkv, dg, db8 * (1.0 / 8.0), dS0, jnp.zeros(dm_w.shape, dtype=jax.dtypes.float0)

    _op.defvjp(_op_fwd, _op_bwd)
    _DIAG_WRAP_CACHE[key] = _op
    return _op


def _resolve_bm(M: int) -> int:
    req = int(os.environ.get("V10_PALLAS_KDA_BM", "4"))
    for cand in (req, 4, 2, 1):
        if cand >= 1 and (M % cand == 0):
            return cand
    return 1


def can_use_pallas_diag_kda(T: int, K: int, V: int) -> bool:
    return HAS_PALLAS_TPU and (K == 64) and (V == 64) and (T % 128 == 0)


def kda_diag_pallas_v10(
    q: jnp.ndarray,                              # [B, T, H, 64]
    k: jnp.ndarray,                              # [B, T, H, 64]
    v: jnp.ndarray,                              # [B, T, H, 64]
    g_raw: jnp.ndarray,                          # [B, T, H, 64]
    beta: jnp.ndarray,                           # [B, T, H]
    A_log: jnp.ndarray,                          # [H] fp32
    dt_bias: jnp.ndarray,                        # [H * 64] fp32
    doc_ids: Optional[jnp.ndarray] = None,       # [B, T] int32
    S_init: Optional[jnp.ndarray] = None,        # [B, H, 64, 64] fp32
    prev_doc_id: Optional[jnp.ndarray] = None,   # [B] int32
    doc_meta: Optional[jnp.ndarray] = None,      # Optional prebuilt [B*H, T//128, 8, 128] int32 (shared across 12L!)
    force_interpret: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact Per-Channel Diagonal-Decay KDA V3 (100% In-VMEM Hillis-Steele, zero HBM pre/post-pass!)."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    assert K == 64 and V == 64 and T % 128 == 0, f"Expected K=V=64, T%128==0; got {(B, T, H, K, V)}"
    Nc = T // 128
    M = B * H
    scale_k = float(K ** -0.5)

    def _to_mnc128(x):
        t = jnp.transpose(x.reshape(B, Nc, 128, H, 64), (0, 3, 1, 2, 4)).reshape(M, Nc, 128, 64)
        return jnp.pad(t, ((0, 0), (0, 0), (0, 0), (0, 64))).astype(jnp.bfloat16)

    qkv = jnp.concatenate([_to_mnc128(q), _to_mnc128(k), _to_mnc128(v)], axis=2)
    g_128 = _to_mnc128(kda_per_channel_gate(g_raw, A_log, dt_bias))
    b_mnc = jnp.transpose(beta.astype(jnp.float32).reshape(B, Nc, 128, H), (0, 3, 1, 2)).reshape(M, Nc, 128)
    b8 = jnp.repeat(b_mnc[:, :, None, :], 8, axis=2)
    dm = build_v10_doc_meta(doc_ids, prev_doc_id, B, H, T) if doc_meta is None else doc_meta

    s0_in = jnp.zeros((B, H, 64, 64), jnp.float32) if S_init is None else S_init.astype(jnp.float32)
    s0_128 = jnp.pad(s0_in.reshape(M, 64, 64), ((0, 0), (0, 64), (0, 64)))

    use_interp = bool(force_interpret or jax.default_backend() != "tpu")
    bm = 1 if use_interp else _resolve_bm(M)
    if (not use_interp) and (bm, Nc) not in _DIAG_LOGGED:
        print(f"  [v10 Pallas KDA-DIAG V3] In-VMEM Hillis-Steele + Zero-Copy (C=128, bm={bm}, grid=({M//bm},{Nc}))!", flush=True)
        _DIAG_LOGGED.add((bm, Nc))

    O_128, Sf_128 = _get_diag_op(Nc, bm, scale_k, use_interp)(
        qkv, g_128, b8, s0_128, lax.stop_gradient(dm)
    )
    O = jnp.transpose(O_128[:, :, :, :64].reshape(B, H, Nc, 128, 64), (0, 2, 3, 1, 4)).reshape(B, T, H, 64)
    Sf = Sf_128[:, :64, :64].reshape(B, H, 64, 64)
    return O, Sf
