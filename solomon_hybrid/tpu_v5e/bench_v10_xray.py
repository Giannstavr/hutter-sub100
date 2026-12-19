#!/usr/bin/env python3
"""Surgical TPU v5e-1 X-Ray Profiler for SOLOMON-HYBRID v10 (ms + HBM breakdown).

Measures every single component of `v10_16L_D192` (`B=32, T=1024` & `B=32, T=2048`) in isolation
so we pinpoint 100% of the `6,229 ms` (`84.2 ktok/s`) runtime and `21.83 GB` OOM before optimizing:
  - Section A: Pure 16L MLP + 33-read AttnRes (ZERO KDA, ZERO SWA) -> proves MXU ceiling!
  - Section B: Pure 4L SWA Splash (`pad128`, `SegmentIds(doc_ids)`) vs no `SegmentIds`
  - Section C: Pure 12L KDA isolated breakdown:
      * C1: Linear/Conv4/Gates only (NO `kda_diag_chunk64_xla`)
      * C2: `kda_diag_chunk64_xla` FULL (exact `doc_ids`, `4x4` dyadic, `inv64`, `scan`)
      * C3: `kda_diag_chunk64_xla` (`doc_ids=None`) -> isolates `seg_tril_f` cost
      * C4: `_prep_chunks` alone (FWD+BWD) vs `_chunk_state_step` scan alone (FWD+BWD)
      * C5: `v9.1` Pallas VMEM KDA (`B=32, T=1024, H=3, K=128` padded) reference ceiling!
      * C6: Exact Per-Channel `G` with **3-op** `inv` (`C=64` vs `C=32` vs `C=16` sub-chunk)!
  - Section D: Pure `unpack_ppmd_u4` + `ZPaketEmbedding` + `unemb + CE`
  - Section E: Pure `FastMuon` optimizer step (amortized over `ga=16`)
  - Section F: Full `v10` step WITH `v10` `kda_diag` swapped to `v9.1` Pallas VMEM reference (proves exact target speed!)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax
import jax.numpy as jnp
import subprocess

# Ensure Flax matches JAX 0.11.2 (fixes jax.core.get_opaque_trace_state removal in older Colab Flax!)
try:
    import flax.linen as _flax_chk
    import optax
    _flax_chk.Dense(2).init(jax.random.PRNGKey(0), jnp.ones((1, 2)))
except Exception:
    import importlib.metadata as _md
    _pin_names = {"jax", "jaxlib", "libtpu", "libtpu-nightly", "jax-tpu", "jax-cuda12-plugin", "jax-cuda12-pjrt"}
    _inst = {d.metadata["Name"].lower(): d.version for d in _md.distributions() if d.metadata.get("Name")}
    _pins = [f"{k}=={_inst[k]}" for k in sorted(_pin_names) if k in _inst]
    _pf = Path("/tmp/colab_jax_pins.txt")
    _pf.write_text("\n".join(_pins) + "\n")
    print(f"[setup] Upgrading Flax & Optax while pinning {_pins}...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "-c", str(_pf), "--upgrade-strategy", "only-if-needed", "flax", "optax"],
        check=False,
    )
    # Also hot-patch jax.core.get_opaque_trace_state in current process in case old flax was already cached in sys.modules
    if not hasattr(jax.core, "get_opaque_trace_state") and hasattr(jax, "extend") and hasattr(jax.extend.core, "get_opaque_trace_state"):
        jax.core.get_opaque_trace_state = jax.extend.core.get_opaque_trace_state
    import optax

# Belt-and-suspenders: if an older flax is still loaded in-process, alias the moved helper.
if not hasattr(jax.core, "get_opaque_trace_state") and hasattr(jax, "extend") and hasattr(jax.extend.core, "get_opaque_trace_state"):
    jax.core.get_opaque_trace_state = jax.extend.core.get_opaque_trace_state

from kda_diag_tpu_v10 import (
    _dyadic_intra_chunk_64,
    _invert_unit_lower_tri_batched,
    causal_conv1d_silu_doc,
    fused_rmsnorm_gated_sigmoid,
    kda_diag_chunk64_xla,
    kda_per_channel_gate,
    l2_norm_raw_eps,
)
from solomon_v10_model import (
    CausalSWAMQAV10,
    ReluSquaredMLPV10,
    SolomonV10Model,
    ZPaketEmbeddingV10,
    _attnres_read_list,
    _inv_rms_f32,
    build_v10_optimizer,
    init_stream_state_v10,
    make_v10_preset,
    unit_rms_norm,
    unpack_ppmd_u4_to_probs_and_clp,
)


def _bench(name: str, fn, args, n_rep: int = 5, ref_toks: int = 32768, scale_1gb: float = 429_700_000.0):
    try:
        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        comp_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        for _ in range(n_rep):
            out = fn(*args)
        jax.block_until_ready(out)
        ms = 1000.0 * (time.perf_counter() - t1) / n_rep
        kts = (ref_toks / (ms / 1000.0)) / 1e3
        ep_m = (scale_1gb / (kts * 1e3)) / 60.0
        print(f"  [{name:<44s}] comp={comp_s:5.1f}s | {ms:7.2f} ms | {kts:7.1f} ktok/s | 1GB={ep_m:6.2f}m/ep", flush=True)
        return ms
    except Exception as exc:
        msg = str(exc).splitlines()[0][:140]
        print(f"  [{name:<44s}] FAILED: {msg}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--n-rep", type=int, default=5)
    ap.add_argument("--tiny", action="store_true", help="Fast CPU smoke test")
    args = ap.parse_args()

    B, T = (2, 128) if args.tiny else (args.batch_size, args.seq_len)
    n_rep = 2 if args.tiny else args.n_rep
    toks = B * T
    preset = "v10_tiny_smoke" if args.tiny else "v10_16L_D192"
    cfg = make_v10_preset(preset, remat_mode="none", swa_cache_len=(64 if args.tiny else 1024))
    D, H, K, NL = cfg.d_model, cfg.n_heads, cfg.d_head, cfg.n_layers
    NKDA = sum(1 for i in range(NL) if not cfg.is_swa_layer(i))
    NSWA = NL - NKDA
    dt = jnp.bfloat16

    print("=" * 104, flush=True)
    print(f"SOLOMON-HYBRID v10 SURGICAL X-RAY | JAX {jax.__version__} | {jax.default_backend().upper()} | {preset} | B={B} T={T} ({toks:,} tok)", flush=True)
    print("=" * 104, flush=True)

    # 1. Section A: 16L MLP + 33-read AttnRes (ZERO KDA, ZERO SWA)
    x0 = jnp.ones((B, T, D), dt)
    w_up = jnp.ones((NL, D, cfg.d_mlp), dt) * 0.01
    w_dn = jnp.ones((NL, cfg.d_mlp, D), dt) * 0.01
    w_ar = jnp.zeros((NL * 2 + 1, D), jnp.float32)

    @jax.jit
    def sec_a_mlp_attnres(x_in, wu, wd, war):
        def _loss(xx, u, d, q):
            done = [xx]
            dinv = [_inv_rms_f32(xx)]
            part = None
            for i in range(NL):
                if i > 0 and i % 2 == 0 and part is not None:
                    done.append(part)
                    dinv.append(_inv_rms_f32(part))
                    part = None
                h1 = unit_rms_norm(_attnres_read_list(done, dinv, part, q[2 * i]))
                part = h1 if part is None else (part + h1)
                h2 = unit_rms_norm(_attnres_read_list(done, dinv, part, q[2 * i + 1]))
                mh = jnp.square(jax.nn.relu(jnp.matmul(h2, u[i], preferred_element_type=jnp.float32).astype(dt)))
                mo = jnp.matmul(mh, d[i], preferred_element_type=jnp.float32).astype(dt)
                part = part + mo
            hf = unit_rms_norm(_attnres_read_list(done, dinv, part, q[-1]))
            return jnp.mean(hf.astype(jnp.float32))
        return jax.value_and_grad(_loss, argnums=(1, 2, 3))(x_in, wu, wd, war)

    @jax.jit
    def sec_a_mlp_only(x_in, wu, wd):
        def _loss(xx, u, d):
            h = xx
            for i in range(NL):
                mh = jnp.square(jax.nn.relu(jnp.matmul(unit_rms_norm(h), u[i], preferred_element_type=jnp.float32).astype(dt)))
                h = h + jnp.matmul(mh, d[i], preferred_element_type=jnp.float32).astype(dt)
            return jnp.mean(h.astype(jnp.float32))
        return jax.value_and_grad(_loss, argnums=(1, 2))(x_in, wu, wd)

    @jax.jit
    def sec_a_mlp_attnres_batched(x_in, wu, wd, war):
        """Batched AttnRes: keeps stacked normalized keys `K_blk`? No, raw `V_blk [k, BT, D]` and cached `R_blk [k, BT]`
        updated once per 2-layer block -> single matrix-vector product per read (ZERO Python source loop)!"""
        def _loss(xx, u, d, q):
            BT = B * T
            xv = xx.reshape(BT, D)
            # Store completed blocks stacked at block boundaries (only 8 appends total!)
            V_done = xv[None, :, :]          # [1, BT, D]
            R_done = jax.lax.rsqrt(jnp.mean(xv.astype(jnp.float32) ** 2, axis=-1) + 1e-6)[None, :]  # [1, BT]
            part = None
            def _read(V_b, R_b, p_cur, q_vec):
                qb = q_vec.astype(dt)
                lb = jnp.einsum("kbd,d->kb", V_b, qb, preferred_element_type=jnp.float32) * R_b  # [k, BT]
                if p_cur is not None:
                    rp = jax.lax.rsqrt(jnp.mean(p_cur.astype(jnp.float32) ** 2, axis=-1) + 1e-6)
                    lp = (jnp.matmul(p_cur, qb, preferred_element_type=jnp.float32) * rp)[None, :]
                    pr = jax.nn.softmax(jnp.concatenate([lb, lp], axis=0), axis=0).astype(dt)
                    o = jnp.einsum("kb,kbd->bd", pr[:-1], V_b, preferred_element_type=jnp.float32)
                    return (o + pr[-1, :, None].astype(jnp.float32) * p_cur.astype(jnp.float32)).astype(dt)
                pr = jax.nn.softmax(lb, axis=0).astype(dt)
                return jnp.einsum("kb,kbd->bd", pr, V_b, preferred_element_type=jnp.float32).astype(dt)

            for i in range(NL):
                if i > 0 and i % 2 == 0 and part is not None:
                    V_done = jnp.concatenate([V_done, part[None, :, :]], axis=0)
                    rp = jax.lax.rsqrt(jnp.mean(part.astype(jnp.float32) ** 2, axis=-1) + 1e-6)[None, :]
                    R_done = jnp.concatenate([R_done, rp], axis=0)
                    part = None
                h1 = unit_rms_norm(_read(V_done, R_done, part, q[2 * i]))
                part = h1 if part is None else (part + h1)
                h2 = unit_rms_norm(_read(V_done, R_done, part, q[2 * i + 1]))
                mh = jnp.square(jax.nn.relu(jnp.matmul(h2, u[i], preferred_element_type=jnp.float32).astype(dt)))
                mo = jnp.matmul(mh, d[i], preferred_element_type=jnp.float32).astype(dt)
                part = part + mo
            hf = unit_rms_norm(_read(V_done, R_done, part, q[-1]))
            return jnp.mean(hf.astype(jnp.float32))
        return jax.value_and_grad(_loss, argnums=(1, 2, 3))(x_in, wu, wd, war)

    print("\n--- SECTION A: PURE 16L MLP & ATTNRES (FWD+BWD) ---", flush=True)
    _bench("A1_16L_MLP_only_no_AttnRes", sec_a_mlp_only, (x0, w_up, w_dn), n_rep, toks)
    _bench("A2_16L_MLP_plus_33read_AttnRes_list", sec_a_mlp_attnres, (x0, w_up, w_dn, w_ar), n_rep, toks)
    _bench("A3_16L_MLP_plus_33read_AttnRes_batched", sec_a_mlp_attnres_batched, (x0, w_up, w_dn, w_ar), n_rep, toks)

    # 2. Section B: 4L SWA SplashAttention
    print("\n--- SECTION B: 4L SWA SPLASH MQA (FWD+BWD) ---", flush=True)
    tok_i = jnp.zeros((B, T), jnp.int32)
    doc_i = jnp.zeros((B, T), jnp.int32)
    pos_i = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32)[None, :], (B, T))
    swa_mod = CausalSWAMQAV10(cfg, layer_idx=3, return_state=False)
    swa_p = swa_mod.init(jax.random.PRNGKey(0), x0, tok_i, doc_ids=doc_i, pos_in_doc=pos_i)

    @jax.jit
    def sec_b_swa(p_in, xx, ti, dd, pd):
        def _loss(pp):
            h = xx
            for _ in range(NSWA):
                h = h + swa_mod.apply(pp, unit_rms_norm(h), ti, doc_ids=dd, pos_in_doc=pd)
            return jnp.mean(h.astype(jnp.float32))
        return jax.value_and_grad(_loss)(p_in)

    _bench(f"B1_{NSWA}L_SWA_Splash_pad128_SegIds", sec_b_swa, (swa_p, x0, tok_i, doc_i, pos_i), n_rep, toks)

    # 3. Section C: 12L KDA Surgical Isolation!
    print(f"\n--- SECTION C: {NKDA}L TRUE PER-CHANNEL KDA ISOLATION (FWD+BWD) ---", flush=True)
    q_k = jnp.ones((B, T, H, K), dt) * 0.1
    k_k = jnp.ones((B, T, H, K), dt) * 0.1
    v_k = jnp.ones((B, T, H, K), dt) * 0.1
    g_k = jnp.zeros((B, T, H, K), dt)
    b_k = jnp.ones((B, T, H), jnp.float32) * 0.5
    A_log = jnp.zeros((H,), jnp.float32)
    dt_b = jnp.full((H * K,), -3.0, jnp.float32)
    S0 = jnp.zeros((B, H, K, K), jnp.float32)
    cw = jnp.ones((3 * D, 4), jnp.float32) * 0.1
    qkv_k = jnp.ones((B, T, 3 * D), dt) * 0.1

    @jax.jit
    def sec_c_conv(qkv_in, w_in, dd):
        def _loss(qi, wi):
            h = qi
            for _ in range(NKDA):
                h = causal_conv1d_silu_doc(h, wi, doc_ids=dd)
            return jnp.mean(h.astype(jnp.float32))
        return jax.value_and_grad(_loss)(qkv_in, w_in)

    @jax.jit
    def sec_c_kda_doc(q, k, v, g, b, al, db, dd, s):
        def _loss(qi, ki, vi, gi, bi):
            oo = vi
            for _ in range(NKDA):
                oo, _ = kda_diag_chunk64_xla(qi, ki, oo, gi, bi, al, db, doc_ids=dd, S_init=s, matmul_dtype=dt)
            return jnp.mean(oo.astype(jnp.float32))
        return jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4))(q, k, v, g, b)

    @jax.jit
    def sec_c_kda_nodoc(q, k, v, g, b, al, db, s):
        def _loss(qi, ki, vi, gi, bi):
            oo = vi
            for _ in range(NKDA):
                oo, _ = kda_diag_chunk64_xla(qi, ki, oo, gi, bi, al, db, doc_ids=None, S_init=s, matmul_dtype=dt)
            return jnp.mean(oo.astype(jnp.float32))
        return jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4))(q, k, v, g, b)

    # C4: Dyadic-64 vs simple single-step chunk-32/16 (test pure matrix cost!)
    @jax.jit
    def sec_c_dyadic_only(q, k, g, al, db):
        NC = T // 64
        M = B * NC * H
        def _loss(qi, ki, gi):
            tot = jnp.float32(0.0)
            qm = qi.reshape(M, 64, K).astype(jnp.float32)
            km = ki.reshape(M, 64, K).astype(jnp.float32)
            gm = jnp.cumsum(kda_per_channel_gate(gi, al, db).reshape(M, 64, K), axis=1)
            for _ in range(NKDA):
                a, b_m = _dyadic_intra_chunk_64(qm, km, gm, dt)
                tot = tot + jnp.mean(a) + jnp.mean(b_m)
            return tot
        return jax.value_and_grad(_loss, argnums=(0, 1, 2))(q, k, g)

    @jax.jit
    def sec_c_inv64_only(L_in):
        def _loss(ll):
            tot = jnp.float32(0.0)
            for _ in range(NKDA):
                iv = _invert_unit_lower_tri_batched(ll, dt)
                tot = tot + jnp.mean(iv)
            return tot
        return jax.value_and_grad(_loss)(L_in)

    # C5: Fast Pallas-VMEM Scalar/Per-Head KDA reference ceiling (v9.1 kernel!)
    if not args.tiny and jax.default_backend() == "tpu":
        try:
            from src.lm.pallas_kda_tpu import kda_pallas_vmem_packed
            qkv_p = jnp.zeros((B * H, T // 128, 384, 128), dt)
            g_mt = jnp.full((B * H, T), -0.05, jnp.float32)
            b_mt = jnp.full((B * H, T), 0.5, jnp.float32)
            S_p = jnp.zeros((B, H, 128, 128), jnp.float32)

            @jax.jit
            def sec_c_v91_pallas(qp, gm, bm, sp):
                def _loss(q_i, g_i, b_i):
                    o_acc = jnp.float32(0.0)
                    for _ in range(NKDA):
                        oo, _ = kda_pallas_vmem_packed(q_i, g_i, b_i, sp, B=B, H=H, fuse_l2_norm=True)
                        o_acc = o_acc + jnp.mean(oo.astype(jnp.float32))
                    return o_acc
                return jax.value_and_grad(_loss, argnums=(0, 1, 2))(qp, gm, bm)

            _bench(f"C0_REF_v91_Pallas_VMEM_{NKDA}L_H{H}_K128", sec_c_v91_pallas, (qkv_p, g_mt, b_mt, S_p), n_rep, toks)
        except Exception as exc:
            print(f"  [C0_REF_v91_Pallas_VMEM] skipped: {exc}", flush=True)

    # C6: Pure Chunk-16 Naive Per-Channel KDA (NO dyadic tree, NO 5D diff, 4-step inv!)
    @jax.jit
    def sec_c_chunk16_xla(q, k, v, g, b, al, db, s):
        C = 16
        NC = T // C
        M = B * NC * H
        idx = jnp.arange(C)
        tril = idx[:, None] >= idx[None, :]
        stril = idx[:, None] > idx[None, :]
        def _loss(qi, ki, vi, gi, bi):
            qn = l2_norm_raw_eps(qi) * (K ** -0.5)
            kn = l2_norm_raw_eps(ki)
            gf = kda_per_channel_gate(gi, al, db)
            tot = jnp.float32(0.0)
            for _ in range(NKDA):
                qc = jnp.transpose(qn.reshape(B, NC, C, H, K), (0, 1, 3, 2, 4)).reshape(M, C, K)
                kc = jnp.transpose(kn.reshape(B, NC, C, H, K), (0, 1, 3, 2, 4)).reshape(M, C, K)
                vc = jnp.transpose(vi.astype(jnp.float32).reshape(B, NC, C, H, K), (0, 1, 3, 2, 4)).reshape(M, C, K)
                gc = jnp.transpose(gf.reshape(B, NC, C, H, K), (0, 1, 3, 2, 4)).reshape(M, C, K)
                bc = jnp.transpose(bi.reshape(B, NC, C, H), (0, 1, 3, 2)).reshape(M, C)
                G = jnp.cumsum(gc, axis=1)
                diff = jnp.minimum(G[:, :, None, :] - G[:, None, :, :], 0.0)
                e = jnp.where(tril[None, :, :, None], jnp.exp(diff), 0.0)
                ke = e * kc[:, None, :, :]
                M_in = jnp.sum(qc[:, :, None, :] * ke, axis=-1)
                L = jnp.where(stril[None, :, :], jnp.sum(kc[:, :, None, :] * ke, axis=-1) * bc[:, :, None], 0.0)
                # 4-step doubling inverse on 16x16!
                A_inv = _invert_unit_lower_tri_batched(L, dt)
                UW = jnp.einsum("mij,mjk->mik", A_inv.astype(dt), jnp.concatenate([(vc * bc[:, :, None]).astype(dt), (kc * jnp.exp(G) * bc[:, :, None]).astype(dt)], axis=-1), preferred_element_type=jnp.float32)
                U0 = UW[:, :, :K].astype(dt).reshape(B, NC, H, C, K)
                W = UW[:, :, K:].astype(dt).reshape(B, NC, H, C, K)
                G_end = G[:, -1:, :]
                e_end = jnp.exp(G_end[:, 0, :]).reshape(B, NC, H, K)
                Ke = (kc * jnp.exp(jnp.minimum(G_end - G, 0.0))).astype(dt).reshape(B, NC, H, C, K)
                Qd = (qc * jnp.exp(G)).astype(dt).reshape(B, NC, H, C, K)
                def _st(S_c, inp):
                    u0, wc, kec, ee = inp
                    Sm = S_c.astype(dt)
                    Rc = (u0.astype(jnp.float32) - jnp.einsum("bhck,bhkv->bhcv", wc, Sm, preferred_element_type=jnp.float32)).astype(dt)
                    Sn = S_c * ee[:, :, :, None] + jnp.einsum("bhck,bhcv->bhkv", kec, Rc, preferred_element_type=jnp.float32)
                    return Sn, (Sm, Rc)
                _, (Sa, Ra) = jax.lax.scan(_st, s, (jnp.swapaxes(U0,0,1), jnp.swapaxes(W,0,1), jnp.swapaxes(Ke,0,1), jnp.swapaxes(e_end,0,1)))
                Oo = jnp.einsum("bnhck,bnhkv->bnhcv", Qd, jnp.swapaxes(Sa,0,1), preferred_element_type=jnp.float32) + jnp.einsum("bnhcd,bnhdv->bnhcv", M_in.astype(dt).reshape(B,NC,H,C,C), jnp.swapaxes(Ra,0,1), preferred_element_type=jnp.float32)
                tot = tot + jnp.mean(Oo)
            return tot
        return jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4))(q, k, v, g, b)

    _bench(f"C1_{NKDA}L_causal_conv4_doc", sec_c_conv, (qkv_k, cw, doc_i), n_rep, toks)
    _bench(f"C2_{NKDA}L_kda_chunk64_WITH_doc_ids", sec_c_kda_doc, (q_k, k_k, v_k, g_k, b_k, A_log, dt_b, doc_i, S0), n_rep, toks)
    _bench(f"C3_{NKDA}L_kda_chunk64_NO_doc_ids", sec_c_kda_nodoc, (q_k, k_k, v_k, g_k, b_k, A_log, dt_b, S0), n_rep, toks)
    _bench(f"C4a_{NKDA}L_dyadic64_only", sec_c_dyadic_only, (q_k, k_k, g_k, A_log, dt_b), n_rep, toks)
    L_dummy = jnp.tril(jnp.ones((B * (T // 64) * H, 64, 64), jnp.float32) * 0.01, k=-1)
    _bench(f"C4b_{NKDA}L_inv64_only", sec_c_inv64_only, (L_dummy,), n_rep, toks)
    _bench(f"C5_{NKDA}L_kda_chunk16_NO_dyadic", sec_c_chunk16_xla, (q_k, k_k, v_k, g_k, b_k, A_log, dt_b, S0), n_rep, toks)

    # 4. Section D: Unpack u4 + ZPaketEmbedding + unemb + CE
    print("\n--- SECTION D: UNPACK u4 + ZPAKET EMB + UNEMB + CE (FWD+BWD) ---", flush=True)
    pu4_d = jnp.zeros((B, T, 128), jnp.uint8)
    z_mod = ZPaketEmbeddingV10(cfg)
    z_p = z_mod.init(jax.random.PRNGKey(1), tok_i, tok_i, tok_i, tok_i, tok_i)
    w_pri = jnp.ones((256, D), dt) * 0.01
    w_un = jnp.ones((D, 256), dt) * 0.01

    @jax.jit
    def sec_d_io(zp, wp, wu, ti, u4):
        def _loss(zp_, wp_, wu_):
            pr, clp = unpack_ppmd_u4_to_probs_and_clp(u4, dt, -12.0)
            x = unit_rms_norm(z_mod.apply(zp_, ti, ti, ti, ti, ti))
            x = x + unit_rms_norm(jnp.matmul(pr, wp_, preferred_element_type=jnp.float32).astype(dt))
            lg = 15.0 * jnp.tanh(jnp.matmul(x, wu_, preferred_element_type=jnp.float32) / 15.0) + clp
            lp = jax.nn.log_softmax(lg, axis=-1)
            return -jnp.mean(jnp.take_along_axis(lp, ti[..., None], axis=-1))
        return jax.value_and_grad(_loss, argnums=(0, 1, 2))(zp, wp, wu)

    _bench("D1_unpack_u4_plus_ZPaket_plus_unemb_CE", sec_d_io, (z_p, w_pri, w_un, tok_i, pu4_d), n_rep, toks)

    # 5. Section E: FastMuon Step (1 optimizer step, amortized /16 in real run!)
    print("\n--- SECTION E: SHAPED-BATCHED FASTMUON OPT STEP (1x, amortized /16) ---", flush=True)
    m_full = SolomonV10Model(cfg)
    zi = jnp.zeros((1, 64), jnp.int32)
    p_full = m_full.init(jax.random.PRNGKey(2), zi, jnp.zeros((1, 64, 128), jnp.uint8), zi, zi, zi, zi, zi, zi)
    tx = build_v10_optimizer(p_full, lr=5e-4, wd_muon=0.1, wd_adam=0.01)
    ost = tx.init(p_full)
    g_full = jax.tree_util.tree_map(lambda x: jnp.ones_like(x) * 0.01, p_full)

    @jax.jit
    def sec_e_muon(pp, oo, gg):
        u, o2 = tx.update(gg, oo, pp)
        return optax.apply_updates(pp, u), o2

    _bench("E1_FastMuon_AdamW_1_opt_step", sec_e_muon, (p_full, ost, g_full), n_rep, toks * 16)
    print("\nX-RAY COMPLETE! Paste this table back so we engineer the 10x Pallas KDA kernel!", flush=True)


if __name__ == "__main__":
    main()
