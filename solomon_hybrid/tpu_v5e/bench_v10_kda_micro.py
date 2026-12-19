#!/usr/bin/env python3
"""Surgical TPU v5e-1 Micro-Profiler for SOLOMON-HYBRID v10 Pallas KDA-DIAG V2 (ZERO CSE)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax
import jax.numpy as jnp

import pallas_kda_diag_v10 as pk
from kda_diag_tpu_v10 import kda_per_channel_gate


def _bench(name: str, fn, args, n_rep: int = 5, ref_toks: int = 32768):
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
        ep_m = (429_700_000.0 / (ref_toks / (ms / 1000.0))) / 60.0
        print(f"  [{name:<42s}] comp={comp_s:5.1f}s | {ms:7.2f} ms | 1GB={ep_m:6.2f}m/ep", flush=True)
        return ms
    except Exception as exc:
        msg = str(exc).splitlines()[0][:160]
        print(f"  [{name:<42s}] FAILED: {msg}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--n-rep", type=int, default=5)
    ap.add_argument("--tiny", action="store_true")
    args = ap.parse_args()

    B, T, H, K, NL = (2, 256, 3, 64, 2) if args.tiny else (args.batch_size, args.seq_len, 3, 64, args.n_layers)
    n_rep = 2 if args.tiny else args.n_rep
    Nc = T // 128
    M = B * H
    use_interp = bool(args.tiny or jax.default_backend() != "tpu")
    scale_k = float(K ** -0.5)
    dt = jnp.bfloat16

    print("=" * 94, flush=True)
    print(f"v10 KDA-DIAG V2 MICRO-PROFILER | JAX {jax.__version__} | {jax.default_backend().upper()} | B={B} T={T} H={H} NL={NL}", flush=True)
    print("=" * 94, flush=True)

    q = jnp.ones((B, T, H, K), dt) * 0.1
    k = jnp.ones((B, T, H, K), dt) * 0.1
    v = jnp.ones((B, T, H, K), dt) * 0.1
    g_raw = jnp.zeros((B, T, H, K), dt)
    beta = jnp.ones((B, T, H), jnp.float32) * 0.5
    A_log = jnp.zeros((H,), jnp.float32)
    dt_b = jnp.full((H * K,), -3.0, jnp.float32)
    doc_ids = jnp.zeros((B, T), jnp.int32)
    S0 = jnp.zeros((B, H, K, K), jnp.float32)

    qkv = jnp.ones((M, Nc, 384, 128), dt) * 0.1
    g_mnc = jnp.full((M, Nc, 128, 64), -0.05, jnp.float32)
    b_mnc = jnp.full((M, Nc, 128), 0.5, jnp.float32)
    d_mnc = jnp.zeros((M, Nc, 128), jnp.int32)
    s0_128 = jnp.zeros((M, 128, 128), jnp.float32)
    Gp, vec, d8, rst = pk._pack_diag_slim(g_mnc, b_mnc, d_mnc, None)
    sa_d = jnp.zeros((M, Nc, 256, 128), dt)
    dO_d = jnp.ones((M, Nc, 128, 128), dt) * 0.01
    dSf_d = jnp.zeros((M, 128, 128), jnp.float32)
    dG_d = jnp.ones((M, Nc, 128, 64), jnp.float32) * 0.01

    @jax.jit
    def bench_pack(gm, bm, dm):
        acc = jnp.float32(0.0)
        for li in range(NL):
            g_p, v_p, _, _ = pk._pack_diag_slim(gm - li * 1e-4, bm, dm, None)
            acc = acc + jnp.sum(g_p[:, :, 0, 0]) + jnp.sum(v_p[:, :, 0, 0])
        return acc

    @jax.jit
    def bench_suffix(dg, r_in):
        acc = dg
        for _ in range(NL):
            acc = pk._seg_suffix_sum_128_fp32(acc, r_in)
        return jnp.sum(acc)

    _bench(f"P1_pack_diag_slim_{NL}L_NO_CSE", bench_pack, (g_mnc, b_mnc, d_mnc), n_rep, B * T)
    _bench(f"P2_seg_suffix_sum_{NL}L_NO_CSE", bench_suffix, (dG_d, rst), n_rep, B * T)

    bms = (1,) if use_interp else (2, 4, 8)
    for bm in bms:
        if M % bm != 0:
            continue
        fwd_impl = pk._make_pallas_diag_fwd(Nc, bm, scale_k, interpret=use_interp)
        bwd_impl = pk._make_pallas_diag_bwd(Nc, bm, scale_k, interpret=use_interp)

        @jax.jit
        def _bfwd(qk, g_, v_, d_, s_, _f=fwd_impl):
            cur = qk
            sf_s = jnp.float32(0.0)
            for li in range(NL):
                osa, sf = _f(cur, g_ - li * 1e-4, v_, d_, s_)
                cur = jnp.concatenate([qk[:, :, :256, :], osa[:, :, :128, :]], axis=2)
                sf_s = sf_s + jnp.sum(sf[:, 0, 0])
            return jnp.sum(cur[:, :, 0, 0].astype(jnp.float32)) + sf_s

        @jax.jit
        def _bbwd(qk, g_, v_, d_, sa_, do_, ds_, _b=bwd_impl):
            cur = do_
            acc = jnp.float32(0.0)
            for li in range(NL):
                dq, dg, db, ds0 = _b(qk, g_ - li * 1e-4, v_, d_, sa_, cur, ds_)
                cur = dq[:, :, 256:384, :]
                acc = acc + jnp.sum(dg[:, :, 0, 0]) + jnp.sum(db[:, :, 0, 0]) + jnp.sum(ds0[:, 0, 0])
            return acc

        @jax.jit
        def _bfull(qi, ki, vi, gi, bi, al, db, dd, s_, _bm=bm):
            os.environ["V10_PALLAS_KDA_BM"] = str(_bm)
            def _loss(q_, k_, v_, g_, b_):
                oo = v_
                for li in range(NL):
                    oo, _ = pk.kda_diag_pallas_v10(
                        q_, k_, oo, g_ + jnp.asarray(li * 1e-4, dt), b_, al, db,
                        doc_ids=dd, S_init=s_, force_interpret=use_interp,
                    )
                return jnp.mean(oo.astype(jnp.float32))
            return jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4))(qi, ki, vi, gi, bi)

        _bench(f"F_fwd_kernel_{NL}L_bm{bm}_NO_CSE", _bfwd, (qkv, Gp, vec, d8, s0_128), n_rep, B * T)
        _bench(f"B_bwd_kernel_{NL}L_bm{bm}_NO_CSE", _bbwd, (qkv, Gp, vec, d8, sa_d, dO_d, dSf_d), n_rep, B * T)
        _bench(f"ALL_kda_v2_{NL}L_bm{bm}_FWD_BWD", _bfull, (q, k, v, g_raw, beta, A_log, dt_b, doc_ids, S0), n_rep, B * T)

    if not args.tiny and jax.default_backend() == "tpu":
        try:
            from src.lm.pallas_kda_tpu import kda_pallas_vmem_packed
            qkv_p = jnp.zeros((M, Nc, 384, 128), dt)
            g_mt = jnp.full((M, T), -0.05, jnp.float32)
            b_mt = jnp.full((M, T), 0.5, jnp.float32)
            S_p = jnp.zeros((B, H, 128, 128), jnp.float32)
            @jax.jit
            def _ref(qp, gm, bm_, sp):
                def _l(qi, gi, bi):
                    acc = jnp.float32(0.0)
                    for li in range(NL):
                        oo, _ = kda_pallas_vmem_packed(qi, gi - li * 1e-4, bi, sp, B=B, H=H, fuse_l2_norm=True)
                        acc = acc + jnp.mean(oo.astype(jnp.float32))
                    return acc
                return jax.value_and_grad(_l, argnums=(0, 1, 2))(qp, gm, bm_)
            _bench(f"REF_v91_Pallas_{NL}L_bm4_NO_CSE", _ref, (qkv_p, g_mt, b_mt, S_p), n_rep, B * T)
        except Exception as exc:
            print(f"  [REF_v91_Pallas] skipped: {exc}", flush=True)


if __name__ == "__main__":
    main()
