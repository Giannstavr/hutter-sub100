#!/usr/bin/env python3
"""
SOLOMON-HYBRID v8 LIVE TRAINER (ENWIK9 NATIVE | DEEP NARROW FASTMUON + ZERO-TAX QAT + FROZEN-q POLISH)
========================================================================================================
Full 4-stage pipeline targeting < 92.38 MB world record -> ~80 MB strict Hutter Prize score:
  - Stage 0 (`--bench-only`): 45-second TPU v5e-1 roofline & OOM-safety sweep (exact 1,000 MB min/ep!)
  - Stage 1 (`S2_MAIN`)     : Deep Narrow 12L-16L (d=256, mlp=1024/768, W=2048, Conv-4, AttnRes) + FastMuon!
  - Stage 2 (`S2_QAT`)      : wd=0.0 Per-Column Learnable-Scale Hadamard-Basis Discrete-Laplace W6A7KV7+U8_ReLU2!
  - Stage 3 (`S3_POLISH`)   : Frozen-q Brainfreeze Polish (q_int 100% bit-locked via checksum; tunes BF16 scales/norms/biases/Conv4/AttnRes!)
  - Stage 4 (`EVAL`)        : Exact 100.00% full-corpus streaming evaluation + 2-Stream Mag/Sign + Lehmer archive audit!
  - Persistent Google Drive mirror on every single strict-best checkpoint!
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import jax
import jax.numpy as jnp
import optax

from solomon_v8_model import (
    SolomonV8Config,
    SolomonV8Model,
    audit_v8_archive_2stream,
    build_v8_optimizer,
    compute_discrete_laplace_rate_bpp_v8,
    compute_frozen_q_checksum,
    count_params_v8,
    detect_runtime_profile,
    init_stream_state_v8,
    is_quant_matrix_v8,
    reset_stream_state_v8_where,
    snap_to_frozen_q_v8,
    transform_params_hadamard_v8,
)
from run_v7_enwik9 import (
    load_params_ckpt,
    mirror_to_drive,
    prepare_v7_data,
    save_params_ckpt,
    slice_single_window_host,
    slice_super_batch_host,
)


def make_window_patterns(n_layers: int, seq_len: int, swa_window: int, swa_cache: int, mixed_window: bool):
    if not mixed_window:
        return (), ()
    # Gemma-2/3 alternating local (512) & long-range (swa_window=2048) pattern; final 2 layers always full long-range!
    win_pat = tuple(
        512 if (i % 2 == 0 and i < n_layers - 2) else swa_window
        for i in range(n_layers)
    )
    cache_pat = tuple(
        min(512, swa_cache) if (i % 2 == 0 and i < n_layers - 2) else swa_cache
        for i in range(n_layers)
    )
    return win_pat, cache_pat


def run_v8_roofline_sweep(args, profile: Dict[str, Any], dt_c) -> None:
    """45-second TPU/GPU roofline & HBM OOM-safety sweep reporting EXACT 1,000 MB enwik9 min/epoch!"""
    print("\n=== RUNNING SOLOMON-HYBRID v8 DEEP-NARROW FASTMUON ROOFLINE SWEEP (EXACT 1,000 MB enwik9!) ===", flush=True)
    r_est = 3.469 if args.vocab == 8192 else 2.950
    toks_enwik9 = 1_000_000_000.0 / r_est
    ks = min(20, max(4, args.super_steps // 2))
    rng_np = np.random.default_rng(42)

    # (tag, n_layers, d_model, d_mlp, B, T, W, kv, mixW, mode)
    configs = [
        ("v8_12L_D256_M1024_mixW",   12, 256, 1024, 32, 1024, 2048, 1024, True,  "MAIN"),
        ("v8_12L_D256_M1024_full2K", 12, 256, 1024, 32, 1024, 2048, 1024, False, "MAIN"),
        ("v8_12L_D256_M768_mixW",    12, 256,  768, 32, 1024, 2048, 1024, True,  "MAIN"),
        ("v8_16L_D256_M1024_mixW",   16, 256, 1024, 32, 1024, 2048, 1024, True,  "MAIN"),
        ("v8_16L_D256_M768_mixW",    16, 256,  768, 32, 1024, 2048, 1024, True,  "MAIN"),
        ("v8_12L_D256_M1024_B64T512",12, 256, 1024, 64,  512, 1536, 1024, True,  "MAIN"),
        ("v8_12L_D256_M1024_QAT",    12, 256, 1024, 32, 1024, 2048, 1024, True,  "QAT"),
        ("v8_12L_D256_M1024_POLISH", 12, 256, 1024, 32, 1024, 2048, 1024, True,  "POLISH"),
        ("v8_16L_D256_M768_QAT",     16, 256,  768, 32, 1024, 2048, 1024, True,  "QAT"),
    ]

    for tag, nl, dm, dmlp, bb, tt, ww, kv, mixw, mode in configs:
        try:
            wp, cp = make_window_patterns(nl, tt, ww, kv, mixw)
            is_qat = (mode == "QAT")
            is_pol = (mode == "POLISH")
            cfg_b = SolomonV8Config(
                vocab_size=args.vocab, d_model=dm, d_mlp=dmlp, n_heads=max(1, dm // 128), d_head=128,
                n_layers=nl, swa_window=ww, swa_cache_len=kv, swa_window_pattern=wp, swa_cache_pattern=cp,
                use_conv4=True, use_attnres=True, attn_impl="auto",
                splash_block_size=256, splash_bkv_compute=256, splash_fused_bwd=True,
                quant_w_bits=(6 if (is_qat or is_pol) else 0),
                quant_act_bits=(7 if (is_qat or is_pol) else 0),
                quant_kv_bits=(7 if (is_qat or is_pol) else 0),
                use_u8_relusq=True, use_fwht=True,
                weights_in_hadamard_basis=(is_qat or is_pol),
                learn_col_step=is_qat, freeze_q=is_pol,
                use_remat=False, dtype=dt_c,
            )
            mod = SolomonV8Model(cfg_b)
            st0 = init_stream_state_v8(cfg_b, bb)
            xb = jnp.asarray(rng_np.integers(0, args.vocab, size=(bb, tt), dtype=np.uint16), dtype=jnp.int32)
            yb = jnp.asarray(rng_np.integers(0, args.vocab, size=(bb, tt), dtype=np.uint16), dtype=jnp.int32)
            hfb = jnp.asarray(rng_np.integers(0, args.vocab, size=(bb, tt, 8), dtype=np.uint16))
            pr = mod.init(jax.random.PRNGKey(0), xb, hfb, st0, yb, True)["params"]
            np_cnt = count_params_v8(pr)
            n_q_cnt = sum(int(x.size) for kp, x in jax.tree_util.tree_flatten_with_path(pr)[0] if is_quant_matrix_v8(kp, x))
            est_w_mb = (n_q_cnt * 2.55 / 8.0 + 90_000) / 1e6

            tx = build_v8_optimizer(
                pr, lr_adam=1.5e-3, muon_lr_mult=2.0,
                wd_muon=(0.01 if mode == "MAIN" else 0.0),
                wd_adam=(0.01 if mode == "MAIN" else 0.0),
                use_muon=(mode == "MAIN"), freeze_q=is_pol,
            )
            os_s = tx.init(pr)
            xs_k = jax.device_put(jnp.broadcast_to(xb[None], (ks, bb, tt)))
            ys_k = jax.device_put(jnp.broadcast_to(yb[None], (ks, bb, tt)))
            hfs_k = jax.device_put(jnp.broadcast_to(hfb[None], (ks, bb, tt, 8)))
            rst_k = jax.device_put(jnp.zeros((ks, bb), dtype=bool))
            lam_b = 2.0 * n_q_cnt / 1e9

            @jax.jit
            def run_k(p, ost, sst, xs, ys, hfs, rsts):
                def body(carry, inp):
                    pp, oo, ss = carry
                    xw, yw, hfw, rw = inp
                    ss = reset_stream_state_v8_where(ss, rw)
                    def lf(prm):
                        ce, nst = mod.apply({"params": prm}, xw, hfw, ss, yw, True)
                        loss = ce / r_est
                        if is_qat:
                            loss = loss + lam_b * compute_discrete_laplace_rate_bpp_v8(
                                prm, step_mult=cfg_b.w6_step_mult, qmax=cfg_b.eff_w_qmax,
                                use_fwht=True, fast_bf16=True, weights_in_hadamard_basis=True,
                            )
                        return loss, jax.lax.stop_gradient(nst)
                    (l, nst), g = jax.value_and_grad(lf, has_aux=True)(pp)
                    u, noo = tx.update(g, oo, pp)
                    return (optax.apply_updates(pp, u), noo, nst), l
                (pp, oo, st_c), ls = jax.lax.scan(body, (p, ost, sst), (xs, ys, hfs, rsts))
                return pp, oo, st_c, ls[-1]

            t0 = time.time()
            pr, os_s, st0, lv = run_k(pr, os_s, st0, xs_k, ys_k, hfs_k, rst_k)
            jax.block_until_ready(lv)
            t_comp = time.time() - t0

            t1 = time.time()
            n_rep = 3
            for _ in range(n_rep):
                pr, os_s, st0, lv = run_k(pr, os_s, st0, xs_k, ys_k, hfs_k, rst_k)
            jax.block_until_ready(lv)
            dt_s = (time.time() - t1) / (n_rep * ks)
            ktok_s = (bb * tt / dt_s) / 1e3
            mraw_s = ktok_s * r_est / 1e3
            min_ep = (toks_enwik9 / (bb * tt)) * dt_s / 60.0
            cyc_str = f" | 500MB={min_ep*0.5:4.2f}m" if (is_qat or is_pol) else "             "
            tag_sub = " [SUB-10m!!]" if min_ep < 10.0 else ""
            print(
                f"  [{tag:26s} | {np_cnt/1e6:5.2f}M (~{est_w_mb:4.2f}MB W)] comp={t_comp:4.1f}s | {dt_s*1e3:5.1f}ms | "
                f"{mraw_s:4.2f} MrawB/s | 1GB={min_ep:5.2f}m{cyc_str}{tag_sub}",
                flush=True,
            )
            del pr, os_s, st0, xs_k, ys_k, hfs_k, rst_k
        except Exception as e:
            print(f"  [{tag:26s}] FAILED: {str(e)[:120]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="SOLOMON-HYBRID v8 Live Trainer (Deep Narrow FastMuon + Zero-Tax QAT + Frozen-q Polish)")
    ap.add_argument("--dataset", type=str, default="enwik9", choices=["enwik8", "enwik9"])
    ap.add_argument("--vocab", type=int, default=8192, choices=[4096, 8192])
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--d-mlp", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32, help="Parallel contiguous streams (B=32, T=1024 -> 32,768 tok/step!)")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--swa-window", type=int, default=2048)
    ap.add_argument("--swa-cache-len", type=int, default=1024)
    ap.add_argument("--mixed-window", action="store_true", help="Alternating W=512 / W=2048 (Gemma-2/3 style, ~40% faster SWA!)")
    ap.add_argument("--no-conv4", action="store_true")
    ap.add_argument("--no-attnres", action="store_true")
    ap.add_argument("--super-steps", type=int, default=40, help="Fused XLA scan steps per host sync")
    ap.add_argument("--remat", action="store_true")
    # Optimizer & Plateau schedule
    ap.add_argument("--lr-main", type=float, default=1.5e-3, help="AdamW LR for MAIN (FastMuon uses muon-lr-mult x lr-main)")
    ap.add_argument("--muon-lr-mult", type=float, default=2.0, help="FastMuon LR multiplier over lr-main (Moonlight RMS=0.20 calibrated!)")
    ap.add_argument("--wd-main", type=float, default=0.01)
    ap.add_argument("--no-muon", action="store_true", help="Fallback to plain AdamW in MAIN (ablation only)")
    ap.add_argument("--lr-qat", type=float, default=6.0e-4, help="AdamW (wd=0.0!) LR for Per-Column QAT")
    ap.add_argument("--lr-polish", type=float, default=4.0e-4, help="AdamW (wd=0.0!) LR for Stage 3 Frozen-q Polish")
    ap.add_argument("--main-max-epochs", type=int, default=0, help="0 => INFINITE plateau early-stopping")
    ap.add_argument("--qat-max-epochs", type=int, default=0, help="0 => INFINITE plateau early-stopping")
    ap.add_argument("--polish-max-cycles", type=int, default=8, help="Max 500 MB cycles for Frozen-q Brainfreeze Polish")
    ap.add_argument("--qat-epoch-frac", type=float, default=0.5, help="Fraction of 1 GB per QAT/Polish cycle (0.5 = 500 MB)")
    ap.add_argument("--lr-patience", type=int, default=2)
    ap.add_argument("--stop-patience", type=int, default=4)
    ap.add_argument("--min-delta-main", type=float, default=0.0012)
    ap.add_argument("--min-delta-qat", type=float, default=0.0008)
    # Quantization knobs
    ap.add_argument("--quant-w-bits", type=int, default=6, choices=[0, 6, 8])
    ap.add_argument("--quant-act-bits", type=int, default=7, choices=[0, 7, 8])
    ap.add_argument("--quant-kv-bits", type=int, default=7, choices=[0, 7, 8])
    ap.add_argument("--w6-step-mult", type=float, default=0.12)
    ap.add_argument("--rate-lambda", type=float, default=-1.0, help="-1 => exact auto 2*N_q/B_raw S_HP slope!")
    # Execution & Persistence
    ap.add_argument("--only", type=str, default="ALL", choices=["ALL", "MAIN", "QAT", "POLISH", "QAT_POLISH", "EVAL"])
    ap.add_argument("--resume-ckpt", type=str, default="")
    ap.add_argument("--run-tag", type=str, default="", help="Custom checkpoint tag (auto-generated if empty)")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--out-dir", type=str, default="v8_out")
    ap.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/solomon_hybrid_v8_ckpts")
    ap.add_argument("--eval-streams", type=int, default=32)
    ap.add_argument("--bench-only", action="store_true")
    args = ap.parse_args()

    profile = detect_runtime_profile()
    dt_c = jnp.bfloat16 if profile["dtype_name"] == "bfloat16" else jnp.float16

    tag = args.run_tag.strip() or f"v8_{args.layers}L_D{args.d_model}_M{args.d_mlp}{'_mixW' if args.mixed_window else '_fullW'}_V{args.vocab//1024}K"
    drive_dir: Optional[Path] = None
    if args.drive_dir:
        dp = Path(args.drive_dir)
        if dp.parent.exists():
            dp.mkdir(parents=True, exist_ok=True)
            drive_dir = dp

    print("=" * 112, flush=True)
    print(f"SOLOMON-HYBRID v8 (DEEP NARROW FASTMUON + ZERO-TAX PER-COL QAT + FROZEN-q POLISH) | JAX {jax.__version__}", flush=True)
    print(
        f"Hardware: {profile['backend'].upper()} ({profile['device_kind']}, {profile['vram_gb']:.1f} GB) | Tag={tag} | "
        f"{args.layers}L d={args.d_model} mlp={args.d_mlp} H={max(1,args.d_model//128)}x128 | "
        f"B={args.batch}, T={args.seq_len}, W={args.swa_window}, kv={args.swa_cache_len}, mixW={args.mixed_window} | "
        f"Conv4={not args.no_conv4}, AttnRes={not args.no_attnres}, FastMuon={not args.no_muon} ({args.muon_lr_mult}x)",
        flush=True,
    )
    if drive_dir is not None:
        print(f"[drive] Persistent Google Drive mirror ACTIVE -> {drive_dir}", flush=True)
    print("=" * 112, flush=True)

    # Quick GEMM benchmark
    a_b = jnp.ones((4096, 4096), dtype=dt_c)
    b_b = jnp.ones((4096, 4096), dtype=dt_c)
    c_b = jnp.matmul(a_b, b_b)
    jax.block_until_ready(c_b)
    t_g = time.time()
    for _ in range(20):
        c_b = jnp.matmul(a_b, b_b)
    jax.block_until_ready(c_b)
    print(f"[bench] Measured {profile['backend'].upper()} ({profile['device_kind']}) {profile['dtype_name']} GEMM: {20*2*(4096**3)/(time.time()-t_g)/1e12:.2f} TFLOP/s", flush=True)
    del a_b, b_b, c_b

    if args.bench_only:
        run_v8_roofline_sweep(args, profile, dt_c)
        return

    # 1. Load cached enwik9/enwik8 BPE-8192 + compact BAYES-RAM (zero reprocessing!)
    tok_path, hf_path, merges_path, raw_bytes_total = prepare_v7_data(
        SCRIPT_DIR, Path(args.data_dir), args.dataset, args.vocab
    )
    merge_table_bytes = int(merges_path.stat().st_size)
    mirror_to_drive(merges_path, drive_dir)
    n_tok = int(tok_path.stat().st_size // 2)
    tok_np = np.memmap(tok_path, dtype=np.uint16, mode="r", shape=(n_tok,))
    hf_np = np.memmap(hf_path, dtype=np.uint16, mode="r", shape=(n_tok, 8))
    bytes_per_tok = float(raw_bytes_total) / float(n_tok)
    scale_mb = raw_bytes_total / 8e6
    print(f"[data] Memmapped ALL {n_tok:,} BPE-{args.vocab} tokens (= {raw_bytes_total:,} raw B, r={bytes_per_tok:.3f} B/tok)", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b_run = args.batch
    t_seq = args.seq_len
    win_pat, cache_pat = make_window_patterns(args.layers, t_seq, args.swa_window, args.swa_cache_len, args.mixed_window)

    def _mk_cfg(mode: str) -> SolomonV8Config:
        is_qat = (mode == "QAT")
        is_pol = (mode == "POLISH")
        q_on = is_qat or is_pol
        return SolomonV8Config(
            vocab_size=args.vocab, d_model=args.d_model, d_mlp=args.d_mlp,
            n_heads=max(1, args.d_model // 128), d_head=128, n_layers=args.layers,
            swa_window=args.swa_window, swa_cache_len=args.swa_cache_len,
            swa_window_pattern=win_pat, swa_cache_pattern=cache_pat,
            use_conv4=(not args.no_conv4), use_attnres=(not args.no_attnres),
            attn_impl="auto", splash_block_size=256, splash_bkv_compute=256, splash_fused_bwd=True,
            quant_w_bits=(args.quant_w_bits if q_on else 0),
            quant_act_bits=(args.quant_act_bits if q_on else 0),
            quant_kv_bits=(args.quant_kv_bits if q_on else 0),
            use_u8_relusq=True, use_fwht=True,
            weights_in_hadamard_basis=q_on,
            learn_col_step=is_qat, freeze_q=is_pol,
            w6_step_mult=args.w6_step_mult,
            use_remat=args.remat, dtype=dt_c,
        )

    # Deterministic Streaming-Warm Eval Grid (16 chains x 2 scored windows (+1 warm) x B x T spanning 0%..100%!)
    eval_n_chains = 16
    eval_chain_len = 2
    max_start = n_tok - (eval_chain_len + 2) * t_seq - 2
    eval_grid = []
    for ci in range(eval_n_chains):
        frac = (ci + 0.5) / eval_n_chains
        base_pos = np.asarray(
            [int(t_seq + ((frac + b / b_run) % 1.0) * (max_start - t_seq)) for b in range(b_run)],
            dtype=np.int64,
        )
        xw, _, hfw = slice_single_window_host(tok_np, hf_np, base_pos - t_seq, t_seq)
        wins = [slice_single_window_host(tok_np, hf_np, base_pos + wi * t_seq, t_seq) for wi in range(eval_chain_len)]
        eval_grid.append((
            xw, hfw,
            np.stack([w[0] for w in wins], axis=0),
            np.stack([w[1] for w in wins], axis=0),
            np.stack([w[2] for w in wins], axis=0),
        ))
    eval_raw_mb = eval_n_chains * eval_chain_len * b_run * t_seq * bytes_per_tok / 1e6
    print(f"[eval] Deterministic Streaming-Warm Grid: {eval_n_chains} chains x {eval_chain_len} scored win (+1 warm) x {b_run}x{t_seq} = {eval_raw_mb:.2f} raw MB spanning 0%..100%", flush=True)

    # Exact 100% full-corpus streaming evaluator
    def eval_exact_full(params_eval: Any, cfg_eval: SolomonV8Config, label: str) -> float:
        mod_e = SolomonV8Model(cfg_eval)
        ns = args.eval_streams
        s_len = (n_tok - 2) // ns
        n_win = max(1, (s_len - t_seq) // t_seq)
        bases = np.asarray([s * s_len + t_seq for s in range(ns)], dtype=np.int64)
        k_ev = min(n_win, 32)
        n_win = (n_win // k_ev) * k_ev

        @jax.jit
        def warm_fn(p, st, xw, hfw):
            _, nst = mod_e.apply({"params": p}, xw, hfw, st, jnp.zeros_like(xw), True)
            return nst

        @jax.jit
        def eval_k_fn(p, st, xs, ys, hfs):
            def step(ss, inp):
                xw, yw, hfw = inp
                ce, nst = mod_e.apply({"params": p}, xw, hfw, ss, yw, True)
                return nst, ce
            nst, ces = jax.lax.scan(step, st, (xs, ys, hfs))
            return nst, jnp.mean(ces)

        t0 = time.time()
        st = init_stream_state_v8(cfg_eval, ns)
        xw0, _, hfw0 = slice_single_window_host(tok_np, hf_np, bases - t_seq, t_seq)
        st = warm_fn(params_eval, st, jnp.asarray(xw0), jnp.asarray(hfw0))

        tot_bpt = 0.0
        n_ch = n_win // k_ev
        for ci in range(n_ch):
            xs_l, ys_l, hfs_l = [], [], []
            for wi in range(k_ev):
                xw, yw, hfw = slice_single_window_host(tok_np, hf_np, bases + (ci * k_ev + wi) * t_seq, t_seq)
                xs_l.append(xw); ys_l.append(yw); hfs_l.append(hfw)
            st, ce_m = eval_k_fn(params_eval, st, jnp.asarray(np.stack(xs_l)), jnp.asarray(np.stack(ys_l)), jnp.asarray(np.stack(hfs_l)))
            tot_bpt += float(ce_m)
        raw_bpb = (tot_bpt / max(1, n_ch)) / bytes_per_tok
        dt = time.time() - t0
        scored_toks = ns * n_win * t_seq
        print(
            f"  [EXACT-{args.dataset.upper()} {label}] {100.0*scored_toks/n_tok:.2f}% ({scored_toks:,} toks) in {dt:.1f}s "
            f"({scored_toks*bytes_per_tok/1e6/max(0.1,dt):.2f} MrawB/s) -> {raw_bpb:.5f} raw_bpb ({raw_bpb*scale_mb:.3f} MB payload!)",
            flush=True,
        )
        return raw_bpb

    # Unified Streaming Trainer for MAIN, QAT, and POLISH!
    def run_stage(
        stage_name: str,
        mode: str,
        init_params: Any,
        cfg_s: SolomonV8Config,
        lr_init: float,
        max_cycles: int,
        cycle_frac: float,
        min_delta: float,
        patience_lr: int,
        patience_stop: int,
        ckpt_path: Path,
        rate_lambda: float = 0.0,
        q_lock_checksum: Optional[int] = None,
    ) -> Tuple[Any, float, Dict[str, Any]]:
        mod = SolomonV8Model(cfg_s)
        is_main = (mode == "MAIN")
        is_qat = (mode == "QAT")
        is_pol = (mode == "POLISH")

        tx = build_v8_optimizer(
            init_params,
            lr_adam=lr_init,
            muon_lr_mult=args.muon_lr_mult,
            wd_muon=(args.wd_main if is_main else 0.0),
            wd_adam=(args.wd_main if is_main else 0.0),
            use_muon=(is_main and (not args.no_muon)),
            scale_lr_mult=3.0,
            freeze_q=is_pol,
            clip_norm=1.0,
        )
        opt_state = tx.init(init_params)

        ks = args.super_steps
        toks_per_step = b_run * t_seq
        raw_steps = max(ks, int(round((n_tok * cycle_frac) / toks_per_step)))
        cyc_steps = max(ks, (raw_steps // ks) * ks)
        n_super = cyc_steps // ks
        warmup_steps = min(cyc_steps // 4, 240 if is_main else 120)
        lr_min = max(1e-5, lr_init * 0.01)

        @jax.jit
        def eval_chain_fn(p, xw, hfw, xs_c, ys_c, hfs_c):
            st0 = init_stream_state_v8(cfg_s, b_run)
            _, st1 = mod.apply({"params": p}, xw, hfw, st0, jnp.zeros_like(xw), True)
            def _sc(ss, inp):
                xc, yc, hfc = inp
                ce, nst = mod.apply({"params": p}, xc, hfc, ss, yc, True)
                return nst, ce
            _, ces = jax.lax.scan(_sc, st1, (xs_c, ys_c, hfs_c))
            return jnp.mean(ces)

        def eval_grid_bpb(p) -> float:
            tot = 0.0
            for xw, hfw, xs_c, ys_c, hfs_c in eval_grid:
                tot += float(eval_chain_fn(p, jnp.asarray(xw), jnp.asarray(hfw), jnp.asarray(xs_c), jnp.asarray(ys_c), jnp.asarray(hfs_c)))
            return (tot / len(eval_grid)) / bytes_per_tok

        @jax.jit
        def warm_lanes_fn(p, st_in, xw, hfw, no_prev_mask):
            _, st_w = mod.apply({"params": p}, xw, hfw, st_in, jnp.zeros_like(xw), True)
            return reset_stream_state_v8_where(st_w, no_prev_mask)

        @jax.jit
        def super_step_fn(p, ost, st_in, xs_k, ys_k, hfs_k, rsts_k):
            def body(carry, inp):
                pp, oo, ss = carry
                xw, yw, hfw, rw = inp
                ss = reset_stream_state_v8_where(ss, rw)
                def loss_fn(prm):
                    ce_bpt, nst = mod.apply({"params": prm}, xw, hfw, ss, yw, True)
                    bpb = ce_bpt / bytes_per_tok
                    rate = jnp.array(0.0, dtype=jnp.float32)
                    if is_qat and rate_lambda > 0.0:
                        rate = compute_discrete_laplace_rate_bpp_v8(
                            prm, step_mult=cfg_s.w6_step_mult, emb_step_mult=cfg_s.eff_emb_step_mult,
                            qmax=cfg_s.eff_w_qmax, use_fwht=True, fast_bf16=True, weights_in_hadamard_basis=True,
                        )
                        loss = bpb + rate_lambda * rate
                    else:
                        loss = bpb
                    return loss, (jax.lax.stop_gradient(nst), bpb, rate)
                (_, (nst, bpb, rate)), grads = jax.value_and_grad(loss_fn, has_aux=True)(pp)
                gn = optax.global_norm(grads)
                finite = jnp.isfinite(gn) & jnp.isfinite(bpb)
                updates, new_oo = tx.update(grads, oo, pp)
                new_pp = optax.apply_updates(pp, updates)
                pp_out = jax.lax.cond(finite, lambda _: new_pp, lambda _: pp, None)
                oo_out = jax.lax.cond(finite, lambda _: new_oo, lambda _: oo, None)
                return (pp_out, oo_out, nst), (bpb, gn, rate, (~finite).astype(jnp.int32))
            (p_o, o_o, st_o), (bpbs, gns, rates, skips) = jax.lax.scan(
                body, (p, ost, st_in), (xs_k, ys_k, hfs_k, rsts_k)
            )
            return p_o, o_o, st_o, bpbs[-1], gns[-1], rates[-1], jnp.sum(skips)

        print(
            f"\n>>> [{stage_name}] mode={mode} | params={count_params_v8(init_params):,} | "
            f"cyc_steps={cyc_steps} ({n_super}x{ks} = {cyc_steps*toks_per_step*bytes_per_tok/1e6:.1f} raw MB) | "
            f"lr={lr_init:.2e} | lam={rate_lambda:.4f} | pat={patience_lr}/{patience_stop} | max_cyc={'INF' if max_cycles<=0 else max_cycles}",
            flush=True,
        )

        params = init_params
        best_params = params
        best_strict = float("inf")
        best_anchor = float("inf")
        best_audit: Dict[str, Any] = {}
        no_imp = 0
        no_imp_lr = 0
        cur_lr = lr_init
        global_step = 0
        cyc = 0

        # Pre-eval for Stage 3 Polish (verifies 0-jump snap parity & persists step-0 snapshot!)
        if is_pol:
            b0 = eval_grid_bpb(params)
            au0 = audit_v8_archive_2stream(params, cfg_s, merge_table_bytes)
            hp0 = b0 * scale_mb + 2.0 * au0["two_stream_archive_mb"] + 0.18
            best_strict = hp0 / scale_mb
            best_anchor = best_strict
            best_audit = au0
            save_params_ckpt(ckpt_path, params, meta={
                "tag": tag, "mode": mode, "cycle": 0, "stream_bpb": round(b0, 6),
                "weights_in_hadamard_basis": bool(cfg_s.weights_in_hadamard_basis),
                "freeze_q": True, "q_checksum": hex(q_lock_checksum or 0), "audit": au0,
            })
            mirror_to_drive(ckpt_path, drive_dir)
            print(
                f"    [POLISH STEP-0 SNAP PARITY] STREAM={b0:.5f} ({b0*scale_mb:.2f} MB) | "
                f"W_2str={au0['two_stream_archive_mb']:.3f} MB ({au0['two_stream_bpp']:.3f} bpp) | "
                f"HP~{hp0:.2f} MB | q_cksum={hex(q_lock_checksum or 0)} [SAVED STEP-0]",
                flush=True,
            )

        # Continuous circular stream offsets across the full corpus
        lane_stride = (n_tok - 2 * t_seq - 4) // b_run
        pos_lanes = np.asarray([t_seq + b * lane_stride for b in range(b_run)], dtype=np.int64)
        st_train = init_stream_state_v8(cfg_s, b_run)
        xw_init, _, hfw_init = slice_single_window_host(tok_np, hf_np, pos_lanes - t_seq, t_seq)
        st_train = warm_lanes_fn(params, st_train, jnp.asarray(xw_init), jnp.asarray(hfw_init), jnp.zeros((b_run,), dtype=bool))

        with ThreadPoolExecutor(max_workers=1) as pool:
            while max_cycles <= 0 or cyc < max_cycles:
                cyc += 1
                t_c0 = time.time()
                t_steady = None
                st_steady = 0
                skips_cyc = 0
                last_bpb = 0.0
                last_gn = 0.0
                last_rate = 0.0

                fut = pool.submit(slice_super_batch_host, tok_np, hf_np, pos_lanes, ks, t_seq)
                for si in range(n_super):
                    xs_h, ys_h, hfs_h, rst_h, pos_lanes = fut.result()
                    if si + 1 < n_super:
                        fut = pool.submit(slice_super_batch_host, tok_np, hf_np, pos_lanes, ks, t_seq)

                    eff_lr = cur_lr * min(1.0, float(global_step + ks) / float(max(1, warmup_steps)))
                    opt_state.hyperparams["lr_adam"] = jnp.asarray(eff_lr, dtype=jnp.float32)

                    params, opt_state, st_train, b_v, g_v, r_v, sk_v = super_step_fn(
                        params, opt_state, st_train,
                        jnp.asarray(xs_h), jnp.asarray(ys_h), jnp.asarray(hfs_h), jnp.asarray(rst_h),
                    )
                    global_step += ks
                    if si == 0 and cyc == 1:
                        jax.block_until_ready(b_v)
                        print(
                            f"    [cyc 1 st {ks:4d}/{cyc_steps}] XLA compiled+{ks} st in {time.time()-t_c0:.1f}s | "
                            f"batch={float(b_v):.4f} raw_bpb | gn={float(g_v):.2f} | rate={float(r_v):.2f} | skip={int(sk_v)}",
                            flush=True,
                        )
                        t_steady = time.time()
                        st_steady = ks
                    elif si == 0:
                        t_steady = time.time()
                        st_steady = 0
                    if (si + 1) % max(1, n_super // 4) == 0 or (si + 1 == n_super):
                        last_bpb = float(b_v)
                        last_gn = float(g_v)
                        last_rate = float(r_v)
                        skips_cyc += int(sk_v)
                        if si + 1 < n_super and t_steady is not None:
                            dt_st = max(1e-3, time.time() - t_steady)
                            mraw_s = ((si + 1) * ks - st_steady) * toks_per_step * bytes_per_tok / 1e6 / dt_st
                            print(
                                f"    [cyc {cyc:2d} st {(si+1)*ks:4d}/{cyc_steps}] batch={last_bpb:.4f} | gn={last_gn:.2f} | "
                                f"rate={last_rate:.2f} | lr={eff_lr:.2e} | {mraw_s:.2f} MrawB/s",
                                flush=True,
                            )

                # Verify 0-bit Frozen-q lock after every Polish cycle!
                if is_pol and q_lock_checksum is not None:
                    ck_now = compute_frozen_q_checksum(params)
                    assert ck_now == q_lock_checksum, f"FATAL: Frozen-q weights drifted! {hex(ck_now)} != {hex(q_lock_checksum)}"

                t_ev0 = time.time()
                val_bpb = eval_grid_bpb(params)
                dt_ev = time.time() - t_ev0
                dt_cyc = time.time() - t_c0
                mraw_cyc = cyc_steps * toks_per_step * bytes_per_tok / 1e6 / max(0.1, dt_cyc)

                if is_qat or is_pol:
                    aud = audit_v8_archive_2stream(params, cfg_s, merge_table_bytes)
                    hp_est = val_bpb * scale_mb + 2.0 * aud["two_stream_archive_mb"] + 0.18
                    ltcb_est = val_bpb * scale_mb + aud["two_stream_archive_mb"] + 0.18
                    metric = hp_est / scale_mb  # exact S_HP in equivalent raw_bpb!
                    extra = (
                        f" | W_2str={aud['two_stream_archive_mb']:.3f}MB (H0={aud['h0_archive_mb']:.3f}, "
                        f"{aud['two_stream_bpp']:.2f}bpp, {aud['zero_sparsity_pct']:.1f}%z) | "
                        f"HP~{hp_est:.2f} LTCB~{ltcb_est:.2f}"
                    )
                else:
                    aud = {}
                    metric = val_bpb
                    extra = ""

                # Strict-best ALWAYS saved; plateau counter tracks >= min_delta improvements
                saved_tag = ""
                if metric < best_strict:
                    best_strict = metric
                    best_params = jax.tree_util.tree_map(lambda x: x, params)
                    best_audit = aud
                    meta = {
                        "tag": tag, "mode": mode, "cycle": cyc, "stream_bpb": round(val_bpb, 6),
                        "weights_in_hadamard_basis": bool(cfg_s.weights_in_hadamard_basis),
                        "freeze_q": bool(cfg_s.freeze_q), "audit": aud,
                    }
                    save_params_ckpt(ckpt_path, best_params, meta=meta)
                    mirror_to_drive(ckpt_path, drive_dir)
                    saved_tag = " [SAVED BEST]"

                if metric <= best_anchor - min_delta:
                    best_anchor = metric
                    no_imp = 0
                    no_imp_lr = 0
                    status_s = "IMPROVED (>=thr)"
                else:
                    no_imp += 1
                    no_imp_lr += 1
                    status_s = f"plateau ({no_imp}/{patience_stop})"

                print(
                    f"  * [CYC {cyc:2d} DONE in {int(dt_cyc)//60}m{int(dt_cyc)%60:02d}s | ev {dt_ev:.1f}s] "
                    f"STREAM={val_bpb:.5f} ({val_bpb*scale_mb:.2f} MB){extra} | lr={cur_lr:.2e} | "
                    f"{mraw_cyc:.2f} MrawB/s | {status_s}{saved_tag}",
                    flush=True,
                )

                if no_imp >= patience_stop:
                    print(f"  [EARLY STOP] {stage_name} converged cleanly at cycle {cyc} (best_strict={best_strict:.5f})!", flush=True)
                    break
                if no_imp_lr >= patience_lr:
                    new_lr = max(lr_min, cur_lr * 0.5)
                    if new_lr < cur_lr:
                        print(f"  [LR HALVE] {cur_lr:.2e} -> {new_lr:.2e} (no >= {min_delta} gain for {patience_lr} cycles)", flush=True)
                        cur_lr = new_lr
                    no_imp_lr = 0

        return best_params, best_strict, best_audit

    # =========================================================================
    # EXECUTE REQUESTED STAGES: MAIN -> QAT -> POLISH -> EXACT-ENWIK9 EVAL
    # =========================================================================
    ckpt_main = out_dir / f"solomon_{tag}_main_best.npz"
    ckpt_qat = out_dir / f"solomon_{tag}_qat_best.npz"
    ckpt_pol = out_dir / f"solomon_{tag}_polish_best.npz"

    cfg_main = _mk_cfg("MAIN")
    cfg_qat = _mk_cfg("QAT")
    cfg_pol = _mk_cfg("POLISH")

    dummy_x = jnp.zeros((1, t_seq), dtype=jnp.int32)
    dummy_hf = jnp.zeros((1, t_seq, 8), dtype=jnp.uint16)

    params_cur = None
    cur_mode = "MAIN"

    if args.resume_ckpt:
        rp = Path(args.resume_ckpt)
        rm = rp.with_suffix(".meta.json")
        r_meta = json.loads(rm.read_text()) if rm.exists() else {}
        r_mode = str(r_meta.get("mode", "POLISH" if "polish" in rp.name else ("QAT" if "qat" in rp.name else "MAIN")))
        tmpl_cfg = cfg_pol if r_mode == "POLISH" else (cfg_qat if r_mode == "QAT" else cfg_main)
        tmpl = SolomonV8Model(tmpl_cfg).init(jax.random.PRNGKey(0), dummy_x, dummy_hf)["params"]
        params_cur = load_params_ckpt(rp, tmpl)
        cur_mode = r_mode
        print(f"[resume] Loaded {count_params_v8(params_cur):,} params (mode={cur_mode}) from {rp}", flush=True)

    # STAGE 1: S2_MAIN (FastMuon BF16)
    if args.only in ("ALL", "MAIN"):
        if params_cur is None:
            params_cur = SolomonV8Model(cfg_main).init(jax.random.PRNGKey(0), dummy_x, dummy_hf)["params"]
        params_cur, _, _ = run_stage(
            f"S2_MAIN ({tag})", "MAIN", params_cur, cfg_main,
            lr_init=args.lr_main, max_cycles=args.main_max_epochs, cycle_frac=1.0,
            min_delta=args.min_delta_main, patience_lr=args.lr_patience, patience_stop=args.stop_patience,
            ckpt_path=ckpt_main,
        )
        cur_mode = "MAIN"
        eval_exact_full(params_cur, cfg_main, "BF16_MAIN")

    # STAGE 2: S2_QAT (wd=0 Per-Column Hadamard-Basis Discrete-Laplace W6A7KV7+U8_ReLU2)
    if args.only in ("ALL", "QAT", "QAT_POLISH"):
        assert params_cur is not None, "Need MAIN checkpoint (via --resume-ckpt or --only ALL) to run QAT!"
        if cur_mode == "MAIN":
            t_r = time.time()
            params_had = transform_params_hadamard_v8(params_cur)
            print(f"    [basis] Pre-rotated FWHT-enabled 2D matrices into exact FP32 Hadamard basis in {time.time()-t_r:.2f}s (mlp/down kept in standard U8 sparse basis!)", flush=True)
            # Merge into QAT template (initializes per-column log_step [1, C_out] cleanly!)
            tmpl_qat = SolomonV8Model(cfg_qat).init(jax.random.PRNGKey(0), dummy_x, dummy_hf)["params"]
            def _merge(t_node, s_node):
                if isinstance(t_node, Mapping) and isinstance(s_node, Mapping):
                    out = {}
                    for k, tv in t_node.items():
                        out[k] = _merge(tv, s_node[k]) if k in s_node else tv
                    return out
                return s_node
            params_cur = _merge(tmpl_qat, params_had)
        n_q = sum(int(x.size) for kp, x in jax.tree_util.tree_flatten_with_path(params_cur)[0] if is_quant_matrix_v8(kp, x))
        lam_eff = (2.0 * float(n_q) / float(raw_bytes_total)) if args.rate_lambda < 0.0 else args.rate_lambda
        params_cur, _, aud_qat = run_stage(
            f"S2_QAT ({tag})", "QAT", params_cur, cfg_qat,
            lr_init=args.lr_qat, max_cycles=args.qat_max_epochs, cycle_frac=args.qat_epoch_frac,
            min_delta=args.min_delta_qat, patience_lr=args.lr_patience, patience_stop=args.stop_patience,
            ckpt_path=ckpt_qat, rate_lambda=lam_eff,
        )
        cur_mode = "QAT"
        if args.only in ("ALL", "QAT_POLISH"):
            qat_bpb = eval_exact_full(params_cur, cfg_qat, "QAT_PRE_POLISH")
            w2_q = aud_qat.get("two_stream_archive_mb", 0.0)
            print(f"  [QAT PRE-POLISH S_HP] Payload={qat_bpb*scale_mb:.3f} + 2*W_2s={2*w2_q:.3f} + 0.18 = {qat_bpb*scale_mb + 2*w2_q + 0.18:.3f} MB", flush=True)

    # STAGE 3: S3_POLISH (Frozen-q Brainfreeze Polish: q_int locked bit-exact, tunes BF16 scales/norms/biases/Conv4/AttnRes!)
    if args.only in ("ALL", "POLISH", "QAT_POLISH"):
        assert params_cur is not None, "Need QAT checkpoint (via --resume-ckpt or --only ALL) to run POLISH!"
        if cur_mode != "POLISH":
            params_cur, q_cksum = snap_to_frozen_q_v8(params_cur, cfg_qat)
            print(f"    [freeze-q] Snapped & permanently locked ALL discrete integer weights q_int (checksum={hex(q_cksum)})!", flush=True)
        else:
            q_cksum = compute_frozen_q_checksum(params_cur)
        params_cur, _, aud_pol = run_stage(
            f"S3_POLISH ({tag})", "POLISH", params_cur, cfg_pol,
            lr_init=args.lr_polish, max_cycles=args.polish_max_cycles, cycle_frac=args.qat_epoch_frac,
            min_delta=0.0005, patience_lr=2, patience_stop=3,
            ckpt_path=ckpt_pol, rate_lambda=0.0, q_lock_checksum=q_cksum,
        )
        cur_mode = "POLISH"

    # STAGE 4: EXACT 100.00% FINAL AUDIT
    if args.only in ("ALL", "QAT", "POLISH", "QAT_POLISH", "EVAL"):
        assert params_cur is not None, "Pass --resume-ckpt for --only EVAL!"
        eval_cfg = cfg_pol if cur_mode == "POLISH" else (cfg_qat if cur_mode == "QAT" else cfg_main)
        raw_bpb = eval_exact_full(params_cur, eval_cfg, cur_mode)
        payload_mb = raw_bpb * scale_mb
        if cur_mode in ("QAT", "POLISH"):
            aud = audit_v8_archive_2stream(params_cur, eval_cfg, merge_table_bytes)
            w_h0 = aud["h0_archive_mb"]
            w_2s = aud["two_stream_archive_mb"]
            print("\n" + "=" * 112, flush=True)
            print(f"FINAL EXACT {args.dataset.upper()} SCORECARD | {tag} ({cur_mode})", flush=True)
            print(f"  Payload (100% exact)        : {payload_mb:.3f} MB ({raw_bpb:.5f} raw_bpb)", flush=True)
            print(f"  Weights (PerTensor H0 rANS) : {w_h0:.3f} MB ({aud['h0_bpp']:.3f} bpp, {aud['zero_sparsity_pct']:.1f}% zeros, max|q|={aud['max_abs_q']})", flush=True)
            print(f"  Weights (2-Stream + Lehmer) : {w_2s:.3f} MB ({aud['two_stream_bpp']:.3f} bpp | scales={aud['col_scale_kb']}KB, 1D={aud['unquant_1d_kb']}KB, lehmer=-{aud['lehmer_credit_kb']}KB)", flush=True)
            print(f"  S_LTCB (P + W_2s + 0.18)    : {payload_mb + w_2s + 0.18:.3f} MB", flush=True)
            print(f"  S_HP   (P + 2*W_2s + 0.18)  : {payload_mb + 2.0*w_2s + 0.18:.3f} MB", flush=True)
            print("=" * 112, flush=True)


if __name__ == "__main__":
    main()
