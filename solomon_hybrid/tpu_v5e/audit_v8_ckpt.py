#!/usr/bin/env python3
"""
SOLOMON-HYBRID v8 15-Second Forensic Checkpoint & Quantization X-Ray Auditor
=============================================================================
Loads a saved v8 MAIN checkpoint and diagnoses in ~15 seconds on TPU/GPU/CPU:
  1. Weight norms, max|W|, kurtosis/outlier ratios, and Conv-4 / AttnRes / RMSNorm scales
  2. Activation & ReLU^2 max/RMS telemetry across all layers
  3. 9-mode Zero-Shot Quantization + Exact Gradient Norm (`gn`) & Top-5 Grad-Norm Leaves!
"""
import argparse
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import optax

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from solomon_v8_model import (
    SolomonV8Config,
    SolomonV8Model,
    audit_v8_archive_2stream,
    compute_discrete_laplace_rate_bpp_v8,
    count_params_v8,
    detect_runtime_profile,
    init_stream_state_v8,
    is_quant_matrix_v8,
    transform_params_hadamard_v8,
)
from run_v8_enwik9 import make_window_patterns
from run_v7_enwik9 import load_params_ckpt, prepare_v7_data, slice_single_window_host


def main():
    ap = argparse.ArgumentParser(description="15s Forensic X-Ray on saved SOLOMON-HYBRID v8 checkpoint")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--dataset", type=str, default="enwik9", choices=["enwik8", "enwik9"])
    ap.add_argument("--vocab", type=int, default=8192, choices=[4096, 8192])
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--d-mlp", type=int, default=1024)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--swa-window", type=int, default=2048)
    ap.add_argument("--swa-cache-len", type=int, default=1024)
    ap.add_argument("--mixed-window", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--data-dir", type=str, default="data")
    args = ap.parse_args()

    profile = detect_runtime_profile()
    if profile["backend"] == "cpu":
        dt_c = jnp.float32  # XLA CPU DotThunk does not support BF16 x BF16 -> F32
    else:
        dt_c = jnp.bfloat16 if profile["dtype_name"] == "bfloat16" else jnp.float16
    tok_path, hf_path, merges_path, raw_bytes_total = prepare_v7_data(
        SCRIPT_DIR, Path(args.data_dir), args.dataset, args.vocab
    )
    n_tok = int(tok_path.stat().st_size // 2)
    tok_np = np.memmap(tok_path, dtype=np.uint16, mode="r", shape=(n_tok,))
    hf_np = np.memmap(hf_path, dtype=np.uint16, mode="r", shape=(n_tok, 8))
    bpt_ratio = float(raw_bytes_total) / float(n_tok)
    scale_mb = raw_bytes_total / 8e6
    wp, cp = make_window_patterns(args.layers, args.seq_len, args.swa_window, args.swa_cache_len, args.mixed_window)

    def _cfg(w_b=0, a_b=0, kv_b=0, u8=True, fwht=True, had=False, lcs=False, step=0.22):
        return SolomonV8Config(
            vocab_size=args.vocab, d_model=args.d_model, d_mlp=args.d_mlp,
            n_heads=max(1, args.d_model // 128), d_head=128, n_layers=args.layers,
            swa_window=args.swa_window, swa_cache_len=args.swa_cache_len,
            swa_window_pattern=wp, swa_cache_pattern=cp,
            use_conv4=True, use_attnres=True, attn_impl="auto",
            splash_block_size=256, splash_bkv_compute=256, splash_fused_bwd=True,
            quant_w_bits=w_b, quant_act_bits=a_b, quant_kv_bits=kv_b,
            use_u8_relusq=u8, use_fwht=fwht, weights_in_hadamard_basis=had,
            learn_col_step=lcs, w6_step_mult=step, dtype=dt_c,
        )

    cfg0 = _cfg()
    m0 = SolomonV8Model(cfg0)
    dx = jnp.zeros((1, args.seq_len), jnp.int32)
    dhf = jnp.zeros((1, args.seq_len, 8), jnp.uint16)
    tmpl0 = m0.init(jax.random.PRNGKey(0), dx, dhf)["params"]
    p_main = load_params_ckpt(Path(args.ckpt), tmpl0)
    print(f"=== v8 FORENSIC X-RAY: {args.ckpt} ({count_params_v8(p_main):,} params) | {profile['backend']} {dt_c} ===", flush=True)

    # 1. Weight spectrum & outlier audit (all params + dedicated 2D quantized matrices)
    print("\n--- 1. WEIGHT NORM / OUTLIER AUDIT (Top 10 ALL + Top 12 2D Quantized) ---", flush=True)
    w_stats = []
    w2d_stats = []
    for kp, leaf in jax.tree_util.tree_flatten_with_path(p_main)[0]:
        ps = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        a = np.asarray(leaf, dtype=np.float32)
        rms = float(np.sqrt(np.mean(a * a)))
        mx = float(np.max(np.abs(a)))
        row = (mx, rms, mx / max(rms, 1e-8), ps, a.shape)
        w_stats.append(row)
        if is_quant_matrix_v8(kp, leaf):
            w2d_stats.append(row)
    w_stats.sort(reverse=True)
    w2d_stats.sort(reverse=True)
    for mx, rms, ratio, ps, sh in w_stats[:10]:
        print(f"  [ALL] max={mx:8.3f} | rms={rms:7.4f} | max/rms={ratio:6.1f}x | {ps:38s} {sh}", flush=True)
    for mx, rms, ratio, ps, sh in w2d_stats[:12]:
        print(f"  [2D ] max={mx:8.3f} | rms={rms:7.4f} | max/rms={ratio:6.1f}x | {ps:38s} {sh}", flush=True)

    # Slice B real windows (after 1 warm window -> zero cold start)
    B = args.batch
    T = args.seq_len
    starts = np.asarray([int((i + 1) * (n_tok // (B + 2))) for i in range(B)], dtype=np.int64)
    xw_h, _, hfw_h = slice_single_window_host(tok_np, hf_np, starts - T, T)
    x_h, y_h, hf_h = slice_single_window_host(tok_np, hf_np, starts, T)
    xw, hfw = jnp.asarray(xw_h), jnp.asarray(hfw_h)
    x, y, hf = jnp.asarray(x_h), jnp.asarray(y_h), jnp.asarray(hf_h)

    # Check ReLU^2 activation magnitude on real enwik9!
    st0 = init_stream_state_v8(cfg0, B)
    _, st1 = m0.apply({"params": p_main}, xw, hfw, st0, jnp.zeros_like(xw), True)
    logits_f, h_fh, h_fin, h_mid, mlp_acts, _, _, _, _ = m0.apply(
        {"params": p_main}, x, hf, st1, None, True, True
    )
    ma_np = np.asarray(mlp_acts, dtype=np.float32)
    hf_np_a = np.asarray(h_fin, dtype=np.float32)
    lg_np = np.asarray(logits_f, dtype=np.float32)
    print(
        f"\n--- 2. REAL ENWIK9 ACTIVATION TELEMETRY ---\n"
        f"  mlp_ReLU2 (last 2L): max={ma_np.max():.1f} | p99.9={np.percentile(ma_np,99.9):.2f} | zero%={100*np.mean(ma_np==0):.1f}%\n"
        f"  h_final            : max={np.abs(hf_np_a).max():.2f} | rms={np.sqrt(np.mean(hf_np_a**2)):.3f}\n"
        f"  logits_nn          : max={np.abs(lg_np).max():.2f} | std={lg_np.std():.2f}",
        flush=True,
    )

    # 3. Surgical Quantization + Exact Gradient Norm (`gn`) Audit
    print("\n--- 3. SURGICAL QUANTIZATION + EXACT GRADIENT NORM (`gn`) AUDIT ---", flush=True)
    p_had = transform_params_hadamard_v8(p_main)
    modes = [
        ("00A_BF16_baseline",       _cfg(0, 0, 0, True,  False, False, False), p_main, False),
        ("00B_BF16_hadBasis_ZEROQ", _cfg(0, 0, 0, True,  True,  True,  False), p_had,  False),
        ("01_A7_only_dense_FIXED",  _cfg(0, 7, 0, False, True,  True,  False), p_had,  False),
        ("02_U8_ReLU2_A7_FIXED",    _cfg(0, 7, 0, True,  True,  True,  False), p_had,  False),
        ("03_W8_only_hadBasis_s22", _cfg(8, 0, 0, True,  True,  True,  False, 0.22), p_had,  False),
        ("04_W6_only_hadBasis_s10", _cfg(6, 0, 0, True,  True,  True,  False, 0.10), p_had,  False),
        ("05_W6_only_hadBasis_s22", _cfg(6, 0, 0, True,  True,  True,  False, 0.22), p_had,  False),
        ("06_W6_only_NO_FWHT_s22",  _cfg(6, 0, 0, True,  False, False, False, 0.22), p_main, False),
        ("07_W6A7KV7_U8_had_s22",   _cfg(6, 7, 7, True,  True,  True,  False, 0.22), p_had,  False),
    ]

    def _merge(t, s):
        if isinstance(t, Mapping) and isinstance(s, Mapping):
            return {k: (_merge(tv, s[k]) if k in s else tv) for k, tv in t.items()}
        return s

    def _make_eval_fn(mi_f, c_f, add_r):
        @jax.jit
        def _fn(prm):
            s0 = init_stream_state_v8(c_f, B)
            _, s1 = mi_f.apply({"params": prm}, xw, hfw, s0, jnp.zeros_like(xw), True)
            s1 = jax.lax.stop_gradient(s1)
            def lf(p_in):
                ce, _ = mi_f.apply({"params": p_in}, x, hf, s1, y, True)
                bpb = ce / bpt_ratio
                if add_r:
                    bpb = bpb + 0.023 * compute_discrete_laplace_rate_bpp_v8(
                        p_in, step_mult=c_f.w6_step_mult, qmax=c_f.eff_w_qmax,
                        use_fwht=c_f.use_fwht, fast_bf16=True, weights_in_hadamard_basis=c_f.weights_in_hadamard_basis,
                    )
                return bpb, ce / bpt_ratio
            (_, bpb_v), g = jax.value_and_grad(lf, has_aux=True)(prm)
            return bpb_v, optax.global_norm(g), g
        return _fn

    base_bpb = None
    eval_base_jit = None
    for name, c_i, p_src, add_rate in modes:
        t_m0 = time.time()
        mi = SolomonV8Model(c_i)
        if c_i.learn_col_step:
            ti = mi.init(jax.random.PRNGKey(0), dx, dhf)["params"]
            pi = _merge(ti, p_src)
        else:
            pi = p_src

        _eval_and_grad = _make_eval_fn(mi, c_i, add_rate)
        if eval_base_jit is None:
            eval_base_jit = _eval_and_grad

        bpb_v, gn_v, g_tree = _eval_and_grad(pi)
        bpb_f, gn_f = float(bpb_v), float(gn_v)
        if base_bpb is None:
            base_bpb = bpb_f
        top3 = sorted(
            [(float(jnp.linalg.norm(v)), "/".join(str(k.key if hasattr(k, "key") else k) for k in kp))
             for kp, v in jax.tree_util.tree_flatten_with_path(g_tree)[0]],
            reverse=True,
        )[:3]
        top_s = ", ".join(f"{b}={a:.2f}" for a, b in top3)
        print(
            f"  {name:24s} | bpb={bpb_f:.5f} ({bpb_f*scale_mb:6.2f}M, {(bpb_f-base_bpb)*scale_mb:+6.2f}M) | "
            f"gn={gn_f:8.2f} | {time.time()-t_m0:4.1f}s | top3=[{top_s}]",
            flush=True,
        )

    # 4. ZERO-RECOMPILE SURGICAL PER-COMPONENT W6 ISOLATION (0.05s each using eval_base_jit!)
    print("\n--- 4. ZERO-RECOMPILE PER-COMPONENT W6 (HadBasis s=0.22) LEAVE-ONE-IN & LEAVE-ONE-OUT ---", flush=True)
    from solomon_v8_model import is_fwht_matrix_v8, ste_quant_w_v8
    from solomon_v7_turbo import fwht64_last_axis

    lwp_main, treedef = jax.tree_util.tree_flatten_with_path(p_main)
    q_back_leaves = []
    q_err_rows = []
    for kp, leaf in lwp_main:
        ps = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        if is_quant_matrix_v8(kp, leaf):
            w_f32 = jnp.asarray(leaf, dtype=jnp.float32)
            if is_fwht_matrix_v8(kp, leaf):
                w_rot = fwht64_last_axis(w_f32.T, exact_f32=True).T
                wq_rot = ste_quant_w_v8(w_rot, step_mult=0.22, bits=6)
                wq = fwht64_last_axis(wq_rot.T, exact_f32=True).T.astype(leaf.dtype)
            else:
                wq = ste_quant_w_v8(w_f32, step_mult=0.22, bits=6).astype(leaf.dtype)
            rel_err = float(jnp.linalg.norm(wq.astype(jnp.float32) - w_f32) / (jnp.linalg.norm(w_f32) + 1e-8))
            q_err_rows.append((rel_err, ps, tuple(leaf.shape)))
            q_back_leaves.append(wq)
        else:
            q_back_leaves.append(leaf)

    q_err_rows.sort(reverse=True)
    print("  Top 8 highest relative W6 quant error ||Wq - W|| / ||W||:", flush=True)
    for re_v, ps, sh in q_err_rows[:8]:
        print(f"    rel_err={100*re_v:5.2f}% | {ps:38s} {sh}", flush=True)

    def _run_subset(label: str, pred):
        leaves_sub = [
            (ql if pred("/".join(str(k.key if hasattr(k, "key") else k) for k in kp)) else ml)
            for (kp, ml), ql in zip(lwp_main, q_back_leaves)
        ]
        p_sub = treedef.unflatten(leaves_sub)
        bv, gnv, gt = eval_base_jit(p_sub)
        bf, gf = float(bv), float(gnv)
        top1 = max(
            (float(jnp.linalg.norm(v)), "/".join(str(k.key if hasattr(k, "key") else k) for k in kp))
            for kp, v in jax.tree_util.tree_flatten_with_path(gt)[0]
        )
        print(
            f"  {label:24s} | bpb={bf:.5f} ({bf*scale_mb:6.2f}M, {(bf-base_bpb)*scale_mb:+6.2f}M) | "
            f"gn={gf:8.2f} | top1={top1[1]}={top1[0]:.2f}",
            flush=True,
        )

    _run_subset("ALL_W6_had_via_base", lambda s: True)
    _run_subset("ONLY_tok_emb",        lambda s: "tok_emb" in s)
    _run_subset("ONLY_ram_and_memin",  lambda s: ("ram_enrich" in s) or ("mem_in_proj" in s))
    _run_subset("ONLY_pfn_head",       lambda s: "pfn_head" in s)
    _run_subset("ONLY_engram",         lambda s: "engram" in s)
    _run_subset("ONLY_all_mlp_down",   lambda s: ("mlp" in s) and ("down" in s))
    _run_subset("ONLY_all_mlp_up",     lambda s: ("mlp" in s) and ("up" in s))
    _run_subset("ONLY_all_swa_wqkv",   lambda s: "wqkv" in s)
    _run_subset("ONLY_all_swa_wo",     lambda s: "/wo/" in s)
    for li in range(args.layers):
        _run_subset(f"ONLY_layer_{li:02d}", lambda s, idx=li: s.startswith(f"layer_{idx}/"))
    _run_subset("ALL_EXCEPT_L0",       lambda s: not s.startswith("layer_0/"))
    _run_subset("ALL_EXCEPT_mlp_down", lambda s: not (("mlp" in s) and ("down" in s)))
    _run_subset("ALL_EXCEPT_engram",   lambda s: "engram" not in s)
    _run_subset("ALL_EXCEPT_pfn_head", lambda s: "pfn_head" not in s)


if __name__ == "__main__":
    main()
