#!/usr/bin/env python3
"""
90-Second Surgical Root-Cause Isolator for `00B_BF16_hadBasis_ZEROQ` gn=27,122 on TPU v5e-1
===========================================================================================
Isolates WHY `00A_BF16_baseline` has (bpb=0.82219, gn=1.01) while mathematically identical
`00B_BF16_hadBasis_ZEROQ` has (bpb=0.82196, gn=27,122.82) on TPU v5e-1:
  T0: 00A baseline (fwht=False, splash bkv=256 fbwd=True, bf16)          -> ref gn=1.01
  T1: 00B full had (fwht=True,  splash bkv=256 fbwd=True, bf16)          -> repro gn=27,122
  T2: 00B + attn_impl="dense" (NO SplashAttention!)                      -> tests Pallas Splash!
  T3: 00B + splash_fused_bwd=False                                       -> tests Splash fused_bwd!
  T4: 00B + splash_bkv_compute=128                                       -> tests Splash bkv=256!
  T5: 00B + dtype=float32 + splash                                       -> tests BF16 vs FP32!
  T6: 00B + dtype=float32 + attn_impl="dense"                            -> pure FP32 ground truth!
  T7: 00B + exact_f32 FWHT (monkey-patch exact_f32=True) + bf16 + splash -> tests BF16 H64x2 matmul!
  T8: 00B + ONLY 1 module using FWHT at a time (swas vs mlps vs emb/ram) -> pinpoints exact op!
Also prints full per-layer gradient norms (emb, ram, L0..L11, pfn) for T0 and T1!
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import optax

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import solomon_v7_turbo as v7t
import solomon_v8_model as v8m
from solomon_v8_model import (
    SolomonV8Config,
    SolomonV8Model,
    detect_runtime_profile,
    init_stream_state_v8,
    transform_params_hadamard_v8,
)
from run_v8_enwik9 import make_window_patterns
from run_v7_enwik9 import load_params_ckpt, prepare_v7_data, slice_single_window_host


def layer_grad_profile(g_tree, n_layers: int) -> str:
    buckets = {"emb": 0.0, "ram": 0.0, "pfn": 0.0}
    for i in range(n_layers):
        buckets[f"L{i}"] = 0.0
    for kp, v in jax.tree_util.tree_flatten_with_path(g_tree)[0]:
        ps = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        s2 = float(jnp.sum(v.astype(jnp.float32) ** 2))
        if ps.startswith("layer_"):
            li = int(ps.split("/")[0].split("_")[1])
            buckets[f"L{li}"] += s2
        elif "tok_emb" in ps or "lm_bias" in ps or "rms_in" in ps or "rms_out" in ps:
            buckets["emb"] += s2
        elif "ram_enrich" in ps or "mem_in_proj" in ps:
            buckets["ram"] += s2
        elif "pfn_head" in ps:
            buckets["pfn"] += s2
    parts = [f"emb={buckets['emb']**0.5:.1f}", f"ram={buckets['ram']**0.5:.1f}"]
    parts += [f"L{i}={buckets[f'L{i}']**0.5:.1f}" for i in range(n_layers)]
    parts += [f"pfn={buckets['pfn']**0.5:.1f}"]
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--dataset", type=str, default="enwik9")
    ap.add_argument("--vocab", type=int, default=8192)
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
    tok_path, hf_path, _, raw_bytes_total = prepare_v7_data(
        SCRIPT_DIR, Path(args.data_dir), args.dataset, args.vocab
    )
    n_tok = int(tok_path.stat().st_size // 2)
    tok_np = np.memmap(tok_path, dtype=np.uint16, mode="r", shape=(n_tok,))
    hf_np = np.memmap(hf_path, dtype=np.uint16, mode="r", shape=(n_tok, 8))
    bpt_ratio = float(raw_bytes_total) / float(n_tok)
    scale_mb = raw_bytes_total / 8e6
    wp, cp = make_window_patterns(args.layers, args.seq_len, args.swa_window, args.swa_cache_len, args.mixed_window)

    def _cfg(fwht=False, had=False, attn="auto", bkv=256, fbwd=True, dt=jnp.bfloat16, seg=False):
        return SolomonV8Config(
            vocab_size=args.vocab, d_model=args.d_model, d_mlp=args.d_mlp,
            n_heads=max(1, args.d_model // 128), d_head=128, n_layers=args.layers,
            swa_window=args.swa_window, swa_cache_len=args.swa_cache_len,
            swa_window_pattern=wp, swa_cache_pattern=cp,
            use_conv4=True, use_attnres=True, attn_impl=attn,
            splash_block_size=256, splash_bkv_compute=bkv, splash_fused_bwd=fbwd,
            splash_use_seg_ids=seg,
            quant_w_bits=0, quant_act_bits=0, quant_kv_bits=0,
            use_u8_relusq=True, use_fwht=fwht, weights_in_hadamard_basis=had,
            dtype=dt,
        )

    dx = jnp.zeros((1, args.seq_len), jnp.int32)
    dhf = jnp.zeros((1, args.seq_len, 8), jnp.uint16)
    tmpl0 = SolomonV8Model(_cfg()).init(jax.random.PRNGKey(0), dx, dhf)["params"]
    p_main = load_params_ckpt(Path(args.ckpt), tmpl0)
    p_had = transform_params_hadamard_v8(p_main)

    B = args.batch
    T = args.seq_len
    starts = np.asarray([int((i + 1) * (n_tok // (B + 2))) for i in range(B)], dtype=np.int64)
    xw_h, _, hfw_h = slice_single_window_host(tok_np, hf_np, starts - T, T)
    x_h, y_h, hf_h = slice_single_window_host(tok_np, hf_np, starts, T)
    xw, hfw = jnp.asarray(xw_h), jnp.asarray(hfw_h)
    x, y, hf = jnp.asarray(x_h), jnp.asarray(y_h), jnp.asarray(hf_h)

    print(f"=== SURGICAL ROOT-CAUSE ISOLATOR FOR gn=27,122 | {profile['backend']} | B={B} T={T} ===", flush=True)

    orig_fwht = v8m.fwht64_last_axis

    def _run(name, c_i, p_i, force_f32_fwht=False, force_64_fwht=False, show_layers=False):
        t0 = time.time()
        if force_f32_fwht:
            v8m.fwht64_last_axis = lambda a, exact_f32=False: orig_fwht(a, exact_f32=True)
        elif force_64_fwht:
            def _h64_only(a, exact_f32=False):
                sh = a.shape
                d = sh[-1]
                cdt = jnp.float32 if (exact_f32 or a.dtype == jnp.float32) else a.dtype
                h = a.reshape(*sh[:-1], d // 64, 64).astype(cdt)
                out = jnp.matmul(h, jnp.asarray(v7t._H64_NP, dtype=cdt), preferred_element_type=jnp.float32)
                return out.reshape(sh).astype(a.dtype)
            v8m.fwht64_last_axis = _h64_only
        else:
            v8m.fwht64_last_axis = orig_fwht

        mi = SolomonV8Model(c_i)
        @jax.jit
        def _fn(prm):
            s0 = init_stream_state_v8(c_i, B)
            _, s1 = mi.apply({"params": prm}, xw, hfw, s0, jnp.zeros_like(xw), True)
            s1 = jax.lax.stop_gradient(s1)
            def lf(p_in):
                ce, _ = mi.apply({"params": p_in}, x, hf, s1, y, True)
                return ce / bpt_ratio
            val, g = jax.value_and_grad(lf)(prm)
            return val, optax.global_norm(g), g

        bv, gnv, gt = _fn(p_i)
        bf, gf = float(bv), float(gnv)
        top3 = sorted(
            [(float(jnp.linalg.norm(v)), "/".join(str(k.key if hasattr(k, "key") else k) for k in kp))
             for kp, v in jax.tree_util.tree_flatten_with_path(gt)[0]],
            reverse=True,
        )[:3]
        top_s = ", ".join(f"{b}={a:.2f}" for a, b in top3)
        print(
            f"  {name:28s} | bpb={bf:.5f} ({bf*scale_mb:6.2f}M) | gn={gf:9.2f} | {time.time()-t0:4.1f}s | top3=[{top_s}]",
            flush=True,
        )
        if show_layers:
            print(f"    -> layers: {layer_grad_profile(gt, args.layers)}", flush=True)
        v8m.fwht64_last_axis = orig_fwht

    _run("T0_00A_baseline_bf16_spl256",  _cfg(False, False, "auto",  256, True,  jnp.bfloat16), p_main, show_layers=True)
    _run("T1_00B_had_bf16_spl256_fbwd",  _cfg(True,  True,  "auto",  256, True,  jnp.bfloat16), p_had,  show_layers=True)
    _run("T2_00B_had_bf16_DENSE_NO_SPL", _cfg(True,  True,  "dense", 256, True,  jnp.bfloat16), p_had,  show_layers=True)
    _run("T3_00B_had_bf16_spl_fbwdOFF",  _cfg(True,  True,  "auto",  256, False, jnp.bfloat16), p_had,  show_layers=True)
    _run("T4_00B_had_bf16_spl_bkv128",   _cfg(True,  True,  "auto",  128, True,  jnp.bfloat16), p_had,  show_layers=True)
    _run("T5_00B_had_bf16_H64_ONLY",     _cfg(True,  True,  "auto",  256, True,  jnp.bfloat16), p_had,  force_64_fwht=True)
    _run("T6_00B_had_bf16_FWHT_F32",     _cfg(True,  True,  "auto",  256, True,  jnp.bfloat16), p_had,  force_f32_fwht=True)
    _run("T7_00B_had_FP32_spl256",       _cfg(True,  True,  "auto",  256, True,  jnp.float32),  p_had,  show_layers=True)
    _run("T8_00A_base_FP32_dense",       _cfg(False, False, "dense", 256, True,  jnp.float32),  p_main)
    _run("T9_00B_had_FP32_dense",        _cfg(True,  True,  "dense", 256, True,  jnp.float32),  p_had)


if __name__ == "__main__":
    main()
