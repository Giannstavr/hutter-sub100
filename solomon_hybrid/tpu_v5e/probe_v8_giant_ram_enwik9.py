#!/usr/bin/env python3
"""
SOLOMON-HYBRID v8 (Move 2A) Zero-Retrain Giant-RAM Probe on Real enwik8/enwik9!
Loads ANY saved v7.1 BF16 or v7.2 Hadamard-Basis QAT checkpoint (ZERO retraining!) and measures the EXACT
enwik9 megabyte gains of our 100% Bitter-Lesson c=0 Giant-RAM upgrades:
  1. Exact v7 Static Baseline (full 8192-way Convex P_mix = w_nn * P_NN + v7 Token BAYES-RAM)
  2. Sparse top-K (K=128) + Uniform Tail Q_NN verification (exact sum==1.0, decodable, <0.002 bpb overhead)
  3. Free Exact Greedy Longest-Match Forbidden-First-Byte Mask (0 B archive, 0 FLOPs, self-checked forbid_hits==0!)
  4. Giant-RAM SuffixTreeHPYP-o12 (Sequence Memoizer) + 4-Way Exact ByteMatch + Contextual 16-Bucket Byte+EOT GLN!

Runs cleanly on TPU v5e-1 / GPU / CPU using OpenMP C++20 shared library `libbpe_trie_v8.so` pipelined with JAX.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def compile_v8_so(work_dir: Path) -> Path:
    src = SCRIPT_DIR / "bpe_trie_mixer_v8.cpp"
    hdr = SCRIPT_DIR / "ppmd_giant_ram_v8.hpp"
    so_path = work_dir / "libbpe_trie_v8.so"
    need = (not so_path.exists()) or (src.stat().st_mtime > so_path.stat().st_mtime) or (hdr.stat().st_mtime > so_path.stat().st_mtime)
    if need:
        cmd = ["g++", "-O3", "-march=native", "-std=c++20", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(so_path)]
        print(f"[v8-so] Compiling {so_path.name} with OpenMP...", flush=True)
        subprocess.run(cmd, check=True)
    return so_path


def load_v8_lib(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)

    lib.v8_create.argtypes = [
        ctypes.c_char_p, u8_p, ctypes.c_uint64, ctypes.c_int, u32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.v8_create.restype = ctypes.c_void_p
    lib.v8_destroy.argtypes = [ctypes.c_void_p]
    lib.v8_destroy.restype = None
    lib.v8_warmup_bytes.argtypes = [ctypes.c_void_p, u32_p, u32_p]
    lib.v8_warmup_bytes.restype = None
    lib.v8_set_prev_toks.argtypes = [ctypes.c_void_p, i32_p]
    lib.v8_set_prev_toks.restype = None
    lib.v8_score_chunk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, u16_p, u16_p, f32_p]
    lib.v8_score_chunk.restype = None
    lib.v8_score_chunk_bf16_full.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, u16_p, u16_p]
    lib.v8_score_chunk_bf16_full.restype = None
    lib.v8_get_stats.argtypes = [ctypes.c_void_p, f64_p]
    lib.v8_get_stats.restype = None
    lib.v8_get_max_kraft_err.argtypes = [ctypes.c_void_p]
    lib.v8_get_max_kraft_err.restype = ctypes.c_double
    lib.v8_build_tok_byte_offsets.argtypes = [ctypes.c_char_p, u16_p, ctypes.c_uint64, u32_p]
    lib.v8_build_tok_byte_offsets.restype = ctypes.c_int
    return lib


def main():
    ap = argparse.ArgumentParser(description="SOLOMON-HYBRID v8.1 Move-2A Zero-Retrain Giant-RAM Probe")
    ap.add_argument("--dataset", type=str, default="enwik9", choices=["enwik8", "enwik9"])
    ap.add_argument("--vocab", type=int, default=8192, choices=[4096, 8192])
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--use-gla", action="store_true")
    ap.add_argument("--mixed-window", action="store_true")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--d-mlp", type=int, default=1536)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--swa-cache-len", type=int, default=512)
    ap.add_argument("--splash-block", type=int, default=256)
    ap.add_argument("--splash-bkv-compute", type=int, default=256, choices=[128, 256])
    ap.add_argument("--quant-w-bits", type=int, default=6, choices=[0, 6, 8])
    ap.add_argument("--quant-act-bits", type=int, default=7, choices=[0, 7, 8])
    ap.add_argument("--quant-kv-bits", type=int, default=7, choices=[0, 7, 8])
    ap.add_argument("--no-fwht", action="store_true")
    ap.add_argument("--resume-ckpt", type=str, required=True, help="Saved v7.1 BF16 or v7.2 QAT checkpoint .npz")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--out-dir", type=str, default="v8_probe_out")
    ap.add_argument("--eval-streams", type=int, default=8, help="Parallel OpenMP + TPU streams (1=true single-stream HP RAM, 8=fast)")
    ap.add_argument("--max-mb", type=float, default=25.0, help="Total raw MB to score across streams (0 => FULL 100% of corpus!)")
    ap.add_argument("--warmup-mb", type=float, default=25.0, help="Causal byte warmup per stream BEFORE scoring")
    ap.add_argument("--max-order", type=int, default=12, help="SuffixTreeHPYP max byte order (default 12)")
    ap.add_argument("--arena-mb", type=int, default=1200, help="HPYP suffix-tree arena MB per stream")
    ap.add_argument("--match-log2", type=int, default=21, help="4-way ByteMatch buckets log2 per stream (21=96 MiB)")
    ap.add_argument("--top-k", type=int, default=0, help="0 = EXACT full-vocab BF16 (0.000 MB tail tax!); >0 = sparse top-K")
    ap.add_argument("--chunk-wins", type=int, default=2, help="Windows per fused TPU+OpenMP pipeline chunk (2 => 134 MB BF16)")
    args = ap.parse_args()

    import numpy as np
    import jax
    import jax.numpy as jnp

    from run_v7_enwik9 import (
        _is_log_step_key,
        load_params_ckpt,
        prepare_v7_data,
        slice_single_window_host,
        slice_super_batch_host,
    )
    from solomon_v7_turbo import (
        SolomonV7Config,
        SolomonV7TurboModel,
        count_params,
        detect_runtime_profile,
        exact_convex_pmix_nll_bpt,
        init_stream_state,
        make_layer_pattern,
        make_mixed_window_pattern,
        reset_stream_state_where,
    )

    profile = detect_runtime_profile()
    dt_hw = jnp.bfloat16 if profile["dtype_name"] == "bfloat16" else (jnp.float16 if profile["dtype_name"] == "float16" else jnp.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = compile_v8_so(out_dir)
    lib = load_v8_lib(so_path)

    data_dir = Path(args.data_dir)
    tok_path, hf_path, merges_path, raw_bytes_total = prepare_v7_data(SCRIPT_DIR, data_dir, args.dataset, args.vocab)
    raw_path = data_dir / f"{args.dataset}_onion_tfidf.bin"
    assert raw_path.exists() and merges_path.exists(), f"Missing {raw_path} or {merges_path}!"

    n_tok = tok_path.stat().st_size // 2
    tok_np = np.memmap(tok_path, dtype=np.uint16, mode="r", shape=(n_tok,))
    hf_np = np.memmap(hf_path, dtype=np.uint16, mode="r", shape=(n_tok, 8))
    raw_np = np.memmap(raw_path, dtype=np.uint8, mode="r", shape=(raw_bytes_total,))
    bytes_per_tok = float(raw_bytes_total) / float(n_tok)

    # Load saved checkpoint (auto-detects BF16 vs EC-LSQ QAT & Standard vs Hadamard basis!)
    r_path = Path(args.resume_ckpt)
    with np.load(r_path) as probe_npz:
        resumed_has_lsq = any(_is_log_step_key(k) for k in probe_npz.files)
    meta_path = r_path.with_suffix(".meta.json")
    resumed_is_had = False
    if meta_path.exists():
        try:
            resumed_is_had = bool(json.loads(meta_path.read_text()).get("weights_in_hadamard_basis", False))
        except Exception:
            resumed_is_had = False

    n_heads = max(1, args.d_model // 128)
    d_head = args.d_model // n_heads
    layer_pat = make_layer_pattern(args.layers, use_gla=args.use_gla)
    win_pat = make_mixed_window_pattern(args.layers, args.seq_len) if args.mixed_window else ()

    cfg = SolomonV7Config(
        vocab_size=args.vocab, d_model=args.d_model, d_mlp=args.d_mlp,
        n_heads=n_heads, d_head=d_head, layer_pattern=layer_pat, swa_window_pattern=win_pat,
        swa_window=args.seq_len, swa_cache_len=args.swa_cache_len,
        attn_impl="auto", splash_block_size=args.splash_block,
        splash_bkv_compute=args.splash_bkv_compute, splash_fused_bwd=False, splash_use_seg_ids=False,
        ce_chunk_tokens=0,
        use_w6a7_qat=resumed_has_lsq,
        quant_w_bits=args.quant_w_bits if resumed_has_lsq else 0,
        quant_act_bits=args.quant_act_bits if resumed_has_lsq else 0,
        quant_kv_bits=args.quant_kv_bits if resumed_has_lsq else 0,
        use_fwht=(not args.no_fwht) if (resumed_has_lsq or resumed_is_had) else True,
        weights_in_hadamard_basis=resumed_is_had,
        learn_w_step=resumed_has_lsq,
        use_remat=False, use_swa_remat=False, dtype=dt_hw,
    )
    model = SolomonV7TurboModel(cfg)
    tmpl = model.init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, args.seq_len), dtype=jnp.int32),
        jnp.zeros((1, args.seq_len, 8), dtype=jnp.uint16),
        init_stream_state(cfg, 1),
        jnp.zeros((1, args.seq_len), dtype=jnp.int32),
        False, True,
    )["params"]
    params = jax.device_put(load_params_ckpt(r_path, tmpl))
    mode_lbl = f"W{cfg.eff_w_bits}A{cfg.eff_act_bits}KV{cfg.eff_kv_bits} (had={resumed_is_had})" if resumed_has_lsq else f"BF16_MAIN (had={resumed_is_had})"
    print(f"[resume] Loaded {count_params(params):,} params ({mode_lbl}) from {r_path} cleanly!", flush=True)

    print("=" * 108, flush=True)
    print(f"SOLOMON-HYBRID v8 (MOVE 2A) GIANT-RAM BPE-TRIE PROBE | {args.dataset.upper()} | {mode_lbl}", flush=True)
    print(
        f"Hardware: {profile['backend'].upper()} ({profile['device_kind']}) | V={args.vocab} | "
        f"S={args.eval_streams} streams | HPYP-o{args.max_order} ({args.arena_mb} MB/str) + 4WayMatch(2^{args.match_log2}) | topK={args.top_k}",
        flush=True,
    )
    print("=" * 108, flush=True)

    # Build exact token -> raw byte offset array once in C++ (~0.6s on enwik9!)
    t_off0 = time.time()
    tok_offsets = np.empty(n_tok + 1, dtype=np.uint32)
    tok_contig = np.asarray(tok_np, dtype=np.uint16)
    ok = lib.v8_build_tok_byte_offsets(
        str(merges_path).encode(),
        tok_contig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        ctypes.c_uint64(n_tok),
        tok_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    assert ok == 1 and int(tok_offsets[n_tok]) == raw_bytes_total, f"Offset mismatch {tok_offsets[n_tok]} vs {raw_bytes_total}!"
    print(f"[v8-trie] Verified exact token->byte offset map ({n_tok:,} toks == {raw_bytes_total:,} B) in {time.time()-t_off0:.2f}s", flush=True)

    # Plan S parallel stratified streams (full 100% corpus OR warmed stratified slice!)
    n_streams = max(1, int(args.eval_streams))
    t_seq = int(args.seq_len)
    k_top = min(int(args.top_k), args.vocab)
    stream_len_full = (n_tok - 2) // n_streams
    full_corpus = (args.max_mb <= 0.0)

    if full_corpus:
        n_win = max(1, stream_len_full // t_seq)
        stream_tok_starts = np.asarray([s * stream_len_full for s in range(n_streams)], dtype=np.int32)
        warm_from_bytes = np.asarray([tok_offsets[ts] for ts in stream_tok_starts], dtype=np.uint32)
        warm_to_bytes = warm_from_bytes.copy()
    else:
        target_toks_per_stream = int((args.max_mb * 1e6 / bytes_per_tok) / n_streams)
        n_win = max(1, min(stream_len_full // t_seq, max(1, target_toks_per_stream // t_seq)))
        warm_toks = int((args.warmup_mb * 1e6) / bytes_per_tok)
        # Place each stream at stratified anchors across enwik9 with `warmup_mb` of real preceding history!
        min_start = min(warm_toks + t_seq, max(t_seq, stream_len_full - n_win * t_seq - 2))
        stream_tok_starts = np.asarray(
            [min(s * stream_len_full + min_start, n_tok - n_win * t_seq - 2) for s in range(n_streams)],
            dtype=np.int32,
        )
        warm_to_bytes = np.asarray([tok_offsets[ts] for ts in stream_tok_starts], dtype=np.uint32)
        warm_from_bytes = np.asarray(
            [max(0, int(warm_to_bytes[s]) - int(args.warmup_mb * 1e6)) for s in range(n_streams)],
            dtype=np.uint32,
        )

    # NOTE: In Transformer prediction at step `i`, `x[i] = tok[i]` predicts target `y[i] = tok[i+1]`!
    # So the FIRST scored target token for stream `s` is `tok[stream_tok_starts[s] + 1]`, whose byte offset is `tok_offsets[ts + 1]`,
    # and its `prev_tok` is `tok[ts]`!
    target_tok_starts = stream_tok_starts + 1
    target_byte_starts = np.asarray([tok_offsets[ts] for ts in target_tok_starts], dtype=np.uint32)
    init_prev_toks = np.asarray([int(tok_np[ts]) for ts in stream_tok_starts], dtype=np.int32)
    if full_corpus:
        warm_from_bytes = np.asarray([tok_offsets[ts] for ts in stream_tok_starts], dtype=np.uint32)
        warm_to_bytes = target_byte_starts.copy()
    else:
        warm_to_bytes = target_byte_starts.copy()
        warm_from_bytes = np.asarray(
            [max(0, int(warm_to_bytes[s]) - int(args.warmup_mb * 1e6)) for s in range(n_streams)],
            dtype=np.uint32,
        )

    raw_contig = np.ascontiguousarray(raw_np)
    handle = lib.v8_create(
        str(merges_path).encode(),
        raw_contig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_uint64(raw_bytes_total),
        ctypes.c_int(n_streams),
        target_byte_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_int(args.max_order),
        ctypes.c_int(args.arena_mb),
        ctypes.c_int(args.match_log2),
    )
    assert handle, "Failed to create v8 Giant-RAM engine!"

    try:
        total_warm_mb = float(np.sum(warm_to_bytes - warm_from_bytes)) / 1e6
        if total_warm_mb > 0.01:
            tw0 = time.time()
            print(f"[v8-warm] Warming {n_streams} HPYP-o{args.max_order} streams across {total_warm_mb:.1f} raw MB ({total_warm_mb/n_streams:.1f} MB/stream) via OpenMP...", flush=True)
            lib.v8_warmup_bytes(
                handle,
                warm_from_bytes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                warm_to_bytes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            )
            print(f"[v8-warm] Warmup complete in {time.time()-tw0:.1f}s!", flush=True)

        lib.v8_set_prev_toks(handle, init_prev_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))

        # Warm Transformer KV cache on the 1 window immediately before `stream_tok_starts` (ZERO cold start!)
        w_starts = np.maximum(0, stream_tok_starts - t_seq)
        xw_h, _, hfw_h = slice_single_window_host(tok_np, hf_np, w_starts, t_seq)
        no_prev_h = stream_tok_starts < t_seq

        @jax.jit
        def _warm_tf(p, xw_u16, hfw_u16, no_p):
            st0 = init_stream_state(cfg, n_streams)
            y_d = jnp.zeros_like(xw_u16, dtype=jnp.int32)
            _, st_w = model.apply({"params": p}, xw_u16.astype(jnp.int32), hfw_u16, st0, y_d, False, True)
            return reset_stream_state_where(st_w, no_p)

        use_full_bf16 = (k_top <= 0)

        @jax.jit
        def _tpu_chunk_full_bf16(p, st_in, xs_u16, ys_u16, hfs_u16):
            def win_body(st_c, inp):
                xi, yi, hi = inp
                x_i = xi.astype(jnp.int32)
                y_i = yi.astype(jnp.int32)
                base_logits, _, (w_nn, ids5, alpha_q), st_next = model.apply(
                    {"params": p}, x_i, hi, st_c, None, True, True
                )
                exact_v7_bpt = exact_convex_pmix_nll_bpt(base_logits, y_i, ids5, alpha_q, w_nn)
                p_mix = jax.nn.softmax(base_logits.astype(jnp.float32), axis=-1) * w_nn[..., None]
                for k_ch in range(5):
                    p_mix = p_mix.at[
                        jnp.arange(n_streams)[:, None],
                        jnp.arange(t_seq)[None, :],
                        ids5[..., k_ch],
                    ].add(alpha_q[..., k_ch])
                # Exact IEEE-754 BF16 top-16 bits (1e-38 exponent range, 0.000 MB tail tax!)
                p_bf16_u16 = jax.lax.bitcast_convert_type(p_mix.astype(jnp.bfloat16), jnp.uint16)
                return st_next, (exact_v7_bpt, p_bf16_u16)

            st_o, (bpts, p_u16s) = jax.lax.scan(win_body, st_in, (xs_u16, ys_u16, hfs_u16))
            return st_o, jnp.mean(bpts), p_u16s

        @jax.jit
        def _tpu_chunk_topk(p, st_in, xs_u16, ys_u16, hfs_u16):
            def win_body(st_c, inp):
                xi, yi, hi = inp
                x_i = xi.astype(jnp.int32)
                y_i = yi.astype(jnp.int32)
                base_logits, _, (w_nn, ids5, alpha_q), st_next = model.apply(
                    {"params": p}, x_i, hi, st_c, None, True, True
                )
                exact_v7_bpt = exact_convex_pmix_nll_bpt(base_logits, y_i, ids5, alpha_q, w_nn)
                p_mix = jax.nn.softmax(base_logits.astype(jnp.float32), axis=-1) * w_nn[..., None]
                for k_ch in range(5):
                    p_mix = p_mix.at[
                        jnp.arange(n_streams)[:, None],
                        jnp.arange(t_seq)[None, :],
                        ids5[..., k_ch],
                    ].add(alpha_q[..., k_ch])
                top_p, top_ids = jax.lax.top_k(p_mix, max(1, k_top))
                return st_next, (exact_v7_bpt, top_ids.astype(jnp.uint16), top_p.astype(jnp.float32))

            st_o, (bpts, tids, tps) = jax.lax.scan(win_body, st_in, (xs_u16, ys_u16, hfs_u16))
            return st_o, jnp.mean(bpts), tids, tps

        st_cur = _warm_tf(params, jax.device_put(xw_h), jax.device_put(hfw_h), jax.device_put(no_prev_h))

        k_chunk = min(n_win, max(1, int(args.chunk_wins)))
        pos_ev = stream_tok_starts.copy()
        tot_tok_plan = n_streams * n_win * t_seq
        tot_raw_plan = int(sum(int(tok_offsets[target_tok_starts[s] + n_win * t_seq]) - int(target_byte_starts[s]) for s in range(n_streams)))
        dist_mode = f"EXACT-FULL-{args.vocab}-BF16 (0.000 MB tail tax!)" if use_full_bf16 else f"Sparse top-{k_top}"
        print(
            f"\n>>> [v8.1 GIANT-RAM PROBE | {dist_mode}] Scoring {tot_tok_plan:,} tokens = {tot_raw_plan/1e6:.2f} raw MB "
            f"({100.0*tot_raw_plan/raw_bytes_total:.2f}% of {args.dataset} | {n_streams} streams x {n_win} win x {t_seq} tok, chunk={k_chunk})...",
            flush=True,
        )

        t0 = time.time()
        t_first_done = t0
        w_first = 0
        done_w = 0
        chunk_idx = 0
        last_pct = -1
        v7_exact_bits_total = 0.0
        stats_buf = np.zeros(10, dtype=np.float64)

        def _score_cpp_full(ys_np, pbf16_np):
            kw_l = ys_np.shape[0]
            for wi in range(kw_l):
                y_w = np.ascontiguousarray(ys_np[wi], dtype=np.uint16)
                p_w = np.ascontiguousarray(pbf16_np[wi], dtype=np.uint16)
                lib.v8_score_chunk_bf16_full(
                    handle, ctypes.c_int(n_streams), ctypes.c_int(t_seq), ctypes.c_int(args.vocab),
                    y_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    p_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                )

        def _score_cpp_sparse(ys_np, tids_np, tps_np):
            kw_l = ys_np.shape[0]
            for wi in range(kw_l):
                y_w = np.ascontiguousarray(ys_np[wi], dtype=np.uint16)
                id_w = np.ascontiguousarray(tids_np[wi], dtype=np.uint16)
                p_w = np.ascontiguousarray(tps_np[wi], dtype=np.float32)
                lib.v8_score_chunk(
                    handle, ctypes.c_int(n_streams), ctypes.c_int(t_seq), ctypes.c_int(k_top),
                    y_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    id_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    p_w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )

        with ThreadPoolExecutor(max_workers=1) as cpp_pool:
            pending_cpp = None
            while done_w < n_win:
                kw = min(k_chunk, n_win - done_w)
                xs_h, ys_h, hfs_h, _, pos_ev = slice_super_batch_host(tok_np, hf_np, pos_ev, kw, t_seq)
                if use_full_bf16:
                    st_cur, bpt_m, pbf16_d = _tpu_chunk_full_bf16(
                        params, st_cur, jax.device_put(xs_h), jax.device_put(ys_h), jax.device_put(hfs_h)
                    )
                    pbf16_h = np.asarray(jax.device_get(pbf16_d))
                    v7_exact_bits_total += float(bpt_m) * float(kw * n_streams * t_seq)
                    if pending_cpp is not None:
                        pending_cpp.result()
                    pending_cpp = cpp_pool.submit(_score_cpp_full, ys_h, pbf16_h)
                else:
                    st_cur, bpt_m, tids_d, tps_d = _tpu_chunk_topk(
                        params, st_cur, jax.device_put(xs_h), jax.device_put(ys_h), jax.device_put(hfs_h)
                    )
                    tids_h = np.asarray(jax.device_get(tids_d))
                    tps_h = np.asarray(jax.device_get(tps_d))
                    v7_exact_bits_total += float(bpt_m) * float(kw * n_streams * t_seq)
                    if pending_cpp is not None:
                        pending_cpp.result()
                    pending_cpp = cpp_pool.submit(_score_cpp_sparse, ys_h, tids_h, tps_h)

                done_w += kw
                chunk_idx += 1
                if chunk_idx == 1:
                    pending_cpp.result()
                    pending_cpp = None
                    t_first_done = time.time()
                    w_first = done_w

                pct = 100.0 * done_w / n_win
                pbkt = int(pct // 10) * 10
                if chunk_idx == 1 or (pbkt > last_pct and pbkt < 100):
                    if pending_cpp is not None:
                        pending_cpp.result()
                        pending_cpp = None
                    lib.v8_get_stats(handle, stats_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                    b_sc = max(1.0, stats_buf[7])
                    v7_bpb = v7_exact_bits_total / b_sc
                    qnn_bpb = stats_buf[0] / b_sc
                    msk_bpb = stats_buf[2] / b_sc
                    mix_bpb = stats_buf[3] / b_sc
                    ram_bpb = stats_buf[4] / b_sc
                    scale_mb = raw_bytes_total / 8e6
                    eta_s = "calibrating..." if chunk_idx == 1 else f"{int((n_win-done_w)/max(1e-6,(done_w-w_first)/max(1e-6,time.time()-t_first_done)))//60}m{int((n_win-done_w)/max(1e-6,(done_w-w_first)/max(1e-6,time.time()-t_first_done)))%60:02d}s"
                    lbl_q = "bf16" if use_full_bf16 else "topK"
                    print(
                        f"    [v8.1-probe {pct:5.1f}% | {b_sc/1e6:6.1f} MB] "
                        f"v7={v7_bpb:.5f} ({v7_bpb*scale_mb:.2f}M) | {lbl_q}={qnn_bpb:.5f} | +Mask={msk_bpb:.5f} ({(msk_bpb-qnn_bpb)*scale_mb:+.2f}M) | "
                        f"+GiantRAM-5Exp={mix_bpb:.5f} ({mix_bpb*scale_mb:.2f}M, {(mix_bpb-v7_bpb)*scale_mb:+.2f}M!) | "
                        f"RAM_solo={ram_bpb:.3f} | ETA={eta_s}",
                        flush=True,
                    )
                    last_pct = max(last_pct, pbkt)
            if pending_cpp is not None:
                pending_cpp.result()

        lib.v8_get_stats(handle, stats_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        max_kraft_err = float(lib.v8_get_max_kraft_err(handle))
        dt = time.time() - t0
        b_sc = max(1.0, stats_buf[7])
        scale_mb = raw_bytes_total / 8e6
        v7_bpb = v7_exact_bits_total / b_sc
        qnn_bpb = stats_buf[0] / b_sc
        trie_bpb = stats_buf[1] / b_sc
        msk_bpb = stats_buf[2] / b_sc
        mix_bpb = stats_buf[3] / b_sc
        ram_bpb = stats_buf[4] / b_sc

        print("\n" + "=" * 108, flush=True)
        print(f"SOLOMON-HYBRID v8.1 (MOVE 2A | {dist_mode}) PROBE COMPLETE in {dt:.1f}s ({b_sc/1e6/dt:.2f} MrawB/s)", flush=True)
        print(f"  Scored: {int(stats_buf[6]):,} tokens = {int(stats_buf[7]):,} raw bytes | roundtrip_errs={int(stats_buf[8])} | forbid_hits={int(stats_buf[9])} | max_chain_err={stats_buf[5]:.2e} bits | max_kraft_err={max_kraft_err:.2e}", flush=True)
        print(f"  1. Exact v7 Static (FP32 8192 P_mix)  : {v7_bpb:.5f} bpb  ({v7_bpb*scale_mb:.3f} MB equiv on {args.dataset})", flush=True)
        lbl_2 = f"Exact BF16 full-{args.vocab} P_mix     " if use_full_bf16 else f"Sparse top-{k_top} + uniform tail Q_NN "
        print(f"  2. {lbl_2}: {qnn_bpb:.5f} bpb  ({qnn_bpb*scale_mb:.3f} MB | delta_vs_fp32={(qnn_bpb-v7_bpb)*scale_mb:+.3f} MB)", flush=True)
        print(f"  3. + Free Greedy Longest-Match Mask   : {msk_bpb:.5f} bpb  ({msk_bpb*scale_mb:.3f} MB | delta={(msk_bpb-qnn_bpb)*scale_mb:+.3f} MB, 0 B, 0 FLOPs!)", flush=True)
        print(f"  4. + Giant-RAM HPYP-o{args.max_order}+5Exp-PoE GLN: {mix_bpb:.5f} bpb  ({mix_bpb*scale_mb:.3f} MB | NET vs v7 = {(mix_bpb-v7_bpb)*scale_mb:+.3f} MB, 0 B archive tax!!)", flush=True)
        print(f"  5. Giant-RAM Byte HPYP-o{args.max_order}+Match SOLO : {ram_bpb:.5f} bpb  ({ram_bpb*scale_mb:.3f} MB solo)", flush=True)
        print("=" * 108, flush=True)

        assert int(stats_buf[8]) == 0, f"FATAL: {int(stats_buf[8])} roundtrip mismatches!"
        assert int(stats_buf[9]) == 0, f"FATAL: {int(stats_buf[9])} greedy forbidden-byte violations!"
        assert stats_buf[5] < 1e-3, f"FATAL: chain-rule error {stats_buf[5]} too large!"
        assert max_kraft_err < 1e-11, f"FATAL: EOT Kraft sum-to-1 error {max_kraft_err} too large!"

        summary = {
            "mode": mode_lbl, "dataset": args.dataset, "ckpt": args.resume_ckpt,
            "bytes_scored": int(stats_buf[7]), "tokens_scored": int(stats_buf[6]),
            "eval_streams": n_streams, "warmup_mb_per_stream": args.warmup_mb if not full_corpus else 0.0,
            "max_order": args.max_order, "arena_mb_per_stream": args.arena_mb, "top_k": k_top,
            "max_chain_err_bits": float(stats_buf[5]), "max_kraft_err": max_kraft_err,
            "roundtrip_errs": int(stats_buf[8]), "forbid_hits": int(stats_buf[9]),
            "v7_exact_bpb": round(v7_bpb, 5), "v7_exact_mb": round(v7_bpb * scale_mb, 3),
            "qnn_topk_bpb": round(qnn_bpb, 5), "qnn_trie_bpb": round(trie_bpb, 5),
            "masked_bpb": round(msk_bpb, 5), "mask_gain_mb": round((msk_bpb - qnn_bpb) * scale_mb, 3),
            "giant_ram_mix_bpb": round(mix_bpb, 5), "giant_ram_mix_mb": round(mix_bpb * scale_mb, 3),
            "net_gain_vs_v7_mb": round((mix_bpb - v7_bpb) * scale_mb, 3),
            "giant_ram_solo_bpb": round(ram_bpb, 5), "giant_ram_solo_mb": round(ram_bpb * scale_mb, 3),
            "elapsed_s": round(dt, 1),
        }
        (out_dir / "v8_probe_summary.json").write_text(json.dumps(summary, indent=2))
    finally:
        lib.v8_destroy(handle)


if __name__ == "__main__":
    main()
