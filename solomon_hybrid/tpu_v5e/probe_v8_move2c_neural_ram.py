#!/usr/bin/env python3
"""
SOLOMON-HYBRID v8 (Move 2C): Zero-Retrain Neural-RAM Probe on Saved v7.1 / v7.2 Checkpoints
=============================================================================================
Empirically measures BOTH 0-byte-archive-cost Bitter-Lesson neural-RAM engines on real enwik9:
  1. Online Dual-Timescale Sparse ReLU^2 MLP Fast-Weights (`fw_dW`, Top-64 neurons, last 2 MLPs,
     ~12.6 MB/stream RAM, 0 B archive tax, exact Bayesian responsibility r_nn gradient!)
  2. Dual-Layer Neural Semantic Cache (`kNN-LM`: `sem_last` on L6 + `sem_mid` on L3, 12 hybrid
     SimHash tables, 96-bit popcnt sketch, exact INT4 cosine re-ranking, G=4 Followers,
     64-bucket online simplex mixer -> exact sum_{v=0}^{8191} P(v) == 1.000000000000!)
  3. Joint (`fw_dW` + Dual-Layer `kNN-LM`) + standalone ablations (`sem_last` only, `fw_dW` only).

100% STRICTLY CAUSAL (verified before running via formal C++ & JAX causality + 8192-way Kraft proofs!).
"""
import argparse
import ctypes
import json
import math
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


def compile_v8c_so(work_dir: Path) -> Path:
    src = SCRIPT_DIR / "neural_ram_v8.cpp"
    so_path = work_dir / "libneural_ram_v8.so"
    need = (not so_path.exists()) or (src.stat().st_mtime > so_path.stat().st_mtime)
    if need:
        cmd = ["g++", "-O3", "-march=native", "-std=c++20", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(so_path)]
        print(f"[v8c-so] Compiling {so_path.name} with OpenMP...", flush=True)
        subprocess.run(cmd, check=True)
    return so_path


def load_v8c_lib(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)

    lib.v8c_self_test.argtypes = [f64_p]
    lib.v8c_self_test.restype = ctypes.c_int
    lib.v8c_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.v8c_create.restype = ctypes.c_void_p
    lib.v8c_destroy.argtypes = [ctypes.c_void_p]
    lib.v8c_destroy.restype = None
    lib.v8c_reset_scores.argtypes = [ctypes.c_void_p]
    lib.v8c_reset_scores.restype = None
    lib.v8c_process_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u16_p, u16_p, u8_p,
        f32_p, f32_p, u16_p,
        f32_p, f32_p, u16_p,
        u16_p, u16_p,
    ]
    lib.v8c_process_chunk.restype = None
    lib.v8c_get_stats.argtypes = [ctypes.c_void_p, f64_p]
    lib.v8c_get_stats.restype = None
    return lib


def build_tok_byte_lens(merges_path: Path) -> "np.ndarray":
    import numpy as np

    raw = merges_path.read_bytes()
    n_m = int(np.frombuffer(raw[:2], dtype=np.uint16)[0])
    V = 256 + n_m
    lens = np.ones(V, dtype=np.int32)
    off = 2
    if V <= 4096:
        for i in range(n_m):
            b0, b1, b2 = raw[off], raw[off + 1], raw[off + 2]
            off += 3
            a = b0 | ((b1 & 0x0F) << 8)
            b = ((b1 >> 4) & 0x0F) | (b2 << 4)
            lens[256 + i] = lens[a] + lens[b]
    else:
        pairs = np.frombuffer(raw[2 : 2 + 4 * n_m], dtype=np.uint16).reshape(n_m, 2)
        for i in range(n_m):
            lens[256 + i] = lens[int(pairs[i, 0])] + lens[int(pairs[i, 1])]
    return np.clip(lens, 1, 255).astype(np.uint8)


def make_ortho_proj(d_in: int, d_out: int, seed: int) -> "np.ndarray":
    import numpy as np

    rng = np.random.default_rng(seed)
    m = rng.standard_normal((d_in, d_out), dtype=np.float32)
    q, _ = np.linalg.qr(m)
    return q[:, :d_out].astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="SOLOMON-HYBRID v8 Move-2C Neural-RAM (kNN-LM + Sparse ReLU^2 Fast-Weights) Probe")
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
    ap.add_argument("--out-dir", type=str, default="v8_move2c_out")
    ap.add_argument("--eval-streams", type=int, default=8, help="Parallel contiguous streams (default 8)")
    ap.add_argument("--warmup-mb", type=float, default=20.0, help="Causal warmup MB PER STREAM (default 20 MB/stream)")
    ap.add_argument("--max-mb", type=float, default=25.0, help="Total raw MB scored across all streams (default 25 MB)")
    ap.add_argument("--chunk-wins", type=int, default=8, help="Windows per fused TPU+OpenMP pipeline chunk (default 8)")
    ap.add_argument("--n-log-last", type=int, default=22, help="sem_last ring size log2 per stream (22=4.19M entries, ~419 MB)")
    ap.add_argument("--n-log-mid", type=int, default=21, help="sem_mid ring size log2 per stream (21=2.10M entries, ~270 MB)")
    ap.add_argument("--min-gap", type=int, default=64, help="Min token gap for kNN-LM neighbors (default 64)")
    ap.add_argument("--fw-k-blk", type=int, default=8, help="Fast-weight causal chunk lag in tokens (default 8 = ~28 B)")
    ap.add_argument("--fw-topk", type=int, default=64, help="Sparse active ReLU^2 neurons per MLP layer (default 64)")
    ap.add_argument("--fw-eta-fast", type=float, default=0.06, help="Fast-timescale sparse MLP fast-weight step size")
    ap.add_argument("--fw-eta-slow", type=float, default=0.012, help="Slow-timescale sparse MLP fast-weight step size")
    args = ap.parse_args()

    import numpy as np
    import jax
    import jax.numpy as jnp

    from solomon_v7_turbo import (
        SolomonV7Config,
        SolomonV7TurboModel,
        detect_runtime_profile,
        init_stream_state,
        count_params,
    )
    from run_v7_enwik9 import prepare_v7_data, load_params_ckpt

    def slice_multi_window_host(tok_arr, hf_arr, starts, t_len: int, kw: int):
        b_sz = len(starts)
        xs = np.empty((kw, b_sz, t_len), dtype=np.uint16)
        ys = np.empty((kw, b_sz, t_len), dtype=np.uint16)
        hfs = np.empty((kw, b_sz, t_len, 8), dtype=np.uint16)
        for b in range(b_sz):
            s0 = int(starts[b])
            for k in range(kw):
                s = s0 + k * t_len
                xs[k, b] = tok_arr[s : s + t_len]
                ys[k, b] = tok_arr[s + 1 : s + t_len + 1]
                hfs[k, b] = hf_arr[s + 1 : s + t_len + 1]
        return xs, ys, hfs

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = compile_v8c_so(out_dir)
    lib = load_v8c_lib(so_path)

    # Mandatory formal C++ self-test (FWHT-128 + Exhaustive 8192-way Kraft sum-to-1 + Semantic Recall)
    st_res = np.zeros(4, dtype=np.float64)
    ok = int(lib.v8c_self_test(st_res.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
    print(
        f"[v8c-selftest] FWHT128_err={st_res[0]:.2e} | Kraft8192_err={st_res[1]:.2e} | "
        f"NoisyRecall@1={100.0*st_res[2]:.1f}% | FutureLeak={st_res[3]:.1e} -> {'PASS!' if ok else 'FAIL!'}",
        flush=True,
    )
    assert ok == 1, "FATAL: C++ Move 2C self-test failed!"

    profile = detect_runtime_profile()
    dt_c = jnp.bfloat16 if profile["dtype_name"] == "bfloat16" else jnp.float16

    tok_path, hf_path, merges_path, raw_bytes_total = prepare_v7_data(
        SCRIPT_DIR, Path(args.data_dir), args.dataset, args.vocab
    )
    n_tok = int(tok_path.stat().st_size // 2)
    tok_np = np.memmap(tok_path, dtype=np.uint16, mode="r", shape=(n_tok,))
    hf_np = np.memmap(hf_path, dtype=np.uint16, mode="r", shape=(n_tok, 8))
    bytes_per_tok = float(raw_bytes_total) / float(n_tok)
    tok_blen_lut = build_tok_byte_lens(merges_path)

    # Detect Hadamard-basis metadata on saved checkpoint
    r_path = Path(args.resume_ckpt)
    meta_path = r_path.with_suffix(".meta.json")
    had_basis = False
    if meta_path.exists():
        try:
            had_basis = bool(json.loads(meta_path.read_text()).get("weights_in_hadamard_basis", False))
        except Exception:
            had_basis = False
    elif "qat" in r_path.name.lower() and "v72" in r_path.name.lower():
        had_basis = True

    pat = (
        ("swa", "swa", "gla", "swa", "swa", "swa") if (args.layers == 6 and args.use_gla)
        else ("swa", "swa", "swa", "gla", "swa", "swa", "swa", "swa") if (args.layers == 8 and args.use_gla)
        else tuple(["swa"] * args.layers)
    )
    win_pat = (
        tuple([256 if (i % 2 == 0 and i < args.layers - 2) else args.seq_len for i in range(args.layers)])
        if args.mixed_window
        else ()
    )
    use_qat = (args.quant_w_bits > 0)
    cfg = SolomonV7Config(
        vocab_size=args.vocab,
        d_model=args.d_model,
        d_mlp=args.d_mlp,
        n_heads=max(1, args.d_model // 128),
        d_head=128,
        layer_pattern=pat,
        swa_window_pattern=win_pat,
        swa_window=args.seq_len,
        swa_cache_len=args.swa_cache_len,
        use_fwht=(not args.no_fwht),
        weights_in_hadamard_basis=had_basis,
        quant_w_bits=args.quant_w_bits,
        quant_act_bits=args.quant_act_bits,
        quant_kv_bits=args.quant_kv_bits,
        learn_w_step=use_qat,
        use_remat=False,
        use_swa_remat=False,
        attn_impl="auto",
        splash_block_size=args.splash_block,
        splash_bkv_compute=args.splash_bkv_compute,
        splash_fused_bwd=True,
        ce_chunk_tokens=0,
        dtype=dt_c,
    )
    model = SolomonV7TurboModel(cfg)
    t_seq = args.seq_len
    n_streams = args.eval_streams
    rng = jax.random.PRNGKey(0)
    dummy_x = jnp.zeros((1, t_seq), dtype=jnp.int32)
    dummy_hf = jnp.zeros((1, t_seq, 8), dtype=jnp.uint16)
    tmpl = model.init(rng, dummy_x, dummy_hf)["params"]
    params = load_params_ckpt(r_path, tmpl)
    mode_lbl = f"W{args.quant_w_bits}A{args.quant_act_bits}KV{args.quant_kv_bits} (had={had_basis})" if use_qat else f"BF16_MAIN (had={had_basis})"
    print(f"[resume] Loaded {count_params(params):,} params ({mode_lbl}) from {r_path} cleanly!", flush=True)

    # Fixed deterministic orthonormal 512 -> 128 projections for sem_last & sem_mid (0 B archive cost!)
    P_last = jnp.asarray(make_ortho_proj(args.d_model, 128, seed=20261216), dtype=dt_c)
    P_mid = jnp.asarray(make_ortho_proj(args.d_model, 128, seed=20261217), dtype=dt_c)

    # Partition corpus into S disjoint contiguous streams
    stream_len = (n_tok - 2) // n_streams
    warmup_toks = int(round((args.warmup_mb * 1e6) / bytes_per_tok))
    warmup_win = max(1, warmup_toks // t_seq)
    score_toks_per_stream = int(round((args.max_mb * 1e6) / (n_streams * bytes_per_tok)))
    score_win = max(1, score_toks_per_stream // t_seq)
    max_win = (stream_len - t_seq) // t_seq
    if warmup_win + score_win > max_win:
        warmup_win = min(warmup_win, max(1, max_win // 2))
        score_win = max(1, max_win - warmup_win)
    # Snap to chunk_wins multiples so XLA compiles fwd_chunk_tpu ONCE (zero tail recompile!)
    cw = max(1, min(args.chunk_wins, warmup_win, score_win))
    args.chunk_wins = cw
    warmup_win = max(cw, (warmup_win // cw) * cw)
    score_win = max(cw, (score_win // cw) * cw)
    if warmup_win + score_win > max_win:
        score_win = max(cw, ((max_win - warmup_win) // cw) * cw)

    stream_bases = np.asarray([s * stream_len + t_seq for s in range(n_streams)], dtype=np.int32)
    total_win = warmup_win + score_win

    print("=" * 112, flush=True)
    print(f"SOLOMON-HYBRID v8 (MOVE 2C) NEURAL-RAM PROBE | {args.dataset.upper()} | {mode_lbl}", flush=True)
    print(
        f"Hardware: {profile['backend']} ({profile['device_kind']}) | V={args.vocab} | S={n_streams} streams | "
        f"fw_dW(2L Top-{args.fw_topk}, k_blk={args.fw_k_blk}, eta={args.fw_eta_fast}/{args.fw_eta_slow}) + "
        f"Dual-kNN(2^{args.n_log_last}/2^{args.n_log_mid}, gap={args.min_gap})",
        flush=True,
    )
    print(
        f"Schedule: Warmup={warmup_win} win/str (~{warmup_win*t_seq*bytes_per_tok/1e6:.1f} MB/str = {n_streams*warmup_win*t_seq*bytes_per_tok/1e6:.1f} MB tot) -> "
        f"Score={score_win} win/str ({n_streams*score_win*t_seq*bytes_per_tok/1e6:.1f} raw MB across all {n_streams} streams)",
        flush=True,
    )
    print("=" * 112, flush=True)

    # Dual-Timescale Sparse ReLU^2 MLP Fast-Weights state (0 B archive tax, ~12.6 MB/stream!)
    n_fw_layers = min(2, args.layers)
    D_mlp = args.d_mlp
    D = args.d_model
    V = args.vocab
    k_blk = args.fw_k_blk
    assert t_seq % k_blk == 0, f"seq_len {t_seq} must be divisible by fw_k_blk {k_blk}"
    n_fw_chunks = t_seq // k_blk
    fw_topk = min(args.fw_topk, D_mlp)
    gamma_fast = float(0.9992 ** k_blk)
    gamma_slow = float(0.99996 ** k_blk)
    v_decay = float(0.998 ** k_blk)
    eta_fast = float(args.fw_eta_fast)
    eta_slow = float(args.fw_eta_slow)

    def init_fw_state():
        return (
            jnp.zeros((n_streams, n_fw_layers, D_mlp, D), dtype=jnp.float32),  # fw_fast
            jnp.zeros((n_streams, n_fw_layers, D_mlp, D), dtype=jnp.float32),  # fw_slow
            jnp.ones((n_streams, n_fw_layers, D_mlp), dtype=jnp.float32),      # v_ema
        )

    def run_fw_on_window(fw_state, h_for_head, mlp_acts, tok_w_q, lm_bias, mix_aux, y_win):
        """100% STRICTLY CAUSAL dual-timescale Top-K ReLU^2 MLP fast-weight scan over one [S, T] window."""
        w_nn, ids5, alpha_q = mix_aux
        # Keep exact Top-K active ReLU^2 neurons per token & layer (matches 1-core CPU sparse loop!)
        if fw_topk < D_mlp:
            top_vals, _ = jax.lax.top_k(mlp_acts.astype(jnp.float32), fw_topk)
            thr = top_vals[..., -1:]
            a_sp = jnp.where((mlp_acts.astype(jnp.float32) >= thr) & (mlp_acts.astype(jnp.float32) > 0.0),
                             mlp_acts.astype(jnp.float32), 0.0)
        else:
            a_sp = mlp_acts.astype(jnp.float32)

        # Reshape into [n_fw_chunks, S, k_blk, ...]
        a_ch = a_sp.reshape(n_streams, n_fw_chunks, k_blk, n_fw_layers, D_mlp).swapaxes(0, 1)
        h_ch = h_for_head.reshape(n_streams, n_fw_chunks, k_blk, D).swapaxes(0, 1)
        wnn_ch = w_nn.reshape(n_streams, n_fw_chunks, k_blk).swapaxes(0, 1)
        ids_ch = ids5.reshape(n_streams, n_fw_chunks, k_blk, 5).swapaxes(0, 1)
        aq_ch = alpha_q.reshape(n_streams, n_fw_chunks, k_blk, 5).swapaxes(0, 1)
        y_ch = y_win.reshape(n_streams, n_fw_chunks, k_blk).swapaxes(0, 1)

        s_idx = jnp.arange(n_streams, dtype=jnp.int32)[:, None]
        k_idx = jnp.arange(k_blk, dtype=jnp.int32)[None, :]
        s_idx5 = s_idx[:, :, None]
        k_idx5 = k_idx[:, :, None]
        inv_sqrt_nl = 1.0 / math.sqrt(float(n_fw_layers))

        def _fw_step(carry, inp):
            fw_f, fw_s, v_ema = carry
            a_c, h_c, wnn_c, id_c, aq_c, y_c = inp

            # Scale-free per-neuron RMS + unit L2 sparse key (strictly causal: uses past v_ema only!)
            inv_rms = jax.lax.rsqrt(v_ema[:, None, :, :] + 1e-4)  # [S, 1, L, M]
            a_n = a_c * inv_rms
            a_norm = jax.lax.rsqrt(jnp.sum(a_n * a_n, axis=-1, keepdims=True) + 1e-6)
            a_tilde = (a_n * a_norm * inv_sqrt_nl).astype(dt_c)  # [S, k_blk, L, M]

            # 1. STRICTLY CAUSAL PREDICTION (before seeing y_c!)
            fw_tot = (fw_f + fw_s).astype(dt_c)  # [S, L, M, D]
            delta_h = jnp.einsum("sklm,slmd->skd", a_tilde, fw_tot, preferred_element_type=jnp.float32)
            delta_h = 4.0 * jnp.tanh(delta_h * 0.25)
            h_eff = (h_c.astype(jnp.float32) + delta_h).astype(dt_c)
            lg = jnp.matmul(h_eff, tok_w_q, preferred_element_type=jnp.float32) + lm_bias[None, None, :]

            p_nn = jax.nn.softmax(lg, axis=-1)
            p_mix = p_nn * wnn_c[..., None]
            p_mix = p_mix.at[s_idx5, k_idx5, id_c].add(aq_c)

            p_fw_y = jnp.maximum(p_mix[s_idx, k_idx, y_c], 1e-30)
            p_fw_top1 = jnp.max(p_mix, axis=-1)
            fw_top1_id = jnp.argmax(p_mix, axis=-1).astype(jnp.uint16)

            # 2. EXACT BAYESIAN-RESPONSIBILITY GRADIENT UPDATE (strictly AFTER scoring y_c!)
            p_nn_y = p_nn[s_idx, k_idx, y_c]
            r_nn = jnp.clip((wnn_c * p_nn_y) / jnp.maximum(p_fw_y, 1e-12), 0.0, 1.0)
            g_lg = p_nn.at[s_idx, k_idx, y_c].add(-1.0) * r_nn[..., None]  # [S, k_blk, V]
            g_h = jnp.matmul(g_lg.astype(dt_c), tok_w_q.T, preferred_element_type=jnp.float32)  # [S, k_blk, D]
            # Per-token gradient norm clip for absolute stability
            gn = jnp.sqrt(jnp.sum(g_h * g_h, axis=-1, keepdims=True) + 1e-8)
            g_h = g_h * jnp.minimum(1.0, 4.0 / gn)

            dG = jnp.einsum("sklm,skd->slmd", a_tilde.astype(jnp.float32), g_h, preferred_element_type=jnp.float32)
            fw_f_new = gamma_fast * fw_f - eta_fast * dG
            fw_s_new = gamma_slow * fw_s - eta_slow * dG
            v_new = v_decay * v_ema + (1.0 - v_decay) * jnp.mean(a_c * a_c, axis=1)
            return (fw_f_new, fw_s_new, v_new), (p_fw_y, p_fw_top1, fw_top1_id)

        fw_out_state, (p_fw_y_c, p_fw_t1_c, fw_id_c) = jax.lax.scan(
            _fw_step, fw_state, (a_ch, h_ch, wnn_ch, ids_ch, aq_ch, y_ch)
        )
        p_fw_y = p_fw_y_c.swapaxes(0, 1).reshape(n_streams, t_seq)
        p_fw_t1 = p_fw_t1_c.swapaxes(0, 1).reshape(n_streams, t_seq)
        fw_id = fw_id_c.swapaxes(0, 1).reshape(n_streams, t_seq)
        return fw_out_state, p_fw_y, p_fw_t1, fw_id

    @jax.jit
    def fwd_chunk_tpu(p_in, st_in, fw_in, xs_k, ys_k, hfs_k):
        """Fused K-window streaming TPU pass: Static P_mix + Causal fw_dW + 128-dim BF16 keys."""
        s_idx = jnp.arange(n_streams, dtype=jnp.int32)[:, None]
        t_idx = jnp.arange(t_seq, dtype=jnp.int32)[None, :]
        s_idx5 = s_idx[:, :, None]
        t_idx5 = t_idx[:, :, None]

        def _win_step(carry, inp):
            st_c, fw_c = carry
            xw, yw, hfw = inp
            logits_nn, h_for_head, h_final, h_mid, mlp_acts, tok_w_q, lm_bias, mix_aux, st_n = model.apply(
                {"params": p_in}, xw, hfw, stream_state=st_c, return_state=True, return_move2c=True
            )
            w_nn, ids5, alpha_q = mix_aux
            p_stat = jax.nn.softmax(logits_nn, axis=-1) * w_nn[..., None]
            p_stat = p_stat.at[s_idx5, t_idx5, ids5].add(alpha_q)
            p_stat_y = jnp.maximum(p_stat[s_idx, t_idx, yw], 1e-30).astype(jnp.float32)
            p_stat_t1 = jnp.max(p_stat, axis=-1).astype(jnp.float32)
            stat_t1_id = jnp.argmax(p_stat, axis=-1).astype(jnp.uint16)

            fw_n, p_fw_y, p_fw_t1, fw_t1_id = run_fw_on_window(
                fw_c, h_for_head, mlp_acts, tok_w_q, lm_bias, mix_aux, yw
            )

            z_last = jax.lax.bitcast_convert_type(
                jnp.matmul(h_final, P_last, preferred_element_type=jnp.float32).astype(jnp.bfloat16), jnp.uint16
            )
            z_mid = jax.lax.bitcast_convert_type(
                jnp.matmul(h_mid, P_mid, preferred_element_type=jnp.float32).astype(jnp.bfloat16), jnp.uint16
            )
            return (st_n, fw_n), (p_stat_y, p_stat_t1, stat_t1_id, p_fw_y.astype(jnp.float32), p_fw_t1.astype(jnp.float32), fw_t1_id, z_last, z_mid)

        (st_out, fw_out), outs = jax.lax.scan(_win_step, (st_in, fw_in), (xs_k, ys_k, hfs_k))
        # Transpose [K, S, T, ...] -> [S, K*T, ...]
        p_sy, p_st1, s_id, p_fy, p_ft1, f_id, zl, zm = outs
        K_w = xs_k.shape[0]
        KT = K_w * t_seq
        return (
            st_out,
            fw_out,
            p_sy.swapaxes(0, 1).reshape(n_streams, KT),
            p_st1.swapaxes(0, 1).reshape(n_streams, KT),
            s_id.swapaxes(0, 1).reshape(n_streams, KT),
            p_fy.swapaxes(0, 1).reshape(n_streams, KT),
            p_ft1.swapaxes(0, 1).reshape(n_streams, KT),
            f_id.swapaxes(0, 1).reshape(n_streams, KT),
            zl.swapaxes(0, 1).reshape(n_streams, KT, 128),
            zm.swapaxes(0, 1).reshape(n_streams, KT, 128),
        )

    # Warm SWA KV cache (1 window before stream_bases -> ZERO cold start!)
    @jax.jit
    def warm_kv_step(p_in, st_in, xw, hfw):
        _, st_n = model.apply({"params": p_in}, xw, hfw, stream_state=st_in, return_state=True)
        return st_n

    # Formal JAX causality check on fw_dW (proves y_c NEVER leaks into p_fw_y of chunk c!)
    @jax.jit
    def check_fw_causality(p_in, st_in, fw_in, xw, yw_a, yw_b, hfw):
        _, h_fh, _, _, ma, twq, lb, maux, _ = model.apply(
            {"params": p_in}, xw, hfw, stream_state=st_in, return_state=True, return_move2c=True
        )
        _, p_a, t1_a, _ = run_fw_on_window(fw_in, h_fh, ma, twq, lb, maux, yw_a)
        _, p_b, t1_b, _ = run_fw_on_window(fw_in, h_fh, ma, twq, lb, maux, yw_b)
        # Chunk 0 (first k_blk tokens) MUST have identical top-1 probabilities regardless of yw_a vs yw_b!
        return jnp.max(jnp.abs(t1_a[:, :k_blk] - t1_b[:, :k_blk]))

    st = init_stream_state(cfg, n_streams)
    fw_st = init_fw_state()
    w0_starts = np.maximum(0, stream_bases - t_seq)
    xw0, _, hfw0 = slice_multi_window_host(tok_np, hf_np, w0_starts, t_seq, 1)
    st = warm_kv_step(params, st, jnp.asarray(xw0[0]), jnp.asarray(hfw0[0]))

    # Run JAX fw_dW causality check on real first window!
    xc0, yc0, hfc0 = slice_multi_window_host(tok_np, hf_np, stream_bases, t_seq, 1)
    yc0_alt = (yc0[0] + 137) % V
    fw_leak = float(check_fw_causality(params, st, fw_st, jnp.asarray(xc0[0]), jnp.asarray(yc0[0]), jnp.asarray(yc0_alt), jnp.asarray(hfc0[0])))
    print(f"[v8c-causality] JAX fw_dW future_leak = {fw_leak:.2e} ({'PASS!' if fw_leak == 0.0 else 'FAIL!'})", flush=True)
    assert fw_leak == 0.0, f"FATAL: fw_dW future leak {fw_leak}!"

    # Allocate C++ Dual-Layer kNN-LM Semantic Cache Engine
    handle = lib.v8c_create(args.vocab, n_streams, args.n_log_last, args.n_log_mid, args.min_gap)
    assert handle, "FATAL: v8c_create failed!"

    def _run_cpp(prev_h, y_h, blen_h, psy_h, pst1_h, sid_h, pfy_h, pft1_h, fid_h, zl_h, zm_h, score_flag):
        KT = y_h.shape[1]
        lib.v8c_process_chunk(
            handle, n_streams, KT, int(score_flag),
            prev_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            y_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            blen_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            psy_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pst1_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sid_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            pfy_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pft1_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            fid_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            zl_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            zm_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )

    stats_buf = np.zeros(14, dtype=np.float64)
    scale_mb = raw_bytes_total / 8e6

    try:
        def run_phase(phase_name: str, win_offset: int, n_wins: int, score_flag: int):
            nonlocal st, fw_st
            t0 = time.time()
            t_first = None
            w_first = 0
            done_w = 0
            chunk_idx = 0
            last_pct = -1
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = None
                while done_w < n_wins:
                    kw = min(args.chunk_wins, n_wins - done_w)
                    starts = stream_bases + (win_offset + done_w) * t_seq
                    xs_h, ys_h, hfs_h = slice_multi_window_host(tok_np, hf_np, starts, t_seq, kw)
                    st, fw_st, p_sy, p_st1, s_id, p_fy, p_ft1, f_id, zl, zm = fwd_chunk_tpu(
                        params, st, fw_st, jnp.asarray(xs_h), jnp.asarray(ys_h), jnp.asarray(hfs_h)
                    )
                    # Convert outputs to contiguous host arrays
                    psy_h = np.ascontiguousarray(jax.device_get(p_sy), dtype=np.float32)
                    pst1_h = np.ascontiguousarray(jax.device_get(p_st1), dtype=np.float32)
                    sid_h = np.ascontiguousarray(jax.device_get(s_id), dtype=np.uint16)
                    pfy_h = np.ascontiguousarray(jax.device_get(p_fy), dtype=np.float32)
                    pft1_h = np.ascontiguousarray(jax.device_get(p_ft1), dtype=np.float32)
                    fid_h = np.ascontiguousarray(jax.device_get(f_id), dtype=np.uint16)
                    zl_h = np.ascontiguousarray(jax.device_get(zl), dtype=np.uint16)
                    zm_h = np.ascontiguousarray(jax.device_get(zm), dtype=np.uint16)
                    prev_h = np.ascontiguousarray(xs_h.swapaxes(0, 1).reshape(n_streams, kw * t_seq), dtype=np.uint16)
                    y_h = np.ascontiguousarray(ys_h.swapaxes(0, 1).reshape(n_streams, kw * t_seq), dtype=np.uint16)
                    blen_h = np.ascontiguousarray(tok_blen_lut[y_h], dtype=np.uint8)

                    if pending is not None:
                        pending.result()
                    pending = pool.submit(
                        _run_cpp, prev_h, y_h, blen_h, psy_h, pst1_h, sid_h, pfy_h, pft1_h, fid_h, zl_h, zm_h, score_flag
                    )
                    done_w += kw
                    chunk_idx += 1
                    if chunk_idx == 1:
                        pending.result()
                        pending = None
                        t_first = time.time()
                        w_first = done_w

                    pct = 100.0 * done_w / n_wins
                    step_pct = 25 if score_flag == 0 else 10
                    pbkt = int(pct // step_pct) * step_pct
                    if chunk_idx == 1 or (pbkt > last_pct and pbkt < 100):
                        if pending is not None:
                            pending.result()
                            pending = None
                        eta = "calibrating..."
                        if chunk_idx > 1 and t_first is not None:
                            rate_w = (done_w - w_first) / max(1e-6, time.time() - t_first)
                            rem = int((n_wins - done_w) / max(1e-6, rate_w))
                            eta = f"{rem//60}m{rem%60:02d}s"
                        lib.v8c_get_stats(handle, stats_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                        if score_flag == 0:
                            mb_w = n_streams * done_w * t_seq * bytes_per_tok / 1e6
                            print(
                                f"    [{phase_name:6s} {pct:5.1f}% | {mb_w:5.1f} MB] "
                                f"stores={int(stats_buf[12]):,} | s1_hit={100*stats_buf[9]:.1f}% | fol={100*stats_buf[10]:.1f}% | ETA={eta}",
                                flush=True,
                            )
                        else:
                            b_sc = max(1.0, stats_buf[7])
                            b_st = stats_buf[0] / b_sc
                            b_sk = stats_buf[2] / b_sc
                            b_fw = stats_buf[3] / b_sc
                            b_fk = stats_buf[4] / b_sc
                            print(
                                f"    [{phase_name:6s} {pct:5.1f}% | {b_sc/1e6:5.1f} MB] "
                                f"Static={b_st:.5f} ({b_st*scale_mb:.2f}M) | +fw={b_fw:.5f} ({(b_fw-b_st)*scale_mb:+.2f}M) | "
                                f"+kNN={b_sk:.5f} ({(b_sk-b_st)*scale_mb:+.2f}M) | +fw+kNN={b_fk:.5f} ({(b_fk-b_st)*scale_mb:+.2f}M!) | "
                                f"hit={100*stats_buf[9]:.0f}% w_knn={100*stats_buf[13]:.1f}% | ETA={eta}",
                                flush=True,
                            )
                        last_pct = max(last_pct, pbkt)
                if pending is not None:
                    pending.result()
            return time.time() - t0

        print(f"\n>>> [PHASE 1: CAUSAL WARMUP] Populating Dual-Layer kNN-LM + fw_dW across {n_streams*warmup_win*t_seq*bytes_per_tok/1e6:.1f} MB...", flush=True)
        dt_warm = run_phase("WARMUP", 0, warmup_win, score_flag=0)
        print(f"    Warmup complete in {dt_warm:.1f}s ({n_streams*warmup_win*t_seq*bytes_per_tok/1e6/max(0.1,dt_warm):.2f} MrawB/s)", flush=True)

        lib.v8c_reset_scores(handle)
        print(f"\n>>> [PHASE 2: STRICTLY CAUSAL SCORING] Scoring {n_streams*score_win*t_seq*bytes_per_tok/1e6:.1f} raw MB across {n_streams} streams...", flush=True)
        dt_sc = run_phase("SCORE", warmup_win, score_win, score_flag=1)

        lib.v8c_get_stats(handle, stats_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        b_sc = max(1.0, stats_buf[7])
        b_st = stats_buf[0] / b_sc
        b_s1 = stats_buf[1] / b_sc
        b_sk = stats_buf[2] / b_sc
        b_fw = stats_buf[3] / b_sc
        b_fk = stats_buf[4] / b_sc
        b_sf = stats_buf[5] / b_sc
        max_kraft = float(stats_buf[8])

        print("\n" + "=" * 112, flush=True)
        print(f"SOLOMON-HYBRID v8 (MOVE 2C: NEURAL-RAM) COMPLETE in {dt_sc:.1f}s ({b_sc/1e6/max(0.1,dt_sc):.2f} MrawB/s) | {mode_lbl}", flush=True)
        print(
            f"  Scored: {int(stats_buf[6]):,} toks = {int(stats_buf[7]):,} raw B | max_kraft_err={max_kraft:.2e} | "
            f"s1_hit={100*stats_buf[9]:.1f}% | fol={100*stats_buf[10]:.1f}% | s2_hit={100*stats_buf[11]:.1f}% | "
            f"stores={int(stats_buf[12]):,} | avg_w_knn={100*stats_buf[13]:.2f}%",
            flush=True,
        )
        print(f"  1. Exact v7 Static (FP32 8192 P_mix)          : {b_st:.5f} bpb  ({b_st*scale_mb:.3f} MB equiv on {args.dataset})", flush=True)
        print(f"  2. + Online Sparse ReLU^2 Fast-Weights (fw_dW): {b_fw:.5f} bpb  ({b_fw*scale_mb:.3f} MB | delta = {(b_fw-b_st)*scale_mb:+.3f} MB | safe-blend={(b_sf-b_st)*scale_mb:+.3f} MB)", flush=True)
        print(f"  3. + Semantic Cache sem_last ONLY (L6 kNN-LM) : {b_s1:.5f} bpb  ({b_s1*scale_mb:.3f} MB | delta = {(b_s1-b_st)*scale_mb:+.3f} MB)", flush=True)
        print(f"  4. + Dual-Layer Semantic Cache (L6+L3 kNN-LM) : {b_sk:.5f} bpb  ({b_sk*scale_mb:.3f} MB | delta = {(b_sk-b_st)*scale_mb:+.3f} MB)", flush=True)
        print(f"  5. + JOINT (fw_dW + Dual-Layer kNN-LM)        : {b_fk:.5f} bpb  ({b_fk*scale_mb:.3f} MB | NET vs v7 = {(b_fk-b_st)*scale_mb:+.3f} MB, 0 B archive tax!!)", flush=True)
        print("=" * 112, flush=True)

        assert max_kraft < 1e-11, f"FATAL: Kraft sum-to-1 error {max_kraft} too large!"

        summary = {
            "mode": mode_lbl, "dataset": args.dataset, "ckpt": args.resume_ckpt,
            "bytes_scored": int(stats_buf[7]), "tokens_scored": int(stats_buf[6]),
            "eval_streams": n_streams, "warmup_mb_per_stream": args.warmup_mb,
            "max_kraft_err": max_kraft, "fw_future_leak": fw_leak,
            "static_bpb": round(b_st, 5), "static_mb": round(b_st * scale_mb, 3),
            "fw_bpb": round(b_fw, 5), "fw_delta_mb": round((b_fw - b_st) * scale_mb, 3),
            "fw_safe_delta_mb": round((b_sf - b_st) * scale_mb, 3),
            "sem_last_bpb": round(b_s1, 5), "sem_last_delta_mb": round((b_s1 - b_st) * scale_mb, 3),
            "dual_knn_bpb": round(b_sk, 5), "dual_knn_delta_mb": round((b_sk - b_st) * scale_mb, 3),
            "joint_bpb": round(b_fk, 5), "joint_net_delta_mb": round((b_fk - b_st) * scale_mb, 3),
            "s1_hit_rate": round(float(stats_buf[9]), 4),
            "s1_fol_rate": round(float(stats_buf[10]), 4),
            "s2_hit_rate": round(float(stats_buf[11]), 4),
            "avg_w_knn": round(float(stats_buf[13]), 4),
            "warmup_s": round(dt_warm, 1), "score_s": round(dt_sc, 1),
        }
        (out_dir / "v8_move2c_summary.json").write_text(json.dumps(summary, indent=2))
    finally:
        lib.v8c_destroy(handle)


if __name__ == "__main__":
    main()
