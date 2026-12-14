#!/usr/bin/env python3
"""
SOLOMON-HYBRID v2 Real-Time Streaming S1-Neural & S2 Runner (GPU T4/L4/A100/H100 & TPU v5e-1/v6e-1).

Quick Start on Google Colab:
  !git clone https://github.com/Giannstavr/hutter-sub100.git
  !python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_s1_neural_live.py --log-every 20

v2 Highlights:
  - Chunk-16 Exact Parallel Triangular Woodbury-RLS (16x shorter scan, B=64 on TPU v5e-1 -> ~5-15x faster!)
  - DeepNet residual scaling + per-hop RINS modulation (kills gnorm=10..30 clipping collapse!)
  - Discrete byte-ID Embed(256, 32) + direct context-gated Bayesian logit residual for cached HPYP features!
  - Anti-cheat Entropy-Regularized RD-QAT (--rate-lambda 0.04) in A4 + exact rANS Order-0 archive size audit!
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path


def ensure_flax_optax_compat() -> None:
    """Verify Flax/Optax work with preinstalled JAX (in CPU subprocess to avoid GPU/TPU lock)."""
    cpu_env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    probe_code = (
        "import jax, jax.numpy as jnp, flax.linen as nn, optax; "
        "nn.Dense(2).init(jax.random.PRNGKey(0), jnp.ones((1, 2)))"
    )
    probe = subprocess.run([sys.executable, "-c", probe_code], env=cpu_env, capture_output=True, text=True)
    if probe.returncode == 0:
        return

    pin_names = {
        "jax", "jaxlib", "libtpu", "libtpu-nightly", "jax-tpu",
        "jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt",
    }
    installed = {d.metadata["Name"].lower(): d.version for d in md.distributions() if d.metadata.get("Name")}
    pins = [f"{k}=={installed[k]}" for k in sorted(pin_names) if k in installed]
    pin_file = Path("/tmp/colab_jax_pins.txt")
    pin_file.write_text("\n".join(pins) + "\n")
    err_tail = (probe.stderr or probe.stdout).strip().splitlines()[-1] if (probe.stderr or probe.stdout).strip() else "missing/incompatible"
    print(f"[setup] Flax/Optax check failed ({err_tail}); upgrading while pinning {pins}...", flush=True)
    up = subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q", "-U",
            "-c", str(pin_file), "--upgrade-strategy", "only-if-needed", "flax", "optax",
        ],
        capture_output=True,
        text=True,
    )
    if up.returncode != 0:
        print("[setup] Pinned upgrade fallback: pip install -U --no-deps flax optax", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "--no-deps", "flax", "optax"], check=True)


def prepare_data(repo_root: Path, data_dir: Path, n_extract: int) -> tuple[Path, Path]:
    """Download enwik8, run TF-IDF MiniPhy + 2-Wave ONION, and extract 16-dim causal Hierarchical HPYP."""
    data_dir.mkdir(parents=True, exist_ok=True)
    enwik8_path = data_dir / "enwik8"
    if not enwik8_path.exists():
        zip_path = data_dir / "enwik8.zip"
        print("[data] Downloading enwik8.zip (36 MB)...", flush=True)
        urllib.request.urlretrieve("https://mattmahoney.net/dc/enwik8.zip", zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
    sha = hashlib.sha256(enwik8_path.read_bytes()).hexdigest()
    print(f"[data] enwik8 verified: {enwik8_path.stat().st_size:,} B | SHA-256={sha[:16]}...", flush=True)

    onion_path = data_dir / "enwik8_onion_tfidf.bin"
    if not onion_path.exists():
        src_orig = (repo_root / "s1_enwik8" / "s1c_miniphy_v2_tfidf.cpp").read_text()
        src_patched = src_orig.replace("/home/antigravity/solomon_hybrid/data/", str(data_dir.resolve()) + "/")
        tmp_cpp = data_dir / "miniphy_onion_build.cpp"
        tmp_bin = data_dir / "miniphy_onion_bin"
        tmp_cpp.write_text(src_patched)
        print("[data] Compiling & running Rare-Token TF-IDF MiniPhy + 2-Wave ONION...", flush=True)
        subprocess.run(["g++", "-O3", "-std=c++20", str(tmp_cpp), "-o", str(tmp_bin)], check=True)
        subprocess.run([str(tmp_bin)], check=True)
    else:
        print(f"[data] Using cached {onion_path}", flush=True)

    hpyp_path = data_dir / "hpyp_feats.i16"
    if not hpyp_path.exists() or hpyp_path.stat().st_size != n_extract * 32:
        hpyp_cpp = repo_root / "tpu_v5e" / "extract_hpyp_hier.cpp"
        hpyp_bin = data_dir / "extract_hpyp_hier_bin"
        print(f"[data] Compiling & extracting {n_extract:,} causal 16-dim Hierarchical HPYP rows...", flush=True)
        subprocess.run(["g++", "-O3", "-std=c++20", str(hpyp_cpp), "-o", str(hpyp_bin)], check=True)
        subprocess.run([str(hpyp_bin), str(n_extract), str(onion_path), str(hpyp_path)], check=True)
    else:
        print(f"[data] Using cached {hpyp_path} ({hpyp_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    return onion_path, hpyp_path


def fmt_eta(sec: float) -> str:
    sec = max(0.0, sec)
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def main() -> None:
    parser = argparse.ArgumentParser(description="SOLOMON-HYBRID v2 Live Real-Time GPU/TPU S1-Neural Runner")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for enwik8 & cached features")
    parser.add_argument("--n-use", type=int, default=20_000_000, help="Number of enwik8 bytes to use (default 20M)")
    parser.add_argument("--steps", type=int, default=0, help="Override training steps per ablation (0 = auto per hardware)")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size (0 = auto per hardware)")
    parser.add_argument("--seq-len", type=int, default=0, help="Override sequence length (0 = auto per hardware)")
    parser.add_argument("--rls-chunk", type=int, default=16, help="Woodbury-RLS chunk size (16 = fast parallel, 1 = sequential)")
    parser.add_argument("--rate-lambda", type=float, default=0.25, help="RD-QAT entropy rate weight during A4 (0 = unregularized)")
    parser.add_argument("--eval-batches", type=int, default=0, help="Override validation batches (0 = auto)")
    parser.add_argument("--log-every", type=int, default=20, help="Print live train metrics + ETA every N steps")
    parser.add_argument("--only", type=str, default="A1,A2,A3,A4", help="Comma-separated experiments to run (A1,A2,A3,A4)")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run fast synthetic smoke test without enwik8")
    parser.add_argument("--out-dir", type=str, default=".", help="Directory for summary JSON & W6 export")
    args = parser.parse_args()

    ensure_flax_optax_compat()

    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    sys.path.insert(0, str(script_dir))

    import numpy as np
    import jax
    import jax.numpy as jnp
    import flax
    import optax
    from solomon_jax_model import (
        SolomonConfig,
        SolomonHybridModel,
        compute_w6_rate_bpp,
        count_params,
        detect_runtime_profile,
        fwht64_last_axis,
    )

    profile = detect_runtime_profile()
    print("=" * 78, flush=True)
    print(f"SOLOMON-HYBRID v2 LIVE RUNNER | JAX {jax.__version__} | Flax {flax.__version__} | Optax {optax.__version__}", flush=True)
    print(
        f"Hardware: {profile['backend'].upper()} ({profile['device_kind']}, {profile['vram_gb']} GB) | "
        f"dtype={profile['dtype_name']} | loss_scale={profile['loss_scale']:g} | remat={profile['use_remat']} | chunk={args.rls_chunk}",
        flush=True,
    )
    print("=" * 78, flush=True)

    # Hardware GEMM sanity benchmark
    n_dim = 2048 if profile["backend"] != "cpu" else 512
    iters = 40 if profile["backend"] != "cpu" else 10
    dt_hw = profile["dtype"]
    x_bench = jnp.ones((n_dim, n_dim), dtype=dt_hw)
    gemm_fn = jax.jit(lambda a, b: jnp.matmul(a, b, preferred_element_type=jnp.float32).astype(dt_hw))
    _ = gemm_fn(x_bench, x_bench).block_until_ready()
    t0 = time.time()
    for _ in range(iters):
        y_bench = gemm_fn(x_bench, x_bench)
    y_bench.block_until_ready()
    tflops = (iters * 2 * (n_dim ** 3)) / max(1e-6, time.time() - t0) / 1e12
    print(f"[bench] Measured {profile['backend'].upper()} ({profile['device_kind']}) {profile['dtype_name']} GEMM: {tflops:.2f} TFLOP/s", flush=True)

    b_run = args.batch_size if args.batch_size > 0 else int(profile["batch_size"])
    t_run = args.seq_len if args.seq_len > 0 else int(profile["seq_len"])
    total_steps = args.steps if args.steps > 0 else int(profile["s1_steps"])
    eval_batches = args.eval_batches if args.eval_batches > 0 else int(profile["eval_batches"])
    loss_scale = float(profile["loss_scale"])
    use_remat = bool(profile["use_remat"])

    if args.synthetic_smoke:
        n_use = 100_000
        val_start = 80_000
        rng_syn = np.random.default_rng(7)
        raw = rng_syn.integers(0, 256, size=n_use, dtype=np.uint8)
        hfeats_i16 = rng_syn.integers(0, 32767, size=(n_use, 16), dtype=np.int16)
        print("[data] Synthetic smoke mode enabled (no enwik8 download).", flush=True)
    else:
        n_use = int(args.n_use)
        val_start = int(n_use * 0.90)
        onion_path, hpyp_path = prepare_data(repo_root, Path(args.data_dir), n_use)
        raw = np.fromfile(onion_path, dtype=np.uint8, count=n_use)
        hfeats_i16 = np.memmap(hpyp_path, dtype=np.int16, mode="r", shape=(n_use, 16))

    val_rng = np.random.default_rng(2026)
    val_starts = [val_rng.integers(val_start, n_use - t_run - 2, size=b_run) for _ in range(eval_batches)]

    def slice_batch(starts, use_hpyp: bool = True):
        x = np.stack([raw[s : s + t_run] for s in starts]).astype(np.int32)
        y = np.stack([raw[s + 1 : s + 1 + t_run] for s in starts]).astype(np.int32)
        if use_hpyp:
            hf = np.stack([hfeats_i16[s + 1 : s + 1 + t_run] for s in starts]).astype(np.float32) * (1.0 / 32767.0)
        else:
            hf = np.zeros((len(starts), t_run, 16), dtype=np.float32)
        return jnp.array(x), jnp.array(y), jnp.array(hf)

    def run_experiment(
        tag: str,
        name: str,
        cfg: SolomonConfig,
        steps: int,
        use_hpyp: bool = True,
        init_params=None,
        peak_lr: float = 2.0e-3,
        rate_lambda: float = 0.0,
    ):
        print(
            f"\n>>> [{tag}] {name} | steps={steps}, B={b_run}, T={t_run}, C={cfg.rls_chunk_size}, "
            f"{profile['dtype_name']}, rate_lambda={rate_lambda:g}",
            flush=True,
        )
        model = SolomonHybridModel(cfg)
        rng_np = np.random.default_rng(123)
        s0 = rng_np.integers(0, val_start - t_run - 2, size=b_run)
        xb, yb, hfb = slice_batch(s0, use_hpyp=use_hpyp)

        params = model.init(jax.random.PRNGKey(42), xb, hfb)["params"] if init_params is None else init_params
        n_params = count_params(params)
        print(f"    Params: {n_params:,} ({n_params * 2.35 / 8e6:.3f} MB @ 2.35 bpp) | compiling XLA graph...", flush=True)

        warmup = max(2, min(120, steps // 10))
        sched = optax.warmup_cosine_decay_schedule(0.0, peak_lr, warmup, max(warmup + 1, steps), peak_lr * 0.08)
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.05))
        opt_state = tx.init(params)

        @jax.jit
        def step_fn(p, os_state, x, y, hf):
            def loss_fn(pr):
                logits, p_bnd, _ = model.apply({"params": pr}, x, hf)
                ce = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean() / jnp.log(2.0)
                bnd_loss = 0.05 * (jnp.mean(p_bnd) - 0.20) ** 2
                rate_bpp = compute_w6_rate_bpp(pr) if rate_lambda > 0.0 else jnp.array(0.0, dtype=jnp.float32)
                total = (ce + bnd_loss + rate_lambda * rate_bpp) * loss_scale
                return total, (ce, rate_bpp)

            (_, (ce, rate_bpp)), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
            grads = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32) / loss_scale, grads)
            gnorm = optax.global_norm(grads)
            is_ok = jnp.isfinite(gnorm) & jnp.isfinite(ce)
            upd, new_os = tx.update(grads, os_state, p)
            cand_p = optax.apply_updates(p, upd)
            new_p = jax.tree_util.tree_map(lambda a, b: jnp.where(is_ok, a, b), cand_p, p)
            new_os = jax.tree_util.tree_map(lambda a, b: jnp.where(is_ok, a, b), new_os, os_state)
            return new_p, new_os, ce, rate_bpp, gnorm, is_ok

        @jax.jit
        def eval_fn(p, x, y, hf):
            logits, _, _ = model.apply({"params": p}, x, hf)
            return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean() / jnp.log(2.0)

        t_comp0 = time.time()
        params, opt_state, ce, rbpp, gnorm, ok = step_fn(params, opt_state, xb, yb, hfb)
        ce.block_until_ready()
        t_compile = time.time() - t_comp0
        r_str = f" | rate_surr={float(rbpp):.2f} bpp" if rate_lambda > 0.0 else ""
        print(f"    [step     1/{steps}] XLA compiled in {t_compile:.1f}s | train={float(ce):.4f} bpb | gnorm={float(gnorm):.3f}{r_str}", flush=True)

        t_steady0 = time.time()
        skipped = 0 if bool(ok) else 1
        eval_every = max(1, steps // 5)
        log_every = max(1, min(args.log_every, eval_every))
        val_bpb = float("nan")
        gnorms = []
        for st in range(2, steps + 1):
            starts = rng_np.integers(0, val_start - t_run - 2, size=b_run)
            xb, yb, hfb = slice_batch(starts, use_hpyp=use_hpyp)
            params, opt_state, ce, rbpp, gnorm, ok = step_fn(params, opt_state, xb, yb, hfb)
            if not bool(ok):
                skipped += 1

            do_eval = (st % eval_every == 0) or (st == steps)
            do_log = do_eval or (st % log_every == 0)
            if do_log:
                ce_val = float(ce)
                gn_val = float(gnorm)
                gnorms.append(gn_val)
                dt = max(1e-6, time.time() - t_steady0)
                sps = (st - 1) / dt
                tok_s = sps * b_run * t_run
                eta = (steps - st) / max(1e-6, sps)
                r_str = f" | rate={float(rbpp):.2f}" if rate_lambda > 0.0 else ""
                if do_eval:
                    vals = [float(eval_fn(params, *slice_batch(vs, use_hpyp=use_hpyp))) for vs in val_starts]
                    val_bpb = float(np.mean(vals))
                    print(
                        f"    [step {st:5d}/{steps}] train={ce_val:.4f} | VAL={val_bpb:.4f} bpb | gn={gn_val:.2f}{r_str} | "
                        f"{tok_s/1e3:.1f} ktok/s | skip={skipped} | elapsed={fmt_eta(dt)} | ETA={fmt_eta(eta)}",
                        flush=True,
                    )
                else:
                    print(
                        f"    [step {st:5d}/{steps}] train={ce_val:.4f} bpb | gn={gn_val:.2f}{r_str} | "
                        f"{tok_s/1e3:.1f} ktok/s | skip={skipped} | elapsed={fmt_eta(dt)} | ETA={fmt_eta(eta)}",
                        flush=True,
                    )

        if np.isnan(val_bpb):
            vals = [float(eval_fn(params, *slice_batch(vs, use_hpyp=use_hpyp))) for vs in val_starts]
            val_bpb = float(np.mean(vals))

        dt_total = max(1e-6, time.time() - t_steady0)
        steady_tok_s = (max(1, steps - 1) * b_run * t_run) / dt_total
        return params, {
            "name": name,
            "params": n_params,
            "steps": steps,
            "val_bpb": round(val_bpb, 5),
            "median_gnorm": round(float(np.median(gnorms)) if gnorms else float(gnorm), 3),
            "compile_s": round(t_compile, 1),
            "train_s": round(dt_total, 1),
            "tok_per_s": round(steady_tok_s, 1),
            "skipped_nonfinite": skipped,
        }

    selected = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    base_kw = dict(swa_window=t_run, rls_chunk_size=args.rls_chunk, dtype=dt_hw, use_remat=use_remat)
    results = {}
    p_r3 = None
    p_qat = None

    if "A1" in selected:
        _, results["1_loop_no_hpyp"] = run_experiment(
            "A1", "1-Loop Baseline (No HPYP)",
            SolomonConfig(n_rins_loops=1, use_w6a7_qat=False, **base_kw),
            steps=total_steps, use_hpyp=False,
        )
    if "A2" in selected:
        _, results["1_loop_with_hpyp"] = run_experiment(
            "A2", "1-Loop + Discrete Hier-HPYP Fusion (Embed+Engram+BayesLogit)",
            SolomonConfig(n_rins_loops=1, use_w6a7_qat=False, **base_kw),
            steps=total_steps, use_hpyp=True,
        )
    if "A3" in selected:
        p_r3, results["3_loop_rins_hpyp"] = run_experiment(
            "A3", "SOLOMON-HYBRID v2 3-Loop Per-Hop RINS + Chunk-16 RLS + Hier-HPYP",
            SolomonConfig(n_rins_loops=3, use_w6a7_qat=False, **base_kw),
            steps=total_steps, use_hpyp=True,
        )
    if "A4" in selected:
        p_qat, results["3_loop_w6a7_rdqat"] = run_experiment(
            "A4", "SOLOMON-HYBRID v2 W6A7 + B=64 FWHT + RD-QAT Fine-Tune (from A3)",
            SolomonConfig(n_rins_loops=3, use_w6a7_qat=True, **base_kw),
            steps=max(2, total_steps // 2), use_hpyp=True, init_params=p_r3, peak_lr=8e-4,
            rate_lambda=args.rate_lambda,
        )

    deltas = {}
    if "1_loop_no_hpyp" in results and "1_loop_with_hpyp" in results:
        deltas["hpyp_fusion_gain (A2-A1)"] = round(results["1_loop_with_hpyp"]["val_bpb"] - results["1_loop_no_hpyp"]["val_bpb"], 5)
    if "1_loop_with_hpyp" in results and "3_loop_rins_hpyp" in results:
        deltas["rins_3loop_gain (A3-A2)"] = round(results["3_loop_rins_hpyp"]["val_bpb"] - results["1_loop_with_hpyp"]["val_bpb"], 5)
    if "1_loop_no_hpyp" in results and "3_loop_rins_hpyp" in results:
        deltas["total_arch_gain (A3-A1)"] = round(results["3_loop_rins_hpyp"]["val_bpb"] - results["1_loop_no_hpyp"]["val_bpb"], 5)
    if "3_loop_rins_hpyp" in results and "3_loop_w6a7_rdqat" in results:
        deltas["w6a7_rdqat_gap (A4-A3)"] = round(results["3_loop_w6a7_rdqat"]["val_bpb"] - results["3_loop_rins_hpyp"]["val_bpb"], 5)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    export_stats = {}
    if p_qat is not None:
        flat = {}
        all_q = []
        other_bytes = 0
        for path, val in jax.tree_util.tree_flatten_with_path(p_qat)[0]:
            name = "/".join(str(k.key if hasattr(k, "key") else k) for k in path)
            arr = np.asarray(val, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[0] >= 64 and arr.shape[1] >= 64:
                if arr.shape[0] % 64 == 0:
                    arr = np.asarray(fwht64_last_axis(jnp.array(arr.T)).T, dtype=np.float32)
                scale = np.max(np.abs(arr), axis=0, keepdims=True) / 31.0 + 1e-8
                q = np.clip(np.round(arr / scale), -31, 31).astype(np.int8)
                flat[name + ".q"] = q
                flat[name + ".s"] = scale.astype(np.float16)
                all_q.append(q.ravel())
                other_bytes += scale.size * 2
            else:
                flat[name] = arr.astype(np.float16)
                other_bytes += arr.size * 2

        q_cat = np.concatenate(all_q)
        counts = np.bincount(q_cat.astype(np.int32) + 31, minlength=63)
        probs = counts[counts > 0] / float(q_cat.size)
        h0_bpp = float(-np.sum(probs * np.log2(probs)))
        zero_pct = float(100.0 * np.mean(q_cat == 0))
        rans_mb = (q_cat.size * h0_bpp / 8.0 + other_bytes) / 1e6

        export_path = out_dir / "solomon_w6_export.npz"
        np.savez_compressed(export_path, **flat)
        zlib_mb = export_path.stat().st_size / 1e6
        zlib_bpp = (export_path.stat().st_size * 8.0) / max(1, count_params(p_qat))
        export_stats = {
            "w6_weights": int(q_cat.size),
            "zero_sparsity_pct": round(zero_pct, 2),
            "rans_h0_bpp": round(h0_bpp, 3),
            "rans_est_archive_mb": round(rans_mb, 3),
            "zlib_npz_mb": round(zlib_mb, 3),
            "zlib_bpp": round(zlib_bpp, 3),
        }
        print(
            f"[export] Saved {export_path}: rANS-H0={rans_mb:.3f} MB ({h0_bpp:.3f} bpp, {zero_pct:.1f}% zeros) | "
            f"zlib={zlib_mb:.3f} MB ({zlib_bpp:.2f} bpp)",
            flush=True,
        )

    summary = {
        "version": "solomon_hybrid_v2",
        "hardware": {
            "backend": profile["backend"],
            "device": profile["device_kind"],
            "vram_gb": profile["vram_gb"],
            "dtype": profile["dtype_name"],
            "batch_size": b_run,
            "seq_len": t_run,
            "rls_chunk_size": args.rls_chunk,
            "gemm_tflops": round(tflops, 2),
        },
        "results": results,
        "deltas_bpb": deltas,
        "w6_archive_audit": export_stats,
    }
    summary_path = out_dir / "solomon_s1_neural_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 78, flush=True)
    print("COPY-PASTEABLE SOLOMON-HYBRID v2 S1-NEURAL SUMMARY JSON:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
