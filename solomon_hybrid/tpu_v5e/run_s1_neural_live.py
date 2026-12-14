#!/usr/bin/env python3
"""
SOLOMON-HYBRID v4 ("MXU-Pure Rocket") Real-Time Streaming S1-Neural & S2 Runner
(GPU T4/L4/A100/H100 & TPU v5e-1/v6e-1).

Quick Start on Google Colab:
  !git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_s1_neural_live.py

v4 Architecture + Systems Engineering Breakthroughs (Eliminating the 81%-91% Cholesky VPU Stall):
  1. 100% Pure-MXU Chunk-128 GLA-SSD (--rls-mode gla_ssd): ZERO jnp.linalg.cholesky, ZERO triangular_solve!
     4 pure BF16/FP16 -> FP32 MXU matmuls per C=128 chunk (only 4 scan chunks for T=512, exact 128-lane TPU v5e MXU!).
  2. Interleaved (GLA-SSD + SWA) RINS Loop: fixes v2's A3 - A2 = +0.005 bpb pure-RLS finding with true multi-hop
     attention + recurrent memory depth (only 128 KiB INT8 MQA KV cache per SWA layer on CPU!).
  3. On-HBM Resident Dataset + K-Step Fused jax.lax.scan Super-Step (--super-step 40) + Fused Eval + remat=False.
  4. Built-in --bench-only Roofline Mode: compares Woodbury vs GLA-SSD (C=64/128, B=64/96/128) in ~45s!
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


def est_flops_per_token(
    n_params: int,
    n_loops: int,
    t_run: int,
    use_remat: bool,
    rls_mode: str = "gla_ssd",
    rls_chunk: int = 128,
) -> float:
    """Honest forward+backward FLOP/token estimate for interleaved (GLA-SSD + SWA) MFU reporting."""
    rins_pair_params = 2_700_000
    eff_params = n_params + max(0, n_loops - 1) * rins_pair_params
    mult = 8.0 if use_remat else 6.0  # fwd(2) + bwd(4) [+ remat(2)]
    dense_flops = eff_params * mult
    n_swa = 3 + n_loops              # prelude + n_loops*(rins_a1) + 2 coda
    n_rls = 1 + n_loops              # n_loops*(rins_a0) + 1 coda
    attn_mult = 4.0 if use_remat else 3.0
    swa_flops = n_swa * attn_mult * 2.0 * t_run * 320.0
    if rls_mode == "gla_ssd":
        # 4 pure MXU matmuls per chunk: qk + attn@v (4*C*320) + q@M + v^T@k (4*5*64^2)
        rls_flops = n_rls * attn_mult * (4.0 * rls_chunk * 320.0 + 4.0 * 5.0 * 64.0 * 64.0)
    else:
        rls_flops = n_rls * attn_mult * 4.0 * 48.0 * 48.0 * 8.0
    return dense_flops + swa_flops + rls_flops


def main() -> None:
    parser = argparse.ArgumentParser(description="SOLOMON-HYBRID v4 (MXU-Pure Rocket) Live GPU/TPU Runner")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for enwik8 & cached features")
    parser.add_argument("--n-use", type=int, default=20_000_000, help="Number of enwik8 bytes to use (20M cached; 100M for full S2)")
    parser.add_argument("--steps", type=int, default=0, help="Override training steps per ablation (0 = auto)")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size (0 = auto)")
    parser.add_argument("--seq-len", type=int, default=0, help="Override sequence length (0 = auto)")
    parser.add_argument("--rls-mode", type=str, default="gla_ssd", choices=["gla_ssd", "woodbury"], help="Recurrent mixer: gla_ssd (100%% MXU!) or woodbury")
    parser.add_argument("--rls-chunk", type=int, default=0, help="Chunk size (0 = auto [128 for gla_ssd])")
    parser.add_argument("--super-step", type=int, default=0, help="Fused on-device scan steps per host log (0 = auto [40])")
    parser.add_argument("--remat", type=str, default="auto", choices=["auto", "true", "false"], help="Override nn.remat")
    parser.add_argument("--rate-lambda", type=float, default=0.25, help="RD-QAT entropy rate weight during A4")
    parser.add_argument("--eval-batches", type=int, default=0, help="Override validation batches (0 = auto)")
    parser.add_argument("--only", type=str, default="A1,A2,A3,A4", help="Comma-separated experiments (A1,A2,A3,A4)")
    parser.add_argument("--bench-only", action="store_true", help="Run 45s TPU/GPU Roofline MFU sweep across (mode, B, C, remat)")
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
    b_run = args.batch_size if args.batch_size > 0 else int(profile["batch_size"])
    t_run = args.seq_len if args.seq_len > 0 else int(profile["seq_len"])
    rls_chunk = args.rls_chunk if args.rls_chunk > 0 else (int(profile.get("rls_chunk_size", 128)) if args.rls_mode == "gla_ssd" else 16)
    k_super = args.super_step if args.super_step > 0 else int(profile.get("super_step", 40))
    total_steps = args.steps if args.steps > 0 else int(profile["s1_steps"])
    eval_batches = args.eval_batches if args.eval_batches > 0 else int(profile["eval_batches"])
    loss_scale = float(profile["loss_scale"])
    if args.remat == "auto":
        use_remat = bool(profile["use_remat"])
    else:
        use_remat = (args.remat == "true")
    dt_hw = profile["dtype"]

    print("=" * 80, flush=True)
    print(f"SOLOMON-HYBRID v4 MXU-PURE ROCKET | JAX {jax.__version__} | Flax {flax.__version__} | Optax {optax.__version__}", flush=True)
    print(
        f"Hardware: {profile['backend'].upper()} ({profile['device_kind']}, {profile['vram_gb']} GB) | "
        f"mode={args.rls_mode} | dtype={profile['dtype_name']} | B={b_run}, T={t_run}, C={rls_chunk} | remat={use_remat} | super={k_super}",
        flush=True,
    )
    print("=" * 80, flush=True)

    # Hardware GEMM sanity benchmark
    n_dim = 2048 if profile["backend"] != "cpu" else 512
    iters = 40 if profile["backend"] != "cpu" else 10
    x_bench = jnp.ones((n_dim, n_dim), dtype=dt_hw)
    gemm_fn = jax.jit(lambda a, b: jnp.matmul(a, b, preferred_element_type=jnp.float32).astype(dt_hw))
    _ = gemm_fn(x_bench, x_bench).block_until_ready()
    t0 = time.time()
    for _ in range(iters):
        y_bench = gemm_fn(x_bench, x_bench)
    y_bench.block_until_ready()
    gemm_tflops = (iters * 2 * (n_dim ** 3)) / max(1e-6, time.time() - t0) / 1e12
    print(f"[bench] Measured {profile['backend'].upper()} ({profile['device_kind']}) {profile['dtype_name']} GEMM: {gemm_tflops:.2f} TFLOP/s", flush=True)

    if args.synthetic_smoke or args.bench_only:
        n_use = 200_000
        val_start = 160_000
        rng_syn = np.random.default_rng(7)
        raw_np = rng_syn.integers(0, 256, size=n_use, dtype=np.uint8)
        hf_np = rng_syn.integers(0, 32767, size=(n_use, 16), dtype=np.int16)
        print("[data] Using compact on-device synthetic buffer.", flush=True)
    else:
        n_use = int(args.n_use)
        val_start = int(n_use * 0.90)
        onion_path, hpyp_path = prepare_data(repo_root, Path(args.data_dir), n_use)
        raw_np = np.fromfile(onion_path, dtype=np.uint8, count=n_use)
        hf_np = np.fromfile(hpyp_path, dtype=np.int16, count=n_use * 16).reshape(n_use, 16)

    # Place dataset ONCE in TPU/GPU HBM (only 660 MB for 20M bytes = 4% of TPU v5e-1 16 GB HBM!)
    t_hbm0 = time.time()
    raw_dev = jax.device_put(jnp.asarray(raw_np, dtype=jnp.uint8))
    hf_dev = jax.device_put(jnp.asarray(hf_np, dtype=jnp.int16))
    raw_dev.block_until_ready()
    hf_dev.block_until_ready()
    data_mb = (raw_np.nbytes + hf_np.nbytes) / 1e6
    print(f"[hbm] Loaded {data_mb:.1f} MB dataset directly into {profile['backend'].upper()} HBM in {time.time() - t_hbm0:.2f}s (ZERO per-step PCIe!)", flush=True)

    def slice_batch_dev(raw_d, hf_d, starts, seq_len: int, use_hpyp: bool):
        x = jax.vmap(lambda s: jax.lax.dynamic_slice(raw_d, (s,), (seq_len,)))(starts).astype(jnp.int32)
        y = jax.vmap(lambda s: jax.lax.dynamic_slice(raw_d, (s + 1,), (seq_len,)))(starts).astype(jnp.int32)
        if use_hpyp:
            hf = jax.vmap(lambda s: jax.lax.dynamic_slice(hf_d, (s + 1, 0), (seq_len, 16)))(starts).astype(jnp.float32) * (1.0 / 32767.0)
        else:
            hf = jnp.zeros((starts.shape[0], seq_len, 16), dtype=jnp.float32)
        return x, y, hf

    # Optional Roofline TPU/GPU MFU Benchmark Sweep (--bench-only)
    if args.bench_only:
        print("\n=== RUNNING TPU/GPU ROOFLINE MFU SWEEP (A3: 3-Loop Interleaved GLA-SSD+SWA vs Woodbury) ===", flush=True)
        configs = [
            ("woodbury", 64, 512,  16, False, 20, 4, 48),
            ("gla_ssd",  64, 512,  64, False, 40, 5, 64),
            ("gla_ssd",  64, 512, 128, False, 40, 5, 64),
            ("gla_ssd",  96, 512, 128, False, 40, 5, 64),
            ("gla_ssd", 128, 512, 128, True,  40, 5, 64),
        ] if profile["backend"] != "cpu" else [("gla_ssd", 4, 64, 64, False, 2, 5, 64)]
        for mode, bb, tt, cc, rr, ks, nh, dh in configs:
            try:
                cfg_b = SolomonConfig(
                    n_rins_loops=3, swa_window=tt, rls_mode=mode, rls_chunk_size=cc,
                    n_rls_heads=nh, d_rls_head=dh, dtype=dt_hw, use_remat=rr,
                )
                mod = SolomonHybridModel(cfg_b)
                s0 = jnp.zeros((bb,), dtype=jnp.int32)
                xb, yb, hfb = slice_batch_dev(raw_dev, hf_dev, s0, tt, True)
                pr = mod.init(jax.random.PRNGKey(0), xb, hfb)["params"]
                np_cnt = count_params(pr)
                tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3))
                os_s = tx.init(pr)

                @jax.jit
                def run_k(p, ost, rk):
                    def body(c, _):
                        pp, oo, r = c
                        r, sk = jax.random.split(r)
                        st = jax.random.randint(sk, (bb,), 0, val_start - tt - 2, dtype=jnp.int32)
                        xx, yy, hh = slice_batch_dev(raw_dev, hf_dev, st, tt, True)
                        def lf(prm):
                            lg, pb, _ = mod.apply({"params": prm}, xx, hh)
                            return optax.softmax_cross_entropy_with_integer_labels(lg, yy).mean() / jnp.log(2.0)
                        l, g = jax.value_and_grad(lf)(pp)
                        u, noo = tx.update(g, oo, pp)
                        return (optax.apply_updates(pp, u), noo, r), l
                    (pp, oo, r), ls = jax.lax.scan(body, (p, ost, rk), None, length=ks)
                    return pp, oo, r, ls[-1]

                t_c0 = time.time()
                pr, os_s, rk_b, lv = run_k(pr, os_s, jax.random.PRNGKey(1))
                lv.block_until_ready()
                t_comp = time.time() - t_c0
                t_r0 = time.time()
                pr, os_s, rk_b, lv = run_k(pr, os_s, rk_b)
                lv.block_until_ready()
                dt_k = time.time() - t_r0
                tok_s = (ks * bb * tt) / max(1e-6, dt_k)
                fpt = est_flops_per_token(np_cnt, 3, tt, rr, mode, cc)
                mfu = 100.0 * (tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
                print(
                    f"  [{mode:8s} B={bb:3d}, T={tt}, C={cc:3d}, remat={str(rr):5s}] compile={t_comp:4.1f}s | "
                    f"steady={tok_s/1e3:7.1f} ktok/s | {dt_k/ks*1000:5.1f} ms/step | est_MFU={mfu:4.1f}%",
                    flush=True,
                )
            except Exception as e:
                print(f"  [{mode:8s} B={bb:3d}, T={tt}, C={cc:3d}, remat={str(rr):5s}] FAILED: {str(e).splitlines()[0]}", flush=True)
        return

    # Deterministic fixed on-device validation starts [eval_batches, b_run]
    val_rng = np.random.default_rng(2026)
    val_starts_np = np.stack([val_rng.integers(val_start, n_use - t_run - 2, size=b_run, dtype=np.int32) for _ in range(eval_batches)])
    val_starts_dev = jax.device_put(jnp.asarray(val_starts_np, dtype=jnp.int32))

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
        # Round steps cleanly to multiple of k_super (minimum k_super)
        ks = max(1, min(k_super, steps))
        n_super = max(1, (steps + ks - 1) // ks)
        eff_steps = n_super * ks
        print(
            f"\n>>> [{tag}] {name} | steps={eff_steps} ({n_super}x{ks} fused), B={b_run}, T={t_run}, C={cfg.rls_chunk_size}, "
            f"remat={cfg.use_remat}, {profile['dtype_name']}, rate_lambda={rate_lambda:g}",
            flush=True,
        )
        model = SolomonHybridModel(cfg)
        s0 = jnp.zeros((b_run,), dtype=jnp.int32)
        xb0, _, hfb0 = slice_batch_dev(raw_dev, hf_dev, s0, t_run, use_hpyp)

        params = model.init(jax.random.PRNGKey(42), xb0, hfb0)["params"] if init_params is None else init_params
        n_params = count_params(params)
        fpt = est_flops_per_token(n_params, cfg.n_rins_loops, t_run, cfg.use_remat, cfg.rls_mode, cfg.rls_chunk_size)
        print(f"    Params: {n_params:,} ({n_params * 2.35 / 8e6:.3f} MB @ 2.35 bpp) | compiling fused {ks}-step XLA graph...", flush=True)

        warmup = max(2, min(120, eff_steps // 10))
        sched = optax.warmup_cosine_decay_schedule(0.0, peak_lr, warmup, max(warmup + 1, eff_steps), peak_lr * 0.08)
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.05))
        opt_state = tx.init(params)

        @jax.jit
        def super_step_fn(p, os_state, rng_k, raw_d, hf_d):
            def body(carry, _):
                pr, ost, rk, sk = carry
                rk, subk = jax.random.split(rk)
                starts = jax.random.randint(subk, (b_run,), 0, val_start - t_run - 2, dtype=jnp.int32)
                x, y, hf = slice_batch_dev(raw_d, hf_d, starts, t_run, use_hpyp)

                def loss_fn(prm):
                    logits, p_bnd, _ = model.apply({"params": prm}, x, hf)
                    ce = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean() / jnp.log(2.0)
                    bnd_loss = 0.05 * (jnp.mean(p_bnd) - 0.20) ** 2
                    rbpp = compute_w6_rate_bpp(prm) if rate_lambda > 0.0 else jnp.array(0.0, dtype=jnp.float32)
                    total = (ce + bnd_loss + rate_lambda * rbpp) * loss_scale
                    return total, (ce, rbpp)

                (_, (ce, rbpp)), grads = jax.value_and_grad(loss_fn, has_aux=True)(pr)
                grads = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32) / loss_scale, grads)
                gnorm = optax.global_norm(grads)
                is_ok = jnp.isfinite(gnorm) & jnp.isfinite(ce)
                upd, new_os = tx.update(grads, ost, pr)
                cand_p = optax.apply_updates(pr, upd)
                new_p = jax.tree_util.tree_map(lambda a, b: jnp.where(is_ok, a, b), cand_p, pr)
                new_os = jax.tree_util.tree_map(lambda a, b: jnp.where(is_ok, a, b), new_os, ost)
                return (new_p, new_os, rk, sk + (~is_ok).astype(jnp.int32)), (ce, rbpp, gnorm)

            (p_out, os_out, rk_out, sk_out), (ces, rbpps, gns) = jax.lax.scan(
                body, (p, os_state, rng_k, jnp.int32(0)), None, length=ks
            )
            return p_out, os_out, rk_out, sk_out, ces[-1], rbpps[-1], gns[-1]

        # Fused on-device validation loop across all eval_batches (ZERO host sync overhead!)
        @jax.jit
        def eval_all_fn(p, vs_dev, raw_d, hf_d):
            def eval_body(_, st_vec):
                x, y, hf = slice_batch_dev(raw_d, hf_d, st_vec, t_run, use_hpyp)
                logits, _, _ = model.apply({"params": p}, x, hf)
                return None, optax.softmax_cross_entropy_with_integer_labels(logits, y).mean() / jnp.log(2.0)
            _, losses = jax.lax.scan(eval_body, None, vs_dev)
            return jnp.mean(losses)

        rng_k = jax.random.PRNGKey(123)
        # First super-step includes XLA compile
        t_comp0 = time.time()
        params, opt_state, rng_k, sk0, ce, rbpp, gnorm = super_step_fn(params, opt_state, rng_k, raw_dev, hf_dev)
        ce.block_until_ready()
        t_compile = time.time() - t_comp0
        skipped = int(sk0)
        r_str = f" | rate={float(rbpp):.2f}" if rate_lambda > 0.0 else ""
        print(
            f"    [step {ks:5d}/{eff_steps}] XLA compiled+{ks} steps in {t_compile:.1f}s | "
            f"train={float(ce):.4f} bpb | gn={float(gnorm):.2f}{r_str} | skip={skipped}",
            flush=True,
        )

        # Steady-state timing excludes first super-step compilation!
        t_steady0 = time.time()
        eval_every_super = max(1, n_super // 5)
        val_bpb = float("nan")
        gnorms = [float(gnorm)]
        steady_steps_done = 0
        eval_time_acc = 0.0

        for si in range(2, n_super + 1):
            params, opt_state, rng_k, sk_i, ce, rbpp, gnorm = super_step_fn(params, opt_state, rng_k, raw_dev, hf_dev)
            ce.block_until_ready()
            steady_steps_done += ks
            skipped += int(sk_i)
            st_now = si * ks
            ce_val = float(ce)
            gn_val = float(gnorm)
            gnorms.append(gn_val)

            dt_train = max(1e-6, (time.time() - t_steady0) - eval_time_acc)
            tok_s = (steady_steps_done * b_run * t_run) / dt_train
            mfu = 100.0 * (tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
            eta = ((eff_steps - st_now) / max(1e-6, steady_steps_done / dt_train))
            r_str = f" | rate={float(rbpp):.2f}" if rate_lambda > 0.0 else ""

            if (si % eval_every_super == 0) or (si == n_super):
                te0 = time.time()
                val_bpb = float(eval_all_fn(params, val_starts_dev, raw_dev, hf_dev))
                eval_time_acc += (time.time() - te0)
                print(
                    f"    [step {st_now:5d}/{eff_steps}] train={ce_val:.4f} | VAL={val_bpb:.4f} bpb | gn={gn_val:.2f}{r_str} | "
                    f"{tok_s/1e3:.1f} ktok/s ({mfu:.1f}% MFU) | skip={skipped} | elapsed={fmt_eta(dt_train)} | ETA={fmt_eta(eta)}",
                    flush=True,
                )
            else:
                print(
                    f"    [step {st_now:5d}/{eff_steps}] train={ce_val:.4f} bpb | gn={gn_val:.2f}{r_str} | "
                    f"{tok_s/1e3:.1f} ktok/s ({mfu:.1f}% MFU) | skip={skipped} | elapsed={fmt_eta(dt_train)} | ETA={fmt_eta(eta)}",
                    flush=True,
                )

        if np.isnan(val_bpb):
            val_bpb = float(eval_all_fn(params, val_starts_dev, raw_dev, hf_dev))

        dt_total = max(1e-6, (time.time() - t_steady0) - eval_time_acc)
        steady_tok_s = (max(1, steady_steps_done) * b_run * t_run) / dt_total if steady_steps_done > 0 else (ks * b_run * t_run) / max(1e-6, t_compile)
        mfu_final = 100.0 * (steady_tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
        return params, {
            "name": name,
            "params": n_params,
            "steps": eff_steps,
            "val_bpb": round(val_bpb, 5),
            "median_gnorm": round(float(np.median(gnorms)), 3),
            "compile_plus_first_s": round(t_compile, 1),
            "train_s": round(dt_total, 1),
            "tok_per_s": round(steady_tok_s, 1),
            "est_mfu_pct": round(mfu_final, 2),
            "skipped_nonfinite": skipped,
        }

    selected = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    nh_rls = 5 if args.rls_mode == "gla_ssd" else 4
    dh_rls = 64 if args.rls_mode == "gla_ssd" else 48
    base_kw = dict(
        swa_window=t_run, rls_mode=args.rls_mode, rls_chunk_size=rls_chunk,
        n_rls_heads=nh_rls, d_rls_head=dh_rls, dtype=dt_hw, use_remat=use_remat,
    )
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
            "A3", f"SOLOMON-HYBRID v4 3-Loop Interleaved ({args.rls_mode}+SWA) RINS + Hier-HPYP",
            SolomonConfig(n_rins_loops=3, use_w6a7_qat=False, **base_kw),
            steps=total_steps, use_hpyp=True,
        )
    if "A4" in selected:
        p_qat, results["3_loop_w6a7_rdqat"] = run_experiment(
            "A4", "SOLOMON-HYBRID v4 W6A7 + B=64 H64-FWHT + RD-QAT Fine-Tune (from A3)",
            SolomonConfig(n_rins_loops=3, use_w6a7_qat=True, **base_kw),
            steps=max(k_super, total_steps // 2), use_hpyp=True, init_params=p_r3, peak_lr=8e-4,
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
        "version": "solomon_hybrid_v4_mxu_rocket",
        "hardware": {
            "backend": profile["backend"],
            "device": profile["device_kind"],
            "vram_gb": profile["vram_gb"],
            "dtype": profile["dtype_name"],
            "rls_mode": args.rls_mode,
            "batch_size": b_run,
            "seq_len": t_run,
            "rls_chunk_size": rls_chunk,
            "use_remat": use_remat,
            "super_step": k_super,
            "gemm_tflops": round(gemm_tflops, 2),
        },
        "results": results,
        "deltas_bpb": deltas,
        "w6_archive_audit": export_stats,
    }
    summary_path = out_dir / "solomon_s1_neural_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 80, flush=True)
    print("COPY-PASTEABLE SOLOMON-HYBRID v4 (MXU-PURE ROCKET) SUMMARY JSON:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
