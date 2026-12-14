#!/usr/bin/env python3
"""
SOLOMON-HYBRID v5 ("Stage S2 Full-100M enwik8 Proof") Live GPU/TPU Runner
(GPU T4/L4/A100/H100 & TPU v5e-1/v6e-1).

Quick Start on Google Colab:
  !git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_s1_neural_live.py

v5 Stage S2 Breakthroughs (Built directly from v4 audit against Phase I/II monographs):
  1. ZERO Train/Val Split (Pure Hutter Prize MDL Objective on ALL 100,000,000 Bytes of enwik8!):
     Training a ~2.3 MB static model on all 100 MB of enwik8 IS the exact legitimate MDL objective
     S_HP = 2*|W_packed| + |code| + L_preq(enwik8 | W_packed, online_state).
  2. Real Strictly-Causal r=4 Chunking + Stage-0 Byte Decoder (T_raw=2048 -> T_chunk=512!):
     4x longer context (~350-400 words) + 4x fewer Global Core FLOPs on BOTH TPU (~1.5-2.0 Mtok/s!)
     AND 1-core Zen-3 CPU!
  3. Scaled v5 BAYES-RAM Extractor (uint8 compact 1.60 GB HBM for all 100M bytes, o1..o16 HPYP +
     Skip-Byte + 8M ExactSuffix + Top-3 + 10-way prefetch!).
  4. Decisive RINS Convergence Showdown (S2_1LOOP vs S2_3LOOP on all 100M bytes) -> auto-hands off
     the winner to Sparsity-Invariant Active-Sigma W6A7 RD-QAT (S2_QAT targeting <= 2.4 MB/copy!).
  5. Exact Full-100,000,000-Byte Quantized Sweep + 1-Pass Strictly-Causal Online BONG/LoFi Head
     Adapter (0 archive bits) -> Exact enwik8 Hutter-Prize Scoreboard in MB!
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
    """Download enwik8, run TF-IDF MiniPhy + 2-Wave ONION, and extract 16-dim causal v5 BAYES-RAM u8."""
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

    hpyp_path = data_dir / f"hpyp_feats_v5_{n_extract // 1_000_000}m.u8"
    if not hpyp_path.exists() or hpyp_path.stat().st_size != n_extract * 16:
        hpyp_cpp = repo_root / "tpu_v5e" / "extract_hpyp_hier.cpp"
        hpyp_bin = data_dir / "extract_hpyp_v5_bin"
        print(f"[data] Compiling & extracting {n_extract:,} causal 16-dim v5 BAYES-RAM u8 rows (~35-60s once, cached)...", flush=True)
        subprocess.run(["g++", "-O3", "-std=c++20", str(hpyp_cpp), "-o", str(hpyp_bin)], check=True)
        subprocess.run([str(hpyp_bin), str(n_extract), str(onion_path), str(hpyp_path)], check=True)
    else:
        print(f"[data] Using cached {hpyp_path} ({hpyp_path.stat().st_size / 1e6:.1f} MB u8)", flush=True)

    return onion_path, hpyp_path


def fmt_eta(sec: float) -> str:
    sec = max(0.0, sec)
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def est_flops_per_raw_byte(
    n_params: int,
    n_loops: int,
    t_raw: int,
    chunk_stride: int,
    use_remat: bool,
    rls_mode: str = "gla_ssd",
    rls_chunk: int = 128,
) -> float:
    """Honest forward+backward FLOP per RAW BYTE for r=4 chunked Global Core + byte-level Stage-0."""
    r = max(1, chunk_stride)
    t_ch = t_raw // r
    mult = 8.0 if use_remat else 6.0
    attn_mult = 4.0 if use_remat else 3.0
    stage0_params = 1_450_000 if r > 1 else 300_000
    core_unique_params = max(1, n_params - stage0_params)
    rins_pair_params = 2_250_000
    core_eff_params = core_unique_params + max(0, n_loops - 1) * rins_pair_params

    # Stage-0 runs at raw byte rate (1/byte); Global Core runs at chunk rate (1/r per raw byte!)
    dense_flops = stage0_params * mult + (core_eff_params * mult) / r
    n_swa = 3 + n_loops
    n_rls = 1 + n_loops
    swa_flops = (n_swa * attn_mult * 2.0 * t_ch * 320.0) / r
    if rls_mode == "gla_ssd":
        rls_flops = (n_rls * attn_mult * (4.0 * rls_chunk * 320.0 + 4.0 * 5.0 * 64.0 * 64.0)) / r
    else:
        rls_flops = (n_rls * attn_mult * 4.0 * 48.0 * 48.0 * 8.0) / r
    return dense_flops + swa_flops + rls_flops


def main() -> None:
    parser = argparse.ArgumentParser(description="SOLOMON-HYBRID v5 Stage S2 Full-100M enwik8 Runner")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for enwik8 & cached features")
    parser.add_argument("--n-use", type=int, default=100_000_000, help="Bytes of enwik8 to train & score on (100M = FULL enwik8, NO val split!)")
    parser.add_argument("--steps", type=int, default=0, help="Override training steps per model (0 = auto [3200 on v5e-1])")
    parser.add_argument("--qat-steps", type=int, default=0, help="Override RD-QAT steps (0 = auto [max(1600, steps//2)])")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size (0 = auto [64 on v5e-1])")
    parser.add_argument("--seq-len", type=int, default=0, help="Override RAW byte sequence length (0 = auto [2048])")
    parser.add_argument("--chunk-stride", type=int, default=0, help="Byte-to-chunk stride r (0 = auto [4]; 1 = byte-level)")
    parser.add_argument("--rls-mode", type=str, default="gla_ssd", choices=["gla_ssd", "woodbury"], help="Recurrent mixer")
    parser.add_argument("--rls-chunk", type=int, default=0, help="GLA-SSD chunk size in core chunks (0 = auto [128])")
    parser.add_argument("--super-step", type=int, default=0, help="Fused on-device scan steps per host log (0 = auto [40])")
    parser.add_argument("--remat", type=str, default="auto", choices=["auto", "true", "false"], help="Override nn.remat")
    parser.add_argument("--rate-lambda", type=float, default=0.35, help="RD-QAT entropy rate weight during S2_QAT")
    parser.add_argument("--w6-step-mult", type=float, default=0.52, help="Sparsity-invariant active-sigma W6 step multiplier")
    parser.add_argument("--eval-batches", type=int, default=0, help="Stratified full-corpus eval grid batches (0 = auto [32])")
    parser.add_argument("--only", type=str, default="S2_1LOOP,S2_3LOOP,S2_QAT", help="Comma-separated stages: S2_1LOOP,S2_3LOOP,S2_QAT")
    parser.add_argument("--skip-online-bong", action="store_true", help="Skip 1-pass causal online BONG/LoFi evaluation")
    parser.add_argument("--bench-only", action="store_true", help="Run 45s TPU/GPU Roofline MFU sweep for v5 r=4")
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
        w6_active_sigma_scale,
    )

    profile = detect_runtime_profile()
    b_run = args.batch_size if args.batch_size > 0 else int(profile["batch_size"])
    t_raw = args.seq_len if args.seq_len > 0 else int(profile["seq_len"])
    r_stride = args.chunk_stride if args.chunk_stride > 0 else int(profile.get("chunk_stride", 4))
    assert t_raw % r_stride == 0, f"seq-len {t_raw} must be divisible by chunk-stride {r_stride}"
    t_ch = t_raw // r_stride
    rls_chunk = args.rls_chunk if args.rls_chunk > 0 else min(t_ch, int(profile.get("rls_chunk_size", 128)) if args.rls_mode == "gla_ssd" else 16)
    k_super = args.super_step if args.super_step > 0 else int(profile.get("super_step", 40))
    total_steps = args.steps if args.steps > 0 else int(profile["s1_steps"])
    qat_steps = args.qat_steps if args.qat_steps > 0 else max(k_super, total_steps // 2)
    eval_batches = args.eval_batches if args.eval_batches > 0 else int(profile["eval_batches"])
    loss_scale = float(profile["loss_scale"])
    use_remat = bool(profile["use_remat"]) if args.remat == "auto" else (args.remat == "true")
    dt_hw = profile["dtype"]

    print("=" * 84, flush=True)
    print(f"SOLOMON-HYBRID v5 (STAGE S2 FULL-100M ENWIK8) | JAX {jax.__version__} | Flax {flax.__version__} | Optax {optax.__version__}", flush=True)
    print(
        f"Hardware: {profile['backend'].upper()} ({profile['device_kind']}, {profile['vram_gb']} GB) | "
        f"r={r_stride} (T_raw={t_raw} -> T_ch={t_ch}) | B={b_run} ({b_run*t_raw:,} B/step) | "
        f"mode={args.rls_mode} C={rls_chunk} | {profile['dtype_name']} | remat={use_remat} | super={k_super}",
        flush=True,
    )
    print("=" * 84, flush=True)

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
        min_syn = 16_384 if (args.synthetic_smoke and profile["backend"] == "cpu") else 524_288
        n_use = max(min_syn, b_run * t_raw * 6)
        rng_syn = np.random.default_rng(7)
        raw_np = rng_syn.integers(0, 256, size=n_use, dtype=np.uint8)
        hf_np = rng_syn.integers(0, 256, size=(n_use, 16), dtype=np.uint8)
        print(f"[data] Using compact on-device synthetic u8 buffer ({n_use:,} B).", flush=True)
    else:
        n_use = int(args.n_use)
        onion_path, hpyp_path = prepare_data(repo_root, Path(args.data_dir), n_use)
        raw_np = np.fromfile(onion_path, dtype=np.uint8, count=n_use)
        hf_np = np.fromfile(hpyp_path, dtype=np.uint8, count=n_use * 16).reshape(n_use, 16)
        n_use = min(len(raw_np), len(hf_np))
        raw_np = raw_np[:n_use]
        hf_np = hf_np[:n_use]

    # Place ALL 100M bytes ONCE in TPU/GPU HBM (1.70 GB u8 = 10.6% of TPU v5e-1 16 GB HBM, ZERO PCIe!)
    t_hbm0 = time.time()
    raw_dev = jax.device_put(jnp.asarray(raw_np, dtype=jnp.uint8))
    hf_dev = jax.device_put(jnp.asarray(hf_np, dtype=jnp.uint8))
    raw_dev.block_until_ready()
    hf_dev.block_until_ready()
    data_mb = (raw_np.nbytes + hf_np.nbytes) / 1e6
    print(
        f"[hbm] Loaded ALL {n_use:,} bytes ({data_mb:.1f} MB u8, NO VAL SPLIT — 100% MDL!) "
        f"into {profile['backend'].upper()} HBM in {time.time() - t_hbm0:.2f}s",
        flush=True,
    )

    def slice_batch_dev(raw_d, hf_d, starts, seq_len: int):
        x = jax.vmap(lambda s: jax.lax.dynamic_slice(raw_d, (s,), (seq_len,)))(starts).astype(jnp.int32)
        y = jax.vmap(lambda s: jax.lax.dynamic_slice(raw_d, (s + 1,), (seq_len,)))(starts).astype(jnp.int32)
        hf = jax.vmap(lambda s: jax.lax.dynamic_slice(hf_d, (s + 1, 0), (seq_len, 16)))(starts).astype(jnp.float32) * (1.0 / 255.0)
        return x, y, hf

    # Optional Roofline TPU/GPU MFU Benchmark Sweep (--bench-only)
    if args.bench_only:
        print("\n=== RUNNING v5 r=4 CHUNKED TPU/GPU ROOFLINE SWEEP (1-Loop, 3-Loop, & W6A7 QAT) ===", flush=True)
        configs = [
            ("1L_r4", 1, 4, 64, 2048, 128, False, False, 40),
            ("3L_r4", 3, 4, 64, 2048, 128, False, False, 40),
            ("3L_r4_remat", 3, 4, 64, 2048, 128, True, False, 40),
            ("3L_r4_QAT", 3, 4, 64, 2048, 128, True, True, 40),
            ("3L_r4_QAT_nr", 3, 4, 64, 2048, 128, False, True, 40),
        ] if profile["backend"] != "cpu" else [("1L_r4", 1, 4, 4, 256, 64, False, False, 2)]
        for cname, nl, rs, bb, tt, cc, rr, qat, ks in configs:
            try:
                cfg_b = SolomonConfig(
                    chunk_stride=rs, n_rins_loops=nl, swa_window=tt // rs, rls_mode=args.rls_mode,
                    rls_chunk_size=cc, use_w6a7_qat=qat, w6_step_mult=args.w6_step_mult,
                    dtype=dt_hw, use_remat=rr,
                )
                mod = SolomonHybridModel(cfg_b)
                s0 = jnp.zeros((bb,), dtype=jnp.int32)
                xb, _, hfb = slice_batch_dev(raw_dev, hf_dev, s0, tt)
                pr = mod.init(jax.random.PRNGKey(0), xb, hfb)["params"]
                np_cnt = count_params(pr)
                tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3))
                os_s = tx.init(pr)

                @jax.jit
                def run_k(p, ost, rk):
                    def body(c, _):
                        pp, oo, r = c
                        r, sk = jax.random.split(r)
                        st = jax.random.randint(sk, (bb,), 0, n_use - tt - 2, dtype=jnp.int32)
                        xx, yy, hh = slice_batch_dev(raw_dev, hf_dev, st, tt)
                        def lf(prm):
                            lg, _, _ = mod.apply({"params": prm}, xx, hh)
                            loss = optax.softmax_cross_entropy_with_integer_labels(lg, yy).mean() / jnp.log(2.0)
                            if qat:
                                loss = loss + args.rate_lambda * compute_w6_rate_bpp(prm, args.w6_step_mult)
                            return loss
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
                fpt = est_flops_per_raw_byte(np_cnt, nl, tt, rs, rr, args.rls_mode, cc)
                mfu = 100.0 * (tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
                ep100_s = 100_000_000.0 / max(1.0, tok_s)
                print(
                    f"  [{cname:13s} B={bb:2d}, T={tt}, r={rs}, remat={str(rr):5s}] compile={t_comp:4.1f}s | "
                    f"steady={tok_s/1e6:5.2f} Mtok/s | {dt_k/ks*1000:5.1f} ms/step | 100M_epoch={ep100_s:4.0f}s | MFU={mfu:4.1f}%",
                    flush=True,
                )
            except Exception as e:
                print(f"  [{cname:13s} B={bb:2d}, T={tt}, r={rs}, remat={str(rr):5s}] FAILED: {str(e).splitlines()[0]}", flush=True)
        return

    # Uniformly strided full-corpus evaluation grid spanning 0% .. 100% of ALL n_use bytes!
    max_start = max(1, n_use - t_raw - 2)
    n_grid_seqs = eval_batches * b_run
    grid_starts = np.linspace(0, max_start, num=n_grid_seqs, dtype=np.int64).astype(np.int32).reshape(eval_batches, b_run)
    eval_starts_dev = jax.device_put(jnp.asarray(grid_starts, dtype=jnp.int32))
    print(f"[eval] Full-corpus stratified grid: {eval_batches}x{b_run}x{t_raw} = {n_grid_seqs*t_raw/1e6:.2f} MB uniformly spanning 0%..100% of corpus", flush=True)

    def run_experiment(
        tag: str,
        name: str,
        cfg: SolomonConfig,
        steps: int,
        init_params=None,
        peak_lr: float = 2.0e-3,
        rate_lambda: float = 0.0,
    ):
        ks = max(1, min(k_super, steps))
        n_super = max(1, (steps + ks - 1) // ks)
        eff_steps = n_super * ks
        tot_mb_seen = eff_steps * b_run * t_raw / 1e6
        print(
            f"\n>>> [{tag}] {name} | steps={eff_steps} ({n_super}x{ks} fused, {tot_mb_seen:.1f} MB = {tot_mb_seen/(n_use/1e6):.2f} epochs) | "
            f"B={b_run}, T={t_raw} (r={cfg.chunk_stride}), remat={cfg.use_remat}, rate_lambda={rate_lambda:g}",
            flush=True,
        )
        model = SolomonHybridModel(cfg)
        s0 = jnp.zeros((b_run,), dtype=jnp.int32)
        xb0, _, hfb0 = slice_batch_dev(raw_dev, hf_dev, s0, t_raw)

        params = model.init(jax.random.PRNGKey(42), xb0, hfb0)["params"] if init_params is None else init_params
        n_params = count_params(params)
        fpt = est_flops_per_raw_byte(n_params, cfg.n_rins_loops, t_raw, cfg.chunk_stride, cfg.use_remat, cfg.rls_mode, cfg.rls_chunk_size)
        print(f"    Params: {n_params:,} ({n_params * 2.35 / 8e6:.3f} MB @ 2.35 bpp) | compiling fused {ks}-step XLA graph...", flush=True)

        warmup = max(2, min(160, eff_steps // 12))
        sched = optax.warmup_cosine_decay_schedule(0.0, peak_lr, warmup, max(warmup + 1, eff_steps), peak_lr * 0.05)
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.02))
        opt_state = tx.init(params)

        @jax.jit
        def super_step_fn(p, os_state, rng_k, raw_d, hf_d):
            def body(carry, _):
                pr, ost, rk, sk = carry
                rk, subk = jax.random.split(rk)
                # NO VAL SPLIT: sample uniformly across ALL n_use bytes!
                starts = jax.random.randint(subk, (b_run,), 0, max_start, dtype=jnp.int32)
                x, y, hf = slice_batch_dev(raw_d, hf_d, starts, t_raw)

                def loss_fn(prm):
                    logits, p_bnd, _ = model.apply({"params": prm}, x, hf)
                    ce = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean() / jnp.log(2.0)
                    bnd_loss = 0.02 * (jnp.mean(p_bnd) - 0.25) ** 2
                    rbpp = compute_w6_rate_bpp(prm, cfg.w6_step_mult) if rate_lambda > 0.0 else jnp.array(0.0, dtype=jnp.float32)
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

        @jax.jit
        def eval_grid_fn(p, es_dev, raw_d, hf_d):
            def eval_body(_, st_vec):
                x, y, hf = slice_batch_dev(raw_d, hf_d, st_vec, t_raw)
                logits, _, _ = model.apply({"params": p}, x, hf)
                return None, optax.softmax_cross_entropy_with_integer_labels(logits, y).mean() / jnp.log(2.0)
            _, losses = jax.lax.scan(eval_body, None, es_dev)
            return jnp.mean(losses)

        rng_k = jax.random.PRNGKey(123)
        t_comp0 = time.time()
        params, opt_state, rng_k, sk0, ce, rbpp, gnorm = super_step_fn(params, opt_state, rng_k, raw_dev, hf_dev)
        ce.block_until_ready()
        t_compile = time.time() - t_comp0
        skipped = int(sk0)
        r_str = f" | rate={float(rbpp):.2f}" if rate_lambda > 0.0 else ""
        print(
            f"    [step {ks:5d}/{eff_steps}] XLA compiled+{ks} steps in {t_compile:.1f}s | "
            f"batch={float(ce):.4f} bpb | gn={float(gnorm):.2f}{r_str} | skip={skipped}",
            flush=True,
        )

        t_steady0 = time.time()
        eval_every_super = max(1, n_super // 8)
        corpus_bpb = float("nan")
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
            tok_s = (steady_steps_done * b_run * t_raw) / dt_train
            mfu = 100.0 * (tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
            eta = (eff_steps - st_now) / max(1e-6, steady_steps_done / dt_train)
            r_str = f" | rate={float(rbpp):.2f}" if rate_lambda > 0.0 else ""

            if (si % eval_every_super == 0) or (si == n_super):
                te0 = time.time()
                corpus_bpb = float(eval_grid_fn(params, eval_starts_dev, raw_dev, hf_dev))
                eval_time_acc += (time.time() - te0)
                est_mb = corpus_bpb * (n_use / 8e6)
                print(
                    f"    [step {st_now:5d}/{eff_steps}] batch={ce_val:.4f} | FULL_CORPUS={corpus_bpb:.4f} bpb ({est_mb:.2f} MB) | "
                    f"gn={gn_val:.2f}{r_str} | {tok_s/1e6:.2f} Mtok/s ({mfu:.1f}% MFU) | elapsed={fmt_eta(dt_train)} | ETA={fmt_eta(eta)}",
                    flush=True,
                )
            elif si % max(1, n_super // 20) == 0:
                print(
                    f"    [step {st_now:5d}/{eff_steps}] batch={ce_val:.4f} bpb | gn={gn_val:.2f}{r_str} | "
                    f"{tok_s/1e6:.2f} Mtok/s ({mfu:.1f}% MFU) | elapsed={fmt_eta(dt_train)} | ETA={fmt_eta(eta)}",
                    flush=True,
                )

        if np.isnan(corpus_bpb):
            corpus_bpb = float(eval_grid_fn(params, eval_starts_dev, raw_dev, hf_dev))

        dt_total = max(1e-6, (time.time() - t_steady0) - eval_time_acc)
        steady_tok_s = (max(1, steady_steps_done) * b_run * t_raw) / dt_total if steady_steps_done > 0 else (ks * b_run * t_raw) / max(1e-6, t_compile)
        mfu_final = 100.0 * (steady_tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
        return params, {
            "name": name,
            "params": n_params,
            "steps": eff_steps,
            "epochs_seen": round(tot_mb_seen / (n_use / 1e6), 2),
            "full_corpus_grid_bpb": round(corpus_bpb, 5),
            "est_payload_mb": round(corpus_bpb * (n_use / 8e6), 3),
            "median_gnorm": round(float(np.median(gnorms)), 3),
            "compile_plus_first_s": round(t_compile, 1),
            "train_s": round(dt_total, 1),
            "raw_bytes_per_s": round(steady_tok_s, 1),
            "est_mfu_pct": round(mfu_final, 2),
            "skipped_nonfinite": skipped,
        }

    def eval_exact_full_corpus_and_online_bong(params, cfg: SolomonConfig, run_online: bool = True) -> dict:
        """Exact non-overlapping sweep over ~100% of all n_use bytes + strictly causal 1-pass Online BONG/LoFi!"""
        model = SolomonHybridModel(cfg)
        # Partition corpus into S = b_run contiguous non-overlapping streams covering 100% of n_use!
        n_streams = b_run
        stream_len = (n_use - 2) // n_streams
        n_win = max(1, stream_len // t_raw)
        total_bytes_scored = n_streams * n_win * t_raw
        stream_bases = jnp.asarray([s * stream_len for s in range(n_streams)], dtype=jnp.int32)
        d_feat = cfg.d_dec if cfg.chunk_stride > 1 else cfg.d_model

        print(
            f"\n>>> [EXACT-100M] Sweeping {total_bytes_scored:,} / {n_use:,} contiguous non-overlapping bytes "
            f"({n_streams} streams x {n_win} windows x {t_raw} B)...",
            flush=True,
        )

        # Online BONG/LoFi micro-block size K=64 bytes (strictly causal: predict K bytes BEFORE seeing targets!)
        k_blk = 64 if (t_raw % 64 == 0) else t_raw
        n_sub = t_raw // k_blk
        gamma_h = 0.996
        gamma_w = 0.997
        prior_lam = 32.0
        eta_w = 0.75
        eta_b = 0.75

        @jax.jit
        def eval_window_static(p, win_idx, raw_d, hf_d):
            starts = stream_bases + win_idx * t_raw
            x, y, hf = slice_batch_dev(raw_d, hf_d, starts, t_raw)
            logits, _, _ = model.apply({"params": p}, x, hf)
            return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean() / jnp.log(2.0)

        @jax.jit
        def eval_window_with_bong(p, carry, win_idx, raw_d, hf_d):
            dW, db, H_diag, H_b = carry
            starts = stream_bases + win_idx * t_raw
            x, y, hf = slice_batch_dev(raw_d, hf_d, starts, t_raw)
            base_logits, _, _, h_feat = model.apply({"params": p}, x, hf, return_features=True)
            static_bpb = optax.softmax_cross_entropy_with_integer_labels(base_logits, y).mean() / jnp.log(2.0)

            # Reshape into [n_sub, S, k_blk, ...] for strictly-causal micro-block BONG/LoFi scan
            bl_sub = jnp.transpose(base_logits.reshape(n_streams, n_sub, k_blk, 256), (1, 0, 2, 3))
            hf_sub = jnp.transpose(h_feat.reshape(n_streams, n_sub, k_blk, d_feat), (1, 0, 2, 3))
            y_sub = jnp.transpose(y.reshape(n_streams, n_sub, k_blk), (1, 0, 2))

            def bong_step(st, inp):
                dw_c, db_c, h_c, hb_c = st
                bl_k, hf_k, y_k = inp  # [S, k_blk, 256], [S, k_blk, D], [S, k_blk]
                # 1. STRICTLY CAUSAL PREDICTION BEFORE OBSERVING y_k!
                delta = jnp.einsum("skd,sdv->skv", hf_k.astype(dt_hw), dw_c.astype(dt_hw), preferred_element_type=jnp.float32)
                logits_k = bl_k + delta + db_c[:, None, :]
                loss_k = optax.softmax_cross_entropy_with_integer_labels(logits_k, y_k).mean() / jnp.log(2.0)

                # 2. 2nd-Order Böhning Diagonal-Precision Online Update AFTER observing y_k
                probs_k = jax.nn.softmax(logits_k, axis=-1)
                err_k = jax.nn.one_hot(y_k, 256, dtype=jnp.float32) - probs_k
                gW = jnp.einsum("skd,skv->sdv", hf_k.astype(dt_hw), err_k.astype(dt_hw), preferred_element_type=jnp.float32)
                gb = jnp.sum(err_k, axis=1)
                h_new = gamma_h * h_c + 0.5 * jnp.sum(hf_k * hf_k, axis=1)
                hb_new = gamma_h * hb_c + 0.5 * float(k_blk)
                dw_new = gamma_w * dw_c + (eta_w / (h_new + prior_lam))[:, :, None] * gW
                db_new = gamma_w * db_c + (eta_b / (hb_new + prior_lam)) * gb
                return (dw_new, db_new, h_new, hb_new), loss_k

            new_carry, online_losses = jax.lax.scan(bong_step, (dW, db, H_diag, H_b), (bl_sub, hf_sub, y_sub))
            return new_carry, (static_bpb, jnp.mean(online_losses))

        # Run in super-chunks of 16 windows so XLA compiles fast and runs at max speed
        t_ev0 = time.time()
        if run_online:
            init_carry = (
                jnp.zeros((n_streams, d_feat, 256), dtype=jnp.float32),
                jnp.zeros((n_streams, 256), dtype=jnp.float32),
                jnp.zeros((n_streams, d_feat), dtype=jnp.float32),
                jnp.zeros((n_streams, 1), dtype=jnp.float32),
            )
            @jax.jit
            def scan_all_online(p, c0, win_ids, raw_d, hf_d):
                def body(c, wi):
                    return eval_window_with_bong(p, c, wi, raw_d, hf_d)
                _, (s_ls, o_ls) = jax.lax.scan(body, c0, win_ids)
                return jnp.mean(s_ls), jnp.mean(o_ls)

            win_ids = jnp.arange(n_win, dtype=jnp.int32)
            s_bpb, o_bpb = scan_all_online(params, init_carry, win_ids, raw_dev, hf_dev)
            s_bpb_f, o_bpb_f = float(s_bpb), float(o_bpb)
        else:
            @jax.jit
            def scan_all_static(p, win_ids, raw_d, hf_d):
                _, s_ls = jax.lax.scan(lambda _, wi: (None, eval_window_static(p, wi, raw_d, hf_d)), None, win_ids)
                return jnp.mean(s_ls)
            s_bpb_f = float(scan_all_static(params, jnp.arange(n_win, dtype=jnp.int32), raw_dev, hf_dev))
            o_bpb_f = s_bpb_f

        dt_ev = time.time() - t_ev0
        static_mb = s_bpb_f * (n_use / 8e6)
        online_mb = o_bpb_f * (n_use / 8e6)
        print(
            f"    [EXACT-100M DONE in {dt_ev:.1f}s] Static W6A7 = {s_bpb_f:.5f} bpb ({static_mb:.3f} MB) | "
            f"+Online BONG/LoFi (0 B tax) = {o_bpb_f:.5f} bpb ({online_mb:.3f} MB | delta={o_bpb_f - s_bpb_f:+.5f} bpb)",
            flush=True,
        )
        return {
            "bytes_scored": int(total_bytes_scored),
            "coverage_pct": round(100.0 * total_bytes_scored / n_use, 2),
            "eval_time_s": round(dt_ev, 1),
            "exact_static_bpb": round(s_bpb_f, 5),
            "exact_static_payload_mb": round(static_mb, 3),
            "exact_online_bong_bpb": round(o_bpb_f, 5),
            "exact_online_bong_payload_mb": round(online_mb, 3),
            "online_bong_gain_bpb": round(o_bpb_f - s_bpb_f, 5),
        }

    selected = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    nh_rls = 5 if args.rls_mode == "gla_ssd" else 4
    dh_rls = 64 if args.rls_mode == "gla_ssd" else 48
    base_kw = dict(
        chunk_stride=r_stride, swa_window=t_ch, rls_mode=args.rls_mode, rls_chunk_size=rls_chunk,
        n_rls_heads=nh_rls, d_rls_head=dh_rls, w6_step_mult=args.w6_step_mult,
        dtype=dt_hw, use_remat=use_remat,
    )
    results = {}
    p_1l, p_3l, p_qat = None, None, None
    winner_loops = 1
    winner_params = None
    winner_tag = "S2_1LOOP"

    if "S2_1LOOP" in selected:
        p_1l, results["s2_1loop_r4"] = run_experiment(
            "S2_1LOOP", f"SOLOMON-HYBRID v5 1-Loop r={r_stride} (T={t_raw} B) + v5 BAYES-RAM",
            SolomonConfig(n_rins_loops=1, use_w6a7_qat=False, **base_kw),
            steps=total_steps,
        )
        winner_params, winner_loops, winner_tag = p_1l, 1, "S2_1LOOP"

    if "S2_3LOOP" in selected:
        p_3l, results["s2_3loop_r4"] = run_experiment(
            "S2_3LOOP", f"SOLOMON-HYBRID v5 3-Loop Fixed-RINS r={r_stride} (T={t_raw} B) + Per-Hop RAM",
            SolomonConfig(n_rins_loops=3, use_w6a7_qat=False, **base_kw),
            steps=total_steps,
        )
        if p_1l is None or results["s2_3loop_r4"]["full_corpus_grid_bpb"] < results["s2_1loop_r4"]["full_corpus_grid_bpb"]:
            winner_params, winner_loops, winner_tag = p_3l, 3, "S2_3LOOP"

    # Use remat=True during S2_QAT on <=16.5 GB devices to guarantee ZERO OOM with 1.7 GB dataset in HBM!
    qat_remat = True if (args.remat == "auto" and profile["vram_gb"] > 0 and profile["vram_gb"] <= 16.5) else use_remat
    qat_kw = {**base_kw, "use_remat": qat_remat}
    final_cfg = SolomonConfig(n_rins_loops=winner_loops, use_w6a7_qat=("S2_QAT" in selected), **qat_kw)
    final_params = winner_params

    if "S2_QAT" in selected:
        print(f"\n[handoff] Passing {winner_tag} (n_loops={winner_loops}) into Sparsity-Invariant Active-Sigma W6A7 RD-QAT...", flush=True)
        p_qat, results["s2_w6a7_rdqat"] = run_experiment(
            "S2_QAT", f"SOLOMON-HYBRID v5 W6A7 + B=64 H64-FWHT + Active-Sigma RD-QAT (from {winner_tag})",
            final_cfg,
            steps=qat_steps, init_params=winner_params, peak_lr=8e-4, rate_lambda=args.rate_lambda,
        )
        final_params = p_qat

    deltas = {}
    if "s2_1loop_r4" in results and "s2_3loop_r4" in results:
        d_rins = results["s2_3loop_r4"]["full_corpus_grid_bpb"] - results["s2_1loop_r4"]["full_corpus_grid_bpb"]
        deltas["rins_3loop_vs_1loop (S2_3LOOP - S2_1LOOP)"] = round(d_rins, 5)
        deltas["rins_verdict"] = "KEEP_3LOOP" if d_rins < -0.005 else "KILL_3LOOP_USE_1LOOP"
    if "s2_w6a7_rdqat" in results:
        ref_key = "s2_3loop_r4" if winner_loops == 3 and "s2_3loop_r4" in results else ("s2_1loop_r4" if "s2_1loop_r4" in results else None)
        if ref_key:
            deltas["w6a7_rdqat_gap (S2_QAT - winner)"] = round(results["s2_w6a7_rdqat"]["full_corpus_grid_bpb"] - results[ref_key]["full_corpus_grid_bpb"], 5)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export exact active-sigma Hadamard-rotated W6 weights & audit BOTH Global-H0 & Per-Tensor rANS!
    export_stats = {}
    if final_params is not None:
        flat = {}
        all_q = []
        per_tensor_bits = 0.0
        other_bytes = 0
        for path, val in jax.tree_util.tree_flatten_with_path(final_params)[0]:
            name = "/".join(str(k.key if hasattr(k, "key") else k) for k in path)
            arr = np.asarray(val, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[0] >= 64 and arr.shape[1] >= 64:
                if arr.shape[0] % 64 == 0:
                    arr = np.asarray(fwht64_last_axis(jnp.array(arr.T)).T, dtype=np.float32)
                scale = np.asarray(w6_active_sigma_scale(jnp.array(arr), step_mult=args.w6_step_mult), dtype=np.float32)
                q = np.clip(np.round(arr / scale), -31, 31).astype(np.int8)
                flat[name + ".q"] = q
                flat[name + ".s"] = scale.astype(np.float16)
                all_q.append(q.ravel())
                # Exact per-tensor order-0 entropy + 63*2B frequency table overhead
                tc = np.bincount(q.ravel().astype(np.int32) + 31, minlength=63)
                tp = tc[tc > 0] / float(q.size)
                per_tensor_bits += float(-np.sum(tp * np.log2(tp))) * q.size + 63 * 16
                other_bytes += scale.size * 2
            else:
                flat[name] = arr.astype(np.float16)
                other_bytes += arr.size * 2

        q_cat = np.concatenate(all_q)
        counts = np.bincount(q_cat.astype(np.int32) + 31, minlength=63)
        probs = counts[counts > 0] / float(q_cat.size)
        h0_bpp = float(-np.sum(probs * np.log2(probs)))
        zero_pct = float(100.0 * np.mean(q_cat == 0))
        rans_global_mb = (q_cat.size * h0_bpp / 8.0 + other_bytes) / 1e6
        rans_pertensor_mb = (per_tensor_bits / 8.0 + other_bytes) / 1e6
        pertensor_bpp = (per_tensor_bits / max(1, q_cat.size))

        export_path = out_dir / "solomon_v5_w6_export.npz"
        np.savez_compressed(export_path, **flat)
        zlib_mb = export_path.stat().st_size / 1e6
        zlib_bpp = (export_path.stat().st_size * 8.0) / max(1, count_params(final_params))
        export_stats = {
            "w6_weights": int(q_cat.size),
            "zero_sparsity_pct": round(zero_pct, 2),
            "global_rans_h0_bpp": round(h0_bpp, 3),
            "global_rans_archive_mb": round(rans_global_mb, 3),
            "per_tensor_rans_bpp": round(pertensor_bpp, 3),
            "per_tensor_rans_archive_mb": round(rans_pertensor_mb, 3),
            "zlib_npz_mb": round(zlib_mb, 3),
            "zlib_bpp": round(zlib_bpp, 3),
        }
        print(
            f"[export] Saved {export_path}: PerTensor-rANS={rans_pertensor_mb:.3f} MB ({pertensor_bpp:.3f} bpp) | "
            f"Global-rANS={rans_global_mb:.3f} MB ({h0_bpp:.3f} bpp, {zero_pct:.1f}% zeros) | zlib={zlib_mb:.3f} MB",
            flush=True,
        )

    # Exact Full-100M Non-Overlapping Sweep + 1-Pass Causal Online BONG/LoFi Head Adapter!
    exact_eval = {}
    hp_scoreboard = {}
    if final_params is not None:
        exact_eval = eval_exact_full_corpus_and_online_bong(final_params, final_cfg, run_online=(not args.skip_online_bong))
        w_mb = export_stats.get("per_tensor_rans_archive_mb", 2.4)
        code_mb = 0.18
        p_stat = exact_eval["exact_static_payload_mb"]
        p_onl = exact_eval["exact_online_bong_payload_mb"]
        hp_scoreboard = {
            "corpus_bytes": int(n_use),
            "packed_weights_mb": round(w_mb, 3),
            "code_stub_mb": code_mb,
            "payload_static_w6a7_mb": round(p_stat, 3),
            "payload_online_bong_mb": round(p_onl, 3),
            "S_HP_static_mb (2*W + code + payload)": round(2.0 * w_mb + code_mb + p_stat, 3),
            "S_HP_online_bong_mb (2*W + code + payload)": round(2.0 * w_mb + code_mb + p_onl, 3),
            "S_LTCB_online_bong_mb (1*W + code + payload)": round(1.0 * w_mb + code_mb + p_onl, 3),
            "enwik8_anchors_note": "gzip=36.4 MB | cmix/paq8px~11.5-12.5 MB | brainfreeze-equiv~10.8-11.5 MB",
        }

    summary = {
        "version": "solomon_hybrid_v5_stage_s2_full100m",
        "hardware": {
            "backend": profile["backend"],
            "device": profile["device_kind"],
            "vram_gb": profile["vram_gb"],
            "dtype": profile["dtype_name"],
            "rls_mode": args.rls_mode,
            "chunk_stride": r_stride,
            "batch_size": b_run,
            "seq_len_raw": t_raw,
            "seq_len_chunks": t_ch,
            "rls_chunk_size": rls_chunk,
            "use_remat": use_remat,
            "qat_remat": qat_remat,
            "w6_step_mult": args.w6_step_mult,
            "super_step": k_super,
            "gemm_tflops": round(gemm_tflops, 2),
        },
        "results": results,
        "deltas_bpb": deltas,
        "w6_archive_audit": export_stats,
        "exact_full_corpus_eval": exact_eval,
        "enwik8_hp_scoreboard": hp_scoreboard,
    }
    summary_path = out_dir / "solomon_v5_s2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 84, flush=True)
    print("COPY-PASTEABLE SOLOMON-HYBRID v5 (STAGE S2 FULL-100M) SUMMARY JSON:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=" * 84, flush=True)


if __name__ == "__main__":
    main()
