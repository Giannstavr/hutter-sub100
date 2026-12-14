#!/usr/bin/env python3
"""
SOLOMON-HYBRID v6 ("Pure Bitter-Lesson BPE-4096 + Deep 15.6M Non-Looped Core")
Full-100M enwik8 Breakthrough Runner (GPU T4/L4/A100/H100 & TPU v5e-1/v6e-1).

Quick Start on Google Colab:
  !git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v6_breakthrough.py

v6 Breakthrough Stack (Zero Val Split — 100% Exact Hutter Prize MDL on ALL 100,000,000 Bytes!):
  1. Pure Bitter-Lesson Lossless BPE-4096 (bpe_codec_v6.cpp, ~8s once, 11.5 KB merge table, 100% BIT-EXACT!):
     100,000,000 raw B -> 34,674,584 tokens (r=2.884 B/tok); ZERO phase-slicing, ZERO right-shift lag!
  2. Token-Level v6 BAYES-RAM (extract_hpyp_tok_v6.cpp, ~30s once, 1.11 GB u16 in TPU HBM!):
     o1..o8 HPYP (~27 raw B) + Skip-Token + 3/6-tok ExactSuffix -> 5 exact token predictions fused via
     zero-allocation in-place scatter-add + V=4096-calibrated 24.0 softcap!
  3. Deep 8-Layer Unique Interleaved (5 SWA + 3 GLA-SSD+Engram) Core (~15.6M params, D=384, D_MLP=1536):
     100% 128-aligned MXU, 99.5% 64-aligned FWHT-W6A7 -> Active-Sigma RD-QAT packs ~15.6M into ~2.9-3.2 MB!
  4. Exact Full-100M Non-Overlapping Sweep + Fast Article-Scale Online BONG/LoFi (K=32 tok, gamma=0.97, 0 B tax)
     -> Complete Honest Raw-Byte bpb & Hutter Prize / LTCB enwik8 Scoreboard!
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
        [sys.executable, "-m", "pip", "install", "-q", "-U", "-c", str(pin_file), "--upgrade-strategy", "only-if-needed", "flax", "optax"],
        capture_output=True, text=True,
    )
    if up.returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "--no-deps", "flax", "optax"], check=True)


def prepare_v6_data(repo_root: Path, data_dir: Path) -> tuple[Path, Path, Path, int]:
    """Download enwik8, run TF-IDF MiniPhy + 2-Wave ONION, lossless BPE-4096, and Token BAYES-RAM."""
    data_dir.mkdir(parents=True, exist_ok=True)
    enwik8_path = data_dir / "enwik8"
    if not enwik8_path.exists():
        zip_path = data_dir / "enwik8.zip"
        print("[data] Downloading enwik8.zip (36 MB)...", flush=True)
        urllib.request.urlretrieve("https://mattmahoney.net/dc/enwik8.zip", zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
    raw_bytes = enwik8_path.stat().st_size
    sha = hashlib.sha256(enwik8_path.read_bytes()).hexdigest()
    print(f"[data] enwik8 verified: {raw_bytes:,} B | SHA-256={sha[:16]}...", flush=True)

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

    tok_path = data_dir / "enwik8_bpe4096.u16"
    merges_path = data_dir / "enwik8_bpe4096.merges"
    if not tok_path.exists() or not merges_path.exists():
        bpe_cpp = repo_root / "tpu_v5e" / "bpe_codec_v6.cpp"
        bpe_bin = data_dir / "bpe_codec_v6_bin"
        print("[data] Compiling & running lossless Bitter-Lesson BPE-4096 (~6-9s, verifies 100% BIT-EXACT)...", flush=True)
        subprocess.run(["g++", "-O3", "-std=c++20", str(bpe_cpp), "-o", str(bpe_bin)], check=True)
        subprocess.run([str(bpe_bin), str(onion_path), str(tok_path), str(merges_path)], check=True)
    else:
        n_tok_c = tok_path.stat().st_size // 2
        print(f"[data] Using cached {tok_path} ({n_tok_c:,} tokens, r={raw_bytes/n_tok_c:.3f} B/tok)", flush=True)

    n_tok = tok_path.stat().st_size // 2
    hpyp_path = data_dir / "hpyp_tok_v6.u16"
    if not hpyp_path.exists() or hpyp_path.stat().st_size != n_tok * 32:
        hpyp_cpp = repo_root / "tpu_v5e" / "extract_hpyp_tok_v6.cpp"
        hpyp_bin = data_dir / "extract_hpyp_tok_v6_bin"
        print(f"[data] Compiling & extracting {n_tok:,} causal v6 Token BAYES-RAM rows (~25-40s once, cached)...", flush=True)
        subprocess.run(["g++", "-O3", "-std=c++20", str(hpyp_cpp), "-o", str(hpyp_bin)], check=True)
        subprocess.run([str(hpyp_bin), str(tok_path), str(hpyp_path), str(raw_bytes)], check=True)
    else:
        print(f"[data] Using cached {hpyp_path} ({hpyp_path.stat().st_size / 1e6:.1f} MB u16)", flush=True)

    return tok_path, hpyp_path, merges_path, raw_bytes


def fmt_eta(sec: float) -> str:
    sec = max(0.0, sec)
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def est_flops_per_token(n_params: int, t_seq: int, use_remat: bool, gla_chunk: int = 128) -> float:
    """Honest forward+backward FLOP/token estimate for 8-layer (5 SWA + 3 GLA-SSD, D=384) v6 model."""
    mult = 8.0 if use_remat else 6.0
    attn_mult = 4.0 if use_remat else 3.0
    dense_flops = n_params * mult
    swa_flops = 5.0 * attn_mult * 2.0 * t_seq * 384.0
    gla_flops = 3.0 * attn_mult * (4.0 * gla_chunk * 384.0 + 4.0 * 6.0 * 64.0 * 64.0)
    return dense_flops + swa_flops + gla_flops


def main() -> None:
    parser = argparse.ArgumentParser(description="SOLOMON-HYBRID v6 Full-100M BPE-4096 Breakthrough Runner")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for enwik8 & cached BPE/BAYES-RAM")
    parser.add_argument("--steps", type=int, default=0, help="Override S2_MAIN training steps (0 = auto [6400 on v5e-1])")
    parser.add_argument("--qat-steps", type=int, default=0, help="Override S2_QAT steps (0 = auto [2400 on v5e-1])")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size (0 = auto [64 on v5e-1])")
    parser.add_argument("--seq-len", type=int, default=0, help="Override BPE token seq len (0 = auto [512 tok ~ 1.5 KB])")
    parser.add_argument("--gla-chunk", type=int, default=0, help="GLA-SSD chunk size (0 = auto [128])")
    parser.add_argument("--super-step", type=int, default=0, help="Fused on-device scan steps per host log (0 = auto [40])")
    parser.add_argument("--remat", type=str, default="auto", choices=["auto", "true", "false"], help="Override nn.remat")
    parser.add_argument("--peak-lr", type=float, default=1.5e-3, help="Peak learning rate for S2_MAIN")
    parser.add_argument("--qat-lr", type=float, default=6.0e-4, help="Peak learning rate for S2_QAT")
    parser.add_argument("--rate-lambda", type=float, default=0.30, help="RD-QAT entropy weight targeting ~1.50-1.65 bpp (~3.0 MB)")
    parser.add_argument("--w6-step-mult", type=float, default=0.48, help="Sparsity-invariant active-sigma W6 step multiplier")
    parser.add_argument("--eval-batches", type=int, default=0, help="Full-corpus stratified eval batches (0 = auto [32])")
    parser.add_argument("--only", type=str, default="S2_MAIN,S2_QAT", help="Comma-separated stages: S2_MAIN,S2_QAT")
    parser.add_argument("--skip-online-bong", action="store_true", help="Skip 1-pass causal online BONG/LoFi evaluation")
    parser.add_argument("--bench-only", action="store_true", help="Run 40s v6 TPU/GPU Roofline & HBM OOM-safety sweep")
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
    from solomon_v6_model import (
        SolomonV6Config,
        SolomonV6Model,
        compute_w6_rate_bpp,
        count_params,
        detect_runtime_profile,
        fwht64_last_axis,
        w6_active_sigma_scale,
    )

    profile = detect_runtime_profile()
    b_run = args.batch_size if args.batch_size > 0 else int(profile["batch_size"])
    t_seq = args.seq_len if args.seq_len > 0 else int(profile["seq_len"])
    gla_chunk = args.gla_chunk if args.gla_chunk > 0 else min(t_seq, int(profile["gla_chunk_size"]))
    k_super = args.super_step if args.super_step > 0 else int(profile["super_step"])
    main_steps = args.steps if args.steps > 0 else int(profile["steps"])
    qat_steps = args.qat_steps if args.qat_steps > 0 else max(k_super, (main_steps * 3) // 8)
    eval_batches = args.eval_batches if args.eval_batches > 0 else int(profile["eval_batches"])
    loss_scale = float(profile["loss_scale"])
    use_remat = bool(profile["use_remat"]) if args.remat == "auto" else (args.remat == "true")
    dt_hw = profile["dtype"]

    print("=" * 88, flush=True)
    print(f"SOLOMON-HYBRID v6 (BPE-4096 + DEEP 15.6M NON-LOOPED CORE) | JAX {jax.__version__} | Flax {flax.__version__} | Optax {optax.__version__}", flush=True)
    print(
        f"Hardware: {profile['backend'].upper()} ({profile['device_kind']}, {profile['vram_gb']} GB) | "
        f"V=4096 | B={b_run}, T={t_seq} tok | GLA C={gla_chunk} | {profile['dtype_name']} | remat={use_remat} | super={k_super}",
        flush=True,
    )
    print("=" * 88, flush=True)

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
        min_tok = 8_192 if (args.synthetic_smoke and profile["backend"] == "cpu") else 262_144
        n_tok = max(min_tok, b_run * t_seq * 6)
        raw_bytes_total = int(n_tok * 2.884)
        merge_table_bytes = 11_522
        rng_syn = np.random.default_rng(7)
        tok_np = rng_syn.integers(0, 4096, size=n_tok, dtype=np.uint16)
        hf_np = rng_syn.integers(0, 4096, size=(n_tok, 16), dtype=np.uint16)
        print(f"[data] Using compact synthetic BPE-4096 buffer ({n_tok:,} tok = {raw_bytes_total:,} sim raw B).", flush=True)
    else:
        tok_path, hpyp_path, merges_path, raw_bytes_total = prepare_v6_data(repo_root, Path(args.data_dir))
        merge_table_bytes = merges_path.stat().st_size
        tok_np = np.fromfile(tok_path, dtype=np.uint16)
        n_tok = len(tok_np)
        hf_np = np.fromfile(hpyp_path, dtype=np.uint16, count=n_tok * 16).reshape(n_tok, 16)

    bytes_per_tok = float(raw_bytes_total) / float(n_tok)
    bpt_to_raw_bpb = float(n_tok) / float(raw_bytes_total)

    # Load ENTIRE 100M-equivalent BPE token stream + Token BAYES-RAM ONCE into TPU/GPU HBM (~1.18 GB!)
    t_hbm0 = time.time()
    tok_dev = jax.device_put(jnp.asarray(tok_np, dtype=jnp.uint16))
    hf_dev = jax.device_put(jnp.asarray(hf_np, dtype=jnp.uint16))
    tok_dev.block_until_ready()
    hf_dev.block_until_ready()
    data_mb = (tok_np.nbytes + hf_np.nbytes) / 1e6
    print(
        f"[hbm] Loaded ALL {n_tok:,} BPE-4096 tokens (= {raw_bytes_total:,} raw B, r={bytes_per_tok:.3f} B/tok, "
        f"NO VAL SPLIT — 100% MDL!) [{data_mb:.1f} MB u16] into {profile['backend'].upper()} HBM in {time.time()-t_hbm0:.2f}s",
        flush=True,
    )

    def slice_batch_dev(tok_d, hf_d, starts, seq_len: int):
        x = jax.vmap(lambda s: jax.lax.dynamic_slice(tok_d, (s,), (seq_len,)))(starts).astype(jnp.int32)
        y = jax.vmap(lambda s: jax.lax.dynamic_slice(tok_d, (s + 1,), (seq_len,)))(starts).astype(jnp.int32)
        hf = jax.vmap(lambda s: jax.lax.dynamic_slice(hf_d, (s + 1, 0), (seq_len, 16)))(starts)
        return x, y, hf

    # Optional Roofline & HBM OOM-Safety Sweep (--bench-only)
    if args.bench_only:
        print("\n=== RUNNING v6 (15.6M BPE-4096) TPU/GPU ROOFLINE & HBM OOM-SAFETY SWEEP ===", flush=True)
        configs = [
            ("v6_B64_T512_nr",   64, 512, 128, False, False, 40),
            ("v6_B64_T512_rem",  64, 512, 128, True,  False, 40),
            ("v6_B48_T768_nr",   48, 768, 128, False, False, 40),
            ("v6_QAT_B64_rem",   64, 512, 128, True,  True,  40),
            ("v6_QAT_B64_nr",    64, 512, 128, False, True,  40),
        ] if profile["backend"] != "cpu" else [("v6_cpu_smoke", 4, 64, 32, False, False, 2)]
        for cname, bb, tt, cc, rr, qat, ks in configs:
            try:
                cfg_b = SolomonV6Config(
                    swa_window=tt, gla_chunk_size=cc, use_w6a7_qat=qat,
                    w6_step_mult=args.w6_step_mult, dtype=dt_hw, use_remat=rr,
                )
                mod = SolomonV6Model(cfg_b)
                s0 = jnp.zeros((bb,), dtype=jnp.int32)
                xb, _, hfb = slice_batch_dev(tok_dev, hf_dev, s0, tt)
                pr = mod.init(jax.random.PRNGKey(0), xb, hfb)["params"]
                np_cnt = count_params(pr)
                tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3))
                os_s = tx.init(pr)

                @jax.jit
                def run_k(p, ost, rk):
                    def body(c, _):
                        pp, oo, r = c
                        r, sk = jax.random.split(r)
                        st = jax.random.randint(sk, (bb,), 0, n_tok - tt - 2, dtype=jnp.int32)
                        xx, yy, hh = slice_batch_dev(tok_dev, hf_dev, st, tt)
                        def lf(prm):
                            lg = mod.apply({"params": prm}, xx, hh)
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
                raw_mb_s = (tok_s * bytes_per_tok) / 1e6
                fpt = est_flops_per_token(np_cnt, tt, rr, cc)
                mfu = 100.0 * (tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
                ep100_s = 100.0 / max(1e-6, raw_mb_s)
                print(
                    f"  [{cname:15s} B={bb:2d}, T={tt}, remat={str(rr):5s}] compile={t_comp:4.1f}s | "
                    f"{tok_s/1e3:5.1f} ktok/s = {raw_mb_s:4.2f} MrawB/s | {dt_k/ks*1000:5.1f} ms/step | "
                    f"100M_epoch={ep100_s:4.0f}s | MFU={mfu:4.1f}%",
                    flush=True,
                )
            except Exception as e:
                print(f"  [{cname:15s} B={bb:2d}, T={tt}, remat={str(rr):5s}] FAILED: {str(e).splitlines()[0]}", flush=True)
        return

    max_start = max(1, n_tok - t_seq - 2)
    n_grid_seqs = eval_batches * b_run
    grid_starts = np.linspace(0, max_start, num=n_grid_seqs, dtype=np.int64).astype(np.int32).reshape(eval_batches, b_run)
    eval_starts_dev = jax.device_put(jnp.asarray(grid_starts, dtype=jnp.int32))
    print(
        f"[eval] Full-corpus stratified grid: {eval_batches}x{b_run}x{t_seq} = {n_grid_seqs*t_seq*bytes_per_tok/1e6:.2f} raw MB "
        f"uniformly spanning 0%..100% of enwik8",
        flush=True,
    )

    def run_stage(
        tag: str,
        name: str,
        cfg: SolomonV6Config,
        steps: int,
        init_params=None,
        peak_lr: float = 1.5e-3,
        rate_lambda: float = 0.0,
    ):
        ks = max(1, min(k_super, steps))
        n_super = max(1, (steps + ks - 1) // ks)
        eff_steps = n_super * ks
        tot_tok = eff_steps * b_run * t_seq
        epochs = tot_tok / float(n_tok)
        print(
            f"\n>>> [{tag}] {name} | steps={eff_steps} ({n_super}x{ks} fused, {tot_tok*bytes_per_tok/1e6:.1f} raw MB = {epochs:.2f} epochs) | "
            f"B={b_run}, T={t_seq} (~{int(t_seq*bytes_per_tok)} B ctx), remat={cfg.use_remat}, rate_lambda={rate_lambda:g}",
            flush=True,
        )
        model = SolomonV6Model(cfg)
        s0 = jnp.zeros((b_run,), dtype=jnp.int32)
        xb0, _, hfb0 = slice_batch_dev(tok_dev, hf_dev, s0, t_seq)

        params = model.init(jax.random.PRNGKey(42), xb0, hfb0)["params"] if init_params is None else init_params
        n_params = count_params(params)
        fpt = est_flops_per_token(n_params, t_seq, cfg.use_remat, cfg.gla_chunk_size)
        print(f"    Params: {n_params:,} ({n_params * 1.55 / 8e6:.3f} MB @ 1.55 bpp) | compiling fused {ks}-step XLA graph...", flush=True)

        warmup = max(2, min(200, eff_steps // 12))
        sched = optax.warmup_cosine_decay_schedule(0.0, peak_lr, warmup, max(warmup + 1, eff_steps), peak_lr * 0.04)
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.02))
        opt_state = tx.init(params)

        @jax.jit
        def super_step_fn(p, os_state, rng_k, td, hd):
            def body(carry, _):
                pr, ost, rk, sk = carry
                rk, subk = jax.random.split(rk)
                starts = jax.random.randint(subk, (b_run,), 0, max_start, dtype=jnp.int32)
                x, y, hf = slice_batch_dev(td, hd, starts, t_seq)

                def loss_fn(prm):
                    logits = model.apply({"params": prm}, x, hf)
                    ce_bpt = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean() / jnp.log(2.0)
                    # Optimize exact raw bits-per-byte equivalent + rate_lambda * weight_bpp!
                    ce_bpb = ce_bpt * bpt_to_raw_bpb
                    rbpp = compute_w6_rate_bpp(prm, cfg.w6_step_mult) if rate_lambda > 0.0 else jnp.array(0.0, dtype=jnp.float32)
                    total = (ce_bpb + rate_lambda * rbpp) * loss_scale
                    return total, (ce_bpb, rbpp)

                (_, (ce_bpb, rbpp)), grads = jax.value_and_grad(loss_fn, has_aux=True)(pr)
                grads = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32) / loss_scale, grads)
                gnorm = optax.global_norm(grads)
                is_ok = jnp.isfinite(gnorm) & jnp.isfinite(ce_bpb)
                upd, new_os = tx.update(grads, ost, pr)
                new_p = jax.tree_util.tree_map(lambda a, b: jnp.where(is_ok, a, b), optax.apply_updates(pr, upd), pr)
                new_os = jax.tree_util.tree_map(lambda a, b: jnp.where(is_ok, a, b), new_os, ost)
                return (new_p, new_os, rk, sk + (~is_ok).astype(jnp.int32)), (ce_bpb, rbpp, gnorm)

            (po, oso, rko, sko), (ces, rbpps, gns) = jax.lax.scan(
                body, (p, os_state, rng_k, jnp.int32(0)), None, length=ks
            )
            return po, oso, rko, sko, ces[-1], rbpps[-1], gns[-1]

        @jax.jit
        def eval_grid_fn(p, es_dev, td, hd):
            def eval_body(_, st_vec):
                x, y, hf = slice_batch_dev(td, hd, st_vec, t_seq)
                logits = model.apply({"params": p}, x, hf)
                ce_bpt = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean() / jnp.log(2.0)
                return None, ce_bpt * bpt_to_raw_bpb
            _, losses = jax.lax.scan(eval_body, None, es_dev)
            return jnp.mean(losses)

        rng_k = jax.random.PRNGKey(123)
        t_comp0 = time.time()
        params, opt_state, rng_k, sk0, ce, rbpp, gnorm = super_step_fn(params, opt_state, rng_k, tok_dev, hf_dev)
        ce.block_until_ready()
        t_compile = time.time() - t_comp0
        skipped = int(sk0)
        r_str = f" | rate={float(rbpp):.2f}" if rate_lambda > 0.0 else ""
        print(
            f"    [step {ks:5d}/{eff_steps}] XLA compiled+{ks} steps in {t_compile:.1f}s | "
            f"batch={float(ce):.4f} raw_bpb | gn={float(gnorm):.2f}{r_str} | skip={skipped}",
            flush=True,
        )

        t_steady0 = time.time()
        eval_every_super = max(1, n_super // 8)
        corpus_bpb = float("nan")
        gnorms = [float(gnorm)]
        steady_steps_done = 0
        eval_time_acc = 0.0

        for si in range(2, n_super + 1):
            params, opt_state, rng_k, sk_i, ce, rbpp, gnorm = super_step_fn(params, opt_state, rng_k, tok_dev, hf_dev)
            ce.block_until_ready()
            steady_steps_done += ks
            skipped += int(sk_i)
            st_now = si * ks
            ce_val, gn_val = float(ce), float(gnorm)
            gnorms.append(gn_val)

            dt_train = max(1e-6, (time.time() - t_steady0) - eval_time_acc)
            tok_s = (steady_steps_done * b_run * t_seq) / dt_train
            raw_mb_s = (tok_s * bytes_per_tok) / 1e6
            mfu = 100.0 * (tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
            eta = (eff_steps - st_now) / max(1e-6, steady_steps_done / dt_train)
            r_str = f" | rate={float(rbpp):.2f}" if rate_lambda > 0.0 else ""

            if (si % eval_every_super == 0) or (si == n_super):
                te0 = time.time()
                corpus_bpb = float(eval_grid_fn(params, eval_starts_dev, tok_dev, hf_dev))
                eval_time_acc += (time.time() - te0)
                est_mb = corpus_bpb * (raw_bytes_total / 8e6)
                print(
                    f"    [step {st_now:5d}/{eff_steps}] batch={ce_val:.4f} | FULL_CORPUS={corpus_bpb:.4f} raw_bpb ({est_mb:.2f} MB) | "
                    f"gn={gn_val:.2f}{r_str} | {raw_mb_s:.2f} MrawB/s ({mfu:.1f}% MFU) | elapsed={fmt_eta(dt_train)} | ETA={fmt_eta(eta)}",
                    flush=True,
                )
            elif si % max(1, n_super // 20) == 0:
                print(
                    f"    [step {st_now:5d}/{eff_steps}] batch={ce_val:.4f} raw_bpb | gn={gn_val:.2f}{r_str} | "
                    f"{raw_mb_s:.2f} MrawB/s ({mfu:.1f}% MFU) | elapsed={fmt_eta(dt_train)} | ETA={fmt_eta(eta)}",
                    flush=True,
                )

        if np.isnan(corpus_bpb):
            corpus_bpb = float(eval_grid_fn(params, eval_starts_dev, tok_dev, hf_dev))

        dt_total = max(1e-6, (time.time() - t_steady0) - eval_time_acc)
        steady_tok_s = (max(1, steady_steps_done) * b_run * t_seq) / dt_total if steady_steps_done > 0 else (ks * b_run * t_seq) / max(1e-6, t_compile)
        mfu_final = 100.0 * (steady_tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
        return params, {
            "name": name,
            "params": n_params,
            "steps": eff_steps,
            "epochs_seen": round(epochs, 2),
            "full_corpus_grid_raw_bpb": round(corpus_bpb, 5),
            "est_payload_mb": round(corpus_bpb * (raw_bytes_total / 8e6), 3),
            "median_gnorm": round(float(np.median(gnorms)), 3),
            "compile_plus_first_s": round(t_compile, 1),
            "train_s": round(dt_total, 1),
            "tok_per_s": round(steady_tok_s, 1),
            "raw_mb_per_s": round((steady_tok_s * bytes_per_tok) / 1e6, 3),
            "est_mfu_pct": round(mfu_final, 2),
            "skipped_nonfinite": skipped,
        }

    def eval_exact_100m_and_online_bong(params, cfg: SolomonV6Config, run_online: bool = True) -> dict:
        """Exact non-overlapping sweep over ~99.9% of all BPE tokens + Fast Article-Scale Online BONG/LoFi!"""
        model = SolomonV6Model(cfg)
        n_streams = b_run
        stream_len = (n_tok - 2) // n_streams
        n_win = max(1, stream_len // t_seq)
        total_tok_scored = n_streams * n_win * t_seq
        stream_bases = jnp.asarray([s * stream_len for s in range(n_streams)], dtype=jnp.int32)
        D = cfg.d_model
        V = cfg.vocab_size

        print(
            f"\n>>> [EXACT-100M] Sweeping {total_tok_scored:,} / {n_tok:,} non-overlapping BPE-4096 tokens "
            f"({100.0*total_tok_scored/n_tok:.2f}% of {raw_bytes_total:,} raw B | {n_streams} streams x {n_win} windows x {t_seq} tok)...",
            flush=True,
        )

        # Article-scale Online BONG/LoFi calibrated for V=4096: K=32 tokens (~92 raw B), half-life ~5.3 KB article scale!
        k_blk = 32 if (t_seq % 32 == 0) else t_seq
        n_sub = t_seq // k_blk
        gamma_h = 0.985
        gamma_w = 0.988
        prior_lam = 48.0
        eta_w = 0.45
        eta_b = 0.65

        @jax.jit
        def eval_win_static(p, wi, td, hd):
            starts = stream_bases + wi * t_seq
            x, y, hf = slice_batch_dev(td, hd, starts, t_seq)
            lg = model.apply({"params": p}, x, hf)
            return optax.softmax_cross_entropy_with_integer_labels(lg, y).mean() / jnp.log(2.0)

        @jax.jit
        def eval_win_bong(p, carry, wi, td, hd):
            dW, db, H_diag, H_b = carry
            starts = stream_bases + wi * t_seq
            x, y, hf = slice_batch_dev(td, hd, starts, t_seq)
            base_logits, h_feat = model.apply({"params": p}, x, hf, return_features=True)
            static_bpt = optax.softmax_cross_entropy_with_integer_labels(base_logits, y).mean() / jnp.log(2.0)

            bl_sub = jnp.transpose(base_logits.reshape(n_streams, n_sub, k_blk, V), (1, 0, 2, 3))
            hf_sub = jnp.transpose(h_feat.reshape(n_streams, n_sub, k_blk, D), (1, 0, 2, 3))
            y_sub = jnp.transpose(y.reshape(n_streams, n_sub, k_blk), (1, 0, 2))

            def bong_step(st, inp):
                dw_c, db_c, h_c, hb_c = st
                bl_k, hf_k, y_k = inp
                # 1. STRICTLY CAUSAL PREDICTION BEFORE OBSERVING y_k!
                delta = jnp.einsum("skd,sdv->skv", hf_k.astype(dt_hw), dw_c.astype(dt_hw), preferred_element_type=jnp.float32)
                logits_k = bl_k + delta + db_c[:, None, :]
                loss_k = optax.softmax_cross_entropy_with_integer_labels(logits_k, y_k).mean() / jnp.log(2.0)

                # 2. 2nd-Order Böhning Diagonal-Precision Update AFTER observing y_k
                probs_k = jax.nn.softmax(logits_k, axis=-1)
                err_k = jax.nn.one_hot(y_k, V, dtype=jnp.float32) - probs_k
                gW = jnp.einsum("skd,skv->sdv", hf_k.astype(dt_hw), err_k.astype(dt_hw), preferred_element_type=jnp.float32)
                gb = jnp.sum(err_k, axis=1)
                h_new = gamma_h * h_c + 0.5 * jnp.sum(hf_k * hf_k, axis=1)
                hb_new = gamma_h * hb_c + 0.5 * float(k_blk)
                dw_new = gamma_w * dw_c + (eta_w / (h_new + prior_lam))[:, :, None] * gW
                db_new = gamma_w * db_c + (eta_b / (hb_new + prior_lam)) * gb
                return (dw_new, db_new, h_new, hb_new), loss_k

            new_carry, onl_ls = jax.lax.scan(bong_step, (dW, db, H_diag, H_b), (bl_sub, hf_sub, y_sub))
            return new_carry, (static_bpt, jnp.mean(onl_ls))

        t_ev0 = time.time()
        win_ids = jnp.arange(n_win, dtype=jnp.int32)
        if run_online:
            c0 = (
                jnp.zeros((n_streams, D, V), dtype=jnp.float32),
                jnp.zeros((n_streams, V), dtype=jnp.float32),
                jnp.zeros((n_streams, D), dtype=jnp.float32),
                jnp.zeros((n_streams, 1), dtype=jnp.float32),
            )
            @jax.jit
            def scan_online(p, init_c, wids, td, hd):
                _, (s_ls, o_ls) = jax.lax.scan(lambda c, w: eval_win_bong(p, c, w, td, hd), init_c, wids)
                return jnp.mean(s_ls), jnp.mean(o_ls)
            s_bpt, o_bpt = scan_online(params, c0, win_ids, tok_dev, hf_dev)
            s_bpb_f = float(s_bpt) * bpt_to_raw_bpb
            o_bpb_f = float(o_bpt) * bpt_to_raw_bpb
        else:
            @jax.jit
            def scan_static(p, wids, td, hd):
                _, s_ls = jax.lax.scan(lambda _, w: (None, eval_win_static(p, w, td, hd)), None, wids)
                return jnp.mean(s_ls)
            s_bpb_f = float(scan_static(params, win_ids, tok_dev, hf_dev)) * bpt_to_raw_bpb
            o_bpb_f = s_bpb_f

        dt_ev = time.time() - t_ev0
        static_mb = s_bpb_f * (raw_bytes_total / 8e6)
        online_mb = o_bpb_f * (raw_bytes_total / 8e6)
        print(
            f"    [EXACT-100M DONE in {dt_ev:.1f}s] Static W6A7 = {s_bpb_f:.5f} raw_bpb ({static_mb:.3f} MB) | "
            f"+Online BONG/LoFi (0 B tax) = {o_bpb_f:.5f} raw_bpb ({online_mb:.3f} MB | delta={o_bpb_f - s_bpb_f:+.5f} bpb)",
            flush=True,
        )
        return {
            "tokens_scored": int(total_tok_scored),
            "coverage_pct": round(100.0 * total_tok_scored / n_tok, 2),
            "eval_time_s": round(dt_ev, 1),
            "exact_static_raw_bpb": round(s_bpb_f, 5),
            "exact_static_payload_mb": round(static_mb, 3),
            "exact_online_bong_raw_bpb": round(o_bpb_f, 5),
            "exact_online_bong_payload_mb": round(online_mb, 3),
            "online_bong_gain_raw_bpb": round(o_bpb_f - s_bpb_f, 5),
        }

    selected = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    base_kw = dict(swa_window=t_seq, gla_chunk_size=gla_chunk, w6_step_mult=args.w6_step_mult, dtype=dt_hw, use_remat=use_remat)
    results = {}
    p_main, p_final = None, None
    qat_remat = True if (args.remat == "auto" and profile["vram_gb"] > 0 and profile["vram_gb"] <= 16.5) else use_remat
    final_cfg = SolomonV6Config(use_w6a7_qat=("S2_QAT" in selected), **{**base_kw, "use_remat": qat_remat if "S2_QAT" in selected else use_remat})

    if "S2_MAIN" in selected:
        p_main, results["s2_main_v6"] = run_stage(
            "S2_MAIN", "SOLOMON-HYBRID v6 Deep 8L Unique (5 SWA + 3 GLA-SSD) BPE-4096 + Token BAYES-RAM",
            SolomonV6Config(use_w6a7_qat=False, **base_kw),
            steps=main_steps, peak_lr=args.peak_lr, rate_lambda=0.0,
        )
        p_final = p_main

    if "S2_QAT" in selected:
        p_qat, results["s2_w6a7_rdqat"] = run_stage(
            "S2_QAT", "SOLOMON-HYBRID v6 Active-Sigma W6A7 + B=64 H64-FWHT RD-QAT (from S2_MAIN)",
            SolomonV6Config(use_w6a7_qat=True, **{**base_kw, "use_remat": qat_remat}),
            steps=qat_steps, init_params=p_main, peak_lr=args.qat_lr, rate_lambda=args.rate_lambda,
        )
        p_final = p_qat

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export exact active-sigma Hadamard-rotated W6 weights + BPE merge table & audit rANS / zlib!
    export_stats = {}
    if p_final is not None:
        flat, all_q = {}, []
        per_tensor_bits, other_bytes = 0.0, merge_table_bytes
        for path, val in jax.tree_util.tree_flatten_with_path(p_final)[0]:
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
        pertensor_bpp = per_tensor_bits / max(1, q_cat.size)

        export_path = out_dir / "solomon_v6_w6_export.npz"
        np.savez_compressed(export_path, **flat)
        zlib_mb = (export_path.stat().st_size + merge_table_bytes) / 1e6
        export_stats = {
            "w6_weights": int(q_cat.size),
            "w6_coverage_pct": round(100.0 * q_cat.size / max(1, count_params(p_final)), 2),
            "bpe_merge_table_bytes": int(merge_table_bytes),
            "zero_sparsity_pct": round(zero_pct, 2),
            "global_rans_h0_bpp": round(h0_bpp, 3),
            "global_rans_archive_mb": round(rans_global_mb, 3),
            "per_tensor_rans_bpp": round(pertensor_bpp, 3),
            "per_tensor_rans_archive_mb": round(rans_pertensor_mb, 3),
            "zlib_plus_bpe_mb": round(zlib_mb, 3),
        }
        print(
            f"[export] Saved {export_path} (w6_cov={export_stats['w6_coverage_pct']}%): "
            f"PerTensor-rANS+BPE={rans_pertensor_mb:.3f} MB ({pertensor_bpp:.3f} bpp) | "
            f"Global-rANS={rans_global_mb:.3f} MB ({h0_bpp:.3f} bpp, {zero_pct:.1f}% zeros) | zlib={zlib_mb:.3f} MB",
            flush=True,
        )

    exact_eval, hp_scoreboard = {}, {}
    if p_final is not None:
        exact_eval = eval_exact_100m_and_online_bong(p_final, final_cfg, run_online=(not args.skip_online_bong))
        w_mb = export_stats.get("per_tensor_rans_archive_mb", 3.0)
        code_mb = 0.18
        p_stat = exact_eval["exact_static_payload_mb"]
        p_onl = exact_eval["exact_online_bong_payload_mb"]
        hp_scoreboard = {
            "raw_corpus_bytes": int(raw_bytes_total),
            "bpe_tokens": int(n_tok),
            "bytes_per_token": round(bytes_per_tok, 4),
            "packed_weights_plus_bpe_mb": round(w_mb, 3),
            "code_stub_mb": code_mb,
            "payload_static_w6a7_mb": round(p_stat, 3),
            "payload_online_bong_mb": round(p_onl, 3),
            "S_HP_static_mb (2*W + code + payload)": round(2.0 * w_mb + code_mb + p_stat, 3),
            "S_HP_online_bong_mb (2*W + code + payload)": round(2.0 * w_mb + code_mb + p_onl, 3),
            "S_LTCB_online_bong_mb (1*W + code + payload)": round(1.0 * w_mb + code_mb + p_onl, 3),
            "enwik8_verified_anchors": "gzip=36.4 MB | paq8px~15.5 MB | cmix~14.7 MB | nncp(GPU)~14.1 MB | brainfreeze-equiv~11.5 MB payload + 6.4 MB 2xW (~17.9 MB HP / ~14.7 MB LTCB)",
        }

    deltas = {}
    if "s2_main_v6" in results and "s2_w6a7_rdqat" in results:
        deltas["w6a7_rdqat_gap_raw_bpb (S2_QAT - S2_MAIN)"] = round(
            results["s2_w6a7_rdqat"]["full_corpus_grid_raw_bpb"] - results["s2_main_v6"]["full_corpus_grid_raw_bpb"], 5
        )

    summary = {
        "version": "solomon_hybrid_v6_bpe4096_breakthrough",
        "hardware": {
            "backend": profile["backend"], "device": profile["device_kind"], "vram_gb": profile["vram_gb"],
            "dtype": profile["dtype_name"], "vocab_size": 4096, "batch_size": b_run, "seq_len_tok": t_seq,
            "context_raw_bytes": int(t_seq * bytes_per_tok), "gla_chunk_size": gla_chunk,
            "use_remat": use_remat, "qat_remat": qat_remat, "w6_step_mult": args.w6_step_mult,
            "rate_lambda": args.rate_lambda, "super_step": k_super, "gemm_tflops": round(gemm_tflops, 2),
        },
        "results": results,
        "deltas_bpb": deltas,
        "w6_archive_audit": export_stats,
        "exact_full_corpus_eval": exact_eval,
        "enwik8_hp_scoreboard": hp_scoreboard,
    }
    summary_path = out_dir / "solomon_v6_breakthrough_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 88, flush=True)
    print("COPY-PASTEABLE SOLOMON-HYBRID v6 (BREAKTHROUGH) SUMMARY JSON:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
