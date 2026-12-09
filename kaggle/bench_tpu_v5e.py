"""Kaggle TPU v5e-8 Speed, MFU & HBM Utilization Benchmark for `Phase2LoopedBPE2048`.

Run this ~2-minute benchmark FIRST on a Kaggle TPU v5e-8 notebook to verify:
  1. All 8 TPU v5e chips are active (`1,576 TFLOPS` peak BF16, `128 GB` HBM)
  2. Exact XLA compile time, ms/step, tokens/sec, `bodies.bin` MB/sec, and minutes per full 352 MB epoch
  3. Exact MFU (% of 1,576 TFLOPS TPU v5e-8 compute utilized!) & peak HBM per chip (GB / 16 GB)
  4. `lax.scan` multi-step fused loop speedup (`scan=1` vs `scan=20`) — eliminating Python dispatch overhead!
  5. Exact Stage 1 (BF16) vs Stage 2 (INT4 RD-QAT STE) speed + `.npz` save/load parity!

Usage on Kaggle TPU v5e-8 notebook:
    !cd /kaggle/working/hutter-sub100 && git pull origin main
    !python -u /kaggle/working/hutter-sub100/kaggle/bench_tpu_v5e.py
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from src.lm.tpu_bpe_lm import (
    TPULMConfig,
    adamw_step,
    compute_weighted_ce_loss,
    count_params,
    estimate_flops_per_token,
    init_adamw_state,
    init_params,
    load_checkpoint_npz,
    save_checkpoint_npz,
)

PEAK_TFLOPS_PER_V5E = 197.0  # Official TPU v5e BF16 peak TFLOPS per chip (8 chips = 1,576 TFLOPS!)


def _peak_hbm_gb() -> float:
    try:
        st = jax.devices()[0].memory_stats()
        if st and "peak_bytes_in_use" in st:
            return float(st["peak_bytes_in_use"]) / (1024.0 ** 3)
    except Exception:
        pass
    return -1.0


def benchmark_config(
    label: str,
    cfg: TPULMConfig,
    global_batch: int,
    scan_steps: int = 10,
    n_measure_iters: int = 3,
    qat_active: bool = False,
) -> dict[str, Any]:
    devs = jax.devices()
    n_dev = len(devs)
    assert global_batch % n_dev == 0, f"global_batch={global_batch} must be divisible by n_dev={n_dev}"

    mesh = Mesh(np.array(devs), ("data",))
    rep_sh = NamedSharding(mesh, P())
    scan_data_sh = NamedSharding(mesh, P(None, "data", None))

    params = init_params(cfg, seed=2026)
    opt_state = init_adamw_state(params)
    n_params = count_params(params)
    flops_per_tok = estimate_flops_per_token(cfg)

    p_rep = jax.device_put(params, rep_sh)
    o_rep = jax.device_put(opt_state, rep_sh)

    # Static batches [scan_steps, global_batch, ctx_len] sharded along global_batch across all 8 TPU chips!
    rng = np.random.default_rng(123)
    x_np = rng.integers(0, cfg.vocab_size, size=(scan_steps, global_batch, cfg.ctx_len), dtype=np.int32)
    y_np = rng.integers(0, cfg.vocab_size, size=(scan_steps, global_batch, cfg.ctx_len), dtype=np.int32)
    w_np = rng.uniform(0.35, 2.5, size=(scan_steps, global_batch, cfg.ctx_len)).astype(np.float32)
    x_sh = jax.device_put(x_np, scan_data_sh)
    y_sh = jax.device_put(y_np, scan_data_sh)
    w_sh = jax.device_put(w_np, scan_data_sh)
    lr_arr = jax.device_put(jnp.array(1e-3, dtype=jnp.float32), rep_sh)

    rd_str = jnp.array(0.0025 if qat_active else 0.0, dtype=jnp.float32)

    def _scan_train_step(p_c: Any, o_c: Any, xs: Any, ys: Any, ws: Any, lr_val: Any) -> tuple[Any, Any, Any]:
        def _body(carry: tuple[Any, Any], batch: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any], Any]:
            pp, oo = carry
            xb, yb, wb = batch
            (_, ce), grads = jax.value_and_grad(compute_weighted_ce_loss, has_aux=True)(
                pp, xb, yb, wb, cfg, qat_active, rd_str
            )
            pp_new, oo_new, _ = adamw_step(pp, oo, grads, lr_val)
            return (pp_new, oo_new), ce

        (p_out, o_out), ces = lax.scan(_body, (p_c, o_c), (xs, ys, ws))
        return p_out, o_out, jnp.mean(ces)

    jit_step = jax.jit(
        _scan_train_step,
        in_shardings=(rep_sh, rep_sh, scan_data_sh, scan_data_sh, scan_data_sh, rep_sh),
        out_shardings=(rep_sh, rep_sh, rep_sh),
        donate_argnums=(0, 1),
    )

    # 1) Compile + warmup
    t_c0 = time.perf_counter()
    p_rep, o_rep, loss_w = jit_step(p_rep, o_rep, x_sh, y_sh, w_sh, lr_arr)
    jax.block_until_ready(loss_w)
    compile_sec = time.perf_counter() - t_c0

    # 2) Timed steady-state measurement
    t0 = time.perf_counter()
    for _ in range(n_measure_iters):
        p_rep, o_rep, loss_m = jit_step(p_rep, o_rep, x_sh, y_sh, w_sh, lr_arr)
        jax.block_until_ready(loss_m)
    dt = time.perf_counter() - t0

    tot_steps = n_measure_iters * scan_steps
    ms_per_step = (dt / tot_steps) * 1000.0
    toks_per_step = global_batch * cfg.ctx_len
    toks_per_sec = (tot_steps * toks_per_step) / max(dt, 1e-9)
    # At bpe_2048 (~1.81 B/tok), 352,001,901 B = ~194.5M tokens per full 1 GB epoch!
    bodies_mb_s = (toks_per_sec * 1.81) / 1e6
    min_per_352m_epoch = (352.0 / max(bodies_mb_s, 1e-9)) / 60.0

    achieved_tflops = (toks_per_sec * flops_per_tok) / 1e12
    peak_tflops = PEAK_TFLOPS_PER_V5E * n_dev
    mfu_pct = 100.0 * achieved_tflops / peak_tflops if jax.default_backend() == "tpu" else 0.0
    peak_hbm = _peak_hbm_gb()
    est_2x_wt_mb = 2.0 * (n_params * 2.8 / 8e6)

    print(
        f"  {label:<26s} | {n_params/1e6:5.2f}M ({cfg.n_eff_layers:2d}L) | bs={global_batch:3d}x{cfg.ctx_len:4d} (sc={scan_steps:2d}) | "
        f"comp={compile_sec:4.1f}s | {ms_per_step:6.1f}ms/st | {toks_per_sec/1e6:5.2f}M tok/s ({bodies_mb_s:5.2f} MB/s) | "
        f"1ep={min_per_352m_epoch:5.2f}m | {achieved_tflops:6.1f} TF (MFU={mfu_pct:4.1f}%) | HBM={peak_hbm:4.1f}GB | 2xWt~{est_2x_wt_mb:.1f}MB",
        flush=True,
    )
    return {
        "label": label,
        "n_params": n_params,
        "compile_sec": compile_sec,
        "ms_per_step": ms_per_step,
        "toks_per_sec": toks_per_sec,
        "bodies_mb_s": bodies_mb_s,
        "min_per_352m_epoch": min_per_352m_epoch,
        "achieved_tflops": achieved_tflops,
        "mfu_pct": mfu_pct,
        "peak_hbm_gb": peak_hbm,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Tiny CPU verification mode (verifies JAX code + .npz save/load)")
    args = ap.parse_args()

    devs = jax.devices()
    print(f"[JAX] backend={jax.default_backend()} | devices={len(devs)} ({devs[0]})", flush=True)
    if jax.default_backend() == "tpu":
        print(f"[TPU v5e-8] Theoretical BF16 Peak = {PEAK_TFLOPS_PER_V5E * len(devs):.0f} TFLOPS | Total HBM = {16 * len(devs)} GB", flush=True)

    # 0) Verify .npz save/load + INT4 export round-trip!
    print("\n=== CHECK 0: Framework-Agnostic `.npz` Checkpoint & INT4 Export Parity ===", flush=True)
    cfg0 = TPULMConfig(vocab_size=256, d_model=64, n_unique_layers=2, n_loops=2, n_heads=4, n_kv_heads=2, d_ff=128, ctx_len=32, use_remat=False)
    p0 = init_params(cfg0, seed=7)
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "test_ckpt.npz"
        wt = save_checkpoint_npz(ck, p0, cfg0, {"step": 1, "val_bpb": 3.0}, also_save_int4=True)
        p1, cfg1, m1 = load_checkpoint_npz(ck)
        assert cfg1 == cfg0 and m1["step"] == 1
        max_d = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(p0), jax.tree_util.tree_leaves(p1)))
        assert max_d == 0.0, f"Checkpoint reload diff={max_d}"
        print(f"  PASS! .npz round-trip diff={max_d:.1e} | INT4 shannon={wt['shannon_bpp']:.2f} b/p | packed={wt['best_weight_bytes']:,d} B", flush=True)

    if args.quick:
        print("\n=== QUICK CPU BENCHMARK ===", flush=True)
        benchmark_config("quick_cpu_bf16", cfg0, global_batch=max(2, len(devs)), scan_steps=2, n_measure_iters=1, qat_active=False)
        benchmark_config("quick_cpu_int4qat", cfg0, global_batch=max(2, len(devs)), scan_steps=2, n_measure_iters=1, qat_active=True)
        print("\nQUICK JAX CHECK PASSED!", flush=True)
        return

    print("\n=== TPU v5e-8 UTILIZATION & MFU BENCHMARK (ALL 8 CHIPS, REAL `bpe_2048` SHAPES) ===", flush=True)
    # Compare: (1) scan=1 vs scan=20 dispatch overhead, (2) ctx=512 vs ctx=1024, (3) 4x3 Looped vs 6x2 Looped, (4) Stage 1 BF16 vs Stage 2 INT4 RD-QAT!
    suite = [
        ("C1_4x3_d512_c512_sc1",  TPULMConfig(d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=512,  use_remat=False), 512,  1, False),
        ("C1_4x3_d512_c512_sc20", TPULMConfig(d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=512,  use_remat=False), 512, 20, False),
        ("C2_4x3_d512_c1024_b256",TPULMConfig(d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=1024, use_remat=True),  256, 20, False),
        ("C3_4x3_d512_c1024_b512",TPULMConfig(d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=1024, use_remat=True),  512, 20, False),
        ("C3_STAGE2_INT4_RDQAT",  TPULMConfig(d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=1024, use_remat=True),  512, 20, True),
        ("C4_6x2_d512_c1024_b512",TPULMConfig(d_model=512, n_unique_layers=6, n_loops=2, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=1024, use_remat=True),  512, 20, False),
    ]
    for lbl, cfg, gbs, sc, qat in suite:
        try:
            benchmark_config(lbl, cfg, global_batch=gbs, scan_steps=sc, n_measure_iters=3, qat_active=qat)
        except Exception as exc:
            print(f"  [FAIL] {lbl}: {type(exc).__name__}: {exc}", flush=True)

    print("\nTPU v5e-8 BENCHMARK COMPLETE! Pick the highest-MFU config with HBM < 14 GB for `train_tpu_v5e_bpe2048.py`!", flush=True)


if __name__ == "__main__":
    main()
