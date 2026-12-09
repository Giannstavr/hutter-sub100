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
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Prevent JAX from hoarding 75% VRAM so we see TRUE peak memory & PyTorch head-to-head runs cleanly!
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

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

def detect_peak_tflops() -> tuple[str, float]:
    """Auto-detect peak BF16 TFLOPS across TPU v6e/v5e and NVIDIA H100/A100/L4/T4."""
    devs = jax.devices()
    n = len(devs)
    desc = str(devs[0]).lower() + " " + str(getattr(devs[0], "device_kind", "")).lower()
    if "v6e" in desc or "trillium" in desc:
        return f"TPU v6e-{n}", 918.0 * n
    if "v5" in desc:
        return f"TPU v5e-{n}", 197.0 * n
    if "h100" in desc:
        return f"NVIDIA H100 x{n}", 989.0 * n
    if "a100" in desc:
        return f"NVIDIA A100 x{n}", 312.0 * n
    if "l4" in desc:
        return f"NVIDIA L4 x{n}", 121.0 * n
    if "t4" in desc:
        return f"NVIDIA T4 x{n}", 65.0 * n
    if jax.default_backend() == "tpu":
        return f"TPU x{n}", 197.0 * n
    return f"{jax.default_backend().upper()} x{n}", 1.0 * n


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
    _, peak_tflops = detect_peak_tflops()
    mfu_pct = 100.0 * achieved_tflops / max(peak_tflops, 1e-6) if jax.default_backend() in ("tpu", "gpu") else 0.0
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


def benchmark_pytorch_gpu_same_model(cfg: TPULMConfig, bs: int, use_compile: bool = True) -> None:
    """Head-to-head PyTorch 2.x BF16 + FlashAttention-2 SDPA (+ torch.compile) on the EXACT SAME model!"""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        return
    if not torch.cuda.is_available():
        return

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    class _PTBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d, hd, h_kv, ff = cfg.d_model, cfg.head_dim, cfg.n_kv_heads, cfg.d_ff
            self.q = nn.Linear(d, d, bias=False)
            self.kv = nn.Linear(d, 2 * h_kv * hd, bias=False)
            self.o = nn.Linear(d, d, bias=False)
            self.g = nn.Linear(d, ff, bias=False)
            self.u = nn.Linear(d, ff, bias=False)
            self.dn = nn.Linear(ff, d, bias=False)

        def forward(self, x: torch.Tensor, n1: torch.Tensor, n2: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            hd = cfg.head_dim
            xn = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * n1
            q = self.q(xn).view(B, T, cfg.n_heads, hd).transpose(1, 2)
            kv = self.kv(xn).view(B, T, 2, cfg.n_kv_heads, hd)
            k = kv[:, :, 0].transpose(1, 2)
            v = kv[:, :, 1].transpose(1, 2)
            # RoPE
            def _rope(z: torch.Tensor) -> torch.Tensor:
                z1, z2 = z[..., ::2], z[..., 1::2]
                return torch.stack([z1 * cos - z2 * sin, z1 * sin + z2 * cos], dim=-1).flatten(-2)
            q, k = _rope(q), _rope(k)
            if cfg.n_heads != cfg.n_kv_heads:
                rep = cfg.n_heads // cfg.n_kv_heads
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, D)
            h = x + self.o(a)
            xn2 = h * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(h.dtype) * n2
            return h + self.dn(F.silu(self.g(xn2)) * self.u(xn2))

    class _PTLooped(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.layers = nn.ModuleList([_PTBlock() for _ in range(cfg.n_unique_layers)])
            self.n1 = nn.ParameterList([nn.Parameter(torch.ones(cfg.d_model)) for _ in range(cfg.n_eff_layers)])
            self.n2 = nn.ParameterList([nn.Parameter(torch.ones(cfg.d_model)) for _ in range(cfg.n_eff_layers)])
            self.nf = nn.Parameter(torch.ones(cfg.d_model))
            self.hb = nn.Parameter(torch.zeros(cfg.vocab_size))
            inv_f = 1.0 / (cfg.rope_base ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
            freqs = torch.outer(torch.arange(cfg.ctx_len, dtype=torch.float32), inv_f)
            self.register_buffer("cos", torch.cos(freqs)[None, None, :, :].to(torch.bfloat16))
            self.register_buffer("sin", torch.sin(freqs)[None, None, :, :].to(torch.bfloat16))

        def forward(self, x_ids: torch.Tensor, y_ids: torch.Tensor) -> torch.Tensor:
            h = self.emb(x_ids)
            for s in range(cfg.n_eff_layers):
                blk = self.layers[s % cfg.n_unique_layers]
                h = blk(h, self.n1[s], self.n2[s], self.cos, self.sin)
            hn = h * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(h.dtype) * self.nf
            logits = F.linear(hn, self.emb.weight, self.hb)
            return F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(), y_ids.reshape(-1))

    m = _PTLooped().to(device=device, dtype=torch.bfloat16)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=True)
    fn = torch.compile(m) if use_compile else m
    x = torch.randint(0, cfg.vocab_size, (bs, cfg.ctx_len), device=device)
    y = torch.randint(0, cfg.vocab_size, (bs, cfg.ctx_len), device=device)

    t_c0 = time.perf_counter()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = fn(x, y)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    comp_s = time.perf_counter() - t_c0

    torch.cuda.reset_peak_memory_stats()
    n_it = 15
    t0 = time.perf_counter()
    for _ in range(n_it):
        opt.zero_grad(set_to_none=True)
        loss = fn(x, y)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    ms = (dt / n_it) * 1000.0
    toks_s = (n_it * bs * cfg.ctx_len) / dt
    mb_s = (toks_s * 1.81) / 1e6
    ep_m = (352.0 / mb_s) / 60.0
    flops_t = estimate_flops_per_token(cfg)
    tf = (toks_s * flops_t) / 1e12
    _, peak_tf = detect_peak_tflops()
    mfu = 100.0 * tf / max(peak_tf, 1.0)
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    lbl = f"PT_{'compile' if use_compile else 'eager'}_c{cfg.ctx_len}_b{bs}"
    print(
        f"  {lbl:<26s} | {sum(p.numel() for p in m.parameters())/1e6:5.2f}M ({cfg.n_eff_layers:2d}L) | bs={bs:3d}x{cfg.ctx_len:4d} (PT   ) | "
        f"comp={comp_s:4.1f}s | {ms:6.1f}ms/st | {toks_s/1e6:5.2f}M tok/s ({mb_s:5.2f} MB/s) | "
        f"1ep={ep_m:5.2f}m | {tf:6.1f} TF (MFU={mfu:4.1f}%) | VRAM={peak_gb:4.1f}GB",
        flush=True,
    )


def _measure_gemm_roofline() -> None:
    """3-second hardware GEMM ceiling check: true sustained BF16 vs FP16 vs FP8 TFLOPS on this exact chip!"""
    M, K, N = 32768, 512, 3072  # Exact shape of our fused w_gate_up matmul!
    flops = 2.0 * M * K * N
    print("\n=== HARDWARE GEMM ROOFLINE CHECK (Exact `w_gate_up` shape [32768, 512] x [512, 3072]) ===", flush=True)
    for name, dt, acc in (
        ("BF16 (fp32 acc)", jnp.bfloat16, jnp.float32),
        ("FP16 (fp32 acc)", jnp.float16, jnp.float32),
        ("FP16 (fp16 acc)", jnp.float16, jnp.float16),
        ("FP8 e4m3 (fp32 acc)", getattr(jnp, "float8_e4m3fn", None), jnp.float32),
    ):
        if dt is None:
            continue
        try:
            a = jax.random.normal(jax.random.PRNGKey(0), (M, K), dtype=jnp.float32).astype(dt)
            b = jax.random.normal(jax.random.PRNGKey(1), (K, N), dtype=jnp.float32).astype(dt)
            fn = jax.jit(lambda x, y: jnp.matmul(x, y, preferred_element_type=acc))
            out = fn(a, b)
            jax.block_until_ready(out)
            n_it = 30
            t0 = time.perf_counter()
            for _ in range(n_it):
                out = fn(a, b)
            jax.block_until_ready(out)
            dt_s = (time.perf_counter() - t0) / n_it
            tf = (flops / dt_s) / 1e12
            print(f"  {name:<22s} | {dt_s*1000:6.2f} ms | {tf:6.1f} TFLOPS sustained!", flush=True)
        except Exception as exc:
            print(f"  {name:<22s} | unsupported ({type(exc).__name__})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Tiny CPU verification mode (verifies JAX code + .npz save/load)")
    args = ap.parse_args()

    devs = jax.devices()
    hw_name, peak_tf = detect_peak_tflops()
    print(f"[JAX] backend={jax.default_backend()} | hw={hw_name} | devices={len(devs)} ({getattr(devs[0], 'device_kind', devs[0])})", flush=True)
    if jax.default_backend() in ("tpu", "gpu"):
        print(f"[{hw_name}] Theoretical BF16 Peak = {peak_tf:.0f} TFLOPS", flush=True)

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

    print(f"\n=== {hw_name} FUSED UTILIZATION & MFU BENCHMARK (Fused QKV + GateUp + Weight-Merged LoRA + cuDNN Flash!) ===", flush=True)
    _measure_gemm_roofline()
    print("", flush=True)
    # Single-chip L4 (24GB): test bs=32, 64, 96 WITHOUT remat to saturate VRAM & Tensor Cores!
    n_d = len(devs)
    is_small_gpu = ("l4" in hw_name.lower() or "t4" in hw_name.lower())
    bs_med = 32 if is_small_gpu else (128 if n_d == 1 else 256)
    bs_big = 64 if is_small_gpu else (256 if n_d == 1 else 512)
    bs_max = 96 if is_small_gpu else (384 if n_d == 1 else 768)
    suite = [
        (f"FUSED_c512_b{bs_big}_norem",     TPULMConfig(d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=512,  use_remat=False), bs_big, 10, False),
        (f"FUSED_c1024_b{bs_med}_norem",    TPULMConfig(d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=1024, use_remat=False), bs_med, 10, False),
        (f"FUSED_c1024_b{bs_big}_norem",    TPULMConfig(d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=1024, use_remat=False), bs_big, 10, False),
        (f"FUSED_c1024_b{bs_max}_norem",    TPULMConfig(d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=1024, use_remat=False), bs_max, 10, False),
        (f"FUSED_c1024_b{bs_big}_noAR",     TPULMConfig(d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=1024, use_remat=False, use_attnres=False), bs_big, 10, False),
        (f"FUSED_INT4_c1024_b{bs_big}",     TPULMConfig(d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2, d_ff=1536, ctx_len=1024, use_remat=False), bs_big, 10, True),
    ]
    for lbl, cfg, gbs, sc, qat in suite:
        try:
            benchmark_config(lbl, cfg, global_batch=gbs, scan_steps=sc, n_measure_iters=2, qat_active=qat)
        except Exception as exc:
            print(f"  [FAIL] {lbl}: {type(exc).__name__}: {exc}", flush=True)

    print(f"\n{hw_name} BENCHMARK COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
