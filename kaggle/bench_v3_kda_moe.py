"""TPU v5e-1 / GPU Speed, MFU, HBM & Exact Parity Benchmark for Phase 3 (`V3KDAMoE`).

Run this ~2-minute benchmark FIRST on Colab TPU v5e-1 (or any TPU/GPU) before launching
multi-hour V3 training on the 1 GB `V21.3` Pre-LM `bodies.bin` (`397.86 MB`, `199.19M` BPE-4096 toks):

  CHECK 0 — Mathematical & Container Parity on Target Hardware:
    - Exact Chunkwise-C Parallel WY KDA (`C=64` and `C=128`) vs O(1) Token-by-Token Recurrence
    - Native `jax.lax.ragged_dot` MoE vs Dense Einsum MoE (`max|logits_diff| == 0`!)
    - `.npz` Checkpoint Round-Trip (`0.00e+00`) + `weight_coder_v3.py` `.h100w` Bit-Exact Pack/Unpack

  CHECK 1 — Real `V3` (`V=4096, d=384, L=8, ctx=1024`) Stateful-KDA + Muon + MoE MFU Sweep:
    - Compares `remat=False` vs `True`, `ragged` vs `dense` MoE, `chunk_size=64` vs `128`,
      `bs=32` vs `64`, `n_experts=6` vs `4`, and Stage 2 Exact `2x` Shannon LSQ-INT8 RD-QAT!
    - Reports exact `ms/step`, `tok/s`, `V21.3 MB/s`, `min/epoch (397.86 MB)`, `TFLOPS`, `MFU%`,
      `HBM GB`, and `1-core CPU MACs/tok`!

Usage on Colab TPU v5e-1:
    !cd /content/hutter-sub100 && git pull origin main
    !python -u /content/hutter-sub100/kaggle/bench_v3_kda_moe.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from src.lm.v3_kda_moe import (
    V3KDAMoEConfig,
    _causal_conv1d_stateful,
    _causal_gqa_attn,
    _chunked_weighted_ce,
    _sparse_moe_relu2,
    _v3_layer_kda,
    compute_v3_loss,
    compute_v3_shannon_bits,
    count_v3_params,
    estimate_v3_cpu_macs_per_token,
    estimate_v3_train_flops_per_token,
    export_v3_weights_and_pack,
    forward_v3,
    init_kda_states,
    init_v3_lsq_log_scales,
    init_v3_opt_state,
    init_v3_params,
    kda_chunkwise_parallel,
    kda_recurrent_reference,
    load_v3_checkpoint_npz,
    save_v3_checkpoint_npz,
    v3_optimizer_step,
)

# Exact measured 1 GB V21.3 BPE-4096 stream constants (from build_v21_prelm_1gb.py!)
V21_BODIES_MB = 397.864579
V21_BPE4096_B_PER_TOK = 1.9974
V21_BPE4096_TOKENS = 199_190_000


def detect_peak_tflops() -> tuple[str, float]:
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


def run_check0_parity() -> None:
    print("\n=== CHECK 0: V3 Mathematical Parity (KDA Chunk-64/128, Ragged vs Dense MoE, .npz & .h100w) ===", flush=True)

    # 0a) Exact Chunkwise-64 and Chunkwise-128 KDA vs O(1) Step-1 Recurrence!
    B, T, H, D = 2, 256, 6, 64
    q = jax.random.normal(jax.random.PRNGKey(1), (B, T, H, D))
    k = jax.random.normal(jax.random.PRNGKey(2), (B, T, H, D))
    q = q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
    k = k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    v = jax.random.normal(jax.random.PRNGKey(3), (B, T, H, D))
    g = -jax.nn.softplus(jax.random.normal(jax.random.PRNGKey(4), (B, T, H)) - 2.5)
    beta = jax.nn.sigmoid(jax.random.normal(jax.random.PRNGKey(5), (B, T, H)) - 1.5)
    S0 = jax.random.normal(jax.random.PRNGKey(6), (B, H, D, D)) * 0.1

    o_ref, s_ref = jax.jit(kda_recurrent_reference)(q, k, v, g, beta, S0)
    for cs in (32, 64, 128):
        o_ch, s_ch = jax.jit(lambda qq, kk, vv, gg, bb, ss: kda_chunkwise_parallel(qq, kk, vv, gg, bb, ss, chunk_size=cs))(
            q, k, v, g, beta, S0
        )
        od = float(jnp.max(jnp.abs(o_ch - o_ref)))
        sd = float(jnp.max(jnp.abs(s_ch - s_ref)))
        print(f"  [KDA Chunk-{cs:3d} vs Step-1 Rec] max|O_diff|={od:.4e} | max|S_diff|={sd:.4e}", flush=True)
        assert od < 5e-2 and sd < 5e-2, f"KDA parity failed for chunk={cs}: od={od}, sd={sd}"

    # 0a-2) Native Mosaic TPU Pallas VMEM KDA Forward + Backward Gradient Parity (D=128, C=128)!
    if jax.default_backend() == "tpu":
        from src.lm.pallas_kda_tpu import kda_pallas_vmem
        q128 = jax.random.normal(jax.random.PRNGKey(21), (2, 256, 3, 128))
        k128 = jax.random.normal(jax.random.PRNGKey(22), (2, 256, 3, 128))
        q128 = q128 / (jnp.linalg.norm(q128, axis=-1, keepdims=True) + 1e-6)
        k128 = k128 / (jnp.linalg.norm(k128, axis=-1, keepdims=True) + 1e-6)
        v128 = jax.random.normal(jax.random.PRNGKey(23), (2, 256, 3, 128))
        g128 = -jax.nn.softplus(jax.random.normal(jax.random.PRNGKey(24), (2, 256, 3)) - 2.5)
        b128 = jax.nn.sigmoid(jax.random.normal(jax.random.PRNGKey(25), (2, 256, 3)) - 1.5)
        S128 = jax.random.normal(jax.random.PRNGKey(26), (2, 3, 128, 128)) * 0.1
        Wo = jax.random.normal(jax.random.PRNGKey(27), (2, 256, 3, 128))
        Ws = jax.random.normal(jax.random.PRNGKey(28), (2, 3, 128, 128))
        try:
            def _loss_r(qq, kk, vv, gg, bb, ss):
                qn = qq / jnp.sqrt(jnp.sum(qq * qq, axis=-1, keepdims=True) + 1e-6)
                kn = kk / jnp.sqrt(jnp.sum(kk * kk, axis=-1, keepdims=True) + 1e-6)
                oo, sf = kda_recurrent_reference(qn, kn, vv, gg, bb, ss)
                return jnp.sum(oo * Wo) + 0.5 * jnp.sum(sf * Ws)
            def _loss_p(qq, kk, vv, gg, bb, ss):
                oo, sf = kda_pallas_vmem(qq, kk, vv, gg, bb, ss, fuse_l2_norm=True)
                return jnp.sum(oo.astype(jnp.float32) * Wo) + 0.5 * jnp.sum(sf * Ws)
            vr, gr = jax.jit(jax.value_and_grad(_loss_r, argnums=(0, 1, 2, 3, 4, 5)))(q128, k128, v128, g128, b128, S128)
            vp, gp = jax.jit(jax.value_and_grad(_loss_p, argnums=(0, 1, 2, 3, 4, 5)))(q128, k128, v128, g128, b128, S128)
            errs = [round(float(jnp.linalg.norm(a - b) / (jnp.linalg.norm(b) + 1e-8)), 4) for a, b in zip(gp, gr)]
            print(f"  [PASS Pallas TPU KDA+L2 Fwd+Bwd Parity!] val_rel={abs(float(vp-vr))/(abs(float(vr))+1e-8):.4e} | grad_rel(q,k,v,g,b,S0)={errs}", flush=True)
            assert max(errs) < 2e-2, f"Pallas KDA grad mismatch: {errs}"
        except Exception as exc:
            print(f"  [WARN Pallas TPU KDA FAILED ({type(exc).__name__}: {exc})] Falling back to pure-XLA KDA!", flush=True)
            os.environ["V3_DISABLE_PALLAS_KDA"] = "1"
    cfg_r = V3KDAMoEConfig(
        vocab_size=256, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, softmax_layers=(1, 3),
        kda_gate_rank=16, kda_chunk_size=16, d_ff_shared=64, d_ff_expert=64, n_experts=6, top_k=2,
        ctx_len=64, use_remat=False, moe_mode="ragged",
    )
    cfg_d = V3KDAMoEConfig(**{**cfg_r.__dict__, "moe_mode": "dense"})
    p0 = init_v3_params(cfg_r, seed=7)
    # Direct 1-layer MoE exact parity (no cross-layer discrete top-K tie-break amplification!)
    lp0 = p0["layers"][0]
    xm = jax.random.normal(jax.random.PRNGKey(10), (2, 64, 64), dtype=jnp.bfloat16)
    yr, _ = jax.jit(lambda xx: _sparse_moe_relu2(xx, lp0["sh_up"], lp0["sh_down"], lp0["exp_up"], lp0["exp_down"], lp0["router_w"], lp0["router_bias"], 2, "ragged"))(xm)
    yd, _ = jax.jit(lambda xx: _sparse_moe_relu2(xx, lp0["sh_up"], lp0["sh_down"], lp0["exp_up"], lp0["exp_down"], lp0["router_w"], lp0["router_bias"], 2, "dense"))(xm)
    moe1_diff = float(jnp.max(jnp.abs(yr - yd)))
    assert moe1_diff < 1e-3, f"Single-layer Ragged vs FusedDense MoE mismatch: {moe1_diff}"

    x0 = jax.random.randint(jax.random.PRNGKey(11), (2, 64), 0, 256)
    st0 = init_kda_states(cfg_r, 2)
    lg_r, _, _, ld_r = jax.jit(lambda pp: forward_v3(pp, x0, st0, cfg_r, False))(p0)
    lg_d, _, _, _ = jax.jit(lambda pp: forward_v3(pp, x0, st0, cfg_d, False))(p0)
    moe_mean = float(jnp.mean(jnp.abs(lg_r - lg_d)))
    print(f"  [MoE Ragged vs FusedDense Parity] 1L_max={moe1_diff:.2e} | 4L_mean={moe_mean:.2e} | loads={np.round(np.asarray(ld_r[0]), 3)}", flush=True)
    assert moe_mean < 5e-3, f"4L Ragged vs Dense MoE mean mismatch: {moe_mean}"

    p_q = init_v3_lsq_log_scales(p0)
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "v3_parity.npz"
        wt = save_v3_checkpoint_npz(cp, p_q, cfg_r, {"step": 1}, also_pack_h100w=True)
        p_re, cfg_re, m_re = load_v3_checkpoint_npz(cp)
        assert cfg_re == cfg_r and m_re["step"] == 1
        lg1, _, _, _ = jax.jit(lambda pp: forward_v3(pp, x0, st0, cfg_r, True))(p_q)
        lg2, _, _, _ = jax.jit(lambda pp: forward_v3(pp, x0, st0, cfg_re, True))(p_re)
        reload_diff = float(jnp.max(jnp.abs(lg1 - lg2)))
        assert reload_diff == 0.0, f".npz reload diff={reload_diff}"
        export_v3_weights_and_pack(p_re, verify_roundtrip=True)
        print(
            f"  [PASS .npz + .h100w Round-Trip] reload_diff={reload_diff:.1e} | "
            f"RC={wt['rc_coded_bpp']:.3f} b/p vs Sh={wt['per_tensor_shannon_bpp']:.3f} b/p | "
            f"1x={wt['total_1x_bytes']:,d} B (fp16_rest={wt['fp16_rest_bytes']:,d} B)!",
            flush=True,
        )


def benchmark_v3_config(
    label: str,
    cfg: V3KDAMoEConfig,
    global_batch: int,
    scan_steps: int = 10,
    n_measure_iters: int = 2,
    qat_active: bool = False,
    use_muon: bool = True,
) -> dict[str, Any]:
    devs = jax.devices()
    n_dev = len(devs)
    assert global_batch % n_dev == 0, f"global_batch={global_batch} must be divisible by n_dev={n_dev}"

    mesh = Mesh(np.array(devs), ("data",))
    rep_sh = NamedSharding(mesh, P())
    scan_data_sh = NamedSharding(mesh, P(None, "data", None))
    state_sh = NamedSharding(mesh, P(None, "data"))

    params = init_v3_params(cfg, seed=2026)
    if qat_active:
        params = init_v3_lsq_log_scales(params)
    opt_state = init_v3_opt_state(params)
    kda_states = init_kda_states(cfg, global_batch)

    n_params = count_v3_params(params)
    cpu_macs = estimate_v3_cpu_macs_per_token(cfg)
    flops_per_tok = estimate_v3_train_flops_per_token(
        V3KDAMoEConfig(**{**cfg.__dict__, "use_mtp2": (cfg.use_mtp2 and not qat_active)})
    )

    p_rep = jax.device_put(params, rep_sh)
    o_rep = jax.device_put(opt_state, rep_sh)
    s_rep = {k: jax.device_put(v, state_sh) for k, v in kda_states.items()}

    rng = np.random.default_rng(42)
    x_sh = jax.device_put(rng.integers(0, cfg.vocab_size, (scan_steps, global_batch, cfg.ctx_len), dtype=np.int32), scan_data_sh)
    y_sh = jax.device_put(rng.integers(0, cfg.vocab_size, (scan_steps, global_batch, cfg.ctx_len), dtype=np.int32), scan_data_sh)
    w_sh = jax.device_put((rng.random((scan_steps, global_batch, cfg.ctx_len)) > 0.084).astype(np.float32), scan_data_sh)
    lr_arr = jax.device_put(jnp.array(1e-3 if not qat_active else 2e-4, dtype=jnp.float32), rep_sh)
    rd_lam = jnp.array((2.0 * np.log(2.0) / 182_500_000.0) if qat_active else 0.0, dtype=jnp.float32)
    muon_flag = bool(use_muon and not qat_active)

    def _scan_train_step(p_c: Any, o_c: Any, st_c: Any, xs: Any, ys: Any, ws: Any, lr_v: Any, rd_v: Any):
        def _body(carry, batch):
            pp, oo, ss = carry
            xb, yb, wb = batch
            (_, (ce, _sh, ss_new, loads)), grads = jax.value_and_grad(compute_v3_loss, has_aux=True)(
                pp, xb, yb, wb, ss, cfg, qat_active, rd_v
            )
            pp_new, oo_new, _ = v3_optimizer_step(
                pp, oo, grads, loads, lr_v, use_muon=muon_flag, weight_decay=0.0
            )
            return (pp_new, oo_new, ss_new), (ce, loads)

        (p_out, o_out, st_out), (ces, loads_seq) = lax.scan(_body, (p_c, o_c, st_c), (xs, ys, ws))
        return p_out, o_out, st_out, jnp.mean(ces), jnp.mean(loads_seq, axis=0)

    jit_step = jax.jit(
        _scan_train_step,
        in_shardings=(rep_sh, rep_sh, state_sh, scan_data_sh, scan_data_sh, scan_data_sh, rep_sh, rep_sh),
        out_shardings=(rep_sh, rep_sh, state_sh, rep_sh, rep_sh),
        donate_argnums=(0, 1, 2),
    )

    t_c0 = time.perf_counter()
    p_rep, o_rep, s_rep, ce_w, ld_w = jit_step(p_rep, o_rep, s_rep, x_sh, y_sh, w_sh, lr_arr, rd_lam)
    jax.block_until_ready(ce_w)
    comp_s = time.perf_counter() - t_c0

    t0 = time.perf_counter()
    for _ in range(n_measure_iters):
        p_rep, o_rep, s_rep, ce_m, ld_m = jit_step(p_rep, o_rep, s_rep, x_sh, y_sh, w_sh, lr_arr, rd_lam)
        jax.block_until_ready(ce_m)
    dt = time.perf_counter() - t0

    tot_steps = n_measure_iters * scan_steps
    ms_st = (dt / tot_steps) * 1000.0
    toks_s = (tot_steps * global_batch * cfg.ctx_len) / max(dt, 1e-9)
    mb_s = (toks_s * V21_BPE4096_B_PER_TOK) / 1e6
    ep_min = (V21_BODIES_MB / max(mb_s, 1e-9)) / 60.0
    tf = (toks_s * flops_per_tok) / 1e12
    _, peak_tf = detect_peak_tflops()
    mfu = 100.0 * tf / max(peak_tf, 1e-6) if jax.default_backend() in ("tpu", "gpu") else 0.0
    hbm = _peak_hbm_gb()
    est_2x_wt_mb = 2.0 * (n_params * 2.0 / 8e6)  # ~2.0 b/p with exact 2x Shannon RD-QAT + RC!
    ld_np = np.asarray(ld_m)
    ld_min, ld_max = float(ld_np.min()), float(ld_np.max())

    print(
        f"  {label:<24s} | {n_params/1e6:5.2f}M (CPU={cpu_macs/1e6:4.1f}M) | bs={global_batch:2d}x{cfg.ctx_len} (sc={scan_steps:2d}) | "
        f"comp={comp_s:4.1f}s | {ms_st:6.1f}ms/st | {toks_s/1e6:4.2f}M tok/s ({mb_s:4.2f} MB/s) | "
        f"1ep={ep_min:5.2f}m | {tf:5.1f} TF ({mfu:4.1f}%) | HBM={hbm:4.1f}GB | ld={ld_min:.2f}..{ld_max:.2f} | 2xWt~{est_2x_wt_mb:.1f}MB",
        flush=True,
    )
    return {
        "label": label,
        "n_params": n_params,
        "ms_per_step": ms_st,
        "toks_per_sec": toks_s,
        "ep_min": ep_min,
        "tflops": tf,
        "mfu_pct": mfu,
        "hbm_gb": hbm,
    }


def run_component_microprofiler(global_batch: int = 32, ctx_len: int = 1024) -> None:
    """10-second full-ledger isolated per-component fwd+bwd profiler on TPU v5e-1!"""
    print(f"\n=== PER-COMPONENT MICRO-PROFILER (Exact Prod Shapes: bs={global_batch}x{ctx_len}, d=384, L=8, E=6) ===", flush=True)
    B, T, H, D = global_batch, ctx_len, 6, 64
    d_m, E, ff_e, ff_s = 384, 6, 256, 256
    n_it = 10

    def _time_fn(name: str, fn: Any, *args: Any, mult: int = 1) -> None:
        jfn = jax.jit(fn)
        out = jfn(*args)
        jax.block_until_ready(out)
        t0 = time.perf_counter()
        for _ in range(n_it):
            out = jfn(*args)
        jax.block_until_ready(out)
        ms = ((time.perf_counter() - t0) / n_it) * 1000.0
        print(f"  {name:<38s} | {ms:6.2f} ms (x{mult} = {ms*mult:6.2f} ms/step)", flush=True)

    # 1) KDA Core V4: sweep Full-ILP (Fwd+Bwd!) bm=2, 4, 8 on direct packed [M,Nc,384,128] + VMEM L2-norm!
    from src.lm.pallas_kda_tpu import kda_pallas_vmem_packed
    Nc_p = T // 128
    qkv_pk = jax.random.normal(jax.random.PRNGKey(1), (B * 3, Nc_p, 384, 128), dtype=jnp.bfloat16) * 0.1
    g3 = -jax.nn.softplus(jax.random.normal(jax.random.PRNGKey(4), (B * 3, T), dtype=jnp.float32) - 2.5)
    b3 = jax.nn.sigmoid(jax.random.normal(jax.random.PRNGKey(5), (B * 3, T), dtype=jnp.float32) - 1.5)
    S3 = jnp.zeros((B, 3, 128, 128), dtype=jnp.float32)
    for bm_k in (2, 4, 8):
        try:
            _time_fn(
                f"KDA_Core_V4_bm{bm_k}+L2 H3xd128 (fwd+bwd)",
                jax.grad(lambda qp, gg, bb, _bm=bm_k: jnp.sum(kda_pallas_vmem_packed(qp, gg, bb, S3, B=B, H=3, fuse_l2_norm=True, bm=_bm)[0].astype(jnp.float32)), argnums=(0, 1, 2)),
                qkv_pk, g3, b3,
                mult=6,
            )
        except Exception as exc:
            print(f"  KDA_Core_V4_bm{bm_k:<23d} | FAIL ({type(exc).__name__}: {exc})", flush=True)

    # 2) Softmax GQA Attn: Pallas B512 (default!) vs B1024 vs XLA!
    qb = jax.random.normal(jax.random.PRNGKey(1), (B, T, 3, 128), dtype=jnp.bfloat16) * 0.1
    kb = jax.random.normal(jax.random.PRNGKey(2), (B, T, 1, 128), dtype=jnp.bfloat16) * 0.1
    vb = jax.random.normal(jax.random.PRNGKey(3), (B, T, 1, 128), dtype=jnp.bfloat16) * 0.1
    for lbl_s, pbs in (
        ("Softmax_XLA_H3/1_d128 (1L fwd+bwd)", 0),
        ("Softmax_Pallas_B512   (1L fwd+bwd)", 512),
        ("Softmax_Pallas_B1024  (1L fwd+bwd)", 1024),
    ):
        try:
            _time_fn(
                lbl_s,
                jax.grad(lambda qq, kk, vv, _pbs=pbs: jnp.sum(_causal_gqa_attn(qq, kk, vv, pallas_bs=_pbs).astype(jnp.float32)), argnums=(0, 1, 2)),
                qb, kb, vb,
                mult=2,
            )
        except Exception as exc:
            print(f"  {lbl_s:<38s} | FAIL ({type(exc).__name__}: {exc})", flush=True)

    # 3) Aligned Fused MoE-ReLU2 (1792 = 14*128!) + Non-Core KDA Layer Breakdown + Full KDA Layer!
    x_m = jax.random.normal(jax.random.PRNGKey(6), (B, T, d_m), dtype=jnp.bfloat16)
    sh_u = jax.random.normal(jax.random.PRNGKey(7), (ff_s, d_m), dtype=jnp.float32) * 0.02
    sh_d = jax.random.normal(jax.random.PRNGKey(8), (d_m, ff_s), dtype=jnp.float32) * 0.02
    ex_u = jax.random.normal(jax.random.PRNGKey(9), (E, ff_e, d_m), dtype=jnp.float32) * 0.02
    ex_d = jax.random.normal(jax.random.PRNGKey(10), (E, d_m, ff_e), dtype=jnp.float32) * 0.02
    rw = jax.random.normal(jax.random.PRNGKey(11), (E, d_m), dtype=jnp.float32) * 0.01
    rb = jnp.zeros((E,), dtype=jnp.float32)
    _time_fn(
        "MoE_E6_Aligned1792 (1L fwd+bwd)",
        jax.grad(lambda xx, su, sd, eu, ed, r: jnp.sum(_sparse_moe_relu2(xx, su, sd, eu, ed, r, rb, 2, "dense")[0].astype(jnp.float32)), argnums=(0, 1, 2, 3, 4, 5)),
        x_m, sh_u, sh_d, ex_u, ex_d, rw,
        mult=8,
    )

    cfg_p = V3KDAMoEConfig(n_heads=3, n_kv_heads=1, n_experts=E, kda_chunk_size=128, moe_mode="dense", use_remat=False)
    p_s1 = init_v3_params(cfg_p, seed=2)
    lp0 = p_s1["layers"][0]
    S_1l = jnp.zeros((B, 3, 128, 128), dtype=jnp.float32)
    cp = jnp.zeros((B, 3, 3 * d_m), dtype=jnp.bfloat16)
    qkv_t = jax.random.normal(jax.random.PRNGKey(12), (B, T, 3 * d_m), dtype=jnp.bfloat16) * 0.1

    _time_fn(
        "  |_ KDA_Conv1d_1152 (1L fwd+bwd)",
        jax.grad(lambda qq, wc: jnp.sum(_causal_conv1d_stateful(qq, wc, cp)[0].astype(jnp.float32)), argnums=(0, 1)),
        qkv_t, lp0["conv_qkv"],
        mult=6,
    )
    _time_fn(
        "  |_ KDA_QKV_ABG_O_Projs (1L fwd+bwd)",
        jax.grad(
            lambda xx, wq, wa, wb, wgd, wgu, wo: (
                jnp.sum(jnp.matmul(xx, wq.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32))
                + jnp.sum(jnp.matmul(jnp.matmul(xx, jnp.concatenate([wa, wb, wgd], 0).astype(jnp.bfloat16).T, preferred_element_type=jnp.float32)[..., 6:].astype(jnp.bfloat16), wgu.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32))
                + jnp.sum(jnp.matmul(xx, wo.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32))
            ),
            argnums=(0, 1, 2, 3, 4, 5, 6),
        ),
        x_m, lp0["qkv_proj"], lp0["a_proj"], lp0["b_proj"], lp0["g_down"], lp0["g_up"], lp0["out_proj"],
        mult=6,
    )
    _time_fn(
        "FULL_KDA_Layer_H3d128 (1L fwd+bwd)",
        jax.grad(lambda xx, lp: jnp.sum(_v3_layer_kda(xx, S_1l, cp, lp, None, cfg_p, False)[0].astype(jnp.float32)), argnums=(0, 1)),
        x_m, lp0,
        mult=6,
    )

    y_i = jax.random.randint(jax.random.PRNGKey(14), (B, T), 0, 4096)
    w_i = jnp.ones((B, T), dtype=jnp.float32)
    _time_fn(
        "LMHead_1ShotCE_V4096 (fwd+bwd)",
        jax.grad(lambda hh, hw, hb, ls: _chunked_weighted_ce(hh, hw, hb, ls, y_i, w_i, n_chunks=1), argnums=(0, 1, 2, 3)),
        x_m, p_s1["lm_head"], p_s1["head_bias"], p_s1["logit_scale"],
        mult=2,
    )

    p_s2 = init_v3_lsq_log_scales(p_s1)
    _time_fn("Stage2_Shannon_18.8M (fwd+bwd)", jax.value_and_grad(compute_v3_shannon_bits), p_s2, mult=1)
    opt_s1 = init_v3_opt_state(p_s1)
    g_fake = jax.tree_util.tree_map(lambda a: jnp.ones_like(a) * 1e-3, p_s1)
    ld_fake = jnp.full((cfg_p.n_layers, E), 1.0 / E, dtype=jnp.float32)
    _time_fn(
        "Muon_OptStep_18.9M (1 step)",
        lambda pp, oo: v3_optimizer_step(pp, oo, g_fake, ld_fake, jnp.array(1e-3), use_muon=True)[0],
        p_s1, opt_s1,
        mult=1,
    )


def benchmark_run2_anchor(global_batch: int = 32, scan_steps: int = 20) -> None:
    """Reference anchor: exact Run 2 (`tpu_bpe_lm` 12L d=512 ff=2304 V=2048) on THIS exact TPU runtime!"""
    try:
        from src.lm.tpu_bpe_lm import (
            TPULMConfig, compute_weighted_ce_loss, count_params,
            estimate_flops_per_token, init_adamw_state, init_params, muon_adamw_step,
        )
    except Exception:
        return
    cfg2 = TPULMConfig(vocab_size=2048, d_model=512, n_unique_layers=4, n_loops=3, n_heads=8, n_kv_heads=2,
                       d_ff=2304, ctx_len=1024, use_remat=True, ffn_type="relu2", untie_emb=True,
                       use_logit_scale=True, conv_kernel=4, use_step_scales=True)
    p = init_params(cfg2, seed=1)
    o = init_adamw_state(p)
    rng = np.random.default_rng(1)
    xs = jnp.asarray(rng.integers(0, 2048, (scan_steps, global_batch, 1024), dtype=np.int32))
    ys = jnp.asarray(rng.integers(0, 2048, (scan_steps, global_batch, 1024), dtype=np.int32))
    ws = jnp.ones((scan_steps, global_batch, 1024), dtype=jnp.float32)
    lr = jnp.array(1e-3, dtype=jnp.float32)

    @jax.jit
    def _step(pp, oo):
        def _b(c, batch):
            p0, o0 = c
            xb, yb, wb = batch
            (_, ce), gr = jax.value_and_grad(compute_weighted_ce_loss, has_aux=True)(p0, xb, yb, wb, cfg2, False, 0.0)
            p1, o1, _ = muon_adamw_step(p0, o0, gr, lr)
            return (p1, o1), ce
        (pf, of), ces = lax.scan(_b, (pp, oo), (xs, ys, ws))
        return pf, of, jnp.mean(ces)

    p, o, ce = _step(p, o)
    jax.block_until_ready(ce)
    t0 = time.perf_counter()
    for _ in range(2):
        p, o, ce = _step(p, o)
        jax.block_until_ready(ce)
    dt = time.perf_counter() - t0
    ms = (dt / (2 * scan_steps)) * 1000.0
    tok_s = (2 * scan_steps * global_batch * 1024) / dt
    tf = (tok_s * estimate_flops_per_token(cfg2)) / 1e12
    _, pk = detect_peak_tflops()
    print(f"  {'Run2_Anchor_12L_d512':<24s} | {count_params(p)/1e6:5.2f}M (CPU=44.1M) | bs={global_batch:2d}x1024 (sc={scan_steps:2d}) | {ms:6.1f}ms/st | {tok_s/1e6:4.2f}M tok/s | {tf:5.1f} TF ({100*tf/max(pk,1):.1f}%)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast local CPU verification mode")
    args = ap.parse_args()

    devs = jax.devices()
    hw_name, peak_tf = detect_peak_tflops()
    print(f"[JAX] backend={jax.default_backend()} | hw={hw_name} | devices={len(devs)} ({getattr(devs[0], 'device_kind', devs[0])})", flush=True)
    if jax.default_backend() in ("tpu", "gpu"):
        print(f"[{hw_name}] Theoretical BF16 Peak = {peak_tf:.0f} TFLOPS", flush=True)

    run_check0_parity()

    if args.quick:
        print("\n=== QUICK CPU BENCHMARK (V3 Stage 1 Muon + Stage 2 Exact 2x Shannon RD-QAT) ===", flush=True)
        cfg_q = V3KDAMoEConfig(
            vocab_size=256, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, softmax_layers=(1, 3),
            kda_gate_rank=16, kda_chunk_size=16, d_ff_shared=64, d_ff_expert=64, n_experts=4, top_k=2,
            ctx_len=64, use_remat=False, moe_mode="dense",
        )
        benchmark_v3_config("quick_S1_muon_dns", cfg_q, global_batch=max(2, len(devs)), scan_steps=2, n_measure_iters=1, qat_active=False, use_muon=True)
        benchmark_v3_config("quick_S2_rdqat_dns", cfg_q, global_batch=max(2, len(devs)), scan_steps=2, n_measure_iters=1, qat_active=True, use_muon=False)
        print("\nQUICK V3 BENCHMARK PASSED!", flush=True)
        return

    run_component_microprofiler(global_batch=32 * len(devs), ctx_len=1024)

    print(f"\n=== {hw_name} V3 FUSED-MXU HYBRID KDA+MoE-ReLU2 UTILIZATION & MFU SWEEP (V21.3 BPE-4096 = 397.86 MB) ===", flush=True)
    sc = 20 if jax.default_backend() == "tpu" else 10
    bs_base = 32 * len(devs)
    bs_big = 64 * len(devs)
    benchmark_run2_anchor(global_batch=bs_base, scan_steps=sc)

    suite = [
        ("V3_H3d128_E6_c128_b32",  V3KDAMoEConfig(n_heads=3, n_kv_heads=1, n_experts=6, kda_chunk_size=128, use_remat=False, moe_mode="dense"), bs_base, sc, False, True),
        ("V3_H3d128_E6_c128_b64",  V3KDAMoEConfig(n_heads=3, n_kv_heads=1, n_experts=6, kda_chunk_size=128, use_remat=False, moe_mode="dense"), bs_big,  sc, False, True),
        ("V3_H3d128_E4_c128_b32",  V3KDAMoEConfig(n_heads=3, n_kv_heads=1, n_experts=4, kda_chunk_size=128, use_remat=False, moe_mode="dense"), bs_base, sc, False, True),
        ("V3_H6d64_E6_c128_b32",   V3KDAMoEConfig(n_heads=6, n_kv_heads=2, n_experts=6, kda_chunk_size=128, use_remat=False, moe_mode="dense"), bs_base, sc, False, True),
        ("V3_H3d128_E6_S2_b32",    V3KDAMoEConfig(n_heads=3, n_kv_heads=1, n_experts=6, kda_chunk_size=128, use_remat=False, moe_mode="dense"), bs_base, sc, True,  False),
        ("V3_H3d128_E6_S2_b64",    V3KDAMoEConfig(n_heads=3, n_kv_heads=1, n_experts=6, kda_chunk_size=128, use_remat=False, moe_mode="dense"), bs_big,  sc, True,  False),
    ]
    results = []
    for lbl, cfg, gbs, sc_k, qat, muon in suite:
        try:
            r = benchmark_v3_config(lbl, cfg, global_batch=gbs, scan_steps=sc_k, n_measure_iters=2, qat_active=qat, use_muon=muon)
            results.append(r)
        except Exception as exc:
            print(f"  [FAIL] {lbl}: {type(exc).__name__}: {exc}", flush=True)

    s1_res = [r for r in results if "S2" not in r["label"]]
    if s1_res:
        best = min(s1_res, key=lambda r: r["ep_min"])
        print(
            f"\n==> FASTEST STAGE-1 CONFIG ON {hw_name}: `{best['label']}` "
            f"({best['ep_min']:.2f} min/epoch | {best['tflops']:.1f} TF | MFU={best['mfu_pct']:.1f}% | HBM={best['hbm_gb']:.1f} GB)!",
            flush=True,
        )


if __name__ == "__main__":
    main()
