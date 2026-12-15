#!/usr/bin/env python3
"""
SOLOMON-HYBRID v7 -> v8 SURGICAL TPU v5e-1 X-RAY PROFILER (~60-90 seconds, ZERO download!)
Isolates the EXACT millisecond cost and MFU% of every single component on live TPU v5e-1:
  - Section A: Pure Dense MLP Stack (B=32/64/128, D=512/768, 2D vs 3D, BF16 vs FP32 resid, +/- AdamW)
  - Section B: 7-Layer Attention Duel (v7 Splash vs Splash-B256-fbwd-NeoX vs FlashAttention vs Dense vs GLA-SSD vs Conv)
  - Section C: LM-Head + Cross-Entropy + BAYES-RAM Duel (Cut-CE+Scatter+Tanh vs No-Scatter vs No-Tanh vs Convex p_mix vs Full-Head)
  - Section D: Exact Projected Full-Model enwik9 min/epoch from Measured Component Milliseconds!

Usage on Colab TPU v5e-1:
  !git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/bench_tpu_xray.py
"""
from __future__ import annotations

import os
import sys
import time
import subprocess
import importlib.metadata as md
from pathlib import Path


def ensure_flax_optax_compat() -> None:
    cpu_env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    probe_code = "import jax, jax.numpy as jnp, flax.linen as nn, optax; nn.Dense(2).init(jax.random.PRNGKey(0), jnp.ones((1, 2)))"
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
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "-c", str(pin_file), "--upgrade-strategy", "only-if-needed", "flax", "optax"],
        check=False,
    )


def main() -> None:
    ensure_flax_optax_compat()
    script_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(script_dir))

    import numpy as np
    import jax
    import jax.numpy as jnp
    import optax
    from solomon_v7_turbo import (
        CausalSWAMQA,
        GatedLinearAttentionSSD,
        SolomonV7Config,
        TokenBayesRamEnricherV7,
        detect_runtime_profile,
        rms_norm,
    )

    prof = detect_runtime_profile()
    backend = prof["backend"]
    dt = prof["dtype"]
    is_cpu = (backend == "cpu")
    B_DEF = 2 if is_cpu else 64
    T_DEF = 128 if is_cpu else 512
    KS = 2 if is_cpu else 16

    print("=" * 102, flush=True)
    print(f"SOLOMON-HYBRID SURGICAL TPU/GPU X-RAY PROFILER | JAX {jax.__version__} | {backend.upper()} ({prof['device_kind']}) | {prof['dtype_name']}", flush=True)
    print("=" * 102, flush=True)

    # Peak BF16 GEMM reference
    n_dim = 512 if is_cpu else 2048
    iters = 10 if is_cpu else 40
    xb_g = jnp.ones((n_dim, n_dim), dtype=dt)
    gfn = jax.jit(lambda a, b: jnp.matmul(a, b, preferred_element_type=jnp.float32).astype(dt))
    _ = gfn(xb_g, xb_g).block_until_ready()
    t0 = time.time()
    for _ in range(iters):
        yb_g = gfn(xb_g, xb_g)
    yb_g.block_until_ready()
    gemm_tflops = (iters * 2 * (n_dim ** 3)) / max(1e-6, time.time() - t0) / 1e12
    print(f"[ref] Measured GEMM peak: {gemm_tflops:.2f} TFLOP/s (default B={B_DEF}, T={T_DEF}, scan K={KS})", flush=True)

    def bench_fn(label: str, init_p, step_fn, flops_per_step: float, n_tok_step: int, use_adam: bool = False):
        try:
            tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3, weight_decay=0.02)) if use_adam else None
            opt_s = tx.init(init_p) if use_adam else None

            @jax.jit
            def run_scan(p, os_s):
                def body(c, _):
                    pp, oo = c
                    l, g = jax.value_and_grad(step_fn)(pp)
                    if use_adam:
                        u, noo = tx.update(g, oo, pp)
                        pp = optax.apply_updates(pp, u)
                        return (pp, noo), l
                    else:
                        pp = jax.tree_util.tree_map(lambda w, gw: w - 1e-4 * gw.astype(w.dtype), pp, g)
                        return (pp, oo), l
                (pp, oo), ls = jax.lax.scan(body, (p, os_s), None, length=KS)
                return pp, oo, ls[-1]

            tc0 = time.time()
            p1, o1, l1 = run_scan(init_p, opt_s)
            l1.block_until_ready()
            t_comp = time.time() - tc0

            tr0 = time.time()
            p2, o2, l2 = run_scan(p1, o1)
            l2.block_until_ready()
            dt_s = time.time() - tr0

            ms_step = 1000.0 * dt_s / KS
            tflops_real = (flops_per_step * KS) / max(1e-9, dt_s) / 1e12
            mfu = 100.0 * tflops_real / max(1e-6, gemm_tflops)
            ktok_s = (n_tok_step * KS) / max(1e-9, dt_s) / 1e3
            print(
                f"  [{label:36s}] comp={t_comp:4.1f}s | {ms_step:6.2f} ms/step | "
                f"{ktok_s:7.1f} ktok/s | {tflops_real:5.1f} TF/s | MFU={mfu:5.1f}%",
                flush=True,
            )
            return ms_step
        except Exception as e:
            msg = str(e).splitlines()[0]
            print(f"  [{label:36s}] FAILED: {msg}", flush=True)
            return None

    rng = jax.random.PRNGKey(0)
    results = {}

    # ======================================================================================
    # SECTION A: PURE DENSE MLP STACK (ISOLATES TRUE MXU + HBM + ADAMW CEILING!)
    # ======================================================================================
    print("\n--- SECTION A: PURE 6L MLP STACK (ZERO ATTENTION, ZERO LM HEAD) ---", flush=True)
    for tag, B, D, DM, pure_bf16, use_2d, use_adam in [
        ("A1_6L_MLP_B32_D512_f32res",        max(2, B_DEF // 2), 512, 1536, False, False, False),
        ("A2_6L_MLP_B64_D512_f32res",        B_DEF,              512, 1536, False, False, False),
        ("A3_6L_MLP_B64_D512_pureBF16_2D",   B_DEF,              512, 1536, True,  True,  False),
        ("A4_6L_MLP_B64_D512_pureBF16+Adam", B_DEF,              512, 1536, True,  True,  True),
        ("A5_6L_MLP_B128_D512_pureBF16",     B_DEF * 2,          512, 1536, True,  True,  False),
        ("A6_6L_MLP_B64_D768_M2048_BF16",    B_DEF,              768, 2048, True,  True,  False),
        ("A7_6L_MLP_B64_D512_M1024_BF16",    B_DEF,              512, 1024, True,  True,  False),
    ]:
        nL = 6
        x0 = jax.device_put(jax.random.normal(rng, (B * T_DEF, D) if use_2d else (B, T_DEF, D), dtype=dt))
        p_mlp = {
            f"l{i}": {
                "up": jax.random.normal(jax.random.PRNGKey(i * 2), (D, DM), dtype=jnp.float32) * 0.02,
                "dn": jax.random.normal(jax.random.PRNGKey(i * 2 + 1), (DM, D), dtype=jnp.float32) * 0.02,
                "sc": jnp.ones((D,), dtype=jnp.float32),
            }
            for i in range(nL)
        }
        flops = nL * 6.0 * (2.0 * D * DM) * (B * T_DEF)

        def _mlp_step(pr, _x=x0, _bf16=pure_bf16):
            h = _x
            for i in range(nL):
                li = pr[f"l{i}"]
                hn = rms_norm(h, li["sc"])
                u = jax.nn.relu(jnp.matmul(hn, li["up"].astype(dt), preferred_element_type=jnp.float32).astype(dt))
                u = u * u
                d = jnp.matmul(u, li["dn"].astype(dt), preferred_element_type=jnp.float32).astype(dt)
                h = (h + d) if _bf16 else (h.astype(jnp.float32) + d.astype(jnp.float32)).astype(dt)
            return jnp.mean(h.astype(jnp.float32) ** 2)

        results[tag] = bench_fn(tag, p_mlp, _mlp_step, flops, B * T_DEF, use_adam=use_adam)

    # ======================================================================================
    # SECTION B: ISOLATED 6-LAYER ATTENTION SHOWDOWN (EXACT ms/layer OF EVERY KERNEL!)
    # ======================================================================================
    print("\n--- SECTION B: ISOLATED 6-LAYER ATTENTION SHOWDOWN (B=64, T=512, D=512, H=4x128) ---", flush=True)
    B_a, T_a, W_a, D_a, NH, DH = B_DEF, T_DEF, T_DEF, 512, 4, 128
    x_att = jax.device_put(jax.random.normal(rng, (B_a, T_a, D_a), dtype=dt))
    kp_att = jax.device_put(jax.random.normal(jax.random.PRNGKey(5), (B_a, W_a, DH), dtype=dt))
    vp_att = jax.device_put(jax.random.normal(jax.random.PRNGKey(6), (B_a, W_a, DH), dtype=dt))
    valid_att = jax.device_put(jnp.full((B_a,), W_a, dtype=jnp.int32))
    inv_freq = 1.0 / (10000.0 ** (jnp.arange(0, DH, 2, dtype=jnp.float32) / DH))
    pos_k_cat = jnp.arange(W_a + T_a, dtype=jnp.float32)
    cos_cat = jnp.cos(pos_k_cat[:, None] * inv_freq[None, :]).astype(dt)
    sin_cat = jnp.sin(pos_k_cat[:, None] * inv_freq[None, :]).astype(dt)
    cos_q = cos_cat[W_a:]
    sin_q = sin_cat[W_a:]

    def rope_neox_q(q_in):
        # Contiguous half-split RoPE in BF16 (ZERO stride-2 shuffles!)
        q1, q2 = jnp.split(q_in, 2, axis=-1)
        c, s = cos_q[None, :, None, :], sin_q[None, :, None, :]
        return jnp.concatenate([q1 * c - q2 * s, q1 * s + q2 * c], axis=-1)

    def rope_neox_k(k_in, c_vec, s_vec):
        k1, k2 = jnp.split(k_in, 2, axis=-1)
        c, s = c_vec[None, :, :], s_vec[None, :, :]
        return jnp.concatenate([k1 * c - k2 * s, k1 * s + k2 * c], axis=-1)

    nL_a = 6
    swa_flops_6L = nL_a * (6.0 * (D_a * (NH + 2) * DH + D_a * D_a) + 3.0 * 2.0 * W_a * D_a) * (B_a * T_a)

    # B1: Current v7 CausalSWAMQA (Splash B=128 + SegmentIds + stride-2 FP32 RoPE)
    cfg_b1 = SolomonV7Config(d_model=D_a, n_heads=NH, d_head=DH, swa_window=W_a, swa_cache_len=W_a, attn_impl="splash", splash_fused_bwd=False, dtype=dt)
    mod_b1 = CausalSWAMQA(cfg_b1)
    p_b1 = {f"l{i}": mod_b1.init(jax.random.PRNGKey(10 + i), x_att, (kp_att, vp_att, valid_att), False)["params"] for i in range(nL_a)}
    def _run_b1(pr):
        h = x_att
        for i in range(nL_a):
            h = (h.astype(jnp.float32) + mod_b1.apply({"params": pr[f"l{i}"]}, h, (kp_att, vp_att, valid_att), False).astype(jnp.float32)).astype(dt)
        return jnp.mean(h.astype(jnp.float32) ** 2)
    results["B1_v7_Splash128_SegID_str2RoPE"] = bench_fn("B1_v7_Splash128_SegID_str2RoPE", p_b1, _run_b1, swa_flops_6L, B_a * T_a)

    # Helper for custom 6L SWA tests (fused wqkv + wo + NeoX BF16 RoPE!)
    p_swa_c = {
        f"l{i}": {
            "wqkv": jax.random.normal(jax.random.PRNGKey(100 + i), (D_a, (NH + 2) * DH), dtype=jnp.float32) * 0.02,
            "wo": jax.random.normal(jax.random.PRNGKey(200 + i), (D_a, D_a), dtype=jnp.float32) * 0.02,
        }
        for i in range(nL_a)
    }

    # B2 & B3: SplashAttention NeoX BF16 RoPE, NO SegmentIds, block=128/256, fused_bwd=True
    from jax.experimental.pallas.ops.tpu import splash_attention as sa
    for btag, bq, bkv, fbwd, with_cache in [
        ("B2_Splash128_fbwd_NeoX_noSeg_cat", 128, 128, True,  True),
        ("B3_Splash256_fbwd_NeoX_noSeg_cat", min(256, T_a), min(256, T_a), True,  True),
        ("B4_Splash256_fbwd_NeoX_NO_CACHE",  min(256, T_a), min(256, T_a), True,  False),
    ]:
        try:
            kv_len = (W_a + T_a) if with_cache else T_a
            off = W_a if with_cache else 0
            mask = sa.MultiHeadMask([sa.LocalMask(shape=(T_a, kv_len), window_size=(W_a - 1, 0), offset=off)] * NH)
            bs = sa.BlockSizes(
                block_q=bq, block_kv=bkv, block_kv_compute=min(128, bkv),
                block_q_dkv=bq, block_kv_dkv=bkv, block_kv_dkv_compute=min(128, bkv),
                use_fused_bwd_kernel=fbwd,
            )
            with jax.ensure_compile_time_eval():
                kern = sa.make_splash_mqa_single_device(mask, block_sizes=bs, interpret=is_cpu)

            def _run_spl(pr, _k=kern, _wc=with_cache):
                h = x_att
                for i in range(nL_a):
                    li = pr[f"l{i}"]
                    qkv = jnp.matmul(h, li["wqkv"].astype(dt), preferred_element_type=jnp.float32).astype(dt)
                    q = rope_neox_q(qkv[..., : NH * DH].reshape(B_a, T_a, NH, DH))
                    k = qkv[..., NH * DH : (NH + 1) * DH]
                    v = qkv[..., (NH + 1) * DH :]
                    if _wc:
                        k_c = rope_neox_k(jnp.concatenate([kp_att, k], axis=1), cos_cat, sin_cat)
                        v_c = jnp.concatenate([vp_att, v], axis=1)
                    else:
                        k_c = rope_neox_k(k, cos_q, sin_q)
                        v_c = v
                    qh = jnp.transpose(q, (0, 2, 1, 3)) * jnp.asarray(DH ** -0.5, dtype=dt)
                    oh = jax.vmap(_k)(qh, k_c, v_c)
                    o = jnp.transpose(oh, (0, 2, 1, 3)).reshape(B_a, T_a, D_a)
                    h = h + jnp.matmul(o, li["wo"].astype(dt), preferred_element_type=jnp.float32).astype(dt)
                return jnp.mean(h.astype(jnp.float32) ** 2)

            results[btag] = bench_fn(btag, p_swa_c, _run_spl, swa_flops_6L, B_a * T_a)
        except Exception as e:
            print(f"  [{btag:36s}] FAILED: {str(e).splitlines()[0]}", flush=True)

    # B5: Native batched TPU Pallas flash_attention (NO vmap! Causal T=512 MHA-broadcasted)
    if not is_cpu:
        try:
            from jax.experimental.pallas.ops.tpu import flash_attention as fa
            def _run_fa(pr):
                h = x_att
                for i in range(nL_a):
                    li = pr[f"l{i}"]
                    qkv = jnp.matmul(h, li["wqkv"].astype(dt), preferred_element_type=jnp.float32).astype(dt)
                    q = jnp.transpose(rope_neox_q(qkv[..., : NH * DH].reshape(B_a, T_a, NH, DH)), (0, 2, 1, 3))
                    k = jnp.broadcast_to(rope_neox_k(qkv[..., NH * DH : (NH + 1) * DH], cos_q, sin_q)[:, None, :, :], (B_a, NH, T_a, DH))
                    v = jnp.broadcast_to(qkv[..., (NH + 1) * DH :][:, None, :, :], (B_a, NH, T_a, DH))
                    oh = fa.flash_attention(q, k, v, causal=True, sm_scale=DH ** -0.5)
                    o = jnp.transpose(oh, (0, 2, 1, 3)).reshape(B_a, T_a, D_a)
                    h = h + jnp.matmul(o, li["wo"].astype(dt), preferred_element_type=jnp.float32).astype(dt)
                return jnp.mean(h.astype(jnp.float32) ** 2)
            results["B5_Pallas_FlashAttn_NO_CACHE"] = bench_fn("B5_Pallas_FlashAttn_NO_CACHE", p_swa_c, _run_fa, swa_flops_6L, B_a * T_a)
        except Exception as e:
            print(f"  [{'B5_Pallas_FlashAttn_NO_CACHE':36s}] FAILED: {str(e).splitlines()[0]}", flush=True)

    # B6: Pure XLA Dense Causal SWA (NO cache, T=512 — tests XLA native matmul+softmax fusion!)
    def _run_dense_nocache(pr):
        h = x_att
        m = jnp.tril(jnp.ones((T_a, T_a), dtype=bool))[None, None, :, :]
        for i in range(nL_a):
            li = pr[f"l{i}"]
            qkv = jnp.matmul(h, li["wqkv"].astype(dt), preferred_element_type=jnp.float32).astype(dt)
            q = rope_neox_q(qkv[..., : NH * DH].reshape(B_a, T_a, NH, DH))
            k = rope_neox_k(qkv[..., NH * DH : (NH + 1) * DH], cos_q, sin_q)
            v = qkv[..., (NH + 1) * DH :]
            sc = jnp.einsum("bthd,bsd->bhts", q, k, preferred_element_type=jnp.float32) * (DH ** -0.5)
            prb = jax.nn.softmax(jnp.where(m, sc, -1e9), axis=-1).astype(dt)
            o = jnp.einsum("bhts,bsd->bthd", prb, v, preferred_element_type=jnp.float32).reshape(B_a, T_a, D_a).astype(dt)
            h = h + jnp.matmul(o, li["wo"].astype(dt), preferred_element_type=jnp.float32).astype(dt)
        return jnp.mean(h.astype(jnp.float32) ** 2)
    results["B6_DenseXLA_Causal_NO_CACHE"] = bench_fn("B6_DenseXLA_Causal_NO_CACHE", p_swa_c, _run_dense_nocache, swa_flops_6L, B_a * T_a)

    # B6b: Pure XLA Dense Causal SWA WITH KV CACHE (W=512, KV=1024, NO Pallas, NO scan!)
    def _run_dense_cache(pr):
        h = x_att
        qi = jnp.arange(W_a, W_a + T_a, dtype=jnp.int32)
        ki = jnp.arange(W_a + T_a, dtype=jnp.int32)
        dist = qi[:, None] - ki[None, :]
        m = ((dist >= 0) & (dist < W_a))[None, None, :, :]
        for i in range(nL_a):
            li = pr[f"l{i}"]
            qkv = jnp.matmul(h, li["wqkv"].astype(dt), preferred_element_type=jnp.float32).astype(dt)
            q = rope_neox_q(qkv[..., : NH * DH].reshape(B_a, T_a, NH, DH))
            k = rope_neox_k(jnp.concatenate([kp_att, qkv[..., NH * DH : (NH + 1) * DH]], axis=1), cos_cat, sin_cat)
            v = jnp.concatenate([vp_att, qkv[..., (NH + 1) * DH :]], axis=1)
            sc = jnp.einsum("bthd,bsd->bhts", q, k, preferred_element_type=jnp.float32) * (DH ** -0.5)
            prb = jax.nn.softmax(jnp.where(m, sc, -1e9), axis=-1).astype(dt)
            o = jnp.einsum("bhts,bsd->bthd", prb, v, preferred_element_type=jnp.float32).reshape(B_a, T_a, D_a).astype(dt)
            h = h + jnp.matmul(o, li["wo"].astype(dt), preferred_element_type=jnp.float32).astype(dt)
        return jnp.mean(h.astype(jnp.float32) ** 2)
    results["B6b_DenseXLA_SWA_WITH_CACHE"] = bench_fn("B6b_DenseXLA_SWA_WITH_CACHE", p_swa_c, _run_dense_cache, swa_flops_6L, B_a * T_a)

    # B7: 6-Layer Pure GLA-SSD (C=128, H=4x128)
    cfg_gla = SolomonV7Config(d_model=D_a, n_heads=NH, d_head=DH, gla_chunk_size=min(128, T_a), dtype=dt)
    mod_gla = GatedLinearAttentionSSD(cfg_gla)
    m0_gla = jnp.zeros((B_a, NH, DH, DH), dtype=jnp.float32)
    p_gla = {f"l{i}": mod_gla.init(jax.random.PRNGKey(300 + i), x_att, m0_gla, False)["params"] for i in range(nL_a)}
    gla_flops_6L = nL_a * (6.0 * (4.0 * D_a * D_a) + 3.0 * (4.0 * 128.0 * D_a + 4.0 * NH * DH * DH)) * (B_a * T_a)
    def _run_gla6(pr):
        h = x_att
        for i in range(nL_a):
            h = h + mod_gla.apply({"params": pr[f"l{i}"]}, h, m0_gla, False)
        return jnp.mean(h.astype(jnp.float32) ** 2)
    results["B7_6L_GLA_SSD_C128"] = bench_fn("B7_6L_GLA_SSD_C128", p_gla, _run_gla6, gla_flops_6L, B_a * T_a)

    # ======================================================================================
    # SECTION C: LM-HEAD + CROSS-ENTROPY + BAYES-RAM SHOWDOWN (V=4096 & V=8192!)
    # ======================================================================================
    print("\n--- SECTION C: LM-HEAD + CROSS-ENTROPY + BAYES-RAM SHOWDOWN (B=64, T=512) ---", flush=True)
    M_tot = B_a * T_a
    h_head = jax.device_put(jax.random.normal(rng, (M_tot, D_a), dtype=dt))

    for V_h in (4096, 8192):
        y_head = jax.device_put(jax.random.randint(jax.random.PRNGKey(7), (M_tot,), 0, V_h, dtype=jnp.int32))
        ids5_h = jax.device_put(jax.random.randint(jax.random.PRNGKey(8), (M_tot, 5), 0, V_h, dtype=jnp.int32))
        pr5_h = jax.device_put(jax.random.uniform(jax.random.PRNGKey(9), (M_tot, 5), dtype=jnp.float32) * 0.15)
        p_hd = {
            "tw": jax.random.normal(jax.random.PRNGKey(400), (D_a, V_h), dtype=jnp.float32) * 0.02,
            "lb": jnp.zeros((V_h,), dtype=jnp.float32),
            "g5": jnp.full((5,), 0.08, dtype=jnp.float32),
        }
        hd_flops = 6.0 * D_a * V_h * M_tot
        ch_m = min(M_tot, 4096)
        n_ch = M_tot // ch_m

        # C1: Current v7 Cut-CE (chunk=4096 + scatter-add + 24*tanh + @jax.checkpoint)
        def _c1_v7_cutce(pr, _V=V_h, _cm=ch_m, _nc=n_ch):
            hf = h_head.reshape(_nc, _cm, D_a)
            idf = ids5_h.reshape(_nc, _cm, 5)
            bsf = (jnp.log1p(pr5_h * (_V - 1)) * pr["g5"][None, :]).reshape(_nc, _cm, 5)
            yf = y_head.reshape(_nc, _cm)
            tw = pr["tw"].astype(dt)
            lb = pr["lb"]
            ridx = jnp.broadcast_to(jnp.arange(_cm, dtype=jnp.int32)[:, None], (_cm, 5))
            @jax.checkpoint
            def _fn(hc, ic, bc, yc, tw_i, lb_i):
                lg = jnp.matmul(hc, tw_i, preferred_element_type=jnp.float32) + lb_i[None, :]
                lg = lg.at[ridx, ic].add(bc)
                lg = 24.0 * jnp.tanh(lg / 24.0)
                return optax.softmax_cross_entropy_with_integer_labels(lg, yc).mean() / jnp.log(2.0)
            _, ls = jax.lax.scan(lambda _, x: (None, _fn(x[0], x[1], x[2], x[3], tw, lb)), None, (hf, idf, bsf, yf))
            return jnp.mean(ls)

        # C2: Cut-CE WITHOUT scatter-add (keeps 24*tanh + @jax.checkpoint)
        def _c2_noscatter(pr, _cm=ch_m, _nc=n_ch):
            hf = h_head.reshape(_nc, _cm, D_a)
            yf = y_head.reshape(_nc, _cm)
            tw = pr["tw"].astype(dt)
            lb = pr["lb"]
            @jax.checkpoint
            def _fn(hc, yc, tw_i, lb_i):
                lg = jnp.matmul(hc, tw_i, preferred_element_type=jnp.float32) + lb_i[None, :]
                lg = 24.0 * jnp.tanh(lg / 24.0)
                return optax.softmax_cross_entropy_with_integer_labels(lg, yc).mean() / jnp.log(2.0)
            _, ls = jax.lax.scan(lambda _, x: (None, _fn(x[0], x[1], tw, lb)), None, (hf, yf))
            return jnp.mean(ls)

        # C3: Cut-CE WITHOUT scatter AND WITHOUT tanh + Exact Convex p_mix BAYES-RAM!
        def _c3_cutce_pmix(pr, _cm=ch_m, _nc=n_ch):
            hf = h_head.reshape(_nc, _cm, D_a)
            idf = ids5_h.reshape(_nc, _cm, 5)
            pf = pr5_h.reshape(_nc, _cm, 5)
            yf = y_head.reshape(_nc, _cm)
            tw = pr["tw"].astype(dt)
            lb = pr["lb"]
            g = jax.nn.sigmoid(pr["g5"]) * 0.15  # convex weights summing <= 0.75
            g_sum = jnp.sum(g)
            @jax.checkpoint
            def _fn(hc, ic, pc, yc, tw_i, lb_i):
                lg = jnp.matmul(hc, tw_i, preferred_element_type=jnp.float32) + lb_i[None, :]
                nll_nn = optax.softmax_cross_entropy_with_integer_labels(lg, yc)
                p_nn = jnp.exp(-nll_nn)
                hit = (ic == yc[:, None]).astype(jnp.float32)
                p_ram = jnp.sum(hit * pc * g[None, :], axis=-1)
                p_mix = (1.0 - g_sum) * p_nn + p_ram + 1e-12
                return -jnp.mean(jnp.log2(p_mix))
            _, ls = jax.lax.scan(lambda _, x: (None, _fn(x[0], x[1], x[2], x[3], tw, lb)), None, (hf, idf, pf, yf))
            return jnp.mean(ls)

        # C4: FULL UN-CHUNKED LM-Head (NO scan, NO @checkpoint, NO scatter, NO tanh + Convex p_mix!)
        def _c4_full_pmix(pr):
            lg = jnp.matmul(h_head, pr["tw"].astype(dt), preferred_element_type=jnp.float32) + pr["lb"][None, :]
            nll_nn = optax.softmax_cross_entropy_with_integer_labels(lg, y_head)
            p_nn = jnp.exp(-nll_nn)
            g = jax.nn.sigmoid(pr["g5"]) * 0.15
            p_ram = jnp.sum((ids5_h == y_head[:, None]).astype(jnp.float32) * pr5_h * g[None, :], axis=-1)
            return -jnp.mean(jnp.log2((1.0 - jnp.sum(g)) * p_nn + p_ram + 1e-12))

        if V_h == 4096:
            results["C1_V4096_v7_CutCE+Scatter+Tanh"] = bench_fn("C1_V4096_v7_CutCE+Scatter+Tanh", p_hd, _c1_v7_cutce, hd_flops, M_tot)
            results["C2_V4096_CutCE_NoScatter+Tanh"] = bench_fn("C2_V4096_CutCE_NoScatter+Tanh", p_hd, _c2_noscatter, hd_flops, M_tot)
            results["C3_V4096_CutCE_ConvexPMix"] = bench_fn("C3_V4096_CutCE_ConvexPMix", p_hd, _c3_cutce_pmix, hd_flops, M_tot)
            results["C4_V4096_FullHead_ConvexPMix"] = bench_fn("C4_V4096_FullHead_ConvexPMix", p_hd, _c4_full_pmix, hd_flops, M_tot)
        else:
            results["C5_V8192_v7_CutCE+Scatter+Tanh"] = bench_fn("C5_V8192_v7_CutCE+Scatter+Tanh", p_hd, _c1_v7_cutce, hd_flops, M_tot)
            results["C6_V8192_CutCE_ConvexPMix"] = bench_fn("C6_V8192_CutCE_ConvexPMix", p_hd, _c3_cutce_pmix, hd_flops, M_tot)
            results["C7_V8192_FullHead_ConvexPMix"] = bench_fn("C7_V8192_FullHead_ConvexPMix", p_hd, _c4_full_pmix, hd_flops, M_tot)

    # C8: Isolated TokenBayesRamEnricherV7
    cfg_ram = SolomonV7Config(vocab_size=4096, d_model=512, dtype=dt)
    mod_ram = TokenBayesRamEnricherV7(cfg_ram)
    hf_ram = jax.device_put(jax.random.randint(jax.random.PRNGKey(12), (B_a, T_a, 8), 0, 4096, dtype=jnp.uint16))
    p_ram = mod_ram.init(jax.random.PRNGKey(13), hf_ram)["params"]
    ram_flops = 6.0 * (320 * 256) * M_tot
    results["C8_TokenBayesRamEnricherV7"] = bench_fn(
        "C8_TokenBayesRamEnricherV7", p_ram,
        lambda pr: jnp.mean(mod_ram.apply({"params": pr}, hf_ram)[0].astype(jnp.float32) ** 2),
        ram_flops, M_tot,
    )

    # ======================================================================================
    # SECTION D: MEASURED COMPONENT BUDGET SUMMARY
    # ======================================================================================
    print("\n" + "=" * 102, flush=True)
    print("X-RAY SUMMARY (ALL VALUES MEASURED DIRECTLY ON YOUR HARDWARE!):", flush=True)
    for k, v in results.items():
        if v is not None:
            print(f"  {k:38s}: {v:7.2f} ms / step", flush=True)
    if all(results.get(k) is not None for k in ("A3_6L_MLP_B64_D512_pureBF16_2D", "C4_V4096_FullHead_ConvexPMix", "C8_TokenBayesRamEnricherV7")):
        attn_cands = [
            (k, results[k]) for k in (
                "B2_Splash128_fbwd_NeoX_noSeg_cat", "B3_Splash256_fbwd_NeoX_noSeg_cat",
                "B4_Splash256_fbwd_NeoX_NO_CACHE", "B5_Pallas_FlashAttn_NO_CACHE",
                "B6_DenseXLA_Causal_NO_CACHE", "B7_6L_GLA_SSD_C128",
            ) if results.get(k) is not None
        ]
        if attn_cands:
            best_a_name, best_a_ms = min(attn_cands, key=lambda x: x[1])
            mlp_ms = results["A3_6L_MLP_B64_D512_pureBF16_2D"]
            head4_ms = min(x for x in (results.get("C3_V4096_CutCE_ConvexPMix"), results.get("C4_V4096_FullHead_ConvexPMix")) if x is not None)
            ram_ms = results["C8_TokenBayesRamEnricherV7"]
            est_step_ms = mlp_ms + best_a_ms + head4_ms + ram_ms
            est_ktok = (B_a * T_a) / (est_step_ms / 1000.0) / 1e3
            est_min_4k = (1000.0 / ((est_ktok * 2.95) / 1e3)) / 60.0
            print("-" * 102, flush=True)
            print(
                f"FASTEST MEASURED 6L COMPOSITION: MLP({mlp_ms:.1f}ms) + {best_a_name}({best_a_ms:.1f}ms) + "
                f"Head4K({head4_ms:.1f}ms) + RAM({ram_ms:.1f}ms) = {est_step_ms:.1f} ms/step "
                f"-> {est_ktok:.0f} ktok/s -> {est_min_4k:.2f} min/epoch on FULL 1,000 MB enwik9 (V=4096)!",
                flush=True,
            )
    print("=" * 102, flush=True)


if __name__ == "__main__":
    main()
