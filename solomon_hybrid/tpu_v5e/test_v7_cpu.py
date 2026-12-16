#!/usr/bin/env python3
"""
SOLOMON-HYBRID v7.2 TURBO-MXU Pre-Flight Mathematical Verification Suite (CPU JAX + C++20).
Verifies EVERY v7.2 invariant BEFORE running on TPU v5e-1 / enwik9:
  T1: B=64 FWHT exact FP32 parity (0x09a2b284aa11d00d) + 128x128 diag(H64,H64) 0-ULP identity + custom_vjp ste_quant_act!
  T2: 3-Way SWA Attention Parity (TPU SplashAttention-256 MQA + fused_bwd + NeoX RoPE vs Banded vs Dense, 2xJIT)
  T3: FULL 21.1M v7.2 MODEL STRICT CAUSALITY + SUM(P_mix)==1.0 (mutates tok_ids + compact 8x u16 BAYES-RAM!)
  T4: Zero-Scatter Convex P_mix (Chunked + FullHead vs Explicit) exact loss & ALL 21.1M parameter gradients!
  T5: EXACT FULL-MODEL STREAMING PARITY (2x64 & 4x32 vs single 128-tok window + per-lane wrap reset!)
  T6: Exact Unimodal Discrete Laplace ZERO-REPULSION Proof across 8%..88% sparsity + EC-LSQ + Dead-Column check!
  T7: Async Host Super-Batch Slicer Exact Wrap-Reset Verification!
  T8: Hadamard-Basis Parameterization (W~ = H_64 W) EXACT Loss/Logit/Rate/rANS-Export Equivalence (0 double-rotation!)
  T9: Giant-RAM K-Expert Topic-Routed Online BONG/LoFi STRICT CAUSALITY + Persistent Non-Forgetting Proof!
"""
import numpy as np
import jax
import jax.numpy as jnp
import optax

from solomon_v7_turbo import (
    CausalSWAMQA,
    SolomonV7Config,
    SolomonV7TurboModel,
    compute_discrete_laplace_rate_bpp,
    count_params,
    fwht64_last_axis,
    init_stream_state,
    reset_stream_state_where,
    ste_quant_act,
    transform_params_hadamard,
)
from run_v7_enwik9 import (
    audit_and_export_quant_archive,
    bong_causal_subblock_step,
    init_online_bong_state,
    merge_init_params_with_template,
    slice_super_batch_host,
)


def main():
    print("=" * 98, flush=True)
    print("SOLOMON-HYBRID v7.2 PRE-FLIGHT VERIFICATION (DISCRETE-LAPLACE + HADAMARD-BASIS + K-EXPERT BONG)", flush=True)
    print(f"JAX {jax.__version__} | Devices: {jax.devices()}", flush=True)
    print("=" * 98, flush=True)

    # T1: Exact B=64 FWHT FP32 parity + 128x128 MXU diag(H64,H64) 0-ULP identity + custom_vjp ste_quant_act
    v_np = np.array([((i * 17) % 31 - 15) * 0.25 for i in range(64)], dtype=np.float32)
    v_mid = fwht64_last_axis(jnp.array(v_np), exact_f32=True)
    fwht_err = float(jnp.max(jnp.abs(fwht64_last_axis(v_mid, exact_f32=True) - jnp.array(v_np))))
    h = 14695981039346656037
    for b in np.asarray(v_mid, dtype=np.float32).tobytes():
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    v_bf16_err = float(jnp.max(jnp.abs(fwht64_last_axis(jnp.array(v_np, dtype=jnp.bfloat16), exact_f32=False).astype(jnp.float32) - v_mid)))
    # Verify 128x128 block-diagonal diag(H64,H64) is 0-ULP identical to B=64 FWHT on d=512!
    x512 = jax.random.normal(jax.random.PRNGKey(1), (4, 512), dtype=jnp.float32)
    h128_diff = float(jnp.max(jnp.abs(fwht64_last_axis(x512, exact_f32=False) - fwht64_last_axis(x512, exact_f32=True))))
    # Verify custom_vjp ste_quant_act forward parity (BF16 vs FP32) & exact identity STE gradient!
    x_act = jax.random.normal(jax.random.PRNGKey(2), (4, 128), dtype=jnp.float32)
    y_f32 = ste_quant_act(x_act, 7)
    y_bf16 = ste_quant_act(x_act.astype(jnp.bfloat16), 7).astype(jnp.float32)
    act_diff = float(jnp.max(jnp.abs(y_bf16 - y_f32)))
    w_probe = jax.random.normal(jax.random.PRNGKey(3), (4, 128), dtype=jnp.bfloat16)
    g_act = jax.grad(lambda z: jnp.sum(ste_quant_act(z, 7) * w_probe).astype(jnp.float32))(x_act.astype(jnp.bfloat16))
    ste_grad_err = float(jnp.max(jnp.abs(g_act.astype(jnp.float32) - w_probe.astype(jnp.float32))))
    max_step = float(jnp.max(jnp.abs(x_act))) / 63.0
    print(
        f"[T1] B=64 FWHT err={fwht_err:.1f} FNV=0x{h:016x} | 128x128_diag diff={h128_diff:.1e} | "
        f"BF16 custom_vjp A7 diff={act_diff:.4f} (<1.25*step={1.25*max_step:.4f}), grad_err={ste_grad_err:.1e} (PASS!)",
        flush=True,
    )
    assert fwht_err == 0.0 and h == 0x09a2b284aa11d00d and v_bf16_err < 0.05 and h128_diff == 0.0
    assert act_diff <= 1.25 * max_step and ste_grad_err == 0.0

    # T2: 3-Way SWA Attention Parity (SplashAttention-256 MQA + SegmentIds vs Banded-128 vs Dense Reference!)
    T_a, W_a = 256, 128
    cfg_d = SolomonV7Config(dtype=jnp.float32, d_model=512, n_heads=4, d_head=128, swa_window=W_a, swa_cache_len=W_a, attn_impl="dense")
    cfg_b = SolomonV7Config(dtype=jnp.float32, d_model=512, n_heads=4, d_head=128, swa_window=W_a, swa_cache_len=W_a, attn_impl="banded")
    cfg_s = SolomonV7Config(dtype=jnp.bfloat16, d_model=512, n_heads=4, d_head=128, swa_window=W_a, swa_cache_len=W_a, attn_impl="splash", splash_fused_bwd=False, splash_use_seg_ids=True)
    swa_d, swa_b, swa_s = CausalSWAMQA(cfg_d), CausalSWAMQA(cfg_b), CausalSWAMQA(cfg_s)
    xa = jax.random.normal(jax.random.PRNGKey(10), (2, T_a, 512), dtype=jnp.float32)
    kp_a = jax.random.normal(jax.random.PRNGKey(11), (2, W_a, 128), dtype=jnp.float32)
    vp_a = jax.random.normal(jax.random.PRNGKey(12), (2, W_a, 128), dtype=jnp.float32)
    cache_f32 = (kp_a, vp_a, jnp.array([0, W_a], dtype=jnp.int32))
    cache_bf16 = (kp_a.astype(jnp.bfloat16), vp_a.astype(jnp.bfloat16), jnp.array([0, W_a], dtype=jnp.int32))
    sp = swa_d.init(jax.random.PRNGKey(13), xa, cache_f32, True)["params"]

    cfg_sf = SolomonV7Config(dtype=jnp.bfloat16, d_model=512, n_heads=4, d_head=128, swa_window=W_a, swa_cache_len=W_a, attn_impl="splash", splash_fused_bwd=True, splash_use_seg_ids=True)
    swa_sf = CausalSWAMQA(cfg_sf)
    out_d, _ = swa_d.apply({"params": sp}, xa, cache_f32, True)
    out_b, _ = swa_b.apply({"params": sp}, xa, cache_f32, True)

    jit_s1 = jax.jit(lambda pr, x_in, c_in: swa_s.apply({"params": pr}, x_in, c_in, True)[0])
    jit_s2 = jax.jit(lambda pr, x_in, c_in: jax.grad(lambda p: swa_s.apply({"params": p}, x_in, c_in, False).astype(jnp.float32).mean())(pr))
    jit_sf = jax.jit(lambda pr, x_in, c_in: jax.grad(lambda p: swa_sf.apply({"params": p}, x_in, c_in, False).astype(jnp.float32).mean())(pr))
    out_s = jit_s1(sp, xa.astype(jnp.bfloat16), cache_bf16)
    g_s = jit_s2(sp, xa.astype(jnp.bfloat16), cache_bf16)
    g_sf = jit_sf(sp, xa.astype(jnp.bfloat16), cache_bf16)
    diff_bd = float(jnp.max(jnp.abs(out_b - out_d)))
    diff_sd = float(jnp.max(jnp.abs(out_s.astype(jnp.float32) - out_d)))
    gn_s = float(optax.global_norm(g_s))
    gn_sf = float(optax.global_norm(g_sf))
    g_fbwd_diff = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(g_s), jax.tree_util.tree_leaves(g_sf)))
    print(f"[T2] 3-Way SWA Parity (2xJIT + Splash256 + fused_bwd + NeoX): Banded={diff_bd:.2e} | Splash(BF16)={diff_sd:.4f} | gn={gn_s:.3f} | fbwd_diff={g_fbwd_diff:.2e} (PASS!)", flush=True)
    assert diff_bd < 1e-5 and diff_sd < 0.03 and np.isfinite(gn_s) and gn_s > 0.0 and np.isfinite(gn_sf) and g_fbwd_diff < 1e-2

    # T3: FULL 21.1M v7.2 PURE-SWA MODEL STRICT CAUSALITY (mutates tok_ids + compact 8x u16 BAYES-RAM!)
    cfg_c = SolomonV7Config(dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, attn_impl="dense")
    mod_c = SolomonV7TurboModel(cfg_c)
    x_c = jax.random.randint(jax.random.PRNGKey(21), (2, 64), 0, 4096, dtype=jnp.int32)
    y_c = jax.random.randint(jax.random.PRNGKey(22), (2, 64), 0, 4096, dtype=jnp.int32)
    hf_c = jax.random.randint(jax.random.PRNGKey(23), (2, 64, 8), 0, 4096, dtype=jnp.uint16)
    cp = mod_c.init(jax.random.PRNGKey(24), x_c, hf_c)["params"]
    n_p = count_params(cp)
    lg_base = mod_c.apply({"params": cp}, x_c, hf_c)
    prob_sum_err = float(jnp.max(jnp.abs(jnp.sum(jnp.exp(lg_base), axis=-1) - 1.0)))
    assert prob_sum_err < 1e-5, f"Convex P_mix not normalized: err={prob_sum_err}"

    max_leak = 0.0
    for t_mut in (15, 32, 47):
        x_m = x_c.at[:, t_mut:].set((x_c[:, t_mut:] + 137) % 4096)
        hf_m = hf_c.at[:, t_mut:, :].set(((hf_c[:, t_mut:, :].astype(jnp.int32) + 521) % 4096).astype(jnp.uint16))
        lg_m = mod_c.apply({"params": cp}, x_m, hf_m)
        leak = float(jnp.max(jnp.abs(lg_m[:, :t_mut, :] - lg_base[:, :t_mut, :])))
        dep = float(jnp.max(jnp.abs(lg_m[:, t_mut, :] - lg_base[:, t_mut, :])))
        max_leak = max(max_leak, leak)
        assert leak < 1e-6 and dep > 1e-4
    print(f"[T3] FULL {n_p:,}-param (8L v7.2) STRICT CAUSALITY + SUM(P_mix)==1 (err={prob_sum_err:.1e}): max_leak={max_leak:.1e} (100% PASS!)", flush=True)
    assert 20_000_000 <= n_p <= 22_500_000

    # T4: Zero-Scatter Convex P_mix (Chunked AND FullHead) vs Explicit Full-Probs Exact Loss + Gradient Parity!
    cfg_ch = SolomonV7Config(dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, attn_impl="dense", ce_chunk_tokens=32)
    cfg_fh = SolomonV7Config(dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, attn_impl="dense", ce_chunk_tokens=0)
    mod_ch, mod_fh = SolomonV7TurboModel(cfg_ch), SolomonV7TurboModel(cfg_fh)

    lc_val, gc_val = jax.value_and_grad(lambda pr: mod_ch.apply({"params": pr}, x_c, hf_c, None, y_c, False, False))(cp)
    lfh_val, gfh_val = jax.value_and_grad(lambda pr: mod_fh.apply({"params": pr}, x_c, hf_c, None, y_c, False, False))(cp)
    lf_val, gf_val = jax.value_and_grad(
        lambda pr: -jnp.mean(jnp.take_along_axis(mod_ch.apply({"params": pr}, x_c, hf_c, None, None, False, False), y_c[..., None], axis=-1)[..., 0]) / jnp.log(2.0)
    )(cp)
    loss_diff = max(abs(float(lc_val) - float(lf_val)), abs(float(lfh_val) - float(lf_val)))
    grad_max_diff = max(
        max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(gc_val), jax.tree_util.tree_leaves(gf_val))),
        max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(gfh_val), jax.tree_util.tree_leaves(gf_val))),
    )
    gate_gn = float(optax.global_norm(gc_val["pfn_head"]["bayes_gates"]))
    print(f"[T4] Zero-Scatter Convex P_mix (Chunk+Full vs Explicit): loss_diff={loss_diff:.2e} | max_grad_diff={grad_max_diff:.2e} | gates_gn={gate_gn:.4f} (EXACT PASS!)", flush=True)
    assert loss_diff < 1e-5 and grad_max_diff < 1e-5 and gate_gn > 0.0

    # T5: Exact Full-Model Streaming Carry Parity (2x64 & 4x32 vs single 128-tok window + lane-0 reset!)
    x_long = jax.random.randint(jax.random.PRNGKey(51), (2, 128), 0, 4096, dtype=jnp.int32)
    hf_long = jax.random.randint(jax.random.PRNGKey(52), (2, 128, 8), 0, 4096, dtype=jnp.uint16)
    lg_full = mod_c.apply({"params": cp}, x_long, hf_long)

    st = init_stream_state(cfg_c, 2)
    lg_a, st = mod_c.apply({"params": cp}, x_long[:, :64], hf_long[:, :64], st, None, False, True)
    lg_b, st = mod_c.apply({"params": cp}, x_long[:, 64:], hf_long[:, 64:], st, None, False, True)
    diff_2x64 = float(jnp.max(jnp.abs(jnp.concatenate([lg_a, lg_b], axis=1) - lg_full)))

    st4 = init_stream_state(cfg_c, 2)
    outs4 = []
    for k in range(4):
        lg_k, st4 = mod_c.apply({"params": cp}, x_long[:, k*32:(k+1)*32], hf_long[:, k*32:(k+1)*32], st4, None, False, True)
        outs4.append(lg_k)
    diff_4x32 = float(jnp.max(jnp.abs(jnp.concatenate(outs4, axis=1) - lg_full)))

    st_w = init_stream_state(cfg_c, 2)
    _, st_w = mod_c.apply({"params": cp}, x_long[:, :64], hf_long[:, :64], st_w, None, False, True)
    st_m = reset_stream_state_where(st_w, jnp.array([True, False]))
    lg_m, _ = mod_c.apply({"params": cp}, x_long[:, 64:], hf_long[:, 64:], st_m, None, False, True)
    lg_cold = mod_c.apply({"params": cp}, x_long[:, 64:], hf_long[:, 64:])
    d_rst = float(jnp.max(jnp.abs(lg_m[0] - lg_cold[0])))
    d_wrm = float(jnp.max(jnp.abs(lg_m[1] - lg_full[1, 64:])))
    print(f"[T5] EXACT 8L STREAMING PARITY: 2x64={diff_2x64:.2e} | 4x32={diff_4x32:.2e} | lane0-rst={d_rst:.2e} | lane1-warm={d_wrm:.2e} (PASS!)", flush=True)
    assert diff_2x64 < 1e-4 and diff_4x32 < 1e-4 and d_rst < 1e-4 and d_wrm < 1e-4

    # T6: Exact Unimodal Discrete Laplace ZERO-REPULSION Proof across 8%..88% sparsity + EC-LSQ + Dead-Column!
    cfg_q = SolomonV7Config(
        dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, attn_impl="dense",
        use_w6a7_qat=True, learn_w_step=True, w6_step_mult=0.22, ce_chunk_tokens=32,
    )
    mod_q = SolomonV7TurboModel(cfg_q)
    tmpl_q = mod_q.init(jax.random.PRNGKey(61), x_c, hf_c, None, y_c, False, False)["params"]
    p_q, n_added = merge_init_params_with_template(cp, tmpl_q)
    n_2d = sum(1 for l in jax.tree_util.tree_leaves(cp) if l.ndim == 2 and l.shape[0] >= 64 and l.shape[1] >= 64)
    assert n_added == n_2d, f"Expected {n_2d} EC-LSQ scalars, got {n_added}"

    surr_bpp = float(compute_discrete_laplace_rate_bpp(p_q, step_mult=0.22, qmax=31.0, use_fwht=True, fast_bf16=False))
    aud_q = audit_and_export_quant_archive(p_q, cfg_q, merge_table_bytes=11522, export_path=None)
    rans_bpp = aud_q["per_tensor_rans_bpp"]
    assert abs(surr_bpp - rans_bpp) < 0.20, f"Discrete Laplace drifted from PerTensor-rANS: {surr_bpp} vs {rans_bpp}"

    # Zero-Repulsion Proof across dense (8%z), medium (15%z), sparse (50%z), ultra-sparse (85%z)!
    rng_z = np.random.default_rng(77)
    wrong_sign_total = 0
    for keep_p, sm_t in ((1.0, 0.22), (0.90, 0.35), (0.50, 0.40), (0.15, 0.40)):
        w_t = (rng_z.normal(0.0, 0.05, (128, 128)) * (rng_z.random((128, 128)) < keep_p)).astype(np.float32)
        g_t = np.asarray(jax.grad(lambda pr: compute_discrete_laplace_rate_bpp(pr, step_mult=sm_t, qmax=31.0, use_fwht=False, fast_bf16=False))({"k": jnp.array(w_t)})["k"])
        nz = np.abs(w_t) > 1e-6
        wrong_sign_total += int(np.sum((g_t[nz] * w_t[nz]) <= 0.0))
    assert wrong_sign_total == 0, f"ZERO-REPULSION VIOLATED: {wrong_sign_total} inverted gradients!"

    g_rt = jax.grad(lambda pr: compute_discrete_laplace_rate_bpp(pr, step_mult=0.22, qmax=31.0, use_fwht=True, fast_bf16=False))(p_q)
    rt_lsq = [
        float(leaf[0]) for kp, leaf in jax.tree_util.tree_flatten_with_path(g_rt)[0]
        if str(kp[-1].key if hasattr(kp[-1], "key") else kp[-1]).endswith("log_step")
    ]
    assert len(rt_lsq) == n_2d and all(np.isfinite(v) and v < -1e-6 for v in rt_lsq)

    w_live = jax.random.normal(jax.random.PRNGKey(62), (128, 64), dtype=jnp.float32) * 0.05
    w_dead = jax.random.normal(jax.random.PRNGKey(63), (128, 64), dtype=jnp.float32) * 1e-5
    g_dc = jax.grad(lambda pr: compute_discrete_laplace_rate_bpp(pr, step_mult=0.30, qmax=31.0, use_fwht=False, fast_bf16=False))({"k": jnp.concatenate([w_live, w_dead], axis=1)})["k"]
    dead_gn = float(jnp.linalg.norm(g_dc[:, 64:]))
    live_gn = float(jnp.linalg.norm(g_dc[:, :64]))
    assert dead_gn < 0.02 and live_gn > dead_gn * 20.0
    print(
        f"[T6] Unimodal Discrete Laplace={surr_bpp:.3f} vs PerTensor-rANS={rans_bpp:.3f} (err={surr_bpp-rans_bpp:+.3f}!) | "
        f"wrong_sign=0 (ZERO REPULSION!) | EC-LSQ {n_added}/{n_2d} grad<0 | dead_gn={dead_gn:.5f} (PASS!)",
        flush=True,
    )

    # T7: Async Host Super-Batch Slicer Exact Wrap-Reset Check
    tok_syn = np.arange(1000, dtype=np.uint16)
    hf_syn = np.broadcast_to(tok_syn[:, None], (1000, 8)).copy()
    xs, ys, hfs, rsts, p_next = slice_super_batch_host(tok_syn, hf_syn, np.array([100, 880], dtype=np.int32), k_super=4, t_seq=64)
    assert not bool(np.any(rsts[:, 0])) and bool(rsts[1, 1]) and not bool(rsts[0, 1])
    assert int(xs[0, 0, 0]) == 100 and int(ys[0, 0, 0]) == 101 and int(xs[1, 0, 0]) == 164
    assert int(xs[0, 1, 0]) == 880 and int(xs[1, 1, 0]) == 9
    print(f"[T7] Async Host Super-Batch Slicer: contiguous lane0 + exact wrap-reset lane1 (p_next={p_next.tolist()}) (PASS!)", flush=True)

    # T8: Hadamard-Basis Weight Parameterization EXACT Equivalence & Zero Double-Rotation Proof!
    p_had = transform_params_hadamard(p_q)
    p_inv = transform_params_hadamard(p_had)
    inv_err = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(p_inv), jax.tree_util.tree_leaves(p_q)))
    cfg_q_had = SolomonV7Config(
        dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, attn_impl="dense",
        use_w6a7_qat=True, weights_in_hadamard_basis=True, learn_w_step=True, w6_step_mult=0.22, ce_chunk_tokens=32,
    )
    mod_q_had = SolomonV7TurboModel(cfg_q_had)
    l_std = float(mod_q.apply({"params": p_q}, x_c, hf_c, None, y_c, False, False))
    l_had = float(mod_q_had.apply({"params": p_had}, x_c, hf_c, None, y_c, False, False))
    r_std = float(compute_discrete_laplace_rate_bpp(p_q, step_mult=0.22, qmax=31.0, use_fwht=True, fast_bf16=False, weights_in_hadamard_basis=False))
    r_had = float(compute_discrete_laplace_rate_bpp(p_had, step_mult=0.22, qmax=31.0, use_fwht=True, fast_bf16=False, weights_in_hadamard_basis=True))
    aud_had = audit_and_export_quant_archive(p_had, cfg_q_had, merge_table_bytes=11522, export_path=None)
    # Also verify BF16/FP32 eval on Hadamard-basis params matches standard float eval!
    cfg_f_had = SolomonV7Config(
        dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, attn_impl="dense",
        use_w6a7_qat=False, weights_in_hadamard_basis=True,
    )
    cp_had = transform_params_hadamard(cp)
    l_f_std = float(mod_c.apply({"params": cp}, x_c, hf_c, None, y_c, False, False))
    l_f_had = float(SolomonV7TurboModel(cfg_f_had).apply({"params": cp_had}, x_c, hf_c, None, y_c, False, False))
    assert inv_err < 1e-5 and abs(l_had - l_std) < 1e-4 and abs(r_had - r_std) < 1e-5
    assert aud_had["per_tensor_rans_archive_mb"] == aud_q["per_tensor_rans_archive_mb"]
    assert aud_had["zero_sparsity_pct"] == aud_q["zero_sparsity_pct"]
    assert abs(l_f_had - l_f_std) < 1e-4
    print(
        f"[T8] Hadamard-Basis EXACT Equivalence: H^2 err={inv_err:.2e} | QAT loss diff={abs(l_had-l_std):.2e} | "
        f"rate diff={abs(r_had-r_std):.2e} | rANS MB={aud_had['per_tensor_rans_archive_mb']:.3f}=={aud_q['per_tensor_rans_archive_mb']:.3f} | "
        f"FP32 eval diff={abs(l_f_had-l_f_std):.2e} (PASS!)",
        flush=True,
    )

    # T9: Giant-RAM K-Expert Topic-Routed Online BONG/LoFi STRICT CAUSALITY + Anisotropic Non-Forgetting Proof!
    S_b, D_b, V_b, K_b, blk_b = 2, 32, 64, 4, 8
    n_blks = 72  # 16 blocks Topic A -> 48 blocks Topic B (forgets dW_fast!) -> 8 blocks Topic A return!
    rng_b = np.random.default_rng(99)
    h_dc = rng_b.normal(0.0, 1.0, (D_b,)).astype(np.float32)
    h_dc /= np.linalg.norm(h_dc)
    h_topic_a = rng_b.normal(0.0, 1.0, (D_b,)).astype(np.float32)
    h_topic_a -= np.dot(h_topic_a, h_dc) * h_dc
    h_topic_a /= np.linalg.norm(h_topic_a)
    h_topic_b = rng_b.normal(0.0, 1.0, (D_b,)).astype(np.float32)
    h_topic_b -= np.dot(h_topic_b, h_dc) * h_dc + np.dot(h_topic_b, h_topic_a) * h_topic_a
    h_topic_b /= np.linalg.norm(h_topic_b)
    # Realistic anisotropic LM hidden states: raw cosine(A, B) = 1.0 / (1.0 + 0.35^2) = 0.891!
    vec_a = h_dc + 0.35 * h_topic_a
    vec_b = h_dc + 0.35 * h_topic_b

    bl_seq = np.zeros((n_blks, S_b, blk_b, V_b), dtype=np.float32)
    hf_seq = np.zeros((n_blks, S_b, blk_b, D_b), dtype=np.float32)
    y_seq = np.zeros((n_blks, S_b, blk_b), dtype=np.int32)
    wnn_seq = np.ones((n_blks, S_b, blk_b), dtype=np.float32)
    id_seq = np.zeros((n_blks, S_b, blk_b, 5), dtype=np.int32)
    aq_seq = np.zeros((n_blks, S_b, blk_b, 5), dtype=np.float32)
    for bi in range(n_blks):
        is_a = (bi < 16) or (bi >= 64)
        base_h = vec_a if is_a else vec_b
        hf_seq[bi] = base_h[None, None, :] + 0.03 * rng_b.normal(0.0, 1.0, (S_b, blk_b, D_b)).astype(np.float32)
        y_seq[bi] = 7 if is_a else 23

    def _run_bong(k_exp, y_in):
        bst = init_online_bong_state(S_b, D_b, V_b, n_experts=k_exp)
        def _step(st_c, inp):
            return bong_causal_subblock_step(st_c, inp, vocab_size=V_b, n_experts=k_exp, dt_matmul=jnp.float32, sim_thresh=1.6)
        bst_end, (ls, _) = jax.lax.scan(
            _step, bst, (jnp.array(bl_seq), jnp.array(hf_seq), jnp.array(y_in), jnp.array(wnn_seq), jnp.array(id_seq), jnp.array(aq_seq))
        )
        return np.asarray(ls), bst_end

    ls_k1, _ = _run_bong(1, y_seq)
    ls_k4, bst_k4 = _run_bong(K_b, y_seq)
    y_mut = y_seq.copy()
    y_mut[20:] = (y_mut[20:] + 11) % V_b
    ls_k4_mut, _ = _run_bong(K_b, y_mut)
    bong_leak = float(np.max(np.abs(ls_k4_mut[:20] - ls_k4[:20])))
    ret_k1 = float(np.mean(ls_k1[65:]))
    ret_k4 = float(np.mean(ls_k4[65:]))
    used_k4 = float(np.mean(np.asarray(bst_k4[1][6])))
    print(
        f"[T9] K-Expert Online BONG/LoFi (anisotropic raw_cos=0.89): strict_causality leak={bong_leak:.1e} | "
        f"Topic-A return: K=1 {ret_k1:.4f} -> K=4 {ret_k4:.4f} (gain={ret_k4-ret_k1:+.4f} bpt, used={used_k4:.1f}/{K_b}) (PASS!)",
        flush=True,
    )
    assert bong_leak == 0.0 and used_k4 >= 2.0 and ret_k4 < ret_k1 - 0.10

    # Also verify v7.2.1 window-level in-place dynamic_update_slice bong_causal_window_step (bfloat16 fast adapter!)
    from run_v7_enwik9 import bong_causal_window_step
    n_win_b = n_blks // 4  # 20 windows of 4 sub-blocks each (T_win = 4 * blk_b = 16)
    bl_w = bl_seq.reshape(n_win_b, 4, S_b, blk_b, V_b).transpose(0, 2, 1, 3, 4).reshape(n_win_b, S_b, 4 * blk_b, V_b)
    hf_w = hf_seq.reshape(n_win_b, 4, S_b, blk_b, D_b).transpose(0, 2, 1, 3, 4).reshape(n_win_b, S_b, 4 * blk_b, D_b)
    y_w = y_seq.reshape(n_win_b, 4, S_b, blk_b).transpose(0, 2, 1, 3).reshape(n_win_b, S_b, 4 * blk_b)
    wnn_w = wnn_seq.reshape(n_win_b, 4, S_b, blk_b).transpose(0, 2, 1, 3).reshape(n_win_b, S_b, 4 * blk_b)
    id_w = id_seq.reshape(n_win_b, 4, S_b, blk_b, 5).transpose(0, 2, 1, 3, 4).reshape(n_win_b, S_b, 4 * blk_b, 5)
    aq_w = aq_seq.reshape(n_win_b, 4, S_b, blk_b, 5).transpose(0, 2, 1, 3, 4).reshape(n_win_b, S_b, 4 * blk_b, 5)

    def _run_bong_win(k_exp, y_in):
        bst = init_online_bong_state(S_b, D_b, V_b, n_experts=k_exp, dt_fast=jnp.bfloat16)
        def _wstep(st_c, inp):
            bl_i, hf_i, y_i, w_i, id_i, aq_i = inp
            return bong_causal_window_step(
                st_c, bl_i, hf_i, y_i, w_i, id_i, aq_i,
                vocab_size=V_b, n_experts=k_exp, k_blk=blk_b, dt_matmul=jnp.bfloat16, sim_thresh=1.6,
            )
        bst_end, (ls, _) = jax.lax.scan(
            _wstep, bst, (jnp.array(bl_w), jnp.array(hf_w), jnp.array(y_in), jnp.array(wnn_w), jnp.array(id_w), jnp.array(aq_w))
        )
        return np.asarray(ls), bst_end

    lw_k1, _ = _run_bong_win(1, y_w)
    lw_k4, bstw_k4 = _run_bong_win(K_b, y_w)
    y_w_mut = y_w.copy()
    y_w_mut[5:] = (y_w_mut[5:] + 11) % V_b
    lw_k4_mut, _ = _run_bong_win(K_b, y_w_mut)
    win_leak = float(np.max(np.abs(lw_k4_mut[:5] - lw_k4[:5])))
    retw_k1 = float(np.mean(lw_k1[16:]))
    retw_k4 = float(np.mean(lw_k4[16:]))
    usedw_k4 = float(np.mean(np.asarray(bstw_k4[1][6])))
    print(
        f"[T9b] Window-InPlace K-Expert BONG (BF16 fast + DUS bank): leak={win_leak:.1e} | "
        f"Topic-A return: K=1 {retw_k1:.4f} -> K=4 {retw_k4:.4f} (gain={retw_k4-retw_k1:+.4f} bpt, used={usedw_k4:.1f}/{K_b}) (PASS!)",
        flush=True,
    )
    assert win_leak == 0.0 and usedw_k4 >= 2.0 and retw_k4 < retw_k1 - 0.10

    print("\nALL 9 SOLOMON-HYBRID v7.2.1 PRE-FLIGHT MATHEMATICAL PROOFS: 100% PASS!", flush=True)


if __name__ == "__main__":
    main()

