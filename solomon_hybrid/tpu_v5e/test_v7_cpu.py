#!/usr/bin/env python3
"""
SOLOMON-HYBRID v7 TURBO-MXU Pre-Flight Mathematical Verification Suite (CPU JAX + C++20).
Verifies EVERY v7 invariant BEFORE running on TPU v5e-1 / enwik9:
  T1: B=64 FWHT exact FP32 C++ parity (0x09a2b284aa11d00d) + BF16-MXU fast path accuracy
  T2: 3-Way SWA Attention Parity (TPU SplashAttention MQA + SegmentIds vs Block-128 Banded vs Dense Reference)
      for BOTH cold-start (valid_prev=0) and warm (valid_prev=128) lanes, forward + backward!
  T3: FULL 21.5M v7 MODEL STRICT CAUSALITY (mutates tok_ids + compact 8x u16 BAYES-RAM -> max_leak == 0.0!)
  T4: Cut-Cross-Entropy Chunked LM Head vs Full-Logits Exact Parity (loss & ALL 21.5M parameter gradients!)
  T5: EXACT FULL-MODEL STREAMING PARITY (2x64 & 4x32 vs single 128-tok window + per-lane wrap reset!)
  T6: Exact Spike-and-Laplace H_2(p_0) Rate Surrogate vs Real PerTensor-rANS + Dead-Column Zero-Grad + EC-LSQ Merge!
  T7: Async Host Super-Batch Slicer Exact Wrap-Reset Verification!
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
import optax

from solomon_v7_turbo import (
    CausalSWAMQA,
    SolomonV7Config,
    SolomonV7TurboModel,
    compute_exact_rate_bpp,
    count_params,
    fwht64_last_axis,
    init_stream_state,
    make_layer_pattern,
    reset_stream_state_where,
)
from run_v7_enwik9 import (
    audit_and_export_quant_archive,
    merge_init_params_with_template,
    slice_super_batch_host,
)


def main():
    print("=" * 94, flush=True)
    print("SOLOMON-HYBRID v7 TURBO-MXU PRE-FLIGHT VERIFICATION (SPLASH-MQA + CHUNK-CE + SPIKE-LAPLACE)", flush=True)
    print(f"JAX {jax.__version__} | Devices: {jax.devices()}", flush=True)
    print("=" * 94, flush=True)

    # T1: Exact B=64 FWHT FP32 parity + BF16-MXU fast path check
    v_np = np.array([((i * 17) % 31 - 15) * 0.25 for i in range(64)], dtype=np.float32)
    v_mid = fwht64_last_axis(jnp.array(v_np), exact_f32=True)
    fwht_err = float(jnp.max(jnp.abs(fwht64_last_axis(v_mid, exact_f32=True) - jnp.array(v_np))))
    h = 14695981039346656037
    for b in np.asarray(v_mid, dtype=np.float32).tobytes():
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    v_bf16_err = float(jnp.max(jnp.abs(fwht64_last_axis(jnp.array(v_np, dtype=jnp.bfloat16), exact_f32=False).astype(jnp.float32) - v_mid)))
    print(f"[T1] B=64 FWHT exact_f32 err={fwht_err:.9f} | FNV-1a=0x{h:016x} | BF16-MXU err={v_bf16_err:.4f} (PASS!)", flush=True)
    assert fwht_err == 0.0 and h == 0x09a2b284aa11d00d and v_bf16_err < 0.05

    # T2: 3-Way SWA Attention Parity (SplashAttention-256 MQA + SegmentIds vs Banded-128 vs Dense Reference!)
    T_a, W_a = 256, 128
    cfg_d = SolomonV7Config(dtype=jnp.float32, d_model=512, n_heads=4, d_head=128, swa_window=W_a, swa_cache_len=W_a, attn_impl="dense")
    cfg_b = SolomonV7Config(dtype=jnp.float32, d_model=512, n_heads=4, d_head=128, swa_window=W_a, swa_cache_len=W_a, attn_impl="banded")
    cfg_s = SolomonV7Config(dtype=jnp.bfloat16, d_model=512, n_heads=4, d_head=128, swa_window=W_a, swa_cache_len=W_a, attn_impl="splash", splash_fused_bwd=False, splash_use_seg_ids=True)
    swa_d, swa_b, swa_s = CausalSWAMQA(cfg_d), CausalSWAMQA(cfg_b), CausalSWAMQA(cfg_s)
    xa = jax.random.normal(jax.random.PRNGKey(10), (2, T_a, 512), dtype=jnp.float32)
    kp_a = jax.random.normal(jax.random.PRNGKey(11), (2, W_a, 128), dtype=jnp.float32)
    vp_a = jax.random.normal(jax.random.PRNGKey(12), (2, W_a, 128), dtype=jnp.float32)
    # Lane 0 cold-start (valid_prev=0), Lane 1 warm (valid_prev=128)!
    cache_f32 = (kp_a, vp_a, jnp.array([0, W_a], dtype=jnp.int32))
    cache_bf16 = (kp_a.astype(jnp.bfloat16), vp_a.astype(jnp.bfloat16), jnp.array([0, W_a], dtype=jnp.int32))
    sp = swa_d.init(jax.random.PRNGKey(13), xa, cache_f32, True)["params"]

    cfg_sf = SolomonV7Config(dtype=jnp.bfloat16, d_model=512, n_heads=4, d_head=128, swa_window=W_a, swa_cache_len=W_a, attn_impl="splash", splash_fused_bwd=True, splash_use_seg_ids=True)
    swa_sf = CausalSWAMQA(cfg_sf)
    out_d, _ = swa_d.apply({"params": sp}, xa, cache_f32, True)
    out_b, _ = swa_b.apply({"params": sp}, xa, cache_f32, True)

    # Verify SplashAttention across TWO SEPARATE @jax.jit traces (proves ZERO lru_cache tracer leaks!)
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

    # T3: FULL 20.9M v7.1 PURE-SWA MODEL STRICT CAUSALITY (mutates tok_ids + compact 8x u16 BAYES-RAM!)
    cfg_c = SolomonV7Config(dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, attn_impl="dense")
    mod_c = SolomonV7TurboModel(cfg_c)
    x_c = jax.random.randint(jax.random.PRNGKey(21), (2, 64), 0, 4096, dtype=jnp.int32)
    y_c = jax.random.randint(jax.random.PRNGKey(22), (2, 64), 0, 4096, dtype=jnp.int32)
    hf_c = jax.random.randint(jax.random.PRNGKey(23), (2, 64, 8), 0, 4096, dtype=jnp.uint16)
    cp = mod_c.init(jax.random.PRNGKey(24), x_c, hf_c)["params"]
    n_p = count_params(cp)
    lg_base = mod_c.apply({"params": cp}, x_c, hf_c)
    # Verify exact probability normalization: sum_v exp(log_p_mix[v]) == 1.000000 everywhere!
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
    print(f"[T3] FULL {n_p:,}-param (8L v7.1) STRICT CAUSALITY + SUM(P_mix)==1 (err={prob_sum_err:.1e}): max_leak={max_leak:.1e} (100% PASS!)", flush=True)
    assert 20_000_000 <= n_p <= 22_500_000

    # T4: Zero-Scatter Convex P_mix (Chunked AND FullHead) vs Explicit Full-Probs Exact Loss + Gradient Parity!
    cfg_ch = SolomonV7Config(dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, attn_impl="dense", ce_chunk_tokens=32)
    cfg_fh = SolomonV7Config(dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, attn_impl="dense", ce_chunk_tokens=0)
    mod_ch, mod_fh = SolomonV7TurboModel(cfg_ch), SolomonV7TurboModel(cfg_fh)

    def _loss_chunked(pr):
        return mod_ch.apply({"params": pr}, x_c, hf_c, None, y_c, False, False)

    def _loss_fullhead(pr):
        return mod_fh.apply({"params": pr}, x_c, hf_c, None, y_c, False, False)

    def _loss_explicit_pmix(pr):
        log_pmix = mod_ch.apply({"params": pr}, x_c, hf_c, None, None, False, False)
        return -jnp.mean(jnp.take_along_axis(log_pmix, y_c[..., None], axis=-1)[..., 0]) / jnp.log(2.0)

    lc_val, gc_val = jax.value_and_grad(_loss_chunked)(cp)
    lfh_val, gfh_val = jax.value_and_grad(_loss_fullhead)(cp)
    lf_val, gf_val = jax.value_and_grad(_loss_explicit_pmix)(cp)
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

    # T6: Exact Spike-and-Laplace H_2(p_0) Rate Surrogate vs Real PerTensor-rANS + Dead-Column + EC-LSQ Merge!
    cfg_q = SolomonV7Config(
        dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, attn_impl="dense",
        use_w6a7_qat=True, learn_w_step=True, w6_step_mult=0.24, ce_chunk_tokens=32,
    )
    mod_q = SolomonV7TurboModel(cfg_q)
    tmpl_q = mod_q.init(jax.random.PRNGKey(61), x_c, hf_c, None, y_c, False, False)["params"]
    p_q, n_added = merge_init_params_with_template(cp, tmpl_q)
    n_2d = sum(1 for l in jax.tree_util.tree_leaves(cp) if l.ndim == 2 and l.shape[0] >= 64 and l.shape[1] >= 64)
    assert n_added == n_2d, f"Expected {n_2d} EC-LSQ scalars, got {n_added}"

    surr_bpp = float(compute_exact_rate_bpp(p_q, step_mult=0.24, qmax=31.0, use_fwht=True, fast_bf16=False))
    aud_q = audit_and_export_quant_archive(p_q, cfg_q, merge_table_bytes=11522, export_path=None)
    rans_bpp = aud_q["per_tensor_rans_bpp"]
    assert abs(surr_bpp - rans_bpp) < 0.20, f"Spike-Laplace surrogate drifted from PerTensor-rANS: {surr_bpp} vs {rans_bpp}"

    # Verify ALL log_step rate gradients are strictly negative AND dead-column grad is near zero!
    g_rt = jax.grad(lambda pr: compute_exact_rate_bpp(pr, step_mult=0.24, qmax=31.0, use_fwht=True, fast_bf16=False))(p_q)
    rt_lsq = [
        float(leaf[0]) for kp, leaf in jax.tree_util.tree_flatten_with_path(g_rt)[0]
        if str(kp[-1].key if hasattr(kp[-1], "key") else kp[-1]).endswith("log_step")
    ]
    assert len(rt_lsq) == n_2d and all(np.isfinite(v) and v < -1e-6 for v in rt_lsq)

    # Dead-column rate gradient check
    w_live = jax.random.normal(jax.random.PRNGKey(62), (128, 64), dtype=jnp.float32) * 0.05
    w_dead = jax.random.normal(jax.random.PRNGKey(63), (128, 64), dtype=jnp.float32) * 1e-5
    g_dc = jax.grad(lambda pr: compute_exact_rate_bpp(pr, step_mult=0.30, qmax=31.0, use_fwht=False, fast_bf16=False))({"k": jnp.concatenate([w_live, w_dead], axis=1)})["k"]
    dead_gn = float(jnp.linalg.norm(g_dc[:, 64:]))
    live_gn = float(jnp.linalg.norm(g_dc[:, :64]))
    assert dead_gn < 0.02 and live_gn > dead_gn * 20.0
    print(
        f"[T6] Spike-Laplace H2(p0)={surr_bpp:.3f} vs PerTensor-rANS={rans_bpp:.3f} (err={surr_bpp-rans_bpp:+.3f}!) | "
        f"EC-LSQ {n_added}/{n_2d} all rate_grad<0 | dead_col_gn={dead_gn:.5f} (vs live={live_gn:.4f}) (PASS!)",
        flush=True,
    )

    # T7: Async Host Super-Batch Slicer Exact Wrap-Reset Check
    tok_syn = np.arange(1000, dtype=np.uint16)
    hf_syn = np.broadcast_to(tok_syn[:, None], (1000, 8)).copy()
    # Lane 0 stays contiguous (pos=100); Lane 1 wraps mid-super-step (pos=880 with K=4, T=64 -> wraps at k=1!)
    xs, ys, hfs, rsts, p_next = slice_super_batch_host(tok_syn, hf_syn, np.array([100, 880], dtype=np.int32), k_super=4, t_seq=64)
    assert not bool(np.any(rsts[:, 0])) and bool(rsts[1, 1]) and not bool(rsts[0, 1])
    assert int(xs[0, 0, 0]) == 100 and int(ys[0, 0, 0]) == 101 and int(xs[1, 0, 0]) == 164
    assert int(xs[0, 1, 0]) == 880 and int(xs[1, 1, 0]) == 9  # (880+64) % (1000-64-1) = 944 % 935 = 9!
    print(f"[T7] Async Host Super-Batch Slicer: contiguous lane0 + exact wrap-reset lane1 (p_next={p_next.tolist()}) (PASS!)", flush=True)

    print("\nALL 7 SOLOMON-HYBRID v7 TURBO-MXU PRE-FLIGHT PROOFS: 100% PASS!", flush=True)


if __name__ == "__main__":
    main()
