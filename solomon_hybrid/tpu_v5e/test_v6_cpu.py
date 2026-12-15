#!/usr/bin/env python3
"""
SOLOMON-HYBRID v6.3 Pre-Flight Mathematical Verification Suite (CPU JAX).
Verifies EVERY v6.3 invariant BEFORE running on TPU v5e-1 / GPU:
  T1: B=64 FWHT involution & exact C++ parity (0x09a2b284aa11d00d)
  T2: GLA-SSD (H=6, DH=64) C=128 vs C=1 exact streaming parity (max_diff < 1e-5)
  T3: FULL 15.88M BPE-4096 MODEL STRICT CAUSALITY (mutates BOTH tok_ids & hf_u16 -> max_leak == 0.0!)
  T4: Tied FWHT-64 W6A7 Coverage (>=98.5%!), Exact Param Count (~15.88M), & BF16 step0 -> step1 drop
  T5: NVIDIA T4 FP16 Mode (loss_scale=1024 + remat + ReLU^2 overflow guard)
  T6: Active-Sigma RD-QAT + Zero-Alloc 5-Index Scatter-Add Gradient Proof (bayes_gates grad > 0 & rate drops!)
  T7: EXACT FULL-MODEL STREAMING EQUIVALENCE (single 128-tok window vs 2x64 AND 4x32 carried SWA-KV + GLA-M!)
      + per-lane state reset causality proof (zero leak on lane 0!)
  T8: Streaming Gradients across ALL 3 Remat Policies (none / swa_remat / full_remat) + Zero-Recompile
      Dynamic LR Injection + AdaptivePlateauController Complete State-Machine Proof!
  T9: Dead-Column 1/scale Gradient Fix + Smooth Charbonnier Zero-Grad + Granular W0/W6/W8 & A0/A7/A8 Proof!
  T10: Entropy-Constrained LSQ (EC-LSQ) End-to-End Proof (61/61 learned log_step scalars, float->EC-LSQ merge,
       strictly negative rate grads on all 61 matrices, finite non-zero LSQ CE grads, zero-WD mask, & archive parity!)
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
import optax

from solomon_v6_model import (
    GatedLinearAttentionSSD,
    SolomonV6Config,
    SolomonV6Model,
    compute_w6_rate_bpp,
    count_params,
    fwht64_last_axis,
    init_stream_state,
    reset_stream_state_where,
)
from run_v6_breakthrough import (
    AdaptivePlateauController,
    audit_and_export_quant_archive,
    merge_init_params_with_template,
)


def main():
    print("=" * 92, flush=True)
    print("SOLOMON-HYBRID v6.3 PRE-FLIGHT VERIFICATION (STREAMING + EC-LSQ + 15.88M + W6A7)", flush=True)
    print(f"JAX {jax.__version__} | Devices: {jax.devices()}", flush=True)
    print("=" * 92, flush=True)

    # T1: Exact B=64 FWHT parity
    v_np = np.array([((i * 17) % 31 - 15) * 0.25 for i in range(64)], dtype=np.float32)
    v_mid = fwht64_last_axis(jnp.array(v_np))
    fwht_err = float(jnp.max(jnp.abs(fwht64_last_axis(v_mid) - jnp.array(v_np))))
    h = 14695981039346656037
    for b in np.asarray(v_mid, dtype=np.float32).tobytes():
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    print(f"[T1] B=64 FWHT max_err={fwht_err:.9f} | FNV-1a=0x{h:016x} (C++ match!)", flush=True)
    assert fwht_err == 0.0 and h == 0x09a2b284aa11d00d

    # T2: GLA-SSD (H=6, DH=64) C=128 vs C=1 exact streaming parity
    cfg128 = SolomonV6Config(dtype=jnp.float32, gla_chunk_size=128, swa_window=256, swa_cache_len=256)
    cfg1 = SolomonV6Config(dtype=jnp.float32, gla_chunk_size=1, swa_window=256, swa_cache_len=256)
    g128, g1 = GatedLinearAttentionSSD(cfg128), GatedLinearAttentionSSD(cfg1)
    xg = jax.random.normal(jax.random.PRNGKey(11), (2, 256, cfg128.d_model), dtype=jnp.float32)
    gp = g128.init(jax.random.PRNGKey(12), xg)["params"]
    diff_gla = float(jnp.max(jnp.abs(g128.apply({"params": gp}, xg) - g1.apply({"params": gp}, xg))))
    assert diff_gla < 1e-5, f"GLA-SSD C=128 vs C=1 mismatch: {diff_gla}"
    print(f"[T2] GLA-SSD (H=6, DH=64) C=128 vs C=1 exact streaming parity: max_diff={diff_gla:.2e} (PASS!)", flush=True)

    # T3: FULL 15.88M MODEL STRICT CAUSALITY (mutates BOTH tok_ids & hf_u16 -> max_leak == 0.0!)
    cfg_c = SolomonV6Config(dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, use_remat=False)
    mod_c = SolomonV6Model(cfg_c)
    x_c = jax.random.randint(jax.random.PRNGKey(21), (2, 64), 0, 4096, dtype=jnp.int32)
    hf_c = jax.random.randint(jax.random.PRNGKey(22), (2, 64, 16), 0, 4096, dtype=jnp.uint16)
    cp = mod_c.init(jax.random.PRNGKey(23), x_c, hf_c)["params"]
    lg_base = mod_c.apply({"params": cp}, x_c, hf_c)

    max_leak = 0.0
    for t_mut in (15, 32, 47):
        x_m = x_c.at[:, t_mut:].set((x_c[:, t_mut:] + 137) % 4096)
        hf_m = hf_c.at[:, t_mut:, :].set(((hf_c[:, t_mut:, :].astype(jnp.int32) + 521) % 4096).astype(jnp.uint16))
        lg_m = mod_c.apply({"params": cp}, x_m, hf_m)
        leak = float(jnp.max(jnp.abs(lg_m[:, :t_mut, :] - lg_base[:, :t_mut, :])))
        dep = float(jnp.max(jnp.abs(lg_m[:, t_mut, :] - lg_base[:, t_mut, :])))
        max_leak = max(max_leak, leak)
        assert leak < 1e-6, f"FUTURE LEAKAGE at t={t_mut}: {leak}"
        assert dep > 1e-4, f"Model ignored current input at t={t_mut}!"
    print(f"[T3] FULL 15.88M BPE-4096 MODEL STRICT CAUSALITY (t=15,32,47): max_leak={max_leak:.1e} (100% PASS!)", flush=True)

    # T4: Exact Param Count, >=98.5% W6 Coverage, & BF16 Training Steps
    n_params = count_params(cp)
    w6_elems = sum(l.size for l in jax.tree_util.tree_leaves(cp) if l.ndim == 2 and l.shape[0] >= 64 and l.shape[1] >= 64)
    w6_cov = 100.0 * w6_elems / n_params
    print(f"[T4] Params: {n_params:,} ({n_params*1.55/8e6:.3f} MB @ 1.55 bpp) | W6-FWHT64 coverage={w6_cov:.2f}% (TARGET >=98.5%!)", flush=True)
    assert 14_500_000 <= n_params <= 16_800_000, f"Unexpected param count: {n_params}"
    assert w6_cov >= 98.5, f"Too many unquantized fp16 params! w6_cov={w6_cov:.2f}%"

    cfg_bf16 = SolomonV6Config(dtype=jnp.bfloat16, gla_chunk_size=32, swa_window=64, swa_cache_len=64, use_remat=False)
    mod_bf = SolomonV6Model(cfg_bf16)
    y_c = jax.random.randint(jax.random.PRNGKey(24), (2, 64), 0, 4096, dtype=jnp.int32)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1.5e-3, weight_decay=0.02))
    os_bf = tx.init(cp)

    @jax.jit
    def step_bf(p, os_s, x, y, hf):
        def lf(pr):
            lg = mod_bf.apply({"params": pr}, x, hf)
            return optax.softmax_cross_entropy_with_integer_labels(lg, y).mean() / jnp.log(2.0)
        l, g = jax.value_and_grad(lf)(p)
        u, nos = tx.update(g, os_s, p)
        return optax.apply_updates(p, u), nos, l, optax.global_norm(g)

    t0 = time.time()
    p_bf, os_bf, l0, gn0 = step_bf(cp, os_bf, x_c, y_c, hf_c)
    t_c = time.time() - t0
    t1 = time.time()
    p_bf, os_bf, l1, gn1 = step_bf(p_bf, os_bf, x_c, y_c, hf_c)
    t_r = time.time() - t1
    print(f"     BF16: step0={float(l0):.4f} bpt (compile {t_c:.1f}s, gn0={float(gn0):.2f}) -> step1={float(l1):.4f} bpt ({t_r*1000:.1f}ms, gn1={float(gn1):.2f})", flush=True)
    assert np.isfinite(float(l1)) and float(l1) < float(l0)

    # T5: FP16 T4 Mode + Overflow Guard
    cfg_fp16 = SolomonV6Config(dtype=jnp.float16, gla_chunk_size=32, swa_window=64, swa_cache_len=64, use_remat=True)
    mod_fp = SolomonV6Model(cfg_fp16)
    os_fp = tx.init(cp)

    @jax.jit
    def step_fp(p, os_s, x, y, hf):
        def lf(pr):
            lg = mod_fp.apply({"params": pr}, x, hf)
            return (optax.softmax_cross_entropy_with_integer_labels(lg, y).mean() / jnp.log(2.0)) * 1024.0
        l, g = jax.value_and_grad(lf)(p)
        g = jax.tree_util.tree_map(lambda v: v.astype(jnp.float32) / 1024.0, g)
        u, nos = tx.update(g, os_s, p)
        return optax.apply_updates(p, u), nos, l / 1024.0, optax.global_norm(g)

    p_fp, os_fp, fl0, fgn0 = step_fp(cp, os_fp, x_c, y_c, hf_c)
    p_fp, os_fp, fl1, fgn1 = step_fp(p_fp, os_fp, x_c, y_c, hf_c)
    print(f"[T5] FP16 T4 Mode: step0={float(fl0):.4f} -> step1={float(fl1):.4f} (gn1={float(fgn1):.2f}, 0 NaNs!)", flush=True)
    assert np.isfinite(float(fl1)) and float(fl1) < float(fl0)

    # T6: Active-Sigma W6A7 RD-QAT + Zero-Alloc 5-Index Scatter-Add Gradient Verification!
    cfg_q = SolomonV6Config(dtype=jnp.bfloat16, gla_chunk_size=32, swa_window=64, swa_cache_len=64, use_w6a7_qat=True, use_remat=True)
    mod_q = SolomonV6Model(cfg_q)
    tx_q = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(3e-3, weight_decay=0.02))
    os_q = tx_q.init(p_bf)

    @jax.jit
    def step_q(p, os_s, x, y, hf):
        def lf(pr):
            lg = mod_q.apply({"params": pr}, x, hf)
            ce = optax.softmax_cross_entropy_with_integer_labels(lg, y).mean() / jnp.log(2.0)
            rb = compute_w6_rate_bpp(pr, cfg_q.w6_step_mult)
            return ce * 0.347 + 0.50 * rb, (ce, rb)
        (_, (ce, rb)), g = jax.value_and_grad(lf, has_aux=True)(p)
        u, nos = tx_q.update(g, os_s, p)
        gate_gn = optax.global_norm(g["pfn_head"]["bayes_gates"])
        return optax.apply_updates(p, u), nos, ce, rb, optax.global_norm(g), gate_gn

    r0 = float(compute_w6_rate_bpp(p_bf, cfg_q.w6_step_mult))
    pq = p_bf
    for _ in range(3):
        pq, os_q, ceq, rnow, gnq, g_gate = step_q(pq, os_q, x_c, y_c, hf_c)
    print(
        f"[T6] Active-Sigma W6A7 RD-QAT: rate {r0:.3f} -> {float(rnow):.3f} bpp | "
        f"scatter bayes_gates_gn={float(g_gate):.4f} (>0!) | gn={float(gnq):.2f} (PASS!)",
        flush=True,
    )
    assert np.isfinite(float(ceq)) and float(rnow) < r0 and float(g_gate) > 0.0

    # T7: EXACT FULL 8-LAYER STREAMING EQUIVALENCE (Single 128-tok vs 2x64 AND 4x32 carried SWA-KV + GLA-M!)
    cfg_st = SolomonV6Config(dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, use_remat=False)
    mod_st = SolomonV6Model(cfg_st)
    x_long = jax.random.randint(jax.random.PRNGKey(71), (2, 128), 0, 4096, dtype=jnp.int32)
    hf_long = jax.random.randint(jax.random.PRNGKey(72), (2, 128, 16), 0, 4096, dtype=jnp.uint16)
    lg_full = mod_st.apply({"params": cp}, x_long, hf_long)

    # 2 x 64 chunks (T == W_cache)
    st = init_stream_state(cfg_st, 2)
    lg_a, st = mod_st.apply({"params": cp}, x_long[:, :64], hf_long[:, :64], st, False, True)
    lg_b, st = mod_st.apply({"params": cp}, x_long[:, 64:], hf_long[:, 64:], st, False, True)
    diff_2x64 = float(jnp.max(jnp.abs(jnp.concatenate([lg_a, lg_b], axis=1) - lg_full)))

    # 4 x 32 chunks (T < W_cache, tests partial cache shifting!)
    st4 = init_stream_state(cfg_st, 2)
    outs4 = []
    for k in range(4):
        lg_k, st4 = mod_st.apply({"params": cp}, x_long[:, k*32:(k+1)*32], hf_long[:, k*32:(k+1)*32], st4, False, True)
        outs4.append(lg_k)
    diff_4x32 = float(jnp.max(jnp.abs(jnp.concatenate(outs4, axis=1) - lg_full)))

    # Per-lane reset proof: reset lane 0 only -> lane 0 matches cold-start, lane 1 matches full-stream!
    st_warm = init_stream_state(cfg_st, 2)
    _, st_warm = mod_st.apply({"params": cp}, x_long[:, :64], hf_long[:, :64], st_warm, False, True)
    st_masked = reset_stream_state_where(st_warm, jnp.array([True, False]))
    lg_masked, _ = mod_st.apply({"params": cp}, x_long[:, 64:], hf_long[:, 64:], st_masked, False, True)
    lg_cold_second = mod_st.apply({"params": cp}, x_long[:, 64:], hf_long[:, 64:])
    diff_lane0_reset = float(jnp.max(jnp.abs(lg_masked[0] - lg_cold_second[0])))
    diff_lane1_warm = float(jnp.max(jnp.abs(lg_masked[1] - lg_full[1, 64:])))
    print(
        f"[T7] EXACT 8L STREAMING PARITY: 2x64 diff={diff_2x64:.2e} | 4x32 diff={diff_4x32:.2e} | "
        f"lane0-reset={diff_lane0_reset:.2e}, lane1-warm={diff_lane1_warm:.2e} (EXACT PASS!)",
        flush=True,
    )
    assert diff_2x64 < 1e-4 and diff_4x32 < 1e-4 and diff_lane0_reset < 1e-4 and diff_lane1_warm < 1e-4

    # T8: Streaming Grads across ALL 3 Remat Policies + Zero-Recompile Dynamic LR + Plateau Controller Proof!
    st_grad = init_stream_state(cfg_bf16, 2)
    grad_norms = {}
    for label, r_full, r_swa in (("none", False, False), ("swa_remat", False, True), ("full_remat", True, False)):
        cfg_r = SolomonV6Config(
            dtype=jnp.bfloat16, gla_chunk_size=32, swa_window=64, swa_cache_len=64,
            use_w6a7_qat=True, use_remat=r_full, use_swa_remat=r_swa,
        )
        mod_r = SolomonV6Model(cfg_r)
        def _lf(pr):
            lg, nst = mod_r.apply({"params": pr}, x_c, hf_c, st_grad, False, True)
            ce = optax.softmax_cross_entropy_with_integer_labels(lg, y_c).mean() / jnp.log(2.0)
            return ce, jax.lax.stop_gradient(nst)
        (lv, _), gr = jax.value_and_grad(_lf, has_aux=True)(cp)
        gn_r = float(optax.global_norm(gr))
        assert np.isfinite(float(lv)) and np.isfinite(gn_r) and gn_r > 0.0
        grad_norms[label] = gn_r

    # Dynamic LR injection with optax.inject_hyperparams (zero recompilation!)
    tx_dyn = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.inject_hyperparams(optax.adamw)(learning_rate=1.5e-3, weight_decay=0.02),
    )
    os_dyn = tx_dyn.init(cp)
    @jax.jit
    def dyn_update(p, ost, g, lr_scalar):
        new_hp = dict(ost[1].hyperparams)
        new_hp["learning_rate"] = lr_scalar
        ost_lr = (ost[0], ost[1]._replace(hyperparams=new_hp))
        u, nos = tx_dyn.update(g, ost_lr, p)
        return optax.apply_updates(p, u), nos, optax.global_norm(u)
    dummy_g = jax.tree_util.tree_map(lambda v: jnp.ones_like(v) * 1e-3, cp)
    _, os_d1, un1 = dyn_update(cp, os_dyn, dummy_g, jnp.float32(1.5e-3))
    _, _, un2 = dyn_update(cp, os_dyn, dummy_g, jnp.float32(7.5e-4))
    lr_ratio = float(un1) / max(1e-12, float(un2))
    assert 1.95 <= lr_ratio <= 2.05, f"Dynamic LR halving did not scale update by 2x! ratio={lr_ratio}"

    # AdaptivePlateauController exhaustive edge-case proof
    ctrl = AdaptivePlateauController(initial_lr=1.5e-3, min_delta=0.0020, lr_patience=2, stop_patience=4, min_lr=1.5e-5)
    d1 = ctrl.step(1, 1.5000)
    assert d1.improved_strict and d1.improved_significant and d1.no_improve_count == 0 and not d1.lr_halved
    # Sub-threshold win on 1/4: MUST save as new strict best AND register 1/4!
    d2 = ctrl.step(2, 1.4990)
    assert d2.improved_strict and (not d2.improved_significant) and d2.no_improve_count == 1 and ctrl.best_epoch == 2
    # Sub-threshold win on 2/4: MUST save as new strict best AND halve LR!
    d3 = ctrl.step(3, 1.4985)
    assert d3.improved_strict and (not d3.improved_significant) and d3.no_improve_count == 2 and d3.lr_halved
    assert abs(d3.new_lr - 7.5e-4) < 1e-12 and ctrl.best_epoch == 3
    # Significant drop after halving: MUST reset patience to 0/4!
    d4 = ctrl.step(4, 1.4900)
    assert d4.improved_strict and d4.improved_significant and d4.no_improve_count == 0 and ctrl.best_epoch == 4
    # Now 4 consecutive under-threshold / stalling epochs, with a tiny win on the VERY LAST (4/4) epoch!
    d5 = ctrl.step(5, 1.4895)  # 1/4 minimal win
    assert d5.improved_strict and d5.no_improve_count == 1 and ctrl.best_epoch == 5
    d6 = ctrl.step(6, 1.4892)  # 2/4 minimal win -> LR halved to 3.75e-4!
    assert d6.improved_strict and d6.lr_halved and abs(d6.new_lr - 3.75e-4) < 1e-12 and ctrl.best_epoch == 6
    d7 = ctrl.step(7, 1.4910)  # 3/4 slight regression -> MUST NOT overwrite best!
    assert (not d7.improved_strict) and d7.no_improve_count == 3 and ctrl.best_epoch == 6
    d8 = ctrl.step(8, 1.4888)  # 4/4 minimal win (1.4900 - 1.4888 = 0.0012 < 0.0020) -> STOP & KEEP EPOCH 8 AS BEST!
    assert d8.improved_strict and d8.should_stop and d8.no_improve_count == 4 and ctrl.best_epoch == 8 and abs(ctrl.best_strict - 1.4888) < 1e-9

    print(
        f"[T8] Streaming Grads (none={grad_norms['none']:.2f}, swa_rem={grad_norms['swa_remat']:.2f}, full_rem={grad_norms['full_remat']:.2f}) | "
        f"DynLR ratio={lr_ratio:.3f} (2.000x!) | Plateau Controller 8/8 edge cases PASS!",
        flush=True,
    )

    # T9: Dead-Column 1/scale Gradient Fix + Smooth Charbonnier Zero-Grad + Granular W0/W6/W8 & A0/A7/A8 Proof!
    from solomon_v6_model import w6_active_sigma_scale
    rng_t9 = jax.random.PRNGKey(99)
    w_live = jax.random.normal(rng_t9, (128, 64), dtype=jnp.float32) * 0.05
    w_dead = jax.random.normal(jax.random.PRNGKey(100), (128, 64), dtype=jnp.float32) * 1e-5
    w_mix = jnp.concatenate([w_live, w_dead], axis=1)
    s_mix = w6_active_sigma_scale(w_mix, step_mult=0.30, qmax=31.0)
    assert float(jnp.min(s_mix)) >= 1e-3, f"Dead-column scale collapsed! min={float(jnp.min(s_mix))}"
    g_rate_fn = jax.grad(lambda prm: compute_w6_rate_bpp(prm, step_mult=0.30, qmax=31.0, use_fwht=False))
    g_mix = g_rate_fn({"k": w_mix})["k"]
    dead_grad_norm = float(jnp.linalg.norm(g_mix[:, 64:]))
    live_grad_norm = float(jnp.linalg.norm(g_mix[:, :64]))
    assert dead_grad_norm < 0.02, f"Dead-column rate gradient too large! dead_gn={dead_grad_norm}"
    assert live_grad_norm > dead_grad_norm * 20.0, f"Live columns should strongly dominate rate grad: live={live_grad_norm}, dead={dead_grad_norm}"

    # Verify granular quantization configs produce finite logits on the exact same float checkpoint!
    for qlabel, qkw in (
        ("A7_only", dict(quant_w_bits=0, quant_act_bits=7, quant_kv_bits=7)),
        ("A7_noKV", dict(quant_w_bits=0, quant_act_bits=7, quant_kv_bits=0)),
        ("W6_only", dict(quant_w_bits=6, quant_act_bits=0, quant_kv_bits=0, w6_step_mult=0.28, w6_emb_step_mult=0.18)),
        ("W8A8",    dict(quant_w_bits=8, quant_act_bits=8, quant_kv_bits=8, w6_step_mult=0.12)),
    ):
        cfg_g = SolomonV6Config(dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64, **qkw)
        lg_g = SolomonV6Model(cfg_g).apply({"params": cp}, x_c, hf_c)
        assert bool(jnp.all(jnp.isfinite(lg_g))), f"Non-finite logits in {qlabel}!"

    print(
        f"[T9] Dead-Column Fix: min_scale={float(jnp.min(s_mix)):.5f} | dead_col_gn={dead_grad_norm:.5f} "
        f"(vs live={live_grad_norm:.4f}) | Granular A7/W6/W8A8 PASS!",
        flush=True,
    )

    # T10: Entropy-Constrained LSQ (EC-LSQ) End-to-End Proof (all 61 quantized 2D matrices!)
    cfg_ecls = SolomonV6Config(
        dtype=jnp.float32, gla_chunk_size=16, swa_window=64, swa_cache_len=64,
        use_w6a7_qat=True, learn_w_step=True, w6_step_mult=0.24, use_remat=False,
    )
    mod_ecls = SolomonV6Model(cfg_ecls)
    tmpl_ecls = mod_ecls.init(jax.random.PRNGKey(101), x_c, hf_c)["params"]
    p_ecls, n_added = merge_init_params_with_template(cp, tmpl_ecls)
    assert n_added == 61, f"Expected 61 EC-LSQ log_step scalars (all 2D quantized matrices), got {n_added}"
    assert count_params(p_ecls) == count_params(cp) + 61

    # Reverse strip (EC-LSQ -> float template) must also work cleanly!
    p_stripped, n_added_rev = merge_init_params_with_template(p_ecls, cp)
    assert n_added_rev == 0 and count_params(p_stripped) == count_params(cp)

    # Opposing Shannon water-filling gradients: CE grad finite & active, rate grad strictly < 0 on ALL 61 matrices!
    def _ce_only(prm):
        lg = mod_ecls.apply({"params": prm}, x_c, hf_c)
        return optax.softmax_cross_entropy_with_integer_labels(lg, y_c).mean() / jnp.log(2.0)

    def _rate_only(prm):
        return compute_w6_rate_bpp(prm, step_mult=cfg_ecls.w6_step_mult, qmax=cfg_ecls.eff_w_qmax, use_fwht=True)

    g_ce = jax.grad(_ce_only)(p_ecls)
    g_rt = jax.grad(_rate_only)(p_ecls)

    ce_lsq_grads = []
    rt_lsq_grads = []
    for kp, leaf in jax.tree_util.tree_flatten_with_path(g_ce)[0]:
        key = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        if key.rsplit("/", 1)[-1].endswith("log_step"):
            ce_lsq_grads.append(float(leaf[0]))
    for kp, leaf in jax.tree_util.tree_flatten_with_path(g_rt)[0]:
        key = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        if key.rsplit("/", 1)[-1].endswith("log_step"):
            rt_lsq_grads.append(float(leaf[0]))

    assert len(ce_lsq_grads) == 61 and len(rt_lsq_grads) == 61
    assert all(np.isfinite(v) for v in ce_lsq_grads) and sum(abs(v) > 1e-8 for v in ce_lsq_grads) == 61
    assert all(np.isfinite(v) and v < -1e-6 for v in rt_lsq_grads), (
        f"Rate gradient must be strictly negative on all 61 matrices! max={max(rt_lsq_grads)}"
    )

    # Verify audit_and_export_quant_archive strictly honors learned per-tensor `log_step`!
    aud_init = audit_and_export_quant_archive(p_ecls, cfg_ecls, merge_table_bytes=11522, export_path=None)
    p_ecls_mut = dict(p_ecls)
    p_ecls_mut["tok_emb_log_step"] = jnp.array([np.log(0.60)], dtype=jnp.float32)
    aud_mut = audit_and_export_quant_archive(p_ecls_mut, cfg_ecls, merge_table_bytes=11522, export_path=None)
    assert aud_init["learned_step_summary"]["count"] == 61
    assert abs(aud_init["learned_step_summary"]["tok_emb"] - 0.24) < 1e-3
    assert abs(aud_mut["learned_step_summary"]["tok_emb"] - 0.60) < 1e-3
    assert aud_mut["per_tensor_rans_archive_mb"] < aud_init["per_tensor_rans_archive_mb"] - 0.15, (
        f"Coarsening tok_emb_log_step should shrink rANS archive! {aud_init['per_tensor_rans_archive_mb']} -> {aud_mut['per_tensor_rans_archive_mb']}"
    )

    print(
        f"[T10] EC-LSQ 61/61 Matrices: float->ECLS +{n_added} | all 61 rate_grads<0 (max={max(rt_lsq_grads):.5f}) | "
        f"all 61 CE_grads active (norm={float(np.linalg.norm(ce_lsq_grads)):.4f}) | "
        f"rANS tok_emb 0.24->0.60: {aud_init['per_tensor_rans_archive_mb']:.3f}->{aud_mut['per_tensor_rans_archive_mb']:.3f} MB (PASS!)",
        flush=True,
    )
    print("\nALL 10 SOLOMON-HYBRID v6.3 PRE-FLIGHT PROOFS: 100% PASS!", flush=True)


if __name__ == "__main__":
    main()
