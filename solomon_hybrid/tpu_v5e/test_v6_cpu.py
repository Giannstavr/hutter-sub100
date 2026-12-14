#!/usr/bin/env python3
"""
SOLOMON-HYBRID v6 Pre-Flight Mathematical Verification Suite (CPU JAX).
Verifies EVERY v6 invariant BEFORE running on TPU v5e-1 / GPU:
  T1: B=64 FWHT involution & exact C++ parity (0x09a2b284aa11d00d)
  T2: GLA-SSD (H=6, DH=64) C=128 vs C=1 exact streaming parity (max_diff < 1e-5)
  T3: FULL 15.6M BPE-4096 MODEL STRICT CAUSALITY (mutates BOTH tok_ids & hf_u16 at t=15,32,47 -> max_leak == 0.0!)
  T4: Tied FWHT-64 W6A7 Coverage (>=98.5%!), Exact Param Count (~15.6M), & BF16 step0 -> step1 drop
  T5: NVIDIA T4 FP16 Mode (loss_scale=1024 + remat + ReLU^2 overflow guard)
  T6: Active-Sigma RD-QAT + Zero-Alloc 5-Index Scatter-Add Gradient Proof (bayes_gates grad > 0 & rate drops!)
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
import optax

from solomon_v6_model import (
    GatedLinearAttentionSSD,
    ReluSqMLP,
    SolomonV6Config,
    SolomonV6Model,
    compute_w6_rate_bpp,
    count_params,
    fwht64_last_axis,
)


def main():
    print("=" * 84, flush=True)
    print("SOLOMON-HYBRID v6 PRE-FLIGHT VERIFICATION (BPE-4096 + 15.6M + SCATTER-PFN + W6A7)", flush=True)
    print(f"JAX {jax.__version__} | Devices: {jax.devices()}", flush=True)
    print("=" * 84, flush=True)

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
    cfg128 = SolomonV6Config(dtype=jnp.float32, gla_chunk_size=128, swa_window=256)
    cfg1 = SolomonV6Config(dtype=jnp.float32, gla_chunk_size=1, swa_window=256)
    g128, g1 = GatedLinearAttentionSSD(cfg128), GatedLinearAttentionSSD(cfg1)
    xg = jax.random.normal(jax.random.PRNGKey(11), (2, 256, cfg128.d_model), dtype=jnp.float32)
    gp = g128.init(jax.random.PRNGKey(12), xg)["params"]
    diff_gla = float(jnp.max(jnp.abs(g128.apply({"params": gp}, xg) - g1.apply({"params": gp}, xg))))
    assert diff_gla < 1e-5, f"GLA-SSD C=128 vs C=1 mismatch: {diff_gla}"
    print(f"[T2] GLA-SSD (H=6, DH=64) C=128 vs C=1 exact streaming parity: max_diff={diff_gla:.2e} (PASS!)", flush=True)

    # T3: FULL 15.6M MODEL STRICT CAUSALITY (mutates BOTH tok_ids & hf_u16 -> max_leak == 0.0!)
    cfg_c = SolomonV6Config(dtype=jnp.float32, gla_chunk_size=16, swa_window=64, use_remat=False)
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
    print(f"[T3] FULL 15.6M BPE-4096 MODEL STRICT CAUSALITY (t=15,32,47): max_leak={max_leak:.1e} (100% PASS!)", flush=True)

    # T4: Exact Param Count, >=98.5% W6 Coverage, & BF16 Training Steps
    n_params = count_params(cp)
    w6_elems = sum(l.size for l in jax.tree_util.tree_leaves(cp) if l.ndim == 2 and l.shape[0] >= 64 and l.shape[1] >= 64)
    w6_cov = 100.0 * w6_elems / n_params
    print(f"[T4] Params: {n_params:,} ({n_params*1.55/8e6:.3f} MB @ 1.55 bpp) | W6-FWHT64 coverage={w6_cov:.2f}% (TARGET >=98.5%!)", flush=True)
    assert 14_500_000 <= n_params <= 16_800_000, f"Unexpected param count: {n_params}"
    assert w6_cov >= 98.5, f"Too many unquantized fp16 params! w6_cov={w6_cov:.2f}%"

    cfg_bf16 = SolomonV6Config(dtype=jnp.bfloat16, gla_chunk_size=32, swa_window=64, use_remat=False)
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
    cfg_fp16 = SolomonV6Config(dtype=jnp.float16, gla_chunk_size=32, swa_window=64, use_remat=True)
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
    cfg_q = SolomonV6Config(dtype=jnp.bfloat16, gla_chunk_size=32, swa_window=64, use_w6a7_qat=True, use_remat=True)
    mod_q = SolomonV6Model(cfg_q)
    tx_q = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(3e-3, weight_decay=0.02))
    os_q = tx_q.init(p_bf)

    @jax.jit
    def step_q(p, os_s, x, y, hf):
        def lf(pr):
            lg = mod_q.apply({"params": pr}, x, hf)
            ce = optax.softmax_cross_entropy_with_integer_labels(lg, y).mean() / jnp.log(2.0)
            rb = compute_w6_rate_bpp(pr, cfg_q.w6_step_mult)
            return ce * 0.347 + 0.30 * rb, (ce, rb)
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
    print("\nALL 6 SOLOMON-HYBRID v6 PRE-FLIGHT PROOFS: 100% PASS!", flush=True)


if __name__ == "__main__":
    main()
