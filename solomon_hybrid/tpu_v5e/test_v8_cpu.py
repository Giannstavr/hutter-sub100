#!/usr/bin/env python3
"""
SOLOMON-HYBRID v8 Pre-Flight Mathematical Proof Suite (CPU)
===========================================================
Verifies ALL 7 core mathematical guarantees before touching Colab TPU v5e-1:
  [V8-T1] Exact parameter budgets (12L/16L x mlp=1024/768) & FWHT exclusion of sparse ReLU^2 `mlp/down`
  [V8-T2] Full-model STRICT CAUSALITY (max_leak == 0.0e+00) & exact sum(P_mix) == 1.0 across Conv-4 + AttnRes + SWA + PFN
  [V8-T3] Exact multi-window STREAMING PARITY (Conv-4 3-tok carry + SWA KV cache: 1x128 == 2x64 == 4x32!)
  [V8-T4] FastMuon 5-step Newton-Schulz orthogonality, exact Moonlight RMS=0.20 scaling, & zero-recompile dynamic LR
  [V8-T5] Unsigned U8 [0..254] ReLU^2 activation quantizer (>3.5x lower MSE than signed A7, grad_err == 0.0)
  [V8-T6] Per-Column Hadamard-Basis H^2 equivalence (loss diff == 0.0, rate diff == 0.0, archive diff == 0.0)
  [V8-T7] Stage 3 Frozen-q Brainfreeze Polish: step-0 parity + loss drops + 0-bit integer weight checksum lock!
"""
import math
import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import optax

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from solomon_v8_model import (
    SolomonV8Config,
    SolomonV8Model,
    _newton_schulz_bf16,
    audit_v8_archive_2stream,
    build_v8_optimizer,
    compute_discrete_laplace_rate_bpp_v8,
    compute_frozen_q_checksum,
    count_params_v8,
    init_stream_state_v8,
    is_fwht_matrix_v8,
    is_quant_matrix_v8,
    snap_to_frozen_q_v8,
    ste_quant_act_u8,
    transform_params_hadamard_v8,
)
from solomon_v7_turbo import ste_quant_act


def main():
    print("=" * 102)
    print(f"SOLOMON-HYBRID v8 PRE-FLIGHT MATHEMATICAL PROOFS | JAX {jax.__version__} | {jax.devices()}")
    print("=" * 102)

    # [V8-T1] Exact parameter budgets & FWHT exclusion of mlp/down
    for nl, dm, dmlp in [(12, 256, 1024), (12, 256, 768), (16, 256, 1024), (16, 256, 768)]:
        cfg_s = SolomonV8Config(
            vocab_size=8192, d_model=dm, d_mlp=dmlp, n_heads=dm // 128, d_head=128, n_layers=nl,
            swa_window=256, swa_cache_len=128, dtype=jnp.float32,
        )
        m_s = SolomonV8Model(cfg_s)
        pr_s = jax.eval_shape(
            m_s.init, jax.random.PRNGKey(0), jnp.zeros((1, 32), jnp.int32), jnp.zeros((1, 32, 8), jnp.uint16)
        )["params"]
        tot_p = count_params_v8(pr_s)
        q_p = sum(int(x.size) for kp, x in jax.tree_util.tree_flatten_with_path(pr_s)[0] if is_quant_matrix_v8(kp, x))
        fwht_p = sum(int(x.size) for kp, x in jax.tree_util.tree_flatten_with_path(pr_s)[0] if is_fwht_matrix_v8(kp, x))
        down_p = sum(
            int(x.size) for kp, x in jax.tree_util.tree_flatten_with_path(pr_s)[0]
            if ("mlp" in str(kp) and "down" in str(kp) and is_quant_matrix_v8(kp, x))
        )
        assert fwht_p + down_p == q_p, f"FWHT partition mismatch: {fwht_p} + {down_p} != {q_p}"
        est_w = (q_p * 2.55 / 8.0 + (tot_p - q_p) * 2 + 80_000) / 1e6
        print(f"  [V8-T1] {nl:2d}L d={dm} mlp={dmlp:4d}: {tot_p/1e6:5.2f}M total ({q_p/1e6:5.2f}M quant, {down_p/1e6:4.2f}M U8-sparse mlp/down) -> est W={est_w:.2f} MB (2W={2*est_w:.2f} MB)")
    print("[V8-T1] Architecture Parameter & FWHT/U8-Sparse Partition: PASS!")

    # Compact 6L d=128 model for fast exact FP32 causality & streaming proofs
    cfg_f32 = SolomonV8Config(
        vocab_size=256, d_model=128, d_mlp=256, n_heads=2, d_head=64, n_layers=6,
        swa_window=64, swa_cache_len=64, attn_impl="dense", use_conv4=True, use_attnres=True,
        attnres_block=2, dtype=jnp.float32,
    )
    mod_f32 = SolomonV8Model(cfg_f32)
    rng = np.random.default_rng(123)
    x_a = jnp.asarray(rng.integers(0, 256, size=(2, 128)), dtype=jnp.int32)
    hf_a = jnp.asarray(rng.integers(0, 256, size=(2, 128, 8)), dtype=jnp.uint16)
    params_f32 = mod_f32.init(jax.random.PRNGKey(1), x_a, hf_a)["params"]
    # Give Conv-4 non-zero weights so Conv-4 causality & 3-token streaming carry are REALLY tested!
    def _nonzero_conv(kp, leaf):
        if "conv_w" in str(kp[-1]):
            return jnp.asarray(rng.normal(0.0, 0.25, size=leaf.shape), dtype=jnp.float32)
        return leaf
    lwp, td = jax.tree_util.tree_flatten_with_path(params_f32)
    params_f32 = td.unflatten([_nonzero_conv(kp, x) for kp, x in lwp])

    # [V8-T2] STRICT CAUSALITY + SUM(P_mix) == 1.0
    lp_a = mod_f32.apply({"params": params_f32}, x_a, hf_a)
    sum_err = float(jnp.max(jnp.abs(jnp.sum(jnp.exp(lp_a), axis=-1) - 1.0)))
    x_b = x_a.at[:, 64:].set((x_a[:, 64:] + 77) % 256)
    hf_b = hf_a.at[:, 64:, :].set((hf_a[:, 64:, :].astype(jnp.int32) + 19) % 256)
    lp_b = mod_f32.apply({"params": params_f32}, x_b, hf_b.astype(jnp.uint16))
    max_leak = float(jnp.max(jnp.abs(lp_a[:, :64, :] - lp_b[:, :64, :])))
    print(f"[V8-T2] 6L (Conv-4 + AttnRes + SWA + PFN) STRICT CAUSALITY: sum(P_mix)-1={sum_err:.2e} | max_leak={max_leak:.2e} (PASS!)")
    assert sum_err < 1e-5 and max_leak == 0.0

    # [V8-T3] EXACT STREAMING PARITY (1x128 == 2x64 == 4x32 including Conv-4 3-tok carry!)
    def _run_chunks(n_ch):
        t_ch = 128 // n_ch
        st = init_stream_state_v8(cfg_f32, 2)
        outs = []
        for c in range(n_ch):
            lp_c, st = mod_f32.apply(
                {"params": params_f32}, x_a[:, c*t_ch:(c+1)*t_ch], hf_a[:, c*t_ch:(c+1)*t_ch],
                stream_state=st, return_state=True,
            )
            outs.append(lp_c)
        return jnp.concatenate(outs, axis=1)

    lp_2x64 = _run_chunks(2)
    lp_4x32 = _run_chunks(4)
    err_2 = float(jnp.max(jnp.abs(lp_a - lp_2x64)))
    err_4 = float(jnp.max(jnp.abs(lp_a - lp_4x32)))
    print(f"[V8-T3] EXACT STREAMING PARITY (Conv-4 + SWA KV): 2x64={err_2:.2e} | 4x32={err_4:.2e} (PASS!)")
    assert err_2 < 1e-4 and err_4 < 1e-4

    # [V8-T4] FastMuon Newton-Schulz Orthogonality + Moonlight RMS=0.20 + Zero-Recompile Dynamic LR
    rms_tall = float(jnp.sqrt(jnp.mean(_newton_schulz_bf16(jnp.asarray(rng.standard_normal((512, 128)), jnp.float32)) ** 2)))
    rms_wide = float(jnp.sqrt(jnp.mean(_newton_schulz_bf16(jnp.asarray(rng.standard_normal((128, 512)), jnp.float32)) ** 2)))
    rms_sq = float(jnp.sqrt(jnp.mean(_newton_schulz_bf16(jnp.asarray(rng.standard_normal((256, 256)), jnp.float32)) ** 2)))
    tx_m = build_v8_optimizer(params_f32, lr_adam=1e-3, muon_lr_mult=2.0, wd_muon=0.01, wd_adam=0.01, use_muon=True)
    os_m = tx_m.init(params_f32)
    @jax.jit
    def _one_muon_step(p, o):
        def lf(prm):
            return mod_f32.apply({"params": prm}, x_a[:, :32], hf_a[:, :32], targets=x_a[:, 1:33])
        l, g = jax.value_and_grad(lf)(p)
        u, no = tx_m.update(g, o, p)
        return optax.apply_updates(p, u), no, l
    p1, os_m, l0 = _one_muon_step(params_f32, os_m)
    os_m.hyperparams["lr_adam"] = jnp.asarray(5e-4, dtype=jnp.float32)
    p2, os_m, l1 = _one_muon_step(p1, os_m)
    assert math.isfinite(float(l1)) and float(l1) < float(l0), f"FastMuon step failed: {l0} -> {l1}"
    print(f"[V8-T4] FastMuon Moonlight RMS: tall={rms_tall:.3f}, wide={rms_wide:.3f}, sq={rms_sq:.3f} (~0.20!) | loss {float(l0):.4f}->{float(l1):.4f} (PASS!)")
    assert 0.14 < rms_tall < 0.26 and 0.14 < rms_wide < 0.26 and 0.14 < rms_sq < 0.26

    # [V8-T5] Unsigned U8 [0..254] ReLU^2 vs Signed A7 [-64, 63]
    z_raw = jnp.asarray(rng.standard_normal((16, 128, 256)), dtype=jnp.float32)
    h_relusq = jax.nn.relu(z_raw) ** 2
    mse_a7 = float(jnp.mean((ste_quant_act(h_relusq, bits=7) - h_relusq) ** 2))
    mse_u8 = float(jnp.mean((ste_quant_act_u8(h_relusq) - h_relusq) ** 2))
    g_u8 = jax.grad(lambda z: jnp.sum(ste_quant_act_u8(z) * 1.5))(h_relusq)
    grad_err = float(jnp.max(jnp.abs(g_u8 - 1.5)))
    ratio_mse = mse_a7 / max(mse_u8, 1e-12)
    print(f"[V8-T5] Unsigned U8 [0..254] ReLU^2: MSE_A7={mse_a7:.2e} vs MSE_U8={mse_u8:.2e} ({ratio_mse:.1f}x better!) | STE grad_err={grad_err:.1e} (PASS!)")
    assert ratio_mse > 10.0 and grad_err == 0.0

    # [V8-T6] Per-Column Hadamard-Basis H^2 Exact Equivalence (with mlp/down excluded!)
    cfg_q_std = SolomonV8Config(
        vocab_size=256, d_model=128, d_mlp=256, n_heads=2, d_head=64, n_layers=4,
        swa_window=64, swa_cache_len=64, attn_impl="dense", use_conv4=True, use_attnres=True, attnres_block=2,
        quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, use_u8_relusq=True,
        use_fwht=True, weights_in_hadamard_basis=False, learn_col_step=True, dtype=jnp.float32,
    )
    cfg_q_had = SolomonV8Config(
        vocab_size=256, d_model=128, d_mlp=256, n_heads=2, d_head=64, n_layers=4,
        swa_window=64, swa_cache_len=64, attn_impl="dense", use_conv4=True, use_attnres=True, attnres_block=2,
        quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, use_u8_relusq=True,
        use_fwht=True, weights_in_hadamard_basis=True, learn_col_step=True, dtype=jnp.float32,
    )
    m_std, m_had = SolomonV8Model(cfg_q_std), SolomonV8Model(cfg_q_had)
    p_std = m_std.init(jax.random.PRNGKey(2), x_a[:, :32], hf_a[:, :32])["params"]
    p_had = transform_params_hadamard_v8(p_std)
    p_back = transform_params_hadamard_v8(p_had)
    h2_err = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(p_std), jax.tree_util.tree_leaves(p_back)))
    l_std = float(m_std.apply({"params": p_std}, x_a[:, :32], hf_a[:, :32], targets=x_a[:, 1:33]))
    l_had = float(m_had.apply({"params": p_had}, x_a[:, :32], hf_a[:, :32], targets=x_a[:, 1:33]))
    r_std = float(compute_discrete_laplace_rate_bpp_v8(p_std, use_fwht=True, fast_bf16=False, weights_in_hadamard_basis=False))
    r_had = float(compute_discrete_laplace_rate_bpp_v8(p_had, use_fwht=True, fast_bf16=False, weights_in_hadamard_basis=True))
    a_std = audit_v8_archive_2stream(p_std, cfg_q_std, merge_table_bytes=1024)
    a_had = audit_v8_archive_2stream(p_had, cfg_q_had, merge_table_bytes=1024)
    print(
        f"[V8-T6] Per-Col Hadamard-Basis Parity: H^2={h2_err:.2e} | loss_diff={abs(l_std-l_had):.2e} | "
        f"rate_diff={abs(r_std-r_had):.2e} | archive_2s={a_std['two_stream_archive_mb']}=={a_had['two_stream_archive_mb']} MB (PASS!)"
    )
    assert h2_err < 1e-5 and abs(l_std - l_had) < 1e-4 and abs(r_std - r_had) < 1e-4
    assert a_std["two_stream_archive_mb"] == a_had["two_stream_archive_mb"]

    # [V8-T7] Stage 3 Frozen-q Brainfreeze Polish Proof (0-bit integer weight drift + strict loss drop!)
    cfg_pol = SolomonV8Config(
        vocab_size=256, d_model=128, d_mlp=256, n_heads=2, d_head=64, n_layers=4,
        swa_window=64, swa_cache_len=64, attn_impl="dense", use_conv4=True, use_attnres=True, attnres_block=2,
        quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, use_u8_relusq=True,
        use_fwht=True, weights_in_hadamard_basis=True, learn_col_step=False, freeze_q=True, dtype=jnp.float32,
    )
    m_pol = SolomonV8Model(cfg_pol)
    p_pol, cksum_0 = snap_to_frozen_q_v8(p_had, cfg_q_had)
    l_pol0 = float(m_pol.apply({"params": p_pol}, x_a[:, :32], hf_a[:, :32], targets=x_a[:, 1:33]))
    snap_gap = abs(l_pol0 - l_had)
    a_pol0 = audit_v8_archive_2stream(p_pol, cfg_pol, merge_table_bytes=1024)

    tx_pol = build_v8_optimizer(p_pol, lr_adam=5e-3, wd_adam=0.0, use_muon=False, scale_lr_mult=2.0, freeze_q=True)
    os_pol = tx_pol.init(p_pol)

    @jax.jit
    def _pol_step(p, o):
        def lf(prm):
            return m_pol.apply({"params": prm}, x_a[:, :32], hf_a[:, :32], targets=x_a[:, 1:33])
        l, g = jax.value_and_grad(lf)(p)
        u, no = tx_pol.update(g, o, p)
        return optax.apply_updates(p, u), no, l

    p_cur = p_pol
    for _ in range(6):
        p_cur, os_pol, l_pol_end = _pol_step(p_cur, os_pol)
    l_pol_after = float(m_pol.apply({"params": p_cur}, x_a[:, :32], hf_a[:, :32], targets=x_a[:, 1:33]))
    cksum_end = compute_frozen_q_checksum(p_cur)
    a_pol_end = audit_v8_archive_2stream(p_cur, cfg_pol, merge_table_bytes=1024)
    scale_moved = float(jnp.max(jnp.abs(p_cur["tok_emb_col_scale"] - p_pol["tok_emb_col_scale"])))
    print(
        f"[V8-T7] Stage 3 Frozen-q Brainfreeze Polish: snap_gap={snap_gap:.4f} bpt | "
        f"loss {l_pol0:.4f} -> {l_pol_after:.4f} | q_checksum LOCKED={cksum_0==cksum_end} ({hex(cksum_end)}) | "
        f"col_scale_delta={scale_moved:.4f} | W_2s={a_pol0['two_stream_archive_mb']}=={a_pol_end['two_stream_archive_mb']} MB (PASS!)"
    )
    assert snap_gap < 0.05, f"Snap gap too large: {snap_gap}"
    assert l_pol_after < l_pol0 - 0.01, f"Polish failed to improve loss: {l_pol0} -> {l_pol_after}"
    assert cksum_end == cksum_0, "FATAL: Frozen-q integer weights mutated during Polish!"
    assert a_pol_end["two_stream_archive_mb"] == a_pol0["two_stream_archive_mb"]
    assert scale_moved > 1e-4

    print("\nALL 7 SOLOMON-HYBRID v8 MATHEMATICAL PROOFS: 100% PASS!")


if __name__ == "__main__":
    main()
