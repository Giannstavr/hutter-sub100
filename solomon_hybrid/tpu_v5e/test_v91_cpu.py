#!/usr/bin/env python3
"""CPU-verifiable 8-proof mathematical verification suite for SOLOMON-HYBRID v9.1 Byte-Native."""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from solomon_v91_byte import (  # noqa: E402
    GRID16_LOGP_NP,
    SolomonV91ByteModel,
    SolomonV91Config,
    audit_v91_archive_2stream,
    build_v91_optimizer,
    compute_discrete_laplace_rate_bpp_v91,
    compute_frozen_q_checksum_v91,
    count_params_v91,
    init_stream_state_v91,
    is_fwht_matrix_v91,
    is_quant_matrix_v91,
    label_params_v91,
    make_v91_preset,
    snap_to_frozen_q_v91,
    transform_params_hadamard_v91,
    unpack_ppmd_u4_to_priors,
)


def _tiny_cfg(**kw) -> SolomonV91Config:
    base = dict(
        vocab_size=256,
        d_model=128,
        d_mlp=256,
        n_heads=1,
        d_head=128,
        n_layers=4,        # 3 KDA + 1 SWA (exact 3:1 hybrid!)
        swa_every=4,
        kda_chunk_size=64,
        kda_gate_rank=64,
        kda_min_neg_g=5e-4,
        swa_window=256,
        swa_cache_len=128,
        attnres_block=2,
        use_conv4=True,
        use_attnres=True,
        use_value_emb=True,
        use_prior_emb=True,
        use_prior_logit_mix=True,
        use_qk_norm=True,
        logit_softcap=20.0,
        attn_impl="dense",
        dtype=jnp.float32,
    )
    base.update(kw)
    return SolomonV91Config(**base)


def _rand_byte_inputs(B: int, T: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.integers(0, 256, size=(B, T)), dtype=jnp.int32)
    y = jnp.asarray(rng.integers(0, 256, size=(B, T)), dtype=jnp.int32)
    # Realistic packed u4 Full-256 PPMd priors (high nibbles mostly 12..15, a few low 0..4)
    q256 = rng.integers(10, 16, size=(B, T, 256), dtype=np.uint8)
    for b in range(B):
        for t in range(T):
            top_b = int(rng.integers(0, 256))
            q256[b, t, top_b] = 0
            q256[b, t, (top_b + 1) & 255] = 2
            q256[b, t, (top_b + 7) & 255] = 4
    packed = (q256[..., :128] | (q256[..., 128:] << 4)).astype(np.uint8)
    return x, y, jnp.asarray(packed, dtype=jnp.uint8)


def test_1_presets_partitions_and_compat_remat():
    for name in ("v91_16L_D256", "v91_16L_D256_M768", "v91_12L_D256"):
        cfg = make_v91_preset(name, dtype=jnp.float32, attn_impl="dense")
        mod = SolomonV91ByteModel(cfg)
        x, _, pu4 = _rand_byte_inputs(1, 128, seed=1)
        params = jax.eval_shape(mod.init, jax.random.PRNGKey(0), x, pu4)["params"]
        n_p = count_params_v91(params)
        n_q, n_fwht, n_mlp_down_fwht = 0, 0, 0
        for kp, leaf in jax.tree_util.tree_flatten_with_path(params)[0]:
            parts = [str(k.key if hasattr(k, "key") else k) for k in kp]
            if is_quant_matrix_v91(kp, leaf):
                n_q += 1
            if is_fwht_matrix_v91(kp, leaf):
                n_fwht += 1
                if "mlp" in parts and "down" in parts:
                    n_mlp_down_fwht += 1
        assert n_mlp_down_fwht == 0, "mlp/down MUST be excluded from FWHT!"
        assert n_q - n_fwht == cfg.n_layers
        n_swa = sum(1 for i in range(cfg.n_layers) if cfg.is_swa_layer(i))
        print(
            f"[V91-T1] {name:18s}: {n_p/1e6:5.2f}M params | {cfg.n_layers-n_swa} KDA + {n_swa} SWA | "
            f"quant={n_q}, fwht={n_fwht}, u8_down={n_q-n_fwht} -> PASS",
            flush=True,
        )

    # Verify compat_nn_remat actually runs value_and_grad cleanly on JAX 0.11/0.12 (NO concrete= crash!)
    cfg_rem = _tiny_cfg(use_remat=True)
    m_rem = SolomonV91ByteModel(cfg_rem)
    xr, yr, pru4 = _rand_byte_inputs(2, 64, seed=2)
    p_rem = m_rem.init(jax.random.PRNGKey(2), xr, pru4, targets=yr)["params"]
    l_r, g_r = jax.jit(jax.value_and_grad(lambda p: m_rem.apply({"params": p}, xr, pru4, targets=yr)))(p_rem)
    gn_r = float(jnp.sqrt(sum(jnp.sum(a * a) for a in jax.tree_util.tree_leaves(g_r))))
    assert np.isfinite(float(l_r)) and np.isfinite(gn_r) and gn_r > 0.0

    # Shape-verify 100M Teacher with use_remat=True!
    t_cfg = make_v91_preset("v91_teacher_24L_D640", dtype=jnp.float32, attn_impl="dense")
    t_mod = SolomonV91ByteModel(t_cfg)
    t_p = jax.eval_shape(t_mod.init, jax.random.PRNGKey(0), xr[:1], pru4[:1])["params"]
    print(f"[V91-T1] v91_teacher_24L_D640 (remat=True): {count_params_v91(t_p)/1e6:6.2f}M params | remat_gn={gn_r:.3f} -> PASS", flush=True)


def test_2_u4_unpack_and_step0_ppmd_identity():
    x, y, pu4 = _rand_byte_inputs(2, 64, seed=10)
    priors, centered_lp = unpack_ppmd_u4_to_priors(pu4)
    # Cross-check 2-FMA polynomial unpack against reference GRID16_LOGP_NP table!
    q_ref = np.concatenate([np.asarray(pu4) & 0x0F, (np.asarray(pu4) >> 4) & 0x0F], axis=-1)
    ref_rel = GRID16_LOGP_NP[q_ref]
    ref_p = np.exp(ref_rel - np.log(np.sum(np.exp(ref_rel), axis=-1, keepdims=True)))
    poly_err = float(np.max(np.abs(np.asarray(priors) - ref_p)))
    assert poly_err < 1e-6, f"Polynomial unpack mismatch vs GRID16_LOGP_NP: {poly_err}"
    sum_err = float(jnp.max(jnp.abs(jnp.sum(priors, axis=-1) - 1.0)))
    mean_err = float(jnp.max(jnp.abs(jnp.mean(centered_lp, axis=-1))))
    assert sum_err < 1e-6 and mean_err < 1e-5, f"Unpack err: sum={sum_err}, mean={mean_err}"

    # Verify Step-0 Residual Product-of-Experts starts at EXACT PPMd O25 NLL when unemb=0!
    cfg = _tiny_cfg()
    mod = SolomonV91ByteModel(cfg)
    params = mod.init(jax.random.PRNGKey(10), x, pu4, targets=y)["params"]
    # Zero unemb kernel & bias -> logits_nn == 0, prior_w == softplus(0 + softplus_inv(1)) == 1.0!
    p_zero = dict(params)
    p_zero["unemb"] = {k: jnp.zeros_like(v) for k, v in params["unemb"].items()}
    ce_step0 = float(mod.apply({"params": p_zero}, x, pu4, targets=y))

    # Exact PPMd NLL directly from clamped_lp
    ref_lp = jax.nn.log_softmax(centered_lp, axis=-1)
    ref_ce = float(-jnp.mean(jnp.take_along_axis(ref_lp, y[..., None], axis=-1)) / math.log(2.0))
    diff = abs(ce_step0 - ref_ce)
    assert diff < 1e-5, f"Step-0 PPMd residual identity failed: {ce_step0} vs {ref_ce}"
    print(f"[V91-T2] Full256-u4 Unpack (sum_err={sum_err:.1e}) & Step-0 Exact PPMd Identity (diff={diff:.1e}) -> PASS", flush=True)


def test_3_strict_causality():
    cfg = _tiny_cfg()
    mod = SolomonV91ByteModel(cfg)
    x, _, pu4 = _rand_byte_inputs(2, 128, seed=20)
    params = mod.init(jax.random.PRNGKey(20), x, pu4)["params"]

    lp_a = mod.apply({"params": params}, x, pu4)
    x_b = x.at[:, 64:].set((x[:, 64:] + 73) & 255)
    pu4_b = pu4.at[:, 64:, :].set(jnp.bitwise_xor(pu4[:, 64:, :], jnp.uint8(0x55)))
    lp_b = mod.apply({"params": params}, x_b, pu4_b)

    max_leak = float(jnp.max(jnp.abs(lp_a[:, :64, :] - lp_b[:, :64, :])))
    max_fut = float(jnp.max(jnp.abs(lp_a[:, 64:, :] - lp_b[:, 64:, :])))
    assert max_leak == 0.0, f"CAUSALITY LEAK: {max_leak}"
    assert max_fut > 1e-3
    print(f"[V91-T3] Strict Causality (Bounded KDA+SWA+Conv4+AttnRes+VE+PriorVE+LogitMix): leak={max_leak:.1e} -> PASS", flush=True)


def test_4_exact_streaming_parity():
    cfg = _tiny_cfg(swa_window=256, swa_cache_len=128, kda_chunk_size=64)
    mod = SolomonV91ByteModel(cfg)
    x, _, pu4 = _rand_byte_inputs(2, 256, seed=30)
    st0 = init_stream_state_v91(cfg, 2)
    params = mod.init(jax.random.PRNGKey(30), x, pu4, stream_state=st0, return_state=True)["params"]

    lp_full, _ = mod.apply({"params": params}, x, pu4, stream_state=st0, return_state=True)
    lp_1, st1 = mod.apply({"params": params}, x[:, :128], pu4[:, :128], stream_state=st0, return_state=True)
    lp_2, _ = mod.apply({"params": params}, x[:, 128:], pu4[:, 128:], stream_state=st1, return_state=True)
    diff = float(jnp.max(jnp.abs(lp_full - jnp.concatenate([lp_1, lp_2], axis=1))))
    assert diff < 5e-5, f"Streaming parity drift: {diff}"
    print(f"[V91-T4] Exact Multi-Window Streaming Parity (Bounded KDA S_t + Conv4 + SWA KV): diff={diff:.2e} -> PASS", flush=True)


def test_5_zero_wd_memorization_and_centered_norm():
    cfg = _tiny_cfg()
    mod = SolomonV91ByteModel(cfg)
    x, _, pu4 = _rand_byte_inputs(1, 64, seed=40)
    params = mod.init(jax.random.PRNGKey(40), x, pu4)["params"]
    labels = label_params_v91(params, freeze_q=False)

    # Confirm zero aux leak into Muon
    muon_paths = []
    for (kp, _), (_, lab) in zip(
        jax.tree_util.tree_flatten_with_path(params)[0],
        jax.tree_util.tree_flatten_with_path(labels)[0],
    ):
        p_s = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        if lab == "muon":
            muon_paths.append(p_s)
    for bad in ("tok_emb", "unemb", "prior_emb", "ve_emb", "prior_ve", "ve_gate", "g_down", "g_up", "logit_mix"):
        assert not any(bad in p for p in muon_paths), f"{bad} leaked into Muon!"

    # Confirm wd_muon=0.0, wd_adam=0.0 does ZERO shrinkage on core/emb when grad=0,
    # while wd_norm=0.002 gently pulls rms_tok=5.0 DOWN and rms_out=0.2 UP!
    p_mod = dict(params)
    p_mod["rms_tok"] = jnp.full_like(p_mod["rms_tok"], 5.0)
    p_mod["rms_out"] = jnp.full_like(p_mod["rms_out"], 0.2)
    tx = build_v91_optimizer(p_mod, lr_adam=0.1, wd_muon=0.0, wd_adam=0.0, wd_norm=0.02, use_muon=True)
    ost = tx.init(p_mod)
    z_g = jax.tree_util.tree_map(jnp.zeros_like, p_mod)
    upd, _ = tx.update(z_g, ost, p_mod)
    p_new = jax.tree_util.tree_map(lambda a, b: a + b, p_mod, upd)
    w_drift = float(jnp.max(jnp.abs(p_new["layer_0"]["kda"]["wqkv"]["kernel"] - p_mod["layer_0"]["kda"]["wqkv"]["kernel"])))
    r_hi = float(jnp.mean(p_new["rms_tok"]))
    r_lo = float(jnp.mean(p_new["rms_out"]))
    assert w_drift == 0.0, f"Core weights decayed with wd=0.0! drift={w_drift}"
    assert r_hi < 5.0 and r_lo > 0.2
    print(f"[V91-T5] Zero-WD Memorization (core_drift={w_drift:.1e}, {len(muon_paths)} Muon) + Centered Norm-WD (5.0->{r_hi:.3f}, 0.2->{r_lo:.3f}) -> PASS", flush=True)


def test_6_clean_hadamard_parity():
    cfg_s = _tiny_cfg(quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, use_fwht=True, weights_in_hadamard_basis=False, learn_col_step=True)
    cfg_h = _tiny_cfg(quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, use_fwht=True, weights_in_hadamard_basis=True, learn_col_step=True)
    x, y, pu4 = _rand_byte_inputs(2, 64, seed=50)
    m_s, m_h = SolomonV91ByteModel(cfg_s), SolomonV91ByteModel(cfg_h)
    p_s = m_s.init(jax.random.PRNGKey(50), x, pu4, targets=y)["params"]
    p_h = transform_params_hadamard_v91(p_s)

    def _ls(p):
        ce = m_s.apply({"params": p}, x, pu4, targets=y)
        rt = compute_discrete_laplace_rate_bpp_v91(p, use_fwht=True, fast_bf16=False, weights_in_hadamard_basis=False)
        return ce + 0.05 * rt, (ce, rt)

    def _lh(p):
        ce = m_h.apply({"params": p}, x, pu4, targets=y)
        rt = compute_discrete_laplace_rate_bpp_v91(p, use_fwht=True, fast_bf16=False, weights_in_hadamard_basis=True)
        return ce + 0.05 * rt, (ce, rt)

    (_, (ces, rts)), gs = jax.jit(jax.value_and_grad(_ls, has_aux=True))(p_s)
    (_, (ceh, rth)), gh = jax.jit(jax.value_and_grad(_lh, has_aux=True))(p_h)
    gn_s = float(jnp.sqrt(sum(jnp.sum(a * a) for a in jax.tree_util.tree_leaves(gs))))
    gn_h = float(jnp.sqrt(sum(jnp.sum(a * a) for a in jax.tree_util.tree_leaves(gh))))
    ce_d = abs(float(ces) - float(ceh))
    rt_d = abs(float(rts) - float(rth))
    gn_r = gn_h / max(gn_s, 1e-12)
    assert ce_d < 2e-4 and rt_d < 1e-5 and abs(gn_r - 1.0) < 1e-3, f"H^2 mismatch: ce={ce_d} rt={rt_d} gn={gn_r}"
    print(f"[V91-T6] Clean 64x64 Hadamard-Basis H^2 Parity: ce_diff={ce_d:.1e} | rt_diff={rt_d:.1e} | gn_ratio={gn_r:.6f} -> PASS", flush=True)


def test_7_frozen_q_polish():
    cfg_q = _tiny_cfg(quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, use_fwht=True, weights_in_hadamard_basis=True, learn_col_step=True)
    cfg_p = _tiny_cfg(quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, use_fwht=True, weights_in_hadamard_basis=True, freeze_q=True)
    x, y, pu4 = _rand_byte_inputs(2, 64, seed=60)
    m_q, m_p = SolomonV91ByteModel(cfg_q), SolomonV91ByteModel(cfg_p)
    p_q = transform_params_hadamard_v91(m_q.init(jax.random.PRNGKey(60), x, pu4, targets=y)["params"])
    p_p, h0 = snap_to_frozen_q_v91(p_q, cfg_q)
    au0 = audit_v91_archive_2stream(p_p, cfg_p)
    tx = build_v91_optimizer(p_p, lr_adam=3e-3, wd_adam=0.0, wd_norm=0.0, use_muon=False, freeze_q=True)
    ost = tx.init(p_p)

    @jax.jit
    def step(p, o):
        lv, g = jax.value_and_grad(lambda pr: m_p.apply({"params": pr}, x, pu4, targets=y))(p)
        u, no = tx.update(g, o, p)
        return jax.tree_util.tree_map(lambda a, b: a + b, p, u), no, lv

    l0 = float(m_p.apply({"params": p_p}, x, pu4, targets=y))
    for _ in range(6):
        p_p, ost, _ = step(p_p, ost)
    l1 = float(m_p.apply({"params": p_p}, x, pu4, targets=y))
    h1 = compute_frozen_q_checksum_v91(p_p)
    au1 = audit_v91_archive_2stream(p_p, cfg_p)
    assert h0 == h1 and au0["two_stream_archive_mb"] == au1["two_stream_archive_mb"] and l1 < l0
    print(f"[V91-T7] Stage 3 Frozen-q Polish: q_hash LOCKED={h0==h1} | W_drift=0.000 MB | loss {l0:.4f} -> {l1:.4f} -> PASS", flush=True)


def test_8_online_kd_and_exact_b12_prior_parity():
    cfg_s = _tiny_cfg(d_mlp=256)
    cfg_t = _tiny_cfg(d_mlp=384)
    x, y, pu4 = _rand_byte_inputs(2, 64, seed=70)
    m_s, m_t = SolomonV91ByteModel(cfg_s), SolomonV91ByteModel(cfg_t)
    p_s = m_s.init(jax.random.PRNGKey(70), x, pu4, targets=y)["params"]
    p_t = m_t.init(jax.random.PRNGKey(71), x, pu4, return_logits=True)["params"]
    t_lg = jax.jit(lambda p: m_t.apply({"params": p}, x, pu4, return_logits=True))(p_t)
    tx = build_v91_optimizer(p_s, lr_adam=2e-3, use_muon=True)
    ost = tx.init(p_s)

    def _kd_l(ps):
        return m_s.apply({"params": ps}, x, pu4, targets=y, teacher_logits=t_lg, kd_alpha=0.5, kd_temp=1.0)

    @jax.jit
    def step(ps, o):
        lv, g = jax.value_and_grad(_kd_l)(ps)
        u, no = tx.update(g, o, ps)
        return jax.tree_util.tree_map(lambda a, b: a + b, ps, u), no, lv

    l0 = float(_kd_l(p_s))
    for _ in range(5):
        p_s, ost, _ = step(p_s, ost)
    l1 = float(_kd_l(p_s))
    assert np.isfinite(l1) and l1 < l0

    # Verify priors_exact_f32 hook (for C++ B12v5.4 byte-level mixer!) matches unpacked u4 100%!
    pri_f32, _ = unpack_ppmd_u4_to_priors(pu4)
    lg_u4 = m_s.apply({"params": p_s}, x, pu4, return_logits=True)
    lg_f32 = m_s.apply({"params": p_s}, x, None, return_logits=True, priors_exact_f32=pri_f32)
    b12_diff = float(jnp.max(jnp.abs(lg_u4 - lg_f32)))
    assert b12_diff < 1e-5
    print(f"[V91-T8] Online Exact-KL KD ({l0:.4f} -> {l1:.4f}) + B12v5.4 Exact-Prior Hook (diff={b12_diff:.1e}) -> PASS", flush=True)


def main():
    print("=" * 96)
    print("SOLOMON-HYBRID v9.1 BYTE-NATIVE — 8-PROOF CPU MATHEMATICAL VERIFICATION SUITE")
    print("=" * 96)
    test_1_presets_partitions_and_compat_remat()
    test_2_u4_unpack_and_step0_ppmd_identity()
    test_3_strict_causality()
    test_4_exact_streaming_parity()
    test_5_zero_wd_memorization_and_centered_norm()
    test_6_clean_hadamard_parity()
    test_7_frozen_q_polish()
    test_8_online_kd_and_exact_b12_prior_parity()
    print("=" * 96)
    print("ALL 8/8 SOLOMON-HYBRID v9.1 BYTE-NATIVE PROOFS PASSED 100.00%!")
    print("=" * 96)


if __name__ == "__main__":
    main()
