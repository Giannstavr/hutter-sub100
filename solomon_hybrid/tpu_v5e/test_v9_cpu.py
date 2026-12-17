#!/usr/bin/env python3
"""CPU-verifiable 8-proof mathematical verification suite for SOLOMON-HYBRID v9 APEX."""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from solomon_v7_turbo import ste_quant_act  # noqa: E402
from solomon_v8_model import (  # noqa: E402
    _newton_schulz_bf16,
    ste_quant_act_u8,
    w6_active_sigma_scale_v8,
)
from solomon_v9_apex import (  # noqa: E402
    SolomonV9ApexModel,
    SolomonV9Config,
    audit_v9_archive_2stream,
    build_v9_optimizer,
    compute_discrete_laplace_rate_bpp_v9,
    compute_frozen_q_checksum_v9,
    count_params_v9,
    init_stream_state_v9,
    is_fwht_matrix_v9,
    is_quant_matrix_v9,
    label_params_v9,
    make_v9_preset,
    snap_to_frozen_q_v9,
    ste_quant_w_v9,
    transform_params_hadamard_v9,
    w6_clip_scale_v9,
)


def _tiny_cfg(**kw) -> SolomonV9Config:
    base = dict(
        vocab_size=256,
        d_model=128,
        d_mlp=256,
        n_heads=1,
        d_head=128,
        n_layers=4,        # 3 KDA (0,1,2) + 1 SWA (3) -> exact 3:1 hybrid!
        swa_every=4,
        kda_chunk_size=64,
        kda_gate_rank=64,
        swa_window=256,
        swa_cache_len=128,
        attnres_block=2,
        use_conv4=True,
        use_attnres=True,
        use_value_emb=True,
        use_qk_norm=True,
        logit_softcap=20.0,
        attn_impl="dense",
        ram_emb_dim=64,
        mem_proj_dim=128,
        pfn_dim=128,
        dtype=jnp.float32,
    )
    base.update(kw)
    return SolomonV9Config(**base)


def _rand_inputs(B: int, T: int, V: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    tok = jnp.asarray(rng.integers(0, V, size=(B, T)), dtype=jnp.int32)
    tgt = jnp.asarray(rng.integers(0, V, size=(B, T)), dtype=jnp.int32)
    hf = np.zeros((B, T, 8), dtype=np.uint16)
    hf[..., :5] = rng.integers(0, V, size=(B, T, 5), dtype=np.uint16)
    hf[..., 5] = (60 | (40 << 8))
    hf[..., 6] = (25 | (15 << 8))
    hf[..., 7] = (30 | (0x95 << 8))
    return tok, tgt, jnp.asarray(hf, dtype=jnp.uint16)


def test_1_presets_and_partitions():
    for name in ("v9_12L_D256", "v9_16L_D256", "v9_12L_D384"):
        cfg = make_v9_preset(name, dtype=jnp.float32, attn_impl="dense")
        model = SolomonV9ApexModel(cfg)
        tok, _, hf = _rand_inputs(1, 128, cfg.vocab_size, seed=1)
        params = jax.eval_shape(model.init, jax.random.PRNGKey(0), tok, hf)["params"]
        n_p = count_params_v9(params)
        n_q, n_fwht, n_mlp_down_fwht = 0, 0, 0
        for kp, leaf in jax.tree_util.tree_flatten_with_path(params)[0]:
            parts = [str(k.key if hasattr(k, "key") else k) for k in kp]
            if is_quant_matrix_v9(kp, leaf):
                n_q += 1
            if is_fwht_matrix_v9(kp, leaf):
                n_fwht += 1
                if "mlp" in parts and "down" in parts:
                    n_mlp_down_fwht += 1
        assert n_mlp_down_fwht == 0, "mlp/down MUST be excluded from FWHT!"
        assert n_q - n_fwht == cfg.n_layers, f"Expected {cfg.n_layers} non-FWHT mlp/down matrices, got {n_q - n_fwht}"
        n_swa = sum(1 for i in range(cfg.n_layers) if cfg.is_swa_layer(i))
        n_kda = cfg.n_layers - n_swa
        print(
            f"[V9-T1] {name:12s}: {n_p/1e6:5.2f}M params | {n_kda} KDA + {n_swa} SWA | "
            f"quant={n_q}, fwht={n_fwht}, mlp_down_u8={n_q - n_fwht} -> PASS"
        )
    # Also shape-verify 100M Teacher preset!
    t_cfg = make_v9_preset("v9_teacher_24L_D640", dtype=jnp.float32, attn_impl="dense", use_remat=False)
    t_mod = SolomonV9ApexModel(t_cfg)
    tok_t, _, hf_t = _rand_inputs(1, 128, t_cfg.vocab_size, seed=2)
    t_params = jax.eval_shape(t_mod.init, jax.random.PRNGKey(0), tok_t, hf_t)["params"]
    n_tp = count_params_v9(t_params)
    assert n_tp > 90_000_000, f"Teacher expected ~100M params, got {n_tp}"
    print(f"[V9-T1] v9_teacher_24L_D640: {n_tp/1e6:6.2f}M params (18 KDA + 6 SWA) -> PASS")


def test_2_strict_causality_and_simplex():
    cfg = _tiny_cfg()
    model = SolomonV9ApexModel(cfg)
    tok, _, hf = _rand_inputs(2, 128, cfg.vocab_size, seed=10)
    params = model.init(jax.random.PRNGKey(10), tok, hf)["params"]

    lp_a = model.apply({"params": params}, tok, hf)
    probs_a = jnp.exp(lp_a)
    sum_err = float(jnp.max(jnp.abs(jnp.sum(probs_a, axis=-1) - 1.0)))
    assert sum_err < 1e-4, f"P_mix simplex violated: {sum_err}"

    # Mutate token & RAM features at t >= 64 -> logits at t < 64 MUST be 100% invariant!
    tok_b = tok.at[:, 64:].set((tok[:, 64:] + 37) % cfg.vocab_size)
    hf_b = hf.at[:, 64:, :5].set(((hf[:, 64:, :5].astype(jnp.int32) + 19) % cfg.vocab_size).astype(jnp.uint16))
    lp_b = model.apply({"params": params}, tok_b, hf_b)

    max_leak = float(jnp.max(jnp.abs(lp_a[:, :64, :] - lp_b[:, :64, :])))
    max_fut = float(jnp.max(jnp.abs(lp_a[:, 64:, :] - lp_b[:, 64:, :])))
    assert max_leak == 0.0, f"CAUSALITY LEAK DETECTED: {max_leak}"
    assert max_fut > 1e-3, f"Model insensitive to future input: {max_fut}"
    print(f"[V9-T2] Strict Causality (3:1 KDA+SWA+Conv4+AttnRes+VE+QKNorm): leak={max_leak:.1e} | simplex={sum_err:.1e} -> PASS")


def test_3_exact_streaming_parity():
    cfg = _tiny_cfg(swa_window=256, swa_cache_len=128, kda_chunk_size=64)
    model = SolomonV9ApexModel(cfg)
    tok, _, hf = _rand_inputs(2, 256, cfg.vocab_size, seed=20)
    st0 = init_stream_state_v9(cfg, 2)
    params = model.init(jax.random.PRNGKey(20), tok, hf, stream_state=st0, return_state=True)["params"]

    # Reference single-shot 1x256
    lp_full, _ = model.apply({"params": params}, tok, hf, stream_state=st0, return_state=True)

    # Streamed 2x128 carrying KDA S_t + KDA conv4_qkv + SWA KV + SWA conv4!
    lp_1, st1 = model.apply({"params": params}, tok[:, :128], hf[:, :128], stream_state=st0, return_state=True)
    lp_2, _ = model.apply({"params": params}, tok[:, 128:], hf[:, 128:], stream_state=st1, return_state=True)
    lp_cat = jnp.concatenate([lp_1, lp_2], axis=1)

    max_diff = float(jnp.max(jnp.abs(lp_full - lp_cat)))
    assert max_diff < 5e-5, f"Streaming parity drift too large: {max_diff}"
    print(f"[V9-T3] Exact Multi-Window Streaming Parity (KDA S_t + Conv4 + SWA KV): 1x256 vs 2x128 diff={max_diff:.2e} -> PASS")


def test_4_surgical_fastmuon_and_centered_norm_wd():
    cfg = _tiny_cfg()
    model = SolomonV9ApexModel(cfg)
    tok, _, hf = _rand_inputs(1, 64, cfg.vocab_size, seed=30)
    params = model.init(jax.random.PRNGKey(30), tok, hf)["params"]

    labels = label_params_v9(params, freeze_q=False)
    muon_paths, aux_paths, norm_paths = [], [], []
    for (kp, _), (_, lab) in zip(
        jax.tree_util.tree_flatten_with_path(params)[0],
        jax.tree_util.tree_flatten_with_path(labels)[0],
    ):
        p_str = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        if lab == "muon":
            muon_paths.append(p_str)
        elif lab == "adam_aux":
            aux_paths.append(p_str)
        elif lab == "norm_1d":
            norm_paths.append(p_str)

    # Assert ZERO auxiliary/engram/pfn/gate/emb matrices leak into FastMuon!
    for bad in ("engram", "pfn_head", "ram_enrich", "mem_in_proj", "g_down", "g_up", "ve_gate", "tok_emb", "ve_emb"):
        assert not any(bad in p for p in muon_paths), f"Auxiliary param '{bad}' leaked into FastMuon!"
    assert any("kda/wqkv/kernel" in p for p in muon_paths)
    assert any("swa/wqkv/kernel" in p for p in muon_paths)
    assert any("mlp/up/kernel" in p for p in muon_paths)
    assert any("engram/v_proj/kernel" in p for p in aux_paths)
    assert any("pfn_head/fc1/kernel" in p for p in aux_paths)
    assert any("ve_gate/kernel" in p for p in aux_paths)
    assert any("q_norm" in p for p in norm_paths) and any("rms1" in p for p in norm_paths)

    # Verify Newton-Schulz RMS == 0.20
    g_test = jax.random.normal(jax.random.PRNGKey(31), (128, 256), dtype=jnp.float32)
    ns_out = _newton_schulz_bf16(g_test, steps=5)
    ns_rms = float(jnp.sqrt(jnp.mean(ns_out * ns_out)))
    assert 0.15 < ns_rms < 0.23, f"FastMuon NS RMS={ns_rms:.4f}"

    # Verify Centered RMSNorm WD pulls s=5.0 DOWN toward 1.0 AND s=0.2 UP toward 1.0 with ZERO grad!
    p_mod = jax.tree_util.tree_map(lambda x: x, params)
    p_mod = dict(p_mod)
    p_mod["rms_in"] = jnp.full_like(p_mod["rms_in"], 5.0)
    p_mod["rms_out"] = jnp.full_like(p_mod["rms_out"], 0.2)
    tx = build_v9_optimizer(p_mod, lr_adam=0.1, wd_norm=0.05, use_muon=True)
    opt_st = tx.init(p_mod)
    zero_grads = jax.tree_util.tree_map(jnp.zeros_like, p_mod)
    updates, _ = tx.update(zero_grads, opt_st, p_mod)
    p_new = jax.tree_util.tree_map(lambda p, u: p + u, p_mod, updates)
    r_hi = float(jnp.mean(p_new["rms_in"]))
    r_lo = float(jnp.mean(p_new["rms_out"]))
    assert r_hi < 5.0 and r_lo > 0.2, f"Centered Norm WD failed: hi={r_hi}, lo={r_lo}"
    print(
        f"[V9-T4] Surgical FastMuon ({len(muon_paths)} core, {len(aux_paths)} aux on AdamW, NS_RMS={ns_rms:.3f}) "
        f"+ Centered Norm-WD (5.0->{r_hi:.3f}, 0.2->{r_lo:.3f}) -> PASS"
    )


def test_5_outlier_clipping_w6_and_u8_relusq():
    rng = np.random.default_rng(40)
    w = rng.normal(0.0, 0.05, size=(256, 128)).astype(np.float32)
    # Inject a single 30x outlier in column 0 (exact v8.0 wqkv failure mode!)
    w[0, 0] = 30.0 * 0.05
    w_j = jnp.asarray(w)

    # Old v8 min_safe=max|W|/31 scale vs v9 outlier-clipping scale
    s_v8 = w6_active_sigma_scale_v8(w_j, step_mult=0.22, qmax=31.0)
    s_v9 = w6_clip_scale_v9(w_j, step_mult=0.22)
    q_v8 = jnp.clip(jnp.round(w_j / s_v8), -31.0, 31.0) * s_v8
    q_v9 = ste_quant_w_v9(w_j, step_mult=0.22, bits=6)

    # Compare bulk quantization MSE on the other 255 weights of column 0!
    mse_bulk_v8 = float(jnp.mean((w_j[1:, 0] - q_v8[1:, 0]) ** 2))
    mse_bulk_v9 = float(jnp.mean((w_j[1:, 0] - q_v9[1:, 0]) ** 2))
    ratio_w = mse_bulk_v8 / max(mse_bulk_v9, 1e-12)
    assert ratio_w > 5.0, f"v9 outlier-clipping did not beat v8 min_safe trap: {ratio_w:.2f}x"

    # Also verify U8 [0..254] ReLU^2 vs signed A7 [-64, 63]
    x_raw = jnp.asarray(rng.normal(-0.4, 1.0, size=(32, 256)), dtype=jnp.float32)
    x_rsq = jax.nn.relu(x_raw) ** 2
    mse_a7 = float(jnp.mean((x_rsq - ste_quant_act(x_rsq, bits=7)) ** 2))
    mse_u8 = float(jnp.mean((x_rsq - ste_quant_act_u8(x_rsq)) ** 2))
    ratio_u8 = mse_a7 / max(mse_u8, 1e-12)
    assert ratio_u8 > 10.0, f"U8 ReLU^2 gain too small: {ratio_u8:.2f}x"
    print(
        f"[V9-T5] Outlier-Clipping W6 (30x outlier bulk MSE: {ratio_w:.1f}x better than v8!) "
        f"+ U8 ReLU^2 ({ratio_u8:.1f}x better than A7!) -> PASS"
    )


def test_6_clean_hadamard_basis_parity():
    cfg_std = _tiny_cfg(quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, use_fwht=True, weights_in_hadamard_basis=False, learn_col_step=True)
    cfg_had = _tiny_cfg(quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, use_fwht=True, weights_in_hadamard_basis=True, learn_col_step=True)
    tok, tgt, hf = _rand_inputs(2, 64, cfg_std.vocab_size, seed=50)
    m_std = SolomonV9ApexModel(cfg_std)
    m_had = SolomonV9ApexModel(cfg_had)
    p_std = m_std.init(jax.random.PRNGKey(50), tok, hf, targets=tgt)["params"]
    p_had = transform_params_hadamard_v9(p_std)

    def _loss_std(p):
        ce = m_std.apply({"params": p}, tok, hf, targets=tgt)
        rate = compute_discrete_laplace_rate_bpp_v9(p, use_fwht=True, fast_bf16=False, weights_in_hadamard_basis=False)
        return ce + 0.05 * rate, (ce, rate)

    def _loss_had(p):
        ce = m_had.apply({"params": p}, tok, hf, targets=tgt)
        rate = compute_discrete_laplace_rate_bpp_v9(p, use_fwht=True, fast_bf16=False, weights_in_hadamard_basis=True)
        return ce + 0.05 * rate, (ce, rate)

    val_grad_std = jax.jit(jax.value_and_grad(_loss_std, has_aux=True))
    val_grad_had = jax.jit(jax.value_and_grad(_loss_had, has_aux=True))
    (_, (ce_s, rt_s)), g_s = val_grad_std(p_std)
    (_, (ce_h, rt_h)), g_h = val_grad_had(p_had)
    ce_diff = abs(float(ce_s) - float(ce_h))
    rt_diff = abs(float(rt_s) - float(rt_h))
    gn_s = float(jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g_s))))
    gn_h = float(jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g_h))))
    gn_ratio = gn_h / max(gn_s, 1e-12)
    assert ce_diff < 2e-4 and rt_diff < 1e-5, f"H^2 parity mismatch: ce={ce_diff}, rt={rt_diff}"
    assert abs(gn_ratio - 1.0) < 1e-3, f"H^2 gradient norm ratio off: {gn_ratio}"
    print(f"[V9-T6] Clean 64x64 Hadamard-Basis H^2 Parity: ce_diff={ce_diff:.1e} | rt_diff={rt_diff:.1e} | gn_ratio={gn_ratio:.6f} -> PASS", flush=True)


def test_7_stage3_frozen_q_polish():
    cfg_qat = _tiny_cfg(quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, use_fwht=True, weights_in_hadamard_basis=True, learn_col_step=True)
    cfg_pol = _tiny_cfg(quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, use_fwht=True, weights_in_hadamard_basis=True, freeze_q=True)
    tok, tgt, hf = _rand_inputs(2, 64, cfg_qat.vocab_size, seed=60)
    m_qat = SolomonV9ApexModel(cfg_qat)
    m_pol = SolomonV9ApexModel(cfg_pol)
    p_qat = transform_params_hadamard_v9(m_qat.init(jax.random.PRNGKey(60), tok, hf, targets=tgt)["params"])

    p_pol, q_hash0 = snap_to_frozen_q_v9(p_qat, cfg_qat)
    aud0 = audit_v9_archive_2stream(p_pol, cfg_pol)
    tx = build_v9_optimizer(p_pol, lr_adam=3e-3, wd_adam=0.0, wd_norm=0.0, use_muon=False, freeze_q=True)
    opt_st = tx.init(p_pol)

    @jax.jit
    def pol_step(p, ost):
        l_val, g = jax.value_and_grad(lambda pr: m_pol.apply({"params": pr}, tok, hf, targets=tgt))(p)
        upd, nost = tx.update(g, ost, p)
        return jax.tree_util.tree_map(lambda a, b: a + b, p, upd), nost, l_val

    loss0 = float(m_pol.apply({"params": p_pol}, tok, hf, targets=tgt))
    for _ in range(6):
        p_pol, opt_st, _ = pol_step(p_pol, opt_st)
    loss1 = float(m_pol.apply({"params": p_pol}, tok, hf, targets=tgt))
    q_hash1 = compute_frozen_q_checksum_v9(p_pol)
    aud1 = audit_v9_archive_2stream(p_pol, cfg_pol)
    assert q_hash0 == q_hash1, "Frozen-q integer weights drifted during Polish!"
    assert aud0["two_stream_archive_mb"] == aud1["two_stream_archive_mb"], "Archive size drifted during Polish!"
    assert loss1 < loss0, f"Polish did not reduce loss: {loss0:.4f} -> {loss1:.4f}"
    print(
        f"[V9-T7] Stage 3 Frozen-q Brainfreeze Polish: q_hash LOCKED={q_hash0 == q_hash1} | "
        f"W_drift={aud1['two_stream_archive_mb'] - aud0['two_stream_archive_mb']:.3f} MB | "
        f"loss {loss0:.4f} -> {loss1:.4f} -> PASS",
        flush=True,
    )


def test_8_online_full_vocab_kd_and_move2c():
    cfg_stu = _tiny_cfg(d_model=128, n_layers=4)
    cfg_tea = _tiny_cfg(d_model=128, n_layers=4, d_mlp=384)
    tok, tgt, hf = _rand_inputs(2, 64, cfg_stu.vocab_size, seed=70)

    m_stu = SolomonV9ApexModel(cfg_stu)
    m_tea = SolomonV9ApexModel(cfg_tea)
    p_stu = m_stu.init(jax.random.PRNGKey(70), tok, hf, targets=tgt)["params"]
    p_tea = m_tea.init(jax.random.PRNGKey(71), tok, hf, return_logits=True)["params"]
    tea_hash0 = sum(float(jnp.sum(x * x)) for x in jax.tree_util.tree_leaves(p_tea))

    tx = build_v9_optimizer(p_stu, lr_adam=2e-3, use_muon=True)
    opt_st = tx.init(p_stu)

    tea_logits = jax.jit(lambda p: m_tea.apply({"params": p}, tok, hf, return_logits=True))(p_tea)
    assert tea_logits.shape == (2, 64, cfg_stu.vocab_size)

    def _kd_loss(ps):
        return m_stu.apply({"params": ps}, tok, hf, targets=tgt, teacher_logits=tea_logits, kd_alpha=0.5, kd_temp=1.0)

    @jax.jit
    def kd_step(ps, ost):
        lv, g = jax.value_and_grad(_kd_loss)(ps)
        upd, nost = tx.update(g, ost, ps)
        return jax.tree_util.tree_map(lambda a, b: a + b, ps, upd), nost, lv

    l0 = float(_kd_loss(p_stu))
    for _ in range(5):
        p_stu, opt_st, _ = kd_step(p_stu, opt_st)
    l1 = float(_kd_loss(p_stu))
    tea_hash1 = sum(float(jnp.sum(x * x)) for x in jax.tree_util.tree_leaves(p_tea))
    assert np.isfinite(l1) and l1 < l0, f"Online KD failed to improve: {l0:.4f} -> {l1:.4f}"
    assert tea_hash0 == tea_hash1, "Teacher weights modified!"

    # Also verify Move 2C Neural-RAM hook returns exact expected shapes!
    st0 = init_stream_state_v9(cfg_stu, 2)
    m2c_out = m_stu.apply({"params": p_stu}, tok, hf, stream_state=st0, return_state=True, return_move2c=True)
    logits_nn, h_head, h_fin, h_mid, mlp_acts, tok_w_q, lm_b, mix_aux, st1 = m2c_out
    assert logits_nn.shape == (2, 64, cfg_stu.vocab_size)
    assert h_fin.shape == (2, 64, cfg_stu.d_model)
    assert mlp_acts.shape == (2, 64, 2, cfg_stu.d_mlp)
    assert st1 is not None and len(st1) == cfg_stu.n_layers
    print(f"[V9-T8] Online Full-Vocab Exact-KL KD ({l0:.4f} -> {l1:.4f}, teacher frozen) + Move 2C Hook -> PASS", flush=True)


def main():
    print("=" * 92)
    print("SOLOMON-HYBRID v9 APEX — 8-PROOF CPU MATHEMATICAL VERIFICATION SUITE")
    print("=" * 92)
    test_1_presets_and_partitions()
    test_2_strict_causality_and_simplex()
    test_3_exact_streaming_parity()
    test_4_surgical_fastmuon_and_centered_norm_wd()
    test_5_outlier_clipping_w6_and_u8_relusq()
    test_6_clean_hadamard_basis_parity()
    test_7_stage3_frozen_q_polish()
    test_8_online_full_vocab_kd_and_move2c()
    print("=" * 92)
    print("ALL 8/8 SOLOMON-HYBRID v9 APEX PROOFS PASSED 100.00%!")
    print("=" * 92)


if __name__ == "__main__":
    main()
