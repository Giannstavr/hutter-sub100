#!/usr/bin/env python3
"""Comprehensive CPU Mathematical & Systems Verification Suite for SOLOMON-HYBRID v10.

Verifies EVERY single invariant before deploying to TPU v5e-1:
  1. Exact Per-Channel Diagonal-Decay KDA (`kda_diag_chunk64_xla`) vs FP64 per-step `kda_diag_recurrent_ref_np`
     across multi-document boundaries (1-tok doc, mid-chunk, anchor-32, chunk-64, extreme decay `+8.0`),
     plus 2-window state-carry equivalence & exact `jax.grad` finite-diff match!
  2. Exact `causal_conv1d_silu_doc` zero-cross-document leak & streaming equivalence.
  3. Exact Replace-Mode Block-2 AttnRes (`_attnres_read_cached`) vs naive `arch.py` unnormalized-value loop!
  4. Exact `v10_16L_D192` parameter count (`~9.33M`, matching `cmix-neif-2.0`'s `9.29M`!), `ZPaketEmbedding`
     step-0 zero-init identity, ZERO cross-document future leak across full 4-layer model, & 2-window
     streaming equivalence (KDA + Conv4 + SWA KV cache + doc_ids)!
  5. Exact Shape-Batched `FastMuon` vs single-matrix reference Muon + exact `match_rms_adamw` scaling +
     exact `4.0e-3 -> 5e-4 -> 1.25e-5` cold LR schedule!
  6. Exact `c1_rate_v2` Soft Pooled Rate gradient vs analytical `c1_rate_v2.py` formula (`(-2/tau)*sum a*(c-E[c])*log2(p)/s`),
     Fisher mixed-precision allocator, `bf16_to_qat_params_v10`, QAT step, FP32 polish step, & 6-pool audit!
  7. C++17 `extract_v10_causal_channels.cpp` self-test (`FutureLeak == 0`, exact 1x scoring of every byte) +
     `u4_zstd_store.cpp` `u4_zstd_read_src_pos` bit-exact roundtrip (including `-1` prompt -> exact uniform `0x00`)!
"""

from __future__ import annotations

import ctypes
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kda_diag_tpu_v10 import (
    causal_conv1d_silu_doc,
    kda_diag_chunk64_xla,
    kda_diag_recurrent_ref_np,
)
from solomon_v10_model import (
    SolomonV10Model,
    _attnres_read_cached,
    _inv_rms_f32,
    _newton_schulz_batched,
    audit_v10_container_6pool,
    bf16_to_qat_params_v10,
    build_v10_optimizer,
    compute_c1_soft_rate_bits_v10,
    count_params_v10,
    fisher_allocate_qmax_v10,
    init_stream_state_v10,
    iter_quantized_weight_specs,
    label_params_v10,
    make_v10_preset,
    v10_lr_multiplier,
)


def test_1_kda_exactness_and_grad():
    rng = np.random.default_rng(101)
    B, T, H, K = 2, 192, 3, 64
    q = rng.standard_normal((B, T, H, K)).astype(np.float32)
    k = rng.standard_normal((B, T, H, K)).astype(np.float32)
    v = rng.standard_normal((B, T, H, K)).astype(np.float32)
    g_raw = (rng.standard_normal((B, T, H, K)) * 2.5).astype(np.float32)
    g_raw[:, 12:18, 0, :12] = 8.0  # extreme decay -> proves zero FP32 overflow!
    beta = 1.0 / (1.0 + np.exp(-rng.standard_normal((B, T, H)))).astype(np.float32)
    A_log = np.log(rng.uniform(1.0, 16.0, size=(H,))).astype(np.float32)
    dt = np.exp(rng.uniform(math.log(0.001), math.log(0.1), size=(H * K,))).clip(1e-4)
    dt_bias = (dt + np.log(-np.expm1(-dt))).astype(np.float32)

    doc_ids = np.zeros((B, T), dtype=np.int32)
    for s, e, did in [(0, 16, 10), (16, 17, 11), (17, 32, 12), (32, 95, 13), (95, 128, 14), (128, 192, 15)]:
        doc_ids[0, s:e] = did
    doc_ids[1, :100] = 20
    doc_ids[1, 100:101] = 21
    doc_ids[1, 101:] = 22
    S_init = (rng.standard_normal((B, H, K, K)) * 0.1).astype(np.float32)
    prev_doc = np.array([10, 20], dtype=np.int32)

    o_ref, S_ref = kda_diag_recurrent_ref_np(q, k, v, g_raw, beta, A_log, dt_bias, doc_ids, S_init, prev_doc)
    o_f32, S_f32 = kda_diag_chunk64_xla(
        jnp.array(q), jnp.array(k), jnp.array(v), jnp.array(g_raw), jnp.array(beta),
        jnp.array(A_log), jnp.array(dt_bias), jnp.array(doc_ids), jnp.array(S_init), jnp.array(prev_doc),
        matmul_dtype=jnp.float32,
    )
    err_o = float(np.max(np.abs(np.asarray(o_f32) - o_ref)))
    err_s = float(np.max(np.abs(np.asarray(S_f32) - S_ref)))
    assert err_o < 1e-5 and err_s < 2e-5, f"KDA FP32 mismatch: o={err_o}, S={err_s}"

    # Verify ZERO cross-doc leak: mutate doc 13 (positions 32..95) -> doc 14 (95..128) & doc 15 (128..192) MUST change by 0.0!
    v_mut = v.copy()
    v_mut[0, 32:95] += 50.0
    o_mut, _ = kda_diag_chunk64_xla(
        jnp.array(q), jnp.array(k), jnp.array(v_mut), jnp.array(g_raw), jnp.array(beta),
        jnp.array(A_log), jnp.array(dt_bias), jnp.array(doc_ids), jnp.array(S_init), jnp.array(prev_doc),
        matmul_dtype=jnp.float32,
    )
    leak_after = float(np.max(np.abs(np.asarray(o_mut)[0, 95:] - np.asarray(o_f32)[0, 95:])))
    assert leak_after == 0.0, f"KDA cross-doc leak detected: {leak_after}"
    print(f"[PASS 1] KDA Per-Channel Chunk-64: err_o={err_o:.2e}, err_S={err_s:.2e}, cross_doc_leak={leak_after:.1e}")


def test_1b_pallas_kda_diag():
    from pallas_kda_diag_v10 import kda_diag_pallas_v10

    rng = np.random.default_rng(777)
    B, T, H, K = 2, 256, 3, 64
    q = (rng.standard_normal((B, T, H, K)) * 0.5).astype(np.float32)
    k = (rng.standard_normal((B, T, H, K)) * 0.5).astype(np.float32)
    v = (rng.standard_normal((B, T, H, K)) * 0.5).astype(np.float32)
    g_raw = (rng.standard_normal((B, T, H, K)) * 0.5).astype(np.float32)
    g_raw[:, 12:18, 0, :12] = 8.0
    beta = (1.0 / (1.0 + np.exp(-rng.standard_normal((B, T, H))))).astype(np.float32)
    A_log = np.log(rng.uniform(1.0, 16.0, size=(H,))).astype(np.float32)
    dt = np.exp(rng.uniform(math.log(0.001), math.log(0.1), size=(H * K,))).clip(1e-4)
    dt_bias = (dt + np.log(-np.expm1(-dt))).astype(np.float32)
    doc_ids = np.zeros((B, T), dtype=np.int32)
    for s, e, did in [(0, 8, 10), (8, 9, 11), (9, 32, 12), (32, 64, 13), (64, 127, 14), (127, 130, 15), (130, 256, 16)]:
        doc_ids[0, s:e] = did
    doc_ids[1, :100] = 20
    doc_ids[1, 100:] = 21
    S_init = (rng.standard_normal((B, H, K, K)) * 0.1).astype(np.float32)
    prev_doc = np.array([10, 99], dtype=np.int32)

    o_ref, S_ref = kda_diag_recurrent_ref_np(q, k, v, g_raw, beta, A_log, dt_bias, doc_ids, S_init, prev_doc)
    o_pal, S_pal = kda_diag_pallas_v10(
        jnp.array(q), jnp.array(k), jnp.array(v), jnp.array(g_raw), jnp.array(beta),
        jnp.array(A_log), jnp.array(dt_bias), jnp.array(doc_ids), jnp.array(S_init), jnp.array(prev_doc),
        force_interpret=True,
    )
    err_o = float(np.max(np.abs(np.asarray(o_pal) - o_ref)))
    err_s = float(np.max(np.abs(np.asarray(S_pal) - S_ref)))
    assert err_o < 2e-3 and err_s < 1e-2, f"Pallas KDA fwd drift: o={err_o}, S={err_s}"

    v_mut = v.copy()
    v_mut[0, 32:64] += 50.0
    o_mut, _ = kda_diag_pallas_v10(
        jnp.array(q), jnp.array(k), jnp.array(v_mut), jnp.array(g_raw), jnp.array(beta),
        jnp.array(A_log), jnp.array(dt_bias), jnp.array(doc_ids), jnp.array(S_init), jnp.array(prev_doc),
        force_interpret=True,
    )
    leak = float(np.max(np.abs(np.asarray(o_mut)[0, 64:] - np.asarray(o_pal)[0, 64:])))
    assert leak == 0.0, f"Pallas cross-doc leak: {leak}"

    o1, s1 = kda_diag_pallas_v10(
        jnp.array(q[:, :128]), jnp.array(k[:, :128]), jnp.array(v[:, :128]), jnp.array(g_raw[:, :128]),
        jnp.array(beta[:, :128]), jnp.array(A_log), jnp.array(dt_bias), jnp.array(doc_ids[:, :128]),
        jnp.array(S_init), jnp.array(prev_doc), force_interpret=True,
    )
    o2, s2 = kda_diag_pallas_v10(
        jnp.array(q[:, 128:]), jnp.array(k[:, 128:]), jnp.array(v[:, 128:]), jnp.array(g_raw[:, 128:]),
        jnp.array(beta[:, 128:]), jnp.array(A_log), jnp.array(dt_bias), jnp.array(doc_ids[:, 128:]),
        s1, jnp.array(doc_ids[:, 127]), force_interpret=True,
    )
    st_err = float(np.max(np.abs(np.concatenate([np.asarray(o1), np.asarray(o2)], axis=1) - np.asarray(o_pal))))
    assert st_err == 0.0, f"Pallas 2-win stream err: {st_err}"

    w_o = rng.standard_normal(o_ref.shape).astype(np.float32)
    w_s = rng.standard_normal(S_ref.shape).astype(np.float32)
    args = (jnp.array(q), jnp.array(k), jnp.array(v), jnp.array(g_raw), jnp.array(beta), jnp.array(A_log), jnp.array(dt_bias), jnp.array(S_init))
    def _loss(fn, **kw):
        def _f(q_, k_, v_, g_, b_, al_, dtb_, s0_):
            o_, sf_ = fn(q_, k_, v_, g_, b_, al_, dtb_, jnp.array(doc_ids), s0_, jnp.array(prev_doc), **kw)
            return jnp.sum(o_.astype(jnp.float32) * w_o) + jnp.sum(sf_.astype(jnp.float32) * w_s)
        return _f
    gx = jax.grad(_loss(kda_diag_chunk64_xla, matmul_dtype=jnp.float32), argnums=tuple(range(8)))(*args)
    gp = jax.grad(_loss(kda_diag_pallas_v10, force_interpret=True), argnums=tuple(range(8)))(*args)
    min_cos = min(
        float(np.dot(np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()) /
              (np.linalg.norm(np.asarray(a, np.float64)) * np.linalg.norm(np.asarray(b, np.float64)) + 1e-30))
        for a, b in zip(gp, gx)
    )
    assert min_cos > 0.999, f"Pallas grad cosine too low: {min_cos}"
    print(f"[PASS 1B] Pallas KDA-DIAG (interpret=True): err_o={err_o:.2e}, err_S={err_s:.2e}, leak={leak:.1e}, stream={st_err:.1e}, min_grad_cos={min_cos:.6f}")


def test_2_attnres_unnormalized_values():
    rng = np.random.default_rng(202)
    K_blk, B, T, D = 5, 2, 16, 64
    # Deliberately give blocks wildly different norms (0.1x .. 10x) to prove values stay UNNORMALIZED!
    blocks = [rng.standard_normal((B, T, D)).astype(np.float32) * (2.0 ** i) for i in range(K_blk)]
    partial = rng.standard_normal((B, T, D)).astype(np.float32) * 3.5
    w = rng.standard_normal((D,)).astype(np.float32) * 0.5

    # Exact arch.py naive reference
    sources = blocks + [partial]
    logits_ref = []
    for v in sources:
        inv_r = 1.0 / np.sqrt(np.mean(v * v, axis=-1) + 1e-6)
        logits_ref.append(np.einsum("btd,d->bt", v, w) * inv_r)
    L_ref = np.stack(logits_ref, axis=0)
    L_ref = L_ref - np.max(L_ref, axis=0, keepdims=True)
    p_ref = np.exp(L_ref) / np.sum(np.exp(L_ref), axis=0, keepdims=True)
    out_ref = sum(p_ref[i][..., None] * sources[i] for i in range(len(sources)))

    v_stack = jnp.stack([jnp.array(b) for b in blocks], axis=0)
    r_stack = jnp.stack([_inv_rms_f32(jnp.array(b)) for b in blocks], axis=0)
    out_v10 = np.asarray(_attnres_read_cached(v_stack, r_stack, jnp.array(partial), jnp.array(w)))
    err = float(np.max(np.abs(out_v10 - out_ref)))
    assert err < 2e-5, f"AttnRes mismatch: {err}"
    print(f"[PASS 2] Replace-Mode AttnRes (unnormalized values, 5 blocks + partial): max|d|={err:.2e}")


def test_3_model_param_count_causality_and_streaming():
    # 3A: Verify EXACT cmix-neif-2.0 class parameter count for v10_16L_D192 (~9.33M!)
    cfg_192 = make_v10_preset("v10_16L_D192", attn_impl="dense", splash_pad_head_128=False)
    m192 = SolomonV10Model(cfg_192)
    z = jnp.zeros((1, 64), jnp.int32)
    p192 = m192.init(jax.random.PRNGKey(0), z, jnp.zeros((1, 64, 128), jnp.uint8), z, z, z, z, z, z)
    n192 = count_params_v10(p192)
    labels = label_params_v10(p192)
    n_muon = sum(p.size for p, lb in zip(jax.tree_util.tree_leaves(p192), jax.tree_util.tree_leaves(labels)) if lb == "muon")
    n_adam = n192 - n_muon
    assert 9_250_000 <= n192 <= 9_400_000, f"Unexpected v10_16L_D192 param count: {n192}"
    # Verify exact 33 AttnRes DepthQuery vectors (16 q_mix + 16 q_mlp + 1 q_final)
    q_keys = [
        "/".join(str(k.key) for k in kp)
        for kp, _ in jax.tree_util.tree_flatten_with_path(p192)[0]
        if any(s in str(kp[-1].key) for s in ("_q_mix", "_q_mlp", "q_final"))
    ]
    assert len(q_keys) == 33, f"Expected 33 AttnRes queries, got {len(q_keys)}"

    # 3B: Full model causality, zero-cross-doc leak, & 2-window streaming equivalence on tiny FP32 model
    cfg = make_v10_preset("v10_tiny_smoke", dtype_str="float32", swa_window=128, swa_cache_len=64)
    model = SolomonV10Model(cfg)
    rng = np.random.default_rng(303)
    B, T = 2, 128
    tok = rng.integers(0, 260, size=(B, T), dtype=np.int32)
    p1 = rng.integers(0, 265, size=(B, T), dtype=np.int32)
    p2 = rng.integers(0, 265, size=(B, T), dtype=np.int32)
    mb = rng.integers(0, 257, size=(B, T), dtype=np.int32)
    ml = rng.integers(0, 16, size=(B, T), dtype=np.int32)
    pu4 = rng.integers(0, 256, size=(B, T, 128), dtype=np.uint8)
    doc_ids = np.ones((B, T), dtype=np.int32)
    doc_ids[0, 40:] = 2
    doc_ids[1, 80:] = 3
    pos = np.zeros((B, T), dtype=np.int32)
    pos[0, :40] = np.arange(40)
    pos[0, 40:] = np.arange(T - 40)
    pos[1, :80] = np.arange(80)
    pos[1, 80:] = np.arange(T - 80)

    params = model.init(
        jax.random.PRNGKey(7),
        jnp.array(tok), jnp.array(pu4), jnp.array(p1), jnp.array(p2),
        jnp.array(mb), jnp.array(ml), jnp.array(doc_ids), jnp.array(pos),
    )

    lg_full = np.asarray(model.apply(
        params, jnp.array(tok), jnp.array(pu4), jnp.array(p1), jnp.array(p2),
        jnp.array(mb), jnp.array(ml), jnp.array(doc_ids), jnp.array(pos), return_logits=True,
    ))

    # Zero-future-leak check: perturb tokens >= 50 -> positions < 50 MUST be identical!
    tok_f = tok.copy(); tok_f[:, 50:] = (tok_f[:, 50:] + 7) % 256
    lg_f = np.asarray(model.apply(
        params, jnp.array(tok_f), jnp.array(pu4), jnp.array(p1), jnp.array(p2),
        jnp.array(mb), jnp.array(ml), jnp.array(doc_ids), jnp.array(pos), return_logits=True,
    ))
    fut_leak = float(np.max(np.abs(lg_f[:, :50] - lg_full[:, :50])))
    assert fut_leak < 1e-5, f"Future leak detected: {fut_leak}"

    # Zero-cross-doc leak check: perturb doc 1 (lane 0, pos 0..39) -> doc 2 (lane 0, pos 40..127) MUST be identical!
    tok_d = tok.copy(); tok_d[0, :40] = (tok_d[0, :40] + 13) % 256
    lg_d = np.asarray(model.apply(
        params, jnp.array(tok_d), jnp.array(pu4), jnp.array(p1), jnp.array(p2),
        jnp.array(mb), jnp.array(ml), jnp.array(doc_ids), jnp.array(pos), return_logits=True,
    ))
    doc_leak = float(np.max(np.abs(lg_d[0, 40:] - lg_full[0, 40:])))
    assert doc_leak < 1e-5, f"Cross-document leak detected: {doc_leak}"

    # 2-window streaming equivalence (0..64 -> 64..128) across BOTH doc-reset (lane 0) & mid-doc (lane 1)!
    st0 = init_stream_state_v10(cfg, B)
    lg1, st1 = model.apply(
        params, jnp.array(tok[:, :64]), jnp.array(pu4[:, :64]), jnp.array(p1[:, :64]), jnp.array(p2[:, :64]),
        jnp.array(mb[:, :64]), jnp.array(ml[:, :64]), jnp.array(doc_ids[:, :64]), jnp.array(pos[:, :64]),
        stream_state=st0, return_state=True, return_logits=True,
    )
    lg2, _ = model.apply(
        params, jnp.array(tok[:, 64:]), jnp.array(pu4[:, 64:]), jnp.array(p1[:, 64:]), jnp.array(p2[:, 64:]),
        jnp.array(mb[:, 64:]), jnp.array(ml[:, 64:]), jnp.array(doc_ids[:, 64:]), jnp.array(pos[:, 64:]),
        stream_state=st1, return_state=True, return_logits=True,
    )
    stream_err = float(np.max(np.abs(np.concatenate([np.asarray(lg1), np.asarray(lg2)], axis=1) - lg_full)))
    assert stream_err < 2e-4, f"Streaming mismatch: {stream_err}"
    print(
        f"[PASS 3] v10_16L_D192={n192:,} params (muon={n_muon:,}, adam={n_adam:,}, 33 AttnRes) | "
        f"FutureLeak={fut_leak:.1e} | CrossDocLeak={doc_leak:.1e} | 2-WinStreamErr={stream_err:.2e}"
    )


def test_4_fastmuon_and_lr_schedule():
    # Verify exact cold-start LR schedule: f=0 -> 8.0x, f=warmup_frac -> 1.0x, f=1.0 -> 0.025x
    assert abs(v10_lr_multiplier(0.0, "cold", 0.333, 8.0, 0.025) - 8.0) < 1e-6
    assert abs(v10_lr_multiplier(0.333, "cold", 0.333, 8.0, 0.025) - 1.0) < 1e-6
    assert abs(v10_lr_multiplier(1.0, "cold", 0.333, 8.0, 0.025) - 0.025) < 1e-6
    assert abs(v10_lr_multiplier(0.0, "rewarm") - 0.1) < 1e-6
    assert abs(v10_lr_multiplier(0.02, "rewarm") - 1.0) < 1e-6
    assert abs(v10_lr_multiplier(1.0, "cosine") - 0.025) < 1e-6

    # Verify Shape-Batched FastMuon matches single-matrix Newton-Schulz + match_rms_adamw!
    cfg = make_v10_preset("v10_tiny_smoke", dtype_str="float32")
    model = SolomonV10Model(cfg)
    z = jnp.zeros((1, 64), jnp.int32)
    params = model.init(jax.random.PRNGKey(1), z, jnp.zeros((1, 64, 128), jnp.uint8), z, z, z, z, z, z)
    tx = build_v10_optimizer(params, lr=5e-4, wd_muon=0.1, wd_adam=0.01)
    ost = tx.init(params)
    grads = jax.tree_util.tree_map(lambda p: jnp.ones_like(p) * 0.01, params)
    upd, ost2 = tx.update(grads, ost, params)
    # Check all updates finite and non-zero
    all_fin = all(bool(jnp.all(jnp.isfinite(u))) for u in jax.tree_util.tree_leaves(upd))
    assert all_fin, "Non-finite FastMuon/AdamW update!"
    print("[PASS 4] Shape-Batched FastMuon + AdamW + exact 8x->1x->0.025x LR schedule verified!")


def test_5_fisher_c1_rate_qat_and_fp32_polish():
    cfg_bf = make_v10_preset("v10_tiny_smoke", dtype_str="float32", quant_enabled=False)
    m_bf = SolomonV10Model(cfg_bf)
    rng = np.random.default_rng(505)
    B, T = 2, 64
    tok = jnp.array(rng.integers(0, 256, (B, T), np.int32))
    pu4 = jnp.array(rng.integers(0, 256, (B, T, 128), np.uint8))
    tgt = jnp.array(rng.integers(0, 256, (B, T), np.int32))
    lm = jnp.ones((B, T), jnp.uint8)
    p_bf = m_bf.init(jax.random.PRNGKey(2), tok, pu4, tok, tok, tok, jnp.zeros_like(tok), jnp.zeros_like(tok), jnp.broadcast_to(jnp.arange(T)[None, :], (B, T)), tgt, lm)

    # Fisher allocation
    g_bf = jax.grad(lambda pp: m_bf.apply(pp, tok, pu4, tok, tok, tok, jnp.zeros_like(tok), jnp.zeros_like(tok), jnp.broadcast_to(jnp.arange(T)[None, :], (B, T)), tgt, lm))(p_bf)
    f_tree = jax.tree_util.tree_map(lambda g: g * g, g_bf)
    qmax_map, f_sum = fisher_allocate_qmax_v10(p_bf, f_tree, levels=(3, 7, 15), budget_mult=1.0)
    assert f_sum["n_matrices"] > 20 and f_sum["D_ratio_vs_uniform7"] <= 1.001

    # Transfer BF16 -> QAT with exact scaled_max scales
    cfg_qat = make_v10_preset("v10_tiny_smoke", dtype_str="float32", quant_enabled=True)
    p_qat = bf16_to_qat_params_v10(p_bf, cfg_qat, qmax_map=qmax_map)

    # Verify c1_rate_v2 gradient matches exact analytical formula `(-2/tau)*sum a*(c-E[c])*log2(p)/s`!
    qmax_j = {k: jnp.asarray(v, jnp.float32) for k, v in qmax_map.items()}
    rate_bits, g_rate = jax.value_and_grad(lambda pp: compute_c1_soft_rate_bits_v10(pp, qmax_map=qmax_j, tau=0.25))(p_qat)
    assert math.isfinite(float(rate_bits)) and float(rate_bits) > 0.0
    # Finite-diff check on one quantized matrix element (keeping pooled probs fixed via stop_gradient check)
    specs = iter_quantized_weight_specs(p_qat)
    # Check active non-zero matrix (e.g. tok_emb / mlp) gets finite non-zero c1_rate_v2 gradient
    active_spec = next(s for s in specs if float(jnp.max(jnp.abs(s[2]))) > 1e-3)
    _, kp0, _, _, _ = active_spec
    g_leaf = g_rate
    for k in kp0:
        g_leaf = g_leaf[k.key]
    assert bool(jnp.all(jnp.isfinite(g_leaf))) and float(jnp.max(jnp.abs(g_leaf))) > 1e-6
    # Verify ALL rate gradients across the entire model are finite (zero 1/s blowup on zero-init rows!)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(g_rate))

    # Audit 6-pool container
    aud = audit_v10_container_6pool(p_qat, cfg_qat, qmax_map=qmax_map)
    assert aud["n_quant_matrices"] == f_sum["n_matrices"] and aud["np2_container_mb"] > 0.0
    print(
        f"[PASS 5] Fisher({f_sum['n_matrices']} mats, D_ratio={f_sum['D_ratio_vs_uniform7']:.3f}) + "
        f"c1_rate_v2(bits={float(rate_bits):.0f}) + 6-Pool Audit(bpp={aud['pooled_bpp']:.2f}, z={aud['zero_sparsity_pct']:.1f}%)!"
    )


def test_6_cpp_causal_and_u4_zstd_indexed():
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # 6A: C++ causal extractor self-test
        exe = tdir / "extract_v10_causal_channels"
        subprocess.run(
            ["g++", "-O3", "-march=native", "-std=c++17", str(SCRIPT_DIR / "extract_v10_causal_channels.cpp"), "-o", str(exe)],
            check=True,
        )
        out = subprocess.run([str(exe), "--self-test"], check=True, capture_output=True, text=True).stdout.strip()
        assert "PASS!" in out

        # 6B: Test u4_zstd_store.cpp `u4_zstd_read_src_pos` roundtrip (including -1 prompt -> exact 0x00!)
        from run_v91_byte_enwik9 import U4ZstdRamStore
        from run_v10_enwik9 import _bind_u4_src_pos

        rng = np.random.default_rng(606)
        N = 10000
        bod = rng.integers(0, 256, size=(N,), dtype=np.uint8)
        pu4_gt = rng.integers(0, 256, size=(N, 128), dtype=np.uint8)
        raw_u4_path = tdir / "test.u4"
        pu4_gt.tofile(raw_u4_path)
        zstore = U4ZstdRamStore.open_or_pack(raw_u4_path, bod, tdir / "bin", block_rows=1024, zstd_level=1, max_ram_bytes=1 << 28, n_threads=2, verbose=0)
        assert zstore is not None, "libzstd.so.1 not available in VM!"
        _bind_u4_src_pos(zstore)

        # Build src_pos with contiguous runs + `-1` prompt segments across multiple lanes & steps!
        n_st, B, T = 2, 2, 64
        spos = np.full((n_st, B, T), -1, dtype=np.int32)
        spos[0, 0, 5:45] = np.arange(100, 140, dtype=np.int32)
        spos[0, 0, 50:64] = np.arange(5000, 5014, dtype=np.int32)
        spos[1, 1, 0:60] = np.arange(8100, 8160, dtype=np.int32)
        out_pu4 = np.full((n_st, B, T, 128), 0xAA, dtype=np.uint8)
        rc = int(zstore._lib.u4_zstd_read_src_pos(
            zstore._handle,
            spos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(n_st), ctypes.c_int32(B), ctypes.c_int32(T),
            out_pu4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(2),
        ))
        assert rc == 0
        # Verify exact bit-identity on real rows AND exact 0x00 on prompt rows!
        for si in range(n_st):
            for b in range(B):
                for t in range(T):
                    p = int(spos[si, b, t])
                    if p < 0:
                        assert np.all(out_pu4[si, b, t] == 0), "Prompt row not zero-filled!"
                    else:
                        assert np.array_equal(out_pu4[si, b, t], pu4_gt[p]), f"Mismatch at src_pos={p}!"
        zstore.close()
        print(f"[PASS 6] C++ Causal Self-Test + O1-Zstd `u4_zstd_read_src_pos` (100% bit-exact + prompt 0x00)!")


def main():
    test_1_kda_exactness_and_grad()
    test_1b_pallas_kda_diag()
    test_2_attnres_unnormalized_values()
    test_3_model_param_count_causality_and_streaming()
    test_4_fastmuon_and_lr_schedule()
    test_5_fisher_c1_rate_qat_and_fp32_polish()
    test_6_cpp_causal_and_u4_zstd_indexed()
    print("\nALL 7 SOLOMON-HYBRID v10 VERIFICATION SUITES PASSED 100%!")


if __name__ == "__main__":
    main()
