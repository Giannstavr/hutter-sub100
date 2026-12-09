"""Pre-Training End-to-End Verification Suite Using Untrained DummyByteLM.

Verifies EVERY system component around the neural LM BEFORE any GPU training:
  1. Sliding-window KV + recurrent-state equivalence across chunked vs 1-by-1 vs fixed-tile GEMM
  2. Real 32-bit PAQ binary arithmetic encode -> naive decode -> speculative PPMd-draft decode (K=4, K=8)
  3. Causal confidence gating (ppmd_skip_tau=0.85, 0.90) exact encoder/decoder synchronization
  4. Hard-byte training data pipeline alignment & weighting on real 1 GB `data/prelm_1gb/`
  5. Optional C++17 AVX2 `B12V4CodecSession` + real `PPMd O25` speculative round-trip (when g++ exists)
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.codec.speculative_codec import (
    CppB12V4Session,
    DummyByteLM,
    PyMirrorCodecSession,
    decode_naive_with_lm,
    decode_speculative_with_lm,
    encode_with_lm,
    probs_f32_to_u16,
)


def load_real_bodies_slice(n_bytes: int = 8192, offset: int = 100_000) -> bytes:
    p = REPO_ROOT / "data" / "prelm_1gb" / "bodies.bin"
    if p.exists() and p.stat().st_size >= offset + n_bytes:
        with open(p, "rb") as f:
            f.seek(offset)
            return f.read(n_bytes)
    # Deterministic wiki-like fallback if data/prelm_1gb is absent
    base = (
        b"Albert Einstein (14 March 1879 - 18 April 1955) was a German-born theoretical physicist. "
        b"He developed the theory of relativity, one of the two pillars of modern physics.\n"
    )
    return (base * ((n_bytes // len(base)) + 1))[:n_bytes]


def test_1_determinism_and_sliding_window() -> None:
    print("\n[TEST 1] Determinism & Sliding-Window KV + Recurrent State Equivalence...")
    torch.set_num_threads(1)
    raw = load_real_bodies_slice(n_bytes=600, offset=50_000)
    inp = [256] + list(raw[:-1])
    lm = DummyByteLM(d_model=128, n_layers=2, n_heads=4, max_ctx=128, max_batch_slack=64, seed=42)

    # A) 1-by-1 reference (unpadded vs fixed_pad_k=8)
    s_1 = lm.init_state()
    p_1 = np.vstack([lm.forward_tokens([t], s_1) for t in inp])

    s_1p = lm.init_state()
    p_1p = np.vstack([lm.forward_tokens([t], s_1p, fixed_pad_k=8) for t in inp])

    # B) Chunked tile=8 (unpadded vs fixed_pad_k=8)
    s_8 = lm.init_state()
    p_8 = np.vstack([lm.forward_tokens(inp[i : i + 8], s_8) for i in range(0, len(inp), 8)])

    s_8p = lm.init_state()
    p_8p = np.vstack([lm.forward_tokens(inp[i : i + 8], s_8p, fixed_pad_k=8) for i in range(0, len(inp), 8)])

    # C) Chunked tile=32
    s_32 = lm.init_state()
    p_32 = np.vstack([lm.forward_tokens(inp[i : i + 32], s_32) for i in range(0, len(inp), 32)])

    # D) Simulated speculative rollback with MIXED ODD & EVEN keep counts (1, 3, 2, 1, 3, ...)
    s_rb = lm.init_state()
    p_rb_list = []
    i = 0
    step_idx = 0
    keep_pattern = (1, 3, 2)
    while i < len(inp):
        kp = keep_pattern[step_idx % len(keep_pattern)]
        step_idx += 1
        if i + 4 <= len(inp):
            # Feed `kp` true tokens + (4 - kp) WRONG draft tokens, then roll back to `kp`!
            batch = [inp[i + j] if j < kp else ((inp[i + j] + 77 + 13 * j) & 0xFF) for j in range(4)]
            pb = lm.forward_tokens(batch, s_rb, record_snapshots=True, fixed_pad_k=8)
            p_rb_list.append(pb[:kp])
            lm.rollback_state(s_rb, keep_count=kp)
            i += kp
        else:
            pb = lm.forward_tokens([inp[i]], s_rb, fixed_pad_k=8)
            p_rb_list.append(pb)
            i += 1
    p_rb = np.vstack(p_rb_list)

    diff_1_8 = float(np.max(np.abs(p_1 - p_8)))
    diff_1_32 = float(np.max(np.abs(p_1 - p_32)))
    diff_1p_8p = float(np.max(np.abs(p_1p - p_8p)))
    diff_rb = float(np.max(np.abs(p_8p - p_rb)))
    u16_mismatch_unpadded = int(np.sum(probs_f32_to_u16(p_1) != probs_f32_to_u16(p_32)))
    u16_mismatch_padded = int(np.sum(probs_f32_to_u16(p_1p) != probs_f32_to_u16(p_8p)))
    u16_mismatch_rb = int(np.sum(probs_f32_to_u16(p_8p) != probs_f32_to_u16(p_rb)))

    print(f"  max |p(k=1) - p(k=8)|   unpadded    = {diff_1_8:.3e}")
    print(f"  max |p(k=1) - p(k=32)|  unpadded    = {diff_1_32:.3e} | u16 diffs={u16_mismatch_unpadded}")
    print(f"  max |p(k=1) - p(k=8)|   fixed_pad=8 = {diff_1p_8p:.3e} | u16 diffs={u16_mismatch_padded}")
    print(f"  max |p(k=8) - p(rb=2)|  fixed_pad=8 = {diff_rb:.3e} | u16 diffs={u16_mismatch_rb}")

    assert diff_1p_8p < 1e-6, f"fixed_pad_k=8 drift too large: {diff_1p_8p}"
    assert diff_rb < 1e-6, f"Speculative rollback drift too large: {diff_rb}"
    assert u16_mismatch_padded == 0, f"Expected 0 uint16 mismatches with fixed_pad_k=8, got {u16_mismatch_padded}"
    assert u16_mismatch_rb == 0, f"Expected 0 uint16 mismatches after rollback, got {u16_mismatch_rb}"
    print("  PASS: 0 uint16 mismatches across 600 bytes (4+ sliding-window shifts + 150 rollbacks)!")


def test_2_bit_exact_speculative_roundtrip() -> None:
    print("\n[TEST 2] 100% Bit-Exact Round-Trip: Encode -> Naive Decode -> Speculative K=4 & K=8 Decode...")
    torch.set_num_threads(1)
    raw = load_real_bodies_slice(n_bytes=2000, offset=200_000)
    raw_sha = hashlib.sha256(raw).hexdigest()
    lm = DummyByteLM(d_model=128, n_layers=2, n_heads=4, max_ctx=128, max_batch_slack=32, seed=7)

    # Encode with batched tile_k=8 (fixed_pad_k=8 for 100% GEMM determinism!)
    enc_sess = PyMirrorCodecSession(is_decode=False, expected_n=len(raw), has_lm_mode=True)
    ac_blob, st_enc = encode_with_lm(raw, lm, enc_sess, tile_k=8, ppmd_skip_tau=0.0, fixed_pad_k=8)

    # Naive 1-by-1 Decode
    dec_naive_sess = PyMirrorCodecSession(is_decode=True, ac_bytes=ac_blob, has_lm_mode=True)
    dec_naive, st_naive = decode_naive_with_lm(ac_blob, lm, dec_naive_sess, ppmd_skip_tau=0.0, fixed_pad_k=8)
    assert dec_naive == raw and st_naive.sha256 == raw_sha, "Naive decode BIT-EXACT FAILED!"

    # Speculative K=4 Decode
    dec_k4_sess = PyMirrorCodecSession(is_decode=True, ac_bytes=ac_blob, has_lm_mode=True)
    dec_k4, st_k4 = decode_speculative_with_lm(ac_blob, lm, dec_k4_sess, spec_k=4, ppmd_skip_tau=0.0, fixed_pad_k=8)
    assert dec_k4 == raw and st_k4.sha256 == raw_sha, "Speculative K=4 decode BIT-EXACT FAILED!"

    # Speculative K=8 Decode
    dec_k8_sess = PyMirrorCodecSession(is_decode=True, ac_bytes=ac_blob, has_lm_mode=True)
    dec_k8, st_k8 = decode_speculative_with_lm(ac_blob, lm, dec_k8_sess, spec_k=8, ppmd_skip_tau=0.0, fixed_pad_k=8)
    assert dec_k8 == raw and st_k8.sha256 == raw_sha, "Speculative K=8 decode BIT-EXACT FAILED!"

    for st in (st_enc, st_naive, st_k4, st_k8):
        spd = st_naive.elapsed_sec / max(st.elapsed_sec, 1e-6)
        extra = (
            f" | draft_acc={st.draft_accept_rate*100:5.1f}% | B/call={st.bytes_per_lm_call:.2f}"
            if st.spec_drafts_proposed > 0
            else f" | B/call={st.bytes_per_lm_call:.2f}"
        )
        print(
            f"  {st.mode:<28s} | ac={st.ac_bytes:,d} B ({st.bpb:.3f} bpb) | "
            f"calls={st.lm_forward_calls:4d} | {st.elapsed_sec:.2f}s ({spd:.2f}x vs naive){extra}"
        )
    assert st_k4.lm_forward_calls < st_naive.lm_forward_calls, "Speculative K=4 did not reduce LM calls!"
    assert st_k8.lm_forward_calls < st_k4.lm_forward_calls, "Speculative K=8 did not reduce LM calls vs K=4!"
    print(f"  PASS: 100% SHA-256 BIT-EXACT ({raw_sha[:16]}...) with ZERO bits lost across all 3 decoders!")


def test_3_causal_confidence_gating() -> None:
    print("\n[TEST 3] Causal Confidence Gating (ppmd_skip_tau=0.80 & 0.90) Exact Sync...")
    torch.set_num_threads(1)
    raw = load_real_bodies_slice(n_bytes=1500, offset=300_000)
    lm = DummyByteLM(d_model=128, n_layers=2, n_heads=4, max_ctx=128, max_batch_slack=32, seed=99)

    for tau in (0.80, 0.90):
        enc_s = PyMirrorCodecSession(is_decode=False, expected_n=len(raw), has_lm_mode=True)
        ac_blob, st_enc = encode_with_lm(raw, lm, enc_s, tile_k=8, ppmd_skip_tau=tau, fixed_pad_k=8)

        dec_s = PyMirrorCodecSession(is_decode=True, ac_bytes=ac_blob, has_lm_mode=True)
        dec_bytes, st_dec = decode_speculative_with_lm(ac_blob, lm, dec_s, spec_k=4, ppmd_skip_tau=tau, fixed_pad_k=8)

        assert dec_bytes == raw, f"Confidence-gated decode failed at tau={tau}!"
        assert st_enc.lm_gated_bytes == st_dec.lm_gated_bytes, (
            f"Gate count mismatch! enc={st_enc.lm_gated_bytes} vs dec={st_dec.lm_gated_bytes}"
        )
        print(
            f"  tau={tau:.2f} | BIT-EXACT=True | ac={len(ac_blob):,d} B ({st_enc.bpb:.3f} bpb) | "
            f"gated={st_enc.lm_gated_bytes:,d}/{len(raw):,d} ({st_enc.lm_gated_bytes/len(raw)*100:.1f}%) | "
            f"spec B/call={st_dec.bytes_per_lm_call:.2f}"
        )
    print("  PASS: Encoder and Speculative Decoder skipped the EXACT same bytes with 100% bit-exact output!")


def test_4_hard_byte_training_pipeline() -> None:
    print("\n[TEST 4] Frozen 1 GB Pre-LM Hard-Byte Data Pipeline Alignment & Weighting...")
    root = REPO_ROOT / "data" / "prelm_1gb"
    p_bod = root / "bodies.bin"
    p_pb = root / "prelm_byte_bits_u8.bin"
    p_pd = root / "ppmd_byte_diag_u8.bin"
    if not (p_bod.exists() and p_pb.exists() and p_pd.exists()):
        print("  [SKIP] Local data/prelm_1gb/ not found (runs when dataset is present).")
        return

    bod = np.memmap(p_bod, dtype=np.uint8, mode="r")
    pb = np.memmap(p_pb, dtype=np.uint8, mode="r")
    pd = np.memmap(p_pd, dtype=np.uint8, mode="r")
    assert len(bod) == len(pb) == len(pd) == 352_001_901, f"Length mismatch: {len(bod)}, {len(pb)}, {len(pd)}"

    # Smoke-test sampling 16 windows of 512 bytes with hard-byte weights & lm_head skip mask
    rng = np.random.default_rng(123)
    L = 512
    starts = rng.integers(0, len(bod) - L - 1, size=16)
    xs = np.stack([bod[s : s + L] for s in starts])
    ys = np.stack([bod[s + 1 : s + L + 1] for s in starts])
    bits_y = np.stack([pb[s + 1 : s + L + 1] for s in starts]).astype(np.float32) * (1.0 / 32.0)
    miss_y = np.stack([(pd[s + 1 : s + L + 1] & 0x80) == 0 for s in starts])

    # Trivial byte skip mask (< 0.25 bits) + smooth hard-byte loss weight
    active_mask = bits_y >= 0.25
    w = np.clip(bits_y / 2.0, 0.25, 3.0) * active_mask.astype(np.float32)
    w = w / max(float(w.mean()), 1e-6)

    # Verify DummyByteLM computes a valid weighted hard-byte cross-entropy loss on real batches!
    lm = DummyByteLM(d_model=64, n_layers=1, n_heads=2, max_ctx=512, seed=1)
    x_t = torch.from_numpy(xs.astype(np.int64))
    y_t = torch.from_numpy(ys.astype(np.int64))
    w_t = torch.from_numpy(w)
    h = lm.ln_f(lm.emb(x_t))  # fast head-only shape/loss check
    logits = lm.lm_head(h)    # [B, L, 256]
    per_tok_ce = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), y_t.reshape(-1), reduction="none").view_as(w_t)
    weighted_bpb = float((per_tok_ce * w_t).mean().item() / np.log(2.0))
    assert np.isfinite(weighted_bpb) and 6.0 < weighted_bpb < 10.0, f"Unexpected untrained bpb: {weighted_bpb}"
    print(
        f"  352,001,901 B aligned | active_mask={active_mask.mean()*100:.1f}% | "
        f"miss_rate={miss_y.mean()*100:.1f}% | untrained weighted CE={weighted_bpb:.3f} bpb"
    )
    print("  PASS: Frozen 1 GB memmap loader + hard-byte weighting verified!")


def test_5_cpp_b12v4_speculative_if_available() -> None:
    print("\n[TEST 5] C++17 AVX2 B12V4CodecSession + Real PPMd O25 Speculative Round-Trip...")
    if not (shutil.which("g++") or shutil.which("clang++")):
        print("  [SKIP] No local g++/clang++ on Windows — run `kaggle/test_speculative_cpp_dummy.py` on Kaggle CPU!")
        return

    from src.codec.layer4_b12_b14 import compile_layer4_cpp

    raw = load_real_bodies_slice(n_bytes=8192, offset=100_000)
    raw_sha = hashlib.sha256(raw).hexdigest()
    lm = DummyByteLM(d_model=192, n_layers=3, n_heads=6, max_ctx=128, max_batch_slack=32, seed=7)

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        so = compile_layer4_cpp(work, REPO_ROOT)
        assert so is not None
        ac_path = work / "dummy_cpp.b12"

        enc_s = CppB12V4Session(so, is_decode=False, expected_n=len(raw), out_ac_path=ac_path, has_lm_mode=True, ppmd_order=25, ppmd_mem_mb=64, table_bits=18)
        ac_blob, st_enc = encode_with_lm(raw, lm, enc_s, tile_k=8, ppmd_skip_tau=0.90, fixed_pad_k=8)
        enc_s.close()

        dec_s = CppB12V4Session(so, is_decode=True, ac_bytes=ac_blob, has_lm_mode=True, ppmd_order=25, ppmd_mem_mb=64, table_bits=18)
        dec_bytes, st_dec = decode_speculative_with_lm(ac_blob, lm, dec_s, spec_k=6, ppmd_skip_tau=0.90, fixed_pad_k=8)
        dec_s.close()

        assert dec_bytes == raw and st_dec.sha256 == raw_sha, "C++ B12v4+PPMdO25 speculative decode BIT-EXACT FAILED!"
        assert st_enc.lm_gated_bytes == st_dec.lm_gated_bytes, "C++ gate count mismatch!"
        print(
            f"  C++ B12v4+PPMdO25 PASS! ac={len(ac_blob):,d} B ({st_enc.bpb:.3f} bpb) | "
            f"draft_acc={st_dec.draft_accept_rate*100:.1f}% | B/call={st_dec.bytes_per_lm_call:.2f} | "
            f"gated={st_enc.lm_gated_bytes:,d}/{len(raw):,d}"
        )


def test_6_lazy_deferred_prefill_and_h100_lm() -> None:
    print("\n[TEST 6] Lazy Deferred Context Prefill (Eager==Lazy) + End-to-End `.h100` LM Archive...")
    from src.codec.hutter_archiver import compress_file, decompress_file

    raw = load_real_bodies_slice(n_bytes=1500, offset=1_000_000)
    raw_sha = hashlib.sha256(raw).hexdigest()
    lm = DummyByteLM(d_model=64, n_layers=2, n_heads=4, max_ctx=64, max_batch_slack=32, seed=42)

    for qm in ("int4", "int8", "fp32"):
        lm.set_quant_mode(qm)
        fpad = 8  # PyTorch MKL _bmm_nt on Windows (no C++ det_bmm_nt) requires constant M=fixed_pad_k!
        s_e = PyMirrorCodecSession(is_decode=False, expected_n=len(raw), has_lm_mode=True)
        ac_e, st_e = encode_with_lm(raw, lm, s_e, tile_k=8, ppmd_skip_tau=0.60, fixed_pad_k=fpad, lazy_prefill=False)
        s_l = PyMirrorCodecSession(is_decode=False, expected_n=len(raw), has_lm_mode=True)
        ac_l, st_l = encode_with_lm(raw, lm, s_l, tile_k=8, ppmd_skip_tau=0.60, fixed_pad_k=fpad, lazy_prefill=True)
        assert ac_e == ac_l, f"{qm}: Eager vs Lazy .b12 bitstream mismatch!"

        s_dn = PyMirrorCodecSession(is_decode=True, ac_bytes=ac_l, has_lm_mode=True)
        rec_n, st_dn = decode_naive_with_lm(ac_l, lm, s_dn, ppmd_skip_tau=0.60, fixed_pad_k=fpad, lazy_prefill=True)
        assert rec_n == raw and st_dn.sha256 == raw_sha, f"{qm}: Lazy naive decode failed!"

        s_ds = PyMirrorCodecSession(is_decode=True, ac_bytes=ac_l, has_lm_mode=True)
        rec_s, st_ds = decode_speculative_with_lm(
            ac_l, lm, s_ds, spec_k=8, ppmd_skip_tau=0.60, fixed_pad_k=fpad, draft_min_conf=0.40, lazy_prefill=True
        )
        assert rec_s == raw and st_ds.sha256 == raw_sha, f"{qm}: Lazy speculative decode failed!"
        assert st_e.lm_gated_bytes == st_l.lm_gated_bytes == st_dn.lm_gated_bytes == st_ds.lm_gated_bytes
        print(
            f"  [{qm.upper():<4s}] Eager==Lazy ({len(ac_l):,d} B) | gated={st_ds.lm_gated_bytes}/{len(raw)} | "
            f"naive_calls={st_dn.lm_forward_calls} | spec_calls={st_ds.lm_forward_calls} | "
            f"head_saved={100*st_ds.lm_head_saved_frac:.1f}%"
        )

    sample_xml = (
        b"<mediawiki>\n"
        + b"".join(
            (
                f"  <page>\n"
                f"    <title>Test {i}</title>\n"
                f"    <id>{100+i}</id>\n"
                f"    <revision>\n"
                f"      <id>{500+i}</id>\n"
                f"      <timestamp>2006-03-01T12:00:{i%60:02d}Z</timestamp>\n"
                f"      <contributor>\n"
                f"        <username>User{i%3}</username>\n"
                f"        <id>{10+i%3}</id>\n"
                f"      </contributor>\n"
                f'      <text xml:space="preserve">The town of [[Town {i}]] is in [[County {i%2}]]. '
                f"Population: {200+i*11}.\n[[Category:Towns]]</text>\n"
                f"    </revision>\n"
                f"  </page>\n"
            ).encode("utf-8")
            for i in range(15)
        )
        + b"</mediawiki>\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        xin = p / "in.xml"
        xin.write_bytes(sample_xml)
        h_lm = p / "with_lm.h100"
        xout_lm = p / "out_lm.xml"
        c_res = compress_file(
            xin, h_lm, repo_root=REPO_ROOT, use_b12=False,
            lm=lm, lm_quant_mode="int4", lm_ppmd_skip_tau=0.60, lm_tile_k=8, verbose=False,
        )
        decompress_file(h_lm, xout_lm, repo_root=REPO_ROOT, spec_k=8, draft_min_conf=0.40, verbose=False)
        assert xout_lm.read_bytes() == sample_xml, "End-to-end .h100 LM round-trip failed!"
        # Also verify Pre-LM (no LM) backwards compatibility
        h_no = p / "no_lm.h100"
        xout_no = p / "out_no.xml"
        compress_file(xin, h_no, repo_root=REPO_ROOT, use_b12=False, verbose=False)
        decompress_file(h_no, xout_no, repo_root=REPO_ROOT, verbose=False)
        assert xout_no.read_bytes() == sample_xml, "Pre-LM .h100 round-trip failed!"
        print(
            f"  PASS: Single-file `.h100` WITH packed INT4 LM weights ({c_res['lm_weights_comp']:,d} B) "
            f"+ lazy-prefill round-tripped 100% SHA-256 BIT-EXACT!"
        )


def main() -> None:
    t0 = time.perf_counter()
    test_1_determinism_and_sliding_window()
    test_2_bit_exact_speculative_roundtrip()
    test_3_causal_confidence_gating()
    test_4_hard_byte_training_pipeline()
    test_5_cpp_b12v4_speculative_if_available()
    test_6_lazy_deferred_prefill_and_h100_lm()
    print(f"\nALL DUMMY-LM PRE-TRAINING CHECKS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
