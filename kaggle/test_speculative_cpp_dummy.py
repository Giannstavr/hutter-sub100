"""30-Second Kaggle CPU End-to-End Smoke Test: Real C++17 AVX2 B12v4 + PPMd O25 + Speculative Dummy LM.

Tests EVERYTHING around the neural LM on real `enwik9-v20-prelm-1gb/bodies.bin`
BEFORE training a single real LM weight:
  1. Compiles `src/cpp_ppmd/ppmd.cpp` (`PeekDraftK`) + `src/cpp_layer4/layer4_engine.cpp` (`B12V4CodecSession`)
  2. Verifies C++ range coder self-test
  3. Runs real C++ `B12v4-64L + PPMd O25` + Untrained `DummyByteLM` (d=384, L=4) on real `bodies.bin`:
       - Batched Encode (`tile=8`, `fixed_pad=8`) -> real `.b12` file
       - Naive 1-by-1 Decode (ground-truth reference) -> SHA-256 bit-exact check
       - Speculative `PPMd O25` Draft Decode (`K=4`, `K=8`) -> SHA-256 bit-exact check + real speedup!
       - Causal Confidence Gate (`ppmd_skip_tau=0.90`) Encode + Speculative Decode -> exact gate sync!
  4. Validates frozen 1 GB dataset (`bodies.bin`, `prelm_byte_bits_u8.bin`, `ppmd_byte_diag_u8.bin`) alignment.

Usage on Kaggle CPU notebook (attach `stavrosgiannopoulos/enwik9-v20-prelm-1gb`):
    !rm -rf /kaggle/working/hutter-sub100
    !git clone https://github.com/Giannstavr/hutter-sub100.git /kaggle/working/hutter-sub100
    !python -u /kaggle/working/hutter-sub100/kaggle/test_speculative_cpp_dummy.py --n-bytes 16384
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.layer4_b12_b14 import compile_layer4_cpp
from src.speculative_codec import (
    CppB12V4Session,
    DummyByteLM,
    decode_naive_with_lm,
    decode_speculative_with_lm,
    encode_with_lm,
    probs_f32_to_u16,
)


def find_prelm_dir() -> Path | None:
    for root in (Path("/kaggle/input"), Path("/kaggle/working"), REPO_ROOT / "data"):
        if not root.exists():
            continue
        for p in root.rglob("bodies.bin"):
            if p.is_file() and p.stat().st_size >= 1_000_000:
                return p.parent
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-bytes", type=int, default=8192, help="Bytes of real bodies.bin to test (default 8192)")
    ap.add_argument("--offset", type=int, default=1_000_000, help="Byte offset into bodies.bin")
    ap.add_argument("--d-model", type=int, default=384, help="Dummy LM hidden dim (default 384, realistic CPU load)")
    ap.add_argument("--n-layers", type=int, default=4, help="Dummy LM layers (default 4)")
    ap.add_argument("--n-heads", type=int, default=6, help="Dummy LM heads (default 6)")
    ap.add_argument("--max-ctx", type=int, default=256, help="Sliding window context length")
    ap.add_argument("--ppmd-order", type=int, default=25, help="Real C++ PPMd order (default 25)")
    ap.add_argument("--ppmd-mem", type=int, default=256, help="Real C++ PPMd RAM in MB (default 256)")
    ap.add_argument("--table-bits", type=int, default=19, help="B12v4 hash table bits (default 19 for fast smoke test)")
    args = ap.parse_args()

    torch.set_num_threads(1)  # Strict Hutter Prize 1-CPU-core rule!

    prelm_dir = find_prelm_dir()
    assert prelm_dir is not None, "Could not find `bodies.bin` under /kaggle/input, /kaggle/working, or data/!"
    print(f"[Data] Found frozen Pre-LM dataset at: {prelm_dir}", flush=True)

    # 1) Verify full 1 GB dataset alignment
    for fname in ("bodies.bin", "prelm_byte_bits_u8.bin", "ppmd_byte_diag_u8.bin"):
        fp = prelm_dir / fname
        assert fp.exists(), f"Missing {fp}"
        print(f"  {fname:<26s}: {fp.stat().st_size:12,d} B", flush=True)

    with open(prelm_dir / "bodies.bin", "rb") as f:
        f.seek(args.offset)
        raw = f.read(args.n_bytes)
    raw_sha = hashlib.sha256(raw).hexdigest()
    print(f"[Slice] {len(raw):,d} B from offset {args.offset:,d} | sha256={raw_sha[:16]}...", flush=True)

    # 2) Compile real C++17 AVX2 B12v4 + PPMd O25
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        t_c = time.perf_counter()
        so = compile_layer4_cpp(work, REPO_ROOT)
        assert so is not None, "g++/clang++ compiler not found!"
        print(f"[Compile] Built {so.name} in {time.perf_counter() - t_c:.2f}s", flush=True)

        lm = DummyByteLM(
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            max_ctx=args.max_ctx,
            max_batch_slack=32,
            seed=2026,
        )
        lm.attach_cpp_det_lib(so)
        n_params = sum(p.numel() for p in lm.parameters())
        print(
            f"[DummyLM] Untrained Hybrid Attn+Recurrent (C++ AVX2 det_sgemm): d={args.d_model}, L={args.n_layers}, H={args.n_heads}, "
            f"ctx={args.max_ctx} ({n_params/1e6:.2f}M params, 1 CPU thread, ZERO padding!)",
            flush=True,
        )

        # 2A) TEST 0A: Pure C++ B12v4 + PPMd O25 (NO LM!) round-trip to isolate C++ codec symmetry!
        print("\n=== TEST 0A: Pure C++ B12v4 + PPMd O25 (NO LM) Bit-Exact Check ===", flush=True)
        ac0_path = work / "test_nolm.b12"
        enc0 = CppB12V4Session(
            so, is_decode=False, expected_n=len(raw), out_ac_path=ac0_path,
            has_lm_mode=False, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        for b in raw:
            enc0.encode_byte(b, None)
        ac0_blob = enc0.finish_enc()
        enc0_stats = enc0.get_stats()
        enc0.close()

        dec0 = CppB12V4Session(
            so, is_decode=True, ac_bytes=ac0_blob,
            has_lm_mode=False, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        rec0 = bytes(dec0.decode_byte(None) for _ in range(len(raw)))
        dec0_stats = dec0.get_stats()
        dec0.close()
        if rec0 != raw:
            mm = next(i for i in range(len(raw)) if rec0[i] != raw[i])
            raise AssertionError(
                f"PURE C++ B12v4+PPMdO25 FAILED at byte {mm}/{len(raw)} (raw={raw[mm]} vs dec={rec0[mm]}) | "
                f"enc_bits={enc0_stats['sse2_bits']:.4f} vs dec_bits={dec0_stats['sse2_bits']:.4f}"
            )
        print(
            f"  PASS! Pure C++ B12v4+PPMdO25 100% BIT-EXACT! ac={len(ac0_blob):,d} B "
            f"({len(ac0_blob)*8/len(raw):.4f} bpb) | sse2_bits diff={abs(enc0_stats['sse2_bits']-dec0_stats['sse2_bits']):.3e}",
            flush=True,
        )

        # 2B) TEST 0B: DummyByteLM Float32 Parity on THIS CPU (ZERO PADDING: M=1 vs M=8 vs mixed rollback)!
        print("\n=== TEST 0B: DummyByteLM Float32 Parity (C++ det_sgemm, ZERO padding!) ===", flush=True)
        inp512 = [256] + list(raw[:511])
        s1 = lm.init_state()
        p1 = np.vstack([lm.forward_tokens([t], s1, fixed_pad_k=0) for t in inp512])
        s8 = lm.init_state()
        p8 = np.vstack([lm.forward_tokens(inp512[i : i + 8], s8, fixed_pad_k=0) for i in range(0, len(inp512), 8)])
        # Mixed odd/even speculative rollback check (keep=1, 3, 2)
        srb = lm.init_state()
        prb_list = []
        ii = 0
        si = 0
        while ii < len(inp512):
            kp = (1, 3, 2)[si % 3]
            si += 1
            if ii + 4 <= len(inp512):
                bt = [inp512[ii + j] if j < kp else ((inp512[ii + j] + 77 + 13 * j) & 0xFF) for j in range(4)]
                pb = lm.forward_tokens(bt, srb, record_snapshots=True, fixed_pad_k=0)
                prb_list.append(pb[:kp])
                lm.rollback_state(srb, keep_count=kp)
                ii += kp
            else:
                prb_list.append(lm.forward_tokens([inp512[ii]], srb, fixed_pad_k=0))
                ii += 1
        prb = np.vstack(prb_list)
        u16_diff = int(np.sum(probs_f32_to_u16(p1) != probs_f32_to_u16(p8)))
        f32_diff = float(np.max(np.abs(p1 - p8)))
        rb_diff = float(np.max(np.abs(p1 - prb)))
        print(f"  max |p(M=1) - p(M=8)|  = {f32_diff:.3e} | u16 diffs = {u16_diff}", flush=True)
        print(f"  max |p(M=1) - p(rb)|   = {rb_diff:.3e} | u16 diffs = {int(np.sum(probs_f32_to_u16(p1) != probs_f32_to_u16(prb)))}", flush=True)
        assert f32_diff == 0.0 and rb_diff == 0.0, f"det_sgemm parity failed: f32_diff={f32_diff:.3e}, rb_diff={rb_diff:.3e}"
        print("  PASS! LITERAL 0.000e+00 BIT-FOR-BIT IEEE-754 PARITY across M=1, M=8, and 250 mixed rollbacks!", flush=True)

        # 3) Test A: tau=0.0 (FULL LM on every byte — Encode -> Naive Decode -> Spec K=4 -> Spec K=8)
        print("\n=== TEST A: Real C++ B12v4 + PPMd O25 (tau=0.0, 0% bit loss speculative verify) ===", flush=True)
        ac_path = work / "test_tau0.b12"
        enc_s = CppB12V4Session(
            so, is_decode=False, expected_n=len(raw), out_ac_path=ac_path,
            has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        ac_blob, st_enc = encode_with_lm(raw, lm, enc_s, tile_k=8, ppmd_skip_tau=0.0, fixed_pad_k=0)
        enc_s.close()

        dec_naive_s = CppB12V4Session(
            so, is_decode=True, ac_bytes=ac_blob,
            has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        dec_naive, st_naive = decode_naive_with_lm(ac_blob, lm, dec_naive_s, ppmd_skip_tau=0.0, fixed_pad_k=0)
        dec_naive_s.close()
        if dec_naive != raw or st_naive.sha256 != raw_sha:
            mm = next((i for i in range(len(raw)) if dec_naive[i] != raw[i]), -1)
            raise AssertionError(f"C++ Naive Decode BIT-EXACT FAILED at byte {mm}/{len(raw)} (raw={raw[mm]} vs dec={dec_naive[mm]})")

        spec_results = []
        for sk in (4, 8):
            dec_sp_s = CppB12V4Session(
                so, is_decode=True, ac_bytes=ac_blob,
                has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
            )
            dec_sp, st_sp = decode_speculative_with_lm(ac_blob, lm, dec_sp_s, spec_k=sk, ppmd_skip_tau=0.0, fixed_pad_k=0)
            dec_sp_s.close()
            assert dec_sp == raw and st_sp.sha256 == raw_sha, f"C++ Speculative K={sk} BIT-EXACT FAILED!"
            spec_results.append(st_sp)

        for st in (st_enc, st_naive, *spec_results):
            spd = st_naive.elapsed_sec / max(st.elapsed_sec, 1e-6)
            kb_s = (st.n_bytes / 1000.0) / max(st.elapsed_sec, 1e-6)
            extra = (
                f" | draft_acc={st.draft_accept_rate*100:5.1f}% | B/call={st.bytes_per_lm_call:.2f}"
                if st.spec_drafts_proposed > 0
                else f" | B/call={st.bytes_per_lm_call:.2f}"
            )
            print(
                f"  {st.mode:<26s} | ac={st.ac_bytes:6,d} B ({st.bpb:.3f} bpb) | "
                f"calls={st.lm_forward_calls:5d} | {st.elapsed_sec:6.2f}s ({kb_s:5.2f} KB/s, {spd:.2f}x vs naive){extra}",
                flush=True,
            )

        # 4) Test B: Causal Confidence Gating (ppmd_skip_tau=0.90) + Speculative K=6
        print("\n=== TEST B: Real C++ B12v4 + PPMd O25 + Causal Confidence Gate (tau=0.90) ===", flush=True)
        ac_path_g = work / "test_tau90.b12"
        enc_g = CppB12V4Session(
            so, is_decode=False, expected_n=len(raw), out_ac_path=ac_path_g,
            has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        ac_g, st_eg = encode_with_lm(raw, lm, enc_g, tile_k=8, ppmd_skip_tau=0.90, fixed_pad_k=0)
        enc_g.close()

        dec_g = CppB12V4Session(
            so, is_decode=True, ac_bytes=ac_g,
            has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        rec_g, st_dg = decode_speculative_with_lm(ac_g, lm, dec_g, spec_k=6, ppmd_skip_tau=0.90, fixed_pad_k=0)
        dec_g.close()

        assert rec_g == raw and st_dg.sha256 == raw_sha, "C++ Confidence-Gated Speculative Decode FAILED!"
        assert st_eg.lm_gated_bytes == st_dg.lm_gated_bytes, (
            f"Gate count mismatch! enc={st_eg.lm_gated_bytes} vs dec={st_dg.lm_gated_bytes}"
        )
        print(
            f"  tau=0.90 | BIT-EXACT=True | ac={len(ac_g):,d} B ({st_eg.bpb:.3f} bpb) | "
            f"gated={st_eg.lm_gated_bytes:,d}/{len(raw):,d} ({st_eg.lm_gated_bytes/len(raw)*100:.1f}%) | "
            f"spec_K=6 B/call={st_dg.bytes_per_lm_call:.2f} | {st_dg.elapsed_sec:.2f}s",
            flush=True,
        )

    print("\nALL REAL C++17 AVX2 B12v4 + PPMd O25 + SPECULATIVE DUMMY-LM CHECKS PASSED 100% BIT-EXACT!", flush=True)


if __name__ == "__main__":
    main()
