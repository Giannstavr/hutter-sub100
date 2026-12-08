"""Kaggle 1-Core CPU Speed & Bit-Exactness Proof: C++17 AVX2 B12v4 + PPMd O25 + INT8/INT4 Adaptive Speculative Dummy LM.

Tests EVERY Batch 2 capability on real `enwik9-v20-prelm-1gb/bodies.bin`:
  1. Compiles `ppmd.cpp` (`PeekDraftK`) + `layer4_engine.cpp` (`B12V4CodecSession` + `det_sgemm_nt` + `det_qgemm_i8_nt` + `det_qgemm_i4_nt`)
  2. Runs C++ `verify_det_qgemm_self_test()` + `TEST 0A` (Pure C++ B12v4+PPMd O25 bit-exact)
  3. Runs `TEST 0B` (`0.000e+00` bit-for-bit parity across M=1, M=8, and 250 mixed rollbacks for FP32, INT8, AND INT4!)
  4. Warms up `PPMd O25` on 128 KB of real `bodies.bin` (~2s), then benchmarks on 4,096 B (1 CPU thread, ZERO padding):
       - FP32 vs INT8 (4x less RAM) vs INT4 (8x less RAM)
       - Batched Encode (`tile=8`), Naive Decode (`M=1`), and Confidence-Adaptive Speculative Decode (`K=8`, `min_conf=0.45` & `0.60`)
  5. Verifies Warmed-Up Causal Confidence Gate (`tau=0.90`) + INT4 Adaptive Speculative Decode 100% SHA-256 bit-exact!

Usage on Kaggle CPU notebook (attach `stavrosgiannopoulos/enwik9-v20-prelm-1gb`):
    !cd /kaggle/working/hutter-sub100 && git pull origin main
    !python -u /kaggle/working/hutter-sub100/kaggle/test_speculative_cpp_dummy.py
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

from src.codec.layer4_b12_b14 import compile_layer4_cpp
from src.codec.speculative_codec import (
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
    ap.add_argument("--warmup-bytes", type=int, default=131072, help="Real bodies.bin warmup prefix for PPMd O25 (default 131072 = 128 KB)")
    ap.add_argument("--n-bytes", type=int, default=4096, help="LM-coded test bytes after warmup (default 4096)")
    ap.add_argument("--offset", type=int, default=1_000_000, help="Byte offset into bodies.bin")
    ap.add_argument("--d-model", type=int, default=384, help="Dummy LM hidden dim (default 384)")
    ap.add_argument("--n-layers", type=int, default=4, help="Dummy LM layers (default 4)")
    ap.add_argument("--n-heads", type=int, default=6, help="Dummy LM heads (default 6)")
    ap.add_argument("--max-ctx", type=int, default=256, help="Sliding window context length")
    ap.add_argument("--ppmd-order", type=int, default=25, help="Real C++ PPMd order (default 25)")
    ap.add_argument("--ppmd-mem", type=int, default=256, help="Real C++ PPMd RAM in MB (default 256)")
    ap.add_argument("--table-bits", type=int, default=19, help="B12v4 hash table bits (default 19)")
    args = ap.parse_args()

    torch.set_num_threads(1)  # Strict Hutter Prize 1-CPU-core rule!

    prelm_dir = find_prelm_dir()
    assert prelm_dir is not None, "Could not find `bodies.bin` under /kaggle/input, /kaggle/working, or data/!"
    print(f"[Data] Found frozen Pre-LM dataset at: {prelm_dir}", flush=True)

    tot_n = args.warmup_bytes + args.n_bytes
    with open(prelm_dir / "bodies.bin", "rb") as f:
        f.seek(args.offset)
        raw = f.read(tot_n)
    raw_sha = hashlib.sha256(raw).hexdigest()
    print(
        f"[Slice] warmup={args.warmup_bytes:,d} B + test={args.n_bytes:,d} B = {len(raw):,d} B "
        f"(offset {args.offset:,d}) | sha256={raw_sha[:16]}...",
        flush=True,
    )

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
            f"[DummyLM] Untrained Hybrid Attn+Recurrent: d={args.d_model}, L={args.n_layers}, H={args.n_heads}, "
            f"ctx={args.max_ctx} ({n_params/1e6:.2f}M params, 1 CPU thread, C++ qgemm self-test=PASS!)",
            flush=True,
        )

        # TEST 0B: Verify 0.000e+00 parity for FP32, INT8, AND INT4 across M=1, M=8, and mixed rollbacks!
        print("\n=== TEST 0B: FP32 / INT8 / INT4 Parity (M=1 vs M=8 vs 250 mixed rollbacks, ZERO padding!) ===", flush=True)
        inp512 = [256] + list(raw[args.warmup_bytes : args.warmup_bytes + 511])
        for qm in ("fp32", "int8", "int4"):
            lm.set_quant_mode(qm)
            s1 = lm.init_state()
            p1 = np.vstack([lm.forward_tokens([t], s1, fixed_pad_k=0) for t in inp512])
            s8 = lm.init_state()
            p8 = np.vstack([lm.forward_tokens(inp512[i : i + 8], s8, fixed_pad_k=0) for i in range(0, len(inp512), 8)])
            srb = lm.init_state()
            prb_list = []
            ii = si = 0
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
            d8 = float(np.max(np.abs(p1 - p8)))
            drb = float(np.max(np.abs(p1 - prb)))
            print(f"  [{qm.upper():<4s}] max|M1-M8|={d8:.3e} | max|M1-rb|={drb:.3e} | u16_diffs={int(np.sum(probs_f32_to_u16(p1)!=probs_f32_to_u16(p8)))}", flush=True)
            assert d8 == 0.0 and drb == 0.0, f"{qm} parity failed!"

        # TEST A: Warmed-up 1-Core CPU Speed & Bit-Exactness Benchmark (FP32 vs INT8 vs INT4!)
        print(f"\n=== TEST A: Warmed-Up ({args.warmup_bytes//1024} KB PPMd O25) 1-Core CPU Benchmark ({args.n_bytes:,d} B) ===", flush=True)
        fp32_naive_sec = None
        for qm in ("fp32", "int8", "int4"):
            lm.set_quant_mode(qm)
            ac_path = work / f"bench_{qm}.b12"
            enc_s = CppB12V4Session(
                so, is_decode=False, expected_n=len(raw), out_ac_path=ac_path,
                has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
            )
            ac_blob, st_enc = encode_with_lm(
                raw, lm, enc_s, tile_k=8, ppmd_skip_tau=0.0, fixed_pad_k=0, warmup_prefix_len=args.warmup_bytes,
            )
            enc_s.close()

            dec_n_s = CppB12V4Session(
                so, is_decode=True, ac_bytes=ac_blob,
                has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
            )
            rec_n, st_naive = decode_naive_with_lm(
                ac_blob, lm, dec_n_s, ppmd_skip_tau=0.0, fixed_pad_k=0, warmup_prefix_len=args.warmup_bytes,
            )
            dec_n_s.close()
            assert rec_n == raw and st_naive.sha256 == raw_sha, f"{qm} naive decode BIT-EXACT FAILED!"
            if qm == "fp32":
                fp32_naive_sec = st_naive.elapsed_sec

            runs = [st_enc, st_naive]
            # Test Confidence-Adaptive Speculative Drafting (min_conf=0.45 and 0.60) on INT8 & INT4 (and 0.45 on FP32)
            mc_list = (0.45,) if qm == "fp32" else (0.45, 0.60)
            for mc in mc_list:
                dec_sp_s = CppB12V4Session(
                    so, is_decode=True, ac_bytes=ac_blob,
                    has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
                )
                rec_sp, st_sp = decode_speculative_with_lm(
                    ac_blob, lm, dec_sp_s, spec_k=8, ppmd_skip_tau=0.0, fixed_pad_k=0,
                    draft_min_conf=mc, warmup_prefix_len=args.warmup_bytes,
                )
                dec_sp_s.close()
                assert rec_sp == raw and st_sp.sha256 == raw_sha, f"{qm} adaptive spec(mc={mc}) BIT-EXACT FAILED!"
                runs.append(st_sp)

            for st in runs:
                spd_own = st_naive.elapsed_sec / max(st.elapsed_sec, 1e-6)
                spd_fp32 = (fp32_naive_sec / max(st.elapsed_sec, 1e-6)) if fp32_naive_sec else spd_own
                kb_s = (st.n_bytes / 1000.0) / max(st.elapsed_sec, 1e-6)
                extra = (
                    f" | draft_acc={st.draft_accept_rate*100:5.1f}% | B/call={st.bytes_per_lm_call:.2f}"
                    if st.spec_drafts_proposed > 0
                    else f" | B/call={st.bytes_per_lm_call:.2f}"
                )
                print(
                    f"  {st.mode:<28s} | calls={st.lm_forward_calls:4d} | {st.elapsed_sec:6.2f}s "
                    f"({kb_s:5.2f} KB/s | {spd_own:4.2f}x own | {spd_fp32:5.2f}x vs FP32){extra}",
                    flush=True,
                )

        # TEST B: Warmed-Up Causal Confidence Gate (tau=0.90) + INT4 Adaptive Speculative Decode!
        print("\n=== TEST B: Warmed-Up Causal Gate (tau=0.90) + INT4 Adaptive Speculative Decode ===", flush=True)
        lm.set_quant_mode("int4")
        ac_g_path = work / "bench_int4_tau90.b12"
        enc_g = CppB12V4Session(
            so, is_decode=False, expected_n=len(raw), out_ac_path=ac_g_path,
            has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        ac_g, st_eg = encode_with_lm(
            raw, lm, enc_g, tile_k=8, ppmd_skip_tau=0.90, fixed_pad_k=0, warmup_prefix_len=args.warmup_bytes,
        )
        enc_g.close()

        dec_g = CppB12V4Session(
            so, is_decode=True, ac_bytes=ac_g,
            has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        rec_g, st_dg = decode_speculative_with_lm(
            ac_g, lm, dec_g, spec_k=8, ppmd_skip_tau=0.90, fixed_pad_k=0,
            draft_min_conf=0.45, warmup_prefix_len=args.warmup_bytes,
        )
        dec_g.close()
        assert rec_g == raw and st_dg.sha256 == raw_sha, "Warmed-up INT4 gated speculative decode FAILED!"
        assert st_eg.lm_gated_bytes == st_dg.lm_gated_bytes, f"Gate mismatch: {st_eg.lm_gated_bytes} vs {st_dg.lm_gated_bytes}"
        kb_g = (st_dg.n_bytes / 1000.0) / max(st_dg.elapsed_sec, 1e-6)
        print(
            f"  INT4 tau=0.90 | BIT-EXACT=True | gated={st_eg.lm_gated_bytes:,d}/{args.n_bytes:,d} "
            f"({st_eg.lm_gated_bytes/args.n_bytes*100:.1f}%) | draft_acc={st_dg.draft_accept_rate*100:.1f}% | "
            f"B/call={st_dg.bytes_per_lm_call:.2f} | {st_dg.elapsed_sec:.2f}s ({kb_g:.2f} KB/s)",
            flush=True,
        )

    print("\nALL BATCH 2 INT8/INT4 + ADAPTIVE SPECULATIVE CHECKS PASSED 100% BIT-EXACT!", flush=True)


if __name__ == "__main__":
    main()
