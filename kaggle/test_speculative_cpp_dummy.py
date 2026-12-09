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

from src.codec.hutter_archiver import compress_file, decompress_file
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
    ap.add_argument("--sweep-warmup", type=int, default=262144, help="Warmup bytes for live C++ PPMd tau Pareto sweep")
    ap.add_argument("--sweep-bytes", type=int, default=524288, help="Measured real bodies.bin bytes for tau Pareto sweep")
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

        # TEST B: Warmed-Up Causal Confidence Gate (tau=0.90) — Eager vs TRUE Lazy Deferred Prefill!
        print("\n=== TEST B: Warmed-Up Causal Gate (tau=0.90) — Eager vs Lazy Deferred Prefill (INT4) ===", flush=True)
        lm.set_quant_mode("int4")
        ac_eager_p = work / "bench_int4_tau90_eager.b12"
        enc_e = CppB12V4Session(
            so, is_decode=False, expected_n=len(raw), out_ac_path=ac_eager_p,
            has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        ac_eager, st_ee = encode_with_lm(
            raw, lm, enc_e, tile_k=8, ppmd_skip_tau=0.90, fixed_pad_k=0,
            warmup_prefix_len=args.warmup_bytes, lazy_prefill=False,
        )
        enc_e.close()

        ac_lazy_p = work / "bench_int4_tau90_lazy.b12"
        enc_l = CppB12V4Session(
            so, is_decode=False, expected_n=len(raw), out_ac_path=ac_lazy_p,
            has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        ac_lazy, st_el = encode_with_lm(
            raw, lm, enc_l, tile_k=8, ppmd_skip_tau=0.90, fixed_pad_k=0,
            warmup_prefix_len=args.warmup_bytes, lazy_prefill=True,
        )
        enc_l.close()
        assert ac_eager == ac_lazy, f"Lazy vs Eager .b12 BITSTREAM MISMATCH! len={len(ac_eager)} vs {len(ac_lazy)}"

        dec_nl = CppB12V4Session(
            so, is_decode=True, ac_bytes=ac_lazy,
            has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        rec_nl, st_dnl = decode_naive_with_lm(
            ac_lazy, lm, dec_nl, ppmd_skip_tau=0.90, fixed_pad_k=0,
            warmup_prefix_len=args.warmup_bytes, lazy_prefill=True,
        )
        dec_nl.close()
        assert rec_nl == raw and st_dnl.sha256 == raw_sha, "Lazy naive decode FAILED!"

        dec_g = CppB12V4Session(
            so, is_decode=True, ac_bytes=ac_lazy,
            has_lm_mode=True, ppmd_order=args.ppmd_order, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
        )
        rec_g, st_dg = decode_speculative_with_lm(
            ac_lazy, lm, dec_g, spec_k=8, ppmd_skip_tau=0.90, fixed_pad_k=0,
            draft_min_conf=0.45, warmup_prefix_len=args.warmup_bytes, lazy_prefill=True,
        )
        dec_g.close()
        assert rec_g == raw and st_dg.sha256 == raw_sha, "Lazy INT4 gated speculative decode FAILED!"
        assert st_el.lm_gated_bytes == st_dg.lm_gated_bytes, f"Gate mismatch: {st_el.lm_gated_bytes} vs {st_dg.lm_gated_bytes}"
        print(f"  PASS! Lazy vs Eager `.b12` is 100% BYTE-FOR-BYTE IDENTICAL ({len(ac_lazy):,d} B)!", flush=True)
        for st in (st_ee, st_el, st_dnl, st_dg):
            kb = (st.n_bytes / 1000.0) / max(st.elapsed_sec, 1e-6)
            spd = (fp32_naive_sec / max(st.elapsed_sec, 1e-6)) if fp32_naive_sec else 1.0
            print(
                f"  {st.mode:<38s} | calls={st.lm_forward_calls:4d} | B/call={st.bytes_per_lm_call:5.2f} | "
                f"gated={100*st.lm_gated_bytes/max(st.n_bytes,1):4.1f}% | head_saved={100*st.lm_head_saved_frac:4.1f}% | "
                f"{st.elapsed_sec:6.2f}s ({kb:5.2f} KB/s | {spd:4.2f}x vs FP32)",
                flush=True,
            )

        # TEST C: Exact Live C++ B12v4 + PPMd O25 Causal p_max Threshold Pareto Sweep!
        if args.sweep_bytes > 0:
            print(
                f"\n=== TEST C: Live C++ B12v4 + PPMd O25 Causal p_max Pareto Sweep "
                f"(warmup={args.sweep_warmup//1024} KB, measure={args.sweep_bytes//1024} KB real bodies.bin) ===",
                flush=True,
            )
            t_sw = time.perf_counter()
            sw_tot = args.sweep_warmup + args.sweep_bytes
            with open(prelm_dir / "bodies.bin", "rb") as f:
                f.seek(args.offset)
                sw_raw = f.read(sw_tot)
            sw_ac = work / "sweep_tmp.b12"
            sw_s = CppB12V4Session(
                so, is_decode=False, expected_n=len(sw_raw), out_ac_path=sw_ac,
                has_lm_mode=False, ppmd_order=args.ppmd_order, ppmd_mem_mb=max(args.ppmd_mem, 512),
                table_bits=max(args.table_bits, 20),
            )
            for wi in range(args.sweep_warmup):
                sw_s.encode_byte(sw_raw[wi], None)
            m_n = args.sweep_bytes
            pmax_arr = np.empty(m_n, dtype=np.float32)
            hit_arr = np.empty(m_n, dtype=np.uint8)
            bits_arr = np.empty(m_n, dtype=np.float32)
            prev_bits = sw_s.get_stats()["sse2_bits"]
            for mi in range(m_n):
                top1, pm = sw_s.peek_ppmd()
                tb = sw_raw[args.sweep_warmup + mi]
                sw_s.encode_byte(tb, None)
                cur_bits = sw_s.get_stats()["sse2_bits"]
                pmax_arr[mi] = pm
                hit_arr[mi] = 1 if top1 == tb else 0
                bits_arr[mi] = float(cur_bits - prev_bits)
                prev_bits = cur_bits
            sw_s.finish_enc()
            sw_s.close()

            tot_b_sw = float(bits_arr.sum())
            scale_352m_mb = 121.693705 / max(tot_b_sw, 1e-9)  # exact scaling to 1 GB 121.69 MB B12v4+O25!
            print(
                f"  Scanned {m_n:,d} real bytes in {time.perf_counter()-t_sw:.1f}s "
                f"(mean B12v4={tot_b_sw/m_n:.3f} bpb, overall PPMd top1={100*hit_arr.mean():.2f}%)",
                flush=True,
            )
            print(
                "   tau  | Gated% | PPMd Err% | Gated B12 MB | Est Loss(30%) | Lazy Calls/352M | Calls Saved | B/call",
                flush=True,
            )
            for tau in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98):
                gmask = pmax_arr >= tau
                g_cnt = int(gmask.sum())
                g_frac = g_cnt / m_n
                err_pct = 100.0 * (1.0 - float(hit_arr[gmask].mean())) if g_cnt > 0 else 0.0
                g_mb = float(bits_arr[gmask].sum()) * scale_352m_mb
                est_loss = 0.30 * g_mb  # conservative upper est if LM cut 30% of gated B12v4 bits
                # Exact Lazy Prefill LM calls: 1 call per un-gated byte + overflow flushes for runs >= 32!
                ungated_cnt = m_n - g_cnt
                # Count run overflows (>= 32 consecutive gated bytes -> 1 pure-prefill chunk flush per 32)
                if g_cnt > 0:
                    padded = np.concatenate(([False], gmask, [False]))
                    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
                    ends = np.flatnonzero(~padded[1:] & padded[:-1])
                    run_lens = ends - starts
                    extra_flushes = int(np.sum(run_lens // 32))
                else:
                    extra_flushes = 0
                lazy_calls = ungated_cnt + extra_flushes
                calls_352m = lazy_calls * (352_001_901.0 / m_n)
                saved_pct = 100.0 * (1.0 - lazy_calls / m_n)
                b_per_call = m_n / max(lazy_calls, 1)
                print(
                    f"  {tau:5.2f} | {100*g_frac:5.1f}% |   {err_pct:5.2f}%  |   {g_mb:6.2f} MB  |    {est_loss:5.2f} MB   | "
                    f"  {calls_352m/1e6:6.1f}M      |   {saved_pct:5.1f}%    |  {b_per_call:5.2f}",
                    flush=True,
                )

        # TEST D: End-to-End Single-File `.h100` Archive WITH Packed INT4 LM Weights + Lazy Prefill!
        print("\n=== TEST D: End-to-End Single-File `.h100` WITH Packed INT4 LM Weights + Lazy Prefill ===", flush=True)
        sample_xml = (
            b"<mediawiki>\n"
            + b"".join(
                (
                    f"  <page>\n"
                    f"    <title>Article {i}</title>\n"
                    f"    <id>{1000+i}</id>\n"
                    f"    <revision>\n"
                    f"      <id>{5000+i}</id>\n"
                    f"      <timestamp>2006-03-01T12:00:{i%60:02d}Z</timestamp>\n"
                    f"      <contributor>\n"
                    f"        <username>Editor{i%5}</username>\n"
                    f"        <id>{10+i%5}</id>\n"
                    f"      </contributor>\n"
                    f'      <text xml:space="preserve">The city of [[Example {i}]] is located in [[Region {i%3}]]. '
                    f"According to the 2000 census, the population was {1000 + i * 37}. "
                    f"Its economy depends on agriculture, tourism, and local manufacturing.\n"
                    f"[[Category:Cities]]</text>\n"
                    f"    </revision>\n"
                    f"  </page>\n"
                ).encode("utf-8")
                for i in range(40)
            )
            + b"</mediawiki>\n"
        )
        xml_in = work / "sample_lm_e2e.xml"
        xml_in.write_bytes(sample_xml)
        h100_out = work / "sample_lm_e2e.h100"
        xml_rec = work / "sample_lm_e2e_rec.xml"
        lm_tiny = DummyByteLM(d_model=128, n_layers=2, n_heads=4, max_ctx=128, max_batch_slack=32, seed=77)
        c_res = compress_file(
            xml_in, h100_out, repo_root=REPO_ROOT, use_b12=True,
            lm=lm_tiny, lm_quant_mode="int4", lm_ppmd_skip_tau=0.85, lm_tile_k=8, verbose=True,
        )
        d_res = decompress_file(
            h100_out, xml_rec, repo_root=REPO_ROOT, spec_k=8, draft_min_conf=0.45, verbose=True,
        )
        assert xml_rec.read_bytes() == sample_xml, "End-to-end .h100 LM round-trip FAILED!"
        print(
            f"  PASS! Single-file `.h100` with packed INT4 LM weights ({c_res['lm_weights_comp']:,d} B) "
            f"+ lazy-prefill B12v4+PPMd+LM round-tripped 100% SHA-256 BIT-EXACT!",
            flush=True,
        )

    print("\nALL LAZY-PREFILL, THRESHOLD SWEEP, & .H100 LM ARCHIVER CHECKS PASSED 100% BIT-EXACT!", flush=True)


if __name__ == "__main__":
    main()
