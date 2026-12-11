"""Component 1 (V21) + Component 5 (B12v5) Head-to-Head Pre-LM A/B Benchmark.

Tests & verifies 100% SHA-256 bit-exactness on BOTH:
  - TEST 0: B12v5 Batch->Decode & Streaming Encode->Decode 100% Bit-Exact Check
  - TEST 1: Component 5 Isolated (`B12v4` 64L vs `B12v5` 128L+ICM+Indel+Record)
            on the EXACT same real frozen `V20` `bodies.bin` slice!
  - TEST 2: Component 1 + Component 5 Full End-to-End Wikipedia XML Matrix
            (coding BOTH `bodies` AND every remaining side stream with real C++
            arithmetic coding + Side-Stream Squeeze v2, 100% bit-exact verified!):
              Arm 0: V20_frozen       + B12v4  (exact current 137.3 MB baseline)
              Arm 1: V20_frozen       + B12v5  (Component 5 alone)
              Arm 2: V21_8k           + B12v5  (Unified inline, 1B+2B dict ONLY)
              Arm 3: V21_40k          + B12v5  (Unified inline, 40k 1B+2B+3B dict)
              Arm 4: V21_8k_keepnums  + B12v5  (Ablation: isolate inline numbers!)
              Arm 5: V21_none         + B12v5  (Ablation: zero word dict, pure P3)

Usage (Colab / Kaggle CPU or TPU VM):
    python3 -u kaggle/bench_prelm_v21_b12v5.py --xml-bytes 8000000 --ppmd-mem 512 --table-bits 22
"""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import hashlib

faulthandler.enable()
import lzma
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Deliberately do NOT import torch / layer4_b12_b14 here so Colab TPU VMs never spin up libtpu/pjrt!
from src.preproc.layer1_v20 import decode_layer1_v20, encode_layer1_v20
from src.preproc.layer1_v21 import Layer1V21Config, decode_layer1_v21, encode_layer1_v21
from src.preproc.side_stream_squeeze import decode_side_streams_v2, encode_side_streams_v2


def compile_layer4_cpp_pure(work_dir: Path, repo_root: Path) -> Path:
    """Pure-stdlib C++17 AVX2 compiler wrapper (zero torch/CUDA/TPU imports!)."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    assert cxx, "g++/clang++ required to compile layer4_engine.cpp!"
    src = repo_root / "src" / "cpp" / "layer4" / "layer4_engine.cpp"
    ppmd_dir = repo_root / "src" / "cpp" / "ppmd"
    ppmd_cpp = ppmd_dir / "ppmd.cpp"
    work_dir.mkdir(parents=True, exist_ok=True)
    so_path = work_dir / "liblayer4_b12_b14_v5_ppmd.so"
    cmd = [
        cxx, "-O3", "-march=native", "-funroll-loops", "-fno-fast-math", "-ffp-contract=off",
        "-shared", "-fPIC", "-std=c++17", "-Wno-unused-parameter", "-Wno-strict-aliasing",
        "-Wno-maybe-uninitialized", "-Wno-unused-but-set-variable",
        "-DENABLE_STREAM_PPMD", f"-I{ppmd_dir}", str(ppmd_cpp), str(src), "-o", str(so_path),
    ]
    subprocess.run(cmd, check=True)
    return so_path


def _bind_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)

    v4_args = [
        u8_p, ctypes.c_int64,
        u16_p, u16_p,  # B12v4 stream_ppmd_ex takes (lm_probs_u16, fw_probs_u16) — NO ppmd_logp_u8!
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        f64_p,
        ctypes.c_int64, ctypes.c_int64,
        f32_p, u8_p, u8_p,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, i64_p,
    ]
    v5_args = [
        u8_p, ctypes.c_int64,
        u16_p, u8_p, u16_p,  # B12v5 takes (lm_probs_u16, ppmd_logp_u8, fw_probs_u16)
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        f64_p,
        ctypes.c_int64, ctypes.c_int64,
        f32_p, u8_p, u8_p,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, i64_p,
    ]
    lib.run_layer4_b12_b13_stream_ppmd_ex.argtypes = v4_args
    lib.run_layer4_b12_b13_stream_ppmd_ex.restype = None

    lib.run_layer4_b12v5_stream_ppmd_ex.argtypes = v5_args
    lib.run_layer4_b12v5_stream_ppmd_ex.restype = None

    dec_args = [
        u8_p, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        u8_p, ctypes.c_int64,
    ]
    lib.b12_decode_buffer_nolm.argtypes = dec_args
    lib.b12_decode_buffer_nolm.restype = ctypes.c_int64
    lib.b12v5_decode_buffer_nolm.argtypes = dec_args
    lib.b12v5_decode_buffer_nolm.restype = ctypes.c_int64

    lib.b12v5_session_create_enc.argtypes = [
        ctypes.c_char_p, ctypes.c_int64, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
    ]
    lib.b12v5_session_create_enc.restype = ctypes.c_void_p
    lib.b12v5_session_encode_byte_ex.argtypes = [ctypes.c_void_p, ctypes.c_uint8, u16_p, u16_p]
    lib.b12v5_session_encode_byte_ex.restype = ctypes.c_int
    lib.b12v5_session_finish_enc.argtypes = [ctypes.c_void_p]
    lib.b12v5_session_finish_enc.restype = ctypes.c_int64
    lib.b12v5_session_destroy.argtypes = [ctypes.c_void_p]
    lib.b12v5_session_destroy.restype = None
    return lib


def run_b12_nolm(
    lib: ctypes.CDLL,
    raw: bytes,
    version: str,
    out_ac_path: Path | None,
    ppmd_order: int = 25,
    ppmd_mem_mb: int = 512,
    table_bits: int = 22,
    tau: float = 7.0,
) -> tuple[int, float, float]:
    """Encode raw bytes with B12v4 or B12v5 (+ live PPMd O25). Returns (ac_bytes, sse_bpb, elapsed_s)."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    arr = np.ascontiguousarray(arr)
    out_res = np.zeros(9, dtype=np.float64)
    ac_written = ctypes.c_int64(0)
    ac_c = str(out_ac_path).encode("utf-8") if out_ac_path else None

    t0 = time.perf_counter()
    if version == "v5":
        lib.run_layer4_b12v5_stream_ppmd_ex(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int64(len(arr)),
            None, None, None,
            ctypes.c_int(ppmd_order),
            ctypes.c_int(ppmd_mem_mb),
            ctypes.c_int(0),
            ctypes.c_float(tau),
            ctypes.c_int(table_bits),
            out_res.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(0), ctypes.c_int64(0),
            None, None, None,
            ac_c, None, None,
            ctypes.byref(ac_written),
        )
    else:
        lib.run_layer4_b12_b13_stream_ppmd_ex(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int64(len(arr)),
            None, None,
            ctypes.c_int(ppmd_order),
            ctypes.c_int(ppmd_mem_mb),
            ctypes.c_int(0),
            ctypes.c_float(tau),
            ctypes.c_int(table_bits),
            out_res.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(0), ctypes.c_int64(0),
            None, None, None,
            ac_c, None, None,
            ctypes.byref(ac_written),
        )
    dt = time.perf_counter() - t0
    ac_b = int(ac_written.value) if out_ac_path else int(round(out_res[4] * len(arr) / 8.0))
    return ac_b, float(out_res[4]), dt


def verify_b12v5_bitexact(lib: ctypes.CDLL, sample: bytes, work: Path) -> None:
    """Verify B12v5 Batch->Decode AND Streaming->Decode produce literal 100% SHA-256 bit-exact output!"""
    print("\n=== TEST 0: B12v5 128-Lane + 16-ICM + Indel-Match Bit-Exact & Batch<->Stream Parity ===", flush=True)
    p_batch = work / "test0_batch.b12"
    p_stream = work / "test0_stream.b12"
    ac_b, bpb_b, dt_b = run_b12_nolm(lib, sample, "v5", p_batch, ppmd_order=25, ppmd_mem_mb=128, table_bits=20, tau=7.0)
    ac_buf = np.frombuffer(p_batch.read_bytes(), dtype=np.uint8)
    dec = np.empty(len(sample), dtype=np.uint8)
    rn = lib.b12v5_decode_buffer_nolm(
        ac_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int64(len(ac_buf)),
        ctypes.c_int(25), ctypes.c_int(128), ctypes.c_int(0),
        ctypes.c_float(7.0), ctypes.c_int(20),
        dec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int64(len(sample)),
    )
    assert rn == len(sample) and dec.tobytes() == sample, f"B12v5 batch->decode MISMATCH! rn={rn}"

    # Streaming encode parity check (must produce 100% BYTE-FOR-BYTE IDENTICAL `.b12` file!)
    h = lib.b12v5_session_create_enc(str(p_stream).encode("utf-8"), len(sample), 0, 25, 128, 0, ctypes.c_float(7.0), 20)
    for b in sample:
        lib.b12v5_session_encode_byte_ex(h, b, None, None)
    ac_s = int(lib.b12v5_session_finish_enc(h))
    lib.b12v5_session_destroy(h)
    assert p_batch.read_bytes() == p_stream.read_bytes(), f"B12v5 batch ({ac_b}B) != stream ({ac_s}B)!"
    print(
        f"  PASS! {len(sample):,} B -> {ac_b:,} B ({bpb_b:.4f} bpb, {len(sample)/1024/max(dt_b,1e-6):.1f} KB/s) | "
        f"Batch==Stream BYTE-FOR-BYTE IDENTICAL & 100% SHA-256 BIT-EXACT!",
        flush=True,
    )


def load_xml_slice(xml_path: str | None, max_bytes: int, cache_dir: Path) -> bytes:
    """Load Wikipedia XML slice (strat10/strat100/enwik8/enwik9; auto-downloads enwik8 if needed)."""
    cands = []
    if xml_path:
        cands.append(Path(xml_path))
    cands += [
        REPO_ROOT / "data" / "enwik9_strat10.xml",
        REPO_ROOT / "data" / "enwik9_strat100.xml",
        REPO_ROOT / "data" / "enwik8",
        REPO_ROOT / "data" / "enwik9",
        cache_dir / "enwik8",
    ]
    for p in cands:
        if p.is_file() and p.stat().st_size >= min(max_bytes, 1_000_000):
            with open(p, "rb") as f:
                data = f.read(max_bytes)
            print(f"[XML] Loaded {len(data):,} B from {p} | sha256={hashlib.sha256(data).hexdigest()[:16]}...", flush=True)
            return data

    # Auto-download official enwik8.zip (36 MB, <2s on Colab/Kaggle!)
    cache_dir.mkdir(parents=True, exist_ok=True)
    zpath = cache_dir / "enwik8.zip"
    if not zpath.is_file():
        url = "http://mattmahoney.net/dc/enwik8.zip"
        print(f"[XML] Downloading {url} -> {zpath}...", flush=True)
        urllib.request.urlretrieve(url, zpath)
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open("enwik8") as ef:
            data = ef.read(max_bytes)
    (cache_dir / "enwik8").write_bytes(data)
    print(f"[XML] Extracted {len(data):,} B from enwik8.zip | sha256={hashlib.sha256(data).hexdigest()[:16]}...", flush=True)
    return data


def pack_meta_block(streams: dict[str, bytes]) -> bytes:
    """Pack multiple small side streams into ONE contiguous deterministic block (100% bit-exact)."""
    keys = sorted(k for k, v in streams.items() if v)
    out = bytearray()
    out.extend(len(keys).to_bytes(2, "little"))
    for k in keys:
        kb = k.encode("utf-8")
        v = streams[k]
        out.append(len(kb))
        out.extend(kb)
        out.extend(len(v).to_bytes(4, "little"))
    for k in keys:
        out.extend(streams[k])
    return bytes(out)


def unpack_meta_block(blob: bytes) -> dict[str, bytes]:
    """Exact inverse of pack_meta_block."""
    n = int.from_bytes(blob[0:2], "little")
    pos = 2
    meta: list[tuple[str, int]] = []
    for _ in range(n):
        kl = blob[pos]; pos += 1
        k = blob[pos : pos + kl].decode("utf-8"); pos += kl
        vl = int.from_bytes(blob[pos : pos + 4], "little"); pos += 4
        meta.append((k, vl))
    out: dict[str, bytes] = {}
    for k, vl in meta:
        out[k] = blob[pos : pos + vl]; pos += vl
    assert pos == len(blob)
    return out


def compress_sides_real(
    lib: ctypes.CDLL,
    raw_sides: dict[str, bytes],
    b12_ver: str,
    work: Path,
    b12_min_bytes: int = 20_000,
    table_bits: int = 20,
    unified_meta_block: bool = False,
) -> tuple[int, int, dict[str, int]]:
    """Apply Side-Stream Squeeze v2 (100% bit-exact verified!) + real B12/LZMA best-of coding."""
    sq_streams = encode_side_streams_v2(raw_sides, bucket_iw_targets=False)
    rec_sides = decode_side_streams_v2(sq_streams, bucket_iw_targets=False)
    for k, v in raw_sides.items():
        assert rec_sides.get(k) == v, f"Squeeze v2 roundtrip FAILED on side '{k}'!"

    if unified_meta_block:
        per_stream: dict[str, int] = {}
        tot_bytes = 0
        n_active = 0
        if sq_streams.get("mdl_dict"):
            dv = sq_streams["mdl_dict"]
            d_best = len(lzma.compress(dv, preset=6))
            if len(dv) >= b12_min_bytes:
                ac_p = work / "side_mdl_dict.b12"
                ac_sz, _, _ = run_b12_nolm(lib, dv, b12_ver, ac_p, 25, 128, min(table_bits, 20), 7.0)
                d_best = min(d_best, ac_sz)
                ac_p.unlink(missing_ok=True)
            per_stream["mdl_dict"] = d_best
            tot_bytes += d_best + 8
            n_active += 1
        nd = {k: v for k, v in sq_streams.items() if k != "mdl_dict" and v}
        if nd:
            mb = pack_meta_block(nd)
            assert unpack_meta_block(mb) == nd, "meta_block roundtrip FAILED!"
            m_best = len(lzma.compress(mb, preset=6))
            ac_p = work / "side_meta_block.b12"
            ac_sz, _, _ = run_b12_nolm(lib, mb, b12_ver, ac_p, 25, 128, min(table_bits, 20), 7.0)
            m_best = min(m_best, ac_sz)
            ac_p.unlink(missing_ok=True)
            per_stream["meta_block"] = m_best
            tot_bytes += m_best + 8
            n_active += 1
        return tot_bytes, n_active, per_stream

    tot_bytes = 0
    n_active = 0
    per_stream = {}
    for k, v in sorted(sq_streams.items()):
        if not v:
            continue
        n_active += 1
        xz_sz = len(lzma.compress(v, preset=6))
        best_sz = xz_sz
        if len(v) >= b12_min_bytes:
            ac_p = work / f"side_{k}.b12"
            ac_sz, _, _ = run_b12_nolm(
                lib, v, b12_ver, ac_p,
                ppmd_order=25, ppmd_mem_mb=128, table_bits=min(table_bits, 20), tau=7.0,
            )
            if ac_sz < best_sz:
                best_sz = ac_sz
            ac_p.unlink(missing_ok=True)
        tot_bytes += best_sz + 8  # +8B archive framing per stream
        per_stream[k] = best_sz
    return tot_bytes, n_active, per_stream


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/content/enwik9-data", help="Frozen 1GB Pre-LM dir (for Test 1)")
    ap.add_argument("--xml-path", type=str, default=None, help="Optional Wikipedia XML path (else auto-loads/downloads enwik8)")
    ap.add_argument("--bodies-bytes", type=int, default=2_000_000, help="Bytes for Test 1 (B12v4 vs B12v5 on frozen bodies.bin)")
    ap.add_argument("--bodies-offset", type=int, default=100_000_000, help="Byte offset inside bodies.bin for Test 1")
    ap.add_argument("--xml-bytes", type=int, default=4_000_000, help="Raw Wikipedia XML bytes for Test 2 (V20 vs V21 A/B)")
    ap.add_argument("--ppmd-mem", type=int, default=512, help="PPMd O25 RAM (MB)")
    ap.add_argument("--table-bits", type=int, default=22, help="B12 hash table bits (22=~320MB, 24=~1.25GB)")
    ap.add_argument("--skip-test1", action="store_true")
    ap.add_argument("--skip-test2", action="store_true")
    ap.add_argument("--ablate-b12v5", action="store_true", help="Run 40s isolated ablation of each B12v5.3 feature on 500KB")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        t_c = time.perf_counter()
        so = compile_layer4_cpp_pure(work, REPO_ROOT)
        print(f"[Compile] Built {so.name} (with B12v5 128L + 16-ICM + Indel-Match!) in {time.perf_counter()-t_c:.2f}s", flush=True)
        lib = _bind_lib(so)

        # Locate frozen bodies.bin if available
        bod_candidates = [
            Path(args.data_dir) / "bodies.bin",
            REPO_ROOT / "data" / "prelm_1gb" / "bodies.bin",
            Path("/kaggle/input/datasets/stavrosgiannopoulos/enwik9-v20-prelm-1gb/bodies.bin"),
        ]
        bod_path = next((p for p in bod_candidates if p.is_file()), None)

        # TEST 0: Bit-exactness on 65,536 B
        if bod_path is not None:
            with open(bod_path, "rb") as f:
                f.seek(min(args.bodies_offset, max(0, bod_path.stat().st_size - 65536)))
                s0 = f.read(65536)
        else:
            s0 = load_xml_slice(args.xml_path, 65536, Path("/tmp/h100_xml_cache"))
        verify_b12v5_bitexact(lib, s0, work)

        # Optional fast 6-way isolated ablation of B12v5.3 features on 500 KB!
        if args.ablate_b12v5 and bod_path is not None:
            with open(bod_path, "rb") as f:
                f.seek(min(args.bodies_offset, max(0, bod_path.stat().st_size - 500_000)))
                sl5 = f.read(500_000)
            print("\n" + "=" * 102, flush=True)
            print("B12v5.3 ISOLATED FEATURE ABLATION ON 500,000 B V20 bodies.bin (stage waterfall: L0 | L1 | SSE1 | FIN | skip%)", flush=True)
            print("=" * 102, flush=True)
            ab_arms = [
                ("0_base_v52like (mask=0)",  0),
                ("1_+safe_pc     (mask=32)", 32),
                ("2_+sta1        (mask=33)", 33),
                ("3_+zeromask    (mask=35)", 35),
                ("4_+statmap     (mask=39)", 39),
                ("5_+ind_extra   (mask=47)", 47),
                ("6_+5bank_l1    (mask=63)", 63),
                ("7_old_pc_all   (mask=31)", 31),
            ]
            for label, mask in ab_arms:
                os.environ["B12V5_AB"] = str(mask)
                arr = np.ascontiguousarray(np.frombuffer(sl5, dtype=np.uint8))
                out_res = np.zeros(9, dtype=np.float64)
                ac_w = ctypes.c_int64(0)
                ac_p = work / f"ab_{mask}.b12"
                t0 = time.perf_counter()
                lib.run_layer4_b12v5_stream_ppmd_ex(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.c_int64(len(arr)),
                    None, None, None, ctypes.c_int(25), ctypes.c_int(256), ctypes.c_int(0),
                    ctypes.c_float(7.0), ctypes.c_int(args.table_bits),
                    out_res.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.c_int64(0), ctypes.c_int64(0), None, None, None,
                    str(ac_p).encode("utf-8"), None, None, ctypes.byref(ac_w),
                )
                dt = time.perf_counter() - t0
                ac_bpb = int(ac_w.value) * 8.0 / len(sl5)
                print(
                    f"  {label:26s} | ac={int(ac_w.value):7,d}B ({ac_bpb:.4f}) | "
                    f"L0={out_res[1]:.4f} L1={out_res[2]:.4f} S1={out_res[3]:.4f} FIN={out_res[4]:.4f} | "
                    f"skip={100*out_res[6]:4.1f}% | {len(sl5)/1024/dt:4.1f} KB/s",
                    flush=True,
                )
            os.environ["B12V5_AB"] = "63"
            return

        # TEST 1: Component 5 Isolated (`B12v4` vs `B12v5` on identical frozen `V20` `bodies.bin`!)
        if not args.skip_test1 and bod_path is not None:
            with open(bod_path, "rb") as f:
                off = min(args.bodies_offset, max(0, bod_path.stat().st_size - args.bodies_bytes))
                f.seek(off)
                sl = f.read(args.bodies_bytes)
            print("\n" + "=" * 98, flush=True)
            print(f"TEST 1: COMPONENT 5 ISOLATED — B12v4 (64L) vs B12v5.3 (160L+STA1+StatMap+Assoc8+Ind4) on {len(sl):,} B V20 bodies.bin", flush=True)
            print("=" * 98, flush=True)
            ac4, _, dt4 = run_b12_nolm(lib, sl, "v4", work / "t1_v4.b12", 25, args.ppmd_mem, args.table_bits, 7.5)
            # Capture full stage breakdown for B12v5.3!
            arr5 = np.ascontiguousarray(np.frombuffer(sl, dtype=np.uint8))
            out5 = np.zeros(9, dtype=np.float64)
            ac5_w = ctypes.c_int64(0)
            t0_5 = time.perf_counter()
            lib.run_layer4_b12v5_stream_ppmd_ex(
                arr5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.c_int64(len(arr5)),
                None, None, None, ctypes.c_int(25), ctypes.c_int(args.ppmd_mem), ctypes.c_int(0),
                ctypes.c_float(7.0), ctypes.c_int(args.table_bits),
                out5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(0), ctypes.c_int64(0), None, None, None,
                str(work / "t1_v5.b12").encode("utf-8"), None, None, ctypes.byref(ac5_w),
            )
            dt5 = time.perf_counter() - t0_5
            ac5 = int(ac5_w.value)
            bpb4 = ac4 * 8.0 / len(sl)
            bpb5 = ac5 * 8.0 / len(sl)
            gain_pct = 100.0 * (ac5 - ac4) / max(ac4, 1)
            proj_mb = (bpb5 - bpb4) * (352_001_901.0 / 8e6)
            print(f"  B12v4   (64L,  tau=7.5, tb={args.table_bits}): {ac4:>10,} B ({bpb4:.4f} bpb) | {dt4:6.1f}s ({len(sl)/1024/dt4:5.1f} KB/s)", flush=True)
            print(
                f"  B12v5.3 (160L, tau=7.0, tb={args.table_bits}): {ac5:>10,} B ({bpb5:.4f} bpb) | {dt5:6.1f}s ({len(sl)/1024/dt5:5.1f} KB/s) "
                f"| L0={out5[1]:.4f} L1={out5[2]:.4f} S1={out5[3]:.4f} FIN={out5[4]:.4f} skip={100*out5[6]:.1f}%",
                flush=True,
            )
            print(f"  ==> COMPONENT 5 ISOLATED DELTA: {ac5 - ac4:+,d} B ({gain_pct:+.2f}% | proj 352M bodies = {proj_mb:+.2f} MB!)", flush=True)

        # TEST 2: Component 1 + Component 5 Full Matrix on Real Wikipedia XML!
        if not args.skip_test2:
            raw_xml = load_xml_slice(args.xml_path, args.xml_bytes, Path("/tmp/h100_xml_cache"))
            scale_1gb = 1_000_000_000.0 / len(raw_xml)
            print("\n" + "=" * 108, flush=True)
            print(f"TEST 2: COMPONENT 1 (V20 vs V21) + COMPONENT 5 (B12v4 vs B12v5) ON {len(raw_xml):,} B REAL WIKIPEDIA XML", flush=True)
            print("=" * 108, flush=True)

            arms: list[tuple[str, str, Any, Any, bool, bool]] = [
                ("0_V20_frozen + B12v4",   "v4", encode_layer1_v20, decode_layer1_v20, False, False),
                ("1_V20_frozen + B12v5.3", "v5", encode_layer1_v20, decode_layer1_v20, False, False),
                ("2_V21_40k    + B12v5.3", "v5", lambda r: encode_layer1_v21(r, Layer1V21Config(dict_mode="40k")),
                                                 lambda s: decode_layer1_v21(s, Layer1V21Config(dict_mode="40k")), False, False),
                ("3_V21_40k_nt + B12v5.3", "v5", lambda r: encode_layer1_v21(r, Layer1V21Config(dict_mode="40k", enable_v20a_taxo_succ=False)),
                                                 lambda s: decode_layer1_v21(s, Layer1V21Config(dict_mode="40k", enable_v20a_taxo_succ=False)), False, False),
                ("4_V21_40k_ntM+ B12v5.3", "v5", lambda r: encode_layer1_v21(r, Layer1V21Config(dict_mode="40k", enable_v20a_taxo_succ=False)),
                                                 lambda s: decode_layer1_v21(s, Layer1V21Config(dict_mode="40k", enable_v20a_taxo_succ=False)), True,  False),
            ]

            base_tot = None
            base_scale = None
            cached_v20: dict[str, bytes] | None = None
            cached_v21_nt: dict[str, bytes] | None = None
            cached_v21_nt_ac: tuple[int, float, float] | None = None
            results = []
            for name, ver, enc_fn, dec_fn, use_meta1, embed_dict in arms:
                t_p = time.perf_counter()
                if name.startswith(("0_V20", "1_V20")):
                    if cached_v20 is None:
                        cached_v20 = enc_fn(raw_xml)
                        assert dec_fn(cached_v20) == raw_xml, f"BIT-EXACT FAIL on {name}!"
                    streams = cached_v20
                elif name.startswith(("3_V21_40k_nt", "4_V21_40k_nt")):
                    if cached_v21_nt is None:
                        cached_v21_nt = enc_fn(raw_xml)
                        assert dec_fn(cached_v21_nt) == raw_xml, f"BIT-EXACT FAIL on {name}!"
                    streams = cached_v21_nt
                else:
                    streams = enc_fn(raw_xml)
                    assert dec_fn(streams) == raw_xml, f"BIT-EXACT FAIL on {name}!"
                dt_p = time.perf_counter() - t_p

                bod = streams["bodies"]
                raw_sides = {k: v for k, v in streams.items() if k != "bodies"}
                embedded_dict_len = 0
                if embed_dict and raw_sides.get("mdl_dict"):
                    d_blob = raw_sides.pop("mdl_dict")
                    embedded_dict_len = len(lzma.compress(d_blob, preset=6))
                    bod = len(d_blob).to_bytes(4, "little") + d_blob + b"\x00" + bod
                if name.startswith("4_V21_40k_ntM") and cached_v21_nt_ac is not None:
                    ac_bod, bpb_bod, dt_b = cached_v21_nt_ac
                else:
                    ac_bod, bpb_bod, dt_b = run_b12_nolm(
                        lib, bod, ver, work / f"arm_{name[:5]}.b12",
                        ppmd_order=25, ppmd_mem_mb=args.ppmd_mem, table_bits=args.table_bits,
                        tau=(7.0 if ver == "v5" else 7.5),
                    )
                    if name.startswith("3_V21_40k_nt"):
                        cached_v21_nt_ac = (ac_bod, bpb_bod, dt_b)
                side_b, n_s, top_s = compress_sides_real(
                    lib, raw_sides, ver, work, table_bits=min(args.table_bits, 20), unified_meta_block=use_meta1
                )
                dict_b = top_s.get("mdl_dict", embedded_dict_len)
                tot_b = ac_bod + side_b
                scale_b = tot_b - dict_b  # True 1 GB scaling bytes (excludes fixed 15-26 KB mdl_dict!)
                if base_tot is None:
                    base_tot = tot_b
                    base_scale = scale_b
                rel = 100.0 * (tot_b - base_tot) / max(base_tot, 1)
                rel_sc = 100.0 * (scale_b - base_scale) / max(base_scale, 1)
                bpb_raw = tot_b * 8.0 / len(raw_xml)
                results.append((name, len(bod), ac_bod, side_b, tot_b, scale_b, bpb_raw, rel, rel_sc, dt_b))
                top3 = ", ".join(f"{k}={sz/1e3:.1f}K" for k, sz in sorted(top_s.items(), key=lambda x: -x[1])[:3])
                print(
                    f"  {name:22s} | bod={len(bod)/1e6:5.2f}MB | ac={ac_bod/1e6:6.3f}MB + side({n_s:2d})={side_b/1e6:5.3f}MB "
                    f"= {tot_b/1e6:6.3f}MB ({rel:+5.2f}% | 1GB_scale={rel_sc:+5.2f}%) | {len(bod)/1024/max(dt_b,1e-6):4.1f} KB/s | [{top3}]",
                    flush=True,
                )

            print("\n" + "-" * 108, flush=True)
            best = min(results, key=lambda x: x[5])  # Rank by true 1 GB scaling bytes!
            print(
                f"  ==> TRUE 1 GB SCALING WINNER: {best[0]} | tot={best[4]:,} B (scale={best[5]:,} B, {best[8]:+.2f}% vs V20+B12v4!) "
                f"| non-dict side share={100.0*(best[3]-(best[4]-best[5]))/best[5]:.1f}% (vs V20's {100.0*(results[0][3]-(results[0][4]-results[0][5]))/results[0][5]:.1f}%!)",
                flush=True,
            )
            print("-" * 108, flush=True)


if __name__ == "__main__":
    main()
