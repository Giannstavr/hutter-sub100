"""Kaggle CPU-Only (30 GB RAM, NO GPU, NO LM) Full 1x1,000 MB GLOBAL `enwik9` Benchmark.

Compares Layer 1 V18 vs V19 vs V20 as ONE SINGLE GLOBAL 1,000,000,000-byte stream
(all 243,425 articles reordered globally, 1 global mdl_dict, 1 global boilerplate/taxo table!):
  1. Verifies 100% BIT-EXACT round-trip on full 1 GB (or --mb N for quick tests).
  2. Compresses every side-stream with Imp #3 (best of LZMA-6 vs Real C++ PPMd O12).
  3. Scores `bodies` with Real C++ PPMd across O12 (256 MB), O16 (1024 MB), O20 (1536 MB), O25 (1536 MB).
  4. Optional `--run-b12` runs standalone C++17 AVX2 Layer 4 B12+B13 v3 (NO LM!) on the best Layer 1.

Usage on Kaggle CPU notebook (ZERO GPU quota used!):
    !git clone https://github.com/Giannstavr/hutter-sub100.git /kaggle/working/hutter-sub100 || (cd /kaggle/working/hutter-sub100 && git pull)
    !python -u /kaggle/working/hutter-sub100/kaggle/run_enwik9_global_cpu.py --versions v18,v19,v20
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import lzma
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Fast Standalone C++ PPMd Scorer (supports O12..O25 up to 1.5+ GB RAM!)
# ---------------------------------------------------------------------------
_PPMD_SCORER_CPP = r"""
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "ppmd.h"

ByteModel::ByteModel(const std::vector<bool>& vocab)
    : ex(0), top_(255), mid_(0), bot_(0), vocab_(vocab), probs_(1.0f / 256.0f, 256) {}
const std::valarray<float>& ByteModel::BytePredict() { return probs_; }
std::valarray<float>& ByteModel::Predict() { return probs_; }
void ByteModel::Perceive(int) {}
void ByteModel::ByteUpdate() {}

namespace PPMD {
extern bool mmap_to_disk;
}

extern "C" {

double score_ppmd_stream(const uint8_t* data, int64_t n, int order, int mem_mb, int verbose) {
    if (n <= 0) return 0.0;
    PPMD::mmap_to_disk = false;
    unsigned int byte_ctx = 0;
    std::vector<bool> vocab(256, true);
    PPMD::PPMD ppmd(order, mem_mb, byte_ctx, vocab);

    double total_bits = 0.0;
    const double inv_ln2 = 1.0 / std::log(2.0);
    float cur_p[256];
    for (int j = 0; j < 256; ++j) cur_p[j] = 1.0f / 256.0f;

    auto t0 = std::chrono::steady_clock::now();
    int64_t step = (n >= 20) ? (n / 20) : n;
    int64_t next_report = step;

    for (int64_t i = 0; i < n; ++i) {
        uint8_t b = data[i];
        float p = cur_p[b];
        if (p < 1e-9f) p = 1e-9f;
        total_bits += -std::log((double)p) * inv_ln2;

        byte_ctx = b;
        ppmd.Perceive(b);
        ppmd.ByteUpdate();
        const auto& probs = ppmd.BytePredict();
        for (int j = 0; j < 256; ++j) cur_p[j] = probs[j];

        if (verbose && (i + 1 >= next_report || i + 1 == n)) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double pct = 100.0 * (double)(i + 1) / (double)n;
            int filled = (int)(pct / 5.0 + 0.5);
            char bar[21];
            for (int k = 0; k < 20; ++k) bar[k] = (k < filled) ? '#' : '.';
            bar[20] = '\0';
            double mb_s = ((double)(i + 1) / 1e6) / (dt > 1e-6 ? dt : 1e-6);
            double eta_s = (dt > 1e-6 && i + 1 < n) ? dt * ((double)(n - i - 1) / (double)(i + 1)) : 0.0;
            double bpb = total_bits / (double)(i + 1);
            std::printf(
                "    [PPMd O%d %dMB] [%s] %5.1f%% (%6.2f/%6.2f MB) | %.4f bpb_s | %.2f MB/s | ETA %.1fm\n",
                order, mem_mb, bar, pct, (double)(i + 1) / 1e6, (double)n / 1e6, bpb, mb_s, eta_s / 60.0
            );
            std::fflush(stdout);
            next_report += step;
        }
    }
    return total_bits;
}

} // extern "C"
"""


def compile_ppmd_scorer(work_dir: Path, repo_root: Path) -> ctypes.CDLL:
    so_path = work_dir / "libppmd_scorer_cpu_v2.so"
    if not so_path.exists():
        ppmd_dir = repo_root / "src" / "cpp_ppmd"
        if not (ppmd_dir / "ppmd.cpp").exists():
            raise FileNotFoundError(f"Missing {ppmd_dir / 'ppmd.cpp'}")
        cpp_file = work_dir / "ppmd_scorer_cpu_v2.cpp"
        cpp_file.write_text(_PPMD_SCORER_CPP, encoding="utf-8")
        cmd = [
            "g++", "-O3", "-march=native", "-shared", "-fPIC", "-std=c++17",
            f"-I{ppmd_dir}",
            str(ppmd_dir / "ppmd.cpp"),
            str(cpp_file),
            "-o", str(so_path),
        ]
        print(f"[Build] Compiling Real C++ PPMd scorer (src/cpp_ppmd)...", flush=True)
        subprocess.run(cmd, check=True)
        print(f"[Build] Compiled {so_path} OK!", flush=True)
    lib = ctypes.CDLL(str(so_path))
    lib.score_ppmd_stream.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.score_ppmd_stream.restype = ctypes.c_double
    return lib


def find_or_download_enwik9(repo_root: Path, work_dir: Path) -> Path:
    candidates = [
        repo_root / "data" / "enwik9",
        Path("/kaggle/input/enwik9/enwik9"),
        Path("/kaggle/input/hutter-prize-enwik9/enwik9"),
        Path("/kaggle/working/enwik9"),
        work_dir / "enwik9",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size >= 1_000_000_000:
            return p
    # Also scan /kaggle/input recursively for any 1 GB enwik9 file
    ki = Path("/kaggle/input")
    if ki.exists():
        for p in ki.rglob("enwik9"):
            if p.is_file() and p.stat().st_size >= 1_000_000_000:
                return p
    # Download directly from Matt Mahoney's Hutter Prize mirror
    zip_path = work_dir / "enwik9.zip"
    out_path = work_dir / "enwik9"
    print("[Data] Downloading enwik9.zip (~322 MB) from mattmahoney.net...", flush=True)
    t0 = time.time()
    urllib.request.urlretrieve("http://mattmahoney.net/dc/enwik9.zip", zip_path)
    print(f"[Data] Downloaded in {time.time() - t0:.1f}s. Unzipping...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract("enwik9", path=work_dir)
    zip_path.unlink(missing_ok=True)
    return out_path


def score_ppmd_bytes(lib: ctypes.CDLL | None, data: bytes, order: int, mem_mb: int, verbose: bool = False) -> int:
    if not data:
        return 0
    if lib is not None:
        arr = np.frombuffer(data, dtype=np.uint8)
        bits = lib.score_ppmd_stream(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(arr), order, mem_mb, 1 if verbose else 0
        )
        return int((bits + 7.999999) // 8) + 8
    import pyppmd
    return len(pyppmd.compress(data, max_order=min(order, 16), mem_size=mem_mb << 20)) + 8


def score_side_streams(lib: ctypes.CDLL | None, streams: dict[str, bytes]) -> tuple[int, int, dict[str, int]]:
    lz_tot = 0
    best_tot = 0
    breakdown: dict[str, int] = {}
    items = [(k, v) for k, v in sorted(streams.items()) if k != "bodies"]
    n_tot = len(items)
    t0 = time.time()
    for idx, (k, v) in enumerate(items, 1):
        if not v:
            breakdown[k] = 0
            continue
        lz = len(lzma.compress(v, preset=6))
        pm = score_ppmd_bytes(lib, v, order=12, mem_mb=64, verbose=False)
        b = min(lz, pm)
        winner = "PPMd" if pm < lz else "LZMA"
        lz_tot += lz
        best_tot += b
        breakdown[k] = b
        if len(v) >= 200_000 or idx == n_tot:
            pct = 100.0 * idx / max(n_tot, 1)
            bar = "#" * int(pct // 5) + "." * (20 - int(pct // 5))
            print(
                f"    [Side {idx:2d}/{n_tot:2d}] [{bar}] {k:<16s} raw={len(v)/1e6:6.2f}MB -> {b/1e6:5.2f}MB ({winner}) [{time.time()-t0:.1f}s]",
                flush=True,
            )
    return lz_tot, best_tot, breakdown


def run_one_version(
    ver: str,
    raw: bytes,
    ppmd_lib: ctypes.CDLL | None,
    ppmd_configs: list[tuple[int, int]],
    verify_exact: bool = True,
    run_b12: bool = False,
    work_dir: Path | None = None,
    repo_root: Path | None = None,
) -> dict:
    from src.layer1_v18 import Layer1V18Config, decode_layer1_v18, encode_layer1_v18
    from src.layer1_v19 import Layer1V19Config, decode_layer1_v19, encode_layer1_v19
    from src.layer1_v20 import Layer1V20Config, decode_layer1_v20, encode_layer1_v20

    print(f"\n==========================================================================", flush=True)
    print(f"  RUNNING GLOBAL 1x{len(raw)/1e6:.0f} MB — LAYER 1 {ver.upper()} (CPU ONLY, NO LM)", flush=True)
    print(f"==========================================================================", flush=True)

    print(f"  [1/4] Encoding {len(raw)/1e6:.0f} MB with Layer 1 {ver.upper()}...", flush=True)
    t0 = time.time()
    if ver == "v18":
        cfg = Layer1V18Config()
        streams = encode_layer1_v18(raw, cfg, verbose=True)
        enc_s = time.time() - t0
        if verify_exact:
            print(f"  [2/4] Encoded in {enc_s:.1f}s -> Verifying 100% bit-exact decode...", flush=True)
            t1 = time.time()
            dec = decode_layer1_v18(streams, cfg)
            dec_s = time.time() - t1
            assert dec == raw, "V18 BIT-EXACT FAILED!"
            del dec
        else:
            dec_s = 0.0
    elif ver == "v19":
        cfg = Layer1V19Config()
        streams = encode_layer1_v19(raw, cfg, verbose=True)
        enc_s = time.time() - t0
        if verify_exact:
            print(f"  [2/4] Encoded in {enc_s:.1f}s -> Verifying 100% bit-exact decode...", flush=True)
            t1 = time.time()
            dec = decode_layer1_v19(streams, cfg)
            dec_s = time.time() - t1
            assert dec == raw, "V19 BIT-EXACT FAILED!"
            del dec
        else:
            dec_s = 0.0
    elif ver == "v20":
        cfg = Layer1V20Config()
        streams = encode_layer1_v20(raw, cfg, verbose=True)
        enc_s = time.time() - t0
        if verify_exact:
            print(f"  [2/4] Encoded in {enc_s:.1f}s -> Verifying 100% bit-exact decode...", flush=True)
            t1 = time.time()
            dec = decode_layer1_v20(streams, cfg)
            dec_s = time.time() - t1
            assert dec == raw, "V20 BIT-EXACT FAILED!"
            del dec
        else:
            dec_s = 0.0
    else:
        raise ValueError(f"Unknown version: {ver}")

    gc.collect()
    bodies = streams["bodies"]
    n_b = len(bodies)
    print(
        f"[{ver.upper()}] 100% BIT-EXACT={verify_exact} | raw={len(raw):,d} B -> bodies={n_b:,d} B ({n_b/len(raw)*100:.2f}%) | "
        f"enc={enc_s:.1f}s ({len(raw)/1e6/max(enc_s,1e-6):.2f} MB/s) | dec={dec_s:.1f}s ({len(raw)/1e6/max(dec_s,1e-6):.2f} MB/s)",
        flush=True,
    )

    t_s = time.time()
    side_lz, side_best, breakdown = score_side_streams(ppmd_lib, streams)
    print(
        f"[{ver.upper()} Side-Streams] LZMA-6={side_lz:,d} B -> Imp#3 Best={side_best:,d} B "
        f"({side_best - side_lz:+,d} B) [{time.time()-t_s:.1f}s]",
        flush=True,
    )
    top_sides = sorted(breakdown.items(), key=lambda x: -x[1])[:12]
    print("  Top 12 side-streams: " + " | ".join(f"{k}={v:,d}" for k, v in top_sides), flush=True)

    # Free side-stream buffers before big PPMd runs
    for k in list(streams.keys()):
        if k != "bodies":
            del streams[k]
    gc.collect()

    ppmd_results: dict[str, dict] = {}
    for order, mem_mb in ppmd_configs:
        print(f"  -> Scoring {n_b/1e6:.2f} MB bodies with Real C++ PPMd O{order} ({mem_mb} MB)...", flush=True)
        tp = time.time()
        pb = score_ppmd_bytes(ppmd_lib, bodies, order=order, mem_mb=mem_mb, verbose=True)
        dt = time.time() - tp
        tot = pb + side_best
        bpb_s = pb * 8.0 / max(n_b, 1)
        bpb_raw = tot * 8.0 / len(raw)
        key = f"O{order}_{mem_mb}MB"
        ppmd_results[key] = {
            "bodies_bytes": pb,
            "total_bytes": tot,
            "bpb_stream": bpb_s,
            "bpb_raw": bpb_raw,
            "sec": dt,
        }
        print(
            f"  [PPMd {key:<10s}] bodies={pb:11,d} B ({bpb_s:.4f} bpb_s) + side={side_best:10,d} B "
            f"= {tot:11,d} B ({tot/1e6:7.3f} MB | {bpb_raw:.4f} bpb_raw) [{dt:.1f}s, {n_b/1e6/max(dt,1e-6):.2f} MB/s]",
            flush=True,
        )

    b12_res = None
    if run_b12 and work_dir is not None and repo_root is not None:
        from src.layer4_b12_b14 import run_layer4_b12_b13
        arr_b = np.frombuffer(bodies, dtype=np.uint8)
        r4 = run_layer4_b12_b13(
            arr_b, table_bits=22, adaptive_tau=7.5, trace_n_bytes=0,
            work_dir=work_dir, repo_root=repo_root,
        )
        b12_bytes = int(round(r4.sse2_bpb * n_b / 8.0))
        b12_tot = b12_bytes + side_best
        b12_res = {
            "sse2_bpb_s": r4.sse2_bpb,
            "bodies_bytes": b12_bytes,
            "total_bytes": b12_tot,
            "bpb_raw": b12_tot * 8.0 / len(raw),
            "sec": r4.elapsed_sec,
        }
        print(
            f"  [B12+B13 v3 NO-LM] bodies={b12_bytes:11,d} B ({r4.sse2_bpb:.4f} bpb_s) + side={side_best:10,d} B "
            f"= {b12_tot:11,d} B ({b12_tot/1e6:7.3f} MB | {b12_tot*8/len(raw):.4f} bpb_raw) [{r4.elapsed_sec:.1f}s]",
            flush=True,
        )

    del bodies, streams
    gc.collect()
    return {
        "version": ver,
        "raw_bytes": len(raw),
        "bodies_raw": n_b,
        "enc_sec": enc_s,
        "dec_sec": dec_s,
        "side_lzma": side_lz,
        "side_best": side_best,
        "ppmd": ppmd_results,
        "b12_standalone": b12_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=1000, help="MB of enwik9 to run as ONE global pass (default 1000 = full 1 GB)")
    ap.add_argument("--versions", type=str, default="v18,v19,v20", help="Comma-separated Layer 1 versions to compare")
    ap.add_argument("--orders", type=str, default="12:256,16:1024,20:1536,25:1536", help="PPMd order:mem_mb list")
    ap.add_argument("--no-verify", action="store_true", help="Skip bit-exact decode check (faster)")
    ap.add_argument("--run-b12", action="store_true", help="Also run standalone C++17 AVX2 B12+B13 v3 (NO LM) on each version")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))
    work_dir = Path("/tmp/enwik9_global_cpu") if Path("/tmp").exists() else repo_root / "tmp_cpu_bench"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Try compiling real C++ cmix PPMd (works on Kaggle Linux); fall back to pyppmd on Windows
    ppmd_lib = None
    try:
        ppmd_lib = compile_ppmd_scorer(work_dir, repo_root)
    except Exception as e:
        print(f"[Warn] C++ PPMd compile unavailable ({e}); falling back to pyppmd (caps at O16).", flush=True)

    enwik9_path = find_or_download_enwik9(repo_root, work_dir)
    n_bytes = min(args.mb * 1_000_000, enwik9_path.stat().st_size)
    print(f"[Data] Reading {n_bytes:,d} B ({n_bytes/1e6:.2f} MB) from {enwik9_path}...", flush=True)
    with open(enwik9_path, "rb") as f:
        raw = f.read(n_bytes)

    ppmd_configs = []
    for item in args.orders.split(","):
        o_s, m_s = item.strip().split(":")
        ppmd_configs.append((int(o_s), int(m_s)))

    all_res = []
    for ver in [v.strip().lower() for v in args.versions.split(",") if v.strip()]:
        res = run_one_version(
            ver, raw, ppmd_lib, ppmd_configs,
            verify_exact=not args.no_verify,
            run_b12=args.run_b12,
            work_dir=work_dir,
            repo_root=repo_root,
        )
        all_res.append(res)

    print("\n==========================================================================", flush=True)
    print(f"  FINAL GLOBAL 1x{n_bytes/1e6:.0f} MB enwik9 PRE-LLM SCOREBOARD (NO LM!)", flush=True)
    print("==========================================================================", flush=True)
    for r in all_res:
        best_k, best_v = min(r["ppmd"].items(), key=lambda kv: kv[1]["total_bytes"])
        print(
            f"  {r['version'].upper():<4s} | bodies={r['bodies_raw']/1e6:6.2f} MB | side={r['side_best']/1e6:6.2f} MB | "
            f"Best PPMd ({best_k}) = {best_v['total_bytes']:11,d} B ({best_v['total_bytes']/1e6:7.3f} MB, {best_v['bpb_raw']:.4f} bpb) | "
            f"enc={r['enc_sec']:.0f}s dec={r['dec_sec']:.0f}s",
            flush=True,
        )
    out_json = work_dir / "enwik9_global_cpu_results.json"
    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"[Saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
