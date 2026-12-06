"""Kaggle CPU-Only (30 GB RAM, NO GPU, NO LM) Full 1x1,000 MB GLOBAL `enwik9` Benchmark.

FAST & MEMORY-SAFE v3:
  - Uses C-compiled 7-Zip `pyppmd` (`Ppmd7Encoder`, ~2-4 MB/s = 30x faster than 256-way BytePredict!)
    with live chunked progress bars & ETAs for ALL side-streams AND `bodies` (`O12 256MB`, `O16 1024MB`).
  - Optional `--cpp-o25` runs Real C++ `cmix` `PPMd O25 (1536 MB)` (~0.09 MB/s, ~60 min on 350 MB).
  - Memory-safe: hashes `raw` with SHA-256, frees `raw` & calls `libc.malloc_trim(0)` before decode/PPMd,
    and prints live RSS memory (GB) at every stage so Kaggle 30 GB CPU never OOMs!

Usage on Kaggle CPU notebook (ZERO GPU quota used!):
    !cd /kaggle/working/hutter-sub100 && git pull origin main
    !python -u /kaggle/working/hutter-sub100/kaggle/run_enwik9_global_cpu.py --versions v18,v19,v20
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import lzma
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np


def ensure_pyppmd():
    try:
        import pyppmd  # noqa: F401
        return
    except ImportError:
        print("[Setup] Installing pyppmd (C 7-Zip PPMd7, 30x faster)...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyppmd"], check=True)


def rss_gb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def trim_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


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
    ki = Path("/kaggle/input")
    if ki.exists():
        for p in ki.rglob("enwik9"):
            if p.is_file() and p.stat().st_size >= 1_000_000_000:
                return p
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


def ppmd7_compress_streaming(data: bytes, order: int, mem_mb: int, label: str = "", verbose: bool = True) -> int:
    """Fast C 7-Zip Ppmd7Encoder (~2-4 MB/s) with live progress bar every 5%."""
    import pyppmd

    n = len(data)
    if n == 0:
        return 0
    order = min(order, 16)
    enc = pyppmd.Ppmd7Encoder(max_order=order, mem_size=mem_mb << 20)
    chunk = max(1 << 20, n // 20)  # ~5% chunks (at least 1 MB)
    out_bytes = 0
    t0 = time.time()
    pos = 0
    while pos < n:
        end = min(pos + chunk, n)
        out_bytes += len(enc.encode(data[pos:end]))
        pos = end
        if verbose and n >= 5_000_000:
            dt = max(time.time() - t0, 1e-6)
            pct = 100.0 * pos / n
            filled = int(pct // 5)
            bar = "#" * filled + "." * (20 - filled)
            mb_s = (pos / 1e6) / dt
            eta_s = dt * (n - pos) / pos if pos < n else 0.0
            bpb_est = out_bytes * 8.0 / pos
            print(
                f"    [{label}] [{bar}] {pct:5.1f}% ({pos/1e6:6.2f}/{n/1e6:6.2f} MB) | "
                f"~{bpb_est:.4f} bpb_s | {mb_s:.2f} MB/s | ETA {eta_s:.0f}s | RSS {rss_gb():.1f}G",
                flush=True,
            )
    out_bytes += len(enc.flush())
    return out_bytes + 8


def score_side_streams(streams: dict[str, bytes]) -> tuple[int, int, dict[str, int]]:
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
        pm = ppmd7_compress_streaming(v, order=12, mem_mb=64, verbose=False)
        b = min(lz, pm)
        winner = "PPMd" if pm < lz else "LZMA"
        lz_tot += lz
        best_tot += b
        breakdown[k] = b
        if len(v) >= 500_000 or idx == n_tot:
            pct = 100.0 * idx / max(n_tot, 1)
            bar = "#" * int(pct // 5) + "." * (20 - int(pct // 5))
            print(
                f"    [Side {idx:2d}/{n_tot:2d}] [{bar}] {k:<16s} raw={len(v)/1e6:6.2f}MB -> {b/1e6:5.2f}MB ({winner}) [{time.time()-t0:.1f}s | RSS {rss_gb():.1f}G]",
                flush=True,
            )
    return lz_tot, best_tot, breakdown


def run_one_version(
    ver: str,
    enwik9_path: Path,
    n_bytes: int,
    raw_sha256: bytes,
    ppmd_configs: list[tuple[int, int]],
    verify_exact: bool = True,
    run_b12: bool = False,
    b12_ppmd_order: int = 0,
    b12_ppmd_mem: int = 4096,
    b12_ppmd_disk: bool = False,
    skip_pyppmd: bool = False,
    work_dir: Path | None = None,
    repo_root: Path | None = None,
) -> dict:
    from src.layer1_v18 import Layer1V18Config, decode_layer1_v18, encode_layer1_v18
    from src.layer1_v19 import Layer1V19Config, decode_layer1_v19, encode_layer1_v19
    from src.layer1_v20 import Layer1V20Config, decode_layer1_v20, encode_layer1_v20

    print(f"\n==========================================================================", flush=True)
    print(f"  RUNNING GLOBAL 1x{n_bytes/1e6:.0f} MB — LAYER 1 {ver.upper()} (CPU ONLY, NO LM) | RSS {rss_gb():.1f}G", flush=True)
    print(f"==========================================================================", flush=True)

    cache_dir = (work_dir / f"cache_{ver}_{n_bytes // 1_000_000}mb") if work_dir else None
    cache_bodies = (cache_dir / "bodies.bin") if cache_dir else None
    cache_meta = (cache_dir / "meta.json") if cache_dir else None

    if cache_bodies and cache_meta and cache_bodies.exists() and cache_meta.exists():
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        if meta.get("sha256") == raw_sha256.hex():
            bodies = cache_bodies.read_bytes()
            n_b = len(bodies)
            enc_s = meta["enc_sec"]
            dec_s = meta["dec_sec"]
            side_lz = meta["side_lzma"]
            side_best = meta["side_best"]
            streams = {"bodies": bodies}
            print(f"  [Cache HIT!] Loaded cached {ver.upper()} bodies ({n_b/1e6:.2f} MB) & side ({side_best/1e6:.2f} MB) in 0.1s!", flush=True)
        else:
            cache_bodies = None

    if not (cache_bodies and cache_meta and cache_bodies.exists() and cache_meta.exists()):
        with open(enwik9_path, "rb") as f:
            raw = f.read(n_bytes)

        print(f"  [1/4] Encoding {n_bytes/1e6:.0f} MB with Layer 1 {ver.upper()}... (RSS {rss_gb():.1f}G)", flush=True)
        t0 = time.time()
        if ver == "v18":
            cfg = Layer1V18Config()
            streams = encode_layer1_v18(raw, cfg, verbose=True)
            enc_s = time.time() - t0
        elif ver == "v19":
            cfg = Layer1V19Config()
            streams = encode_layer1_v19(raw, cfg, verbose=True)
            enc_s = time.time() - t0
        elif ver == "v20":
            cfg = Layer1V20Config()
            streams = encode_layer1_v20(raw, cfg, verbose=True)
            enc_s = time.time() - t0
        else:
            raise ValueError(f"Unknown version: {ver}")

        del raw
        trim_ram()

        dec_s = 0.0
        if verify_exact:
            print(f"  [2/4] Encoded in {enc_s:.1f}s (RSS {rss_gb():.1f}G) -> Verifying 100% SHA-256 bit-exact decode...", flush=True)
            t1 = time.time()
            if ver == "v18":
                dec = decode_layer1_v18(streams, cfg)
            elif ver == "v19":
                dec = decode_layer1_v19(streams, cfg)
            else:
                dec = decode_layer1_v20(streams, cfg)
            dec_s = time.time() - t1
            assert len(dec) == n_bytes and hashlib.sha256(dec).digest() == raw_sha256, f"{ver.upper()} BIT-EXACT FAILED!"
            del dec
            trim_ram()

        bodies = streams["bodies"]
        n_b = len(bodies)
        print(
            f"[{ver.upper()}] 100% BIT-EXACT={verify_exact} | raw={n_bytes:,d} B -> bodies={n_b:,d} B ({n_b/n_bytes*100:.2f}%) | "
            f"enc={enc_s:.1f}s ({n_bytes/1e6/max(enc_s,1e-6):.2f} MB/s) | dec={dec_s:.1f}s ({n_bytes/1e6/max(dec_s,1e-6):.2f} MB/s) | RSS {rss_gb():.1f}G",
            flush=True,
        )

        print(f"  [3/4] Scoring side-streams (Imp #3: best of LZMA-6 vs fast PPMd7 O12)...", flush=True)
        t_s = time.time()
        side_lz, side_best, breakdown = score_side_streams(streams)
        print(
            f"[{ver.upper()} Side-Streams] LZMA-6={side_lz:,d} B -> Imp#3 Best={side_best:,d} B "
            f"({side_best - side_lz:+,d} B) [{time.time()-t_s:.1f}s | RSS {rss_gb():.1f}G]",
            flush=True,
        )
        top_sides = sorted(breakdown.items(), key=lambda x: -x[1])[:12]
        print("  Top 12 side-streams: " + " | ".join(f"{k}={v:,d}" for k, v in top_sides), flush=True)

        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "bodies.bin").write_bytes(bodies)
            (cache_dir / "meta.json").write_text(json.dumps({
                "sha256": raw_sha256.hex(), "enc_sec": enc_s, "dec_sec": dec_s,
                "side_lzma": side_lz, "side_best": side_best,
            }), encoding="utf-8")

        for k in list(streams.keys()):
            if k != "bodies":
                del streams[k]
        trim_ram()

    ppmd_results: dict[str, dict] = {}
    if not skip_pyppmd:
        print(f"  [4/4] Scoring {n_b/1e6:.2f} MB global bodies with fast C PPMd7...", flush=True)
        for order, mem_mb in ppmd_configs:
            key = f"O{order}_{mem_mb}MB"
            tp = time.time()
            pb = ppmd7_compress_streaming(bodies, order=order, mem_mb=mem_mb, label=f"PPMd {key}", verbose=True)
            dt = time.time() - tp
            tot = pb + side_best
            bpb_s = pb * 8.0 / max(n_b, 1)
            bpb_raw = tot * 8.0 / n_bytes
            ppmd_results[key] = {
                "bodies_bytes": pb,
                "total_bytes": tot,
                "bpb_stream": bpb_s,
                "bpb_raw": bpb_raw,
                "sec": dt,
            }
            print(
                f"  ==> [PPMd {key:<10s}] bodies={pb:11,d} B ({bpb_s:.4f} bpb_s) + side={side_best:10,d} B "
                f"= {tot:11,d} B ({tot/1e6:7.3f} MB | {bpb_raw:.4f} bpb_raw) [{dt:.1f}s, {n_b/1e6/max(dt,1e-6):.2f} MB/s]",
                flush=True,
            )
            trim_ram()

    b12_res = None
    if run_b12 and work_dir is not None and repo_root is not None:
        from src.layer4_b12_b14 import run_layer4_b12_b13
        arr_b = np.frombuffer(bodies, dtype=np.uint8)
        tag = f"64L+PPMdO{b12_ppmd_order}({b12_ppmd_mem}MB)" if b12_ppmd_order > 0 else "64L-Standalone"
        print(f"  [B12+B13 v4 {tag}] Running C++17 AVX2 on {n_b/1e6:.2f} MB bodies (RSS {rss_gb():.1f}G)...", flush=True)
        r4 = run_layer4_b12_b13(
            arr_b, table_bits=22, adaptive_tau=7.5, trace_n_bytes=0,
            work_dir=work_dir, repo_root=repo_root,
            stream_ppmd_order=b12_ppmd_order,
            stream_ppmd_mem_mb=b12_ppmd_mem,
            stream_ppmd_use_disk=b12_ppmd_disk,
        )
        b12_bytes = int(round(r4.sse2_bpb * n_b / 8.0))
        b12_tot = b12_bytes + side_best
        b12_res = {
            "backend": r4.backend,
            "sse2_bpb_s": r4.sse2_bpb,
            "bodies_bytes": b12_bytes,
            "total_bytes": b12_tot,
            "bpb_raw": b12_tot * 8.0 / n_bytes,
            "sec": r4.elapsed_sec,
        }
        print(
            f"  ==> [B12v4 {r4.backend}] bodies={b12_bytes:11,d} B ({r4.sse2_bpb:.4f} bpb_s) + side={side_best:10,d} B "
            f"= {b12_tot:11,d} B ({b12_tot/1e6:7.3f} MB | {b12_tot*8/n_bytes:.4f} bpb_raw) [{r4.elapsed_sec:.1f}s]",
            flush=True,
        )

    del bodies, streams
    trim_ram()
    return {
        "version": ver,
        "raw_bytes": n_bytes,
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
    ap.add_argument("--mb", type=int, default=1000, help="MB of enwik9 as ONE global pass (default 1000 = full 1 GB)")
    ap.add_argument("--versions", type=str, default="v18,v19,v20", help="Comma-separated Layer 1 versions")
    ap.add_argument("--orders", type=str, default="12:256,12:1024,16:1024", help="Fast C PPMd7 order:mem_mb list")
    ap.add_argument("--no-verify", action="store_true", help="Skip bit-exact decode check (saves ~3 min/version)")
    ap.add_argument("--run-b12", action="store_true", help="Run C++17 AVX2 64-lane B12+B13 v4 (NO LM)")
    ap.add_argument("--b12-ppmd-order", type=int, default=25, help="In-stream PPMd order fed into B12 Lane 1 (0=off, default 25)")
    ap.add_argument("--b12-ppmd-mem", type=int, default=4096, help="In-stream PPMd memory in MB (default 4096; up to 14000 w/ --b12-ppmd-disk)")
    ap.add_argument("--b12-ppmd-disk", action="store_true", help="Use mmap_to_disk for huge 14 GB PPMd O25")
    ap.add_argument("--skip-pyppmd", action="store_true", help="Skip pyppmd sweep when only running B12+PPMdO25")
    args = ap.parse_args()

    ensure_pyppmd()
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))
    work_dir = Path("/tmp/enwik9_global_cpu") if Path("/tmp").exists() else repo_root / "tmp_cpu_bench"
    work_dir.mkdir(parents=True, exist_ok=True)

    enwik9_path = find_or_download_enwik9(repo_root, work_dir)
    n_bytes = min(args.mb * 1_000_000, enwik9_path.stat().st_size)

    # Stream SHA-256 without holding 1 GB in RAM!
    h = hashlib.sha256()
    rem = n_bytes
    with open(enwik9_path, "rb") as f:
        while rem > 0:
            buf = f.read(min(rem, 16 << 20))
            if not buf:
                break
            h.update(buf)
            rem -= len(buf)
    raw_sha256 = h.digest()
    print(f"[Data] Ready: {n_bytes:,d} B ({n_bytes/1e6:.2f} MB) | sha256={raw_sha256.hex()[:16]}... | RSS {rss_gb():.1f}G", flush=True)

    ppmd_configs = []
    for item in args.orders.split(","):
        o_s, m_s = item.strip().split(":")
        ppmd_configs.append((int(o_s), int(m_s)))

    all_res = []
    for ver in [v.strip().lower() for v in args.versions.split(",") if v.strip()]:
        res = run_one_version(
            ver, enwik9_path, n_bytes, raw_sha256, ppmd_configs,
            verify_exact=not args.no_verify,
            run_b12=args.run_b12,
            b12_ppmd_order=args.b12_ppmd_order,
            b12_ppmd_mem=args.b12_ppmd_mem,
            b12_ppmd_disk=args.b12_ppmd_disk,
            skip_pyppmd=args.skip_pyppmd,
            work_dir=work_dir,
            repo_root=repo_root,
        )
        all_res.append(res)

    print("\n==========================================================================", flush=True)
    print(f"  FINAL GLOBAL 1x{n_bytes/1e6:.0f} MB enwik9 PRE-LLM SCOREBOARD (NO LM!)", flush=True)
    print("==========================================================================", flush=True)
    for r in all_res:
        parts = [f"  {r['version'].upper():<4s} | bodies={r['bodies_raw']/1e6:6.2f} MB | side={r['side_best']/1e6:6.2f} MB"]
        if r["ppmd"]:
            best_k, best_v = min(r["ppmd"].items(), key=lambda kv: kv[1]["total_bytes"])
            parts.append(f"PPMd({best_k})={best_v['total_bytes']/1e6:7.3f} MB ({best_v['bpb_raw']:.4f} bpb)")
        if r["b12_standalone"]:
            b4 = r["b12_standalone"]
            parts.append(f"B12v4={b4['total_bytes']/1e6:7.3f} MB ({b4['bpb_raw']:.4f} bpb)")
        print(" | ".join(parts), flush=True)
    out_json = work_dir / "enwik9_global_cpu_results.json"
    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"[Saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
