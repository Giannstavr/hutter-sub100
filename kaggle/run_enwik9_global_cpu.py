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


def ppmd7_compress_streaming(
    data: bytes,
    order: int,
    mem_mb: int,
    label: str = "",
    verbose: bool = True,
    return_blob: bool = False,
) -> int | tuple[int, bytes]:
    """Fast C 7-Zip Ppmd7Encoder (~2-4 MB/s) with live progress bar every 5%."""
    import pyppmd

    n = len(data)
    if n == 0:
        return (0, b"") if return_blob else 0
    order = min(order, 16)
    enc = pyppmd.Ppmd7Encoder(max_order=order, mem_size=mem_mb << 20)
    chunk = max(1 << 20, n // 20)  # ~5% chunks (at least 1 MB)
    out_bytes = 0
    blobs: list[bytes] = [] if return_blob else []
    t0 = time.time()
    pos = 0
    while pos < n:
        end = min(pos + chunk, n)
        c_out = enc.encode(data[pos:end])
        out_bytes += len(c_out)
        if return_blob:
            blobs.append(c_out)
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
    f_out = enc.flush()
    out_bytes += len(f_out)
    if return_blob:
        blobs.append(f_out)
        return out_bytes + 8, b"".join(blobs)
    return out_bytes + 8


def score_side_streams(
    streams: dict[str, bytes],
    run_b12_sides: bool = False,
    b12_side_min_bytes: int = 500_000,
    b12_side_ppmd_order: int = 25,
    b12_side_ppmd_mem: int = 1024,
    b12_side_table_bits: int = 21,
    work_dir: Path | None = None,
    repo_root: Path | None = None,
    save_sides_dir: Path | None = None,
    save_sides_raw_dir: Path | None = None,
) -> tuple[int, int, int, dict[str, dict]]:
    """Score & save all V20 side-streams (raw + winning compressed file: LZMA-6, PPMd7 O12/O16, or real B12v4+PPMdO25 .b12!)."""
    lz_tot = 0
    imp3_tot = 0
    b12_tot = 0
    breakdown: dict[str, dict] = {}
    items = [(k, v) for k, v in sorted(streams.items()) if k != "bodies"]
    n_tot = len(items)
    t0 = time.time()
    if save_sides_dir is not None:
        save_sides_dir.mkdir(parents=True, exist_ok=True)
    if save_sides_raw_dir is not None:
        save_sides_raw_dir.mkdir(parents=True, exist_ok=True)

    run_layer4_b12_b13 = None
    if run_b12_sides and work_dir is not None and repo_root is not None:
        from src.codec.layer4_b12_b14 import run_layer4_b12_b13 as _rl4
        run_layer4_b12_b13 = _rl4

    for idx, (k, v) in enumerate(items, 1):
        if not v:
            breakdown[k] = {"raw": 0, "lzma": 0, "ppmd": 0, "imp3": 0, "b12": 0, "best": 0, "winner": "empty", "file": ""}
            continue
        if save_sides_raw_dir is not None:
            (save_sides_raw_dir / f"{k}.bin").write_bytes(v)

        lz_blob = lzma.compress(v, preset=6)
        lz = len(lz_blob)
        pm_order = 16 if len(v) >= 2_000_000 else 12
        pm_mem = 256 if len(v) >= 2_000_000 else 64
        pm, pm_blob = ppmd7_compress_streaming(v, order=pm_order, mem_mb=pm_mem, verbose=False, return_blob=True)
        imp3_b = min(lz, pm)
        winner = f"PPMdO{pm_order}" if pm < lz else "LZMA"

        best_b = imp3_b
        b12_b = imp3_b
        saved_file = ""
        b12_tmp_path = (save_sides_dir / f"{k}.b12") if (save_sides_dir is not None and run_layer4_b12_b13 is not None and len(v) >= b12_side_min_bytes) else None

        if run_layer4_b12_b13 is not None and len(v) >= b12_side_min_bytes:
            arr_s = np.frombuffer(v, dtype=np.uint8)
            eff_side_mem = min(b12_side_ppmd_mem, max(64, int(len(v) // 100_000) * 16))
            eff_tb = 18 if len(v) < 200_000 else (20 if len(v) < 1_000_000 else b12_side_table_bits)
            r_s = run_layer4_b12_b13(
                arr_s, table_bits=eff_tb, adaptive_tau=7.5, trace_n_bytes=0,
                work_dir=work_dir, repo_root=repo_root,
                stream_ppmd_order=b12_side_ppmd_order,
                stream_ppmd_mem_mb=eff_side_mem,
                stream_ppmd_use_disk=False,
                out_ac_path=b12_tmp_path,
            )
            b12_b = r_s.ac_bytes if (r_s.ac_bytes > 0) else (int(round(r_s.sse2_bpb * len(v) / 8.0)) + 16)
            if b12_b < best_b:
                best_b = b12_b
                winner = f"B12v4+O{b12_side_ppmd_order}"
                saved_file = b12_tmp_path.name if b12_tmp_path is not None else ""
            elif b12_tmp_path is not None and b12_tmp_path.exists():
                b12_tmp_path.unlink()

        if save_sides_dir is not None and not saved_file:
            if pm < lz:
                fname = f"{k}.ppmd7_o{pm_order}_m{pm_mem}"
                (save_sides_dir / fname).write_bytes(pm_blob)
                saved_file = fname
            else:
                fname = f"{k}.xz"
                (save_sides_dir / fname).write_bytes(lz_blob)
                saved_file = fname
        del lz_blob, pm_blob

        lz_tot += lz
        imp3_tot += imp3_b
        b12_tot += best_b
        breakdown[k] = {
            "raw": len(v), "lzma": lz, "ppmd": pm, "imp3": imp3_b,
            "b12": b12_b, "best": best_b, "winner": winner, "file": saved_file,
        }
        if len(v) >= b12_side_min_bytes or idx == n_tot:
            pct = 100.0 * idx / max(n_tot, 1)
            bar = "#" * int(pct // 5) + "." * (20 - int(pct // 5))
            d_str = f" (B12 {best_b - imp3_b:+,d} B)" if best_b < imp3_b else ""
            print(
                f"    [Side {idx:2d}/{n_tot:2d}] [{bar}] {k:<16s} raw={len(v)/1e6:6.2f}MB -> {best_b/1e6:5.2f}MB ({winner}){d_str} [{time.time()-t0:.1f}s | RSS {rss_gb():.1f}G]",
                flush=True,
            )
    return lz_tot, imp3_tot, b12_tot, breakdown


def find_sides_raw_dir(repo_root: Path) -> Path | None:
    """Auto-discover a populated `sides_raw` directory across Kaggle working/input and local data/."""
    roots = [Path("/kaggle/working"), Path("/kaggle/input"), repo_root / "data"]
    candidates: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("sides_raw"):
            if p.is_dir() and any(p.glob("*.bin")):
                candidates.append(p)
    if not candidates:
        return None
    # Prefer the candidate with the most .bin files (full V20 has 74 non-empty streams)
    candidates.sort(key=lambda d: len(list(d.glob("*.bin"))), reverse=True)
    return candidates[0]


def run_one_version(
    ver: str,
    enwik9_path: Path,
    n_bytes: int,
    raw_sha256: bytes,
    ppmd_configs: list[tuple[int, int]],
    verify_exact: bool = True,
    run_b12: bool = False,
    run_b12_sides: bool = False,
    b12_side_min_bytes: int = 500_000,
    b12_side_ppmd_order: int = 25,
    b12_side_ppmd_mem: int = 1024,
    side_squeeze_v2: bool = False,
    b12_table_bits: int = 24,
    b12_ppmd_order: int = 0,
    b12_ppmd_mem: int = 8192,
    b12_ppmd_disk: bool = False,
    skip_pyppmd: bool = False,
    work_dir: Path | None = None,
    save_dir: Path | None = None,
    repo_root: Path | None = None,
) -> dict:
    from src.preproc.layer1_v18 import Layer1V18Config, decode_layer1_v18, encode_layer1_v18
    from src.preproc.layer1_v19 import Layer1V19Config, decode_layer1_v19, encode_layer1_v19
    from src.preproc.layer1_v20 import Layer1V20Config, decode_layer1_v20, encode_layer1_v20

    print(f"\n==========================================================================", flush=True)
    print(f"  RUNNING GLOBAL 1x{n_bytes/1e6:.0f} MB — LAYER 1 {ver.upper()} (CPU ONLY, NO LM) | RSS {rss_gb():.1f}G", flush=True)
    print(f"==========================================================================", flush=True)

    persist_root = save_dir if save_dir is not None else work_dir
    cache_dir = (persist_root / f"cache_{ver}_{n_bytes // 1_000_000}mb") if persist_root else None
    cache_bodies = (cache_dir / "bodies.bin") if cache_dir else None
    cache_meta = (cache_dir / "meta.json") if cache_dir else None
    sides_dir = (cache_dir / "sides_compressed") if cache_dir else None
    sides_raw_dir = (cache_dir / "sides_raw") if cache_dir else None

    cache_hit = False
    side_imp3 = 0
    side_breakdown: dict[str, dict] = {}
    if cache_bodies and cache_meta and cache_bodies.exists() and cache_meta.exists():
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        # Only reuse cache if b12_sides & side_squeeze_v2 requirements are already satisfied in cache!
        if (
            meta.get("sha256") == raw_sha256.hex()
            and (not run_b12_sides or meta.get("has_b12_sides", False))
            and (not side_squeeze_v2 or meta.get("has_side_squeeze_v2", False))
        ):
            bodies = cache_bodies.read_bytes()
            n_b = len(bodies)
            enc_s = meta["enc_sec"]
            dec_s = meta["dec_sec"]
            side_lz = meta["side_lzma"]
            side_imp3 = meta.get("side_imp3", meta["side_best"])
            side_best = meta["side_best"]
            side_breakdown = meta.get("side_breakdown", {})
            streams = {"bodies": bodies}
            cache_hit = True
            print(f"  [Cache HIT!] Loaded cached {ver.upper()} bodies ({n_b/1e6:.2f} MB) & side ({side_best/1e6:.2f} MB) from {cache_dir}!", flush=True)

    if not cache_hit:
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

        side_streams_to_score = streams
        if side_squeeze_v2:
            from src.preproc.side_stream_squeeze import decode_side_streams_v2, encode_side_streams_v2

            orig_sides = {k: v for k, v in streams.items() if k != "bodies" and len(v) > 0}
            if sides_raw_dir is not None:
                sides_raw_dir.mkdir(parents=True, exist_ok=True)
                for k, v in orig_sides.items():
                    (sides_raw_dir / f"{k}.bin").write_bytes(v)
            t_sq = time.time()
            sq_sides = encode_side_streams_v2(orig_sides)
            rec_sides = decode_side_streams_v2(sq_sides)
            assert set(rec_sides.keys()) == set(orig_sides.keys()) and all(
                rec_sides[k] == orig_sides[k] for k in orig_sides
            ), "Side Squeeze v2 BIT-EXACT CHECK FAILED!"
            del rec_sides
            print(
                f"  [Side Squeeze v2] 100% BIT-EXACT VERIFIED! {len(orig_sides)} -> {len(sq_sides)} streams in {time.time()-t_sq:.1f}s",
                flush=True,
            )
            side_streams_to_score = sq_sides

        side_mode = f"LZMA-6 vs PPMd7 O12/O16 vs B12v4+PPMdO{b12_side_ppmd_order} (>= {b12_side_min_bytes//1000} KB)" if run_b12_sides else "LZMA-6 vs PPMd7 O12/O16"
        if side_squeeze_v2:
            side_mode = "SqueezeV2 + " + side_mode
        print(f"  [3/4] Scoring & saving side-streams ({side_mode})...", flush=True)
        t_s = time.time()
        side_lz, side_imp3, side_best, side_breakdown = score_side_streams(
            side_streams_to_score,
            run_b12_sides=run_b12_sides,
            b12_side_min_bytes=b12_side_min_bytes,
            b12_side_ppmd_order=b12_side_ppmd_order,
            b12_side_ppmd_mem=b12_side_ppmd_mem,
            work_dir=work_dir,
            repo_root=repo_root,
            save_sides_dir=sides_dir,
            save_sides_raw_dir=(cache_dir / "sides_v2_raw") if (side_squeeze_v2 and cache_dir) else sides_raw_dir,
        )
        print(
            f"[{ver.upper()} Side-Streams] LZMA-6={side_lz:,d} B -> Imp#3={side_imp3:,d} B -> Best={side_best:,d} B "
            f"(B12v4 gain: {side_best - side_imp3:+,d} B, total vs LZMA: {side_best - side_lz:+,d} B) [{time.time()-t_s:.1f}s | RSS {rss_gb():.1f}G]",
            flush=True,
        )
        top_sides = sorted(side_breakdown.items(), key=lambda x: -x[1]["best"])[:12]
        print("  Top 12 side-streams: " + " | ".join(f"{k}={v['best']:,d}({v['winner']})" for k, v in top_sides), flush=True)

        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "bodies.bin").write_bytes(bodies)
            (cache_dir / "meta.json").write_text(json.dumps({
                "sha256": raw_sha256.hex(), "enc_sec": enc_s, "dec_sec": dec_s,
                "side_lzma": side_lz, "side_imp3": side_imp3, "side_best": side_best,
                "has_b12_sides": run_b12_sides, "has_side_squeeze_v2": side_squeeze_v2, "side_breakdown": side_breakdown,
            }, indent=2), encoding="utf-8")
            print(f"  [Saved V20 bodies + packed side-streams -> {cache_dir}]", flush=True)

        for k in list(streams.keys()):
            if k != "bodies":
                del streams[k]
        trim_ram()

    ppmd_results: dict[str, dict] = {}
    if not skip_pyppmd:
        print(f"  [4/4] Scoring & saving {n_b/1e6:.2f} MB global bodies with fast C PPMd7...", flush=True)
        for order, mem_mb in ppmd_configs:
            key = f"O{order}_{mem_mb}MB"
            tp = time.time()
            pb, pb_blob = ppmd7_compress_streaming(bodies, order=order, mem_mb=mem_mb, label=f"PPMd {key}", verbose=True, return_blob=True)
            if cache_dir:
                (cache_dir / f"bodies_ppmd_{key}.ppmd7").write_bytes(pb_blob)
            del pb_blob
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
        from src.codec.layer4_b12_b14 import run_layer4_b12_b13
        arr_b = np.frombuffer(bodies, dtype=np.uint8)
        tag = f"64L(tb={b12_table_bits})+PPMdO{b12_ppmd_order}({b12_ppmd_mem}MB)" if b12_ppmd_order > 0 else f"64L(tb={b12_table_bits})-Standalone"
        out_ac = (cache_dir / f"bodies_b12v4_o{b12_ppmd_order}.b12") if cache_dir else None
        out_pb = (cache_dir / "prelm_byte_bits_u8.bin") if cache_dir else None
        out_pd = (cache_dir / "ppmd_byte_diag_u8.bin") if cache_dir else None
        print(f"  [B12+B13 v4 {tag}] Running C++17 AVX2 + REAL Arithmetic Coder on {n_b/1e6:.2f} MB bodies (RSS {rss_gb():.1f}G)...", flush=True)
        r4 = run_layer4_b12_b13(
            arr_b, table_bits=b12_table_bits, adaptive_tau=7.5, trace_n_bytes=0,
            work_dir=work_dir, repo_root=repo_root,
            stream_ppmd_order=b12_ppmd_order,
            stream_ppmd_mem_mb=b12_ppmd_mem,
            stream_ppmd_use_disk=b12_ppmd_disk,
            out_ac_path=out_ac,
            out_prelm_bits_path=out_pb,
            out_ppmd_diag_path=out_pd,
        )
        b12_bytes = r4.ac_bytes if r4.ac_bytes > 0 else int(round(r4.sse2_bpb * n_b / 8.0))
        b12_tot = b12_bytes + side_best

        # Compute exact per-byte Pre-LM & PPMd O25 easy-vs-hard diagnostic histogram!
        diag_summary = {}
        if out_pb and out_pb.exists() and out_pd and out_pd.exists():
            pb_arr = np.fromfile(out_pb, dtype=np.uint8)
            pd_arr = np.fromfile(out_pd, dtype=np.uint8)
            ppmd_top1_rate = float(np.mean((pd_arr & 0x80) != 0))
            ppmd_bits_f = (pd_arr & 0x7F).astype(np.float32) * (1.0 / 16.0)
            prelm_bits_f = pb_arr.astype(np.float32) * (1.0 / 32.0)
            diag_summary = {
                "ppmd_top1_hit_rate": ppmd_top1_rate,
                "ppmd_mean_bpb_s": float(ppmd_bits_f.mean()),
                "prelm_mean_bpb_s": float(prelm_bits_f.mean()),
                "frac_prelm_lt_0.25b": float(np.mean(prelm_bits_f < 0.25)),
                "frac_prelm_lt_0.50b": float(np.mean(prelm_bits_f < 0.50)),
                "frac_prelm_lt_1.00b": float(np.mean(prelm_bits_f < 1.00)),
                "frac_prelm_gt_2.00b": float(np.mean(prelm_bits_f > 2.00)),
                "frac_prelm_gt_4.00b": float(np.mean(prelm_bits_f > 4.00)),
                "bits_share_where_prelm_gt_1.00b": float(prelm_bits_f[prelm_bits_f > 1.00].sum() / max(float(prelm_bits_f.sum()), 1e-6)),
                "bits_share_where_ppmd_miss": float(prelm_bits_f[(pd_arr & 0x80) == 0].sum() / max(float(prelm_bits_f.sum()), 1e-6)),
            }
            print(
                f"  ==> [Pre-LM Per-Byte Map] PPMd O{b12_ppmd_order} Top-1={ppmd_top1_rate*100:.2f}% | "
                f"Pre-LM <0.5b={diag_summary['frac_prelm_lt_0.50b']*100:.1f}% | <1.0b={diag_summary['frac_prelm_lt_1.00b']*100:.1f}% | "
                f">2.0b={diag_summary['frac_prelm_gt_2.00b']*100:.1f}% | "
                f"Total bits on PPMd-miss={diag_summary['bits_share_where_ppmd_miss']*100:.1f}%",
                flush=True,
            )
            del pb_arr, pd_arr, ppmd_bits_f, prelm_bits_f
            trim_ram()

        b12_res = {
            "backend": r4.backend,
            "sse2_bpb_s": r4.sse2_bpb,
            "bodies_shannon_bytes": int(round(r4.sse2_bpb * n_b / 8.0)),
            "bodies_real_ac_bytes": b12_bytes,
            "ac_file": str(out_ac) if out_ac else "",
            "prelm_bits_file": str(out_pb) if out_pb else "",
            "ppmd_diag_file": str(out_pd) if out_pd else "",
            "side_imp3_bytes": side_imp3,
            "side_best_bytes": side_best,
            "total_bytes": b12_tot,
            "bpb_raw": b12_tot * 8.0 / n_bytes,
            "sec": r4.elapsed_sec,
            "diag_summary": diag_summary,
        }
        print(
            f"  ==> [B12v4 {r4.backend}] REAL AC bodies={b12_bytes:11,d} B ({r4.sse2_bpb:.4f} bpb_s) + side={side_best:10,d} B "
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
        "side_imp3": side_imp3,
        "side_best": side_best,
        "side_breakdown": side_breakdown,
        "ppmd": ppmd_results,
        "b12_standalone": b12_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=1000, help="MB of enwik9 as ONE global pass (default 1000 = full 1 GB)")
    ap.add_argument("--versions", type=str, default="v20", help="Comma-separated Layer 1 versions")
    ap.add_argument("--orders", type=str, default="12:256,12:1024,16:1024", help="Fast C PPMd7 order:mem_mb list")
    ap.add_argument("--no-verify", action="store_true", help="Skip bit-exact decode check (saves ~3 min/version)")
    ap.add_argument("--run-b12", action="store_true", help="Run C++17 AVX2 64-lane B12+B13 v4 on bodies (NO LM)")
    ap.add_argument("--b12-table-bits", type=int, default=22, help="B12v4 CM hash table bits on bodies (22 = optimal on 352MB bodies)")
    ap.add_argument("--b12-sides", action="store_true", help="Upgrade C: Compress side-streams with B12v4-64L + PPMd O25!")
    ap.add_argument("--b12-side-min-kb", type=int, default=20, help="Minimum raw KB for B12v4 side-stream compression (default 20)")
    ap.add_argument("--b12-side-ppmd-order", type=int, default=25, help="In-stream PPMd order for side-streams (default 25)")
    ap.add_argument("--b12-side-ppmd-mem", type=int, default=1024, help="Max PPMd RAM (MB) per side-stream (default 1024)")
    ap.add_argument("--side-squeeze-v2", action="store_true", help="Apply 13 bit-exact Side-Stream Squeeze v2 transforms (0 body impact!)")
    ap.add_argument("--sides-only-dir", type=str, default=None, help="Fast offline mode: load saved sides_raw/*.bin directly & run Squeeze v2 + B12v4-O25 (skips V20 & bodies!)")
    ap.add_argument("--b12-ppmd-order", type=int, default=25, help="In-stream PPMd order fed into B12 Lane 1 (0=off, default 25)")
    ap.add_argument("--b12-ppmd-mem", type=int, default=14000, help="In-stream PPMd memory in MB (default 14000 = 14 GB; fits in Kaggle 30 GB RAM!)")
    ap.add_argument("--b12-ppmd-disk", action="store_true", help="Use mmap_to_disk for huge 14 GB PPMd O25")
    ap.add_argument("--skip-pyppmd", action="store_true", help="Skip pyppmd sweep when only running B12+PPMdO25")
    ap.add_argument("--save-dir", type=str, default=None, help="Persistent output dir (default /kaggle/working/saved_enwik9_cpu)")
    args = ap.parse_args()

    ensure_pyppmd()
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))
    work_dir = Path("/tmp/enwik9_global_cpu") if Path("/tmp").exists() else repo_root / "tmp_cpu_bench"
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.save_dir:
        save_dir = Path(args.save_dir)
    elif Path("/kaggle/working").exists():
        save_dir = Path("/kaggle/working/saved_enwik9_cpu")
    else:
        save_dir = repo_root / "saved_enwik9_cpu"
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Output] Persistent Save Dir: {save_dir}", flush=True)

    # Fast Offline Sides-Only Mode: runs Side-Stream Squeeze v2 + B12v4-O25 directly on saved sides_raw/!
    if args.sides_only_dir is not None:
        from src.preproc.side_stream_squeeze import decode_side_streams_v2, encode_side_streams_v2

        raw_arg = args.sides_only_dir.strip()
        if raw_arg.lower() == "auto":
            found = find_sides_raw_dir(repo_root)
            if found is None:
                sys.exit(
                    "[ERROR] --sides-only-dir auto could not find any `sides_raw/` directory with *.bin files "
                    "under /kaggle/working, /kaggle/input, or repo data/. "
                    "Attach your saved Pre-LM notebook output (or dataset) as Input, or pass the explicit path. "
                    "Refusing to silently fall back to full 1 GB enwik9 download!"
                )
            sraw_dir = found
        elif not raw_arg:
            sys.exit(
                "[ERROR] --sides-only-dir was passed as an empty string! "
                "(Your shell `find` returned nothing.) Pass `--sides-only-dir auto` or an explicit path to `sides_raw/`. "
                "Refusing to silently fall back to full 1 GB enwik9 download!"
            )
        else:
            sraw_dir = Path(raw_arg)
            if not sraw_dir.is_dir():
                sys.exit(f"[ERROR] --sides-only-dir does not exist or is not a directory: {sraw_dir}")

        orig_sides = {p.stem: p.read_bytes() for p in sorted(sraw_dir.glob("*.bin"))}
        if not orig_sides:
            sys.exit(f"[ERROR] --sides-only-dir has NO *.bin files: {sraw_dir}")
        print(f"[Sides-Only Mode] Loaded {len(orig_sides)} raw side-streams ({sum(len(v) for v in orig_sides.values())/1e6:.2f} MB) from {sraw_dir}", flush=True)
        if args.side_squeeze_v2:
            t_sq = time.time()
            sq_sides = encode_side_streams_v2(orig_sides)
            rec_sides = decode_side_streams_v2(sq_sides)
            assert set(rec_sides.keys()) == set(orig_sides.keys()) and all(rec_sides[k] == orig_sides[k] for k in orig_sides), "Side Squeeze v2 BIT-EXACT CHECK FAILED!"
            del rec_sides
            print(f"[Side Squeeze v2] 100% BIT-EXACT VERIFIED! {len(orig_sides)} -> {len(sq_sides)} streams in {time.time()-t_sq:.1f}s", flush=True)
            target_sides = sq_sides
        else:
            target_sides = orig_sides

        out_comp_dir = save_dir / "sides_v2_compressed"
        out_raw_dir = save_dir / "sides_v2_raw"
        t_sc = time.time()
        lz_t, imp3_t, best_t, brk = score_side_streams(
            target_sides,
            run_b12_sides=args.b12_sides,
            b12_side_min_bytes=args.b12_side_min_kb * 1000,
            b12_side_ppmd_order=args.b12_side_ppmd_order,
            b12_side_ppmd_mem=args.b12_side_ppmd_mem,
            work_dir=work_dir,
            repo_root=repo_root,
            save_sides_dir=out_comp_dir,
            save_sides_raw_dir=out_raw_dir if args.side_squeeze_v2 else None,
        )
        print(
            f"\n==> [Sides-Only FINAL] LZMA-6={lz_t:,d} B | Imp#3={imp3_t:,d} B | "
            f"REAL Best={best_t:,d} B ({best_t/1e6:.3f} MB) | vs prev 16,696,639 B: {best_t - 16696639:+,d} B [{time.time()-t_sc:.1f}s]",
            flush=True,
        )
        top12 = sorted(brk.items(), key=lambda x: -x[1]["best"])[:12]
        print("  Top 12: " + " | ".join(f"{k}={v['best']:,d}({v['winner']})" for k, v in top12), flush=True)
        out_j = save_dir / "sides_v2_results.json"
        out_j.write_text(json.dumps({"lzma": lz_t, "imp3": imp3_t, "best": best_t, "breakdown": brk}, indent=2), encoding="utf-8")
        print(f"[Saved compressed v2 side-streams & results -> {save_dir}]", flush=True)
        return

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
            run_b12_sides=args.b12_sides,
            b12_side_min_bytes=args.b12_side_min_kb * 1000,
            b12_side_ppmd_order=args.b12_side_ppmd_order,
            b12_side_ppmd_mem=args.b12_side_ppmd_mem,
            side_squeeze_v2=args.side_squeeze_v2,
            b12_table_bits=args.b12_table_bits,
            b12_ppmd_order=args.b12_ppmd_order,
            b12_ppmd_mem=args.b12_ppmd_mem,
            b12_ppmd_disk=args.b12_ppmd_disk,
            skip_pyppmd=args.skip_pyppmd,
            work_dir=work_dir,
            save_dir=save_dir,
            repo_root=repo_root,
        )
        all_res.append(res)

    print("\n==========================================================================", flush=True)
    print(f"  FINAL GLOBAL 1x{n_bytes/1e6:.0f} MB enwik9 PRE-LLM SCOREBOARD (NO LM!)", flush=True)
    print("==========================================================================", flush=True)
    for r in all_res:
        parts = [f"  {r['version'].upper():<4s} | bodies={r['bodies_raw']/1e6:6.2f} MB | side={r['side_best']/1e6:6.2f} MB (Imp3={r['side_imp3']/1e6:6.2f} MB)"]
        if r["ppmd"]:
            best_k, best_v = min(r["ppmd"].items(), key=lambda kv: kv[1]["total_bytes"])
            parts.append(f"PPMd({best_k})={best_v['total_bytes']/1e6:7.3f} MB ({best_v['bpb_raw']:.4f} bpb)")
        if r["b12_standalone"]:
            b4 = r["b12_standalone"]
            parts.append(f"B12v4={b4['total_bytes']/1e6:7.3f} MB ({b4['bpb_raw']:.4f} bpb)")
        print(" | ".join(parts), flush=True)
    out_json = save_dir / "enwik9_global_cpu_results.json"
    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"[Saved ALL offline artifacts + results -> {save_dir}]", flush=True)


if __name__ == "__main__":
    main()
