"""Kaggle CPU End-to-End C++ Verification for Single-File `.h100` Archiver & Unified `B12v4` Codec.

Closes P0 Gaps 1 & 2 before Phase 2 LM training:
  1. Cross-Decode Check: Encodes 64 KB of real `bodies.bin` using the BATCH encoder
     (`run_layer4_b12_b13`) and decodes it via `b12_decode_buffer_nolm` (`B12V4CodecSession`),
     proving 100% identical arithmetic between batch encode & streaming decode!
  2. Real Single-File `.h100` Round-Trip on Raw `enwik9` XML (default 5 MB):
     `raw enwik9 slice -> V20 -> Side Squeeze v2 (iw_targets unbucketed!) ->
      C++ B12v4-64L+PPMdO25 / PPMd7 / LZMA -> ONE .h100 file ->
      decompress -> 100% SHA-256 BIT-EXACT match!`
  3. Optional `--verify-all-1gb-sides`: Decompresses ALL 120 saved real 1 GB
     `sides_v2_compressed/` files (including all ~105 `.b12` files!) in
     `stavrosgiannopoulos/enwik9-v20-prelm-1gb` through `b12_decode_buffer_nolm`
     + `decode_side_streams_v2` and asserts 74/74 SHA-256 bit-exact match vs `sides_raw/`!

Usage on Kaggle CPU notebook (attach `stavrosgiannopoulos/enwik9-v20-prelm-1gb`):
    !cd /kaggle/working/hutter-sub100 && git pull origin main
    !python -u /kaggle/working/hutter-sub100/kaggle/test_archiver_e2e_cpp.py --mb 5
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.codec.hutter_archiver import (
    _b12_decode_nolm_cpp,
    compress_file,
    decompress_file,
    pack_prelm_dir,
    verify_saved_sides,
)
from src.codec.layer4_b12_b14 import compile_layer4_cpp, run_layer4_b12_b13


def ensure_pyppmd() -> None:
    try:
        import pyppmd  # noqa: F401
    except ImportError:
        print("[Setup] Installing pyppmd...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyppmd"], check=True)


def find_prelm_dir() -> Path | None:
    for root in (Path("/kaggle/input"), Path("/kaggle/working"), REPO_ROOT / "data"):
        if not root.exists():
            continue
        for p in root.rglob("bodies.bin"):
            if p.is_file() and p.stat().st_size >= 1_000_000:
                return p.parent
    return None


def get_raw_enwik_slice(n_bytes: int, work_dir: Path) -> Path:
    """Locate existing enwik9/enwik8 or download enwik8 (~36 MB zip) to get genuine raw Wikipedia XML."""
    for cand in (
        Path("/kaggle/input/enwik9/enwik9"),
        Path("/kaggle/working/enwik9"),
        Path("/tmp/enwik9_global_cpu/enwik9"),
        REPO_ROOT / "data" / "enwik9",
        REPO_ROOT / "data" / "enwik8",
    ):
        if cand.exists() and cand.stat().st_size >= n_bytes:
            out = work_dir / f"raw_slice_{n_bytes}.xml"
            with open(cand, "rb") as f:
                out.write_bytes(f.read(n_bytes))
            return out
    zpath = work_dir / "enwik8.zip"
    print("[Data] Downloading enwik8.zip (~36 MB) for genuine raw Wikipedia XML round-trip...", flush=True)
    urllib.request.urlretrieve("http://mattmahoney.net/dc/enwik8.zip", zpath)
    with zipfile.ZipFile(zpath, "r") as zf:
        raw = zf.read("enwik8")[:n_bytes]
    zpath.unlink(missing_ok=True)
    out = work_dir / f"raw_slice_{n_bytes}.xml"
    out.write_bytes(raw)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=5, help="MB of raw enwik XML for single-file .h100 E2E round-trip (default 5)")
    ap.add_argument("--verify-all-1gb-sides", action="store_true", help="Also decode & verify ALL 120 real 1 GB side files (~15 min)")
    ap.add_argument("--verify-sample-1gb-sides", type=int, default=15, help="Decode & verify first N real 1 GB .b12 side files (default 15, ~15s)")
    args = ap.parse_args()

    ensure_pyppmd()
    prelm_dir = find_prelm_dir()
    assert prelm_dir is not None, "Attach `stavrosgiannopoulos/enwik9-v20-prelm-1gb` as Input!"
    print(f"[Data] Found Pre-LM dataset at: {prelm_dir}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        so = compile_layer4_cpp(work, REPO_ROOT)
        assert so is not None, "g++/clang++ compiler required!"

        # 1) Cross-Decode Check: Batch Encoder (`run_layer4_b12_b13`) -> Bulk Stream Decoder (`b12_decode_buffer_nolm`)
        print("\n=== TEST 1: Batch B12v4 Encoder -> Streaming B12V4CodecSession Cross-Decode (64 KB bodies.bin) ===", flush=True)
        with open(prelm_dir / "bodies.bin", "rb") as f:
            f.seek(500_000)
            s64 = f.read(65_536)
        ac_tmp = work / "cross64k.b12"
        r = run_layer4_b12_b13(
            np.frombuffer(s64, dtype=np.uint8),
            table_bits=19, adaptive_tau=7.5, trace_n_bytes=0,
            work_dir=work, repo_root=REPO_ROOT,
            stream_ppmd_order=25, stream_ppmd_mem_mb=64,
            out_ac_path=ac_tmp,
        )
        rec64 = _b12_decode_nolm_cpp(
            so, ac_tmp.read_bytes(), len(s64),
            ppmd_order=25, ppmd_mem_mb=64, table_bits=19, adaptive_tau=7.5,
        )
        assert rec64 == s64, "Batch -> Stream B12v4 cross-decode FAILED!"
        print(f"  PASS! 65,536 B -> {r.ac_bytes:,d} B ({r.ac_bytes*8/len(s64):.4f} bpb) -> 100% SHA-256 BIT-EXACT!", flush=True)

        # 2) Pack Frozen 1 GB Pre-LM into ONE `.h100` file + Verify real saved 1 GB sides decode!
        print("\n=== TEST 2: Pack Frozen 1 GB Pre-LM -> ONE .h100 File & Decode Real Saved 1 GB Sides ===", flush=True)
        out_1gb_h100 = Path("/kaggle/working/enwik9_prelm_137mb.h100") if Path("/kaggle/working").exists() else (work / "enwik9_prelm_137mb.h100")
        pack_prelm_dir(prelm_dir, out_1gb_h100, verbose=True)

        if args.verify_all_1gb_sides:
            verify_saved_sides(prelm_dir, repo_root=REPO_ROOT, max_b12_streams=0, verbose=True)
        elif args.verify_sample_1gb_sides > 0:
            # Verify first N real saved 1 GB `.b12` side-streams + all `.xz`/`.ppmd7` decode cleanly
            print(f"  [Sample Verify] Decoding first {args.verify_sample_1gb_sides} real 1 GB .b12 side-streams...", flush=True)
            res_s = verify_saved_sides(prelm_dir, repo_root=REPO_ROOT, max_b12_streams=args.verify_sample_1gb_sides, verbose=True)
            print(f"  PASS! Sample real 1 GB saved sides decoded cleanly ({res_s})!", flush=True)

        # 3) Full End-to-End Single-File `.h100` Compress -> Decompress on Real Raw Wikipedia XML!
        print(f"\n=== TEST 3: Full Single-File .h100 Compress -> Decompress ({args.mb} MB Raw enwik XML, Real C++ B12v4+O25) ===", flush=True)
        raw_xml = get_raw_enwik_slice(args.mb * 1_000_000, work)
        h100_path = work / f"enwik_{args.mb}mb.h100"
        rec_xml = work / f"enwik_{args.mb}mb_recovered.xml"

        compress_file(
            raw_xml, h100_path, repo_root=REPO_ROOT,
            use_b12=True, b12_side_min_kb=20, bodies_table_bits=20, bodies_ppmd_mem_mb=256,
            bucket_iw_targets=False, verbose=True,
        )
        decompress_file(h100_path, rec_xml, repo_root=REPO_ROOT, verbose=True)
        assert hashlib.sha256(raw_xml.read_bytes()).digest() == hashlib.sha256(rec_xml.read_bytes()).digest()

    print("\nALL END-TO-END SINGLE-FILE .h100 ARCHIVER & UNIFIED C++ B12v4 CHECKS PASSED 100% BIT-EXACT!", flush=True)


if __name__ == "__main__":
    main()
