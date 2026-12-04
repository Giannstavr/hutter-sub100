"""Kaggle CPU Verification: Clean Upstream `cmix-neif-2.0` vs Port #1 (BITLSTM seq=0) + Port #2 (Looped TF1).

Fast ~5-minute sub-1GB dev loop using `make cmix_aux` (~31s build) + `-c ./dictionary/english.dic` / `-d`:
  1. Stock untouched `marwoelk/cmix-neif-2.0` on 2 MB enwik8 (bit-exact `cmp` verified!).
  2. + Port #1 (`BITLSTM seq=0`) + Port #2 (`Looped TF1` in `arena_build.cpp`) on the EXACT same 2 MB enwik8:
     - Verifies clean `clang++-18 -O3 -ffp-model=precise` compilation.
     - Measures exact byte delta, Peak RSS, and wall time vs Stock.
     - Verifies 100% bit-exact decompression (`cmp`).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: str, cwd: Path | None = None, check: bool = True):
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    dt = time.time() - t0
    if p.stdout:
        print(p.stdout[-2500:], flush=True)
    if p.stderr:
        print(p.stderr[-2500:], flush=True)
    print(f"  -> exit={p.returncode} ({dt:.1f}s)", flush=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {cmd}")
    return p, dt


def parse_rss_mb(stderr: str) -> float:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
    return int(m.group(1)) / 1024.0 if m else -1.0


def bench_cmix_aux(neif_dir: Path, raw: bytes, label: str, work: Path) -> dict:
    run("make clean && make CC=clang++-18 cmix_aux -j4", cwd=neif_dir)
    rdir = work / f"run_{label}"
    if rdir.exists():
        shutil.rmtree(rdir)
    rdir.mkdir(parents=True)
    shutil.copy2(neif_dir / "cmix_aux", rdir / "cmix_aux")
    shutil.copy2(neif_dir / "dictionary" / "english.dic", rdir / "english.dic")
    shutil.copy2(
        neif_dir / "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5",
        rdir / "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5",
    )
    in_path = rdir / "input.bin"
    in_path.write_bytes(raw)

    p_enc, dt_enc = run("/usr/bin/time -v ./cmix_aux -c english.dic input.bin out.cmx", cwd=rdir)
    sz = (rdir / "out.cmx").stat().st_size
    rss_enc = parse_rss_mb(p_enc.stderr)

    p_dec, dt_dec = run("/usr/bin/time -v ./cmix_aux -d english.dic out.cmx restored.bin", cwd=rdir)
    rss_dec = parse_rss_mb(p_dec.stderr)
    restored = (rdir / "restored.bin").read_bytes()
    assert restored == raw, f"BIT-EXACT FAIL on {label}!"

    return {
        "label": label,
        "archive_bytes": sz,
        "bpb": sz * 8.0 / len(raw),
        "encode_sec": dt_enc,
        "decode_sec": dt_dec,
        "peak_rss_enc_mb": rss_enc,
        "peak_rss_dec_mb": rss_dec,
        "bit_exact": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=2, help="MB of enwik8 (default: 2)")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))
    from src.neif2_ports.port1_bitlstm_noreset import apply_port1
    from src.neif2_ports.port2_looped_tf1 import apply_port2

    work = Path("/tmp/neif2_ports12")
    work.mkdir(parents=True, exist_ok=True)

    if not shutil.which("clang++-18") or not shutil.which("lld-18") or not Path("/usr/bin/time").exists():
        run("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq clang-18 lld-18 time")

    neif_dir = work / "cmix-neif-2.0"
    if neif_dir.exists():
        shutil.rmtree(neif_dir)
    run("git clone --depth 1 https://github.com/marwoelk/cmix-neif-2.0.git cmix-neif-2.0", cwd=work)

    enwik8 = Path("/tmp/enwik8")
    if not enwik8.exists():
        run("curl -sL http://mattmahoney.net/dc/enwik8.zip -o /tmp/enwik8.zip && unzip -qo /tmp/enwik8.zip -d /tmp")
    raw = enwik8.read_bytes()[: args.mb * 1_000_000]

    # 1. Stock untouched marwoelk/cmix-neif-2.0
    res_stock = bench_cmix_aux(neif_dir, raw, "stock", work)

    # 2. Apply Port #1 (BITLSTM seq=0) + Port #2 (Looped TF1 in arena_build.cpp)
    apply_port1(neif_dir)
    apply_port2(neif_dir)
    res_p12 = bench_cmix_aux(neif_dir, raw, "port1_port2", work)

    delta_b = res_p12["archive_bytes"] - res_stock["archive_bytes"]
    summary = {
        "slice_bytes": len(raw),
        "stock": res_stock,
        "port1_port2": res_p12,
        "delta_bytes": delta_b,
        "delta_pct": 100.0 * delta_b / res_stock["archive_bytes"],
    }
    print("\n" + "=" * 74, flush=True)
    print(f"PORT #1 + PORT #2 VERIFICATION ({args.mb} MB enwik8, cmix_aux -c/-d, BIT-EXACT)", flush=True)
    print("=" * 74, flush=True)
    print(f"  Stock cmix-neif-2.0    : {res_stock['archive_bytes']:>9,} B ({res_stock['bpb']:.4f} bpb) | enc={res_stock['encode_sec']:.1f}s | RSS={res_stock['peak_rss_enc_mb']:.0f} MB", flush=True)
    print(f"  + Port #1 + Port #2    : {res_p12['archive_bytes']:>9,} B ({res_p12['bpb']:.4f} bpb) | enc={res_p12['encode_sec']:.1f}s | RSS={res_p12['peak_rss_enc_mb']:.0f} MB", flush=True)
    print(f"  DELTA                  : {delta_b:>+9,} B ({summary['delta_pct']:+.3f}%) | Bit-Exact: PASS", flush=True)
    print("=" * 74, flush=True)
    (work / "neif2_ports12_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
