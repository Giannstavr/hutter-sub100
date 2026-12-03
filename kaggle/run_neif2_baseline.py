"""Step 1: Clean Upstream `marwoelk/cmix-neif-2.0` Sub-1GB Dev Harness (Kaggle CPU / Linux).

Builds untouched upstream `cmix-neif-2.0` (`35d1957`) with `clang++-18` + `lld-18`
in ~25s (no PGO/packing overhead for fast iteration), compresses a sub-1GB slice
of `enwik8` (default 5 MB), verifies 100% bit-exact decompression (`cmp`), and
records exact archive bytes, bpb, wall time, and Peak RSS.

This is our clean anchor before porting our first-principles upgrades ONE BY ONE!
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path


def run(cmd: str, cwd: Path | None = None, check: bool = True) -> tuple[subprocess.CompletedProcess, float]:
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    dt = time.time() - t0
    if p.stdout:
        print(p.stdout[-3000:], flush=True)
    if p.stderr:
        print(p.stderr[-3000:], flush=True)
    print(f"  -> exit={p.returncode} ({dt:.1f}s)", flush=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {cmd}")
    return p, dt


def parse_rss_mb(stderr: str) -> float:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
    return int(m.group(1)) / 1024.0 if m else -1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=5, help="MB of enwik8 to benchmark (default: 5)")
    args = ap.parse_args()

    work = Path("/tmp/neif2_dev")
    work.mkdir(parents=True, exist_ok=True)

    # 1. Install clang-18 + lld-18 + GNU time
    if not shutil.which("clang++-18") or not shutil.which("lld-18") or not Path("/usr/bin/time").exists():
        run("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq clang-18 lld-18 time")
    run("clang++-18 --version | head -n 1; lld-18 --version | head -n 1")

    # 2. Fresh clone of untouched upstream marwoelk/cmix-neif-2.0
    neif_dir = work / "cmix-neif-2.0"
    if not neif_dir.exists():
        run("git clone --depth 1 https://github.com/marwoelk/cmix-neif-2.0.git cmix-neif-2.0", cwd=work)

    # 3. Fast dev build: `make cmix_aux`? No, plain `make cmix -j4` gives `-e`/`-d` without PGO/packing!
    run("make CC=clang++-18 cmix -j4", cwd=neif_dir)

    # 4. Prepare sub-1GB enwik8 slice
    enwik8_full = Path("/tmp/enwik8")
    if not enwik8_full.exists():
        run("curl -sL http://mattmahoney.net/dc/enwik8.zip -o /tmp/enwik8.zip && unzip -qo /tmp/enwik8.zip -d /tmp")

    run_dir = work / "run_slice"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    slice_path = run_dir / f"enwik8_{args.mb}m"
    raw = enwik8_full.read_bytes()[: args.mb * 1_000_000]
    slice_path.write_bytes(raw)

    # Link required runtime assets (dictionary, article order, weights container)
    shutil.copy2(neif_dir / "cmix", run_dir / "cmix")
    shutil.copy2(neif_dir / "dictionary" / "english.dic", run_dir / ".dict")
    shutil.copy2(neif_dir / "src" / "readalike_prepr" / "data" / "new_article_order", run_dir / ".new_article_order")
    shutil.copy2(
        neif_dir / "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5",
        run_dir / "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5",
    )

    # 5. Compress & measure exact size, time, Peak RSS
    arch_path = run_dir / "out.archive"
    p_enc, dt_enc = run(f"/usr/bin/time -v ./cmix -e {slice_path.name} {arch_path.name}", cwd=run_dir)
    arch_bytes = arch_path.stat().st_size
    rss_enc = parse_rss_mb(p_enc.stderr)

    # 6. Fresh Decompress & verify 100% bit-exact (`cmp`)
    dec_dir = work / "dec_slice"
    if dec_dir.exists():
        shutil.rmtree(dec_dir)
    dec_dir.mkdir(parents=True)
    shutil.copy2(neif_dir / "cmix", dec_dir / "cmix")
    shutil.copy2(arch_path, dec_dir / "out.archive")
    shutil.copy2(
        neif_dir / "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5",
        dec_dir / "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5",
    )

    p_dec, dt_dec = run("/usr/bin/time -v ./cmix -d out.archive restored.bin", cwd=dec_dir)
    rss_dec = parse_rss_mb(p_dec.stderr)
    restored = (dec_dir / "restored.bin").read_bytes()
    assert restored == raw, f"BIT-EXACT FAIL: restored {len(restored)} vs raw {len(raw)}!"

    res = {
        "base": "marwoelk/cmix-neif-2.0 (untouched)",
        "slice_bytes": len(raw),
        "archive_bytes": arch_bytes,
        "archive_bpb": arch_bytes * 8.0 / len(raw),
        "encode_sec": dt_enc,
        "decode_sec": dt_dec,
        "peak_rss_enc_mb": rss_enc,
        "peak_rss_dec_mb": rss_dec,
        "bit_exact": True,
    }
    print("\n" + "=" * 72, flush=True)
    print(f"CLEAN UPSTREAM cmix-neif-2.0 BASELINE ({args.mb} MB enwik8) — BIT-EXACT VERIFIED!", flush=True)
    print("=" * 72, flush=True)
    print(json.dumps(res, indent=2), flush=True)
    out_json = work / "neif2_baseline_results.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
