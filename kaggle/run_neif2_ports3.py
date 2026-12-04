"""Kaggle CPU Verification: Port #3A (4x4 Looped NP2 .c5 inside cmix_aux) + Port #3B (Speculative Batched CPU B=8 AVX2).

Verifies on clean `marwoelk/cmix-neif-2.0` + Port #1 + Port #2:
  1. Port #3A: Exports a 4x4=16L weight-shared NP2 `.c5` container (~1.0 MB vs 3.74 MB stock),
     loads it zero-copy into `cmix_aux`, and verifies 100% bit-exact encode+decode on enwik8!
  2. Port #3B: Compiles & runs `port3b_bench` directly against `cmix-neif-2.0`'s real AVX2 INT4
     `src/tf1/` objects (`zb_layers` `B=1` vs `B=8` vs `B=16`) on BOTH stock and looped `.c5`!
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


def bench_cmix_aux(neif_dir: Path, weights_path: Path, raw: bytes, label: str, work: Path) -> dict:
    rdir = work / f"run_{label}"
    if rdir.exists():
        shutil.rmtree(rdir)
    rdir.mkdir(parents=True)
    shutil.copy2(neif_dir / "cmix_aux", rdir / "cmix_aux")
    shutil.copy2(neif_dir / "dictionary" / "english.dic", rdir / "english.dic")
    shutil.copy2(weights_path, rdir / "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")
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
        "weights_bytes": weights_path.stat().st_size,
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
    ap.add_argument("--mb", type=int, default=1, help="MB of enwik8 for cmix_aux check (default: 1)")
    ap.add_argument("--bench-steps", type=int, default=512, help="Steps for Port #3B AVX2 bench")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))
    from src.neif2_ports.port1_bitlstm_noreset import apply_port1
    from src.neif2_ports.port2_looped_tf1 import apply_port2
    from src.neif2_ports.port3a_make_looped_c5 import make_looped_c5
    from src.neif2_ports.port3b_spec_batch_cpu import write_bench_cpp

    work = Path("/tmp/neif2_ports3")
    work.mkdir(parents=True, exist_ok=True)

    if not shutil.which("clang++-18") or not shutil.which("lld-18") or not Path("/usr/bin/time").exists():
        run("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq clang-18 lld-18 time")

    neif_dir = work / "cmix-neif-2.0"
    if neif_dir.exists():
        shutil.rmtree(neif_dir)
    run("git clone --depth 1 https://github.com/marwoelk/cmix-neif-2.0.git cmix-neif-2.0", cwd=work)

    # Apply Port #1 + Port #2 (zero-copy Looped TF1 + custom .c5 support)
    apply_port1(neif_dir)
    apply_port2(neif_dir)

    # Port #3A: Export 4x4=16L Looped NP2 .c5 container (~1.0 MB!)
    stock_c5 = neif_dir / "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
    looped_c5 = work / "neif2_looped_4x4.c5"
    export_info = make_looped_c5(neif_dir, stock_c5, looped_c5, loop_unique=4)

    # Build cmix_aux (which also compiles all src/tf1/*.o objects!)
    run("make clean && make CC=clang++-18 cmix_aux -j4", cwd=neif_dir)

    # Port #3A: Verify bit-exact encode+decode in cmix_aux with stock AND looped .c5
    enwik8 = Path("/tmp/enwik8")
    if not enwik8.exists():
        run("curl -sL http://mattmahoney.net/dc/enwik8.zip -o /tmp/enwik8.zip && unzip -qo /tmp/enwik8.zip -d /tmp")
    raw = enwik8.read_bytes()[: args.mb * 1_000_000]

    res_stock = bench_cmix_aux(neif_dir, stock_c5, raw, "stock_c5", work)
    res_looped = bench_cmix_aux(neif_dir, looped_c5, raw, "looped_4x4_c5", work)

    # Port #3B: Build & run real 1-core AVX2 B=1 vs B=8 vs B=16 micro-benchmark
    bench_cpp = neif_dir / "port3b_bench.cpp"
    write_bench_cpp(bench_cpp)
    run(
        "clang++-18 -O3 -m64 -std=c++17 -march=x86-64-v3 -Isrc/tf1 port3b_bench.cpp "
        "weights_io.o weights_io_compressed.o kernels.o arena_build.o attn.o glue.o "
        "kda.o qmat_dense.o qmat_sparse.o model_opt.o detmath.o "
        "-o port3b_bench -lm",
        cwd=neif_dir,
    )
    p_b_stock, _ = run(f"./port3b_bench {stock_c5} {args.bench_steps}", cwd=neif_dir)
    p_b_looped, _ = run(f"./port3b_bench {looped_c5} {args.bench_steps}", cwd=neif_dir)

    summary = {
        "slice_bytes": len(raw),
        "port3a_export": export_info,
        "port3a_stock_cmix": res_stock,
        "port3a_looped_cmix": res_looped,
        "port3b_stock_stdout": p_b_stock.stdout,
        "port3b_looped_stdout": p_b_looped.stdout,
    }
    print("\n" + "=" * 78, flush=True)
    print(f"PORT #3A + PORT #3B VERIFICATION SUMMARY ({args.mb} MB enwik8)", flush=True)
    print("=" * 78, flush=True)
    print(
        f"  Port #3A Stock .c5  ({res_stock['weights_bytes']:,} B) : "
        f"{res_stock['archive_bytes']:,} B ({res_stock['bpb']:.4f} bpb) | "
        f"enc={res_stock['encode_sec']:.1f}s | RSS={res_stock['peak_rss_enc_mb']:.0f} MB | BIT-EXACT",
        flush=True,
    )
    print(
        f"  Port #3A Looped .c5 ({res_looped['weights_bytes']:,} B) : "
        f"{res_looped['archive_bytes']:,} B ({res_looped['bpb']:.4f} bpb) | "
        f"enc={res_looped['encode_sec']:.1f}s | RSS={res_looped['peak_rss_enc_mb']:.0f} MB | BIT-EXACT",
        flush=True,
    )
    print("-" * 78, flush=True)
    print(p_b_stock.stdout.strip(), flush=True)
    print(p_b_looped.stdout.strip(), flush=True)
    print("=" * 78, flush=True)

    out_json = work / "neif2_ports3_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    kw = Path("/kaggle/working")
    if kw.exists():
        shutil.copy2(out_json, kw / "neif2_ports3_results.json")
        shutil.copy2(looped_c5, kw / "neif2_looped_4x4.c5")


if __name__ == "__main__":
    main()
