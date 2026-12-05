"""Baseline V16 vs V17 + per-stream audit on 100 MB stratified enwik9 (strat100) + B12/B13 on strat10."""
from __future__ import annotations

import lzma
from pathlib import Path
import time
import numpy as np
import pyppmd

from src.layer1_v16 import decode_layer1_v16, encode_layer1_v16
from src.layer1_v17 import decode_layer1_v17, encode_layer1_v17
from src.layer4_b12_b14 import run_layer4_b12_b13


def compress_best_side(v: bytes) -> tuple[int, str]:
    if not v:
        return 0, "empty"
    lz = len(lzma.compress(v, preset=6))
    pp = len(pyppmd.compress(v, max_order=12, mem_size=32 << 20)) + 8
    return (pp, "PPMd") if pp < lz else (lz, "LZMA")


def eval_layer1(name: str, raw: bytes, enc_fn, dec_fn, audit: bool = False) -> tuple[dict[str, bytes], int, int]:
    t0 = time.time()
    streams = enc_fn(raw)
    te = time.time() - t0
    t0 = time.time()
    dec = dec_fn(streams)
    td = time.time() - t0
    assert dec == raw, f"{name} ROUND-TRIP MISMATCH!"

    bodies = streams["bodies"]
    pp_body = len(pyppmd.compress(bodies, max_order=12, mem_size=128 << 20))
    lz_body = len(lzma.compress(bodies, preset=6))

    side_rows = []
    tot_side_best = 0
    for k, v in streams.items():
        if k == "bodies" or not v:
            continue
        sz, win = compress_best_side(v)
        tot_side_best += sz
        side_rows.append((sz, len(v), k, win))

    tot_ppmd_best = pp_body + tot_side_best
    tot_lzma_best = lz_body + tot_side_best
    print(
        f"[{name:4s}] EXACT | enc={te:5.1f}s dec={td:4.1f}s | bodies={len(bodies):10,d} B ({len(bodies)/len(raw)*100:.1f}%) | "
        f"PPMd12+BestSide={tot_ppmd_best:10,d} B ({tot_ppmd_best*8/len(raw):.4f} bpb) | "
        f"LZMA6+BestSide={tot_lzma_best:10,d} B",
        flush=True,
    )
    if audit:
        side_rows.sort(reverse=True)
        print(f"  Top 15 compressed side-streams (total side={tot_side_best:,} B):", flush=True)
        for sz, rsz, k, win in side_rows[:15]:
            print(f"    {k:<18s} raw={rsz:9,d} B -> {sz:8,d} B ({win}, {sz*8/max(rsz,1):.2f} bpb)", flush=True)
    return streams, tot_ppmd_best, tot_lzma_best


def main() -> None:
    raw100 = Path("data/enwik9_strat100.xml").read_bytes()
    print(f"=== STRAT100 ({len(raw100)/1e6:.2f} MB = 1/10th enwik9) LAYER 1 BASELINE ===", flush=True)
    _, p16, l16 = eval_layer1("V16", raw100, encode_layer1_v16, decode_layer1_v16, audit=False)
    _, p17, l17 = eval_layer1("V17", raw100, encode_layer1_v17, decode_layer1_v17, audit=True)
    print(
        f"  ==> V17 vs V16 on strat100: PPMd12+Side {p17-p16:+,d} B ({(p17-p16)/p16*100:+.2f}%) | "
        f"LZMA6+Side {l17-l16:+,d} B ({(l17-l16)/l16*100:+.2f}%)\n",
        flush=True,
    )

    raw10 = Path("data/enwik9_strat10.xml").read_bytes()
    print(f"=== STRAT10 ({len(raw10)/1e6:.2f} MB dev slice) B12+B13 BASELINE (NO LM, NO PPMd!) ===", flush=True)
    s17_10 = encode_layer1_v17(raw10)
    b10 = np.frombuffer(s17_10["bodies"], dtype=np.uint8)
    pp10 = len(pyppmd.compress(s17_10["bodies"], max_order=12, mem_size=64 << 20)) * 8.0 / len(b10)
    r = run_layer4_b12_b13(b10, adaptive_tau=7.5, table_bits=22, trace_n_bytes=0)
    print(
        f"  V17 bodies={len(b10):,} B | pyppmd O12={pp10:.4f} bpb_s | "
        f"B12+B13 ({r.backend}, tau=7.5)={r.sse2_bpb:.4f} bpb_s ({r.sse2_bpb-pp10:+.4f} vs PPMd!) | "
        f"{len(b10)/r.elapsed_sec/1e3:.1f} KB/s ({r.elapsed_sec:.1f}s) | skip={r.skip_rate*100:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
