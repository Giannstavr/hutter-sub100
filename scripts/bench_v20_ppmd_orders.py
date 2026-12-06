"""Verify Layer 1 V20 100% BIT-EXACT on 98.09 MB strat100 + sweep PPMd O12 / O16 / O20 / O25!"""
from __future__ import annotations

import lzma
import time
from pathlib import Path
import pyppmd

from src.layer1_v20 import decode_layer1_v20, encode_layer1_v20


def best_sz(b: bytes) -> int:
    if not b:
        return 0
    return min(
        len(lzma.compress(b, preset=6)),
        len(pyppmd.compress(b, max_order=12, mem_size=32 << 20)) + 8,
    )


def main():
    raw = Path("data/enwik9_strat100.xml").read_bytes()
    t0 = time.perf_counter()
    st20 = encode_layer1_v20(raw, verbose=True)
    te = time.perf_counter() - t0
    t0 = time.perf_counter()
    dec = decode_layer1_v20(st20)
    td = time.perf_counter() - t0
    assert dec == raw, "V20 strat100 BIT-EXACT MISMATCH!"
    print(f"[V20 strat100] 100% BIT-EXACT OK | bodies={len(st20['bodies']):,d} B | enc={te:.1f}s dec={td:.1f}s ({len(raw)/1e6/td:.2f} MB/s)")

    side_tot = sum(best_sz(v) for k, v in st20.items() if k != "bodies")
    print(f"  Side-streams (Imp#3 best-of): {side_tot:,d} B\n")

    print("=== PPMd ORDER SWEEP ON V20 strat100 (98.09 MB = 1/10th enwik9) ===")
    b = st20["bodies"]
    base = None
    for order, mem_mb in [(12, 128), (12, 256), (16, 256), (20, 256), (25, 256)]:
        t0 = time.perf_counter()
        pb = len(pyppmd.compress(b, max_order=order, mem_size=mem_mb << 20))
        dt = time.perf_counter() - t0
        tot = pb + side_tot
        if base is None:
            base = tot
        print(
            f"  PPMd O{order:<2d} ({mem_mb:3d}MB) | bodies={pb:10,d} B + side={side_tot:9,d} = {tot:10,d} B "
            f"({tot*8/len(raw):.4f} bpb) | delta={tot-base:+9,d} B | {dt:.1f}s"
        )


if __name__ == "__main__":
    main()
