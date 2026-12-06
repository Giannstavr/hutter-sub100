"""Prove Global Single-Pass Reordering & Global Dict Gain: 2x100MB chunks vs 1x200MB direct on enwik9[0:200MB]!"""
from __future__ import annotations

import lzma
import time
from pathlib import Path
import pyppmd

from src.layer1_v20 import decode_layer1_v20, encode_layer1_v20


def best_sz(b: bytes, is_body: bool = False) -> int:
    if not b:
        return 0
    if is_body:
        return len(pyppmd.compress(b, max_order=12, mem_size=256 << 20))
    return min(
        len(lzma.compress(b, preset=6)),
        len(pyppmd.compress(b, max_order=12, mem_size=32 << 20)) + 8,
    )


def eval_streams(streams: dict[str, bytes]) -> tuple[int, int, int]:
    pb = best_sz(streams["bodies"], is_body=True)
    ps = sum(best_sz(v, is_body=False) for k, v in streams.items() if k != "bodies")
    return pb, ps, pb + ps


def main():
    with open("data/enwik9", "rb") as f:
        raw200 = f.read(200_000_000)

    # 1. 2 x 100 MB chunks
    c1, c2 = raw200[:100_000_000], raw200[100_000_000:]
    s1 = encode_layer1_v20(c1)
    s2 = encode_layer1_v20(c2)
    pb1, ps1, t1 = eval_streams(s1)
    pb2, ps2, t2 = eval_streams(s2)
    tot_chunks = t1 + t2
    b_chunks = len(s1["bodies"]) + len(s2["bodies"])
    d_chunks = best_sz(s1["mdl_dict"]) + best_sz(s2["mdl_dict"])
    print(f"2x100MB chunks  : bodies={b_chunks:10,d} B | PPMd16={pb1+pb2:10,d} + side={ps1+ps2:9,d} (dict={d_chunks:7,d}) = {tot_chunks:10,d} B ({tot_chunks*8/len(raw200):.4f} bpb)")

    # 2. 1 x 200 MB GLOBAL single pass
    t0 = time.perf_counter()
    sg = encode_layer1_v20(raw200)
    te = time.perf_counter() - t0
    t0 = time.perf_counter()
    dec = decode_layer1_v20(sg)
    td = time.perf_counter() - t0
    assert dec == raw200, "200MB GLOBAL V20 MISMATCH!"
    pbg, psg, tot_g = eval_streams(sg)
    dg = best_sz(sg["mdl_dict"])
    print(
        f"1x200MB GLOBAL  : bodies={len(sg['bodies']):10,d} B ({len(sg['bodies'])-b_chunks:+10,d}) | "
        f"PPMd16={pbg:10,d} ({pbg-(pb1+pb2):+9,d}) + side={psg:9,d} (dict={dg:7,d}, {dg-d_chunks:+8,d}) = "
        f"{tot_g:10,d} B ({tot_g*8/len(raw200):.4f} bpb) | GAIN={tot_g-tot_chunks:+10,d} B! [EXACT enc={te:.1f}s dec={td:.1f}s]"
    )


if __name__ == "__main__":
    main()
