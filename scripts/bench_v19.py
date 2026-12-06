"""Benchmark & 100% Bit-Exact Verification of Layer 1 V19 vs V18 on strat10 and 98.09 MB strat100."""
from __future__ import annotations

import lzma
import time
from pathlib import Path
import pyppmd

from src.layer1_v18 import encode_layer1_v18, decode_layer1_v18
from src.layer1_v19 import Layer1V19Config, encode_layer1_v19, decode_layer1_v19


def best_sz(b: bytes, is_body: bool = False) -> int:
    if not b:
        return 0
    if is_body:
        return len(pyppmd.compress(b, max_order=12, mem_size=128 << 20))
    return min(
        len(lzma.compress(b, preset=6)),
        len(pyppmd.compress(b, max_order=12, mem_size=32 << 20)) + 8,
    )


def eval_streams(streams: dict[str, bytes]) -> tuple[int, int, int]:
    pb = best_sz(streams["bodies"], is_body=True)
    ps = sum(best_sz(v, is_body=False) for k, v in streams.items() if k != "bodies")
    return pb, ps, pb + ps


def main():
    # 1. Fast bit-exact smoke test on strat10
    raw10 = Path("data/enwik9_strat10.xml").read_bytes()
    t0 = time.perf_counter()
    st19_10 = encode_layer1_v19(raw10)
    t_enc = time.perf_counter() - t0
    t0 = time.perf_counter()
    dec10 = decode_layer1_v19(st19_10)
    t_dec = time.perf_counter() - t0
    assert dec10 == raw10, "strat10 V19 BIT-EXACT MISMATCH!"
    pb19, ps19, tot19 = eval_streams(st19_10)

    st18_10 = encode_layer1_v18(raw10)
    pb18, ps18, tot18 = eval_streams(st18_10)
    print(f"=== strat10 ({len(raw10):,d} B) ===")
    print(f"  V18: bodies={len(st18_10['bodies']):9,d} B | PPMd_b={pb18:9,d} + side={ps18:7,d} = {tot18:9,d} B ({tot18*8/len(raw10):.4f} bpb)")
    print(f"  V19: bodies={len(st19_10['bodies']):9,d} B | PPMd_b={pb19:9,d} + side={ps19:7,d} = {tot19:9,d} B ({tot19*8/len(raw10):.4f} bpb) | delta={tot19-tot18:+8,d} B | enc={t_enc:.2f}s dec={t_dec:.2f}s [BIT-EXACT OK]")

    # 2. Full 98.09 MB strat100 benchmark (1/10th of enwik9!)
    raw100 = Path("data/enwik9_strat100.xml").read_bytes()
    print(f"\n=== strat100 ({len(raw100):,d} B = 1/10th enwik9) ===")
    t0 = time.perf_counter()
    st18 = encode_layer1_v18(raw100)
    t18_e = time.perf_counter() - t0
    pb18, ps18, tot18 = eval_streams(st18)
    print(f"  V18 (mg=10)      : bodies={len(st18['bodies']):10,d} B | PPMd_b={pb18:10,d} + side={ps18:9,d} = {tot18:10,d} B ({tot18*8/len(raw100):.4f} bpb) | enc={t18_e:.1f}s")

    for label, m3, mg in [
        ("V19 (mg=10)     ", 40_000, 10),
        ("V19 (mg=40)     ", 40_000, 40),
        ("V19 (mg=80)     ", 40_000, 80),
        ("V19 (Tier1+2)   ", 0, 10),
    ]:
        cfg = Layer1V19Config(max_3byte=m3, min_3byte_gain=mg)
        t0 = time.perf_counter()
        st19 = encode_layer1_v19(raw100, cfg=cfg)
        te = time.perf_counter() - t0
        t0 = time.perf_counter()
        dec = decode_layer1_v19(st19, cfg=cfg)
        td = time.perf_counter() - t0
        assert dec == raw100, f"strat100 {label} BIT-EXACT MISMATCH!"
        pb, ps, tot = eval_streams(st19)
        print(
            f"  {label}: bodies={len(st19['bodies']):10,d} B ({len(st19['bodies'])-len(st18['bodies']):+10,d}) | "
            f"PPMd_b={pb:10,d} + side={ps:9,d} = {tot:10,d} B ({tot*8/len(raw100):.4f} bpb) | "
            f"delta={tot-tot18:+9,d} B | enc={te:.1f}s dec={td:.1f}s ({len(raw100)/1e6/td:.2f} MB/s) [OK]"
        )


if __name__ == "__main__":
    main()
