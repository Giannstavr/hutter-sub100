"""Verify V19 is NOT noisy for neural/context models: compare V18 vs V19 under Layer 4 B12+B13 v3 on strat10!"""
from __future__ import annotations

import lzma
from pathlib import Path
import numpy as np
import pyppmd

from src.layer1_v18 import encode_layer1_v18
from src.layer1_v19 import Layer1V19Config, encode_layer1_v19
from src.layer4_b12_b14 import run_layer4_b12_b13


def best_sz(b: bytes) -> int:
    if not b:
        return 0
    return min(
        len(lzma.compress(b, preset=6)),
        len(pyppmd.compress(b, max_order=12, mem_size=32 << 20)) + 8,
    )


def main():
    raw = Path("data/enwik9_strat10.xml").read_bytes()
    for name, st in [
        ("V18 (mg=10)", encode_layer1_v18(raw)),
        ("V19 (mg=10)", encode_layer1_v19(raw, Layer1V19Config(min_3byte_gain=10))),
        ("V19 (mg=40)", encode_layer1_v19(raw, Layer1V19Config(min_3byte_gain=40))),
    ]:
        bodies = np.frombuffer(st["bodies"], dtype=np.uint8)
        res = run_layer4_b12_b13(bodies, table_bits=20, adaptive_tau=7.5, trace_n_bytes=0)
        b_bytes = int(round(res.sse2_bpb * len(bodies) / 8.0))
        s_bytes = sum(best_sz(v) for k, v in st.items() if k != "bodies")
        tot = b_bytes + s_bytes
        print(
            f"{name:<12s} | bodies={len(bodies):9,d} B | B12+B13={res.sse2_bpb:.4f} bpb_s "
            f"({b_bytes:9,d} B) + side={s_bytes:7,d} B = {tot:9,d} B ({tot*8/len(raw):.4f} bpb_raw)"
        )


if __name__ == "__main__":
    main()
