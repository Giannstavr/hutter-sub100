"""Local & Kaggle A/B benchmark for Bricks B12 + B13 + B14 on Layer 1 V16 bodies."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pyppmd
import torch

from src.layer1_v16 import encode_layer1_v16
from src.layer4_b12_b14 import (
    compile_layer4_cpp,
    run_layer4_b12_b13,
    train_and_eval_continuous_bitlstm,
)


def main() -> None:
    raw = Path("data/enwik8").read_bytes()[:2_000_000]
    streams = encode_layer1_v16(raw)
    bodies = np.frombuffer(streams["bodies"], dtype=np.uint8)
    n = len(bodies)
    ppmd_bpb = len(pyppmd.compress(streams["bodies"], max_order=12, mem_size=64 << 20)) * 8.0 / n
    print(f"V16 bodies: {n:,} B ({n / len(raw) * 100:.1f}% of 2 MB) | pyppmd O12 alone: {ppmd_bpb:.4f} bpb_stream", flush=True)

    # 1. Pure Classical B12+B13 (tau=0.0, no skip)
    r0 = run_layer4_b12_b13(bodies, adaptive_tau=0.0, table_bits=21, trace_n_bytes=200_000)
    print(
        f"[{r0.backend} tau=0.0] {n / r0.elapsed_sec / 1e3:.1f} KB/s ({r0.elapsed_sec:.2f}s) | "
        f"L0={r0.l0_bpb:.4f} -> L1+Bay={r0.l1_bay_bpb:.4f} -> SSE1={r0.sse1_bpb:.4f} -> SSE2={r0.sse2_bpb:.4f} bpb | "
        f"match={r0.match_hit_rate * 100:.1f}% gram={r0.grammar_active_rate * 100:.2f}% skip={r0.skip_rate * 100:.1f}%",
        flush=True,
    )

    # 2. Pure Classical B12+B13 with Adaptive Depth Fast-Path (tau=7.5)
    r1 = run_layer4_b12_b13(bodies, adaptive_tau=7.5, table_bits=21, trace_n_bytes=200_000)
    speedup = r0.elapsed_sec / max(r1.elapsed_sec, 1e-6)
    print(
        f"[{r1.backend} tau=7.5] {n / r1.elapsed_sec / 1e3:.1f} KB/s ({r1.elapsed_sec:.2f}s, {speedup:.2f}x faster!) | "
        f"L0={r1.l0_bpb:.4f} -> L1+Bay={r1.l1_bay_bpb:.4f} -> SSE1={r1.sse1_bpb:.4f} -> SSE2={r1.sse2_bpb:.4f} bpb "
        f"(d={r1.sse2_bpb - r0.sse2_bpb:+.4f}) | skip={r1.skip_rate * 100:.1f}%",
        flush=True,
    )

    # 3. Brick B14 Continuous-State Rich BITLSTM-48 on last 200 KB (1.6M bits!)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpp_so = compile_layer4_cpp(Path(".build_layer4"), Path("."))
    b14 = train_and_eval_continuous_bitlstm(
        r1.bit_feats, r1.bit_targets, r1.bit_skipped,
        device=dev, hidden_dim=48, n_streams=32, tbptt_len=256, epochs=2, cpp_so=cpp_so,
    )
    print(
        f"[B14 Continuous BITLSTM-48] params={b14['n_params']:,} (LZMA9={b14['wt_lzma_bytes']:,} B) | "
        f"base={b14['base_bpb']:.4f} -> BITLSTM={b14['bitlstm_fp32_bpb']:.4f} ({b14['bitlstm_delta_bpb']:+.4f} bpb) | "
        f"train={b14['train_sec']:.1f}s eval={b14['eval_sec']:.1f}s",
        flush=True,
    )
    if b14["bitlstm_cpp_int8_bpb"] is not None:
        print(
            f"[B14 C++ AVX2 INT8] bpb={b14['bitlstm_cpp_int8_bpb']:.4f} | "
            f"1-core speed={len(r1.bit_targets) / 8.0 / b14['cpp_avx2_sec'] / 1e3:.1f} KB/s ({b14['cpp_avx2_sec']:.2f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
