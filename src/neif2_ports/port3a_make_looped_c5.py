"""Port #3A: Export a Weight-Shared Looped NP2 `.c5` Container (`4x4=16L`, ~2.3M unique params) for Port #2 `cmix-neif-2.0`.

Uses `cmix-neif-2.0`'s own pure-Python `np2_container.py` + `weights_compress_v3.py`!
Reads a standard 16-layer NP2 `.c5` container (`3.74 MB`), keeps only `blocks.0..loop_unique-1`
for heavy attention/MLP weights (while keeping per-loop Attention Residual depth queries unique
for all 16 layers!), appends `loop_unique` to `config.ints[11]`, and writes a valid `FX2TFWP5`
(NP2) container (~1.0 MB!) with Lehmer-code bits-back compression that loads zero-copy into
our Port #2 `arena_build.cpp`!
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np


def make_looped_c5(neif_dir: Path, in_c5: Path, out_c5: Path, loop_unique: int = 4) -> dict:
    export_np2 = neif_dir / "training" / "tf" / "3_train" / "export" / "np2"
    export4 = neif_dir / "training" / "tf" / "3_train" / "export" / "export4"
    sys.path.insert(0, str(export_np2))
    sys.path.insert(0, str(export4))

    import np2_container  # type: ignore

    es = np2_container.read_container(str(in_c5))
    blk_re = re.compile(r"^blocks\.(\d+)\.(.+)$")

    kept = []
    dropped = 0
    for e in es:
        if e.name == "config.ints":
            arr = e.a.astype(np.int32).copy()
            if len(arr) <= 11:
                pad = np.zeros(12 - len(arr), dtype=np.int32)
                arr = np.concatenate([arr, pad])
            arr[11] = np.int32(loop_unique)
            kept.append(np2_container.Ent(e.name, e.code, arr))
            continue

        m = blk_re.match(e.name)
        if m:
            layer_idx = int(m.group(1))
            suffix = m.group(2)
            # Keep Attention Residual depth queries unique for ALL 16 layers!
            if layer_idx >= loop_unique and not any(
                k in suffix for k in ("ar_q", "q_mix", "q_mlp", "q_final", "attn_res")
            ):
                dropped += 1
                continue
        kept.append(e)

    # Build NP2 Lehmer-code permutation groups only over the `loop_unique` stored blocks
    # by temporarily presenting a `loop_unique`-length `config.kimi` to `np_groups()`.
    kept_for_gs = [
        (np2_container.Ent(e.name, e.code, e.a[:loop_unique].copy()) if e.name == "config.kimi" else e)
        for e in kept
    ]
    gs = np2_container.np_groups(kept_for_gs, True, True)
    blob, K, perm = np2_container.encode_np(kept, True, gs, True)
    out_c5.parent.mkdir(parents=True, exist_ok=True)
    out_c5.write_bytes(blob)

    # Round-trip verify with np2_container.read_container
    back = np2_container.read_container(str(out_c5))
    if len(back) != len(perm) or not all(b.same(p) for b, p in zip(back, perm)):
        raise RuntimeError("Port #3A NP2 round-trip verification FAILED!")

    in_sz = in_c5.stat().st_size
    out_sz = out_c5.stat().st_size
    info = {
        "in_c5": str(in_c5),
        "out_c5": str(out_c5),
        "loop_unique": loop_unique,
        "tensors_in": len(es),
        "tensors_out": len(kept),
        "tensors_dropped": dropped,
        "np2_groups": len(gs),
        "carried_K_bytes": int(K),
        "in_bytes": in_sz,
        "out_bytes": out_sz,
        "ratio": out_sz / max(in_sz, 1),
        "saved_2x_bytes": 2 * (in_sz - out_sz),
        "roundtrip_exact": True,
    }
    print(
        f"[Port #3A] Exported {loop_unique}x{16//loop_unique}=16L Looped NP2 .c5: "
        f"{in_sz:,} B -> {out_sz:,} B ({out_sz/in_sz*100:.1f}%, carried K={K:,} B, "
        f"2x Hutter savings = -{2*(in_sz-out_sz)/1e6:.2f} MB!)",
        flush=True,
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neif-dir", type=Path, required=True)
    ap.add_argument("--in-c5", type=Path, required=True)
    ap.add_argument("--out-c5", type=Path, required=True)
    ap.add_argument("--loop-unique", type=int, default=4)
    args = ap.parse_args()
    make_looped_c5(args.neif_dir, args.in_c5, args.out_c5, args.loop_unique)


if __name__ == "__main__":
    main()
