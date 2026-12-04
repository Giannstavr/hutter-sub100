"""Port #1 for clean `marwoelk/cmix-neif-2.0`: Stop resetting BITLSTM state every 1,024 bits.

0 B RAM, 0.0h CPU, 1-token change in `src/bit_head.cpp` (`seq = 1024 -> 0`).
`bit_head.cpp` already supports `seq == 0` natively (carries LSTM hidden/cell state
continuously across the stream, resetting only at weight-set boundaries).
"""

from __future__ import annotations

import argparse
from pathlib import Path


def apply_port1(neif_dir: Path) -> None:
    p = neif_dir / "src" / "bit_head.cpp"
    txt = p.read_text(encoding="utf-8")
    target = "static constexpr int seq = 1024;"
    repl = "static constexpr int seq = 0;  // Port #1: continuous BITLSTM state (0 RAM, 0 CPU)"
    if repl in txt:
        print("[Port #1] Already applied to src/bit_head.cpp", flush=True)
        return
    if target not in txt:
        raise RuntimeError(f"[Port #1] Anchor not found in {p}")
    p.write_text(txt.replace(target, repl, 1), encoding="utf-8")
    print(f"[Port #1] Applied BITLSTM seq=0 to {p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=Path, required=True)
    args = ap.parse_args()
    apply_port1(args.target)


if __name__ == "__main__":
    main()
