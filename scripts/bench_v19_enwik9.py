"""Verify Layer 1 V19 vs V18 across the FULL 1,000,000,000-byte data/enwik9 (100% bit-exact!)."""
from __future__ import annotations

import time
import zstandard as zstd

from src.layer1_v18 import decode_layer1_v18, encode_layer1_v18
from src.layer1_v19 import decode_layer1_v19, encode_layer1_v19


def main() -> None:
    cctx = zstd.ZstdCompressor(level=6)

    tot_raw = 0
    tot_v18_bodies = 0
    tot_v19_bodies = 0
    tot_v18_zst = 0
    tot_v19_zst = 0
    tot_v19_enc = 0.0
    tot_v19_dec = 0.0

    t_all = time.time()
    with open("data/enwik9", "rb") as f:
        for idx in range(10):
            raw = f.read(100_000_000)
            tot_raw += len(raw)

            s18 = encode_layer1_v18(raw)
            b18 = len(s18["bodies"])
            z18 = sum(len(cctx.compress(v)) for v in s18.values())
            tot_v18_bodies += b18
            tot_v18_zst += z18

            t0 = time.time()
            s19 = encode_layer1_v19(raw)
            te = time.time() - t0
            t0 = time.time()
            dec19 = decode_layer1_v19(s19)
            td = time.time() - t0
            assert dec19 == raw, f"V19 MISMATCH in chunk {idx}!"

            tot_v19_enc += te
            tot_v19_dec += td
            b19 = len(s19["bodies"])
            z19 = sum(len(cctx.compress(v)) for v in s19.values())
            tot_v19_bodies += b19
            tot_v19_zst += z19

            print(
                f"Chunk {idx + 1:2d}/10 [{idx * 100:3d}M-{(idx + 1) * 100:3d}M] BIT-EXACT | "
                f"bodies: {b18 / 1e6:5.2f}->{b19 / 1e6:5.2f}MB ({(b19 - b18) / 1e6:+5.2f}MB) | "
                f"Zstd-6: {z18 / 1e6:5.2f}->{z19 / 1e6:5.2f}MB ({(z19 - z18) / 1e3:+7.1f} KB) | "
                f"enc={te:.1f}s dec={td:.1f}s ({len(raw) / 1e6 / td:.1f} MB/s)",
                flush=True,
            )

    print(f"\n=== FULL {tot_raw:,} B enwik9 V19 VERIFIED 100% BIT-EXACT in {time.time() - t_all:.1f}s ===")
    print(f"V18 bodies : {tot_v18_bodies:,} B ({tot_v18_bodies / 1e6:.2f} MB)")
    print(
        f"V19 bodies : {tot_v19_bodies:,} B ({tot_v19_bodies / 1e6:.2f} MB) -> "
        f"{tot_v19_bodies - tot_v18_bodies:+,d} B ({100 * (tot_v19_bodies - tot_v18_bodies) / tot_v18_bodies:+.2f}%)"
    )
    print(f"V18 Zstd-6 : {tot_v18_zst:,} B ({tot_v18_zst / 1e6:.2f} MB)")
    print(
        f"V19 Zstd-6 : {tot_v19_zst:,} B ({tot_v19_zst / 1e6:.2f} MB) -> "
        f"{tot_v19_zst - tot_v18_zst:+,d} B ({100 * (tot_v19_zst - tot_v18_zst) / tot_v18_zst:+.2f}%)"
    )
    print(
        f"V19 speed  : enc={tot_v19_enc:.1f}s ({1000 / tot_v19_enc:.2f} MB/s), "
        f"dec={tot_v19_dec:.1f}s ({1000 / tot_v19_dec:.2f} MB/s)"
    )


if __name__ == "__main__":
    main()
