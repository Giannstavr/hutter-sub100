"""Verify Layer 1 V17 vs V16 across the FULL 1,000,000,000-byte data/enwik9."""
import time
import zstandard as zstd

from src.brick_b1_bot_templates import BrickB1BotExtractor
from src.layer1_v16 import decode_layer1_v16, encode_layer1_v16
from src.layer1_v17 import decode_layer1_v17, encode_layer1_v17


def main() -> None:
    cctx = zstd.ZstdCompressor(level=6)
    ext = BrickB1BotExtractor()

    tot_raw = 0
    tot_b1_matched = 0
    tot_v16_bodies = 0
    tot_v17_bodies = 0
    tot_v16_zst = 0
    tot_v17_zst = 0
    tot_v17_enc = 0.0
    tot_v17_dec = 0.0
    agg: dict[str, int] = {}

    t_all = time.time()
    with open("data/enwik9", "rb") as f:
        for idx in range(10):
            raw = f.read(100_000_000)
            tot_raw += len(raw)

            # 1. B1+ stats
            _, _, st_b1 = ext.encode(raw)
            for k, v in st_b1.items():
                agg[k] = agg.get(k, 0) + v
            rmb = st_b1["raw_matched_bytes"]
            tot_b1_matched += rmb

            # 2. V16
            s16 = encode_layer1_v16(raw)
            assert decode_layer1_v16(s16) == raw, f"V16 mismatch chunk {idx}"
            b16 = len(s16["bodies"])
            z16 = sum(len(cctx.compress(v)) for v in s16.values())
            tot_v16_bodies += b16
            tot_v16_zst += z16

            # 3. V17
            t0 = time.time()
            s17 = encode_layer1_v17(raw)
            te = time.time() - t0
            t0 = time.time()
            dec17 = decode_layer1_v17(s17)
            td = time.time() - t0
            assert dec17 == raw, f"V17 mismatch chunk {idx}"
            tot_v17_enc += te
            tot_v17_dec += td
            b17 = len(s17["bodies"])
            z17 = sum(len(cctx.compress(v)) for v in s17.values())
            tot_v17_bodies += b17
            tot_v17_zst += z17

            print(
                f"Chunk {idx + 1:2d}/10 [{idx * 100:3d}M-{(idx + 1) * 100:3d}M] EXACT | "
                f"B1+={rmb / 1e6:5.2f}MB | bodies: {b16 / 1e6:5.2f}->{b17 / 1e6:5.2f}MB | "
                f"Zstd-6: {z16 / 1e6:5.2f}->{z17 / 1e6:5.2f}MB ({(z17 - z16) / 1e3:+7.1f} KB) | "
                f"enc={te:.1f}s dec={td:.1f}s",
                flush=True,
            )

    print(f"\n=== FULL {tot_raw:,} B enwik9 V17 VERIFIED 100% BIT-EXACT in {time.time() - t_all:.1f}s ===")
    print(f"B1+ raw matched : {tot_b1_matched:,} B ({100 * tot_b1_matched / tot_raw:.2f}% of 1 GB)")
    print(f"B1+ counts      : {agg}")
    print(f"V16 bodies      : {tot_v16_bodies:,} B ({tot_v16_bodies / 1e6:.2f} MB)")
    print(
        f"V17 bodies      : {tot_v17_bodies:,} B ({tot_v17_bodies / 1e6:.2f} MB) -> "
        f"{tot_v17_bodies - tot_v16_bodies:+,d} B ({100 * (tot_v17_bodies - tot_v16_bodies) / tot_v16_bodies:+.2f}%)"
    )
    print(f"V16 Zstd-6      : {tot_v16_zst:,} B ({tot_v16_zst / 1e6:.2f} MB)")
    print(
        f"V17 Zstd-6      : {tot_v17_zst:,} B ({tot_v17_zst / 1e6:.2f} MB) -> "
        f"{tot_v17_zst - tot_v16_zst:+,d} B ({100 * (tot_v17_zst - tot_v16_zst) / tot_v16_zst:+.2f}%)"
    )
    print(
        f"V17 total time  : enc={tot_v17_enc:.1f}s ({1000 / tot_v17_enc:.2f} MB/s), "
        f"dec={tot_v17_dec:.1f}s ({1000 / tot_v17_dec:.2f} MB/s)"
    )


if __name__ == "__main__":
    main()
