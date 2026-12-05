"""Build deterministic, page-aligned Stratified 100 MB (1/10th) & 10 MB (1/100th) enwik9 benchmarks.

Samples 10 equal slices evenly across the 10 x 100 MB bands of data/enwik9
(0M, 100M, 200M, ..., 900M), snapping cleanly to `<page>` .. `</page>` boundaries
and wrapping in a valid `<mediawiki>...</mediawiki>` envelope so Layer 1 XML
parsers see a 100% realistic 1/10th replica of full 1 GB enwik9!
"""
from __future__ import annotations

from pathlib import Path
import time


def build_stratified(src_path: Path, out_path: Path, target_mb: int) -> None:
    t0 = time.time()
    band_size = 100_000_000
    per_band = (target_mb * 1_000_000) // 10
    parts: list[bytes] = []

    with src_path.open("rb") as f:
        # Preserve exact MediaWiki header from byte 0 up to first <page>
        head_buf = f.read(16_384)
        first_page = head_buf.find(b"  <page>")
        if first_page < 0:
            first_page = head_buf.find(b"<page>")
        header = head_buf[:first_page]
        parts.append(header)

        n_pages_total = 0
        for band in range(10):
            base = band * band_size
            # Read slightly more than per_band so we can snap cleanly to <page> .. </page>
            f.seek(base)
            buf = f.read(per_band + 500_000)
            start = buf.find(b"  <page>")
            if start < 0:
                start = buf.find(b"<page>")
            end = buf.find(b"</page>\n", start + per_band - 200_000)
            if end < 0:
                end = buf.rfind(b"</page>\n")
            end += len(b"</page>\n")
            sl = buf[start:end]
            parts.append(sl)
            npages = sl.count(b"<page>")
            n_pages_total += npages
            print(
                f"  Band {band:2d} [{band * 100:3d}M]: {len(sl):10,d} B | {npages:5,d} pages | "
                f"Rambot={sl.count(b'Census Bureau]]'):4d} | Mapit={sl.count(b'Mapit-US'):4d}",
                flush=True,
            )

    parts.append(b"</mediawiki>\n")
    blob = b"".join(parts)
    out_path.write_bytes(blob)
    print(
        f"[Built] {out_path} -> {len(blob):,} B ({len(blob) / 1e6:.2f} MB) | "
        f"{n_pages_total:,} pages | Rambot={blob.count(b'Census Bureau]]'):,} | "
        f"Mapit={blob.count(b'Mapit-US'):,} | UTEX={blob.count(b'Public domain map courtesy of'):,} "
        f"[{time.time() - t0:.2f}s]\n",
        flush=True,
    )


def main() -> None:
    src = Path("data/enwik9")
    if not src.exists():
        raise FileNotFoundError("data/enwik9 not found!")
    build_stratified(src, Path("data/enwik9_strat10.xml"), target_mb=10)
    build_stratified(src, Path("data/enwik9_strat100.xml"), target_mb=100)


if __name__ == "__main__":
    main()
