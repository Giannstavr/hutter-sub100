"""Download and verify official enwik8 (first 100,000,000 bytes of enwik9)."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

ENWIK8_URL = "https://mattmahoney.net/dc/enwik8.zip"
EXPECTED_BYTES = 100_000_000
EXPECTED_MD5 = "a1fa5ffddb56f4953e226637dabbb36a"


def main() -> None:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "enwik8.zip"
    out_path = data_dir / "enwik8"

    if out_path.exists() and out_path.stat().st_size == EXPECTED_BYTES:
        print(f"enwik8 already present at {out_path} ({EXPECTED_BYTES:,} bytes).")
        return

    print(f"Downloading {ENWIK8_URL} -> {zip_path} ...")
    urllib.request.urlretrieve(ENWIK8_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract("enwik8", path=data_dir)

    size = out_path.stat().st_size
    md5 = hashlib.md5(out_path.read_bytes()).hexdigest()
    assert size == EXPECTED_BYTES, f"Unexpected size: {size} != {EXPECTED_BYTES}"
    print(f"Verified enwik8: {size:,} bytes | md5={md5} (expected={EXPECTED_MD5})")


if __name__ == "__main__":
    main()
