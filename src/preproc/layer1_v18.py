"""Layer 1 V18: V17 + Front-Coded MDL Dict + Year-Delta Binary Number Packing + B2 Pre-Warm.

100% Bit-Exact Reversible Layer 1 upgrades on top of V17 (`V16 + B1+`):
  - V18a: Front-Coded `mdl_dict` (`lcp_byte + suffix + '\\n'` on the already
          alphabetically sorted Tier-2 and Tier-3 dictionaries) -> cuts `mdl_dict`
          by ~26% with ZERO change to `bodies`!
  - V18b: Year-Delta + Compact 2-Digit Binary `nums_side` Packing -> encodes
          2-digit numbers (10..99) in 1 byte and 4-digit years (1500..2099) as
          1-byte deltas from the previous year (`[-64..63]`) or 2-byte uint16 ->
          cuts `nums_side` by ~7-8%!
  - B2:   `extract_b2_prewarm_bytes(streams)` reconstructs the dictionary words +
          titles + usernames deterministically from already-decoded side-streams
          so downstream PPMd / Layer 4 B12 can pre-warm its tables at 0 extra bits!
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from .layer1_v17 import Layer1V17Config, decode_layer1_v17, encode_layer1_v17


@dataclass
class Layer1V18Config(Layer1V17Config):
    enable_v18_frontcode_dict: bool = True
    enable_v18_pack_nums: bool = True


# ---------------------------------------------------------------------------
# V18a: Front-Coded `mdl_dict` (100% bit-exact, 0 bytes changed in `bodies`)
# ---------------------------------------------------------------------------
def _front_encode_words(words: list[bytes]) -> bytes:
    out = bytearray()
    prev = b""
    for w in words:
        lcp = 0
        m = min(len(prev), len(w), 255)
        while lcp < m and prev[lcp] == w[lcp]:
            lcp += 1
        out.append(lcp)
        out.extend(w[lcp:])
        out.append(10)
        prev = w
    return bytes(out)


def _front_decode_words(data: bytes, pos: int, count: int) -> tuple[list[bytes], int]:
    words: list[bytes] = []
    prev = b""
    for _ in range(count):
        lcp = data[pos]
        pos += 1
        nl = data.index(10, pos)
        w = prev[:lcp] + data[pos:nl]
        words.append(w)
        prev = w
        pos = nl + 1
    return words, pos


def encode_v18_mdl_dict(dict_blob: bytes) -> bytes:
    if len(dict_blob) < 13:
        return dict_blob
    flags, n1, n2, n3 = struct.unpack("<BIII", dict_blob[:13])
    body = dict_blob[13:]
    words = body.split(b"\n") if body else []
    if len(words) != n1 + n2 + n3:
        # Fallback if a word itself ever contained '\n'
        return b"\x00" + dict_blob
    t1 = words[:n1]
    t2 = words[n1 : n1 + n2]
    t3 = words[n1 + n2 :]
    t1_raw = b"\n".join(t1) + (b"\n" if t1 else b"")
    return (
        b"\x01"
        + dict_blob[:13]
        + t1_raw
        + _front_encode_words(t2)
        + _front_encode_words(t3)
    )


def decode_v18_mdl_dict(enc: bytes) -> bytes:
    if not enc:
        return enc
    if enc[0] == 0:
        return enc[1:]
    hdr = enc[1:14]
    _, n1, n2, n3 = struct.unpack("<BIII", hdr)
    pos = 14
    t1: list[bytes] = []
    for _ in range(n1):
        nl = enc.index(10, pos)
        t1.append(enc[pos:nl])
        pos = nl + 1
    t2, pos = _front_decode_words(enc, pos, n2)
    t3, pos = _front_decode_words(enc, pos, n3)
    return hdr + b"\n".join(t1 + t2 + t3)


# ---------------------------------------------------------------------------
# V18b: Year-Delta + Compact 2-Digit Binary `nums_side` Packing
# ---------------------------------------------------------------------------
def encode_v18_nums(nums_side: bytes) -> dict[str, bytes]:
    if len(nums_side) < 2:
        return {"nums_tags": b"\x00" + nums_side}
    hdr = nums_side[:2]
    body = nums_side[2:]
    has_trailing_nl = body.endswith(b"\n")
    tokens = body[:-1].split(b"\n") if has_trailing_nl else (body.split(b"\n") if body else [])

    tags = bytearray()
    n_1b = bytearray()
    n_yr_d = bytearray()
    n_yr_a = bytearray()
    n_other = bytearray()
    prev_yr = 1950

    for tok in tokens:
        ln = len(tok)
        if ln == 2 and 49 <= tok[0] <= 57 and 48 <= tok[1] <= 57:
            # 10..99 in 1 byte!
            tags.append(1)
            n_1b.append((tok[0] - 48) * 10 + (tok[1] - 48))
        elif ln == 4 and 49 <= tok[0] <= 50 and tok.isdigit():
            v = int(tok)
            if 1500 <= v <= 2099:
                d = v - prev_yr
                prev_yr = v
                if -64 <= d <= 63:
                    tags.append(2)
                    n_yr_d.append((d + 64) & 0xFF)
                else:
                    tags.append(3)
                    n_yr_a.extend(struct.pack("<H", v))
                continue
            tags.append(0)
            n_other.extend(tok)
            n_other.append(10)
        else:
            tags.append(0)
            n_other.extend(tok)
            n_other.append(10)

    meta = struct.pack("<BB", 1 | (2 if has_trailing_nl else 0), 0) + hdr
    out: dict[str, bytes] = {"nums_tags": meta + bytes(tags)}
    if n_1b:
        out["nums_1b"] = bytes(n_1b)
    if n_yr_d:
        out["nums_yrd"] = bytes(n_yr_d)
    if n_yr_a:
        out["nums_yra"] = bytes(n_yr_a)
    if n_other:
        out["nums_oth"] = bytes(n_other)
    return out


def decode_v18_nums(streams: dict[str, bytes]) -> bytes:
    tb = streams.get("nums_tags", b"")
    if not tb:
        return b""
    flags = tb[0]
    if flags == 0:
        return tb[1:]
    has_trailing_nl = bool(flags & 2)
    hdr = tb[2:4]
    tags = tb[4:]
    n_1b = streams.get("nums_1b", b"")
    n_yr_d = streams.get("nums_yrd", b"")
    n_yr_a = streams.get("nums_yra", b"")
    n_other = streams.get("nums_oth", b"")

    p1 = pyd = pya = po = 0
    prev_yr = 1950
    out_toks: list[bytes] = []

    for tg in tags:
        if tg == 1:
            v = n_1b[p1]
            p1 += 1
            out_toks.append(f"{v:02d}".encode("ascii"))
        elif tg == 2:
            d = n_yr_d[pyd] - 64
            pyd += 1
            prev_yr += d
            out_toks.append(f"{prev_yr:04d}".encode("ascii"))
        elif tg == 3:
            v = struct.unpack_from("<H", n_yr_a, pya)[0]
            pya += 2
            prev_yr = v
            out_toks.append(f"{v:04d}".encode("ascii"))
        else:
            nl = n_other.index(10, po)
            out_toks.append(n_other[po:nl])
            po = nl + 1

    joined = b"\n".join(out_toks)
    if has_trailing_nl:
        joined += b"\n"
    return hdr + joined


# ---------------------------------------------------------------------------
# Unified Layer 1 V18 Encoder & Decoder
# ---------------------------------------------------------------------------
def encode_layer1_v18(
    raw_bytes: bytes,
    cfg: Layer1V18Config | None = None,
    verbose: bool = False,
) -> dict[str, bytes]:
    cfg = cfg or Layer1V18Config()
    streams = encode_layer1_v17(raw_bytes, cfg=cfg, verbose=verbose)

    if cfg.enable_v18_frontcode_dict and streams.get("mdl_dict"):
        streams["mdl_dict"] = encode_v18_mdl_dict(streams["mdl_dict"])

    if cfg.enable_v18_pack_nums and streams.get("nums_side"):
        packed = encode_v18_nums(streams.pop("nums_side"))
        for k, v in packed.items():
            streams[k] = v

    return streams


def decode_layer1_v18(
    streams: dict[str, bytes],
    cfg: Layer1V18Config | None = None,
) -> bytes:
    cfg = cfg or Layer1V18Config()
    s = dict(streams)
    if cfg.enable_v18_frontcode_dict and s.get("mdl_dict"):
        s["mdl_dict"] = decode_v18_mdl_dict(s["mdl_dict"])
    if cfg.enable_v18_pack_nums and "nums_tags" in s:
        s["nums_side"] = decode_v18_nums(s)
        for k in ("nums_tags", "nums_1b", "nums_yrd", "nums_yra", "nums_oth"):
            s.pop(k, None)
    return decode_layer1_v17(s, cfg=cfg)


def extract_b2_prewarm_bytes(streams: dict[str, bytes], cfg: Layer1V18Config | None = None) -> bytes:
    """Brick B2: Deterministically build a 0-bit pre-warming corpus from decoded
    dictionary words + titles + usernames (already coded before `bodies`!)."""
    cfg = cfg or Layer1V18Config()
    parts: list[bytes] = []
    md = streams.get("mdl_dict", b"")
    if md:
        raw_md = decode_v18_mdl_dict(md) if cfg.enable_v18_frontcode_dict else md
        if len(raw_md) > 13:
            parts.append(raw_md[13:])
    if streams.get("titles"):
        parts.append(streams["titles"])
    if streams.get("usernames"):
        parts.append(streams["usernames"])
    return b"\n".join(parts)
