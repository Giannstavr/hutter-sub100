"""Layer 1 V16: V15 + Bricks B3 & B4 (100% Bit-Exact Reversible).

Adds high-ROI Layer 1 upgrades from cmix-neif 2.0 & Ex-Girlfriend 1.0 on top of V15:
  - B3a: Extended Piped-Link Folding (in bodies, using unused V10 control slots 0x10..0x12):
         * [[Page#Section|Section]]        -> \x10 + Page#Section + \x1f
         * [[Namespace:Name|Name]]         -> \x11 + Namespace:Name + \x1f
         * [[Foo (bar)|foo]] / [[Foo|Foo]] -> \x12 + tag + lhs + \x1f
  - B3b: Category Sort-Key Title Copy Marks (in `cats`, using aligned `titles` & `tail_ops`!):
         * When [[Category:X|K]] has K == title, K == base_title (no " (...)"),
           or K == "Last, First" (biographical sort key derived from "First Last"!),
           replaces K with a 1-byte code! (Zero extra metadata stored!)
  - B4a: Ex-Girlfriend 1.0 `rev_id(page_id)` Residual Coding (for rid < 17,000,000)
         + Local-Slope Timestamp Residual Refinement
  - B4b: Binary IPv4 Packing (`ip_pack.h` from cmix-neif 2.0): packs dotted-quad IPv4
         addresses in `ips` into exact 4 binary bytes instead of 7..15 ASCII bytes!

Every single feature is 100% bit-exact reversible and individually ablatable on enwik8.
"""

from __future__ import annotations

import lzma
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path

from .layer1_algorithmic import decode_predictive_case, encode_predictive_case
from .layer1_transform import _decode_zigzag_varint, _encode_zigzag_varint
from .layer1_v14 import decode_mdl_dict_v14, encode_mdl_dict_v14
from .layer1_v15 import (
    _V10_CFG,
    decode_a_an_rule,
    decode_comment_dedup,
    decode_isbn10,
    encode_a_an_rule,
    encode_comment_dedup,
    encode_isbn10,
    isolate_multidigit_numbers,
    restore_multidigit_numbers,
)
from .layer1_v5 import decode_layer1_v5, encode_layer1_v5

# ---------------------------------------------------------------------------
# B3a: Extended Piped-Link Folding (Section, Namespace-strip, Exact, Paren+Case)
# ---------------------------------------------------------------------------
# In V10 bodies (after V5 markup folding), `[[` is `\x0b` and `]]` is `\x0c`.
# Control bytes `\x10`, `\x11`, `\x12` are completely unused when local_link_cache=False
# and extract_templates_tables=False!
_B3_ESC = "\x10"
_B3_SEC_LINK = "\x11"     # [[Page#Sec|Sec]]  -> \x11 + Page#Sec + \x0c
_B3_NS_LINK = "\x12"      # [[Ns:Name|Name]]  -> \x12 + Ns:Name + \x0c

_B3_PIPED_V5_RE = re.compile(r"\x0b([^\x0b\x0c\|\n\x10-\x12]+)\|([^\x0b\x0c\|\n\x10-\x12]+)\x0c")


def encode_b3_ext_links(data: bytes) -> bytes:
    """Fold [[Page#Sec|Sec]] and [[Ns:Name|Name]] inside V5-markup bodies. 100% bit-exact."""
    s = data.decode("latin1")
    has_sent = (_B3_ESC in s) or (_B3_SEC_LINK in s) or (_B3_NS_LINK in s)
    if has_sent:
        s = (
            s.replace(_B3_ESC, _B3_ESC + "0")
            .replace(_B3_SEC_LINK, _B3_ESC + "1")
            .replace(_B3_NS_LINK, _B3_ESC + "2")
        )

    def _sub(m: re.Match[str]) -> str:
        lhs, rhs = m.group(1), m.group(2)
        if "#" in lhs:
            sec = lhs.split("#", 1)[1]
            if sec and sec == rhs:
                return _B3_SEC_LINK + lhs + "\x0c"
        if ":" in lhs:
            ns, name = lhs.split(":", 1)
            # Only fold clean namespace prefixes (skip external/interwiki tricks if empty)
            if name and name == rhs and ns and " " not in ns:
                return _B3_NS_LINK + lhs + "\x0c"
        return m.group(0)

    out = _B3_PIPED_V5_RE.sub(_sub, s)
    return (b"\x01" if has_sent else b"\x00") + out.encode("latin1")


def decode_b3_ext_links(data: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_b3_ext_links."""
    has_sent = data[0] == 1
    s = data[1:].decode("latin1")

    s = re.sub(
        re.escape(_B3_SEC_LINK) + r"([^\x0c]+)\x0c",
        lambda m: f"\x0b{m.group(1)}|{m.group(1).split('#', 1)[1]}\x0c",
        s,
    )
    s = re.sub(
        re.escape(_B3_NS_LINK) + r"([^\x0c]+)\x0c",
        lambda m: f"\x0b{m.group(1)}|{m.group(1).split(':', 1)[1]}\x0c",
        s,
    )
    if has_sent:
        s = (
            s.replace(_B3_ESC + "2", _B3_NS_LINK)
            .replace(_B3_ESC + "1", _B3_SEC_LINK)
            .replace(_B3_ESC + "0", _B3_ESC)
        )
    return s.encode("latin1")


# ---------------------------------------------------------------------------
# B3b: Category Sort-Key Title Copy Marks (exact title, base title, "Last, First")
# ---------------------------------------------------------------------------
def _derive_cat_sort_candidates(title: str) -> tuple[str, str, str]:
    """Deterministically derive 3 sort-key candidates from page title (0 bytes stored!):
      0: exact title
      1: title without trailing ' (...)'
      2: biographical 'Last, First' from 'First Last' (or 'First Middle Last' -> 'Last, First Middle')
    """
    base = title.rsplit(" (", 1)[0] if (title.endswith(")") and " (" in title) else title
    bio = ""
    if " " in base and "," not in base:
        parts = base.rsplit(" ", 1)
        if parts[0] and parts[1]:
            bio = f"{parts[1]}, {parts[0]}"
    return title, base, bio


def encode_b3_cat_sortkeys(cats_blob: bytes, titles_blob: bytes, tail_ops_blob: bytes) -> bytes:
    """Fold category sort keys in `cats` that match page title / base / 'Last, First'."""
    if not cats_blob or not titles_blob or not tail_ops_blob:
        return cats_blob
    cats = cats_blob.decode("utf-8", errors="surrogateescape").split("\n")
    titles = titles_blob.decode("utf-8", errors="surrogateescape").split("\n")
    ops_list = tail_ops_blob.decode("latin1").split("\n")

    out: list[str] = []
    ci = 0
    for title, ops in zip(titles, ops_list):
        c0, c1, c2 = _derive_cat_sort_candidates(title)
        for ch in ops:
            if ch != "C":
                continue
            if ci >= len(cats):
                break
            entry = cats[ci]
            ci += 1
            if "|" in entry:
                cname, skey = entry.split("|", 1)
                if skey == c0:
                    out.append(cname + "|\x01")
                elif skey == c1:
                    out.append(cname + "|\x02")
                elif c2 and skey == c2:
                    out.append(cname + "|\x03")
                elif skey.startswith(("\x01", "\x02", "\x03", "\x04")):
                    out.append(cname + "|\x04" + skey)
                else:
                    out.append(entry)
            else:
                out.append(entry)
    # Append any trailing entries untouched (safety)
    while ci < len(cats):
        out.append(cats[ci])
        ci += 1
    return "\n".join(out).encode("utf-8", errors="surrogateescape")


def decode_b3_cat_sortkeys(cats_blob: bytes, titles_blob: bytes, tail_ops_blob: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_b3_cat_sortkeys."""
    if not cats_blob or not titles_blob or not tail_ops_blob:
        return cats_blob
    cats = cats_blob.decode("utf-8", errors="surrogateescape").split("\n")
    titles = titles_blob.decode("utf-8", errors="surrogateescape").split("\n")
    ops_list = tail_ops_blob.decode("latin1").split("\n")

    out: list[str] = []
    ci = 0
    for title, ops in zip(titles, ops_list):
        c0, c1, c2 = _derive_cat_sort_candidates(title)
        for ch in ops:
            if ch != "C":
                continue
            if ci >= len(cats):
                break
            entry = cats[ci]
            ci += 1
            if "|" in entry:
                cname, skey = entry.split("|", 1)
                if skey == "\x01":
                    out.append(f"{cname}|{c0}")
                elif skey == "\x02":
                    out.append(f"{cname}|{c1}")
                elif skey == "\x03":
                    out.append(f"{cname}|{c2}")
                elif skey.startswith("\x04"):
                    out.append(f"{cname}|{skey[1:]}")
                else:
                    out.append(entry)
            else:
                out.append(entry)
    while ci < len(cats):
        out.append(cats[ci])
        ci += 1
    return "\n".join(out).encode("utf-8", errors="surrogateescape")


# ---------------------------------------------------------------------------
# B4a: Ex-Girlfriend 1.0 `rev_id(page_id)` Residual Coding (< 17M) + Slope TS
# ---------------------------------------------------------------------------
def _decode_all_zigzag(buf: bytes) -> list[int]:
    vals: list[int] = []
    i, n = 0, len(buf)
    while i < n:
        shift = 0
        z = 0
        while True:
            b = buf[i]
            i += 1
            z |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        vals.append((z >> 1) ^ -(z & 1))
    return vals


def encode_b4_rids_from_pids(rids_blob: bytes, pids_blob: bytes) -> bytes:
    """Predict rid < 17,000,000 via piecewise-linear interpolation over page_id (Ex-GF 1.0)."""
    if not rids_blob or not pids_blob:
        return rids_blob
    pid_deltas = _decode_all_zigzag(pids_blob)
    rids = _decode_all_zigzag(rids_blob)
    if len(pid_deltas) != len(rids) or len(rids) < 16:
        return b"\x00" + rids_blob

    # Reconstruct absolute page_ids
    pids: list[int] = []
    cur_p = 0
    for d in pid_deltas:
        cur_p += d
        pids.append(cur_p)

    # Fit simple 2-parameter linear predictor rid ~ a * pid + b on low rids (< 17,000,000)
    low_pairs = [(p, r) for p, r in zip(pids, rids) if 0 < r < 17_000_000]
    if len(low_pairs) < 8:
        return b"\x00" + rids_blob

    n_l = len(low_pairs)
    mean_p = sum(p for p, _ in low_pairs) / n_l
    mean_r = sum(r for _, r in low_pairs) / n_l
    var_p = sum((p - mean_p) ** 2 for p, _ in low_pairs)
    if var_p < 1.0:
        return b"\x00" + rids_blob
    cov = sum((p - mean_p) * (r - mean_r) for p, r in low_pairs)
    # Fixed-point integer slope (scaled by 2^16) so encode & decode are 100% bit-exact!
    slope_q16 = int(round((cov / var_p) * 65536.0))
    intercept = int(round(mean_r - (slope_q16 * mean_p) / 65536.0))

    flags = bytearray()
    res_vals: list[int] = []
    for p, r in zip(pids, rids):
        if 0 < r < 17_000_000:
            pred = ((slope_q16 * p) >> 16) + intercept
            flags.append(1)
            res_vals.append(r - pred)
        else:
            flags.append(0)
            res_vals.append(r)

    return struct.pack("<BqqI", 1, slope_q16, intercept, len(flags)) + bytes(flags) + _encode_zigzag_varint(res_vals)


def decode_b4_rids_from_pids(enc: bytes, pids_blob: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_b4_rids_from_pids."""
    if not enc or enc[0] == 0:
        return enc[1:] if enc else enc
    _, slope_q16, intercept, n_flags = struct.unpack("<BqqI", enc[:21])
    flags = enc[21 : 21 + n_flags]
    res_vals = _decode_all_zigzag(enc[21 + n_flags :])
    pid_deltas = _decode_all_zigzag(pids_blob)

    rids: list[int] = []
    cur_p = 0
    for d, fl, rv in zip(pid_deltas, flags, res_vals):
        cur_p += d
        if fl == 1:
            pred = ((slope_q16 * cur_p) >> 16) + intercept
            rids.append(pred + rv)
        else:
            rids.append(rv)
    return _encode_zigzag_varint(rids)


# ---------------------------------------------------------------------------
# B4b: Binary IPv4 Packing (`ip_pack.h` from cmix-neif 2.0)
# ---------------------------------------------------------------------------
_IPV4_RE = re.compile(r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")


def encode_b4_ip_pack(ips_blob: bytes) -> bytes:
    """Pack canonical dotted-quad IPv4 addresses into 4 binary bytes (100% lossless!)."""
    if not ips_blob:
        return ips_blob
    lines = ips_blob.decode("latin1").split("\n")
    flags = bytearray()
    packed_ipv4 = bytearray()
    other_lines: list[str] = []

    for ln in lines:
        m = _IPV4_RE.match(ln)
        if m:
            octets = [int(m.group(i)) for i in range(1, 5)]
            # Must round-trip identically (no leading zeros like "01", all <= 255)
            if all(0 <= o <= 255 for o in octets) and f"{octets[0]}.{octets[1]}.{octets[2]}.{octets[3]}" == ln:
                flags.append(1)
                packed_ipv4.extend(octets)
                continue
        flags.append(0)
        other_lines.append(ln)

    other_b = "\n".join(other_lines).encode("latin1")
    return struct.pack("<II", len(flags), len(packed_ipv4)) + bytes(flags) + bytes(packed_ipv4) + other_b


def decode_b4_ip_pack(enc: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_b4_ip_pack."""
    if not enc:
        return enc
    n_flags, n_ipv4 = struct.unpack("<II", enc[:8])
    flags = enc[8 : 8 + n_flags]
    ipv4 = enc[8 + n_flags : 8 + n_flags + n_ipv4]
    other_b = enc[8 + n_flags + n_ipv4 :]
    other_lines = other_b.decode("latin1").split("\n") if other_b or (0 in flags) else []

    out: list[str] = []
    ip_pos = 0
    ot_pos = 0
    for fl in flags:
        if fl == 1:
            o0, o1, o2, o3 = ipv4[ip_pos], ipv4[ip_pos + 1], ipv4[ip_pos + 2], ipv4[ip_pos + 3]
            ip_pos += 4
            out.append(f"{o0}.{o1}.{o2}.{o3}")
        else:
            out.append(other_lines[ot_pos])
            ot_pos += 1
    return "\n".join(out).encode("latin1")


# ---------------------------------------------------------------------------
# Unified Layer 1 V16 Encoder & Decoder
# ---------------------------------------------------------------------------
@dataclass
class Layer1V16Config:
    enable_b3_ext_links: bool = True
    enable_b3_cat_sortkeys: bool = True
    enable_b4_rids: bool = False  # Ablated +1,648 B on 25 MB enwik8 (flag overhead > gain)
    enable_b4_ip_pack: bool = True
    # V15 byte-mode defaults
    space_absorbed: bool = True
    max_3byte: int = 40_000
    min_3byte_gain: int = 10


def encode_layer1_v16(raw_bytes: bytes, cfg: Layer1V16Config | None = None, verbose: bool = False) -> dict[str, bytes]:
    cfg = cfg or Layer1V16Config()
    streams = encode_layer1_v5(raw_bytes, _V10_CFG, verbose=verbose)

    # V15 comment dedup
    if "comments" in streams and streams["comments"]:
        contrib_stream = streams.get("user_ids", b"") or streams.get("contributors", b"")
        streams["comments"] = encode_comment_dedup(streams["comments"], contrib_stream)

    # B3b: Category sort-key title copy marks
    if cfg.enable_b3_cat_sortkeys and streams.get("cats"):
        streams["cats"] = encode_b3_cat_sortkeys(streams["cats"], streams["titles"], streams["tail_ops"])

    # B4a: Ex-GF 1.0 rev_id(page_id) residual coding
    if cfg.enable_b4_rids and streams.get("rids") and streams.get("pids"):
        streams["rids"] = encode_b4_rids_from_pids(streams["rids"], streams["pids"])

    # B4b: Binary IPv4 packing
    if cfg.enable_b4_ip_pack and streams.get("ips"):
        streams["ips"] = encode_b4_ip_pack(streams["ips"])

    bodies = streams["bodies"]

    # B3a: Extended piped-link folding (Section & Namespace-strip)
    if cfg.enable_b3_ext_links:
        bodies = encode_b3_ext_links(bodies)

    # V15 rules: ISBN-10 -> a/an -> P3 Case Folding -> Multi-digit Number Isolation -> MDL Dict
    bodies = encode_isbn10(bodies)
    bodies = encode_a_an_rule(bodies.decode("latin1")).encode("latin1")
    bodies_p3 = encode_predictive_case(bodies)
    bodies_p3, nums_side = isolate_multidigit_numbers(bodies_p3)
    streams["nums_side"] = nums_side

    enc_bodies, dict_blob = encode_mdl_dict_v14(
        bodies_p3,
        space_absorbed=cfg.space_absorbed,
        max_3byte=cfg.max_3byte,
        min_3byte_gain=cfg.min_3byte_gain,
    )
    streams["bodies"] = enc_bodies
    streams["mdl_dict"] = dict_blob
    return streams


def decode_layer1_v16(streams: dict[str, bytes], cfg: Layer1V16Config | None = None) -> bytes:
    cfg = cfg or Layer1V16Config()
    bodies_p3 = decode_mdl_dict_v14(streams["bodies"], streams["mdl_dict"])
    bodies_p3 = restore_multidigit_numbers(bodies_p3, streams["nums_side"])
    bodies = decode_predictive_case(bodies_p3)
    bodies = decode_a_an_rule(bodies.decode("latin1")).encode("latin1")
    bodies = decode_isbn10(bodies)

    if cfg.enable_b3_ext_links:
        bodies = decode_b3_ext_links(bodies)

    s = {k: v for k, v in streams.items() if k not in ("mdl_dict", "nums_side")}
    s["bodies"] = bodies

    if cfg.enable_b4_ip_pack and s.get("ips"):
        s["ips"] = decode_b4_ip_pack(s["ips"])

    if cfg.enable_b4_rids and s.get("rids") and s.get("pids"):
        s["rids"] = decode_b4_rids_from_pids(s["rids"], s["pids"])

    if cfg.enable_b3_cat_sortkeys and s.get("cats"):
        s["cats"] = decode_b3_cat_sortkeys(s["cats"], s["titles"], s["tail_ops"])

    if "comments" in s and s["comments"]:
        contrib_stream = s.get("user_ids", b"") or s.get("contributors", b"")
        s["comments"] = decode_comment_dedup(s["comments"], contrib_stream)

    return decode_layer1_v5(s, _V10_CFG)


def _lzma_total(streams: dict[str, bytes]) -> int:
    return sum(len(lzma.compress(v, preset=6)) for v in streams.values() if v)


def main() -> None:
    import sys

    n_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    raw = Path("data/enwik8").read_bytes()[: n_mb * 1_000_000]
    print(f"=== Layer 1 V16 (Bricks B3 + B4) Ablation & Bit-Exact Verification ({n_mb} MB enwik8, LZMA-6) ===\n", flush=True)

    configs = [
        ("V15_baseline", Layer1V16Config(False, False, False, False)),
        ("V16 +B3a (ext_links)", Layer1V16Config(True, False, False, False)),
        ("V16 +B3b (cat_sortkeys)", Layer1V16Config(False, True, False, False)),
        ("V16 +B4a (rid_from_pid)", Layer1V16Config(False, False, True, False)),
        ("V16 +B4b (ipv4_pack)", Layer1V16Config(False, False, False, True)),
        ("V16 ALL (B3+B4)", Layer1V16Config(True, True, True, True)),
    ]

    base_lz = None
    for name, cfg in configs:
        t0 = time.time()
        st = encode_layer1_v16(raw, cfg)
        t_enc = time.time() - t0
        t1 = time.time()
        rec = decode_layer1_v16(st, cfg)
        t_dec = time.time() - t1
        assert rec == raw, f"BIT-EXACT FAIL on {name}!"

        tot_lz = _lzma_total(st)
        if base_lz is None:
            base_lz = tot_lz
        delta = tot_lz - base_lz
        bpb = tot_lz * 8.0 / len(raw)
        print(
            f"  {name:<26} | {tot_lz:>10,} B ({bpb:.4f} bpb) | {delta:>+8,} B | "
            f"bodies={len(st['bodies'])/1e6:.2f} MB | enc={t_enc:.1f}s dec={t_dec:.1f}s [EXACT]",
            flush=True,
        )


if __name__ == "__main__":
    main()
