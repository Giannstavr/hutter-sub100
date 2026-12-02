"""Layer 1 V14: V10 Structural + P3 Predictive Case Folding + 1x Wikipedia-Learned Alpha-Sorted 1B/2B/3B MDL Dictionary.

Combines every verified Layer 1 breakthrough into a single 100% bit-exact lossless preprocessor:
  1. V10 Columnar XML + 32-knot integer rid->ts spline + username->id bijection +
     Decoupled Semantic TSP article ordering + linked years/dates + iw split + 1B wiki markup.
  2. P3 Context-Predictive Case Folding (removes ~75% of all capitalization markers).
  3. 1x Archive-Embedded Wikipedia-Learned Alpha-Sorted 1B/2B/3B Dictionary:
       - 0x00..0x7F : literal ASCII / V10 & P3 control bytes
       - 0x80..0xCF : 80 x 1-byte top words
       - 0xD0..0xEF : 32 x 254 = 8,128 x 2-byte words (2.1x more 2B slots than fx2-cmix WRT!)
       - 0xF0..0xFE : 15 x 254 x 254 = up to 967,740 x 3-byte words (MDL-pruned, alpha-sorted)
       - 0xFF       : escape for existing bytes >= 0x80 (UTF-8)
"""

from __future__ import annotations

import collections
import lzma
import re
import struct
import time
from pathlib import Path

from .layer1_algorithmic import decode_predictive_case, encode_predictive_case
from .layer1_v5 import Layer1V5Config, decode_layer1_v5, encode_layer1_v5

_WORD_RE = re.compile(rb"[a-z]{2,24}")
_SP_WORD_RE = re.compile(rb" ?[a-z]{2,24}")

_N_1BYTE = 80
_P2_START = 0x80 + _N_1BYTE          # 0xD0
_N_P2 = 32                           # 0xD0..0xEF
_P3_START = _P2_START + _N_P2        # 0xF0
_N_P3 = 0xFF - _P3_START             # 15 (0xF0..0xFE)
_MAX_2BYTE = _N_P2 * 254             # 8,128
_MAX_3BYTE = _N_P3 * 254 * 254       # 967,740

_V10_CFG = Layer1V5Config(
    html_entities=False,
    lcp_suffix_pipes=False,
    fold_years_dates=True,
    split_iw_cols=True,
    fold_markup=True,
    fold_top_phrases=False,
)


def encode_mdl_dict_v14(
    data: bytes,
    space_absorbed: bool = False,
    max_2byte: int = _MAX_2BYTE,
    max_3byte: int = 40_000,
    min_3byte_gain: int = 4,
) -> tuple[bytes, bytes]:
    """Encode case-folded bytes with a 1x archive-embedded alpha-sorted 1B/2B/3B MDL dictionary.

    Returns (encoded_bytes, dict_blob). 100% bit-exact reversible.
    """
    max_2byte = min(max_2byte, _MAX_2BYTE)
    max_3byte = min(max_3byte, _MAX_3BYTE)
    regex = _SP_WORD_RE if space_absorbed else _WORD_RE

    counts = collections.Counter(regex.findall(data))

    # Tier 1: Top 80 words by exact 1-byte net savings: c * (len - 1)
    ranked_1 = sorted(
        ((w, c * (len(w) - 1)) for w, c in counts.items() if len(w) >= 2 and c >= 20),
        key=lambda x: -x[1],
    )[:_N_1BYTE]
    dict_1 = [w for w, _ in ranked_1]
    used = set(dict_1)

    # Tier 2: Top 8,128 words by 2-byte net savings (amortized ~3.2 B dict cost in LZMA)
    ranked_2 = sorted(
        ((w, c * (len(w) - 2) - 4) for w, c in counts.items() if w not in used and len(w) >= 3 and c >= 3),
        key=lambda x: -x[1],
    )
    dict_2 = [w for w, gain in ranked_2[:max_2byte] if gain > 0]
    used.update(dict_2)

    # Tier 3: Up to max_3byte words by 3-byte net savings (len >= 4, gain >= min_3byte_gain)
    ranked_3 = sorted(
        ((w, c * (len(w) - 3) - 4) for w, c in counts.items() if w not in used and len(w) >= 4 and c >= 3),
        key=lambda x: -x[1],
    )
    dict_3 = [w for w, gain in ranked_3[:max_3byte] if gain >= min_3byte_gain]

    # Alphabetically sort dict_2 and dict_3 so morphological families share prefix bytes
    # AND the dictionary blob itself compresses ~2x better under LZMA!
    dict_2.sort()
    dict_3.sort()

    tok_to_code: dict[bytes, bytes] = {}
    for idx, w in enumerate(dict_1):
        tok_to_code[w] = bytes([0x80 + idx])
    for idx, w in enumerate(dict_2):
        p = _P2_START + (idx // 254)
        s = 1 + (idx % 254)
        tok_to_code[w] = bytes([p, s])
    for idx, w in enumerate(dict_3):
        p = _P3_START + (idx // (254 * 254))
        rem = idx % (254 * 254)
        s1 = 1 + (rem // 254)
        s2 = 1 + (rem % 254)
        tok_to_code[w] = bytes([p, s1, s2])

    # Fast single-pass replacement using regex.sub on escaped high-byte stream
    # First escape any existing byte >= 0x80 with 0xFF + byte
    # Fast path: only allocate if high bytes exist
    has_high = any(b >= 0x80 for b in data)
    if has_high:
        escaped = bytearray()
        # Use fast regex for runs of high bytes instead of Python byte-by-byte loop
        pos = 0
        for m in re.finditer(rb"[\x80-\xff]+", data):
            ms, me = m.span()
            if ms > pos:
                escaped.extend(data[pos:ms])
            for b in m.group(0):
                escaped.append(0xFF)
                escaped.append(b)
            pos = me
        if pos < len(data):
            escaped.extend(data[pos:])
        src = bytes(escaped)
    else:
        src = data

    # Single-pass C-level regex substitution for all matched words
    _get = tok_to_code.get
    out = regex.sub(lambda m: _get(m.group(0), m.group(0)), src)

    flags = 1 if space_absorbed else 0
    dict_blob = struct.pack("<BIII", flags, len(dict_1), len(dict_2), len(dict_3)) + b"\n".join(
        dict_1 + dict_2 + dict_3
    )
    return out, dict_blob


def decode_mdl_dict_v14(encoded: bytes, dict_blob: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_mdl_dict_v14."""
    _flags, n1, n2, n3 = struct.unpack("<BIII", dict_blob[:13])
    words = dict_blob[13:].split(b"\n") if (n1 + n2 + n3) > 0 else []
    dict_1 = words[:n1]
    dict_2 = words[n1 : n1 + n2]
    dict_3 = words[n1 + n2 : n1 + n2 + n3]

    # Build fast byte-sequence decoder using a single pass over non-ASCII tokens
    out = bytearray()
    n = len(encoded)
    pos = 0
    # Regex finds every token starting with >= 0x80 (C-speed scan over ASCII!)
    for m in re.finditer(rb"[\x80-\xff]", encoded):
        idx_pos = m.start()
        if idx_pos < pos:
            continue  # byte was consumed as part of a 2B/3B token or 0xFF escape
        if idx_pos > pos:
            out.extend(encoded[pos:idx_pos])
        b = encoded[idx_pos]
        if b == 0xFF:
            out.append(encoded[idx_pos + 1])
            pos = idx_pos + 2
        elif b < _P2_START:
            out.extend(dict_1[b - 0x80])
            pos = idx_pos + 1
        elif b < _P3_START:
            s = encoded[idx_pos + 1]
            out.extend(dict_2[(b - _P2_START) * 254 + (s - 1)])
            pos = idx_pos + 2
        else:
            s1 = encoded[idx_pos + 1]
            s2 = encoded[idx_pos + 2]
            out.extend(dict_3[(b - _P3_START) * (254 * 254) + (s1 - 1) * 254 + (s2 - 1)])
            pos = idx_pos + 3
    if pos < n:
        out.extend(encoded[pos:])
    return bytes(out)


def encode_layer1_v14(
    raw_bytes: bytes,
    space_absorbed: bool = False,
    max_3byte: int = 40_000,
    min_3byte_gain: int = 4,
    verbose: bool = False,
) -> dict[str, bytes]:
    """Full end-to-end Layer 1 V14 encoder (V10 + P3 Predictive Case + 1x Alpha-Sorted 1B/2B/3B Dict)."""
    t0 = time.time()
    streams = encode_layer1_v5(raw_bytes, _V10_CFG, verbose=verbose)
    if verbose:
        print(f"  [V14] V10 done in {time.time()-t0:.1f}s (bodies={len(streams['bodies'])/1e6:.2f} MB)", flush=True)
    t1 = time.time()
    bodies_case = encode_predictive_case(streams["bodies"])
    enc_bodies, dict_blob = encode_mdl_dict_v14(
        bodies_case,
        space_absorbed=space_absorbed,
        max_3byte=max_3byte,
        min_3byte_gain=min_3byte_gain,
    )
    if verbose:
        _fl, n1, n2, n3 = struct.unpack("<BIII", dict_blob[:13])
        print(
            f"  [V14] P3+Dict done in {time.time()-t1:.1f}s | vocab={n1}+{n2:,}+{n3:,}={n1+n2+n3:,} | "
            f"bodies={len(enc_bodies)/1e6:.2f} MB | raw_dict={len(dict_blob)/1e3:.1f} KB",
            flush=True,
        )
    streams["bodies"] = enc_bodies
    streams["mdl_dict"] = dict_blob
    return streams


def decode_layer1_v14(streams: dict[str, bytes], verbose: bool = False) -> bytes:
    """Exact bit-for-bit inverse of encode_layer1_v14."""
    t0 = time.time()
    bodies_case = decode_mdl_dict_v14(streams["bodies"], streams["mdl_dict"])
    bodies_v10 = decode_predictive_case(bodies_case)
    s_v10 = {k: v for k, v in streams.items() if k != "mdl_dict"}
    s_v10["bodies"] = bodies_v10
    raw = decode_layer1_v5(s_v10, _V10_CFG)
    if verbose:
        print(f"  [V14] Full decode done in {time.time()-t0:.1f}s ({len(raw)/1e6:.2f} MB)", flush=True)
    return raw


def main() -> None:
    raw25 = Path("data/enwik8").read_bytes()[:25_000_000]
    fx2_arch = 5_955_352
    fx2_tot = 6_271_104
    base_raw = 6_674_012

    print("=== Layer 1 V14 Ablation (25 MB enwik8, LZMA-6, 1x Wikipedia-Learned Dict) ===", flush=True)
    print(f"  [Ref Raw XML ] {base_raw:>10,} B (2.1357 bpb)", flush=True)
    print(f"  [Ref FX2 Arch] {fx2_arch:>10,} B (1.9057 bpb) | w/ 2x english.dic: {fx2_tot:>10,} B\n", flush=True)

    t0 = time.time()
    s_v10 = encode_layer1_v5(raw25, _V10_CFG, verbose=False)
    side_lzma = sum(len(lzma.compress(v, preset=6)) for k, v in s_v10.items() if k != "bodies" and v)
    bodies_v10 = s_v10["bodies"]
    bodies_case = encode_predictive_case(bodies_v10)
    print(f"V10 + P3 ready ({len(bodies_case)/1e6:.2f} MB) [{time.time()-t0:.1f}s]\n", flush=True)

    configs = [
        ("V14a_word_45k_1x", False, 40_000, 4),
        ("V14b_space_45k_1x", True, 40_000, 4),
        ("V14c_word_mdl_strict", False, 40_000, 10),
        ("V14d_space_mdl_strict", True, 40_000, 10),
    ]
    best_name, best_tot, best_cfg = "", 10**18, None
    for idx, (name, sp, m3, g3) in enumerate(configs, start=1):
        t1 = time.time()
        print(f"[{idx}/{len(configs)}] {name} (space_absorbed={sp}, min_3byte_gain={g3})...", flush=True)
        enc, dblob = encode_mdl_dict_v14(bodies_case, space_absorbed=sp, max_3byte=m3, min_3byte_gain=g3)
        dec = decode_predictive_case(decode_mdl_dict_v14(enc, dblob))
        assert dec == bodies_v10, f"BIT-EXACT FAILED for {name}!"
        _fl, n1, n2, n3 = struct.unpack("<BIII", dblob[:13])
        c_b = len(lzma.compress(enc, preset=6))
        c_d = len(lzma.compress(dblob, preset=6))
        tot = side_lzma + c_b + c_d
        print(
            f"  -> {tot:>10,} B ({tot/len(raw25)*8:.4f} bpb) | vs FX2 Arch: {tot-fx2_arch:+,} B ({(tot-fx2_arch)/fx2_arch*100:+.2f}%) | "
            f"vs FX2 Tot: {tot-fx2_tot:+,} B | vocab={n1}+{n2:,}+{n3:,} | bodies={len(enc)/1e6:.2f} MB (1x dict={c_d:,} B) [{time.time()-t1:.1f}s]",
            flush=True,
        )
        if tot < best_tot:
            best_tot = tot
            best_name = name
            best_cfg = (sp, m3, g3)

    print(f"\n=== FULL 100 MB enwik8 BIT-EXACT VERIFICATION ({best_name}) ===", flush=True)
    raw100 = Path("data/enwik8").read_bytes()
    sp, m3, g3 = best_cfg  # type: ignore[misc]
    t2 = time.time()
    streams100 = encode_layer1_v14(raw100, space_absorbed=sp, max_3byte=m3, min_3byte_gain=g3, verbose=True)
    recovered100 = decode_layer1_v14(streams100, verbose=True)
    assert recovered100 == raw100, "FULL 100 MB BIT-EXACT VERIFICATION FAILED!"
    print(f"  [OK] 100,000,000 bytes bit-exact roundtrip VERIFIED in {time.time()-t2:.1f}s!", flush=True)

    t3 = time.time()
    print("  Compressing all V14 streams with LZMA-6 on full 100 MB enwik8...", flush=True)
    c_streams = {k: len(lzma.compress(v, preset=6)) for k, v in streams100.items() if v}
    tot100 = sum(c_streams.values())
    print(
        f"  -> FULL 100 MB V14 Total (incl 1x dict={c_streams['mdl_dict']:,} B): {tot100:>10,} B "
        f"({tot100/len(raw100)*8:.4f} bpb) | bodies={len(streams100['bodies'])/1e6:.2f} MB [{time.time()-t3:.1f}s]",
        flush=True,
    )


if __name__ == "__main__":
    main()
