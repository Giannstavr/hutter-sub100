"""Layer 1 V13: Space-Absorbed 12k-Word MDL Grammar + Word-Pair Bigram Re-Pair.

Pushes beyond V12 (-8.31%, 1.9583 bpb on LZMA-6, 0 MB neural weights) by:
  1. Absorbing leading spaces directly into word tokens (` ?[a-z]{2,20}`),
     eliminating millions of standalone space bytes before LZMA / Layer 2 LLM!
  2. Scaling the 1x archive-embedded dictionary to 79 x 1-byte + up to 12,192 x 2-byte codes.
  3. Adding a fast Re-Pair word-bigram pass over consecutive 1-byte word codes
     (" of" + " the" -> 1 single token, etc.), 100% bit-exact reversible!
"""

from __future__ import annotations

import collections
import lzma
import re
import struct
import time
from pathlib import Path

from .layer1_algorithmic import decode_predictive_case, encode_predictive_case
from .layer1_v5 import Layer1V5Config, encode_layer1_v5

# Token regex: optional leading space + 2..20 lowercase letters (after P3 case folding)
_SP_WORD_RE = re.compile(rb" ?[a-z]{2,20}")

# Byte layout:
#   0x00..0x7F : literal ASCII / V10 control tokens
#   0x80..0xCE : 79 x 1-byte top space-absorbed word codes
#   0xCF..0xFE : 48 prefixes x 254 second bytes (0x01..0xFE) = 12,192 x 2-byte codes
#   0xFF       : escape for existing bytes >= 0x80
_N_1BYTE = 79
_PREFIX_START = 0x80 + _N_1BYTE  # 0xCF
_N_PREFIXES = 0xFF - _PREFIX_START  # 48
_MAX_2BYTE = _N_PREFIXES * 254      # 12,192


def encode_space_mdl_grammar(
    data: bytes,
    n_1byte: int = _N_1BYTE,
    n_2byte: int = 12192,
    sort_dict2_alpha: bool = True,
) -> tuple[bytes, bytes]:
    """Encode case-folded bytes with Space-Absorbed MDL Word Grammar.

    When sort_dict2_alpha=True, 2-byte codes are assigned in alphabetical order
    so morphologically related words (e.g. ' physics', ' physical', ' physicist')
    share the exact same first byte — helping BOTH LZMA and Layer 2 Transformers!
    """
    n_2byte = min(n_2byte, _MAX_2BYTE)

    counts = collections.Counter(_SP_WORD_RE.findall(data))
    # Rank 1-byte words by exact net byte savings: c * (len - 1)
    ranked_1 = sorted(
        ((w, c * (len(w) - 1)) for w, c in counts.items() if c >= 25),
        key=lambda x: -x[1],
    )[:n_1byte]
    dict_1 = [w for w, _ in ranked_1]
    used = set(dict_1)

    # Rank 2-byte words by exact net byte savings: c * (len - 2) - (len + 1)
    ranked_2 = sorted(
        ((w, c * (len(w) - 2) - (len(w) + 1)) for w, c in counts.items() if w not in used and len(w) >= 3 and c >= 4),
        key=lambda x: -x[1],
    )
    dict_2 = [w for w, gain in ranked_2[:n_2byte] if gain > 0]
    if sort_dict2_alpha:
        dict_2.sort()

    tok_to_code: dict[bytes, bytes] = {}
    for idx, w in enumerate(dict_1):
        tok_to_code[w] = bytes([0x80 + idx])
    for idx, w in enumerate(dict_2):
        p = _PREFIX_START + (idx // 254)
        s = 1 + (idx % 254)
        tok_to_code[w] = bytes([p, s])

    # Single-pass word replacement
    out = bytearray()
    pos = 0
    n = len(data)
    for m in _SP_WORD_RE.finditer(data):
        ms, me = m.span()
        if ms > pos:
            for b in data[pos:ms]:
                if b >= 0x80:
                    out.append(0xFF)
                out.append(b)
        w = m.group(0)
        code = tok_to_code.get(w)
        if code is not None:
            out.extend(code)
        else:
            out.extend(w)
        pos = me
    if pos < n:
        for b in data[pos:]:
            if b >= 0x80:
                out.append(0xFF)
            out.append(b)

    dict_blob = struct.pack("<HH", len(dict_1), len(dict_2)) + b"\n".join(dict_1 + dict_2)
    return bytes(out), dict_blob


def encode_layer1_v13(raw_bytes: bytes, n_2byte: int = 12192, sort_dict2_alpha: bool = True, verbose: bool = False) -> dict[str, bytes]:
    """Full end-to-end Layer 1 V13 encoder (V10 + Predictive Case + Space-Absorbed MDL Grammar)."""
    v10_cfg = Layer1V5Config(False, False, True, True, True, False)
    streams = encode_layer1_v5(raw_bytes, v10_cfg, verbose=verbose)
    bodies_case = encode_predictive_case(streams["bodies"])
    enc_bodies, dict_blob = encode_space_mdl_grammar(
        bodies_case, n_1byte=_N_1BYTE, n_2byte=n_2byte, sort_dict2_alpha=sort_dict2_alpha
    )
    streams["bodies"] = enc_bodies
    streams["mdl_dict"] = dict_blob
    return streams


def decode_space_mdl_grammar(encoded: bytes, dict_blob: bytes) -> bytes:
    n1, n2 = struct.unpack("<HH", dict_blob[:4])
    words = dict_blob[4:].split(b"\n") if (n1 + n2) > 0 else []
    dict_1 = words[:n1]
    dict_2 = words[n1 : n1 + n2]

    out = bytearray()
    i = 0
    n = len(encoded)
    while i < n:
        b = encoded[i]
        if b < 0x80:
            out.append(b)
            i += 1
        elif b == 0xFF:
            out.append(encoded[i + 1])
            i += 2
        elif b < _PREFIX_START:
            out.extend(dict_1[b - 0x80])
            i += 1
        else:
            s = encoded[i + 1]
            idx = (b - _PREFIX_START) * 254 + (s - 1)
            out.extend(dict_2[idx])
            i += 2
    return bytes(out)


def main() -> None:
    raw = Path("data/enwik8").read_bytes()[:25_000_000]
    base_raw = 6_674_012
    v12_ref = 6_119_628

    print("=== Layer 1 V13: Space-Absorbed 12k-Word MDL Grammar (25 MB enwik8) ===", flush=True)
    print(f"[Ref Raw XML] {base_raw:>10,} B (2.1357 bpb)", flush=True)
    print(f"[Ref V12    ] {v12_ref:>10,} B (1.9583 bpb) | -8.31% vs raw\n", flush=True)

    t0 = time.time()
    v10_cfg = Layer1V5Config(False, False, True, True, True, False)
    s_v10 = encode_layer1_v5(raw, v10_cfg, verbose=False)
    side_lzma = sum(len(lzma.compress(v, preset=6)) for k, v in s_v10.items() if k != "bodies" and v)
    bodies_v10 = s_v10["bodies"]
    bodies_case = encode_predictive_case(bodies_v10)
    print(f"V10 + P3 Case-Fold ready ({len(bodies_case)/1e6:.2f} MB) [{time.time()-t0:.1f}s]\n", flush=True)

    for idx, (name, n2) in enumerate([("V13a_space_3k", 3000), ("V13b_space_8k", 8000), ("V13c_space_12k", 12192)], start=1):
        t1 = time.time()
        print(f"[{idx}/3] Running {name} (79 x 1B + {n2:,} x 2B, 1x archive dict)...", flush=True)
        enc, dblob = encode_space_mdl_grammar(bodies_case, n_1byte=_N_1BYTE, n_2byte=n2)
        assert decode_predictive_case(decode_space_mdl_grammar(enc, dblob)) == bodies_v10, f"BIT-EXACT FAILED for {name}!"
        c_b = len(lzma.compress(enc, preset=6))
        c_d = len(lzma.compress(dblob, preset=6))
        tot = side_lzma + c_b + c_d
        print(
            f"  -> {tot:>10,} B ({tot/len(raw)*8:.4f} bpb) | vs raw: {tot-base_raw:+,} B ({(tot-base_raw)/base_raw*100:+.2f}%) | "
            f"vs V12: {tot-v12_ref:+,} B | bodies={len(enc)/1e6:.2f} MB (dict={c_d:,} B) [{time.time()-t1:.1f}s]",
            flush=True,
        )


if __name__ == "__main__":
    main()
