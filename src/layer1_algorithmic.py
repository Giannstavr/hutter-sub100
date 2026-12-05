"""Non-Brute-Force Algorithmic Pre-LLM Breakthroughs on enwik8 (Bit-Exact Reversible).

Tests three genuine information-theoretic / algorithmic transforms on top of Layer 1 V10:
  P1: Data-Driven Optimal MDL Word/Subword Grammar (archive-embedded dictionary counted 1x,
      assigning 1-byte high codes 0x80..0xEF to top-112 optimal substrings + 2-byte codes
      0xF0..0xFE x 240 to top-3,600 optimal words/phrases discovered automatically!).
  P2: Zero-Dictionary Wikipedia Link-Graph Pointer Coding (replaces [[Target]] where Target
      exists in the ALREADY-STORED `titles` table with a compact 2-byte title_id pointer!).
  P3: Context-Predictive Case Folding (lowercases text, emitting a toggle byte ONLY when
      actual case disagrees with deterministic sentence/link-start capitalization rule!).
"""

from __future__ import annotations

import collections
import lzma
import re
import struct
import time
from pathlib import Path

from .layer1_v5 import Layer1V5Config, decode_layer1_v5, encode_layer1_v5

# ---------------------------------------------------------------------------
# P3: Context-Predictive Case Folding (0-byte dictionary, 100% bit-exact, Numba-JIT!)
# ---------------------------------------------------------------------------
CASE_TOGGLE = 0x7F  # DEL char (absent in UTF-8 Wikipedia XML; escaped if present)
CASE_ESC = 0x1A

try:
    import numba as _nb
    import numpy as _np

    @_nb.njit(cache=True)
    def _encode_predictive_case_jit(src: _np.ndarray) -> _np.ndarray:
        n = len(src)
        out = _np.empty(n * 2, dtype=_np.uint8)
        o = 0
        expect_upper = True
        prev1 = 0
        for i in range(n):
            b = int(src[i])
            if b == 0x7F or b == 0x1A:
                out[o] = 0x1A
                out[o + 1] = b
                o += 2
                expect_upper = False
                prev1 = b
                continue
            is_upper = 65 <= b <= 90
            is_lower = 97 <= b <= 122
            if is_upper or is_lower:
                if is_upper != expect_upper:
                    out[o] = 0x7F
                    o += 1
                out[o] = (b + 32) if is_upper else b
                o += 1
                expect_upper = False
            else:
                out[o] = b
                o += 1
                if b == 0x00 or b == 0x0A or b == 0x0B:
                    expect_upper = True
                elif b == 0x20 and (prev1 == 46 or prev1 == 33 or prev1 == 63):
                    expect_upper = True
                elif b != 0x0E and b != 0x0F and b != 34 and b != 39 and b != 40:
                    expect_upper = False
            prev1 = b
        return out[:o]

    @_nb.njit(cache=True)
    def _decode_predictive_case_jit(src: _np.ndarray) -> _np.ndarray:
        n = len(src)
        out = _np.empty(n, dtype=_np.uint8)
        o = 0
        expect_upper = True
        toggle = False
        prev1 = 0
        i = 0
        while i < n:
            b = int(src[i])
            i += 1
            if b == 0x1A:
                orig = int(src[i])
                i += 1
                out[o] = orig
                o += 1
                expect_upper = False
                toggle = False
                prev1 = orig
                continue
            if b == 0x7F:
                toggle = True
                continue
            if 97 <= b <= 122:
                want_upper = expect_upper ^ toggle
                out[o] = (b - 32) if want_upper else b
                o += 1
                expect_upper = False
                toggle = False
            else:
                out[o] = b
                o += 1
                toggle = False
                if b == 0x00 or b == 0x0A or b == 0x0B:
                    expect_upper = True
                elif b == 0x20 and (prev1 == 46 or prev1 == 33 or prev1 == 63):
                    expect_upper = True
                elif b != 0x0E and b != 0x0F and b != 34 and b != 39 and b != 40:
                    expect_upper = False
            prev1 = b
        return out[:o]

    _HAS_NUMBA_P3 = True
except ImportError:
    _HAS_NUMBA_P3 = False


def encode_predictive_case(data: bytes) -> bytes:
    """Fold ASCII A-Z -> a-z, emitting CASE_TOGGLE only when case disagrees with context."""
    if _HAS_NUMBA_P3 and len(data) > 0:
        return _encode_predictive_case_jit(_np.frombuffer(data, dtype=_np.uint8)).tobytes()
    out = bytearray()
    expect_upper = True
    prev1 = 0
    for b in data:
        if b == CASE_TOGGLE or b == CASE_ESC:
            out.append(CASE_ESC)
            out.append(b)
            expect_upper = False
            prev1 = b
            continue

        is_upper = 65 <= b <= 90
        is_lower = 97 <= b <= 122
        if is_upper or is_lower:
            if is_upper != expect_upper:
                out.append(CASE_TOGGLE)
            out.append(b + 32 if is_upper else b)
            expect_upper = False
        else:
            out.append(b)
            if b in (0x00, 0x0A, 0x0B):
                expect_upper = True
            elif b == 0x20 and prev1 in (46, 33, 63):
                expect_upper = True
            elif b not in (0x0E, 0x0F, 34, 39, 40):
                expect_upper = False
        prev1 = b
    return bytes(out)


def decode_predictive_case(data: bytes) -> bytes:
    if _HAS_NUMBA_P3 and len(data) > 0:
        return _decode_predictive_case_jit(_np.frombuffer(data, dtype=_np.uint8)).tobytes()
    out = bytearray()
    expect_upper = True
    toggle = False
    prev1 = 0
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        i += 1
        if b == CASE_ESC:
            orig = data[i]
            i += 1
            out.append(orig)
            expect_upper = False
            toggle = False
            prev1 = orig
            continue
        if b == CASE_TOGGLE:
            toggle = True
            continue

        if 97 <= b <= 122:
            want_upper = expect_upper ^ toggle
            out.append(b - 32 if want_upper else b)
            expect_upper = False
            toggle = False
        else:
            out.append(b)
            toggle = False
            if b in (0x00, 0x0A, 0x0B):
                expect_upper = True
            elif b == 0x20 and prev1 in (46, 33, 63):
                expect_upper = True
            elif b not in (0x0E, 0x0F, 34, 39, 40):
                expect_upper = False
        prev1 = b
    return bytes(out)


# ---------------------------------------------------------------------------
# P1: Data-Driven Optimal MDL Word/Phrase Grammar (Archive-embedded 1x dict!)
# ---------------------------------------------------------------------------
_WORD_TOK_RE = re.compile(rb"[A-Za-z]{3,20}")


def encode_mdl_word_grammar(data: bytes, n_1byte: int = 112, n_2byte: int = 2800) -> tuple[bytes, bytes]:
    """Discover the exact highest-MDL-savings words in `data` and encode them with
    1-byte (0x80..0xEF) and 2-byte (0xF0..0xFE + byte) codes.

    Existing bytes >= 0x80 are escaped cleanly with 0xFF + byte.
    Returns (encoded_stream, dictionary_bytes) — dictionary is stored ONCE in archive.
    """
    # Count all candidate words and rank by exact net byte savings: count * (len - code_len)
    counts = collections.Counter(_WORD_TOK_RE.findall(data))
    # Top 1-byte words (save len - 1 bytes each)
    ranked_1 = sorted(
        ((w, c * (len(w) - 1)) for w, c in counts.items() if c >= 20),
        key=lambda x: -x[1],
    )[:n_1byte]
    dict_1 = [w for w, _ in ranked_1]
    used = set(dict_1)

    # Top 2-byte words (save len - 2 bytes each, minus ~len+1 dict cost once)
    ranked_2 = sorted(
        ((w, c * (len(w) - 2) - (len(w) + 1)) for w, c in counts.items() if w not in used and len(w) >= 4 and c >= 6),
        key=lambda x: -x[1],
    )
    dict_2 = [w for w, gain in ranked_2[:n_2byte] if gain > 0]

    # Build token -> code map
    # 1-byte codes: 0x80 .. 0x80 + n_1byte - 1
    # 2-byte codes: prefix in 0xF0..0xFE (15 prefixes) x second byte in 0x01..0xFE (254 vals) = 3,810 slots
    tok_to_code: dict[bytes, bytes] = {}
    for idx, w in enumerate(dict_1):
        tok_to_code[w] = bytes([0x80 + idx])
    for idx, w in enumerate(dict_2):
        p = 0xF0 + (idx // 254)
        s = 1 + (idx % 254)
        tok_to_code[w] = bytes([p, s])

    # Single-pass encoder: escape >=0x80 bytes, replace matched words
    out = bytearray()
    pos = 0
    n = len(data)
    for m in _WORD_TOK_RE.finditer(data):
        ms, me = m.span()
        # Copy raw slice before word, escaping bytes >= 0x80
        if ms > pos:
            chunk = data[pos:ms]
            for b in chunk:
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

    # Serialize dictionary compactly: header (n1, n2) + newline-separated words
    dict_blob = struct.pack("<HH", len(dict_1), len(dict_2)) + b"\n".join(dict_1 + dict_2)
    return bytes(out), dict_blob


def decode_mdl_word_grammar(encoded: bytes, dict_blob: bytes) -> bytes:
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
        elif b < 0xF0:
            out.extend(dict_1[b - 0x80])
            i += 1
        else:
            s = encoded[i + 1]
            idx = (b - 0xF0) * 254 + (s - 1)
            out.extend(dict_2[idx])
            i += 2
    return bytes(out)


# ---------------------------------------------------------------------------
# P2: Zero-Dictionary Link-Graph Title-ID Pointer Compression
# ---------------------------------------------------------------------------
# In V10 bodies (with fold_markup=True), [[Target]] is \x0bTarget\x0c!
_V10_LINK_RE = re.compile(rb"\x0b([^\x00-\x1f\|\x0c]+)\x0c")
GRAPH_PTR_TOK = 0x09  # TAB? No! Use 0x0E? No, 0x0E is bold. Check unused: 0x04 is unused when lcp_suffix_pipes=False!
# Let's use 0x02 (unused in V10!) + 2-byte big-endian title_id (with 0x02 escaped via 0x03).
_G_PTR = 0x02
_G_ESC = 0x03


def encode_link_graph_pointers(bodies: bytes, titles_bytes: bytes) -> bytes:
    """Replace [[Title]] with 3-byte pointer (0x02 + uint16 title_id) using EXISTING titles table."""
    titles = titles_bytes.split(b"\n")
    # Map exact title (and first-char-lowercased variant) -> title_id (up to 65,535)
    title_to_id: dict[bytes, int] = {}
    for idx, t in enumerate(titles[:65535]):
        if len(t) >= 5 and t not in title_to_id:
            title_to_id[t] = idx

    hits = 0
    out = bytearray()
    pos = 0
    for m in _V10_LINK_RE.finditer(bodies):
        ms, me = m.span()
        if ms > pos:
            for b in bodies[pos:ms]:
                if b == _G_PTR or b == _G_ESC:
                    out.append(_G_ESC)
                out.append(b)
        tgt = m.group(1)
        tid = title_to_id.get(tgt)
        if tid is not None:
            out.append(_G_PTR)
            out.append((tid >> 8) & 0xFF)
            out.append(tid & 0xFF)
            hits += 1
        else:
            for b in bodies[ms:me]:
                if b == _G_PTR or b == _G_ESC:
                    out.append(_G_ESC)
                out.append(b)
        pos = me
    if pos < len(bodies):
        for b in bodies[pos:]:
            if b == _G_PTR or b == _G_ESC:
                out.append(_G_ESC)
            out.append(b)
    print(f"    [P2 Link-Graph] Replaced {hits:,} wikilinks with 0-dict title_id pointers!", flush=True)
    return bytes(out)


def decode_link_graph_pointers(encoded: bytes, titles_bytes: bytes) -> bytes:
    titles = titles_bytes.split(b"\n")
    out = bytearray()
    i = 0
    n = len(encoded)
    while i < n:
        b = encoded[i]
        if b == _G_ESC:
            out.append(encoded[i + 1])
            i += 2
        elif b == _G_PTR:
            tid = (encoded[i + 1] << 8) | encoded[i + 2]
            out.append(0x0B)
            out.extend(titles[tid])
            out.append(0x0C)
            i += 3
        else:
            out.append(b)
            i += 1
    return bytes(out)


def main() -> None:
    raw = Path("data/enwik8").read_bytes()[:25_000_000]
    base_raw = 6_674_012
    v10_ref = 6_445_548
    v11_ref = 6_435_532

    print("=== Algorithmic Non-Brute-Force Pre-LLM Breakthroughs (25 MB enwik8) ===", flush=True)
    print(f"[Ref Raw XML] {base_raw:>10,} B (2.1357 bpb)", flush=True)
    print(f"[Ref V10    ] {v10_ref:>10,} B (2.0626 bpb) | -3.42% vs raw", flush=True)
    print(f"[Ref V11    ] {v11_ref:>10,} B (2.0594 bpb) | -3.57% vs raw\n", flush=True)

    # Encode base V10 once
    t0 = time.time()
    v10_cfg = Layer1V5Config(False, False, True, True, True, False)
    s_v10 = encode_layer1_v5(raw, v10_cfg, verbose=False)
    side_lzma = sum(len(lzma.compress(v, preset=6)) for k, v in s_v10.items() if k != "bodies" and v)
    bodies_v10 = s_v10["bodies"]
    titles_v10 = s_v10["titles"]
    print(f"Base V10 ready ({len(bodies_v10)/1e6:.2f} MB bodies, side_lzma={side_lzma:,} B) [{time.time()-t0:.1f}s]\n", flush=True)

    # Test P2: Zero-Dictionary Link-Graph Title-ID Pointers
    t1 = time.time()
    print("[1/4] Testing P2: Zero-Dict Link-Graph Title-ID Pointers...", flush=True)
    b_p2 = encode_link_graph_pointers(bodies_v10, titles_v10)
    assert decode_link_graph_pointers(b_p2, titles_v10) == bodies_v10, "P2 BIT-EXACT FAILED!"
    tot_p2 = side_lzma + len(lzma.compress(b_p2, preset=6))
    print(f"  -> {tot_p2:>10,} B ({tot_p2/len(raw)*8:.4f} bpb) | vs raw: {(tot_p2-base_raw)/base_raw*100:+.2f}% | vs V10: {tot_p2-v10_ref:+,} B | bodies={len(b_p2)/1e6:.2f} MB [{time.time()-t1:.1f}s]", flush=True)

    # Test P3: Context-Predictive Case Folding
    t1 = time.time()
    print("[2/4] Testing P3: Context-Predictive Case Folding...", flush=True)
    b_p3 = encode_predictive_case(bodies_v10)
    assert decode_predictive_case(b_p3) == bodies_v10, "P3 BIT-EXACT FAILED!"
    tot_p3 = side_lzma + len(lzma.compress(b_p3, preset=6))
    print(f"  -> {tot_p3:>10,} B ({tot_p3/len(raw)*8:.4f} bpb) | vs raw: {(tot_p3-base_raw)/base_raw*100:+.2f}% | vs V10: {tot_p3-v10_ref:+,} B | bodies={len(b_p3)/1e6:.2f} MB [{time.time()-t1:.1f}s]", flush=True)

    # Test P1: Optimal MDL Word Grammar (1-byte + 2-byte archive-embedded dict)
    t1 = time.time()
    print("[3/4] Testing P1: Optimal MDL Word Grammar (112 x 1B + 2,800 x 2B, 1x dict)...", flush=True)
    b_p1, d_p1 = encode_mdl_word_grammar(bodies_v10, n_1byte=112, n_2byte=2800)
    assert decode_mdl_word_grammar(b_p1, d_p1) == bodies_v10, "P1 BIT-EXACT FAILED!"
    c_b1 = len(lzma.compress(b_p1, preset=6))
    c_d1 = len(lzma.compress(d_p1, preset=6))
    tot_p1 = side_lzma + c_b1 + c_d1
    print(f"  -> {tot_p1:>10,} B ({tot_p1/len(raw)*8:.4f} bpb) | vs raw: {(tot_p1-base_raw)/base_raw*100:+.2f}% | vs V10: {tot_p1-v10_ref:+,} B | bodies={len(b_p1)/1e6:.2f} MB (dict={c_d1:,} B) [{time.time()-t1:.1f}s]", flush=True)

    # Test P3 + P1 Combined (Predictive Case Folding UNIFIES "The"/"the" BEFORE MDL Word Grammar!!)
    t1 = time.time()
    print("[4/4] Testing P3 + P1 Combined (Predictive Case Folding -> MDL Word Grammar)...", flush=True)
    b_p31, d_p31 = encode_mdl_word_grammar(b_p3, n_1byte=112, n_2byte=2800)
    assert decode_predictive_case(decode_mdl_word_grammar(b_p31, d_p31)) == bodies_v10, "P3+P1 BIT-EXACT FAILED!"
    c_b31 = len(lzma.compress(b_p31, preset=6))
    c_d31 = len(lzma.compress(d_p31, preset=6))
    tot_p31 = side_lzma + c_b31 + c_d31
    print(f"  -> {tot_p31:>10,} B ({tot_p31/len(raw)*8:.4f} bpb) | vs raw: {(tot_p31-base_raw)/base_raw*100:+.2f}% | vs V10: {tot_p31-v10_ref:+,} B | bodies={len(b_p31)/1e6:.2f} MB (dict={c_d31:,} B) [{time.time()-t1:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
