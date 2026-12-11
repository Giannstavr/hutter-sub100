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

try:
    import numba as _nb
    import numpy as _np

    @_nb.njit(cache=True)
    def _build_word_ht_jit(
        dict_bytes: _np.ndarray,
        offs: _np.ndarray,
        lens: _np.ndarray,
        ht_bits: int,
    ) -> _np.ndarray:
        ht_size = 1 << ht_bits
        mask_i = ht_size - 1
        ht = _np.full(ht_size, -1, dtype=_np.int32)
        n_words = len(offs)
        for wid in range(n_words):
            st = int(offs[wid])
            ln = int(lens[wid])
            h = _np.uint64(2166136261)
            for k in range(ln):
                h ^= _np.uint64(dict_bytes[st + k])
                h *= _np.uint64(1099511628211)
            slot = _np.int64(h & _np.uint64(mask_i))
            while ht[slot] != -1:
                slot = (slot + 1) & mask_i
            ht[slot] = wid
        return ht

    @_nb.njit(cache=True)
    def _encode_mdl_dict_jit(
        data: _np.ndarray,
        space_absorbed: bool,
        dict_bytes: _np.ndarray,
        offs: _np.ndarray,
        lens: _np.ndarray,
        ht: _np.ndarray,
        code_bytes: _np.ndarray,
        code_lens: _np.ndarray,
    ) -> _np.ndarray:
        """Exact single-pass Numba-JIT equivalent of escaping >=0x80 + regex.sub(word -> code)."""
        n = len(data)
        mask_i = len(ht) - 1
        out = _np.empty(n * 2 + 16, dtype=_np.uint8)
        o = 0
        i = 0
        while i < n:
            b = int(data[i])
            if b >= 0x80:
                out[o] = 0xFF
                out[o + 1] = b
                o += 2
                i += 1
                continue

            # Check if a regex match starts at i: rb" ?[a-z]{2,24}" or rb"[a-z]{2,24}"
            start = i
            if space_absorbed and b == 0x20:
                if i + 2 < n and (97 <= data[i + 1] <= 122) and (97 <= data[i + 2] <= 122):
                    j = i + 1
                else:
                    out[o] = b
                    o += 1
                    i += 1
                    continue
            elif 97 <= b <= 122:
                if i + 1 < n and (97 <= data[i + 1] <= 122):
                    j = i
                else:
                    out[o] = b
                    o += 1
                    i += 1
                    continue
            else:
                out[o] = b
                o += 1
                i += 1
                continue

            # Scan up to 24 lowercase ASCII letters starting at j
            lim = j + 24
            if lim > n:
                lim = n
            while j < lim and (97 <= data[j] <= 122):
                j += 1
            wlen = j - start

            # FNV-1a hash lookup in open-addressing table
            h = _np.uint64(2166136261)
            for k in range(wlen):
                h ^= _np.uint64(data[start + k])
                h *= _np.uint64(1099511628211)
            slot = _np.int64(h & _np.uint64(mask_i))
            found_wid = -1
            while True:
                wid = int(ht[slot])
                if wid == -1:
                    break
                if int(lens[wid]) == wlen:
                    st = int(offs[wid])
                    eq = True
                    for k in range(wlen):
                        if dict_bytes[st + k] != data[start + k]:
                            eq = False
                            break
                    if eq:
                        found_wid = wid
                        break
                slot = (slot + 1) & mask_i

            if found_wid != -1:
                cl = int(code_lens[found_wid])
                for k in range(cl):
                    out[o + k] = code_bytes[found_wid, k]
                o += cl
            else:
                for k in range(wlen):
                    out[o + k] = data[start + k]
                o += wlen
            i = j

        return out[:o]

    @_nb.njit(cache=True)
    def _decode_mdl_dict_jit(
        encoded: _np.ndarray,
        dict_bytes: _np.ndarray,
        offs: _np.ndarray,
        lens: _np.ndarray,
        n1: int,
        n2: int,
        p2_start: int,
        p3_start: int,
    ) -> _np.ndarray:
        n = len(encoded)
        # Pass 1: exact output size (super fast L1 scan, zero over-allocation!)
        out_len = 0
        i = 0
        while i < n:
            b = int(encoded[i])
            if b < 0x80:
                out_len += 1
                i += 1
            elif b == 0xFF:
                out_len += 1
                i += 2
            elif b < p2_start:
                out_len += int(lens[b - 0x80])
                i += 1
            elif b < p3_start:
                wid = n1 + (b - p2_start) * 254 + (int(encoded[i + 1]) - 1)
                out_len += int(lens[wid])
                i += 2
            else:
                wid = n1 + n2 + (b - p3_start) * 64516 + (int(encoded[i + 1]) - 1) * 254 + (int(encoded[i + 2]) - 1)
                out_len += int(lens[wid])
                i += 3

        # Pass 2: exact copy
        out = _np.empty(out_len, dtype=_np.uint8)
        o = 0
        i = 0
        while i < n:
            b = int(encoded[i])
            if b < 0x80:
                out[o] = b
                o += 1
                i += 1
            elif b == 0xFF:
                out[o] = encoded[i + 1]
                o += 1
                i += 2
            elif b < p2_start:
                wid = b - 0x80
                st = int(offs[wid])
                ln = int(lens[wid])
                for k in range(ln):
                    out[o + k] = dict_bytes[st + k]
                o += ln
                i += 1
            elif b < p3_start:
                wid = n1 + (b - p2_start) * 254 + (int(encoded[i + 1]) - 1)
                st = int(offs[wid])
                ln = int(lens[wid])
                for k in range(ln):
                    out[o + k] = dict_bytes[st + k]
                o += ln
                i += 2
            else:
                wid = n1 + n2 + (b - p3_start) * 64516 + (int(encoded[i + 1]) - 1) * 254 + (int(encoded[i + 2]) - 1)
                st = int(offs[wid])
                ln = int(lens[wid])
                for k in range(ln):
                    out[o + k] = dict_bytes[st + k]
                o += ln
                i += 3
        return out

    _HAS_NUMBA_V14 = True
except ImportError:
    _HAS_NUMBA_V14 = False


def encode_mdl_dict_v14(
    data: bytes,
    space_absorbed: bool = False,
    max_2byte: int | None = None,
    max_3byte: int = 40_000,
    min_3byte_gain: int = 4,
    compact_split: bool = False,
) -> tuple[bytes, bytes]:
    """Encode case-folded bytes with a 1x archive-embedded alpha-sorted 1B/2B/3B MDL dictionary.

    Layout:
      - compact_split=False (V14..V21.2): 80 1B (0x80..0xCF) + 8,128 2B (0xD0..0xEF) + 3B (0xF0..0xFE)
      - compact_split=True  (V21.3):      64 1B (0x80..0xBF) + 15,748 2B (0xC0..0xFD) + 64,516 3B (0xFE)
        (signaled via bit 1 of header `flags`, 100% self-describing & backwards compatible!)

    Returns (encoded_bytes, dict_blob). 100% bit-exact reversible.
    """
    if compact_split:
        n1_cap = 64
        p2_start = 0xC0
        n_p2 = 62
        p3_start = 0xFE
        n_p3 = 1
    else:
        n1_cap = _N_1BYTE
        p2_start = _P2_START
        n_p2 = _N_P2
        p3_start = _P3_START
        n_p3 = _N_P3
    cap_2byte = n_p2 * 254
    cap_3byte = n_p3 * 254 * 254
    max_2byte = cap_2byte if max_2byte is None else min(max_2byte, cap_2byte)
    max_3byte = min(max_3byte, cap_3byte)
    regex = _SP_WORD_RE if space_absorbed else _WORD_RE

    counts = collections.Counter(regex.findall(data))

    # Tier 1: Top n1_cap words by exact 1-byte net savings: c * (len - 1)
    ranked_1 = sorted(
        ((w, c * (len(w) - 1)) for w, c in counts.items() if len(w) >= 2 and c >= 20),
        key=lambda x: -x[1],
    )[:n1_cap]
    dict_1 = [w for w, _ in ranked_1]
    used = set(dict_1)

    # Tier 2: Top max_2byte words by 2-byte net savings (amortized ~3.2 B dict cost in LZMA)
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

    all_words = dict_1 + dict_2 + dict_3
    flags = (1 if space_absorbed else 0) | (2 if compact_split else 0)
    joined_dict = b"\n".join(all_words)
    dict_blob = struct.pack("<BIII", flags, len(dict_1), len(dict_2), len(dict_3)) + joined_dict

    if _HAS_NUMBA_V14 and len(data) > 0 and len(all_words) > 0:
        n_w = len(all_words)
        offs = _np.empty(n_w, dtype=_np.int32)
        lens = _np.empty(n_w, dtype=_np.int32)
        code_bytes = _np.zeros((n_w, 3), dtype=_np.uint8)
        code_lens = _np.empty(n_w, dtype=_np.uint8)
        cur = 0
        for wid, w in enumerate(all_words):
            offs[wid] = cur
            wl = len(w)
            lens[wid] = wl
            cur += wl + 1
            if wid < len(dict_1):
                code_bytes[wid, 0] = 0x80 + wid
                code_lens[wid] = 1
            elif wid < len(dict_1) + len(dict_2):
                i2 = wid - len(dict_1)
                code_bytes[wid, 0] = p2_start + (i2 // 254)
                code_bytes[wid, 1] = 1 + (i2 % 254)
                code_lens[wid] = 2
            else:
                i3 = wid - len(dict_1) - len(dict_2)
                code_bytes[wid, 0] = p3_start + (i3 // (254 * 254))
                rem = i3 % (254 * 254)
                code_bytes[wid, 1] = 1 + (rem // 254)
                code_bytes[wid, 2] = 1 + (rem % 254)
                code_lens[wid] = 3

        ht_bits = 17
        while (1 << ht_bits) < n_w * 3:
            ht_bits += 1
        d_arr = _np.frombuffer(joined_dict, dtype=_np.uint8)
        ht = _build_word_ht_jit(d_arr, offs, lens, ht_bits)
        out = _encode_mdl_dict_jit(
            _np.frombuffer(data, dtype=_np.uint8),
            space_absorbed,
            d_arr,
            offs,
            lens,
            ht,
            code_bytes,
            code_lens,
        ).tobytes()
        return out, dict_blob

    tok_to_code: dict[bytes, bytes] = {}
    for idx, w in enumerate(dict_1):
        tok_to_code[w] = bytes([0x80 + idx])
    for idx, w in enumerate(dict_2):
        p = p2_start + (idx // 254)
        s = 1 + (idx % 254)
        tok_to_code[w] = bytes([p, s])
    for idx, w in enumerate(dict_3):
        p = p3_start + (idx // (254 * 254))
        rem = idx % (254 * 254)
        s1 = 1 + (rem // 254)
        s2 = 1 + (rem % 254)
        tok_to_code[w] = bytes([p, s1, s2])

    has_high = any(b >= 0x80 for b in data)
    if has_high:
        escaped = bytearray()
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

    _get = tok_to_code.get
    out = regex.sub(lambda m: _get(m.group(0), m.group(0)), src)
    return out, dict_blob


def decode_mdl_dict_v14(encoded: bytes, dict_blob: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_mdl_dict_v14 (auto-detects compact_split via flags & 2)."""
    flags, n1, n2, n3 = struct.unpack("<BIII", dict_blob[:13])
    compact_split = bool(flags & 2)
    p2_start = 0xC0 if compact_split else _P2_START
    p3_start = 0xFE if compact_split else _P3_START
    n_w = n1 + n2 + n3
    raw_words = dict_blob[13:]

    if _HAS_NUMBA_V14 and len(encoded) > 0 and n_w > 0:
        words = raw_words.split(b"\n")
        offs = _np.empty(n_w, dtype=_np.int32)
        lens = _np.empty(n_w, dtype=_np.int32)
        cur = 0
        for wid, w in enumerate(words):
            offs[wid] = cur
            wl = len(w)
            lens[wid] = wl
            cur += wl + 1
        return _decode_mdl_dict_jit(
            _np.frombuffer(encoded, dtype=_np.uint8),
            _np.frombuffer(raw_words, dtype=_np.uint8),
            offs,
            lens,
            n1,
            n2,
            p2_start,
            p3_start,
        ).tobytes()

    words = raw_words.split(b"\n") if n_w > 0 else []
    dict_1 = words[:n1]
    dict_2 = words[n1 : n1 + n2]
    dict_3 = words[n1 + n2 : n1 + n2 + n3]

    out = bytearray()
    n = len(encoded)
    pos = 0
    for m in re.finditer(rb"[\x80-\xff]", encoded):
        idx_pos = m.start()
        if idx_pos < pos:
            continue
        if idx_pos > pos:
            out.extend(encoded[pos:idx_pos])
        b = encoded[idx_pos]
        if b == 0xFF:
            out.append(encoded[idx_pos + 1])
            pos = idx_pos + 2
        elif b < p2_start:
            out.extend(dict_1[b - 0x80])
            pos = idx_pos + 1
        elif b < p3_start:
            s = encoded[idx_pos + 1]
            out.extend(dict_2[(b - p2_start) * 254 + (s - 1)])
            pos = idx_pos + 2
        else:
            s1 = encoded[idx_pos + 1]
            s2 = encoded[idx_pos + 2]
            out.extend(dict_3[(b - p3_start) * (254 * 254) + (s1 - 1) * 254 + (s2 - 1)])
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
