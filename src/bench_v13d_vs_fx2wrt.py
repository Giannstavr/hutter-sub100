"""Exact Head-to-Head Benchmark: Our Layer 1 V13d vs Champion fx2-cmix (phda9 + TSP + WRT english.dic).

Faithfully reproduces fx2-cmix's exact `dictionary.cpp` WRT encoding using the
champion's actual `external/fx2-cmix-transformer-v1/dictionary/english.dic`
(accounting for its 2x static binary penalty!), and compares it strictly
apples-to-apples against our Layer 1 V13d (with 1x archive-embedded dict) on enwik8.
"""

from __future__ import annotations

import lzma
import re
import time
from pathlib import Path

from .layer1_reorder import encode_layer1_reordered
from .layer1_transform import Layer1Config
from .layer1_v13 import encode_layer1_v13

_DIC_PATH = Path("external/fx2-cmix-transformer-v1/dictionary/english.dic")
_ALPHA_RE = re.compile(rb"[A-Za-z]+")


def load_fx2_wrt_dict() -> dict[bytes, bytes]:
    """Exact port of Dictionary::Dictionary in fx2-cmix/src/preprocess/dictionary.cpp."""
    raw = _DIC_PATH.read_bytes()
    words = re.findall(rb"[a-z]+", raw)
    k1 = 80
    k2 = k1 + 3840
    k3 = k2 + 40960
    byte_map: dict[bytes, bytes] = {}
    for idx, w in enumerate(words):
        if idx < k1:
            code = bytes([0x80 + idx])
        elif idx < k2:
            d = idx - k1
            code = bytes([0xD0 + (d // 80), 0x80 + (d % 80)])
        elif idx < k3:
            d = idx - k2
            code = bytes([0xF0 + ((d // 80) // 32), 0xD0 + ((d // 80) % 32), 0x80 + (d % 80)])
        else:
            break
        byte_map[w] = code
    return byte_map


def encode_fx2_wrt(data: bytes, byte_map: dict[bytes, bytes]) -> bytes:
    """Faithful port of fx2-cmix Dictionary::Encode (1B/2B/3B codes + 0x40 cap / 0x07 upper / 0x0C esc)."""
    kCap = 0x40
    kUp = 0x07
    kEndUp = 0x06
    kEsc = 0x0C
    esc_set = {kCap, kUp, kEndUp, kEsc}

    out = bytearray()
    pos = 0
    n = len(data)
    for m in _ALPHA_RE.finditer(data):
        ms, me = m.span()
        if ms > pos:
            for b in data[pos:ms]:
                if b in esc_set or b >= 0x80:
                    out.append(kEsc)
                out.append(b)
        w = m.group(0)
        wl = w.lower()
        code = byte_map.get(wl)
        if code is not None and len(code) < len(w):
            if w == wl:
                out.extend(code)
            elif w[0:1].isupper() and w[1:] == wl[1:]:
                out.append(kCap)
                out.extend(code)
            elif w.isupper():
                out.append(kUp)
                out.extend(code)
            else:
                out.extend(w)
        else:
            out.extend(w)
        pos = me
    if pos < n:
        for b in data[pos:]:
            if b in esc_set or b >= 0x80:
                out.append(kEsc)
            out.append(b)
    return bytes(out)


def run_head_to_head(max_bytes: int = 25_000_000) -> None:
    raw = Path("data/enwik8").read_bytes()[:max_bytes]
    print(f"=== HEAD-TO-HEAD: Our Layer 1 V13d vs Champion fx2-cmix (phda9 + TSP + WRT) on {len(raw)/1e6:.1f} MB ===\n", flush=True)

    # 1. Measure fx2-cmix's static english.dic compressed penalty (counted 2x in official score!)
    dic_lzma_1x = len(lzma.compress(_DIC_PATH.read_bytes(), preset=6))
    dic_lzma_2x = 2 * dic_lzma_1x
    print(f"Champion static english.dic: {_DIC_PATH.stat().st_size:,} B raw -> {dic_lzma_1x:,} B (1x) / {dic_lzma_2x:,} B (2x binary penalty)\n", flush=True)

    # 2. Champion baseline: phda9-style + Semantic TSP + exact fx2-cmix WRT (english.dic)
    t0 = time.time()
    print("[1/2] Running Champion Preprocessor (phda9 + Semantic TSP + exact fx2-cmix WRT)...", flush=True)
    byte_map = load_fx2_wrt_dict()
    phda9_cfg = Layer1Config(
        columnar_meta=True,
        predict_timestamp_spline=False,
        bijective_user_id=False,
        separate_redirects=False,
        extract_tail_cats_iw=True,
        fold_piped_links=False,
        self_title_backref=False,
        extract_urls=False,
        short_title_backref=False,
    )
    s_fx2 = encode_layer1_reordered(raw, phda9_cfg, verbose=False)
    fx2_bodies_wrt = encode_fx2_wrt(s_fx2["bodies"], byte_map)
    fx2_side_lzma = sum(len(lzma.compress(v, preset=6)) for k, v in s_fx2.items() if k != "bodies" and v)
    fx2_bodies_lzma = len(lzma.compress(fx2_bodies_wrt, preset=6))
    fx2_archive_only = fx2_side_lzma + fx2_bodies_lzma
    fx2_total_with_2x_dic = fx2_archive_only + dic_lzma_2x
    print(
        f"  -> Archive only: {fx2_archive_only:>10,} B ({fx2_archive_only/len(raw)*8:.4f} bpb) | "
        f"With 2x english.dic: {fx2_total_with_2x_dic:>10,} B | "
        f"WRT bodies={len(fx2_bodies_wrt)/1e6:.2f} MB [{time.time()-t0:.1f}s]\n",
        flush=True,
    )

    # 3. Our Layer 1 V13d (V10 + Predictive Case + Space-Absorbed Alpha-Sorted 12k 1x MDL Grammar)
    t1 = time.time()
    print("[2/2] Running Our Layer 1 V13d (1x archive-embedded dict)...", flush=True)
    s_v13 = encode_layer1_v13(raw, n_2byte=12192, sort_dict2_alpha=True, verbose=False)
    v13_total = sum(len(lzma.compress(v, preset=6)) for v in s_v13.values() if v)
    v13_dict_c = len(lzma.compress(s_v13["mdl_dict"], preset=6))
    print(
        f"  -> Total (incl 1x dict={v13_dict_c:,} B): {v13_total:>10,} B ({v13_total/len(raw)*8:.4f} bpb) | "
        f"V13d bodies={len(s_v13['bodies'])/1e6:.2f} MB [{time.time()-t1:.1f}s]\n",
        flush=True,
    )

    # Exact Head-to-Head Delta!
    delta_arch = v13_total - fx2_archive_only
    pct_arch = delta_arch / fx2_archive_only * 100.0
    delta_tot = v13_total - fx2_total_with_2x_dic
    pct_tot = delta_tot / fx2_total_with_2x_dic * 100.0
    tok_delta_pct = (len(s_v13["bodies"]) - len(fx2_bodies_wrt)) / len(fx2_bodies_wrt) * 100.0
    print("=== VERDICT (Our V13d vs Champion fx2-cmix phda9+TSP+WRT) ===", flush=True)
    print(f"  Archive-only delta:            {delta_arch:+,} B ({pct_arch:+.2f}%)", flush=True)
    print(f"  Total delta (incl 2x dic):     {delta_tot:+,} B ({pct_tot:+.2f}%)", flush=True)
    print(f"  LLM Input Token Stream Shrink: {len(fx2_bodies_wrt)/1e6:.2f} MB -> {len(s_v13['bodies'])/1e6:.2f} MB ({tok_delta_pct:+.1f}%)", flush=True)


if __name__ == "__main__":
    run_head_to_head(max_bytes=25_000_000)
