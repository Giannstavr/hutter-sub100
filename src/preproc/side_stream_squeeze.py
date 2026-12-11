"""Side-Stream Squeeze v2: 100% Bit-Exact, Zero-Body-Impact Side-Stream Transforms.

Operates strictly on the Layer 1 V20 side-stream dictionary (leaving `bodies`
100% untouched byte-for-byte!) and decodes back to the exact bit-for-bit original
V20 side-stream dictionary.

All 13 verified wins (pure integer arithmetic — zero cross-CPU float drift!):
  1.  `rids` split by `is_redirect` (0 extra bits)                           [-66 KB]
  2.  `ts_res` -> RID chronological order + fixed-point causal EMA(dr*spr)  [-279 KB]
  3.  `contrib_flags`, `has_comment`, `minor_flags` -> RID order             [-5 KB]
  4.  `usernames` -> RID order + MTF-64                                     [-45 KB]
  5.  `ips` -> RID order + IPv4 binary pack                                  [-4 KB]
  6.  `comments` -> RID order + comment_dedup + MTF-16                      [-35 KB]
  7.  `url_paths` -> zero-cost bucket by TRUE decoded host (reversed TLD)   [-57 KB]
  8.  `iw_targets` -> zero-cost bucket by `iw_langs`                        [-27 KB]
  9.  `nums_oth_lo` -> zero-cost bucket by `nums_oth_hi`                    [-65 KB]
  10. `nums_yra` -> uint16 split + bucket `lo` by `hi`                       [-3 KB]
  11. `nums_oth_r` -> length-bucketed digits                                [-22 KB]
  12. `content_perm` -> Fenwick Remaining-Rank circular delta + bitlen/bits [-51 KB]
  13. `b1_dem*` (7 Census tables) + `b1_coord_lat/lon` -> columnar + pred  [-195 KB]
"""

from __future__ import annotations

import struct
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from .brick_b1_bot_templates import _dec_etype
from .layer1_transform import _decode_zigzag_varint, _encode_zigzag_varint, _predict_spline
from .layer1_v16 import (
    decode_b4_ip_pack,
    decode_comment_dedup,
    encode_b4_ip_pack,
    encode_comment_dedup,
)
from .layer1_v19 import (
    decode_v19_mtf_lines,
    decode_v19_url_domains,
    encode_v19_mtf_lines,
)


# ---------------------------------------------------------------------------
# Fast Varint Helpers (exact match with brick_b1_bot_templates)
# ---------------------------------------------------------------------------
def _dec_uvarints(buf: bytes) -> List[int]:
    out: List[int] = []
    i = 0
    n = len(buf)
    while i < n:
        v = 0
        sh = 0
        while True:
            b = buf[i]
            i += 1
            v |= (b & 0x7F) << sh
            if not (b & 0x80):
                break
            sh += 7
        out.append(v)
    return out


def _enc_uvarints(vals: List[int]) -> bytes:
    out = bytearray()
    for v in vals:
        while v >= 0x80:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v)
    return bytes(out)


def _u2s_arr(vals: List[int]) -> np.ndarray:
    a = np.array(vals, dtype=np.int64)
    return np.where((a & 1) == 0, a >> 1, -((a + 1) >> 1))


def _s2u_list(arr: np.ndarray) -> List[int]:
    return [int((v << 1) if v >= 0 else ((-v << 1) - 1)) for v in arr.tolist()]


def _host_rev_key(d: bytes) -> bytes:
    for pfx in (b"http://www.", b"http://", b"https://www.", b"https://", b"ftp://"):
        if d.startswith(pfx):
            d = d[len(pfx) :]
            break
    return b".".join(reversed(d.lower().split(b".")))


# ---------------------------------------------------------------------------
# Fenwick Remaining-Rank Circular Delta + Exact Bitlen / Bit-Packed Mantissa
# ---------------------------------------------------------------------------
def _encode_bitlen_mantissa(signed_vals: np.ndarray) -> Tuple[bytes, bytes]:
    """Encode signed integers into (bitlen_u8, packed_mantissa_bytes). 100% bit-exact."""
    zz = np.where(signed_vals >= 0, signed_vals * 2, -signed_vals * 2 - 1).astype(np.int64)
    n = len(zz)
    blens = np.zeros(n, dtype=np.uint8)
    nz = zz > 0
    if np.any(nz):
        # Exact integer bit_length for every positive int
        blens[nz] = np.array([int(v).bit_length() for v in zz[nz].tolist()], dtype=np.uint8)

    # Pack the (blen - 1) lower bits of every zz >= 2 tightly into a bitstream
    bits_out = bytearray()
    acc = 0
    nbits = 0
    for v, bl in zip(zz.tolist(), blens.tolist()):
        rem_b = bl - 1
        if rem_b > 0:
            low = v & ((1 << rem_b) - 1)
            acc = (acc << rem_b) | low
            nbits += rem_b
            while nbits >= 8:
                nbits -= 8
                bits_out.append((acc >> nbits) & 0xFF)
                acc &= (1 << nbits) - 1
    if nbits > 0:
        bits_out.append((acc << (8 - nbits)) & 0xFF)
    return blens.tobytes(), bytes(bits_out)


def _decode_bitlen_mantissa(blens_b: bytes, mant_b: bytes) -> np.ndarray:
    """Exact bit-for-bit inverse of `_encode_bitlen_mantissa`."""
    blens = np.frombuffer(blens_b, dtype=np.uint8)
    n = len(blens)
    zz = np.zeros(n, dtype=np.int64)
    acc = 0
    nbits = 0
    mp = 0
    mlen = len(mant_b)
    for i, bl in enumerate(blens.tolist()):
        if bl == 0:
            zz[i] = 0
        elif bl == 1:
            zz[i] = 1
        else:
            rem_b = bl - 1
            while nbits < rem_b:
                acc = (acc << 8) | (mant_b[mp] if mp < mlen else 0)
                mp += 1
                nbits += 8
            nbits -= rem_b
            low = (acc >> nbits) & ((1 << rem_b) - 1)
            acc &= (1 << nbits) - 1
            zz[i] = (1 << rem_b) | low
    return np.where((zz & 1) == 0, zz >> 1, -((zz + 1) >> 1))


def _encode_fenwick_perm(cp_raw: bytes) -> Tuple[bytes, bytes]:
    """Encode zigzag-varint TSP permutation via Fenwick remaining-rank circular deltas."""
    deltas = _u2s_arr(_dec_uvarints(cp_raw))
    n = len(deltas)
    if n == 0:
        return b"", b""
    perm = np.cumsum(deltas, dtype=np.int64)

    bit = [0] * (n + 1)
    for i in range(1, n + 1):
        bit[i] += 1
        j = i + (i & -i)
        if j <= n:
            bit[j] += bit[i]

    rank_deltas = np.empty(n, dtype=np.int64)
    prev_r = 0
    for i in range(n):
        v = int(perm[i])
        # Sum of 1s strictly before index v (1-based idx = v)
        r = 0
        idx = v
        while idx > 0:
            r += bit[idx]
            idx -= idx & -idx
        rem = n - i
        d = r - prev_r
        half = rem >> 1
        if d > half:
            d -= rem
        elif d < -half:
            d += rem
        rank_deltas[i] = d
        prev_r = r if r < rem - 1 else 0
        # Decrement at 1-based idx = v + 1
        idx = v + 1
        while idx <= n:
            bit[idx] -= 1
            idx += idx & -idx

    return _encode_bitlen_mantissa(rank_deltas)


def _decode_fenwick_perm(blens_b: bytes, mant_b: bytes) -> bytes:
    """Exact inverse of `_encode_fenwick_perm` -> original zigzag-varint `content_perm`."""
    if not blens_b:
        return b""
    rank_deltas = _decode_bitlen_mantissa(blens_b, mant_b)
    n = len(rank_deltas)

    bit = [0] * (n + 1)
    for i in range(1, n + 1):
        bit[i] += 1
        j = i + (i & -i)
        if j <= n:
            bit[j] += bit[i]
    max_pow2 = 1 << (n.bit_length() - 1)

    perm = np.empty(n, dtype=np.int64)
    prev_r = 0
    for i in range(n):
        rem = n - i
        r = (prev_r + int(rank_deltas[i])) % rem
        # Find 0-based index v with 0-based remaining rank == r (i.e. 1-based kth = r + 1)
        target = r + 1
        pos = 0
        step = max_pow2
        while step > 0:
            nxt = pos + step
            if nxt <= n and bit[nxt] < target:
                target -= bit[nxt]
                pos = nxt
            step >>= 1
        v = pos  # 0-based original article index!
        perm[i] = v
        prev_r = r if r < rem - 1 else 0
        idx = v + 1
        while idx <= n:
            bit[idx] -= 1
            idx += idx & -idx

    deltas = np.diff(perm, prepend=0)
    return _encode_zigzag_varint(deltas.tolist())


# ---------------------------------------------------------------------------
# Fixed-Point Causal EMA Timestamp Predictor in RID Order (0 float drift!)
# ---------------------------------------------------------------------------
def _ema_ts_predict_step(dr: int, ema_fp: int) -> int:
    # ema_fp is scaled by 1024 (fixed-point seconds/rid * 1024)
    if 0 < dr < 50000:
        return (dr * ema_fp + 512) >> 10
    return 0


def _ema_ts_update_step(dr: int, dt: int, ema_fp: int) -> int:
    if 0 < dr < 50000 and 0 <= dt < 200000:
        obs_fp = (dt << 10) // dr
        # alpha = 3/10 -> (7 * ema_fp + 3 * obs_fp + 5) // 10
        return (7 * ema_fp + 3 * obs_fp + 5) // 10
    return ema_fp


# ---------------------------------------------------------------------------
# b1_coord_lat / b1_coord_lon Microdegree Binary Packing
# ---------------------------------------------------------------------------
def _encode_coord_col(raw: bytes) -> Dict[str, bytes]:
    i = 0
    n = len(raw)
    degs: List[int] = []
    flens = bytearray()
    fracs: List[int] = []
    raw_fb: List[bytes] = []
    while i < n:
        L = raw[i]
        i += 1
        s = raw[i : i + L].decode("ascii")
        i += L
        if "." in s:
            a, b = s.split(".", 1)
            if len(b) <= 8 and b.isdigit() and a.lstrip("-").isdigit() and str(int(a)) == a:
                degs.append(int(a))
                flens.append(len(b))
                fracs.append(int(b))
                continue
        flens.append(255)
        raw_fb.append(s.encode("ascii"))
    deg_d = np.diff(np.array(degs, dtype=np.int64), prepend=0) if degs else np.zeros(0, dtype=np.int64)
    fa = np.array(fracs, dtype=np.int64)
    return {
        "deg": _encode_zigzag_varint(deg_d.tolist()),
        "flen": bytes(flens),
        "f0": (fa & 0xFF).astype(np.uint8).tobytes(),
        "f1": ((fa >> 8) & 0xFF).astype(np.uint8).tobytes(),
        "f2": ((fa >> 16) & 0xFF).astype(np.uint8).tobytes(),
        "fb": b"\n".join(raw_fb),
    }


def _decode_coord_col(parts: Dict[str, bytes]) -> bytes:
    flens = parts["flen"]
    n_ok = sum(1 for x in flens if x != 255)
    deg_d = _decode_zigzag_varint(parts["deg"], n_ok) if n_ok else []
    degs = np.cumsum(np.array(deg_d, dtype=np.int64)) if n_ok else np.zeros(0, dtype=np.int64)
    f0 = np.frombuffer(parts["f0"], dtype=np.uint8).astype(np.int64)
    f1 = np.frombuffer(parts["f1"], dtype=np.uint8).astype(np.int64)
    f2 = np.frombuffer(parts["f2"], dtype=np.uint8).astype(np.int64)
    fracs = f0 | (f1 << 8) | (f2 << 16)
    fb_list = parts["fb"].split(b"\n") if parts["fb"] else []

    out = bytearray()
    ok_i = 0
    fb_i = 0
    for fl in flens:
        if fl == 255:
            b = fb_list[fb_i]
            fb_i += 1
        else:
            s = f"{int(degs[ok_i])}.{int(fracs[ok_i]):0{fl}d}"
            b = s.encode("ascii")
            ok_i += 1
        out.append(len(b))
        out.extend(b)
    return bytes(out)


# ---------------------------------------------------------------------------
# Public API: Encode & Exact Decode of Full Side-Stream Dictionary
# ---------------------------------------------------------------------------
def encode_side_streams_v2(
    streams: Dict[str, bytes],
    bucket_iw_targets: bool = False,
) -> Dict[str, bytes]:
    """Apply all verified bit-exact side-stream squeezes (bodies untouched!).

    Note: `bucket_iw_targets` defaults to False because unbucketed `iw_targets`
    compresses 38.8 KB smaller under B12v4+PPMd O25 (cross-language title prefix
    sharing wins); pass `True` only for backwards-compatibility with v2 archives.
    """
    out: Dict[str, bytes] = dict(streams)

    # --- 1..6: Metadata RID Chronological Reordering & rids/ts_res Squeezes ---
    if (
        "header" in out
        and "rids" in out
        and "is_redirect" in out
        and len(out["header"]) == 28
    ):
        n_pages, _, _, n_knots, _, _, _ = struct.unpack("<IIIIIII", out["header"])
        if n_pages > 1:
            rid_d = _decode_zigzag_varint(out["rids"], n_pages)
            rids = np.cumsum(np.array(rid_d, dtype=np.int64))
            is_red = np.frombuffer(out["is_redirect"], dtype=np.uint8)
            ord_rid = np.argsort(rids, kind="stable")

            # 1. Split rids by is_redirect (0 extra bits!)
            r0 = rids[is_red == 0]
            r1 = rids[is_red == 1]
            out.pop("rids")
            out["sq_rids_art"] = _encode_zigzag_varint(np.diff(r0, prepend=0).tolist()) if len(r0) else b""
            out["sq_rids_red"] = _encode_zigzag_varint(np.diff(r1, prepend=0).tolist()) if len(r1) else b""

            # 2. ts_res -> RID chronological order + fixed-point causal EMA(dr*spr)!
            if "ts_res" in out and "knot_r" in out and "knot_t" in out and n_knots > 0:
                knot_r = _decode_zigzag_varint(out["knot_r"], n_knots)
                knot_t = _decode_zigzag_varint(out["knot_t"], n_knots)
                ts_res = _decode_zigzag_varint(out["ts_res"], n_pages)
                ts_epochs = np.array(
                    [_predict_spline(int(r), knot_r, knot_t) + int(res) for r, res in zip(rids, ts_res)],
                    dtype=np.int64,
                )
                r_s = rids[ord_rid]
                t_s = ts_epochs[ord_rid]
                dr_s = np.diff(r_s, prepend=int(r_s[0]))
                dt_s = np.diff(t_s, prepend=0)
                ema_fp = 512  # 0.50 sec/rid initial
                res_p = np.empty(n_pages, dtype=np.int64)
                res_p[0] = dt_s[0]
                for i in range(1, n_pages):
                    dr = int(dr_s[i])
                    dt = int(dt_s[i])
                    pr = _ema_ts_predict_step(dr, ema_fp)
                    res_p[i] = dt - pr
                    ema_fp = _ema_ts_update_step(dr, dt, ema_fp)
                out.pop("ts_res")
                out["sq_ts_rid_ema"] = _encode_zigzag_varint(res_p.tolist())

            # 3..6. contrib_flags, has_comment, minor_flags, usernames, ips, comments in RID order!
            if "contrib_flags" in out and "has_comment" in out and "minor_flags" in out:
                cf = np.frombuffer(out["contrib_flags"], dtype=np.uint8)
                hc = np.frombuffer(out["has_comment"], dtype=np.uint8)
                mf = np.frombuffer(out["minor_flags"], dtype=np.uint8)
                u_lines = out["usernames"].split(b"\n") if out.get("usernames") else []
                has_u = bool(u_lines)
                ip_dec = decode_b4_ip_pack(out["ips"]) if out.get("ips") else b""
                ip_lines = ip_dec.split(b"\n") if ip_dec else []

                u_ptr = 0
                ip_ptr = 0
                page_contrib: List[Tuple[int, bytes]] = []
                ok_meta = True
                for i in range(n_pages):
                    c = int(cf[i])
                    if c in (0, 1):
                        if not has_u:
                            page_contrib.append((c, b""))
                        elif u_ptr < len(u_lines):
                            page_contrib.append((c, u_lines[u_ptr]))
                            u_ptr += 1
                        else:
                            ok_meta = False
                            break
                    elif c == 2:
                        if ip_ptr < len(ip_lines):
                            page_contrib.append((2, ip_lines[ip_ptr]))
                            ip_ptr += 1
                        else:
                            ok_meta = False
                            break
                    else:
                        page_contrib.append((c, b""))

                if ok_meta and u_ptr == len(u_lines) and ip_ptr == len(ip_lines):
                    out["contrib_flags"] = cf[ord_rid].tobytes()
                    out["has_comment"] = hc[ord_rid].tobytes()
                    out["minor_flags"] = mf[ord_rid].tobytes()

                    # Usernames in RID order + MTF-64
                    if u_lines:
                        u_rid = [page_contrib[i][1] for i in ord_rid if page_contrib[i][0] in (0, 1)]
                        out["usernames"] = encode_v19_mtf_lines(b"\n".join(u_rid), sep=b"\n", k=64, min_len=3)
                    # IPs in RID order + binary pack
                    if ip_lines:
                        ip_rid = [page_contrib[i][1] for i in ord_rid if page_contrib[i][0] == 2]
                        out["ips"] = encode_b4_ip_pack(b"\n".join(ip_rid))

                    # Comments in RID order + re-applied comment_dedup + MTF-16
                    if out.get("comments"):
                        c_no_mtf = decode_v19_mtf_lines(out["comments"], sep=b"\x00", k=16, min_len=4)
                        contrib_for_c = [page_contrib[i][1] for i in range(n_pages) if hc[i]]
                        c_true_blob = decode_comment_dedup(c_no_mtf, b"\n".join(contrib_for_c))
                        c_true = c_true_blob.split(b"\x00")
                        if len(c_true) == len(contrib_for_c):
                            c_page_idx = [i for i in range(n_pages) if hc[i]]
                            rank_in_rid = np.empty(n_pages, dtype=np.int32)
                            rank_in_rid[ord_rid] = np.arange(n_pages, dtype=np.int32)
                            ord_c_rid = np.argsort([rank_in_rid[pi] for pi in c_page_idx], kind="stable")
                            c_rid_true = b"\x00".join(c_true[j] for j in ord_c_rid)
                            contrib_c_rid = b"\n".join(contrib_for_c[j] for j in ord_c_rid)
                            c_rid_dd = encode_comment_dedup(c_rid_true, contrib_c_rid)
                            out["comments"] = encode_v19_mtf_lines(c_rid_dd, sep=b"\x00", k=16, min_len=4)

    # --- 7. url_paths zero-cost bucketed by TRUE decoded host (reversed TLD!) ---
    if out.get("url_domains") and out.get("url_paths"):
        ud_dec = decode_v19_url_domains(out["url_domains"])
        dom_lines = ud_dec.split(b"\n")
        path_lines = out["url_paths"].split(b"\n")
        if len(dom_lines) == len(path_lines):
            bkt_u: Dict[bytes, List[bytes]] = defaultdict(list)
            for d, p in zip(dom_lines, path_lines):
                bkt_u[_host_rev_key(d)].append(p)
            out["url_paths"] = b"\n".join(p for k in sorted(bkt_u.keys()) for p in bkt_u[k])

    # --- 8. Optional iw_targets zero-cost bucketed by iw_langs (off by default for B12v4-O25!) ---
    if bucket_iw_targets and out.get("iw_langs") and out.get("iw_targets"):
        l_lines = out["iw_langs"].split(b"\n")
        t_lines = out["iw_targets"].split(b"\n")
        if len(l_lines) == len(t_lines):
            bkt_iw: Dict[bytes, List[bytes]] = defaultdict(list)
            for l, t in zip(l_lines, t_lines):
                bkt_iw[l].append(t)
            out["iw_targets"] = b"\n".join(t for k in sorted(bkt_iw.keys()) for t in bkt_iw[k])

    # --- 9. nums_oth_lo zero-cost bucketed by nums_oth_hi ---
    if out.get("nums_oth_hi") and out.get("nums_oth_lo"):
        hi_a = np.frombuffer(out["nums_oth_hi"], dtype=np.uint8)
        lo_a = np.frombuffer(out["nums_oth_lo"], dtype=np.uint8)
        if len(hi_a) == len(lo_a):
            ord_hi = np.argsort(hi_a, kind="stable")
            out["nums_oth_lo"] = lo_a[ord_hi].tobytes()

    # --- 10. nums_yra uint16 split + bucket lo by hi ---
    if out.get("nums_yra") and (len(out["nums_yra"]) % 2 == 0):
        arr_ny = np.frombuffer(out["nums_yra"], dtype=np.uint16)
        hi_ny = (arr_ny >> 8).astype(np.uint8)
        lo_ny = (arr_ny & 0xFF).astype(np.uint8)
        ord_ny = np.argsort(hi_ny, kind="stable")
        out.pop("nums_yra")
        out["sq_nums_yra_hi"] = hi_ny.tobytes()
        out["sq_nums_yra_lo"] = lo_ny[ord_ny].tobytes()

    # --- 11. nums_oth_r length-bucketed digits ---
    if out.get("nums_oth_r"):
        nr_lines = out["nums_oth_r"].split(b"\n")
        if all(len(ln) < 255 for ln in nr_lines):
            lens_nr = bytes(len(ln) for ln in nr_lines)
            by_l: Dict[int, List[bytes]] = defaultdict(list)
            for ln in nr_lines:
                by_l[len(ln)].append(ln)
            out.pop("nums_oth_r")
            out["sq_nums_oth_r_len"] = lens_nr
            out["sq_nums_oth_r_bkt"] = b"".join(b"".join(by_l[k]) for k in sorted(by_l.keys()))

    # --- 12. content_perm -> Fenwick Remaining-Rank + Bitlen/Mantissa ---
    if out.get("content_perm"):
        bl_b, mt_b = _encode_fenwick_perm(out["content_perm"])
        out.pop("content_perm")
        out["sq_cperm_blen"] = bl_b
        out["sq_cperm_mant"] = mt_b

    # --- 13A. b1_dem4_inc (5 cols + pure integer ratio predictors) ---
    if out.get("b1_dem4_inc"):
        u4 = _dec_uvarints(out["b1_dem4_inc"])
        if len(u4) % 5 == 0:
            ihh = np.array(u4[0::5], dtype=np.int64)
            ifam = ihh + _u2s_arr(u4[1::5])
            im = ihh + _u2s_arr(u4[2::5])
            if_ = im + _u2s_arr(u4[3::5])
            ipc = (ihh // 2) + _u2s_arr(u4[4::5])
            out.pop("b1_dem4_inc")
            out["sq_dem4_ihh"] = _enc_uvarints(ihh.tolist())
            out["sq_dem4_ifam"] = _encode_zigzag_varint((ifam - (ihh * 116 + 50) // 100).tolist())
            out["sq_dem4_im"] = _encode_zigzag_varint((im - (ihh * 84 + 50) // 100).tolist())
            out["sq_dem4_if"] = _encode_zigzag_varint((if_ - (im * 71 + 50) // 100).tolist())
            out["sq_dem4_ipc"] = _encode_zigzag_varint((ipc - (ihh * 44 + 50) // 100).tolist())

    # --- 13B. b1_dem4_pov (4 cols + pure integer ratio predictors) ---
    if out.get("b1_dem4_pov"):
        up4 = _dec_uvarints(out["b1_dem4_pov"])
        if len(up4) % 4 == 0:
            pp = np.array(up4[0::4], dtype=np.int64)
            pf = np.array(up4[1::4], dtype=np.int64)
            p18 = np.array(up4[2::4], dtype=np.int64)
            p65 = np.array(up4[3::4], dtype=np.int64)
            out.pop("b1_dem4_pov")
            out["sq_dem4_pp"] = _enc_uvarints(pp.tolist())
            out["sq_dem4_pf"] = _encode_zigzag_varint((pf - (pp * 75 + 50) // 100).tolist())
            out["sq_dem4_p18"] = _encode_zigzag_varint((p18 - (pp * 125 + 50) // 100).tolist())
            out["sq_dem4_p65"] = _encode_zigzag_varint((p65 - (pp * 85 + 50) // 100).tolist())

    # --- 13C. b1_dem2_pcts (columnar + pure integer inter-column predictors) ---
    if out.get("b1_dem2_flags") and out.get("b1_dem2_pcts"):
        d2f = out["b1_dem2_flags"]
        d2p = _dec_uvarints(out["b1_dem2_pcts"])
        hh_ex: List[int] = []
        cols2: List[List[int]] = [[] for _ in range(8)]
        idx2 = 0
        for fl in d2f:
            if not (fl & 8):
                hh_ex.append(d2p[idx2])
                idx2 += 1
            for c in range(8):
                cols2[c].append(d2p[idx2])
                idx2 += 1
        if idx2 == len(d2p):
            ch, mar, fem, non, ind, old, ah, af = [np.array(c, dtype=np.int64) for c in cols2]
            out.pop("b1_dem2_pcts")
            out["sq_dem2_hh"] = _enc_uvarints(hh_ex)
            out["sq_dem2_ch"] = _enc_uvarints(ch.tolist())
            out["sq_dem2_mar"] = _enc_uvarints(mar.tolist())
            out["sq_dem2_fem"] = _enc_uvarints(fem.tolist())
            out["sq_dem2_non"] = _encode_zigzag_varint((non - (960 - mar - fem)).tolist())
            out["sq_dem2_ind"] = _encode_zigzag_varint((ind - (non * 84 + 50) // 100).tolist())
            out["sq_dem2_old"] = _encode_zigzag_varint((old - (ind * 45 + 50) // 100).tolist())
            out["sq_dem2_ah"] = _enc_uvarints(ah.tolist())
            out["sq_dem2_af"] = _encode_zigzag_varint((af - (ah + 46)).tolist())

    # --- 13D. b1_dem1_counts & b1_dem1_races (columnar + integer predictors) ---
    if out.get("b1_dem1_flags") and out.get("b1_dem1_counts") and out.get("b1_dem1_races"):
        d1f = out["b1_dem1_flags"]
        d1c = _dec_uvarints(out["b1_dem1_counts"])
        d1r = _dec_uvarints(out["b1_dem1_races"])
        p_f = c_i = r_i = 0
        pop_l: List[int] = []
        hh_l: List[int] = []
        fam_l: List[int] = []
        uni_l: List[int] = []
        rcols: List[List[int]] = [[] for _ in range(7)]
        rwh_l: List[int] = []
        while p_f < len(d1f):
            f1 = d1f[p_f]
            f2 = d1f[p_f + 1]
            p_f += 4
            _, p_f = _dec_etype(d1f, p_f)
            if not (f2 & 4):
                pop_l.append(d1c[c_i])
                c_i += 1
            hh_l.append(d1c[c_i])
            fam_l.append(d1c[c_i + 1])
            uni_l.append(d1c[c_i + 2])
            c_i += 3
            for rc in range(7):
                rcols[rc].append(d1r[r_i])
                r_i += 1
            if not (f1 & 128):
                rwh_l.append(d1r[r_i])
                r_i += 1
        if c_i == len(d1c) and r_i == len(d1r):
            hh_a = np.array(hh_l, dtype=np.int64)
            fam_a = np.array(fam_l, dtype=np.int64)
            uni_a = np.array(uni_l, dtype=np.int64)
            out.pop("b1_dem1_counts")
            out.pop("b1_dem1_races")
            out["sq_dem1_pop"] = _enc_uvarints(pop_l)
            out["sq_dem1_hh"] = _enc_uvarints(hh_l)
            out["sq_dem1_fam"] = _encode_zigzag_varint((fam_a - (hh_a * 71 + 50) // 100).tolist())
            out["sq_dem1_uni"] = _encode_zigzag_varint((uni_a - (hh_a * 109 + 50) // 100).tolist())
            for rc in range(7):
                out[f"sq_dem1_r{rc}"] = _enc_uvarints(rcols[rc])
            out["sq_dem1_rwh"] = _enc_uvarints(rwh_l)

    # --- 13E. b1_dem1_dens (columnar + integer predictor) ---
    if out.get("b1_dem1_dens"):
        udd = _dec_uvarints(out["b1_dem1_dens"])
        if len(udd) % 4 == 0:
            dkm = np.array(udd[0::4], dtype=np.int64)
            ukm = np.array(udd[2::4], dtype=np.int64)
            out.pop("b1_dem1_dens")
            out["sq_dem1_dkm"] = _enc_uvarints(dkm.tolist())
            out["sq_dem1_rdmi"] = _enc_uvarints(udd[1::4])
            out["sq_dem1_ukm"] = _encode_zigzag_varint((ukm - (dkm * 42 + 50) // 100).tolist())
            out["sq_dem1_rumi"] = _enc_uvarints(udd[3::4])

    # --- 13F. b1_dem3_vals (columnar + integer predictors) ---
    if out.get("b1_dem3_flags") and out.get("b1_dem3_vals"):
        d3f = out["b1_dem3_flags"]
        d3v = _dec_uvarints(out["b1_dem3_vals"])
        p3 = v3i = 0
        cols3: List[List[int]] = [[] for _ in range(7)]
        ra3_l: List[int] = []
        while p3 < len(d3f):
            fl = d3f[p3]
            p3 += 1
            _, p3 = _dec_etype(d3f, p3)
            for c in range(7):
                cols3[c].append(d3v[v3i])
                v3i += 1
            if not (fl & 16):
                ra3_l.append(d3v[v3i])
                v3i += 1
        if v3i == len(d3v):
            a1, a2, a4, a5, med, m1, m2 = [np.array(c, dtype=np.int64) for c in cols3]
            out.pop("b1_dem3_vals")
            out["sq_dem3_a1"] = _enc_uvarints(a1.tolist())
            out["sq_dem3_a2"] = _enc_uvarints(a2.tolist())
            out["sq_dem3_a4"] = _enc_uvarints(a4.tolist())
            out["sq_dem3_a5"] = _enc_uvarints(a5.tolist())
            out["sq_dem3_med"] = _encode_zigzag_varint((med - (37 + ((a5 - a1) * 55) // 1000)).tolist())
            out["sq_dem3_m1"] = _enc_uvarints(m1.tolist())
            out["sq_dem3_m2"] = _encode_zigzag_varint((m2 - (m1 - 30)).tolist())
            out["sq_dem3_ra3"] = _enc_uvarints(ra3_l)

    # --- 13G. b1_coord_lat & b1_coord_lon (microdegree planar) ---
    for nm, pfx in (("b1_coord_lat", "sq_clat"), ("b1_coord_lon", "sq_clon")):
        if out.get(nm):
            parts = _encode_coord_col(out.pop(nm))
            for pk, pv in parts.items():
                out[f"{pfx}_{pk}"] = pv

    return out


def decode_side_streams_v2(
    streams: Dict[str, bytes],
    bucket_iw_targets: bool = False,
) -> Dict[str, bytes]:
    """100% bit-exact inverse of `encode_side_streams_v2`."""
    out: Dict[str, bytes] = dict(streams)

    # --- Inverse 13G: b1_coord_lat & b1_coord_lon ---
    for nm, pfx in (("b1_coord_lat", "sq_clat"), ("b1_coord_lon", "sq_clon")):
        if f"{pfx}_flen" in out:
            parts = {pk: out.pop(f"{pfx}_{pk}", b"") for pk in ("deg", "flen", "f0", "f1", "f2", "fb")}
            out[nm] = _decode_coord_col(parts)

    # --- Inverse 13F: b1_dem3_vals ---
    if "sq_dem3_a1" in out:
        d3f = out["b1_dem3_flags"]
        a1 = np.array(_dec_uvarints(out.pop("sq_dem3_a1")), dtype=np.int64)
        a2 = np.array(_dec_uvarints(out.pop("sq_dem3_a2")), dtype=np.int64)
        a4 = np.array(_dec_uvarints(out.pop("sq_dem3_a4")), dtype=np.int64)
        a5 = np.array(_dec_uvarints(out.pop("sq_dem3_a5")), dtype=np.int64)
        med = _u2s_arr(_dec_uvarints(out.pop("sq_dem3_med"))) + (37 + ((a5 - a1) * 55) // 1000)
        m1 = np.array(_dec_uvarints(out.pop("sq_dem3_m1")), dtype=np.int64)
        m2 = _u2s_arr(_dec_uvarints(out.pop("sq_dem3_m2"))) + (m1 - 30)
        ra3_l = _dec_uvarints(out.pop("sq_dem3_ra3"))
        cols3 = [a1.tolist(), a2.tolist(), a4.tolist(), a5.tolist(), med.tolist(), m1.tolist(), m2.tolist()]
        p3 = r_i = ra_i = 0
        vals: List[int] = []
        while p3 < len(d3f):
            fl = d3f[p3]
            p3 += 1
            _, p3 = _dec_etype(d3f, p3)
            for c in range(7):
                vals.append(cols3[c][r_i])
            if not (fl & 16):
                vals.append(ra3_l[ra_i])
                ra_i += 1
            r_i += 1
        out["b1_dem3_vals"] = _enc_uvarints(vals)

    # --- Inverse 13E: b1_dem1_dens ---
    if "sq_dem1_dkm" in out:
        dkm = np.array(_dec_uvarints(out.pop("sq_dem1_dkm")), dtype=np.int64)
        rdmi = _dec_uvarints(out.pop("sq_dem1_rdmi"))
        ukm = _u2s_arr(_dec_uvarints(out.pop("sq_dem1_ukm"))) + (dkm * 42 + 50) // 100
        rumi = _dec_uvarints(out.pop("sq_dem1_rumi"))
        vals = []
        for i in range(len(dkm)):
            vals.extend((int(dkm[i]), rdmi[i], int(ukm[i]), rumi[i]))
        out["b1_dem1_dens"] = _enc_uvarints(vals)

    # --- Inverse 13D: b1_dem1_counts & b1_dem1_races ---
    if "sq_dem1_hh" in out:
        d1f = out["b1_dem1_flags"]
        pop_l = _dec_uvarints(out.pop("sq_dem1_pop"))
        hh_l = _dec_uvarints(out.pop("sq_dem1_hh"))
        hh_a = np.array(hh_l, dtype=np.int64)
        fam_l = (_u2s_arr(_dec_uvarints(out.pop("sq_dem1_fam"))) + (hh_a * 71 + 50) // 100).tolist()
        uni_l = (_u2s_arr(_dec_uvarints(out.pop("sq_dem1_uni"))) + (hh_a * 109 + 50) // 100).tolist()
        rcols = [_dec_uvarints(out.pop(f"sq_dem1_r{rc}")) for rc in range(7)]
        rwh_l = _dec_uvarints(out.pop("sq_dem1_rwh"))
        p_f = row_i = pop_i = rwh_i = 0
        d1c_out: List[int] = []
        d1r_out: List[int] = []
        while p_f < len(d1f):
            f1 = d1f[p_f]
            f2 = d1f[p_f + 1]
            p_f += 4
            _, p_f = _dec_etype(d1f, p_f)
            if not (f2 & 4):
                d1c_out.append(pop_l[pop_i])
                pop_i += 1
            d1c_out.extend((hh_l[row_i], fam_l[row_i], uni_l[row_i]))
            for rc in range(7):
                d1r_out.append(rcols[rc][row_i])
            if not (f1 & 128):
                d1r_out.append(rwh_l[rwh_i])
                rwh_i += 1
            row_i += 1
        out["b1_dem1_counts"] = _enc_uvarints(d1c_out)
        out["b1_dem1_races"] = _enc_uvarints(d1r_out)

    # --- Inverse 13C: b1_dem2_pcts ---
    if "sq_dem2_ch" in out:
        d2f = out["b1_dem2_flags"]
        hh_ex = _dec_uvarints(out.pop("sq_dem2_hh"))
        ch = np.array(_dec_uvarints(out.pop("sq_dem2_ch")), dtype=np.int64)
        mar = np.array(_dec_uvarints(out.pop("sq_dem2_mar")), dtype=np.int64)
        fem = np.array(_dec_uvarints(out.pop("sq_dem2_fem")), dtype=np.int64)
        non = _u2s_arr(_dec_uvarints(out.pop("sq_dem2_non"))) + (960 - mar - fem)
        ind = _u2s_arr(_dec_uvarints(out.pop("sq_dem2_ind"))) + (non * 84 + 50) // 100
        old = _u2s_arr(_dec_uvarints(out.pop("sq_dem2_old"))) + (ind * 45 + 50) // 100
        ah = np.array(_dec_uvarints(out.pop("sq_dem2_ah")), dtype=np.int64)
        af = _u2s_arr(_dec_uvarints(out.pop("sq_dem2_af"))) + (ah + 46)
        cols2 = [c.tolist() for c in (ch, mar, fem, non, ind, old, ah, af)]
        vals = []
        hh_i = 0
        for row_i, fl in enumerate(d2f):
            if not (fl & 8):
                vals.append(hh_ex[hh_i])
                hh_i += 1
            for c in range(8):
                vals.append(cols2[c][row_i])
        out["b1_dem2_pcts"] = _enc_uvarints(vals)

    # --- Inverse 13B: b1_dem4_pov ---
    if "sq_dem4_pp" in out:
        pp = np.array(_dec_uvarints(out.pop("sq_dem4_pp")), dtype=np.int64)
        pf = _u2s_arr(_dec_uvarints(out.pop("sq_dem4_pf"))) + (pp * 75 + 50) // 100
        p18 = _u2s_arr(_dec_uvarints(out.pop("sq_dem4_p18"))) + (pp * 125 + 50) // 100
        p65 = _u2s_arr(_dec_uvarints(out.pop("sq_dem4_p65"))) + (pp * 85 + 50) // 100
        vals = []
        for i in range(len(pp)):
            vals.extend((int(pp[i]), int(pf[i]), int(p18[i]), int(p65[i])))
        out["b1_dem4_pov"] = _enc_uvarints(vals)

    # --- Inverse 13A: b1_dem4_inc ---
    if "sq_dem4_ihh" in out:
        ihh = np.array(_dec_uvarints(out.pop("sq_dem4_ihh")), dtype=np.int64)
        ifam = _u2s_arr(_dec_uvarints(out.pop("sq_dem4_ifam"))) + (ihh * 116 + 50) // 100
        im = _u2s_arr(_dec_uvarints(out.pop("sq_dem4_im"))) + (ihh * 84 + 50) // 100
        if_ = _u2s_arr(_dec_uvarints(out.pop("sq_dem4_if"))) + (im * 71 + 50) // 100
        ipc = _u2s_arr(_dec_uvarints(out.pop("sq_dem4_ipc"))) + (ihh * 44 + 50) // 100
        c1 = _s2u_list(ifam - ihh)
        c2 = _s2u_list(im - ihh)
        c3 = _s2u_list(if_ - im)
        c4 = _s2u_list(ipc - (ihh // 2))
        vals = []
        for i in range(len(ihh)):
            vals.extend((int(ihh[i]), c1[i], c2[i], c3[i], c4[i]))
        out["b1_dem4_inc"] = _enc_uvarints(vals)

    # --- Inverse 12: content_perm ---
    if "sq_cperm_blen" in out:
        out["content_perm"] = _decode_fenwick_perm(out.pop("sq_cperm_blen"), out.pop("sq_cperm_mant"))

    # --- Inverse 11: nums_oth_r ---
    if "sq_nums_oth_r_len" in out:
        lens_nr = out.pop("sq_nums_oth_r_len")
        bkt_b = out.pop("sq_nums_oth_r_bkt")
        counts: Dict[int, int] = defaultdict(int)
        for L in lens_nr:
            counts[L] += 1
        # Slice contiguous buckets by sorted length
        iters: Dict[int, Tuple[int, int]] = {}
        pos = 0
        for k in sorted(counts.keys()):
            iters[k] = pos
            pos += counts[k] * k
        lines_out: List[bytes] = []
        for L in lens_nr:
            p = iters[L]
            lines_out.append(bkt_b[p : p + L])
            iters[L] = p + L
        out["nums_oth_r"] = b"\n".join(lines_out)

    # --- Inverse 10: nums_yra ---
    if "sq_nums_yra_hi" in out:
        hi_ny = np.frombuffer(out.pop("sq_nums_yra_hi"), dtype=np.uint8)
        lo_bkt = np.frombuffer(out.pop("sq_nums_yra_lo"), dtype=np.uint8)
        ord_ny = np.argsort(hi_ny, kind="stable")
        lo_ny = np.empty_like(lo_bkt)
        lo_ny[ord_ny] = lo_bkt
        arr_ny = (hi_ny.astype(np.uint16) << 8) | lo_ny.astype(np.uint16)
        out["nums_yra"] = arr_ny.tobytes()

    # --- Inverse 9: nums_oth_lo ---
    if out.get("nums_oth_hi") and out.get("nums_oth_lo"):
        hi_a = np.frombuffer(out["nums_oth_hi"], dtype=np.uint8)
        lo_bkt = np.frombuffer(out["nums_oth_lo"], dtype=np.uint8)
        if len(hi_a) == len(lo_bkt):
            ord_hi = np.argsort(hi_a, kind="stable")
            lo_orig = np.empty_like(lo_bkt)
            lo_orig[ord_hi] = lo_bkt
            out["nums_oth_lo"] = lo_orig.tobytes()

    # --- Inverse 8: iw_targets ---
    if bucket_iw_targets and out.get("iw_langs") and out.get("iw_targets"):
        l_lines = out["iw_langs"].split(b"\n")
        t_bkt = out["iw_targets"].split(b"\n")
        if len(l_lines) == len(t_bkt):
            counts_iw: Dict[bytes, int] = defaultdict(int)
            for l in l_lines:
                counts_iw[l] += 1
            offs_iw: Dict[bytes, int] = {}
            pos = 0
            for k in sorted(counts_iw.keys()):
                offs_iw[k] = pos
                pos += counts_iw[k]
            t_orig: List[bytes] = []
            for l in l_lines:
                p = offs_iw[l]
                t_orig.append(t_bkt[p])
                offs_iw[l] = p + 1
            out["iw_targets"] = b"\n".join(t_orig)

    # --- Inverse 7: url_paths ---
    if out.get("url_domains") and out.get("url_paths"):
        ud_dec = decode_v19_url_domains(out["url_domains"])
        dom_lines = ud_dec.split(b"\n")
        p_bkt = out["url_paths"].split(b"\n")
        if len(dom_lines) == len(p_bkt):
            keys = [_host_rev_key(d) for d in dom_lines]
            counts_u: Dict[bytes, int] = defaultdict(int)
            for k in keys:
                counts_u[k] += 1
            offs_u: Dict[bytes, int] = {}
            pos = 0
            for k in sorted(counts_u.keys()):
                offs_u[k] = pos
                pos += counts_u[k]
            p_orig: List[bytes] = []
            for k in keys:
                p = offs_u[k]
                p_orig.append(p_bkt[p])
                offs_u[k] = p + 1
            out["url_paths"] = b"\n".join(p_orig)

    # --- Inverse 1..6: rids, ts_res, contrib_flags, has_comment, minor_flags, usernames, ips, comments ---
    if "sq_rids_art" in out and "sq_rids_red" in out:
        n_pages, _, _, n_knots, _, _, _ = struct.unpack("<IIIIIII", out["header"])
        is_red = np.frombuffer(out["is_redirect"], dtype=np.uint8)
        n0 = int((is_red == 0).sum())
        n1 = int((is_red == 1).sum())
        r0 = np.cumsum(np.array(_decode_zigzag_varint(out.pop("sq_rids_art"), n0), dtype=np.int64)) if n0 else np.zeros(0, dtype=np.int64)
        r1 = np.cumsum(np.array(_decode_zigzag_varint(out.pop("sq_rids_red"), n1), dtype=np.int64)) if n1 else np.zeros(0, dtype=np.int64)
        rids = np.empty(n_pages, dtype=np.int64)
        rids[is_red == 0] = r0
        rids[is_red == 1] = r1
        rid_deltas = np.diff(rids, prepend=0)
        out["rids"] = _encode_zigzag_varint(rid_deltas.tolist())

        ord_rid = np.argsort(rids, kind="stable")

        # Inverse 2: ts_res
        if "sq_ts_rid_ema" in out:
            knot_r = _decode_zigzag_varint(out["knot_r"], n_knots)
            knot_t = _decode_zigzag_varint(out["knot_t"], n_knots)
            res_p = _decode_zigzag_varint(out.pop("sq_ts_rid_ema"), n_pages)
            r_s = rids[ord_rid]
            dr_s = np.diff(r_s, prepend=int(r_s[0]))
            t_s = np.empty(n_pages, dtype=np.int64)
            t_s[0] = res_p[0]
            ema_fp = 512
            for i in range(1, n_pages):
                dr = int(dr_s[i])
                pr = _ema_ts_predict_step(dr, ema_fp)
                dt = pr + int(res_p[i])
                t_s[i] = t_s[i - 1] + dt
                ema_fp = _ema_ts_update_step(dr, dt, ema_fp)
            ts_epochs = np.empty(n_pages, dtype=np.int64)
            ts_epochs[ord_rid] = t_s
            ts_res = [int(t) - _predict_spline(int(r), knot_r, knot_t) for r, t in zip(rids, ts_epochs)]
            out["ts_res"] = _encode_zigzag_varint(ts_res)

        # Inverse 3..6: contrib_flags, has_comment, minor_flags, usernames, ips, comments
        if "contrib_flags" in out and "has_comment" in out and "minor_flags" in out:
            cf_rid = np.frombuffer(out["contrib_flags"], dtype=np.uint8)
            hc_rid = np.frombuffer(out["has_comment"], dtype=np.uint8)
            mf_rid = np.frombuffer(out["minor_flags"], dtype=np.uint8)

            cf = np.empty(n_pages, dtype=np.uint8)
            hc = np.empty(n_pages, dtype=np.uint8)
            mf = np.empty(n_pages, dtype=np.uint8)
            cf[ord_rid] = cf_rid
            hc[ord_rid] = hc_rid
            mf[ord_rid] = mf_rid
            out["contrib_flags"] = cf.tobytes()
            out["has_comment"] = hc.tobytes()
            out["minor_flags"] = mf.tobytes()

            u_rid_lines = (
                decode_v19_mtf_lines(out["usernames"], sep=b"\n", k=64, min_len=3).split(b"\n")
                if out.get("usernames")
                else []
            )
            ip_rid_dec = decode_b4_ip_pack(out["ips"]) if out.get("ips") else b""
            ip_rid_lines = ip_rid_dec.split(b"\n") if ip_rid_dec else []

            # Map RID-order contributors back to page order!
            page_contrib: List[Tuple[int, bytes]] = [(3, b"")] * n_pages
            u_ptr = 0
            ip_ptr = 0
            for pos_r in range(n_pages):
                pi = int(ord_rid[pos_r])
                c = int(cf_rid[pos_r])
                if c in (0, 1):
                    if u_rid_lines:
                        page_contrib[pi] = (c, u_rid_lines[u_ptr])
                        u_ptr += 1
                    else:
                        page_contrib[pi] = (c, b"")
                elif c == 2:
                    page_contrib[pi] = (2, ip_rid_lines[ip_ptr])
                    ip_ptr += 1
                else:
                    page_contrib[pi] = (c, b"")

            if u_rid_lines:
                u_page = [page_contrib[i][1] for i in range(n_pages) if page_contrib[i][0] in (0, 1)]
                out["usernames"] = b"\n".join(u_page)
            if ip_rid_lines:
                ip_page = [page_contrib[i][1] for i in range(n_pages) if page_contrib[i][0] == 2]
                out["ips"] = encode_b4_ip_pack(b"\n".join(ip_page))

            if out.get("comments"):
                c_rid_no_mtf = decode_v19_mtf_lines(out["comments"], sep=b"\x00", k=16, min_len=4)
                contrib_c_rid = [page_contrib[int(ord_rid[r])][1] for r in range(n_pages) if hc_rid[r]]
                c_rid_true_blob = decode_comment_dedup(c_rid_no_mtf, b"\n".join(contrib_c_rid))
                c_rid_true = c_rid_true_blob.split(b"\x00")

                # Un-permute comments from RID order back to page order!
                c_page_idx = [i for i in range(n_pages) if hc[i]]
                rank_in_rid = np.empty(n_pages, dtype=np.int32)
                rank_in_rid[ord_rid] = np.arange(n_pages, dtype=np.int32)
                ord_c_rid = np.argsort([rank_in_rid[pi] for pi in c_page_idx], kind="stable")
                c_page_true = [b""] * len(c_rid_true)
                for r_pos, orig_j in enumerate(ord_c_rid.tolist()):
                    c_page_true[orig_j] = c_rid_true[r_pos]
                contrib_for_c_page = [page_contrib[i][1] for i in range(n_pages) if hc[i]]
                c_page_dd = encode_comment_dedup(b"\x00".join(c_page_true), b"\n".join(contrib_for_c_page))
                out["comments"] = encode_v19_mtf_lines(c_page_dd, sep=b"\x00", k=16, min_len=4)

    return out


# ---------------------------------------------------------------------------
# Unified Metadata Block Packer (V21.3: collapses ~40 tiny sides -> 1 stream!)
# ---------------------------------------------------------------------------
_META_MAGIC = b"MBK1"


def pack_meta_block(
    streams: Dict[str, bytes],
    exclude_keys: Tuple[str, ...] = ("bodies", "mdl_dict"),
) -> bytes:
    """Pack non-empty metadata side streams into ONE contiguous deterministic block.

    Alphabetical sorting naturally groups related tables (`b1_census_*`, `b1_coord_*`,
    `b1_dem_*`, `content_perm_*`, `knot_*`, `sq_*`) so a single B12v5/LZMA pass shares
    context across them AND eliminates ~40 separate archive/LZMA stream headers!
    """
    excl = set(exclude_keys)
    # Keep ALL non-excluded keys (including 0-byte streams like `sq_clat_fb` or empty `b1_*`)
    # so `unpack_meta_block(pack_meta_block(sq))` round-trips 100% identically through `decode_side_streams_v2`!
    keys = sorted(k for k in streams.keys() if k not in excl)
    out = bytearray(_META_MAGIC)
    out.extend(struct.pack("<H", len(keys)))
    for k in keys:
        kb = k.encode("utf-8")
        v = streams[k]
        out.append(len(kb))
        out.extend(kb)
        out.extend(struct.pack("<I", len(v)))
    for k in keys:
        out.extend(streams[k])
    return bytes(out)


def unpack_meta_block(blob: bytes) -> Dict[str, bytes]:
    """Exact bit-for-bit inverse of `pack_meta_block`."""
    if not blob:
        return {}
    if blob[:4] != _META_MAGIC:
        raise ValueError(f"Invalid meta_block magic: {blob[:4]!r}")
    (n,) = struct.unpack_from("<H", blob, 4)
    pos = 6
    meta: List[Tuple[str, int]] = []
    for _ in range(n):
        kl = blob[pos]
        pos += 1
        k = blob[pos : pos + kl].decode("utf-8")
        pos += kl
        (vl,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        meta.append((k, vl))
    out: Dict[str, bytes] = {}
    for k, vl in meta:
        out[k] = blob[pos : pos + vl]
        pos += vl
    if pos != len(blob):
        raise ValueError(f"meta_block trailing bytes: pos={pos} != len={len(blob)}")
    return out
