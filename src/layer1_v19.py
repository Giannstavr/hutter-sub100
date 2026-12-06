"""Layer 1 V19: Semantic Pre-LLM Structural & Side-Stream Supercharger (100% Bit-Exact).

Builds on Layer 1 V18 (V17 B1+ Bots + V16 B3/B4 + V15 Rules + V14 Space-Absorbed MDL Dict
+ V18 Front-Coded Dict + V18 Year-Delta/2D Binary Numbers) with 5 strictly ablated,
LLM-friendly, 100% bit-exact upgrades:

  1. V19-1 (V5 LCP + Surname-Suffix Piped Links):
     Enables `lcp_suffix_pipes=True` in V5 structural decomposition.
  2. V19-2 (XML Entity Decoding + Semantic Wiki/HTML Markup Tokens):
     Decodes `&quot;` -> `"`, `&lt;` -> `<`, `&gt;` -> `>` AFTER P3 case-folding &
     number isolation (keeping natural punctuation for downstream LLM & PPMd!) and
     folds top repeating Wiki/HTML markup tokens (`&amp;nbsp;`, `<br />`, `<sup>`,
     `align="center"`, `bgcolor="#`, `|thumb|`, `==external links==`, etc.) into
     clean 2-byte semantic tokens.
  3. V19-3 (Exact Repeated Boilerplate Line Table `b1_boilerplate`):
     Automatically extracts exact repeated whole boilerplate lines (len >= 32 B,
     count >= 8; e.g. Jdforrester's 8,900x MultiLicense block, remaining UTEX map
     lines, mountain table headers, Taxobox/stub lines) into a compact side table
     without breaking a single word of English prose.
  4. V19-4 (Noise-Free MDL Dictionary Threshold):
     Configurable `min_3byte_gain` & `max_3byte` so rare words stay as clean English
     morphology instead of opaque 3-byte codes that hurt both PPMd and the LLM.
  5. V19-5 (Four Zero-Body-Impact Side-Stream Squeezes):
     - `url_domains`: Protocol prefix strip (`http://www.`, `http://`, `https://...`) + MTF-32
     - `nums_oth`: 3-digit + 4-digit canonical integer uint16 binary packing
     - `cats`: MTF-32 local cache (exploits TSP page clustering)
     - `comments`: Global MTF-16 local cache (consecutive bot/automated comments)

Every single stage is 100% bit-exact reversible (`decode_layer1_v19(encode_layer1_v19(x)) == x`).
"""

from __future__ import annotations

import collections
import re
from dataclasses import dataclass

from .brick_b1_bot_templates import BrickB1BotExtractor
from .layer1_algorithmic import decode_predictive_case, encode_predictive_case
from .layer1_v5 import Layer1V5Config, decode_layer1_v5, encode_layer1_v5
from .layer1_v14 import decode_mdl_dict_v14, encode_mdl_dict_v14
from .layer1_v15 import (
    decode_a_an_rule,
    decode_comment_dedup,
    decode_isbn10,
    encode_a_an_rule,
    encode_comment_dedup,
    encode_isbn10,
    isolate_multidigit_numbers,
    restore_multidigit_numbers,
)
from .layer1_v16 import (
    decode_b3_cat_sortkeys,
    decode_b3_ext_links,
    decode_b4_ip_pack,
    decode_b4_rids_from_pids,
    encode_b3_cat_sortkeys,
    encode_b3_ext_links,
    encode_b4_ip_pack,
    encode_b4_rids_from_pids,
)
from .layer1_v18 import (
    Layer1V18Config,
    decode_v18_mdl_dict,
    decode_v18_nums,
    encode_v18_mdl_dict,
    encode_v18_nums,
    extract_b2_prewarm_bytes,
)

_V19_V5_CFG = Layer1V5Config(
    html_entities=False,
    lcp_suffix_pipes=True,
    fold_years_dates=True,
    split_iw_cols=True,
    fold_markup=True,
    fold_top_phrases=False,
)

_V18_V5_CFG = Layer1V5Config(
    html_entities=False,
    lcp_suffix_pipes=False,
    fold_years_dates=True,
    split_iw_cols=True,
    fold_markup=True,
    fold_top_phrases=False,
)


@dataclass
class Layer1V19Config(Layer1V18Config):
    enable_v19_lcp_pipes: bool = True
    enable_v19_xml_markup: bool = True
    enable_v19_boilerplate: bool = True
    boilerplate_min_len: int = 32
    boilerplate_min_count: int = 8
    boilerplate_max_lines: int = 2048
    enable_v19_url_domains_mtf: bool = True
    enable_v19_nums_oth_u16: bool = True
    enable_v19_cats_mtf: bool = True
    enable_v19_comments_mtf: bool = True
    # V19-4: Optimal MDL threshold on 100 MB - 1 GB enwik9 (verified on strat100)
    max_3byte: int = 40_000
    min_3byte_gain: int = 10


# ---------------------------------------------------------------------------
# V19-2: XML Entity Decoding (&quot;, &lt;, &gt;) + Wiki/HTML Markup Tokens
# ---------------------------------------------------------------------------
_XML_ESC = b"\x1a"
_MK_ESC = b"\x1b"

_MARKUP_TOKENS: tuple[bytes, ...] = (
    b"&amp;nbsp;", b"&amp;ndash;", b"&amp;mdash;", b"&amp;minus;", b"&amp;deg;", b"&amp;sup2;",
    b"<br />", b"<br>", b"<br/>", b"<sup>", b"</sup>", b"<sub>", b"</sub>",
    b"<small>", b"</small>", b"<ref>", b"</ref>", b"<!-- ", b" -->",
    b"<div>", b"</div>", b"</span>", b"<td>", b"</td>", b"<tr>", b"</tr>", b"</table>",
    b'align="center"', b'align="right"', b'align="left"',
    b'bgcolor="#', b'border="1"', b'cellpadding="', b'cellspacing="', b'style="',
    b'class="wikitable"', b'valign="top"', b'colspan="', b'rowspan="',
    b"|thumb|right|", b"|thumb|left|", b"|thumb|", b"|right|", b"|left|",
    b"==external links==", b"==see also==", b"==references==", b"==history==",
    b"==notes==", b"==geography==", b"==demographics==", b"==biography==",
    b"{{gr|", b"{{cite ", b"{{stub}}", b"{{disambig}}",
)

# Longest-first regex for single-pass C-speed markup replacement
_MK_SORTED = sorted(enumerate(_MARKUP_TOKENS), key=lambda x: -len(x[1]))
_MK_ENC_RE = re.compile(b"|".join(re.escape(tok) for _, tok in _MK_SORTED))
_MK_ENC_MAP = {tok: bytes([0x1B, 32 + idx]) for idx, tok in enumerate(_MARKUP_TOKENS)}
_MK_DEC_RE = re.compile(b"\x1b(.)", re.DOTALL)
_MK_DEC_LIST = _MARKUP_TOKENS

_XML_LIT_RE = re.compile(b'[\x1a\x1b"<>]')
_XML_LIT_ENC = {
    b"\x1a": b"\x1a0",
    b"\x1b": b"\x1a1",
    b'"': b"\x1a2",
    b"<": b"\x1a3",
    b">": b"\x1a4",
}
_XML_ENT_RE = re.compile(b"&quot;|&lt;|&gt;")
_XML_ENT_ENC = {b"&quot;": b'"', b"&lt;": b"<", b"&gt;": b">"}

_XML_DEC_RE = re.compile(b'"|<|>')
_XML_DEC_MAP = {b'"': b"&quot;", b"<": b"&lt;", b">": b"&gt;"}
_XML_UNESC_RE = re.compile(b"\x1a([0-4])")
_XML_UNESC_MAP = {
    b"0": b"\x1a",
    b"1": b"\x1b",
    b"2": b'"',
    b"3": b"<",
    b"4": b">",
}


def encode_v19_xml_markup(bodies_p3: bytes) -> bytes:
    """Fast C-speed XML entity decode (&quot;/&lt;/&gt;) + Wiki/HTML markup tokens. 100% bit-exact."""
    s = bodies_p3
    if b"\x1a" in s:
        s = s.replace(b"\x1a", b"\x1a0")
    if b"\x1b" in s:
        s = s.replace(b"\x1b", b"\x1a1")
    if b'"' in s:
        s = s.replace(b'"', b"\x1a2")
    if b"<" in s:
        s = s.replace(b"<", b"\x1a3")
    if b">" in s:
        s = s.replace(b">", b"\x1a4")
    s = s.replace(b"&quot;", b'"').replace(b"&lt;", b"<").replace(b"&gt;", b">")
    s = _MK_ENC_RE.sub(lambda m: _MK_ENC_MAP[m.group(0)], s)
    return s


def decode_v19_xml_markup(enc: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_v19_xml_markup (zero-regex C-speed)."""
    if b"\x1b" in enc:
        parts = enc.split(b"\x1b")
        out = [parts[0]]
        mk = _MK_DEC_LIST
        for p in parts[1:]:
            out.append(mk[p[0] - 32])
            out.append(p[1:])
        s = b"".join(out)
    else:
        s = enc
    s = s.replace(b'"', b"&quot;").replace(b"<", b"&lt;").replace(b">", b"&gt;")
    if b"\x1a" in s:
        s = (
            s.replace(b"\x1a4", b">")
            .replace(b"\x1a3", b"<")
            .replace(b"\x1a2", b'"')
            .replace(b"\x1a1", b"\x1b")
            .replace(b"\x1a0", b"\x1a")
        )
    return s


# ---------------------------------------------------------------------------
# V19-3: Exact Repeated Boilerplate Line Table (`b1_boilerplate`)
# ---------------------------------------------------------------------------
_BL_ESC = b"\x10"
_BL_SAFE_BYTES = tuple(b for b in range(1, 256) if b != 10)  # 254 safe non-NUL, non-LF bytes


def encode_v19_boilerplate(
    bodies_p3: bytes,
    min_len: int = 32,
    min_count: int = 8,
    max_lines: int = 2048,
) -> tuple[bytes, bytes]:
    """Replace exact repeated \\n-delimited boilerplate lines with 2B/3B semantic tokens."""
    has_esc = _BL_ESC in bodies_p3
    work = bodies_p3.replace(_BL_ESC, _BL_ESC + b"\x00") if has_esc else bodies_p3

    lines = work.split(b"\n")
    counts = collections.Counter(
        ln for ln in lines if min_len <= len(ln) <= 600 and b"\x00" not in ln
    )
    cands = [
        ((cnt - 1) * (len(ln) - 3) - len(ln), ln)
        for ln, cnt in counts.items()
        if cnt >= min_count and (cnt - 1) * (len(ln) - 3) > len(ln) + 16
    ]
    cands.sort(key=lambda x: -x[0])
    chosen = [ln for _, ln in cands[:max_lines]]
    if not chosen:
        return (b"\x01" if has_esc else b"\x00") + work, b""

    tok_map: dict[bytes, bytes] = {}
    for idx, ln in enumerate(chosen):
        if idx < 200:
            tok_map[ln] = bytes([0x10, _BL_SAFE_BYTES[idx]])
        else:
            r = idx - 200
            hi = r // 254
            lo = r % 254
            if hi >= 54:
                break
            tok_map[ln] = bytes([0x10, _BL_SAFE_BYTES[200 + hi], _BL_SAFE_BYTES[lo]])

    chosen = chosen[: len(tok_map)]
    out_lines = [tok_map.get(ln, ln) for ln in lines]
    enc = (b"\x01" if has_esc else b"\x00") + b"\n".join(out_lines)
    table = b"\n".join(chosen)
    return enc, table


def decode_v19_boilerplate(enc: bytes, table: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_v19_boilerplate."""
    has_esc = enc[0] == 1
    body = enc[1:]
    if not table:
        return body.replace(_BL_ESC + b"\x00", _BL_ESC) if has_esc else body
    chosen = table.split(b"\n")
    rev: dict[bytes, bytes] = {}
    for idx, ln in enumerate(chosen):
        if idx < 200:
            rev[bytes([0x10, _BL_SAFE_BYTES[idx]])] = ln
        else:
            r = idx - 200
            hi = r // 254
            lo = r % 254
            rev[bytes([0x10, _BL_SAFE_BYTES[200 + hi], _BL_SAFE_BYTES[lo]])] = ln
    lines = body.split(b"\n")
    out_lines = [rev.get(ln, ln) for ln in lines]
    res = b"\n".join(out_lines)
    if has_esc:
        res = res.replace(_BL_ESC + b"\x00", _BL_ESC)
    return res


# ---------------------------------------------------------------------------
# V19-5: Side-Stream Squeezes (MTF-k lines, url_domains, nums_oth uint16)
# ---------------------------------------------------------------------------
def encode_v19_mtf_lines(blob: bytes, sep: bytes = b"\n", k: int = 32, min_len: int = 4) -> bytes:
    """Bit-exact MTF-k cache on sep-delimited lines. Uses \\x01+slot for hits, \\x02 escapes \\x01/\\x02."""
    if not blob:
        return blob
    lines = blob.split(sep)
    cache: list[bytes] = []
    out: list[bytes] = []
    for ln in lines:
        if len(ln) >= min_len and ln in cache:
            idx = cache.index(ln)
            if idx > 0:
                cache.pop(idx)
                cache.insert(0, ln)
            out.append(bytes([1, 32 + idx]))
        else:
            if len(ln) >= min_len:
                cache.insert(0, ln)
                if len(cache) > k:
                    cache.pop()
            if ln[:1] in (b"\x01", b"\x02"):
                out.append(b"\x02" + ln)
            else:
                out.append(ln)
    return sep.join(out)


def decode_v19_mtf_lines(enc: bytes, sep: bytes = b"\n", k: int = 32, min_len: int = 4) -> bytes:
    """Exact bit-for-bit inverse of encode_v19_mtf_lines."""
    if not enc:
        return enc
    parts = enc.split(sep)
    cache: list[bytes] = []
    out: list[bytes] = []
    for p in parts:
        if len(p) == 2 and p[0] == 1:
            idx = p[1] - 32
            ln = cache[idx]
            if idx > 0:
                cache.pop(idx)
                cache.insert(0, ln)
            out.append(ln)
        else:
            ln = p[1:] if p[:1] == b"\x02" else p
            if len(ln) >= min_len:
                cache.insert(0, ln)
                if len(cache) > k:
                    cache.pop()
            out.append(ln)
    return sep.join(out)


_URL_PREFS = (b"http://www.", b"http://", b"https://www.", b"https://")


def encode_v19_url_domains(blob: bytes) -> bytes:
    """Protocol prefix strip + MTF-32 on url_domains. 100% bit-exact."""
    if not blob:
        return blob
    lines = blob.split(b"\n")
    cache: list[bytes] = []
    out: list[bytes] = []
    for ln in lines:
        if len(ln) >= 4 and ln in cache:
            idx = cache.index(ln)
            if idx > 0:
                cache.pop(idx)
                cache.insert(0, ln)
            out.append(bytes([1, 32 + idx]))
            continue
        if len(ln) >= 4:
            cache.insert(0, ln)
            if len(cache) > 32:
                cache.pop()
        tag = 0
        rest = ln
        for i, pr in enumerate(_URL_PREFS):
            if ln.startswith(pr):
                tag = i + 2
                rest = ln[len(pr):]
                break
        if tag:
            out.append(bytes([tag]) + rest)
        elif ln[:1] in (b"\x01", b"\x02", b"\x03", b"\x04", b"\x05", b"\x06"):
            out.append(b"\x06" + ln)
        else:
            out.append(ln)
    return b"\n".join(out)


def decode_v19_url_domains(enc: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_v19_url_domains."""
    if not enc:
        return enc
    parts = enc.split(b"\n")
    cache: list[bytes] = []
    out: list[bytes] = []
    for p in parts:
        if len(p) == 2 and p[0] == 1:
            idx = p[1] - 32
            ln = cache[idx]
            if idx > 0:
                cache.pop(idx)
                cache.insert(0, ln)
            out.append(ln)
            continue
        if p and 2 <= p[0] <= 5:
            ln = _URL_PREFS[p[0] - 2] + p[1:]
        elif p and p[0] == 6:
            ln = p[1:]
        else:
            ln = p
        if len(ln) >= 4:
            cache.insert(0, ln)
            if len(cache) > 32:
                cache.pop()
        out.append(ln)
    return b"\n".join(out)


def encode_v19_nums_oth_u16(blob: bytes) -> dict[str, bytes]:
    """Pack canonical 3-digit (100..999) and 4-digit (1000..9999) integers into split uint16."""
    if not blob:
        return {"nums_oth_k": b"", "nums_oth_lo": b"", "nums_oth_hi": b"", "nums_oth_r": b""}
    lines = blob.split(b"\n")
    kind = bytearray()
    lo = bytearray()
    hi = bytearray()
    rest: list[bytes] = []
    for ln in lines:
        L = len(ln)
        if (L == 3 or L == 4) and ln[0] != 48 and ln.isdigit():
            v = int(ln)
            kind.append(1)
            lo.append(v & 0xFF)
            hi.append(v >> 8)
        else:
            kind.append(0)
            rest.append(ln)
    return {
        "nums_oth_k": bytes(kind),
        "nums_oth_lo": bytes(lo),
        "nums_oth_hi": bytes(hi),
        "nums_oth_r": b"\n".join(rest),
    }


def decode_v19_nums_oth_u16(streams: dict[str, bytes]) -> bytes:
    """Exact bit-for-bit inverse of encode_v19_nums_oth_u16."""
    kind = streams.get("nums_oth_k", b"")
    if not kind:
        return b""
    lo = streams["nums_oth_lo"]
    hi = streams["nums_oth_hi"]
    rest_b = streams["nums_oth_r"]
    rest = rest_b.split(b"\n") if rest_b or (0 in kind) else []
    ri = 0
    ui = 0
    out: list[bytes] = []
    for k in kind:
        if k == 1:
            v = lo[ui] | (hi[ui] << 8)
            ui += 1
            out.append(str(v).encode("ascii"))
        else:
            out.append(rest[ri])
            ri += 1
    return b"\n".join(out)


# ---------------------------------------------------------------------------
# Unified Layer 1 V19 Encoder & Decoder
# ---------------------------------------------------------------------------
def encode_layer1_v19(
    raw_bytes: bytes,
    cfg: Layer1V19Config | None = None,
    verbose: bool = False,
) -> dict[str, bytes]:
    cfg = cfg or Layer1V19Config()

    # 1. B1+ Multi-Bot & Columnar Arithmetic Extractor
    b1_sides: dict[str, bytes] = {}
    work = raw_bytes
    if cfg.enable_b1_bots:
        ext = BrickB1BotExtractor()
        work, b1_sides, stats = ext.encode(raw_bytes)
        if verbose:
            print(
                f"  [V19 B1+] matched={stats['raw_matched_bytes']:,} B "
                f"({100.0 * stats['raw_matched_bytes'] / max(1, len(raw_bytes)):.2f}%)"
            )

    # 2. V5 Structural Decomposition (with V19-1 lcp_suffix_pipes)
    v5_cfg = _V19_V5_CFG if cfg.enable_v19_lcp_pipes else _V18_V5_CFG
    streams = encode_layer1_v5(work, v5_cfg, verbose=verbose)

    # 3. Side-stream transforms (V15 + V16 + V19-5)
    if "comments" in streams and streams["comments"]:
        contrib_stream = streams.get("user_ids", b"") or streams.get("contributors", b"")
        streams["comments"] = encode_comment_dedup(streams["comments"], contrib_stream)
        if cfg.enable_v19_comments_mtf:
            streams["comments"] = encode_v19_mtf_lines(streams["comments"], sep=b"\x00", k=16, min_len=4)

    if cfg.enable_b3_cat_sortkeys and streams.get("cats"):
        streams["cats"] = encode_b3_cat_sortkeys(streams["cats"], streams["titles"], streams["tail_ops"])
    if cfg.enable_v19_cats_mtf and streams.get("cats"):
        streams["cats"] = encode_v19_mtf_lines(streams["cats"], sep=b"\n", k=32, min_len=4)

    if cfg.enable_b4_rids and streams.get("rids") and streams.get("pids"):
        streams["rids"] = encode_b4_rids_from_pids(streams["rids"], streams["pids"])

    if cfg.enable_b4_ip_pack and streams.get("ips"):
        streams["ips"] = encode_b4_ip_pack(streams["ips"])

    if cfg.enable_v19_url_domains_mtf and streams.get("url_domains"):
        streams["url_domains"] = encode_v19_url_domains(streams["url_domains"])

    # 4. Bodies transforms
    bodies = streams["bodies"]
    if cfg.enable_b3_ext_links:
        bodies = encode_b3_ext_links(bodies)

    bodies = encode_isbn10(bodies)
    bodies = encode_a_an_rule(bodies.decode("latin1")).encode("latin1")
    bodies_p3 = encode_predictive_case(bodies)
    bodies_p3, nums_side = isolate_multidigit_numbers(bodies_p3)

    # V18b + V19-5 nums_side packing
    if cfg.enable_v18_pack_nums and nums_side:
        packed_nums = encode_v18_nums(nums_side)
        if cfg.enable_v19_nums_oth_u16 and packed_nums.get("nums_oth"):
            u16_parts = encode_v19_nums_oth_u16(packed_nums.pop("nums_oth"))
            packed_nums.update(u16_parts)
        for k, v in packed_nums.items():
            streams[k] = v
    else:
        streams["nums_side"] = nums_side

    # V19-2: XML Entities + Wiki/HTML Markup Tokens
    if cfg.enable_v19_xml_markup:
        bodies_p3 = encode_v19_xml_markup(bodies_p3)

    # V19-3: Exact Repeated Boilerplate Line Table
    if cfg.enable_v19_boilerplate:
        bodies_p3, bl_table = encode_v19_boilerplate(
            bodies_p3,
            min_len=cfg.boilerplate_min_len,
            min_count=cfg.boilerplate_min_count,
            max_lines=cfg.boilerplate_max_lines,
        )
        streams["b1_boilerplate"] = bl_table

    # V14/V18/V19-4: Space-Absorbed MDL Dictionary + Front-Coding
    enc_bodies, dict_blob = encode_mdl_dict_v14(
        bodies_p3,
        space_absorbed=cfg.space_absorbed,
        max_3byte=cfg.max_3byte,
        min_3byte_gain=cfg.min_3byte_gain,
    )
    streams["bodies"] = enc_bodies
    streams["mdl_dict"] = encode_v18_mdl_dict(dict_blob) if cfg.enable_v18_frontcode_dict else dict_blob

    for k, v in b1_sides.items():
        streams[k] = v
    return streams


def decode_layer1_v19(
    streams: dict[str, bytes],
    cfg: Layer1V19Config | None = None,
) -> bytes:
    cfg = cfg or Layer1V19Config()
    s = dict(streams)

    # 1. Restore MDL dict & bodies_p3
    dict_blob = decode_v18_mdl_dict(s.pop("mdl_dict")) if cfg.enable_v18_frontcode_dict else s.pop("mdl_dict")
    bodies_p3 = decode_mdl_dict_v14(s.pop("bodies"), dict_blob)

    # 2. Undo V19-3 Boilerplate Line Table
    if cfg.enable_v19_boilerplate:
        bl_table = s.pop("b1_boilerplate", b"")
        bodies_p3 = decode_v19_boilerplate(bodies_p3, bl_table)

    # 3. Undo V19-2 XML Entities + Markup
    if cfg.enable_v19_xml_markup:
        bodies_p3 = decode_v19_xml_markup(bodies_p3)

    # 4. Restore nums_side
    if cfg.enable_v18_pack_nums and "nums_tags" in s:
        if cfg.enable_v19_nums_oth_u16 and "nums_oth_k" in s:
            u16_d = {k: s.pop(k) for k in ("nums_oth_k", "nums_oth_lo", "nums_oth_hi", "nums_oth_r")}
            s["nums_oth"] = decode_v19_nums_oth_u16(u16_d)
        num_keys = ("nums_tags", "nums_1b", "nums_yrd", "nums_yra", "nums_oth")
        num_parts = {k: s.pop(k) for k in num_keys if k in s}
        nums_side = decode_v18_nums(num_parts)
    else:
        nums_side = s.pop("nums_side", b"")

    bodies_p3 = restore_multidigit_numbers(bodies_p3, nums_side)
    bodies = decode_predictive_case(bodies_p3)
    bodies = decode_a_an_rule(bodies.decode("latin1")).encode("latin1")
    bodies = decode_isbn10(bodies)

    if cfg.enable_b3_ext_links:
        bodies = decode_b3_ext_links(bodies)

    # 5. Undo B1+ side-streams separation
    b1_sides = {k: s.pop(k) for k in list(s.keys()) if k.startswith("b1_")}
    s["bodies"] = bodies

    # 6. Undo side-stream squeezes
    if cfg.enable_v19_url_domains_mtf and s.get("url_domains"):
        s["url_domains"] = decode_v19_url_domains(s["url_domains"])

    if cfg.enable_b4_ip_pack and s.get("ips"):
        s["ips"] = decode_b4_ip_pack(s["ips"])

    if cfg.enable_b4_rids and s.get("rids") and s.get("pids"):
        s["rids"] = decode_b4_rids_from_pids(s["rids"], s["pids"])

    if cfg.enable_v19_cats_mtf and s.get("cats"):
        s["cats"] = decode_v19_mtf_lines(s["cats"], sep=b"\n", k=32, min_len=4)
    if cfg.enable_b3_cat_sortkeys and s.get("cats"):
        s["cats"] = decode_b3_cat_sortkeys(s["cats"], s["titles"], s["tail_ops"])

    if s.get("comments"):
        if cfg.enable_v19_comments_mtf:
            s["comments"] = decode_v19_mtf_lines(s["comments"], sep=b"\x00", k=16, min_len=4)
        contrib_stream = s.get("user_ids", b"") or s.get("contributors", b"")
        s["comments"] = decode_comment_dedup(s["comments"], contrib_stream)

    # 7. Undo V5 structural decomposition
    v5_cfg = _V19_V5_CFG if cfg.enable_v19_lcp_pipes else _V18_V5_CFG
    work = decode_layer1_v5(s, v5_cfg)

    # 8. Undo B1+ Bot Extractor
    if cfg.enable_b1_bots and b1_sides:
        ext = BrickB1BotExtractor()
        return ext.decode(work, b1_sides)
    return work


__all__ = [
    "Layer1V19Config",
    "encode_layer1_v19",
    "decode_layer1_v19",
    "extract_b2_prewarm_bytes",
]
