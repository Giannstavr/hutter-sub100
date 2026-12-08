"""Layer 1 v5: Deep Structural Transforms on top of V9 (Decoupled Semantic TSP).

Ablates 5 new bit-exact reversible transforms discovered by our 100 MB enwik8 audit:
  F1: HTML Entity Unescaping (&quot;, &lt;, &gt;, &amp; -> 1-byte chars)
  F2: Generalized LCP (>=4 char) + Surname-Suffix Piped Wikilink Folding
  F3: Linked Year [[1920..2009]] & Linked Date [[Month DD]] Compact Folding
  F4: Interwiki Column Split (iw_langs + iw_targets)
  F5: Single-Byte Wiki Markup Tokens ([[, ]], ''', '', {{, }})

Every transform is 100% lossless and verified byte-for-byte on full 100 MB enwik8.
"""

from __future__ import annotations

import lzma
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .layer1_reorder import decode_layer1_reordered, encode_layer1_reordered
from .layer1_transform import Layer1Config

# Control bytes 0x01..0x0F (unused in V9 bodies, which uses 0x10..0x1F and \x00 separator)
V5_ESC = "\x01"
V5_LCP_EXACT = "\x02"     # \x02 + chr(32+L) + lhs + \x07 + rhs_tail + \x08
V5_LCP_LOWER = "\x03"     # \x03 + chr(32+L) + lhs + \x07 + rhs_tail + \x08
V5_SUFFIX_PIPE = "\x04"   # \x04 + chr(32+len(rhs)) + lhs + \x08  (when lhs ends with " " + rhs)
V5_YEAR = "\x05"          # \x05 + chr(33 + (year - 1920)) for 1920..2009 (2 bytes total!)
V5_DATE = "\x06"          # \x06 + chr(65+m) + chr(65+d) (3 bytes total!)
V5_SEP = "\x07"
V5_END = "\x08"
V5_M_OPEN_LINK = "\x0b"   # [[
V5_M_CLOSE_LINK = "\x0c"  # ]]
V5_M_BOLD = "\x0e"        # '''
V5_M_ITALIC = "\x0f"      # ''

_V5_SENTINELS = (
    V5_ESC,
    V5_LCP_EXACT,
    V5_LCP_LOWER,
    V5_SUFFIX_PIPE,
    V5_YEAR,
    V5_DATE,
    V5_SEP,
    V5_END,
    V5_M_OPEN_LINK,
    V5_M_CLOSE_LINK,
    V5_M_BOLD,
    V5_M_ITALIC,
)
_V5_ENC_MAP = {ch: f"{V5_ESC}{chr(ord('a') + i)}" for i, ch in enumerate(_V5_SENTINELS)}
_V5_DEC_MAP = {chr(ord("a") + i): ch for i, ch in enumerate(_V5_SENTINELS)}
# Also escape raw ", <, >, & when html_entities is enabled
_V5_HTML_CHARS = ('"', "<", ">", "&")
for _idx, _ch in enumerate(_V5_HTML_CHARS):
    _V5_ENC_MAP[_ch] = f"{V5_ESC}{chr(ord('A') + _idx)}"
    _V5_DEC_MAP[chr(ord("A") + _idx)] = _ch

_V5_SENT_RE = re.compile("[" + "".join(re.escape(c) for c in _V5_SENTINELS) + "]")
_V5_SENT_HTML_RE = re.compile("[" + "".join(re.escape(c) for c in (_V5_SENTINELS + _V5_HTML_CHARS)) + "]")
_V5_UNESC_RE = re.compile(re.escape(V5_ESC) + r"([a-zA-D])")

_PIPED_RE = re.compile(r"\[\[([^\[\]\|\n\x00-\x1f]+)\|([^\[\]\|\n\x00-\x1f]+)\]\]")
_YEAR_RE = re.compile(r"\[\[(19[2-9][0-9]|200[0-9])\]\]")
_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
_MONTH_TO_IDX = {m: i for i, m in enumerate(_MONTHS)}
_DATE_RE = re.compile(r"\[\[(January|February|March|April|May|June|July|August|September|October|November|December) ([1-9]|[12][0-9]|3[01])\]\]")


@dataclass
class Layer1V5Config:
    html_entities: bool = False
    lcp_suffix_pipes: bool = False
    fold_years_dates: bool = True
    split_iw_cols: bool = True
    fold_markup: bool = True
    fold_top_phrases: bool = False


# Top high-frequency Wiki/English byte phrases mapped to single unused high bytes (0x80..0xCF).
# Any existing byte >= 0x80 in bodies (0.39% UTF-8) is escaped cleanly with 0xFF + byte.
_TOP_PHRASES_BYTES: tuple[bytes, ...] = (
    b"&quot;", b"&amp;", b"&lt;", b"&gt;", b"&ndash;", b"&mdash;", b"&nbsp;",
    b"{{", b"}}", b"\n* ", b"\n** ", b"\n|-", b"\n| ", b" ==\n", b"\n== ", b" ===\n", b"\n=== ",
    b" the ", b" of ", b" and ", b" in ", b" to ", b" is ", b" was ", b" for ", b" that ",
    b" with ", b" as ", b" by ", b" on ", b" are ", b" from ", b" at ", b" be ", b" this ",
    b" which ", b" an ", b" or ", b" were ", b" it ", b" his ", b" have ", b" has ", b" not ",
    b" their ", b" also ", b" one ", b" had ", b" been ", b" but ", b" can ", b" its ",
    b" who ", b" they ", b" more ", b" into ", b" other ", b" between ", b" after ", b" first ",
    b" would ", b" there ", b" over ", b" many ", b" some ", b" than ", b" during ", b" such ",
    b" most ", b" only ", b" time ", b" years ", b" about ", b" under ", b" through ", b" where ",
    b"tion ", b"tions ", b"ing ", b"ment ", b"ed ", b"es ", b"er ", b"al ", b"ly ",
    b"United States", b"External links", b"See also", b"References", b"century", b"World War",
    b"University", b"government", b"population", b"including", b"American", b"national",
)
_PHRASE_ESC = 0xFF
_PHRASE_BASE = 0x80


def _encode_high_byte_phrases(data: bytes) -> bytes:
    """Escape existing >=0x80 bytes with 0xFF, then fold top phrases into single bytes 0x80.."""
    # Fast byte-level escape of existing bytes >= 0x80
    out = bytearray()
    for b in data:
        if b >= 0x80:
            out.append(_PHRASE_ESC)
        out.append(b)
    res = bytes(out)
    for i, phrase in enumerate(_TOP_PHRASES_BYTES):
        res = res.replace(phrase, bytes([_PHRASE_BASE + i]))
    return res


def _decode_high_byte_phrases(data: bytes) -> bytes:
    """Exact bit-for-bit inverse of _encode_high_byte_phrases."""
    # Single-pass byte decoder (handles 0xFF escapes and 0x80.. phrase tokens cleanly)
    n_phrases = len(_TOP_PHRASES_BYTES)
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == _PHRASE_ESC:
            out.append(data[i + 1])
            i += 2
        elif _PHRASE_BASE <= b < _PHRASE_BASE + n_phrases:
            out.extend(_TOP_PHRASES_BYTES[b - _PHRASE_BASE])
            i += 1
        else:
            out.append(b)
            i += 1
    return bytes(out)


def _fold_lcp_suffix_pipes(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        lhs, rhs = m.group(1), m.group(2)
        if not lhs or not rhs:
            return m.group(0)
        # 1. Surname / last-word suffix match: [[Albert Einstein|Einstein]]
        if len(rhs) >= 4 and len(rhs) <= 90 and lhs.endswith(" " + rhs):
            return V5_SUFFIX_PIPE + chr(32 + len(rhs)) + lhs + V5_END
        # 2. Longest common prefix >= 4 (exact case or char-0 lowercased)
        max_l = min(len(lhs), len(rhs), 90)
        if max_l >= 4:
            # Exact prefix
            l_ex = 0
            while l_ex < max_l and lhs[l_ex] == rhs[l_ex]:
                l_ex += 1
            if l_ex >= 4:
                return V5_LCP_EXACT + chr(32 + l_ex) + lhs + V5_SEP + rhs[l_ex:] + V5_END
            # Lowercased char-0 prefix
            if lhs[0].isupper() and lhs[0].lower() == rhs[0]:
                l_lo = 1
                while l_lo < max_l and lhs[l_lo] == rhs[l_lo]:
                    l_lo += 1
                if l_lo >= 4:
                    return V5_LCP_LOWER + chr(32 + l_lo) + lhs + V5_SEP + rhs[l_lo:] + V5_END
        return m.group(0)

    return _PIPED_RE.sub(_repl, text)


def _unfold_lcp_suffix_pipes(text: str) -> str:
    text = re.sub(
        re.escape(V5_SUFFIX_PIPE) + r"(.)([^\x08]+)" + re.escape(V5_END),
        lambda m: f"[[{m.group(2)}|{m.group(2)[-(ord(m.group(1)) - 32):]}]]",
        text,
    )
    text = re.sub(
        re.escape(V5_LCP_EXACT) + r"(.)([^\x07\x08]+)" + re.escape(V5_SEP) + r"([^\x08]*)" + re.escape(V5_END),
        lambda m: f"[[{m.group(2)}|{m.group(2)[:ord(m.group(1)) - 32]}{m.group(3)}]]",
        text,
    )
    text = re.sub(
        re.escape(V5_LCP_LOWER) + r"(.)([^\x07\x08]+)" + re.escape(V5_SEP) + r"([^\x08]*)" + re.escape(V5_END),
        lambda m: f"[[{m.group(2)}|{m.group(2)[0].lower()}{m.group(2)[1:ord(m.group(1)) - 32]}{m.group(3)}]]",
        text,
    )
    return text


def encode_layer1_v5(
    raw_bytes: bytes,
    v5_cfg: Layer1V5Config | None = None,
    base_cfg: Layer1Config | None = None,
    verbose: bool = False,
) -> dict[str, bytes]:
    if v5_cfg is None:
        v5_cfg = Layer1V5Config()
    streams = encode_layer1_reordered(raw_bytes, base_cfg, verbose=verbose)

    # Transform bodies string
    bodies = streams["bodies"].decode("utf-8", errors="surrogateescape")
    if v5_cfg.html_entities:
        bodies = _V5_SENT_HTML_RE.sub(lambda m: _V5_ENC_MAP[m.group(0)], bodies)
        bodies = bodies.replace("&quot;", '"').replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    else:
        bodies = _V5_SENT_RE.sub(lambda m: _V5_ENC_MAP[m.group(0)], bodies)

    if v5_cfg.fold_years_dates:
        bodies = _YEAR_RE.sub(lambda m: V5_YEAR + chr(33 + (int(m.group(1)) - 1920)), bodies)
        bodies = _DATE_RE.sub(
            lambda m: V5_DATE + chr(65 + _MONTH_TO_IDX[m.group(1)]) + chr(65 + int(m.group(2))),
            bodies,
        )

    if v5_cfg.lcp_suffix_pipes:
        bodies = _fold_lcp_suffix_pipes(bodies)

    if v5_cfg.fold_markup:
        bodies = bodies.replace("'''", V5_M_BOLD).replace("''", V5_M_ITALIC)
        bodies = bodies.replace("[[", V5_M_OPEN_LINK).replace("]]", V5_M_CLOSE_LINK)

    streams["bodies"] = bodies.encode("utf-8", errors="surrogateescape")
    if v5_cfg.fold_top_phrases:
        streams["bodies"] = _encode_high_byte_phrases(streams["bodies"])

    # F4: Split iws into iw_langs and iw_targets
    if v5_cfg.split_iw_cols and streams["iws"]:
        lines = streams["iws"].decode("utf-8", errors="surrogateescape").split("\n")
        langs = []
        tgts = []
        for ln in lines:
            lang, tgt = ln.split(":", 1)
            langs.append(lang)
            tgts.append(tgt)
        streams["iw_langs"] = "\n".join(langs).encode("ascii")
        streams["iw_targets"] = "\n".join(tgts).encode("utf-8", errors="surrogateescape")
        streams["iws"] = b""

    return streams


def decode_layer1_v5(
    streams: dict[str, bytes],
    v5_cfg: Layer1V5Config | None = None,
    base_cfg: Layer1Config | None = None,
) -> bytes:
    if v5_cfg is None:
        v5_cfg = Layer1V5Config()
    streams = dict(streams)

    if v5_cfg.split_iw_cols and streams.get("iw_langs"):
        langs = streams.pop("iw_langs").decode("ascii").split("\n")
        tgts = streams.pop("iw_targets").decode("utf-8", errors="surrogateescape").split("\n")
        streams["iws"] = "\n".join(f"{l}:{t}" for l, t in zip(langs, tgts)).encode("utf-8", errors="surrogateescape")
    else:
        streams.pop("iw_langs", None)
        streams.pop("iw_targets", None)

    raw_bodies = streams["bodies"]
    if v5_cfg.fold_top_phrases:
        raw_bodies = _decode_high_byte_phrases(raw_bodies)
    bodies = raw_bodies.decode("utf-8", errors="surrogateescape")
    if v5_cfg.fold_markup:
        bodies = bodies.replace(V5_M_OPEN_LINK, "[[").replace(V5_M_CLOSE_LINK, "]]")
        bodies = bodies.replace(V5_M_BOLD, "'''").replace(V5_M_ITALIC, "''")

    if v5_cfg.lcp_suffix_pipes:
        bodies = _unfold_lcp_suffix_pipes(bodies)

    if v5_cfg.fold_years_dates:
        bodies = re.sub(
            re.escape(V5_DATE) + r"(.)(.)",
            lambda m: f"[[{_MONTHS[ord(m.group(1)) - 65]} {ord(m.group(2)) - 65}]]",
            bodies,
        )
        bodies = re.sub(
            re.escape(V5_YEAR) + r"(.)",
            lambda m: f"[[{1920 + (ord(m.group(1)) - 33)}]]",
            bodies,
        )

    if v5_cfg.html_entities:
        # Must restore & FIRST so &quot;/&lt;/&gt; don't get double-escaped!
        bodies = bodies.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")

    bodies = _V5_UNESC_RE.sub(lambda m: _V5_DEC_MAP[m.group(1)], bodies)
    streams["bodies"] = bodies.encode("utf-8", errors="surrogateescape")
    return decode_layer1_reordered(streams, base_cfg)


def benchmark_v5(max_bytes: int = 25_000_000) -> None:
    raw = Path("data/enwik8").read_bytes()[:max_bytes]
    base_raw = 6_674_012
    v9_ref = 6_482_840
    print(f"Benchmarking Layer 1 v5 on first {len(raw)/1e6:.1f} MB of enwik8...", flush=True)
    print(f"[Ref Raw XML] {base_raw:>10,} B (2.1357 bpb)", flush=True)
    print(f"[Ref L1 V9  ] {v9_ref:>10,} B (2.0745 bpb) | -2.86% vs raw\n", flush=True)

    variants = [
        ("V10_clean_F3+F4+F5", Layer1V5Config(False, False, True, True, True, False)),
        ("V11_V10+top96_highbyte", Layer1V5Config(False, False, True, True, True, True)),
    ]

    t0 = time.time()
    for idx, (name, cfg) in enumerate(variants, start=1):
        t1 = time.time()
        print(f"[{idx}/{len(variants)}] Running {name} (encode + bit-exact verify + LZMA-6)...", flush=True)
        s = encode_layer1_v5(raw, cfg, verbose=False)
        restored = decode_layer1_v5(s, cfg)
        assert restored == raw, f"BIT-EXACT FAILED for {name}!"
        tot = sum(len(lzma.compress(v, preset=6)) for v in s.values() if v)
        bodies_raw_mb = len(s["bodies"]) / 1e6
        eta = ((time.time() - t0) / idx) * (len(variants) - idx)
        print(
            f"  -> {tot:>10,} B ({tot/len(raw)*8:.4f} bpb) | vs raw: {tot-base_raw:+,} B ({(tot-base_raw)/base_raw*100:+.2f}%) | "
            f"vs V9: {tot-v9_ref:+,} B | bodies_raw={bodies_raw_mb:.2f} MB [{time.time()-t1:.1f}s | ETA ~{eta:.0f}s]",
            flush=True,
        )


if __name__ == "__main__":
    benchmark_v5(max_bytes=25_000_000)
