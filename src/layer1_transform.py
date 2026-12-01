"""Bit-exact reversible Layer 1 v3 Structural Decomposition for Wikipedia XML (enwik8/enwik9).

Attacks unexploited structural redundancies beyond fx2-cmix's phda9 preprocessor:
  T1: True Columnar XML Metadata + Username<->ID Bijection + 32-Knot Integer Spline
      (rev_id -> timestamp) + <comment> column + Redirect body separation
  T2: Full Trailing Interwiki & Category Extraction (blank-line preserving) +
      Exact/Prefix <title> Factoring
  T3: Extended Piped Wikilink Folding (case-fold, parenthetical disambig, comma disambig,
      exact/lowercase prefix-suffix)
  T4: Self-Title + Short-Title/Surname Backreferences inside article body
  T5: URL Column Separation (domain + path split out of prose)
  T6: Wiki Table ({|...|}) & Template ({{...}}) Columnar Separation
  T7: Per-Article Zero-Cost MTF Wikilink Backreferences (top-32 recent links)

Every transform is 100% lossless and verified byte-for-byte against the original file.
"""

from __future__ import annotations

import bisect
import calendar
import datetime
import lzma
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path

# Sentinel bytes (control range 0x10..0x1F, virtually absent in UTF-8 Wikipedia XML)
TOK_LINK_REF = "\x10"         # 2-byte MTF wikilink ref: \x10 + chr(32 + slot)
TOK_TABLE = "\x11"            # placeholder for extracted {|...|} wiki table
TOK_TEMPLATE = "\x12"         # placeholder for extracted {{...}} template
TOK_SHORT_TITLE = "\x13"      # short/base/surname derived from <title>
TOK_URL = "\x14"              # placeholder for extracted http(s)://... URL
TOK_LO_SUFFIX_PIPE = "\x15"   # [[Cat|cats]] -> \x15Cat\x17s\x1f
TOK_SUFFIX_PIPE = "\x16"      # [[Run|Running]] -> \x16Run\x17ning\x1f
TOK_SEP = "\x17"
TOK_SELF_TITLE = "\x18"       # exact <title> occurrence in body
TOK_SELF_TITLE_LO = "\x19"    # first-char-lowercased <title> in body
ESC = "\x1b"
TOK_CASE_PIPE = "\x1c"        # [[Apple|apple]] -> \x1cApple\x1f
TOK_PAREN_PIPE = "\x1d"       # [[Mercury (planet)|Mercury]] -> \x1dMercury (planet)\x1f
TOK_COMMA_PIPE = "\x1e"       # [[Austin, Texas|Austin]] -> \x1eAustin, Texas\x1f
TOK_END = "\x1f"

_SENTINELS = (
    ESC,
    TOK_LINK_REF,
    TOK_TABLE,
    TOK_TEMPLATE,
    TOK_SHORT_TITLE,
    TOK_URL,
    TOK_LO_SUFFIX_PIPE,
    TOK_SUFFIX_PIPE,
    TOK_SEP,
    TOK_SELF_TITLE,
    TOK_SELF_TITLE_LO,
    TOK_CASE_PIPE,
    TOK_PAREN_PIPE,
    TOK_COMMA_PIPE,
    TOK_END,
)
_ESC_ENCODE_MAP = {ch: f"{ESC}{chr(ord('A') + i)}" for i, ch in enumerate(_SENTINELS)}
_ESC_DECODE_MAP = {chr(ord("A") + i): ch for i, ch in enumerate(_SENTINELS)}
_SENTINEL_RE = re.compile("[" + "".join(re.escape(c) for c in _SENTINELS) + "]")
_UNESC_RE = re.compile(re.escape(ESC) + r"([A-Z])")


@dataclass
class Layer1Config:
    columnar_meta: bool = True
    predict_timestamp_spline: bool = True
    bijective_user_id: bool = True
    separate_redirects: bool = True
    extract_tail_cats_iw: bool = True
    fold_piped_links: bool = True
    self_title_backref: bool = True
    extract_urls: bool = True
    # Layer 1 v3 additions (defaults = proven winning V5 stack)
    short_title_backref: bool = True
    extract_templates_tables: bool = False
    local_link_cache: bool = False


def _iso_to_epoch(ts: str) -> int:
    y = int(ts[0:4])
    mo = int(ts[5:7])
    d = int(ts[8:10])
    h = int(ts[11:13])
    mi = int(ts[14:16])
    s = int(ts[17:19])
    return calendar.timegm((y, mo, d, h, mi, s, 0, 0, 0))


def _epoch_to_iso(sec: int) -> str:
    dt = datetime.datetime.fromtimestamp(sec, tz=datetime.timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _encode_zigzag_varint(vals: list[int]) -> bytes:
    out = bytearray()
    for v in vals:
        z = (v << 1) ^ (v >> 63) if v < 0 else (v << 1)
        while z >= 0x80:
            out.append((z & 0x7F) | 0x80)
            z >>= 7
        out.append(z)
    return bytes(out)


def _decode_zigzag_varint(buf: bytes, count: int) -> list[int]:
    vals: list[int] = []
    pos = 0
    for _ in range(count):
        shift = 0
        z = 0
        while True:
            b = buf[pos]
            pos += 1
            z |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        v = (z >> 1) ^ -(z & 1)
        vals.append(v)
    return vals


def _fit_integer_spline(rids: list[int], ts_epochs: list[int], n_knots: int = 32) -> tuple[list[int], list[int]]:
    n = len(rids)
    if n <= 1:
        return list(rids), list(ts_epochs)
    pairs = sorted(zip(rids, ts_epochs))
    k = min(n_knots, n)
    knot_r: list[int] = []
    knot_t: list[int] = []
    for i in range(k):
        idx = int(round(i * (n - 1) / (k - 1)))
        r, t = pairs[idx]
        if not knot_r or r > knot_r[-1]:
            knot_r.append(r)
            knot_t.append(t)
    return knot_r, knot_t


def _predict_spline(rid: int, knot_r: list[int], knot_t: list[int]) -> int:
    k = len(knot_r)
    if k == 0:
        return 0
    if k == 1 or rid <= knot_r[0]:
        return knot_t[0]
    if rid >= knot_r[-1]:
        return knot_t[-1]
    idx = bisect.bisect_right(knot_r, rid) - 1
    r0, r1 = knot_r[idx], knot_r[idx + 1]
    t0, t1 = knot_t[idx], knot_t[idx + 1]
    dr = r1 - r0
    if dr <= 0:
        return t0
    return t0 + ((rid - r0) * (t1 - t0)) // dr


_PAGE_RE = re.compile(
    r"  <page>\n"
    r"    <title>(?P<title>[^\n]*)</title>\n"
    r"    <id>(?P<pid>\d+)</id>\n"
    r"(?P<restrictions>(?:    <restrictions>[^\n]*</restrictions>\n)?)"
    r"    <revision>\n"
    r"      <id>(?P<rid>\d+)</id>\n"
    r"      <timestamp>(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)</timestamp>\n"
    r"      <contributor>\n"
    r"(?P<contrib>(?:        <username>[^\n]*</username>\n        <id>\d+</id>\n|        <ip>[^\n]*</ip>\n))"
    r"      </contributor>\n"
    r"(?P<minor>(?:      <minor />\n)?)"
    r"(?P<comment>(?:      <comment>.*?</comment>\n)?)"
    r"      <text(?P<text_attr>[^>]*)>(?P<body>.*?)</text>\n"
    r"    </revision>\n"
    r"  </page>\n",
    flags=re.S,
)

_CONTRIB_USER_RE = re.compile(
    r"        <username>(?P<u>[^\n]*)</username>\n        <id>(?P<uid>\d+)</id>\n"
)
_CONTRIB_IP_RE = re.compile(r"        <ip>(?P<ip>[^\n]*)</ip>\n")
_COMMENT_RE = re.compile(r"      <comment>(?P<c>.*?)</comment>\n", flags=re.S)
_PIPED_LINK_RE = re.compile(r"\[\[([^\[\]\|\n]+)\|([^\[\]\|\n]+)\]\]")
_SIMPLE_LINK_RE = re.compile(r"\[\[([^\[\]\|\n\x10-\x1f]{6,80})\]\]")
_SIMPLE_LINK_OR_REF_RE = re.compile(r"\[\[([^\[\]\|\n\x10-\x1f]{6,80})\]\]|\x10([\x20-\x3f])")
_INTERWIKI_LINE_RE = re.compile(r"^\[\[([a-z]{2,3}(?:-[a-z]+)?):([^\[\]\n]+)\]\]$")
_CAT_LINE_RE = re.compile(r"^\[\[Category:([^\[\]\n]+)\]\]$")
_URL_RE = re.compile(r"https?://[^\s\]\|<>\"'\x00-\x1f]+")
_TABLE_RE = re.compile(r"\{\|(?:(?!\{\|).){20,}?\|\}", flags=re.S)
_TEMPLATE_RE = re.compile(r"\{\{[^{}\x10-\x1f]{12,}\}\}")


def _escape_sentinels(s: str) -> str:
    return _SENTINEL_RE.sub(lambda m: _ESC_ENCODE_MAP[m.group(0)], s)


def _unescape_sentinels(s: str) -> str:
    return _UNESC_RE.sub(lambda m: _ESC_DECODE_MAP[m.group(1)], s)


def _fold_piped_links_raw(body: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        lhs, rhs = m.group(1), m.group(2)
        if not lhs or not rhs:
            return m.group(0)
        if lhs[0].isupper() and (lhs[0].lower() + lhs[1:]) == rhs:
            return TOK_CASE_PIPE + lhs + TOK_END
        if lhs.endswith(")") and " (" in lhs and lhs.rsplit(" (", 1)[0] == rhs:
            return TOK_PAREN_PIPE + lhs + TOK_END
        if ", " in lhs and lhs.split(", ", 1)[0] == rhs:
            return TOK_COMMA_PIPE + lhs + TOK_END
        if len(lhs) >= 3 and rhs.startswith(lhs) and len(rhs) > len(lhs):
            return TOK_SUFFIX_PIPE + lhs + TOK_SEP + rhs[len(lhs) :] + TOK_END
        if len(lhs) >= 3 and lhs[0].isupper():
            lhs_lo = lhs[0].lower() + lhs[1:]
            if rhs.startswith(lhs_lo) and len(rhs) > len(lhs_lo):
                return TOK_LO_SUFFIX_PIPE + lhs + TOK_SEP + rhs[len(lhs_lo) :] + TOK_END
        return m.group(0)

    return _PIPED_LINK_RE.sub(_repl, body)


def _unfold_piped_links_raw(body: str) -> str:
    body = re.sub(
        re.escape(TOK_CASE_PIPE) + r"([^\x1f]+)" + re.escape(TOK_END),
        lambda m: f"[[{m.group(1)}|{m.group(1)[0].lower()}{m.group(1)[1:]}]]",
        body,
    )
    body = re.sub(
        re.escape(TOK_PAREN_PIPE) + r"([^\x1f]+)" + re.escape(TOK_END),
        lambda m: f"[[{m.group(1)}|{m.group(1).rsplit(' (', 1)[0]}]]",
        body,
    )
    body = re.sub(
        re.escape(TOK_COMMA_PIPE) + r"([^\x1f]+)" + re.escape(TOK_END),
        lambda m: f"[[{m.group(1)}|{m.group(1).split(', ', 1)[0]}]]",
        body,
    )
    body = re.sub(
        re.escape(TOK_SUFFIX_PIPE) + r"([^\x17\x1f]+)" + re.escape(TOK_SEP) + r"([^\x1f]+)" + re.escape(TOK_END),
        lambda m: f"[[{m.group(1)}|{m.group(1)}{m.group(2)}]]",
        body,
    )
    body = re.sub(
        re.escape(TOK_LO_SUFFIX_PIPE) + r"([^\x17\x1f]+)" + re.escape(TOK_SEP) + r"([^\x1f]+)" + re.escape(TOK_END),
        lambda m: f"[[{m.group(1)}|{m.group(1)[0].lower()}{m.group(1)[1:]}{m.group(2)}]]",
        body,
    )
    return body


def _derive_short_title(title: str) -> str | None:
    """Derive a deterministic short/base/surname string from <title> (0 bytes stored)."""
    cand: str | None = None
    if title.endswith(")") and " (" in title:
        cand = title.rsplit(" (", 1)[0]
    elif ", " in title:
        cand = title.split(", ", 1)[0]
    elif " " in title:
        last = title.rsplit(" ", 1)[1]
        if len(last) >= 5 and last.isalpha() and last[0].isupper():
            cand = last
    if cand and len(cand) >= 5 and cand != title and not _SENTINEL_RE.search(cand):
        return cand
    return None


def _apply_self_title(body: str, title: str, use_short: bool) -> str:
    if len(title) >= 5 and not _SENTINEL_RE.search(title):
        body = body.replace(title, TOK_SELF_TITLE)
        if title[0].isupper():
            t_lo = title[0].lower() + title[1:]
            if t_lo != title:
                body = body.replace(t_lo, TOK_SELF_TITLE_LO)
    if use_short:
        short = _derive_short_title(title)
        if short is not None:
            body = body.replace(short, TOK_SHORT_TITLE)
    return body


def _restore_self_title(body: str, title: str, use_short: bool) -> str:
    if use_short:
        short = _derive_short_title(title)
        if short is not None:
            body = body.replace(TOK_SHORT_TITLE, short)
    if len(title) >= 5 and not _SENTINEL_RE.search(title):
        if title[0].isupper():
            t_lo = title[0].lower() + title[1:]
            if t_lo != title:
                body = body.replace(TOK_SELF_TITLE_LO, t_lo)
        body = body.replace(TOK_SELF_TITLE, title)
    return body


def _apply_local_link_cache(body: str, capacity: int = 32) -> str:
    """Replace repeated [[Target]] inside an article with 2-byte MTF refs."""
    mtf: list[str] = []

    def _repl(m: re.Match[str]) -> str:
        tgt = m.group(1)
        try:
            idx = mtf.index(tgt)
            if idx > 0:
                mtf.pop(idx)
                mtf.insert(0, tgt)
            return TOK_LINK_REF + chr(32 + idx)
        except ValueError:
            mtf.insert(0, tgt)
            if len(mtf) > capacity:
                mtf.pop()
            return m.group(0)

    return _SIMPLE_LINK_RE.sub(_repl, body)


def _restore_local_link_cache(body: str, capacity: int = 32) -> str:
    """Exact inverse of _apply_local_link_cache."""
    mtf: list[str] = []

    def _repl(m: re.Match[str]) -> str:
        tgt = m.group(1)
        if tgt is not None:
            mtf.insert(0, tgt)
            if len(mtf) > capacity:
                mtf.pop()
            return m.group(0)
        slot = ord(m.group(2)) - 32
        val = mtf[slot]
        if slot > 0:
            mtf.pop(slot)
            mtf.insert(0, val)
        return f"[[{val}]]"

    return _SIMPLE_LINK_OR_REF_RE.sub(_repl, body)


def _extract_tail_block(body: str, title: str) -> tuple[str, str, list[str], list[str]]:
    lines = body.split("\n")
    idx = len(lines) - 1
    ops_rev: list[str] = []
    cats_rev: list[str] = []
    iws_rev: list[str] = []

    while idx >= 0:
        ln = lines[idx]
        if ln == "":
            ops_rev.append("B")
            idx -= 1
            continue
        m_iw = _INTERWIKI_LINE_RE.match(ln)
        if m_iw:
            lang, target = m_iw.group(1), m_iw.group(2)
            if target == title and "@" not in title:
                iws_rev.append(f"{lang}:@")
            elif target.startswith(title) and len(title) >= 4 and "\x01" not in target:
                iws_rev.append(f"{lang}:\x01{target[len(title):]}")
            else:
                iws_rev.append(f"{lang}:{target}")
            ops_rev.append("I")
            idx -= 1
            continue
        m_cat = _CAT_LINE_RE.match(ln)
        if m_cat:
            cats_rev.append(m_cat.group(1))
            ops_rev.append("C")
            idx -= 1
            continue
        break

    if not cats_rev and not iws_rev:
        return body, "", [], []

    while ops_rev and ops_rev[-1] == "B":
        ops_rev.pop()
        idx += 1

    new_body = "\n".join(lines[: idx + 1])
    ops_rev.reverse()
    cats_rev.reverse()
    iws_rev.reverse()
    return new_body, "".join(ops_rev), cats_rev, iws_rev


def _restore_tail_block(body: str, title: str, tail_ops: str, cats: list[str], iws: list[str]) -> str:
    if not tail_ops:
        return body
    extra: list[str] = []
    ci = ii = 0
    for op in tail_ops:
        if op == "B":
            extra.append("")
        elif op == "C":
            extra.append(f"[[Category:{cats[ci]}]]")
            ci += 1
        elif op == "I":
            lang, rest = iws[ii].split(":", 1)
            ii += 1
            if rest == "@":
                target = title
            elif rest.startswith("\x01"):
                target = title + rest[1:]
            else:
                target = rest
            extra.append(f"[[{lang}:{target}]]")
    if body == "" and len(extra) > 0:
        return "\n".join(extra)
    return body + "\n" + "\n".join(extra)


def _split_url(url: str) -> tuple[str, str]:
    idx = url.find("://")
    if idx < 0:
        return url, ""
    slash = url.find("/", idx + 3)
    if slash < 0:
        return url, ""
    return url[:slash], url[slash:]


def encode_layer1(raw_bytes: bytes, cfg: Layer1Config) -> dict[str, bytes]:
    """Decompose raw Wikipedia XML into typed lossless streams."""
    text = raw_bytes.decode("utf-8", errors="surrogateescape")

    raw_chunks: list[str] = []
    chunk_positions: list[int] = []

    titles: list[str] = []
    pids: list[int] = []
    rids: list[int] = []
    ts_epochs: list[int] = []
    restrictions_list: list[str] = []
    contrib_flags: list[int] = []
    usernames: list[str] = []
    explicit_uids: list[int] = []
    ips: list[str] = []
    minor_flags: list[int] = []
    has_comment_flags: list[int] = []
    comments: list[str] = []
    text_attrs: list[str] = []
    is_redirect_flags: list[int] = []
    redirect_bodies: list[str] = []
    bodies: list[str] = []
    tail_ops_list: list[str] = []
    tail_had_empty_body: list[int] = []
    all_cats: list[str] = []
    all_iws: list[str] = []
    url_domains: list[str] = []
    url_paths: list[str] = []
    tables_list: list[str] = []
    templates_list: list[str] = []

    known_user_id: dict[str, int] = {}
    last_end = 0
    page_idx = 0

    need_sentinels = (
        cfg.fold_piped_links
        or cfg.self_title_backref
        or cfg.short_title_backref
        or cfg.extract_urls
        or cfg.extract_templates_tables
        or cfg.local_link_cache
    )

    for m in _PAGE_RE.finditer(text):
        if m.start() > last_end:
            chunk_positions.append(page_idx)
            raw_chunks.append(text[last_end : m.start()])
        last_end = m.end()

        title = m.group("title")
        titles.append(title)
        pids.append(int(m.group("pid")))
        rids.append(int(m.group("rid")))
        ts_epochs.append(_iso_to_epoch(m.group("ts")))
        restrictions_list.append(m.group("restrictions"))

        cblock = m.group("contrib")
        mu = _CONTRIB_USER_RE.fullmatch(cblock)
        if mu:
            u = mu.group("u")
            uid = int(mu.group("uid"))
            usernames.append(u)
            if cfg.bijective_user_id and known_user_id.get(u) == uid:
                contrib_flags.append(1)
            else:
                contrib_flags.append(0)
                explicit_uids.append(uid)
                known_user_id[u] = uid
        else:
            mip = _CONTRIB_IP_RE.fullmatch(cblock)
            assert mip is not None
            contrib_flags.append(2)
            ips.append(mip.group("ip"))

        minor_flags.append(1 if m.group("minor") else 0)
        c_raw = m.group("comment")
        if c_raw:
            mc = _COMMENT_RE.fullmatch(c_raw)
            assert mc is not None
            has_comment_flags.append(1)
            comments.append(mc.group("c"))
        else:
            has_comment_flags.append(0)

        text_attrs.append(m.group("text_attr"))

        body = m.group("body")
        if cfg.extract_tail_cats_iw:
            orig_had_leading_nl = False
            new_body, ops, cats, iws = _extract_tail_block(body, title)
            if ops and new_body == "" and body.startswith("\n"):
                orig_had_leading_nl = True
            body = new_body
            tail_ops_list.append(ops)
            tail_had_empty_body.append(1 if orig_had_leading_nl else 0)
            all_cats.extend(cats)
            all_iws.extend(iws)
        else:
            tail_ops_list.append("")
            tail_had_empty_body.append(0)

        is_redir = cfg.separate_redirects and body.lstrip().lower().startswith("#redirect")
        if is_redir:
            is_redirect_flags.append(1)
            redirect_bodies.append(body)
        else:
            is_redirect_flags.append(0)
            if need_sentinels:
                body = _escape_sentinels(body)
            if cfg.extract_templates_tables:
                def _tbl_sub(tm: re.Match[str]) -> str:
                    tables_list.append(tm.group(0))
                    return TOK_TABLE
                body = _TABLE_RE.sub(_tbl_sub, body)

                def _tmpl_sub(tm: re.Match[str]) -> str:
                    templates_list.append(tm.group(0))
                    return TOK_TEMPLATE
                body = _TEMPLATE_RE.sub(_tmpl_sub, body)
            if cfg.extract_urls:
                def _url_sub(um: re.Match[str]) -> str:
                    dom, path = _split_url(um.group(0))
                    url_domains.append(dom)
                    url_paths.append(path)
                    return TOK_URL
                body = _URL_RE.sub(_url_sub, body)
            if cfg.fold_piped_links:
                body = _fold_piped_links_raw(body)
            if cfg.local_link_cache:
                body = _apply_local_link_cache(body)
            if cfg.self_title_backref or cfg.short_title_backref:
                body = _apply_self_title(body, title, use_short=cfg.short_title_backref)
            bodies.append(body)

        page_idx += 1

    if last_end < len(text):
        chunk_positions.append(page_idx)
        raw_chunks.append(text[last_end:])

    n_pages = page_idx
    pid_deltas = [pids[0]] + [pids[i] - pids[i - 1] for i in range(1, n_pages)] if n_pages else []
    rid_deltas = [rids[0]] + [rids[i] - rids[i - 1] for i in range(1, n_pages)] if n_pages else []

    if cfg.predict_timestamp_spline and n_pages > 1:
        knot_r, knot_t = _fit_integer_spline(rids, ts_epochs, n_knots=32)
        ts_residuals = [t - _predict_spline(r, knot_r, knot_t) for r, t in zip(rids, ts_epochs)]
    else:
        knot_r, knot_t = [], []
        ts_residuals = [ts_epochs[0]] + [ts_epochs[i] - ts_epochs[i - 1] for i in range(1, n_pages)] if n_pages else []

    header = struct.pack(
        "<IIIIIII",
        n_pages,
        len(raw_chunks),
        len(explicit_uids),
        len(knot_r),
        len(url_domains),
        len(tables_list),
        len(templates_list),
    )
    streams: dict[str, bytes] = {
        "header": header,
        "knot_r": _encode_zigzag_varint(knot_r),
        "knot_t": _encode_zigzag_varint(knot_t),
        "chunk_pos": _encode_zigzag_varint(chunk_positions),
        "raw_chunks": "\x00".join(raw_chunks).encode("utf-8", errors="surrogateescape"),
        "titles": "\n".join(titles).encode("utf-8", errors="surrogateescape"),
        "pids": _encode_zigzag_varint(pid_deltas),
        "rids": _encode_zigzag_varint(rid_deltas),
        "ts_res": _encode_zigzag_varint(ts_residuals),
        "restrictions": "\x00".join(restrictions_list).encode("utf-8", errors="surrogateescape"),
        "contrib_flags": bytes(contrib_flags),
        "usernames": "\n".join(usernames).encode("utf-8", errors="surrogateescape"),
        "explicit_uids": _encode_zigzag_varint(explicit_uids),
        "ips": "\n".join(ips).encode("utf-8", errors="surrogateescape"),
        "minor_flags": bytes(minor_flags),
        "has_comment": bytes(has_comment_flags),
        "comments": "\x00".join(comments).encode("utf-8", errors="surrogateescape"),
        "text_attrs": "\x00".join(text_attrs).encode("utf-8", errors="surrogateescape"),
        "is_redirect": bytes(is_redirect_flags),
        "redirect_bodies": "\x00".join(redirect_bodies).encode("utf-8", errors="surrogateescape"),
        "tail_ops": "\n".join(tail_ops_list).encode("ascii"),
        "tail_lead_nl": bytes(tail_had_empty_body),
        "cats": "\n".join(all_cats).encode("utf-8", errors="surrogateescape"),
        "iws": "\n".join(all_iws).encode("utf-8", errors="surrogateescape"),
        "url_domains": "\n".join(url_domains).encode("utf-8", errors="surrogateescape"),
        "url_paths": "\n".join(url_paths).encode("utf-8", errors="surrogateescape"),
        "tables": "\x00".join(tables_list).encode("utf-8", errors="surrogateescape"),
        "templates": "\x00".join(templates_list).encode("utf-8", errors="surrogateescape"),
        "bodies": "\x00".join(bodies).encode("utf-8", errors="surrogateescape"),
    }
    return streams


def decode_layer1(streams: dict[str, bytes], cfg: Layer1Config) -> bytes:
    """Exact bit-for-bit inverse of encode_layer1."""
    n_pages, n_chunks, n_explicit_uids, n_knots, n_urls, n_tables, n_templates = struct.unpack(
        "<IIIIIII", streams["header"]
    )
    knot_r = _decode_zigzag_varint(streams["knot_r"], n_knots)
    knot_t = _decode_zigzag_varint(streams["knot_t"], n_knots)
    chunk_positions = _decode_zigzag_varint(streams["chunk_pos"], n_chunks)
    raw_chunks = streams["raw_chunks"].decode("utf-8", errors="surrogateescape").split("\x00") if n_chunks else []

    titles = streams["titles"].decode("utf-8", errors="surrogateescape").split("\n") if n_pages else []
    pid_deltas = _decode_zigzag_varint(streams["pids"], n_pages)
    rid_deltas = _decode_zigzag_varint(streams["rids"], n_pages)
    ts_residuals = _decode_zigzag_varint(streams["ts_res"], n_pages)
    restrictions_list = streams["restrictions"].decode("utf-8", errors="surrogateescape").split("\x00") if n_pages else []
    contrib_flags = list(streams["contrib_flags"])
    usernames = streams["usernames"].decode("utf-8", errors="surrogateescape").split("\n") if streams["usernames"] else []
    explicit_uids = _decode_zigzag_varint(streams["explicit_uids"], n_explicit_uids)
    ips = streams["ips"].decode("utf-8", errors="surrogateescape").split("\n") if streams["ips"] else []
    minor_flags = list(streams["minor_flags"])
    has_comment_flags = list(streams["has_comment"])
    comments = streams["comments"].decode("utf-8", errors="surrogateescape").split("\x00") if any(has_comment_flags) else []
    text_attrs = streams["text_attrs"].decode("utf-8", errors="surrogateescape").split("\x00") if n_pages else []
    is_redirect_flags = list(streams["is_redirect"])
    redirect_bodies = streams["redirect_bodies"].decode("utf-8", errors="surrogateescape").split("\x00") if any(is_redirect_flags) else []
    tail_ops_list = streams["tail_ops"].decode("ascii").split("\n") if n_pages else []
    tail_lead_nl = list(streams["tail_lead_nl"])
    all_cats = streams["cats"].decode("utf-8", errors="surrogateescape").split("\n") if streams["cats"] else []
    all_iws = streams["iws"].decode("utf-8", errors="surrogateescape").split("\n") if streams["iws"] else []
    url_domains = streams["url_domains"].decode("utf-8", errors="surrogateescape").split("\n") if n_urls else []
    url_paths = streams["url_paths"].decode("utf-8", errors="surrogateescape").split("\n") if n_urls else []
    tables_list = streams["tables"].decode("utf-8", errors="surrogateescape").split("\x00") if n_tables else []
    templates_list = streams["templates"].decode("utf-8", errors="surrogateescape").split("\x00") if n_templates else []
    bodies = streams["bodies"].decode("utf-8", errors="surrogateescape").split("\x00") if any(f == 0 for f in is_redirect_flags) else []

    pids: list[int] = []
    rids: list[int] = []
    ts_epochs: list[int] = []
    acc_p = acc_r = acc_t = 0
    for i in range(n_pages):
        acc_p += pid_deltas[i]
        acc_r += rid_deltas[i]
        pids.append(acc_p)
        rids.append(acc_r)
        if cfg.predict_timestamp_spline and n_pages > 1:
            ts_epochs.append(_predict_spline(acc_r, knot_r, knot_t) + ts_residuals[i])
        else:
            acc_t += ts_residuals[i]
            ts_epochs.append(acc_t)

    chunk_map: dict[int, list[str]] = {}
    for pos, ch in zip(chunk_positions, raw_chunks):
        chunk_map.setdefault(pos, []).append(ch)

    out_parts: list[str] = []
    u_ptr = uid_ptr = ip_ptr = c_ptr = r_ptr = b_ptr = cat_ptr = iw_ptr = url_ptr = tbl_ptr = tmpl_ptr = 0
    known_user_id: dict[str, int] = {}
    need_sentinels = (
        cfg.fold_piped_links
        or cfg.self_title_backref
        or cfg.short_title_backref
        or cfg.extract_urls
        or cfg.extract_templates_tables
        or cfg.local_link_cache
    )

    for i in range(n_pages):
        if i in chunk_map:
            out_parts.extend(chunk_map[i])

        title = titles[i]
        cflag = contrib_flags[i]
        if cflag in (0, 1):
            u = usernames[u_ptr]
            u_ptr += 1
            if cflag == 0:
                uid = explicit_uids[uid_ptr]
                uid_ptr += 1
                known_user_id[u] = uid
            else:
                uid = known_user_id[u]
            contrib_xml = f"        <username>{u}</username>\n        <id>{uid}</id>\n"
        else:
            ip = ips[ip_ptr]
            ip_ptr += 1
            contrib_xml = f"        <ip>{ip}</ip>\n"

        minor_xml = "      <minor />\n" if minor_flags[i] else ""
        if has_comment_flags[i]:
            comment_xml = f"      <comment>{comments[c_ptr]}</comment>\n"
            c_ptr += 1
        else:
            comment_xml = ""

        if is_redirect_flags[i]:
            body = redirect_bodies[r_ptr]
            r_ptr += 1
        else:
            body = bodies[b_ptr]
            b_ptr += 1
            if cfg.self_title_backref or cfg.short_title_backref:
                body = _restore_self_title(body, title, use_short=cfg.short_title_backref)
            if cfg.local_link_cache:
                body = _restore_local_link_cache(body)
            if cfg.fold_piped_links:
                body = _unfold_piped_links_raw(body)
            if cfg.extract_urls and TOK_URL in body:
                parts = body.split(TOK_URL)
                rebuilt = [parts[0]]
                for p in parts[1:]:
                    rebuilt.append(url_domains[url_ptr] + url_paths[url_ptr])
                    url_ptr += 1
                    rebuilt.append(p)
                body = "".join(rebuilt)
            if cfg.extract_templates_tables:
                if TOK_TEMPLATE in body:
                    parts = body.split(TOK_TEMPLATE)
                    rebuilt = [parts[0]]
                    for p in parts[1:]:
                        rebuilt.append(templates_list[tmpl_ptr])
                        tmpl_ptr += 1
                        rebuilt.append(p)
                    body = "".join(rebuilt)
                if TOK_TABLE in body:
                    parts = body.split(TOK_TABLE)
                    rebuilt = [parts[0]]
                    for p in parts[1:]:
                        rebuilt.append(tables_list[tbl_ptr])
                        tbl_ptr += 1
                        rebuilt.append(p)
                    body = "".join(rebuilt)
            if need_sentinels:
                body = _unescape_sentinels(body)

        ops = tail_ops_list[i]
        if ops:
            n_cat = ops.count("C")
            n_iw = ops.count("I")
            cats = all_cats[cat_ptr : cat_ptr + n_cat]
            cat_ptr += n_cat
            iws = all_iws[iw_ptr : iw_ptr + n_iw]
            iw_ptr += n_iw
            if tail_lead_nl[i]:
                body = "\n" + _restore_tail_block("", title, ops, cats, iws)
            else:
                body = _restore_tail_block(body, title, ops, cats, iws)

        page_xml = (
            f"  <page>\n"
            f"    <title>{title}</title>\n"
            f"    <id>{pids[i]}</id>\n"
            f"{restrictions_list[i]}"
            f"    <revision>\n"
            f"      <id>{rids[i]}</id>\n"
            f"      <timestamp>{_epoch_to_iso(ts_epochs[i])}</timestamp>\n"
            f"      <contributor>\n"
            f"{contrib_xml}"
            f"      </contributor>\n"
            f"{minor_xml}"
            f"{comment_xml}"
            f"      <text{text_attrs[i]}>{body}</text>\n"
            f"    </revision>\n"
            f"  </page>\n"
        )
        out_parts.append(page_xml)

    if n_pages in chunk_map:
        out_parts.extend(chunk_map[n_pages])

    return "".join(out_parts).encode("utf-8", errors="surrogateescape")


def benchmark_v3(max_bytes: int = 25_000_000) -> None:
    raw = Path("data/enwik8").read_bytes()[:max_bytes]
    print(f"Benchmarking Layer 1 v3 on first {len(raw):,} bytes ({len(raw)/1e6:.1f} MB) of enwik8...\n", flush=True)

    base_lzma = 6_674_012  # verified identical Raw XML -> LZMA-6 on first 25MB of enwik8
    v4_lzma = 6_535_248    # verified V4_full result on same 25MB slice
    print(f"[Ref Baseline] Raw XML -> LZMA-6:      {base_lzma:>10,} B (2.1357 bpb)", flush=True)
    print(f"[Ref V4_full ] Layer 1 v2 -> LZMA-6:   {v4_lzma:>10,} B (2.0913 bpb) | -2.08% vs raw\n", flush=True)

    variants = [
        ("V5_v2+short_title", Layer1Config(True, True, True, True, True, True, True, True, True, False, False)),
        ("V6_v2+templates_tables", Layer1Config(True, True, True, True, True, True, True, True, False, True, False)),
        ("V7_v2+local_link_cache", Layer1Config(True, True, True, True, True, True, True, True, False, False, True)),
        ("V8_v3_all_combined", Layer1Config(True, True, True, True, True, True, True, True, True, True, True)),
    ]

    t0 = time.time()
    for idx, (name, cfg) in enumerate(variants, start=1):
        t1 = time.time()
        print(f"[{idx}/{len(variants)}] Running {name} (encode + bit-exact verify + LZMA-6)...", flush=True)
        streams = encode_layer1(raw, cfg)
        reconstructed = decode_layer1(streams, cfg)
        assert reconstructed == raw, f"BIT-EXACT VERIFICATION FAILED for {name}!"

        bd = {k: (len(v), len(lzma.compress(v, preset=6)) if v else 0) for k, v in streams.items()}
        tot = sum(c for _, c in bd.values())
        delta_raw = tot - base_lzma
        pct_raw = (delta_raw / base_lzma) * 100.0
        delta_v4 = tot - v4_lzma
        elapsed_total = time.time() - t0
        eta = (elapsed_total / idx) * (len(variants) - idx)
        print(
            f"  -> {tot:>10,} B ({tot/len(raw)*8:.4f} bpb) | vs raw: {delta_raw:+,} B ({pct_raw:+.2f}%) | "
            f"vs V4: {delta_v4:+,} B [{time.time()-t1:.1f}s | ETA ~{eta:.0f}s]",
            flush=True,
        )
        if name == "V8_v3_all_combined":
            print("\n  Top streams in V8 (raw -> compressed):", flush=True)
            for k, (rv, cv) in sorted(bd.items(), key=lambda x: -x[1][1])[:14]:
                print(f"    {k:16s}: {rv:>10,} B -> {cv:>9,} B", flush=True)


if __name__ == "__main__":
    benchmark_v3(max_bytes=25_000_000)
