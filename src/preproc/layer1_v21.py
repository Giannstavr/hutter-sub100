"""Layer 1 V21: Unified LM-Native Preprocessor (Zero Destructive Text/Num/URL Side-Stream Splits).

Eliminates the 12.24 MB of mutual-information-destroying side-stream splits from V20
(titles, redirect_bodies, cats, iw_targets, iw_langs, tail_ops, url_domains, url_paths,
nums_*, comments, usernames) by folding ALL natural-language, URL, title, redirect,
category, interwiki, and numeric content into ONE unified TSP-ordered `bodies` stream,
while retaining ONLY the ~3.0-3.4 MB of genuine non-linguistic structural metadata
(XML IDs, timestamps, TSP permutation, IPs, US Census Rambot, Taxobox, Succession).

Key design properties (100% bit-exact reversible):
  1. Unified Article Framing: every redirect and TSP-ordered article in `bodies` is
     framed as `\\x11<title>\\x12<body>` (separated by `\\x00`).
     - Eliminates `titles` (1.05 MB) and `redirect_bodies` (0.31 MB) side streams.
     - Gives BOTH the Neural LM and `B12v5` (`GrammarMatchEngine` + Title Contexts)
       instant title -> body, title -> category, title -> interwiki, and
       redirect_title -> redirect_target conditioning!
  2. Inline Numbers (`inline_nums=True`): keeps all multi-digit numbers in sentence
     context (eliminates 3.70 MB of high-entropy blind `nums_*` streams!).
  3. Inline URLs (`inline_urls=True`): keeps full `domain + path` inline in article
     prose (eliminates 3.21 MB of blind `url_domains`/`url_paths` streams!), while
     still folding repeated protocol prefixes (`http://www.`, `http://`, `https://`)
     and `[[Category:` into compact 2-byte inline markup tokens.
  4. Inline Categories & Interwikis (`inline_cats_iw=True`): keeps categories and
     interwikis at the end of their own article (eliminates 2.46 MB of blind `cats`/
     `iw_targets`/`iw_langs`/`tail_ops`), while still extracting categories read-only
     to preserve full-strength Semantic TSP article ordering AND automatically applying
     `\\x18` self-title backreferences inside `[[fr:Title]]` and `[[Category:...|Title]]`!
  5. Unified Contributor + Comment Prefix (`inline_comments_users=True`): moves
     `usernames` (0.29 MB) and per-contributor deduplicated `comments` (0.87 MB) into
     the head of the unified stream so PPMd, B12v5, and the LM model them jointly.
  6. Clean Dictionary Ablation (`dict_mode`: `"40k"` | `"8k"` | `"none"`):
     - `"40k"`: 80 1B + 8,128 2B + up to 40k 3B alpha-sorted MDL dict (V20 default)
     - `"8k"`:  80 1B + 8,128 2B ONLY (zero opaque 3-byte codes!)
     - `"none"`: zero word dictionary (100% clean P3 English + wiki markup)
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass

from .brick_b1_bot_templates import BrickB1BotExtractor
from .brick_v20a_taxo_succ import decode_v20a_taxo_succ, encode_v20a_taxo_succ
from .layer1_algorithmic import decode_predictive_case, encode_predictive_case
from .layer1_reorder import compute_semantic_order
from .layer1_transform import (
    Layer1Config,
    _decode_zigzag_varint,
    _encode_zigzag_varint,
    _escape_sentinels,
    _unescape_sentinels,
    decode_layer1,
    encode_layer1,
)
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
    decode_v18_mdl_dict,
    decode_v18_nums,
    encode_v18_mdl_dict,
    encode_v18_nums,
)
from .layer1_v19 import (
    _MARKUP_TOKENS as _V19_MARKUP_TOKENS,
    decode_v19_boilerplate,
    decode_v19_mtf_lines,
    decode_v19_nums_oth_u16,
    decode_v19_url_domains,
    encode_v19_boilerplate,
    encode_v19_mtf_lines,
    encode_v19_nums_oth_u16,
    encode_v19_url_domains,
)
from .layer1_v5 import (
    V5_DATE,
    V5_M_BOLD,
    V5_M_CLOSE_LINK,
    V5_M_ITALIC,
    V5_M_OPEN_LINK,
    V5_YEAR,
    _DATE_RE,
    _MONTH_TO_IDX,
    _MONTHS,
    _V5_DEC_MAP,
    _V5_ENC_MAP,
    _V5_SENT_RE,
    _V5_UNESC_RE,
    _YEAR_RE,
    _fold_lcp_suffix_pipes,
    _unfold_lcp_suffix_pipes,
)

# Read-only category extractor so TSP keeps 100% category signal even when cats stay inline!
_CAT_READONLY_RE = re.compile(r"\[\[Category:([^\]\n]+)\]\]")

_V20A_KEYS = (
    "b1_taxo_meta",
    "b1_taxo_n",
    "b1_taxo_kid",
    "b1_taxo_kraw",
    "b1_taxo_fl",
    "b1_taxo_val",
    "b1_succ_meta",
    "b1_succ_n",
    "b1_succ_kid",
    "b1_succ_kraw",
    "b1_succ_fl",
    "b1_succ_val",
)

# Extended inline markup tokens for V21: V19 tokens + inline URL protocols + Category prefix!
_V21_EXTRA_MARKUP: tuple[bytes, ...] = (
    b"http://www.",
    b"http://",
    b"https://www.",
    b"https://",
    b"\x0bcategory:",
    b"category:",
    b"wikipedia:",
    b"template:",
    b"image:",
    b"#redirect \x0b",
    b".html",
    b".htm",
    b".org/",
    b".com/",
    b".edu/",
    b".gov/",
    b".net/",
    b".co.uk/",
)
_V21_MARKUP_TOKENS: tuple[bytes, ...] = _V19_MARKUP_TOKENS + _V21_EXTRA_MARKUP
assert len(_V21_MARKUP_TOKENS) <= 200
_V21_MK_CODES: tuple[bytes, ...] = tuple(bytes([0x1B, 0x20 + i]) for i in range(len(_V21_MARKUP_TOKENS)))


def encode_v21_xml_markup(bodies_p3: bytes) -> bytes:
    """Bit-exact V19 XML entity decoding + extended inline URL/Category/Wiki markup tokens."""
    s = (
        bodies_p3.replace(b"\x1a", b"\x1a0")
        .replace(b"\x1b", b"\x1a1")
        .replace(b'"', b"\x1a2")
        .replace(b"<", b"\x1a3")
        .replace(b">", b"\x1a4")
    )
    s = s.replace(b"&quot;", b'"').replace(b"&lt;", b"<").replace(b"&gt;", b">")
    for tok, code in zip(_V21_MARKUP_TOKENS, _V21_MK_CODES):
        s = s.replace(tok, code)
    return s


def decode_v21_xml_markup(data: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_v21_xml_markup."""
    s = data
    for tok, code in zip(reversed(_V21_MARKUP_TOKENS), reversed(_V21_MK_CODES)):
        s = s.replace(code, tok)
    s = s.replace(b">", b"&gt;").replace(b"<", b"&lt;").replace(b'"', b"&quot;")
    s = (
        s.replace(b"\x1a4", b">")
        .replace(b"\x1a3", b"<")
        .replace(b"\x1a2", b'"')
        .replace(b"\x1a1", b"\x1b")
        .replace(b"\x1a0", b"\x1a")
    )
    return s


def _v5_transform_bodies(bodies_b: bytes, lcp_suffix_pipes: bool = True) -> bytes:
    """Apply V5 body transforms (years/dates, LCP/suffix piped links, 1B wiki markup)."""
    bodies = bodies_b.decode("utf-8", errors="surrogateescape")
    bodies = _V5_SENT_RE.sub(lambda m: _V5_ENC_MAP[m.group(0)], bodies)
    bodies = _YEAR_RE.sub(lambda m: V5_YEAR + chr(33 + (int(m.group(1)) - 1920)), bodies)
    bodies = _DATE_RE.sub(
        lambda m: V5_DATE + chr(65 + _MONTH_TO_IDX[m.group(1)]) + chr(65 + int(m.group(2))),
        bodies,
    )
    if lcp_suffix_pipes:
        bodies = _fold_lcp_suffix_pipes(bodies)
    bodies = bodies.replace("'''", V5_M_BOLD).replace("''", V5_M_ITALIC)
    bodies = bodies.replace("[[", V5_M_OPEN_LINK).replace("]]", V5_M_CLOSE_LINK)
    return bodies.encode("utf-8", errors="surrogateescape")


def _v5_untransform_bodies(bodies_b: bytes, lcp_suffix_pipes: bool = True) -> bytes:
    """Exact bit-for-bit inverse of _v5_transform_bodies."""
    bodies = bodies_b.decode("utf-8", errors="surrogateescape")
    bodies = bodies.replace(V5_M_OPEN_LINK, "[[").replace(V5_M_CLOSE_LINK, "]]")
    bodies = bodies.replace(V5_M_BOLD, "'''").replace(V5_M_ITALIC, "''")
    if lcp_suffix_pipes:
        bodies = _unfold_lcp_suffix_pipes(bodies)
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
    bodies = _V5_UNESC_RE.sub(lambda m: _V5_DEC_MAP[m.group(1)], bodies)
    return bodies.encode("utf-8", errors="surrogateescape")


def _escape_meta_field(s: str) -> str:
    """Escape NUL, \\x11, \\x12, \\x1b cleanly so arbitrary UTF-8 strings embed safely inside \\x00/\\x11/\\x12."""
    # Reuse layer1_transform's sentinel escape (escapes 0x10..0x1F via 0x1B + A..O) + escape NUL via \x1bZ!
    return _escape_sentinels(s).replace("\x00", "\x1bZ")


def _unescape_meta_field(s: str) -> str:
    """Exact inverse of _escape_meta_field."""
    # Note: _unescape_sentinels only matches \x1b[A-O], so replacing \x1bZ AFTER unescaping is 100% collision-free
    # because original \x1b became \x1bA (so literal "\x1bZ" became "\x1bAZ", which unescapes back to "\x1bZ"!).
    # Wait: if we unescape \x1b[A-O] first, "\x1bAZ" -> "\x1bZ", which would collide with escaped NUL!
    # Therefore decode in a SINGLE regex pass so there is ZERO collision!
    def _dec(m: re.Match[str]) -> str:
        ch = m.group(1)
        if ch == "Z":
            return "\x00"
        return _unescape_sentinels(m.group(0))

    return re.sub(r"\x1b([A-OZ])", _dec, s)


@dataclass
class Layer1V21Config:
    # Structural bot extractors (keep US Census Rambot; keep Taxobox & Succession inline with articles!)
    enable_v20a_taxo_succ: bool = False
    enable_b1_bots: bool = True
    # Inline controls (all True = V21 unified LM-native stream!)
    inline_nums: bool = True
    inline_urls: bool = True
    inline_cats_iw: bool = True
    inline_titles_redirects: bool = True
    inline_comments_users: bool = True
    # Body rules
    enable_lcp_pipes: bool = True
    enable_xml_markup: bool = True
    enable_boilerplate: bool = True
    boilerplate_min_len: int = 32
    boilerplate_min_count: int = 8
    boilerplate_max_lines: int = 2048
    # Dictionary mode: "40k" (80 1B + 8k 2B + 40k 3B) | "64_16k_64k" (64 1B + 15.7k 2B + 64k 3B) | "8k" | "none"
    dict_mode: str = "40k"
    space_absorbed: bool = True
    max_3byte: int = 40_000
    min_3byte_gain: int = 10
    enable_frontcode_dict: bool = True
    # Metadata squeezes (rids left in zigzag-delta so side_stream_squeeze v2 can split & RID-sort ts_res!)
    enable_b4_rids: bool = False
    enable_b4_ip_pack: bool = True


def _make_base_l1_cfg(cfg: Layer1V21Config) -> Layer1Config:
    return Layer1Config(
        columnar_meta=True,
        predict_timestamp_spline=True,
        bijective_user_id=True,
        separate_redirects=True,
        extract_tail_cats_iw=not cfg.inline_cats_iw,
        fold_piped_links=True,
        self_title_backref=True,
        extract_urls=not cfg.inline_urls,
        short_title_backref=True,
        extract_templates_tables=False,
        local_link_cache=False,
    )


def encode_layer1_v21(
    raw_bytes: bytes,
    cfg: Layer1V21Config | None = None,
    verbose: bool = False,
) -> dict[str, bytes]:
    """Encode raw Wikipedia XML with V21 Unified LM-Native Preprocessor (100% bit-exact)."""
    cfg = cfg or Layer1V21Config()
    work = raw_bytes
    v20a_sides: dict[str, bytes] = {}
    b1_sides: dict[str, bytes] = {}

    # 1. V20-A (Taxobox + Succession) & B1+ (US Census Rambot + UT + Yearbox)
    if cfg.enable_v20a_taxo_succ:
        work, v20a_sides, _ = encode_v20a_taxo_succ(work)
    if cfg.enable_b1_bots:
        work, b1_sides, _ = BrickB1BotExtractor().encode(work)

    # 2. Layer 1 XML decomposition (with URLs & Cats/IWs kept inline when configured!)
    base_cfg = _make_base_l1_cfg(cfg)
    streams = encode_layer1(work, base_cfg)

    n_pages, _, _, _, n_urls, _, _ = struct.unpack("<IIIIIII", streams["header"])
    is_redirect = list(streams["is_redirect"])
    non_redir_page_idxs = [i for i, f in enumerate(is_redirect) if f == 0]
    redir_page_idxs = [i for i, f in enumerate(is_redirect) if f == 1]
    n_nr = len(non_redir_page_idxs)
    n_redir = len(redir_page_idxs)

    titles = streams["titles"].decode("utf-8", errors="surrogateescape").split("\n") if n_pages else []
    bodies = streams["bodies"].decode("utf-8", errors="surrogateescape").split("\x00") if n_nr else []
    redir_bodies = (
        streams["redirect_bodies"].decode("utf-8", errors="surrogateescape").split("\x00") if n_redir else []
    )
    tail_ops = streams["tail_ops"].decode("ascii").split("\n") if n_pages else []
    tail_lead_nl = list(streams["tail_lead_nl"])
    all_cats = streams["cats"].decode("utf-8", errors="surrogateescape").split("\n") if streams["cats"] else []
    all_iws = streams["iws"].decode("utf-8", errors="surrogateescape").split("\n") if streams["iws"] else []
    url_domains = streams["url_domains"].decode("utf-8", errors="surrogateescape").split("\n") if n_urls else []
    url_paths = streams["url_paths"].decode("utf-8", errors="surrogateescape").split("\n") if n_urls else []

    # 3. Decoupled Semantic TSP Reordering (preserving FULL category signal even when cats stay inline!)
    cats_by_page: list[list[str]] = []
    iws_by_page: list[list[str]] = []
    c_ptr = iw_ptr = 0
    for i in range(n_pages):
        nc = tail_ops[i].count("C")
        ni = tail_ops[i].count("I")
        cats_by_page.append(all_cats[c_ptr : c_ptr + nc])
        iws_by_page.append(all_iws[iw_ptr : iw_ptr + ni])
        c_ptr += nc
        iw_ptr += ni

    if n_nr > 2:
        nr_titles = [titles[i] for i in non_redir_page_idxs]
        if cfg.inline_cats_iw:
            # Read-only category scan from inline bodies so TSP quality is 100% preserved!
            nr_cats = [_CAT_READONLY_RE.findall(b[-4096:]) for b in bodies]
        else:
            nr_cats = [cats_by_page[i] for i in non_redir_page_idxs]

        perm = compute_semantic_order(nr_titles, bodies, nr_cats, verbose=verbose)

        urls_dom_by_nr: list[list[str]] = []
        urls_path_by_nr: list[list[str]] = []
        u_ptr = 0
        for b in bodies:
            nu = b.count("\x14") if n_urls else 0
            urls_dom_by_nr.append(url_domains[u_ptr : u_ptr + nu])
            urls_path_by_nr.append(url_paths[u_ptr : u_ptr + nu])
            u_ptr += nu

        bodies = [bodies[k] for k in perm]
        if n_urls:
            url_domains = [d for k in perm for d in urls_dom_by_nr[k]]
            url_paths = [p for k in perm for p in urls_path_by_nr[k]]

        new_titles = list(titles)
        new_tail_ops = list(tail_ops)
        new_tail_lead_nl = list(tail_lead_nl)
        new_cats_by_page = list(cats_by_page)
        new_iws_by_page = list(iws_by_page)
        for slot, orig_k in enumerate(perm):
            dst_p = non_redir_page_idxs[slot]
            src_p = non_redir_page_idxs[orig_k]
            new_titles[dst_p] = titles[src_p]
            new_tail_ops[dst_p] = tail_ops[src_p]
            new_tail_lead_nl[dst_p] = tail_lead_nl[src_p]
            new_cats_by_page[dst_p] = cats_by_page[src_p]
            new_iws_by_page[dst_p] = iws_by_page[src_p]
        titles = new_titles
        tail_ops = new_tail_ops
        tail_lead_nl = new_tail_lead_nl
        cats_by_page = new_cats_by_page
        iws_by_page = new_iws_by_page

        perm_deltas = [perm[0]] + [perm[i] - perm[i - 1] for i in range(1, n_nr)]
        streams["content_perm"] = _encode_zigzag_varint(perm_deltas)
    else:
        streams["content_perm"] = b""

    # Refresh reordered streams
    streams["titles"] = "\n".join(titles).encode("utf-8", errors="surrogateescape")
    streams["tail_ops"] = "\n".join(tail_ops).encode("ascii")
    streams["tail_lead_nl"] = bytes(tail_lead_nl)
    streams["cats"] = "\n".join(c for cl in cats_by_page for c in cl).encode("utf-8", errors="surrogateescape")
    streams["iws"] = "\n".join(w for wl in iws_by_page for w in wl).encode("utf-8", errors="surrogateescape")
    streams["url_domains"] = "\n".join(url_domains).encode("utf-8", errors="surrogateescape")
    streams["url_paths"] = "\n".join(url_paths).encode("utf-8", errors="surrogateescape")

    # 4. Metadata-only transforms (irreducible numeric IDs, IPs, comments dedup)
    if streams.get("comments"):
        contrib_stream = streams.get("user_ids", b"") or streams.get("contributors", b"")
        streams["comments"] = encode_comment_dedup(streams["comments"], contrib_stream)
    if cfg.enable_b4_rids and streams.get("rids") and streams.get("pids"):
        streams["rids"] = encode_b4_rids_from_pids(streams["rids"], streams["pids"])
    if cfg.enable_b4_ip_pack and streams.get("ips"):
        streams["ips"] = encode_b4_ip_pack(streams["ips"])

    # If side-streams remain extracted (ablation mode), keep their V19 transforms
    if not cfg.inline_cats_iw and streams.get("cats"):
        streams["cats"] = encode_b3_cat_sortkeys(streams["cats"], streams["titles"], streams["tail_ops"])
        streams["cats"] = encode_v19_mtf_lines(streams["cats"], sep=b"\n", k=32, min_len=4)
    if not cfg.inline_urls and streams.get("url_domains"):
        streams["url_domains"] = encode_v19_url_domains(streams["url_domains"])
    if not cfg.inline_comments_users and streams.get("comments"):
        streams["comments"] = encode_v19_mtf_lines(streams["comments"], sep=b"\x00", k=16, min_len=4)

    # 5. UNIFY textual/title/redirect/comment/username streams into ONE `bodies` stream!
    #    Layout of unified `bodies` (all records separated by \x00):
    #      [Optional 2 prefix records if inline_comments_users]:
    #        rec 0: escaped usernames joined by \n
    #        rec 1: escaped deduped comments joined by \x12 (since comments itself uses \x00!)
    #      [If inline_titles_redirects]:
    #        next n_redir records: \x11<escaped_redir_title>\x12<escaped_redir_body>
    #        next n_nr records:    \x11<escaped_article_title>\x12<article_body>
    #      [Else]:
    #        n_nr records:         <article_body>
    unified_records: list[str] = []

    if cfg.inline_comments_users:
        u_str = streams.pop("usernames", b"").decode("utf-8", errors="surrogateescape")
        c_str = streams.pop("comments", b"").decode("utf-8", errors="surrogateescape")
        unified_records.append("\x11" + _escape_meta_field(u_str))
        unified_records.append("\x11" + _escape_meta_field(c_str))

    if cfg.inline_titles_redirects:
        streams.pop("titles", None)
        streams.pop("redirect_bodies", None)
        for r_slot, p_idx in enumerate(redir_page_idxs):
            rt = _escape_meta_field(titles[p_idx])
            rb = _escape_meta_field(redir_bodies[r_slot])
            unified_records.append(f"\x11{rt}\x12{rb}")
        for a_slot, p_idx in enumerate(non_redir_page_idxs):
            at = _escape_meta_field(titles[p_idx])
            unified_records.append(f"\x11{at}\x12{bodies[a_slot]}")
    else:
        unified_records.extend(bodies)

    unified_bytes = "\x00".join(unified_records).encode("utf-8", errors="surrogateescape")

    # Drop empty side streams so we don't pay even 1 byte of header/archive overhead for disabled splits!
    if cfg.inline_cats_iw:
        for k_drop in ("cats", "iws", "tail_ops", "tail_lead_nl"):
            streams.pop(k_drop, None)
    if cfg.inline_urls:
        for k_drop in ("url_domains", "url_paths"):
            streams.pop(k_drop, None)
    for k_drop in ("tables", "templates"):
        if not streams.get(k_drop):
            streams.pop(k_drop, None)

    # 6. Body text transforms (V5 -> B3 ext links -> ISBN10 -> a/an -> P3 -> optional nums -> XML/Markup -> Boilerplate -> Dict)
    unified_bytes = _v5_transform_bodies(unified_bytes, lcp_suffix_pipes=cfg.enable_lcp_pipes)
    if not cfg.inline_urls:
        unified_bytes = encode_b3_ext_links(unified_bytes)
    unified_bytes = encode_isbn10(unified_bytes)
    unified_bytes = encode_a_an_rule(unified_bytes.decode("latin1")).encode("latin1")
    bodies_p3 = encode_predictive_case(unified_bytes)

    if not cfg.inline_nums:
        bodies_p3, nums_side = isolate_multidigit_numbers(bodies_p3)
        if nums_side:
            packed_nums = encode_v18_nums(nums_side)
            if packed_nums.get("nums_oth"):
                packed_nums.update(encode_v19_nums_oth_u16(packed_nums.pop("nums_oth")))
            streams.update(packed_nums)

    if cfg.enable_xml_markup:
        bodies_p3 = encode_v21_xml_markup(bodies_p3)

    if cfg.enable_boilerplate:
        bodies_p3, bl_table = encode_v19_boilerplate(
            bodies_p3,
            min_len=cfg.boilerplate_min_len,
            min_count=cfg.boilerplate_min_count,
            max_lines=cfg.boilerplate_max_lines,
        )
        streams["b1_boilerplate"] = bl_table

    # Dictionary mode
    if cfg.dict_mode == "none":
        streams["bodies"] = bodies_p3
        streams["mdl_dict"] = b""
    elif cfg.dict_mode == "64_16k_64k":
        enc_bodies, dict_blob = encode_mdl_dict_v14(
            bodies_p3,
            space_absorbed=cfg.space_absorbed,
            max_2byte=15_748,
            max_3byte=min(cfg.max_3byte, 64_516),
            min_3byte_gain=cfg.min_3byte_gain,
            compact_split=True,
        )
        streams["bodies"] = enc_bodies
        streams["mdl_dict"] = encode_v18_mdl_dict(dict_blob) if cfg.enable_frontcode_dict else dict_blob
    else:
        m3 = 0 if cfg.dict_mode == "8k" else cfg.max_3byte
        enc_bodies, dict_blob = encode_mdl_dict_v14(
            bodies_p3,
            space_absorbed=cfg.space_absorbed,
            max_3byte=m3,
            min_3byte_gain=cfg.min_3byte_gain,
            compact_split=False,
        )
        streams["bodies"] = enc_bodies
        streams["mdl_dict"] = encode_v18_mdl_dict(dict_blob) if cfg.enable_frontcode_dict else dict_blob

    streams.update(b1_sides)
    streams.update(v20a_sides)
    return streams


def decode_layer1_v21(
    streams: dict[str, bytes],
    cfg: Layer1V21Config | None = None,
) -> bytes:
    """Exact bit-for-bit inverse of encode_layer1_v21."""
    cfg = cfg or Layer1V21Config()
    s = dict(streams)

    # Extract V20-A and B1+ side streams first
    v20a_sides = {k: s.pop(k) for k in _V20A_KEYS if k in s}
    b1_boilerplate = s.pop("b1_boilerplate", b"")
    b1_sides = {k: s.pop(k) for k in list(s.keys()) if k.startswith("b1_")}

    # 1. Undo dictionary
    dict_blob = s.pop("mdl_dict", b"")
    enc_bodies = s.pop("bodies")
    if cfg.dict_mode == "none":
        bodies_p3 = enc_bodies
    else:
        if cfg.enable_frontcode_dict:
            dict_blob = decode_v18_mdl_dict(dict_blob)
        bodies_p3 = decode_mdl_dict_v14(enc_bodies, dict_blob)

    # 2. Undo boilerplate & XML/Markup
    if cfg.enable_boilerplate:
        bodies_p3 = decode_v19_boilerplate(bodies_p3, b1_boilerplate)
    if cfg.enable_xml_markup:
        bodies_p3 = decode_v21_xml_markup(bodies_p3)

    # 3. Restore nums if they were isolated
    if not cfg.inline_nums and "nums_tags" in s:
        if "nums_oth_k" in s:
            u16_d = {k: s.pop(k) for k in ("nums_oth_k", "nums_oth_lo", "nums_oth_hi", "nums_oth_r")}
            s["nums_oth"] = decode_v19_nums_oth_u16(u16_d)
        num_parts = {k: s.pop(k) for k in ("nums_tags", "nums_1b", "nums_yrd", "nums_yra", "nums_oth") if k in s}
        nums_side = decode_v18_nums(num_parts)
        bodies_p3 = restore_multidigit_numbers(bodies_p3, nums_side)

    # 4. Undo P3 -> a/an -> ISBN10 -> B3 ext links -> V5
    unified_bytes = decode_predictive_case(bodies_p3)
    unified_bytes = decode_a_an_rule(unified_bytes.decode("latin1")).encode("latin1")
    unified_bytes = decode_isbn10(unified_bytes)
    if not cfg.inline_urls:
        unified_bytes = decode_b3_ext_links(unified_bytes)
    unified_bytes = _v5_untransform_bodies(unified_bytes, lcp_suffix_pipes=cfg.enable_lcp_pipes)

    # 5. Unpack unified `bodies` back into titles / redirects / bodies / usernames / comments
    n_pages, _, _, _, n_urls, _, _ = struct.unpack("<IIIIIII", s["header"])
    is_redirect = list(s["is_redirect"])
    non_redir_page_idxs = [i for i, f in enumerate(is_redirect) if f == 0]
    redir_page_idxs = [i for i, f in enumerate(is_redirect) if f == 1]
    n_nr = len(non_redir_page_idxs)
    n_redir = len(redir_page_idxs)

    records = unified_bytes.decode("utf-8", errors="surrogateescape").split("\x00")
    pos = 0

    if cfg.inline_comments_users:
        rec_u = records[pos]
        rec_c = records[pos + 1]
        pos += 2
        assert rec_u.startswith("\x11") and rec_c.startswith("\x11")
        s["usernames"] = _unescape_meta_field(rec_u[1:]).encode("utf-8", errors="surrogateescape")
        s["comments"] = _unescape_meta_field(rec_c[1:]).encode("utf-8", errors="surrogateescape")

    if cfg.inline_titles_redirects:
        titles_reordered = [""] * n_pages
        redir_bodies: list[str] = []
        for r_slot, p_idx in enumerate(redir_page_idxs):
            rec = records[pos]
            pos += 1
            assert rec.startswith("\x11")
            sep = rec.index("\x12", 1)
            titles_reordered[p_idx] = _unescape_meta_field(rec[1:sep])
            redir_bodies.append(_unescape_meta_field(rec[sep + 1 :]))
        bodies_reordered: list[str] = []
        for a_slot, p_idx in enumerate(non_redir_page_idxs):
            rec = records[pos]
            pos += 1
            assert rec.startswith("\x11")
            sep = rec.index("\x12", 1)
            titles_reordered[p_idx] = _unescape_meta_field(rec[1:sep])
            bodies_reordered.append(rec[sep + 1 :])
        assert pos == len(records)
        s["titles"] = "\n".join(titles_reordered).encode("utf-8", errors="surrogateescape")
        s["redirect_bodies"] = "\x00".join(redir_bodies).encode("utf-8", errors="surrogateescape")
    else:
        bodies_reordered = records[pos:] if n_nr else []

    # Restore dropped empty streams expected by decode_layer1
    if cfg.inline_cats_iw:
        s["cats"] = b""
        s["iws"] = b""
        s["tail_ops"] = ("\n" * max(0, n_pages - 1)).encode("ascii")
        s["tail_lead_nl"] = bytes(n_pages)
    if cfg.inline_urls:
        s["url_domains"] = b""
        s["url_paths"] = b""
    s.setdefault("tables", b"")
    s.setdefault("templates", b"")

    # 6. Undo side-stream transforms
    if not cfg.inline_urls and s.get("url_domains"):
        s["url_domains"] = decode_v19_url_domains(s["url_domains"])
    if cfg.enable_b4_ip_pack and s.get("ips"):
        s["ips"] = decode_b4_ip_pack(s["ips"])
    if cfg.enable_b4_rids and s.get("rids") and s.get("pids"):
        s["rids"] = decode_b4_rids_from_pids(s["rids"], s["pids"])
    if not cfg.inline_cats_iw and s.get("cats"):
        s["cats"] = decode_v19_mtf_lines(s["cats"], sep=b"\n", k=32, min_len=4)
        s["cats"] = decode_b3_cat_sortkeys(s["cats"], s["titles"], s["tail_ops"])
    if s.get("comments"):
        if not cfg.inline_comments_users:
            s["comments"] = decode_v19_mtf_lines(s["comments"], sep=b"\x00", k=16, min_len=4)
        contrib_stream = s.get("user_ids", b"") or s.get("contributors", b"")
        s["comments"] = decode_comment_dedup(s["comments"], contrib_stream)

    # 7. Invert TSP permutation
    perm_bytes = s.pop("content_perm", b"")
    if perm_bytes and n_nr > 2:
        perm_deltas = _decode_zigzag_varint(perm_bytes, n_nr)
        perm: list[int] = []
        acc = 0
        for d in perm_deltas:
            acc += d
            perm.append(acc)

        titles = s["titles"].decode("utf-8", errors="surrogateescape").split("\n")
        tail_ops = s["tail_ops"].decode("ascii").split("\n")
        tail_lead_nl = list(s["tail_lead_nl"])
        all_cats = s["cats"].decode("utf-8", errors="surrogateescape").split("\n") if s["cats"] else []
        all_iws = s["iws"].decode("utf-8", errors="surrogateescape").split("\n") if s["iws"] else []
        url_domains = s["url_domains"].decode("utf-8", errors="surrogateescape").split("\n") if n_urls else []
        url_paths = s["url_paths"].decode("utf-8", errors="surrogateescape").split("\n") if n_urls else []

        cats_by_page: list[list[str]] = []
        iws_by_page: list[list[str]] = []
        c_ptr = iw_ptr = 0
        for i in range(n_pages):
            nc = tail_ops[i].count("C")
            ni = tail_ops[i].count("I")
            cats_by_page.append(all_cats[c_ptr : c_ptr + nc])
            iws_by_page.append(all_iws[iw_ptr : iw_ptr + ni])
            c_ptr += nc
            iw_ptr += ni

        urls_dom_by_slot: list[list[str]] = []
        urls_path_by_slot: list[list[str]] = []
        u_ptr = 0
        for b in bodies_reordered:
            nu = b.count("\x14") if n_urls else 0
            urls_dom_by_slot.append(url_domains[u_ptr : u_ptr + nu])
            urls_path_by_slot.append(url_paths[u_ptr : u_ptr + nu])
            u_ptr += nu

        orig_bodies = [""] * n_nr
        orig_doms: list[list[str]] = [[] for _ in range(n_nr)]
        orig_paths: list[list[str]] = [[] for _ in range(n_nr)]
        orig_titles = list(titles)
        orig_tail_ops = list(tail_ops)
        orig_tail_lead_nl = list(tail_lead_nl)
        orig_cats_by_page = list(cats_by_page)
        orig_iws_by_page = list(iws_by_page)

        for slot, orig_k in enumerate(perm):
            orig_bodies[orig_k] = bodies_reordered[slot]
            orig_doms[orig_k] = urls_dom_by_slot[slot]
            orig_paths[orig_k] = urls_path_by_slot[slot]
            dst_p = non_redir_page_idxs[slot]
            src_p = non_redir_page_idxs[orig_k]
            orig_titles[src_p] = titles[dst_p]
            orig_tail_ops[src_p] = tail_ops[dst_p]
            orig_tail_lead_nl[src_p] = tail_lead_nl[dst_p]
            orig_cats_by_page[src_p] = cats_by_page[dst_p]
            orig_iws_by_page[src_p] = iws_by_page[dst_p]

        s["titles"] = "\n".join(orig_titles).encode("utf-8", errors="surrogateescape")
        s["bodies"] = "\x00".join(orig_bodies).encode("utf-8", errors="surrogateescape")
        s["tail_ops"] = "\n".join(orig_tail_ops).encode("ascii")
        s["tail_lead_nl"] = bytes(orig_tail_lead_nl)
        s["cats"] = "\n".join(c for cl in orig_cats_by_page for c in cl).encode("utf-8", errors="surrogateescape")
        s["iws"] = "\n".join(w for wl in orig_iws_by_page for w in wl).encode("utf-8", errors="surrogateescape")
        s["url_domains"] = "\n".join(d for dl in orig_doms for d in dl).encode("utf-8", errors="surrogateescape")
        s["url_paths"] = "\n".join(p for pl in orig_paths for p in pl).encode("utf-8", errors="surrogateescape")
    else:
        s["bodies"] = "\x00".join(bodies_reordered).encode("utf-8", errors="surrogateescape")

    # 8. Restore Layer 1 XML -> B1+ -> V20-A
    work = decode_layer1(s, _make_base_l1_cfg(cfg))
    if cfg.enable_b1_bots and b1_sides:
        work = BrickB1BotExtractor().decode(work, b1_sides)
    if cfg.enable_v20a_taxo_succ and v20a_sides:
        work = decode_v20a_taxo_succ(work, v20a_sides)
    return work


__all__ = [
    "Layer1V21Config",
    "encode_layer1_v21",
    "decode_layer1_v21",
]
