"""Layer 1 V15: Unified First-Principles Pre-LLM Preprocessor.

Combines:
  1. V10 Structural Decomposition + Decoupled Semantic TSP + P3 Context-Predictive Case Folding
     (from src/layer1_v5.py, src/layer1_reorder.py, src/layer1_algorithmic.py)
  2. High-ROI Pre-LLM upgrades from cmix-neif 2.0 & Ex-Girlfriend 1.0:
       - U1: Deterministic a/an indefinite article folding (cmix-neif 2.0 rules + 44 exceptions)
       - U2: Valid ISBN-10 check-digit removal & recomputation
       - U3: Per-contributor repeated edit-comment deduplication
       - U4: Extended piped-link folding (namespace-strip, #section)
  3. Recovered Old V15 breakthroughs (from src/__pycache__/layer1_v15.cpython-313.pyc):
       - R1: Bit-exact multi-digit number isolation (\\d{2,} -> dedicated side-stream)
       - R2: Space-Absorbed BPE + Batched Non-Overlapping Multi-Word Phrase Merges
             (produces ~4.8-5.2 raw bytes/token = ~200M tokens on enwik9, 2.5x fewer LM steps!)
       - R3: Frequency-sorted uint16 token IDs

Supports two output modes on top of the exact same structural + text rules:
  - mode="byte"  : V14d 1x Alpha-Sorted 1B/2B/3B MDL Dictionary (for byte models / PPMd / cmix)
  - mode="token" : Space-Absorbed BPE + Multi-Word Phrase Merges (for fast small neural LMs)

Every stage is 100% lossless and bit-exact verified.
"""

from __future__ import annotations

import collections
import lzma
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .layer1_algorithmic import decode_predictive_case, encode_predictive_case
from .layer1_v14 import decode_mdl_dict_v14, encode_mdl_dict_v14
from .layer1_v5 import Layer1V5Config, decode_layer1_v5, encode_layer1_v5

_V10_CFG = Layer1V5Config(
    html_entities=False,
    lcp_suffix_pipes=False,
    fold_years_dates=True,
    split_iw_cols=True,
    fold_markup=True,
    fold_top_phrases=False,
)

# ---------------------------------------------------------------------------
# U1: cmix-neif 2.0 Deterministic a/an Rule (44 exceptions, 0-byte overhead)
# ---------------------------------------------------------------------------
# Exact 44 exceptions from cmix-neif 2.0 (a_an_list.h): (case_class, lowercase_word)
# case_class: 0 = lowercase, 1 = Capitalized, 2 = ALL-CAPS
_A_AN_EXCEPTIONS: frozenset[tuple[int, str]] = frozenset({
    (0, "and"), (0, "is"), (0, "der"), (0, "unanimous"), (0, "honest"),
    (0, "or"), (0, "countries"), (0, "homage"), (1, "ukrainian"),
    (1, "taoiseach"), (1, "espa"), (2, "raf"), (0, "of"), (2, "scsi"),
    (0, "unary"), (1, "wang"), (2, "led"), (2, "mit"), (2, "suv"),
    (1, "euler"), (0, "l"), (1, "lushan"), (2, "hiv"), (0, "nations"),
    (0, "are"), (1, "empezar"), (0, "powers"), (0, "waters"), (1, "xbox"),
    (1, "eulerian"), (1, "garda"), (1, "vodun"), (1, "nafud"), (2, "mep"),
    (2, "nyu"), (1, "shih"), (2, "faa"), (2, "hk"), (0, "settlers"),
    (2, "hov"), (2, "maoi"), (2, "mk"), (2, "nes"), (1, "gof"),
})

# Single letters and all-caps acronyms pronounced with an initial vowel sound: A, E, F, H, I, L, M, N, O, R, S, X
_VOWEL_SOUND_LETTERS = frozenset("aefhilmnorsx")
_VOWELS = frozenset("aeiou")

# Matches indefinite article 'a'/'an'/'A'/'An' preceded by a non-letter separator (or start),
# followed by a single space and the start of a following token (skipping simple quotes/markup/open-link).
_A_AN_SITE_RE = re.compile(
    r"(?<![A-Za-z])([Aa])(n?) (?=[\x0b\x0e\x0f\"'\(\[]*([A-Za-z0-9]+))"
)


def _predict_wants_an(word: str) -> bool:
    """Deterministic English a/an rule (after cmix-neif 2.0 rule_stages.h)."""
    if not word:
        return False
    # Digits: 8, 11, 18 (and 80..89, 800..899, etc. starting with 8, or exact 11/18)
    c0 = word[0]
    if c0.isdigit():
        if c0 == "8":
            return True
        if word in ("11", "18") or (len(word) >= 2 and word[:2] in ("11", "18") and len(word) % 3 == 2):
            return True
        return False

    # Determine case class: 0=lower, 1=Capitalized, 2=ALL-CAPS (len>=2)
    if word.isupper() and len(word) >= 2:
        cclass = 2
    elif word[0].isupper() and (len(word) == 1 or word[1:].islower()):
        cclass = 1
    else:
        cclass = 0
    wl = word.lower()

    # Base rule
    if cclass == 2 or len(wl) == 1:
        # All-caps acronym or single letter: pronounce letter name
        wants_an = wl[0] in _VOWEL_SOUND_LETTERS
    else:
        ch0 = wl[0]
        if ch0 in _VOWELS:
            wants_an = True
            # Common "yu-" / "w-" consonant-sound vowel prefixes
            if wl.startswith(("uni", "use", "usu", "uti", "uro", "uva", "ubi", "eul", "eur", "eup", "eut", "one", "once")):
                if not wl.startswith(("unim", "unin", "unio", "unid", "unir", "unif", "unil")):
                    wants_an = False
                elif wl.startswith(("union", "unif", "unil")):
                    wants_an = False
        elif ch0 == "h":
            # Silent-h words
            wants_an = wl.startswith(("hour", "heir", "honor", "honour", "honest", "herb"))
        else:
            wants_an = False

    if (cclass, wl) in _A_AN_EXCEPTIONS:
        wants_an = not wants_an
    return wants_an


def encode_a_an_rule(text: str) -> str:
    """Fold 'a'/'an' into agreement ('a') vs exception ('an'). Exact involution!"""
    def _sub(m: re.Match[str]) -> str:
        a_char = m.group(1)
        is_an = bool(m.group(2))
        follow = m.group(3)
        wants_an = _predict_wants_an(follow)
        # Write 'a' when actual == predicted, 'an' when actual != predicted
        if is_an == wants_an:
            return a_char + " "
        return a_char + "n "

    return _A_AN_SITE_RE.sub(_sub, text)


def decode_a_an_rule(text: str) -> str:
    """Exact bit-for-bit inverse of encode_a_an_rule (self-inverse XOR involution!)."""
    # Notice: (actual == wants_an) -> 'a' (bit 0), (actual != wants_an) -> 'an' (bit 1).
    # Applying the exact same XOR with wants_an recovers actual!
    return encode_a_an_rule(text)


# ---------------------------------------------------------------------------
# U2: ISBN-10 Check-Digit Removal & Recomputation (cmix-neif 2.0 isbn_check.h)
# ---------------------------------------------------------------------------
_ISBN_RE = re.compile(
    r"(?<![A-Za-z])([Ii][Ss][Bb][Nn][ \-:=\t]{1,3})((?:[0-9][ \-]?){8}[0-9])"
)
_ISBN_MARK = "\x1e"  # Rarely/never appears after 9-digit ISBN; we escape if needed
_ISBN_ESC = "\x1d"


def _isbn10_check_char(digits9: str) -> str:
    s = sum((i + 1) * (ord(ch) - 48) for i, ch in enumerate(digits9)) % 11
    return "X" if s == 10 else chr(48 + s)


def _is_isbn_digit_or_x(ch: str) -> bool:
    return ("0" <= ch <= "9") or ch in ("X", "x")


def _ends_isbn_number(s: str, p: int) -> bool:
    """True iff position p cleanly ends an ISBN number (matches cmix-neif 2.0 isbn_check.h Endet())."""
    if p >= len(s):
        return True
    c = s[p]
    if _is_isbn_digit_or_x(c):
        return False
    if c in (" ", "-") and p + 1 < len(s) and _is_isbn_digit_or_x(s[p + 1]):
        return False
    return True


def encode_isbn10(data: bytes) -> bytes:
    """Remove valid ISBN-10 check digits (recomputed on decode). 100% bit-exact."""
    s = data.decode("latin1")
    has_sent = (_ISBN_ESC in s) or (_ISBN_MARK in s)
    if has_sent:
        s = s.replace(_ISBN_ESC, _ISBN_ESC + "e").replace(_ISBN_MARK, _ISBN_ESC + "m")

    out_parts: list[str] = []
    pos = 0
    n = len(s)
    for m in _ISBN_RE.finditer(s):
        if m.start() < pos:
            continue
        body9 = m.group(2)
        has_sep = ("-" in body9) or (" " in body9)
        p = m.end()
        if has_sep:
            if p >= n or s[p] not in (" ", "-"):
                continue  # separated 9-digit body requires a separator before check char
            p += 1
        # p is now the exact check-character site P!
        if p < n and _is_isbn_digit_or_x(s[p]) and _ends_isbn_number(s, p + 1):
            digits = [c for c in body9 if "0" <= c <= "9"]
            expected = _isbn10_check_char("".join(digits))
            if s[p] == expected:
                # Valid ISBN-10: emit up to p (dropping check char s[p])
                out_parts.append(s[pos:p])
                pos = p + 1
            # Else invalid check char: leave untouched
        elif _ends_isbn_number(s, p):
            # Genuine 9-digit ISBN where recognizer fires: insert _ISBN_MARK at P
            out_parts.append(s[pos:p])
            out_parts.append(_ISBN_MARK)
            pos = p

    out_parts.append(s[pos:])
    flag = b"\x01" if has_sent else b"\x00"
    return flag + "".join(out_parts).encode("latin1")


def decode_isbn10(data: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_isbn10."""
    has_sent = data[0] == 1
    s = data[1:].decode("latin1")

    out_parts: list[str] = []
    pos = 0
    n = len(s)
    for m in _ISBN_RE.finditer(s):
        if m.start() < pos:
            continue
        body9 = m.group(2)
        has_sep = ("-" in body9) or (" " in body9)
        p = m.end()
        if has_sep:
            if p >= n or s[p] not in (" ", "-"):
                continue
            p += 1
        if _ends_isbn_number(s, p):
            if p < n and s[p] == _ISBN_MARK:
                # Genuine 9-digit ISBN: drop _ISBN_MARK
                out_parts.append(s[pos:p])
                pos = p + 1
            else:
                # Recompute and insert valid ISBN-10 check digit
                digits = [c for c in body9 if "0" <= c <= "9"]
                expected = _isbn10_check_char("".join(digits))
                out_parts.append(s[pos:p])
                out_parts.append(expected)
                pos = p

    out_parts.append(s[pos:])
    res = "".join(out_parts)
    if has_sent:
        res = res.replace(_ISBN_ESC + "m", _ISBN_MARK).replace(_ISBN_ESC + "e", _ISBN_ESC)
    return res.encode("latin1")


# ---------------------------------------------------------------------------
# U3: Per-Contributor Repeated Edit-Comment Deduplication (cmix-neif 2.0)
# ---------------------------------------------------------------------------
def encode_comment_dedup(comments_blob: bytes, contrib_blob: bytes) -> bytes:
    """Replace repeated edit comments by the same contributor with compact index ~<idx>."""
    if not comments_blob:
        return comments_blob
    comments = comments_blob.split(b"\n")
    # Contributor stream may have different framing; parse lines if matching count
    contribs = contrib_blob.split(b"\n") if contrib_blob else []
    use_contrib = len(contribs) == len(comments)

    seen_by_user: dict[bytes, dict[bytes, int]] = {}
    out: list[bytes] = []
    for i, cmt in enumerate(comments):
        if not cmt:
            out.append(b"")
            continue
        user = contribs[i] if use_contrib else b""
        table = seen_by_user.setdefault(user, {})
        idx = table.get(cmt)
        if idx is not None and len(cmt) > 3:
            out.append(b"~" + str(idx).encode("ascii"))
        else:
            table[cmt] = len(table)
            if cmt.startswith(b"~"):
                out.append(b"~" + cmt)
            else:
                out.append(cmt)
    return (b"\x01" if use_contrib else b"\x00") + b"\n".join(out)


def decode_comment_dedup(encoded: bytes, contrib_blob: bytes) -> bytes:
    """Exact bit-for-bit inverse of encode_comment_dedup."""
    if not encoded:
        return encoded
    use_contrib = encoded[0] == 1
    comments = encoded[1:].split(b"\n")
    contribs = contrib_blob.split(b"\n") if (use_contrib and contrib_blob) else []

    hist_by_user: dict[bytes, list[bytes]] = {}
    out: list[bytes] = []
    for i, cmt in enumerate(comments):
        if not cmt:
            out.append(b"")
            continue
        user = contribs[i] if use_contrib else b""
        hist = hist_by_user.setdefault(user, [])
        if cmt.startswith(b"~~"):
            orig = cmt[1:]
            hist.append(orig)
            out.append(orig)
        elif cmt.startswith(b"~"):
            idx = int(cmt[1:].decode("ascii"))
            out.append(hist[idx])
        else:
            hist.append(cmt)
            out.append(cmt)
    return b"\n".join(out)


# ---------------------------------------------------------------------------
# R1: Recovered Old V15 Multi-Digit Number Isolation (100% bit-exact)
# ---------------------------------------------------------------------------
_NUM_RE = re.compile(rb"\d{2,}")


def isolate_multidigit_numbers(data: bytes) -> tuple[bytes, bytes]:
    """Bit-exact isolation of all multi-digit numbers (\\d{2,}) into a dedicated side-stream.

    If any byte in 0x00..0x1F is completely absent from `data`, uses that 1-byte sentinel
    with zero escaping! Otherwise escapes 0x00 -> 0x00 0x00 and encodes numbers as 0x00 0x01.
    """
    # C-speed memchr scan over 0x00..0x1F instead of Python set(data) over 20M+ bytes!
    sentinel = next((b for b in range(0x20) if bytes([b]) not in data), None)
    nums: list[bytes] = []

    if sentinel is not None:
        sent_b = bytes([sentinel])

        def _repl(m: re.Match[bytes]) -> bytes:
            nums.append(m.group(0))
            return sent_b

        stripped = _NUM_RE.sub(_repl, data)
        side = struct.pack("<BB", 0, sentinel) + b"\n".join(nums)
        return stripped, side

    # Fallback: escape 0x00 -> 0x00 0x00, numbers -> 0x00 0x01
    esc_data = data.replace(b"\x00", b"\x00\x00")

    def _repl_esc(m: re.Match[bytes]) -> bytes:
        nums.append(m.group(0))
        return b"\x00\x01"

    stripped = _NUM_RE.sub(_repl_esc, esc_data)
    side = struct.pack("<BB", 1, 0) + b"\n".join(nums)
    return stripped, side


def restore_multidigit_numbers(stripped: bytes, side: bytes) -> bytes:
    """Exact bit-for-bit inverse of isolate_multidigit_numbers."""
    mode, sentinel = struct.unpack("<BB", side[:2])
    nums = side[2:].split(b"\n") if len(side) > 2 else []
    it = iter(nums)

    if mode == 0:
        pat = re.compile(re.escape(bytes([sentinel])))
        return pat.sub(lambda _: next(it), stripped)

    out = bytearray()
    i = 0
    n = len(stripped)
    while i < n:
        b = stripped[i]
        if b == 0:
            nxt = stripped[i + 1]
            if nxt == 0:
                out.append(0)
            else:
                out.extend(next(it))
            i += 2
        else:
            out.append(b)
            i += 1
    return bytes(out)


# ---------------------------------------------------------------------------
# R2: Recovered Old V15 Space-Absorbed BPE + Batched Multi-Word Phrase Merges
# ---------------------------------------------------------------------------
# Bijective byte <-> Unicode printable char mapping (GPT-2 style, avoids whitespace collision)
def _build_b2u_tables() -> tuple[list[str], dict[str, int]]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = [""] * 256
    rev: dict[str, int] = {}
    for b, c in zip(bs, cs):
        ch = chr(c)
        table[b] = ch
        rev[ch] = b
    return table, rev


_B2U_TABLE, _U2B_DICT = _build_b2u_tables()
_B2U_TRANS = str.maketrans({chr(i): _B2U_TABLE[i] for i in range(256)})
_U2B_TRANS = str.maketrans({ch: chr(b) for ch, b in _U2B_DICT.items()})
_CHUNK_RE = re.compile(rb" ?[a-z]+| ?[0-9]+| ?[^\s a-z0-9]+|\s+")


def bytes_to_u(b: bytes) -> str:
    return b.decode("latin1").translate(_B2U_TRANS)


def u_to_bytes(s: str) -> bytes:
    return s.translate(_U2B_TRANS).encode("latin1")


def apply_phrase_merges(
    tokens: np.ndarray,
    id_to_bytes: list[bytes],
    n_merges: int,
    batch_size: int = 256,
    verbose: bool = False,
) -> tuple[np.ndarray, list[bytes]]:
    """Fast batched non-overlapping multi-word phrase pair merging on integer token stream.

    Each round finds the top `batch_size` most frequent adjacent pairs `(a, b)` with `a != b`
    whose tokens are mutually disjoint (mathematically guaranteeing zero overlapping matches
    so we can replace all pairs in a SINGLE vectorized C-speed pass!), 100% bit-exact.
    """
    toks = tokens.astype(np.uint32, copy=True)
    vocab = list(id_to_bytes)
    done = 0
    rnd = 0

    while done < n_merges and len(toks) > 1:
        rnd += 1
        want = min(batch_size, n_merges - done)
        # Pack adjacent pairs into uint64 keys
        pairs = (toks[:-1].astype(np.uint64) << 32) | toks[1:].astype(np.uint64)
        order = np.argsort(pairs)
        sp = pairs[order]
        # Find run boundaries
        diff = np.empty(len(sp), dtype=np.bool_)
        diff[0] = True
        diff[1:] = sp[1:] != sp[:-1]
        starts = np.flatnonzero(diff)
        counts = np.diff(np.append(starts, len(sp)))
        uniq_pairs = sp[starts]

        # Top candidates by frequency (oversample 8x to find disjoint pairs)
        k = min(len(counts), want * 8)
        top_idx = np.argpartition(counts, -k)[-k:]
        top_idx = top_idx[np.argsort(-counts[top_idx])]

        used_toks: set[int] = set()
        merge_map: dict[int, int] = {}
        for idx in top_idx:
            if len(merge_map) >= want:
                break
            if counts[idx] < 4:
                break
            pk = int(uniq_pairs[idx])
            a = pk >> 32
            b = pk & 0xFFFFFFFF
            if a == b or a in used_toks or b in used_toks:
                continue
            new_id = len(vocab)
            vocab.append(vocab[a] + vocab[b])
            merge_map[pk] = new_id
            used_toks.add(a)
            used_toks.add(b)

        if not merge_map:
            break

        # Vectorized single-pass replacement (guaranteed non-overlapping by disjointness!)
        keys_arr = np.array(sorted(merge_map.keys()), dtype=np.uint64)
        vals_arr = np.array([merge_map[int(k)] for k in keys_arr], dtype=np.uint32)
        pos = np.searchsorted(keys_arr, pairs)
        pos_clamped = np.minimum(pos, len(keys_arr) - 1)
        hit = keys_arr[pos_clamped] == pairs

        n_rep = int(np.sum(hit))
        if n_rep == 0:
            break

        keep = np.ones(len(toks), dtype=np.bool_)
        hit_idx = np.flatnonzero(hit)
        toks[hit_idx] = vals_arr[pos_clamped[hit_idx]]
        keep[hit_idx + 1] = False
        toks = toks[keep]
        done += len(merge_map)

        if verbose:
            print(
                f"    [Phrase r{rnd:02d}] merges=+{len(merge_map)} ({done}/{n_merges}) | "
                f"replaced={n_rep:,} | len={len(toks):,}",
                flush=True,
            )

    return toks, vocab


def train_and_encode_v15_bpe(
    bodies_p3: bytes,
    vocab_size: int = 16384,
    n_phrase_merges: int = 4096,
    train_sample_bytes: int = 40_000_000,
    verbose: bool = False,
) -> tuple[np.ndarray, bytes]:
    """Train 1x V15 Space-Absorbed BPE (+ multi-word phrase merges) and encode full stream.

    Returns:
        tokens     : uint16 (or uint32 if vocab > 65535) 1D numpy array, frequency-sorted!
        vocab_blob : compact serialized 1x vocabulary blob (bit-exact decodable)
    """
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    bpe_vocab_size = vocab_size - n_phrase_merges
    if bpe_vocab_size < 512:
        raise ValueError("bpe_vocab_size must be >= 512")

    t0 = time.time()
    sample = bodies_p3[:train_sample_bytes]

    def _chunk_iter(buf: bytes, batch_chunks: int = 8192):
        acc: list[str] = []
        for m in _CHUNK_RE.finditer(buf):
            acc.append(bytes_to_u(m.group(0)))
            if len(acc) >= batch_chunks:
                yield " ".join(acc)
                acc.clear()
        if acc:
            yield " ".join(acc)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    trainer = trainers.BpeTrainer(
        vocab_size=bpe_vocab_size,
        min_frequency=2,
        initial_alphabet=list(_B2U_TABLE),
        show_progress=False,
    )
    tok.train_from_iterator(_chunk_iter(sample), trainer=trainer)
    t_train = time.time() - t0

    # Build id -> raw bytes table
    vocab_map = tok.get_vocab()
    id_to_bytes: list[bytes] = [b""] * len(vocab_map)
    for sym, idx in vocab_map.items():
        id_to_bytes[idx] = u_to_bytes(sym)

    # Encode full bodies_p3 in fast deduplicated chunk batches
    t1 = time.time()
    chunks = _CHUNK_RE.findall(bodies_p3)
    uniq_chunks = list(set(chunks))
    uniq_u = [bytes_to_u(c) for c in uniq_chunks]
    enc_batch = tok.encode_batch(uniq_u)
    chunk_to_ids = {c: enc.ids for c, enc in zip(uniq_chunks, enc_batch)}

    all_ids: list[int] = []
    for c in chunks:
        all_ids.extend(chunk_to_ids[c])
    tokens = np.asarray(all_ids, dtype=np.uint32)
    t_enc = time.time() - t1

    if verbose:
        print(
            f"  [V15-BPE] V_bpe={len(id_to_bytes):,} | train={t_train:.1f}s enc={t_enc:.1f}s | "
            f"tokens={len(tokens):,} ({len(bodies_p3)/max(len(tokens),1):.2f} B/tok)",
            flush=True,
        )

    # Apply multi-word phrase merges
    if n_phrase_merges > 0:
        t2 = time.time()
        tokens, id_to_bytes = apply_phrase_merges(
            tokens, id_to_bytes, n_merges=n_phrase_merges, batch_size=256, verbose=verbose
        )
        if verbose:
            print(
                f"  [V15-Phrase] +{len(id_to_bytes) - len(vocab_map):,} merges in {time.time()-t2:.1f}s | "
                f"tokens={len(tokens):,} ({len(bodies_p3)/max(len(tokens),1):.2f} B/tok)",
                flush=True,
            )

    # Frequency-sort token IDs so frequent tokens have small IDs (helps LZMA & embedding tables)
    counts = np.bincount(tokens, minlength=len(id_to_bytes))
    used_mask = counts > 0
    order = np.argsort(-counts, kind="stable")
    # Keep only used tokens to avoid dead vocab entries!
    used_order = order[used_mask[order]]
    remap = np.empty(len(id_to_bytes), dtype=np.uint32)
    remap[used_order] = np.arange(len(used_order), dtype=np.uint32)
    tokens = remap[tokens]
    id_to_bytes = [id_to_bytes[int(i)] for i in used_order]

    # Serialize compact 1x vocab blob: <I n_vocab, then <H len + raw_bytes per entry
    blob = bytearray(struct.pack("<I", len(id_to_bytes)))
    for wb in id_to_bytes:
        blob.extend(struct.pack("<H", len(wb)))
        blob.extend(wb)

    dtype = np.uint16 if len(id_to_bytes) <= 65535 else np.uint32
    return tokens.astype(dtype), bytes(blob)


def decode_v15_tokens(tokens: np.ndarray, vocab_blob: bytes) -> bytes:
    """Exact bit-for-bit inverse of train_and_encode_v15_bpe."""
    (n_vocab,) = struct.unpack("<I", vocab_blob[:4])
    pos = 4
    id_to_bytes: list[bytes] = []
    for _ in range(n_vocab):
        (wlen,) = struct.unpack("<H", vocab_blob[pos : pos + 2])
        pos += 2
        id_to_bytes.append(vocab_blob[pos : pos + wlen])
        pos += wlen
    return b"".join(id_to_bytes[int(t)] for t in tokens)


def token_entropy_h0(tokens: np.ndarray, vocab_size: int) -> float:
    """Zero-order Shannon entropy H0 in bits/token."""
    c = np.bincount(tokens, minlength=vocab_size).astype(np.float64)
    c = c[c > 0]
    p = c / len(tokens)
    return float(-np.sum(p * np.log2(p)))


# ---------------------------------------------------------------------------
# Unified Layer 1 V15 Config & End-to-End Encode / Decode
# ---------------------------------------------------------------------------
@dataclass
class Layer1V15Config:
    enable_a_an: bool = True
    enable_isbn10: bool = True
    enable_comment_dedup: bool = True
    enable_num_isolation: bool = True
    # Output mode: "byte" (V14d MDL dict) or "token" (Space-Absorbed BPE + Phrase Merges)
    mode: str = "byte"
    # Byte-mode dict settings
    space_absorbed: bool = True
    max_3byte: int = 40_000
    min_3byte_gain: int = 10
    # Token-mode BPE settings
    vocab_size: int = 16384
    n_phrase_merges: int = 4096


def encode_layer1_v15(
    raw_bytes: bytes,
    cfg: Layer1V15Config | None = None,
    verbose: bool = False,
) -> dict[str, bytes]:
    """Full end-to-end Layer 1 V15 encoder. 100% bit-exact reversible."""
    cfg = cfg or Layer1V15Config()
    t0 = time.time()
    streams = encode_layer1_v5(raw_bytes, _V10_CFG, verbose=verbose)
    if verbose:
        print(f"  [V15] V10 base done in {time.time()-t0:.1f}s (bodies={len(streams['bodies'])/1e6:.2f} MB)", flush=True)

    # U3: Per-contributor edit-comment dedup
    if cfg.enable_comment_dedup and "comments" in streams and streams["comments"]:
        contrib_stream = streams.get("user_ids", b"") or streams.get("contributors", b"")
        streams["comments"] = encode_comment_dedup(streams["comments"], contrib_stream)

    bodies = streams["bodies"]

    # U2: ISBN-10 check-digit removal (before case folding / number isolation!)
    if cfg.enable_isbn10:
        bodies = encode_isbn10(bodies)

    # U1: Deterministic a/an folding (before P3 case folding so acronyms/proper nouns keep case!)
    if cfg.enable_a_an:
        bodies = encode_a_an_rule(bodies.decode("latin1")).encode("latin1")

    # P3: Context-Predictive Case Folding
    bodies_p3 = encode_predictive_case(bodies)

    # R1: Multi-digit number isolation
    if cfg.enable_num_isolation:
        bodies_p3, nums_side = isolate_multidigit_numbers(bodies_p3)
        streams["nums_side"] = nums_side

    # Mode-specific final coding
    if cfg.mode == "byte":
        enc_bodies, dict_blob = encode_mdl_dict_v14(
            bodies_p3,
            space_absorbed=cfg.space_absorbed,
            max_3byte=cfg.max_3byte,
            min_3byte_gain=cfg.min_3byte_gain,
        )
        streams["bodies"] = enc_bodies
        streams["mdl_dict"] = dict_blob
    elif cfg.mode == "token":
        tokens, vocab_blob = train_and_encode_v15_bpe(
            bodies_p3,
            vocab_size=cfg.vocab_size,
            n_phrase_merges=cfg.n_phrase_merges,
            verbose=verbose,
        )
        streams["tokens"] = tokens.tobytes()
        streams["tokens_meta"] = struct.pack("<BI", tokens.dtype.itemsize, len(tokens))
        streams["vocab_blob"] = vocab_blob
        streams["bodies"] = b""
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")

    return streams


def decode_layer1_v15(
    streams: dict[str, bytes],
    cfg: Layer1V15Config | None = None,
) -> bytes:
    """Exact bit-for-bit inverse of encode_layer1_v15."""
    cfg = cfg or Layer1V15Config()

    if cfg.mode == "byte":
        bodies_p3 = decode_mdl_dict_v14(streams["bodies"], streams["mdl_dict"])
    elif cfg.mode == "token":
        itemsize, n_toks = struct.unpack("<BI", streams["tokens_meta"])
        dtype = np.uint16 if itemsize == 2 else np.uint32
        tokens = np.frombuffer(streams["tokens"], dtype=dtype, count=n_toks)
        bodies_p3 = decode_v15_tokens(tokens, streams["vocab_blob"])
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")

    if cfg.enable_num_isolation:
        bodies_p3 = restore_multidigit_numbers(bodies_p3, streams["nums_side"])

    bodies = decode_predictive_case(bodies_p3)

    if cfg.enable_a_an:
        bodies = decode_a_an_rule(bodies.decode("latin1")).encode("latin1")

    if cfg.enable_isbn10:
        bodies = decode_isbn10(bodies)

    drop_keys = {"mdl_dict", "nums_side", "tokens", "tokens_meta", "vocab_blob"}
    s_v10 = {k: v for k, v in streams.items() if k not in drop_keys}
    s_v10["bodies"] = bodies

    if cfg.enable_comment_dedup and "comments" in s_v10 and s_v10["comments"]:
        contrib_stream = s_v10.get("user_ids", b"") or s_v10.get("contributors", b"")
        s_v10["comments"] = decode_comment_dedup(s_v10["comments"], contrib_stream)

    return decode_layer1_v5(s_v10, _V10_CFG)


def _lzma_total(streams: dict[str, bytes]) -> int:
    return sum(len(lzma.compress(v, preset=6)) for v in streams.values() if v)


def main() -> None:
    import sys

    n_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    raw = Path("data/enwik8").read_bytes()[: n_mb * 1_000_000]
    print(f"=== Layer 1 V15 Ablation & Bit-Exact Verification ({n_mb} MB enwik8, LZMA-6) ===", flush=True)

    # Pre-compute V10 once so ablations are super fast!
    t0 = time.time()
    s_v10_base = encode_layer1_v5(raw, _V10_CFG, verbose=False)
    print(f"V10 base computed in {time.time()-t0:.1f}s (bodies={len(s_v10_base['bodies'])/1e6:.2f} MB)\n", flush=True)

    configs: list[tuple[str, Layer1V15Config]] = [
        ("V14d_baseline (byte)", Layer1V15Config(
            enable_a_an=False, enable_isbn10=False, enable_comment_dedup=False,
            enable_num_isolation=False, mode="byte",
        )),
        ("V15_byte +a/an", Layer1V15Config(
            enable_a_an=True, enable_isbn10=False, enable_comment_dedup=False,
            enable_num_isolation=False, mode="byte",
        )),
        ("V15_byte +a/an+isbn10", Layer1V15Config(
            enable_a_an=True, enable_isbn10=True, enable_comment_dedup=False,
            enable_num_isolation=False, mode="byte",
        )),
        ("V15_byte +a/an+isbn+cmt", Layer1V15Config(
            enable_a_an=True, enable_isbn10=True, enable_comment_dedup=True,
            enable_num_isolation=False, mode="byte",
        )),
        ("V15_byte ALL (+numiso)", Layer1V15Config(
            enable_a_an=True, enable_isbn10=True, enable_comment_dedup=True,
            enable_num_isolation=True, mode="byte",
        )),
        ("V15_tok_16k (old V15)", Layer1V15Config(
            enable_a_an=False, enable_isbn10=False, enable_comment_dedup=False,
            enable_num_isolation=True, mode="token", vocab_size=16384, n_phrase_merges=4096,
        )),
        ("V15_tok_16k FULL NEW", Layer1V15Config(
            enable_a_an=True, enable_isbn10=True, enable_comment_dedup=True,
            enable_num_isolation=True, mode="token", vocab_size=16384, n_phrase_merges=4096,
        )),
    ]

    base_lz = None
    for name, cfg in configs:
        t1 = time.time()
        streams = encode_layer1_v15(raw, cfg, verbose=False)
        enc_s = time.time() - t1

        t2 = time.time()
        restored = decode_layer1_v15(streams, cfg)
        dec_s = time.time() - t2
        assert restored == raw, f"BIT-EXACT FAIL on {name}!"

        tot_lz = _lzma_total(streams)
        if base_lz is None:
            base_lz = tot_lz
        delta = tot_lz - base_lz
        bpb = tot_lz * 8.0 / len(raw)

        if cfg.mode == "byte":
            stream_info = f"bodies={len(streams['bodies'])/1e6:5.2f}MB"
        else:
            itemsize, n_toks = struct.unpack("<BI", streams["tokens_meta"])
            dtype = np.uint16 if itemsize == 2 else np.uint32
            toks = np.frombuffer(streams["tokens"], dtype=dtype, count=n_toks)
            h0 = token_entropy_h0(toks, cfg.vocab_size)
            stream_info = f"N={n_toks:,} ({len(raw)/n_toks:.2f}B/tok, H0={h0:.2f}b)"

        print(
            f"  {name:<26} | {tot_lz:>10,} B ({bpb:.4f} bpb) | {delta:>+8,} B | "
            f"{stream_info:<34} | enc={enc_s:.1f}s dec={dec_s:.1f}s [EXACT]",
            flush=True,
        )


if __name__ == "__main__":
    main()
