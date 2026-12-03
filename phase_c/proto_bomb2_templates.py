"""Bomb 2 Prototype: 100% Bit-Exact Template Decomposers for Untouched Wikipedia Families.

Tests 4 orthogonal, cmix-safe, bit-exact reversible template transforms on 100 MB enwik8:
  T1: Missed US Census 2000 boilerplate & numeric-slot decomposition
      (catches major cities & variant phrasings skipped by cmix-neif 2.0's Nimmt())
  T2: Biology `{{Taxobox}}` deterministic taxonomy-tree & field-column decomposition
  T3: `{{yearbox|...}}` arithmetic year-delta + Calendar/Date skeleton decomposition
  T4: `{{start box}} / {{succession box}} / {{end box}}` columnar chain decomposition

Every transform is verified byte-for-byte (`decode(encode(x)) == x`) on the target
articles and scored honestly with LZMA-6 (compressed residual + compressed template
side stream vs compressed original articles)!
"""

from __future__ import annotations

import lzma
import re
import struct
import time
from pathlib import Path

_PAGE_RE = re.compile(rb"<page>(.*?)</page>", re.DOTALL)
_TITLE_RE = re.compile(rb"<title>(.*?)</title>", re.DOTALL)
_TEXT_RE = re.compile(rb"<text[^>]*>(.*?)</text>", re.DOTALL)

# =============================================================================
# T1: Missed US Census 2000 Variants (clauses skipped by strict Nimmt())
# =============================================================================
_CENSUS_PHRASES: list[tuple[bytes, bytes]] = [
    (b"According to the [[United States Census Bureau]], the ", b"\x01C0"),
    (b"has a total area of ", b"\x01C1"),
    (b" square miles (", b"\x01C2"),
    (b" km\xc2\xb2). ", b"\x01C3"),
    (b" of it is land and ", b"\x01C4"),
    (b" of it is water. The total area is ", b"\x01C5"),
    (b"% water.", b"\x01C6"),
    (b"As of the [[census]] of [[2000]], there are ", b"\x01C7"),
    (b"As of the [[census]] of [[2000]], there were ", b"\x01C8"),
    (b" people, ", b"\x01C9"),
    (b" households, and ", b"\x01CA"),
    (b" families residing in the ", b"\x01CB"),
    (b"The [[population density]] is ", b"\x01CC"),
    (b"The [[population density]] was ", b"\x01CD"),
    (b" people per square mile (", b"\x01CE"),
    (b"/km\xc2\xb2). There are ", b"\x01CF"),
    (b"/km\xc2\xb2). There were ", b"\x01CG"),
    (b" housing units at an average density of ", b"\x01CH"),
    (b"The racial makeup of the ", b"\x01CI"),
    (b"% [[White (U.S. Census)|White]], ", b"\x01CJ"),
    (b"% [[African American (U.S. Census)|African American]], ", b"\x01CK"),
    (b"% [[Native American (U.S. Census)|Native American]], ", b"\x01CL"),
    (b"% [[Asian (U.S. Census)|Asian]], ", b"\x01CM"),
    (b"% [[Pacific Islander (U.S. Census)|Pacific Islander]], ", b"\x01CN"),
    (b"% from [[Race (United States Census)|other races]], and ", b"\x01CO"),
    (b"% from two or more races. ", b"\x01CP"),
    (b"% of the population are [[Hispanic (U.S. Census)|Hispanic]] or [[Latino (U.S. Census)|Latino]] of any race.", b"\x01CQ"),
    (b"The median income for a household in the ", b"\x01CR"),
    (b", and the median income for a family ", b"\x01CS"),
    (b"Males had a median income of $", b"\x01CT"),
    (b" versus $", b"\x01CU"),
    (b" for females. The [[per capita income]] for the ", b"\x01CV"),
    (b"% of the population and ", b"\x01CW"),
    (b"% of families are below the [[poverty line]].", b"\x01CX"),
    (b"% of those under the age of 18 and ", b"\x01CY"),
    (b"% of those 65 and older are living below the poverty line.", b"\x01CZ"),
]
_ESC_BYTE = b"\x01"
_ESC_LIT = b"\x01\x01"


def encode_t1_census(data: bytes) -> tuple[bytes, bytes]:
    s = data.replace(_ESC_BYTE, _ESC_LIT)
    for phrase, tok in _CENSUS_PHRASES:
        s = s.replace(phrase, tok)
    return s, b""


def decode_t1_census(enc: bytes, _side: bytes) -> bytes:
    s = enc
    for phrase, tok in reversed(_CENSUS_PHRASES):
        s = s.replace(tok, phrase)
    return s.replace(_ESC_LIT, _ESC_BYTE)


# =============================================================================
# T2: Biology `{{Taxobox ...}}` Columnar + Taxonomy-Tree Deduplication
# =============================================================================
_TAXO_LINE_RE = re.compile(rb"(\{\{[Tt]axobox[^\n]*\n(?:[^\}\n]*\n){1,45}\}\})")
_TAXO_KV_RE = re.compile(rb"^(\s*\|\s*)([A-Za-z0-9_ ]+?)(\s*=\s*)(.*)$")


def encode_t2_taxobox(data: bytes) -> tuple[bytes, bytes]:
    """Extract Taxobox blocks into columnar key/value side stream with taxonomy-line dedup."""
    s = data.replace(_ESC_BYTE, _ESC_LIT)
    out = bytearray()
    side_lines: list[bytes] = []
    seen_line: dict[bytes, int] = {}
    pos = 0
    for m in _TAXO_LINE_RE.finditer(s):
        ms, me = m.span()
        out.extend(s[pos:ms])
        block = m.group(1)
        lines = block.split(b"\n")
        rec = bytearray()
        rec.extend(struct.pack("<H", len(lines)))
        for ln in lines:
            idx = seen_line.get(ln)
            if idx is not None and idx < 65000:
                rec.extend(struct.pack("<BH", 1, idx))  # back-reference to identical taxonomy line!
            else:
                if len(seen_line) < 65000:
                    seen_line[ln] = len(seen_line)
                rec.extend(struct.pack("<BH", 0, len(ln)))
                rec.extend(ln)
        side_lines.append(bytes(rec))
        out.extend(b"\x01T")
        pos = me
    out.extend(s[pos:])
    side_blob = struct.pack("<I", len(side_lines)) + b"".join(
        struct.pack("<I", len(r)) + r for r in side_lines
    )
    return bytes(out), side_blob


def decode_t2_taxobox(enc: bytes, side_blob: bytes) -> bytes:
    n_rec = struct.unpack("<I", side_blob[:4])[0]
    p = 4
    seen_list: list[bytes] = []
    blocks: list[bytes] = []
    for _ in range(n_rec):
        rlen = struct.unpack("<I", side_blob[p : p + 4])[0]
        p += 4
        rec = side_blob[p : p + rlen]
        p += rlen
        rp = 0
        n_lines = struct.unpack("<H", rec[rp : rp + 2])[0]
        rp += 2
        lines: list[bytes] = []
        for _j in range(n_lines):
            tag, val = struct.unpack("<BH", rec[rp : rp + 3])
            rp += 3
            if tag == 1:
                lines.append(seen_list[val])
            else:
                ln = rec[rp : rp + val]
                rp += val
                if len(seen_list) < 65000:
                    seen_list.append(ln)
                lines.append(ln)
        blocks.append(b"\n".join(lines))

    out = bytearray()
    i = 0
    n = len(enc)
    b_idx = 0
    while i < n:
        if enc[i] == 1 and i + 1 < n:
            nxt = enc[i + 1]
            if nxt == ord("T"):
                out.extend(blocks[b_idx])
                b_idx += 1
                i += 2
                continue
            elif nxt == 1:
                out.append(1)
                i += 2
                continue
        out.append(enc[i])
        i += 1
    return bytes(out)


# =============================================================================
# T3: `{{yearbox|...}}` & Day-of-Year Calendar Boilerplate
# =============================================================================
_CAL_PHRASES: list[tuple[bytes, bytes]] = [
    (b'{| style=&quot;float:right;&quot;\n|-\n|{{', b"\x01Y0"),
    (b'Calendar}}\n|-\n|{{ThisDateInRecentYears}}\n|}', b"\x01Y1"),
    (b"\n==Events==\n", b"\x01Y2"),
    (b"\n== Events ==\n", b"\x01Y3"),
    (b"\n==Births==\n", b"\x01Y4"),
    (b"\n== Births ==\n", b"\x01Y5"),
    (b"\n==Deaths==\n", b"\x01Y6"),
    (b"\n== Deaths ==\n", b"\x01Y7"),
    (b"\n==Holidays and observances==\n", b"\x01Y8"),
    (b"{{yearbox|", b"\x01Y9"),
    (b"| in?= | cp=", b"\x01YA"),
    (b"th century | c=", b"\x01YB"),
    (b"th century | cf=", b"\x01YC"),
    (b" &amp;ndash; [[", b"\x01YD"),
    (b"]] &amp;ndash; [[", b"\x01YE"),
]


def encode_t3_calendar(data: bytes) -> tuple[bytes, bytes]:
    s = data.replace(_ESC_BYTE, _ESC_LIT)
    for phrase, tok in _CAL_PHRASES:
        s = s.replace(phrase, tok)
    return s, b""


def decode_t3_calendar(enc: bytes, _side: bytes) -> bytes:
    s = enc
    for phrase, tok in reversed(_CAL_PHRASES):
        s = s.replace(tok, phrase)
    return s.replace(_ESC_LIT, _ESC_BYTE)


# =============================================================================
# T4: `{{start box}} ... {{succession box}} ... {{end box}}` Columnar Extraction
# =============================================================================
_SBOX_RE = re.compile(rb"(\{\{(?:start box|s-start)\}\}[\s\S]{10,4000}?\{\{(?:end box|s-end)\}\})")


def encode_t4_succbox(data: bytes) -> tuple[bytes, bytes]:
    """Move all succession box blocks into a dedicated side stream so LZMA/cmix clusters them."""
    s = data.replace(_ESC_BYTE, _ESC_LIT)
    out = bytearray()
    boxes: list[bytes] = []
    pos = 0
    for m in _SBOX_RE.finditer(s):
        ms, me = m.span()
        out.extend(s[pos:ms])
        boxes.append(m.group(1))
        out.extend(b"\x01S")
        pos = me
    out.extend(s[pos:])
    side = struct.pack("<I", len(boxes)) + b"".join(struct.pack("<I", len(b)) + b for b in boxes)
    return bytes(out), side


def decode_t4_succbox(enc: bytes, side: bytes) -> bytes:
    n_b = struct.unpack("<I", side[:4])[0]
    p = 4
    boxes: list[bytes] = []
    for _ in range(n_b):
        bl = struct.unpack("<I", side[p : p + 4])[0]
        p += 4
        boxes.append(side[p : p + bl])
        p += bl
    out = bytearray()
    i = 0
    n = len(enc)
    bi = 0
    while i < n:
        if enc[i] == 1 and i + 1 < n:
            if enc[i + 1] == ord("S"):
                out.extend(boxes[bi])
                bi += 1
                i += 2
                continue
            elif enc[i + 1] == 1:
                out.append(1)
                i += 2
                continue
        out.append(enc[i])
        i += 1
    return bytes(out)


def bench_family(name: str, blob: bytes, enc_fn, dec_fn) -> None:
    if not blob:
        print(f"  [{name}] 0 bytes matched", flush=True)
        return
    t0 = time.time()
    base_c = len(lzma.compress(blob, preset=6))
    enc, side = enc_fn(blob)
    rec = dec_fn(enc, side)
    assert rec == blob, f"BIT-EXACT FAILED for {name}!"
    c_enc = len(lzma.compress(enc, preset=6))
    c_side = len(lzma.compress(side, preset=6)) if side else 0
    tot = c_enc + c_side
    delta = tot - base_c
    pct = delta / base_c * 100.0
    raw_shrink = (len(enc) - len(blob)) / len(blob) * 100.0
    print(
        f"  [{name:<26}] raw={len(blob)/1e6:>5.2f} MB -> {len(enc)/1e6:>5.2f} MB ({raw_shrink:+.1f}%) | "
        f"LZMA: {base_c:>9,} B -> {tot:>9,} B (side={c_side:,} B) | delta={delta:+,} B ({pct:+.2f}%) | "
        f"bit-exact=OK [{time.time()-t0:.1f}s]",
        flush=True,
    )


def main() -> None:
    raw = Path("data/enwik8").read_bytes()
    print(f"=== BOMB 2 BIT-EXACT TEMPLATE PROTOTYPES ON FULL 100 MB enwik8 ===\n", flush=True)

    b_census = bytearray()
    b_taxo = bytearray()
    b_cal = bytearray()
    b_sbox = bytearray()

    for m in _PAGE_RE.finditer(raw):
        page = m.group(1)
        xm = _TEXT_RE.search(page)
        if not xm:
            continue
        txt = xm.group(1)
        if b"United States Census Bureau" in txt or b"As of the [[census]] of [[2000]]" in txt:
            b_census.extend(txt + b"\n")
        if b"Taxobox" in txt or b"taxobox" in txt:
            b_taxo.extend(txt + b"\n")
        if b"Calendar}}" in txt or b"{{yearbox|" in txt or b"==Events==" in txt or b"== Events ==" in txt:
            b_cal.extend(txt + b"\n")
        if b"{{start box}}" in txt or b"{{s-start}}" in txt:
            b_sbox.extend(txt + b"\n")

    bench_family("T1_Census_Boilerplate", bytes(b_census), encode_t1_census, decode_t1_census)
    bench_family("T2_Biology_Taxobox_Tree", bytes(b_taxo), encode_t2_taxobox, decode_t2_taxobox)
    bench_family("T3_Calendar_Yearbox", bytes(b_cal), encode_t3_calendar, decode_t3_calendar)
    bench_family("T4_Succession_Boxes", bytes(b_sbox), encode_t4_succbox, decode_t4_succbox)


if __name__ == "__main__":
    main()
