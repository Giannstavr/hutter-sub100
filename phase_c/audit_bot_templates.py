"""Bomb 2 Deep Audit: Mine EVERY Bot-Generated Template & Repetitive Article Family in 100 MB enwik8.

Systematically discovers both known and UNKNOWN machine-generated / templated
Wikipedia article families beyond cmix-neif 2.0's US Census 2000 transform,
measuring raw bytes, article counts, and exact LZMA-6 compressed byte footprint
(projected to 1 GB enwik9).
"""

from __future__ import annotations

import collections
import lzma
import re
import time
from pathlib import Path

_PAGE_RE = re.compile(rb"<page>(.*?)</page>", re.DOTALL)
_TITLE_RE = re.compile(rb"<title>(.*?)</title>", re.DOTALL)
_TEXT_RE = re.compile(rb"<text[^>]*>(.*?)</text>", re.DOTALL)
_TPL_RE = re.compile(rb"\{\{\s*([A-Za-z0-9 _\-/]{2,40})")
_YEAR_TITLE_RE = re.compile(rb"^(?:\d{1,4}(?: BC)?|\d{3}0s|January|February|March|April|May|June|July|August|September|October|November|December) ?\d{0,2}$")
_SKELETON_NUM_RE = re.compile(rb"\d+(?:[.,]\d+)*")
_SKELETON_LINK_RE = re.compile(rb"\[\[[^\]]{1,60}\]\]")


def classify_article(title: bytes, text: bytes) -> list[str]:
    tags: list[str] = []
    if text[:12].upper().startswith(b"#REDIRECT"):
        return ["redirect"]
    # 1. US Census 2000 (cmix-neif 2.0 anchor!)
    if b"United States Census Bureau" in text or b"As of the [[census]] of [[2000]]" in text or b"As of the census of 2000" in text:
        tags.append("us_census_2000_(already_in_neif2)")
    # 2. Year / Date / Calendar lists
    if _YEAR_TITLE_RE.match(title) or b"==Events==" in text or b"== Events ==" in text or b"==Births==" in text or b"== Births ==" in text:
        tags.append("year_date_calendar_lists")
    # 3. Taxobox / Biology species
    if b"Taxobox" in text or b"taxobox" in text or b"Binomial name" in text:
        tags.append("biology_taxobox")
    # 4. Infoboxes (general)
    if b"{{Infobox" in text or b"{{infobox" in text:
        tags.append("infobox_articles")
    # 5. Wikitable / structured tables
    if b"{|" in text and text.count(b"\n|-") >= 5:
        tags.append("heavy_wikitable_5plus_rows")
    # 6. Disambiguation pages
    if b"{{disambig" in text.lower() or b"may refer to:" in text:
        tags.append("disambiguation")
    # 7. French / Italian / Polish / German geo bot articles
    if b"is a [[commune in France|commune]]" in text or b"is a commune in the" in text:
        tags.append("french_communes")
    if b"is a ''[[comune]]''" in text or b"comune in the Province of" in text:
        tags.append("italian_comuni")
    if b"[[Gmina" in text or b"gmina" in text.lower():
        tags.append("polish_gminas")
    # 8. Astronomy / Asteroids / NGC / Stars
    if b"asteroid" in text.lower() and (b"Perihelion" in text or b"Orbital period" in text or b"Main belt" in text.lower()):
        tags.append("astronomy_asteroids")
    # 9. Music albums / Discographies / Filmographies / Sports tables
    if b"==Track listing==" in text or b"== Track listing ==" in text or b"Infobox Album" in text:
        tags.append("music_albums")
    if b"==Filmography==" in text or b"== Filmography ==" in text or b"Infobox Film" in text:
        tags.append("film_filmography")
    # 10. Succession boxes & Navboxes
    if b"{{s-start}}" in text or b"{{start box}}" in text:
        tags.append("succession_boxes")
    # 11. List of ... articles
    if title.startswith(b"List of "):
        tags.append("list_of_articles")
    # 12. Heavy bullet-list articles (>= 30 bullet lines)
    if text.count(b"\n* ") + text.count(b"\n*[[") >= 30:
        tags.append("heavy_bullet_lists_30plus")
    # 13. Chemical / Elements / Compounds
    if b"Infobox Chemical" in text or b"Atomic number" in text or b"CAS number" in text:
        tags.append("chemistry_infobox")
    return tags


def main() -> None:
    t0 = time.time()
    raw = Path("data/enwik8").read_bytes()
    print(f"=== BOMB 2 DEEP TEMPLATE & BOT-ARTICLE AUDIT ({len(raw)/1e6:.1f} MB enwik8) ===\n", flush=True)

    family_bytes: dict[str, int] = collections.defaultdict(int)
    family_count: dict[str, int] = collections.defaultdict(int)
    family_blobs: dict[str, bytearray] = collections.defaultdict(bytearray)
    tpl_counts: collections.Counter[bytes] = collections.Counter()
    skeleton_counts: collections.Counter[bytes] = collections.Counter()
    skeleton_bytes: collections.Counter[bytes] = collections.Counter()

    n_pages = 0
    total_text_bytes = 0
    for m in _PAGE_RE.finditer(raw):
        n_pages += 1
        page = m.group(1)
        tm = _TITLE_RE.search(page)
        xm = _TEXT_RE.search(page)
        if not tm or not xm:
            continue
        title = tm.group(1)
        text = xm.group(1)
        tlen = len(text)
        total_text_bytes += tlen

        for tag in classify_article(title, text):
            family_count[tag] += 1
            family_bytes[tag] += tlen
            if len(family_blobs[tag]) < 8_000_000:
                family_blobs[tag].extend(text)
                family_blobs[tag].append(10)

        for tm2 in _TPL_RE.finditer(text):
            tpl_counts[tm2.group(1).strip()] += 1

        # Discover UNKNOWN bot families via normalized opening sentence skeleton!
        if not text[:12].upper().startswith(b"#REDIRECT") and tlen >= 150:
            head = text[:220].replace(b"\n", b" ")
            skel = _SKELETON_LINK_RE.sub(b"[[L]]", head)
            skel = _SKELETON_NUM_RE.sub(b"#", skel)
            # Take first 80 bytes of normalized skeleton after stripping bold title
            idx = skel.find(b"''' ")
            if idx != -1 and idx < 60:
                skel = skel[idx + 4 : idx + 84]
            else:
                skel = skel[:80]
            skeleton_counts[skel] += 1
            skeleton_bytes[skel] += tlen

    print(f"Scanned {n_pages:,} pages ({total_text_bytes/1e6:.2f} MB text) in {time.time()-t0:.1f}s\n", flush=True)

    print("1) ARTICLE FAMILIES (Sorted by Raw Bytes in 100 MB enwik8):")
    print(f"{'Family':<36} {'Pages':>7} {'Raw MB':>8} {'% Text':>7} {'LZMA bpb':>9} {'Est 1GB Raw':>12}")
    print("-" * 86)
    for tag, rb in sorted(family_bytes.items(), key=lambda x: -x[1]):
        blob = bytes(family_blobs[tag])
        c_sz = len(lzma.compress(blob, preset=6)) if blob else 0
        bpb = (c_sz * 8.0 / len(blob)) if blob else 0.0
        print(
            f"{tag:<36} {family_count[tag]:>7,} {rb/1e6:>8.2f} {rb/total_text_bytes*100:>6.1f}% "
            f"{bpb:>9.3f} {rb*10/1e6:>10.1f} MB",
            flush=True,
        )

    print("\n2) TOP 25 MEDIAWIKI TEMPLATES (`{{...}}` occurrences in 100 MB enwik8):", flush=True)
    for tpl, cnt in tpl_counts.most_common(25):
        print(f"  {cnt:>7,}x  {{{{{tpl.decode('utf-8', errors='replace')}}}}}", flush=True)

    print("\n3) TOP 20 AUTO-DISCOVERED REPETITIVE OPENING SKELETONS (Potential Hidden Bot Families!):", flush=True)
    for skel, rb in skeleton_bytes.most_common(20):
        cnt = skeleton_counts[skel]
        if cnt < 5:
            continue
        s_txt = skel.decode("utf-8", errors="replace").replace("\r", "")
        print(f"  {cnt:>5,} pages | {rb/1e6:>6.2f} MB raw | {s_txt}", flush=True)


if __name__ == "__main__":
    main()
