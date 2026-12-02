"""Deep 100 MB forensic X-ray of V9's remaining bodies stream on enwik8.

Finds the exact remaining byte/entropy hogs AFTER Layer 1 V9 so every Layer 1 v5
transform targets real megabytes instead of guesswork.
"""

from __future__ import annotations

import collections
import re
import time
from pathlib import Path

from .layer1_transform import Layer1Config, encode_layer1


def main() -> None:
    t0 = time.time()
    raw = Path("data/enwik8").read_bytes()
    print(f"Running V5 encode on full {len(raw):,} B (100 MB) enwik8...", flush=True)
    streams = encode_layer1(raw, Layer1Config())
    bodies = streams["bodies"].decode("utf-8", errors="surrogateescape")
    b_bytes = len(streams["bodies"])
    print(f"V5 bodies size: {b_bytes:,} B ({b_bytes/len(raw):.2%} of raw) [{time.time()-t0:.1f}s]\n", flush=True)

    # 1. HTML entities STILL in bodies (V5 hasn't folded these yet!)
    entities = collections.Counter(re.findall(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]{2,8});", bodies))
    ent_bytes = sum(len(k) * v for k, v in entities.items())
    print(f"1. HTML Entities: {sum(entities.values()):,} hits, {ent_bytes:,} B raw ({ent_bytes/1e6:.2f} MB)")
    print("   Top 10:", entities.most_common(10), flush=True)

    # 2. Linked Years [[YYYY]] and Linked Dates [[Month DD]]
    year_links = re.findall(r"\[\[(1[0-9]{3}|20[0-2][0-9])\]\]", bodies)
    months = "January|February|March|April|May|June|July|August|September|October|November|December"
    date_links = re.findall(rf"\[\[(?:{months}) [1-3]?\d\]\]", bodies)
    yl_bytes = sum(len(x) + 4 for x in year_links)
    dl_bytes = sum(len(x) for x in date_links)
    print(f"\n2. Linked Years [[YYYY]]:  {len(year_links):,} hits, {yl_bytes:,} B raw ({yl_bytes/1e6:.2f} MB)")
    print(f"   Linked Dates [[Mon D]]: {len(date_links):,} hits, {dl_bytes:,} B raw ({dl_bytes/1e6:.2f} MB)", flush=True)

    # 3. Remaining un-folded piped links [[A|B]]
    rem_pipes = re.findall(r"\[\[([^\[\]\|\n]+)\|([^\[\]\|\n]+)\]\]", bodies)
    rem_pipe_bytes = sum(len(a) + len(b) + 5 for a, b in rem_pipes)
    # Check how many have shared prefix >= 4 chars or shared word
    shared_pref = sum(1 for a, b in rem_pipes if len(a) >= 4 and len(b) >= 4 and a[:4].lower() == b[:4].lower())
    print(f"\n3. Remaining Piped Links: {len(rem_pipes):,} hits, {rem_pipe_bytes:,} B raw ({rem_pipe_bytes/1e6:.2f} MB)")
    print(f"   With >=4-char shared prefix: {shared_pref:,} ({shared_pref/max(1,len(rem_pipes)):.1%})", flush=True)

    # 4. Image / File links
    img_links = re.findall(r"\[\[(?:Image|File):[^\]\n]+\]\]", bodies)
    img_bytes = sum(len(x) for x in img_links)
    print(f"\n4. Image/File links:      {len(img_links):,} hits, {img_bytes:,} B raw ({img_bytes/1e6:.2f} MB)", flush=True)

    # 5. Repeated Section Headers == ... ==
    hdrs = collections.Counter(re.findall(r"^={2,4}\s*([^=\n]{2,40}?)\s*={2,4}\s*$", bodies, flags=re.M))
    hdr_bytes = sum((len(k) + 6) * v for k, v in hdrs.items())
    print(f"\n5. Section Headers:       {sum(hdrs.values()):,} hits ({len(hdrs):,} unique), ~{hdr_bytes:,} B raw")
    print("   Top 10:", hdrs.most_common(10), flush=True)

    # 6. Wiki markup tokens (''', '', [[, ]], {{, }}, ==, \n*, \n|, etc.)
    for pat_name, pat in [
        ("Bold '''", r"'''"),
        ("Italic ''", r"(?<!')''(?!')"),
        ("Open link [[", r"\[\["),
        ("Close link ]]", r"\]\]"),
        ("Open tmpl {{", r"\{\{"),
        ("Close tmpl }}", r"\}\}"),
        ("Bullet \\n* ", r"\n\* "),
        ("Table row \\n|-", r"\n\|-"),
        ("XML <ref>/<br>/etc", r"&lt;/?(?:br|ref|sup|sub|small|div|span|table|tr|td|th|center|math|blockquote|code|nowiki)[^&]*?&gt;"),
    ]:
        cnt = len(re.findall(pat, bodies))
        print(f"   Markup {pat_name:18s}: {cnt:>9,} hits", flush=True)

    # 7. Non-ASCII UTF-8 bytes
    non_ascii = sum(1 for b in streams["bodies"] if b >= 128)
    print(f"\n7. Non-ASCII UTF-8 bytes in bodies: {non_ascii:,} B ({non_ascii/b_bytes:.2%})", flush=True)

    # 8. Interwiki language distribution & cognates
    iws = streams["iws"].decode("utf-8", errors="surrogateescape").splitlines()
    iw_at = sum(1 for x in iws if x.endswith(":@"))
    iw_pref = sum(1 for x in iws if ":\x01" in x)
    print(f"\n8. Interwikis total: {len(iws):,} | exact=@: {iw_at:,} ({iw_at/max(1,len(iws)):.1%}) | prefix: {iw_pref:,} ({iw_pref/max(1,len(iws)):.1%})", flush=True)

    # 9. Top 20 most frequent words & word-pairs (to quantify WRT/BPE headroom)
    words = collections.Counter(re.findall(r"[A-Za-z]{4,}", bodies))
    top1000_chars = sum(len(w) * c for w, c in words.most_common(1000))
    print(f"\n9. Top-1000 4+ letter words cover: {top1000_chars:,} B ({top1000_chars/b_bytes:.1%} of bodies)", flush=True)
    print(f"\nAudit complete in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
