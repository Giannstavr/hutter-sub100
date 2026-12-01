"""Deep structural forensics on enwik8 (first 100 MB of enwik9).

Profiles every major structural layer of Wikipedia XML to uncover exact
unexploited lossless compression opportunities beyond fx2-cmix's phda9 + WRT.
"""

from __future__ import annotations

import collections
import re
import time
from pathlib import Path


def main() -> None:
    t0 = time.time()
    path = Path("data/enwik8")
    raw_bytes = path.read_bytes()
    text = raw_bytes.decode("utf-8", errors="replace")
    total_bytes = len(raw_bytes)
    print(f"Loaded {path}: {total_bytes:,} bytes ({total_bytes / 1e6:.2f} MB)\n")

    # 1. Page-level breakdown
    pages = re.findall(r"  <page>.*?</page>", text, flags=re.S)
    print(f"Total complete <page> blocks: {len(pages):,}")

    n_redirects = 0
    redirect_bytes = 0
    title_bytes = 0
    meta_bytes = 0
    comment_bytes = 0
    body_bytes = 0

    user_id_pairs: dict[str, set[str]] = collections.defaultdict(set)
    id_user_pairs: dict[str, set[str]] = collections.defaultdict(set)
    n_contributors_with_id = 0
    n_contributors_ip = 0
    contrib_id_total_bytes = 0
    comments_counter: collections.Counter[str] = collections.Counter()

    # Track interwiki title-match savings
    interwiki_total = 0
    interwiki_exact_title = 0
    interwiki_exact_saved_bytes = 0

    # Track wikilinks, categories, templates, tables, URLs, headings, boilerplate
    cat_bytes = 0
    cat_count = 0
    link_bytes = 0
    link_count = 0
    piped_link_count = 0
    piped_case_or_prefix = 0
    template_bytes = 0
    template_count = 0
    url_bytes = 0
    url_count = 0
    heading_bytes = 0
    heading_count = 0
    table_bytes = 0
    table_count = 0
    digit_bytes = 0

    # Boilerplate detectors
    rambot_pages = 0
    rambot_bytes = 0

    re_title = re.compile(r"<title>(.*?)</title>")
    re_comment = re.compile(r"<comment>(.*?)</comment>", flags=re.S)
    re_contrib = re.compile(r"<contributor>(.*?)</contributor>", flags=re.S)
    re_uname = re.compile(r"<username>(.*?)</username>")
    re_uid = re.compile(r"<id>(\d+)</id>")
    re_ip = re.compile(r"<ip>(.*?)</ip>")
    re_text = re.compile(r"<text[^>]*>(.*?)</text>", flags=re.S)
    re_interwiki = re.compile(r"^\[\[([a-z]{2,3}(?:-[a-z]+)?):([^\]]+)\]\]$", flags=re.M)
    re_cat = re.compile(r"\[\[Category:[^\]]+\]\]")
    re_link = re.compile(r"\[\[([^\[\]]+)\]\]")
    re_tmpl = re.compile(r"\{\{[^{}]*\}\}")
    re_url = re.compile(r"https?://[^\s\]\|<>\"']+")
    re_heading = re.compile(r"^={2,6}[^\n=]+={2,6}\s*$", flags=re.M)
    re_table = re.compile(r"\{\|.*?\|\}", flags=re.S)
    re_digits = re.compile(r"\d+")

    for page in pages:
        m_title = re_title.search(page)
        title = m_title.group(1) if m_title else ""
        title_bytes += len(title.encode("utf-8"))

        m_text = re_text.search(page)
        body = m_text.group(1) if m_text else ""
        b_len = len(body.encode("utf-8"))
        body_bytes += b_len
        meta_bytes += len(page.encode("utf-8")) - b_len

        if body.lstrip().lower().startswith("#redirect"):
            n_redirects += 1
            redirect_bytes += len(page.encode("utf-8"))

        if "According to the United States Census Bureau" in body or "is a town located in" in body or "is a city located in" in body:
            rambot_pages += 1
            rambot_bytes += b_len

        m_com = re_comment.search(page)
        if m_com:
            c = m_com.group(1)
            comment_bytes += len(c.encode("utf-8")) + len("<comment></comment>")
            comments_counter[c] += 1

        m_con = re_contrib.search(page)
        if m_con:
            cblock = m_con.group(1)
            mu = re_uname.search(cblock)
            mid = re_uid.search(cblock)
            mip = re_ip.search(cblock)
            if mu and mid:
                n_contributors_with_id += 1
                u, uid = mu.group(1), mid.group(1)
                user_id_pairs[u].add(uid)
                id_user_pairs[uid].add(u)
                contrib_id_total_bytes += len(f"        <id>{uid}</id>\n")
            elif mip:
                n_contributors_ip += 1

        # Interwiki links exact title match
        for m in re_interwiki.finditer(body):
            interwiki_total += 1
            if m.group(2) == title:
                interwiki_exact_title += 1
                interwiki_exact_saved_bytes += len(title.encode("utf-8"))

        # Categories
        for m in re_cat.finditer(body):
            cat_count += 1
            cat_bytes += len(m.group(0).encode("utf-8"))

        # Wikilinks
        for m in re_link.finditer(body):
            link_count += 1
            s = m.group(0)
            link_bytes += len(s.encode("utf-8"))
            inner = m.group(1)
            if "|" in inner:
                piped_link_count += 1
                lhs, rhs = inner.split("|", 1)
                if rhs and (lhs.lower() == rhs.lower() or lhs.lower().startswith(rhs.lower()) or rhs.lower().startswith(lhs.lower())):
                    piped_case_or_prefix += 1

        # Templates (non-nested leaf pass)
        for m in re_tmpl.finditer(body):
            template_count += 1
            template_bytes += len(m.group(0).encode("utf-8"))

        # URLs
        for m in re_url.finditer(body):
            url_count += 1
            url_bytes += len(m.group(0).encode("utf-8"))

        # Headings
        for m in re_heading.finditer(body):
            heading_count += 1
            heading_bytes += len(m.group(0).encode("utf-8"))

        # Tables
        for m in re_table.finditer(body):
            table_count += 1
            table_bytes += len(m.group(0).encode("utf-8"))

        # Digits
        for m in re_digits.finditer(body):
            digit_bytes += len(m.group(0))

    # Check username <-> id bijection exactness
    non_bijective_users = sum(1 for v in user_id_pairs.values() if len(v) > 1)
    non_bijective_ids = sum(1 for v in id_user_pairs.values() if len(v) > 1)

    print("=== 1. METADATA & XML ANATOMY ===")
    print(f"Total XML metadata bytes:       {meta_bytes:>11,} ({meta_bytes/total_bytes:6.2%})")
    print(f"Total <text> body bytes:        {body_bytes:>11,} ({body_bytes/total_bytes:6.2%})")
    print(f"Redirects:                      {n_redirects:>11,} pages ({redirect_bytes:,} B)")
    print(f"Contributors (user+id):         {n_contributors_with_id:>11,} (unique users: {len(user_id_pairs):,})")
    print(f"  -> Bijection violations:      users->multi-id={non_bijective_users}, id->multi-user={non_bijective_ids}")
    print(f"  -> Redundant <id> occurrences:{n_contributors_with_id - len(user_id_pairs):>11,} (~{contrib_id_total_bytes:,} B raw)")
    print(f"Contributors (anonymous IP):    {n_contributors_ip:>11,}")
    print(f"<comment> tags (NOT in phda9!): {sum(comments_counter.values()):>11,} ({comment_bytes:,} B, {len(comments_counter):,} unique)")
    print("  Top 8 comments:", comments_counter.most_common(8))

    print("\n=== 2. WIKI SYNTAX & STRUCTURAL LAYERS (RAW BYTES IN BODY) ===")
    print(f"Wikilinks [[...]]:              {link_count:>11,} ({link_bytes:>11,} B | {link_bytes/total_bytes:5.2%})")
    print(f"  -> Piped [[A|B]]:             {piped_link_count:>11,} (case/prefix redundant: {piped_case_or_prefix:,} = {piped_case_or_prefix/max(1,piped_link_count):5.1%})")
    print(f"Categories [[Category:...]]:    {cat_count:>11,} ({cat_bytes:>11,} B | {cat_bytes/total_bytes:5.2%})")
    print(f"Interwiki [[xx:...]]:           {interwiki_total:>11,} (exact == <title>: {interwiki_exact_title:,} = {interwiki_exact_title/max(1,interwiki_total):5.1%}, {interwiki_exact_saved_bytes:,} B raw)")
    print(f"Templates {{{{...}}}} (leaf):       {template_count:>11,} ({template_bytes:>11,} B | {template_bytes/total_bytes:5.2%})")
    print(f"Wiki Tables {{|...|}}:           {table_count:>11,} ({table_bytes:>11,} B | {table_bytes/total_bytes:5.2%})")
    print(f"URLs (http/https):              {url_count:>11,} ({url_bytes:>11,} B | {url_bytes/total_bytes:5.2%})")
    print(f"Headings (== ... ==):           {heading_count:>11,} ({heading_bytes:>11,} B | {heading_bytes/total_bytes:5.2%})")
    print(f"Pure digits in body:            {digit_bytes:>11,} B ({digit_bytes/total_bytes:5.2%})")
    print(f"US Census / Rambot pages:       {rambot_pages:>11,} pages ({rambot_bytes:,} B)")
    print(f"\nElapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
