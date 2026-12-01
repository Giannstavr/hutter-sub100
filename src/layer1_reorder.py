"""Layer 1 v4: Decoupled Link-Graph + Category Semantic Article Reordering.

Key innovation over fx2-cmix's article_reorder.h:
- fx2-cmix reorders raw XML articles BEFORE metadata extraction, which scrambles
  <page><id>, <revision><id>, and <timestamp> into random order.
- We DECOUPLE them: XML metadata stays in original monotonic order, while ONLY
  article content (titles, bodies, categories, interwikis, URLs) is reordered
  along a fast Greedy Nearest-Neighbor TSP chain over (categories + wikilinks +
  title/rare words). A compact inverse permutation restores exact XML bit-for-bit.
"""

from __future__ import annotations

import collections
import lzma
import math
import re
import struct
import time
from pathlib import Path

from .layer1_transform import (
    Layer1Config,
    _decode_zigzag_varint,
    _encode_zigzag_varint,
    decode_layer1,
    encode_layer1,
)

_LINK_RE = re.compile(r"\[\[([^\[\]\|\n]{3,50})(?:\|[^\[\]\n]*)?\]\]")
_WORD_RE = re.compile(r"[A-Za-z]{4,24}")


def compute_semantic_order(
    titles: list[str],
    bodies: list[str],
    cats_per_page: list[list[str]],
    verbose: bool = True,
) -> list[int]:
    """Fast inverted-index Greedy Nearest-Neighbor TSP ordering over articles."""
    n = len(bodies)
    if n <= 2:
        return list(range(n))

    t0 = time.time()
    if verbose:
        print(f"  Building link-graph + category + rare-word index for {n:,} articles...", flush=True)

    # Extract weighted feature sets per article
    doc_feats: list[dict[str, float]] = []
    df: collections.Counter[str] = collections.Counter()

    for i in range(n):
        feats: dict[str, float] = {}
        # 1. Categories (highest topical signal)
        for c in cats_per_page[i]:
            k = "C:" + c.split("|", 1)[0].strip().lower()
            feats[k] = 4.0

        # 2. Title words
        for w in _WORD_RE.findall(titles[i]):
            wl = "T:" + w.lower()
            feats[wl] = max(feats.get(wl, 0.0), 3.0)

        # 3. Outgoing wikilinks in first 6000 chars
        snippet = bodies[i][:6000]
        for lnk in _LINK_RE.findall(snippet)[:60]:
            kl = "L:" + lnk.lower()
            feats[kl] = max(feats.get(kl, 0.0), 2.0)

        # 4. Rare-ish body words in first 2500 chars
        word_counts = collections.Counter(w.lower() for w in _WORD_RE.findall(snippet[:2500]))
        for w, cnt in word_counts.most_common(35):
            kw = "W:" + w
            if kw not in feats:
                feats[kw] = 1.0 + 0.2 * min(cnt, 5)

        doc_feats.append(feats)
        for k in feats:
            df[k] += 1

    # Prune overly common features (stop-words / ubiquitous links) & singletons
    max_df = max(10, int(0.15 * n))
    idf: dict[str, float] = {}
    for k, c in df.items():
        if 2 <= c <= max_df:
            idf[k] = math.log((n + 1.0) / (c + 1.0)) + 1.0

    # Build L2-normalized TF-IDF vectors + inverted index
    inv_idx: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
    norms_feats: list[list[tuple[str, float]]] = []
    for i, feats in enumerate(doc_feats):
        vec = [(k, w * idf[k]) for k, w in feats.items() if k in idf]
        # Keep top-48 highest TF-IDF features per doc for speed
        if len(vec) > 48:
            vec.sort(key=lambda x: -x[1])
            vec = vec[:48]
        norm = math.sqrt(sum(v * v for _, v in vec)) or 1.0
        normed = [(k, v / norm) for k, v in vec]
        norms_feats.append(normed)
        for k, v in normed:
            inv_idx[k].append((i, v))

    if verbose:
        print(f"  Index built ({len(inv_idx):,} features) in {time.time()-t0:.2f}s. Running greedy TSP chain...", flush=True)

    # Greedy nearest-neighbor chain
    visited = bytearray(n)
    order: list[int] = [0]
    visited[0] = 1
    next_unvisited = 1
    cur = 0
    report_every = max(1, n // 5)

    for step in range(1, n):
        scores: dict[int, float] = {}
        for k, w1 in norms_feats[cur]:
            postings = inv_idx[k]
            if len(postings) > 400:
                continue
            for doc_id, w2 in postings:
                if not visited[doc_id]:
                    scores[doc_id] = scores.get(doc_id, 0.0) + w1 * w2

        if scores:
            nxt = max(scores.items(), key=lambda x: x[1])[0]
        else:
            while next_unvisited < n and visited[next_unvisited]:
                next_unvisited += 1
            nxt = next_unvisited

        visited[nxt] = 1
        order.append(nxt)
        cur = nxt

        if verbose and step % report_every == 0:
            print(f"    TSP chain: {step:,}/{n:,} ({step/n:5.1%}) [{time.time()-t0:.1f}s]", flush=True)

    return order


def encode_layer1_reordered(raw_bytes: bytes, cfg: Layer1Config | None = None, verbose: bool = True) -> dict[str, bytes]:
    """Encode with Layer 1 V5 + decoupled semantic ordering of non-redirect articles."""
    if cfg is None:
        cfg = Layer1Config()
    streams = encode_layer1(raw_bytes, cfg)

    n_pages, n_chunks, n_explicit_uids, n_knots, n_urls, n_tables, n_templates = struct.unpack(
        "<IIIIIII", streams["header"]
    )
    if n_pages <= 2:
        streams["content_perm"] = b""
        return streams

    is_redirect = list(streams["is_redirect"])
    non_redir_page_idxs = [i for i, f in enumerate(is_redirect) if f == 0]
    n_nr = len(non_redir_page_idxs)
    if n_nr <= 2:
        streams["content_perm"] = b""
        return streams

    titles = streams["titles"].decode("utf-8", errors="surrogateescape").split("\n")
    bodies = streams["bodies"].decode("utf-8", errors="surrogateescape").split("\x00")
    tail_ops = streams["tail_ops"].decode("ascii").split("\n")
    tail_lead_nl = list(streams["tail_lead_nl"])
    all_cats = streams["cats"].decode("utf-8", errors="surrogateescape").split("\n") if streams["cats"] else []
    all_iws = streams["iws"].decode("utf-8", errors="surrogateescape").split("\n") if streams["iws"] else []
    url_domains = streams["url_domains"].decode("utf-8", errors="surrogateescape").split("\n") if n_urls else []
    url_paths = streams["url_paths"].decode("utf-8", errors="surrogateescape").split("\n") if n_urls else []

    # Slice cats, iws, urls per page so we can permute non-redirect articles cleanly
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

    # Slice URLs per non-redirect body
    urls_dom_by_nr: list[list[str]] = []
    urls_path_by_nr: list[list[str]] = []
    u_ptr = 0
    for b in bodies:
        nu = b.count("\x14")
        urls_dom_by_nr.append(url_domains[u_ptr : u_ptr + nu])
        urls_path_by_nr.append(url_paths[u_ptr : u_ptr + nu])
        u_ptr += nu

    nr_titles = [titles[i] for i in non_redir_page_idxs]
    nr_cats = [cats_by_page[i] for i in non_redir_page_idxs]

    # Compute greedy semantic TSP order over non-redirect articles (indices in 0..n_nr-1)
    perm = compute_semantic_order(nr_titles, bodies, nr_cats, verbose=verbose)

    # Apply permutation to non-redirect content columns ONLY (metadata stays untouched!)
    new_bodies = [bodies[k] for k in perm]
    new_url_domains = [d for k in perm for d in urls_dom_by_nr[k]]
    new_url_paths = [p for k in perm for p in urls_path_by_nr[k]]

    new_titles = list(titles)
    new_tail_ops = list(tail_ops)
    new_tail_lead_nl = list(tail_lead_nl)
    new_cats_by_page = list(cats_by_page)
    new_iws_by_page = list(iws_by_page)

    for slot, orig_k in enumerate(perm):
        dst_page = non_redir_page_idxs[slot]
        src_page = non_redir_page_idxs[orig_k]
        new_titles[dst_page] = titles[src_page]
        new_tail_ops[dst_page] = tail_ops[src_page]
        new_tail_lead_nl[dst_page] = tail_lead_nl[src_page]
        new_cats_by_page[dst_page] = cats_by_page[src_page]
        new_iws_by_page[dst_page] = iws_by_page[src_page]

    # Store delta-encoded permutation
    perm_deltas = [perm[0]] + [perm[i] - perm[i - 1] for i in range(1, n_nr)]
    streams["content_perm"] = _encode_zigzag_varint(perm_deltas)
    streams["titles"] = "\n".join(new_titles).encode("utf-8", errors="surrogateescape")
    streams["bodies"] = "\x00".join(new_bodies).encode("utf-8", errors="surrogateescape")
    streams["tail_ops"] = "\n".join(new_tail_ops).encode("ascii")
    streams["tail_lead_nl"] = bytes(new_tail_lead_nl)
    streams["cats"] = "\n".join(c for cl in new_cats_by_page for c in cl).encode("utf-8", errors="surrogateescape")
    streams["iws"] = "\n".join(w for wl in new_iws_by_page for w in wl).encode("utf-8", errors="surrogateescape")
    streams["url_domains"] = "\n".join(new_url_domains).encode("utf-8", errors="surrogateescape")
    streams["url_paths"] = "\n".join(new_url_paths).encode("utf-8", errors="surrogateescape")
    return streams


def decode_layer1_reordered(streams: dict[str, bytes], cfg: Layer1Config | None = None) -> bytes:
    """Exact bit-for-bit inverse of encode_layer1_reordered."""
    if cfg is None:
        cfg = Layer1Config()
    streams = dict(streams)  # shallow copy
    perm_bytes = streams.pop("content_perm", b"")
    if not perm_bytes:
        return decode_layer1(streams, cfg)

    n_pages, n_chunks, n_explicit_uids, n_knots, n_urls, n_tables, n_templates = struct.unpack(
        "<IIIIIII", streams["header"]
    )
    is_redirect = list(streams["is_redirect"])
    non_redir_page_idxs = [i for i, f in enumerate(is_redirect) if f == 0]
    n_nr = len(non_redir_page_idxs)

    perm_deltas = _decode_zigzag_varint(perm_bytes, n_nr)
    perm: list[int] = []
    acc = 0
    for d in perm_deltas:
        acc += d
        perm.append(acc)

    titles = streams["titles"].decode("utf-8", errors="surrogateescape").split("\n")
    bodies = streams["bodies"].decode("utf-8", errors="surrogateescape").split("\x00")
    tail_ops = streams["tail_ops"].decode("ascii").split("\n")
    tail_lead_nl = list(streams["tail_lead_nl"])
    all_cats = streams["cats"].decode("utf-8", errors="surrogateescape").split("\n") if streams["cats"] else []
    all_iws = streams["iws"].decode("utf-8", errors="surrogateescape").split("\n") if streams["iws"] else []
    url_domains = streams["url_domains"].decode("utf-8", errors="surrogateescape").split("\n") if n_urls else []
    url_paths = streams["url_paths"].decode("utf-8", errors="surrogateescape").split("\n") if n_urls else []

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
    for b in bodies:
        nu = b.count("\x14")
        urls_dom_by_slot.append(url_domains[u_ptr : u_ptr + nu])
        urls_path_by_slot.append(url_paths[u_ptr : u_ptr + nu])
        u_ptr += nu

    # Invert permutation
    orig_bodies = [""] * n_nr
    orig_doms: list[list[str]] = [[] for _ in range(n_nr)]
    orig_paths: list[list[str]] = [[] for _ in range(n_nr)]
    orig_titles = list(titles)
    orig_tail_ops = list(tail_ops)
    orig_tail_lead_nl = list(tail_lead_nl)
    orig_cats_by_page = list(cats_by_page)
    orig_iws_by_page = list(iws_by_page)

    for slot, orig_k in enumerate(perm):
        orig_bodies[orig_k] = bodies[slot]
        orig_doms[orig_k] = urls_dom_by_slot[slot]
        orig_paths[orig_k] = urls_path_by_slot[slot]

        dst_page = non_redir_page_idxs[slot]
        src_page = non_redir_page_idxs[orig_k]
        orig_titles[src_page] = titles[dst_page]
        orig_tail_ops[src_page] = tail_ops[dst_page]
        orig_tail_lead_nl[src_page] = tail_lead_nl[dst_page]
        orig_cats_by_page[src_page] = cats_by_page[dst_page]
        orig_iws_by_page[src_page] = iws_by_page[dst_page]

    streams["titles"] = "\n".join(orig_titles).encode("utf-8", errors="surrogateescape")
    streams["bodies"] = "\x00".join(orig_bodies).encode("utf-8", errors="surrogateescape")
    streams["tail_ops"] = "\n".join(orig_tail_ops).encode("ascii")
    streams["tail_lead_nl"] = bytes(orig_tail_lead_nl)
    streams["cats"] = "\n".join(c for cl in orig_cats_by_page for c in cl).encode("utf-8", errors="surrogateescape")
    streams["iws"] = "\n".join(w for wl in orig_iws_by_page for w in wl).encode("utf-8", errors="surrogateescape")
    streams["url_domains"] = "\n".join(d for dl in orig_doms for d in dl).encode("utf-8", errors="surrogateescape")
    streams["url_paths"] = "\n".join(p for pl in orig_paths for p in pl).encode("utf-8", errors="surrogateescape")
    return decode_layer1(streams, cfg)


def benchmark_v4(max_bytes: int = 25_000_000) -> None:
    raw = Path("data/enwik8").read_bytes()[:max_bytes]
    base_lzma = 6_674_012
    v5_lzma = 6_526_680
    print(f"Benchmarking Layer 1 v4 (Decoupled Semantic TSP Reordering) on {len(raw)/1e6:.1f} MB of enwik8...", flush=True)
    print(f"[Ref Raw XML]  {base_lzma:>10,} B (2.1357 bpb)", flush=True)
    print(f"[Ref L1 V5  ]  {v5_lzma:>10,} B (2.0885 bpb) | -2.21% vs raw\n", flush=True)

    t0 = time.time()
    cfg = Layer1Config()
    streams = encode_layer1_reordered(raw, cfg, verbose=True)
    print("  Verifying bit-exact reconstruction...", flush=True)
    restored = decode_layer1_reordered(streams, cfg)
    assert restored == raw, "BIT-EXACT VERIFICATION FAILED!"
    print(f"  Bit-exact OK! Compressing {len(streams)} streams with LZMA-6...", flush=True)

    bd = {k: (len(v), len(lzma.compress(v, preset=6)) if v else 0) for k, v in streams.items()}
    tot = sum(c for _, c in bd.values())
    print(
        f"\n[L1 V5 + Decoupled Semantic TSP] {tot:>10,} B ({tot/len(raw)*8:.4f} bpb) | "
        f"vs raw: {tot-base_lzma:+,} B ({(tot-base_lzma)/base_lzma*100:+.2f}%) | "
        f"vs V5: {tot-v5_lzma:+,} B ({(tot-v5_lzma)/v5_lzma*100:+.2f}%) [{time.time()-t0:.1f}s]",
        flush=True,
    )
    print("  Top streams (raw -> compressed):", flush=True)
    for k, (rv, cv) in sorted(bd.items(), key=lambda x: -x[1][1])[:12]:
        print(f"    {k:16s}: {rv:>10,} B -> {cv:>9,} B", flush=True)


if __name__ == "__main__":
    benchmark_v4(max_bytes=25_000_000)
