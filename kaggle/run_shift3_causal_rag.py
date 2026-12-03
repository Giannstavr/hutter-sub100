"""Paradigm Shift 3: Strictly Causal Cross-Article KV-Prefill RAG Benchmark ($0, ~2 min!).

Tests 0-byte-overhead causal cross-article retrieval on held-out 2MB enwik8 pages
using our ALREADY TRAINED Shift 2 INT4 checkpoint (no training needed!):

1. Indexes all <page>...</page> articles in enwik8[:18MB] (strictly earlier articles!)
   into a lightweight RAM-only TF-IDF / word-overlap inverted index (0 bytes in archive!).
2. Walks sequentially through every held-out <page>...</page> in enwik8[18MB:20MB],
   adding each completed page to the causal index ONLY AFTER scoring it (100% causal!).
3. Compares 3 strictly causal context policies on the EXACT same held-out article bytes:
   - Control A (Blank Reset — what cmix-neif 2.0 does): empty context at start of each article.
   - Control B (Sequential Prev Page): carry over last 256 tokens of immediately preceding page.
   - Shift 3 (Causal RAG Prefill): query index with ONLY the article's <title> + first 48 bytes
     (already decoded!), retrieve top-1 most similar earlier page A_sim, prefill first 256 tokens
     of A_sim, and score the remaining article tokens!
4. Also reports similarity-threshold gating (only prefill when BM25/overlap >= thresh -> saves CPU!).
"""

from __future__ import annotations

import glob
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

PAGE_RE = re.compile(rb"<page>.*?</page>", re.DOTALL)
TITLE_RE = re.compile(rb"<title>(.*?)</title>", re.DOTALL)
WORD_RE = re.compile(rb"[A-Za-z]{3,}")


def extract_keywords(buf: bytes, max_words: int = 40) -> list[bytes]:
    words = [w.lower() for w in WORD_RE.findall(buf[:1500])]
    # Drop ultra-common XML/English stopwords
    stop = {
        b"page", b"title", b"text", b"revision", b"timestamp", b"contributor",
        b"username", b"comment", b"xml", b"space", b"preserve", b"the", b"and",
        b"for", b"that", b"with", b"from", b"this", b"was", b"are", b"were",
    }
    return [w for w in words if w not in stop][:max_words]


def find_file(pattern: str) -> str:
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        raise FileNotFoundError(f"Missing {pattern}")
    return hits[0]


def main() -> None:
    t0 = time.time()
    if not os.path.exists("/tmp/hutter-sub100"):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/Giannstavr/hutter-sub100.git", "/tmp/hutter-sub100"],
            check=True,
        )
    sys.path.insert(0, "/tmp/hutter-sub100")
    from src.model import HutterByteLM, ModelConfig
    from src.subword_trie import PrefixClosedTrieVocab

    if not os.path.exists("/tmp/enwik8"):
        urllib.request.urlretrieve("http://mattmahoney.net/dc/enwik8.zip", "/tmp/enwik8.zip")
        with zipfile.ZipFile("/tmp/enwik8.zip", "r") as zf:
            zf.extractall("/tmp")

    cache_path = find_file("/kaggle/input/**/shift2_qwen15b_v4096_cache.npz")
    ckpt_path = find_file("/kaggle/input/**/shift2_int4_huginn.pt")
    print(f"Loaded cache={cache_path}\nLoaded ckpt={ckpt_path}", flush=True)

    cache = np.load(cache_path)
    vocab = PrefixClosedTrieVocab.deserialize(cache["vocab_blob"].tobytes())

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["cfg"])
    model = HutterByteLM(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    raw = open("/tmp/enwik8", "rb").read(20_000_000)
    train_bytes = raw[:18_000_000]
    val_bytes = raw[18_000_000:20_000_000]

    print("Building strictly causal inverted index on enwik8[:18MB] pages...", flush=True)
    train_pages = PAGE_RE.findall(train_bytes)
    val_pages = PAGE_RE.findall(val_bytes)
    print(f"Found {len(train_pages):,} earlier train pages and {len(val_pages):,} held-out val pages", flush=True)

    # Lightweight inverted index: word -> list of doc_ids (capped at 500 to ignore super-common words)
    inv_idx: dict[bytes, list[int]] = defaultdict(list)
    doc_toks: list[list[int]] = []
    doc_df: Counter[bytes] = Counter()

    def add_doc(page_bytes: bytes, encode_body: bool = True) -> int:
        doc_id = len(doc_toks)
        # Only need first ~256 tokens of each indexed doc for prefill!
        toks = vocab.encode(page_bytes[:1024])[:256] if encode_body else []
        doc_toks.append(toks)
        m_title = TITLE_RE.search(page_bytes[:256])
        title_b = m_title.group(1) if m_title else b""
        kws = set(extract_keywords(title_b + b" " + page_bytes[:800], max_words=35))
        for w in kws:
            doc_df[w] += 1
            if len(inv_idx[w]) < 600:
                inv_idx[w].append(doc_id)
        return doc_id

    for p in train_pages:
        add_doc(p)
    print(f"Indexed {len(doc_toks):,} causal docs in {time.time()-t0:.1f}s", flush=True)

    def query_causal(title_and_head: bytes) -> tuple[int, float]:
        kws = set(extract_keywords(title_and_head, max_words=20))
        if not kws:
            return -1, 0.0
        scores: dict[int, float] = defaultdict(float)
        n_docs = len(doc_toks) + 1
        for w in kws:
            postings = inv_idx.get(w)
            if not postings:
                continue
            idf = math.log((n_docs + 1.0) / (doc_df[w] + 1.0))
            for did in postings:
                scores[did] += idf
        if not scores:
            return -1, 0.0
        best_id, best_sc = max(scores.items(), key=lambda kv: kv[1])
        return best_id, best_sc

    # Score every held-out val page under Control A (blank), Control B (prev page), and Shift 3 (RAG prefill)!
    # We score the first 256 tokens AFTER the 32-token query header (total context <= 512 = model window_size!).
    PREFILL_LEN = 224
    BODY_SCORE_LEN = 256  # 224 + 32 + 256 = 512!

    def score_with_prefix(prefix_toks: list[int], page_toks: list[int], start_score_idx: int) -> tuple[float, int]:
        # Evaluate NLL strictly on page_toks[start_score_idx : end_idx]
        end_idx = min(len(page_toks), start_score_idx + BODY_SCORE_LEN)
        if end_idx <= start_score_idx:
            return 0.0, 0
        seq = prefix_toks[-PREFILL_LEN:] + page_toks[:end_idx]
        p_len = len(seq) - end_idx
        x = torch.tensor(seq[:-1], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(seq[1:], dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(x)
        # Slice strictly to targets corresponding to page_toks[start_score_idx : end_idx]
        t_start = p_len + start_score_idx - 1
        t_end = p_len + end_idx - 1
        nats = float(
            F.cross_entropy(
                lg[0, t_start:t_end].float(), y[0, t_start:t_end], reduction="sum"
            ).item()
        )
        n_bytes = sum(len(vocab.tokens[t]) for t in page_toks[start_score_idx:end_idx])
        return nats, n_bytes

    tot_blank_nats, tot_prev_nats, tot_rag_nats = 0.0, 0.0, 0.0
    tot_bytes = 0
    per_page_records = []  # (sim_score, blank_nats, prev_nats, rag_nats, n_bytes)
    prev_page_toks: list[int] = []

    t_eval = time.time()
    for idx, page in enumerate(val_pages):
        ptoks = vocab.encode(page[:2500])
        if len(ptoks) < 40:
            add_doc(page)
            prev_page_toks = ptoks
            continue

        # Strictly causal query: ONLY bytes from the first 32 tokens (already decoded!)
        header_bytes = vocab.decode(ptoks[:32])
        best_id, best_sc = query_causal(header_bytes)
        rag_prefix = doc_toks[best_id] if best_id >= 0 else []

        n_blank, nb = score_with_prefix([], ptoks, start_score_idx=32)
        n_prev, _ = score_with_prefix(prev_page_toks, ptoks, start_score_idx=32)
        n_rag, _ = score_with_prefix(rag_prefix, ptoks, start_score_idx=32)

        tot_blank_nats += n_blank
        tot_prev_nats += n_prev
        tot_rag_nats += n_rag
        tot_bytes += nb
        per_page_records.append((best_sc, n_blank, n_prev, n_rag, nb))

        # Add completed page to causal index ONLY AFTER scoring it!
        add_doc(page)
        prev_page_toks = ptoks

        if (idx + 1) % max(1, len(val_pages) // 5) == 0:
            print(
                f"  val page {idx+1}/{len(val_pages)} | "
                f"blank={tot_blank_nats/(tot_bytes*math.log(2)):.4f} "
                f"prev={tot_prev_nats/(tot_bytes*math.log(2)):.4f} "
                f"rag={tot_rag_nats/(tot_bytes*math.log(2)):.4f} bpb",
                flush=True,
            )

    ln2 = math.log(2.0)
    bpb_blank = (tot_blank_nats / tot_bytes) / ln2
    bpb_prev = (tot_prev_nats / tot_bytes) / ln2
    bpb_rag = (tot_rag_nats / tot_bytes) / ln2

    print("\n" + "=" * 72, flush=True)
    print("SHIFT 3 RESULT: STRICTLY CAUSAL CROSS-ARTICLE KV-PREFILL RAG (0 BYTES!)", flush=True)
    print("=" * 72, flush=True)
    print(f"Evaluated {len(per_page_records):,} held-out val pages ({tot_bytes:,} body bytes)", flush=True)
    print(f"Control A (Blank reset / cmix-neif 2.0): {bpb_blank:.4f} bpb", flush=True)
    print(f"Control B (Sequential prev page):        {bpb_prev:.4f} bpb (delta vs blank = {bpb_prev - bpb_blank:+.4f} bpb)", flush=True)
    print(f"Shift 3   (Causal RAG prefill, all):     {bpb_rag:.4f} bpb (delta vs blank = {bpb_rag - bpb_blank:+.4f} bpb, vs prev = {bpb_rag - bpb_prev:+.4f} bpb)", flush=True)

    # Similarity-threshold gating sweep (use RAG only when sim >= thresh, else prev page!)
    print("\n--- Similarity-Threshold Gating (RAG when sim >= thresh, else Prev) ---", flush=True)
    for thresh in [0.0, 5.0, 10.0, 15.0, 20.0, 30.0]:
        g_nats = 0.0
        triggered = 0
        for sc, nb_n, np_n, nr_n, _ in per_page_records:
            if sc >= thresh:
                g_nats += nr_n
                triggered += 1
            else:
                g_nats += np_n
        g_bpb = (g_nats / tot_bytes) / ln2
        print(
            f"  thresh={thresh:4.1f} | triggered={100*triggered/len(per_page_records):5.1f}% | "
            f"bpb={g_bpb:.4f} (vs blank={g_bpb-bpb_blank:+.4f}, vs prev={g_bpb-bpb_prev:+.4f})",
            flush=True,
        )
    print(f"Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
