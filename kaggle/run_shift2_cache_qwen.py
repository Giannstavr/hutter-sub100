"""Paradigm Shift 2 (Stage 1): Ultra-Fast 2xT4 Qwen2.5-1.5B Teacher Cache Generator.

1. Builds deterministic Prepended-Space Prefix-Closed Trie (V=4096, max_len=10) on enwik8[:3MB]
   (bit-for-bit identical to Shift 1) and encodes 18MB train + 2MB val.
2. Precomputes an O(1) LUT mapping all 151,936 Qwen2.5 tokens -> our V=4096 Trie IDs in 0.3s.
3. Runs Qwen/Qwen2.5-1.5B (FP16) in parallel across BOTH T4 GPUs over:
   - 18MB train split -> extracts Top-32 Qwen probs -> projects & sums onto Top-8 V=4096 IDs
     at every aligned byte boundary (compact uint16 + uint8 = ~80MB compressed .npz).
   - 2MB held-out val split -> measures Qwen2.5-1.5B's exact zero-shot val_bpb ceiling!
4. Saves /kaggle/working/shift2_qwen15b_v4096_cache.npz so ALL future Shift 2/3 experiments
   (and local downloads) reuse the teacher cache with ZERO extra GPU time!
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
import urllib.request
import zipfile

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

MODEL_NAME = "Qwen/Qwen2.5-1.5B"
SEQ_LEN = 512
BATCH_SIZE = 8   # per T4 GPU (FP16 Qwen2.5-1.5B uses ~5.5 GB VRAM at B=8, T=512)
TOP_M_TEACHER = 32
TOP_K_STUDENT = 8


def build_gpt2_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_qwen_byte_and_student_lut(tokenizer, vocab) -> tuple[list[bytes], np.ndarray]:
    """Map every Qwen token ID -> exact raw bytes AND its longest-prefix V=4096 student ID."""
    u2b = build_gpt2_unicode_to_byte()
    v_size = len(tokenizer)
    tok_bytes: list[bytes] = [b""] * v_size
    lut = np.zeros(v_size, dtype=np.int32)
    children = vocab.children

    all_toks = tokenizer.convert_ids_to_tokens(list(range(v_size)))
    for tid, tstr in enumerate(all_toks):
        if not tstr:
            continue
        try:
            raw = bytes(u2b[ch] for ch in tstr)
        except KeyError:
            raw = tstr.encode("utf-8", errors="ignore")
        tok_bytes[tid] = raw
        if raw:
            node = raw[0]
            ch = children[node]
            for b in raw[1:]:
                nxt = ch.get(b)
                if nxt is None:
                    break
                node = nxt
                ch = children[node]
            lut[tid] = node
    return tok_bytes, lut


def worker_extract(
    rank: int,
    qwen_ids: np.ndarray,
    aligned_student_idx: np.ndarray,  # int32 array same len as qwen_ids: student pos k or -1
    qwen_to_student_lut: np.ndarray,
    chunk_indices: np.ndarray,
    out_path: str,
) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    lut_gpu = torch.from_numpy(qwen_to_student_lut).to(device, dtype=torch.long)

    # Collect sparse (student_k, top8_ids_u16, top8_probs_u8) for this shard
    out_k_list = []
    out_ids_list = []
    out_probs_list = []

    n_chunks = len(chunk_indices)
    n_batches = (n_chunks + BATCH_SIZE - 1) // BATCH_SIZE
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)[None, :]

    with torch.no_grad():
        for b_idx in range(n_batches):
            c_slice = chunk_indices[b_idx * BATCH_SIZE : (b_idx + 1) * BATCH_SIZE]
            starts = c_slice * SEQ_LEN
            batch_q = torch.from_numpy(qwen_ids[starts[:, None] + offsets]).to(device, non_blocking=True)
            x = batch_q[:, :-1]  # (B, T)
            # For position t in 0..T-1, logits[:, t] predicts token at global pos starts + t + 1!
            align_pos = aligned_student_idx[starts[:, None] + offsets[:, 1:]]  # (B, T)

            logits = model(x, use_cache=False).logits  # (B, T, V_qwen)
            # Only process aligned positions (huge speedup!)
            b_coords, t_coords = np.nonzero(align_pos >= 0)
            if len(b_coords) > 0:
                sel_logits = logits[
                    torch.from_numpy(b_coords).to(device),
                    torch.from_numpy(t_coords).to(device),
                ].float()  # (M, V_qwen)
                top_vals, top_idx = torch.topk(sel_logits, k=TOP_M_TEACHER, dim=-1)
                top_probs = F.softmax(top_vals, dim=-1)  # (M, 32)
                mapped_ids = lut_gpu[top_idx]  # (M, 32) in 0..4095

                # Move small (M, 32) arrays to CPU and sum collisions into Top-8 student IDs
                m_ids_np = mapped_ids.cpu().numpy()
                m_pr_np = top_probs.cpu().numpy()
                stu_ks = align_pos[b_coords, t_coords].astype(np.int32)

                M = len(stu_ks)
                res_ids = np.zeros((M, TOP_K_STUDENT), dtype=np.uint16)
                res_pr = np.zeros((M, TOP_K_STUDENT), dtype=np.uint8)
                for r in range(M):
                    acc: dict[int, float] = {}
                    row_i = m_ids_np[r]
                    row_p = m_pr_np[r]
                    for j in range(TOP_M_TEACHER):
                        tid = int(row_i[j])
                        acc[tid] = acc.get(tid, 0.0) + float(row_p[j])
                    top8 = sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[:TOP_K_STUDENT]
                    tot = sum(v for _, v in top8)
                    inv = 255.0 / tot if tot > 0.0 else 0.0
                    for j, (tid, pv) in enumerate(top8):
                        res_ids[r, j] = tid
                        res_pr[r, j] = min(255, int(round(pv * inv)))
                    if res_pr[r].sum() == 0:
                        res_pr[r, 0] = 255

                out_k_list.append(stu_ks)
                out_ids_list.append(res_ids)
                out_probs_list.append(res_pr)

            if rank == 0 and ((b_idx + 1) % max(1, n_batches // 8) == 0 or b_idx + 1 == n_batches):
                el = time.time() - t0
                eta = el * (n_batches - b_idx - 1) / max(1, b_idx + 1)
                print(
                    f"  [GPU0] batch {b_idx+1}/{n_batches} | elapsed={el:.0f}s ETA={eta:.0f}s",
                    flush=True,
                )

    np.savez(
        out_path,
        stu_k=np.concatenate(out_k_list) if out_k_list else np.zeros(0, dtype=np.int32),
        ids=np.concatenate(out_ids_list) if out_ids_list else np.zeros((0, TOP_K_STUDENT), dtype=np.uint16),
        probs=np.concatenate(out_probs_list) if out_probs_list else np.zeros((0, TOP_K_STUDENT), dtype=np.uint8),
    )


def main() -> None:
    t0 = time.time()
    if not os.path.exists("/tmp/hutter-sub100"):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/Giannstavr/hutter-sub100.git", "/tmp/hutter-sub100"],
            check=True,
        )
    sys.path.insert(0, "/tmp/hutter-sub100")
    from src.subword_trie import PrefixClosedTrieVocab

    if not os.path.exists("/tmp/enwik8"):
        print("Downloading enwik8.zip...", flush=True)
        urllib.request.urlretrieve("http://mattmahoney.net/dc/enwik8.zip", "/tmp/enwik8.zip")
        with zipfile.ZipFile("/tmp/enwik8.zip", "r") as zf:
            zf.extractall("/tmp")

    raw_bytes = open("/tmp/enwik8", "rb").read(20_000_000)
    train_bytes = raw_bytes[:18_000_000]
    val_bytes = raw_bytes[18_000_000:20_000_000]

    print("=== Shift 2 (Stage 1): Building V=4096 Trie + Qwen2.5-1.5B Cache ===", flush=True)
    vocab = PrefixClosedTrieVocab.train(
        train_bytes[:3_000_000], vocab_size=4096, max_token_len=10, batch_add=128, verbose=True
    )
    train_toks = np.asarray(vocab.encode(train_bytes), dtype=np.uint16)
    val_toks = np.asarray(vocab.encode(val_bytes), dtype=np.uint16)

    # Exact byte start offset of every student token in train_bytes
    stu_lens = np.array([len(vocab.tokens[t]) for t in train_toks], dtype=np.int64)
    stu_starts = np.zeros(len(train_toks), dtype=np.int64)
    stu_starts[1:] = np.cumsum(stu_lens[:-1])
    # Map byte_offset -> student token index k (in O(1) via int32 array of len 18MB!)
    byte_to_stu = np.full(len(train_bytes) + 1, -1, dtype=np.int32)
    byte_to_stu[stu_starts] = np.arange(len(train_toks), dtype=np.int32)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Loading tokenizer {MODEL_NAME}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    qwen_tok_bytes, qwen_to_student_lut = build_qwen_byte_and_student_lut(tok, vocab)
    qwen_tok_lens = np.array([len(b) for b in qwen_tok_bytes], dtype=np.int64)

    # Tokenize 18MB train in 512KB UTF-8 chunks so byte offsets stay 100% synced!
    print("Tokenizing 18MB enwik8 train with Qwen2.5 tokenizer & aligning byte offsets...", flush=True)
    q_ids_parts = []
    q_align_parts = []
    pos = 0
    step_bytes = 512_000
    n_aligned = 0
    while pos < len(train_bytes):
        end = min(len(train_bytes), pos + step_bytes)
        # Back up slightly if we split a multi-byte UTF-8 char
        while end < len(train_bytes) and (train_bytes[end] & 0xC0) == 0x80:
            end -= 1
        chunk = train_bytes[pos:end]
        text = chunk.decode("utf-8", errors="ignore")
        ids = np.asarray(tok.encode(text, add_special_tokens=False), dtype=np.int64)
        lens = qwen_tok_lens[ids]
        if int(lens.sum()) == len(chunk):
            starts = np.zeros(len(ids), dtype=np.int64)
            starts[1:] = np.cumsum(lens[:-1])
            al = byte_to_stu[pos + starts]
            n_aligned += int((al >= 0).sum())
        else:
            al = np.full(len(ids), -1, dtype=np.int32)
        q_ids_parts.append(ids)
        q_align_parts.append(al)
        pos = end

    qwen_ids = np.concatenate(q_ids_parts)
    aligned_student_idx = np.concatenate(q_align_parts)
    print(
        f"Qwen train_toks={len(qwen_ids):,} ({len(train_bytes)/len(qwen_ids):.3f} B/tok) | "
        f"Aligned student positions={n_aligned:,} / {len(train_toks):,} ({100*n_aligned/len(train_toks):.1f}%!)",
        flush=True,
    )

    # Launch 2xT4 parallel teacher extraction!
    n_chunks = (len(qwen_ids) - 1) // SEQ_LEN
    all_chunks = np.arange(n_chunks, dtype=np.int64)
    n_gpus = min(2, torch.cuda.device_count())
    print(f"Running {MODEL_NAME} FP16 extraction on {n_gpus} GPU(s) ({n_chunks:,} chunks x {SEQ_LEN})...", flush=True)

    shard_paths = [f"/tmp/qwen_shard_{r}.npz" for r in range(n_gpus)]
    procs = []
    ctx = mp.get_context("spawn")
    for r in range(n_gpus):
        sub_chunks = all_chunks[r::n_gpus]
        p = ctx.Process(
            target=worker_extract,
            args=(r, qwen_ids, aligned_student_idx, qwen_to_student_lut, sub_chunks, shard_paths[r]),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Worker failed with exitcode {p.exitcode}"

    # Assemble full dense-indexed (len(train_toks), 8) teacher arrays (0 where unaligned)
    teacher_ids = np.zeros((len(train_toks), TOP_K_STUDENT), dtype=np.uint16)
    teacher_probs = np.zeros((len(train_toks), TOP_K_STUDENT), dtype=np.uint8)
    filled = 0
    for sp in shard_paths:
        d = np.load(sp)
        sk = d["stu_k"]
        teacher_ids[sk] = d["ids"]
        teacher_probs[sk] = d["probs"]
        filled += len(sk)

    # Measure Qwen2.5-1.5B zero-shot val_bpb on held-out 2MB val (GPU 0)
    print("Evaluating Qwen2.5-1.5B zero-shot val_bpb on held-out 2MB enwik8...", flush=True)
    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    val_text = val_bytes.decode("utf-8", errors="ignore")
    val_q_ids = np.asarray(tok.encode(val_text, add_special_tokens=False), dtype=np.int64)
    vn_chunks = (len(val_q_ids) - 1) // SEQ_LEN
    val_nats = 0.0
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)[None, :]
    with torch.no_grad():
        for i in range(0, vn_chunks, BATCH_SIZE):
            c_idx = np.arange(i, min(vn_chunks, i + BATCH_SIZE), dtype=np.int64)
            bq = torch.from_numpy(val_q_ids[c_idx[:, None] * SEQ_LEN + offsets]).to(device)
            lg = model(bq[:, :-1], use_cache=False).logits
            val_nats += float(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), bq[:, 1:].reshape(-1), reduction="sum").item())
    eval_q_bytes = int(qwen_tok_lens[val_q_ids[1 : vn_chunks * SEQ_LEN + 1]].sum())
    qwen_val_bpb = (val_nats / max(1, eval_q_bytes)) / math.log(2.0)

    out_npz = "/kaggle/working/shift2_qwen15b_v4096_cache.npz"
    np.savez_compressed(
        out_npz,
        vocab_blob=np.frombuffer(vocab.serialize(), dtype=np.uint8),
        train_toks=train_toks,
        val_toks=val_toks,
        teacher_ids=teacher_ids,
        teacher_probs=teacher_probs,
    )
    sz_mb = os.path.getsize(out_npz) / 1e6
    print("\n" + "=" * 72, flush=True)
    print(f"SHIFT 2 TEACHER CACHE COMPLETE ({MODEL_NAME})", flush=True)
    print("=" * 72, flush=True)
    print(f"Qwen2.5-1.5B zero-shot val_bpb:  {qwen_val_bpb:.4f} bpb (teacher ceiling!)", flush=True)
    print(f"Aligned soft-target positions:   {filled:,} / {len(train_toks):,} ({100*filled/len(train_toks):.1f}%)", flush=True)
    print(f"Saved cache: {out_npz} ({sz_mb:.2f} MB compressed)", flush=True)
    print(f"Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
