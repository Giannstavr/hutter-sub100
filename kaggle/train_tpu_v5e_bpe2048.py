"""Full 1 GB (`352,001,901 B` `bodies.bin`) 2-Stage TPU v5e-8 Champion Trainer (`bpe_2048`).

Modular, resume-safe, downloadable-checkpoint training pipeline for Kaggle TPU v5e-8:

  STAGE 0 — Frozen Global `bpe_2048` Tokenizer & Pre-Tokenized Stream Cache:
    - Fits 100% lossless raw-byte BPE (`V=2048`) evenly across ALL 352 MB of `bodies.bin`
    - Saves `bpe_2048_tokenizer.json`, `bpe_2048_id2bytes.bin` (`~5 KB` compressed!)
    - Holds out 4 x 500 KB = 2.0 MB balanced val chunks (at 20/40/60/80%, ZERO leakage!)
    - Caches `train_ids.npy`, `train_weights.npy` (`loss=0` on all-gated PPMd>=0.90 tokens)

  STAGE 1 — Full BF16 Base LM Training (Max TPU MFU via `lax.scan` + Async CPU Prefetch!):
    - Looped Wide Transformer (`4x3 = 12` eff layers, `d=512`, `ff=1536`, `ctx=1024`, GQA-2,
      RoPE, SwiGLU, Per-Loop Rank-8 LoRA, `B5` AttnRes DepthQuery, `B6` Value Embeddings!)
    - Cosine LR with linear warmup + Early Stopping (`patience = 4` on held-out 2 MB val `bpb_s`)
    - ALWAYS atomically saves BOTH `stage1_bf16_best.npz` AND `stage1_bf16_last.npz`!

  STAGE 2 — Dedicated Per-Out-Channel INT4 (`-7..7`) Proximal RD-QAT Refinement:
    - Loads `stage1_bf16_best.npz` (or `--only-stage2 --stage1-ckpt <path>` anytime!)
    - Fresh Cosine LR + own Early Stopping (`patience = 4`) tracked on **TRUE INT4 Projected MDL**
      (`352M * int4_val_bpb / 8 + 2 * real_compressed_int4_wt_MB`)!
    - ALWAYS atomically saves `stage2_int4_best.npz` (+ `.h100w`), `stage2_int4_last.npz`,
      and `run_summary.json` — ready to download for all post-LM stages (`TTT`/`B10`/`B11`/`B12v4`/`B14`)!

Usage on Kaggle TPU v5e-8 notebook (attach `stavrosgiannopoulos/enwik9-v20-prelm-1gb`):
    !cd /kaggle/working/hutter-sub100 && git pull origin main
    !python -u /kaggle/working/hutter-sub100/kaggle/train_tpu_v5e_bpe2048.py
"""

from __future__ import annotations

import argparse
import json
import lzma
import math
import queue
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from src.lm.tpu_bpe_lm import (
    TPULMConfig,
    adamw_step,
    compute_weighted_ce_loss,
    count_params,
    estimate_flops_per_token,
    export_int4_stats_and_pack,
    forward_logits,
    init_adamw_state,
    init_params,
    load_checkpoint_npz,
    save_checkpoint_npz,
)

_BYTE_TO_U = [chr(256 + i) for i in range(256)]


def _bytes_to_u(arr: np.ndarray) -> str:
    return "".join(_BYTE_TO_U[b] for b in arr.tolist())


def detect_peak_tflops() -> tuple[str, float]:
    devs = jax.devices()
    n = len(devs)
    desc = str(devs[0]).lower() + " " + str(getattr(devs[0], "device_kind", "")).lower()
    if "v6e" in desc or "trillium" in desc:
        return f"TPU v6e-{n}", 918.0 * n
    if "v5" in desc:
        return f"TPU v5e-{n}", 197.0 * n
    if "h100" in desc:
        return f"NVIDIA H100 x{n}", 989.0 * n
    if "a100" in desc:
        return f"NVIDIA A100 x{n}", 312.0 * n
    if "l4" in desc:
        return f"NVIDIA L4 x{n}", 121.0 * n
    return f"{jax.default_backend().upper()} x{n}", (197.0 * n if jax.default_backend() == "tpu" else 1.0)


def find_prelm_dir(explicit_dir: str = "") -> Path | None:
    if explicit_dir:
        p = Path(explicit_dir)
        if (p / "bodies.bin").is_file():
            return p
        for hit in p.rglob("bodies.bin"):
            if hit.is_file() and hit.stat().st_size >= 1_000_000:
                return hit.parent
    search_roots = (
        Path("/kaggle/input"),
        Path("/kaggle/working"),
        Path("/content"),
        Path.home() / ".cache" / "kagglehub",
        REPO_ROOT / "data",
    )
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("bodies.bin"):
            if p.is_file() and p.stat().st_size >= 1_000_000:
                return p.parent
    return None


# ============================================================================
# Stage 0: Frozen Global `bpe_2048` Tokenizer + Balanced 2 MB Held-Out Val Cache
# ============================================================================
def prepare_or_load_bpe2048_dataset(
    prelm_dir: Path,
    cache_dir: Path,
    ckpt_dir: Path,
    vocab_size: int = 2048,
    max_bytes: int = 0,
    val_total_bytes: int = 2_000_000,
    n_val_chunks: int = 4,
) -> dict[str, Any]:
    """Build or reload cached global `bpe_2048` tokenized train/val arrays with ZERO val leakage."""
    from tokenizers import Tokenizer, models, trainers

    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / f"bpe_{vocab_size}_cache_meta.json"
    tok_path = ckpt_dir / f"bpe_{vocab_size}_tokenizer.json"

    bod_mm = np.memmap(prelm_dir / "bodies.bin", dtype=np.uint8, mode="r")
    pb_mm = np.memmap(prelm_dir / "prelm_byte_bits_u8.bin", dtype=np.uint8, mode="r")
    pd_mm = np.memmap(prelm_dir / "ppmd_byte_diag_u8.bin", dtype=np.uint8, mode="r")
    total_n = min(len(bod_mm), max_bytes) if max_bytes > 0 else len(bod_mm)

    if meta_path.exists() and tok_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("total_n", -1)) == total_n and int(meta.get("vocab_size", -1)) == vocab_size:
            print(f"[Stage 0] Loaded cached bpe_{vocab_size} arrays from {cache_dir}!", flush=True)
            return {
                "meta": meta,
                "train_ids": np.load(cache_dir / "train_ids.npy", mmap_mode="r"),
                "train_w": np.load(cache_dir / "train_w.npy", mmap_mode="r"),
                "val_ids": np.load(cache_dir / "val_ids.npy"),
                "val_gated": np.load(cache_dir / "val_gated.npy"),
                "val_tok_bits": np.load(cache_dir / "val_tok_bits.npy"),
                "val_tok_lens": np.load(cache_dir / "val_tok_lens.npy"),
                "val_chunk_bounds": meta["val_chunk_bounds"],
            }

    t0 = time.perf_counter()
    # Define 4 balanced held-out validation spans at 20%, 40%, 60%, 80% of `total_n`
    val_chunk_len = min(val_total_bytes // n_val_chunks, total_n // (n_val_chunks * 5))
    val_spans: list[tuple[int, int]] = []
    for k in range(n_val_chunks):
        st = int(((k + 1) / (n_val_chunks + 1)) * total_n)
        st = min(st, total_n - val_chunk_len)
        val_spans.append((st, st + val_chunk_len))

    # Build train spans (exact complement of val_spans -> ZERO leakage!)
    train_spans: list[tuple[int, int]] = []
    cur = 0
    for vs, ve in val_spans:
        if vs > cur:
            train_spans.append((cur, vs))
        cur = ve
    if cur < total_n:
        train_spans.append((cur, total_n))

    # 1) Reuse frozen tokenizer if already saved in ckpt_dir (100% identical token IDs on cross-hardware resume!)
    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
        print(f"[Stage 0] Reusing frozen tokenizer from {tok_path} (exact cross-hardware resume parity!)", flush=True)
    else:
        fit_total = min(8_000_000, sum(e - s for s, e in train_spans))
        fit_chunks: list[str] = []
        per_span = max(256, fit_total // max(len(train_spans), 1))
        for s, e in train_spans:
            take = min(per_span, e - s)
            sl = np.array(bod_mm[s : s + take], dtype=np.uint8)
            for j in range(0, len(sl), 128):
                fit_chunks.append(_bytes_to_u(sl[j : j + 128]))

        tok = Tokenizer(models.BPE())
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            initial_alphabet=_BYTE_TO_U,
            show_progress=False,
        )
        tok.train_from_iterator(fit_chunks, trainer=trainer)
        tok.save(str(tok_path))

    vocab = tok.get_vocab()
    id2b: list[bytes] = [b""] * len(vocab)
    for s_k, idx in vocab.items():
        id2b[idx] = bytes(ord(c) - 256 for c in s_k)
    id_lens = np.array([len(x) for x in id2b], dtype=np.int16)
    raw_vocab = b"".join(bytes([min(255, len(x))]) + x for x in id2b[256:])
    vocab_xz = lzma.compress(raw_vocab, preset=6)
    (ckpt_dir / f"bpe_{vocab_size}_id2bytes.bin.xz").write_bytes(vocab_xz)
    print(
        f"[Stage 0] Trained global bpe_{vocab_size} in {time.perf_counter()-t0:.1f}s "
        f"(vocab.xz={len(vocab_xz)/1000:.1f} KB). Encoding {total_n/1e6:.2f} MB...",
        flush=True,
    )

    def _encode_span_fast(
        s0: int, e0: int, check_first: bool = False, pbar: Any = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized Rust `encode_batch` over 16 KB blocks -> ~5 MB/s (full 352 MB in ~60s!)."""
        blk_sz = 16_384
        batch_blks = 64  # 1 MB per Rust batch call
        ids_parts: list[np.ndarray] = []
        g_parts: list[np.ndarray] = []
        b_parts: list[np.ndarray] = []
        l_parts: list[np.ndarray] = []

        checked = not check_first
        for b_start in range(s0, e0, blk_sz * batch_blks):
            b_end = min(b_start + blk_sz * batch_blks, e0)
            raw_sl = np.array(bod_mm[b_start:b_end], dtype=np.uint8)
            pb_sl = np.array(pb_mm[b_start:b_end], dtype=np.uint8)
            pd_sl = np.array(pd_mm[b_start:b_end], dtype=np.uint8)
            g_sl = ((pd_sl & 0x80) != 0) & ((pd_sl & 0x7F) <= 2)

            # Split into 16 KB strings for Rust multi-threaded BPE
            strs = [_bytes_to_u(raw_sl[j : j + blk_sz]) for j in range(0, len(raw_sl), blk_sz)]
            encs = tok.encode_batch(strs)
            flat_ids = np.array([tid for enc in encs for tid in enc.ids], dtype=np.int32)
            if not checked:
                rec = b"".join(id2b[int(i)] for i in encs[0].ids)
                assert rec == raw_sl[:blk_sz].tobytes(), "BPE lossless round-trip FAILED!"
                checked = True

            # Vectorized byte-to-token alignment via cumsum + np.add.reduceat (100x faster than Python loop!)
            t_lens = id_lens[flat_ids]
            starts = np.empty(len(flat_ids), dtype=np.int64)
            starts[0] = 0
            if len(flat_ids) > 1:
                np.cumsum(t_lens[:-1], dtype=np.int64, out=starts[1:])
            assert int(starts[-1] + t_lens[-1]) == len(raw_sl), "BPE alignment length mismatch!"

            # A token is gated iff ALL its bytes are gated (`sum(g_sl) == t_lens`)!
            g_cnt = np.add.reduceat(g_sl.astype(np.int32), starts)
            tok_g = g_cnt == t_lens
            tok_bits = np.add.reduceat(pb_sl.astype(np.float32), starts) * (1.0 / 32.0)

            ids_parts.append(flat_ids)
            g_parts.append(tok_g)
            b_parts.append(tok_bits)
            l_parts.append(t_lens)
            if pbar is not None:
                pbar.update(b_end - b_start)

        return (
            np.concatenate(ids_parts),
            np.concatenate(g_parts),
            np.concatenate(b_parts),
            np.concatenate(l_parts),
        )

    # Encode all train & val spans with a single real-time tqdm progress bar
    pbar_s0 = (
        tqdm(
            total=total_n,
            desc=f"[Stage 0] BPE-{vocab_size} encode",
            unit="B",
            unit_scale=True,
            unit_divisor=1000,
            dynamic_ncols=True,
            mininterval=0.5,
            file=sys.stdout,
        )
        if tqdm is not None
        else None
    )
    tr_ids_l, tr_w_l = [], []
    tr_raw_tot = 0
    tr_gated_cnt = 0
    tr_tok_tot = 0
    for idx_s, (s, e) in enumerate(train_spans):
        ids_s, g_s, bits_s, _ = _encode_span_fast(s, e, check_first=(idx_s == 0), pbar=pbar_s0)
        # Smooth hard-token loss weight, strictly 0.0 on all-gated PPMd>=0.90 tokens!
        w_s = np.clip(bits_s / 2.0, 0.35, 3.0).astype(np.float32)
        w_s[g_s] = 0.0
        tr_ids_l.append(ids_s)
        tr_w_l.append(w_s)
        tr_raw_tot += e - s
        tr_gated_cnt += int(g_s.sum())
        tr_tok_tot += len(ids_s)

    train_ids = np.concatenate(tr_ids_l).astype(np.int32)
    train_w = np.concatenate(tr_w_l).astype(np.float32)
    np.save(cache_dir / "train_ids.npy", train_ids)
    np.save(cache_dir / "train_w.npy", train_w)

    # Encode all 4 held-out val spans cleanly (track chunk boundaries so eval never crosses chunks!)
    va_ids_l, va_g_l, va_b_l, va_l_l = [], [], [], []
    val_chunk_bounds: list[tuple[int, int, int]] = []
    v_off = 0
    va_raw_tot = 0
    for s, e in val_spans:
        ids_v, g_v, bits_v, lens_v = _encode_span_fast(s, e, check_first=False, pbar=pbar_s0)
        va_ids_l.append(ids_v)
        va_g_l.append(g_v)
        va_b_l.append(bits_v)
        va_l_l.append(lens_v)
        val_chunk_bounds.append((v_off, v_off + len(ids_v), e - s))
        v_off += len(ids_v)
        va_raw_tot += e - s

    if pbar_s0 is not None:
        pbar_s0.close()

    val_ids = np.concatenate(va_ids_l).astype(np.int32)
    val_gated = np.concatenate(va_g_l).astype(np.bool_)
    val_tok_bits = np.concatenate(va_b_l).astype(np.float32)
    val_tok_lens = np.concatenate(va_l_l).astype(np.int16)
    np.save(cache_dir / "val_ids.npy", val_ids)
    np.save(cache_dir / "val_gated.npy", val_gated)
    np.save(cache_dir / "val_tok_bits.npy", val_tok_bits)
    np.save(cache_dir / "val_tok_lens.npy", val_tok_lens)

    meta = {
        "total_n": int(total_n),
        "vocab_size": int(vocab_size),
        "vocab_xz_bytes": int(len(vocab_xz)),
        "train_raw_bytes": int(tr_raw_tot),
        "train_tokens": int(tr_tok_tot),
        "train_b_per_tok": float(tr_raw_tot / max(tr_tok_tot, 1)),
        "train_gated_tok_frac": float(tr_gated_cnt / max(tr_tok_tot, 1)),
        "val_raw_bytes": int(va_raw_tot),
        "val_tokens": int(len(val_ids)),
        "val_b_per_tok": float(va_raw_tot / max(len(val_ids), 1)),
        "val_chunk_bounds": val_chunk_bounds,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[Stage 0 DONE ({time.perf_counter()-t0:.1f}s)] train={tr_tok_tot/1e6:.2f}M toks ({meta['train_b_per_tok']:.3f} B/tok, "
        f"gated={100*meta['train_gated_tok_frac']:.1f}%) | val={len(val_ids)/1e6:.3f}M toks ({va_raw_tot/1e6:.2f} MB across {n_val_chunks} spans)",
        flush=True,
    )
    return {
        "meta": meta,
        "train_ids": train_ids,
        "train_w": train_w,
        "val_ids": val_ids,
        "val_gated": val_gated,
        "val_tok_bits": val_tok_bits,
        "val_tok_lens": val_tok_lens,
        "val_chunk_bounds": val_chunk_bounds,
    }


# ============================================================================
# Async Background Batch Prefetcher (Pins TPU v5e-8 Utilization Near 100%!)
# ============================================================================
class AsyncScanBatchLoader:
    """Samples `[scan_steps, global_batch, ctx_len]` batches in a background thread, sharded across all TPU chips."""

    def __init__(
        self,
        train_ids: np.ndarray,
        train_w: np.ndarray,
        scan_steps: int,
        global_batch: int,
        ctx_len: int,
        scan_data_sh: Any,
        seed: int = 2026,
    ) -> None:
        self.train_ids = train_ids
        self.train_w = train_w
        self.scan_steps = scan_steps
        self.global_batch = global_batch
        self.ctx_len = ctx_len
        self.scan_data_sh = scan_data_sh
        self.rng = np.random.default_rng(seed)
        self.max_start = max(1, len(train_ids) - ctx_len - 2)
        self.q: queue.Queue[Any] = queue.Queue(maxsize=2)
        self.stop_ev = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _make_one(self) -> tuple[Any, Any, Any]:
        tot_b = self.scan_steps * self.global_batch
        starts = self.rng.integers(0, self.max_start, size=tot_b)
        ar = np.arange(self.ctx_len + 1, dtype=np.int64)
        idx = starts[:, None] + ar[None, :]
        win_ids = self.train_ids[idx]
        win_w = self.train_w[idx]

        x = win_ids[:, :-1].reshape(self.scan_steps, self.global_batch, self.ctx_len)
        y = win_ids[:, 1:].reshape(self.scan_steps, self.global_batch, self.ctx_len)
        w = win_w[:, 1:].reshape(self.scan_steps, self.global_batch, self.ctx_len)
        return (
            jax.device_put(x, self.scan_data_sh),
            jax.device_put(y, self.scan_data_sh),
            jax.device_put(w, self.scan_data_sh),
        )

    def _worker(self) -> None:
        while not self.stop_ev.is_set():
            item = self._make_one()
            while not self.stop_ev.is_set():
                try:
                    self.q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> tuple[Any, Any, Any]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


# ============================================================================
# Exact Held-Out Sliding-Window Evaluation Across All 8 TPU Chips!
# ============================================================================
def build_eval_windows(
    val_ids: np.ndarray,
    val_gated: np.ndarray,
    val_tok_bits: np.ndarray,
    val_tok_lens: np.ndarray,
    val_chunk_bounds: list[tuple[int, int, int]],
    ctx_len: int,
    n_dev: int,
    eval_per_dev_bs: int,
) -> dict[str, Any]:
    """Pre-pack 50%-overlap sliding windows into static `[n_batches, global_eval_bs, ctx_len]` arrays."""
    stride = ctx_len // 2
    x_list, y_list, sc_list, g_list, pb_list, ln_list = [], [], [], [], [], []
    for c_st, c_en, _ in val_chunk_bounds:
        pos = c_st
        while pos < c_en - 1:
            end = min(pos + ctx_len, c_en - 1)
            L = end - pos
            sc_start = 0 if pos == c_st else stride
            xb = np.zeros(ctx_len, dtype=np.int32)
            yb = np.zeros(ctx_len, dtype=np.int32)
            sm = np.zeros(ctx_len, dtype=np.float32)
            gb = np.zeros(ctx_len, dtype=np.bool_)
            pb = np.zeros(ctx_len, dtype=np.float32)
            ln = np.zeros(ctx_len, dtype=np.int16)

            xb[:L] = val_ids[pos:end]
            yb[:L] = val_ids[pos + 1 : end + 1]
            sm[sc_start:L] = 1.0
            gb[sc_start:L] = val_gated[pos + 1 + sc_start : end + 1]
            pb[sc_start:L] = val_tok_bits[pos + 1 + sc_start : end + 1]
            ln[sc_start:L] = val_tok_lens[pos + 1 + sc_start : end + 1]

            x_list.append(xb)
            y_list.append(yb)
            sc_list.append(sm)
            g_list.append(gb)
            pb_list.append(pb)
            ln_list.append(ln)
            if end >= c_en - 1:
                break
            pos += stride

    gbs = n_dev * eval_per_dev_bs
    n_real = len(x_list)
    pad_n = (gbs - (n_real % gbs)) % gbs
    for _ in range(pad_n):
        x_list.append(np.zeros(ctx_len, dtype=np.int32))
        y_list.append(np.zeros(ctx_len, dtype=np.int32))
        sc_list.append(np.zeros(ctx_len, dtype=np.float32))
        g_list.append(np.zeros(ctx_len, dtype=np.bool_))
        pb_list.append(np.zeros(ctx_len, dtype=np.float32))
        ln_list.append(np.zeros(ctx_len, dtype=np.int16))

    n_b = len(x_list) // gbs
    shape = (n_b, gbs, ctx_len)
    return {
        "x": np.stack(x_list).reshape(shape),
        "y": np.stack(y_list).reshape(shape),
        "score_mask": np.stack(sc_list).reshape(shape),
        "gated": np.stack(g_list).reshape(shape),
        "ppmd_bits": np.stack(pb_list).reshape(shape),
        "tok_lens": np.stack(ln_list).reshape(shape),
        "n_batches": n_b,
        "n_chunks": len(val_chunk_bounds),
    }


def make_sharded_eval_fn(cfg: TPULMConfig, qat_active: bool, rep_sh: Any, data_sh: Any) -> Any:
    def _eval_batch(p_c: Any, xb: Any, yb: Any, sm: Any, gb: Any, pb: Any, ln: Any) -> tuple[Any, Any, Any, Any]:
        logits = forward_logits(p_c, xb, cfg, qat_active=qat_active)
        logp = jax.nn.log_softmax(logits, axis=-1)
        bits = -jnp.take_along_axis(logp, yb[..., None], axis=-1)[..., 0] / math.log(2.0)
        hard_m = sm * (1.0 - gb.astype(jnp.float32))
        gate_m = sm * gb.astype(jnp.float32)

        bits_all = jnp.sum(bits * sm)
        bits_hard = jnp.sum(bits * hard_m)
        bits_hyb = bits_hard + jnp.sum(pb * gate_m)
        hard_bytes = jnp.sum(ln.astype(jnp.float32) * hard_m)
        return bits_all, bits_hard, bits_hyb, hard_bytes

    return jax.jit(
        _eval_batch,
        in_shardings=(rep_sh, data_sh, data_sh, data_sh, data_sh, data_sh, data_sh),
        out_shardings=(rep_sh, rep_sh, rep_sh, rep_sh),
    )


def run_eval_all_chips(
    p_rep: Any,
    eval_fn: Any,
    ev_pack: dict[str, Any],
    val_raw_bytes: int,
    data_sh: Any,
) -> dict[str, float]:
    tot_all = 8.0 * ev_pack["n_chunks"]
    tot_hard = 0.0
    tot_hyb = 8.0 * ev_pack["n_chunks"]
    tot_hb = 0.0

    for bi in range(ev_pack["n_batches"]):
        b_all, b_hard, b_hyb, hb = eval_fn(
            p_rep,
            jax.device_put(ev_pack["x"][bi], data_sh),
            jax.device_put(ev_pack["y"][bi], data_sh),
            jax.device_put(ev_pack["score_mask"][bi], data_sh),
            jax.device_put(ev_pack["gated"][bi], data_sh),
            jax.device_put(ev_pack["ppmd_bits"][bi], data_sh),
            jax.device_put(ev_pack["tok_lens"][bi], data_sh),
        )
        tot_all += float(b_all)
        tot_hard += float(b_hard)
        tot_hyb += float(b_hyb)
        tot_hb += float(hb)

    return {
        "val_bpb_all": tot_all / max(val_raw_bytes, 1),
        "val_bpb_hybrid": tot_hyb / max(val_raw_bytes, 1),
        "val_bpb_hard": tot_hard / max(tot_hb, 1.0),
    }


# ============================================================================
# Unified Training Stage Runner (Early Stopping patience=4 + Best/Last Checkpoints!)
# ============================================================================
def run_training_stage(
    stage_name: str,
    params_init: dict[str, Any],
    cfg: TPULMConfig,
    ds: dict[str, Any],
    ev_pack: dict[str, Any],
    ckpt_dir: Path,
    max_epochs: float,
    eval_every_epochs: float,
    patience: int,
    base_lr: float,
    min_lr_ratio: float,
    warmup_frac: float,
    global_batch: int,
    scan_steps: int,
    qat_active: bool,
    rd_strength: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Stage 1 (BF16) or Stage 2 (INT4 RD-QAT) with cosine LR, patience early stopping, and atomic best/last saves."""
    devs = jax.devices()
    n_dev = len(devs)
    mesh = Mesh(np.array(devs), ("data",))
    rep_sh = NamedSharding(mesh, P())
    scan_data_sh = NamedSharding(mesh, P(None, "data", None))
    eval_data_sh = NamedSharding(mesh, P("data", None))

    toks_per_step = global_batch * cfg.ctx_len
    n_train_toks = len(ds["train_ids"])
    steps_per_epoch = max(scan_steps, int(round(n_train_toks / toks_per_step)))
    # Align eval interval to a clean multiple of `scan_steps`!
    eval_interval_scans = max(1, int(round((eval_every_epochs * steps_per_epoch) / scan_steps)))
    eval_interval_steps = eval_interval_scans * scan_steps
    max_scans = max(eval_interval_scans, int(math.ceil((max_epochs * steps_per_epoch) / scan_steps)))
    total_steps = max_scans * scan_steps
    warmup_steps = max(scan_steps, int(round(total_steps * warmup_frac)))

    print(f"\n{'='*104}", flush=True)
    print(
        f"[{stage_name}] qat={qat_active} | rd_str={rd_strength} | lr={base_lr:.2e} -> {base_lr*min_lr_ratio:.2e} | "
        f"max_epochs={max_epochs} ({total_steps:,d} steps, {steps_per_epoch:,d} st/ep) | "
        f"eval every {eval_interval_steps:,d} st | patience={patience} | bs={global_batch}x{cfg.ctx_len} (scan={scan_steps})",
        flush=True,
    )
    print(f"{'='*104}", flush=True)

    opt_state = init_adamw_state(params_init)
    p_rep = jax.device_put(params_init, rep_sh)
    o_rep = jax.device_put(opt_state, rep_sh)

    def _scan_step(p_c: Any, o_c: Any, xs: Any, ys: Any, ws: Any, lr_v: Any, rd_v: Any) -> tuple[Any, Any, Any]:
        def _body(carry: tuple[Any, Any], batch: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any], Any]:
            pp, oo = carry
            xb, yb, wb = batch
            (_, ce), grads = jax.value_and_grad(compute_weighted_ce_loss, has_aux=True)(
                pp, xb, yb, wb, cfg, qat_active, rd_v
            )
            pp_new, oo_new, _ = adamw_step(pp, oo, grads, lr_v)
            return (pp_new, oo_new), ce

        (p_out, o_out), ces = lax.scan(_body, (p_c, o_c), (xs, ys, ws))
        return p_out, o_out, jnp.mean(ces)

    jit_train_step = jax.jit(
        _scan_step,
        in_shardings=(rep_sh, rep_sh, scan_data_sh, scan_data_sh, scan_data_sh, rep_sh, rep_sh),
        out_shardings=(rep_sh, rep_sh, rep_sh),
        donate_argnums=(0, 1),
    )
    jit_eval_fn = make_sharded_eval_fn(cfg, qat_active=qat_active, rep_sh=rep_sh, data_sh=eval_data_sh)
    loader = AsyncScanBatchLoader(ds["train_ids"], ds["train_w"], scan_steps, global_batch, cfg.ctx_len, scan_data_sh, seed=seed)

    best_metric = float("inf")
    best_step = 0
    best_val_info: dict[str, Any] = {}
    no_improve = 0
    history: list[dict[str, Any]] = []
    vocab_mb = ds["meta"]["vocab_xz_bytes"] / 1e6
    val_raw_bytes = ds["meta"]["val_raw_bytes"]
    b_per_tok = ds["meta"]["train_b_per_tok"]
    flops_per_tok = estimate_flops_per_token(cfg)
    _, peak_tflops = detect_peak_tflops()

    best_path = ckpt_dir / f"{stage_name}_best.npz"
    last_path = ckpt_dir / f"{stage_name}_last.npz"

    t_stage0 = time.perf_counter()
    t_interval = t_stage0
    t_last_scan = t_stage0
    loss_acc = 0.0
    loss_n = 0
    pbar: Any = None

    def _open_epoch_pbar(next_scan_idx: int) -> Any:
        if tqdm is None:
            return None
        rem_scans = min(eval_interval_scans, max_scans - next_scan_idx + 1)
        ep_start = ((next_scan_idx - 1) * scan_steps) / max(steps_per_epoch, 1)
        ep_end = min(max_epochs, ((next_scan_idx - 1 + rem_scans) * scan_steps) / max(steps_per_epoch, 1))
        return tqdm(
            total=rem_scans * scan_steps,
            desc=f"[{stage_name}] ep {ep_start:.1f}->{ep_end:.1f}/{max_epochs:.0f}",
            unit="st",
            dynamic_ncols=True,
            mininterval=1.0,
            leave=False,
            file=sys.stdout,
        )

    try:
        for scan_idx in range(1, max_scans + 1):
            if pbar is None and scan_idx > 1:
                pbar = _open_epoch_pbar(scan_idx)

            cur_step = scan_idx * scan_steps
            # Cosine LR schedule with linear warmup
            if cur_step <= warmup_steps:
                lr_now = base_lr * (cur_step / max(warmup_steps, 1))
            else:
                prog = min(1.0, (cur_step - warmup_steps) / max(1, total_steps - warmup_steps))
                lr_now = base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

            # Ramp RD-QAT penalty gently over first 10% of Stage 2 so INT4 stabilizes cleanly
            if qat_active and rd_strength > 0.0:
                rd_now = rd_strength * min(1.0, cur_step / max(1.0, 0.10 * total_steps))
            else:
                rd_now = 0.0

            xs, ys, ws = loader.next_batch()
            lr_rep = jax.device_put(jnp.array(lr_now, dtype=jnp.float32), rep_sh)
            rd_rep = jax.device_put(jnp.array(rd_now, dtype=jnp.float32), rep_sh)

            t_s0 = time.perf_counter()
            p_rep, o_rep, ce_mean = jit_train_step(p_rep, o_rep, xs, ys, ws, lr_rep, rd_rep)
            ce_val = float(ce_mean)
            dt_scan = max(time.perf_counter() - t_s0, 1e-6)
            loss_acc += ce_val
            loss_n += 1

            if scan_idx == 1:
                print(
                    f"  [XLA Compiled + First {scan_steps} steps] loss={ce_val/math.log(2.0):.4f} bpt | "
                    f"compile+step={time.perf_counter()-t_stage0:.1f}s",
                    flush=True,
                )
                t_interval = time.perf_counter()
                t_last_scan = t_interval
                if scan_idx % eval_interval_scans != 0 and scan_idx < max_scans:
                    pbar = _open_epoch_pbar(1)
                    if pbar is not None:
                        pbar.update(scan_steps)
            elif pbar is not None:
                tok_s_live = (scan_steps * toks_per_step) / dt_scan
                tf_live = (tok_s_live * flops_per_tok) / 1e12
                mbs_live = (tok_s_live * b_per_tok) / 1e6
                pbar.update(scan_steps)
                pbar.set_postfix(
                    loss=f"{ce_val/math.log(2.0):.3f}bpt",
                    lr=f"{lr_now:.1e}",
                    tf=f"{tf_live:.1f}",
                    mbs=f"{mbs_live:.2f}",
                    refresh=False,
                )
                t_last_scan = time.perf_counter()

            # Periodic Held-Out Validation + Best/Last Checkpoint + Early Stopping Check
            if (scan_idx % eval_interval_scans == 0) or (scan_idx == max_scans):
                if pbar is not None:
                    pbar.close()
                    pbar = None
                dt_int = max(time.perf_counter() - t_interval, 1e-6)
                steps_in_int = loss_n * scan_steps
                toks_s = (steps_in_int * toks_per_step) / dt_int
                mb_s = (toks_s * b_per_tok) / 1e6
                mfu = 100.0 * (toks_s * flops_per_tok / 1e12) / max(peak_tflops, 1e-6) if jax.default_backend() in ("tpu", "gpu") else 0.0
                tr_bpt = (loss_acc / max(loss_n, 1)) / math.log(2.0)

                t_ev0 = time.perf_counter()
                ev = run_eval_all_chips(p_rep, jit_eval_fn, ev_pack, val_raw_bytes, eval_data_sh)
                ev_sec = time.perf_counter() - t_ev0
                ep_now = cur_step / max(steps_per_epoch, 1)

                # Pull host copy of params for exact checkpointing & INT4 MDL check
                p_host = jax.device_get(p_rep)
                wt_mb = 0.0
                shannon_bpp = 0.0
                if qat_active:
                    wt_st = export_int4_stats_and_pack(p_host, out_packed_path=None)
                    wt_mb = wt_st["best_weight_bytes"] / 1e6
                    shannon_bpp = wt_st["shannon_bpp"]
                    # Track Stage 2 early stopping directly on TRUE INT4 Projected 1 GB MDL!
                    proj_mdl = (352_001_901.0 * ev["val_bpb_all"] / 8e6) + 2.0 * wt_mb + vocab_mb
                    tracked_metric = proj_mdl
                else:
                    proj_mdl = 352_001_901.0 * ev["val_bpb_all"] / 8e6
                    tracked_metric = ev["val_bpb_all"]

                is_best = tracked_metric < best_metric - 1e-4
                if is_best:
                    best_metric = tracked_metric
                    best_step = cur_step
                    no_improve = 0
                else:
                    no_improve += 1

                rec = {
                    "stage": stage_name,
                    "step": int(cur_step),
                    "epoch": float(ep_now),
                    "lr": float(lr_now),
                    "train_bpt": float(tr_bpt),
                    "val_bpb_all": float(ev["val_bpb_all"]),
                    "val_bpb_hybrid": float(ev["val_bpb_hybrid"]),
                    "val_bpb_hard": float(ev["val_bpb_hard"]),
                    "wt_mb": float(wt_mb),
                    "shannon_bpp": float(shannon_bpp),
                    "proj_mdl_mb": float(proj_mdl),
                    "toks_per_sec": float(toks_s),
                    "bodies_mb_s": float(mb_s),
                    "mfu_pct": float(mfu),
                    "is_best": bool(is_best),
                    "no_improve": int(no_improve),
                    "elapsed_sec": float(time.perf_counter() - t_stage0),
                }
                history.append(rec)

                # ALWAYS save `last` atomically, and update `best` whenever improved!
                save_checkpoint_npz(last_path, p_host, cfg, rec, also_save_int4=qat_active)
                if is_best:
                    wt_best = save_checkpoint_npz(best_path, p_host, cfg, rec, also_save_int4=qat_active)
                    best_val_info = {**rec, "wt_stats": wt_best}

                wt_tag = f" | INT4wt={wt_mb:.2f}MB ({shannon_bpp:.2f}b/p) MDL={proj_mdl:.2f}MB" if qat_active else f" | raw_stream={proj_mdl:.2f}MB"
                star = " *BEST*" if is_best else f" (pat {no_improve}/{patience})"
                print(
                    f"  ep={ep_now:5.2f} st={cur_step:6d} | tr={tr_bpt:.4f} | val_all={ev['val_bpb_all']:.4f} "
                    f"hyb={ev['val_bpb_hybrid']:.4f} hard={ev['val_bpb_hard']:.4f}{wt_tag} | "
                    f"{mb_s:5.2f} MB/s (MFU={mfu:4.1f}%) | ev={ev_sec:.1f}s{star}",
                    flush=True,
                )

                loss_acc = 0.0
                loss_n = 0
                t_interval = time.perf_counter()

                if no_improve >= patience:
                    print(
                        f"  ==> [EARLY STOPPING] No improvement for {patience} consecutive evals! "
                        f"Best was step={best_step} ({best_metric:.4f}). Reloading `{best_path.name}`!",
                        flush=True,
                    )
                    break
    finally:
        if pbar is not None:
            pbar.close()
        loader.close()

    # Reload exact best checkpoint before returning!
    best_params, _, _ = load_checkpoint_npz(best_path)
    return best_params, {"stage": stage_name, "best": best_val_info, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser()
    # Architecture (defaults = proven Looped Wide 4x3 = 12 effective layers, d=512, ctx=1024!)
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-unique-layers", type=int, default=4)
    ap.add_argument("--n-loops", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-kv-heads", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=1536)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--ctx-len", type=int, default=1024)
    ap.add_argument("--no-remat", action="store_true")
    # TPU batch & scan loop
    ap.add_argument("--global-batch", type=int, default=512, help="Global batch across all 8 TPU chips (default 512 = 64/chip)")
    ap.add_argument("--scan-steps", type=int, default=20, help="Fused lax.scan steps per TPU dispatch (default 20)")
    ap.add_argument("--eval-per-dev-bs", type=int, default=32)
    # Stage 1 (BF16 Base Model) + Early Stopping
    ap.add_argument("--stage1-max-epochs", type=float, default=25.0)
    ap.add_argument("--stage1-eval-every", type=float, default=1.0, help="Eval & checkpoint every N epochs in Stage 1")
    ap.add_argument("--stage1-lr", type=float, default=1.2e-3)
    ap.add_argument("--patience", type=int, default=4, help="Early stopping patience (default 4 evals)")
    # Stage 2 (INT4 Proximal RD-QAT Refinement) + Own Early Stopping
    ap.add_argument("--stage2-max-epochs", type=float, default=8.0)
    ap.add_argument("--stage2-eval-every", type=float, default=0.5)
    ap.add_argument("--stage2-lr", type=float, default=3.0e-4)
    ap.add_argument("--rd-strength", type=float, default=0.0025)
    ap.add_argument("--only-stage2", action="store_true", help="Skip Stage 1 and refine directly from --stage1-ckpt!")
    ap.add_argument("--stage1-ckpt", type=str, default="", help="Optional path to saved stage1_bf16_best.npz")
    # Paths & quick local CPU verification
    ap.add_argument("--data-dir", type=str, default="", help="Optional explicit path to enwik9-v20-prelm-1gb dir")
    ap.add_argument("--max-bytes", type=int, default=0, help="0 = ALL 352,001,901 bytes of bodies.bin!")
    ap.add_argument("--out-dir", type=str, default="", help="Output checkpoints dir (e.g. /content/drive/MyDrive/hutter_sub100/run1)")
    ap.add_argument("--cache-dir", type=str, default="", help="Optional fast local SSD dir for bpe2048 .npy cache (e.g. /content/bpe2048_cache)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--quick", action="store_true", help="Tiny local CPU smoke test verifying Stage 0 + 1 + 2 + early stop + checkpoints")
    args = ap.parse_args()

    n_dev = jax.local_device_count()
    hw_name, peak_tf = detect_peak_tflops()
    if args.quick:
        args.max_bytes = 256_000
        args.vocab_size = 512
        args.d_model = 64
        args.n_unique_layers = 2
        args.n_loops = 2
        args.n_heads = 4
        args.n_kv_heads = 2
        args.d_ff = 128
        args.ctx_len = 64
        args.global_batch = max(4, n_dev)
        args.scan_steps = 2
        args.eval_per_dev_bs = 4
        args.stage1_max_epochs = 0.25
        args.stage1_eval_every = 0.10
        args.stage2_max_epochs = 0.20
        args.stage2_eval_every = 0.10
        args.patience = 2

    print(f"[TPU/GPU Trainer] backend={jax.default_backend()} | hw={hw_name} ({peak_tf:.0f} TF peak) | devices={n_dev}", flush=True)
    prelm_dir = find_prelm_dir(args.data_dir)
    assert prelm_dir is not None, "Could not find frozen `bodies.bin`! Pass --data-dir or download via kagglehub."

    if args.out_dir:
        base_work = Path(args.out_dir)
    elif Path("/kaggle/working").exists():
        base_work = Path("/kaggle/working")
    elif Path("/content").exists():
        base_work = Path("/content/hutter_runs")
    else:
        base_work = REPO_ROOT / "runs" / "tpu_smoke"
    ckpt_dir = base_work / "checkpoints"
    cache_dir = Path(args.cache_dir) if args.cache_dir else (Path("/content/bpe2048_cache") if Path("/content").exists() else base_work / "bpe2048_cache")

    # Stage 0: Global BPE Tokenizer + Cached Arrays
    ds = prepare_or_load_bpe2048_dataset(
        prelm_dir=prelm_dir,
        cache_dir=cache_dir,
        ckpt_dir=ckpt_dir,
        vocab_size=args.vocab_size,
        max_bytes=args.max_bytes,
        val_total_bytes=16_000 if args.quick else 2_000_000,
        n_val_chunks=2 if args.quick else 4,
    )

    cfg = TPULMConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_unique_layers=args.n_unique_layers,
        n_loops=args.n_loops,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        lora_rank=args.lora_rank,
        ctx_len=args.ctx_len,
        use_remat=not args.no_remat,
    )
    ev_pack = build_eval_windows(
        ds["val_ids"], ds["val_gated"], ds["val_tok_bits"], ds["val_tok_lens"],
        ds["val_chunk_bounds"], cfg.ctx_len, n_dev, args.eval_per_dev_bs,
    )

    summary: dict[str, Any] = {"config": asdict(cfg), "dataset": ds["meta"]}

    # Stage 1: BF16 Base LM Training (or load existing stage1_bf16_best.npz)
    if args.only_stage2:
        s1_path = Path(args.stage1_ckpt) if args.stage1_ckpt else (ckpt_dir / "stage1_bf16_best.npz")
        assert s1_path.exists(), f"Missing Stage 1 checkpoint for --only-stage2: {s1_path}"
        best_s1_params, cfg_loaded, s1_meta = load_checkpoint_npz(s1_path)
        cfg = cfg_loaded
        print(f"[Stage 1 SKIPPED] Loaded best BF16 checkpoint from {s1_path} (val_bpb_all={s1_meta.get('val_bpb_all')})", flush=True)
        summary["stage1"] = {"loaded_from": str(s1_path), "meta": s1_meta}
    else:
        if args.stage1_ckpt and Path(args.stage1_ckpt).exists():
            init_p, _, _ = load_checkpoint_npz(Path(args.stage1_ckpt))
            print(f"[Stage 1 RESUME] Loaded initial weights from {args.stage1_ckpt}", flush=True)
        else:
            init_p = init_params(cfg, seed=args.seed)
        print(f"[Model] Phase2LoopedBPE: {count_params(init_p)/1e6:.2f}M unique params ({cfg.n_unique_layers}x{cfg.n_loops}={cfg.n_eff_layers} eff layers!)", flush=True)
        best_s1_params, s1_res = run_training_stage(
            stage_name="stage1_bf16",
            params_init=init_p,
            cfg=cfg,
            ds=ds,
            ev_pack=ev_pack,
            ckpt_dir=ckpt_dir,
            max_epochs=args.stage1_max_epochs,
            eval_every_epochs=args.stage1_eval_every,
            patience=args.patience,
            base_lr=args.stage1_lr,
            min_lr_ratio=0.05,
            warmup_frac=0.05,
            global_batch=args.global_batch,
            scan_steps=args.scan_steps,
            qat_active=False,
            rd_strength=0.0,
            seed=args.seed,
        )
        summary["stage1"] = s1_res

    # Stage 2: Dedicated INT4 Proximal RD-QAT Refinement (starts from best BF16 checkpoint!)
    _, s2_res = run_training_stage(
        stage_name="stage2_int4",
        params_init=best_s1_params,
        cfg=cfg,
        ds=ds,
        ev_pack=ev_pack,
        ckpt_dir=ckpt_dir,
        max_epochs=args.stage2_max_epochs,
        eval_every_epochs=args.stage2_eval_every,
        patience=args.patience,
        base_lr=args.stage2_lr,
        min_lr_ratio=0.05,
        warmup_frac=0.05,
        global_batch=args.global_batch,
        scan_steps=args.scan_steps,
        qat_active=True,
        rd_strength=args.rd_strength,
        seed=args.seed + 999,
    )
    summary["stage2"] = s2_res

    sum_path = ckpt_dir / "run_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE!] Downloadable checkpoints saved under: {ckpt_dir}", flush=True)
    for fp in sorted(ckpt_dir.glob("*")):
        print(f"  - {fp.name:<34s} ({fp.stat().st_size/1e6:6.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
