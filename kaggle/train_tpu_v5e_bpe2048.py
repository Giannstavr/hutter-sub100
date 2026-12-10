"""Full 1 GB (`352,001,901 B` `bodies.bin`) 2-Stage TPU/GPU Champion Trainer (`bpe_2048`).

Hutter Prize MDL Mode — Trains on 100.00% of `bodies.bin` as ONE unbroken continuous stream
(ZERO held-out holes, ZERO slices, pure maximum memorization of `enwik9`!):

  STAGE 0 — Frozen Global `bpe_2048` Tokenizer & Full-100% Continuous Stream Cache:
    - Fits 100% lossless raw-byte BPE (`V=2048`) evenly across ALL 352,001,901 B of `bodies.bin`
    - Saves `bpe_2048_tokenizer.json`, `bpe_2048_id2bytes.bin.xz` (`~5 KB` compressed!)
    - Encodes 100.00% of `bodies.bin` continuously into `train_ids.npy` and exact MDL mask `train_w.npy`
      (`1.0` on active tokens, `0.0` on all-gated PPMd>=0.90 tokens -> training loss IS exact bits/active-token!)

  STAGE 1 — Full BF16 Base LM Training (Max GPU/TPU MFU via `lax.scan` + Async CPU Prefetch!):
    - Looped Wide Transformer (`4x3 = 12` eff layers, `d=512`, `ff=1536`, `ctx=1024`, GQA-2,
      RoPE, SwiGLU, Per-Loop Rank-8 LoRA, `B5` AttnRes DepthQuery, `B6` Value Embeddings!)
    - Cosine LR with linear warmup + Early Stopping (`patience = 4` on exact full-352MB training `bpb`)
    - ALWAYS atomically saves BOTH `stage1_bf16_best.npz` AND `stage1_bf16_last.npz`!

  STAGE 2 — Dedicated Per-Out-Channel INT4 (`-7..7`) Proximal RD-QAT Refinement:
    - Loads `stage1_bf16_best.npz` (or `--only-stage2 --stage1-ckpt <path>` anytime!)
    - Fresh Cosine LR + own Early Stopping (`patience = 4`) tracked directly on **TRUE INT4 352MB MDL**
      (`exact_352M_bodies_MB + real_compressed_INT4_wt_MB + vocab_MB`)!
    - ALWAYS atomically saves `stage2_int4_best.npz` (+ `.h100w`), `stage2_int4_last.npz`,
      and `run_summary.json` — ready to download for all post-LM stages (`TTT`/`B10`/`B11`/`B12v4`/`B14`)!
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
    init_lsq_log_scales,
    init_params,
    load_checkpoint_npz,
    muon_adamw_step,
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
# Stage 0: Frozen Global `bpe_2048` Tokenizer + 100.00% Continuous Stream Cache
# ============================================================================
def prepare_or_load_bpe2048_dataset(
    prelm_dir: Path,
    cache_dir: Path,
    ckpt_dir: Path,
    vocab_size: int = 2048,
    max_bytes: int = 0,
) -> dict[str, Any]:
    """Encode 100.00% of `bodies.bin` as ONE unbroken stream with exact MDL binary loss mask (w=0 on gated, w=1 on active)."""
    from tokenizers import Tokenizer, models, trainers

    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / f"bpe_{vocab_size}_full100_meta.json"
    tok_path = ckpt_dir / f"bpe_{vocab_size}_tokenizer.json"

    bod_mm = np.memmap(prelm_dir / "bodies.bin", dtype=np.uint8, mode="r")
    pb_mm = np.memmap(prelm_dir / "prelm_byte_bits_u8.bin", dtype=np.uint8, mode="r")
    pd_mm = np.memmap(prelm_dir / "ppmd_byte_diag_u8.bin", dtype=np.uint8, mode="r")
    total_n = min(len(bod_mm), max_bytes) if max_bytes > 0 else len(bod_mm)

    if meta_path.exists() and tok_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            int(meta.get("cache_version", 0)) == 2
            and int(meta.get("total_n", -1)) == total_n
            and int(meta.get("vocab_size", -1)) == vocab_size
        ):
            print(
                f"[Stage 0] Loaded cached 100% continuous bpe_{vocab_size} stream from {cache_dir} "
                f"({meta['train_tokens']/1e6:.2f}M toks, {meta['train_b_per_tok']:.3f} B/tok, "
                f"gated={100*meta['train_gated_tok_frac']:.1f}%)!",
                flush=True,
            )
            return {
                "meta": meta,
                "train_ids": np.load(cache_dir / "train_ids_full100.npy", mmap_mode="r"),
                "train_w": np.load(cache_dir / "train_w_full100.npy", mmap_mode="r"),
            }

    t0 = time.perf_counter()

    # 1) Reuse frozen tokenizer if already saved in ckpt_dir (100% identical token IDs on cross-hardware resume!)
    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
        print(f"[Stage 0] Reusing frozen tokenizer from {tok_path} (exact cross-hardware resume parity!)", flush=True)
    else:
        # Sample 8 MB evenly across ALL 352 MB of `bodies.bin` to fit the global BPE vocabulary
        fit_total = min(8_000_000, total_n)
        n_probes = 16
        per_probe = max(256, fit_total // n_probes)
        fit_chunks: list[str] = []
        for k in range(n_probes):
            s = int((k / n_probes) * max(1, total_n - per_probe))
            sl = np.array(bod_mm[s : min(s + per_probe, total_n)], dtype=np.uint8)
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
        f"[Stage 0] Global bpe_{vocab_size} ready in {time.perf_counter()-t0:.1f}s "
        f"(vocab.xz={len(vocab_xz)/1000:.1f} KB). Encoding 100.00% continuous stream ({total_n/1e6:.2f} MB)...",
        flush=True,
    )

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

    blk_sz = 16_384
    batch_blks = 64  # 1 MB per Rust batch call
    ids_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    tr_gated_cnt = 0
    tr_tok_tot = 0
    gated_prelm_bits = 0.0
    checked = False

    for b_start in range(0, total_n, blk_sz * batch_blks):
        b_end = min(b_start + blk_sz * batch_blks, total_n)
        raw_sl = np.array(bod_mm[b_start:b_end], dtype=np.uint8)
        pb_sl = np.array(pb_mm[b_start:b_end], dtype=np.uint8)
        pd_sl = np.array(pd_mm[b_start:b_end], dtype=np.uint8)
        g_sl = ((pd_sl & 0x80) != 0) & ((pd_sl & 0x7F) <= 2)

        strs = [_bytes_to_u(raw_sl[j : j + blk_sz]) for j in range(0, len(raw_sl), blk_sz)]
        encs = tok.encode_batch(strs)
        flat_ids = np.array([tid for enc in encs for tid in enc.ids], dtype=np.int32)
        if not checked:
            rec = b"".join(id2b[int(i)] for i in encs[0].ids)
            assert rec == raw_sl[: min(blk_sz, len(raw_sl))].tobytes(), "BPE lossless round-trip FAILED!"
            checked = True

        t_lens = id_lens[flat_ids]
        starts = np.empty(len(flat_ids), dtype=np.int64)
        starts[0] = 0
        if len(flat_ids) > 1:
            np.cumsum(t_lens[:-1], dtype=np.int64, out=starts[1:])
        assert int(starts[-1] + t_lens[-1]) == len(raw_sl), "BPE alignment length mismatch!"

        # Exact MDL binary mask: 0.0 on all-gated PPMd>=0.90 tokens, 1.0 on ALL active LM tokens!
        g_cnt = np.add.reduceat(g_sl.astype(np.int32), starts)
        tok_g = g_cnt == t_lens
        tok_bits = np.add.reduceat(pb_sl.astype(np.float32), starts) * (1.0 / 32.0)

        w_sl = (~tok_g).astype(np.float32)
        ids_parts.append(flat_ids)
        w_parts.append(w_sl)
        tr_gated_cnt += int(tok_g.sum())
        tr_tok_tot += len(flat_ids)
        gated_prelm_bits += float(tok_bits[tok_g].sum())
        if pbar_s0 is not None:
            pbar_s0.update(b_end - b_start)

    if pbar_s0 is not None:
        pbar_s0.close()

    train_ids = np.concatenate(ids_parts).astype(np.int32)
    train_w = np.concatenate(w_parts).astype(np.float32)
    np.save(cache_dir / "train_ids_full100.npy", train_ids)
    np.save(cache_dir / "train_w_full100.npy", train_w)

    active_toks = tr_tok_tot - tr_gated_cnt
    meta = {
        "cache_version": 2,
        "mode": "full100_unweighted_mdl",
        "total_n": int(total_n),
        "vocab_size": int(vocab_size),
        "vocab_xz_bytes": int(len(vocab_xz)),
        "train_raw_bytes": int(total_n),
        "train_tokens": int(tr_tok_tot),
        "active_tokens": int(active_toks),
        "gated_tokens": int(tr_gated_cnt),
        "gated_prelm_bits": float(gated_prelm_bits),
        "train_b_per_tok": float(total_n / max(tr_tok_tot, 1)),
        "train_gated_tok_frac": float(tr_gated_cnt / max(tr_tok_tot, 1)),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[Stage 0 DONE ({time.perf_counter()-t0:.1f}s)] 100% continuous stream: {tr_tok_tot/1e6:.2f}M toks "
        f"({meta['train_b_per_tok']:.3f} B/tok | active={active_toks/1e6:.2f}M | gated={100*meta['train_gated_tok_frac']:.1f}% = {gated_prelm_bits/8e6:.2f} MB Pre-LM)",
        flush=True,
    )
    return {
        "meta": meta,
        "train_ids": train_ids,
        "train_w": train_w,
    }


# ============================================================================
# Async Full-Coverage Epoch Batch Prefetcher (100% of 352 MB Every Epoch!)
# ============================================================================
class AsyncScanBatchLoader:
    """Shuffles non-overlapping `ctx_len` blocks across 100% of `bodies.bin` every epoch (random phase shift per epoch!)."""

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
        self.n_toks = len(train_ids)
        self.ar = np.arange(ctx_len + 1, dtype=np.int64)
        self._block_starts = self._new_epoch_order()
        self._cursor = 0
        self.q: queue.Queue[Any] = queue.Queue(maxsize=2)
        self.stop_ev = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _new_epoch_order(self) -> np.ndarray:
        """Build a full-coverage shuffled list of block starts covering 100% of the stream with shifted boundaries."""
        max_end = self.n_toks - self.ctx_len - 1
        if max_end <= 0:
            return np.zeros((1,), dtype=np.int64)
        shift = int(self.rng.integers(0, min(self.ctx_len, max_end + 1)))
        starts = np.arange(shift, max_end + 1, self.ctx_len, dtype=np.int64)
        if shift > 0:
            # Include the prefix [0..ctx_len] so even the first `shift` tokens are covered!
            starts = np.concatenate([np.array([0], dtype=np.int64), starts])
        if len(starts) == 0 or starts[-1] < max_end:
            # Include the exact tail [max_end..n_toks] so 100.000% of bytes up to EOF are covered!
            starts = np.concatenate([starts, np.array([max_end], dtype=np.int64)])
        return self.rng.permutation(starts)

    def _next_starts(self, count: int) -> np.ndarray:
        out = np.empty(count, dtype=np.int64)
        filled = 0
        while filled < count:
            rem = len(self._block_starts) - self._cursor
            if rem <= 0:
                self._block_starts = self._new_epoch_order()
                self._cursor = 0
                rem = len(self._block_starts)
            take = min(count - filled, rem)
            out[filled : filled + take] = self._block_starts[self._cursor : self._cursor + take]
            self._cursor += take
            filled += take
        return out

    def _make_one(self) -> tuple[Any, Any, Any]:
        tot_b = self.scan_steps * self.global_batch
        starts = self._next_starts(tot_b)
        idx = starts[:, None] + self.ar[None, :]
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
# Unified Training Stage Runner (100% Continuous 352 MB MDL + Plateau LR + Early Stop!)
# ============================================================================
def run_training_stage(
    stage_name: str,
    params_init: dict[str, Any],
    cfg: TPULMConfig,
    ds: dict[str, Any],
    ckpt_dir: Path,
    max_epochs: float,
    eval_every_epochs: float,
    patience: int,
    lr_patience: int,
    base_lr: float,
    min_lr_ratio: float,
    warmup_steps: int,
    global_batch: int,
    scan_steps: int,
    qat_active: bool,
    rd_strength: float,
    weight_decay: float,
    seed: int,
    resume_meta: dict[str, Any] | None = None,
    cosine_cooldown: bool = False,
    min_delta_mb: float = 0.05,
    optimizer_name: str = "adamw",
    muon_lr_ratio: float = 20.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Stage 1 (BF16) or Stage 2 (INT4 RD-QAT) on 100.00% of `bodies.bin` until early stopping or WSD cooldown finishes!"""
    devs = jax.devices()
    mesh = Mesh(np.array(devs), ("data",))
    rep_sh = NamedSharding(mesh, P())
    scan_data_sh = NamedSharding(mesh, P(None, "data", None))

    toks_per_step = global_batch * cfg.ctx_len
    n_train_toks = len(ds["train_ids"])
    steps_per_epoch = max(scan_steps, int(round(n_train_toks / toks_per_step)))
    eval_interval_scans = max(1, int(round((eval_every_epochs * steps_per_epoch) / scan_steps)))
    eval_interval_steps = eval_interval_scans * scan_steps
    # `max_epochs <= 0` means UNLIMITED: run purely until Plateau LR Decay + Early Stopping converges!
    max_scans = (
        max(eval_interval_scans, int(math.ceil((max_epochs * steps_per_epoch) / scan_steps)))
        if max_epochs > 0.0
        else 10**9
    )
    total_local_steps = max_scans * scan_steps
    warmup_steps = max(scan_steps, warmup_steps)
    min_lr = base_lr * min_lr_ratio
    rd_ramp_steps = max(float(scan_steps), 0.5 * steps_per_epoch)

    # Restore stateful resume info when continuing across hardware (respect explicit lower `base_lr`!)
    ep_offset = float(resume_meta.get("epoch", 0.0)) if resume_meta else 0.0
    step_offset = int(resume_meta.get("step", 0)) if resume_meta else 0
    lr_cap = min(base_lr, float(resume_meta.get("lr", base_lr))) if resume_meta else base_lr
    best_metric = float(resume_meta.get("tracked_metric", float("inf"))) if resume_meta else float("inf")
    is_resumed = resume_meta is not None and step_offset > 0

    cap_str = f"WSD-COSINE {max_epochs} ep" if (cosine_cooldown and max_epochs > 0.0) else (f"max_ep={max_epochs}" if max_epochs > 0.0 else "UNLIMITED (early-stop driven)")
    opt_tag = f"MUON(x{muon_lr_ratio:.0f})+AdamW" if optimizer_name == "muon" else "AdamW"
    print(f"\n{'='*104}", flush=True)
    print(
        f"[{stage_name}] 100% FULL-352MB MDL | opt={opt_tag} | qat={qat_active} | rd_str={rd_strength:.2e} | wd={weight_decay} | "
        f"lr={lr_cap:.2e} (min={min_lr:.1e}, min_delta={min_delta_mb:.3f}MB) | {cap_str} | "
        f"ckpt every {eval_interval_steps:,d} st ({eval_every_epochs} ep) | stop_pat={patience} | bs={global_batch}x{cfg.ctx_len} (scan={scan_steps})",
        flush=True,
    )
    if is_resumed:
        print(f"  [RESUMED] From ep={ep_offset:.2f} (step={step_offset:,d}) | lr={lr_cap:.2e} | best_metric={best_metric:.4f}", flush=True)
    print(f"{'='*104}", flush=True)

    opt_state = init_adamw_state(params_init)
    p_rep = jax.device_put(params_init, rep_sh)
    o_rep = jax.device_put(opt_state, rep_sh)

    use_muon = (optimizer_name == "muon") and (not qat_active)

    def _scan_step(p_c: Any, o_c: Any, xs: Any, ys: Any, ws: Any, lr_v: Any, rd_v: Any) -> tuple[Any, Any, Any]:
        def _body(carry: tuple[Any, Any], batch: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any], Any]:
            pp, oo = carry
            xb, yb, wb = batch
            (_, ce), grads = jax.value_and_grad(compute_weighted_ce_loss, has_aux=True)(
                pp, xb, yb, wb, cfg, qat_active, rd_v
            )
            if use_muon:
                pp_new, oo_new, _ = muon_adamw_step(
                    pp, oo, grads, lr_v, muon_lr_ratio=muon_lr_ratio, weight_decay=weight_decay
                )
            else:
                pp_new, oo_new, _ = adamw_step(pp, oo, grads, lr_v, weight_decay=weight_decay)
            return (pp_new, oo_new), ce

        (p_out, o_out), ces = lax.scan(_body, (p_c, o_c), (xs, ys, ws))
        return p_out, o_out, jnp.mean(ces)

    jit_train_step = jax.jit(
        _scan_step,
        in_shardings=(rep_sh, rep_sh, scan_data_sh, scan_data_sh, scan_data_sh, rep_sh, rep_sh),
        out_shardings=(rep_sh, rep_sh, rep_sh),
        donate_argnums=(0, 1),
    )
    loader = AsyncScanBatchLoader(ds["train_ids"], ds["train_w"], scan_steps, global_batch, cfg.ctx_len, scan_data_sh, seed=seed)

    meta = ds["meta"]
    total_n = float(meta["total_n"])
    active_toks = float(meta["active_tokens"])
    gated_prelm_bits = float(meta["gated_prelm_bits"])
    vocab_mb = float(meta["vocab_xz_bytes"]) / 1e6
    b_per_tok = float(meta["train_b_per_tok"])
    scale_352 = 352_001_901.0 / max(total_n, 1.0)
    FROZEN_SIDES_MB = 15.614152

    def _bpt_to_hybrid_bpb_and_mb(active_bpt: float) -> tuple[float, float]:
        tot_bits = active_toks * active_bpt + gated_prelm_bits
        hyb_bpb = tot_bits / max(total_n, 1.0)
        bodies_mb = (tot_bits * scale_352) / 8e6
        return hyb_bpb, bodies_mb

    flops_per_tok = estimate_flops_per_token(cfg)
    _, peak_tflops = detect_peak_tflops()

    best_step = step_offset
    best_info: dict[str, Any] = dict(resume_meta) if is_resumed and resume_meta else {}
    no_improve = 0
    lr_bad = 0
    history: list[dict[str, Any]] = []

    best_path = ckpt_dir / f"{stage_name}_best.npz"
    last_path = ckpt_dir / f"{stage_name}_last.npz"

    t_stage0 = time.perf_counter()
    t_interval = t_stage0
    interval_bpts: list[float] = []
    pbar: Any = None

    def _open_epoch_pbar(next_scan_idx: int) -> Any:
        if tqdm is None:
            return None
        rem_scans = min(eval_interval_scans, max_scans - next_scan_idx + 1)
        ep_start = ep_offset + ((next_scan_idx - 1) * scan_steps) / max(steps_per_epoch, 1)
        ep_end = ep_offset + ((next_scan_idx - 1 + rem_scans) * scan_steps) / max(steps_per_epoch, 1)
        cap_tag = f"/{max_epochs:.0f}" if max_epochs > 0.0 else ""
        return tqdm(
            total=rem_scans * scan_steps,
            desc=f"[{stage_name}] ep {ep_start:.1f}->{ep_end:.1f}{cap_tag}",
            unit="st",
            dynamic_ncols=True,
            mininterval=1.0,
            leave=False,
            file=sys.stdout,
        )

    try:
        scan_idx = 0
        while scan_idx < max_scans:
            scan_idx += 1
            if pbar is None and scan_idx > 1:
                pbar = _open_epoch_pbar(scan_idx)

            local_step = scan_idx * scan_steps
            cur_step = step_offset + local_step

            # LR schedule: either WSD Cosine Cooldown (`cosine_cooldown=True`) OR Infinite-Horizon Plateau Halving!
            if (not is_resumed) and (local_step <= warmup_steps):
                lr_now = lr_cap * (local_step / max(warmup_steps, 1))
            elif cosine_cooldown and max_epochs > 0.0:
                w_off = 0 if is_resumed else warmup_steps
                prog = min(1.0, max(0.0, (local_step - w_off) / max(1, total_local_steps - w_off)))
                lr_now = min_lr + (lr_cap - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
            else:
                lr_now = lr_cap

            # Ramp exact MDL RD-QAT penalty gently over first 0.5 epochs of Stage 2
            if qat_active and rd_strength > 0.0:
                rd_now = rd_strength * min(1.0, cur_step / rd_ramp_steps)
            else:
                rd_now = 0.0

            xs, ys, ws = loader.next_batch()
            lr_rep = jax.device_put(jnp.array(lr_now, dtype=jnp.float32), rep_sh)
            rd_rep = jax.device_put(jnp.array(rd_now, dtype=jnp.float32), rep_sh)

            t_s0 = time.perf_counter()
            p_rep, o_rep, ce_mean = jit_train_step(p_rep, o_rep, xs, ys, ws, lr_rep, rd_rep)
            bpt_now = float(ce_mean) / math.log(2.0)
            dt_scan = max(time.perf_counter() - t_s0, 1e-6)
            interval_bpts.append(bpt_now)

            if scan_idx == 1:
                hyb0, mb0 = _bpt_to_hybrid_bpb_and_mb(bpt_now)
                print(
                    f"  [XLA Compiled + First {scan_steps} steps] loss={bpt_now:.4f} bpt (hyb={hyb0:.4f} bpb, ~{mb0:.1f} MB) | "
                    f"compile+step={time.perf_counter()-t_stage0:.1f}s",
                    flush=True,
                )
                t_interval = time.perf_counter()
                if scan_idx % eval_interval_scans != 0 and scan_idx < max_scans:
                    pbar = _open_epoch_pbar(1)
                    if pbar is not None:
                        pbar.update(scan_steps)
            elif pbar is not None:
                tok_s_live = (scan_steps * toks_per_step) / dt_scan
                tf_live = (tok_s_live * flops_per_tok) / 1e12
                hyb_live, mb_live = _bpt_to_hybrid_bpb_and_mb(bpt_now)
                pbar.update(scan_steps)
                pbar.set_postfix(
                    bpt=f"{bpt_now:.3f}",
                    bpb=f"{hyb_live:.3f}",
                    mb=f"{mb_live:.1f}",
                    lr=f"{lr_now:.1e}",
                    tf=f"{tf_live:.1f}",
                    refresh=False,
                )

            # End-of-Epoch / Interval Checkpoint + Plateau LR Halving + Early Stopping!
            if (scan_idx % eval_interval_scans == 0) or (scan_idx == max_scans):
                if pbar is not None:
                    pbar.close()
                    pbar = None
                dt_int = max(time.perf_counter() - t_interval, 1e-6)
                steps_in_int = len(interval_bpts) * scan_steps
                toks_s = (steps_in_int * toks_per_step) / dt_int
                mb_s = (toks_s * b_per_tok) / 1e6
                tf_int = (toks_s * flops_per_tok) / 1e12
                mfu = 100.0 * tf_int / max(peak_tflops, 1e-6) if jax.default_backend() in ("tpu", "gpu") else 0.0

                ep_bpt = float(np.mean(interval_bpts))
                tail_n = max(1, len(interval_bpts) // 5)
                tail_bpt = float(np.mean(interval_bpts[-tail_n:]))
                ep_hyb_bpb, ep_bodies_mb = _bpt_to_hybrid_bpb_and_mb(ep_bpt)
                tail_hyb_bpb, tail_bodies_mb = _bpt_to_hybrid_bpb_and_mb(tail_bpt)
                ep_now = ep_offset + (local_step / max(steps_per_epoch, 1))

                # Pull host copy of params for atomic checkpointing & Stage 2 INT4 weight compression check
                p_host = jax.device_get(p_rep)
                wt_mb = 0.0
                shannon_bpp = 0.0
                if qat_active:
                    wt_st = export_int4_stats_and_pack(p_host, out_packed_path=None)
                    wt_mb = wt_st["best_weight_bytes"] / 1e6
                    shannon_bpp = wt_st["shannon_bpp"]
                    # Track Stage 2 directly on TRUE INT4 100% corpus MDL (bodies + 1x compressed INT4 weights + vocab)!
                    mdl_mb = tail_bodies_mb + wt_mb + vocab_mb
                    tracked_metric = ep_bodies_mb + wt_mb + vocab_mb
                    min_delta = min_delta_mb
                else:
                    mdl_mb = tail_bodies_mb
                    tracked_metric = ep_hyb_bpb
                    min_delta = (min_delta_mb * 8e6) / 352_001_901.0

                proj_1gb_mb = mdl_mb + FROZEN_SIDES_MB
                # 1) Save new `best.npz` on ANY strict improvement (even 0.00001!)
                is_best = tracked_metric < best_metric
                # 2) Only reset patience / LR-halving counter when drop exceeds `min_delta`!
                is_meaningful = tracked_metric < (best_metric - min_delta)
                if is_best:
                    best_metric = tracked_metric
                    best_step = cur_step
                lr_note = ""
                if is_meaningful:
                    no_improve = 0
                    lr_bad = 0
                else:
                    no_improve += 1
                    lr_bad += 1
                    if (not cosine_cooldown) and lr_bad >= lr_patience and lr_cap > min_lr * 1.01:
                        new_lr = max(min_lr, lr_cap * 0.5)
                        lr_note = f" [LR {lr_cap:.1e}->{new_lr:.1e}]"
                        lr_cap = new_lr
                        lr_bad = 0

                rec = {
                    "stage": stage_name,
                    "step": int(cur_step),
                    "epoch": float(ep_now),
                    "lr": float(lr_cap),
                    "tracked_metric": float(tracked_metric),
                    "train_ep_bpt": float(ep_bpt),
                    "train_tail_bpt": float(tail_bpt),
                    "train_ep_hyb_bpb": float(ep_hyb_bpb),
                    "train_tail_hyb_bpb": float(tail_hyb_bpb),
                    "bodies_ep_mb": float(ep_bodies_mb),
                    "bodies_tail_mb": float(tail_bodies_mb),
                    "wt_mb": float(wt_mb),
                    "shannon_bpp": float(shannon_bpp),
                    "mdl_mb": float(mdl_mb),
                    "proj_1gb_pre_ttt_mb": float(proj_1gb_mb),
                    "toks_per_sec": float(toks_s),
                    "bodies_mb_s": float(mb_s),
                    "tflops": float(tf_int),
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
                    best_info = {**rec, "wt_stats": wt_best}

                if qat_active:
                    sz_tag = f" | bodies={tail_bodies_mb:.2f}MB + INT4wt={wt_mb:.2f}MB ({shannon_bpp:.2f}b/p) + sides=15.61 -> 1GB~{proj_1gb_mb:.2f}MB"
                else:
                    sz_tag = f" | bodies={tail_bodies_mb:.2f}MB (ep={ep_bodies_mb:.2f}MB) | +sides~{proj_1gb_mb:.2f}MB"
                if is_meaningful:
                    star = " *BEST*"
                elif is_best:
                    star = f" *BEST* (tiny <{min_delta_mb:.2f}MB | pat {no_improve}/{patience}){lr_note}"
                else:
                    star = f" (pat {no_improve}/{patience}){lr_note}"
                print(
                    f"  ep={ep_now:5.2f} st={cur_step:6d} | bpt={ep_bpt:.4f} (tail={tail_bpt:.4f}) | "
                    f"hyb={tail_hyb_bpb:.4f} bpb{sz_tag} | {tf_int:5.1f} TF ({mb_s:4.2f} MB/s){star}",
                    flush=True,
                )

                interval_bpts.clear()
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

    # Reload exact best checkpoint before returning (fall back to last if resumed run never beat prior best)
    load_target = best_path if best_path.exists() else last_path
    best_params, _, _ = load_checkpoint_npz(load_target)
    return best_params, {"stage": stage_name, "best": best_info, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser()
    # Architecture (defaults = proven Looped Wide 4x3 = 12 effective layers, d=512, ctx=1024!)
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-unique-layers", type=int, default=4)
    ap.add_argument("--n-loops", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-kv-heads", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=0, help="0 = auto (1536 for swiglu, 2304 for relu2!)")
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--ctx-len", type=int, default=1024)
    ap.add_argument("--no-remat", action="store_true")
    # V2 Architecture & Optimizer Preset + Individual Ablation Flags (Changes 1-5!)
    ap.add_argument("--v2", action="store_true", help="Enable ALL V2 upgrades: Muon + ReLU^2(2304) + Untied emb + logit_scale + Conv1d(k=4) + d_in/d_out!")
    ap.add_argument("--ffn-type", type=str, default="", choices=["", "swiglu", "relu2"])
    ap.add_argument("--untie-emb", action="store_true")
    ap.add_argument("--use-logit-scale", action="store_true")
    ap.add_argument("--conv-kernel", type=int, default=-1, help="-1 = auto (4 if --v2 else 0)")
    ap.add_argument("--use-step-scales", action="store_true")
    ap.add_argument("--optimizer", type=str, default="", choices=["", "adamw", "muon"], help="Stage 1 optimizer (Stage 2 QAT always AdamW)")
    ap.add_argument("--muon-lr-ratio", type=float, default=20.0, help="Muon LR = stage1_lr * ratio (default 20.0 -> 0.02 at 1e-3)")
    ap.add_argument("--tokenizer", type=str, default="", help="Optional existing bpe_2048_tokenizer.json to copy & reuse for instant cache parity")
    # Batch & scan loop
    ap.add_argument("--global-batch", type=int, default=512, help="Global batch across all devices (32 on 1xL4, 256-512 on 8xTPU)")
    ap.add_argument("--scan-steps", type=int, default=20, help="Fused lax.scan steps per dispatch (10 on 1xL4, 20 on 8xTPU)")
    # Stage 1 (BF16 Base Model) — Unlimited epochs driven purely by Plateau LR Decay + Early Stopping!
    ap.add_argument("--stage1-max-epochs", type=float, default=0.0, help="0 = UNLIMITED (stops purely via early stopping!)")
    ap.add_argument("--stage1-cooldown-epochs", type=float, default=0.0, help="If >0, run smooth WSD cosine cooldown over N epochs")
    ap.add_argument("--stage1-eval-every", type=float, default=1.0, help="Checkpoint & check plateau every N epochs")
    ap.add_argument("--stage1-lr", type=float, default=1.0e-3)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--lr-patience", type=int, default=2, help="Halve LR after this many non-improving epochs")
    ap.add_argument("--patience", type=int, default=4, help="Early stopping patience (consecutive non-improving epochs)")
    ap.add_argument("--min-delta-mb", type=float, default=0.05, help="Minimum MB drop to reset plateau/patience (strict best still saves any gain!)")
    # Stage 2 (INT4 Proximal RD-QAT Refinement) — Unlimited epochs + Exact Data-Scaled MDL Lagrangian!
    ap.add_argument("--stage2-max-epochs", type=float, default=0.0, help="0 = UNLIMITED (stops purely via early stopping!)")
    ap.add_argument("--stage2-cooldown-epochs", type=float, default=0.0, help="If >0, run smooth WSD cosine cooldown over N epochs")
    ap.add_argument("--stage2-eval-every", type=float, default=0.5)
    ap.add_argument("--stage2-lr", type=float, default=3.0e-4)
    ap.add_argument("--qat-mode", type=str, default="lsq_int8", choices=["lsq_int8", "int4"], help="Stage 2 QAT: lsq_int8 (outlier-safe per-row MDL precision!) or rigid int4")
    ap.add_argument("--rd-mult", type=float, default=1.5, help="Exact MDL multiplier on (10000*ln2 / active_tokens)")
    ap.add_argument("--only-stage2", action="store_true", help="Skip Stage 1 and refine directly from --stage1-ckpt!")
    ap.add_argument("--stage1-ckpt", type=str, default="", help="Optional path to resume Stage 1 or feed --only-stage2")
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

    # Resolve V2 preset vs explicit flags cleanly (Run 1 defaults preserved 100% when --v2 is omitted!)
    ffn_type = args.ffn_type if args.ffn_type else ("relu2" if args.v2 else "swiglu")
    untie_emb = bool(args.untie_emb or args.v2)
    use_logit_scale = bool(args.use_logit_scale or args.v2)
    conv_kernel = args.conv_kernel if args.conv_kernel >= 0 else (4 if args.v2 else 0)
    use_step_scales = bool(args.use_step_scales or args.v2)
    stage1_opt = args.optimizer if args.optimizer else ("muon" if args.v2 else "adamw")
    d_ff = args.d_ff if args.d_ff > 0 else (2304 if ffn_type == "relu2" else 1536)

    if args.quick:
        args.max_bytes = 256_000
        args.vocab_size = 512
        args.d_model = 64
        args.n_unique_layers = 2
        args.n_loops = 2
        args.n_heads = 4
        args.n_kv_heads = 2
        d_ff = 192 if ffn_type == "relu2" else 128
        args.ctx_len = 64
        args.global_batch = max(4, n_dev)
        args.scan_steps = 2
        args.warmup_steps = 4
        args.stage1_max_epochs = 0.25
        args.stage1_eval_every = 0.10
        args.stage2_max_epochs = 0.20
        args.stage2_eval_every = 0.10
        args.lr_patience = 1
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

    # Optionally copy an existing frozen tokenizer into this new run's ckpt_dir for instant cache reuse & 1:1 parity!
    if args.tokenizer:
        src_tok = Path(args.tokenizer)
        assert src_tok.is_file(), f"Tokenizer not found: {src_tok}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        dst_tok = ckpt_dir / f"bpe_{args.vocab_size}_tokenizer.json"
        if not dst_tok.exists():
            dst_tok.write_bytes(src_tok.read_bytes())
            print(f"[Stage 0] Copied frozen tokenizer {src_tok} -> {dst_tok} for 100% cache reuse!", flush=True)

    # Stage 0: Global BPE Tokenizer + 100.00% Continuous Stream Cache
    ds = prepare_or_load_bpe2048_dataset(
        prelm_dir=prelm_dir,
        cache_dir=cache_dir,
        ckpt_dir=ckpt_dir,
        vocab_size=args.vocab_size,
        max_bytes=args.max_bytes,
    )

    # Exact theoretical Rate-Distortion Lagrangian scaled to `active_tokens`:
    #   L_MDL = active_tokens * CE_bits + sum(weight_bits)  ==>  lambda_exact = 10000 * ln(2) / active_tokens!
    exact_rd_strength = args.rd_mult * (10_000.0 * math.log(2.0)) / max(float(ds["meta"]["active_tokens"]), 1.0)
    print(f"[MDL] Exact Stage-2 RD-QAT lambda = {exact_rd_strength:.3e} (rd_mult={args.rd_mult}, active_toks={ds['meta']['active_tokens']:,d})", flush=True)

    cfg = TPULMConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_unique_layers=args.n_unique_layers,
        n_loops=args.n_loops,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=d_ff,
        lora_rank=args.lora_rank,
        ctx_len=args.ctx_len,
        use_remat=not args.no_remat,
        ffn_type=ffn_type,
        untie_emb=untie_emb,
        use_logit_scale=use_logit_scale,
        conv_kernel=conv_kernel,
        use_step_scales=use_step_scales,
    )

    summary: dict[str, Any] = {"config": asdict(cfg), "stage1_optimizer": stage1_opt, "dataset": ds["meta"], "exact_rd_strength": exact_rd_strength}

    # Stage 1: BF16 Base LM Training (or load existing stage1_bf16_best.npz)
    if args.only_stage2:
        s1_path = Path(args.stage1_ckpt) if args.stage1_ckpt else (ckpt_dir / "stage1_bf16_best.npz")
        assert s1_path.exists(), f"Missing Stage 1 checkpoint for --only-stage2: {s1_path}"
        best_s1_params, cfg_loaded, s1_meta = load_checkpoint_npz(s1_path)
        cfg = cfg_loaded
        print(f"[Stage 1 SKIPPED] Loaded best BF16 checkpoint from {s1_path} (hyb_bpb={s1_meta.get('train_tail_hyb_bpb')})", flush=True)
        summary["stage1"] = {"loaded_from": str(s1_path), "meta": s1_meta}
    else:
        resume_meta: dict[str, Any] | None = None
        if args.stage1_ckpt and Path(args.stage1_ckpt).exists():
            init_p, cfg_loaded, resume_meta = load_checkpoint_npz(Path(args.stage1_ckpt))
            cfg = TPULMConfig(**{**asdict(cfg_loaded), "use_remat": not args.no_remat})
            print(f"[Stage 1 RESUME] Loaded weights + state from {args.stage1_ckpt}", flush=True)
        else:
            init_p = init_params(cfg, seed=args.seed)
        print(
            f"[Model] Phase2LoopedBPE: {count_params(init_p)/1e6:.2f}M unique params "
            f"({cfg.n_unique_layers}x{cfg.n_loops}={cfg.n_eff_layers} eff layers | ffn={cfg.ffn_type}({cfg.d_ff}) | "
            f"untie={cfg.untie_emb} | gamma={cfg.use_logit_scale} | conv={cfg.conv_kernel} | step_scales={cfg.use_step_scales})",
            flush=True,
        )
        s1_epochs = args.stage1_cooldown_epochs if args.stage1_cooldown_epochs > 0.0 else args.stage1_max_epochs
        best_s1_params, s1_res = run_training_stage(
            stage_name="stage1_bf16",
            params_init=init_p,
            cfg=cfg,
            ds=ds,
            ckpt_dir=ckpt_dir,
            max_epochs=s1_epochs,
            eval_every_epochs=args.stage1_eval_every,
            patience=args.patience,
            lr_patience=args.lr_patience,
            base_lr=args.stage1_lr,
            min_lr_ratio=0.01,
            warmup_steps=args.warmup_steps,
            global_batch=args.global_batch,
            scan_steps=args.scan_steps,
            qat_active=False,
            rd_strength=0.0,
            weight_decay=0.01,
            seed=args.seed,
            resume_meta=resume_meta,
            cosine_cooldown=(args.stage1_cooldown_epochs > 0.0),
            min_delta_mb=args.min_delta_mb,
            optimizer_name=stage1_opt,
            muon_lr_ratio=args.muon_lr_ratio,
        )
        summary["stage1"] = s1_res

    # Stage 2: Dedicated QAT Refinement (`lsq_int8` = outlier-safe per-row MDL precision, OR legacy `int4`!)
    s2_epochs = args.stage2_cooldown_epochs if args.stage2_cooldown_epochs > 0.0 else args.stage2_max_epochs
    if args.qat_mode == "lsq_int8":
        s2_init = init_lsq_log_scales(best_s1_params)
        s2_stage_name = "stage2_lsq_int8"
    else:
        s2_init = best_s1_params
        s2_stage_name = "stage2_int4"
    _, s2_res = run_training_stage(
        stage_name=s2_stage_name,
        params_init=s2_init,
        cfg=cfg,
        ds=ds,
        ckpt_dir=ckpt_dir,
        max_epochs=s2_epochs,
        eval_every_epochs=args.stage2_eval_every,
        patience=args.patience,
        lr_patience=args.lr_patience,
        base_lr=args.stage2_lr,
        min_lr_ratio=0.01,
        warmup_steps=max(args.scan_steps, args.warmup_steps // 2),
        global_batch=args.global_batch,
        scan_steps=args.scan_steps,
        qat_active=True,
        rd_strength=exact_rd_strength,
        weight_decay=0.0,
        seed=args.seed + 999,
        cosine_cooldown=(args.stage2_cooldown_epochs > 0.0),
        min_delta_mb=args.min_delta_mb,
        optimizer_name="adamw",
    )
    summary["stage2"] = s2_res

    sum_path = ckpt_dir / "run_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE!] Downloadable checkpoints saved under: {ckpt_dir}", flush=True)
    for fp in sorted(ckpt_dir.glob("*")):
        print(f"  - {fp.name:<34s} ({fp.stat().st_size/1e6:6.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
