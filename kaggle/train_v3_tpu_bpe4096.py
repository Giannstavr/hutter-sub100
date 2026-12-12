"""Full 1 GB `V21.3` (`397.86 MB` `bodies.bin`, `BPE-4096`) 2-Stage V3 Hybrid KDA+MoE TPU Trainer.

Hutter Prize MDL Mode — Trains on 100.00% of `V21.3` `bodies.bin` as `B` contiguous parallel streams
so the 6 Gated DeltaNet (KDA) layers carry live associative memory `S_t` continuously across millions
of consecutive TSP-ordered Wikipedia tokens (matching 1-stream CPU inference 99.98% identically!):

  STAGE 0 — Frozen Global `BPE-4096` Tokenizer & Full-100% Continuous `V21.3` Stream Cache:
    - Fits 100% lossless raw-byte BPE (`V=4096`, exact MXU-128 multiple) across ALL 397.86 MB
    - Saves `bpe_4096_tokenizer.json` + `bpe_4096_id2bytes.bin.xz` (`~11.1 KB`, `2x = 22.2 KB`)
    - Encodes 100.00% of `bodies.bin` into `train_ids_v21_full100.npy` (`~199.19M` tokens) and exact
      MDL binary mask `train_w_v21_full100.npy` (`0.0` on all-gated `PPMd>=0.90`, `1.0` on active!)
    - Automatically reads exact frozen 1 GB sides (`3.373 MB`) from `manifest.json`!

  STAGE 1 — BF16 Base LM Training (`3:1 Hybrid KDA + Local Softmax + Sparse MoE-ReLU2 + MTP-2`):
    - Pure Hybrid Muon (2D hidden + `vmap` 3D per-expert MoE slices, `wd=0.0`!) + AdamW + DeepSeek-V3
      aux-loss-free `router_bias` load balancing + Stage-1-only `MTP-2` (`0.30`, deleted before Stage 2!)
    - Stateful Continuous KDA `S` & `conv` carry across `lax.scan` chunks (clean zero-reset ONLY on
      exact epoch stream wrap with fresh random circular phase shift every epoch!)
    - Real-time `tqdm` progress bars (`bpt`, `bpb`, `mb`, `lr`, `tf`, expert load `ld`), strict-best
      saving on ANY drop, plateau-halving LR (`lr_patience=2`, `min_delta_mb=0.05`), early stop (`pat=4`)!

  STAGE 2 — Universal LSQ-INT8 + EXACT 2x Differentiable Per-Tensor Shannon Entropy RD-QAT:
    - Drops Stage-1-only `MTP-2` (`0 B` weights, `0` CPU FLOPs) & attaches per-row `q_log_scales` to
      ALL 2D/3D weights + `conv_qkv` (leaving only ~11.5K 1D norm/bias params in FP16 ≈ 14 KB!)
    - Exact 2x Hutter Lagrangian: `ce_nats + rd_mult * (2*ln(2) / N_active) * shannon_bits_1x`
    - Exports REAL compressed `.h100w` via `weight_coder_v3.py` (+0.02% over Shannon!) and tracks
      TRUE 2x Hutter Total MDL: `bodies_mb + 2*wt_1x_mb + 2*vocab_1x_mb + sides_mb (3.373 MB)`!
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

from src.lm.v3_kda_moe import (
    V3KDAMoEConfig,
    compute_v3_loss,
    count_v3_params,
    estimate_v3_cpu_macs_per_token,
    estimate_v3_train_flops_per_token,
    export_v3_weights_and_pack,
    init_kda_states,
    init_v3_lsq_log_scales,
    init_v3_opt_state,
    init_v3_params,
    load_v3_checkpoint_npz,
    save_v3_checkpoint_npz,
    v3_optimizer_step,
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
    if "t4" in desc:
        return f"NVIDIA T4 x{n}", 65.0 * n
    return f"{jax.default_backend().upper()} x{n}", (197.0 * n if jax.default_backend() == "tpu" else 1.0)


def find_prelm_dir(explicit_dir: str = "") -> Path | None:
    if explicit_dir:
        p = Path(explicit_dir)
        if (p / "bodies.bin").is_file():
            return p
        for hit in p.rglob("bodies.bin"):
            if hit.is_file() and hit.stat().st_size >= 50_000:
                return hit.parent
    search_roots = (
        Path("/content/drive/MyDrive/hutter_sub100/enwik9_v21_prelm_1gb"),
        Path("/content/enwik9_v21_prelm_1gb"),
        Path("/content"),
        Path("/kaggle/input"),
        Path("/kaggle/working"),
        REPO_ROOT / "data",
    )
    for root in search_roots:
        if not root.exists():
            continue
        if (root / "bodies.bin").is_file():
            return root
        for p in root.rglob("bodies.bin"):
            if p.is_file() and p.stat().st_size >= 1_000_000:
                return p.parent
    return None


def _detect_frozen_sides_mb(prelm_dir: Path) -> float:
    """Read exact 1 GB frozen sides MB from `manifest.json` or `.b12` files (V21.3 = 3.372586 MB!)."""
    man_p = prelm_dir / "manifest.json"
    if man_p.is_file():
        try:
            man = json.loads(man_p.read_text(encoding="utf-8"))
            st1 = man.get("stage1", {})
            if "total_sides_best_mb" in st1:
                return float(st1["total_sides_best_mb"])
            if "total_sides_best_bytes" in st1:
                return float(st1["total_sides_best_bytes"]) / 1e6
        except Exception:
            pass
    b12_sum = 0
    for fn in ("mdl_dict.b12", "meta_block.b12"):
        fp = prelm_dir / fn
        if fp.is_file():
            b12_sum += fp.stat().st_size
    if b12_sum > 0:
        return b12_sum / 1e6
    return 3.372586  # Frozen 1 GB V21.3 default (mdl_dict.b12 + meta_block.b12)


# ============================================================================
# Stage 0: Frozen Global `BPE-4096` Tokenizer + 100.00% Continuous `V21.3` Stream
# ============================================================================
def prepare_or_load_bpe4096_dataset(
    prelm_dir: Path,
    cache_dir: Path,
    ckpt_dir: Path,
    vocab_size: int = 4096,
    max_bytes: int = 0,
) -> dict[str, Any]:
    """Encode 100.00% of `V21.3` `bodies.bin` continuously with exact `PPMd>=0.90` MDL binary mask."""
    from tokenizers import Tokenizer, models, trainers

    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / f"bpe_{vocab_size}_v21_full100_meta.json"
    tok_path = ckpt_dir / f"bpe_{vocab_size}_tokenizer.json"

    bod_mm = np.memmap(prelm_dir / "bodies.bin", dtype=np.uint8, mode="r")
    pb_mm = np.memmap(prelm_dir / "prelm_byte_bits_u8.bin", dtype=np.uint8, mode="r")
    pd_mm = np.memmap(prelm_dir / "ppmd_byte_diag_u8.bin", dtype=np.uint8, mode="r")
    full_bodies_n = len(bod_mm)
    total_n = min(full_bodies_n, max_bytes) if max_bytes > 0 else full_bodies_n
    sides_mb = _detect_frozen_sides_mb(prelm_dir)

    if meta_path.exists() and tok_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            int(meta.get("cache_version", 0)) == 3
            and int(meta.get("total_n", -1)) == total_n
            and int(meta.get("full_bodies_n", -1)) == full_bodies_n
            and int(meta.get("vocab_size", -1)) == vocab_size
        ):
            meta["total_sides_mb"] = sides_mb
            print(
                f"[Stage 0] Loaded cached 100% V21.3 bpe_{vocab_size} stream from {cache_dir} "
                f"({meta['train_tokens']/1e6:.2f}M toks, {meta['train_b_per_tok']:.4f} B/tok, "
                f"active={meta['active_tokens']/1e6:.2f}M, gated={100*meta['train_gated_tok_frac']:.1f}%, sides={sides_mb:.3f} MB)!",
                flush=True,
            )
            return {
                "meta": meta,
                "train_ids": np.load(cache_dir / "train_ids_v21_full100.npy", mmap_mode="r"),
                "train_w": np.load(cache_dir / "train_w_v21_full100.npy", mmap_mode="r"),
            }

    t0 = time.perf_counter()

    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
        print(f"[Stage 0] Reusing frozen tokenizer from {tok_path} (exact cross-hardware resume parity!)", flush=True)
    else:
        # Sample 16 MB evenly across 32 stratified spans of `V21.3` `bodies.bin`
        fit_total = min(16_000_000, total_n)
        n_probes = 32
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
        f"(vocab.xz={len(vocab_xz)/1000:.1f} KB, 2x={2*len(vocab_xz)/1000:.1f} KB). "
        f"Encoding 100.00% continuous V21.3 stream ({total_n/1e6:.2f} MB)...",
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
    np.save(cache_dir / "train_ids_v21_full100.npy", train_ids)
    np.save(cache_dir / "train_w_v21_full100.npy", train_w)

    active_toks = tr_tok_tot - tr_gated_cnt
    meta = {
        "cache_version": 3,
        "mode": "v21_full100_stateful_kda_mdl",
        "full_bodies_n": int(full_bodies_n),
        "total_n": int(total_n),
        "vocab_size": int(vocab_size),
        "vocab_xz_bytes": int(len(vocab_xz)),
        "total_sides_mb": float(sides_mb),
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
        f"[Stage 0 DONE ({time.perf_counter()-t0:.1f}s)] 100% V21.3 continuous stream: {tr_tok_tot/1e6:.2f}M toks "
        f"({meta['train_b_per_tok']:.4f} B/tok | active={active_toks/1e6:.2f}M | "
        f"gated={100*meta['train_gated_tok_frac']:.1f}% = {gated_prelm_bits/8e6:.2f} MB Pre-LM | sides={sides_mb:.3f} MB)",
        flush=True,
    )
    return {
        "meta": meta,
        "train_ids": train_ids,
        "train_w": train_w,
    }


# ============================================================================
# Async Stateful Continuous KDA Stream Prefetcher (B Contiguous Parallel Streams!)
# ============================================================================
class AsyncStatefulStreamLoader:
    """Splits the 100% token stream into `B` contiguous parallel streams for Stateful KDA carry!

    On `199.19M` tokens with `B=32`, each stream marches sequentially through `~6.22M` consecutive
    tokens (`~12.4 MB` of continuous TSP-ordered Wikipedia articles!) while KDA carries its `64x64`
    associative memory state `S` across all `~6,078` steps of the epoch!

    At each epoch wrap, applies a fresh random circular phase shift (so Softmax `1024`-token chunk
    boundaries and stream split points shift every epoch, covering 100.00% of tokens!) AND emits
    `reset_mask[s] = True` on that exact scan step so KDA `S` and `conv` reset cleanly to zeros!
    """

    def __init__(
        self,
        train_ids: np.ndarray,
        train_w: np.ndarray,
        scan_steps: int,
        global_batch: int,
        ctx_len: int,
        scan_data_sh: Any,
        rep_sh: Any,
        seed: int = 2026,
    ) -> None:
        self.train_ids = train_ids
        self.train_w = train_w
        self.scan_steps = scan_steps
        self.global_batch = global_batch
        self.ctx_len = ctx_len
        self.scan_data_sh = scan_data_sh
        self.rep_sh = rep_sh
        self.rng = np.random.default_rng(seed)
        self.n_toks = len(train_ids)
        self.usable = max(1, self.n_toks - 1)
        self.stream_stride = max(ctx_len, self.usable // global_batch)
        self.steps_per_stream = max(1, self.stream_stride // ctx_len)
        self.ar = np.arange(ctx_len + 1, dtype=np.int64)

        self._step_in_ep = 0
        self._stream_bases = self._make_epoch_bases(first=True)
        self.q: queue.Queue[Any] = queue.Queue(maxsize=2)
        self.stop_ev = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _make_epoch_bases(self, first: bool = False) -> np.ndarray:
        shift = 0 if first else int(self.rng.integers(0, max(1, self.usable)))
        return (shift + np.arange(self.global_batch, dtype=np.int64) * self.stream_stride) % self.usable

    def _make_one(self) -> tuple[Any, Any, Any, Any]:
        S = self.scan_steps
        B = self.global_batch
        T = self.ctx_len
        x_buf = np.empty((S, B, T), dtype=np.int32)
        y_buf = np.empty((S, B, T), dtype=np.int32)
        w_buf = np.empty((S, B, T), dtype=np.float32)
        rst_buf = np.zeros((S,), dtype=np.bool_)

        for s_i in range(S):
            if self._step_in_ep >= self.steps_per_stream:
                self._step_in_ep = 0
                self._stream_bases = self._make_epoch_bases(first=False)
                rst_buf[s_i] = True
            elif self._step_in_ep == 0:
                rst_buf[s_i] = True

            starts = self._stream_bases + self._step_in_ep * T  # [B]
            idx = (starts[:, None] + self.ar[None, :]) % self.n_toks
            win_ids = self.train_ids[idx]
            win_w = self.train_w[idx]

            x_buf[s_i] = win_ids[:, :-1]
            y_buf[s_i] = win_ids[:, 1:]
            w_buf[s_i] = win_w[:, 1:]
            self._step_in_ep += 1

        return (
            jax.device_put(x_buf, self.scan_data_sh),
            jax.device_put(y_buf, self.scan_data_sh),
            jax.device_put(w_buf, self.scan_data_sh),
            jax.device_put(rst_buf, self.rep_sh),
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

    def next_batch(self) -> tuple[Any, Any, Any, Any]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


# ============================================================================
# Unified V3 Training Stage Runner (Stateful KDA + Exact 2x Hutter MDL!)
# ============================================================================
def run_v3_stage(
    stage_name: str,
    params_init: dict[str, Any],
    cfg: V3KDAMoEConfig,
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
    rd_lambda_2x: float,
    weight_decay: float,
    seed: int,
    resume_meta: dict[str, Any] | None = None,
    cosine_cooldown: bool = False,
    min_delta_mb: float = 0.05,
    use_muon: bool = True,
    muon_lr_ratio: float = 16.0,
    q_lr_scale: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    devs = jax.devices()
    mesh = Mesh(np.array(devs), ("data",))
    rep_sh = NamedSharding(mesh, P())
    scan_data_sh = NamedSharding(mesh, P(None, "data", None))
    state_sh = NamedSharding(mesh, P(None, "data"))

    toks_per_step = global_batch * cfg.ctx_len
    n_train_toks = len(ds["train_ids"])
    steps_per_epoch = max(scan_steps, int(round(n_train_toks / toks_per_step)))
    eval_interval_scans = max(1, int(round((eval_every_epochs * steps_per_epoch) / scan_steps)))
    eval_interval_steps = eval_interval_scans * scan_steps
    max_scans = (
        max(eval_interval_scans, int(math.ceil((max_epochs * steps_per_epoch) / scan_steps)))
        if max_epochs > 0.0
        else 10**9
    )
    total_local_steps = max_scans * scan_steps
    warmup_steps = max(scan_steps, warmup_steps)
    min_lr = base_lr * min_lr_ratio
    rd_ramp_steps = max(float(scan_steps), 0.25 * steps_per_epoch)

    ep_offset = float(resume_meta.get("epoch", 0.0)) if resume_meta else 0.0
    step_offset = int(resume_meta.get("step", 0)) if resume_meta else 0
    lr_cap = min(base_lr, float(resume_meta.get("lr", base_lr))) if resume_meta else base_lr
    best_metric = float(resume_meta.get("tracked_metric", float("inf"))) if resume_meta else float("inf")
    meaningful_anchor = best_metric
    is_resumed = resume_meta is not None and step_offset > 0

    meta = ds["meta"]
    full_bodies_n = float(meta["full_bodies_n"])
    total_n = float(meta["total_n"])
    active_toks = float(meta["active_tokens"])
    gated_prelm_bits = float(meta["gated_prelm_bits"])
    vocab_1x_mb = float(meta["vocab_xz_bytes"]) / 1e6
    vocab_2x_mb = 2.0 * vocab_1x_mb
    sides_mb = float(meta["total_sides_mb"])
    b_per_tok = float(meta["train_b_per_tok"])
    scale_full = full_bodies_n / max(total_n, 1.0)

    muon_flag = bool(use_muon and not qat_active)
    router_bias_lr = 0.002 if not qat_active else 0.0005
    opt_eps = 1e-6 if qat_active else 1e-8
    opt_grad_clip = 0.5 if qat_active else 1.0
    resume_warmup = min(warmup_steps, max(scan_steps, 200)) if is_resumed else warmup_steps

    cap_str = (
        f"WSD-COSINE {max_epochs} ep"
        if (cosine_cooldown and max_epochs > 0.0)
        else (f"max_ep={max_epochs}" if max_epochs > 0.0 else "UNLIMITED (early-stop driven)")
    )
    opt_tag = f"MUON(x{muon_lr_ratio:.0f})+AdamW" if muon_flag else f"AdamW(eps={opt_eps:.0e},clip={opt_grad_clip},q_lr=x{q_lr_scale:g})"
    print(f"\n{'='*108}", flush=True)
    print(
        f"[{stage_name}] 100% V21.3 STATEFUL-KDA MDL | opt={opt_tag} | qat={qat_active} | rd_2x={rd_lambda_2x:.3e} | "
        f"wd={weight_decay} | lr={lr_cap:.2e} (min={min_lr:.1e}, min_delta={min_delta_mb:.3f}MB) | {cap_str} | "
        f"ckpt every {eval_interval_steps:,d} st ({eval_every_epochs} ep) | stop_pat={patience} | bs={global_batch}x{cfg.ctx_len} (scan={scan_steps})",
        flush=True,
    )
    if is_resumed:
        print(f"  [RESUMED] From ep={ep_offset:.2f} (step={step_offset:,d}) | lr={lr_cap:.2e} (warmup={resume_warmup} st) | best_metric={best_metric:.4f}", flush=True)
    print(f"{'='*108}", flush=True)

    opt_state = init_v3_opt_state(params_init)
    kda_states = init_kda_states(cfg, global_batch)
    p_rep = jax.device_put(params_init, rep_sh)
    o_rep = jax.device_put(opt_state, rep_sh)
    s_rep = {k: jax.device_put(v, state_sh) for k, v in kda_states.items()}

    def _scan_step(p_c, o_c, st_c, xs, ys, ws, rsts, lr_v, rd_v):
        def _body(carry, batch):
            pp, oo, ss = carry
            xb, yb, wb, rst = batch
            ss_in = jax.tree_util.tree_map(lambda a: jnp.where(rst, jnp.zeros_like(a), a), ss)
            (_, (ce, _sh, ss_new, loads)), grads = jax.value_and_grad(compute_v3_loss, has_aux=True)(
                pp, xb, yb, wb, ss_in, cfg, qat_active, rd_v
            )
            ce_ok = jnp.isfinite(ce)
            ss_ok = jnp.all(jnp.isfinite(ss_new["S"])) & jnp.all(jnp.isfinite(ss_new["conv"]))
            pp_new, oo_new, g_norm = v3_optimizer_step(
                pp, oo, grads, loads, lr_v,
                use_muon=muon_flag,
                muon_lr_ratio=muon_lr_ratio,
                weight_decay=weight_decay,
                router_bias_lr=router_bias_lr,
                eps=opt_eps,
                grad_clip=opt_grad_clip,
                q_lr_scale=q_lr_scale,
                extra_ok=(ce_ok & ss_ok),
            )
            step_ok = jnp.isfinite(g_norm)
            ss_safe = jax.tree_util.tree_map(lambda a: jnp.where(step_ok & ss_ok, a, jnp.zeros_like(a)), ss_new)
            ce_safe = jnp.where(step_ok, ce, jnp.array(0.0, dtype=jnp.float32))
            skipped = (~step_ok).astype(jnp.int32)
            return (pp_new, oo_new, ss_safe), (ce_safe, loads, skipped)

        (p_out, o_out, st_out), (ces, loads_seq, skips) = lax.scan(_body, (p_c, o_c, st_c), (xs, ys, ws, rsts))
        n_skips = jnp.sum(skips)
        n_good = jnp.maximum(jnp.array(scan_steps, dtype=jnp.float32) - n_skips.astype(jnp.float32), 1.0)
        ce_mean = jnp.where(n_skips < scan_steps, jnp.sum(ces) / n_good, jnp.array(jnp.nan, dtype=jnp.float32))
        return p_out, o_out, st_out, ce_mean, jnp.mean(loads_seq, axis=0), n_skips

    jit_train_step = jax.jit(
        _scan_step,
        in_shardings=(rep_sh, rep_sh, state_sh, scan_data_sh, scan_data_sh, scan_data_sh, rep_sh, rep_sh, rep_sh),
        out_shardings=(rep_sh, rep_sh, state_sh, rep_sh, rep_sh, rep_sh),
        donate_argnums=(0, 1, 2),
    )

    loader = AsyncStatefulStreamLoader(
        ds["train_ids"], ds["train_w"], scan_steps, global_batch, cfg.ctx_len, scan_data_sh, rep_sh, seed=seed
    )

    def _bpt_to_hybrid_bpb_and_mb(active_bpt: float) -> tuple[float, float]:
        tot_bits = active_toks * active_bpt + gated_prelm_bits
        hyb_bpb = tot_bits / max(total_n, 1.0)
        bodies_mb = (tot_bits * scale_full) / 8e6
        return hyb_bpb, bodies_mb

    flops_per_tok = estimate_v3_train_flops_per_token(
        V3KDAMoEConfig(**{**cfg.__dict__, "use_mtp2": (cfg.use_mtp2 and not qat_active)})
    )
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
    interval_loads: list[np.ndarray] = []
    interval_skips = 0
    interval_scans = 0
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

            if local_step <= resume_warmup:
                lr_now = lr_cap * (local_step / max(resume_warmup, 1))
            elif cosine_cooldown and max_epochs > 0.0:
                prog = min(1.0, max(0.0, (local_step - resume_warmup) / max(1, total_local_steps - resume_warmup)))
                lr_now = min_lr + (lr_cap - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
            else:
                lr_now = lr_cap

            if qat_active and rd_lambda_2x > 0.0:
                rd_now = rd_lambda_2x * min(1.0, local_step / rd_ramp_steps) if not is_resumed else rd_lambda_2x
            else:
                rd_now = 0.0

            xs, ys, ws, rsts = loader.next_batch()
            lr_rep = jax.device_put(jnp.array(lr_now, dtype=jnp.float32), rep_sh)
            rd_rep = jax.device_put(jnp.array(rd_now, dtype=jnp.float32), rep_sh)

            t_s0 = time.perf_counter()
            p_rep, o_rep, s_rep, ce_mean, ld_mean, n_skips = jit_train_step(p_rep, o_rep, s_rep, xs, ys, ws, rsts, lr_rep, rd_rep)
            bpt_now = float(ce_mean) / math.log(2.0)
            ld_np = np.asarray(ld_mean)
            sk_now = int(n_skips)
            dt_scan = max(time.perf_counter() - t_s0, 1e-6)
            interval_skips += sk_now
            interval_scans += 1
            if math.isfinite(bpt_now):
                interval_bpts.append(bpt_now)
            interval_loads.append(ld_np)

            if scan_idx == 1:
                hyb0, mb0 = _bpt_to_hybrid_bpb_and_mb(bpt_now)
                sk_tag0 = f" | skips={sk_now}" if sk_now > 0 else ""
                print(
                    f"  [XLA Compiled + First {scan_steps} steps] loss={bpt_now:.4f} bpt (hyb={hyb0:.4f} bpb, ~{mb0:.1f} MB) | "
                    f"ld={float(ld_np.min()):.2f}..{float(ld_np.max()):.2f}{sk_tag0} | compile+step={time.perf_counter()-t_stage0:.1f}s",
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
                pf_kw = dict(
                    bpt=f"{bpt_now:.3f}",
                    bpb=f"{hyb_live:.3f}",
                    mb=f"{mb_live:.1f}",
                    lr=f"{lr_now:.1e}",
                    tf=f"{tf_live:.1f}",
                    ld=f"{float(ld_np.min()):.2f}-{float(ld_np.max()):.2f}",
                )
                if interval_skips > 0:
                    pf_kw["sk"] = str(interval_skips)
                pbar.set_postfix(**pf_kw, refresh=False)

            if (scan_idx % eval_interval_scans == 0) or (scan_idx == max_scans):
                if pbar is not None:
                    pbar.close()
                    pbar = None
                dt_int = max(time.perf_counter() - t_interval, 1e-6)
                steps_in_int = max(1, interval_scans) * scan_steps
                toks_s = (steps_in_int * toks_per_step) / dt_int
                mb_s = (toks_s * b_per_tok) / 1e6
                tf_int = (toks_s * flops_per_tok) / 1e12
                mfu = 100.0 * tf_int / max(peak_tflops, 1e-6) if jax.default_backend() in ("tpu", "gpu") else 0.0

                ep_bpt = float(np.mean(interval_bpts)) if interval_bpts else float("nan")
                tail_n = max(1, len(interval_bpts) // 5)
                tail_bpt = float(np.mean(interval_bpts[-tail_n:])) if interval_bpts else float("nan")
                ep_hyb_bpb, ep_bodies_mb = _bpt_to_hybrid_bpb_and_mb(ep_bpt)
                tail_hyb_bpb, tail_bodies_mb = _bpt_to_hybrid_bpb_and_mb(tail_bpt)
                ep_now = ep_offset + (local_step / max(steps_per_epoch, 1))
                avg_ld = np.mean(interval_loads, axis=0)
                ld_min, ld_max = float(avg_ld.min()), float(avg_ld.max())

                p_host = jax.device_get(p_rep)
                params_finite = all(bool(np.all(np.isfinite(x))) for x in jax.tree_util.tree_leaves(p_host))
                wt_1x_mb = 0.0
                wt_2x_mb = 0.0
                rc_bpp = 0.0
                sh_bpp = 0.0
                zero_frac = 0.0
                wt_st: dict[str, Any] | None = None
                if qat_active and params_finite and math.isfinite(ep_bpt):
                    # Encode `.h100w` ONCE per Stage 2 eval (reused for both last & best checkpoints -> 3x faster!)
                    wt_st = export_v3_weights_and_pack(p_host, out_packed_path=last_path.with_suffix(".h100w"))
                    wt_1x_mb = wt_st["total_1x_bytes"] / 1e6
                    wt_2x_mb = 2.0 * wt_1x_mb
                    rc_bpp = wt_st["rc_coded_bpp"]
                    sh_bpp = wt_st["per_tensor_shannon_bpp"]
                    zero_frac = wt_st["zero_frac"]
                    # EXACT 2x Hutter Total MDL: bodies + 2*weights(.h100w) + 2*vocab.xz + V21.3 sides!
                    tracked_metric = ep_bodies_mb + wt_2x_mb + vocab_2x_mb + sides_mb
                    proj_1gb_2x_mb = tail_bodies_mb + wt_2x_mb + vocab_2x_mb + sides_mb
                    min_delta = min_delta_mb
                elif qat_active:
                    tracked_metric = float("nan")
                    proj_1gb_2x_mb = float("nan")
                    min_delta = min_delta_mb
                else:
                    tracked_metric = ep_hyb_bpb if params_finite else float("nan")
                    proj_1gb_2x_mb = tail_bodies_mb + sides_mb  # Pre-weight bodies + sides
                    min_delta = (min_delta_mb * 8e6) / max(full_bodies_n, 1.0)

                # 1) Save new `best.npz` on ANY strict improvement (even 0.00001!)
                is_best = math.isfinite(tracked_metric) and (tracked_metric < best_metric)
                # 2) Only reset patience / LR-halving when cumulative drop from `meaningful_anchor` exceeds `min_delta`!
                is_meaningful = math.isfinite(tracked_metric) and (tracked_metric < (meaningful_anchor - min_delta))
                if is_best:
                    best_metric = tracked_metric
                    best_step = cur_step
                lr_note = ""
                if is_meaningful:
                    meaningful_anchor = tracked_metric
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
                    "wt_1x_mb": float(wt_1x_mb),
                    "wt_2x_mb": float(wt_2x_mb),
                    "rc_bpp": float(rc_bpp),
                    "shannon_bpp": float(sh_bpp),
                    "zero_frac": float(zero_frac),
                    "sides_mb": float(sides_mb),
                    "vocab_2x_mb": float(vocab_2x_mb),
                    "proj_1gb_2x_pre_ttt_mb": float(proj_1gb_2x_mb),
                    "expert_load_min": float(ld_min),
                    "expert_load_max": float(ld_max),
                    "nan_skips": int(interval_skips),
                    "toks_per_sec": float(toks_s),
                    "bodies_mb_s": float(mb_s),
                    "tflops": float(tf_int),
                    "mfu_pct": float(mfu),
                    "is_best": bool(is_best),
                    "no_improve": int(no_improve),
                    "elapsed_sec": float(time.perf_counter() - t_stage0),
                }
                history.append(rec)

                if params_finite and math.isfinite(ep_bpt):
                    save_v3_checkpoint_npz(last_path, p_host, cfg, rec, also_pack_h100w=False, precomputed_wt_stats=wt_st)
                if is_best:
                    if qat_active and last_path.with_suffix(".h100w").is_file():
                        tmp_w = best_path.with_suffix(".tmp.h100w")
                        tmp_w.write_bytes(last_path.with_suffix(".h100w").read_bytes())
                        tmp_w.replace(best_path.with_suffix(".h100w"))
                    wt_best = save_v3_checkpoint_npz(best_path, p_host, cfg, rec, also_pack_h100w=False, precomputed_wt_stats=wt_st)
                    best_info = {**rec, "wt_stats": wt_best}

                if qat_active:
                    sz_tag = (
                        f" | bodies={tail_bodies_mb:.2f}MB + 2xWt={wt_2x_mb:.2f}MB (1x={wt_1x_mb:.2f}MB, RC={rc_bpp:.2f}b/p, z={100*zero_frac:.0f}%) "
                        f"+ sides={sides_mb:.2f} -> 1GB_2x~{proj_1gb_2x_mb:.2f}MB"
                    )
                else:
                    sz_tag = f" | bodies={tail_bodies_mb:.2f}MB (ep={ep_bodies_mb:.2f}MB) + sides={sides_mb:.2f} -> {proj_1gb_2x_mb:.2f}MB(+2xWt)"

                sk_tag = f" | skips={interval_skips}" if interval_skips > 0 else ""
                if is_meaningful:
                    star = " *BEST*"
                elif is_best:
                    star = f" *BEST* (tiny <{min_delta_mb:.2f}MB | pat {no_improve}/{patience}){lr_note}"
                else:
                    star = f" (pat {no_improve}/{patience}){lr_note}"

                print(
                    f"  ep={ep_now:5.2f} st={cur_step:6d} | bpt={ep_bpt:.4f} (tail={tail_bpt:.4f}) | "
                    f"hyb={tail_hyb_bpb:.4f} bpb{sz_tag} | ld={ld_min:.2f}..{ld_max:.2f}{sk_tag} | {tf_int:5.1f} TF ({mb_s:4.2f} MB/s){star}",
                    flush=True,
                )

                interval_bpts.clear()
                interval_loads.clear()
                interval_skips = 0
                interval_scans = 0
                t_interval = time.perf_counter()

                if no_improve >= patience:
                    print(
                        f"  ==> [EARLY STOPPING] No meaningful drop for {patience} consecutive evals! "
                        f"Best was step={best_step} ({best_metric:.4f}). Reloading `{best_path.name}`!",
                        flush=True,
                    )
                    break
    finally:
        if pbar is not None:
            pbar.close()
        loader.close()

    load_target = best_path if best_path.exists() else last_path
    best_params, _, _ = load_v3_checkpoint_npz(load_target)
    return best_params, {"stage": stage_name, "best": best_info, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser()
    # V3 Architecture (3:1 Hybrid KDA + Local Softmax + Sparse MoE-ReLU2 + MTP-2!)
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=3, help="3 heads x d_h=128 (2x KDA associative memory + 100%% MXU-128 aligned!)")
    ap.add_argument("--n-kv-heads", type=int, default=1)
    ap.add_argument("--kda-gate-rank", type=int, default=48)
    ap.add_argument("--conv-kernel", type=int, default=4)
    ap.add_argument("--kda-chunk-size", type=int, default=128)
    ap.add_argument("--d-ff-shared", type=int, default=256)
    ap.add_argument("--d-ff-expert", type=int, default=256)
    ap.add_argument("--n-experts", type=int, default=6)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--moe-mode", type=str, default="auto", choices=["auto", "ragged", "dense"])
    ap.add_argument("--ctx-len", type=int, default=1024)
    ap.add_argument("--remat", action="store_true", help="Enable gradient checkpointing (default False: fits in TPU v5e-1 16GB HBM!)")
    ap.add_argument("--no-remat", action="store_true", help="Alias (default is already no-remat)")
    ap.add_argument("--no-attnres", action="store_true")
    ap.add_argument("--no-mtp2", action="store_true")
    ap.add_argument("--mtp2-weight", type=float, default=0.30)
    # Optimizer & Batch
    ap.add_argument("--muon-lr-ratio", type=float, default=16.0)
    ap.add_argument("--stage1-wd", type=float, default=0.0, help="0.0 = pure memorization (no L2 weight shrinkage fighting MDL!)")
    ap.add_argument("--global-batch", type=int, default=32)
    ap.add_argument("--scan-steps", type=int, default=20)
    # Stage 1 (BF16 Base LM)
    ap.add_argument("--stage1-max-epochs", type=float, default=0.0, help="0 = UNLIMITED (early-stopping driven!)")
    ap.add_argument("--stage1-cooldown-epochs", type=float, default=0.0)
    ap.add_argument("--stage1-eval-every", type=float, default=1.0)
    ap.add_argument("--stage1-lr", type=float, default=1.0e-3)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--lr-patience", type=int, default=2)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--min-delta-mb", type=float, default=0.05)
    # Stage 2 (Universal LSQ-INT8 + EXACT 2x Differentiable Shannon Entropy RD-QAT!)
    ap.add_argument("--stage2-max-epochs", type=float, default=0.0, help="0 = UNLIMITED (early-stopping driven!)")
    ap.add_argument("--stage2-cooldown-epochs", type=float, default=0.0)
    ap.add_argument("--stage2-eval-every", type=float, default=1.0, help="1.0 ep avoids half-epoch TSP difficulty sawtooth!")
    ap.add_argument("--stage2-lr", type=float, default=1.0e-4)
    ap.add_argument("--stage2-q-lr-scale", type=float, default=0.5, help="LSQ scale LR multiplier under AdamW (prevents scale overshoot!)")
    ap.add_argument("--init-std-div", type=float, default=4.0, help="Initial LSQ scale s0=std/div (4.0=~3.8b/p, 1.5=~2.2b/p, 1.0=~1.6b/p!)")
    ap.add_argument("--rd-mult", type=float, default=1.0, help="Exact 2x Hutter Shannon multiplier (1.0 = exact 2x Hutter optimum!)")
    ap.add_argument("--only-stage2", action="store_true")
    ap.add_argument("--stage1-ckpt", type=str, default="")
    ap.add_argument("--stage2-ckpt", type=str, default="", help="Optional Stage 2 checkpoint to resume Stage 2 directly")
    ap.add_argument("--tokenizer", type=str, default="")
    # Paths & Smoke
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--max-bytes", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--cache-dir", type=str, default="")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--quick", action="store_true", help="Fast local CPU end-to-end smoke test (Stage 0 + 1 + 2 + .h100w!)")
    args = ap.parse_args()

    n_dev = jax.local_device_count()
    hw_name, peak_tf = detect_peak_tflops()

    if args.quick:
        args.max_bytes = 200_000
        args.vocab_size = 256
        args.d_model = 64
        args.n_layers = 4
        args.n_heads = 4
        args.n_kv_heads = 2
        args.kda_gate_rank = 16
        args.kda_chunk_size = 16
        args.d_ff_shared = 64
        args.d_ff_expert = 64
        args.n_experts = 4
        args.top_k = 2
        args.ctx_len = 64
        args.global_batch = max(4, n_dev)
        args.scan_steps = 2
        args.warmup_steps = 4
        args.stage1_max_epochs = 0.25
        args.stage1_eval_every = 0.12
        args.stage2_max_epochs = 0.25
        args.stage2_eval_every = 0.12
        args.lr_patience = 1
        args.patience = 2

    print(f"[V3 TPU Trainer] backend={jax.default_backend()} | hw={hw_name} ({peak_tf:.0f} TF peak) | devices={n_dev}", flush=True)
    prelm_dir = find_prelm_dir(args.data_dir)
    assert prelm_dir is not None, "Could not find frozen V21.3 `bodies.bin`! Pass --data-dir."

    if args.out_dir:
        base_work = Path(args.out_dir)
    elif Path("/content/drive/MyDrive").exists():
        base_work = Path("/content/drive/MyDrive/hutter_sub100/run3_v3_kda_moe")
    elif Path("/kaggle/working").exists():
        base_work = Path("/kaggle/working/run3_v3_kda_moe")
    else:
        base_work = REPO_ROOT / "runs" / "v3_smoke"
    ckpt_dir = base_work / "checkpoints"
    cache_dir = (
        Path(args.cache_dir)
        if args.cache_dir
        else (Path("/content/bpe4096_v21_cache") if Path("/content").exists() else base_work / "bpe4096_v21_cache")
    )

    if args.tokenizer:
        src_tok = Path(args.tokenizer)
        assert src_tok.is_file(), f"Tokenizer not found: {src_tok}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        dst_tok = ckpt_dir / f"bpe_{args.vocab_size}_tokenizer.json"
        if not dst_tok.exists():
            dst_tok.write_bytes(src_tok.read_bytes())
            print(f"[Stage 0] Copied frozen tokenizer {src_tok} -> {dst_tok}!", flush=True)

    # Stage 0: BPE-4096 + 100% Continuous V21.3 Stream
    ds = prepare_or_load_bpe4096_dataset(
        prelm_dir=prelm_dir,
        cache_dir=cache_dir,
        ckpt_dir=ckpt_dir,
        vocab_size=args.vocab_size,
        max_bytes=args.max_bytes,
    )

    # EXACT 2x Hutter MDL Shannon Lagrangian (nats per active token per 1 bit of 1x weight entropy!):
    #   L_MDL_bits = N_active * (ce_nats / ln(2)) + 2 * shannon_bits_1x
    #   ==> rd_lambda_2x = rd_mult * 2 * ln(2) / N_active!
    exact_rd_lambda_2x = args.rd_mult * (2.0 * math.log(2.0)) / max(float(ds["meta"]["active_tokens"]), 1.0)
    print(
        f"[MDL 2x] Exact Stage-2 2x Shannon lambda = {exact_rd_lambda_2x:.3e} "
        f"(rd_mult={args.rd_mult}, active_toks={ds['meta']['active_tokens']:,d}, sides={ds['meta']['total_sides_mb']:.3f} MB)",
        flush=True,
    )

    sm_layers = (1, 3) if args.n_layers == 4 else tuple(i for i in range(args.n_layers) if (i + 1) % 4 == 0)
    cfg = V3KDAMoEConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        softmax_layers=sm_layers,
        kda_gate_rank=args.kda_gate_rank,
        conv_kernel=args.conv_kernel,
        kda_chunk_size=args.kda_chunk_size,
        d_ff_shared=args.d_ff_shared,
        d_ff_expert=args.d_ff_expert,
        n_experts=args.n_experts,
        top_k=args.top_k,
        moe_mode=args.moe_mode,
        ctx_len=args.ctx_len,
        use_remat=bool(args.remat and not args.no_remat),
        use_attnres=not args.no_attnres,
        use_mtp2=not args.no_mtp2,
        mtp2_weight=args.mtp2_weight,
    )

    summary: dict[str, Any] = {
        "config": asdict(cfg),
        "dataset": ds["meta"],
        "exact_rd_lambda_2x": exact_rd_lambda_2x,
        "cpu_macs_per_token": estimate_v3_cpu_macs_per_token(cfg),
    }

    # Stage 1: BF16 Base LM Training
    s2_resume_meta: dict[str, Any] | None = None
    if args.stage2_ckpt and Path(args.stage2_ckpt).exists():
        s2_init, cfg_loaded, s2_resume_meta = load_v3_checkpoint_npz(Path(args.stage2_ckpt))
        cfg = V3KDAMoEConfig(**{**asdict(cfg_loaded), "use_remat": bool(args.remat and not args.no_remat), "moe_mode": args.moe_mode})
        print(f"[Stage 1 SKIPPED] Resuming Stage 2 directly from {args.stage2_ckpt}!", flush=True)
        summary["stage1"] = {"skipped_for_stage2_resume": str(args.stage2_ckpt)}
    elif args.only_stage2:
        s1_path = Path(args.stage1_ckpt) if args.stage1_ckpt else (ckpt_dir / "stage1_bf16_best.npz")
        assert s1_path.exists(), f"Missing Stage 1 checkpoint for --only-stage2: {s1_path}"
        best_s1_params, cfg_loaded, s1_meta = load_v3_checkpoint_npz(s1_path)
        cfg = V3KDAMoEConfig(**{**asdict(cfg_loaded), "use_remat": bool(args.remat and not args.no_remat), "moe_mode": args.moe_mode})
        print(f"[Stage 1 SKIPPED] Loaded best BF16 checkpoint from {s1_path} (hyb_bpb={s1_meta.get('train_tail_hyb_bpb')})", flush=True)
        summary["stage1"] = {"loaded_from": str(s1_path), "meta": s1_meta}
        s2_init = init_v3_lsq_log_scales(best_s1_params, init_std_div=args.init_std_div)
        print(f"[Stage 2 Init] Attached LSQ scales with init_std_div={args.init_std_div:g} (control keys protected >=4.0)!", flush=True)
    else:
        resume_meta: dict[str, Any] | None = None
        if args.stage1_ckpt and Path(args.stage1_ckpt).exists():
            init_p, cfg_loaded, resume_meta = load_v3_checkpoint_npz(Path(args.stage1_ckpt))
            cfg = V3KDAMoEConfig(**{**asdict(cfg_loaded), "use_remat": bool(args.remat and not args.no_remat), "moe_mode": args.moe_mode})
            print(f"[Stage 1 RESUME] Loaded weights + state from {args.stage1_ckpt}", flush=True)
        else:
            init_p = init_v3_params(cfg, seed=args.seed)
        print(
            f"[Model] Phase3HybridKDAMoE: {count_v3_params(init_p)/1e6:.2f}M params "
            f"(L={cfg.n_layers}: {cfg.n_kda_layers} KDA + {len(cfg.softmax_layers)} Softmax | "
            f"MoE={cfg.n_experts}x{cfg.d_ff_expert} top-{cfg.top_k} + sh={cfg.d_ff_shared} | "
            f"MTP2={cfg.use_mtp2} | CPU={estimate_v3_cpu_macs_per_token(cfg)/1e6:.2f}M MACs/tok!)",
            flush=True,
        )
        s1_epochs = args.stage1_cooldown_epochs if args.stage1_cooldown_epochs > 0.0 else args.stage1_max_epochs
        best_s1_params, s1_res = run_v3_stage(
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
            rd_lambda_2x=0.0,
            weight_decay=args.stage1_wd,
            seed=args.seed,
            resume_meta=resume_meta,
            cosine_cooldown=(args.stage1_cooldown_epochs > 0.0),
            min_delta_mb=args.min_delta_mb,
            use_muon=True,
            muon_lr_ratio=args.muon_lr_ratio,
        )
        summary["stage1"] = s1_res
        s2_init = init_v3_lsq_log_scales(best_s1_params, init_std_div=args.init_std_div)
        print(f"[Stage 2 Init] Attached LSQ scales with init_std_div={args.init_std_div:g} (control keys protected >=4.0)!", flush=True)

    # Stage 2: Universal LSQ-INT8 + EXACT 2x Differentiable Shannon Entropy RD-QAT!
    s2_epochs = args.stage2_cooldown_epochs if args.stage2_cooldown_epochs > 0.0 else args.stage2_max_epochs
    _, s2_res = run_v3_stage(
        stage_name="stage2_v3_rdqat",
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
        rd_lambda_2x=exact_rd_lambda_2x,
        weight_decay=0.0,
        seed=args.seed + 999,
        resume_meta=s2_resume_meta,
        cosine_cooldown=(args.stage2_cooldown_epochs > 0.0),
        min_delta_mb=args.min_delta_mb,
        use_muon=False,
        q_lr_scale=args.stage2_q_lr_scale,
    )
    summary["stage2"] = s2_res

    sum_path = ckpt_dir / "run_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE!] Downloadable V3 checkpoints + `.h100w` saved under: {ckpt_dir}", flush=True)
    for fp in sorted(ckpt_dir.glob("*")):
        print(f"  - {fp.name:<34s} ({fp.stat().st_size/1e6:6.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
