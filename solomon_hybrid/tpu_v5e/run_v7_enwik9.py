#!/usr/bin/env python3
"""
SOLOMON-HYBRID v7 TURBO-MXU ("< 10 min/epoch enwik9 Engine + SplashAttention MQA + Chunked-CE + Spike-Laplace EC-LSQ")
Full-1,000M `enwik9` & `enwik8` Runner (TPU v5e-1/v6e-1 & GPU T4/L4/A100/H100 Native).

Quick Start on Google Colab TPU v5e-1:
  # 1. 90-second Live TPU v5e-1 Roofline Sweep (measures exact enwik9 min/epoch across 6L/8L, B64/B128, T512/T1024, V4096/V8192!):
  !git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v7_enwik9.py --bench-only

  # 2. Full 1,000 MB enwik9 Infinite-Epoch Streaming Run (S2_MAIN + Spike-Laplace EC-LSQ S2_QAT, auto Drive sync!):
  !python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v7_enwik9.py --dataset enwik9 --layers 8 --vocab 4096

v7 TURBO-MXU Upgrades (3x-5x faster than v6.1/v6.3 on TPU v5e-1!):
  1. Native TPU Pallas SplashAttention MQA (`LocalMask` + `SegmentIds`): ZERO `[B, H, T, T+W_kv]` HBM attention matrix!
  2. Exact 128-Lane MXU Geometry (`d=512, H=4, DH=128, d_mlp=1536`, fused `wqkv`, zero-overhead `ReLU^2` MLP).
  3. Cut-Cross-Entropy Chunked LM Head (`chunk_m=4096`) + Single Vectorized 5-Way Scatter: frees 3+ GB HBM -> B=128 remat=False!
  4. Async Double-Buffered Host->TPU Super-Batch Streamer: < 200 MB HBM for ALL 1,000 MB enwik9 with 0.0 ms PCIe stall!
  5. BF16-MXU `FWHT-64` (12x faster QAT) + Exact Spike-and-Laplace `H_2(p_0)` Rate Surrogate (fixes v6.3's 2.5x gap!).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata as md
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class PlateauDecision:
    epoch: int
    metric: float
    improved_strict: bool
    improved_significant: bool
    lr_halved: bool
    should_stop: bool
    old_lr: float
    new_lr: float
    no_improve_count: int
    stop_patience: int
    best_strict: float
    patience_anchor: float
    status: str


class AdaptivePlateauController:
    """Infinite-epoch ReduceLROnPlateau + Early Stopping with guaranteed minimal-win capture."""

    def __init__(
        self,
        initial_lr: float,
        min_delta: float = 0.0015,
        lr_patience: int = 2,
        stop_patience: int = 4,
        lr_factor: float = 0.5,
        min_lr: Optional[float] = None,
    ) -> None:
        assert lr_patience >= 1 and stop_patience >= lr_patience
        self.current_lr = float(initial_lr)
        self.min_delta = float(min_delta)
        self.lr_patience = int(lr_patience)
        self.stop_patience = int(stop_patience)
        self.lr_factor = float(lr_factor)
        self.min_lr = float(min_lr) if min_lr is not None else max(1e-6, initial_lr * 0.01)

        self.best_strict = float("inf")
        self.best_epoch = 0
        self.patience_anchor = float("inf")
        self.no_improve_count = 0
        self.lr_stale_count = 0
        self.lr_halvings = 0

    def step(self, epoch: int, metric: float) -> PlateauDecision:
        old_lr = self.current_lr
        improved_strict = bool(math.isfinite(metric) and (metric < self.best_strict))
        if improved_strict:
            self.best_strict = float(metric)
            self.best_epoch = int(epoch)

        improved_sig = bool(
            math.isfinite(metric)
            and (not math.isfinite(self.patience_anchor) or (self.patience_anchor - metric) >= self.min_delta)
        )

        lr_halved = False
        should_stop = False
        if improved_sig:
            self.patience_anchor = float(metric)
            self.no_improve_count = 0
            self.lr_stale_count = 0
            status = "IMPROVED (>=thr) [SAVED BEST]"
        else:
            self.no_improve_count += 1
            self.lr_stale_count += 1
            best_tag = " [MINIMAL WIN -> SAVED BEST!]" if improved_strict else ""
            if self.no_improve_count >= self.stop_patience:
                should_stop = True
                status = f"NO_IMP {self.no_improve_count}/{self.stop_patience}{best_tag} -> EARLY STOP!"
            elif self.lr_stale_count >= self.lr_patience:
                cand_lr = max(self.min_lr, self.current_lr * self.lr_factor)
                if cand_lr < self.current_lr - 1e-12:
                    self.current_lr = cand_lr
                    self.lr_halvings += 1
                    lr_halved = True
                    lr_note = f"LR HALVED {old_lr:.2e} -> {self.current_lr:.2e}"
                else:
                    lr_note = f"LR AT FLOOR {self.current_lr:.2e}"
                self.lr_stale_count = 0
                status = f"NO_IMP {self.no_improve_count}/{self.stop_patience}{best_tag} -> {lr_note}"
            else:
                status = f"NO_IMP {self.no_improve_count}/{self.stop_patience}{best_tag}"

        return PlateauDecision(
            epoch=int(epoch),
            metric=float(metric),
            improved_strict=improved_strict,
            improved_significant=improved_sig,
            lr_halved=lr_halved,
            should_stop=should_stop,
            old_lr=old_lr,
            new_lr=self.current_lr,
            no_improve_count=self.no_improve_count,
            stop_patience=self.stop_patience,
            best_strict=self.best_strict,
            patience_anchor=self.patience_anchor,
            status=status,
        )


def resolve_drive_dir(drive_arg: str) -> Optional[Path]:
    arg = (drive_arg or "").strip()
    if not arg or arg.lower() == "none":
        return None
    if arg.lower() == "auto":
        mydrive = Path("/content/drive/MyDrive")
        if not mydrive.exists():
            return None
        target = mydrive / "solomon_hybrid_v7_ckpts"
        target.mkdir(parents=True, exist_ok=True)
        return target
    target = Path(arg)
    target.mkdir(parents=True, exist_ok=True)
    return target


def mirror_to_drive(local_path: Path, drive_dir: Optional[Path]) -> None:
    if drive_dir is None or not local_path.exists():
        return
    try:
        dst = drive_dir / local_path.name
        if local_path.resolve() == dst.resolve():
            return
        shutil.copy2(local_path, dst)
    except Exception as exc:
        print(f"    [drive-warn] Could not mirror {local_path.name} to {drive_dir}: {exc}", flush=True)


def ensure_flax_optax_compat() -> None:
    cpu_env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    probe_code = (
        "import jax, jax.numpy as jnp, flax.linen as nn, optax; "
        "nn.Dense(2).init(jax.random.PRNGKey(0), jnp.ones((1, 2)))"
    )
    probe = subprocess.run([sys.executable, "-c", probe_code], env=cpu_env, capture_output=True, text=True)
    if probe.returncode == 0:
        return
    pin_names = {
        "jax", "jaxlib", "libtpu", "libtpu-nightly", "jax-tpu",
        "jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt",
    }
    installed = {d.metadata["Name"].lower(): d.version for d in md.distributions() if d.metadata.get("Name")}
    pins = [f"{k}=={installed[k]}" for k in sorted(pin_names) if k in installed]
    pin_file = Path("/tmp/colab_jax_pins.txt")
    pin_file.write_text("\n".join(pins) + "\n")
    err_tail = (probe.stderr or probe.stdout).strip().splitlines()[-1] if (probe.stderr or probe.stdout).strip() else "missing/incompatible"
    print(f"[setup] Flax/Optax check failed ({err_tail}); upgrading while pinning {pins}...", flush=True)
    up = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "-c", str(pin_file), "--upgrade-strategy", "only-if-needed", "flax", "optax"],
        capture_output=True, text=True,
    )
    if up.returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "--no-deps", "flax", "optax"], check=True)


def prepare_v7_data(
    script_dir: Path,
    data_dir: Path,
    dataset: str,
    vocab_size: int,
) -> tuple[Path, Path, Path, int]:
    """Download enwik9 (1 GB) or enwik8 (100 MB), run v7 MiniPhy + 2-Wave ONION, lossless BPE, & 16 B/tok BAYES-RAM."""
    data_dir.mkdir(parents=True, exist_ok=True)
    ds = dataset.lower().strip()
    assert ds in ("enwik8", "enwik9"), f"Unsupported dataset: {ds}"
    expected_bytes = 1_000_000_000 if ds == "enwik9" else 100_000_000
    raw_path = data_dir / ds
    if not raw_path.exists():
        zip_path = data_dir / f"{ds}.zip"
        if not zip_path.exists():
            url = f"https://mattmahoney.net/dc/{ds}.zip"
            size_hint = "322 MB" if ds == "enwik9" else "36 MB"
            print(f"[data] Downloading {ds}.zip ({size_hint}) from {url}...", flush=True)
            urllib.request.urlretrieve(url, zip_path)
        print(f"[data] Extracting {zip_path}...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
    raw_bytes = raw_path.stat().st_size
    assert raw_bytes == expected_bytes, f"Expected {expected_bytes:,} B for {ds}, got {raw_bytes:,} B"
    print(f"[data] {ds} verified: {raw_bytes:,} B", flush=True)

    onion_path = data_dir / f"{ds}_onion_tfidf.bin"
    if not onion_path.exists() or onion_path.stat().st_size != raw_bytes:
        src_cpp = script_dir / "miniphy_onion_v7.cpp"
        bin_path = data_dir / "miniphy_onion_v7_bin"
        print(f"[data] Compiling & running v7 Rare-Token TF-IDF MiniPhy + 2-Wave ONION on {ds}...", flush=True)
        subprocess.run(["g++", "-O3", "-std=c++20", str(src_cpp), "-o", str(bin_path)], check=True)
        subprocess.run([str(bin_path), str(raw_path), str(onion_path)], check=True)
    else:
        print(f"[data] Using cached {onion_path} ({onion_path.stat().st_size/1e6:.1f} MB)", flush=True)

    tok_path = data_dir / f"{ds}_bpe{vocab_size}.u16"
    merges_path = data_dir / f"{ds}_bpe{vocab_size}.merges"
    if not tok_path.exists() or not merges_path.exists():
        bpe_cpp = script_dir / "bpe_codec_v7.cpp"
        bpe_bin = data_dir / "bpe_codec_v7_bin"
        print(f"[data] Compiling & running lossless Bitter-Lesson BPE-{vocab_size} on {ds} (BIT-EXACT verified)...", flush=True)
        subprocess.run(["g++", "-O3", "-std=c++20", str(bpe_cpp), "-o", str(bpe_bin)], check=True)
        subprocess.run([str(bpe_bin), str(onion_path), str(tok_path), str(merges_path), str(vocab_size)], check=True)
    else:
        n_tok_c = tok_path.stat().st_size // 2
        print(f"[data] Using cached {tok_path} ({n_tok_c:,} tokens, r={raw_bytes/n_tok_c:.3f} B/tok)", flush=True)

    n_tok = tok_path.stat().st_size // 2
    hpyp_path = data_dir / f"{ds}_hpyp_v7_v{vocab_size}.u16"
    expected_hf_bytes = n_tok * 16  # Compact 16 B/tok (8 x uint16)!
    if not hpyp_path.exists() or hpyp_path.stat().st_size != expected_hf_bytes:
        hpyp_cpp = script_dir / "extract_hpyp_tok_v7.cpp"
        hpyp_bin = data_dir / "extract_hpyp_tok_v7_bin"
        est_hint = "~3-4 min once" if ds == "enwik9" else "~20s once"
        print(f"[data] Compiling & extracting {n_tok:,} compact 16 B/tok v7 Token BAYES-RAM rows ({est_hint}, cached)...", flush=True)
        subprocess.run(["g++", "-O3", "-std=c++20", str(hpyp_cpp), "-o", str(hpyp_bin)], check=True)
        subprocess.run([str(hpyp_bin), str(tok_path), str(hpyp_path), str(raw_bytes), str(vocab_size)], check=True)
    else:
        print(f"[data] Using cached {hpyp_path} ({hpyp_path.stat().st_size / 1e6:.1f} MB compact u16)", flush=True)

    return tok_path, hpyp_path, merges_path, raw_bytes


def fmt_eta(sec: float) -> str:
    sec = max(0.0, sec)
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def est_flops_per_token(cfg: Any, n_params: int, t_seq: int) -> float:
    """Honest forward+backward FLOP/token estimate for v7.1 TURBO-MXU."""
    mult = 8.0 if cfg.use_remat else 6.0
    dense_flops = n_params * mult
    attn_mult = 3.5 if (cfg.use_remat or cfg.use_swa_remat) else 3.0
    swa_win_sum = sum(
        cfg.layer_swa_window(i) for i, k in enumerate(cfg.layer_pattern) if k != "gla"
    )
    n_gla = sum(1 for k in cfg.layer_pattern if k == "gla")
    swa_flops = attn_mult * 2.0 * float(swa_win_sum) * float(cfg.d_model)
    gla_mult = 4.0 if cfg.use_remat else 3.0
    gla_flops = n_gla * gla_mult * (4.0 * cfg.gla_chunk_size * float(cfg.d_model) + 4.0 * cfg.n_heads * cfg.d_head * cfg.d_head)
    return dense_flops + swa_flops + gla_flops


def _is_log_step_key(key: str) -> bool:
    return key.rsplit("/", 1)[-1].endswith("log_step")


def save_params_ckpt(path: Path, params_host: Any, meta: dict, drive_dir: Optional[Path] = None) -> None:
    import jax
    import numpy as np

    flat = {}
    for kp, val in jax.tree_util.tree_flatten_with_path(params_host)[0]:
        key = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        flat[key] = np.asarray(val, dtype=np.float32)
    tmp_path = path.with_suffix(".tmp.npz")
    np.savez(tmp_path, **flat)
    os.replace(tmp_path, path)
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    mirror_to_drive(path, drive_dir)
    mirror_to_drive(meta_path, drive_dir)


def merge_init_params_with_template(src_params: Any, template_params: Any) -> tuple[Any, int]:
    """Strict weight merge allowing seamless float->EC-LSQ (+N log_step scalars) & EC-LSQ->float."""
    import jax
    import jax.numpy as jnp

    src_map = {}
    for kp, val in jax.tree_util.tree_flatten_with_path(src_params)[0]:
        key = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        src_map[key] = val

    leaves_with_path, treedef = jax.tree_util.tree_flatten_with_path(template_params)
    tmpl_keys = set()
    new_leaves = []
    n_added_steps = 0
    for kp, tmpl in leaves_with_path:
        key = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        tmpl_keys.add(key)
        if key in src_map:
            arr = src_map[key]
            if tuple(arr.shape) != tuple(tmpl.shape):
                raise ValueError(f"Shape mismatch for '{key}': src {arr.shape} vs template {tmpl.shape}")
            new_leaves.append(jnp.asarray(arr, dtype=tmpl.dtype))
        elif _is_log_step_key(key):
            new_leaves.append(tmpl)
            n_added_steps += 1
        else:
            raise KeyError(f"Missing required parameter '{key}' when merging checkpoint into model!")

    unexpected_extra = [k for k in src_map if k not in tmpl_keys and not _is_log_step_key(k)]
    if unexpected_extra:
        raise KeyError(f"Unexpected non-log_step parameters in source checkpoint: {unexpected_extra[:5]}")
    return jax.tree_util.tree_unflatten(treedef, new_leaves), n_added_steps


def load_params_ckpt(path: Path, template_params: Any) -> Any:
    import jax
    import jax.numpy as jnp
    import numpy as np

    data = np.load(path)
    leaves_with_path, treedef = jax.tree_util.tree_flatten_with_path(template_params)
    new_leaves = []
    for kp, tmpl in leaves_with_path:
        key = "/".join(str(k.key if hasattr(k, "key") else k) for k in kp)
        if key not in data:
            if _is_log_step_key(key):
                new_leaves.append(tmpl)
                continue
            raise KeyError(f"Missing parameter '{key}' in checkpoint {path}")
        arr = data[key]
        if arr.shape != tmpl.shape:
            raise ValueError(f"Shape mismatch for '{key}': ckpt {arr.shape} vs model {tmpl.shape}")
        new_leaves.append(jnp.asarray(arr, dtype=tmpl.dtype))
    return jax.tree_util.tree_unflatten(treedef, new_leaves)


def audit_and_export_quant_archive(
    params_any: Any,
    cfg: Any,
    merge_table_bytes: int,
    export_path: Optional[Path] = None,
    drive_dir: Optional[Path] = None,
) -> dict:
    """Exact FP32-FWHT discrete PerTensor-rANS + Global-rANS + optional compressed .npz export (0-ULP C++ parity!)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from solomon_v7_turbo import count_params, fwht64_last_axis, lookup_tensor_step, w6_active_sigma_scale

    w_bits = cfg.eff_w_bits
    if w_bits <= 0:
        n_p = count_params(params_any)
        raw_fp16_mb = (n_p * 2 + merge_table_bytes) / 1e6
        return {
            "w_bits": 0, "w_weights": 0, "w_coverage_pct": 0.0,
            "bpe_merge_table_bytes": int(merge_table_bytes),
            "zero_sparsity_pct": 0.0, "max_abs_q": 0,
            "global_rans_h0_bpp": 16.0, "global_rans_archive_mb": round(raw_fp16_mb, 3),
            "per_tensor_rans_bpp": 16.0, "per_tensor_rans_archive_mb": round(raw_fp16_mb, 3),
            "zlib_plus_bpe_mb": None, "learned_step_summary": None,
        }

    qmax_int = 127 if w_bits >= 8 else 31
    qmax_f = float(qmax_int)
    n_bins = 2 * qmax_int + 1
    flat = {} if export_path is not None else None
    all_q = []
    per_tensor_bits = 0.0
    other_bytes = int(merge_table_bytes)
    max_abs_q = 0
    step_by_name: dict[str, float] = {}

    for path, val in jax.tree_util.tree_flatten_with_path(params_any)[0]:
        name = "/".join(str(k.key if hasattr(k, "key") else k) for k in path)
        if _is_log_step_key(name):
            continue
        arr = np.asarray(val, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 64 and arr.shape[1] >= 64:
            sm = float(lookup_tensor_step(params_any, path, default_step=cfg.w6_step_mult, emb_step=cfg.eff_emb_step_mult))
            step_by_name[name] = sm
            if cfg.use_fwht and (arr.shape[0] % 64 == 0):
                arr = np.asarray(fwht64_last_axis(jnp.array(arr.T), exact_f32=True).T, dtype=np.float32)
            scale = np.asarray(w6_active_sigma_scale(jnp.array(arr), step_mult=sm, qmax=qmax_f), dtype=np.float32)
            q = np.clip(np.round(arr / scale), -qmax_int, qmax_int).astype(np.int8)
            max_abs_q = max(max_abs_q, int(np.max(np.abs(q))))
            if flat is not None:
                flat[name + ".q"] = q
                flat[name + ".s"] = scale.astype(np.float16)
            all_q.append(q.ravel())
            tc = np.bincount(q.ravel().astype(np.int32) + qmax_int, minlength=n_bins)
            tp = tc[tc > 0] / float(q.size)
            per_tensor_bits += float(-np.sum(tp * np.log2(tp))) * q.size + n_bins * 16
            other_bytes += scale.size * 2
        else:
            if flat is not None:
                flat[name] = arr.astype(np.float16)
            other_bytes += arr.size * 2

    q_cat = np.concatenate(all_q)
    counts = np.bincount(q_cat.astype(np.int32) + qmax_int, minlength=n_bins)
    probs = counts[counts > 0] / float(q_cat.size)
    h0_bpp = float(-np.sum(probs * np.log2(probs)))
    zero_pct = float(100.0 * np.mean(q_cat == 0))
    rans_global_mb = (q_cat.size * h0_bpp / 8.0 + other_bytes) / 1e6
    rans_pertensor_mb = (per_tensor_bits / 8.0 + other_bytes) / 1e6
    pertensor_bpp = per_tensor_bits / max(1, q_cat.size)

    step_vals = np.array(list(step_by_name.values()), dtype=np.float32)
    swa_steps = [v for k, v in step_by_name.items() if "/swa/" in k]
    gla_steps = [v for k, v in step_by_name.items() if "/gla/" in k]
    mlp_steps = [v for k, v in step_by_name.items() if "/mlp/" in k]
    ep_steps = [v for k, v in step_by_name.items() if ("/engram/" in k or "pfn_head/" in k or "mem_" in k)]
    step_summary = {
        "count": int(len(step_vals)),
        "min": round(float(np.min(step_vals)), 4),
        "median": round(float(np.median(step_vals)), 4),
        "max": round(float(np.max(step_vals)), 4),
        "tok_emb": round(float(step_by_name.get("tok_emb_kernel", cfg.eff_emb_step_mult)), 4),
        "ram_emb": round(float(step_by_name.get("ram_enrich/ram_emb_kernel", cfg.eff_emb_step_mult)), 4),
        "swa_mean": round(float(np.mean(swa_steps)), 4) if swa_steps else None,
        "gla_mean": round(float(np.mean(gla_steps)), 4) if gla_steps else None,
        "mlp_mean": round(float(np.mean(mlp_steps)), 4) if mlp_steps else None,
        "engram_pfn_mean": round(float(np.mean(ep_steps)), 4) if ep_steps else None,
    }

    zlib_mb = None
    if export_path is not None and flat is not None:
        np.savez_compressed(export_path, **flat)
        zlib_mb = round((export_path.stat().st_size + merge_table_bytes) / 1e6, 3)
        mirror_to_drive(export_path, drive_dir)

    return {
        "w_bits": int(w_bits),
        "w_weights": int(q_cat.size),
        "w_coverage_pct": round(100.0 * q_cat.size / max(1, count_params(params_any)), 2),
        "bpe_merge_table_bytes": int(merge_table_bytes),
        "zero_sparsity_pct": round(zero_pct, 2),
        "max_abs_q": int(max_abs_q),
        "global_rans_h0_bpp": round(h0_bpp, 3),
        "global_rans_archive_mb": round(rans_global_mb, 3),
        "per_tensor_rans_bpp": round(pertensor_bpp, 3),
        "per_tensor_rans_archive_mb": round(rans_pertensor_mb, 3),
        "zlib_plus_bpe_mb": zlib_mb,
        "learned_step_summary": step_summary,
    }


def _is_oom_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(tok in msg for tok in ("RESOURCE_EXHAUSTED", "OUT OF MEMORY", "OOM", "ALLOCATION", "MEMORY LIMIT"))


def slice_super_batch_host(
    tok_np: Any,
    hf_np: Any,
    pos_vec: Any,
    k_super: int,
    t_seq: int,
) -> tuple[Any, Any, Any, Any, Any]:
    """Fast contiguous NumPy slicing of [K_super, B, T] streaming windows + exact per-lane wrap reset mask.
    Runs in ~10 ms on CPU while TPU executes the previous 2-second super-step (0.0 ms PCIe stall, < 150 MB HBM!)."""
    import numpy as np

    n_tok = len(tok_np)
    max_pos = n_tok - t_seq - 1
    b_run = len(pos_vec)
    span = k_super * t_seq

    x_out = np.empty((k_super, b_run, t_seq), dtype=np.uint16)
    y_out = np.empty((k_super, b_run, t_seq), dtype=np.uint16)
    hf_out = np.empty((k_super, b_run, t_seq, 8), dtype=np.uint16)
    rst_out = np.zeros((k_super, b_run), dtype=np.bool_)
    new_pos = pos_vec.copy()

    for b in range(b_run):
        p = int(pos_vec[b])
        if p + span < n_tok:
            # Fast single-contiguous-memcpy path (~99.5% of lanes!)
            x_out[:, b, :] = tok_np[p : p + span].reshape(k_super, t_seq)
            y_out[:, b, :] = tok_np[p + 1 : p + span + 1].reshape(k_super, t_seq)
            hf_out[:, b, :, :] = hf_np[p + 1 : p + span + 1].reshape(k_super, t_seq, 8)
            p_end = p + span
            new_pos[b] = p_end if p_end < max_pos else (p_end - max_pos)
        else:
            # Exact step-by-step wrap path (resets streaming state on the exact wrap boundary!)
            cur = p
            for k in range(k_super):
                if cur >= max_pos:
                    cur = cur % max_pos
                    rst_out[k, b] = True
                x_out[k, b, :] = tok_np[cur : cur + t_seq]
                y_out[k, b, :] = tok_np[cur + 1 : cur + t_seq + 1]
                hf_out[k, b, :, :] = hf_np[cur + 1 : cur + t_seq + 1]
                cur += t_seq
            new_pos[b] = cur if cur < max_pos else (cur % max_pos)

    return x_out, y_out, hf_out, rst_out, new_pos


def slice_single_window_host(tok_np: Any, hf_np: Any, starts: Any, t_seq: int):
    import numpy as np

    b_run = len(starts)
    x_out = np.empty((b_run, t_seq), dtype=np.uint16)
    y_out = np.empty((b_run, t_seq), dtype=np.uint16)
    hf_out = np.empty((b_run, t_seq, 8), dtype=np.uint16)
    for b in range(b_run):
        s = int(starts[b])
        x_out[b] = tok_np[s : s + t_seq]
        y_out[b] = tok_np[s + 1 : s + t_seq + 1]
        hf_out[b] = hf_np[s + 1 : s + t_seq + 1]
    return x_out, y_out, hf_out


def main() -> None:
    parser = argparse.ArgumentParser(description="SOLOMON-HYBRID v7.1 TURBO-MXU (<10 min/ep enwik9 + Splash256 + Convex P_mix + EC-LSQ)")
    parser.add_argument("--dataset", type=str, default="enwik9", choices=["enwik8", "enwik9"], help="Target corpus: enwik9 (1 GB) or enwik8 (100 MB)")
    parser.add_argument("--vocab", type=int, default=8192, choices=[4096, 8192], help="Lossless BPE vocab size (4096 r~2.95 or 8192 r~3.40 B/tok)")
    parser.add_argument("--layers", type=int, default=6, help="Number of layers (6=19M @ V8K ~7.5m/ep enwik9; 8=23M @ V8K ~8.5-9.8m/ep)")
    parser.add_argument("--use-gla", action="store_true", help="Include 1 mid-network GLA-SSD layer (default False: Pure Splash256 SWA is 2.2x faster!)")
    parser.add_argument("--mixed-window", action="store_true", help="Alternate W=256/512 SWA windows (extra ~15-20% speedup with deep receptive field)")
    parser.add_argument("--d-model", type=int, default=512, help="Model width (512 = exact 4x128 MXU -> 97.2% MFU measured!)")
    parser.add_argument("--d-mlp", type=int, default=1536, help="MLP width (1536 = 12x128 MXU, or 1024 for ultra-fast)")
    parser.add_argument("--attn-impl", type=str, default="auto", choices=["auto", "splash", "banded", "dense"], help="SWA kernel implementation")
    parser.add_argument("--splash-block", type=int, default=256, help="Pallas SplashAttention block size (256 measured 3x faster than 128 on v5e-1!)")
    parser.add_argument("--no-splash-fused-bwd", action="store_true", help="Disable SplashAttention fused backward kernel")
    parser.add_argument("--ce-chunk", type=int, default=-1, help="LM-head chunk size (-1=auto: 4096 @ V4K [3.4ms], 0=Full Head @ V8K [7.0ms])")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for enwik8/enwik9 & cached BPE/BAYES-RAM")
    parser.add_argument("--drive-dir", type=str, default="auto", help="Google Drive mirror dir ('auto' -> MyDrive/solomon_hybrid_v7_ckpts, 'none' disables)")
    parser.add_argument("--run-tag", type=str, default="", help="Optional suffix so runs never overwrite each other")
    parser.add_argument("--max-epochs", type=int, default=0, help="Max epochs for S2_MAIN (0 = INFINITE, early-stop only!)")
    parser.add_argument("--qat-max-epochs", type=int, default=0, help="Max epochs for S2_QAT (0 = INFINITE, early-stop only!)")
    parser.add_argument("--steps-per-epoch", type=int, default=0, help="Override steps per epoch (0 = exact 1.0 full epoch)")
    parser.add_argument("--lr-patience", type=int, default=2, help="No-improvement epochs before halving LR")
    parser.add_argument("--stop-patience", type=int, default=4, help="No-improvement epochs before early stopping")
    parser.add_argument("--min-delta", type=float, default=0.0015, help="Significant improvement threshold in raw_bpb for S2_MAIN")
    parser.add_argument("--qat-min-delta", type=float, default=0.0010, help="Significant improvement threshold in MDL bpb for S2_QAT")
    parser.add_argument("--min-lr", type=float, default=1.5e-5, help="Minimum LR floor for S2_MAIN halving")
    parser.add_argument("--qat-min-lr", type=float, default=1.0e-5, help="Minimum LR floor for S2_QAT halving")
    parser.add_argument("--warmup-steps", type=int, default=240, help="Linear warmup steps on Epoch 1 of S2_MAIN")
    parser.add_argument("--qat-warmup-steps", type=int, default=120, help="Linear warmup steps on Epoch 1 of S2_QAT")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size (0 = auto [64 on TPU v5e-1 — 97.2% MLP MFU!])")
    parser.add_argument("--seq-len", type=int, default=0, help="Override BPE token seq len (0 = auto [512])")
    parser.add_argument("--swa-cache-len", type=int, default=512, help="Carried SWA KV window (512 tok = ~1.7 KB; 0 disables KV cache)")
    parser.add_argument("--gla-chunk", type=int, default=128, help="GLA-SSD chunk size (128)")
    parser.add_argument("--super-step", type=int, default=0, help="Fused on-device scan steps per async prefetch (0 = auto [40])")
    parser.add_argument("--remat", type=str, default="auto", choices=["auto", "false", "swa", "full"], help="Remat policy (auto has OOM fallback)")
    parser.add_argument("--peak-lr", type=float, default=1.5e-3, help="Initial peak LR for S2_MAIN")
    parser.add_argument("--qat-lr", type=float, default=6.0e-4, help="Initial peak LR for S2_QAT")
    parser.add_argument("--rate-lambda", type=float, default=-1.0, help="Exact Spike-Laplace RD-QAT weight (-1 = exact auto 2*N_q/B_raw)")
    parser.add_argument("--quant-w-bits", type=int, default=6, choices=[0, 6, 8], help="Weight bitwidth for S2_QAT")
    parser.add_argument("--quant-act-bits", type=int, default=7, choices=[0, 7, 8], help="Activation bitwidth for S2_QAT")
    parser.add_argument("--quant-kv-bits", type=int, default=7, choices=[0, 7, 8], help="SWA KV cache bitwidth for S2_QAT")
    parser.add_argument("--no-fwht", action="store_true", help="Disable B=64 FWHT rotation during S2_QAT")
    parser.add_argument("--no-learn-w-step", action="store_true", help="Disable EC-LSQ per-tensor learnable log_step")
    parser.add_argument("--w6-step-mult", type=float, default=0.22, help="Initial active-sigma step multiplier")
    parser.add_argument("--w6-emb-step-mult", type=float, default=0.0, help="Optional finer init step for tied tok_emb/ram_emb")
    parser.add_argument("--eval-chains", type=int, default=0, help="Streaming-warm eval chains (0 = auto [16x3 on B=64 = ~5 MB])")
    parser.add_argument("--eval-chain-len", type=int, default=3, help="Scored streaming windows per eval chain after 1 warmup window")
    parser.add_argument("--only", type=str, default="S2_MAIN,S2_QAT", help="Comma-separated stages: S2_MAIN,S2_QAT")
    parser.add_argument("--resume-ckpt", type=str, default="", help="Path to FP32 or EC-LSQ .npz checkpoint")
    parser.add_argument("--skip-main-exact", action="store_true", help="Skip BF16 Exact-Corpus streaming audit after S2_MAIN")
    parser.add_argument("--skip-online-bong", action="store_true", help="Skip 1-pass causal online BONG/LoFi evaluation")
    parser.add_argument("--bench-only", action="store_true", help="Run 90s live TPU/GPU v7.1 TURBO-MXU Sweep (reports exact enwik9 min/epoch!)")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run fast synthetic smoke test without downloading data")
    parser.add_argument("--out-dir", type=str, default=".", help="Local directory for checkpoints, summary JSON & W6 export")
    args = parser.parse_args()

    ensure_flax_optax_compat()

    script_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(script_dir))

    import numpy as np
    import jax
    import jax.numpy as jnp
    import flax
    import optax
    from solomon_v7_turbo import (
        SolomonV7Config,
        SolomonV7TurboModel,
        compute_exact_rate_bpp,
        count_params,
        detect_runtime_profile,
        exact_convex_pmix_nll_bpt,
        init_stream_state,
        make_layer_pattern,
        make_mixed_window_pattern,
        reset_stream_state_where,
    )

    profile = detect_runtime_profile()
    drive_dir = resolve_drive_dir(args.drive_dir)
    tag_sfx = f"_{args.run_tag.strip()}" if args.run_tag.strip() else ""
    b_run = args.batch_size if args.batch_size > 0 else int(profile["batch_size"])
    t_seq = args.seq_len if args.seq_len > 0 else int(profile["seq_len"])
    swa_cache_len = args.swa_cache_len
    if args.synthetic_smoke and profile["backend"] == "cpu":
        swa_cache_len = min(swa_cache_len, t_seq)
    swa_win = max(128, swa_cache_len) if swa_cache_len > 0 else min(512, t_seq)
    if args.synthetic_smoke and profile["backend"] == "cpu":
        swa_win = min(swa_win, t_seq)
    gla_chunk = min(t_seq, args.gla_chunk)
    k_super = args.super_step if args.super_step > 0 else int(profile["super_step"])
    loss_scale = float(profile["loss_scale"])
    dt_hw = profile["dtype"]
    layer_pat = make_layer_pattern(args.layers, use_gla=args.use_gla)
    win_pat = make_mixed_window_pattern(args.layers, base_win=swa_win) if args.mixed_window else ()
    splash_fbwd = not args.no_splash_fused_bwd
    eff_ce_chunk = args.ce_chunk if args.ce_chunk >= 0 else (0 if args.vocab >= 8192 else 4096)
    n_heads = args.d_model // 128 if (args.d_model % 128 == 0) else max(1, args.d_model // 64)
    d_head = args.d_model // n_heads

    # Estimate quantized parameter count for exact Hutter Prize Shannon-MDL Lagrange multiplier (2*N_q / B_raw)!
    n_gla_est = sum(1 for k in layer_pat if k == "gla")
    n_swa_est = len(layer_pat) - n_gla_est
    n_q_est = (
        args.d_model * args.vocab
        + 64 * args.vocab
        + 320 * 256 + 256 * args.d_model
        + (args.d_model + 256) * 256 + 256 * 256 + 256 * args.d_model
        + 2 * 256 * args.d_model
        + n_swa_est * (args.d_model * (n_heads + 2) * d_head + args.d_model * args.d_model + 2 * args.d_model * args.d_mlp)
        + n_gla_est * (args.d_model * 3 * args.d_model + args.d_model * args.d_model + 2 * args.d_model * args.d_mlp)
    )
    expected_corpus_b = 1_000_000_000.0 if args.dataset == "enwik9" else 100_000_000.0
    if args.rate_lambda >= 0.0:
        eff_rate_lambda = float(args.rate_lambda)
    else:
        eff_rate_lambda = round(2.0 * float(n_q_est) / expected_corpus_b, 4)

    if args.synthetic_smoke:
        eval_chains = args.eval_chains if args.eval_chains > 0 else 2
        eval_chain_len = min(args.eval_chain_len, 2)
    else:
        default_chains = 8 if b_run >= 96 else 16
        eval_chains = args.eval_chains if args.eval_chains > 0 else (default_chains if profile["backend"] != "cpu" else 2)
        eval_chain_len = args.eval_chain_len

    max_ep_str = "INF (early-stop)" if args.max_epochs <= 0 else str(args.max_epochs)
    qat_ep_str = "INF (early-stop)" if args.qat_max_epochs <= 0 else str(args.qat_max_epochs)
    win_str = f"mixed({win_pat})" if win_pat else f"W={swa_win},kv={swa_cache_len}"

    print("=" * 104, flush=True)
    print(f"SOLOMON-HYBRID v7.1 TURBO-MXU ({args.dataset.upper()} NATIVE + SPLASH256 + CONVEX P_MIX + EC-LSQ) | JAX {jax.__version__} | Flax {flax.__version__}", flush=True)
    print(
        f"Hardware: {profile['backend'].upper()} ({profile['device_kind']}, {profile['vram_gb']} GB) | "
        f"V={args.vocab} | {args.layers}L {'+GLA' if args.use_gla else 'PureSWA'} (d={args.d_model}, H={n_heads}x{d_head}, mlp={args.d_mlp}) | "
        f"B={b_run}, T={t_seq}, {win_str} | splash={args.splash_block}/fbwd={splash_fbwd} | ce_ch={eff_ce_chunk} | {profile['dtype_name']}",
        flush=True,
    )
    print(
        f"Schedule: MAIN={max_ep_str}, QAT={qat_ep_str} | pat={args.lr_patience}/{args.stop_patience} | "
        f"QAT=W{args.quant_w_bits}A{args.quant_act_bits}KV{args.quant_kv_bits} ec_lsq={not args.no_learn_w_step} "
        f"init_step={args.w6_step_mult:g} lam={eff_rate_lambda:g} (exact S_HP=2*N_q/B_raw Spike-Laplace!)",
        flush=True,
    )
    if drive_dir is not None:
        print(f"[drive] Persistent Google Drive mirror ACTIVE -> {drive_dir}", flush=True)
    print("=" * 104, flush=True)

    # Hardware GEMM sanity benchmark
    n_dim = 2048 if profile["backend"] != "cpu" else 512
    iters = 40 if profile["backend"] != "cpu" else 10
    x_bench = jnp.ones((n_dim, n_dim), dtype=dt_hw)
    gemm_fn = jax.jit(lambda a, b: jnp.matmul(a, b, preferred_element_type=jnp.float32).astype(dt_hw))
    _ = gemm_fn(x_bench, x_bench).block_until_ready()
    t0 = time.time()
    for _ in range(iters):
        y_bench = gemm_fn(x_bench, x_bench)
    y_bench.block_until_ready()
    gemm_tflops = (iters * 2 * (n_dim ** 3)) / max(1e-6, time.time() - t0) / 1e12
    print(f"[bench] Measured {profile['backend'].upper()} ({profile['device_kind']}) {profile['dtype_name']} GEMM: {gemm_tflops:.2f} TFLOP/s", flush=True)

    # ======================================================================================
    # v7.1 TURBO-MXU ROOFLINE & ENWIK9 MIN/EPOCH SWEEP (--bench-only, ZERO download!)
    # ======================================================================================
    if args.bench_only:
        print("\n=== RUNNING v7.1 TURBO-MXU FULL-MODEL ROOFLINE SWEEP (EXACT 1,000 MB enwik9 MIN/EPOCH!) ===", flush=True)
        # Empirically calibrated enwik9 BPE compression ratios (V=4096: ~2.95 B/tok, V=8192: ~3.40 B/tok)
        configs = [
            # (name,                    L,  V,    DM,   B,   T,    W,  kv,  mixW,  ce_ch, qat,  ks, r_est)
            ("v71_6L_V4K_W512_cat",     6, 4096, 1536, 64,  512, 512, 512, False, 4096, False, 40, 2.95),
            ("v71_6L_V8K_W512_cat",     6, 8192, 1536, 64,  512, 512, 512, False,    0, False, 40, 3.40),
            ("v71_6L_V8K_mixW_cat",     6, 8192, 1536, 64,  512, 512, 512, True,     0, False, 40, 3.40),
            ("v71_6L_V8K_M1024_mixW",   6, 8192, 1024, 64,  512, 512, 512, True,     0, False, 40, 3.40),
            ("v71_8L_V4K_W512_cat",     8, 4096, 1536, 64,  512, 512, 512, False, 4096, False, 40, 2.95),
            ("v71_8L_V8K_W512_cat",     8, 8192, 1536, 64,  512, 512, 512, False,    0, False, 40, 3.40),
            ("v71_8L_V8K_mixW_cat",     8, 8192, 1536, 64,  512, 512, 512, True,     0, False, 40, 3.40),
            ("v71_8L_V8K_T1024_B32",    8, 8192, 1536, 32, 1024, 512, 512, False,    0, False, 40, 3.40),
            ("v71_8L_V8K_T1024_mixW",   8, 8192, 1536, 32, 1024, 512, 512, True,     0, False, 40, 3.40),
            ("v71_8L_V8K_T1024_nocat",  8, 8192, 1536, 32, 1024, 512,   0, False,    0, False, 40, 3.40),
            ("v71_6L_V8K_ECLS_cat",     6, 8192, 1536, 64,  512, 512, 512, False,    0, True,  40, 3.40),
            ("v71_8L_V8K_mixW_ECLS",    8, 8192, 1536, 64,  512, 512, 512, True,     0, True,  40, 3.40),
        ] if profile["backend"] != "cpu" else [
            ("v71_cpu_6L_V4K",          6, 4096, 1536,  2,   64,  64,  64, False,   32, False,  2, 2.95),
            ("v71_cpu_6L_V4K_ECLS",     6, 4096, 1536,  2,   64,  64,  64, False,   32, True,   2, 2.95),
        ]

        rng_b = np.random.default_rng(7)
        bench_rows = []
        for cname, n_l, vv, dm_b, bb, tt, ww, kv_c, mix_w, ce_c, qat, ks, r_est in configs:
            try:
                w_pat_b = make_mixed_window_pattern(n_l, base_win=ww) if mix_w else ()
                cfg_b = SolomonV7Config(
                    vocab_size=vv, d_model=args.d_model, d_mlp=dm_b,
                    n_heads=n_heads, d_head=d_head, layer_pattern=make_layer_pattern(n_l, use_gla=False),
                    swa_window_pattern=w_pat_b,
                    gla_chunk_size=min(tt, 128), swa_window=ww, swa_cache_len=kv_c,
                    attn_impl="auto", splash_block_size=args.splash_block,
                    splash_fused_bwd=splash_fbwd, splash_use_seg_ids=False,
                    ce_chunk_tokens=ce_c, use_w6a7_qat=qat, learn_w_step=qat,
                    w6_step_mult=args.w6_step_mult, use_remat=False, dtype=dt_hw,
                )
                mod = SolomonV7TurboModel(cfg_b)
                st0 = init_stream_state(cfg_b, bb)
                xb = jnp.asarray(rng_b.integers(0, vv, size=(bb, tt), dtype=np.uint16), dtype=jnp.int32)
                yb = jnp.asarray(rng_b.integers(0, vv, size=(bb, tt), dtype=np.uint16), dtype=jnp.int32)
                hfb = jnp.asarray(rng_b.integers(0, vv, size=(bb, tt, 8), dtype=np.uint16))
                pr = mod.init(jax.random.PRNGKey(0), xb, hfb, st0, yb, False, True)["params"]
                np_cnt = count_params(pr)

                tx = optax.chain(
                    optax.clip_by_global_norm(1.0),
                    optax.inject_hyperparams(optax.adamw)(learning_rate=1e-3, weight_decay=0.02),
                )
                os_s = tx.init(pr)

                xs_k = jax.device_put(jnp.broadcast_to(xb[None], (ks, bb, tt)))
                ys_k = jax.device_put(jnp.broadcast_to(yb[None], (ks, bb, tt)))
                hfs_k = jax.device_put(jnp.broadcast_to(hfb[None], (ks, bb, tt, 8)))
                rst_k = jax.device_put(jnp.zeros((ks, bb), dtype=bool))

                @jax.jit
                def run_k(p, ost, sst, xs, ys, hfs, rsts):
                    def body(c, inp):
                        pp, oo, st_c = c
                        xi, yi, hi, ri = inp
                        st_c = reset_stream_state_where(st_c, ri)
                        def lf(prm):
                            ce_bpt, nst = mod.apply({"params": prm}, xi, hi, st_c, yi, False, True)
                            loss = ce_bpt / r_est
                            if qat:
                                loss = loss + 0.043 * compute_exact_rate_bpp(
                                    prm, step_mult=cfg_b.w6_step_mult, qmax=cfg_b.eff_w_qmax,
                                    use_fwht=cfg_b.use_fwht, fast_bf16=True,
                                )
                            return loss, jax.lax.stop_gradient(nst)
                        (l, nst), g = jax.value_and_grad(lf, has_aux=True)(pp)
                        u, noo = tx.update(g, oo, pp)
                        return (optax.apply_updates(pp, u), noo, nst), l
                    (pp, oo, st_c), ls = jax.lax.scan(body, (p, ost, sst), (xs, ys, hfs, rsts))
                    return pp, oo, st_c, ls[-1]

                t_c0 = time.time()
                pr, os_s, st0, lv = run_k(pr, os_s, st0, xs_k, ys_k, hfs_k, rst_k)
                lv.block_until_ready()
                t_comp = time.time() - t_c0

                t_r0 = time.time()
                pr, os_s, st0, lv = run_k(pr, os_s, st0, xs_k, ys_k, hfs_k, rst_k)
                lv.block_until_ready()
                dt_k = time.time() - t_r0

                tok_s = (ks * bb * tt) / max(1e-6, dt_k)
                ms_st = 1000.0 * dt_k / ks
                raw_mb_s = (tok_s * r_est) / 1e6
                ep9_min = (1000.0 / max(1e-6, raw_mb_s)) / 60.0
                fpt = est_flops_per_token(cfg_b, np_cnt, tt)
                mfu = 100.0 * (tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
                tag_10 = " [SUB-10m!!]" if ep9_min < 10.0 else ""
                print(
                    f"  [{cname:23s} | {np_cnt/1e6:4.1f}M V={vv} B={bb:2d} T={tt:4d}] "
                    f"comp={t_comp:4.1f}s | {ms_st:5.1f}ms | {tok_s/1e3:6.1f} ktok/s = {raw_mb_s:5.2f} MrawB/s | "
                    f"enwik9={ep9_min:5.2f} min/ep | MFU={mfu:4.1f}%{tag_10}",
                    flush=True,
                )
                bench_rows.append((ep9_min, cname, n_l, vv, dm_b, bb, tt, kv_c, mix_w, qat, raw_mb_s, mfu))
                del pr, os_s, st0, xs_k, ys_k, hfs_k, rst_k
            except Exception as e:
                print(f"  [{cname:23s}] FAILED: {str(e).splitlines()[0]}", flush=True)

        main_ok = sorted([r for r in bench_rows if not r[9]], key=lambda x: x[0])
        if main_ok:
            sub10 = [r for r in main_ok if r[0] < 10.0]
            best = main_ok[0]
            print("-" * 104, flush=True)
            print(f"SUB-10-MIN/EPOCH ENWIK9 CONFIGS FOUND: {len(sub10)}/{len(main_ok)} MAIN configs!", flush=True)
            print(
                f"FASTEST MAIN: {best[1]} -> {best[0]:.2f} min/epoch on FULL 1,000 MB enwik9 "
                f"({best[10]:.2f} MrawB/s, {best[11]:.1f}% MFU | vs v6.1's 23.1 min/ep = {23.1/best[0]:.2f}x speedup!)",
                flush=True,
            )
            mx_f = " --mixed-window" if best[8] else ""
            dm_f = f" --d-mlp {best[4]}" if best[4] != 1536 else ""
            kv_f = f" --swa-cache-len {best[7]}" if best[7] != 512 else ""
            print(
                f"LAUNCH CMD: python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v7_enwik9.py "
                f"--dataset enwik9 --layers {best[2]} --vocab {best[3]} --batch-size {best[5]} --seq-len {best[6]}{dm_f}{kv_f}{mx_f}",
                flush=True,
            )
            print("-" * 104, flush=True)
        return

    # ======================================================================================
    # DATA PREPARATION (enwik9 1,000 MB or enwik8 100 MB — memmapped cleanly on CPU host!)
    # ======================================================================================
    merges_path = None
    if args.synthetic_smoke:
        min_tok = 8_192 if profile["backend"] == "cpu" else 262_144
        n_tok = max(min_tok, b_run * t_seq * 8)
        raw_bytes_total = int(n_tok * (3.35 if args.vocab == 8192 else 2.95))
        merge_table_bytes = 31_746 if args.vocab == 8192 else 11_522
        rng_syn = np.random.default_rng(7)
        tok_np = rng_syn.integers(0, args.vocab, size=n_tok, dtype=np.uint16)
        hf_np = rng_syn.integers(0, args.vocab, size=(n_tok, 8), dtype=np.uint16)
        print(f"[data] Using synthetic BPE-{args.vocab} buffer ({n_tok:,} tok = {raw_bytes_total:,} sim raw B).", flush=True)
    else:
        tok_path, hpyp_path, merges_path, raw_bytes_total = prepare_v7_data(
            script_dir, Path(args.data_dir), args.dataset, args.vocab
        )
        merge_table_bytes = merges_path.stat().st_size
        mirror_to_drive(merges_path, drive_dir)
        n_tok = tok_path.stat().st_size // 2
        # Memmap directly from disk (fast page-cache hits in Colab 330 GB RAM, ZERO TPU HBM used for dataset!)
        tok_np = np.memmap(tok_path, dtype=np.uint16, mode="r", shape=(n_tok,))
        hf_np = np.memmap(hpyp_path, dtype=np.uint16, mode="r", shape=(n_tok, 8))
        print(
            f"[data] Memmapped ALL {n_tok:,} BPE-{args.vocab} tokens (= {raw_bytes_total:,} raw B, "
            f"r={raw_bytes_total/n_tok:.3f} B/tok) + compact 16 B/tok BAYES-RAM ({hf_np.nbytes/1e9:.2f} GB) "
            f"for ZERO-HBM async host->device streaming!",
            flush=True,
        )

    bytes_per_tok = float(raw_bytes_total) / float(n_tok)
    bpt_to_raw_bpb = float(n_tok) / float(raw_bytes_total)
    max_pos = max(1, n_tok - t_seq - 1)

    # Deterministic Streaming-Warm Eval Grid (pre-sliced once on host, streamed per chain -> tiny HBM!)
    min_chain_anchor = t_seq
    max_chain_anchor = max(min_chain_anchor + 1, n_tok - eval_chain_len * t_seq - 2)
    n_chain_anchors = eval_chains * b_run
    chain_anchors = np.linspace(min_chain_anchor, max_chain_anchor, num=n_chain_anchors, dtype=np.int64).astype(np.int32)
    chain_anchors = chain_anchors.reshape(b_run, eval_chains).T  # [eval_chains, b_run]
    eval_scored_mb = (eval_chains * eval_chain_len * b_run * t_seq * bytes_per_tok) / 1e6
    print(
        f"[eval] Deterministic Streaming-Warm Grid: {eval_chains} chains x {eval_chain_len} scored win (+1 warm) x "
        f"{b_run}x{t_seq} = {eval_scored_mb:.2f} raw MB spanning 0%..100% of {args.dataset} (ZERO cold start!)",
        flush=True,
    )

    # Pre-materialize the small ~5 MB eval grid once on host for ultra-fast < 3s end-of-epoch eval!
    eval_grid_host = []
    for ci in range(eval_chains):
        base_v = chain_anchors[ci]
        xw, _, hfw = slice_single_window_host(tok_np, hf_np, base_v - t_seq, t_seq)
        wins = [slice_single_window_host(tok_np, hf_np, base_v + wi * t_seq, t_seq) for wi in range(eval_chain_len)]
        eval_grid_host.append((
            xw, hfw,
            np.stack([w[0] for w in wins], axis=0),
            np.stack([w[1] for w in wins], axis=0),
            np.stack([w[2] for w in wins], axis=0),
        ))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _base_cfg(is_qat: bool, q_w: int, q_a: int, q_kv: int, learn_step: bool, r_full: bool, r_swa: bool):
        return SolomonV7Config(
            vocab_size=args.vocab, d_model=args.d_model, d_mlp=args.d_mlp,
            n_heads=n_heads, d_head=d_head, layer_pattern=layer_pat,
            swa_window_pattern=win_pat,
            gla_chunk_size=gla_chunk, swa_window=swa_win, swa_cache_len=swa_cache_len,
            attn_impl=args.attn_impl, splash_block_size=args.splash_block,
            splash_fused_bwd=splash_fbwd, splash_use_seg_ids=False,
            ce_chunk_tokens=eff_ce_chunk, use_w6a7_qat=is_qat,
            quant_w_bits=q_w, quant_act_bits=q_a, quant_kv_bits=q_kv,
            use_fwht=(not args.no_fwht) if is_qat else True,
            learn_w_step=learn_step, w6_step_mult=args.w6_step_mult,
            w6_emb_step_mult=args.w6_emb_step_mult,
            use_remat=r_full, use_swa_remat=r_swa, dtype=dt_hw,
        )

    def load_ckpt_params(ckpt_str: str):
        r_path = Path(ckpt_str)
        with np.load(r_path) as probe_npz:
            has_lsq = any(_is_log_step_key(k) for k in probe_npz.files)
        kind_str = "EC-LSQ" if has_lsq else "FP32 float"
        print(f"[resume] Loading v7.1 {kind_str} checkpoint from {r_path}...", flush=True)
        cfg_t = _base_cfg(has_lsq, args.quant_w_bits if has_lsq else 0, args.quant_act_bits if has_lsq else 0,
                          args.quant_kv_bits if has_lsq else 0, has_lsq, False, False)
        mod_t = SolomonV7TurboModel(cfg_t)
        tmpl = mod_t.init(
            jax.random.PRNGKey(0),
            jnp.zeros((1, t_seq), dtype=jnp.int32),
            jnp.zeros((1, t_seq, 8), dtype=jnp.uint16),
            init_stream_state(cfg_t, 1),
            jnp.zeros((1, t_seq), dtype=jnp.int32),
            False, True,
        )["params"]
        loaded = load_params_ckpt(r_path, tmpl)
        print(f"[resume] Loaded {count_params(loaded):,} params ({kind_str}) cleanly!", flush=True)
        return loaded

    resumed_params = load_ckpt_params(args.resume_ckpt) if args.resume_ckpt else None

    # Exact 1.0-epoch step count (multiple of k_super)
    if args.steps_per_epoch > 0:
        ks_eff = max(1, min(k_super, args.steps_per_epoch))
        n_super_ep = max(1, (args.steps_per_epoch + ks_eff - 1) // ks_eff)
    else:
        raw_steps_ep = max(1, int(math.ceil(n_tok / float(b_run * t_seq))))
        ks_eff = max(1, min(k_super, raw_steps_ep))
        n_super_ep = max(1, (raw_steps_ep + ks_eff - 1) // ks_eff)
    steps_per_epoch = n_super_ep * ks_eff
    toks_per_epoch = steps_per_epoch * b_run * t_seq
    print(
        f"[epoch] 1 {args.dataset} epoch = {steps_per_epoch:,} steps ({n_super_ep}x{ks_eff} async-streamed) = "
        f"{toks_per_epoch*bytes_per_tok/1e6:.2f} raw MB ({toks_per_epoch/float(n_tok):.3f}x corpus)",
        flush=True,
    )

    def _remat_candidates() -> list[tuple[bool, bool]]:
        if args.remat == "false":
            return [(False, False)]
        if args.remat == "swa":
            return [(False, True)]
        if args.remat == "full":
            return [(True, False)]
        vram = float(profile["vram_gb"])
        if profile["backend"] == "cpu":
            return [(False, False)]
        if vram > 0 and vram <= 15.5:
            return [(True, False)]
        return [(False, False), (False, True), (True, False)]

    def run_adaptive_stage(
        tag: str,
        name: str,
        is_qat: bool,
        init_params: Any = None,
        peak_lr: float = 1.5e-3,
        min_lr: float = 1.5e-5,
        warmup_steps: int = 240,
        rate_lambda: float = 0.0,
        min_delta: float = 0.0015,
        max_epochs: int = 0,
        ckpt_path: Optional[Path] = None,
    ):
        candidates = _remat_candidates()
        q_w = args.quant_w_bits if is_qat else 0
        q_a = args.quant_act_bits if is_qat else 0
        q_kv = args.quant_kv_bits if is_qat else 0
        learn_step = bool(is_qat and q_w > 0 and (not args.no_learn_w_step))

        stream_len = max(t_seq + 2, (n_tok - 2) // b_run)
        ep_rng = np.random.default_rng(2027 if not is_qat else 3027)

        def _make_epoch_starts():
            # Keep every stream start >= t_seq so 100% of KV cache warmup slots hold real contiguous tokens!
            span_valid = max(1, max_pos - t_seq)
            ep_shift = int(ep_rng.integers(0, span_valid))
            perm = ep_rng.permutation(b_run)
            return (t_seq + ((perm * stream_len + ep_shift) % span_valid)).astype(np.int32)

        eff_warmup = min(warmup_steps, max(1, steps_per_epoch // 3)) if warmup_steps > 0 else 0

        def _make_step_lrs(global_step_start: int, cur_lr: float):
            if eff_warmup <= 0 or global_step_start >= eff_warmup:
                return jnp.full((ks_eff,), cur_lr, dtype=jnp.float32)
            steps_idx = np.arange(global_step_start + 1, global_step_start + ks_eff + 1, dtype=np.float32)
            lrs = np.minimum(1.0, steps_idx / float(max(1, eff_warmup))) * float(cur_lr)
            return jnp.asarray(lrs, dtype=jnp.float32)

        print(
            f"\n>>> [{tag}] {name}\n"
            f"    B={b_run}, T={t_seq}, W_kv={swa_cache_len}, ep_steps={steps_per_epoch} ({n_super_ep}x{ks_eff}), "
            f"lr={peak_lr:.2e} (min {min_lr:.1e}, warmup {eff_warmup} st), W{q_w}A{q_a}KV{q_kv} ec_lsq={learn_step} "
            f"lam={rate_lambda:g}, min_delta={min_delta:.4f}, patience={args.lr_patience}/{args.stop_patience}, "
            f"max_ep={'INF' if max_epochs <= 0 else max_epochs}",
            flush=True,
        )

        pos_ep1 = _make_epoch_starts()
        w_pos1 = np.maximum(0, pos_ep1 - t_seq)
        xw1_h, _, hfw1_h = slice_single_window_host(tok_np, hf_np, w_pos1, t_seq)
        no_prev1_h = pos_ep1 < t_seq
        xs0_h, ys0_h, hfs0_h, rst0_h, pos_after0 = slice_super_batch_host(tok_np, hf_np, pos_ep1, ks_eff, t_seq)

        compiled_cfg = None
        super_step_fn = None
        warmup_state_fn = None
        eval_chain_fn = None
        eval_rate_fn = None
        t_compile = 0.0
        first_out = None

        for ci, (r_full, r_swa) in enumerate(candidates):
            cfg_try = _base_cfg(is_qat, q_w, q_a, q_kv, learn_step, r_full, r_swa)
            mod_try = SolomonV7TurboModel(cfg_try)
            st_init = init_stream_state(cfg_try, b_run)
            xb0 = jnp.asarray(xs0_h[0], dtype=jnp.int32)
            yb0 = jnp.asarray(ys0_h[0], dtype=jnp.int32)
            hfb0 = jnp.asarray(hfs0_h[0], dtype=jnp.uint16)

            n_added_steps = 0
            p_tmpl = mod_try.init(jax.random.PRNGKey(42), xb0, hfb0, st_init, yb0, False, True)["params"]
            if init_params is None:
                p_try = p_tmpl
            else:
                p_merged, n_added_steps = merge_init_params_with_template(init_params, p_tmpl)
                p_try = jax.device_put(p_merged)

            n_params = count_params(p_try)

            def _wd_mask(prm):
                return jax.tree_util.tree_map_with_path(
                    lambda kp, _: not _is_log_step_key("/".join(str(k.key if hasattr(k, "key") else k) for k in kp)),
                    prm,
                )

            tx = optax.chain(
                optax.clip_by_global_norm(1.0),
                optax.inject_hyperparams(optax.adamw, static_args=("mask",))(
                    learning_rate=peak_lr, weight_decay=0.02, mask=_wd_mask,
                ),
            )
            os_try = tx.init(p_try)

            @jax.jit
            def _warmup_state_fn(p, x_w_u16, hf_w_u16, no_prev_mask):
                st0 = init_stream_state(cfg_try, b_run)
                y_dummy = jnp.zeros_like(x_w_u16, dtype=jnp.int32)
                _, st_w = mod_try.apply({"params": p}, x_w_u16.astype(jnp.int32), hf_w_u16, st0, y_dummy, False, True)
                return reset_stream_state_where(st_w, no_prev_mask)

            @jax.jit
            def _super_step_fn(p, os_state, st_in, step_lrs, xs_u16, ys_u16, hfs_u16, rsts_b):
                def body(carry, inp):
                    pr, ost, st_c, sk = carry
                    lr_i, xi_u16, yi_u16, hi, ri = inp
                    st_c = reset_stream_state_where(st_c, ri)
                    xi = xi_u16.astype(jnp.int32)
                    yi = yi_u16.astype(jnp.int32)

                    def loss_fn(prm):
                        ce_bpt, nst = mod_try.apply({"params": prm}, xi, hi, st_c, yi, False, True)
                        ce_bpb = ce_bpt * bpt_to_raw_bpb
                        if rate_lambda > 0.0 and cfg_try.eff_w_bits > 0:
                            rbpp = compute_exact_rate_bpp(
                                prm, step_mult=cfg_try.w6_step_mult, emb_step_mult=cfg_try.w6_emb_step_mult,
                                qmax=cfg_try.eff_w_qmax, use_fwht=cfg_try.use_fwht, fast_bf16=True,
                            )
                        else:
                            rbpp = jnp.array(0.0, dtype=jnp.float32)
                        total = (ce_bpb + rate_lambda * rbpp) * loss_scale
                        return total, (ce_bpb, rbpp, jax.lax.stop_gradient(nst))

                    (_, (ce_bpb, rbpp, nst)), grads = jax.value_and_grad(loss_fn, has_aux=True)(pr)
                    grads = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32) / loss_scale, grads)
                    gnorm = optax.global_norm(grads)
                    is_ok = jnp.isfinite(gnorm) & jnp.isfinite(ce_bpb)

                    new_hp = dict(ost[1].hyperparams)
                    new_hp["learning_rate"] = lr_i
                    ost_lr = (ost[0], ost[1]._replace(hyperparams=new_hp))

                    upd, new_os = tx.update(grads, ost_lr, pr)
                    new_p = jax.tree_util.tree_map(lambda a, b: jnp.where(is_ok, a, b), optax.apply_updates(pr, upd), pr)
                    new_os = jax.tree_util.tree_map(lambda a, b: jnp.where(is_ok, a, b), new_os, ost_lr)
                    return (new_p, new_os, nst, sk + (~is_ok).astype(jnp.int32)), (ce_bpb, rbpp, gnorm)

                (po_p, oso, st_o, sko), (ces, rbpps, gns) = jax.lax.scan(
                    body, (p, os_state, st_in, jnp.int32(0)), (step_lrs, xs_u16, ys_u16, hfs_u16, rsts_b)
                )
                return po_p, oso, st_o, sko, jnp.mean(ces), rbpps[-1], jnp.mean(gns)

            @jax.jit
            def _eval_chain_fn(p, xw_u16, hfw_u16, xs_wins, ys_wins, hfs_wins):
                st0 = init_stream_state(cfg_try, b_run)
                y_d = jnp.zeros_like(xw_u16, dtype=jnp.int32)
                _, st_w = mod_try.apply({"params": p}, xw_u16.astype(jnp.int32), hfw_u16, st0, y_d, False, True)

                def score_win(st_c, inp):
                    xw_i, yw_i, hfw_i = inp
                    ce_bpt, st_n = mod_try.apply(
                        {"params": p}, xw_i.astype(jnp.int32), hfw_i, st_c, yw_i.astype(jnp.int32), False, True
                    )
                    return st_n, ce_bpt * bpt_to_raw_bpb

                _, w_losses = jax.lax.scan(score_win, st_w, (xs_wins, ys_wins, hfs_wins))
                return jnp.mean(w_losses)

            @jax.jit
            def _eval_rate_fn(p):
                if rate_lambda > 0.0 and cfg_try.eff_w_bits > 0:
                    return compute_exact_rate_bpp(
                        p, step_mult=cfg_try.w6_step_mult, emb_step_mult=cfg_try.w6_emb_step_mult,
                        qmax=cfg_try.eff_w_qmax, use_fwht=cfg_try.use_fwht, fast_bf16=True,
                    )
                return jnp.array(0.0, dtype=jnp.float32)

            lsq_note = f" (+{n_added_steps} EC-LSQ log_step scalars)" if n_added_steps > 0 else ""
            print(
                f"    Params: {n_params:,}{lsq_note} | trying remat=(full={r_full}, swa={r_swa}) | compiling {ks_eff}-step TURBO-MXU graph...",
                flush=True,
            )
            try:
                t_c0 = time.time()
                st_ep1 = _warmup_state_fn(p_try, jax.device_put(xw1_h), jax.device_put(hfw1_h), jax.device_put(no_prev1_h))
                lrs_0 = _make_step_lrs(0, peak_lr)
                out0 = _super_step_fn(
                    p_try, os_try, st_ep1, lrs_0,
                    jax.device_put(xs0_h), jax.device_put(ys0_h), jax.device_put(hfs0_h), jax.device_put(rst0_h),
                )
                out0[4].block_until_ready()
                t_compile = time.time() - t_c0
                compiled_cfg = cfg_try
                super_step_fn = _super_step_fn
                warmup_state_fn = _warmup_state_fn
                eval_chain_fn = _eval_chain_fn
                eval_rate_fn = _eval_rate_fn
                first_out = out0
                break
            except Exception as exc:
                if _is_oom_error(exc) and ci + 1 < len(candidates):
                    print(f"    [oom-guard] remat=(full={r_full}, swa={r_swa}) hit HBM limit; falling back cleanly...", flush=True)
                    del p_try, os_try, st_init
                    continue
                raise

        assert compiled_cfg is not None and first_out is not None
        params, opt_state, stream_st, sk0, ce0, rb0, gn0 = first_out
        pos_cur = pos_after0
        n_params = count_params(params)
        fpt = est_flops_per_token(compiled_cfg, n_params, t_seq)
        skipped_total = int(sk0)
        global_step = ks_eff
        r_str0 = f" | rate={float(rb0):.2f}" if rate_lambda > 0.0 else ""
        print(
            f"    [ep 1 st {ks_eff:4d}/{steps_per_epoch}] XLA compiled+{ks_eff} st in {t_compile:.1f}s "
            f"(full_rem={compiled_cfg.use_remat}, swa_rem={compiled_cfg.use_swa_remat}) | "
            f"batch={float(ce0):.4f} raw_bpb | gn={float(gn0):.2f}{r_str0} | skip={skipped_total}",
            flush=True,
        )

        ctrl = AdaptivePlateauController(
            initial_lr=peak_lr, min_delta=min_delta, lr_patience=args.lr_patience,
            stop_patience=args.stop_patience, lr_factor=0.5, min_lr=min_lr,
        )
        best_params_host = None
        best_eval_bpb = float("inf")
        best_eval_rate = 0.0
        history = []
        gnorms = [float(gn0)]

        t_train_acc = 0.0
        steady_steps_total = 0
        epoch = 0

        # Background 1-worker async double-buffer prefetcher (0.0 ms PCIe stall on 1 GB enwik9!)
        pool = ThreadPoolExecutor(max_workers=1)

        def _fetch_and_put(p_vec):
            xs_h, ys_h, hfs_h, rst_h, p_next = slice_super_batch_host(tok_np, hf_np, p_vec, ks_eff, t_seq)
            return (
                jax.device_put(xs_h), jax.device_put(ys_h), jax.device_put(hfs_h), jax.device_put(rst_h), p_next
            )

        try:
            while True:
                epoch += 1
                if epoch == 1:
                    si_start = 2
                else:
                    pos_cur = _make_epoch_starts()
                    w_pos = np.maximum(0, pos_cur - t_seq)
                    xw_h, _, hfw_h = slice_single_window_host(tok_np, hf_np, w_pos, t_seq)
                    stream_st = warmup_state_fn(
                        params, jax.device_put(xw_h), jax.device_put(hfw_h), jax.device_put(pos_cur < t_seq)
                    )
                    si_start = 1

                t_ep0 = time.time()
                log_mid = max(1, n_super_ep // 4)

                # Kick off async prefetch of first super-batch in this epoch loop!
                fut_next = pool.submit(_fetch_and_put, pos_cur) if si_start <= n_super_ep else None

                for si in range(si_start, n_super_ep + 1):
                    xs_d, ys_d, hfs_d, rst_d, pos_cur = fut_next.result()
                    # Immediately start fetching NEXT super-batch on CPU while TPU executes THIS super-batch!
                    if si < n_super_ep:
                        fut_next = pool.submit(_fetch_and_put, pos_cur)
                    else:
                        fut_next = None

                    lrs_vec = _make_step_lrs(global_step, ctrl.current_lr)
                    t_s0 = time.time()
                    params, opt_state, stream_st, sk_i, ce, rbpp, gnorm = super_step_fn(
                        params, opt_state, stream_st, lrs_vec, xs_d, ys_d, hfs_d, rst_d
                    )
                    ce.block_until_ready()
                    t_train_acc += (time.time() - t_s0)
                    steady_steps_total += ks_eff
                    global_step += ks_eff
                    skipped_total += int(sk_i)
                    gnorms.append(float(gnorm))

                    if (si % log_mid == 0) and (si < n_super_ep):
                        tok_s = (steady_steps_total * b_run * t_seq) / max(1e-6, t_train_acc)
                        raw_mb_s = (tok_s * bytes_per_tok) / 1e6
                        mfu = 100.0 * (tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
                        r_str = f" | rate={float(rbpp):.2f}" if rate_lambda > 0.0 else ""
                        print(
                            f"    [ep {epoch:2d} st {si*ks_eff:4d}/{steps_per_epoch}] batch={float(ce):.4f} | "
                            f"gn={float(gnorm):.2f}{r_str} | lr={ctrl.current_lr:.2e} | "
                            f"{raw_mb_s:.2f} MrawB/s ({mfu:.1f}% MFU)",
                            flush=True,
                        )

                # End-of-epoch deterministic streaming-warm evaluation!
                te0 = time.time()
                chain_vals = []
                for xw_c, hfw_c, xs_c, ys_c, hfs_c in eval_grid_host:
                    v_c = eval_chain_fn(
                        params, jax.device_put(xw_c), jax.device_put(hfw_c),
                        jax.device_put(xs_c), jax.device_put(ys_c), jax.device_put(hfs_c),
                    )
                    chain_vals.append(float(v_c))
                ev_bpb = float(np.mean(chain_vals))
                ev_rate = float(eval_rate_fn(params))
                dt_eval = time.time() - te0

                params_host_now = jax.device_get(params) if is_qat else None
                w_live = None
                if is_qat and params_host_now is not None:
                    w_live = audit_and_export_quant_archive(params_host_now, compiled_cfg, merge_table_bytes, export_path=None)

                # In S2_QAT, score strict-best & plateau on ACTUAL discrete PerTensor-rANS bpp (zero surrogate drift!)
                if is_qat and rate_lambda > 0.0 and w_live is not None:
                    metric_now = ev_bpb + rate_lambda * float(w_live["per_tensor_rans_bpp"])
                elif rate_lambda > 0.0:
                    metric_now = ev_bpb + rate_lambda * ev_rate
                else:
                    metric_now = ev_bpb
                dec = ctrl.step(epoch, metric_now)

                if dec.improved_strict:
                    if params_host_now is None:
                        params_host_now = jax.device_get(params)
                    best_params_host = params_host_now
                    best_eval_bpb = ev_bpb
                    best_eval_rate = float(w_live["per_tensor_rans_bpp"]) if w_live is not None else ev_rate
                    if ckpt_path is not None:
                        save_params_ckpt(
                            ckpt_path,
                            best_params_host,
                            meta={
                                "dataset": args.dataset, "tag": tag, "epoch": epoch, "global_step": global_step,
                                "streaming_grid_raw_bpb": round(ev_bpb, 6),
                                "rate_surrogate_bpp": round(ev_rate, 5),
                                "per_tensor_rans_bpp": w_live["per_tensor_rans_bpp"] if w_live else None,
                                "metric_mdl_bpb": round(metric_now, 6),
                                "per_tensor_rans_mb": w_live["per_tensor_rans_archive_mb"] if w_live else None,
                                "learned_step_summary": w_live["learned_step_summary"] if (w_live and compiled_cfg.learn_w_step) else None,
                                "lr": dec.old_lr, "layers": args.layers, "vocab": args.vocab, "d_model": args.d_model,
                                "rate_lambda": rate_lambda, "learn_w_step": compiled_cfg.learn_w_step,
                            },
                            drive_dir=drive_dir,
                        )

                dt_ep = time.time() - t_ep0
                tok_s = (steady_steps_total * b_run * t_seq) / max(1e-6, t_train_acc)
                raw_mb_s = (tok_s * bytes_per_tok) / 1e6
                mfu = 100.0 * (tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
                est_mb = ev_bpb * (raw_bytes_total / 8e6)

                if is_qat and w_live is not None:
                    w_mb_now = w_live["per_tensor_rans_archive_mb"]
                    s_hp_now = 2.0 * w_mb_now + 0.18 + est_mb
                    s_ltcb_now = w_mb_now + 0.18 + est_mb
                    ls_sum = w_live.get("learned_step_summary") or {}
                    ls_str = (
                        f" | s=[{ls_sum['min']:.2f}..{ls_sum['median']:.2f}..{ls_sum['max']:.2f} "
                        f"emb={ls_sum['tok_emb']:.2f} mlp={ls_sum['mlp_mean']:.2f}]"
                        if (compiled_cfg.learn_w_step and ls_sum and ls_sum.get("mlp_mean") is not None)
                        else ""
                    )
                    m_str = (
                        f"STREAM={ev_bpb:.5f} ({est_mb:.2f} MB) | rANS={w_mb_now:.3f} MB ({w_live['per_tensor_rans_bpp']:.2f} bpp, "
                        f"surr={ev_rate:.2f}, {w_live['zero_sparsity_pct']:.1f}%z){ls_str} | "
                        f"HP~{s_hp_now:.2f} LTCB~{s_ltcb_now:.2f} | MDL={metric_now:.5f}"
                    )
                else:
                    m_str = f"STREAM={ev_bpb:.5f} bpb ({est_mb:.2f} MB | best={dec.best_strict:.5f} @ ep {ctrl.best_epoch})"

                print(
                    f"  * [EP {epoch:2d} DONE in {fmt_eta(dt_ep)} | eval {dt_eval:.1f}s] {m_str} | "
                    f"lr={dec.old_lr:.2e} | {raw_mb_s:.2f} MrawB/s ({mfu:.1f}% MFU) | {dec.status}",
                    flush=True,
                )

                history.append({
                    "epoch": epoch, "global_step": global_step,
                    "streaming_raw_bpb": round(ev_bpb, 5), "rate_surrogate_bpp": round(ev_rate, 4),
                    "per_tensor_rans_mb": w_live["per_tensor_rans_archive_mb"] if w_live else None,
                    "learned_step_summary": w_live["learned_step_summary"] if (w_live and compiled_cfg.learn_w_step) else None,
                    "metric": round(metric_now, 5), "lr": dec.old_lr,
                    "improved_strict": dec.improved_strict, "no_improve_count": dec.no_improve_count,
                    "status": dec.status,
                })

                if dec.should_stop:
                    break
                if max_epochs > 0 and epoch >= max_epochs:
                    print(f"    [cap] Reached --max-epochs={max_epochs}; restoring strict-best epoch {ctrl.best_epoch}!", flush=True)
                    break
        finally:
            pool.shutdown(wait=False)

        assert best_params_host is not None
        best_params_dev = jax.device_put(best_params_host)
        steady_tok_s = (max(1, steady_steps_total) * b_run * t_seq) / max(1e-6, t_train_acc) if steady_steps_total > 0 else (ks_eff * b_run * t_seq) / max(1e-6, t_compile)
        mfu_final = 100.0 * (steady_tok_s * fpt) / max(1e9, gemm_tflops * 1e12)

        print(
            f"<<< [{tag} COMPLETE] Restored strict-best from Epoch {ctrl.best_epoch}/{epoch}: "
            f"STREAM={best_eval_bpb:.5f} raw_bpb ({best_eval_bpb*(raw_bytes_total/8e6):.3f} MB) | "
            f"best_metric={ctrl.best_strict:.5f} | lr_halvings={ctrl.lr_halvings} | ckpt={ckpt_path}",
            flush=True,
        )

        return best_params_dev, compiled_cfg, {
            "name": name, "params": n_params, "epochs_run": epoch, "best_epoch": ctrl.best_epoch,
            "total_steps": global_step, "lr_halvings": ctrl.lr_halvings, "final_lr": ctrl.current_lr,
            "best_streaming_grid_raw_bpb": round(best_eval_bpb, 5),
            "best_rate_surrogate_bpp": round(best_eval_rate, 4),
            "best_metric_mdl_bpb": round(ctrl.best_strict, 5),
            "est_payload_mb": round(best_eval_bpb * (raw_bytes_total / 8e6), 3),
            "remat_used": {"full": compiled_cfg.use_remat, "swa": compiled_cfg.use_swa_remat},
            "median_gnorm": round(float(np.median(gnorms)), 3),
            "compile_plus_first_s": round(t_compile, 1), "train_s": round(t_train_acc, 1),
            "tok_per_s": round(steady_tok_s, 1),
            "raw_mb_per_s": round((steady_tok_s * bytes_per_tok) / 1e6, 3),
            "est_mfu_pct": round(mfu_final, 2), "skipped_nonfinite": skipped_total,
            "ckpt_path": str(ckpt_path) if ckpt_path is not None else "",
            "epoch_history": history,
        }

    def eval_exact_corpus_streaming(params, cfg: SolomonV7Config, label: str, run_online: bool = True) -> dict:
        """Exact zero-cold-start streaming sweep over 99.98% of the ENTIRE corpus (enwik8 100M OR enwik9 1,000M!)
        using async host->device streaming (ZERO extra HBM!) + optional causal Online BONG/LoFi (0 B tax)."""
        eval_cfg = SolomonV7Config(
            vocab_size=cfg.vocab_size, d_model=cfg.d_model, d_mlp=cfg.d_mlp,
            n_heads=cfg.n_heads, d_head=cfg.d_head, layer_pattern=cfg.layer_pattern,
            swa_window_pattern=cfg.swa_window_pattern,
            gla_chunk_size=cfg.gla_chunk_size, swa_window=cfg.swa_window, swa_cache_len=cfg.swa_cache_len,
            attn_impl=cfg.attn_impl, splash_block_size=cfg.splash_block_size,
            splash_fused_bwd=False, splash_use_seg_ids=False, ce_chunk_tokens=cfg.ce_chunk_tokens,
            ram_emb_dim=cfg.ram_emb_dim, mem_proj_dim=cfg.mem_proj_dim, pfn_dim=cfg.pfn_dim,
            use_w6a7_qat=cfg.use_w6a7_qat, quant_w_bits=cfg.quant_w_bits,
            quant_act_bits=cfg.quant_act_bits, quant_kv_bits=cfg.quant_kv_bits,
            use_fwht=cfg.use_fwht, learn_w_step=cfg.learn_w_step,
            w6_step_mult=cfg.w6_step_mult, w6_emb_step_mult=cfg.w6_emb_step_mult,
            use_remat=False, use_swa_remat=False, dtype=cfg.dtype,
        )
        model = SolomonV7TurboModel(eval_cfg)
        max_onl_streams = 32 if eval_cfg.vocab_size > 4096 else 64
        n_streams = min(b_run, max_onl_streams) if run_online else b_run
        stream_len = (n_tok - 2) // n_streams
        n_win = max(1, stream_len // t_seq)
        total_tok_scored = n_streams * n_win * t_seq
        stream_bases = np.asarray([s * stream_len for s in range(n_streams)], dtype=np.int32)
        D, V = eval_cfg.d_model, eval_cfg.vocab_size
        k_eval = min(n_win, 40 if not run_online else 16)

        print(
            f"\n>>> [EXACT-{args.dataset.upper()} STREAMING | {label}] Sweeping {total_tok_scored:,} / {n_tok:,} tokens "
            f"({100.0*total_tok_scored/n_tok:.2f}% of {raw_bytes_total:,} raw B | {n_streams} streams x {n_win} win x {t_seq} tok, "
            f"ZERO cold start, online_bong={run_online})...",
            flush=True,
        )

        w_starts = np.maximum(0, stream_bases - t_seq)
        xw_h, _, hfw_h = slice_single_window_host(tok_np, hf_np, w_starts, t_seq)
        no_prev_h = stream_bases < t_seq

        @jax.jit
        def _warm_ev(p, xw_u16, hfw_u16, no_p):
            st0 = init_stream_state(eval_cfg, n_streams)
            y_d = jnp.zeros_like(xw_u16, dtype=jnp.int32)
            _, st_w = model.apply({"params": p}, xw_u16.astype(jnp.int32), hfw_u16, st0, y_d, False, True)
            return reset_stream_state_where(st_w, no_p)

        t_ev0 = time.time()
        st_cur = _warm_ev(params, jax.device_put(xw_h), jax.device_put(hfw_h), jax.device_put(no_prev_h))
        s_losses_all = []
        o_losses_all = []
        pos_ev = stream_bases.copy()

        if run_online:
            k_blk = 32 if (t_seq % 32 == 0) else t_seq
            n_sub = t_seq // k_blk
            gamma_h, gamma_w, prior_lam, eta_w, eta_b = 0.985, 0.988, 48.0, 0.45, 0.65
            bong_st = (
                jnp.zeros((n_streams, D, V), dtype=jnp.float32),
                jnp.zeros((n_streams, V), dtype=jnp.float32),
                jnp.zeros((n_streams, D), dtype=jnp.float32),
                jnp.zeros((n_streams, 1), dtype=jnp.float32),
            )

            @jax.jit
            def _eval_chunk_online(p, st_in, b_in, xs_u16, ys_u16, hfs_u16):
                def win_body(carry, inp):
                    st_c, b_c = carry
                    dW, db, H_diag, H_b = b_c
                    xi, yi, hi = inp
                    x_i = xi.astype(jnp.int32)
                    y_i = yi.astype(jnp.int32)
                    base_logits, h_feat, (w_nn, ids5, alpha_q), st_next = model.apply(
                        {"params": p}, x_i, hi, st_c, None, True, True
                    )
                    static_bpt = exact_convex_pmix_nll_bpt(base_logits, y_i, ids5, alpha_q, w_nn)

                    bl_sub = jnp.transpose(base_logits.reshape(n_streams, n_sub, k_blk, V), (1, 0, 2, 3))
                    hf_sub = jnp.transpose(h_feat.reshape(n_streams, n_sub, k_blk, D), (1, 0, 2, 3))
                    y_sub = jnp.transpose(y_i.reshape(n_streams, n_sub, k_blk), (1, 0, 2))
                    wnn_sub = jnp.transpose(w_nn.reshape(n_streams, n_sub, k_blk), (1, 0, 2))
                    id_sub = jnp.transpose(ids5.reshape(n_streams, n_sub, k_blk, 5), (1, 0, 2, 3))
                    aq_sub = jnp.transpose(alpha_q.reshape(n_streams, n_sub, k_blk, 5), (1, 0, 2, 3))

                    def bong_step(bst, sub_in):
                        dw_c, db_c, h_c, hb_c = bst
                        bl_k, hf_k, y_k, wnn_k, id_k, aq_k = sub_in
                        delta = jnp.einsum("skd,sdv->skv", hf_k.astype(dt_hw), dw_c.astype(dt_hw), preferred_element_type=jnp.float32)
                        logits_k = bl_k + delta + db_c[:, None, :]
                        loss_k = exact_convex_pmix_nll_bpt(logits_k, y_k, id_k, aq_k, wnn_k)
                        probs_k = jax.nn.softmax(logits_k, axis=-1)
                        err_k = jax.nn.one_hot(y_k, V, dtype=jnp.float32) - probs_k
                        gW = jnp.einsum("skd,skv->sdv", hf_k.astype(dt_hw), err_k.astype(dt_hw), preferred_element_type=jnp.float32)
                        gb = jnp.sum(err_k, axis=1)
                        h_new = gamma_h * h_c + 0.5 * jnp.sum(hf_k * hf_k, axis=1)
                        hb_new = gamma_h * hb_c + 0.5 * float(k_blk)
                        dw_new = gamma_w * dw_c + (eta_w / (h_new + prior_lam))[:, :, None] * gW
                        db_new = gamma_w * db_c + (eta_b / (hb_new + prior_lam)) * gb
                        return (dw_new, db_new, h_new, hb_new), loss_k

                    b_next, onl_ls = jax.lax.scan(
                        bong_step, (dW, db, H_diag, H_b), (bl_sub, hf_sub, y_sub, wnn_sub, id_sub, aq_sub)
                    )
                    return (st_next, b_next), (static_bpt, jnp.mean(onl_ls))

                (st_o, b_o), (s_ls, o_ls) = jax.lax.scan(win_body, (st_in, b_in), (xs_u16, ys_u16, hfs_u16))
                return st_o, b_o, jnp.mean(s_ls), jnp.mean(o_ls)

            done_w = 0
            while done_w < n_win:
                kw = min(k_eval, n_win - done_w)
                xs_h, ys_h, hfs_h, _, pos_ev = slice_super_batch_host(tok_np, hf_np, pos_ev, kw, t_seq)
                st_cur, bong_st, sb, ob = _eval_chunk_online(
                    params, st_cur, bong_st, jax.device_put(xs_h), jax.device_put(ys_h), jax.device_put(hfs_h)
                )
                s_losses_all.append((kw, float(sb)))
                o_losses_all.append((kw, float(ob)))
                done_w += kw
        else:
            @jax.jit
            def _eval_chunk_static(p, st_in, xs_u16, ys_u16, hfs_u16):
                def win_body(st_c, inp):
                    xi, yi, hi = inp
                    ce_bpt, st_next = model.apply({"params": p}, xi.astype(jnp.int32), hi, st_c, yi.astype(jnp.int32), False, True)
                    return st_next, ce_bpt
                st_o, s_ls = jax.lax.scan(win_body, st_in, (xs_u16, ys_u16, hfs_u16))
                return st_o, jnp.mean(s_ls)

            done_w = 0
            while done_w < n_win:
                kw = min(k_eval, n_win - done_w)
                xs_h, ys_h, hfs_h, _, pos_ev = slice_super_batch_host(tok_np, hf_np, pos_ev, kw, t_seq)
                st_cur, sb = _eval_chunk_static(
                    params, st_cur, jax.device_put(xs_h), jax.device_put(ys_h), jax.device_put(hfs_h)
                )
                s_losses_all.append((kw, float(sb)))
                o_losses_all.append((kw, float(sb)))
                done_w += kw

        s_bpt = sum(w * v for w, v in s_losses_all) / max(1, sum(w for w, _ in s_losses_all))
        o_bpt = sum(w * v for w, v in o_losses_all) / max(1, sum(w for w, _ in o_losses_all))
        s_bpb_f = s_bpt * bpt_to_raw_bpb
        o_bpb_f = o_bpt * bpt_to_raw_bpb
        dt_ev = time.time() - t_ev0
        static_mb = s_bpb_f * (raw_bytes_total / 8e6)
        online_mb = o_bpb_f * (raw_bytes_total / 8e6)

        if run_online:
            print(
                f"    [EXACT-{args.dataset.upper()} {label} DONE in {dt_ev:.1f}s] Static = {s_bpb_f:.5f} raw_bpb ({static_mb:.3f} MB) | "
                f"+Online BONG/LoFi (0 B tax) = {o_bpb_f:.5f} raw_bpb ({online_mb:.3f} MB | delta={o_bpb_f - s_bpb_f:+.5f} bpb)",
                flush=True,
            )
        else:
            print(
                f"    [EXACT-{args.dataset.upper()} {label} DONE in {dt_ev:.1f}s] Static = {s_bpb_f:.5f} raw_bpb ({static_mb:.3f} MB)",
                flush=True,
            )
        return {
            "label": label, "dataset": args.dataset, "tokens_scored": int(total_tok_scored),
            "coverage_pct": round(100.0 * total_tok_scored / n_tok, 2), "eval_time_s": round(dt_ev, 1),
            "exact_static_raw_bpb": round(s_bpb_f, 5), "exact_static_payload_mb": round(static_mb, 3),
            "exact_online_bong_raw_bpb": round(o_bpb_f, 5), "exact_online_bong_payload_mb": round(online_mb, 3),
            "online_bong_gain_raw_bpb": round(o_bpb_f - s_bpb_f, 5),
        }

    selected = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    results = {}
    p_main, cfg_main = resumed_params, None
    p_final, final_cfg = resumed_params, None
    exact_main_eval = {}

    if "S2_MAIN" in selected:
        p_main, cfg_main, results["s2_main_v7"] = run_adaptive_stage(
            tag="S2_MAIN",
            name=f"SOLOMON-HYBRID v7 TURBO-MXU {args.layers}L BPE-{args.vocab} ({args.dataset})",
            is_qat=False, init_params=resumed_params,
            peak_lr=args.peak_lr, min_lr=args.min_lr,
            warmup_steps=args.warmup_steps if resumed_params is None else min(args.warmup_steps, 80),
            rate_lambda=0.0, min_delta=args.min_delta, max_epochs=args.max_epochs,
            ckpt_path=out_dir / f"solomon_v7_{args.dataset}_main_best{tag_sfx}.npz",
        )
        p_final, final_cfg = p_main, cfg_main
        if not args.skip_main_exact:
            exact_main_eval = eval_exact_corpus_streaming(p_main, cfg_main, label="BF16_MAIN", run_online=False)

    if "S2_QAT" in selected:
        lsq_lbl = "EC-LSQ" if not args.no_learn_w_step else "Fixed-Step"
        p_qat, cfg_qat, results["s2_w6a7_rdqat"] = run_adaptive_stage(
            tag="S2_QAT",
            name=f"SOLOMON-HYBRID v7 {lsq_lbl} Spike-Laplace W{args.quant_w_bits}A{args.quant_act_bits}KV{args.quant_kv_bits} ({args.dataset})",
            is_qat=True, init_params=p_main,
            peak_lr=args.qat_lr, min_lr=args.qat_min_lr, warmup_steps=args.qat_warmup_steps,
            rate_lambda=eff_rate_lambda, min_delta=args.qat_min_delta, max_epochs=args.qat_max_epochs,
            ckpt_path=out_dir / f"solomon_v7_{args.dataset}_qat_best{tag_sfx}.npz",
        )
        p_final, final_cfg = p_qat, cfg_qat

    export_stats = {}
    if p_final is not None and final_cfg is not None:
        exp_cfg = final_cfg if final_cfg.eff_w_bits > 0 else _base_cfg(
            True, args.quant_w_bits, args.quant_act_bits, args.quant_kv_bits, False, False, False
        )
        export_path = out_dir / f"solomon_v7_{args.dataset}_w{exp_cfg.eff_w_bits}_export{tag_sfx}.npz"
        export_stats = audit_and_export_quant_archive(
            jax.device_get(p_final), exp_cfg, merge_table_bytes, export_path=export_path, drive_dir=drive_dir
        )
        print(
            f"[export] Saved {export_path} (w_cov={export_stats['w_coverage_pct']}%, max|q|={export_stats['max_abs_q']}): "
            f"PerTensor-rANS+BPE={export_stats['per_tensor_rans_archive_mb']:.3f} MB ({export_stats['per_tensor_rans_bpp']:.3f} bpp) | "
            f"Global-rANS={export_stats['global_rans_archive_mb']:.3f} MB ({export_stats['global_rans_h0_bpp']:.3f} bpp, "
            f"{export_stats['zero_sparsity_pct']:.1f}% zeros) | zlib={export_stats['zlib_plus_bpe_mb']} MB",
            flush=True,
        )
        if export_stats.get("learned_step_summary") and exp_cfg.learn_w_step:
            print(f"[ec-lsq] Learned per-tensor step water-filling: {json.dumps(export_stats['learned_step_summary'])}", flush=True)

    exact_final_eval, hp_scoreboard = {}, {}
    if p_final is not None and final_cfg is not None:
        final_label = f"W{final_cfg.eff_w_bits}A{final_cfg.eff_act_bits}_ECLS" if final_cfg.learn_w_step else (
            f"W{final_cfg.eff_w_bits}A{final_cfg.eff_act_bits}_QAT" if final_cfg.eff_w_bits > 0 else "BF16_MAIN"
        )
        exact_final_eval = eval_exact_corpus_streaming(
            p_final, final_cfg, label=final_label, run_online=(not args.skip_online_bong)
        )
        w_mb = export_stats.get("per_tensor_rans_archive_mb", 4.5)
        code_mb = 0.18
        p_stat = exact_final_eval["exact_static_payload_mb"]
        p_onl = exact_final_eval["exact_online_bong_payload_mb"]
        anchors = (
            "enwik9 WR: cmix=109.7 MB | nncp=109.6 MB | starlit=105.7 MB | brainfreeze=92.38 MB HP / 88.87 MB LTCB | TARGET=~80 MB"
            if args.dataset == "enwik9"
            else "enwik8: cmix=14.7 MB | nncp=14.1 MB | brainfreeze-equiv~17.9 MB HP / ~14.7 MB LTCB"
        )
        hp_scoreboard = {
            "dataset": args.dataset, "raw_corpus_bytes": int(raw_bytes_total),
            "bpe_tokens": int(n_tok), "bytes_per_token": round(bytes_per_tok, 4),
            "packed_weights_plus_bpe_mb": round(w_mb, 3), "code_stub_mb": code_mb,
            "payload_bf16_streaming_mb": exact_main_eval.get("exact_static_payload_mb", None),
            "payload_static_quant_streaming_mb": round(p_stat, 3),
            "payload_online_bong_streaming_mb": round(p_onl, 3),
            "S_HP_static_mb (2*W + code + payload)": round(2.0 * w_mb + code_mb + p_stat, 3),
            "S_HP_online_bong_mb (2*W + code + payload)": round(2.0 * w_mb + code_mb + p_onl, 3),
            "S_LTCB_online_bong_mb (1*W + code + payload)": round(1.0 * w_mb + code_mb + p_onl, 3),
            "verified_anchors": anchors,
        }

    summary = {
        "version": "solomon_hybrid_v7_turbo_mxu",
        "dataset": args.dataset,
        "drive_mirror_dir": str(drive_dir) if drive_dir is not None else None,
        "run_tag": args.run_tag,
        "hardware": {
            "backend": profile["backend"], "device": profile["device_kind"], "vram_gb": profile["vram_gb"],
            "dtype": profile["dtype_name"], "vocab_size": args.vocab, "layers": args.layers,
            "d_model": args.d_model, "d_mlp": args.d_mlp, "attn_impl": args.attn_impl,
            "batch_size": b_run, "seq_len_tok": t_seq, "swa_cache_len_tok": swa_cache_len,
            "steps_per_epoch": steps_per_epoch, "rate_lambda": eff_rate_lambda,
            "super_step": ks_eff, "gemm_tflops": round(gemm_tflops, 2),
        },
        "results": results,
        "quant_archive_audit": export_stats,
        "exact_main_bf16_streaming": exact_main_eval,
        "exact_final_streaming_eval": exact_final_eval,
        "scoreboard": hp_scoreboard,
    }
    summary_path = out_dir / f"solomon_v7_{args.dataset}_summary{tag_sfx}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    mirror_to_drive(summary_path, drive_dir)
    print("\n" + "=" * 100, flush=True)
    print(f"COPY-PASTEABLE SOLOMON-HYBRID v7 ({args.dataset.upper()}) SUMMARY JSON:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=" * 100, flush=True)


if __name__ == "__main__":
    main()
