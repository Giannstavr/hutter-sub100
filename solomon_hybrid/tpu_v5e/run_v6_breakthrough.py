#!/usr/bin/env python3
"""
SOLOMON-HYBRID v6.3 ("Zero-Cold-Start Streaming + Entropy-Constrained LSQ (EC-LSQ) + Persistent Drive Sync")
Full-100M enwik8 Breakthrough Runner (GPU T4/L4/A100/H100 & TPU v5e-1/v6e-1).

Quick Start on Google Colab (resumes directly from saved Drive float model — ZERO float retraining!):
  # 1. enwik8 HP/LTCB Push (EC-LSQ W6A7, lam=0.28, init step=0.24 -> solves Shannon water-filling over all 61 matrices!):
  !git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v6_breakthrough.py \
      --only S2_QAT --resume-ckpt /content/drive/MyDrive/solomon_hybrid_v61_ckpts/solomon_v61_main_best.npz \
      --w6-step-mult 0.24 --rate-lambda 0.28 --run-tag ecls_lam028

  # 2. enwik9-Calibrated Low-Distortion Anchor (EC-LSQ W6A7, lam=0.08, init step=0.20):
  !python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v6_breakthrough.py \
      --only S2_QAT --resume-ckpt /content/drive/MyDrive/solomon_hybrid_v61_ckpts/solomon_v61_main_best.npz \
      --w6-step-mult 0.20 --rate-lambda 0.08 --run-tag ecls_enwik9_lam008

v6.3 Upgrades over v6.2 (Built directly from live 13-mode --quant-audit on the 10.17 MB TPU v5e-1 float model!):
  1. Entropy-Constrained LSQ (EC-LSQ, enabled by default in S2_QAT):
     Every quantized 2D matrix (all 61 matrices: tied tok_emb/lm_head, ram_emb, mem_proj, SWA, GLA, Engram, MLP, PFN)
     learns its own differentiable per-tensor `log_step` (zero weight decay, 0 B archive tax since baked into per-column
     FP16 scales!), jointly driven by exact Esser et al. LSQ CE gradient (+2*Delta_D_l) and smooth Charbonnier rate
     gradient (-lam*N_l/N_tot*c_l/ln2) -> automatically solves Shannon reverse water-filling across the entire network!
  2. Seamless Float-to-EC-LSQ Checkpoint Resume (`merge_init_params_with_template`):
     Loads any saved float checkpoint (e.g. solomon_v61_main_best.npz) directly into EC-LSQ S2_QAT (initializing the 61
     `log_step` scalars cleanly), or resumes any EC-LSQ checkpoint with its learned steps intact!
  3. 100% Forward/Rate/Export Parity (including `mem_proj`) + Live Learned Step Diagnostics every QAT epoch!
"""
from __future__ import annotations

import argparse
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
    """Infinite-epoch ReduceLROnPlateau + Early Stopping with guaranteed minimal-win capture.

    Exact behavior on every epoch:
      1. ALWAYS capture ANY strict improvement (`metric < best_strict`) as the new best model,
         even when `patience_anchor - metric < min_delta` (sub-threshold improvement counted as a
         no-improvement epoch, including on the LR-halving epoch or the final stopping epoch!).
      2. A significant improvement (`patience_anchor - metric >= min_delta`, or first epoch) resets
         `patience_anchor = metric`, `no_improve_count = 0`, and `lr_stale_count = 0`.
      3. Otherwise increment `no_improve_count` and `lr_stale_count`:
         - If `no_improve_count >= stop_patience` (default 4): trigger early stop.
         - Else if `lr_stale_count >= lr_patience` (default 2): halve LR (clamped to `min_lr`)
           and reset `lr_stale_count = 0`.
    """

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
    """Auto-detect mounted Google Drive in Colab (or use explicit path) for persistent backups."""
    arg = (drive_arg or "").strip()
    if not arg or arg.lower() == "none":
        return None
    if arg.lower() == "auto":
        mydrive = Path("/content/drive/MyDrive")
        if not mydrive.exists():
            return None
        existing = mydrive / "solomon_hybrid_v61_ckpts"
        target = existing if existing.exists() else (mydrive / "solomon_hybrid_ckpts")
        target.mkdir(parents=True, exist_ok=True)
        return target
    target = Path(arg)
    target.mkdir(parents=True, exist_ok=True)
    return target


def mirror_to_drive(local_path: Path, drive_dir: Optional[Path]) -> None:
    """Copy a saved artifact to Google Drive safely (never crashes training on transient FUSE errors)."""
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


def prepare_v6_data(repo_root: Path, data_dir: Path) -> tuple[Path, Path, Path, int]:
    """Download enwik8, run TF-IDF MiniPhy + 2-Wave ONION, lossless BPE-4096, and Token BAYES-RAM."""
    data_dir.mkdir(parents=True, exist_ok=True)
    enwik8_path = data_dir / "enwik8"
    if not enwik8_path.exists():
        zip_path = data_dir / "enwik8.zip"
        print("[data] Downloading enwik8.zip (36 MB)...", flush=True)
        urllib.request.urlretrieve("https://mattmahoney.net/dc/enwik8.zip", zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
    raw_bytes = enwik8_path.stat().st_size
    sha = hashlib.sha256(enwik8_path.read_bytes()).hexdigest()
    print(f"[data] enwik8 verified: {raw_bytes:,} B | SHA-256={sha[:16]}...", flush=True)

    onion_path = data_dir / "enwik8_onion_tfidf.bin"
    if not onion_path.exists():
        src_orig = (repo_root / "s1_enwik8" / "s1c_miniphy_v2_tfidf.cpp").read_text()
        src_patched = src_orig.replace("/home/antigravity/solomon_hybrid/data/", str(data_dir.resolve()) + "/")
        tmp_cpp = data_dir / "miniphy_onion_build.cpp"
        tmp_bin = data_dir / "miniphy_onion_bin"
        tmp_cpp.write_text(src_patched)
        print("[data] Compiling & running Rare-Token TF-IDF MiniPhy + 2-Wave ONION...", flush=True)
        subprocess.run(["g++", "-O3", "-std=c++20", str(tmp_cpp), "-o", str(tmp_bin)], check=True)
        subprocess.run([str(tmp_bin)], check=True)
    else:
        print(f"[data] Using cached {onion_path}", flush=True)

    tok_path = data_dir / "enwik8_bpe4096.u16"
    merges_path = data_dir / "enwik8_bpe4096.merges"
    if not tok_path.exists() or not merges_path.exists():
        bpe_cpp = repo_root / "tpu_v5e" / "bpe_codec_v6.cpp"
        bpe_bin = data_dir / "bpe_codec_v6_bin"
        print("[data] Compiling & running lossless Bitter-Lesson BPE-4096 (~6-9s, verifies 100% BIT-EXACT)...", flush=True)
        subprocess.run(["g++", "-O3", "-std=c++20", str(bpe_cpp), "-o", str(bpe_bin)], check=True)
        subprocess.run([str(bpe_bin), str(onion_path), str(tok_path), str(merges_path)], check=True)
    else:
        n_tok_c = tok_path.stat().st_size // 2
        print(f"[data] Using cached {tok_path} ({n_tok_c:,} tokens, r={raw_bytes/n_tok_c:.3f} B/tok)", flush=True)

    n_tok = tok_path.stat().st_size // 2
    hpyp_path = data_dir / "hpyp_tok_v6.u16"
    if not hpyp_path.exists() or hpyp_path.stat().st_size != n_tok * 32:
        hpyp_cpp = repo_root / "tpu_v5e" / "extract_hpyp_tok_v6.cpp"
        hpyp_bin = data_dir / "extract_hpyp_tok_v6_bin"
        print(f"[data] Compiling & extracting {n_tok:,} causal v6 Token BAYES-RAM rows (~25-40s once, cached)...", flush=True)
        subprocess.run(["g++", "-O3", "-std=c++20", str(hpyp_cpp), "-o", str(hpyp_bin)], check=True)
        subprocess.run([str(hpyp_bin), str(tok_path), str(hpyp_path), str(raw_bytes)], check=True)
    else:
        print(f"[data] Using cached {hpyp_path} ({hpyp_path.stat().st_size / 1e6:.1f} MB u16)", flush=True)

    return tok_path, hpyp_path, merges_path, raw_bytes


def fmt_eta(sec: float) -> str:
    sec = max(0.0, sec)
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def est_flops_per_token(
    n_params: int,
    t_seq: int,
    swa_cache_len: int,
    use_remat: bool,
    use_swa_remat: bool = False,
    gla_chunk: int = 128,
) -> float:
    """Honest forward+backward FLOP/token estimate for 8-layer streaming (5 SWA + 3 GLA-SSD, D=384) v6.2 model."""
    mult = 8.0 if use_remat else 6.0
    attn_mult = 4.0 if (use_remat or use_swa_remat) else 3.0
    gla_mult = 4.0 if use_remat else 3.0
    dense_flops = n_params * mult
    kv_len = t_seq + swa_cache_len
    swa_flops = 5.0 * attn_mult * 2.0 * kv_len * 384.0
    gla_flops = 3.0 * gla_mult * (4.0 * gla_chunk * 384.0 + 4.0 * 6.0 * 64.0 * 64.0)
    return dense_flops + swa_flops + gla_flops


def save_params_ckpt(path: Path, params_host: Any, meta: dict, drive_dir: Optional[Path] = None) -> None:
    """Fast uncompressed FP32 .npz checkpoint (~0.15s for 15.88M params) + JSON metadata + Drive mirror."""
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


def _is_log_step_key(key: str) -> bool:
    leaf = key.rsplit("/", 1)[-1]
    return leaf.endswith("log_step")


def merge_init_params_with_template(src_params: Any, template_params: Any) -> tuple[Any, int]:
    """Merge pretrained `src_params` into `template_params` with strict weight verification.
    Allows seamless float-ckpt -> EC-LSQ QAT (initializes missing `*log_step` leaves from template)
    AND EC-LSQ ckpt -> fixed-step / float eval (drops `*log_step` leaves cleanly), while strictly
    asserting every real weight tensor key & shape matches!"""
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
    """Load FP32 .npz checkpoint into exact JAX pytree matching `template_params`."""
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
    """Exact discrete PerTensor-rANS + Global-rANS + optional compressed .npz export matching cfg bitwidth/FWHT/EC-LSQ."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from solomon_v6_model import count_params, fwht64_last_axis, lookup_tensor_step, w6_active_sigma_scale

    w_bits = cfg.eff_w_bits
    if w_bits <= 0:
        n_p = count_params(params_any)
        raw_fp16_mb = (n_p * 2 + merge_table_bytes) / 1e6
        return {
            "w_bits": 0,
            "w_weights": 0,
            "w_coverage_pct": 0.0,
            "bpe_merge_table_bytes": int(merge_table_bytes),
            "zero_sparsity_pct": 0.0,
            "max_abs_q": 0,
            "global_rans_h0_bpp": 16.0,
            "global_rans_archive_mb": round(raw_fp16_mb, 3),
            "per_tensor_rans_bpp": 16.0,
            "per_tensor_rans_archive_mb": round(raw_fp16_mb, 3),
            "zlib_plus_bpe_mb": None,
            "learned_step_summary": None,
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
            # 0 B archive overhead: learned per-tensor step is already baked into per-column FP16 `scale`!
            continue
        arr = np.asarray(val, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 64 and arr.shape[1] >= 64:
            sm = float(lookup_tensor_step(params_any, path, default_step=cfg.w6_step_mult, emb_step=cfg.eff_emb_step_mult))
            step_by_name[name] = sm
            if cfg.use_fwht and (arr.shape[0] % 64 == 0):
                arr = np.asarray(fwht64_last_axis(jnp.array(arr.T)).T, dtype=np.float32)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="SOLOMON-HYBRID v6.3 Streaming Plateau + EC-LSQ + Quant-Audit + Drive Sync Runner")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for enwik8 & cached BPE/BAYES-RAM")
    parser.add_argument("--drive-dir", type=str, default="auto", help="Google Drive mirror dir ('auto' detects /content/drive/MyDrive, 'none' disables)")
    parser.add_argument("--run-tag", type=str, default="", help="Optional suffix for QAT checkpoints/exports so runs never overwrite each other")
    parser.add_argument("--max-epochs", type=int, default=0, help="Max epochs for S2_MAIN (0 = INFINITE, early-stop only!)")
    parser.add_argument("--qat-max-epochs", type=int, default=0, help="Max epochs for S2_QAT (0 = INFINITE, early-stop only!)")
    parser.add_argument("--steps-per-epoch", type=int, default=0, help="Override steps per epoch (0 = exact 1.0 full epoch)")
    parser.add_argument("--lr-patience", type=int, default=2, help="No-improvement epochs before halving LR (default: 2)")
    parser.add_argument("--stop-patience", type=int, default=4, help="No-improvement epochs before early stopping (default: 4)")
    parser.add_argument("--min-delta", type=float, default=0.0015, help="Significant improvement threshold in raw_bpb for S2_MAIN")
    parser.add_argument("--qat-min-delta", type=float, default=0.0010, help="Significant improvement threshold in MDL bpb for S2_QAT")
    parser.add_argument("--min-lr", type=float, default=1.5e-5, help="Minimum LR floor for S2_MAIN halving")
    parser.add_argument("--qat-min-lr", type=float, default=1.0e-5, help="Minimum LR floor for S2_QAT halving")
    parser.add_argument("--warmup-steps", type=int, default=240, help="Linear warmup steps on Epoch 1 of S2_MAIN")
    parser.add_argument("--qat-warmup-steps", type=int, default=120, help="Linear warmup steps on Epoch 1 of S2_QAT")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size (0 = auto [64 on v5e-1])")
    parser.add_argument("--seq-len", type=int, default=0, help="Override BPE token seq len (0 = auto [512 tok ~ 1.48 KB])")
    parser.add_argument("--swa-cache-len", type=int, default=0, help="Carried SWA KV cache len (0 = exact match to seq-len)")
    parser.add_argument("--gla-chunk", type=int, default=0, help="GLA-SSD chunk size (0 = auto [128])")
    parser.add_argument("--super-step", type=int, default=0, help="Fused on-device scan steps per host log (0 = auto [40])")
    parser.add_argument("--remat", type=str, default="auto", choices=["auto", "false", "swa", "full"], help="Remat policy (auto has OOM fallback)")
    parser.add_argument("--peak-lr", type=float, default=1.5e-3, help="Initial peak LR for S2_MAIN")
    parser.add_argument("--qat-lr", type=float, default=6.0e-4, help="Initial peak LR for S2_QAT")
    parser.add_argument("--rate-lambda", type=float, default=0.28, help="Smooth Charbonnier RD-QAT entropy weight (0.0=distortion only, 0.08=enwik9, 0.28=enwik8 HP)")
    parser.add_argument("--quant-w-bits", type=int, default=6, choices=[0, 6, 8], help="Weight bitwidth for S2_QAT (6=W6 [-31,31], 8=W8 [-127,127])")
    parser.add_argument("--quant-act-bits", type=int, default=7, choices=[0, 7, 8], help="Activation bitwidth for S2_QAT (0=BF16, 7=A7, 8=A8)")
    parser.add_argument("--quant-kv-bits", type=int, default=7, choices=[0, 7, 8], help="SWA KV cache bitwidth for S2_QAT (0=BF16, 7=A7, 8=A8)")
    parser.add_argument("--no-fwht", action="store_true", help="Disable B=64 FWHT rotation during S2_QAT (for ablations)")
    parser.add_argument("--no-learn-w-step", action="store_true", help="Disable Entropy-Constrained LSQ per-tensor learnable log_step (revert to fixed step)")
    parser.add_argument("--w6-step-mult", type=float, default=0.24, help="Initial active-sigma step multiplier (EC-LSQ adapts every matrix automatically from here!)")
    parser.add_argument("--w6-emb-step-mult", type=float, default=0.0, help="Optional finer init step for tied tok_emb/lm_head & ram_emb (0=same)")
    parser.add_argument("--eval-chains", type=int, default=0, help="Deterministic streaming-warm eval chains (0 = auto [16x3=4.54 MB])")
    parser.add_argument("--eval-chain-len", type=int, default=3, help="Scored streaming windows per eval chain after 1 warmup window")
    parser.add_argument("--only", type=str, default="S2_MAIN,S2_QAT", help="Comma-separated stages: S2_MAIN,S2_QAT")
    parser.add_argument("--resume-ckpt", type=str, default="", help="Path to FP32 .npz checkpoint (float or EC-LSQ, e.g. Drive solomon_v61_main_best.npz)")
    parser.add_argument("--quant-audit", action="store_true", help="Run 45s zero-shot quantization breakdown on --resume-ckpt (NO retraining!)")
    parser.add_argument("--skip-main-exact", action="store_true", help="Skip BF16 Exact-100M streaming audit right after S2_MAIN")
    parser.add_argument("--skip-online-bong", action="store_true", help="Skip 1-pass causal online BONG/LoFi evaluation")
    parser.add_argument("--bench-only", action="store_true", help="Run v6.3 Streaming EC-LSQ TPU/GPU Roofline & HBM OOM-safety sweep")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run fast synthetic smoke test without enwik8")
    parser.add_argument("--out-dir", type=str, default=".", help="Local directory for checkpoints, summary JSON & W6 export")
    args = parser.parse_args()

    ensure_flax_optax_compat()

    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    sys.path.insert(0, str(script_dir))

    import numpy as np
    import jax
    import jax.numpy as jnp
    import flax
    import optax
    from solomon_v6_model import (
        SolomonV6Config,
        SolomonV6Model,
        compute_w6_rate_bpp,
        count_params,
        detect_runtime_profile,
        init_stream_state,
        reset_stream_state_where,
    )

    profile = detect_runtime_profile()
    drive_dir = resolve_drive_dir(args.drive_dir)
    tag_sfx = f"_{args.run_tag.strip()}" if args.run_tag.strip() else ""
    b_run = args.batch_size if args.batch_size > 0 else int(profile["batch_size"])
    t_seq = args.seq_len if args.seq_len > 0 else int(profile["seq_len"])
    swa_cache_len = args.swa_cache_len if args.swa_cache_len > 0 else t_seq
    gla_chunk = args.gla_chunk if args.gla_chunk > 0 else min(t_seq, int(profile["gla_chunk_size"]))
    k_super = args.super_step if args.super_step > 0 else int(profile["super_step"])
    loss_scale = float(profile["loss_scale"])
    dt_hw = profile["dtype"]

    if args.synthetic_smoke:
        eval_chains = args.eval_chains if args.eval_chains > 0 else 2
        eval_chain_len = min(args.eval_chain_len, 2)
    else:
        eval_chains = args.eval_chains if args.eval_chains > 0 else (16 if profile["backend"] != "cpu" else 2)
        eval_chain_len = args.eval_chain_len

    max_ep_str = "INF (early-stop)" if args.max_epochs <= 0 else str(args.max_epochs)
    qat_ep_str = "INF (early-stop)" if args.qat_max_epochs <= 0 else str(args.qat_max_epochs)

    print("=" * 96, flush=True)
    print(f"SOLOMON-HYBRID v6.3 (STREAMING + EC-LSQ + DRIVE SYNC) | JAX {jax.__version__} | Flax {flax.__version__} | Optax {optax.__version__}", flush=True)
    print(
        f"Hardware: {profile['backend'].upper()} ({profile['device_kind']}, {profile['vram_gb']} GB) | "
        f"V=4096 | B={b_run}, T={t_seq}, W_kv={swa_cache_len}, GLA_C={gla_chunk} | {profile['dtype_name']} | super={k_super}",
        flush=True,
    )
    print(
        f"Schedule: MAIN={max_ep_str}, QAT={qat_ep_str} | pat={args.lr_patience}/{args.stop_patience} | "
        f"QAT=W{args.quant_w_bits}A{args.quant_act_bits}KV{args.quant_kv_bits} ec_lsq={not args.no_learn_w_step} "
        f"init_step={args.w6_step_mult:g} (emb={args.w6_emb_step_mult or args.w6_step_mult:g}) lam={args.rate_lambda:g} fwht={not args.no_fwht}",
        flush=True,
    )
    if drive_dir is not None:
        print(f"[drive] Persistent Google Drive mirror ACTIVE -> {drive_dir}", flush=True)
    else:
        print("[drive] Google Drive mirror inactive (mount /content/drive/MyDrive or pass --drive-dir <path>)", flush=True)
    print("=" * 96, flush=True)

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

    merges_path = None
    if args.synthetic_smoke or args.bench_only:
        min_tok = 8_192 if (args.synthetic_smoke and profile["backend"] == "cpu") else 262_144
        n_tok = max(min_tok, b_run * t_seq * 8)
        raw_bytes_total = int(n_tok * 2.884)
        merge_table_bytes = 11_522
        rng_syn = np.random.default_rng(7)
        tok_np = rng_syn.integers(0, 4096, size=n_tok, dtype=np.uint16)
        hf_np = rng_syn.integers(0, 4096, size=(n_tok, 16), dtype=np.uint16)
        print(f"[data] Using compact synthetic BPE-4096 buffer ({n_tok:,} tok = {raw_bytes_total:,} sim raw B).", flush=True)
    else:
        tok_path, hpyp_path, merges_path, raw_bytes_total = prepare_v6_data(repo_root, Path(args.data_dir))
        merge_table_bytes = merges_path.stat().st_size
        mirror_to_drive(merges_path, drive_dir)
        tok_np = np.fromfile(tok_path, dtype=np.uint16)
        n_tok = len(tok_np)
        hf_np = np.fromfile(hpyp_path, dtype=np.uint16, count=n_tok * 16).reshape(n_tok, 16)

    bytes_per_tok = float(raw_bytes_total) / float(n_tok)
    bpt_to_raw_bpb = float(n_tok) / float(raw_bytes_total)

    # Load ENTIRE 100M-equivalent BPE token stream + Token BAYES-RAM ONCE into TPU/GPU HBM (~1.18 GB!)
    t_hbm0 = time.time()
    tok_dev = jax.device_put(jnp.asarray(tok_np, dtype=jnp.uint16))
    hf_dev = jax.device_put(jnp.asarray(hf_np, dtype=jnp.uint16))
    tok_dev.block_until_ready()
    hf_dev.block_until_ready()
    data_mb = (tok_np.nbytes + hf_np.nbytes) / 1e6
    print(
        f"[hbm] Loaded ALL {n_tok:,} BPE-4096 tokens (= {raw_bytes_total:,} raw B, r={bytes_per_tok:.3f} B/tok, "
        f"NO VAL SPLIT — 100% MDL!) [{data_mb:.1f} MB u16] into {profile['backend'].upper()} HBM in {time.time()-t_hbm0:.2f}s",
        flush=True,
    )

    def slice_batch_dev(tok_d, hf_d, starts, seq_len: int):
        x = jax.vmap(lambda s: jax.lax.dynamic_slice(tok_d, (s,), (seq_len,)))(starts).astype(jnp.int32)
        y = jax.vmap(lambda s: jax.lax.dynamic_slice(tok_d, (s + 1,), (seq_len,)))(starts).astype(jnp.int32)
        hf = jax.vmap(lambda s: jax.lax.dynamic_slice(hf_d, (s + 1, 0), (seq_len, 16)))(starts)
        return x, y, hf

    # Optional Streaming Roofline & HBM OOM-Safety Sweep (--bench-only)
    if args.bench_only:
        print("\n=== RUNNING v6.3 EXACT STREAMING + EC-LSQ (W_kv=512) TPU/GPU ROOFLINE & HBM OOM-SAFETY SWEEP ===", flush=True)
        configs = [
            ("v63_str_nr",       64, 512, 512, 128, False, False, False, 40),
            ("v63_str_swarem",   64, 512, 512, 128, False, True,  False, 40),
            ("v63_ECLS_nr",      64, 512, 512, 128, False, False, True,  40),
            ("v63_ECLS_swarem",  64, 512, 512, 128, False, True,  True,  40),
        ] if profile["backend"] != "cpu" else [("v63_cpu_smoke", 4, 64, 64, 32, False, False, True, 2)]
        for cname, bb, tt, ww, cc, r_full, r_swa, qat, ks in configs:
            try:
                cfg_b = SolomonV6Config(
                    swa_window=tt, swa_cache_len=ww, gla_chunk_size=cc, use_w6a7_qat=qat,
                    learn_w_step=(qat and not args.no_learn_w_step),
                    w6_step_mult=args.w6_step_mult, dtype=dt_hw, use_remat=r_full, use_swa_remat=r_swa,
                )
                mod = SolomonV6Model(cfg_b)
                st0 = init_stream_state(cfg_b, bb)
                s0 = jnp.zeros((bb,), dtype=jnp.int32)
                xb, _, hfb = slice_batch_dev(tok_dev, hf_dev, s0, tt)
                pr = mod.init(jax.random.PRNGKey(0), xb, hfb, st0, False, True)["params"]
                np_cnt = count_params(pr)
                tx = optax.chain(optax.clip_by_global_norm(1.0), optax.inject_hyperparams(optax.adamw)(learning_rate=1e-3, weight_decay=0.02))
                os_s = tx.init(pr)
                mpos = max(1, n_tok - tt - 1)
                pos0 = jnp.asarray([(i * (mpos // bb)) % mpos for i in range(bb)], dtype=jnp.int32)

                @jax.jit
                def run_k(p, ost, sst, pos_in):
                    def body(c, _):
                        pp, oo, st_c, po = c
                        xx, yy, hh = slice_batch_dev(tok_dev, hf_dev, po, tt)
                        def lf(prm):
                            lg, nst = mod.apply({"params": prm}, xx, hh, st_c, False, True)
                            loss = optax.softmax_cross_entropy_with_integer_labels(lg, yy).mean() / jnp.log(2.0)
                            if qat:
                                loss = loss + args.rate_lambda * compute_w6_rate_bpp(
                                    prm, step_mult=cfg_b.w6_step_mult, emb_step_mult=cfg_b.w6_emb_step_mult,
                                    qmax=cfg_b.eff_w_qmax, use_fwht=cfg_b.use_fwht,
                                )
                            return loss, jax.lax.stop_gradient(nst)
                        (l, nst), g = jax.value_and_grad(lf, has_aux=True)(pp)
                        u, noo = tx.update(g, oo, pp)
                        npo = po + tt
                        wrapped = npo >= mpos
                        npo = jnp.where(wrapped, npo - mpos, npo)
                        nst = reset_stream_state_where(nst, wrapped)
                        return (optax.apply_updates(pp, u), noo, nst, npo), l
                    (pp, oo, st_c, po), ls = jax.lax.scan(body, (p, ost, sst, pos_in), None, length=ks)
                    return pp, oo, st_c, po, ls[-1]

                t_c0 = time.time()
                pr, os_s, st0, pos0, lv = run_k(pr, os_s, st0, pos0)
                lv.block_until_ready()
                t_comp = time.time() - t_c0
                t_r0 = time.time()
                pr, os_s, st0, pos0, lv = run_k(pr, os_s, st0, pos0)
                lv.block_until_ready()
                dt_k = time.time() - t_r0
                tok_s = (ks * bb * tt) / max(1e-6, dt_k)
                raw_mb_s = (tok_s * bytes_per_tok) / 1e6
                fpt = est_flops_per_token(np_cnt, tt, ww, r_full, r_swa, cc)
                mfu = 100.0 * (tok_s * fpt) / max(1e9, gemm_tflops * 1e12)
                ep100_s = 100.0 / max(1e-6, raw_mb_s)
                print(
                    f"  [{cname:16s} B={bb:2d}, T={tt}, W={ww}, rem={str(r_full):5s}, srem={str(r_swa):5s}] "
                    f"comp={t_comp:4.1f}s | {tok_s/1e3:5.1f} ktok/s = {raw_mb_s:4.2f} MrawB/s | "
                    f"{dt_k/ks*1000:5.1f} ms/st | 100M_ep={ep100_s:4.0f}s | MFU={mfu:4.1f}%",
                    flush=True,
                )
            except Exception as e:
                print(f"  [{cname:16s} B={bb:2d}, T={tt}, W={ww}] FAILED: {str(e).splitlines()[0]}", flush=True)
        return

    # Deterministic Streaming-Warm Full-Corpus Eval Chains (1 warmup window + `eval_chain_len` scored windows!)
    max_pos = max(1, n_tok - t_seq - 1)
    min_chain_anchor = t_seq
    max_chain_anchor = max(min_chain_anchor + 1, n_tok - eval_chain_len * t_seq - 2)
    n_chain_anchors = eval_chains * b_run
    chain_anchors = np.linspace(min_chain_anchor, max_chain_anchor, num=n_chain_anchors, dtype=np.int64).astype(np.int32)
    chain_anchors = chain_anchors.reshape(b_run, eval_chains).T
    eval_chain_bases_dev = jax.device_put(jnp.asarray(chain_anchors, dtype=jnp.int32))
    eval_scored_mb = (eval_chains * eval_chain_len * b_run * t_seq * bytes_per_tok) / 1e6
    print(
        f"[eval] Deterministic Streaming-Warm Grid: {eval_chains} chains x {eval_chain_len} scored win (+1 warm) x "
        f"{b_run}x{t_seq} = {eval_scored_mb:.2f} raw MB spanning 0%..100% (ZERO cold start!)",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Helper to load a float OR EC-LSQ checkpoint cleanly (auto-detects `*log_step` scalars in .npz!)
    def load_ckpt_params(ckpt_str: str):
        r_path = Path(ckpt_str)
        with np.load(r_path) as probe_npz:
            has_lsq_steps = any(_is_log_step_key(k) for k in probe_npz.files)
        kind_str = "EC-LSQ" if has_lsq_steps else "FP32 float"
        print(f"[resume] Loading {kind_str} checkpoint from {r_path}...", flush=True)
        cfg_tmpl = SolomonV6Config(
            swa_window=t_seq, swa_cache_len=swa_cache_len, gla_chunk_size=gla_chunk,
            use_w6a7_qat=has_lsq_steps, learn_w_step=has_lsq_steps, dtype=dt_hw,
        )
        mod_tmpl = SolomonV6Model(cfg_tmpl)
        st_tmpl = init_stream_state(cfg_tmpl, 1)
        xb_t = jnp.zeros((1, t_seq), dtype=jnp.int32)
        hf_t = jnp.zeros((1, t_seq, 16), dtype=jnp.uint16)
        tmpl = mod_tmpl.init(jax.random.PRNGKey(0), xb_t, hf_t, st_tmpl, False, True)["params"]
        loaded = load_params_ckpt(r_path, tmpl)
        print(f"[resume] Loaded {count_params(loaded):,} params ({kind_str}) cleanly!", flush=True)
        return loaded, has_lsq_steps

    resumed_params, resumed_has_lsq = load_ckpt_params(args.resume_ckpt) if args.resume_ckpt else (None, False)

    # ======================================================================================
    # ZERO-SHOT QUANTIZATION AUDIT MODE (--quant-audit): 45s Complete Diagnostic Breakdown!
    # ======================================================================================
    if args.quant_audit:
        if resumed_params is None:
            if args.synthetic_smoke:
                cfg_s = SolomonV6Config(swa_window=t_seq, swa_cache_len=swa_cache_len, gla_chunk_size=gla_chunk, dtype=dt_hw)
                mod_s = SolomonV6Model(cfg_s)
                resumed_params = mod_s.init(
                    jax.random.PRNGKey(42), jnp.zeros((1, t_seq), dtype=jnp.int32),
                    jnp.zeros((1, t_seq, 16), dtype=jnp.uint16), init_stream_state(cfg_s, 1), False, True
                )["params"]
                resumed_has_lsq = False
            else:
                raise ValueError("--quant-audit requires --resume-ckpt <path/to/solomon_v61_main_best.npz>")

        # Strip `*log_step` for fixed-step rows so Flax apply never sees unused keys when auditing an EC-LSQ ckpt!
        if resumed_has_lsq:
            cfg_flt = SolomonV6Config(swa_window=t_seq, swa_cache_len=swa_cache_len, gla_chunk_size=gla_chunk, dtype=dt_hw)
            tmpl_flt = SolomonV6Model(cfg_flt).init(
                jax.random.PRNGKey(0), jnp.zeros((1, t_seq), dtype=jnp.int32),
                jnp.zeros((1, t_seq, 16), dtype=jnp.uint16), init_stream_state(cfg_flt, 1), False, True
            )["params"]
            fixed_params, _ = merge_init_params_with_template(resumed_params, tmpl_flt)
        else:
            fixed_params = resumed_params

        audit_specs = [
            ("00_BF16_baseline",      dict(quant_w_bits=0, quant_act_bits=0, quant_kv_bits=0, w6_step_mult=0.48, w6_emb_step_mult=0.0,  use_fwht=True,  learn_w_step=False)),
            ("01_A7_only_all",        dict(quant_w_bits=0, quant_act_bits=7, quant_kv_bits=7, w6_step_mult=0.48, w6_emb_step_mult=0.0,  use_fwht=True,  learn_w_step=False)),
            ("02_A7_noKV",            dict(quant_w_bits=0, quant_act_bits=7, quant_kv_bits=0, w6_step_mult=0.48, w6_emb_step_mult=0.0,  use_fwht=True,  learn_w_step=False)),
            ("03_A8_only_all",        dict(quant_w_bits=0, quant_act_bits=8, quant_kv_bits=8, w6_step_mult=0.48, w6_emb_step_mult=0.0,  use_fwht=True,  learn_w_step=False)),
            ("04_W6_only_s048",       dict(quant_w_bits=6, quant_act_bits=0, quant_kv_bits=0, w6_step_mult=0.48, w6_emb_step_mult=0.0,  use_fwht=True,  learn_w_step=False)),
            ("05_W6_only_s035",       dict(quant_w_bits=6, quant_act_bits=0, quant_kv_bits=0, w6_step_mult=0.35, w6_emb_step_mult=0.0,  use_fwht=True,  learn_w_step=False)),
            ("06_W6_only_s025",       dict(quant_w_bits=6, quant_act_bits=0, quant_kv_bits=0, w6_step_mult=0.25, w6_emb_step_mult=0.0,  use_fwht=True,  learn_w_step=False)),
            ("07_W6_only_s018",       dict(quant_w_bits=6, quant_act_bits=0, quant_kv_bits=0, w6_step_mult=0.18, w6_emb_step_mult=0.0,  use_fwht=True,  learn_w_step=False)),
            ("08_W6_s035_emb018",     dict(quant_w_bits=6, quant_act_bits=0, quant_kv_bits=0, w6_step_mult=0.35, w6_emb_step_mult=0.18, use_fwht=True,  learn_w_step=False)),
            ("09_W6A7_v61_s048",      dict(quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, w6_step_mult=0.48, w6_emb_step_mult=0.0,  use_fwht=True,  learn_w_step=False)),
            ("10_W6A7_s028",          dict(quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, w6_step_mult=0.28, w6_emb_step_mult=0.0,  use_fwht=True,  learn_w_step=False)),
            ("11_W6A7_s028_noFWHT",   dict(quant_w_bits=6, quant_act_bits=7, quant_kv_bits=7, w6_step_mult=0.28, w6_emb_step_mult=0.0,  use_fwht=False, learn_w_step=False)),
            ("12_W8A8_s012",          dict(quant_w_bits=8, quant_act_bits=8, quant_kv_bits=8, w6_step_mult=0.12, w6_emb_step_mult=0.0,  use_fwht=True,  learn_w_step=False)),
        ]
        if args.synthetic_smoke and profile["backend"] == "cpu":
            audit_specs = [audit_specs[0], audit_specs[1], audit_specs[4], audit_specs[10], audit_specs[12]]
        if resumed_has_lsq:
            audit_specs.append((
                "13_EC_LSQ_learned",
                dict(
                    quant_w_bits=args.quant_w_bits, quant_act_bits=args.quant_act_bits,
                    quant_kv_bits=args.quant_kv_bits, w6_step_mult=args.w6_step_mult,
                    w6_emb_step_mult=args.w6_emb_step_mult, use_fwht=(not args.no_fwht), learn_w_step=True,
                ),
            ))

        print("\n" + "=" * 108, flush=True)
        print("ZERO-SHOT QUANTIZATION AUDIT ON SAVED CHECKPOINT (NO RETRAINING!)", flush=True)
        print(f"{'Mode':22s} | {'STREAM bpb':10s} | {'Delta bpb':9s} | {'Payload MB':10s} | {'rANS MB':8s} | {'bpp':6s} | {'Zero%':6s} | {'Max|q|':6s}", flush=True)
        print("-" * 108, flush=True)

        p_fixed_dev = jax.device_put(fixed_params)
        p_fixed_host = jax.device_get(fixed_params)
        p_full_dev = jax.device_put(resumed_params) if resumed_has_lsq else p_fixed_dev
        p_full_host = jax.device_get(resumed_params) if resumed_has_lsq else p_fixed_host
        base_bpb = None
        audit_rows = []

        for label, qkw in audit_specs:
            cfg_a = SolomonV6Config(
                swa_window=t_seq, swa_cache_len=swa_cache_len, gla_chunk_size=gla_chunk,
                use_w6a7_qat=False, dtype=dt_hw, **qkw,
            )
            mod_a = SolomonV6Model(cfg_a)
            p_d_use = p_full_dev if qkw["learn_w_step"] else p_fixed_dev
            p_h_use = p_full_host if qkw["learn_w_step"] else p_fixed_host

            @jax.jit
            def _eval_one(p, chain_bases, td, hd):
                def eval_chain(_, base_vec):
                    xw, _, hfw = slice_batch_dev(td, hd, base_vec - t_seq, t_seq)
                    st0 = init_stream_state(cfg_a, b_run)
                    _, st_w = mod_a.apply({"params": p}, xw, hfw, st0, False, True)
                    def score_win(st_c, wi):
                        xs, ys, hfs = slice_batch_dev(td, hd, base_vec + wi * t_seq, t_seq)
                        lg, st_n = mod_a.apply({"params": p}, xs, hfs, st_c, False, True)
                        ce_bpt = optax.softmax_cross_entropy_with_integer_labels(lg, ys).mean() / jnp.log(2.0)
                        return st_n, ce_bpt * bpt_to_raw_bpb
                    _, w_losses = jax.lax.scan(score_win, st_w, jnp.arange(eval_chain_len, dtype=jnp.int32))
                    return None, jnp.mean(w_losses)
                _, c_losses = jax.lax.scan(eval_chain, None, chain_bases)
                return jnp.mean(c_losses)

            t_a0 = time.time()
            bpb_val = float(_eval_one(p_d_use, eval_chain_bases_dev, tok_dev, hf_dev))
            if base_bpb is None:
                base_bpb = bpb_val
            delta_val = bpb_val - base_bpb
            pay_mb = bpb_val * (raw_bytes_total / 8e6)
            w_aud = audit_and_export_quant_archive(p_h_use, cfg_a, merge_table_bytes, export_path=None)
            dt_a = time.time() - t_a0
            print(
                f"{label:22s} | {bpb_val:10.5f} | {delta_val:+9.5f} | {pay_mb:10.3f} | "
                f"{w_aud['per_tensor_rans_archive_mb']:8.3f} | {w_aud['per_tensor_rans_bpp']:6.3f} | "
                f"{w_aud['zero_sparsity_pct']:5.1f}% | {w_aud['max_abs_q']:6d}  ({dt_a:.1f}s)",
                flush=True,
            )
            audit_rows.append({
                "mode": label,
                "config": qkw,
                "streaming_raw_bpb": round(bpb_val, 5),
                "delta_vs_bf16_bpb": round(delta_val, 5),
                "est_payload_mb": round(pay_mb, 3),
                "per_tensor_rans_mb": w_aud["per_tensor_rans_archive_mb"],
                "per_tensor_rans_bpp": w_aud["per_tensor_rans_bpp"],
                "zero_sparsity_pct": w_aud["zero_sparsity_pct"],
                "max_abs_q": w_aud["max_abs_q"],
                "learned_step_summary": w_aud["learned_step_summary"] if qkw["learn_w_step"] else None,
            })

        print("=" * 108, flush=True)
        audit_out = {
            "version": "solomon_hybrid_v63_quant_audit",
            "checkpoint": args.resume_ckpt,
            "eval_scored_mb": round(eval_scored_mb, 2),
            "rows": audit_rows,
        }
        audit_path = out_dir / f"solomon_v63_quant_audit{tag_sfx}.json"
        audit_path.write_text(json.dumps(audit_out, indent=2))
        mirror_to_drive(audit_path, drive_dir)
        print("COPY-PASTEABLE QUANT-AUDIT JSON:", flush=True)
        print(json.dumps(audit_out, indent=2), flush=True)
        return

    # Full-epoch step count (exact multiple of k_super covering >= 1.0 full epoch of enwik8!)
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
        f"[epoch] 1 epoch = {steps_per_epoch:,} steps ({n_super_ep}x{ks_eff} fused streaming) = "
        f"{toks_per_epoch*bytes_per_tok/1e6:.2f} raw MB ({toks_per_epoch/float(n_tok):.3f}x corpus)",
        flush=True,
    )

    def _remat_candidates(is_qat: bool) -> list[tuple[bool, bool]]:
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
        # Confirmed live on 16 GB TPU v5e-1: BOTH S2_MAIN and S2_QAT fit with (False, False) (+15% faster!)
        # Auto-fallback to (False, True) and (True, False) protects against any HBM spike!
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
        candidates = _remat_candidates(is_qat=is_qat)
        compiled_cfg = None
        super_step_fn = None
        warmup_state_fn = None
        eval_stream_fn = None
        t_compile = 0.0
        first_out = None
        stream_len = max(t_seq + 2, (n_tok - 2) // b_run)
        ep_rng = np.random.default_rng(2026 if not is_qat else 3026)

        def _make_epoch_starts(ep_idx: int):
            ep_shift = int(ep_rng.integers(0, max(1, max_pos)))
            perm = ep_rng.permutation(b_run)
            starts_np = ((perm * stream_len + ep_shift) % max_pos).astype(np.int32)
            return jnp.asarray(starts_np, dtype=jnp.int32)

        pos_ep1 = _make_epoch_starts(1)
        eff_warmup = min(warmup_steps, max(1, steps_per_epoch // 3)) if warmup_steps > 0 else 0

        def _make_step_lrs(global_step_start: int, cur_lr: float):
            if eff_warmup <= 0 or global_step_start >= eff_warmup:
                return jnp.full((ks_eff,), cur_lr, dtype=jnp.float32)
            steps_idx = np.arange(global_step_start + 1, global_step_start + ks_eff + 1, dtype=np.float32)
            lrs = np.minimum(1.0, steps_idx / float(max(1, eff_warmup))) * float(cur_lr)
            return jnp.asarray(lrs, dtype=jnp.float32)

        q_w = args.quant_w_bits if is_qat else 0
        q_a = args.quant_act_bits if is_qat else 0
        q_kv = args.quant_kv_bits if is_qat else 0
        use_fwht = (not args.no_fwht) if is_qat else True
        learn_step = bool(is_qat and q_w > 0 and (not args.no_learn_w_step))

        print(
            f"\n>>> [{tag}] {name}\n"
            f"    B={b_run}, T={t_seq}, W_kv={swa_cache_len}, ep_steps={steps_per_epoch} ({n_super_ep}x{ks_eff}), "
            f"lr={peak_lr:.2e} (min {min_lr:.1e}, warmup {eff_warmup} st), W{q_w}A{q_a}KV{q_kv} ec_lsq={learn_step} "
            f"init_step={args.w6_step_mult:g}, rate_lambda={rate_lambda:g}, min_delta={min_delta:.4f}, "
            f"patience={args.lr_patience}/{args.stop_patience}, max_ep={'INF' if max_epochs <= 0 else max_epochs}",
            flush=True,
        )

        for ci, (r_full, r_swa) in enumerate(candidates):
            cfg_try = SolomonV6Config(
                swa_window=t_seq,
                swa_cache_len=swa_cache_len,
                gla_chunk_size=gla_chunk,
                use_w6a7_qat=is_qat,
                quant_w_bits=q_w,
                quant_act_bits=q_a,
                quant_kv_bits=q_kv,
                use_fwht=use_fwht,
                learn_w_step=learn_step,
                w6_step_mult=args.w6_step_mult,
                w6_emb_step_mult=args.w6_emb_step_mult,
                dtype=dt_hw,
                use_remat=r_full,
                use_swa_remat=r_swa,
            )
            mod_try = SolomonV6Model(cfg_try)
            st_init = init_stream_state(cfg_try, b_run)
            xb0, _, hfb0 = slice_batch_dev(tok_dev, hf_dev, pos_ep1, t_seq)
            n_added_steps = 0
            p_tmpl = mod_try.init(jax.random.PRNGKey(42), xb0, hfb0, st_init, False, True)["params"]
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
            def _warmup_state_fn(p, start_pos, td, hd):
                w_pos = jnp.maximum(0, start_pos - t_seq)
                x_w, _, hf_w = slice_batch_dev(td, hd, w_pos, t_seq)
                st0 = init_stream_state(cfg_try, b_run)
                _, st_w = mod_try.apply({"params": p}, x_w, hf_w, st0, False, True)
                no_prev = start_pos < t_seq
                return reset_stream_state_where(st_w, no_prev)

            @jax.jit
            def _super_step_fn(p, os_state, st_in, pos_in, step_lrs, td, hd):
                def body(carry, lr_i):
                    pr, ost, st_c, po, sk = carry
                    x, y, hf = slice_batch_dev(td, hd, po, t_seq)

                    def loss_fn(prm):
                        logits, nst = mod_try.apply({"params": prm}, x, hf, st_c, False, True)
                        ce_bpt = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean() / jnp.log(2.0)
                        ce_bpb = ce_bpt * bpt_to_raw_bpb
                        if rate_lambda > 0.0 and cfg_try.eff_w_bits > 0:
                            rbpp = compute_w6_rate_bpp(
                                prm,
                                step_mult=cfg_try.w6_step_mult,
                                emb_step_mult=cfg_try.w6_emb_step_mult,
                                qmax=cfg_try.eff_w_qmax,
                                use_fwht=cfg_try.use_fwht,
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

                    npo = po + t_seq
                    wrapped = npo >= max_pos
                    npo = jnp.where(wrapped, npo - max_pos, npo)
                    nst = reset_stream_state_where(nst, wrapped)
                    return (new_p, new_os, nst, npo, sk + (~is_ok).astype(jnp.int32)), (ce_bpb, rbpp, gnorm)

                (po_p, oso, st_o, pos_o, sko), (ces, rbpps, gns) = jax.lax.scan(
                    body, (p, os_state, st_in, pos_in, jnp.int32(0)), step_lrs
                )
                return po_p, oso, st_o, pos_o, sko, jnp.mean(ces), rbpps[-1], jnp.mean(gns)

            @jax.jit
            def _eval_stream_fn(p, chain_bases, td, hd):
                def eval_chain(_, base_vec):
                    xw, _, hfw = slice_batch_dev(td, hd, base_vec - t_seq, t_seq)
                    st0 = init_stream_state(cfg_try, b_run)
                    _, st_w = mod_try.apply({"params": p}, xw, hfw, st0, False, True)

                    def score_win(st_c, wi):
                        xs, ys, hfs = slice_batch_dev(td, hd, base_vec + wi * t_seq, t_seq)
                        lg, st_n = mod_try.apply({"params": p}, xs, hfs, st_c, False, True)
                        ce_bpt = optax.softmax_cross_entropy_with_integer_labels(lg, ys).mean() / jnp.log(2.0)
                        return st_n, ce_bpt * bpt_to_raw_bpb

                    _, w_losses = jax.lax.scan(score_win, st_w, jnp.arange(eval_chain_len, dtype=jnp.int32))
                    return None, jnp.mean(w_losses)

                _, c_losses = jax.lax.scan(eval_chain, None, chain_bases)
                ce_mean = jnp.mean(c_losses)
                if rate_lambda > 0.0 and cfg_try.eff_w_bits > 0:
                    rb = compute_w6_rate_bpp(
                        p,
                        step_mult=cfg_try.w6_step_mult,
                        emb_step_mult=cfg_try.w6_emb_step_mult,
                        qmax=cfg_try.eff_w_qmax,
                        use_fwht=cfg_try.use_fwht,
                    )
                else:
                    rb = jnp.array(0.0, dtype=jnp.float32)
                return ce_mean, rb

            lsq_note = f" (+{n_added_steps} EC-LSQ log_step scalars initialized)" if n_added_steps > 0 else ""
            print(
                f"    Params: {n_params:,}{lsq_note} | trying remat=(full={r_full}, swa={r_swa}) | compiling {ks_eff}-step streaming XLA graph...",
                flush=True,
            )
            try:
                t_c0 = time.time()
                st_ep1 = _warmup_state_fn(p_try, pos_ep1, tok_dev, hf_dev)
                lrs_0 = _make_step_lrs(0, peak_lr)
                out0 = _super_step_fn(p_try, os_try, st_ep1, pos_ep1, lrs_0, tok_dev, hf_dev)
                out0[5].block_until_ready()
                t_compile = time.time() - t_c0
                compiled_cfg = cfg_try
                super_step_fn = _super_step_fn
                warmup_state_fn = _warmup_state_fn
                eval_stream_fn = _eval_stream_fn
                first_out = out0
                break
            except Exception as exc:
                if _is_oom_error(exc) and ci + 1 < len(candidates):
                    print(f"    [oom-guard] remat=(full={r_full}, swa={r_swa}) hit HBM limit; falling back cleanly...", flush=True)
                    del p_try, os_try, st_init
                    continue
                raise

        assert compiled_cfg is not None and first_out is not None
        params, opt_state, stream_st, pos_cur, sk0, ce0, rb0, gn0 = first_out
        n_params = count_params(params)
        fpt = est_flops_per_token(n_params, t_seq, swa_cache_len, compiled_cfg.use_remat, compiled_cfg.use_swa_remat, compiled_cfg.gla_chunk_size)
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
            initial_lr=peak_lr,
            min_delta=min_delta,
            lr_patience=args.lr_patience,
            stop_patience=args.stop_patience,
            lr_factor=0.5,
            min_lr=min_lr,
        )
        best_params_host = None
        best_eval_bpb = float("inf")
        best_eval_rate = 0.0
        history = []
        gnorms = [float(gn0)]

        t_train_acc = 0.0
        steady_steps_total = 0
        epoch = 0

        while True:
            epoch += 1
            if epoch == 1:
                si_start = 2
            else:
                pos_cur = _make_epoch_starts(epoch)
                stream_st = warmup_state_fn(params, pos_cur, tok_dev, hf_dev)
                si_start = 1

            t_ep0 = time.time()
            log_mid = max(1, n_super_ep // 4)

            for si in range(si_start, n_super_ep + 1):
                lrs_vec = _make_step_lrs(global_step, ctrl.current_lr)
                t_s0 = time.time()
                params, opt_state, stream_st, pos_cur, sk_i, ce, rbpp, gnorm = super_step_fn(
                    params, opt_state, stream_st, pos_cur, lrs_vec, tok_dev, hf_dev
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

            # End-of-epoch deterministic streaming-warm full-corpus evaluation!
            te0 = time.time()
            ev_bpb_j, ev_rate_j = eval_stream_fn(params, eval_chain_bases_dev, tok_dev, hf_dev)
            ev_bpb = float(ev_bpb_j)
            ev_rate = float(ev_rate_j)
            dt_eval = time.time() - te0

            metric_now = ev_bpb + rate_lambda * ev_rate if rate_lambda > 0.0 else ev_bpb
            dec = ctrl.step(epoch, metric_now)

            params_host_now = jax.device_get(params) if (dec.improved_strict or is_qat) else None
            w_live = None
            if is_qat and params_host_now is not None:
                w_live = audit_and_export_quant_archive(params_host_now, compiled_cfg, merge_table_bytes, export_path=None)

            if dec.improved_strict:
                best_params_host = params_host_now
                best_eval_bpb = ev_bpb
                best_eval_rate = ev_rate
                if ckpt_path is not None:
                    save_params_ckpt(
                        ckpt_path,
                        best_params_host,
                        meta={
                            "tag": tag,
                            "epoch": epoch,
                            "global_step": global_step,
                            "streaming_grid_raw_bpb": round(ev_bpb, 6),
                            "rate_surrogate_bpp": round(ev_rate, 5),
                            "metric_mdl_bpb": round(metric_now, 6),
                            "per_tensor_rans_mb": w_live["per_tensor_rans_archive_mb"] if w_live else None,
                            "learned_step_summary": w_live["learned_step_summary"] if (w_live and compiled_cfg.learn_w_step) else None,
                            "lr": dec.old_lr,
                            "quant_w_bits": compiled_cfg.eff_w_bits,
                            "quant_act_bits": compiled_cfg.eff_act_bits,
                            "quant_kv_bits": compiled_cfg.eff_kv_bits,
                            "learn_w_step": compiled_cfg.learn_w_step,
                            "rate_lambda": rate_lambda,
                            "w6_step_mult": compiled_cfg.w6_step_mult,
                            "w6_emb_step_mult": compiled_cfg.w6_emb_step_mult,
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
                    f"{w_live['zero_sparsity_pct']:.1f}%z){ls_str} | HP~{s_hp_now:.2f} LTCB~{s_ltcb_now:.2f} | "
                    f"MDL={metric_now:.5f} (best={dec.best_strict:.5f})"
                )
            else:
                m_str = f"STREAM={ev_bpb:.5f} bpb ({est_mb:.2f} MB | best={dec.best_strict:.5f} @ ep {ctrl.best_epoch})"

            print(
                f"  * [EP {epoch:2d} DONE in {fmt_eta(dt_ep)} | eval {dt_eval:.1f}s] {m_str} | "
                f"lr={dec.old_lr:.2e} | {raw_mb_s:.2f} MrawB/s ({mfu:.1f}% MFU) | {dec.status}",
                flush=True,
            )

            history.append({
                "epoch": epoch,
                "global_step": global_step,
                "streaming_raw_bpb": round(ev_bpb, 5),
                "rate_surrogate_bpp": round(ev_rate, 4),
                "per_tensor_rans_mb": w_live["per_tensor_rans_archive_mb"] if w_live else None,
                "learned_step_summary": w_live["learned_step_summary"] if (w_live and compiled_cfg.learn_w_step) else None,
                "metric": round(metric_now, 5),
                "lr": dec.old_lr,
                "improved_strict": dec.improved_strict,
                "no_improve_count": dec.no_improve_count,
                "status": dec.status,
            })

            if dec.should_stop:
                break
            if max_epochs > 0 and epoch >= max_epochs:
                print(f"    [cap] Reached --max-epochs={max_epochs}; restoring strict-best epoch {ctrl.best_epoch}!", flush=True)
                break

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
            "name": name,
            "params": n_params,
            "epochs_run": epoch,
            "best_epoch": ctrl.best_epoch,
            "total_steps": global_step,
            "lr_halvings": ctrl.lr_halvings,
            "final_lr": ctrl.current_lr,
            "best_streaming_grid_raw_bpb": round(best_eval_bpb, 5),
            "best_rate_surrogate_bpp": round(best_eval_rate, 4),
            "best_metric_mdl_bpb": round(ctrl.best_strict, 5),
            "est_payload_mb": round(best_eval_bpb * (raw_bytes_total / 8e6), 3),
            "remat_used": {"full": compiled_cfg.use_remat, "swa": compiled_cfg.use_swa_remat},
            "median_gnorm": round(float(np.median(gnorms)), 3),
            "compile_plus_first_s": round(t_compile, 1),
            "train_s": round(t_train_acc, 1),
            "tok_per_s": round(steady_tok_s, 1),
            "raw_mb_per_s": round((steady_tok_s * bytes_per_tok) / 1e6, 3),
            "est_mfu_pct": round(mfu_final, 2),
            "skipped_nonfinite": skipped_total,
            "ckpt_path": str(ckpt_path) if ckpt_path is not None else "",
            "epoch_history": history,
        }

    def eval_exact_100m_streaming(params, cfg: SolomonV6Config, label: str, run_online: bool = True) -> dict:
        """Exact zero-cold-start streaming sweep over 99.98% of all BPE tokens (exact SWA KV + GLA M carry!)
        + optional strictly-causal Article-Scale Online BONG/LoFi (0 B archive tax)."""
        eval_cfg = SolomonV6Config(
            vocab_size=cfg.vocab_size, d_model=cfg.d_model, d_mlp=cfg.d_mlp,
            n_heads=cfg.n_heads, d_head=cfg.d_head, layer_pattern=cfg.layer_pattern,
            gla_chunk_size=cfg.gla_chunk_size, swa_window=cfg.swa_window, swa_cache_len=cfg.swa_cache_len,
            ram_emb_dim=cfg.ram_emb_dim, mem_proj_dim=cfg.mem_proj_dim, pfn_dim=cfg.pfn_dim,
            use_w6a7_qat=cfg.use_w6a7_qat, quant_w_bits=cfg.quant_w_bits,
            quant_act_bits=cfg.quant_act_bits, quant_kv_bits=cfg.quant_kv_bits,
            use_fwht=cfg.use_fwht, learn_w_step=cfg.learn_w_step,
            w6_step_mult=cfg.w6_step_mult, w6_emb_step_mult=cfg.w6_emb_step_mult,
            use_remat=False, use_swa_remat=False, dtype=cfg.dtype,
        )
        model = SolomonV6Model(eval_cfg)
        n_streams = b_run
        stream_len = (n_tok - 2) // n_streams
        n_win = max(1, stream_len // t_seq)
        total_tok_scored = n_streams * n_win * t_seq
        stream_bases = jnp.asarray([s * stream_len for s in range(n_streams)], dtype=jnp.int32)
        D = eval_cfg.d_model
        V = eval_cfg.vocab_size

        print(
            f"\n>>> [EXACT-100M STREAMING | {label}] Sweeping {total_tok_scored:,} / {n_tok:,} tokens "
            f"({100.0*total_tok_scored/n_tok:.2f}% of {raw_bytes_total:,} raw B | {n_streams} continuous streams x "
            f"{n_win} windows x {t_seq} tok, W_kv={eval_cfg.swa_cache_len} + GLA M carry, ZERO cold start!)...",
            flush=True,
        )

        k_blk = 32 if (t_seq % 32 == 0) else t_seq
        n_sub = t_seq // k_blk
        gamma_h = 0.985
        gamma_w = 0.988
        prior_lam = 48.0
        eta_w = 0.45
        eta_b = 0.65

        def _make_warm_state(p, td, hd):
            w_starts = jnp.maximum(0, stream_bases - t_seq)
            x_w, _, hf_w = slice_batch_dev(td, hd, w_starts, t_seq)
            st0 = init_stream_state(eval_cfg, n_streams)
            _, st_w = model.apply({"params": p}, x_w, hf_w, st0, False, True)
            return reset_stream_state_where(st_w, stream_bases < t_seq)

        t_ev0 = time.time()
        win_ids = jnp.arange(n_win, dtype=jnp.int32)

        if run_online:
            bong0 = (
                jnp.zeros((n_streams, D, V), dtype=jnp.float32),
                jnp.zeros((n_streams, V), dtype=jnp.float32),
                jnp.zeros((n_streams, D), dtype=jnp.float32),
                jnp.zeros((n_streams, 1), dtype=jnp.float32),
            )

            @jax.jit
            def scan_online(p, init_bong, wids, td, hd):
                st_warm = _make_warm_state(p, td, hd)

                def win_body(carry, wi):
                    st_c, b_c = carry
                    dW, db, H_diag, H_b = b_c
                    starts = stream_bases + wi * t_seq
                    x, y, hf = slice_batch_dev(td, hd, starts, t_seq)
                    base_logits, h_feat, st_next = model.apply({"params": p}, x, hf, st_c, True, True)
                    static_bpt = optax.softmax_cross_entropy_with_integer_labels(base_logits, y).mean() / jnp.log(2.0)

                    bl_sub = jnp.transpose(base_logits.reshape(n_streams, n_sub, k_blk, V), (1, 0, 2, 3))
                    hf_sub = jnp.transpose(h_feat.reshape(n_streams, n_sub, k_blk, D), (1, 0, 2, 3))
                    y_sub = jnp.transpose(y.reshape(n_streams, n_sub, k_blk), (1, 0, 2))

                    def bong_step(bst, inp):
                        dw_c, db_c, h_c, hb_c = bst
                        bl_k, hf_k, y_k = inp
                        delta = jnp.einsum("skd,sdv->skv", hf_k.astype(dt_hw), dw_c.astype(dt_hw), preferred_element_type=jnp.float32)
                        logits_k = bl_k + delta + db_c[:, None, :]
                        loss_k = optax.softmax_cross_entropy_with_integer_labels(logits_k, y_k).mean() / jnp.log(2.0)

                        probs_k = jax.nn.softmax(logits_k, axis=-1)
                        err_k = jax.nn.one_hot(y_k, V, dtype=jnp.float32) - probs_k
                        gW = jnp.einsum("skd,skv->sdv", hf_k.astype(dt_hw), err_k.astype(dt_hw), preferred_element_type=jnp.float32)
                        gb = jnp.sum(err_k, axis=1)
                        h_new = gamma_h * h_c + 0.5 * jnp.sum(hf_k * hf_k, axis=1)
                        hb_new = gamma_h * hb_c + 0.5 * float(k_blk)
                        dw_new = gamma_w * dw_c + (eta_w / (h_new + prior_lam))[:, :, None] * gW
                        db_new = gamma_w * db_c + (eta_b / (hb_new + prior_lam)) * gb
                        return (dw_new, db_new, h_new, hb_new), loss_k

                    b_next, onl_ls = jax.lax.scan(bong_step, (dW, db, H_diag, H_b), (bl_sub, hf_sub, y_sub))
                    return (st_next, b_next), (static_bpt, jnp.mean(onl_ls))

                _, (s_ls, o_ls) = jax.lax.scan(win_body, (st_warm, init_bong), wids)
                return jnp.mean(s_ls), jnp.mean(o_ls)

            s_bpt, o_bpt = scan_online(params, bong0, win_ids, tok_dev, hf_dev)
            s_bpb_f = float(s_bpt) * bpt_to_raw_bpb
            o_bpb_f = float(o_bpt) * bpt_to_raw_bpb
        else:
            @jax.jit
            def scan_static(p, wids, td, hd):
                st_warm = _make_warm_state(p, td, hd)

                def win_body(st_c, wi):
                    starts = stream_bases + wi * t_seq
                    x, y, hf = slice_batch_dev(td, hd, starts, t_seq)
                    lg, st_next = model.apply({"params": p}, x, hf, st_c, False, True)
                    s_bpt = optax.softmax_cross_entropy_with_integer_labels(lg, y).mean() / jnp.log(2.0)
                    return st_next, s_bpt

                _, s_ls = jax.lax.scan(win_body, st_warm, wids)
                return jnp.mean(s_ls)

            s_bpb_f = float(scan_static(params, win_ids, tok_dev, hf_dev)) * bpt_to_raw_bpb
            o_bpb_f = s_bpb_f

        dt_ev = time.time() - t_ev0
        static_mb = s_bpb_f * (raw_bytes_total / 8e6)
        online_mb = o_bpb_f * (raw_bytes_total / 8e6)
        if run_online:
            print(
                f"    [EXACT-100M {label} DONE in {dt_ev:.1f}s] Static Streaming = {s_bpb_f:.5f} raw_bpb ({static_mb:.3f} MB) | "
                f"+Online BONG/LoFi (0 B tax) = {o_bpb_f:.5f} raw_bpb ({online_mb:.3f} MB | delta={o_bpb_f - s_bpb_f:+.5f} bpb)",
                flush=True,
            )
        else:
            print(
                f"    [EXACT-100M {label} DONE in {dt_ev:.1f}s] Static Streaming = {s_bpb_f:.5f} raw_bpb ({static_mb:.3f} MB)",
                flush=True,
            )
        return {
            "label": label,
            "tokens_scored": int(total_tok_scored),
            "coverage_pct": round(100.0 * total_tok_scored / n_tok, 2),
            "eval_time_s": round(dt_ev, 1),
            "exact_static_raw_bpb": round(s_bpb_f, 5),
            "exact_static_payload_mb": round(static_mb, 3),
            "exact_online_bong_raw_bpb": round(o_bpb_f, 5),
            "exact_online_bong_payload_mb": round(online_mb, 3),
            "online_bong_gain_raw_bpb": round(o_bpb_f - s_bpb_f, 5),
        }

    selected = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    results = {}
    p_main, cfg_main = resumed_params, None
    p_final, final_cfg = resumed_params, None
    exact_main_eval = {}

    if "S2_MAIN" in selected:
        p_main, cfg_main, results["s2_main_v63"] = run_adaptive_stage(
            tag="S2_MAIN",
            name="SOLOMON-HYBRID v6.3 Streaming Deep 8L Unique (5 SWA + 3 GLA-SSD) BPE-4096 + Token BAYES-RAM",
            is_qat=False,
            init_params=resumed_params,
            peak_lr=args.peak_lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps if resumed_params is None else min(args.warmup_steps, 80),
            rate_lambda=0.0,
            min_delta=args.min_delta,
            max_epochs=args.max_epochs,
            ckpt_path=out_dir / f"solomon_v63_main_best{tag_sfx}.npz",
        )
        p_final, final_cfg = p_main, cfg_main
        if not args.skip_main_exact:
            exact_main_eval = eval_exact_100m_streaming(p_main, cfg_main, label="BF16_MAIN", run_online=False)

    if "S2_QAT" in selected:
        lsq_lbl = "EC-LSQ" if not args.no_learn_w_step else "Fixed-Step"
        p_qat, cfg_qat, results["s2_w6a7_rdqat"] = run_adaptive_stage(
            tag="S2_QAT",
            name=f"SOLOMON-HYBRID v6.3 {lsq_lbl} Streaming W{args.quant_w_bits}A{args.quant_act_bits}KV{args.quant_kv_bits} RD-QAT",
            is_qat=True,
            init_params=p_main,
            peak_lr=args.qat_lr,
            min_lr=args.qat_min_lr,
            warmup_steps=args.qat_warmup_steps,
            rate_lambda=args.rate_lambda,
            min_delta=args.qat_min_delta,
            max_epochs=args.qat_max_epochs,
            ckpt_path=out_dir / f"solomon_v63_qat_best{tag_sfx}.npz",
        )
        p_final, final_cfg = p_qat, cfg_qat

    # Export exact quantized archive + audit rANS / zlib + mirror to Drive!
    export_stats = {}
    if p_final is not None and final_cfg is not None:
        exp_cfg = final_cfg if final_cfg.eff_w_bits > 0 else SolomonV6Config(
            use_w6a7_qat=True, quant_w_bits=args.quant_w_bits, quant_act_bits=args.quant_act_bits,
            quant_kv_bits=args.quant_kv_bits, use_fwht=(not args.no_fwht),
            learn_w_step=False,
            w6_step_mult=args.w6_step_mult, w6_emb_step_mult=args.w6_emb_step_mult,
        )
        export_path = out_dir / f"solomon_v63_w{exp_cfg.eff_w_bits}_export{tag_sfx}.npz"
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
        exact_final_eval = eval_exact_100m_streaming(
            p_final, final_cfg, label=final_label, run_online=(not args.skip_online_bong)
        )
        w_mb = export_stats.get("per_tensor_rans_archive_mb", 3.5)
        code_mb = 0.18
        p_stat = exact_final_eval["exact_static_payload_mb"]
        p_onl = exact_final_eval["exact_online_bong_payload_mb"]
        hp_scoreboard = {
            "raw_corpus_bytes": int(raw_bytes_total),
            "bpe_tokens": int(n_tok),
            "bytes_per_token": round(bytes_per_tok, 4),
            "packed_weights_plus_bpe_mb": round(w_mb, 3),
            "code_stub_mb": code_mb,
            "payload_bf16_streaming_mb": exact_main_eval.get("exact_static_payload_mb", None),
            "payload_static_quant_streaming_mb": round(p_stat, 3),
            "payload_online_bong_streaming_mb": round(p_onl, 3),
            "S_HP_static_mb (2*W + code + payload)": round(2.0 * w_mb + code_mb + p_stat, 3),
            "S_HP_online_bong_mb (2*W + code + payload)": round(2.0 * w_mb + code_mb + p_onl, 3),
            "S_LTCB_online_bong_mb (1*W + code + payload)": round(1.0 * w_mb + code_mb + p_onl, 3),
            "enwik8_verified_anchors": "gzip=36.4 MB | paq8px~15.5 MB | cmix~14.7 MB | nncp(GPU)~14.1 MB | brainfreeze-equiv~11.5 MB payload + 6.4 MB 2xW (~17.9 MB HP / ~14.7 MB LTCB)",
        }

    deltas = {}
    if "s2_main_v63" in results and "s2_w6a7_rdqat" in results:
        deltas["quant_rdqat_grid_gap_raw_bpb"] = round(
            results["s2_w6a7_rdqat"]["best_streaming_grid_raw_bpb"] - results["s2_main_v63"]["best_streaming_grid_raw_bpb"], 5
        )
    if exact_main_eval and exact_final_eval and final_cfg is not None and final_cfg.eff_w_bits > 0:
        deltas["quant_exact100m_streaming_gap_raw_bpb"] = round(
            exact_final_eval["exact_static_raw_bpb"] - exact_main_eval["exact_static_raw_bpb"], 5
        )

    summary = {
        "version": "solomon_hybrid_v63_streaming_ecls_rdqat",
        "drive_mirror_dir": str(drive_dir) if drive_dir is not None else None,
        "run_tag": args.run_tag,
        "resume_ckpt": args.resume_ckpt,
        "hardware": {
            "backend": profile["backend"], "device": profile["device_kind"], "vram_gb": profile["vram_gb"],
            "dtype": profile["dtype_name"], "vocab_size": 4096, "batch_size": b_run, "seq_len_tok": t_seq,
            "swa_cache_len_tok": swa_cache_len, "context_raw_bytes": int(t_seq * bytes_per_tok),
            "gla_chunk_size": gla_chunk, "steps_per_epoch": steps_per_epoch,
            "quant_w_bits": args.quant_w_bits, "quant_act_bits": args.quant_act_bits,
            "quant_kv_bits": args.quant_kv_bits, "use_fwht": not args.no_fwht,
            "learn_w_step": not args.no_learn_w_step,
            "w6_step_mult": args.w6_step_mult, "w6_emb_step_mult": args.w6_emb_step_mult,
            "rate_lambda": args.rate_lambda, "lr_patience": args.lr_patience, "stop_patience": args.stop_patience,
            "min_delta": args.min_delta, "qat_min_delta": args.qat_min_delta,
            "super_step": ks_eff, "gemm_tflops": round(gemm_tflops, 2),
        },
        "results": results,
        "deltas_bpb": deltas,
        "quant_archive_audit": export_stats,
        "exact_main_bf16_streaming": exact_main_eval,
        "exact_final_streaming_eval": exact_final_eval,
        "enwik8_hp_scoreboard": hp_scoreboard,
    }
    summary_path = out_dir / f"solomon_v63_summary{tag_sfx}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    mirror_to_drive(summary_path, drive_dir)
    print("\n" + "=" * 96, flush=True)
    print("COPY-PASTEABLE SOLOMON-HYBRID v6.3 SUMMARY JSON:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
