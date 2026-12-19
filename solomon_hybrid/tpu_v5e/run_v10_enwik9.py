#!/usr/bin/env python3
"""
SOLOMON-HYBRID v10 LIVE RUNNER (EXACT `cmix-neif-2.0` ARCHITECTURE + TPU v5e-1 TURBO ENGINE)
============================================================================================
Closes ALL FIVE root causes of our `8.57 MB` BF16 gap vs `cmix-neif-2.0` on TPU v5e-1:
  1. TRUE Per-Channel Diagonal-Decay KDA (`12` of `16` layers, `H*K` independent decays,
     exact `doc_ids` resets, zero-overflow dyadic parallel Chunk-64 XLA engine!).
  2. TRUE Replace-Mode Block-2 AttnRes (`33` `DepthQuery` reads, UNNORMALIZED values, cached `BlockStack`).
  3. Zero-Archive-Byte Causal Context & Prompts (`extract_v10_causal_channels.cpp`):
     - 4-Order 64 MB Verified Match Channel (`match_byte`, `match_len_class`)
     - `X=2` Explicit Predecessors (`prev1, prev2` w/ `X0ROW` boundary mark)
     - Causal Redirect Synonyms (`syn`), Incoming Link Context (`z3`), & Heading Re-injection (`A2`)
     - Exact per-article `doc_ids` + `pos_in_doc` RoPE + hardware SplashAttention `SegmentIds`!
  4. TPU v5e-1 Ultimate-Speed Execution:
     - Exact `cmix-neif-2.0` `16L d=192 mlp=1024 H=3x64` (`9.33M` params -> `~3.7 MB` container!)
     - Zero/selective remat (`remat=none` in BF16!), fused `lax.scan` gradient accumulation
       (`optimizer_batch = 512K..1M`!), Shape-Batched `FastMuon` (`7` batched 3D MXU GEMMs),
       and `>1,500 MB/s` IN-RAM OpenMP shuffled-article + `O1-Zstd` prior streaming!
  5. Exact `cmix-neif-2.0` Training & Quantization Pipeline:
     - Non-zero-start cold cosine (`4.0e-3 -> 5e-4 -> 1.25e-5`), `wd_muon=0.1`, `betas=(0.95,0.99)`, zero clip
     - Per-row Fisher rate-distortion mixed-precision (`qmax in {3,7,15}` / `{1,3,7,15,31}`)
     - `c1_rate_v2` Soft Pooled Entropy QAT cooldown (`5e-4 -> 1.25e-5`, exact `1.9x` HP bit price)
     - Exact `lr=1e-7 -> 1e-8` FP32 activation polish + honest 6-pool container audit!
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

try:
    import flax.linen as _flax_chk  # noqa: F401
    import optax  # noqa: E402
except Exception:
    import importlib.metadata as _md

    _pin_names = {"jax", "jaxlib", "libtpu", "libtpu-nightly", "jax-tpu", "jax-cuda12-plugin", "jax-cuda12-pjrt"}
    _inst = {d.metadata["Name"].lower(): d.version for d in _md.distributions() if d.metadata.get("Name")}
    _pins = [f"{k}=={_inst[k]}" for k in sorted(_pin_names) if k in _inst]
    _pf = Path("/tmp/colab_jax_pins.txt")
    _pf.write_text("\n".join(_pins) + "\n")
    print(f"[setup] Installing/upgrading Flax & Optax while pinning {_pins}...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "-c", str(_pf), "--upgrade-strategy", "only-if-needed", "flax", "optax"],
        check=False,
    )
    import optax  # noqa: E402

import numpy as np  # noqa: E402

from run_v7_enwik9 import (  # noqa: E402
    load_params_ckpt,
    mirror_to_drive,
    save_params_ckpt,
)
from run_v9_apex_enwik9 import (  # noqa: E402
    BINARY_OVERHEAD_MB,
    _find_existing_v21_dir,
    _read_v21_accounting,
)
from run_v91_byte_enwik9 import (  # noqa: E402
    U4ZstdRamStore,
    _compile_ppmd_byte_v91,
    _get_available_ram_bytes,
)
from solomon_v10_model import (  # noqa: E402
    SolomonV10Config,
    SolomonV10Model,
    audit_v10_container_6pool,
    bf16_to_qat_params_v10,
    build_v10_optimizer,
    compute_c1_soft_rate_bits_v10,
    count_params_v10,
    fisher_allocate_qmax_v10,
    init_stream_state_v10,
    make_v10_preset,
    v10_lr_multiplier,
)


# ============================================================================
# 1. C++17 Causal Extractor, OpenMP Lane Packer, & Indexed O1-Zstd Prior Store
# ============================================================================

def compile_v10_pack_lib(build_dir: Path) -> ctypes.CDLL:
    src = SCRIPT_DIR / "extract_v10_causal_channels.cpp"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "libv10_pack.so"
    if (not so_path.is_file()) or so_path.stat().st_mtime < src.stat().st_mtime:
        cxx = shutil.which("g++") or shutil.which("clang++")
        assert cxx, "g++ or clang++ required to compile libv10_pack.so!"
        subprocess.run(
            [cxx, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-std=c++17", "-DV10_SHARED_LIB", str(src), "-o", str(so_path)],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    i64_p = ctypes.POINTER(ctypes.c_int64)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.v10_build_epoch_lanes.argtypes = [
        vp, i64_p, i32_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64,
        i32_p, i32_p, i32_p, i64_p,
    ]
    lib.v10_build_epoch_lanes.restype = None

    lib.v10_pack_super_block.argtypes = [
        vp, i32_p, i32_p, i32_p,
        ctypes.c_int32, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        i32_p, i32_p, i32_p, i32_p, i32_p, i32_p, u8_p, i32_p, i32_p, i32_p,
    ]
    lib.v10_pack_super_block.restype = None
    return lib


def ensure_v10_causal_dataset(
    bodies_path: Path,
    work_dir: Path,
    enable_prompts: bool = True,
    max_doc_bytes: int = 16384,
) -> Tuple[Path, Path]:
    """Compile + self-test `extract_v10_causal_channels.cpp` and extract/cache `v10_rows.bin` & `v10_docs.i64`."""
    tag = f"p{int(enable_prompts)}_d{int(max_doc_bytes)}"
    rows_path = work_dir / f"v10_rows_{tag}.bin"
    docs_path = work_dir / f"v10_docs_{tag}.i64"
    if rows_path.is_file() and docs_path.is_file() and rows_path.stat().st_size > 0:
        n_rows = rows_path.stat().st_size // 8
        n_docs = docs_path.stat().st_size // 8 - 1
        print(f"[v10-data] Using cached {rows_path.name} ({n_rows:,} rows = {rows_path.stat().st_size/1e9:.2f} GB, {n_docs:,} docs)", flush=True)
        return rows_path, docs_path

    src = SCRIPT_DIR / "extract_v10_causal_channels.cpp"
    bin_dir = work_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "extract_v10_causal_channels"
    if (not exe.is_file()) or exe.stat().st_mtime < src.stat().st_mtime:
        cxx = shutil.which("g++") or shutil.which("clang++")
        assert cxx, "g++ or clang++ required!"
        subprocess.run([cxx, "-O3", "-march=native", "-std=c++17", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe), "--self-test"], check=True)
    tmp_r = rows_path.with_suffix(".bin.tmp")
    tmp_d = docs_path.with_suffix(".i64.tmp")
    print(f"[v10-data] Extracting strictly causal Match(64MB) + Dict-FSM + Prompts={enable_prompts} on {bodies_path}...", flush=True)
    subprocess.run(
        [str(exe), str(bodies_path), str(tmp_r), str(tmp_d), str(int(enable_prompts)), str(int(max_doc_bytes))],
        check=True,
    )
    os.replace(tmp_r, rows_path)
    os.replace(tmp_d, docs_path)
    return rows_path, docs_path


def _bind_u4_src_pos(zstore: U4ZstdRamStore) -> None:
    """Bind our v10 `u4_zstd_read_src_pos` symbol onto the compiled `libu4_zstd_store.so`."""
    if not hasattr(zstore._lib, "u4_zstd_read_src_pos"):
        raise RuntimeError("libu4_zstd_store.so missing u4_zstd_read_src_pos — rebuild u4_zstd_store.cpp!")
    zstore._lib.u4_zstd_read_src_pos.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    zstore._lib.u4_zstd_read_src_pos.restype = ctypes.c_int


class V10EpochStreamer:
    """Zero-stall OpenMP shuffled-article & sequential-eval host prefetcher paired with IN-RAM O1-Zstd priors!"""

    def __init__(
        self,
        rows_u64: np.ndarray,           # [N_rows] uint64 view of 8-byte V10Row array (pinned in RAM!)
        doc_bounds: np.ndarray,         # [N_docs + 1] int64
        bod_u8: np.ndarray,             # [N_real] uint8 bodies.bin
        pu4_path: Optional[Path],
        pu4_ram: Optional[np.ndarray],  # Optional direct [N_real, 128] uint8 RAM array (for small/smoke tests)
        build_dir: Path,
        batch_size: int,
        seq_len: int,
        io_threads: int = 0,
        zstd_ram_headroom_gb: float = 9.0,
    ):
        self.rows_u64 = np.ascontiguousarray(rows_u64, dtype=np.uint64)
        self.doc_bounds = np.ascontiguousarray(doc_bounds, dtype=np.int64)
        self.bod_u8 = np.ascontiguousarray(bod_u8, dtype=np.uint8)
        self.n_rows = int(self.rows_u64.shape[0])
        self.n_docs = int(self.doc_bounds.shape[0] - 1)
        self.n_real = int(self.bod_u8.shape[0])
        self.B = int(batch_size)
        self.T = int(seq_len)
        nproc = os.cpu_count() or 4
        self.threads = int(io_threads) if int(io_threads) > 0 else min(8, max(4, nproc))
        self.pack_lib = compile_v10_pack_lib(build_dir)

        self.pu4_ram: Optional[np.ndarray] = pu4_ram
        self.zstore: Optional[U4ZstdRamStore] = None
        self.pu4_mm: Optional[np.ndarray] = None

        if self.pu4_ram is None and pu4_path is not None and pu4_path.is_file():
            file_sz = pu4_path.stat().st_size
            avail = _get_available_ram_bytes()
            if file_sz <= 256_000_000 or avail >= file_sz + int(12e9):
                t0 = time.perf_counter()
                self.pu4_ram = np.fromfile(pu4_path, dtype=np.uint8).reshape(self.n_real, 128)
                if file_sz > 256_000_000:
                    print(f"[v10-io] Preloaded raw u4 priors ({file_sz/1e9:.2f} GB) into RAM in {time.perf_counter()-t0:.1f}s!", flush=True)
            else:
                ram_cap = max(0, int(avail - int(zstd_ram_headroom_gb * 1e9)))
                self.zstore = U4ZstdRamStore.open_or_pack(
                    in_u4_path=pu4_path,
                    bod_arr=self.bod_u8,
                    build_dir=build_dir,
                    block_rows=4096,
                    zstd_level=3,
                    max_ram_bytes=ram_cap,
                    n_threads=self.threads,
                    verbose=1,
                )
                if self.zstore is not None:
                    _bind_u4_src_pos(self.zstore)
                    info = self.zstore.info()
                    pin_s = "100% IN-RAM!" if info["disk_overflow_bytes"] == 0 else f"{info['ram_pinned_bytes']/1e9:.2f}G RAM + {info['disk_overflow_bytes']/1e9:.2f}G disk"
                    print(f"[v10-io] O1-Zstd-RAM Store ACTIVE ({info['data_bytes']/1e9:.2f} GB, {pin_s}) | threads={self.threads}", flush=True)
                else:
                    self.pu4_mm = np.memmap(pu4_path, dtype=np.uint8, mode="r", shape=(self.n_real, 128))

        self._bg_pool = ThreadPoolExecutor(max_workers=1)
        self._lane_rows: Optional[np.ndarray] = None
        self._lane_docs: Optional[np.ndarray] = None
        self._lane_pos: Optional[np.ndarray] = None
        self._lane_len: int = 0
        self._total_micro_steps: int = 0

    def close(self) -> None:
        self._bg_pool.shutdown(wait=True)
        if self.zstore is not None:
            self.zstore.close()
            self.zstore = None

    def prepare_epoch(self, seed: int, shuffle_docs: bool = True, align_steps: int = 1) -> int:
        """Permute articles & pack into `B` balanced lanes (`<0.1s` in C++ OpenMP!). Returns exact # micro-steps."""
        if shuffle_docs:
            rng = np.random.default_rng(int(seed))
            perm = rng.permutation(self.n_docs).astype(np.int32)
        else:
            perm = np.arange(self.n_docs, dtype=np.int32)

        # Compute balanced lane length rounded up to `align_steps * T` (guaranteed zero truncation!)
        mean_lane = (self.n_rows + self.B - 1) // self.B
        max_doc = int(np.max(np.diff(self.doc_bounds))) if self.n_docs > 0 else 0
        raw_lane = mean_lane + max(max_doc, 16384) + 16384
        unit = max(1, int(align_steps)) * self.T
        lane_len = ((raw_lane + unit - 1) // unit) * unit

        if self._lane_rows is None or self._lane_rows.shape != (self.B, lane_len):
            self._lane_rows = np.empty((self.B, lane_len), dtype=np.int32)
            self._lane_docs = np.empty((self.B, lane_len), dtype=np.int32)
            self._lane_pos = np.empty((self.B, lane_len), dtype=np.int32)
        filled = np.zeros((self.B,), dtype=np.int64)

        self.pack_lib.v10_build_epoch_lanes(
            ctypes.c_void_p(self.rows_u64.ctypes.data),
            self.doc_bounds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int64(self.n_docs),
            ctypes.c_int32(self.B),
            ctypes.c_int64(lane_len),
            self._lane_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._lane_docs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._lane_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            filled.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        assert int(np.sum(filled)) == self.n_rows, (
            f"Lane packing truncated rows: filled={int(np.sum(filled))} != n_rows={self.n_rows}"
        )
        max_filled = int(np.max(filled))
        eff_lane = ((max_filled + unit - 1) // unit) * unit
        self._lane_len = min(lane_len, max(unit, eff_lane))
        self._total_micro_steps = self._lane_len // self.T
        return self._total_micro_steps

    def fetch_micro_block(self, step_start: int, n_steps: int) -> Tuple[np.ndarray, ...]:
        """Pack `n_steps` contiguous micro-batches `[n_steps, B, T]` + IN-RAM OpenMP `pu4` priors!"""
        B, T = self.B, self.T
        tok_in = np.empty((n_steps, B, T), dtype=np.int32)
        prev1 = np.empty((n_steps, B, T), dtype=np.int32)
        prev2 = np.empty((n_steps, B, T), dtype=np.int32)
        mb = np.empty((n_steps, B, T), dtype=np.int32)
        ml = np.empty((n_steps, B, T), dtype=np.int32)
        tgt = np.empty((n_steps, B, T), dtype=np.int32)
        lmask = np.empty((n_steps, B, T), dtype=np.uint8)
        dids = np.empty((n_steps, B, T), dtype=np.int32)
        posd = np.empty((n_steps, B, T), dtype=np.int32)
        spos = np.empty((n_steps, B, T), dtype=np.int32)

        assert self._lane_rows is not None
        self.pack_lib.v10_pack_super_block(
            ctypes.c_void_p(self.rows_u64.ctypes.data),
            self._lane_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._lane_docs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._lane_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(B),
            ctypes.c_int64(self._lane_rows.shape[1]),
            ctypes.c_int64(step_start * T),
            ctypes.c_int32(n_steps),
            ctypes.c_int32(T),
            tok_in.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            prev1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            prev2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            mb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ml.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            lmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            dids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            posd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            spos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )

        pu4 = np.zeros((n_steps, B, T, 128), dtype=np.uint8)
        if self.zstore is not None:
            rc = int(self.zstore._lib.u4_zstd_read_src_pos(
                self.zstore._handle,
                spos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(n_steps),
                ctypes.c_int32(B),
                ctypes.c_int32(T),
                pu4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(self.threads),
            ))
            if rc != 0:
                raise RuntimeError(f"u4_zstd_read_src_pos failed with rc={rc}")
        elif self.pu4_ram is not None or self.pu4_mm is not None:
            src_arr = self.pu4_ram if self.pu4_ram is not None else self.pu4_mm
            valid = spos >= 0
            if np.any(valid):
                pu4[valid] = src_arr[spos[valid]]

        return (tok_in, pu4, prev1, prev2, mb, ml, dids, posd, tgt, lmask)

    def submit_micro_block(self, step_start: int, n_steps: int):
        return self._bg_pool.submit(self.fetch_micro_block, step_start, n_steps)


# ============================================================================
# 2. Live TPU v5e-1 Roofline & HBM OOM-Safety Sweep (`--bench-only`)
# ============================================================================

def run_v10_tpu_roofline_sweep(real_bytes_ref: int = 397_864_579, row_mult: float = 1.08) -> None:
    """Benchmarks exact v10 configs on live TPU v5e-1 to pick the fastest OOM-safe (preset, remat, B, T, ga)!"""
    print("\n=== RUNNING SOLOMON-HYBRID v10 TPU v5e-1 ULTIMATE-SPEED ROOFLINE SWEEP ===", flush=True)
    total_rows_1gb = int(real_bytes_ref * row_mult)
    candidates = [
        # (name, preset, remat_mode, B, T, ga, kv_c, pad128, bs_sz, p_bm, kda_impl)
        ("D192_PALLAS_bm2_B32_T1K_ga16",   "v10_16L_D192", "none",      32, 1024, 16, 1024, True,  256, 2, "pallas"),
        ("D192_PALLAS_bm4_B32_T1K_ga16",   "v10_16L_D192", "none",      32, 1024, 16, 1024, True,  256, 4, "pallas"),
        ("D192_PALLAS_bm4_B32_T1K_bs128",  "v10_16L_D192", "none",      32, 1024, 16, 1024, True,  128, 4, "pallas"),
        ("D192_PALLAS_bm4_B32_T1K_noPad",  "v10_16L_D192", "none",      32, 1024, 16, 1024, False, 128, 4, "pallas"),
        ("D192_PALLAS_bm4_B64_T1K_ga8",    "v10_16L_D192", "none",      64, 1024,  8, 1024, False, 128, 4, "pallas"),
        ("D192_PALLAS_bm4_B64_T1K_rem",    "v10_16L_D192", "attn_only", 64, 1024,  8, 1024, True,  256, 4, "pallas"),
        ("D192_PALLAS_bm4_B32_T2K_ga8",    "v10_16L_D192", "none",      32, 2048,  8, 1024, True,  256, 4, "pallas"),
        ("D192_PALLAS_bm4_B32_T2K_noPad",  "v10_16L_D192", "none",      32, 2048,  8, 1024, False, 128, 4, "pallas"),
        ("D192_PALLAS_bm4_B64_T2K_rem",    "v10_16L_D192", "attn_only", 64, 2048,  4, 1024, False, 128, 4, "pallas"),
        ("D256_PALLAS_bm4_B32_T1K_ga16",   "v10_16L_D256", "none",      32, 1024, 16, 1024, False, 128, 4, "pallas"),
        ("D256_PALLAS_bm4_B32_T2K_rem",    "v10_16L_D256", "attn_only", 32, 2048,  8, 1024, False, 128, 4, "pallas"),
    ]
    old_bm_env = os.environ.get("V10_PALLAS_KDA_BM")
    for name, preset, remat, B, T, ga, kv_c, pad128, bs_sz, p_bm, k_impl in candidates:
        try:
            os.environ["V10_PALLAS_KDA_BM"] = str(p_bm)
            cfg = make_v10_preset(
                preset, remat_mode=remat, swa_cache_len=kv_c,
                splash_pad_head_128=pad128, splash_block_size=bs_sz, splash_bkv_compute=bs_sz,
                kda_impl=k_impl,
            )
            model = SolomonV10Model(cfg)
            key = jax.random.PRNGKey(0)
            # Tiny (1, 128) init avoids allocating full B*T init scratch buffers on HBM!
            z_i = jnp.zeros((1, 128), jnp.int32)
            u_i = jnp.zeros((1, 128, 128), jnp.uint8)
            p_i = jnp.arange(128, dtype=jnp.int32)[None, :]
            m_i = jnp.ones((1, 128), jnp.uint8)
            params = model.init(key, z_i, u_i, z_i, z_i, z_i, z_i, z_i, p_i, z_i, m_i)
            n_p = count_params_v10(params)
            tx = build_v10_optimizer(params, lr=5e-4, wd_muon=0.1, wd_adam=0.01)
            opt_st = tx.init(params)
            st0 = init_stream_state_v10(cfg, B)

            @jax.jit
            def _opt_step(p_in, o_in, s_in, mb_stack):
                def _micro(carry, mb):
                    g_acc, l_acc, m_acc, st_c = carry
                    ti, u4, p1, p2, m_b, m_l, dd, pd, tg, lm = mb
                    def _loss(pp):
                        l_bpb, n_st = model.apply(
                            pp, ti, u4, p1, p2, m_b, m_l, dd, pd, tg, lm,
                            stream_state=st_c, return_state=True,
                        )
                        return l_bpb, n_st
                    (lv, n_st), grads = jax.value_and_grad(_loss, has_aux=True)(p_in)
                    w_m = jnp.sum(lm.astype(jnp.float32))
                    g_acc = jax.tree_util.tree_map(lambda a, g: a + g.astype(jnp.float32), g_acc, grads)
                    return (g_acc, l_acc + lv * w_m, m_acc + w_m, n_st), None

                g_zero = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=jnp.float32), p_in)
                (g_sum, l_sum, m_sum, st_out), _ = jax.lax.scan(_micro, (g_zero, jnp.float32(0.0), jnp.float32(0.0), s_in), mb_stack)
                g_avg = jax.tree_util.tree_map(lambda g: g / float(ga), g_sum)
                upd, o_out = tx.update(g_avg, o_in, p_in)
                p_out = optax.apply_updates(p_in, upd)
                return p_out, o_out, st_out, l_sum / jnp.maximum(m_sum, 1.0)

            mb_dummy = (
                jnp.zeros((ga, B, T), jnp.int32),
                jnp.zeros((ga, B, T, 128), jnp.uint8),
                jnp.zeros((ga, B, T), jnp.int32),
                jnp.zeros((ga, B, T), jnp.int32),
                jnp.zeros((ga, B, T), jnp.int32),
                jnp.zeros((ga, B, T), jnp.int32),
                jnp.zeros((ga, B, T), jnp.int32),
                jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32)[None, None, :], (ga, B, T)),
                jnp.zeros((ga, B, T), jnp.int32),
                jnp.ones((ga, B, T), jnp.uint8),
            )
            t0 = time.perf_counter()
            params, opt_st, st0, lv = _opt_step(params, opt_st, st0, mb_dummy)
            jax.block_until_ready(lv)
            comp_s = time.perf_counter() - t0

            n_rep = 3
            t1 = time.perf_counter()
            for _ in range(n_rep):
                params, opt_st, st0, lv = _opt_step(params, opt_st, st0, mb_dummy)
            jax.block_until_ready(lv)
            ms_opt = 1000.0 * (time.perf_counter() - t1) / n_rep
            opt_toks = ga * B * T
            tok_s = opt_toks / (ms_opt / 1000.0)
            ep_min = (total_rows_1gb / tok_s) / 60.0
            tag = "[SUB-8m!!]" if ep_min < 8.0 else ("[SUB-10m!!]" if ep_min < 10.0 else "")
            print(
                f"  [{name:<31s} | {n_p/1e6:5.2f}M | optB={opt_toks//1024:4d}K] "
                f"comp={comp_s:4.1f}s | {ms_opt:6.1f}ms/opt | {tok_s/1e3:6.1f} ktok/s | "
                f"1GB={ep_min:5.2f}m/ep {tag}",
                flush=True,
            )
            del params, opt_st, st0, mb_dummy
        except Exception as exc:
            msg = str(exc).splitlines()[0][:240]
            print(f"  [{name:<31s}] FAILED: {msg}", flush=True)
    if old_bm_env is None:
        os.environ.pop("V10_PALLAS_KDA_BM", None)
    else:
        os.environ["V10_PALLAS_KDA_BM"] = old_bm_env


# ============================================================================
# 3. Compiled Training Step (Fused `lax.scan` Grad-Accum + Optional `c1_rate_v2`)
#    & Exact Sequential Full-Corpus Streaming Evaluator
# ============================================================================

def make_v10_train_fn(
    model: SolomonV10Model,
    tx: optax.GradientTransformation,
    grad_accum: int,
    qmax_map: Optional[Dict[str, Any]] = None,
    c1_lam_bpb: float = 0.0,
    c1_tau: float = 0.25,
):
    """Build fused TPU `jax.jit` optimizer step: `ga` micro-batches via `lax.scan` -> 1 FastMuon+AdamW step!"""
    qmax_j = None if qmax_map is None else {k: jnp.asarray(v, dtype=jnp.float32) for k, v in qmax_map.items()}
    use_c1 = (c1_lam_bpb > 0.0) and model.cfg.quant_enabled
    def_qmax = int(model.cfg.default_qmax)

    @jax.jit
    def train_opt_step(params, opt_state, stream_state, mb_stack, lr_val):
        # mb_stack: tuple of 10 arrays each `[ga, B, T, ...]`
        def _micro(carry, mb):
            g_acc, l_sum, m_sum, st_c = carry
            ti, u4, p1, p2, m_b, m_l, dd, pd, tg, lm = mb

            def _micro_loss(pp):
                bpb, n_st = model.apply(
                    pp, ti, u4, p1, p2, m_b, m_l, dd, pd, tg, lm,
                    stream_state=st_c, return_state=True, qmax_map=qmax_j,
                )
                return bpb, n_st

            (bpb_v, n_st), grads = jax.value_and_grad(_micro_loss, has_aux=True)(params)
            w_m = jnp.sum(lm.astype(jnp.float32))
            g_acc = jax.tree_util.tree_map(lambda a, g: a + g.astype(jnp.float32) * w_m, g_acc, grads)
            return (g_acc, l_sum + bpb_v * w_m, m_sum + w_m, n_st), None

        g_zero = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=jnp.float32), params)
        (g_sum, l_sum, m_sum, st_out), _ = jax.lax.scan(
            _micro, (g_zero, jnp.float32(0.0), jnp.float32(0.0), stream_state), mb_stack
        )
        inv_m = 1.0 / jnp.maximum(m_sum, 1.0)
        g_avg = jax.tree_util.tree_map(lambda g: g * inv_m, g_sum)
        data_bpb = l_sum * inv_m

        rate_bits = jnp.float32(0.0)
        if use_c1:
            def _rate_loss(pp):
                return compute_c1_soft_rate_bits_v10(pp, qmax_map=qmax_j, default_qmax=def_qmax, tau=c1_tau)
            rate_bits, g_rate = jax.value_and_grad(_rate_loss)(params)
            g_avg = jax.tree_util.tree_map(lambda gd, gr: gd + float(c1_lam_bpb) * gr.astype(jnp.float32), g_avg, g_rate)

        gn = optax.global_norm(g_avg)
        opt_state_lr = opt_state._replace(hyperparams={**opt_state.hyperparams, "lr": lr_val})
        updates, new_opt = tx.update(g_avg, opt_state_lr, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt, st_out, data_bpb, rate_bits, gn

    return train_opt_step


def evaluate_v10_streaming(
    model: SolomonV10Model,
    params: Any,
    streamer: V10EpochStreamer,
    qmax_map: Optional[Dict[str, Any]] = None,
    max_steps: int = 0,
    super_eval: int = 8,
) -> Tuple[float, float, int]:
    """Exact sequential streaming evaluation (`shuffle_docs=False`, continuous `stream_state`, `sum(loss_mask)==N_real`!).
    Returns `(exact_bpb, exact_bodies_mb, total_scored_bytes)`."""
    qmax_j = None if qmax_map is None else {k: jnp.asarray(v, dtype=jnp.float32) for k, v in qmax_map.items()}
    n_total = streamer.prepare_epoch(seed=0, shuffle_docs=False, align_steps=1)
    n_run = n_total if (max_steps <= 0 or max_steps >= n_total) else int(max_steps)

    @jax.jit
    def _eval_chunk(pp, st_in, mb_stack):
        def _step(carry, mb):
            st_c, bits_s, cnt_s = carry
            ti, u4, p1, p2, m_b, m_l, dd, pd, tg, lm = mb
            bpb_v, n_st = model.apply(
                pp, ti, u4, p1, p2, m_b, m_l, dd, pd, tg, lm,
                stream_state=st_c, return_state=True, qmax_map=qmax_j,
            )
            w_m = jnp.sum(lm.astype(jnp.float32))
            return (n_st, bits_s + bpb_v * w_m, cnt_s + w_m), None

        (st_o, b_o, c_o), _ = jax.lax.scan(_step, (st_in, jnp.float32(0.0), jnp.float32(0.0)), mb_stack)
        return st_o, b_o, c_o

    st = init_stream_state_v10(model.cfg, streamer.B)
    tot_bits = 0.0
    tot_cnt = 0.0

    # Async prefetch pipeline
    cur = 0
    k0 = min(super_eval, n_run - cur)
    fut = streamer.submit_micro_block(cur, k0) if k0 > 0 else None
    while cur < n_run:
        assert fut is not None
        mb = fut.result()
        cur_k = mb[0].shape[0]
        nxt = cur + cur_k
        if nxt < n_run:
            fut = streamer.submit_micro_block(nxt, min(super_eval, n_run - nxt))
        else:
            fut = None
        if cur_k == super_eval:
            st, b_c, c_c = _eval_chunk(params, st, mb)
            tot_bits += float(b_c)
            tot_cnt += float(c_c)
        else:
            # Handle tiny final tail without triggering new XLA compile for arbitrary length: pad with loss_mask=0!
            pad_k = super_eval - cur_k
            mb_pad = tuple(
                np.concatenate([arr, np.zeros((pad_k,) + arr.shape[1:], dtype=arr.dtype)], axis=0)
                for arr in mb
            )
            st, b_c, c_c = _eval_chunk(params, st, mb_pad)
            tot_bits += float(b_c)
            tot_cnt += float(c_c)
        cur = nxt

    bpb = tot_bits / max(1.0, tot_cnt)
    bodies_mb = (bpb * float(streamer.n_real)) / 8e6
    return bpb, bodies_mb, int(round(tot_cnt))


def run_v10_fisher_pass(
    model: SolomonV10Model,
    params: Any,
    streamer: V10EpochStreamer,
    n_batches: int = 32,
    grad_accum: int = 4,
) -> Any:
    """Compute diagonal Fisher `F = sum(grad^2)` over `n_batches` shuffled batches (`~15s` on TPU v5e-1!)."""
    n_tot = streamer.prepare_epoch(seed=9999, shuffle_docs=True, align_steps=grad_accum)
    n_b = min(int(n_batches), max(1, n_tot // grad_accum))

    @jax.jit
    def _fisher_step(pp, f_acc, st_in, mb_stack):
        def _micro(carry, mb):
            fc, st_c = carry
            ti, u4, p1, p2, m_b, m_l, dd, pd, tg, lm = mb
            def _loss(p_in):
                bpb_v, n_st = model.apply(
                    p_in, ti, u4, p1, p2, m_b, m_l, dd, pd, tg, lm,
                    stream_state=st_c, return_state=True,
                )
                return bpb_v, n_st
            (_, n_st), grads = jax.value_and_grad(_loss, has_aux=True)(pp)
            fc = jax.tree_util.tree_map(lambda a, g: a + jnp.square(g.astype(jnp.float32)), fc, grads)
            return (fc, n_st), None

        (f_out, st_out), _ = jax.lax.scan(_micro, (f_acc, st_in), mb_stack)
        return f_out, st_out

    f_tree = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=jnp.float32), params)
    st = init_stream_state_v10(model.cfg, streamer.B)
    t0 = time.perf_counter()
    for bi in range(n_b):
        mb = streamer.fetch_micro_block(bi * grad_accum, grad_accum)
        f_tree, st = _fisher_step(params, f_tree, st, mb)
    jax.block_until_ready(f_tree)
    print(f"[v10-fisher] Accumulated diagonal Fisher over {n_b}x{grad_accum} micro-batches in {time.perf_counter()-t0:.1f}s!", flush=True)
    return f_tree


# ============================================================================
# 4. Complete Phase Runner (MAIN BF16 -> FISHER -> QAT `c1_rate_v2` -> FP32 POLISH)
# ============================================================================

def run_phase_loop(
    phase_name: str,
    model: SolomonV10Model,
    params: Any,
    streamer: V10EpochStreamer,
    epochs: int,
    base_lr: float,
    lr_mode: str,
    warmup_frac: float,
    warmup_mult: float,
    final_mult: float,
    wd_muon: float,
    wd_adam: float,
    grad_accum: int,
    use_muon: bool,
    clip_norm: float,
    qmax_map: Optional[Dict[str, Any]],
    c1_lam_bpb: float,
    c1_tau: float,
    eval_every: int,
    probe_eval_steps: int,
    sides_mb: float,
    ckpt_path: Path,
    drive_dir: Optional[Path],
    seed_offset: int = 0,
    start_epoch: int = 1,
    total_plan_epochs: int = 0,
) -> Tuple[Any, float]:
    """Run one complete training phase (`MAIN`, `QAT`, or `FP32`) with async OpenMP prefetch & Drive mirroring."""
    tx = build_v10_optimizer(
        params, lr=base_lr, wd_muon=wd_muon, wd_adam=wd_adam,
        use_muon=use_muon, clip_norm=clip_norm,
    )
    opt_state = tx.init(params)
    train_step = make_v10_train_fn(
        model, tx, grad_accum=grad_accum, qmax_map=qmax_map,
        c1_lam_bpb=c1_lam_bpb, c1_tau=c1_tau,
    )

    plan_ep = total_plan_epochs if total_plan_epochs > 0 else epochs
    best_mb = float("inf")
    best_params = params

    print(
        f"\n>>> [{phase_name}] Params={count_params_v10(params):,} | ep={start_epoch}..{epochs} (plan={plan_ep}) | "
        f"B={streamer.B} T={streamer.T} ga={grad_accum} (optB={grad_accum*streamer.B*streamer.T//1024}K) | "
        f"lr={base_lr:.2e} ({lr_mode}, w_mult={warmup_mult}x -> {final_mult}x) | wd=({wd_muon}/{wd_adam}) | "
        f"c1_lam={c1_lam_bpb:.3e}",
        flush=True,
    )

    for ep in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        n_micro = streamer.prepare_epoch(seed=seed_offset + ep * 1337, shuffle_docs=True, align_steps=grad_accum)
        n_opt = max(1, n_micro // grad_accum)
        st = init_stream_state_v10(model.cfg, streamer.B)

        fut = streamer.submit_micro_block(0, grad_accum)
        log_every = max(1, n_opt // 4)
        ep_bpb_acc = 0.0
        ep_bpb_cnt = 0
        last_rate_mb = 0.0
        last_gn = 0.0
        cur_lr = base_lr

        for oi in range(n_opt):
            mb = fut.result()
            if oi + 1 < n_opt:
                fut = streamer.submit_micro_block((oi + 1) * grad_accum, grad_accum)

            frac = ((ep - 1) + float(oi) / float(n_opt)) / float(max(1, plan_ep))
            mult = v10_lr_multiplier(
                frac, mode=lr_mode, warmup_frac=warmup_frac,
                warmup_mult=warmup_mult, final_mult=final_mult,
            )
            cur_lr = base_lr * mult
            params, opt_state, st, bpb_v, rate_bits, gn = train_step(
                params, opt_state, st, mb, jnp.float32(cur_lr)
            )

            if (oi == 0 and ep == start_epoch) or ((oi + 1) % log_every == 0) or (oi + 1 == n_opt):
                bpb_f = float(bpb_v)
                gn_f = float(gn)
                rate_mb = float(rate_bits) / 8e6
                ep_bpb_acc += bpb_f
                ep_bpb_cnt += 1
                last_rate_mb = rate_mb
                last_gn = gn_f
                dt_now = max(1e-3, time.perf_counter() - ep_t0)
                mbs = ((oi + 1) * grad_accum * streamer.B * streamer.T / 1e6) / dt_now
                est_bod_mb = (bpb_f * float(streamer.n_real)) / 8e6
                tag_r = f" | rate={rate_mb:.3f}M" if c1_lam_bpb > 0.0 else ""
                if oi == 0 and ep == start_epoch:
                    print(
                        f"    [ep {ep:3d} st {oi+1:4d}/{n_opt}] XLA compiled+1 opt_step in {dt_now:.1f}s | "
                        f"batch={bpb_f:.4f} ({est_bod_mb:.2f}M bod){tag_r} | gn={gn_f:.2f} | lr={cur_lr:.2e}",
                        flush=True,
                    )
                else:
                    print(
                        f"    [ep {ep:3d} st {oi+1:4d}/{n_opt}] batch={bpb_f:.4f} ({est_bod_mb:.2f}M bod){tag_r} | "
                        f"gn={gn_f:.2f} | lr={cur_lr:.2e} | {mbs:.2f} Mrow/s",
                        flush=True,
                    )

        ep_dt = time.perf_counter() - ep_t0
        do_full_eval = (ep == epochs) or (eval_every > 0 and ep % eval_every == 0)
        ev_t0 = time.perf_counter()
        if do_full_eval:
            ev_bpb, ev_bod_mb, ev_cnt = evaluate_v10_streaming(
                model, params, streamer, qmax_map=qmax_map, max_steps=0,
            )
            ev_tag = f"EXACT-100% ({ev_cnt:,} B)"
        else:
            ev_bpb, ev_bod_mb, ev_cnt = evaluate_v10_streaming(
                model, params, streamer, qmax_map=qmax_map, max_steps=max(1, probe_eval_steps),
            )
            ev_tag = f"probe ({ev_cnt/1e6:.1f}M B)"
        ev_dt = time.perf_counter() - ev_t0

        pay_mb = ev_bod_mb + sides_mb
        w_info = ""
        cont_mb = 0.0
        if model.cfg.quant_enabled:
            aud = audit_v10_container_6pool(params, model.cfg, qmax_map=qmax_map)
            cont_mb = aud["np2_container_mb"]
            s_hp = pay_mb + 2.0 * cont_mb + BINARY_OVERHEAD_MB
            w_info = f" | W_np2={cont_mb:.3f}M ({aud['all_in_bpp']:.2f}bpp, z={aud['zero_sparsity_pct']:.0f}%) | S_HP={s_hp:.2f}M"

        improved = ev_bod_mb < best_mb
        if improved:
            best_mb = ev_bod_mb
            best_params = params
            meta = {
                "phase": phase_name,
                "epoch": ep,
                "plan_epochs": plan_ep,
                "eval_kind": ev_tag,
                "bodies_mb": round(ev_bod_mb, 4),
                "sides_mb": round(sides_mb, 4),
                "payload_mb": round(pay_mb, 4),
                "bpb": round(ev_bpb, 6),
                "lr": cur_lr,
                "container_mb": cont_mb,
            }
            save_params_ckpt(ckpt_path, params, meta, drive_dir=drive_dir)

        m_str = f"{int(ep_dt // 60)}m{int(ep_dt % 60):02d}s"
        mark = "[SAVED BEST]" if improved else ""
        print(
            f"  * [{phase_name} EP {ep:3d}/{epochs} in {m_str} | ev {ev_dt:.1f}s ({ev_tag})] "
            f"bod={ev_bod_mb:.3f}M ({ev_bpb:.5f} bpb) | Pay={pay_mb:.3f}M{w_info} | lr={cur_lr:.2e} {mark}",
            flush=True,
        )

    return best_params, best_mb


def main() -> None:
    ap = argparse.ArgumentParser(description="SOLOMON-HYBRID v10 TPU v5e-1 Runner")
    ap.add_argument("--preset", type=str, default="v10_16L_D192", choices=["v10_16L_D192", "v10_16L_D256", "v10_12L_D192", "v10_tiny_smoke"])
    ap.add_argument("--remat", type=str, default="none", choices=["none", "attn_only", "full"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--grad-accum", type=int, default=8, help="Micro-batches per FastMuon step (32*2048*8=512K, *16=1M!)")
    ap.add_argument("--swa-cache-len", type=int, default=1024)
    ap.add_argument("--no-splash-pad-128", action="store_true")
    ap.add_argument("--splash-block-size", type=int, default=256)
    ap.add_argument("--kda-impl", type=str, default="auto", choices=["auto", "pallas", "xla"])
    ap.add_argument("--pallas-bm", type=int, default=4, help="Multi-head ILP tile for Pallas KDA kernel (1, 2, or 4)")
    ap.add_argument("--no-prompts", action="store_true", help="Ablation: disable causal syn/z3/A2 prompts (keep Match+X=2+doc_ids)")
    ap.add_argument("--max-doc-bytes", type=int, default=16384)
    ap.add_argument("--bench-only", action="store_true", help="Run live TPU v5e-1 roofline sweep and exit")
    ap.add_argument("--smoke", action="store_true", help="Fast 1 MB synthetic CPU/TPU end-to-end smoke test")

    # Training schedule (`cmix-neif-2.0` exact defaults!)
    ap.add_argument("--main-epochs", type=int, default=100)
    ap.add_argument("--plan-epochs", type=int, default=0, help="Total LR schedule horizon (0 = main-epochs)")
    ap.add_argument("--start-epoch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4, help="Base LR (cold starts at 8x=4.0e-3 -> 5e-4 -> 1.25e-5!)")
    ap.add_argument("--lr-mode", type=str, default="cold", choices=["cold", "rewarm", "cosine", "flat"])
    ap.add_argument("--warmup-frac", type=float, default=0.333)
    ap.add_argument("--warmup-mult", type=float, default=8.0)
    ap.add_argument("--final-mult", type=float, default=0.025)
    ap.add_argument("--wd-muon", type=float, default=0.1)
    ap.add_argument("--wd-adam", type=float, default=0.01)
    ap.add_argument("--clip-norm", type=float, default=0.0, help="0.0 = zero gradient clipping (exact cmix-neif-2.0!)")
    ap.add_argument("--eval-every", type=int, default=10, help="Full 100% sequential streaming eval every K epochs")
    ap.add_argument("--probe-eval-steps", type=int, default=32, help="Fast sequential probe steps on non-full epochs")
    ap.add_argument("--resume-main", type=str, default="", help="Path to saved BF16 .npz checkpoint to resume")

    # Fisher + QAT `c1_rate_v2` + FP32 Polish (`1e-7`)
    ap.add_argument("--qat-epochs", type=int, default=32)
    ap.add_argument("--qat-lr", type=float, default=5e-4)
    ap.add_argument("--qat-remat", type=str, default="full", choices=["none", "attn_only", "full"])
    ap.add_argument("--fisher-batches", type=int, default=32)
    ap.add_argument("--fisher-budget", type=float, default=1.0, help="Rate budget vs uniform INT4 (1.0 -> ~3.7 MB W!)")
    ap.add_argument("--qat-hp-price", type=float, default=1.9, help="Data bits traded per weight bit (1.9 = cmix-neif-2.0!)")
    ap.add_argument("--qat-tau", type=float, default=0.25)
    ap.add_argument("--fp32-epochs", type=int, default=8)
    ap.add_argument("--fp32-lr", type=float, default=1e-7)

    # Paths & Drive Sync
    ap.add_argument("--v21-dir", type=str, default="")
    ap.add_argument("--work-dir", type=str, default="data_v10")
    ap.add_argument("--ppmd-u4-path", type=str, default="")
    ap.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/solomon_hybrid_v10_ckpts")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--io-threads", type=int, default=0)
    args = ap.parse_args()

    os.environ["V10_PALLAS_KDA_BM"] = str(args.pallas_bm)
    backend = jax.default_backend().upper()
    dev = jax.devices()[0]
    tag = args.tag or f"{args.preset}_{'prompt' if not args.no_prompts else 'raw'}_B{args.batch_size}_T{args.seq_len}_ga{args.grad_accum}"
    print("=" * 114, flush=True)
    print(f"SOLOMON-HYBRID v10 (EXACT cmix-neif-2.0 ARCHITECTURE + TPU v5e-1 TURBO) | JAX {jax.__version__}", flush=True)
    print(f"Hardware: {backend} ({dev.device_kind}) | Preset={args.preset} | Remat={args.remat} | B={args.batch_size} T={args.seq_len} ga={args.grad_accum} (optB={args.batch_size*args.seq_len*args.grad_accum//1024}K)", flush=True)
    print(f"Kernels: kda={args.kda_impl} (bm={args.pallas_bm}) | splash_bs={args.splash_block_size} pad128={not args.no_splash_pad_128}", flush=True)
    print(f"Schedule: MAIN={args.main_epochs}ep ({args.lr_mode} lr={args.lr:.1e}, {args.warmup_mult}x->1x->{args.final_mult}x, wd={args.wd_muon}/{args.wd_adam}) | QAT={args.qat_epochs}ep (c1_rate_v2) | FP32={args.fp32_epochs}ep ({args.fp32_lr:.0e})", flush=True)
    print("=" * 114, flush=True)

    # Quick TPU GEMM reference
    a_b = jnp.ones((4096, 4096), dtype=jnp.bfloat16)
    b_b = jnp.ones((4096, 4096), dtype=jnp.bfloat16)
    _ = jax.block_until_ready(a_b @ b_b)
    t0 = time.perf_counter()
    for _ in range(10):
        c_b = a_b @ b_b
    jax.block_until_ready(c_b)
    tflops = (10 * 2 * (4096 ** 3)) / max(1e-6, time.perf_counter() - t0) / 1e12
    print(f"[bench] Measured {backend} bfloat16 GEMM: {tflops:.2f} TFLOP/s", flush=True)

    if args.bench_only:
        run_v10_tpu_roofline_sweep()
        return

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_dir: Optional[Path] = None
    if args.drive_dir and Path(args.drive_dir).parent.exists():
        drive_dir = Path(args.drive_dir)
        drive_dir.mkdir(parents=True, exist_ok=True)
        print(f"[drive] Persistent Google Drive mirror ACTIVE -> {drive_dir}", flush=True)

    if args.smoke:
        # Synthetic V21.3-framed 256 KB buffer for fast end-to-end smoke validation
        rng = np.random.default_rng(7)
        pieces = []
        pieces.append(b"\x11nyc\x12\x1b\x60new york city\x0c")
        for i in range(55):
            pieces.append(f"\x11article_{i}\x12located in \x0bnew york city\x0c with repeated history facts and dates 199{i%10}. ".encode() * 6)
        pieces.append(b"\x11new york city\x12is a global city with repeated history facts and dates.\n==history==\nfounded 1624. " * 20)
        raw_b = b"\x00".join(pieces)
        bod_path = work_dir / "smoke_bodies.bin"
        bod_path.write_bytes(raw_b)
        bod_u8 = np.frombuffer(raw_b, dtype=np.uint8)
        pu4_ram = rng.integers(0, 256, size=(len(bod_u8), 128), dtype=np.uint8)
        rows_path, docs_path = ensure_v10_causal_dataset(bod_path, work_dir, enable_prompts=(not args.no_prompts), max_doc_bytes=2048)
        rows_u64 = np.fromfile(rows_path, dtype=np.uint64)
        doc_bounds = np.fromfile(docs_path, dtype=np.int64)
        streamer = V10EpochStreamer(rows_u64, doc_bounds, bod_u8, None, pu4_ram, work_dir / "bin", args.batch_size, args.seq_len, args.io_threads)
        sides_mb = 0.0
    else:
        v21_dir = _find_existing_v21_dir(args.v21_dir, work_dir)
        assert v21_dir is not None and (v21_dir / "bodies.bin").is_file(), (
            "V21.3 dataset not found! Pass --v21-dir /content/drive/MyDrive/hutter_sub100/enwik9_v21_prelm_1gb"
        )
        raw_bytes_total, sides_bytes = _read_v21_accounting(v21_dir, 0, -1)
        sides_mb = float(sides_bytes) / 1e6
        bod_sz = (v21_dir / "bodies.bin").stat().st_size
        tag_data = f"v21_{bod_sz // 1_000_000}m"
        local_bod = work_dir / f"{tag_data}_bodies.bin"
        v91_bod = Path("data_v91") / f"{tag_data}_bodies.bin"
        if not local_bod.is_file():
            if v91_bod.is_file() and v91_bod.stat().st_size == bod_sz:
                os.symlink(v91_bod.resolve(), local_bod)
                print(f"[v10-data] Reusing fast local SSD bodies -> {v91_bod}", flush=True)
            else:
                print(f"[v10-data] Staging {v21_dir / 'bodies.bin'} -> {local_bod}...", flush=True)
                shutil.copy2(v21_dir / "bodies.bin", local_bod)
        bod_u8 = np.fromfile(local_bod, dtype=np.uint8)
        print(
            f"[v10-data] V21.3 READY: bodies={len(bod_u8):,} B ({len(bod_u8)/1e6:.2f} MB) | "
            f"raw_total={raw_bytes_total:,} B | V21.3_sides={sides_mb:.3f} MB",
            flush=True,
        )

        # Locate or extract Full-256 PPMd O25 u4 priors (reuses cached v9.1 file or .o1zst immediately!)
        u4_name = f"{tag_data}_ppmdO25_m2048_full256_u4_sh.bin"
        pu4_cands = [
            Path(args.ppmd_u4_path) if args.ppmd_u4_path else Path(""),
            Path("data_v91") / u4_name,
            work_dir / u4_name,
            v21_dir / u4_name,
        ]
        pu4_path = next((p for p in pu4_cands if str(p) and p.is_file() and p.stat().st_size == len(bod_u8) * 128), None)
        if pu4_path is None:
            pu4_path = work_dir / u4_name
            bin_dir = work_dir / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            ppmd_exe = _compile_ppmd_byte_v91(bin_dir)
            subprocess.run([str(ppmd_exe), "--self-test"], check=True)
            print(f"[v10-data] Extracting {len(bod_u8):,} causal Full-256 u4 PPMd-O25 (2048 MB) rows -> {pu4_path}...", flush=True)
            tmp_u4 = pu4_path.with_suffix(".bin.tmp")
            subprocess.run([str(ppmd_exe), str(local_bod), str(tmp_u4), "25", "2048"], check=True)
            os.replace(tmp_u4, pu4_path)
        else:
            print(f"[v10-data] Reusing cached Full-256 PPMd O25 u4 priors: {pu4_path}", flush=True)

        rows_path, docs_path = ensure_v10_causal_dataset(
            local_bod, work_dir, enable_prompts=(not args.no_prompts), max_doc_bytes=args.max_doc_bytes
        )
        rows_u64 = np.fromfile(rows_path, dtype=np.uint64)
        doc_bounds = np.fromfile(docs_path, dtype=np.int64)
        streamer = V10EpochStreamer(
            rows_u64, doc_bounds, bod_u8, pu4_path, None, work_dir / "bin",
            args.batch_size, args.seq_len, args.io_threads,
        )

    # ------------------------------------------------------------------------
    # PHASE 1: MAIN BF16 TRAINING
    # ------------------------------------------------------------------------
    cfg_main = make_v10_preset(
        args.preset,
        remat_mode=args.remat,
        swa_cache_len=args.swa_cache_len,
        splash_pad_head_128=(not args.no_splash_pad_128),
        splash_block_size=args.splash_block_size,
        splash_bkv_compute=args.splash_block_size,
        kda_impl=args.kda_impl,
        dtype_str="bfloat16",
        quant_enabled=False,
    )
    model_main = SolomonV10Model(cfg_main)
    key = jax.random.PRNGKey(42)
    b0 = streamer.prepare_epoch(seed=1, shuffle_docs=False, align_steps=1)
    mb0 = streamer.fetch_micro_block(0, 1)
    ti0, u40, p10, p20, mb_0, ml_0, dd0, pd0, tg0, lm0 = [x[0] for x in mb0]
    params_main = model_main.init(key, ti0, u40, p10, p20, mb_0, ml_0, dd0, pd0, tg0, lm0)
    print(f"[v10-model] Initialized {args.preset}: {count_params_v10(params_main):,} params (exact cmix-neif-2.0 class!)", flush=True)

    if args.resume_main:
        params_main = load_params_ckpt(Path(args.resume_main), params_main)
        print(f"[v10-resume] Loaded BF16 weights from {args.resume_main}", flush=True)

    ckpt_main = work_dir / f"solomon_v10_{tag}_main_best.npz"
    if args.main_epochs >= args.start_epoch:
        params_main, best_bf16_mb = run_phase_loop(
            phase_name="S2_MAIN_BF16",
            model=model_main,
            params=params_main,
            streamer=streamer,
            epochs=args.main_epochs,
            base_lr=args.lr,
            lr_mode=args.lr_mode,
            warmup_frac=args.warmup_frac,
            warmup_mult=args.warmup_mult,
            final_mult=args.final_mult,
            wd_muon=args.wd_muon,
            wd_adam=args.wd_adam,
            grad_accum=args.grad_accum,
            use_muon=True,
            clip_norm=args.clip_norm,
            qmax_map=None,
            c1_lam_bpb=0.0,
            c1_tau=args.qat_tau,
            eval_every=args.eval_every,
            probe_eval_steps=args.probe_eval_steps,
            sides_mb=sides_mb,
            ckpt_path=ckpt_main,
            drive_dir=drive_dir,
            seed_offset=1000,
            start_epoch=args.start_epoch,
            total_plan_epochs=args.plan_epochs,
        )

    # ------------------------------------------------------------------------
    # PHASE 2: FISHER MIXED-PRECISION ALLOCATION + `c1_rate_v2` QAT COOLDOWN
    # ------------------------------------------------------------------------
    qmax_map: Optional[Dict[str, np.ndarray]] = None
    params_qat = None
    if args.qat_epochs > 0:
        f_tree = run_v10_fisher_pass(model_main, params_main, streamer, n_batches=args.fisher_batches, grad_accum=max(1, args.grad_accum // 2))
        qmax_map, f_sum = fisher_allocate_qmax_v10(
            params_main, f_tree, levels=(3, 7, 15), budget_mult=args.fisher_budget
        )
        print(f"[v10-fisher] Allocation: {json.dumps(f_sum)}", flush=True)
        qmax_path = work_dir / f"solomon_v10_{tag}_fisher_qmax.npz"
        np.savez(qmax_path, **qmax_map)
        if drive_dir is not None:
            mirror_to_drive(qmax_path, drive_dir)

        cfg_qat = make_v10_preset(
            args.preset,
            remat_mode=args.qat_remat,
            swa_cache_len=args.swa_cache_len,
            splash_pad_head_128=(not args.no_splash_pad_128),
            splash_block_size=args.splash_block_size,
            splash_bkv_compute=args.splash_block_size,
            kda_impl=args.kda_impl,
            dtype_str="bfloat16",
            quant_enabled=True,
        )
        model_qat = SolomonV10Model(cfg_qat)
        params_qat = bf16_to_qat_params_v10(params_main, cfg_qat, qmax_map=qmax_map)
        # Exact Hutter Prize bit exchange rate: `hp_price` data bits per weight bit!
        c1_lam_bpb = float(args.qat_hp_price) / float(max(1, streamer.n_real))
        ckpt_qat = work_dir / f"solomon_v10_{tag}_qat_best.npz"
        params_qat, _ = run_phase_loop(
            phase_name="S3_QAT_C1_RATE",
            model=model_qat,
            params=params_qat,
            streamer=streamer,
            epochs=args.qat_epochs,
            base_lr=args.qat_lr,
            lr_mode="cosine",
            warmup_frac=0.0,
            warmup_mult=1.0,
            final_mult=0.025,
            wd_muon=0.0,
            wd_adam=0.0,
            grad_accum=args.grad_accum,
            use_muon=True,
            clip_norm=args.clip_norm,
            qmax_map=qmax_map,
            c1_lam_bpb=c1_lam_bpb,
            c1_tau=args.qat_tau,
            eval_every=max(1, args.qat_epochs // 4),
            probe_eval_steps=args.probe_eval_steps,
            sides_mb=sides_mb,
            ckpt_path=ckpt_qat,
            drive_dir=drive_dir,
            seed_offset=50000,
        )

    # ------------------------------------------------------------------------
    # PHASE 3: EXACT `lr=1e-7 -> 1e-8` FP32 ACTIVATION POLISH (cmix-neif-2.0!)
    # ------------------------------------------------------------------------
    if args.fp32_epochs > 0 and params_qat is not None:
        cfg_fp32 = make_v10_preset(
            args.preset,
            remat_mode="full",
            swa_cache_len=args.swa_cache_len,
            splash_pad_head_128=(not args.no_splash_pad_128),
            dtype_str="float32",
            quant_enabled=True,
        )
        model_fp32 = SolomonV10Model(cfg_fp32)
        ckpt_fp32 = work_dir / f"solomon_v10_{tag}_fp32_best.npz"
        params_fp32, best_fp32_mb = run_phase_loop(
            phase_name="S4_FP32_POLISH",
            model=model_fp32,
            params=params_qat,
            streamer=streamer,
            epochs=args.fp32_epochs,
            base_lr=args.fp32_lr,
            lr_mode="cosine",
            warmup_frac=0.0,
            warmup_mult=1.0,
            final_mult=0.1,
            wd_muon=0.0,
            wd_adam=0.0,
            grad_accum=args.grad_accum,
            use_muon=True,
            clip_norm=args.clip_norm,
            qmax_map=qmax_map,
            c1_lam_bpb=0.0,
            c1_tau=args.qat_tau,
            eval_every=args.fp32_epochs,
            probe_eval_steps=args.probe_eval_steps,
            sides_mb=sides_mb,
            ckpt_path=ckpt_fp32,
            drive_dir=drive_dir,
            seed_offset=90000,
        )
        aud = audit_v10_container_6pool(params_fp32, cfg_fp32, qmax_map=qmax_map)
        final_s_hp = best_fp32_mb + sides_mb + 2.0 * aud["np2_container_mb"] + BINARY_OVERHEAD_MB
        print("=" * 114, flush=True)
        print(
            f"[v10 FINAL DEPLOYED AUDIT] bodies={best_fp32_mb:.3f}M + sides={sides_mb:.3f}M "
            f"+ 2*W_np2={2.0*aud['np2_container_mb']:.3f}M (W={aud['np2_container_mb']:.3f}M, {aud['all_in_bpp']:.2f} bpp) "
            f"+ bin={BINARY_OVERHEAD_MB:.2f}M => STANDALONE S_HP = {final_s_hp:.3f} MB!",
            flush=True,
        )
        print("=" * 114, flush=True)

    streamer.close()


if __name__ == "__main__":
    main()
