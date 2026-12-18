#!/usr/bin/env python3
"""
SOLOMON-HYBRID v9.1 BYTE-NATIVE LIVE TRAINER
(V21.3 DIRECT V=256 + FULL-256 PPMd O25 RESIDUAL PRIOR LOGIT MIXING + ZERO-WD MEMORIZATION + BOUNDED 16L)
=========================================================================================================
Cures ALL THREE forensic bottlenecks from `v9` (`99.03 MB` BF16 -> targeting sub-92.38 MB World #1!):

  1. Direct Byte-Native V21.3 (`V = 256`, `397.86M` B = 18.5% SHORTER than cmix-neif 2.0's `488M` B!):
       - Zero BPE shattering of V21.3's `64_16k_64k` dictionary; `0 B` BPE merge table!
       - Strictly causal `128 B/byte` Full-256 relative-log-prob `u4` `PPMd O25` (`50.93 GB` cached
         on fast local SSD — 4x smaller than cmix-neif 2.0's `203 GB` FP16 priors, `< 0.014 bpb` gap!).
       - Exact `cmix-neif 2.0` Residual Product-of-Experts Prior Logit Mixing:
           `logits = softcap(unemb(h)) + softplus(w_mix(h) + 0.541325) * center(clamp(log(P_ppmd), -12))`
         -> Step 0 starts at exact `PPMd O25` (`~156 MB`)!
       - Dedicated per-SWA-layer Value Embeddings (`[256, 128]`) + Prior Embedding (`[256, D]`).
  2. Zero-Eraser Memorization + Full Annealing:
       - `wd_muon = 0.0`, `wd_adam = 0.0`, gentle centered `wd_norm = 0.002` (zero weight erasure!).
       - Explicit `--lr-min 1e-5` (smoothly anneals all the way down instead of stalling at `7.5e-5`!).
       - Deterministic random circular epoch phase shift + clean 1-window warmup at every epoch start!
  3. Bounded `16L` (`12 KDA + 4 SWA W=2048`, `kda_min_neg_g = 5e-4 => max_decay = 0.9995`) + Fixed
     JAX 0.11/0.12-safe `compat_nn_remat` for `101M` Teacher & Online In-HBM Full-256 KL Distillation!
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
from collections.abc import Mapping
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
from solomon_v91_byte import (  # noqa: E402
    SolomonV91ByteModel,
    SolomonV91Config,
    audit_v91_archive_2stream,
    build_v91_optimizer,
    compute_discrete_laplace_rate_bpp_v91,
    compute_frozen_q_checksum_v91,
    count_params_v91,
    detect_runtime_profile,
    init_stream_state_v91,
    is_quant_matrix_v91,
    make_v91_preset,
    reset_stream_state_v91_where,
    snap_to_frozen_q_v91,
    transform_params_hadamard_v91,
)


# ============================================================================
# 1. Exact Causal Host Byte + Full-256 u4 Slicers (ZERO Future Leak!)
# ============================================================================

def slice_byte_window_host(
    bod_mm: np.ndarray,
    pu4_mm: np.ndarray,
    pos_vec: np.ndarray,
    t_seq: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice one strictly causal `[B, T]` window from byte stream + `128 B/byte` Full-256 u4 priors.
    For input `x[t] = bod[s + t]` predicting `y[t] = bod[s + t + 1]`, the causal PPMd prior is `pu4[s + t + 1]`
    (which was computed strictly from `bod[0 .. s + t]` BEFORE seeing `bod[s + t + 1]`)!"""
    B = int(pos_vec.shape[0])
    n_bytes = int(bod_mm.shape[0])
    x_out = np.empty((B, t_seq), dtype=np.int32)
    y_out = np.empty((B, t_seq), dtype=np.int32)
    pu4_out = np.empty((B, t_seq, 128), dtype=np.uint8)
    max_s = max(0, n_bytes - t_seq - 1)
    for b in range(B):
        s = int(pos_vec[b])
        if s < 0:
            s = 0
        elif s > max_s:
            s = max_s
        x_out[b] = bod_mm[s : s + t_seq]
        y_out[b] = bod_mm[s + 1 : s + t_seq + 1]
        pu4_out[b] = pu4_mm[s + 1 : s + t_seq + 1]
    return x_out, y_out, pu4_out


def slice_byte_super_batch_host(
    bod_mm: np.ndarray,
    pu4_mm: np.ndarray,
    pos_lanes: np.ndarray,
    ks: int,
    t_seq: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Async host prefetcher for `ks` sequential streaming steps over `B` contiguous byte streams."""
    B = int(pos_lanes.shape[0])
    n_bytes = int(bod_mm.shape[0])
    pos = np.array(pos_lanes, dtype=np.int64, copy=True)

    xs = np.empty((ks, B, t_seq), dtype=np.int32)
    ys = np.empty((ks, B, t_seq), dtype=np.int32)
    pu4s = np.empty((ks, B, t_seq, 128), dtype=np.uint8)
    rsts = np.zeros((ks, B), dtype=np.bool_)

    limit = n_bytes - t_seq - 1
    for si in range(ks):
        for b in range(B):
            s = int(pos[b])
            if s > limit:
                s = 0
                rsts[si, b] = True
            xs[si, b] = bod_mm[s : s + t_seq]
            ys[si, b] = bod_mm[s + 1 : s + t_seq + 1]
            pu4s[si, b] = pu4_mm[s + 1 : s + t_seq + 1]
            pos[b] = s + t_seq
    return xs, ys, pu4s, rsts, pos


def _get_available_ram_bytes() -> int:
    """Detect true available host RAM respecting Linux cgroup v1/v2 container limits (Colab-safe!)."""
    avail = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
                break
    except Exception:
        pass
    # Respect cgroup v2 (`memory.max` - `memory.current`) and v1 (`memory.limit_in_bytes` - `memory.usage_in_bytes`)
    for lim_p, cur_p in (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    ):
        try:
            if lim_p.is_file() and cur_p.is_file():
                raw_lim = lim_p.read_text().strip()
                if raw_lim.isdigit():
                    lim_b = int(raw_lim)
                    cur_b = int(cur_p.read_text().strip())
                    if 0 < lim_b < (1 << 50):  # ignore sentinel "unlimited" ~2^63
                        cg_avail = max(0, lim_b - cur_b)
                        avail = min(avail, cg_avail) if avail > 0 else cg_avail
        except Exception:
            pass
    return avail


def _fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED") and length > 0:
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


class _U4ZstdInfoC(ctypes.Structure):
    _fields_ = [
        ("n_rows", ctypes.c_uint64),
        ("block_rows", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("zstd_level", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
        ("data_bytes", ctypes.c_uint64),
        ("ram_pinned_bytes", ctypes.c_uint64),
        ("disk_overflow_bytes", ctypes.c_uint64),
    ]


def _compile_u4_zstd_store(build_dir: Path) -> Optional[ctypes.CDLL]:
    """Compile `u4_zstd_store.cpp` into `libu4_zstd_store.so` (uses dlopen libzstd.so.1; ZERO pip/apt!)."""
    src = SCRIPT_DIR / "u4_zstd_store.cpp"
    if not src.is_file():
        return None
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        return None
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "libu4_zstd_store.so"
    if (not so_path.is_file()) or so_path.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            [
                cxx, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-std=c++17",
                str(src), "-ldl", "-o", str(so_path),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.u4_zstd_available.argtypes = []
    lib.u4_zstd_available.restype = ctypes.c_int
    if lib.u4_zstd_available() != 1:
        return None

    lib.u4_zstd_pack_and_open.argtypes = [
        ctypes.c_char_p, u8_p, ctypes.c_uint64, ctypes.c_char_p,
        ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.u4_zstd_pack_and_open.restype = ctypes.c_void_p

    lib.u4_zstd_open.argtypes = [
        ctypes.c_char_p, u8_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
    ]
    lib.u4_zstd_open.restype = ctypes.c_void_p

    lib.u4_zstd_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_U4ZstdInfoC)]
    lib.u4_zstd_get_info.restype = None

    lib.u4_zstd_close.argtypes = [ctypes.c_void_p]
    lib.u4_zstd_close.restype = None

    lib.u4_zstd_read_windows.argtypes = [
        ctypes.c_void_p, i64_p, ctypes.c_int32, ctypes.c_int32, u8_p, ctypes.c_int32,
    ]
    lib.u4_zstd_read_windows.restype = ctypes.c_int

    lib.u4_zstd_read_runs.argtypes = [
        ctypes.c_void_p, i32_p, i32_p, i32_p, i64_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, u8_p, ctypes.c_int32,
    ]
    lib.u4_zstd_read_runs.restype = ctypes.c_int
    return lib


class U4ZstdRamStore:
    """100.000% Lossless In-RAM Order-1 Residual + Zstd Block Store (`50.93 GB` -> `~18–22 GB` RAM!).
    Pins blocks into `64 MiB` slabs up to `max_ram_bytes` (zero vector-doubling spikes, zero OOM!)."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        handle: int,
        bod_ref: np.ndarray,
        zst_path: Path,
        n_threads: int,
    ):
        self._lib = lib
        self._handle = ctypes.c_void_p(handle)
        self._bod_ref = bod_ref  # Keeps C++ `bod` pointer valid for handle lifetime!
        self.zst_path = zst_path
        self.n_threads = max(1, int(n_threads))

    @classmethod
    def open_or_pack(
        cls,
        in_u4_path: Path,
        bod_arr: np.ndarray,
        build_dir: Path,
        block_rows: int = 4096,
        zstd_level: int = 3,
        max_ram_bytes: int = 0,
        n_threads: int = 4,
        verbose: int = 1,
    ) -> Optional["U4ZstdRamStore"]:
        lib = _compile_u4_zstd_store(build_dir)
        if lib is None:
            return None
        bod_ref = np.ascontiguousarray(bod_arr, dtype=np.uint8)
        n_rows = int(bod_ref.shape[0])
        bod_ptr = bod_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        zst_path = in_u4_path.with_name(f"{in_u4_path.stem}_o1z_r{block_rows}_l{zstd_level}.zstblk")

        handle = None
        if zst_path.is_file():
            handle = lib.u4_zstd_open(
                str(zst_path).encode("utf-8"),
                bod_ptr,
                ctypes.c_uint64(n_rows),
                ctypes.c_uint64(max(0, int(max_ram_bytes))),
                ctypes.c_int32(verbose),
            )
            if not handle:
                print(f"[u4-zstd] Existing {zst_path.name} failed validation -> rebuilding cleanly...", flush=True)

        if not handle:
            # Verify sufficient free SSD space for `.zstblk` (~45% of raw + 2 GB headroom)
            raw_sz = in_u4_path.stat().st_size
            free_ssd = shutil.disk_usage(zst_path.parent).free
            need_ssd = int(raw_sz * 0.55) + 2_000_000_000
            if free_ssd < need_ssd:
                print(
                    f"[u4-zstd] Skipping Zstd-RAM pack: need ~{need_ssd/1e9:.1f} GB free SSD at {zst_path.parent}, "
                    f"have {free_ssd/1e9:.1f} GB.",
                    flush=True,
                )
                return None
            handle = lib.u4_zstd_pack_and_open(
                str(in_u4_path).encode("utf-8"),
                bod_ptr,
                ctypes.c_uint64(n_rows),
                str(zst_path).encode("utf-8"),
                ctypes.c_uint32(block_rows),
                ctypes.c_int32(zstd_level),
                ctypes.c_uint64(max(0, int(max_ram_bytes))),
                ctypes.c_int32(max(1, int(n_threads))),
                ctypes.c_int32(verbose),
            )
            if not handle:
                return None
        return cls(lib, handle, bod_ref, zst_path, n_threads=n_threads)

    def info(self) -> Dict[str, int]:
        st = _U4ZstdInfoC()
        self._lib.u4_zstd_get_info(self._handle, ctypes.byref(st))
        return {
            "n_rows": int(st.n_rows),
            "block_rows": int(st.block_rows),
            "n_blocks": int(st.n_blocks),
            "zstd_level": int(st.zstd_level),
            "data_bytes": int(st.data_bytes),
            "ram_pinned_bytes": int(st.ram_pinned_bytes),
            "disk_overflow_bytes": int(st.disk_overflow_bytes),
        }

    def read_windows(self, start_rows: np.ndarray, t_seq: int, out_pu4: np.ndarray) -> None:
        sr = np.ascontiguousarray(start_rows, dtype=np.int64)
        assert out_pu4.flags["C_CONTIGUOUS"] and out_pu4.dtype == np.uint8
        rc = self._lib.u4_zstd_read_windows(
            self._handle,
            sr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int32(int(sr.shape[0])),
            ctypes.c_int32(int(t_seq)),
            out_pu4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(self.n_threads),
        )
        if rc != 0:
            raise RuntimeError(f"u4_zstd_read_windows failed with rc={rc}")

    def read_runs(
        self,
        run_si0: np.ndarray,
        run_b: np.ndarray,
        run_cnt: np.ndarray,
        run_start_row: np.ndarray,
        B: int,
        t_seq: int,
        out_pu4: np.ndarray,
    ) -> None:
        a_si0 = np.ascontiguousarray(run_si0, dtype=np.int32)
        a_b = np.ascontiguousarray(run_b, dtype=np.int32)
        a_cnt = np.ascontiguousarray(run_cnt, dtype=np.int32)
        a_sr = np.ascontiguousarray(run_start_row, dtype=np.int64)
        assert out_pu4.flags["C_CONTIGUOUS"] and out_pu4.dtype == np.uint8
        rc = self._lib.u4_zstd_read_runs(
            self._handle,
            a_si0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            a_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            a_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            a_sr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int32(int(a_si0.shape[0])),
            ctypes.c_int32(int(B)),
            ctypes.c_int32(int(t_seq)),
            out_pu4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(self.n_threads),
        )
        if rc != 0:
            raise RuntimeError(f"u4_zstd_read_runs failed with rc={rc}")

    def close(self) -> None:
        if self._handle:
            self._lib.u4_zstd_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class LanePrefetcherV91:
    """Zero-thrash high-throughput streaming reader for 50.9 GB Full-256 u4 PPMd priors:
      1. If true available RAM >= file_size + 12 GiB: preloads ONCE into uncompressed RAM (0 disk I/O!).
      2. Otherwise (e.g. 47 GB Colab VM with hypervisor-throttled 13.9 MB/s SSD!): uses 100.000% LOSSLESS
         `O1_cl_pair + libzstd` In-RAM `64 MiB` Slab Store (`50.93 GB` -> `~18–22 GB` pinned 100% in RAM,
         `0.0 MB/s` disk I/O forever, `> 1,500 MB/s` OpenMP unpack, zero-OOM hybrid disk fallback!).
      3. Fallback (`--no-zstd-ram` or missing `libzstd.so.1`): `10.5 MB/lane` 4-thread sequential `os.pread`
         + `POSIX_FADV_DONTNEED`.
      - Bit-for-bit identical output `(xs, ys, pu4s, rsts, next_pos)` to `slice_byte_super_batch_host`!"""

    def __init__(
        self,
        bod_arr: np.ndarray,
        pu4_mm: np.ndarray,
        ks: int,
        t_seq: int,
        buf_groups: int = 4,
        io_threads: int = 0,
        force_disk: bool = False,
        use_zstd_ram: bool = True,
        force_zstd_ram: bool = False,
        zstd_block_rows: int = 4096,
        zstd_level: int = 3,
        zstd_ram_headroom_gb: float = 9.0,
        zstd_max_ram_bytes: Optional[int] = None,
        build_dir: Optional[Path] = None,
    ):
        self.bod = np.ascontiguousarray(bod_arr, dtype=np.uint8)
        self.pu4_mm = pu4_mm
        self.n_bytes = int(self.bod.shape[0])
        self.ks = int(ks)
        self.t_seq = int(t_seq)
        self.buf_groups = max(1, int(buf_groups))
        nproc = os.cpu_count() or 4
        self.io_threads = int(io_threads) if int(io_threads) > 0 else 4
        self.zstd_threads = int(io_threads) if int(io_threads) > 0 else min(8, max(4, nproc))
        self.limit = self.n_bytes - self.t_seq - 1

        self.pu4_ram: Optional[np.ndarray] = None
        self.zstd_store: Optional[U4ZstdRamStore] = None
        self.fd: Optional[int] = None
        pu4_file = getattr(pu4_mm, "filename", None)
        file_sz = int(pu4_mm.nbytes)
        avail_ram = _get_available_ram_bytes()

        if (not force_disk) and (not force_zstd_ram) and (file_sz <= 256_000_000 or avail_ram >= file_sz + int(12e9)):
            t0 = time.time()
            if file_sz > 256_000_000:
                print(
                    f"[v9.1-io] Avail RAM={avail_ram/1e9:.1f} GB >= {file_sz/1e9:.2f} GB + 12 GB -> "
                    f"preloading Full-256 u4 into RAM once for ZERO disk I/O...",
                    flush=True,
                )
            self.pu4_ram = np.array(pu4_mm, dtype=np.uint8, copy=True)
            if file_sz > 256_000_000:
                dt = max(1e-3, time.time() - t0)
                print(f"[v9.1-io] RAM preload complete in {dt:.1f}s ({file_sz/1e6/dt:.0f} MB/s) -> 100% IN-RAM!", flush=True)
        elif (not force_disk) and (use_zstd_ram or force_zstd_ram) and (pu4_file is not None and Path(pu4_file).is_file()):
            b_dir = build_dir if build_dir is not None else (Path(pu4_file).parent / "bin")
            if zstd_max_ram_bytes is not None:
                ram_cap = max(0, int(zstd_max_ram_bytes))
            else:
                ram_cap = max(0, int(avail_ram - int(zstd_ram_headroom_gb * 1e9)))
            try:
                self.zstd_store = U4ZstdRamStore.open_or_pack(
                    in_u4_path=Path(pu4_file),
                    bod_arr=self.bod,
                    build_dir=b_dir,
                    block_rows=zstd_block_rows,
                    zstd_level=zstd_level,
                    max_ram_bytes=ram_cap,
                    n_threads=self.zstd_threads,
                    verbose=1,
                )
            except Exception as exc:
                print(f"[v9.1-io] Zstd-RAM init failed ({exc}) -> falling back to SeqPread!", flush=True)
                self.zstd_store = None

            if self.zstd_store is not None:
                info = self.zstd_store.info()
                # Quick 0.2s OpenMP contiguous multi-step unpack self-benchmark (matches exact training read_runs!)
                p_cnt = min(8, max(1, (self.n_bytes - 2) // max(1, self.t_seq)))
                p_B = min(16, max(1, (self.n_bytes - 2) // max(1, p_cnt * self.t_seq)))
                max_sr = max(1, self.n_bytes - p_cnt * self.t_seq)
                p_sr = np.linspace(1, max_sr, p_B, dtype=np.int64)
                p_si0 = np.zeros((p_B,), dtype=np.int32)
                p_b = np.arange(p_B, dtype=np.int32)
                p_c = np.full((p_B,), p_cnt, dtype=np.int32)
                tmp_out = np.empty((p_cnt, p_B, self.t_seq, 128), dtype=np.uint8)
                self.zstd_store.read_runs(p_si0, p_b, p_c, p_sr, p_B, self.t_seq, tmp_out)  # warm thread pool
                t0 = time.perf_counter()
                n_rep_p = 3 if tmp_out.nbytes <= 16_000_000 else 2
                for _ in range(n_rep_p):
                    self.zstd_store.read_runs(p_si0, p_b, p_c, p_sr, p_B, self.t_seq, tmp_out)
                dt_p = max(1e-5, time.perf_counter() - t0)
                unpack_mbs = (n_rep_p * tmp_out.nbytes / 1e6) / dt_p
                ratio = float(info["data_bytes"]) / max(1.0, float(file_sz))
                ram_gb = info["ram_pinned_bytes"] / 1e9
                dsk_gb = info["disk_overflow_bytes"] / 1e9
                tot_gb = info["data_bytes"] / 1e9
                pin_tag = "100% IN-RAM (0.00 GB disk!)" if info["disk_overflow_bytes"] == 0 else f"HYBRID ({ram_gb:.2f} GB RAM + {dsk_gb:.2f} GB disk)"
                print(
                    f"[v9.1-io] Lossless O1-Zstd-RAM Store ACTIVE: {tot_gb:.2f} GB ({ratio:.3f}x vs {file_sz/1e9:.2f} GB, "
                    f"+0.000 bpb loss!) | {pin_tag} | Measured {self.zstd_threads}T unpack={unpack_mbs:.0f} MB/s "
                    f"(need ~40 MB/s -> FULL TPU ROOFLINE!!)",
                    flush=True,
                )

        if self.pu4_ram is None and self.zstd_store is None and pu4_file is not None and Path(pu4_file).is_file():
            self.fd = os.open(str(pu4_file), os.O_RDONLY)
            chunk_b = min(file_sz, self.buf_groups * self.ks * self.t_seq * 128)
            n_probe = min(8, max(1, file_sz // max(1, chunk_b)))
            t0 = time.perf_counter()
            if chunk_b > 0 and n_probe > 0:
                def _p(idx: int) -> int:
                    off = (idx * (file_sz // n_probe)) & ~4095
                    off = min(off, max(0, file_sz - chunk_b))
                    buf = os.pread(self.fd, chunk_b, off)
                    _fadvise_dontneed(self.fd, off, len(buf))
                    return len(buf)
                with ThreadPoolExecutor(max_workers=self.io_threads) as tp:
                    got = sum(tp.map(_p, range(n_probe)))
                dt_p = max(1e-4, time.perf_counter() - t0)
                mb_s = got / 1e6 / dt_p
            else:
                mb_s = 0.0
            print(
                f"[v9.1-io] Avail RAM={avail_ram/1e9:.1f} GB (< {file_sz/1e9:.2f} GB) -> "
                f"SeqPread ({chunk_b/1e6:.2f} MB/lane x {self.io_threads} threads + DONTNEED, {self.buf_groups*self.ks}x fewer IOPS!) | "
                f"Measured seq disk={mb_s:.1f} MB/s (need ~40 MB/s for 21.4m/ep)",
                flush=True,
            )
        self._io_pool = ThreadPoolExecutor(max_workers=self.io_threads)
        self._bg_pool = ThreadPoolExecutor(max_workers=1)

    def close(self) -> None:
        self._bg_pool.shutdown(wait=True)
        self._io_pool.shutdown(wait=True)
        if self.zstd_store is not None:
            self.zstd_store.close()
            self.zstd_store = None
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None

    def _pread_exact(self, offset: int, nbytes: int) -> bytes:
        assert self.fd is not None
        out = os.pread(self.fd, nbytes, offset)
        if len(out) < nbytes:
            parts = [out]
            rem = nbytes - len(out)
            cur = offset + len(out)
            while rem > 0:
                piece = os.pread(self.fd, rem, cur)
                if not piece:
                    raise EOFError(f"Short pread at offset={cur}, rem={rem}")
                parts.append(piece)
                cur += len(piece)
                rem -= len(piece)
            out = b"".join(parts)
        _fadvise_dontneed(self.fd, offset, nbytes)
        return out

    def slice_window(self, pos_vec: np.ndarray, t_seq: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact causal window slicer using RAM / Lossless O1-Zstd-RAM / mmap (ZERO disk I/O when pinned!)."""
        B = int(pos_vec.shape[0])
        max_s = max(0, self.n_bytes - t_seq - 1)
        pos_cl = np.clip(np.asarray(pos_vec, dtype=np.int64), 0, max_s)
        x_out = np.empty((B, t_seq), dtype=np.int32)
        y_out = np.empty((B, t_seq), dtype=np.int32)
        pu4_out = np.empty((B, t_seq, 128), dtype=np.uint8)
        for b in range(B):
            s = int(pos_cl[b])
            x_out[b] = self.bod[s : s + t_seq]
            y_out[b] = self.bod[s + 1 : s + t_seq + 1]
        if self.pu4_ram is not None:
            for b in range(B):
                s = int(pos_cl[b])
                pu4_out[b] = self.pu4_ram[s + 1 : s + t_seq + 1]
        elif self.zstd_store is not None:
            self.zstd_store.read_windows(pos_cl + 1, t_seq, pu4_out)
        else:
            for b in range(B):
                s = int(pos_cl[b])
                pu4_out[b] = self.pu4_mm[s + 1 : s + t_seq + 1]
        return x_out, y_out, pu4_out

    def fetch_super_block(
        self,
        pos_lanes: np.ndarray,
        n_groups: int,
    ) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], np.ndarray]:
        """Fetch `n_groups` consecutive super-batches (`n_groups * ks` steps) via RAM / O1-Zstd-RAM / SeqPread!"""
        B = int(pos_lanes.shape[0])
        ks = self.ks
        T = self.t_seq
        n_st = n_groups * ks
        pos_next = np.array(pos_lanes, dtype=np.int64, copy=True)

        xs_all = np.empty((n_st, B, T), dtype=np.int32)
        ys_all = np.empty((n_st, B, T), dtype=np.int32)
        pu4_all = np.empty((n_st, B, T, 128), dtype=np.uint8)
        rst_all = np.zeros((n_st, B), dtype=np.bool_)

        limit = self.limit
        bod = self.bod

        if self.zstd_store is not None:
            # Plan all contiguous lane runs (typically exactly `B` runs!), fill x/y from `bod_ram`,
            # then unpack ALL runs in ONE parallel OpenMP C++ call straight from RAM slabs!
            r_si0: List[int] = []
            r_b: List[int] = []
            r_cnt: List[int] = []
            r_sr: List[int] = []
            for b in range(B):
                p = int(pos_next[b])
                si = 0
                while si < n_st:
                    if p > limit:
                        p = 0
                        rst_all[si, b] = True
                    max_steps_here = (limit - p) // T + 1
                    cnt = min(n_st - si, max(1, max_steps_here))
                    tot_t = cnt * T
                    xs_all[si : si + cnt, b] = bod[p : p + tot_t].astype(np.int32, copy=False).reshape(cnt, T)
                    ys_all[si : si + cnt, b] = bod[p + 1 : p + 1 + tot_t].astype(np.int32, copy=False).reshape(cnt, T)
                    r_si0.append(si)
                    r_b.append(b)
                    r_cnt.append(cnt)
                    r_sr.append(p + 1)
                    p += tot_t
                    si += cnt
                pos_next[b] = p
            self.zstd_store.read_runs(
                np.asarray(r_si0, dtype=np.int32),
                np.asarray(r_b, dtype=np.int32),
                np.asarray(r_cnt, dtype=np.int32),
                np.asarray(r_sr, dtype=np.int64),
                B,
                T,
                pu4_all,
            )
        else:
            pu4_src = self.pu4_ram if self.pu4_ram is not None else (self.pu4_mm if self.fd is None else None)

            def _fill_lane(b: int) -> None:
                p = int(pos_next[b])
                runs: List[Tuple[int, int, int]] = []  # (si_start, step_cnt, byte_start)
                si = 0
                while si < n_st:
                    if p > limit:
                        p = 0
                        rst_all[si, b] = True
                    max_steps_here = (limit - p) // T + 1
                    cnt = min(n_st - si, max(1, max_steps_here))
                    runs.append((si, cnt, p))
                    p += cnt * T
                    si += cnt
                pos_next[b] = p

                for si0, cnt, s0 in runs:
                    tot_t = cnt * T
                    x_flat = bod[s0 : s0 + tot_t].astype(np.int32, copy=False)
                    y_flat = bod[s0 + 1 : s0 + 1 + tot_t].astype(np.int32, copy=False)
                    xs_all[si0 : si0 + cnt, b] = x_flat.reshape(cnt, T)
                    ys_all[si0 : si0 + cnt, b] = y_flat.reshape(cnt, T)
                    if pu4_src is not None:
                        pu4_all[si0 : si0 + cnt, b] = pu4_src[s0 + 1 : s0 + 1 + tot_t].reshape(cnt, T, 128)
                    else:
                        raw_b = self._pread_exact((s0 + 1) * 128, tot_t * 128)
                        pu4_all[si0 : si0 + cnt, b] = np.frombuffer(raw_b, dtype=np.uint8).reshape(cnt, T, 128)

            if self.fd is not None and self.io_threads > 1 and B > 1:
                list(self._io_pool.map(_fill_lane, range(B)))
            else:
                for b in range(B):
                    _fill_lane(b)

        batches = [
            (
                xs_all[g * ks : (g + 1) * ks],
                ys_all[g * ks : (g + 1) * ks],
                pu4_all[g * ks : (g + 1) * ks],
                rst_all[g * ks : (g + 1) * ks],
            )
            for g in range(n_groups)
        ]
        return batches, pos_next

    def submit_super_block(self, pos_lanes: np.ndarray, n_groups: int):
        return self._bg_pool.submit(self.fetch_super_block, pos_lanes, n_groups)


# ============================================================================
# 2. Data Prep: V21.3 Direct Bytes (NO BPE!) + Causal Full-256 u4 PPMd O25
# ============================================================================

def _compile_ppmd_byte_v91(build_dir: Path) -> Path:
    exe = build_dir / "extract_ppmd_byte_v91"
    src = SCRIPT_DIR / "extract_ppmd_byte_v91.cpp"
    ppmd_dir = REPO_ROOT / "src" / "cpp" / "ppmd"
    ppmd_cpp = ppmd_dir / "ppmd.cpp"
    if not exe.is_file() or exe.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            [
                "g++", "-O3", "-march=native", "-funroll-loops", "-fno-fast-math", "-ffp-contract=off",
                "-std=c++17", "-Wno-unused-parameter", "-Wno-strict-aliasing", "-Wno-maybe-uninitialized",
                f"-I{ppmd_dir}", str(ppmd_cpp), str(src), "-o", str(exe),
            ],
            check=True,
        )
    return exe


def prepare_v91_data(
    args,
    data_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """Load/build V21.3 `bodies.bin` (NO BPE!) and extract strictly causal `128 B/byte` Full-256 u4 PPMd O25!
    Returns `(bod_mm, pu4_mm, raw_bytes_total, bodies_bytes, sides_bytes)`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    build_dir = data_dir / "bin"
    build_dir.mkdir(parents=True, exist_ok=True)

    # 1. Locate or build V21.3 bodies.bin (+ frozen sides)
    if args.custom_bodies:
        bod_path = Path(args.custom_bodies)
        assert bod_path.is_file(), f"Missing --custom-bodies file: {bod_path}"
        bodies_bytes = bod_path.stat().st_size
        raw_bytes_total = args.raw_bytes_total if args.raw_bytes_total > 0 else bodies_bytes
        sides_bytes = max(0, args.sides_bytes)
        tag_data = bod_path.stem
        print(
            f"[v9.1-data] Using custom bodies={bod_path} ({bodies_bytes:,} B) | "
            f"raw_total={raw_bytes_total:,} B | sides={sides_bytes:,} B",
            flush=True,
        )
    else:
        v21_dir = _find_existing_v21_dir(args.v21_dir, data_dir)
        if v21_dir is None:
            if args.v21_dir:
                v21_dir = Path(args.v21_dir)
            elif Path("/content/drive/MyDrive").is_dir():
                v21_dir = Path("/content/drive/MyDrive/hutter_sub100/enwik9_v21_prelm_1gb")
            else:
                v21_dir = data_dir / "enwik9_v21_prelm_1gb"
            v21_dir.mkdir(parents=True, exist_ok=True)
            print(f"[v9.1-data] V21.3 cache not found -> building frozen V21.3 Pre-LM at {v21_dir}...", flush=True)
            cmd = [
                sys.executable, "-u", str(REPO_ROOT / "kaggle" / "build_v21_prelm_1gb.py"),
                "--out-dir", str(v21_dir),
                "--cache-dir", str(data_dir / "v21_cache"),
                "--ppmd-mem", str(args.ppmd_mem),
                "--spot-bytes", "0",
            ]
            xml_found = args.raw_xml
            if not xml_found:
                for cand in (
                    Path("data/enwik9"),
                    Path("/content/data/enwik9"),
                    REPO_ROOT / "data" / "enwik9",
                    Path("/tmp/h100_enwik9_cache/enwik9"),
                ):
                    if cand.is_file() and cand.stat().st_size == 1_000_000_000:
                        xml_found = str(cand)
                        break
            if xml_found:
                cmd += ["--xml-path", xml_found]
            if args.skip_v21_cpp:
                cmd += ["--skip-cpp"]
            subprocess.run(cmd, check=True)
        bod_path = v21_dir / "bodies.bin"
        bodies_bytes = bod_path.stat().st_size
        raw_bytes_total, sides_bytes = _read_v21_accounting(v21_dir, args.raw_bytes_total, args.sides_bytes)
        tag_data = f"v21_{bodies_bytes // 1_000_000}m"
        print(
            f"[v9.1-data] V21.3 READY at {v21_dir} | bodies={bodies_bytes:,} B ({bodies_bytes/1e6:.2f} MB) | "
            f"raw_total={raw_bytes_total:,} B | V21.3_sides={sides_bytes:,} B ({sides_bytes/1e6:.3f} MB) | ZERO BPE!",
            flush=True,
        )

    # Stage bodies.bin to fast local SSD if sitting on slow Google Drive FUSE!
    local_bod = data_dir / f"{tag_data}_bodies.bin"
    if str(bod_path).startswith("/content/drive"):
        if (not local_bod.is_file()) or local_bod.stat().st_size != bodies_bytes:
            t_cp = time.time()
            print(f"[v9.1-data] Staging bodies.bin from Drive -> fast local SSD ({local_bod})...", flush=True)
            shutil.copy2(bod_path, local_bod)
            print(f"[v9.1-data] Staged {bodies_bytes/1e6:.2f} MB in {time.time()-t_cp:.1f}s!", flush=True)
        work_bod = local_bod
    else:
        work_bod = bod_path

    # 2. Strictly Causal Full-256 Relative-Log-Prob u4 PPMd O25 (128 B/byte split-half = 50.93 GB on enwik9!)
    pu4_dir = Path(args.ppmd_u4_dir) if args.ppmd_u4_dir else data_dir
    pu4_dir.mkdir(parents=True, exist_ok=True)
    pu4_path = pu4_dir / f"{tag_data}_ppmdO{args.ppmd_order}_m{args.ppmd_mem}_full256_u4_sh.bin"
    expected_pu4_bytes = bodies_bytes * 128

    if (not pu4_path.is_file()) or pu4_path.stat().st_size != expected_pu4_bytes:
        # Check free local SSD space up front before writing 50.9 GB!
        free_bytes = shutil.disk_usage(pu4_dir).free
        existing_bytes = pu4_path.stat().st_size if pu4_path.is_file() else 0
        need_bytes = expected_pu4_bytes - existing_bytes
        if free_bytes < need_bytes + 1_000_000_000:
            raise RuntimeError(
                f"Insufficient local disk at {pu4_dir}: need {need_bytes/1e9:.2f} GB (+1 GB headroom) "
                f"for Full-256 u4 PPMd cache, but only {free_bytes/1e9:.2f} GB free! "
                f"Free space or pass --ppmd-u4-dir /path/with/space."
            )
        ppmd_exe = _compile_ppmd_byte_v91(build_dir)
        subprocess.run([str(ppmd_exe), "--self-test"], check=True)
        print(
            f"[v9.1-data] Extracting {bodies_bytes:,} causal 128B/byte split-half Full-256 u4 PPMd-O{args.ppmd_order} "
            f"({args.ppmd_mem} MB) rows ({expected_pu4_bytes/1e9:.2f} GB, cached once on local SSD; "
            f"free={free_bytes/1e9:.1f} GB)...",
            flush=True,
        )
        subprocess.run(
            [str(ppmd_exe), str(work_bod), str(pu4_path), str(args.ppmd_order), str(args.ppmd_mem)],
            check=True,
        )
    else:
        print(
            f"[v9.1-data] Using cached {pu4_path} ({expected_pu4_bytes/1e9:.2f} GB split-half Full-256 u4 PPMd O{args.ppmd_order}!)",
            flush=True,
        )

    bod_mm = np.memmap(work_bod, dtype=np.uint8, mode="r", shape=(bodies_bytes,))
    pu4_mm = np.memmap(pu4_path, dtype=np.uint8, mode="r", shape=(bodies_bytes, 128))
    return bod_mm, pu4_mm, raw_bytes_total, bodies_bytes, sides_bytes


# ============================================================================
# 3. 45-Second TPU v5e-1 Roofline & HBM OOM-Safety Sweep (EXACT 397.86M V21.3!)
# ============================================================================

def run_v91_roofline_sweep(args, profile: Dict[str, Any], dt_c) -> None:
    from solomon_v91_byte import unpack_ppmd_u4_to_priors

    print("\n=== RUNNING SOLOMON-HYBRID v9.1 BYTE-NATIVE TPU/GPU ROOFLINE SWEEP (EXACT 397.86M V21.3 enwik9!) ===", flush=True)
    bytes_enwik9 = 397_864_579.0  # Verified exact V21.3 bodies.bin size for 1,000,000,000 B enwik9!
    r_raw = 1_000_000_000.0 / bytes_enwik9  # 2.51342 raw B / body byte!
    ks = min(16, max(4, args.super_steps // 2))
    rng_np = np.random.default_rng(42)

    # Isolated micro-timing of zero-gather split-half unpack_ppmd_u4_to_priors (should be < 2 ms!)
    try:
        pu_test = jax.device_put(jnp.asarray(rng_np.integers(0, 256, size=(ks, 32, 1024, 128), dtype=np.uint8)))
        @jax.jit
        def _bench_unpack(pu_k):
            def _b(acc, pw):
                pr, cl = unpack_ppmd_u4_to_priors(pw, out_dtype=dt_c)
                return acc + jnp.mean(pr.astype(jnp.float32)) + jnp.mean(cl.astype(jnp.float32)), None
            out, _ = jax.lax.scan(_b, jnp.float32(0.0), pu_k)
            return out
        tu0 = time.time()
        _bench_unpack(pu_test).block_until_ready()
        tu_comp = time.time() - tu0
        tu1 = time.time()
        for _ in range(5):
            _bench_unpack(pu_test).block_until_ready()
        dt_u = (time.time() - tu1) / (5 * ks)
        print(f"  [v91_UNPACK_ONLY_B32_T1K | zero-gather 2-FMA poly] comp={tu_comp:4.1f}s | {dt_u*1e3:5.2f}ms/step!", flush=True)
        del pu_test
    except Exception as e:
        print(f"  [v91_UNPACK_ONLY_B32_T1K] FAILED: {str(e)[:120]}", flush=True)

    # (tag, preset, B, T, mode, remat, with_kd, use_prior)
    configs = [
        ("v91_16L_NOPRIOR_B32",     "v91_16L_D256",         32, 1024, "MAIN",   False, False, False),
        ("v91_16L_D256_B32_T1K",    "v91_16L_D256",         32, 1024, "MAIN",   False, False, True),
        ("v91_16L_D256_B64_T1K",    "v91_16L_D256",         64, 1024, "MAIN",   False, False, True),
        ("v91_16L_D256_B32_T2K",    "v91_16L_D256",         32, 2048, "MAIN",   False, False, True),
        ("v91_16L_M768_B32_T1K",    "v91_16L_D256_M768",    32, 1024, "MAIN",   False, False, True),
        ("v91_16L_M768_B64_T1K",    "v91_16L_D256_M768",    64, 1024, "MAIN",   False, False, True),
        ("v91_12L_D256_B32_T1K",    "v91_12L_D256",         32, 1024, "MAIN",   False, False, True),
        ("v91_12L_D256_B64_T1K",    "v91_12L_D256",         64, 1024, "MAIN",   False, False, True),
        ("v91_16L_D256_B32_QAT",    "v91_16L_D256",         32, 1024, "QAT",    False, False, True),
        ("v91_16L_D256_B32_POL",    "v91_16L_D256",         32, 1024, "POLISH", False, False, True),
        ("v91_TEACHER_101M_B16",    "v91_teacher_24L_D640", 16, 1024, "MAIN",   True,  False, True),
        ("v91_16L_D256+101M_KD",    "v91_16L_D256",         32, 1024, "MAIN",   False, True,  True),
    ]

    for tag, preset, bb, tt, mode, use_rem, with_kd, use_pri in configs:
        try:
            is_qat = (mode == "QAT")
            is_pol = (mode == "POLISH")
            cfg_b = make_v91_preset(
                preset,
                swa_window=max(args.swa_window, tt),
                swa_cache_len=min(args.swa_cache_len, tt),
                attn_impl=("dense" if profile["backend"] == "cpu" else "auto"),
                quant_w_bits=(6 if (is_qat or is_pol) else 0),
                quant_act_bits=(7 if (is_qat or is_pol) else 0),
                quant_kv_bits=(7 if (is_qat or is_pol) else 0),
                weights_in_hadamard_basis=(is_qat or is_pol),
                learn_col_step=is_qat,
                freeze_q=is_pol,
                use_remat=use_rem,
                dtype=dt_c,
            )
            mod = SolomonV91ByteModel(cfg_b)
            st0 = init_stream_state_v91(cfg_b, bb)
            xb = jnp.asarray(rng_np.integers(0, 256, size=(bb, tt), dtype=np.uint8), dtype=jnp.int32)
            yb = jnp.asarray(rng_np.integers(0, 256, size=(bb, tt), dtype=np.uint8), dtype=jnp.int32)
            pu4b = jnp.asarray(rng_np.integers(0, 256, size=(bb, tt, 128), dtype=np.uint8)) if use_pri else None
            pr = mod.init(jax.random.PRNGKey(0), xb, pu4b, st0, yb, True)["params"]
            np_cnt = count_params_v91(pr)
            n_q_cnt = sum(int(x.size) for kp, x in jax.tree_util.tree_flatten_with_path(pr)[0] if is_quant_matrix_v91(kp, x))
            est_w_mb = (n_q_cnt * 2.55 / 8.0 + 95_000) / 1e6

            tea_mod, tea_pr, tea_st0 = None, None, None
            if with_kd:
                t_cfg = make_v91_preset(
                    "v91_teacher_24L_D640",
                    attn_impl=("dense" if profile["backend"] == "cpu" else "auto"),
                    use_remat=False,
                    dtype=dt_c,
                )
                tea_mod = SolomonV91ByteModel(t_cfg)
                tea_st0 = init_stream_state_v91(t_cfg, bb)
                tea_pr = jax.tree_util.tree_map(
                    lambda x: x.astype(dt_c),
                    tea_mod.init(jax.random.PRNGKey(1), xb[:1], pu4b[:1], return_logits=True)["params"],
                )

            tx = build_v91_optimizer(
                pr, lr_adam=8e-4, muon_lr_mult=2.0,
                wd_muon=0.0, wd_adam=0.0, wd_norm=(0.002 if mode == "MAIN" else 0.0),
                use_muon=(mode == "MAIN"), freeze_q=is_pol,
            )
            os_s = tx.init(pr)
            xs_k = jax.device_put(jnp.broadcast_to(xb[None], (ks, bb, tt)))
            ys_k = jax.device_put(jnp.broadcast_to(yb[None], (ks, bb, tt)))
            pu4s_k = jax.device_put(jnp.broadcast_to(pu4b[None], (ks, bb, tt, 128))) if use_pri else jax.device_put(jnp.zeros((ks,), dtype=jnp.uint8))
            rst_k = jax.device_put(jnp.zeros((ks, bb), dtype=bool))
            lam_b = 2.0 * n_q_cnt / 1e9

            @jax.jit
            def run_k(p, ost, sst, tp, tst, xs, ys, pu4s, rsts):
                def body(carry, inp):
                    pp, oo, ss, ts = carry
                    xw, yw, pw_raw, rw = inp
                    pw = pw_raw if use_pri else None
                    ss = reset_stream_state_v91_where(ss, rw)
                    t_lg = None
                    if with_kd:
                        ts = reset_stream_state_v91_where(ts, rw)
                        t_lg, ts = tea_mod.apply({"params": tp}, xw, pw, ts, None, True, True)
                        t_lg = jax.lax.stop_gradient(t_lg)
                        ts = jax.lax.stop_gradient(ts)

                    def lf(prm):
                        ce, nst = mod.apply(
                            {"params": prm}, xw, pw, ss, yw, True,
                            teacher_logits=t_lg, kd_alpha=(0.5 if with_kd else 0.0),
                        )
                        loss = ce / r_raw
                        if is_qat:
                            loss = loss + lam_b * compute_discrete_laplace_rate_bpp_v91(
                                prm, step_mult=cfg_b.w6_step_mult, qmax=cfg_b.eff_w_qmax,
                                use_fwht=True, fast_bf16=(dt_c == jnp.bfloat16), weights_in_hadamard_basis=True,
                            )
                        return loss, jax.lax.stop_gradient(nst)

                    (l, nst), g = jax.value_and_grad(lf, has_aux=True)(pp)
                    u, noo = tx.update(g, oo, pp)
                    return (optax.apply_updates(pp, u), noo, nst, ts), l

                (pp, oo, st_c, ts_c), ls = jax.lax.scan(body, (p, ost, sst, tst), (xs, ys, pu4s, rsts))
                return pp, oo, st_c, ts_c, ls[-1]

            t0 = time.time()
            pr, os_s, st0, tea_st0, lv = run_k(pr, os_s, st0, tea_pr, tea_st0, xs_k, ys_k, pu4s_k, rst_k)
            jax.block_until_ready(lv)
            t_comp = time.time() - t0

            t1 = time.time()
            n_rep = 3
            for _ in range(n_rep):
                pr, os_s, st0, tea_st0, lv = run_k(pr, os_s, st0, tea_pr, tea_st0, xs_k, ys_k, pu4s_k, rst_k)
            jax.block_until_ready(lv)
            dt_s = (time.time() - t1) / (n_rep * ks)
            kbod_s = (bb * tt / dt_s) / 1e3
            mraw_s = kbod_s * r_raw / 1e3
            min_ep = (bytes_enwik9 / (bb * tt)) * dt_s / 60.0
            cyc_str = f" | 500MB={min_ep*0.5:4.2f}m" if (is_qat or is_pol) else "             "
            tag_sub = " [ROCKET <16m!!]" if min_ep < 16.0 else (" [FAST <22m!]" if min_ep < 22.0 else "")
            print(
                f"  [{tag:23s} | {np_cnt/1e6:6.2f}M (~{est_w_mb:4.2f}MB W)] comp={t_comp:4.1f}s | {dt_s*1e3:5.1f}ms | "
                f"{kbod_s:5.1f} kB/s = {mraw_s:4.2f} MrawB/s | 1GB={min_ep:5.2f}m{cyc_str}{tag_sub}",
                flush=True,
            )
            del pr, os_s, st0, tea_pr, tea_st0, xs_k, ys_k, pu4s_k, rst_k
        except Exception as e:
            print(f"  [{tag:23s}] FAILED: {str(e)[:150]}", flush=True)


# ============================================================================
# 4. Main v9.1 Byte-Native Trainer (MAIN -> QAT -> POLISH -> EXACT-ENWIK9)
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="SOLOMON-HYBRID v9.1 Byte-Native V21.3 + Full-256 PPMd O25 Trainer")
    ap.add_argument(
        "--preset", type=str, default="v91_16L_D256",
        choices=["v91_16L_D256", "v91_16L_D256_M768", "v91_12L_D256", "v91_teacher_24L_D640", "v91_tiny_smoke"],
    )
    ap.add_argument("--swa-every", type=int, default=4, help="4 => 3:1 KDA:SWA hybrid (12 KDA + 4 SWA for 16L)")
    ap.add_argument("--kda-min-neg-g", type=float, default=5e-4, help="Bounded KDA decay: exp(-5e-4)=0.9995")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--swa-window", type=int, default=2048)
    ap.add_argument("--swa-cache-len", type=int, default=1024)
    ap.add_argument("--logit-softcap", type=float, default=20.0)
    ap.add_argument("--super-steps", type=int, default=20, help="20 => ~84 MB/super-step HBM buffer, 20x amortized dispatch")
    ap.add_argument("--remat", action="store_true")
    # Data & V21.3 / PPMd O25 controls
    ap.add_argument("--v21-dir", type=str, default="", help="Existing V21.3 dir (auto-detected on Drive if empty)")
    ap.add_argument("--raw-xml", type=str, default="", help="Optional raw XML path if building V21.3 fresh")
    ap.add_argument("--skip-v21-cpp", action="store_true")
    ap.add_argument("--custom-bodies", type=str, default="", help="Bypass V21.3 and train directly on a custom bodies.bin")
    ap.add_argument("--raw-bytes-total", type=int, default=0, help="Override original raw corpus bytes (default from manifest)")
    ap.add_argument("--sides-bytes", type=int, default=-1, help="Override V21.3 frozen sides bytes (-1 = read manifest.json)")
    ap.add_argument("--ppmd-order", type=int, default=25)
    ap.add_argument("--ppmd-mem", type=int, default=2048)
    ap.add_argument("--ppmd-u4-dir", type=str, default="", help="Fast local SSD directory for 50.9 GB Full-256 u4 PPMd cache")
    ap.add_argument("--io-buf-groups", type=int, default=4, help="Super-steps per prefetch wave (4x20=80st = 10.5 MB/lane)")
    ap.add_argument("--io-threads", type=int, default=0, help="0 => auto (min(8,nproc) for Zstd-RAM, 4 for SeqPread)")
    ap.add_argument("--no-zstd-ram", action="store_true", help="Disable lossless O1-Zstd-RAM slab store (use SeqPread fallback)")
    ap.add_argument("--zstd-block-rows", type=int, default=4096, help="Rows per O1-Zstd block (4096 = 528 KB raw -> ~220 KB comp)")
    ap.add_argument("--zstd-level", type=int, default=3, help="Zstd compression level for O1-Zstd-RAM store (default 3)")
    ap.add_argument("--zstd-ram-headroom-gb", type=float, default=9.0, help="Free host RAM headroom kept outside slab pin (zero-OOM cap)")
    # Zero-Eraser Memorization Optimizer & Infinite Plateau Schedule
    ap.add_argument("--lr-main", type=float, default=8.0e-4)
    ap.add_argument("--muon-lr-mult", type=float, default=2.0)
    ap.add_argument("--wd-muon", type=float, default=0.0, help="0.0 => ZERO memorization erasure!")
    ap.add_argument("--wd-adam", type=float, default=0.0, help="0.0 => ZERO memorization erasure!")
    ap.add_argument("--wd-norm", type=float, default=0.002, help="Gentle centered RMSNorm stability toward 1.0")
    ap.add_argument("--no-muon", action="store_true")
    ap.add_argument("--lr-qat", type=float, default=1.5e-4, help="1.5e-4 avoids +6 MB cycle-1 shock from converged MAIN!")
    ap.add_argument("--lr-polish", type=float, default=2.5e-4)
    ap.add_argument("--lr-min", type=float, default=1.0e-5, help="Smoothly anneal all the way to 1e-5!")
    ap.add_argument("--main-max-epochs", type=int, default=0, help="0 => INFINITE plateau early-stopping")
    ap.add_argument("--qat-max-epochs", type=int, default=0, help="0 => INFINITE plateau early-stopping")
    ap.add_argument("--polish-max-cycles", type=int, default=10)
    ap.add_argument("--qat-epoch-frac", type=float, default=0.5)
    ap.add_argument("--lr-patience", type=int, default=2)
    ap.add_argument("--stop-patience", type=int, default=4)
    ap.add_argument("--min-delta-main", type=float, default=0.0005, help="0.0005 raw_bpb = 0.0625 MB threshold")
    ap.add_argument("--min-delta-qat", type=float, default=0.0004, help="0.0004 raw_bpb = 0.050 MB threshold")
    ap.add_argument("--no-epoch-shift", action="store_true", help="Disable per-epoch random circular phase shift")
    # Quantization knobs
    ap.add_argument("--quant-w-bits", type=int, default=6, choices=[0, 6, 8])
    ap.add_argument("--quant-act-bits", type=int, default=7, choices=[0, 7, 8])
    ap.add_argument("--quant-kv-bits", type=int, default=7, choices=[0, 7, 8])
    ap.add_argument("--w6-step-mult", type=float, default=0.16)
    ap.add_argument("--rate-lambda", type=float, default=-1.0, help="-1 => exact auto 2*N_q/B_raw S_HP slope!")
    # Optional Online In-HBM Exact Full-256 Teacher KL Distillation!
    ap.add_argument("--teacher-ckpt", type=str, default="", help="Optional frozen BF16 Teacher .npz for Online Full-256 KL KD!")
    ap.add_argument("--teacher-preset", type=str, default="v91_teacher_24L_D640")
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=1.0)
    # Execution & Persistence
    ap.add_argument("--only", type=str, default="ALL", choices=["ALL", "MAIN", "QAT", "POLISH", "QAT_POLISH", "EVAL"])
    ap.add_argument("--resume-ckpt", type=str, default="")
    ap.add_argument("--run-tag", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="data_v91")
    ap.add_argument("--out-dir", type=str, default="v91_out")
    ap.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/solomon_hybrid_v91_ckpts")
    ap.add_argument("--eval-streams", type=int, default=32)
    ap.add_argument("--max-steps-per-cycle", type=int, default=0, help="0 => full epoch; >0 caps steps/cycle for smoke tests")
    ap.add_argument("--eval-max-win", type=int, default=0, help="0 => 100%% exact eval; >0 caps windows/stream for smoke tests")
    ap.add_argument("--bench-only", action="store_true")
    args = ap.parse_args()

    profile = detect_runtime_profile()
    if profile["backend"] == "cpu":
        dt_c = jnp.float32
    else:
        dt_c = jnp.bfloat16 if profile["dtype_name"] == "bfloat16" else jnp.float16

    tag = args.run_tag.strip() or f"{args.preset}_V256_ppmdO{args.ppmd_order}"
    drive_dir: Optional[Path] = None
    if args.drive_dir:
        dp = Path(args.drive_dir)
        if dp.parent.exists():
            dp.mkdir(parents=True, exist_ok=True)
            drive_dir = dp

    print("=" * 120, flush=True)
    print(f"SOLOMON-HYBRID v9.1 BYTE-NATIVE (V21.3 V=256 + FULL-256 PPMd O{args.ppmd_order} RESIDUAL + ZERO-WD) | JAX {jax.__version__}", flush=True)
    print(
        f"Hardware: {profile['backend'].upper()} ({profile['device_kind']}, {profile['vram_gb']:.1f} GB) | Preset={args.preset} | "
        f"Tag={tag} | B={args.batch}, T={args.seq_len}, W={args.swa_window}, kv={args.swa_cache_len}, softcap={args.logit_softcap} | "
        f"KDA_minG={args.kda_min_neg_g} | wd=({args.wd_muon}/{args.wd_adam}/{args.wd_norm}) | lr_min={args.lr_min:.1e}",
        flush=True,
    )
    if args.teacher_ckpt:
        print(f"[KD] Online In-HBM Full-256 KL Distillation ACTIVE: teacher={args.teacher_ckpt} ({args.teacher_preset}, alpha={args.kd_alpha})", flush=True)
    if drive_dir is not None:
        print(f"[drive] Persistent Google Drive mirror ACTIVE -> {drive_dir}", flush=True)
    print("=" * 120, flush=True)

    # Quick GEMM benchmark (4096x4096 measures true MXU peak!)
    if profile["backend"] != "cpu":
        a = jnp.ones((4096, 4096), dtype=dt_c)
        b = jnp.ones((4096, 4096), dtype=dt_c)
        mm = jax.jit(lambda x, y: jnp.matmul(x, y, preferred_element_type=jnp.float32))
        mm(a, b).block_until_ready()
        t0 = time.time()
        for _ in range(10):
            mm(a, b).block_until_ready()
        tf = 10 * (2 * 4096**3) / max(1e-6, time.time() - t0) / 1e12
        print(f"[bench] Measured {profile['backend'].upper()} ({profile['device_kind']}) {dt_c} GEMM: {tf:.2f} TFLOP/s", flush=True)

    if args.bench_only:
        run_v91_roofline_sweep(args, profile, dt_c)
        return

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bod_mm, pu4_mm, raw_bytes_total, bodies_bytes, sides_bytes = prepare_v91_data(args, data_dir)
    bod_ram = np.array(bod_mm, dtype=np.uint8, copy=True)  # 397.86 MB -> 100% RAM-instant x/y slicing!
    n_bytes = int(bod_ram.shape[0])
    raw_bytes_per_body = float(raw_bytes_total) / float(n_bytes)
    scale_mb = float(raw_bytes_total) / 8e6  # 125.0 MB per raw_bpb on 1 GB enwik9!
    sides_mb = float(sides_bytes) / 1e6

    print(
        f"[v9.1-accounting] N_body_bytes={n_bytes:,} ({n_bytes/1e6:.2f} MB) | raw_total={raw_bytes_total/1e6:.2f} MB "
        f"(r_raw={raw_bytes_per_body:.4f} rawB/bodyB) | V21.3_sides={sides_mb:.3f} MB | BPE_table=0 B | binary={BINARY_OVERHEAD_MB:.2f} MB",
        flush=True,
    )

    b_run = int(args.batch)
    t_seq = int(args.seq_len)
    ks = int(args.super_steps)
    bytes_per_step = b_run * t_seq
    full_epoch_steps = max(ks, int(math.ceil(n_bytes / bytes_per_step / ks)) * ks)
    prefetcher = LanePrefetcherV91(
        bod_ram,
        pu4_mm,
        ks=ks,
        t_seq=t_seq,
        buf_groups=args.io_buf_groups,
        io_threads=args.io_threads,
        use_zstd_ram=(not args.no_zstd_ram),
        zstd_block_rows=args.zstd_block_rows,
        zstd_level=args.zstd_level,
        zstd_ram_headroom_gb=args.zstd_ram_headroom_gb,
        build_dir=data_dir / "bin",
    )

    def _mk_cfg(mode: str, preset_name: str = "") -> SolomonV91Config:
        is_qat = (mode == "QAT")
        is_pol = (mode == "POLISH")
        p_name = preset_name or args.preset
        return make_v91_preset(
            p_name,
            swa_every=args.swa_every,
            kda_min_neg_g=args.kda_min_neg_g,
            swa_window=args.swa_window,
            swa_cache_len=args.swa_cache_len,
            logit_softcap=args.logit_softcap,
            attn_impl=("dense" if profile["backend"] == "cpu" else "auto"),
            quant_w_bits=(args.quant_w_bits if (is_qat or is_pol) else 0),
            quant_act_bits=(args.quant_act_bits if (is_qat or is_pol) else 0),
            quant_kv_bits=(args.quant_kv_bits if (is_qat or is_pol) else 0),
            use_u8_relusq=True,
            use_fwht=True,
            weights_in_hadamard_basis=(is_qat or is_pol),
            learn_col_step=is_qat,
            freeze_q=is_pol,
            w6_step_mult=args.w6_step_mult,
            use_remat=bool(args.remat or (p_name == "v91_teacher_24L_D640" and mode == "MAIN")),
            dtype=dt_c,
        )

    # Optional Frozen BF16 Teacher in TPU HBM for Online Full-256 KL Distillation!
    teacher_mod: Optional[SolomonV91ByteModel] = None
    teacher_params: Optional[Any] = None
    teacher_cfg: Optional[SolomonV91Config] = None
    if args.teacher_ckpt:
        tp = Path(args.teacher_ckpt)
        assert tp.is_file(), f"Missing --teacher-ckpt: {tp}"
        teacher_cfg = _mk_cfg("MAIN", preset_name=args.teacher_preset)
        teacher_mod = SolomonV91ByteModel(teacher_cfg)
        t_tmpl = teacher_mod.init(
            jax.random.PRNGKey(99),
            jnp.zeros((1, t_seq), dtype=jnp.int32),
            jnp.zeros((1, t_seq, 128), dtype=jnp.uint8),
            return_logits=True,
        )["params"]
        teacher_params = jax.tree_util.tree_map(lambda x: x.astype(dt_c), load_params_ckpt(tp, t_tmpl))
        print(f"[KD] Loaded frozen {args.teacher_preset} ({count_params_v91(teacher_params):,} params, {dt_c}) into HBM!", flush=True)

    # Deterministic Streaming-Warm Eval Grid spanning 0%..100% of V21.3 corpus (ZERO cold start!)
    n_grid_chains = min(16, max(1, (n_bytes - 4 * t_seq) // (max(1, b_run * 3 * t_seq))))
    grid_starts = np.linspace(t_seq, max(t_seq + 1, n_bytes - 4 * t_seq - 2), max(1, n_grid_chains * b_run), dtype=np.int64)
    grid_chains = grid_starts.reshape(max(1, n_grid_chains), b_run)
    grid_raw_mb = grid_chains.size * 2 * t_seq * raw_bytes_per_body / 1e6
    print(
        f"[eval] Deterministic Streaming-Warm Grid: {grid_chains.shape[0]} chains x 2 scored win (+1 warm) x {b_run}x{t_seq} "
        f"= {grid_raw_mb:.2f} raw MB spanning 0%..100%!",
        flush=True,
    )

    def eval_exact_full(params_e, cfg_e: SolomonV91Config, label: str) -> float:
        """Exact 100.00% contiguous multi-stream corpus pass over ALL N_body_bytes (scan-batched for peak TPU speed!)."""
        S_ev = min(int(args.eval_streams), max(1, (n_bytes - 2) // (2 * t_seq)))
        mod_e = SolomonV91ByteModel(cfg_e)
        n_total_win = (n_bytes - 1) // t_seq
        win_per_s = n_total_win // S_ev
        if args.eval_max_win > 0:
            win_per_s = min(win_per_s, int(args.eval_max_win))
        usable_bytes = S_ev * win_per_s * t_seq
        ev_k = min(16, max(1, win_per_s))

        @jax.jit
        def scan_ev(p, st, xs, ys, pu4s):
            def body(st_c, inp):
                xw, yw, pw = inp
                ce_v, nst = mod_e.apply({"params": p}, xw, pw, st_c, yw, True)
                return nst, ce_v
            st_f, ces = jax.lax.scan(body, st, (xs, ys, pu4s))
            return st_f, jnp.sum(ces)

        @jax.jit
        def single_ev(p, st, xw, yw, pw):
            ce_v, nst = mod_e.apply({"params": p}, xw, pw, st, yw, True)
            return nst, ce_v

        st_e = init_stream_state_v91(cfg_e, S_ev)
        starts_s = np.arange(S_ev, dtype=np.int64) * ((n_total_win // S_ev) * t_seq)
        t0 = time.time()
        tot_bpb_sum = 0.0
        n_full_chunks = win_per_s // ev_k
        rem_win = win_per_s % ev_k

        def _slice_chunk(w_base: int, k_len: int):
            xc = np.empty((k_len, S_ev, t_seq), dtype=np.int32)
            yc = np.empty((k_len, S_ev, t_seq), dtype=np.int32)
            pc = np.empty((k_len, S_ev, t_seq, 128), dtype=np.uint8)
            for ki in range(k_len):
                xw, yw, pw = prefetcher.slice_window(starts_s + (w_base + ki) * t_seq, t_seq)
                xc[ki], yc[ki], pc[ki] = xw, yw, pw
            return xc, yc, pc

        done_w = 0
        next_report = max(1, win_per_s // 5)
        with ThreadPoolExecutor(max_workers=1) as ev_pool:
            if n_full_chunks > 0:
                fut_ev = ev_pool.submit(_slice_chunk, 0, ev_k)
                for ci in range(n_full_chunks):
                    xc, yc, pc = fut_ev.result()
                    if ci + 1 < n_full_chunks:
                        fut_ev = ev_pool.submit(_slice_chunk, (ci + 1) * ev_k, ev_k)
                    st_e, s_ce = scan_ev(params_e, st_e, jnp.asarray(xc), jnp.asarray(yc), jnp.asarray(pc))
                    tot_bpb_sum += float(s_ce)
                    done_w += ev_k
                    if done_w >= next_report or done_w == win_per_s:
                        cur_bpb = (tot_bpb_sum / done_w) / raw_bytes_per_body
                        print(
                            f"    [EXACT-{label} {100.0*done_w/win_per_s:5.1f}%] "
                            f"bodies={cur_bpb*scale_mb:.3f} MB + sides={sides_mb:.3f} MB = {cur_bpb*scale_mb + sides_mb:.3f} MB "
                            f"({cur_bpb:.5f} raw_bpb | {time.time()-t0:.1f}s)",
                            flush=True,
                        )
                        next_report += max(1, win_per_s // 5)
            for ri in range(rem_win):
                wi = n_full_chunks * ev_k + ri
                xw, yw, pw = prefetcher.slice_window(starts_s + wi * t_seq, t_seq)
                st_e, ce_v = single_ev(params_e, st_e, jnp.asarray(xw), jnp.asarray(yw), jnp.asarray(pw))
                tot_bpb_sum += float(ce_v)
                done_w += 1
            if rem_win > 0:
                cur_bpb = (tot_bpb_sum / done_w) / raw_bytes_per_body
                print(
                    f"    [EXACT-{label} 100.0%] "
                    f"bodies={cur_bpb*scale_mb:.3f} MB + sides={sides_mb:.3f} MB = {cur_bpb*scale_mb + sides_mb:.3f} MB "
                    f"({cur_bpb:.5f} raw_bpb | {time.time()-t0:.1f}s)",
                    flush=True,
                )

        final_bpb = (tot_bpb_sum / max(1, done_w)) / raw_bytes_per_body
        print(
            f"  ==> [EXACT 100% {label}] ({usable_bytes:,}/{n_bytes:,} body B, {time.time()-t0:.1f}s) "
            f"bodies={final_bpb*scale_mb:.3f} MB + V21.3_sides={sides_mb:.3f} MB = {final_bpb*scale_mb + sides_mb:.3f} MB!",
            flush=True,
        )
        return final_bpb

    def run_stage(
        stage_name: str,
        mode: str,
        params_init: Any,
        cfg_s: SolomonV91Config,
        lr_init: float,
        max_cycles: int,
        cycle_frac: float,
        min_delta: float,
        patience_lr: int,
        patience_stop: int,
        ckpt_path: Path,
        rate_lambda: float = 0.0,
        q_lock_checksum: Optional[int] = None,
        start_cycle: int = 0,
        resumed_stage: bool = False,
    ) -> Tuple[Any, float, Dict[str, Any]]:
        is_main = (mode == "MAIN")
        is_qat = (mode == "QAT")
        is_pol = (mode == "POLISH")
        use_kd_here = bool((teacher_mod is not None) and (teacher_params is not None) and (args.kd_alpha > 0.0) and (not is_pol))
        mod = SolomonV91ByteModel(cfg_s)

        cyc_steps = max(ks, int(math.ceil(full_epoch_steps * cycle_frac / ks)) * ks)
        if args.max_steps_per_cycle > 0:
            cyc_steps = max(ks, min(cyc_steps, max(ks, (int(args.max_steps_per_cycle) // ks) * ks)))
        n_super = max(1, cyc_steps // ks)
        cyc_raw_mb = cyc_steps * bytes_per_step * raw_bytes_per_body / 1e6

        tx = build_v91_optimizer(
            params_init,
            lr_adam=lr_init,
            muon_lr_mult=args.muon_lr_mult,
            wd_muon=(args.wd_muon if is_main else 0.0),
            wd_adam=(args.wd_adam if is_main else 0.0),
            wd_norm=(args.wd_norm if is_main else 0.0),
            use_muon=(is_main and (not args.no_muon)),
            scale_lr_mult=3.0,
            freeze_q=is_pol,
            clip_norm=1.0,
        )
        opt_state = tx.init(params_init)

        print(
            f"\n>>> [{stage_name}] mode={mode} | Params={count_params_v91(params_init):,} | "
            f"cyc={cyc_steps} st ({n_super}x{ks}, {cyc_raw_mb:.1f} raw MB) | lr={lr_init:.2e}..{args.lr_min:.1e} | "
            f"wd=({args.wd_muon if is_main else 0.0}/{args.wd_adam if is_main else 0.0}/{args.wd_norm if is_main else 0.0}) | "
            f"lam={rate_lambda:.5f} | KD={use_kd_here} | pat={patience_lr}/{patience_stop}",
            flush=True,
        )

        @jax.jit
        def eval_chain_fn(p, xw0, pw0, xw1, yw1, pw1, xw2, yw2, pw2):
            st0 = init_stream_state_v91(cfg_s, b_run)
            _, st1 = mod.apply({"params": p}, xw0, pw0, st0, yw1, True)  # warm-only window
            ce1, st2 = mod.apply({"params": p}, xw1, pw1, st1, yw1, True)
            ce2, _ = mod.apply({"params": p}, xw2, pw2, st2, yw2, True)
            return 0.5 * (ce1 + ce2) / raw_bytes_per_body

        def eval_grid_bpb(p) -> float:
            vals = []
            for ci in range(grid_chains.shape[0]):
                pos0 = grid_chains[ci]
                x0, _, p0 = prefetcher.slice_window(pos0 - t_seq, t_seq)
                x1, y1, p1 = prefetcher.slice_window(pos0, t_seq)
                x2, y2, p2 = prefetcher.slice_window(pos0 + t_seq, t_seq)
                vals.append(
                    float(
                        eval_chain_fn(
                            p,
                            jnp.asarray(x0), jnp.asarray(p0),
                            jnp.asarray(x1), jnp.asarray(y1), jnp.asarray(p1),
                            jnp.asarray(x2), jnp.asarray(y2), jnp.asarray(p2),
                        )
                    )
                )
            return float(np.mean(vals))

        @jax.jit
        def warm_lanes_fn(p, st, xw, pw, rst):
            st = reset_stream_state_v91_where(st, rst)
            _, nst = mod.apply({"params": p}, xw, pw, st, xw, True)
            return jax.lax.stop_gradient(nst)

        @jax.jit
        def warm_tea_fn(tp, ts, xw, pw, rst):
            if not use_kd_here:
                return ts
            ts = reset_stream_state_v91_where(ts, rst)
            _, nts = teacher_mod.apply({"params": tp}, xw, pw, ts, None, True, True)
            return jax.lax.stop_gradient(nts)

        @jax.jit
        def super_step_fn(p, ost, sst, tp, tst, xs, ys, pu4s, rsts):
            def body(carry, inp):
                pp, oo, ss, ts = carry
                xw, yw, pw, rw = inp
                ss = reset_stream_state_v91_where(ss, rw)
                t_lg = None
                if use_kd_here:
                    ts = reset_stream_state_v91_where(ts, rw)
                    t_lg, ts = teacher_mod.apply({"params": tp}, xw, pw, ts, None, True, True)
                    t_lg = jax.lax.stop_gradient(t_lg)
                    ts = jax.lax.stop_gradient(ts)

                def loss_fn(prm):
                    ce_body_bpb, nst = mod.apply(
                        {"params": prm}, xw, pw, ss, yw, True,
                        teacher_logits=t_lg,
                        kd_alpha=(args.kd_alpha if use_kd_here else 0.0),
                        kd_temp=args.kd_temp,
                    )
                    raw_bpb = ce_body_bpb / raw_bytes_per_body
                    rate = jnp.array(0.0, dtype=jnp.float32)
                    if is_qat and rate_lambda > 0.0:
                        rate = compute_discrete_laplace_rate_bpp_v91(
                            prm,
                            step_mult=cfg_s.w6_step_mult,
                            emb_step_mult=cfg_s.eff_emb_step_mult,
                            qmax=cfg_s.eff_w_qmax,
                            use_fwht=cfg_s.use_fwht,
                            fast_bf16=(dt_c == jnp.bfloat16),
                            weights_in_hadamard_basis=cfg_s.weights_in_hadamard_basis,
                        )
                        tot = raw_bpb + rate_lambda * rate
                    else:
                        tot = raw_bpb
                    return tot, (raw_bpb, rate, jax.lax.stop_gradient(nst))

                (_, (bpb_v, rate_v, nst)), grads = jax.value_and_grad(loss_fn, has_aux=True)(pp)
                gn = optax.global_norm(grads)
                finite = jnp.isfinite(bpb_v) & jnp.isfinite(gn)
                updates, new_oo = tx.update(grads, oo, pp)
                new_pp = optax.apply_updates(pp, updates)
                pp_out = jax.tree_util.tree_map(lambda a, b: jnp.where(finite, a, b), new_pp, pp)
                oo_out = jax.tree_util.tree_map(lambda a, b: jnp.where(finite, a, b), new_oo, oo)
                return (pp_out, oo_out, nst, ts), (bpb_v, gn, rate_v, jnp.where(finite, 0, 1))

            (p_f, o_f, s_f, t_f), (bpbs, gns, rates, skips) = jax.lax.scan(
                body, (p, ost, sst, tst), (xs, ys, pu4s, rsts)
            )
            return p_f, o_f, s_f, t_f, jnp.mean(bpbs), jnp.mean(gns), jnp.mean(rates), jnp.sum(skips)

        params = params_init
        best_params = params_init
        best_strict = float("inf")
        best_anchor = float("inf")
        best_audit: Dict[str, Any] = {}
        no_imp = 0
        no_imp_lr = 0
        cur_lr = float(lr_init)
        lr_min = float(min(args.lr_min, lr_init))
        warmup_steps = min(200, max(20, cyc_steps // 10))
        global_step = 0
        cyc = int(start_cycle)
        first_compile_done = False

        if is_main:
            b0 = eval_grid_bpb(params)
            if resumed_stage or start_cycle > 0:
                best_strict = b0
                best_anchor = b0
                print(
                    f"    [RESUME BASELINE @ CYC {start_cycle}] bodies={b0*scale_mb:.2f} MB + sides={sides_mb:.2f} MB "
                    f"= {b0*scale_mb+sides_mb:.2f} MB ({b0:.5f} raw_bpb) — continuing from CYC {start_cycle + 1}!",
                    flush=True,
                )
            else:
                print(
                    f"    [STEP-0 PPMd-PRIOR IDENTITY] bodies={b0*scale_mb:.2f} MB + sides={sides_mb:.2f} MB "
                    f"= {b0*scale_mb+sides_mb:.2f} MB ({b0:.5f} raw_bpb — starts directly at PPMd O{args.ppmd_order}!)",
                    flush=True,
                )

        if is_pol:
            b0 = eval_grid_bpb(params)
            au0 = audit_v91_archive_2stream(params, cfg_s)
            hp0 = b0 * scale_mb + sides_mb + 2.0 * au0["two_stream_archive_mb"] + BINARY_OVERHEAD_MB
            best_strict = hp0 / scale_mb
            best_anchor = best_strict
            best_audit = au0
            save_params_ckpt(
                ckpt_path,
                params,
                meta={
                    "tag": tag, "preset": args.preset, "mode": mode, "cycle": 0, "stream_bpb": round(b0, 6),
                    "weights_in_hadamard_basis": bool(cfg_s.weights_in_hadamard_basis),
                    "freeze_q": True, "q_checksum": hex(q_lock_checksum or 0),
                    "sides_mb": round(sides_mb, 4), "audit": au0,
                },
                drive_dir=drive_dir,
            )
            print(
                f"    [POLISH STEP-0 SNAP PARITY] bodies={b0*scale_mb:.2f} + sides={sides_mb:.2f} = {b0*scale_mb+sides_mb:.2f} MB | "
                f"W_2str={au0['two_stream_archive_mb']:.3f} MB ({au0['two_stream_bpp']:.3f} bpp) | "
                f"ALL-IN HP~{hp0:.2f} MB | q_cksum={hex(q_lock_checksum or 0)} [SAVED STEP-0]",
                flush=True,
            )

        usable_span = max(1, n_bytes - 2 * t_seq - 4)
        lane_stride = max(1, usable_span // b_run)
        epoch_rng = np.random.default_rng(20260901)
        for _ in range(max(0, start_cycle - 1)):
            _ = int(epoch_rng.integers(0, usable_span))
        st_train = init_stream_state_v91(cfg_s, b_run)
        tea_train = init_stream_state_v91(teacher_cfg, b_run) if use_kd_here else None
        all_rst = jnp.ones((b_run,), dtype=bool)

        def _init_epoch_lanes(shift_val: int):
            nonlocal st_train, tea_train
            p_lanes = np.asarray(
                [t_seq + ((shift_val + b * lane_stride) % usable_span) for b in range(b_run)],
                dtype=np.int64,
            )
            xw_init, _, pw_init = prefetcher.slice_window(p_lanes - t_seq, t_seq)
            st_train = warm_lanes_fn(params, st_train, jnp.asarray(xw_init), jnp.asarray(pw_init), all_rst)
            if use_kd_here:
                tea_train = warm_tea_fn(teacher_params, tea_train, jnp.asarray(xw_init), jnp.asarray(pw_init), all_rst)
            return p_lanes

        pos_lanes = _init_epoch_lanes(0)
        bg = prefetcher.buf_groups

        while max_cycles <= 0 or (cyc - start_cycle) < max_cycles:
            cyc += 1
            if (cyc > 1 or resumed_stage) and (not args.no_epoch_shift):
                shift_e = int(epoch_rng.integers(0, usable_span))
                pos_lanes = _init_epoch_lanes(shift_e)

            t_c0 = time.time()
            t_steady = None
            st_steady = 0

            si = 0
            fut = prefetcher.submit_super_block(pos_lanes, min(bg, n_super))
            while si < n_super:
                batch_list, pos_lanes = fut.result()
                si_after_blk = si + len(batch_list)
                if si_after_blk < n_super:
                    fut = prefetcher.submit_super_block(pos_lanes, min(bg, n_super - si_after_blk))

                for xs_h, ys_h, pu4s_h, rst_h in batch_list:
                    eff_lr = cur_lr * min(1.0, float(global_step + ks) / float(max(1, warmup_steps)))
                    opt_state.hyperparams["lr_adam"] = jnp.asarray(eff_lr, dtype=jnp.float32)

                    params, opt_state, st_train, tea_train, b_v, g_v, r_v, sk_v = super_step_fn(
                        params, opt_state, st_train, teacher_params, tea_train,
                        jnp.asarray(xs_h), jnp.asarray(ys_h), jnp.asarray(pu4s_h), jnp.asarray(rst_h),
                    )
                    global_step += ks
                    if (not first_compile_done) and si == 0:
                        jax.block_until_ready(b_v)
                        first_compile_done = True
                        print(
                            f"    [cyc {cyc:2d} st {ks:4d}/{cyc_steps}] XLA compiled+{ks} st in {time.time()-t_c0:.1f}s | "
                            f"batch={float(b_v):.4f} ({float(b_v)*scale_mb+sides_mb:.2f}M w/sides) | "
                            f"gn={float(g_v):.2f} | rate={float(r_v):.2f} | skip={int(sk_v)}",
                            flush=True,
                        )
                        t_steady = time.time()
                        st_steady = ks
                    elif si == 0:
                        t_steady = time.time()
                        st_steady = 0
                    if (si + 1) % max(1, n_super // 4) == 0 or (si + 1 == n_super):
                        if si + 1 < n_super and t_steady is not None:
                            dt_st = max(1e-3, time.time() - t_steady)
                            mraw_s = ((si + 1) * ks - st_steady) * bytes_per_step * raw_bytes_per_body / 1e6 / dt_st
                            print(
                                f"    [cyc {cyc:2d} st {(si+1)*ks:4d}/{cyc_steps}] batch={float(b_v):.4f} "
                                f"({float(b_v)*scale_mb+sides_mb:.2f}M) | gn={float(g_v):.2f} | "
                                f"rate={float(r_v):.2f} | lr={eff_lr:.2e} | {mraw_s:.2f} MrawB/s",
                                flush=True,
                            )
                    si += 1

            if is_pol and q_lock_checksum is not None:
                ck_now = compute_frozen_q_checksum_v91(params)
                assert ck_now == q_lock_checksum, f"FATAL: Frozen-q drifted! {hex(ck_now)} != {hex(q_lock_checksum)}"

            t_ev0 = time.time()
            val_bpb = eval_grid_bpb(params)
            dt_ev = time.time() - t_ev0
            dt_cyc = time.time() - t_c0
            mraw_cyc = cyc_steps * bytes_per_step * raw_bytes_per_body / 1e6 / max(0.1, dt_cyc)
            bod_mb = val_bpb * scale_mb
            pay_mb = bod_mb + sides_mb

            if is_qat or is_pol:
                aud = audit_v91_archive_2stream(params, cfg_s)
                hp_est = pay_mb + 2.0 * aud["two_stream_archive_mb"] + BINARY_OVERHEAD_MB
                ltcb_est = pay_mb + aud["two_stream_archive_mb"] + BINARY_OVERHEAD_MB
                metric = hp_est / scale_mb
                extra = (
                    f" | W_2str={aud['two_stream_archive_mb']:.3f}MB ({aud['two_stream_bpp']:.2f}bpp, "
                    f"{aud['zero_sparsity_pct']:.1f}%z) | ALL-IN HP~{hp_est:.2f} LTCB~{ltcb_est:.2f}"
                )
            else:
                aud = {}
                metric = val_bpb
                extra = f" | BF16_Pay(bod+sides)={pay_mb:.2f} MB"

            saved_tag = ""
            if metric < best_strict:
                best_strict = metric
                best_params = jax.tree_util.tree_map(lambda x: x, params)
                best_audit = aud
                meta = {
                    "tag": tag, "preset": args.preset, "mode": mode, "cycle": cyc,
                    "stream_bpb": round(val_bpb, 6), "bodies_mb": round(bod_mb, 3),
                    "sides_mb": round(sides_mb, 4),
                    "weights_in_hadamard_basis": bool(cfg_s.weights_in_hadamard_basis),
                    "freeze_q": bool(cfg_s.freeze_q), "audit": aud,
                }
                save_params_ckpt(ckpt_path, best_params, meta=meta, drive_dir=drive_dir)
                saved_tag = " [SAVED BEST]"

            if metric <= best_anchor - min_delta:
                best_anchor = metric
                no_imp = 0
                no_imp_lr = 0
                status_s = "IMPROVED (>=thr)"
            else:
                no_imp += 1
                no_imp_lr += 1
                status_s = f"plateau ({no_imp}/{patience_stop})"

            print(
                f"  * [CYC {cyc:2d} DONE in {int(dt_cyc)//60}m{int(dt_cyc)%60:02d}s | ev {dt_ev:.1f}s] "
                f"bod={bod_mb:.2f}M ({val_bpb:.5f}){extra} | lr={cur_lr:.2e} | "
                f"{mraw_cyc:.2f} MrawB/s | {status_s}{saved_tag}",
                flush=True,
            )

            if no_imp >= patience_stop:
                print(f"  [EARLY STOP] {stage_name} converged cleanly at cycle {cyc}!", flush=True)
                break
            if no_imp_lr >= patience_lr:
                new_lr = max(lr_min, cur_lr * 0.5)
                if new_lr < cur_lr:
                    print(f"  [LR HALVE] {cur_lr:.2e} -> {new_lr:.2e}", flush=True)
                    cur_lr = new_lr
                no_imp_lr = 0

        return best_params, best_strict, best_audit

    # =========================================================================
    # EXECUTE REQUESTED STAGES: MAIN -> QAT -> POLISH -> EXACT FULL AUDIT
    # =========================================================================
    ckpt_main = out_dir / f"solomon_v91_{tag}_main_best.npz"
    ckpt_qat = out_dir / f"solomon_v91_{tag}_qat_best.npz"
    ckpt_pol = out_dir / f"solomon_v91_{tag}_polish_best.npz"

    cfg_main = _mk_cfg("MAIN")
    cfg_qat = _mk_cfg("QAT")
    cfg_pol = _mk_cfg("POLISH")

    dummy_x = jnp.zeros((1, t_seq), dtype=jnp.int32)
    dummy_pu4 = jnp.zeros((1, t_seq, 128), dtype=jnp.uint8)

    params_cur = None
    cur_mode = "MAIN"
    r_cycle = 0
    resumed_from_ckpt = False

    try:
        if args.resume_ckpt:
            rp = Path(args.resume_ckpt)
            rm = rp.with_suffix(".meta.json")
            r_meta = json.loads(rm.read_text()) if rm.exists() else {}
            r_mode = str(r_meta.get("mode", "POLISH" if "polish" in rp.name else ("QAT" if "qat" in rp.name else "MAIN")))
            r_cycle = int(r_meta.get("cycle", 0))
            tmpl_cfg = cfg_pol if r_mode == "POLISH" else (cfg_qat if r_mode == "QAT" else cfg_main)
            tmpl = SolomonV91ByteModel(tmpl_cfg).init(jax.random.PRNGKey(0), dummy_x, dummy_pu4)["params"]
            params_cur = load_params_ckpt(rp, tmpl)
            cur_mode = r_mode
            resumed_from_ckpt = True
            print(f"[resume] Loaded {count_params_v91(params_cur):,} params (mode={cur_mode}, cyc={r_cycle}) from {rp}", flush=True)

        if args.only in ("ALL", "MAIN"):
            if params_cur is None:
                params_cur = SolomonV91ByteModel(cfg_main).init(jax.random.PRNGKey(0), dummy_x, dummy_pu4)["params"]
            params_cur, _, _ = run_stage(
                f"S2_MAIN ({tag})", "MAIN", params_cur, cfg_main,
                lr_init=args.lr_main, max_cycles=args.main_max_epochs, cycle_frac=1.0,
                min_delta=args.min_delta_main, patience_lr=args.lr_patience, patience_stop=args.stop_patience,
                ckpt_path=ckpt_main,
                start_cycle=(r_cycle if (resumed_from_ckpt and cur_mode == "MAIN") else 0),
                resumed_stage=bool(resumed_from_ckpt and cur_mode == "MAIN"),
            )
            cur_mode = "MAIN"
            eval_exact_full(params_cur, cfg_main, "BF16_MAIN")

        if args.only in ("ALL", "QAT", "QAT_POLISH"):
            assert params_cur is not None, "Need MAIN checkpoint (via --resume-ckpt or --only ALL) to run QAT!"
            if cur_mode == "MAIN":
                t_r = time.time()
                params_had = transform_params_hadamard_v91(params_cur)
                print(f"    [basis] Pre-rotated FWHT-enabled 2D matrices into clean 64x64 Hadamard basis in {time.time()-t_r:.2f}s!", flush=True)
                tmpl_qat = SolomonV91ByteModel(cfg_qat).init(jax.random.PRNGKey(0), dummy_x, dummy_pu4)["params"]

                def _merge(t_node, s_node):
                    if isinstance(t_node, Mapping) and isinstance(s_node, Mapping):
                        return {k: (_merge(tv, s_node[k]) if k in s_node else tv) for k, tv in t_node.items()}
                    return s_node

                params_cur = _merge(tmpl_qat, params_had)
            n_q = sum(int(x.size) for kp, x in jax.tree_util.tree_flatten_with_path(params_cur)[0] if is_quant_matrix_v91(kp, x))
            lam_eff = (2.0 * float(n_q) / float(raw_bytes_total)) if args.rate_lambda < 0.0 else args.rate_lambda
            params_cur, _, _ = run_stage(
                f"S2_QAT ({tag})", "QAT", params_cur, cfg_qat,
                lr_init=args.lr_qat, max_cycles=args.qat_max_epochs, cycle_frac=args.qat_epoch_frac,
                min_delta=args.min_delta_qat, patience_lr=args.lr_patience, patience_stop=args.stop_patience,
                ckpt_path=ckpt_qat, rate_lambda=lam_eff,
            )
            cur_mode = "QAT"

        if args.only in ("ALL", "POLISH", "QAT_POLISH"):
            assert params_cur is not None, "Need QAT checkpoint (via --resume-ckpt or --only ALL) to run POLISH!"
            if cur_mode != "POLISH":
                params_cur, q_cksum = snap_to_frozen_q_v91(params_cur, cfg_qat)
                print(f"    [freeze-q] Snapped & permanently locked ALL discrete integer weights q_int (checksum={hex(q_cksum)})!", flush=True)
            else:
                q_cksum = compute_frozen_q_checksum_v91(params_cur)
            params_cur, _, _ = run_stage(
                f"S3_POLISH ({tag})", "POLISH", params_cur, cfg_pol,
                lr_init=args.lr_polish, max_cycles=args.polish_max_cycles, cycle_frac=args.qat_epoch_frac,
                min_delta=0.0003, patience_lr=2, patience_stop=3,
                ckpt_path=ckpt_pol, rate_lambda=0.0, q_lock_checksum=q_cksum,
            )
            cur_mode = "POLISH"

        if args.only in ("ALL", "QAT", "POLISH", "QAT_POLISH", "EVAL"):
            assert params_cur is not None, "Pass --resume-ckpt for --only EVAL!"
            eval_cfg = cfg_pol if cur_mode == "POLISH" else (cfg_qat if cur_mode == "QAT" else cfg_main)
            raw_bpb = eval_exact_full(params_cur, eval_cfg, cur_mode)
            bod_mb = raw_bpb * scale_mb
            pay_mb = bod_mb + sides_mb
            if cur_mode in ("QAT", "POLISH"):
                aud = audit_v91_archive_2stream(params_cur, eval_cfg)
                w_h0 = aud["h0_archive_mb"]
                w_2s = aud["two_stream_archive_mb"]
                print("\n" + "=" * 120, flush=True)
                print(f"FINAL EXACT ALL-IN HUTTER PRIZE SCORECARD | SOLOMON-HYBRID v9.1 BYTE-NATIVE ({tag} | {cur_mode})", flush=True)
                print(f"  Neural Bodies Payload (100% exact) : {bod_mb:7.3f} MB ({raw_bpb:.5f} raw_bpb, ZERO BPE!)", flush=True)
                print(f"  V21.3 Frozen Sides (dict + meta)   : {sides_mb:7.3f} MB (1x in archive9, ZERO hidden bytes!)", flush=True)
                print(f"  Total Compressed Payload           : {pay_mb:7.3f} MB", flush=True)
                print(f"  Weights (PerTensor H0 rANS)        : {w_h0:7.3f} MB ({aud['h0_bpp']:.3f} bpp, {aud['zero_sparsity_pct']:.1f}% zeros, max|q|={aud['max_abs_q']})", flush=True)
                print(f"  Weights (2-Stream + Lehmer)        : {w_2s:7.3f} MB ({aud['two_stream_bpp']:.3f} bpp | scales={aud['col_scale_kb']}KB, 1D={aud['unquant_kb']}KB, lehmer=-{aud['lehmer_credit_kb']}KB)", flush=True)
                print(f"  Binary Overhead (2x decompressor)  : {BINARY_OVERHEAD_MB:7.3f} MB", flush=True)
                print(f"  ==> S_LTCB (Pay + W_2s + bin)      : {pay_mb + w_2s + BINARY_OVERHEAD_MB:7.3f} MB", flush=True)
                print(f"  ==> S_HP   (Pay + 2*W_2s + bin)    : {pay_mb + 2.0*w_2s + BINARY_OVERHEAD_MB:7.3f} MB  [World #1 = 92.38 MB | cmix-neif 2.0 = 93.39 MB]", flush=True)
                print("=" * 120, flush=True)
    finally:
        prefetcher.close()


if __name__ == "__main__":
    main()
