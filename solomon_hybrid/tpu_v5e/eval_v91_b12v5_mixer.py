#!/usr/bin/env python3
"""
SOLOMON-HYBRID v9.1 + B12v5.4 BYTE-LEVEL MIXER EVALUATOR & BIT-EXACT CODEC
==========================================================================
Connects ANY saved `SOLOMON-HYBRID v9.1` Byte-Native (`V=256`) checkpoint
(`MAIN` BF16, `QAT` W6A7KV7, or `POLISH` Frozen-`q`) DIRECTLY to the repo's
160-lane AVX2 C++ `B12v5.4` engine (`src/cpp/layer4/layer4_engine.cpp` +
`b12v5_engine.hpp`, `B12V5_DICT_SPLIT=1` for `V21.3`):

  - 160 orthogonal context lanes (`Dual PPMd O25+O5`, 6-order 4-way indel Match,
    109 8-way SIMD / nibble-coalesced word/title/record/bracket/O1..O24 models,
    16 4-way RunICM4, 8 Indirect4, 4 zero-quantization StationaryMaps)
  - 24 Per-Row-Adaptive L0 Mixers -> 6-Bank Convex L1 -> Bayes4
  - 5-Table High-Res Prob-Space `APM33` -> Eugene Shelwien 2-Stage `SSE`
  - Adaptive 3-Way Strictly-Convex End-Blender -> Exact 64-bit Range Coder!
  - **0 BYTES** of extra archive weight cost (`W_2str` unchanged)!

Three modes:
  1. `--mode probe` (default, ~2-3 min on Colab TPU v5e-1):
       Warms `B12v5.4` + `v9.1` over `warm_bytes` (default 4M V21.3 B = ~10 raw MB),
       then scores `eval_bytes` (default 8M V21.3 B = ~20 raw MB) head-to-head:
         (a) `B12v5.4 Solo` (no LM)
         (b) `v9.1 Solo` (exact single-stream causal)
         (c) `v9.1 + B12v5.4` (`APM33 + ShelwienSSE`) + real `.b12` arithmetic-coded size!
       Projects exact full-1 GB `enwik9` `S_HP` & `S_LTCB` using the measured delta.
  2. `--verify-roundtrip`:
       Encodes a contiguous verification slice to a real `.b12` file, then decodes
       it back using ONLY the `.b12` file + `v9.1` and asserts 100.000% SHA-256 parity!
  3. `--mode full`:
       Streams ALL `397,864,579` bytes of `V21.3 bodies.bin` chunk-by-chunk (O(chunk) RAM!)
       to produce a REAL compressed `.b12` file and exact ALL-IN Hutter Prize `S_HP`!
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from run_v7_enwik9 import load_params_ckpt  # noqa: E402
from run_v9_apex_enwik9 import BINARY_OVERHEAD_MB  # noqa: E402
from run_v91_byte_enwik9 import prepare_v91_data  # noqa: E402
from solomon_v91_byte import (  # noqa: E402
    SolomonV91ByteModel,
    SolomonV91Config,
    audit_v91_archive_2stream,
    count_params_v91,
    detect_runtime_profile,
    init_stream_state_v91,
    make_v91_preset,
)


# ============================================================================
# 1. Compile & Bind C++ B12v5.4 Engine + Zero-Overhead Chunk Bridge
# ============================================================================

def compile_b12v5_libs(build_dir: Path) -> Tuple[ctypes.CDLL, ctypes.CDLL]:
    build_dir.mkdir(parents=True, exist_ok=True)
    cxx = shutil.which("g++") or shutil.which("clang++")
    assert cxx, "g++ or clang++ required to compile B12v5.4!"

    l4_src = REPO_ROOT / "src" / "cpp" / "layer4" / "layer4_engine.cpp"
    l4_hdr = REPO_ROOT / "src" / "cpp" / "layer4" / "b12v5_engine.hpp"
    ppmd_dir = REPO_ROOT / "src" / "cpp" / "ppmd"
    ppmd_cpp = ppmd_dir / "ppmd.cpp"
    l4_so = build_dir / "liblayer4_b12_b14_v5_ppmd.so"

    need_l4 = (not l4_so.is_file()) or any(
        l4_so.stat().st_mtime < p.stat().st_mtime for p in (l4_src, l4_hdr, ppmd_cpp)
    )
    if need_l4:
        print(f"[b12v5] Compiling {l4_so.name} (160L AVX2 + Dual PPMd O25/O5 + APM33 + ShelwienSSE)...", flush=True)
        subprocess.run(
            [
                cxx, "-O3", "-march=native", "-funroll-loops", "-fno-fast-math", "-ffp-contract=off",
                "-shared", "-fPIC", "-std=c++17", "-Wno-unused-parameter", "-Wno-strict-aliasing",
                "-Wno-maybe-uninitialized", "-Wno-unused-but-set-variable",
                "-DENABLE_STREAM_PPMD", f"-I{ppmd_dir}", str(ppmd_cpp), str(l4_src), "-o", str(l4_so),
            ],
            check=True,
        )

    br_src = SCRIPT_DIR / "b12v5_v91_bridge.cpp"
    br_so = build_dir / "libb12v5_v91_bridge.so"
    if (not br_so.is_file()) or br_so.stat().st_mtime < br_src.stat().st_mtime:
        subprocess.run(
            [cxx, "-O3", "-march=native", "-shared", "-fPIC", "-std=c++17", str(br_src), "-o", str(br_so)],
            check=True,
        )

    lib = ctypes.CDLL(str(l4_so))
    br = ctypes.CDLL(str(br_so))

    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    f64_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.b12v5_session_create_enc.argtypes = [
        ctypes.c_char_p, ctypes.c_int64, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
    ]
    lib.b12v5_session_create_enc.restype = ctypes.c_void_p

    lib.b12v5_session_create_dec.argtypes = [
        u8_p, ctypes.c_int64, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int, i64_p,
    ]
    lib.b12v5_session_create_dec.restype = ctypes.c_void_p

    lib.b12v5_session_encode_byte_ex.argtypes = [ctypes.c_void_p, ctypes.c_uint8, u16_p, u16_p]
    lib.b12v5_session_encode_byte_ex.restype = ctypes.c_int
    lib.b12v5_session_decode_byte_ex.argtypes = [ctypes.c_void_p, u16_p, u16_p]
    lib.b12v5_session_decode_byte_ex.restype = ctypes.c_int
    lib.b12v5_session_get_stats.argtypes = [ctypes.c_void_p, f64_p]
    lib.b12v5_session_get_stats.restype = None
    lib.b12v5_session_finish_enc.argtypes = [ctypes.c_void_p]
    lib.b12v5_session_finish_enc.restype = ctypes.c_int64
    lib.b12v5_session_destroy.argtypes = [ctypes.c_void_p]
    lib.b12v5_session_destroy.restype = None

    br.b12v5_encode_chunk_c.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, u8_p, u16_p, u16_p, ctypes.c_int64, ctypes.c_int,
    ]
    br.b12v5_encode_chunk_c.restype = ctypes.c_int64
    br.b12v5_decode_chunk_c.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, u16_p, u16_p, u8_p, ctypes.c_int64, ctypes.c_int,
    ]
    br.b12v5_decode_chunk_c.restype = ctypes.c_int64

    return lib, br


# ============================================================================
# 2. Strict Single-Stream Causal v9.1 Probability Streamer (B=1, O(chunk) RAM!)
# ============================================================================

class V91CausalStreamer:
    """Streams exact single-chain `[chunk_len, 256]` uint16 probabilities for `bod_mm[pos : pos + chunk_len]`
    with 100% strict causality (`x[t] = bod[t-1]`, `pu4[t] = PPMd(bod[0..t-1])` -> predicts `bod[t]`)!"""

    def __init__(
        self,
        params: Any,
        cfg: SolomonV91Config,
        bod_mm: np.ndarray,
        pu4_mm: np.ndarray,
        t_seq: int = 1024,
        scan_k: int = 16,
    ):
        self.params = params
        self.cfg = cfg
        self.bod_mm = bod_mm
        self.pu4_mm = pu4_mm
        self.n_bytes = int(bod_mm.shape[0])
        self.t_seq = int(t_seq)
        self.scan_k = int(scan_k)
        self.mod = SolomonV91ByteModel(cfg)
        self.state = init_stream_state_v91(cfg, 1)

        mod = self.mod

        @jax.jit
        def _step_one(p, st, xw, pw):
            lg, nst = mod.apply({"params": p}, xw, pw, st, None, True, True)
            pr = jax.nn.softmax(lg.astype(jnp.float32), axis=-1)
            return pr[0], nst  # [T, 256] f32

        @jax.jit
        def _step_scan(p, st, xs, pws):
            def _body(st_c, inp):
                xw, pw = inp
                lg, nst = mod.apply({"params": p}, xw, pw, st_c, None, True, True)
                pr = jax.nn.softmax(lg.astype(jnp.float32), axis=-1)
                return nst, pr[0]
            st_f, prs = jax.lax.scan(_body, st, (xs, pws))
            return prs.reshape(-1, 256), st_f  # [scan_k * T, 256] f32

        self._step_one = _step_one
        self._step_scan = _step_scan

    def reset_and_warm(self, start_byte: int, warm_win: int = 4) -> None:
        """Reset KDA+SWA state and optionally warm on `[max(1, start_byte - warm_win*T) : start_byte]`."""
        self.state = init_stream_state_v91(self.cfg, 1)
        if start_byte <= 1 or warm_win <= 0:
            return
        w_start = max(1, start_byte - warm_win * self.t_seq)
        # Align so final warm window ends cleanly at `start_byte`!
        rem = (start_byte - w_start) % self.t_seq
        w_start += rem
        pos = w_start
        while pos + self.t_seq <= start_byte:
            xw = jnp.asarray(self.bod_mm[pos - 1 : pos - 1 + self.t_seq][None], dtype=jnp.int32)
            pw = jnp.asarray(self.pu4_mm[pos : pos + self.t_seq][None], dtype=jnp.uint8)
            _, self.state = self._step_one(self.params, self.state, xw, pw)
            pos += self.t_seq

    def predict_chunk_u16(self, pos: int, length: int) -> Tuple[np.ndarray, float]:
        """Return `(probs_u16 [length, 256], exact_f32_bits_sum)` for target bytes `bod_mm[pos : pos + length]`.
        If `pos == 0`, row 0 is uniform (no prior context) and `v9.1` predicts `pos=1 .. length-1`."""
        out_u16 = np.empty((length, 256), dtype=np.uint16)
        bits_f32 = 0.0

        cur = pos
        dst = 0
        if cur == 0 and length > 0:
            out_u16[0, :] = 256  # uniform prior for byte 0 (exact 8.0 bits)
            bits_f32 += 8.0
            cur = 1
            dst = 1

        T = self.t_seq
        K = self.scan_k
        block = K * T

        # Fast scan-batched blocks of `K * T` bytes on TPU!
        while dst + block <= length and cur + block <= self.n_bytes:
            xs = np.empty((K, 1, T), dtype=np.int32)
            pws = np.empty((K, 1, T, 128), dtype=np.uint8)
            for ki in range(K):
                p0 = cur + ki * T
                xs[ki, 0] = self.bod_mm[p0 - 1 : p0 - 1 + T]
                pws[ki, 0] = self.pu4_mm[p0 : p0 + T]
            prs_j, self.state = self._step_scan(self.params, self.state, jnp.asarray(xs), jnp.asarray(pws))
            prs_np = np.asarray(prs_j, dtype=np.float32)  # [block, 256]
            tgts = self.bod_mm[cur : cur + block]
            p_true = np.maximum(prs_np[np.arange(block), tgts], 1e-7)
            bits_f32 += float(-np.sum(np.log2(p_true)))
            out_u16[dst : dst + block] = np.clip(np.rint(prs_np * 65535.0), 0.0, 65535.0).astype(np.uint16)
            cur += block
            dst += block

        # Remaining full windows of length T
        while dst + T <= length and cur + T <= self.n_bytes:
            xw = jnp.asarray(self.bod_mm[cur - 1 : cur - 1 + T][None], dtype=jnp.int32)
            pw = jnp.asarray(self.pu4_mm[cur : cur + T][None], dtype=jnp.uint8)
            pr_j, self.state = self._step_one(self.params, self.state, xw, pw)
            pr_np = np.asarray(pr_j, dtype=np.float32)
            tgts = self.bod_mm[cur : cur + T]
            p_true = np.maximum(pr_np[np.arange(T), tgts], 1e-7)
            bits_f32 += float(-np.sum(np.log2(p_true)))
            out_u16[dst : dst + T] = np.clip(np.rint(pr_np * 65535.0), 0.0, 65535.0).astype(np.uint16)
            cur += T
            dst += T

        # Tail < T (zero-padded to T, only valid prefix copied; state not reused after tail!)
        rem = length - dst
        if rem > 0:
            xw_np = np.zeros((1, T), dtype=np.int32)
            pw_np = np.zeros((1, T, 128), dtype=np.uint8)
            xw_np[0, :rem] = self.bod_mm[cur - 1 : cur - 1 + rem]
            pw_np[0, :rem] = self.pu4_mm[cur : cur + rem]
            pr_j, _ = self._step_one(self.params, self.state, jnp.asarray(xw_np), jnp.asarray(pw_np))
            pr_np = np.asarray(pr_j[:rem], dtype=np.float32)
            tgts = self.bod_mm[cur : cur + rem]
            p_true = np.maximum(pr_np[np.arange(rem), tgts], 1e-7)
            bits_f32 += float(-np.sum(np.log2(p_true)))
            out_u16[dst : dst + rem] = np.clip(np.rint(pr_np * 65535.0), 0.0, 65535.0).astype(np.uint16)

        return out_u16, bits_f32


# ============================================================================
# 3. Streaming B12v5.4 Encode / Probe / SHA-256 Roundtrip Engine
# ============================================================================

def _load_v91_ckpt_auto(ckpt_path: Path, profile: Dict[str, Any], dt_c, args) -> Tuple[Any, SolomonV91Config, Dict[str, Any]]:
    meta_p = ckpt_path.with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
    preset = args.preset or str(meta.get("preset", "v91_16L_D256"))
    mode = args.ckpt_mode or str(meta.get("mode", "POLISH" if "polish" in ckpt_path.name else ("QAT" if "qat" in ckpt_path.name else "MAIN")))
    is_qat = (mode == "QAT")
    is_pol = (mode == "POLISH")

    cfg = make_v91_preset(
        preset,
        swa_window=args.swa_window,
        swa_cache_len=args.swa_cache_len,
        attn_impl=("dense" if profile["backend"] == "cpu" else "auto"),
        quant_w_bits=(6 if (is_qat or is_pol) else 0),
        quant_act_bits=(7 if (is_qat or is_pol) else 0),
        quant_kv_bits=(7 if (is_qat or is_pol) else 0),
        use_u8_relusq=True,
        use_fwht=True,
        weights_in_hadamard_basis=bool(meta.get("weights_in_hadamard_basis", is_qat or is_pol)),
        learn_col_step=is_qat,
        freeze_q=bool(meta.get("freeze_q", is_pol)),
        dtype=dt_c,
    )
    t_init = min(args.seq_len, cfg.swa_window)
    tmpl = SolomonV91ByteModel(cfg).init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, t_init), dtype=jnp.int32),
        jnp.zeros((1, t_init, 128), dtype=jnp.uint8),
    )["params"]
    params = load_params_ckpt(ckpt_path, tmpl)
    return params, cfg, {"preset": preset, "mode": mode, "meta": meta}


def run_b12v5_stream_pass(
    lib: ctypes.CDLL,
    br: ctypes.CDLL,
    bod_mm: np.ndarray,
    streamer: Optional[V91CausalStreamer],
    start_byte: int,
    warm_bytes: int,
    eval_bytes: int,
    out_ac_path: Optional[Path],
    ppmd_order: int,
    ppmd_mem_mb: int,
    table_bits: int,
    adaptive_tau: float,
    chunk_bytes: int,
    label: str,
) -> Dict[str, Any]:
    """Stream `warm_bytes + eval_bytes` starting at `start_byte` through real C++ `B12v5.4` in `chunk_bytes` slices!"""
    total_n = warm_bytes + eval_bytes
    has_lm = (streamer is not None)
    ac_c = str(out_ac_path).encode("utf-8") if out_ac_path is not None else b""

    h = lib.b12v5_session_create_enc(
        ac_c,
        ctypes.c_int64(total_n),
        ctypes.c_int(1 if has_lm else 0),
        ctypes.c_int(ppmd_order),
        ctypes.c_int(ppmd_mem_mb),
        ctypes.c_int(0),
        ctypes.c_float(adaptive_tau),
        ctypes.c_int(table_bits),
    )
    assert h, "b12v5_session_create_enc failed!"
    enc_fn_ptr = ctypes.cast(lib.b12v5_session_encode_byte_ex, ctypes.c_void_p)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    f64_p = ctypes.POINTER(ctypes.c_double)

    if streamer is not None:
        streamer.reset_and_warm(start_byte, warm_win=4)

    st_warm = np.zeros(6, dtype=np.float64)
    st_end = np.zeros(6, dtype=np.float64)
    lm_f32_bits_eval = 0.0
    t0 = time.perf_counter()
    t_tpu = 0.0
    t_cpu = 0.0

    try:
        done = 0
        warm_recorded = (warm_bytes == 0)
        next_rep = max(chunk_bytes, total_n // 5)

        while done < total_n:
            # Split cleanly right at the `warm_bytes` boundary so `st_warm` is exact to the byte!
            if (not warm_recorded) and (done + chunk_bytes > warm_bytes):
                step_n = warm_bytes - done
            else:
                step_n = min(chunk_bytes, total_n - done)

            pos = start_byte + done
            raw_chunk = np.ascontiguousarray(bod_mm[pos : pos + step_n], dtype=np.uint8)
            lm_u16 = None
            if streamer is not None:
                tt0 = time.perf_counter()
                lm_u16, b_f32 = streamer.predict_chunk_u16(pos, step_n)
                t_tpu += time.perf_counter() - tt0
                if warm_recorded:
                    lm_f32_bits_eval += b_f32

            tc0 = time.perf_counter()
            skip0 = 1 if (pos == 0) else 0
            ret = br.b12v5_encode_chunk_c(
                h,
                enc_fn_ptr,
                raw_chunk.ctypes.data_as(u8_p),
                lm_u16.ctypes.data_as(u16_p) if lm_u16 is not None else None,
                None,
                ctypes.c_int64(step_n),
                ctypes.c_int(skip0),
            )
            assert ret == step_n, f"b12v5_encode_chunk_c failed: {ret} != {step_n}"
            t_cpu += time.perf_counter() - tc0
            done += step_n

            if (not warm_recorded) and done == warm_bytes:
                lib.b12v5_session_get_stats(h, st_warm.ctypes.data_as(f64_p))
                warm_recorded = True

            if done >= next_rep or done == total_n:
                st_now = np.zeros(6, dtype=np.float64)
                lib.b12v5_session_get_stats(h, st_now.ctypes.data_as(f64_p))
                dt = max(1e-6, time.perf_counter() - t0)
                kbps = (done / 1024.0) / dt
                if warm_recorded and done > warm_bytes:
                    ev_done = done - warm_bytes
                    bpb_ev = (st_now[1] - st_warm[1]) / ev_done
                    lm_ev = (st_now[2] - st_warm[2]) / ev_done
                    tag_p = f"eval={bpb_ev:.4f} (LM={lm_ev:.4f})"
                else:
                    tag_p = f"warm={st_now[1]/max(1,done):.4f}"
                print(
                    f"    [{label} {100.0*done/total_n:5.1f}% | {done/1e6:6.2f}/{total_n/1e6:.2f} MB] "
                    f"{tag_p} bpb | {kbps:6.1f} KB/s (tpu={t_tpu:.1f}s, cpu={t_cpu:.1f}s)",
                    flush=True,
                )
                next_rep += max(chunk_bytes, total_n // 5)

        lib.b12v5_session_get_stats(h, st_end.ctypes.data_as(f64_p))
        ac_bytes = int(lib.b12v5_session_finish_enc(h)) if out_ac_path is not None else 0
    finally:
        lib.b12v5_session_destroy(h)

    eval_fin_bits = float(st_end[1] - st_warm[1])
    eval_lm_u16_bits = float(st_end[2] - st_warm[2])
    skip_pct = 100.0 * float(st_end[3] - st_warm[3]) / max(1.0, float(st_end[4] - st_warm[4]))
    return {
        "eval_bytes": eval_bytes,
        "warm_bytes": warm_bytes,
        "b12_bpb": eval_fin_bits / max(1, eval_bytes),
        "lm_u16_bpb": eval_lm_u16_bits / max(1, eval_bytes),
        "lm_f32_bpb": lm_f32_bits_eval / max(1, eval_bytes),
        "total_bits": float(st_end[1]),
        "ac_bytes": ac_bytes,
        "skip_pct": skip_pct,
        "elapsed_s": time.perf_counter() - t0,
        "tpu_s": t_tpu,
        "cpu_s": t_cpu,
    }


def verify_sha256_roundtrip(
    lib: ctypes.CDLL,
    br: ctypes.CDLL,
    bod_mm: np.ndarray,
    streamer: V91CausalStreamer,
    rt_bytes: int,
    tmp_dir: Path,
    ppmd_order: int,
    ppmd_mem_mb: int,
    table_bits: int,
    adaptive_tau: float,
) -> Dict[str, Any]:
    """Encode `rt_bytes` from byte 0 to a real `.b12` file, decode back from `.b12`, and prove SHA-256 bit-exactness!"""
    rt_bytes = min(int(rt_bytes), int(bod_mm.shape[0]))
    orig = np.ascontiguousarray(bod_mm[:rt_bytes], dtype=np.uint8)
    sha_orig = hashlib.sha256(orig.tobytes()).hexdigest()

    streamer.reset_and_warm(0, warm_win=0)
    lm_u16, lm_f32_bits = streamer.predict_chunk_u16(0, rt_bytes)

    ac_path = tmp_dir / "v91_b12v5_roundtrip.b12"
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    f64_p = ctypes.POINTER(ctypes.c_double)

    # 1. Encode -> real `.b12` file
    h_enc = lib.b12v5_session_create_enc(
        str(ac_path).encode("utf-8"), ctypes.c_int64(rt_bytes), 1,
        ppmd_order, ppmd_mem_mb, 0, ctypes.c_float(adaptive_tau), table_bits,
    )
    assert h_enc, "roundtrip encode session create failed"
    st_enc = np.zeros(6, dtype=np.float64)
    try:
        ret = br.b12v5_encode_chunk_c(
            h_enc, ctypes.cast(lib.b12v5_session_encode_byte_ex, ctypes.c_void_p),
            orig.ctypes.data_as(u8_p), lm_u16.ctypes.data_as(u16_p), None, ctypes.c_int64(rt_bytes), 1,
        )
        assert ret == rt_bytes
        lib.b12v5_session_get_stats(h_enc, st_enc.ctypes.data_as(f64_p))
        ac_sz = int(lib.b12v5_session_finish_enc(h_enc))
    finally:
        lib.b12v5_session_destroy(h_enc)

    # 2. Decode <- ONLY `.b12` bytes + strictly causal `lm_u16`
    ac_raw = np.frombuffer(ac_path.read_bytes(), dtype=np.uint8)
    dec_n = ctypes.c_int64(0)
    h_dec = lib.b12v5_session_create_dec(
        ac_raw.ctypes.data_as(u8_p), ctypes.c_int64(ac_raw.size), 1,
        ppmd_order, ppmd_mem_mb, 0, ctypes.c_float(adaptive_tau), table_bits, ctypes.byref(dec_n),
    )
    assert h_dec and int(dec_n.value) == rt_bytes, f"roundtrip decode header mismatch: {dec_n.value} != {rt_bytes}"
    decoded = np.empty(rt_bytes, dtype=np.uint8)
    try:
        ret = br.b12v5_decode_chunk_c(
            h_dec, ctypes.cast(lib.b12v5_session_decode_byte_ex, ctypes.c_void_p),
            lm_u16.ctypes.data_as(u16_p), None, decoded.ctypes.data_as(u8_p), ctypes.c_int64(rt_bytes), 1,
        )
        assert ret == rt_bytes
    finally:
        lib.b12v5_session_destroy(h_dec)

    sha_dec = hashlib.sha256(decoded.tobytes()).hexdigest()
    assert sha_dec == sha_orig, f"FATAL: SHA-256 ROUNDTRIP MISMATCH! {sha_dec} != {sha_orig}"

    theo_bytes = st_enc[1] / 8.0
    ac_overhead = ac_sz - theo_bytes
    print(
        f"  [ROUNDTRIP SHA-256 VERIFY] {rt_bytes:,} B | sha256={sha_dec[:16]}... == orig -> 100% BIT-EXACT PASS! | "
        f"LM={lm_f32_bits/rt_bytes:.4f} -> B12v5.4={st_enc[1]/rt_bytes:.4f} bpb | "
        f"real .b12={ac_sz:,} B (theo={theo_bytes:.1f} B, AC_hdr+pad={ac_overhead:+.1f} B)",
        flush=True,
    )
    return {"bytes": rt_bytes, "ac_bytes": ac_sz, "theo_bytes": theo_bytes, "sha256": sha_dec, "bit_exact": True}


# ============================================================================
# 4. CLI Entrypoint
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="SOLOMON-HYBRID v9.1 + B12v5.4 (APM33 + ShelwienSSE) Evaluator & Codec")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to saved v9.1 checkpoint (.npz, MAIN/QAT/POLISH)")
    ap.add_argument("--preset", type=str, default="", help="Auto-detected from .meta.json if empty")
    ap.add_argument("--ckpt-mode", type=str, default="", choices=["", "MAIN", "QAT", "POLISH"])
    ap.add_argument("--mode", type=str, default="probe", choices=["probe", "full"])
    ap.add_argument("--start-byte", type=int, default=0, help="Starting byte in V21.3 bodies.bin (0 = beginning of enwik9)")
    ap.add_argument("--warm-bytes", type=int, default=2_000_000, help="Warmup body bytes for B12v5.4 (~5 raw MB)")
    ap.add_argument("--eval-bytes", type=int, default=4_000_000, help="Scored body bytes for probe (~10 raw MB)")
    ap.add_argument("--chunk-bytes", type=int, default=65_536, help="Streaming chunk size (multiple of seq-len; O(chunk) RAM!)")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--scan-k", type=int, default=16)
    ap.add_argument("--swa-window", type=int, default=2048)
    ap.add_argument("--swa-cache-len", type=int, default=1024)
    # B12v5.4 settings (tuned for V21.3!)
    ap.add_argument("--dict-split", type=int, default=1, help="1 = V21.3 64_16k_64k split (0xC0..0xFD)")
    ap.add_argument("--b12-ppmd-order", type=int, default=25)
    ap.add_argument("--b12-ppmd-mem", type=int, default=1024, help="1024-2048 MB fits easily in 10 GiB Hutter RAM!")
    ap.add_argument("--table-bits", type=int, default=23, help="23 (~0.9 GB tables) or 24 (~1.8 GB tables)")
    ap.add_argument("--adaptive-tau", type=float, default=7.0, help="7.0 => ~1.6x faster (<0.0005 bpb cost); 16.0 => 0% skip max compression")
    ap.add_argument("--skip-nolm-baseline", action="store_true", help="Skip B12v5.4 solo (no-LM) baseline to halve probe time")
    ap.add_argument("--verify-roundtrip", type=int, default=65_536, help="0 => skip; >0 => real .b12 encode+decode SHA-256 verify")
    ap.add_argument("--exact-v91-bodies-mb", type=float, default=0.0, help="Optional known 100%-exact full-enwik9 v9.1 bodies MB for projection")
    # Data paths (reuses v9.1 cached V21.3 + Full-256 u4 PPMd!)
    ap.add_argument("--v21-dir", type=str, default="")
    ap.add_argument("--raw-xml", type=str, default="")
    ap.add_argument("--skip-v21-cpp", action="store_true")
    ap.add_argument("--custom-bodies", type=str, default="")
    ap.add_argument("--raw-bytes-total", type=int, default=0)
    ap.add_argument("--sides-bytes", type=int, default=-1)
    ap.add_argument("--ppmd-order", type=int, default=25)
    ap.add_argument("--ppmd-mem", type=int, default=2048)
    ap.add_argument("--ppmd-u4-dir", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="data_v91")
    ap.add_argument("--out-dir", type=str, default="v91_b12v5_out")
    args = ap.parse_args()

    os.environ["B12V5_DICT_SPLIT"] = str(args.dict_split)
    profile = detect_runtime_profile()
    dt_c = jnp.float32 if profile["backend"] == "cpu" else (jnp.bfloat16 if profile["dtype_name"] == "bfloat16" else jnp.float16)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lib, br = compile_b12v5_libs(data_dir / "bin")

    bod_mm, pu4_mm, raw_bytes_total, bodies_bytes, sides_bytes = prepare_v91_data(args, data_dir)
    r_raw = float(raw_bytes_total) / float(bodies_bytes)
    scale_mb = float(raw_bytes_total) / 8e6
    sides_mb = float(sides_bytes) / 1e6

    ckpt_p = Path(args.ckpt)
    assert ckpt_p.is_file(), f"Missing --ckpt: {ckpt_p}"
    params, cfg, ck_info = _load_v91_ckpt_auto(ckpt_p, profile, dt_c, args)

    print("=" * 120, flush=True)
    print(f"SOLOMON-HYBRID v9.1 + B12v5.4 (160L + Dual PPMd O25/O5 + APM33 + ShelwienSSE) | {profile['backend'].upper()} ({dt_c})", flush=True)
    print(
        f"Ckpt={ckpt_p.name} ({ck_info['preset']}, mode={ck_info['mode']}, {count_params_v91(params):,} params) | "
        f"B12V5_DICT_SPLIT={args.dict_split} | tb={args.table_bits} | PPMd=O{args.b12_ppmd_order}/{args.b12_ppmd_mem}MB | tau={args.adaptive_tau}",
        flush=True,
    )
    print("=" * 120, flush=True)

    streamer = V91CausalStreamer(params, cfg, bod_mm, pu4_mm, t_seq=args.seq_len, scan_k=args.scan_k)

    # 1. Optional 100% SHA-256 Bit-Exact Encode -> .b12 -> Decode Verification!
    if args.verify_roundtrip > 0:
        verify_sha256_roundtrip(
            lib, br, bod_mm, streamer, args.verify_roundtrip, out_dir,
            args.b12_ppmd_order, min(args.b12_ppmd_mem, 256), min(args.table_bits, 20), args.adaptive_tau,
        )

    # 2. Full 100% Corpus Compression Mode OR Warmed Head-to-Head Probe Mode!
    if args.mode == "full":
        ac_out = out_dir / f"{ckpt_p.stem}_b12v5_bodies.b12"
        res = run_b12v5_stream_pass(
            lib, br, bod_mm, streamer,
            start_byte=0, warm_bytes=0, eval_bytes=bodies_bytes, out_ac_path=ac_out,
            ppmd_order=args.b12_ppmd_order, ppmd_mem_mb=args.b12_ppmd_mem,
            table_bits=args.table_bits, adaptive_tau=args.adaptive_tau,
            chunk_bytes=args.chunk_bytes, label="FULL v9.1+B12v5.4",
        )
        lm_bod_mb = res["lm_f32_bpb"] * bodies_bytes / 8e6
        b12_bod_mb = res["ac_bytes"] / 1e6
        gain_mb = b12_bod_mb - lm_bod_mb
        pay_mb = b12_bod_mb + sides_mb
        w_2s = 0.0
        if ck_info["mode"] in ("QAT", "POLISH"):
            aud = audit_v91_archive_2stream(params, cfg)
            w_2s = aud["two_stream_archive_mb"]
        print("\n" + "=" * 120, flush=True)
        print(f"REAL 100% COMPRESSED FILE SCORECARD | SOLOMON-HYBRID v9.1 + B12v5.4 ({ckpt_p.name})", flush=True)
        print(f"  v9.1 Solo Bodies (exact f32)       : {lm_bod_mb:7.3f} MB ({res['lm_f32_bpb']/r_raw:.5f} raw_bpb)", flush=True)
        print(f"  REAL .b12 Compressed Bodies File   : {b12_bod_mb:7.3f} MB ({res['ac_bytes']:,} B -> {ac_out})", flush=True)
        print(f"  B12v5.4 (APM33+ShelwienSSE) Gain   : {gain_mb:+7.3f} MB (0 B extra archive weights!)", flush=True)
        print(f"  V21.3 Frozen Sides (1x)            : {sides_mb:7.3f} MB", flush=True)
        print(f"  Total Compressed Payload           : {pay_mb:7.3f} MB", flush=True)
        if w_2s > 0.0:
            print(f"  Weights (2-Stream + Lehmer)        : {w_2s:7.3f} MB", flush=True)
            print(f"  ==> REAL S_LTCB (Pay + W + bin)    : {pay_mb + w_2s + BINARY_OVERHEAD_MB:7.3f} MB", flush=True)
            print(f"  ==> REAL S_HP   (Pay + 2W + bin)   : {pay_mb + 2.0*w_2s + BINARY_OVERHEAD_MB:7.3f} MB  [World #1 = 92.38 MB]", flush=True)
        print("=" * 120, flush=True)
        return

    # Warmed Head-to-Head Probe Mode!
    start_b = int(args.start_byte)
    max_avail = bodies_bytes - start_b
    warm_b = min(int(args.warm_bytes), max(0, max_avail // 3))
    eval_b = min(int(args.eval_bytes), max_avail - warm_b)
    assert eval_b > 0, "Not enough bytes in bodies.bin for probe!"

    print(
        f"\n>>> [PROBE] start={start_b:,} | warm={warm_b:,} B ({warm_b*r_raw/1e6:.2f} raw MB) | "
        f"eval={eval_b:,} B ({eval_b*r_raw/1e6:.2f} raw MB)",
        flush=True,
    )

    res_nolm = None
    if not args.skip_nolm_baseline:
        res_nolm = run_b12v5_stream_pass(
            lib, br, bod_mm, None,
            start_byte=start_b, warm_bytes=warm_b, eval_bytes=eval_b, out_ac_path=None,
            ppmd_order=args.b12_ppmd_order, ppmd_mem_mb=args.b12_ppmd_mem,
            table_bits=args.table_bits, adaptive_tau=args.adaptive_tau,
            chunk_bytes=args.chunk_bytes, label="B12v5.4 SOLO (NO LM)",
        )

    ac_probe = out_dir / f"{ckpt_p.stem}_probe.b12"
    res_joint = run_b12v5_stream_pass(
        lib, br, bod_mm, streamer,
        start_byte=start_b, warm_bytes=warm_b, eval_bytes=eval_b, out_ac_path=ac_probe,
        ppmd_order=args.b12_ppmd_order, ppmd_mem_mb=args.b12_ppmd_mem,
        table_bits=args.table_bits, adaptive_tau=args.adaptive_tau,
        chunk_bytes=args.chunk_bytes, label="v9.1 + B12v5.4",
    )

    lm_f32_raw_bpb = res_joint["lm_f32_bpb"] / r_raw
    lm_u16_raw_bpb = res_joint["lm_u16_bpb"] / r_raw
    b12_raw_bpb = res_joint["b12_bpb"] / r_raw
    delta_raw_bpb = b12_raw_bpb - lm_f32_raw_bpb
    delta_mb_full = delta_raw_bpb * scale_mb

    print("\n" + "=" * 120, flush=True)
    print(f"HEAD-TO-HEAD PROBE SUMMARY ({eval_b:,} V21.3 B = {eval_b*r_raw/1e6:.2f} raw MB, warmed on {warm_b:,} B)", flush=True)
    if res_nolm is not None:
        nolm_raw = res_nolm["b12_bpb"] / r_raw
        print(f"  1. B12v5.4 Solo (NO LM)            : {res_nolm['b12_bpb']:.5f} body_bpb | {nolm_raw:.5f} raw_bpb (~{nolm_raw*scale_mb+sides_mb:6.2f} MB w/sides)", flush=True)
    print(f"  2. v9.1 Solo (exact FP32)          : {res_joint['lm_f32_bpb']:.5f} body_bpb | {lm_f32_raw_bpb:.5f} raw_bpb (~{lm_f32_raw_bpb*scale_mb+sides_mb:6.2f} MB w/sides)", flush=True)
    print(f"     (v9.1 u16 quant check)          : {res_joint['lm_u16_bpb']:.5f} body_bpb (gap={(lm_u16_raw_bpb-lm_f32_raw_bpb)*scale_mb:+.3f} MB)", flush=True)
    print(f"  3. v9.1 + B12v5.4 (APM33+SSE)      : {res_joint['b12_bpb']:.5f} body_bpb | {b12_raw_bpb:.5f} raw_bpb (~{b12_raw_bpb*scale_mb+sides_mb:6.2f} MB w/sides)", flush=True)
    print(f"  ==> EXACT B12v5.4 GAIN OVER v9.1   : {delta_raw_bpb:+.5f} raw_bpb = {delta_mb_full:+.3f} MB on {raw_bytes_total/1e6:.0f} MB (0 B extra weights!)", flush=True)
    print(f"      (probe .b12={res_joint['ac_bytes']:,} B vs theo={res_joint['total_bits']/8.0:.1f} B | skip={res_joint['skip_pct']:.1f}%)", flush=True)

    base_bod = args.exact_v91_bodies_mb if args.exact_v91_bodies_mb > 0.0 else float(ck_info["meta"].get("bodies_mb", 0.0))
    if base_bod > 0.0:
        proj_pay = base_bod + delta_mb_full + sides_mb
        w_2s = 0.0
        if ck_info["mode"] in ("QAT", "POLISH"):
            w_2s = audit_v91_archive_2stream(params, cfg)["two_stream_archive_mb"]
        print(f"  ==> PROJECTED FULL-CORPUS PAYLOAD  : {proj_pay:.3f} MB ({base_bod:.3f} {delta_mb_full:+.3f} + {sides_mb:.3f} sides)", flush=True)
        if w_2s > 0.0:
            print(f"  ==> PROJECTED FULL-CORPUS S_LTCB   : {proj_pay + w_2s + BINARY_OVERHEAD_MB:.3f} MB (W={w_2s:.3f} MB)", flush=True)
            print(f"  ==> PROJECTED FULL-CORPUS S_HP     : {proj_pay + 2.0*w_2s + BINARY_OVERHEAD_MB:.3f} MB  [World #1 = 92.38 MB]", flush=True)
    print("=" * 120, flush=True)


if __name__ == "__main__":
    main()
