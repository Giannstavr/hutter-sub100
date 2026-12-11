"""Bricks B12 + B13 + B14: Ultra-Fast Unified Layer 4 Engine + Continuous BITLSTM-48.

Provides:
  1. Automatic compilation & binding of `src/cpp_layer4/layer4_engine.cpp`
     (C++17 AVX2/FMA, strict IEEE-754 `-fno-fast-math -ffp-contract=off`,
     zero heap churn, L2/L3-hot flat mixer tables, Adaptive Depth fast-path).
  2. Exact Numba-JIT LLVM mirror (`_numba_layer4_b12_b13`) when no C++ compiler
     is installed locally (Windows), enabling instant local A/B verification.
  3. Brick B14 `RichContinuousBitLSTM` (32-dim B12+B13 rich features + optional
     16-dim projected LM hidden state -> 48-cell LSTM):
       - Trained with Stateful Truncated BPTT (carrying (h, c) across windows!)
       - Evaluated in a SINGLE CONTINUOUS PASS without EVER resetting (h, c)!
       - Quantized to INT8 with exact 2x LZMA weight cost (~19 KB!) and
         benchmarked directly through the C++ AVX2 continuous-state kernel!
"""

from __future__ import annotations

import ctypes
import lzma
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import numba as nb

    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False


@dataclass
class Layer4Result:
    n_bytes: int
    lm_bpb: float
    l0_bpb: float
    l1_bay_bpb: float
    sse1_bpb: float
    sse2_bpb: float
    match_hit_rate: float
    skip_rate: float
    grammar_active_rate: float
    elapsed_sec: float
    backend: str
    bit_feats: Optional[np.ndarray] = None      # [trace_n * 8, 32] float32
    bit_targets: Optional[np.ndarray] = None    # [trace_n * 8] uint8
    bit_skipped: Optional[np.ndarray] = None    # [trace_n * 8] uint8
    ac_bytes: int = 0                           # Real arithmetic-coded file bytes written (if out_ac_path set)


# ---------------------------------------------------------------------------
# C++17 AVX2 Shared Library Compiler & Wrapper
# ---------------------------------------------------------------------------
def compile_layer4_cpp(work_dir: Path, repo_root: Path) -> Optional[Path]:
    """Compile `src/cpp/layer4/layer4_engine.cpp` (v4 64-lane AVX2 + streaming PPMd O25)."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        return None
    src = repo_root / "src" / "cpp" / "layer4" / "layer4_engine.cpp"
    if not src.exists():
        return None
    ppmd_dir = repo_root / "src" / "cpp" / "ppmd"
    ppmd_cpp = ppmd_dir / "ppmd.cpp"
    has_ppmd_src = ppmd_cpp.exists()
    work_dir.mkdir(parents=True, exist_ok=True)
    so_path = work_dir / ("liblayer4_b12_b14_v4_ppmd.so" if has_ppmd_src else "liblayer4_b12_b14_v4.so")
    v5_hpp = src.parent / "b12v5_engine.hpp"
    src_mtime = max(
        src.stat().st_mtime,
        v5_hpp.stat().st_mtime if v5_hpp.exists() else 0.0,
        ppmd_cpp.stat().st_mtime if has_ppmd_src else 0.0,
    )
    if not so_path.exists() or src_mtime > so_path.stat().st_mtime:
        cmd = [
            cxx, "-O3", "-march=native", "-funroll-loops", "-fno-fast-math", "-ffp-contract=off",
            "-shared", "-fPIC", "-std=c++17", "-Wno-unused-parameter", "-Wno-strict-aliasing",
            "-Wno-maybe-uninitialized", "-Wno-unused-but-set-variable",
        ]
        if has_ppmd_src:
            cmd += ["-DENABLE_STREAM_PPMD", f"-I{ppmd_dir}", str(ppmd_cpp)]
        cmd += [str(src), "-o", str(so_path)]
        subprocess.run(cmd, check=True)
    return so_path


def _run_cpp_b12_b13(
    so_path: Path,
    bodies: np.ndarray,
    lm_probs_u16: Optional[np.ndarray],
    ppmd_logp_u8: Optional[np.ndarray],
    fw_probs_u16: Optional[np.ndarray],
    adaptive_tau: float,
    table_bits: int,
    trace_start_byte: int,
    trace_n_bytes: int,
    stream_ppmd_order: int = 0,
    stream_ppmd_mem_mb: int = 0,
    stream_ppmd_use_disk: bool = False,
    out_ac_path: Optional[Path] = None,
    out_prelm_bits_path: Optional[Path] = None,
    out_ppmd_diag_path: Optional[Path] = None,
) -> Layer4Result:
    lib = ctypes.CDLL(str(so_path))
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.run_layer4_b12_b13.argtypes = [
        u8_p, ctypes.c_int64,
        u16_p, u8_p, u16_p,
        ctypes.c_float, ctypes.c_int,
        f64_p,
        ctypes.c_int64, ctypes.c_int64,
        f32_p, u8_p, u8_p,
    ]
    lib.run_layer4_b12_b13.restype = None

    lib.run_layer4_b12_b13_stream_ppmd_ex.argtypes = [
        u8_p, ctypes.c_int64,
        u16_p, u16_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        f64_p,
        ctypes.c_int64, ctypes.c_int64,
        f32_p, u8_p, u8_p,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        i64_p,
    ]
    lib.run_layer4_b12_b13_stream_ppmd_ex.restype = None

    if out_ac_path is not None and hasattr(lib, "verify_range_coder_self_test"):
        lib.verify_range_coder_self_test.argtypes = []
        lib.verify_range_coder_self_test.restype = ctypes.c_int
        assert lib.verify_range_coder_self_test() == 1, "C++ Binary Arithmetic Range Coder self-test FAILED!"

    b_arr = np.ascontiguousarray(bodies, dtype=np.uint8)
    n = len(b_arr)

    lm_ptr = None
    if lm_probs_u16 is not None:
        lm_c = np.ascontiguousarray(lm_probs_u16, dtype=np.uint16)
        lm_ptr = lm_c.ctypes.data_as(u16_p)
    pp_ptr = None
    if ppmd_logp_u8 is not None:
        pp_c = np.ascontiguousarray(ppmd_logp_u8, dtype=np.uint8)
        pp_ptr = pp_c.ctypes.data_as(u8_p)
    fw_ptr = None
    if fw_probs_u16 is not None:
        fw_c = np.ascontiguousarray(fw_probs_u16, dtype=np.uint16)
        fw_ptr = fw_c.ctypes.data_as(u16_p)

    out_res = np.zeros(8, dtype=np.float64)
    ac_written = ctypes.c_int64(0)
    if trace_n_bytes > 0:
        bit_feats = np.empty((trace_n_bytes * 8, 32), dtype=np.float32)
        bit_targets = np.empty((trace_n_bytes * 8,), dtype=np.uint8)
        bit_skipped = np.empty((trace_n_bytes * 8,), dtype=np.uint8)
        bf_ptr = bit_feats.ctypes.data_as(f32_p)
        bt_ptr = bit_targets.ctypes.data_as(u8_p)
        bs_ptr = bit_skipped.ctypes.data_as(u8_p)
    else:
        bit_feats = bit_targets = bit_skipped = None
        bf_ptr = bt_ptr = bs_ptr = None

    ac_p = str(out_ac_path).encode("utf-8") if out_ac_path is not None else None
    pb_p = str(out_prelm_bits_path).encode("utf-8") if out_prelm_bits_path is not None else None
    pd_p = str(out_ppmd_diag_path).encode("utf-8") if out_ppmd_diag_path is not None else None

    t0 = time.time()
    if (stream_ppmd_order > 0 and stream_ppmd_mem_mb > 0 and pp_ptr is None) or ac_p or pb_p or pd_p:
        lib.run_layer4_b12_b13_stream_ppmd_ex(
            b_arr.ctypes.data_as(u8_p), n,
            lm_ptr, fw_ptr,
            ctypes.c_int(stream_ppmd_order), ctypes.c_int(stream_ppmd_mem_mb),
            ctypes.c_int(1 if stream_ppmd_use_disk else 0),
            ctypes.c_float(adaptive_tau), ctypes.c_int(table_bits),
            out_res.ctypes.data_as(f64_p),
            ctypes.c_int64(trace_start_byte), ctypes.c_int64(trace_n_bytes),
            bf_ptr, bt_ptr, bs_ptr,
            ac_p, pb_p, pd_p,
            ctypes.byref(ac_written),
        )
        backend_tag = f"C++17-AVX2-64L+PPMdO{stream_ppmd_order}({stream_ppmd_mem_mb}MB)" if stream_ppmd_order > 0 else "C++17-AVX2-64L"
    else:
        lib.run_layer4_b12_b13(
            b_arr.ctypes.data_as(u8_p), n,
            lm_ptr, pp_ptr, fw_ptr,
            ctypes.c_float(adaptive_tau), ctypes.c_int(table_bits),
            out_res.ctypes.data_as(f64_p),
            ctypes.c_int64(trace_start_byte), ctypes.c_int64(trace_n_bytes),
            bf_ptr, bt_ptr, bs_ptr,
        )
        backend_tag = "C++17-AVX2-64L"
    dt = time.time() - t0
    inv_n = 1.0 / max(n, 1)
    return Layer4Result(
        n_bytes=n,
        lm_bpb=float(out_res[0] * inv_n),
        l0_bpb=float(out_res[1] * inv_n),
        l1_bay_bpb=float(out_res[2] * inv_n),
        sse1_bpb=float(out_res[3] * inv_n),
        sse2_bpb=float(out_res[4] * inv_n),
        match_hit_rate=float(out_res[5]),
        skip_rate=float(out_res[6]),
        grammar_active_rate=float(out_res[7]),
        elapsed_sec=dt,
        backend=backend_tag,
        bit_feats=bit_feats,
        bit_targets=bit_targets,
        bit_skipped=bit_skipped,
        ac_bytes=int(ac_written.value),
    )


# ---------------------------------------------------------------------------
# Numba-JIT LLVM Local Mirror (Exact B12+B13 Algorithm for Windows Verification)
# ---------------------------------------------------------------------------
def _build_lut_and_automaton():
    n_st = 4096
    st = np.empty(n_st + 1, dtype=np.float32)
    sq = np.empty(n_st + 1, dtype=np.float32)
    for i in range(n_st + 1):
        p = min(max(i / n_st, 1e-6), 1.0 - 1e-6)
        st[i] = math.log(p / (1.0 - p))
        x = -16.0 + i * (32.0 / n_st)
        sq[i] = 1.0 / (1.0 + math.exp(-x))
    exp_u8 = np.exp(-np.arange(256, dtype=np.float32) * (16.0 / 255.0)).astype(np.float32)

    n0 = np.zeros(256, dtype=np.int32)
    n1 = np.zeros(256, dtype=np.int32)
    s = 0
    for tot in range(16):
        for c1 in range(tot + 1):
            if s < 256:
                n0[s] = tot - c1
                n1[s] = c1
                s += 1
    rem_tot = 16
    while s < 256:
        for q in range(15):
            if s < 256:
                c1 = (rem_tot * q + 7) // 14
                n0[s] = rem_tot - c1
                n1[s] = c1
                s += 1
        rem_tot = min(400, (rem_tot * 3) // 2 + 2)

    next_st = np.zeros((256, 2), dtype=np.uint8)
    init_p = np.zeros(256, dtype=np.float32)
    for i in range(256):
        p = (n1[i] + 0.5) / (n0[i] + n1[i] + 1.0)
        init_p[i] = min(max(p, 0.002), 0.998)
        for bit in range(2):
            a0 = int(n0[i]) + (1 if bit == 0 else 0)
            a1 = int(n1[i]) + (1 if bit == 1 else 0)
            if bit == 0 and a1 > 2:
                a1 = (a1 + 1) >> 1
            if bit == 1 and a0 > 2:
                a0 = (a0 + 1) >> 1
            if a0 + a1 > 400:
                a0 = (a0 + 1) >> 1
                a1 = (a1 + 1) >> 1
            d = (n0 - a0) ** 2 + (n1 - a1) ** 2
            next_st[i, bit] = int(np.argmin(d))
    return st, sq, exp_u8, next_st, init_p


if _HAS_NUMBA:
    @nb.njit(cache=True)
    def _nb_stretch(p: float, st: np.ndarray) -> float:
        idx = int(p * 4096.0 + 0.5)
        if idx < 0:
            idx = 0
        elif idx > 4096:
            idx = 4096
        return float(st[idx])

    @nb.njit(cache=True)
    def _nb_squash(x: float, sq: np.ndarray) -> float:
        if x <= -16.0:
            return 1e-7
        if x >= 16.0:
            return 1.0 - 1e-7
        idx = int((x + 16.0) * 128.0 + 0.5)
        return float(sq[idx])

    @nb.njit(cache=True)
    def _nb_hmix(h: np.uint64, v: np.uint64) -> np.uint64:
        return h ^ (v + np.uint64(0x9E3779B97F4A7C15) + (h << np.uint64(6)) + (h >> np.uint64(2)))

    @nb.njit(cache=True)
    def _nb_sm64(x: np.uint64) -> np.uint64:
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))

    @nb.njit(cache=True)
    def _nb_cls8(b: int) -> int:
        if b == 32 or b == 10 or b == 9:
            return 0
        if 97 <= b <= 122:
            return 1
        if 65 <= b <= 90:
            return 2
        if 48 <= b <= 57:
            return 3
        if b < 0x20:
            return 4
        if b < 0x80:
            return 5
        if b < 0xD0:
            return 6
        return 7

    @nb.njit(cache=True)
    def _numba_layer4_b12_b13_core(
        data: np.ndarray,
        has_lm: bool,
        lm_probs_u16: np.ndarray,
        has_ppmd: bool,
        ppmd_logp_u8: np.ndarray,
        adaptive_tau: float,
        table_bits: int,
        st_lut: np.ndarray,
        sq_lut: np.ndarray,
        exp_u8: np.ndarray,
        next_st: np.ndarray,
        init_p: np.ndarray,
        trace_start: int,
        trace_n: int,
        out_feats: np.ndarray,
        out_targets: np.ndarray,
        out_skipped: np.ndarray,
    ) -> np.ndarray:
        n = len(data)
        inv_ln2 = 1.0 / math.log(2.0)

        # 22 pre-stretched StateMaps + zero-branch rate_lut
        N_SM = 22
        sm_p = np.empty((N_SM, 256), dtype=np.float32)
        sm_l = np.empty((N_SM, 256), dtype=np.float32)
        sm_c = np.full((N_SM, 256), 4, dtype=np.uint16)
        rate_lut = np.empty(513, dtype=np.float32)
        for c_i in range(513):
            rate_lut[c_i] = (1.0 / (c_i + 2.0)) if c_i < 16 else (0.04 if c_i < 64 else 0.015)
        for m in range(N_SM):
            for s in range(256):
                sm_p[m, s] = init_p[s]
                sm_l[m, s] = _nb_stretch(float(init_p[s]), st_lut)

        # Nibble-Coalesced 16-Byte Cache-Line Blocks (4x fewer DRAM cache misses!)
        BLK_BIG = np.uint64((1 << (table_bits - 4)) - 1)
        BLK_MED = np.uint64((1 << (table_bits - 5)) - 1)
        SZ_BIG = (int(BLK_BIG) + 1) << 4
        SZ_MED = (int(BLK_MED) + 1) << 4

        t_o1 = np.zeros(256 * 256, dtype=np.uint8)
        # 10 BIG nibble-coalesced tables: 0..3 (W0..W3), 4..6 (O2,O3,O4), 7 (O6), 8 (O5), 9 (O8)
        nc_big = np.zeros((10, SZ_BIG), dtype=np.uint8)
        # 11 MED nibble-coalesced tables: 0..4 (W4..W8), 5..10 (Sp13,Sp24,DInd,Br,Col,Run)
        nc_med = np.zeros((11, SZ_MED), dtype=np.uint8)

        M_LB = (1 << 18) - 1
        last_byte_after = np.zeros(M_LB + 1, dtype=np.uint8)

        # 2-Way Associative 5-Order Match Bank (same RAM, 2 recent positions per bucket!)
        mbits = min(table_bits + 1, 22)
        M_MAT = np.uint64((1 << (mbits - 1)) - 1)
        mat_tab = np.full((5, int(M_MAT) + 1, 2), -1, dtype=np.int32)
        mat_min = np.array([4, 6, 9, 13, 4], dtype=np.int32)
        mat_ptr = np.full(5, -1, dtype=np.int32)
        mat_len = np.zeros(5, dtype=np.int32)
        mat_alive = np.zeros(5, dtype=np.uint8)
        mat_pb = np.zeros(5, dtype=np.uint8)
        mat_clog = np.zeros(5, dtype=np.float32)

        # Bracket stack & Grammar match
        br_stack = np.zeros(16, dtype=np.uint8)
        br_depth = 0
        br_dist = 0
        g_tgt = np.zeros(96, dtype=np.uint8)
        g_tlen = 0
        g_lpos = 0
        g_state = 0
        g_active = False
        g_exp = 0
        g_gidx = 0
        g_conf = np.full(64, 0.55, dtype=np.float32)
        g_cnt = np.full(64, 2, dtype=np.uint16)
        recent4 = np.uint32(0)

        # L0 Column Precond (lanes 6..31)
        pc_v = np.ones(32, dtype=np.float32)
        pc_r = np.ones(32, dtype=np.float32)
        pc_n = 0

        # 16-Feature Warmed-Up Adaptive Depth Gate
        ad_w = np.zeros(16, dtype=np.float32)
        if has_lm:
            ad_w[1] = 0.80
            ad_w[2] = 0.20 if has_ppmd else 0.0
            ad_w[3] = 0.12
        elif has_ppmd:
            ad_w[2] = 0.85
            ad_w[3] = 0.15
            ad_w[4] = 0.08
        else:
            ad_w[3] = 0.28
            ad_w[4] = 0.18
            ad_w[5] = 0.18
            ad_w[6] = 0.18
            ad_w[7] = 0.14
            ad_w[8] = 0.14
        ad_g = np.ones(16, dtype=np.float32)
        ad_f = np.zeros(16, dtype=np.float32)

        # Bayes 4-Expert
        b_lw = np.zeros(4, dtype=np.float64)
        b_pk = np.full(4, 0.5, dtype=np.float64)
        w_bay = 0.25

        # 16 Flat L0 Mixers
        M0 = 16
        kRows = np.array([256, 2048, 512, 256, 512, 512, 512, 1024, 256, 256, 256, 256, 1024, 256, 256, 8], dtype=np.int32)
        kLr0 = np.array([0.0040, 0.0030, 0.0040, 0.0045, 0.0035, 0.0035, 0.0035, 0.0030,
                         0.0045, 0.0040, 0.0045, 0.0045, 0.0030, 0.0040, 0.0045, 0.0012], dtype=np.float32)
        row_off = np.zeros(M0, dtype=np.int32)
        tot_rows = 0
        for m in range(M0):
            row_off[m] = tot_rows
            tot_rows += kRows[m]
        W0 = np.zeros((tot_rows, 32), dtype=np.float32)
        if has_lm:
            W0[:, 0] = 0.78
            if has_ppmd:
                W0[:, 1] = 0.16
            W0[:, 10] = 0.08
            W0[:, 21] = 0.04
        elif has_ppmd:
            W0[:, 1] = 0.75
            W0[:, 10] = 0.12
            W0[:, 21] = 0.06
        else:
            W0[:, 4] = 0.16
            W0[:, 10] = 0.22
            W0[:, 21] = 0.20
            W0[:, 22] = 0.18
            W0[:, 23] = 0.16
            W0[:, 12] = 0.14

        W1_base = np.zeros(32, dtype=np.float32)
        G1_base = np.ones(32, dtype=np.float32)
        for m in range(M0):
            W1_base[m] = 1.0 / M0
        W1_add = np.zeros((64, 32), dtype=np.float32)

        # Dual SSE
        sse1_p = np.empty((256, 65), dtype=np.float32)
        sse1_n = np.full((256, 65), 8, dtype=np.uint16)
        sse2_p = np.empty((512, 65), dtype=np.float32)
        sse2_n = np.full((512, 65), 8, dtype=np.uint16)
        for b in range(65):
            p0 = _nb_squash(-8.0 + b * (16.0 / 64.0), sq_lut)
            sse1_p[:, b] = p0
            sse2_p[:, b] = p0

        wh = np.array([
            np.uint64(0xCBF29CE484222325), np.uint64(0x1111111111111111),
            np.uint64(0x2222222222222222), np.uint64(0x3333333333333333),
            np.uint64(0x4444444444444444),
        ], dtype=np.uint64)
        hb = np.zeros(10, dtype=np.uint64)
        hm = np.zeros(11, dtype=np.uint64)
        blkb = np.zeros(10, dtype=np.int64)
        blkm = np.zeros(11, dtype=np.int64)
        sb = np.zeros(10, dtype=np.uint8)
        smv = np.zeros(11, dtype=np.uint8)
        sm_big_id = np.array([0, 1, 2, 3, 10, 11, 12, 19, 20, 21], dtype=np.int32)
        sm_med_id = np.array([4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18], dtype=np.int32)
        cur_wlen = 0
        col_pos = 0
        prev_nl_byte = 0
        run_len = 0
        prev_cls1 = 0
        prev_cls2 = 0
        prev_cls3 = 0

        lm_tree = np.zeros(512, dtype=np.float32)
        pp_tree = np.zeros(512, dtype=np.float32)
        x = np.zeros(32, dtype=np.float32)
        xt = np.zeros(32, dtype=np.float32)
        z1_in = np.zeros(32, dtype=np.float32)
        c0 = np.zeros(M0, dtype=np.int32)
        s4 = np.zeros(4, dtype=np.float32)

        lm_bits = 0.0
        l0_bits = 0.0
        l1_bits = 0.0
        sse1_bits = 0.0
        sse2_bits = 0.0
        match_hits = 0
        tot_bits_cnt = 0
        skip_bits_cnt = 0
        gram_cnt = 0
        prev_bit_f = 0.5
        prev_err = 0.0
        prev_surp = 0.5
        active_steps = 0

        for i in range(n):
            true_b = int(data[i])
            prev1 = int(data[i - 1]) if i >= 1 else 0
            prev2 = int(data[i - 2]) if i >= 2 else 0
            prev3 = int(data[i - 3]) if i >= 3 else 0
            prev4 = int(data[i - 4]) if i >= 4 else 0
            prev5 = int(data[i - 5]) if i >= 5 else 0
            prev6 = int(data[i - 6]) if i >= 6 else 0
            prev7 = int(data[i - 7]) if i >= 7 else 0
            prev8 = int(data[i - 8]) if i >= 8 else 0

            lmax = 0.0
            lent = 0.0
            pmax = 0.0
            lm_top1 = 0
            if has_lm:
                lsum = 0.0
                for j in range(256):
                    lv = float(lm_probs_u16[i, j]) + 0.05
                    lm_tree[256 + j] = lv
                    lsum += lv
                    if lv > lmax:
                        lmax = lv
                        lm_top1 = j
                inv_ls = 1.0 / lsum
                lmax *= inv_ls
                for j in range(256):
                    pj = lm_tree[256 + j] * inv_ls
                    lm_tree[256 + j] = pj
                    if pj > 1e-6:
                        lent -= pj * math.log(pj) * inv_ln2
                for j in range(255, 0, -1):
                    lm_tree[j] = lm_tree[2 * j] + lm_tree[2 * j + 1]

            if has_ppmd:
                psum = 0.0
                for j in range(256):
                    pv = float(exp_u8[ppmd_logp_u8[i, j]])
                    pp_tree[256 + j] = pv
                    psum += pv
                    if pv > pmax:
                        pmax = pv
                inv_ps = 1.0 / psum
                pmax *= inv_ps
                for j in range(256):
                    pp_tree[256 + j] *= inv_ps
                for j in range(255, 0, -1):
                    pp_tree[j] = pp_tree[2 * j] + pp_tree[2 * j + 1]

            longest_m = 0
            for m in range(5):
                if mat_len[m] >= mat_min[m] and 0 <= mat_ptr[m] < i:
                    mat_alive[m] = 1
                    mat_pb[m] = data[mat_ptr[m]]
                    pm = 0.56 + 0.048 * (mat_len[m] - mat_min[m] + 1)
                    if pm > 0.992:
                        pm = 0.992
                    mat_clog[m] = _nb_stretch(pm, st_lut)
                    if mat_len[m] > longest_m:
                        longest_m = mat_len[m]
                else:
                    mat_alive[m] = 0
                    mat_clog[m] = 0.0
            if longest_m >= 4:
                match_hits += 1
            if g_active:
                gram_cnt += 1

            h_o2 = _nb_sm64(np.uint64((prev1 << 8) | prev2))
            h_o3 = _nb_hmix(h_o2, np.uint64(prev3))
            h_o4 = _nb_hmix(h_o3, np.uint64(prev4))
            h_o5 = _nb_hmix(h_o4, np.uint64(prev5))
            h_o6 = _nb_hmix(h_o5, np.uint64(prev6))
            h_o8 = _nb_hmix(h_o6, np.uint64((prev7 << 8) | prev8))
            h_sp13 = _nb_sm64(np.uint64((prev1 << 8) | prev3 | 0x130000))
            h_sp24 = _nb_sm64(np.uint64((prev2 << 8) | prev4 | 0x240000))

            lb_idx = ((prev1 << 8) | prev2) & M_LB
            dind_b = int(last_byte_after[lb_idx])
            h_dind = _nb_sm64(np.uint64((dind_b << 16) | (prev1 << 8) | prev_cls1))

            br_top = int(br_stack[br_depth - 1]) if br_depth > 0 else 0
            br_dbin = 3 if br_depth > 3 else br_depth
            br_distb = 0 if br_dist < 4 else (1 if br_dist < 16 else (2 if br_dist < 64 else 3))
            h_br = _nb_sm64(np.uint64((br_top << 16) | (br_dbin << 12) | (br_distb << 8) | prev1))

            col_bin = 0 if col_pos < 4 else (1 if col_pos < 16 else (2 if col_pos < 48 else 3))
            h_col = _nb_sm64(np.uint64((col_bin << 16) | (prev_nl_byte << 8) | prev1))
            run_bin = 0 if run_len < 2 else (1 if run_len < 5 else (2 if run_len < 12 else 3))
            h_run = _nb_sm64(np.uint64((run_bin << 12) | (prev_cls1 << 6) | (prev_cls2 << 3) | prev_cls3))
            wlen_bin = 0 if cur_wlen < 2 else (1 if cur_wlen < 5 else (2 if cur_wlen < 9 else 3))

            hw3 = _nb_hmix(wh[1], wh[2])
            hb[0] = wh[0]
            hb[1] = _nb_hmix(wh[0], wh[1])
            hb[2] = wh[1]
            hb[3] = hw3
            hb[4] = h_o2
            hb[5] = h_o3
            hb[6] = h_o4
            hb[7] = h_o6
            hb[8] = h_o5
            hb[9] = h_o8

            hm[0] = _nb_hmix(wh[1], wh[3])
            hm[1] = _nb_hmix(wh[2], wh[3])
            hm[2] = _nb_hmix(hw3, wh[3])
            hm[3] = _nb_hmix(hw3, wh[4])
            hm[4] = _nb_sm64(np.uint64((wlen_bin << 12) | (prev_cls1 << 8) | prev1))
            hm[5] = h_sp13
            hm[6] = h_sp24
            hm[7] = h_dind
            hm[8] = h_br
            hm[9] = h_col
            hm[10] = h_run

            for j in range(10):
                b0 = int(hb[j] & BLK_BIG) << 4
                blkb[j] = b0
                tag = int((hb[j] >> np.uint64(32)) & np.uint64(0xFF))
                if tag == 0:
                    tag = 1
                if nc_big[j, b0] != tag:
                    for s_i in range(1, 16):
                        nc_big[j, b0 | s_i] = 0
                    nc_big[j, b0] = tag
            for j in range(11):
                b0 = int(hm[j] & BLK_MED) << 4
                blkm[j] = b0
                tag = int((hm[j] >> np.uint64(32)) & np.uint64(0xFF))
                if tag == 0:
                    tag = 1
                if nc_med[j, b0] != tag:
                    for s_i in range(1, 16):
                        nc_med[j, b0 | s_i] = 0
                    nc_med[j, b0] = tag

            p1_c4 = prev_cls1 >> 1
            lm_cbin = 3 if lmax > 0.90 else (2 if lmax > 0.65 else (1 if lmax > 0.30 else 0))
            pp_cbin = 3 if pmax > 0.85 else (2 if pmax > 0.55 else (1 if pmax > 0.25 else 0))
            m_bin = 3 if longest_m >= 12 else (2 if longest_m >= 7 else (1 if longest_m >= 4 else 0))
            v15_zone = 0 if prev1 < 0x20 else (1 if prev1 < 0x80 else (2 if prev1 < 0xD0 else 3))
            lent_bin = 0 if lent < 1.2 else (1 if lent < 2.8 else (2 if lent < 4.5 else 3))
            lm_t1_c = _nb_cls8(lm_top1) >> 1
            pnl_c = _nb_cls8(prev_nl_byte) >> 1

            rec_trace = (trace_n > 0) and (i >= trace_start) and (i < trace_start + trace_n)
            tb_off = i - trace_start
            node = 1
            sub_node = 1

            for k in range(8):
                if k == 4:
                    hi_nib = np.uint64((node & 15) + 0xA5A5A5A5)
                    for j in range(10):
                        hl = _nb_hmix(hb[j], hi_nib)
                        b0 = int(hl & BLK_BIG) << 4
                        blkb[j] = b0
                        tag = int((hl >> np.uint64(32)) & np.uint64(0xFF))
                        if tag == 0:
                            tag = 1
                        if nc_big[j, b0] != tag:
                            for s_i in range(1, 16):
                                nc_big[j, b0 | s_i] = 0
                            nc_big[j, b0] = tag
                    for j in range(11):
                        hl = _nb_hmix(hm[j], hi_nib)
                        b0 = int(hl & BLK_MED) << 4
                        blkm[j] = b0
                        tag = int((hl >> np.uint64(32)) & np.uint64(0xFF))
                        if tag == 0:
                            tag = 1
                        if nc_med[j, b0] != tag:
                            for s_i in range(1, 16):
                                nc_med[j, b0 | s_i] = 0
                            nc_med[j, b0] = tag
                    sub_node = 1

                bit = (true_b >> (7 - k)) & 1
                tot_bits_cnt += 1

                for j in range(10):
                    sb[j] = nc_big[j, blkb[j] | sub_node]
                for j in range(11):
                    smv[j] = nc_med[j, blkm[j] | sub_node]
                i_o1 = (prev1 << 8) | node
                s_o1 = t_o1[i_o1]

                p_lm = 0.5
                if has_lm:
                    den = lm_tree[node]
                    p_lm = lm_tree[2 * node + 1] / (den if den > 1e-9 else 1e-9)
                    if p_lm < 1e-6:
                        p_lm = 1e-6
                    elif p_lm > 1.0 - 1e-6:
                        p_lm = 1.0 - 1e-6
                    x[0] = _nb_stretch(p_lm, st_lut)
                else:
                    x[0] = 0.0

                p_pp = 0.5
                if has_ppmd:
                    den = pp_tree[node]
                    p_pp = pp_tree[2 * node + 1] / (den if den > 1e-9 else 1e-9)
                    if p_pp < 1e-6:
                        p_pp = 1e-6
                    elif p_pp > 1.0 - 1e-6:
                        p_pp = 1.0 - 1e-6
                    x[1] = _nb_stretch(p_pp, st_lut)
                else:
                    x[1] = 0.0

                x[2] = x[0] - x[1]
                x[3] = x[0] * lmax
                x[4] = sm_l[19, sb[7]]  # Order-6 byte model!
                x[5] = 1.0

                best_mlog = 0.0
                short_mlog = 0.0
                long_mlog = 0.0
                best_mlen_b = 0
                short_mlen = 0
                long_mlen = 0
                for m in range(4):
                    if mat_alive[m]:
                        mb = (int(mat_pb[m]) >> (7 - k)) & 1
                        ml = mat_clog[m] if mb else -mat_clog[m]
                        if m < 2 and mat_len[m] > short_mlen:
                            short_mlen = mat_len[m]
                            short_mlog = ml
                        if m >= 2 and mat_len[m] > long_mlen:
                            long_mlen = mat_len[m]
                            long_mlog = ml
                        if mat_len[m] > best_mlen_b:
                            best_mlen_b = mat_len[m]
                            best_mlog = ml
                wm_log = 0.0
                if mat_alive[4]:
                    mb = (int(mat_pb[4]) >> (7 - k)) & 1
                    wm_log = mat_clog[4] if mb else -mat_clog[4]
                    if mat_len[4] > best_mlen_b:
                        best_mlen_b = mat_len[4]
                        best_mlog = wm_log
                x[6] = sm_l[20, sb[8]]   # Order-5!
                x[7] = short_mlog
                x[8] = long_mlog
                x[9] = sm_l[21, sb[9]]   # Order-8!
                x[10] = best_mlog
                x[19] = wm_log

                x[11] = sm_l[0, sb[0]]
                x[12] = sm_l[1, sb[1]]
                x[13] = sm_l[2, sb[2]]
                x[14] = sm_l[3, sb[3]]
                x[15] = sm_l[4, smv[0]]
                x[16] = sm_l[5, smv[1]]
                x[17] = sm_l[6, smv[2]]
                x[18] = sm_l[7, smv[3]]
                x[20] = sm_l[8, smv[4]]
                x[21] = sm_l[9, s_o1]
                x[22] = sm_l[10, sb[4]]
                x[23] = sm_l[11, sb[5]]
                x[24] = sm_l[12, sb[6]]
                x[25] = sm_l[13, smv[5]]
                x[26] = sm_l[14, smv[6]]
                x[27] = sm_l[15, smv[7]]
                x[28] = sm_l[16, smv[8]]
                if g_active:
                    gb = (g_exp >> (7 - k)) & 1
                    gp = float(g_conf[g_gidx]) if gb else (1.0 - float(g_conf[g_gidx]))
                    x[29] = _nb_stretch(gp, st_lut)
                else:
                    x[29] = 0.0
                x[30] = sm_l[17, smv[9]]
                x[31] = sm_l[18, smv[10]]

                # 16-Feature Warmed-Up Adaptive Depth Gate
                ad_f[0] = 1.0
                ad_f[1] = x[0]
                ad_f[2] = x[1]
                ad_f[3] = x[10]
                ad_f[4] = x[21]
                ad_f[5] = x[22]
                ad_f[6] = x[23]
                ad_f[7] = x[24]
                ad_f[8] = x[4]
                ad_f[9] = x[11]
                ad_f[10] = x[12]
                ad_f[11] = x[13]
                ad_f[12] = x[14]
                ad_f[13] = x[27]
                ad_f[14] = x[29]
                ad_f[15] = x[2]
                z_ad = 0.0
                for j in range(16):
                    z_ad += ad_w[j] * ad_f[j]
                if z_ad < -15.5:
                    z_ad = -15.5
                elif z_ad > 15.5:
                    z_ad = 15.5
                p_ad = _nb_squash(z_ad, sq_lut)
                skip_bit = (adaptive_tau > 0.0) and (tot_bits_cnt > 65536) and (abs(z_ad) > adaptive_tau)

                p_l0_e = p_ad
                p_l1_e = p_ad
                p_s1_e = p_ad
                p_s2_e = p_ad

                if skip_bit:
                    skip_bits_cnt += 1
                    if rec_trace:
                        bidx = tb_off * 8 + k
                        for m in range(20):
                            out_feats[bidx, m] = z_ad
                        out_feats[bidx, 20] = x[0]
                        out_feats[bidx, 21] = x[1]
                        out_feats[bidx, 22] = x[10]
                        out_feats[bidx, 23] = x[29]
                        out_feats[bidx, 24] = x[28]
                        out_feats[bidx, 25] = k / 7.0
                        out_feats[bidx, 26] = prev_bit_f
                        out_feats[bidx, 27] = prev_surp
                        out_feats[bidx, 28] = lmax
                        out_feats[bidx, 29] = lent * 0.125
                        out_feats[bidx, 30] = best_mlen_b / 16.0
                        out_feats[bidx, 31] = 1.0 if prev1 >= 0x80 else 0.0
                        out_targets[bidx] = bit
                        out_skipped[bidx] = 1
                else:
                    # L0 Col Precond
                    omb = 1.0 / 4096.0
                    beta = 1.0 - omb
                    for j in range(32):
                        pc_v[j] = beta * pc_v[j] + omb * (x[j] * x[j])
                        xt[j] = x[j] * pc_r[j]
                    if (pc_n & 63) == 0:
                        ssum = 0.0
                        for j in range(6, 32):
                            ssum += pc_v[j]
                        ref = math.sqrt(ssum / 26.0 + 1e-8)
                        for j in range(6):
                            pc_r[j] = 1.0
                        for j in range(6, 32):
                            sc = ref / math.sqrt(pc_v[j] + 1e-8)
                            if sc < 0.35:
                                sc = 0.35
                            elif sc > 3.0:
                                sc = 3.0
                            pc_r[j] = sc
                    pc_n += 1

                    agree = 1 if ((x[0] >= 0.0) == (x[1] >= 0.0)) else 0
                    dx2 = abs(x[2])
                    dis_bin = 3 if dx2 > 3.0 else (2 if dx2 > 1.5 else (1 if dx2 > 0.5 else 0))
                    ntop4 = node if node < 16 else (node >> (k - 3))
                    c0[0] = (k << 5) | (lm_cbin << 3) | prev_cls1
                    c0[1] = (prev1 << 3) | k
                    c0[2] = ((ntop4 & 15) << 5) | (p1_c4 << 3) | (pp_cbin << 1) | agree
                    c0[3] = (m_bin << 6) | (k << 3) | (agree << 2) | p1_c4
                    c0[4] = ((br_top << 6) | (br_dbin << 4) | (k << 1) | (1 if best_mlen_b > 0 else 0)) & 511
                    c0[5] = ((wlen_bin << 7) | (prev_cls1 << 4) | (k << 1) | agree) & 511
                    c0[6] = (col_bin << 7) | (pnl_c << 5) | (k << 2) | p1_c4
                    c0[7] = (prev_cls1 << 7) | ((prev_cls2 & 3) << 5) | ((prev_cls3 & 3) << 3) | k
                    c0[8] = (lm_t1_c << 6) | (lent_bin << 4) | (k << 1) | agree
                    c0[9] = (pp_cbin << 6) | ((1 if best_mlen_b > 0 else 0) << 5) | (k << 2) | p1_c4
                    c0[10] = (v15_zone << 6) | (k << 3) | prev_cls1
                    c0[11] = ((1 if g_active else 0) << 7) | ((br_top & 3) << 5) | (k << 2) | p1_c4
                    c0[12] = (prev2 << 2) | (k >> 1)
                    c0[13] = (run_bin << 6) | (p1_c4 << 4) | (k << 1) | agree
                    c0[14] = (dis_bin << 6) | (m_bin << 4) | (k << 1) | (lm_cbin >> 1)
                    c0[15] = k

                    l0_sum = 0.0
                    best_l0_a = -1.0
                    best_l0_z = 0.0
                    for m in range(M0):
                        ridx = row_off[m] + c0[m]
                        zm = 0.0
                        for j in range(32):
                            zm += W0[ridx, j] * xt[j]
                        if zm < -12.0:
                            zm = -12.0
                        elif zm > 12.0:
                            zm = 12.0
                        z1_in[m] = zm
                        l0_sum += zm
                        if abs(zm) > best_l0_a:
                            best_l0_a = abs(zm)
                            best_l0_z = zm
                    p_l0_e = _nb_squash(l0_sum / M0, sq_lut)

                    z1_in[16] = x[0]
                    z1_in[17] = x[1]
                    z1_in[18] = x[10]
                    z1_in[19] = 1.0
                    z1_in[20] = dx2 if dx2 < 8.0 else 8.0
                    z1_in[21] = lmax
                    z1_in[22] = k / 7.0
                    z1_in[23] = prev_err
                    for j in range(24, 32):
                        z1_in[j] = 0.0

                    l1_ctx = (lm_cbin << 4) | (v15_zone << 2) | (k >> 1)
                    z_l1 = 0.0
                    for j in range(24):
                        z_l1 += (W1_base[j] + W1_add[l1_ctx, j]) * z1_in[j]

                    # Bayes 4-Expert
                    s4[0] = x[0]
                    s4[1] = x[1]
                    s4[2] = x[10]
                    s4[3] = best_l0_z
                    mx = b_lw[0]
                    for j in range(1, 4):
                        if b_lw[j] > mx:
                            mx = b_lw[j]
                    v0 = math.exp(b_lw[0] - mx)
                    v1 = math.exp(b_lw[1] - mx)
                    v2 = math.exp(b_lw[2] - mx)
                    v3 = math.exp(b_lw[3] - mx)
                    invs = 1.0 / (v0 + v1 + v2 + v3)
                    b_pk[0] = _nb_squash(s4[0], sq_lut)
                    b_pk[1] = _nb_squash(s4[1], sq_lut)
                    b_pk[2] = _nb_squash(s4[2], sq_lut)
                    b_pk[3] = _nb_squash(s4[3], sq_lut)
                    pm = (v0 * b_pk[0] + v1 * b_pk[1] + v2 * b_pk[2] + v3 * b_pk[3]) * invs
                    s_bay = _nb_stretch(pm, st_lut)
                    z_bay = z_l1 + w_bay * s_bay
                    if z_bay < -15.5:
                        z_bay = -15.5
                    elif z_bay > 15.5:
                        z_bay = 15.5
                    p_l1_e = _nb_squash(z_bay, sq_lut)

                    # Stage 1 SSE
                    s1_ctx = (k << 5) | (lm_cbin << 3) | prev_cls1
                    fb1 = (z_bay + 8.0) * (64.0 / 16.0)
                    if fb1 < 0.0:
                        fb1 = 0.0
                    elif fb1 > 63.9999:
                        fb1 = 63.9999
                    b0_1 = int(fb1)
                    fr1 = fb1 - b0_1
                    p_s1r = sse1_p[s1_ctx, b0_1] * (1.0 - fr1) + sse1_p[s1_ctx, b0_1 + 1] * fr1
                    bu1 = (b0_1 + 1) if fr1 >= 0.5 else b0_1
                    z_s1 = 0.35 * _nb_stretch(p_s1r, st_lut) + 0.65 * z_bay
                    p_s1_e = _nb_squash(z_s1, sq_lut)

                    # Stage 2 SSE
                    s2_ctx = ((ntop4 & 15) << 5) | (v15_zone << 3) | prev_cls1
                    fb2 = (z_s1 + 8.0) * (64.0 / 16.0)
                    if fb2 < 0.0:
                        fb2 = 0.0
                    elif fb2 > 63.9999:
                        fb2 = 63.9999
                    b0_2 = int(fb2)
                    fr2 = fb2 - b0_2
                    p_s2r = sse2_p[s2_ctx, b0_2] * (1.0 - fr2) + sse2_p[s2_ctx, b0_2 + 1] * fr2
                    bu2 = (b0_2 + 1) if fr2 >= 0.5 else b0_2
                    z_s2 = 0.30 * _nb_stretch(p_s2r, st_lut) + 0.70 * z_s1
                    p_s2_e = _nb_squash(z_s2, sq_lut)

                    if rec_trace:
                        bidx = tb_off * 8 + k
                        for m in range(16):
                            out_feats[bidx, m] = z1_in[m]
                        out_feats[bidx, 16] = z_l1
                        out_feats[bidx, 17] = z_bay
                        out_feats[bidx, 18] = z_s1
                        out_feats[bidx, 19] = z_s2
                        out_feats[bidx, 20] = x[0]
                        out_feats[bidx, 21] = x[1]
                        out_feats[bidx, 22] = x[10]
                        out_feats[bidx, 23] = x[29]
                        out_feats[bidx, 24] = x[28]
                        out_feats[bidx, 25] = k / 7.0
                        out_feats[bidx, 26] = prev_bit_f
                        out_feats[bidx, 27] = prev_surp
                        out_feats[bidx, 28] = lmax
                        out_feats[bidx, 29] = lent * 0.125
                        out_feats[bidx, 30] = best_mlen_b / 16.0
                        out_feats[bidx, 31] = 1.0 if prev1 >= 0x80 else 0.0
                        out_targets[bidx] = bit
                        out_skipped[bidx] = 0

                    # Updates (E2E Backprop + Bayes + SSE)
                    active_steps += 1
                    decay = 1.0 if active_steps < 2000000 else (0.65 if active_steps < 10000000 else (0.35 if active_steps < 40000000 else 0.20))
                    e_bay = p_l1_e - bit
                    lr1 = 0.0018 * decay

                    w_bay = w_bay - lr1 * 0.6 * e_bay * s_bay
                    if w_bay < -2.0:
                        w_bay = -2.0
                    elif w_bay > 4.0:
                        w_bay = 4.0
                    for j in range(4):
                        pt = b_pk[j] if bit else (1.0 - b_pk[j])
                        b_lw[j] += math.log(pt if pt > 1e-7 else 1e-7)
                    mx = b_lw[0]
                    for j in range(1, 4):
                        if b_lw[j] > mx:
                            mx = b_lw[j]
                    nv0 = math.exp(b_lw[0] - mx)
                    nv1 = math.exp(b_lw[1] - mx)
                    nv2 = math.exp(b_lw[2] - mx)
                    nv3 = math.exp(b_lw[3] - mx)
                    nsum = nv0 + nv1 + nv2 + nv3
                    b_lw[0] = math.log(0.99 * nv0 / nsum + 0.0025)
                    b_lw[1] = math.log(0.99 * nv1 / nsum + 0.0025)
                    b_lw[2] = math.log(0.99 * nv2 / nsum + 0.0025)
                    b_lw[3] = math.log(0.99 * nv3 / nsum + 0.0025)

                    if abs(e_bay) > 0.005:
                        lr1_ada = 0.018 * decay
                        st1a = -lr1 * 0.65 * e_bay
                        for j in range(24):
                            gj = e_bay * z1_in[j]
                            G1_base[j] += gj * gj
                            nv = W1_base[j] - lr1_ada * gj / (math.sqrt(G1_base[j]) + 1.0)
                            if nv < -3.0:
                                nv = -3.0
                            elif nv > 3.0:
                                nv = 3.0
                            W1_base[j] = nv
                            na = W1_add[l1_ctx, j] + st1a * z1_in[j]
                            if na < -1.5:
                                na = -1.5
                            elif na > 1.5:
                                na = 1.5
                            W1_add[l1_ctx, j] = na

                    for m in range(M0):
                        e_loc = _nb_squash(z1_in[m], sq_lut) - bit
                        w_eff = W1_base[m] + W1_add[l1_ctx, m]
                        if w_eff < 0.05:
                            w_eff = 0.05
                        elif w_eff > 1.5:
                            w_eff = 1.5
                        e_e2e = 0.50 * e_loc + 0.50 * e_bay * (w_eff * M0 * 0.5)
                        step = -kLr0[m] * decay * e_e2e
                        if abs(step) > 2e-5:
                            ridx = row_off[m] + c0[m]
                            for j in range(32):
                                nv = W0[ridx, j] + step * xt[j]
                                if nv < -4.0:
                                    nv = -4.0
                                elif nv > 4.0:
                                    nv = 4.0
                                W0[ridx, j] = nv

                    if sse1_n[s1_ctx, bu1] < 1024:
                        sse1_n[s1_ctx, bu1] += 1
                    sse1_p[s1_ctx, bu1] += (bit - sse1_p[s1_ctx, bu1]) / sse1_n[s1_ctx, bu1]
                    if sse2_n[s2_ctx, bu2] < 1024:
                        sse2_n[s2_ctx, bu2] += 1
                    sse2_p[s2_ctx, bu2] += (bit - sse2_p[s2_ctx, bu2]) / sse2_n[s2_ctx, bu2]

                # Exact bit accounting
                pt_lm = p_lm if bit else (1.0 - p_lm)
                pt_l0 = p_l0_e if bit else (1.0 - p_l0_e)
                pt_l1 = p_l1_e if bit else (1.0 - p_l1_e)
                pt_s1 = p_s1_e if bit else (1.0 - p_s1_e)
                pt_s2 = p_s2_e if bit else (1.0 - p_s2_e)
                lm_bits += -math.log(pt_lm if pt_lm > 1e-7 else 1e-7) * inv_ln2
                l0_bits += -math.log(pt_l0 if pt_l0 > 1e-7 else 1e-7) * inv_ln2
                l1_bits += -math.log(pt_l1 if pt_l1 > 1e-7 else 1e-7) * inv_ln2
                sse1_bits += -math.log(pt_s1 if pt_s1 > 1e-7 else 1e-7) * inv_ln2
                bf = -math.log(pt_s2 if pt_s2 > 1e-7 else 1e-7) * inv_ln2
                sse2_bits += bf

                # Always update Adaptive Depth + stateful classical tables
                e_ad = p_ad - bit
                for j in range(16):
                    gi = e_ad * ad_f[j]
                    ad_g[j] += gi * gi
                    nv = ad_w[j] - 0.015 * gi / (math.sqrt(ad_g[j]) + 1e-4)
                    if nv < -8.0:
                        nv = -8.0
                    elif nv > 8.0:
                        nv = 8.0
                    ad_w[j] = nv

                for m in range(5):
                    if mat_alive[m] and (((int(mat_pb[m]) >> (7 - k)) & 1) != bit):
                        mat_alive[m] = 0
                if g_active:
                    eb = (g_exp >> (7 - k)) & 1
                    hit = 1 if (bit == eb) else 0
                    if g_cnt[g_gidx] < 200:
                        g_cnt[g_gidx] += 1
                    nc = g_conf[g_gidx] + (hit - g_conf[g_gidx]) / (g_cnt[g_gidx] + 2.0)
                    if nc < 0.05:
                        nc = 0.05
                    elif nc > 0.985:
                        nc = 0.985
                    g_conf[g_gidx] = nc
                    if not hit:
                        g_active = False

                # StateMap + Nibble-Coalesced 1-byte StateAutomaton updates (rate_lut!)
                cj = int(sm_c[9, s_o1])
                if cj < 512:
                    sm_c[9, s_o1] = cj + 1
                np_ = sm_p[9, s_o1] + (bit - sm_p[9, s_o1]) * rate_lut[cj]
                if np_ < 1e-4:
                    np_ = 1e-4
                elif np_ > 1.0 - 1e-4:
                    np_ = 1.0 - 1e-4
                sm_p[9, s_o1] = np_
                sm_l[9, s_o1] = _nb_stretch(np_, st_lut)
                t_o1[i_o1] = next_st[s_o1, bit]

                for j in range(10):
                    mm = sm_big_id[j]
                    sj = int(sb[j])
                    cj = int(sm_c[mm, sj])
                    if cj < 512:
                        sm_c[mm, sj] = cj + 1
                    np_ = sm_p[mm, sj] + (bit - sm_p[mm, sj]) * rate_lut[cj]
                    if np_ < 1e-4:
                        np_ = 1e-4
                    elif np_ > 1.0 - 1e-4:
                        np_ = 1.0 - 1e-4
                    sm_p[mm, sj] = np_
                    sm_l[mm, sj] = _nb_stretch(np_, st_lut)
                    nc_big[j, blkb[j] | sub_node] = next_st[sj, bit]

                for j in range(11):
                    mm = sm_med_id[j]
                    sj = int(smv[j])
                    cj = int(sm_c[mm, sj])
                    if cj < 512:
                        sm_c[mm, sj] = cj + 1
                    np_ = sm_p[mm, sj] + (bit - sm_p[mm, sj]) * rate_lut[cj]
                    if np_ < 1e-4:
                        np_ = 1e-4
                    elif np_ > 1.0 - 1e-4:
                        np_ = 1.0 - 1e-4
                    sm_p[mm, sj] = np_
                    sm_l[mm, sj] = _nb_stretch(np_, st_lut)
                    nc_med[j, blkm[j] | sub_node] = next_st[sj, bit]

                node = (node << 1) | bit
                sub_node = (sub_node << 1) | bit
                prev_bit_f = float(bit)
                prev_err = p_s2_e - bit
                prev_surp = bf * 0.125 if bf * 0.125 < 1.5 else 1.5

            # End-of-byte updates
            last_byte_after[lb_idx] = true_b
            # Update 5 match slots
            m_hashes = np.zeros(5, dtype=np.uint64)
            m_hashes[0] = h_o4
            m_active_h = 1
            if i >= 6:
                m_hashes[1] = h_o6
                m_active_h = 2
                if i >= 9:
                    h9 = _nb_hmix(h_o6, np.uint64((int(data[i - 7]) << 16) | (int(data[i - 8]) << 8) | int(data[i - 9])))
                    m_hashes[2] = h9
                    m_active_h = 3
                    if i >= 13:
                        h13 = _nb_hmix(h9, np.uint64((int(data[i - 10]) << 24) | (int(data[i - 11]) << 16) |
                                                     (int(data[i - 12]) << 8) | int(data[i - 13])))
                        m_hashes[3] = h13
                        m_active_h = 4
            m_hashes[4] = hw3
            for m in range(5):
                if m < m_active_h or m == 4:
                    if 0 <= mat_ptr[m] < i and int(data[mat_ptr[m]]) == true_b:
                        mat_ptr[m] += 1
                        if mat_len[m] < 255:
                            mat_len[m] += 1
                    else:
                        mat_ptr[m] = -1
                        mat_len[m] = 0
                    midx = int(m_hashes[m] & M_MAT)
                    p0 = mat_tab[m, midx, 0]
                    p1 = mat_tab[m, midx, 1]
                    if mat_len[m] == 0 and i >= 3:
                        if p0 >= mat_min[m] and p0 < i and int(data[p0]) == true_b and data[p0 - 1] == data[i - 1] and data[p0 - 2] == data[i - 2] and data[p0 - 3] == data[i - 3]:
                            mat_ptr[m] = p0 + 1
                            mat_len[m] = mat_min[m]
                        elif p1 >= mat_min[m] and p1 < i and int(data[p1]) == true_b and data[p1 - 1] == data[i - 1] and data[p1 - 2] == data[i - 2] and data[p1 - 3] == data[i - 3]:
                            mat_ptr[m] = p1 + 1
                            mat_len[m] = mat_min[m]
                    mat_tab[m, midx, 1] = p0
                    mat_tab[m, midx, 0] = i

            # Bracket tracker update
            if br_dist < 255:
                br_dist += 1
            ot = 1 if (true_b == 91 or true_b == 0x0B) else (2 if (true_b == 123 or true_b == 0x05) else (3 if true_b == 40 else (4 if true_b == 60 else 0)))
            ct = 1 if (true_b == 93 or true_b == 0x0C) else (2 if (true_b == 125 or true_b == 0x06) else (3 if true_b == 41 else (4 if true_b == 62 else 0)))
            if ot > 0:
                if br_depth < 16:
                    br_stack[br_depth] = ot
                    br_depth += 1
                br_dist = 0
            elif ct > 0 and br_depth > 0:
                if br_stack[br_depth - 1] == ct:
                    br_depth -= 1
                    br_dist = 0
                elif br_depth >= 2 and br_stack[br_depth - 2] == ct:
                    br_depth -= 2
                    br_dist = 0
            elif true_b == 10 and br_depth > 4:
                br_depth = 4

            # Grammar match update (piped links)
            recent4 = np.uint32(((int(recent4) << 8) | true_b) & 0xFFFFFFFF)
            if true_b == 0x0B or (int(recent4) & 0xFFFF) == 0x5B5B:
                g_state = 1
                g_tlen = 0
                g_lpos = 0
            elif g_state == 1:
                if true_b == 124:  # '|'
                    g_state = 2 if g_tlen > 0 else 0
                    g_lpos = 0
                elif true_b == 0x0C or true_b == 93 or true_b == 10 or g_tlen >= 96:
                    g_state = 0
                else:
                    g_tgt[g_tlen] = true_b
                    g_tlen += 1
            elif g_state == 2:
                if true_b == 0x0C or true_b == 93 or true_b == 10 or true_b == 124:
                    g_state = 0
                elif g_lpos < g_tlen and true_b == int(g_tgt[g_lpos]):
                    g_lpos += 1
                    if g_lpos >= g_tlen:
                        g_state = 0
                else:
                    g_state = 0
            if g_state == 2 and g_lpos < g_tlen:
                g_active = True
                g_exp = int(g_tgt[g_lpos])
                g_gidx = g_lpos if g_lpos < 31 else 31
            else:
                g_active = False

            # Rolling word hashes
            is_sep = (true_b == 32 or true_b == 10 or true_b == 9 or true_b == 0 or
                      true_b == 60 or true_b == 62 or true_b == 91 or true_b == 93 or
                      true_b == 0x0B or true_b == 0x0C or (0x80 <= true_b < 0xD0))
            if is_sep:
                if 0x80 <= true_b < 0xD0:
                    wh[4] = wh[3]
                    wh[3] = wh[2]
                    wh[2] = wh[1]
                    wh[1] = _nb_sm64(np.uint64(0x80000000 | true_b))
                    wh[0] = np.uint64(0xCBF29CE484222325)
                    cur_wlen = 0
                elif cur_wlen > 0:
                    wh[4] = wh[3]
                    wh[3] = wh[2]
                    wh[2] = wh[1]
                    wh[1] = wh[0]
                    wh[0] = np.uint64(0xCBF29CE484222325)
                    cur_wlen = 0
            else:
                wh[0] = _nb_hmix(wh[0], np.uint64(true_b))
                if cur_wlen < 64:
                    cur_wlen += 1

            if true_b == 10:
                col_pos = 0
            else:
                if col_pos == 0:
                    prev_nl_byte = true_b
                if col_pos < 255:
                    col_pos += 1
            cur_cls = _nb_cls8(true_b)
            if cur_cls == prev_cls1:
                if run_len < 64:
                    run_len += 1
            else:
                run_len = 1
            prev_cls3 = prev_cls2
            prev_cls2 = prev_cls1
            prev_cls1 = cur_cls

        out = np.zeros(8, dtype=np.float64)
        out[0] = lm_bits
        out[1] = l0_bits
        out[2] = l1_bits
        out[3] = sse1_bits
        out[4] = sse2_bits
        out[5] = match_hits / max(n, 1)
        out[6] = skip_bits_cnt / max(tot_bits_cnt, 1)
        out[7] = gram_cnt / max(n, 1)
        return out


# ---------------------------------------------------------------------------
# Unified Public Entry Point for Bricks B12 + B13
# ---------------------------------------------------------------------------
def run_layer4_b12_b13(
    bodies: np.ndarray,
    lm_probs_u16: Optional[np.ndarray] = None,
    ppmd_logp_u8: Optional[np.ndarray] = None,
    fw_probs_u16: Optional[np.ndarray] = None,
    adaptive_tau: float = 7.5,
    table_bits: int = 22,
    trace_n_bytes: int = 600_000,
    work_dir: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    force_numba: bool = False,
    stream_ppmd_order: int = 0,
    stream_ppmd_mem_mb: int = 0,
    stream_ppmd_use_disk: bool = False,
    out_ac_path: Optional[Path] = None,
    out_prelm_bits_path: Optional[Path] = None,
    out_ppmd_diag_path: Optional[Path] = None,
) -> Layer4Result:
    """Run Bricks B12 + B13 using C++17 AVX2 (64-lane v4 + optional streaming PPMd O25) when available."""
    n = len(bodies)
    trace_n = min(n, trace_n_bytes) if trace_n_bytes > 0 else 0
    trace_start = max(0, n - trace_n)

    if not force_numba:
        root = repo_root or Path(__file__).resolve().parent.parent.parent
        wdir = work_dir or (root / ".build_layer4")
        so_path = compile_layer4_cpp(wdir, root)
        if so_path is not None:
            return _run_cpp_b12_b13(
                so_path, bodies, lm_probs_u16, ppmd_logp_u8, fw_probs_u16,
                adaptive_tau, table_bits, trace_start, trace_n,
                stream_ppmd_order=stream_ppmd_order,
                stream_ppmd_mem_mb=stream_ppmd_mem_mb,
                stream_ppmd_use_disk=stream_ppmd_use_disk,
                out_ac_path=out_ac_path,
                out_prelm_bits_path=out_prelm_bits_path,
                out_ppmd_diag_path=out_ppmd_diag_path,
            )

    if not _HAS_NUMBA:
        raise RuntimeError("Neither C++ compiler nor Numba is available for Layer 4 B12+B13!")

    st_lut, sq_lut, exp_u8, next_st, init_p = _build_lut_and_automaton()
    b_arr = np.ascontiguousarray(bodies, dtype=np.uint8)
    has_lm = lm_probs_u16 is not None
    lm_c = np.ascontiguousarray(lm_probs_u16, dtype=np.uint16) if has_lm else np.zeros((1, 256), dtype=np.uint16)
    has_pp = ppmd_logp_u8 is not None
    pp_c = np.ascontiguousarray(ppmd_logp_u8, dtype=np.uint8) if has_pp else np.zeros((1, 256), dtype=np.uint8)

    if trace_n > 0:
        out_feats = np.empty((trace_n * 8, 32), dtype=np.float32)
        out_targets = np.empty((trace_n * 8,), dtype=np.uint8)
        out_skipped = np.empty((trace_n * 8,), dtype=np.uint8)
    else:
        out_feats = np.zeros((1, 32), dtype=np.float32)
        out_targets = np.zeros((1,), dtype=np.uint8)
        out_skipped = np.zeros((1,), dtype=np.uint8)

    # Warm up JIT on tiny slice so reported elapsed_sec excludes compilation
    if n > 256:
        _ = _numba_layer4_b12_b13_core(
            b_arr[:64], False, np.zeros((1, 256), dtype=np.uint16),
            False, np.zeros((1, 256), dtype=np.uint8),
            0.0, 12, st_lut, sq_lut, exp_u8, next_st, init_p,
            0, 0, np.zeros((1, 32), dtype=np.float32),
            np.zeros((1,), dtype=np.uint8), np.zeros((1,), dtype=np.uint8),
        )

    t0 = time.time()
    out_res = _numba_layer4_b12_b13_core(
        b_arr, has_lm, lm_c, has_pp, pp_c,
        float(adaptive_tau), int(table_bits),
        st_lut, sq_lut, exp_u8, next_st, init_p,
        int(trace_start), int(trace_n),
        out_feats, out_targets, out_skipped,
    )
    dt = time.time() - t0
    inv_n = 1.0 / max(n, 1)
    return Layer4Result(
        n_bytes=n,
        lm_bpb=float(out_res[0] * inv_n),
        l0_bpb=float(out_res[1] * inv_n),
        l1_bay_bpb=float(out_res[2] * inv_n),
        sse1_bpb=float(out_res[3] * inv_n),
        sse2_bpb=float(out_res[4] * inv_n),
        match_hit_rate=float(out_res[5]),
        skip_rate=float(out_res[6]),
        grammar_active_rate=float(out_res[7]),
        elapsed_sec=dt,
        backend="Numba-LLVM",
        bit_feats=out_feats if trace_n > 0 else None,
        bit_targets=out_targets if trace_n > 0 else None,
        bit_skipped=out_skipped if trace_n > 0 else None,
    )


# ---------------------------------------------------------------------------
# Brick B14: Rich-Input Continuous-State BITLSTM-48 (NEVER Reset!)
# ---------------------------------------------------------------------------
class RichContinuousBitLSTM(nn.Module):
    """48-cell Continuous-State BITLSTM reading 32-dim B12+B13 rich features
    (+ optional 16-dim projected LM hidden state). Never resets (h, c) during eval!
    """

    def __init__(self, in_dim: int = 32, hidden_dim: int = 48, resid_col: int = 19) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.resid_col = resid_col
        self.lstm = nn.LSTM(in_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h, next_state = self.lstm(x, state)
        logits = x[..., self.resid_col] + self.head(h).squeeze(-1)
        return logits, next_state


def _quantize_bitlstm_int8(model: RichContinuousBitLSTM) -> tuple[dict[str, np.ndarray], int]:
    """Symmetric per-tensor INT8 quantization of BITLSTM weights + exact LZMA-9 size."""
    with torch.no_grad():
        w_ih = model.lstm.weight_ih_l0.detach().cpu().float().numpy()
        w_hh = model.lstm.weight_hh_l0.detach().cpu().float().numpy()
        b_all = (model.lstm.bias_ih_l0 + model.lstm.bias_hh_l0).detach().cpu().float().numpy()
        w_out = model.head.weight.detach().cpu().float().numpy().reshape(-1)
        b_out = float(model.head.bias.detach().cpu().float().item())

    raw_blob = bytearray()
    q_weights = {}
    for name, arr in (("W_ih", w_ih), ("W_hh", w_hh), ("W_out", w_out)):
        scale = float(np.max(np.abs(arr))) / 127.0 + 1e-8
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        raw_blob.extend(q.tobytes())
        q_weights[name] = (q.astype(np.float32) * scale).astype(np.float32)
    q_weights["bias"] = b_all.astype(np.float32)
    q_weights["b_out"] = np.float32(b_out)
    raw_blob.extend(b_all.astype(np.float16).tobytes())
    lz_bytes = len(lzma.compress(bytes(raw_blob), preset=9))
    return q_weights, lz_bytes


def train_and_eval_continuous_bitlstm(
    bit_feats: np.ndarray,
    bit_targets: np.ndarray,
    bit_skipped: Optional[np.ndarray],
    device: torch.device,
    hidden_dim: int = 48,
    resid_col: int = 19,
    n_streams: int = 32,
    tbptt_len: int = 512,
    epochs: int = 4,
    cpp_so: Optional[Path] = None,
    save_dir: Optional[Path] = None,
) -> dict:
    """Train RichContinuousBitLSTM with Stateful TBPTT & evaluate in a SINGLE
    CONTINUOUS PASS (never resetting (h, c)!) + optional C++ AVX2 speed bench.
    """
    n_bits, in_dim = bit_feats.shape
    base_logits = torch.from_numpy(bit_feats[:, resid_col])
    targets_t = torch.from_numpy(bit_targets.astype(np.float32))
    base_bpb = float(F.binary_cross_entropy_with_logits(base_logits, targets_t).item() / math.log(2.0)) * 8.0

    # Organize into `n_streams` contiguous streams for Stateful Truncated BPTT!
    stream_len = (n_bits // (n_streams * tbptt_len)) * tbptt_len
    if stream_len < tbptt_len:
        n_streams = max(1, n_bits // tbptt_len)
        stream_len = (n_bits // (n_streams * tbptt_len)) * tbptt_len

    used = n_streams * stream_len
    X_st = torch.from_numpy(bit_feats[:used].reshape(n_streams, stream_len, in_dim))
    Y_st = torch.from_numpy(bit_targets[:used].reshape(n_streams, stream_len).astype(np.float32))
    if bit_skipped is not None:
        M_st = torch.from_numpy((1.0 - bit_skipped[:used].astype(np.float32)).reshape(n_streams, stream_len))
    else:
        M_st = torch.ones((n_streams, stream_len), dtype=torch.float32)

    model = RichContinuousBitLSTM(in_dim=in_dim, hidden_dim=hidden_dim, resid_col=resid_col).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_chunks = stream_len // tbptt_len
    total_steps = max(1, epochs * n_chunks)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

    t0 = time.time()
    model.train()
    for _ in range(epochs):
        state = None
        for c in range(n_chunks):
            s0 = c * tbptt_len
            s1 = s0 + tbptt_len
            xb = X_st[:, s0:s1, :].to(device, non_blocking=True)
            yb = Y_st[:, s0:s1].to(device, non_blocking=True)
            mb = M_st[:, s0:s1].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits, state = model(xb, state)
            # Detach state across TBPTT boundaries — NEVER reset to zero!
            state = (state[0].detach(), state[1].detach())
            # Loss only on non-skipped bits (exact match with Adaptive Depth!)
            per_bit = F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * mb
            loss = per_bit.sum() / mb.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    train_sec = time.time() - t0

    # SINGLE CONTINUOUS NO-RESET EVALUATION from bit 0 to n_bits-1!
    t1 = time.time()
    model.eval()
    eval_chunk = 8192
    tot_nats = 0.0
    state = None
    with torch.no_grad():
        for pos in range(0, n_bits, eval_chunk):
            end = min(pos + eval_chunk, n_bits)
            xb = torch.from_numpy(bit_feats[pos:end]).unsqueeze(0).to(device)
            yb = torch.from_numpy(bit_targets[pos:end].astype(np.float32)).unsqueeze(0).to(device)
            logits, state = model(xb, state)
            if bit_skipped is not None:
                sk = torch.from_numpy(bit_skipped[pos:end].astype(np.bool_)).unsqueeze(0).to(device)
                logits = torch.where(sk, xb[..., resid_col], logits)
            tot_nats += float(F.binary_cross_entropy_with_logits(logits, yb, reduction="sum").item())
    fp32_bpb = (tot_nats / n_bits) / math.log(2.0) * 8.0
    eval_sec = time.time() - t1

    # INT8 quantization + optional C++ AVX2 continuous-state 1-core speed & accuracy benchmark!
    qw, lz_wt_bytes = _quantize_bitlstm_int8(model)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "in_dim": in_dim,
                "hidden_dim": hidden_dim,
                "resid_col": resid_col,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "base_bpb": base_bpb,
                "fp32_bpb": fp32_bpb,
                "wt_lzma_bytes": lz_wt_bytes,
            },
            save_dir / "b14_bitlstm_fp32.pt",
        )
        np.savez_compressed(
            save_dir / "b14_bitlstm_int8.npz",
            W_ih=qw["W_ih"],
            W_hh=qw["W_hh"],
            bias=qw["bias"],
            W_out=qw["W_out"],
            b_out=np.array([float(qw["b_out"])], dtype=np.float32),
        )
    cpp_int8_bpb = None
    cpp_sec = None
    if cpp_so is not None and cpp_so.exists():
        lib = ctypes.CDLL(str(cpp_so))
        f32_p = ctypes.POINTER(ctypes.c_float)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        lib.run_bitlstm_continuous_avx2.argtypes = [
            f32_p, u8_p, u8_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            f32_p, f32_p, f32_p, f32_p, ctypes.c_float,
        ]
        lib.run_bitlstm_continuous_avx2.restype = ctypes.c_double

        bf_c = np.ascontiguousarray(bit_feats, dtype=np.float32)
        bt_c = np.ascontiguousarray(bit_targets, dtype=np.uint8)
        bs_ptr = np.ascontiguousarray(bit_skipped, dtype=np.uint8).ctypes.data_as(u8_p) if bit_skipped is not None else None
        w_ih_c = np.ascontiguousarray(qw["W_ih"], dtype=np.float32)
        w_hh_c = np.ascontiguousarray(qw["W_hh"], dtype=np.float32)
        b_c = np.ascontiguousarray(qw["bias"], dtype=np.float32)
        w_out_c = np.ascontiguousarray(qw["W_out"], dtype=np.float32)

        tc = time.time()
        tot_bits_cpp = lib.run_bitlstm_continuous_avx2(
            bf_c.ctypes.data_as(f32_p), bt_c.ctypes.data_as(u8_p), bs_ptr,
            ctypes.c_int64(n_bits), ctypes.c_int(in_dim), ctypes.c_int(hidden_dim), ctypes.c_int(resid_col),
            w_ih_c.ctypes.data_as(f32_p), w_hh_c.ctypes.data_as(f32_p),
            b_c.ctypes.data_as(f32_p), w_out_c.ctypes.data_as(f32_p), ctypes.c_float(float(qw["b_out"])),
        )
        cpp_sec = time.time() - tc
        cpp_int8_bpb = float((tot_bits_cpp / n_bits) * 8.0)

    return {
        "base_bpb": base_bpb,
        "bitlstm_fp32_bpb": fp32_bpb,
        "bitlstm_delta_bpb": fp32_bpb - base_bpb,
        "bitlstm_cpp_int8_bpb": cpp_int8_bpb,
        "n_params": n_params,
        "wt_lzma_bytes": lz_wt_bytes,
        "train_sec": train_sec,
        "eval_sec": eval_sec,
        "cpp_avx2_sec": cpp_sec,
    }
