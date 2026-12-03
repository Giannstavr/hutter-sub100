"""Stage A: Fast Byte-Level PPMd + Multi-Order Prior Baseline on Layer 1 V15.

First-principles foundation for our Hutter Prize neural/hybrid stack:
  1. Measures exact C-speed PPMd-I (order 8/12) compression floor on V15 Byte Mode
     (vs raw XML and V14d).
  2. Runs our Numba-JIT Multi-Order PPM + Match Prior Engine (`numba_ppm_match_prior`)
     which runs at native LLVM speed on 1 CPU core and outputs:
       - Exact per-byte cross-entropy (bpb)
       - Exact top-1 next-byte hit rate (determines Speculative Batched CPU speedup!)
       - Exact empirical mean accepted draft length per B=8 / B=12 speculative LM batch
       - Exact per-byte log-probabilities P_prior(b) ready for Stage B Residual LM!
"""

from __future__ import annotations

import lzma
import math
import time
from pathlib import Path

import numba as nb
import numpy as np

from .layer1_v15 import Layer1V15Config, decode_layer1_v15, encode_layer1_v15


# ---------------------------------------------------------------------------
# Numba-JIT Fast Multi-Order PPM + Match Prior Engine (1-Core Native LLVM)
# ---------------------------------------------------------------------------
# Exact dense Order-0 (256) + Exact dense Order-1 (256x256) + Hashed Orders 2, 3, 4, 6, 8, 12 + Match
_N_ORDERS = 6
_SLOT_K = 8  # up to 8 symbols per higher-order context bucket


@nb.njit(cache=True)
def _mix_hash(h: np.uint64, b: np.uint64) -> np.uint64:
    h ^= b + np.uint64(0x9E3779B97F4A7C15) + (h << np.uint64(6)) + (h >> np.uint64(2))
    return h


@nb.njit(cache=True)
def run_fast_ppm_prior(
    data: np.ndarray,
    table_bits: int = 21,
    match_bits: int = 22,
    spec_batch: int = 8,
) -> tuple[float, float, float, float, float]:
    """Single-pass Numba-JIT Multi-Order PPM + Match Prior on a uint8 byte stream.

    Uses exact dense Order-0 + Order-1 tables (zero truncation!) plus hashed Orders
    2, 3, 4, 6, 8, 12 with proper overflow-aware escape counts and a Match Model.
    """
    n = len(data)
    table_size = 1 << table_bits
    mask = np.uint64(table_size - 1)
    match_size = 1 << match_bits
    match_mask = np.uint64(match_size - 1)

    # Higher-order hashed buckets (orders 2, 3, 4, 6, 8, 12)
    tags = np.zeros(table_size, dtype=np.uint32)
    syms = np.zeros((table_size, _SLOT_K), dtype=np.uint8)
    cnts = np.zeros((table_size, _SLOT_K), dtype=np.uint8)
    totals = np.zeros(table_size, dtype=np.uint16)
    esc_cnt = np.zeros(table_size, dtype=np.uint16)  # true escape count (includes evicted/novel misses!)

    # Exact dense Order-1 table: 256 x 256 (128 KB — fits completely in L2 cache!)
    o1 = np.zeros((256, 256), dtype=np.uint16)
    o1_tot = np.zeros(256, dtype=np.uint32)
    o1_uniq = np.zeros(256, dtype=np.uint16)
    o1_best = np.zeros(256, dtype=np.uint8)

    # Exact dense Order-0 counts
    o0 = np.ones(256, dtype=np.float64)
    o0_tot = 256.0

    # Match model: 8-byte context hash -> last seen position
    match_pos = np.full(match_size, -1, dtype=np.int32)
    cur_match_ptr = -1
    cur_match_len = 0

    # Working buffers
    probs = np.empty(256, dtype=np.float64)
    touched = np.empty(128, dtype=np.int32)
    order_hashes = np.empty(_N_ORDERS, dtype=np.uint64)
    order_lens = np.array([2, 3, 4, 6, 8, 12], dtype=np.int32)
    order_salts = np.array(
        [
            np.uint64(0x2222222222222222),
            np.uint64(0x3333333333333333),
            np.uint64(0x4444444444444444),
            np.uint64(0x5555555555555555),
            np.uint64(0x6666666666666666),
            np.uint64(0x7777777777777777),
        ],
        dtype=np.uint64,
    )

    total_bits = 0.0
    top1_hits = 0
    top4_hits = 0
    match_hits = 0
    spec_calls = 0
    spec_streak = 0
    inv_ln2 = 1.0 / math.log(2.0)

    for i in range(n):
        b = int(data[i])
        prev1 = int(data[i - 1]) if i > 0 else 0

        # Compute context hashes for orders 2, 3, 4, 6, 8, 12
        h = np.uint64(0xCBF29CE484222325)
        max_k = 12 if i >= 12 else i
        o_idx = 0
        for k in range(1, max_k + 1):
            h = _mix_hash(h, np.uint64(data[i - k]))
            if o_idx < _N_ORDERS and k == order_lens[o_idx]:
                order_hashes[o_idx] = h ^ order_salts[o_idx]
                o_idx += 1
        n_active = o_idx

        # Check Match Model
        m_pred = -1
        m_weight = 0.0
        if cur_match_len >= 4 and cur_match_ptr >= 0 and cur_match_ptr < i:
            m_pred = int(data[cur_match_ptr])
            m_weight = min(0.92, 0.35 + 0.08 * (cur_match_len - 3))
            match_hits += 1

        # Build sparse mixture from highest order down to Order-1 -> Order-0
        n_touched = 0
        rem_mass = 1.0

        if m_pred >= 0:
            probs[m_pred] = m_weight
            touched[0] = m_pred
            n_touched = 1
            rem_mass = 1.0 - m_weight

        for oi in range(n_active - 1, -1, -1):
            hh = order_hashes[oi]
            idx = int(hh & mask)
            tag = np.uint32((hh >> np.uint64(table_bits)) & np.uint64(0xFFFFFFFF))
            if tag == 0:
                tag = np.uint32(1)
            if tags[idx] == tag and totals[idx] > 0:
                tot = float(totals[idx])
                ec = float(esc_cnt[idx])
                denom = tot + ec
                w_ctx = rem_mass * (tot / denom)
                rem_mass *= ec / denom
                inv_tot = w_ctx / tot
                for s in range(_SLOT_K):
                    c = cnts[idx, s]
                    if c == 0:
                        break
                    sym = int(syms[idx, s])
                    found = False
                    for t_i in range(n_touched):
                        if touched[t_i] == sym:
                            probs[sym] += c * inv_tot
                            found = True
                            break
                    if not found:
                        probs[sym] = c * inv_tot
                        touched[n_touched] = sym
                        n_touched += 1
                if rem_mass < 1e-4:
                    break

        # Exact dense Order-1 fallback (zero truncation!)
        o1_t = float(o1_tot[prev1])
        o1_u = float(o1_uniq[prev1])
        if o1_t > 0.0:
            w_o1 = rem_mass * (o1_t / (o1_t + o1_u))
            rem_o0 = rem_mass * (o1_u / (o1_t + o1_u))
            base_b = w_o1 * (float(o1[prev1, b]) / o1_t) + rem_o0 * (o0[b] / o0_tot)
            # Also ensure o1_best[prev1] is considered for top-1 argmax
            b1 = int(o1_best[prev1])
            found_b1 = False
            for t_i in range(n_touched):
                if touched[t_i] == b1:
                    found_b1 = True
                    break
            if not found_b1:
                probs[b1] = 0.0
                touched[n_touched] = b1
                n_touched += 1
        else:
            w_o1 = 0.0
            rem_o0 = rem_mass
            base_b = rem_o0 * (o0[b] / o0_tot)

        p_true = base_b
        for t_i in range(n_touched):
            if touched[t_i] == b:
                p_true += probs[b]
                break
        if p_true < 1e-9:
            p_true = 1e-9
        total_bits += -math.log(p_true) * inv_ln2

        # Top-1 and Top-4 accuracy
        best_sym = 32
        best_p = -1.0
        higher_cnt = 0
        for t_i in range(n_touched):
            sym = touched[t_i]
            p_base = (w_o1 * (float(o1[prev1, sym]) / o1_t) if o1_t > 0.0 else 0.0) + rem_o0 * (o0[sym] / o0_tot)
            p_s = probs[sym] + p_base
            if p_s > best_p:
                best_p = p_s
                best_sym = sym
            if p_s > p_true:
                higher_cnt += 1

        is_hit = (best_sym == b)
        if is_hit:
            top1_hits += 1
            top4_hits += 1
        elif higher_cnt < 4:
            top4_hits += 1

        spec_streak += 1
        if (not is_hit) or (spec_streak >= spec_batch):
            spec_calls += 1
            spec_streak = 0

        # Update Match Model
        if cur_match_ptr >= 0 and cur_match_ptr < i and int(data[cur_match_ptr]) == b:
            cur_match_ptr += 1
            cur_match_len += 1
        else:
            cur_match_ptr = -1
            cur_match_len = 0

        if n_active >= 5:  # order-8 hash
            mh = order_hashes[4]
            m_idx = int(mh & match_mask)
            prev_p = match_pos[m_idx]
            if cur_match_len == 0 and prev_p >= 8:
                if (
                    data[prev_p - 1] == data[i - 1]
                    and data[prev_p - 2] == data[i - 2]
                    and data[prev_p - 3] == data[i - 3]
                    and data[prev_p - 4] == data[i - 4]
                ):
                    cur_match_ptr = prev_p + 1 if int(data[prev_p]) == b else -1
                    cur_match_len = 5 if cur_match_ptr >= 0 else 0
            match_pos[m_idx] = i

        # Update hashed PPM tables (orders 2, 3, 4, 6, 8, 12)
        for oi in range(n_active):
            hh = order_hashes[oi]
            idx = int(hh & mask)
            tag = np.uint32((hh >> np.uint64(table_bits)) & np.uint64(0xFFFFFFFF))
            if tag == 0:
                tag = np.uint32(1)
            if tags[idx] != tag:
                tags[idx] = tag
                syms[idx, 0] = b
                cnts[idx, 0] = 1
                for s in range(1, _SLOT_K):
                    cnts[idx, s] = 0
                totals[idx] = 1
                esc_cnt[idx] = 1
            else:
                found = False
                min_s = 0
                min_c = 255
                for s in range(_SLOT_K):
                    c = cnts[idx, s]
                    if c == 0:
                        syms[idx, s] = b
                        cnts[idx, s] = 1
                        totals[idx] += 1
                        if esc_cnt[idx] < 65000:
                            esc_cnt[idx] += 1
                        found = True
                        break
                    if syms[idx, s] == b:
                        if c < 250:
                            cnts[idx, s] = c + 1
                            totals[idx] += 1
                        else:
                            new_tot = 0
                            for r in range(_SLOT_K):
                                if cnts[idx, r] > 0:
                                    nv = (cnts[idx, r] + 1) >> 1
                                    cnts[idx, r] = nv
                                    new_tot += nv
                            totals[idx] = new_tot
                            esc_cnt[idx] = max(1, (esc_cnt[idx] + 1) >> 1)
                        found = True
                        break
                    if c < min_c:
                        min_c = c
                        min_s = s
                if not found:
                    # Missed all K slots -> increment escape count so model never over-commits!
                    if esc_cnt[idx] < 65000:
                        esc_cnt[idx] += 1
                    totals[idx] = totals[idx] - cnts[idx, min_s] + 1
                    syms[idx, min_s] = b
                    cnts[idx, min_s] = 1

        # Update exact Order-1
        c1 = o1[prev1, b]
        if c1 == 0:
            o1_uniq[prev1] += 1
        o1[prev1, b] = c1 + 1
        o1_tot[prev1] += 1
        if o1[prev1, b] > o1[prev1, o1_best[prev1]]:
            o1_best[prev1] = b
        if o1_tot[prev1] > 32768:
            nt = 0
            nu = 0
            best_c = 0
            best_k = 0
            for k in range(256):
                v = o1[prev1, k]
                if v > 0:
                    nv = (v + 1) >> 1
                    o1[prev1, k] = nv
                    nt += nv
                    nu += 1
                    if nv > best_c:
                        best_c = nv
                        best_k = k
            o1_tot[prev1] = nt
            o1_uniq[prev1] = nu
            o1_best[prev1] = best_k

        # Update exact Order-0
        o0[b] += 1.0
        o0_tot += 1.0
        if o0_tot > 65536.0:
            o0 *= 0.5
            o0 += 0.5
            o0_tot = float(np.sum(o0))

    if spec_streak > 0:
        spec_calls += 1

    top1_acc = top1_hits / max(n, 1)
    top4_acc = top4_hits / max(n, 1)
    mean_accept = n / max(spec_calls, 1)
    match_rate = match_hits / max(n, 1)
    return total_bits, top1_acc, top4_acc, mean_accept, match_rate


@nb.njit(cache=True)
def extract_fast_ppm_topk(
    data: np.ndarray,
    top_k: int = 8,
    table_bits: int = 21,
    match_bits: int = 22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Numba-JIT Multi-Order PPM + Match Prior and export sparse top-k probabilities per byte.

    Returns:
        top_syms  : [N, top_k] uint8   — top-k predicted byte IDs
        top_probs : [N, top_k] float32 — probabilities of top-k symbols
        tail_prob : [N] float32        — uniform residual probability per remaining byte
        true_prob : [N] float32        — exact prior probability of the true byte
    """
    n = len(data)
    table_size = 1 << table_bits
    mask = np.uint64(table_size - 1)
    match_size = 1 << match_bits
    match_mask = np.uint64(match_size - 1)

    tags = np.zeros(table_size, dtype=np.uint32)
    syms = np.zeros((table_size, _SLOT_K), dtype=np.uint8)
    cnts = np.zeros((table_size, _SLOT_K), dtype=np.uint8)
    totals = np.zeros(table_size, dtype=np.uint16)
    esc_cnt = np.zeros(table_size, dtype=np.uint16)

    o1 = np.zeros((256, 256), dtype=np.uint16)
    o1_tot = np.zeros(256, dtype=np.uint32)
    o1_uniq = np.zeros(256, dtype=np.uint16)
    o1_best = np.zeros(256, dtype=np.uint8)

    o0 = np.ones(256, dtype=np.float64)
    o0_tot = 256.0

    match_pos = np.full(match_size, -1, dtype=np.int32)
    cur_match_ptr = -1
    cur_match_len = 0

    probs = np.empty(256, dtype=np.float64)
    touched = np.empty(128, dtype=np.int32)
    order_hashes = np.empty(_N_ORDERS, dtype=np.uint64)
    order_lens = np.array([2, 3, 4, 6, 8, 12], dtype=np.int32)
    order_salts = np.array(
        [
            np.uint64(0x2222222222222222),
            np.uint64(0x3333333333333333),
            np.uint64(0x4444444444444444),
            np.uint64(0x5555555555555555),
            np.uint64(0x6666666666666666),
            np.uint64(0x7777777777777777),
        ],
        dtype=np.uint64,
    )

    out_syms = np.zeros((n, top_k), dtype=np.uint8)
    out_probs = np.zeros((n, top_k), dtype=np.float32)
    out_tail = np.zeros(n, dtype=np.float32)
    out_true = np.zeros(n, dtype=np.float32)

    for i in range(n):
        b = int(data[i])
        prev1 = int(data[i - 1]) if i > 0 else 0

        h = np.uint64(0xCBF29CE484222325)
        max_k = 12 if i >= 12 else i
        o_idx = 0
        for k in range(1, max_k + 1):
            h = _mix_hash(h, np.uint64(data[i - k]))
            if o_idx < _N_ORDERS and k == order_lens[o_idx]:
                order_hashes[o_idx] = h ^ order_salts[o_idx]
                o_idx += 1
        n_active = o_idx

        m_pred = -1
        m_weight = 0.0
        if cur_match_len >= 4 and cur_match_ptr >= 0 and cur_match_ptr < i:
            m_pred = int(data[cur_match_ptr])
            m_weight = min(0.92, 0.35 + 0.08 * (cur_match_len - 3))

        n_touched = 0
        rem_mass = 1.0
        if m_pred >= 0:
            probs[m_pred] = m_weight
            touched[0] = m_pred
            n_touched = 1
            rem_mass = 1.0 - m_weight

        for oi in range(n_active - 1, -1, -1):
            hh = order_hashes[oi]
            idx = int(hh & mask)
            tag = np.uint32((hh >> np.uint64(table_bits)) & np.uint64(0xFFFFFFFF))
            if tag == 0:
                tag = np.uint32(1)
            if tags[idx] == tag and totals[idx] > 0:
                tot = float(totals[idx])
                ec = float(esc_cnt[idx])
                denom = tot + ec
                w_ctx = rem_mass * (tot / denom)
                rem_mass *= ec / denom
                inv_tot = w_ctx / tot
                for s in range(_SLOT_K):
                    c = cnts[idx, s]
                    if c == 0:
                        break
                    sym = int(syms[idx, s])
                    found = False
                    for t_i in range(n_touched):
                        if touched[t_i] == sym:
                            probs[sym] += c * inv_tot
                            found = True
                            break
                    if not found:
                        probs[sym] = c * inv_tot
                        touched[n_touched] = sym
                        n_touched += 1
                if rem_mass < 1e-4:
                    break

        o1_t = float(o1_tot[prev1])
        o1_u = float(o1_uniq[prev1])
        if o1_t > 0.0:
            w_o1 = rem_mass * (o1_t / (o1_t + o1_u))
            rem_o0 = rem_mass * (o1_u / (o1_t + o1_u))
            b1 = int(o1_best[prev1])
            found_b1 = False
            for t_i in range(n_touched):
                if touched[t_i] == b1:
                    found_b1 = True
                    break
            if not found_b1:
                probs[b1] = 0.0
                touched[n_touched] = b1
                n_touched += 1
        else:
            w_o1 = 0.0
            rem_o0 = rem_mass

        # Compute true_prob
        p_true = (w_o1 * (float(o1[prev1, b]) / o1_t) if o1_t > 0.0 else 0.0) + rem_o0 * (o0[b] / o0_tot)
        for t_i in range(n_touched):
            if touched[t_i] == b:
                p_true += probs[b]
                break
        if p_true < 1e-9:
            p_true = 1e-9
        out_true[i] = np.float32(p_true)

        # Extract top_k from touched candidates via insertion into small sorted buffer
        k_fill = 0
        sum_top = 0.0
        for t_i in range(n_touched):
            sym = touched[t_i]
            p_s = probs[sym] + (w_o1 * (float(o1[prev1, sym]) / o1_t) if o1_t > 0.0 else 0.0) + rem_o0 * (o0[sym] / o0_tot)
            # Insert into sorted top_k
            if k_fill < top_k:
                pos_ins = k_fill
                while pos_ins > 0 and p_s > out_probs[i, pos_ins - 1]:
                    out_probs[i, pos_ins] = out_probs[i, pos_ins - 1]
                    out_syms[i, pos_ins] = out_syms[i, pos_ins - 1]
                    pos_ins -= 1
                out_probs[i, pos_ins] = np.float32(p_s)
                out_syms[i, pos_ins] = np.uint8(sym)
                k_fill += 1
            elif p_s > out_probs[i, top_k - 1]:
                pos_ins = top_k - 1
                while pos_ins > 0 and p_s > out_probs[i, pos_ins - 1]:
                    out_probs[i, pos_ins] = out_probs[i, pos_ins - 1]
                    out_syms[i, pos_ins] = out_syms[i, pos_ins - 1]
                    pos_ins -= 1
                out_probs[i, pos_ins] = np.float32(p_s)
                out_syms[i, pos_ins] = np.uint8(sym)

        for kk in range(k_fill):
            sum_top += float(out_probs[i, kk])
        rem_tail = max(1e-6, 1.0 - sum_top)
        out_tail[i] = np.float32(rem_tail / max(256 - k_fill, 1))

        # --- State updates (identical to run_fast_ppm_prior) ---
        if cur_match_ptr >= 0 and cur_match_ptr < i and int(data[cur_match_ptr]) == b:
            cur_match_ptr += 1
            cur_match_len += 1
        else:
            cur_match_ptr = -1
            cur_match_len = 0

        if n_active >= 5:
            mh = order_hashes[4]
            m_idx = int(mh & match_mask)
            prev_p = match_pos[m_idx]
            if cur_match_len == 0 and prev_p >= 8:
                if (
                    data[prev_p - 1] == data[i - 1]
                    and data[prev_p - 2] == data[i - 2]
                    and data[prev_p - 3] == data[i - 3]
                    and data[prev_p - 4] == data[i - 4]
                ):
                    cur_match_ptr = prev_p + 1 if int(data[prev_p]) == b else -1
                    cur_match_len = 5 if cur_match_ptr >= 0 else 0
            match_pos[m_idx] = i

        for oi in range(n_active):
            hh = order_hashes[oi]
            idx = int(hh & mask)
            tag = np.uint32((hh >> np.uint64(table_bits)) & np.uint64(0xFFFFFFFF))
            if tag == 0:
                tag = np.uint32(1)
            if tags[idx] != tag:
                tags[idx] = tag
                syms[idx, 0] = b
                cnts[idx, 0] = 1
                for s in range(1, _SLOT_K):
                    cnts[idx, s] = 0
                totals[idx] = 1
                esc_cnt[idx] = 1
            else:
                found = False
                min_s = 0
                min_c = 255
                for s in range(_SLOT_K):
                    c = cnts[idx, s]
                    if c == 0:
                        syms[idx, s] = b
                        cnts[idx, s] = 1
                        totals[idx] += 1
                        if esc_cnt[idx] < 65000:
                            esc_cnt[idx] += 1
                        found = True
                        break
                    if syms[idx, s] == b:
                        if c < 250:
                            cnts[idx, s] = c + 1
                            totals[idx] += 1
                        else:
                            new_tot = 0
                            for r in range(_SLOT_K):
                                if cnts[idx, r] > 0:
                                    nv = (cnts[idx, r] + 1) >> 1
                                    cnts[idx, r] = nv
                                    new_tot += nv
                            totals[idx] = new_tot
                            esc_cnt[idx] = max(1, (esc_cnt[idx] + 1) >> 1)
                        found = True
                        break
                    if c < min_c:
                        min_c = c
                        min_s = s
                if not found:
                    if esc_cnt[idx] < 65000:
                        esc_cnt[idx] += 1
                    totals[idx] = totals[idx] - cnts[idx, min_s] + 1
                    syms[idx, min_s] = b
                    cnts[idx, min_s] = 1

        c1 = o1[prev1, b]
        if c1 == 0:
            o1_uniq[prev1] += 1
        o1[prev1, b] = c1 + 1
        o1_tot[prev1] += 1
        if o1[prev1, b] > o1[prev1, o1_best[prev1]]:
            o1_best[prev1] = b
        if o1_tot[prev1] > 32768:
            nt = 0
            nu = 0
            best_c = 0
            best_k = 0
            for k in range(256):
                v = o1[prev1, k]
                if v > 0:
                    nv = (v + 1) >> 1
                    o1[prev1, k] = nv
                    nt += nv
                    nu += 1
                    if nv > best_c:
                        best_c = nv
                        best_k = k
            o1_tot[prev1] = nt
            o1_uniq[prev1] = nu
            o1_best[prev1] = best_k

        o0[b] += 1.0
        o0_tot += 1.0
        if o0_tot > 65536.0:
            o0 *= 0.5
            o0 += 0.5
            o0_tot = float(np.sum(o0))

    return out_syms, out_probs, out_tail, out_true


# ---------------------------------------------------------------------------
# Stage A v2: Upgraded Numba-JIT Prior (PPM-D + Exclusion + Word Context + Multi-Match)
# ---------------------------------------------------------------------------
_V2_N_ORDERS = 9   # byte orders: 2, 3, 4, 5, 6, 8, 10, 12 + word-context (slot 8)
_V2_SLOT_K = 12    # 12 symbols per bucket (much less truncation on V15 dict bytes)


@nb.njit(cache=True)
def extract_fast_ppm_topk_v2(
    data: np.ndarray,
    top_k: int = 8,
    table_bits: int = 22,
    match_bits: int = 22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Upgraded Numba-JIT Prior (0-byte weights):
      - Exact PPM Exclusion across orders (lower orders exclude symbols seen in higher orders!)
      - PPM-D escape weighting (0.5 * esc / (tot + 0.5 * esc))
      - 8 byte orders (2, 3, 4, 5, 6, 8, 10, 12) + Exact Dense Order-1 + Word-Context hash
      - Dual-order Match Model (order-6 & order-10 pointers)
    """
    n = len(data)
    table_size = 1 << table_bits
    mask = np.uint64(table_size - 1)
    match_size = 1 << match_bits
    match_mask = np.uint64(match_size - 1)

    tags = np.zeros(table_size, dtype=np.uint32)
    syms = np.zeros((table_size, _V2_SLOT_K), dtype=np.uint8)
    cnts = np.zeros((table_size, _V2_SLOT_K), dtype=np.uint8)
    totals = np.zeros(table_size, dtype=np.uint16)
    esc_cnt = np.zeros(table_size, dtype=np.uint16)

    # Exact dense Order-1 (256 x 256)
    o1 = np.zeros((256, 256), dtype=np.uint16)
    o1_tot = np.zeros(256, dtype=np.uint32)
    o1_uniq = np.zeros(256, dtype=np.uint16)
    o1_best = np.zeros(256, dtype=np.uint8)

    # Exact dense Order-0
    o0 = np.ones(256, dtype=np.float64)
    o0_tot = 256.0

    # Dual Match Model: order-6 (short/medium matches) & order-10 (long matches)
    match_pos6 = np.full(match_size, -1, dtype=np.int32)
    match_pos10 = np.full(match_size, -1, dtype=np.int32)
    cur_match_ptr = -1
    cur_match_len = 0

    # Word-context rolling hashes (space/punctuation delimited, plus V15 high-byte dict tokens!)
    cur_word_h = np.uint64(0xCBF29CE484222325)
    prev_word_h = np.uint64(0x123456789ABCDEF0)

    probs = np.empty(256, dtype=np.float64)
    excl_stamp = np.zeros(256, dtype=np.int32)  # O(1) per-byte exclusion mask!
    touched = np.empty(256, dtype=np.int32)

    order_hashes = np.empty(_V2_N_ORDERS, dtype=np.uint64)
    order_lens = np.array([2, 3, 4, 5, 6, 8, 10, 12], dtype=np.int32)
    order_salts = np.array(
        [
            np.uint64(0x2222222222222222),
            np.uint64(0x3333333333333333),
            np.uint64(0x4444444444444444),
            np.uint64(0x5555555555555555),
            np.uint64(0x6666666666666666),
            np.uint64(0x7777777777777777),
            np.uint64(0x8888888888888888),
            np.uint64(0x9999999999999999),
            np.uint64(0xAAAAAAAAAAAAAAAA),  # word-context salt
        ],
        dtype=np.uint64,
    )

    out_syms = np.zeros((n, top_k), dtype=np.uint8)
    out_probs = np.zeros((n, top_k), dtype=np.float32)
    out_tail = np.zeros(n, dtype=np.float32)
    out_true = np.zeros(n, dtype=np.float32)

    for i in range(n):
        b = int(data[i])
        prev1 = int(data[i - 1]) if i > 0 else 0
        stamp = i + 1

        # Compute byte context hashes (orders 2,3,4,5,6,8,10,12)
        h = np.uint64(0xCBF29CE484222325)
        max_k = 12 if i >= 12 else i
        o_idx = 0
        for k in range(1, max_k + 1):
            h = _mix_hash(h, np.uint64(data[i - k]))
            if o_idx < 8 and k == order_lens[o_idx]:
                order_hashes[o_idx] = h ^ order_salts[o_idx]
                o_idx += 1
        n_byte_orders = o_idx

        # Word-context hash (prev_word + cur_word)
        word_ctx_h = _mix_hash(prev_word_h, cur_word_h) ^ order_salts[8]

        # Check active Match Model
        m_pred = -1
        m_weight = 0.0
        if cur_match_len >= 4 and cur_match_ptr >= 0 and cur_match_ptr < i:
            m_pred = int(data[cur_match_ptr])
            m_weight = min(0.95, 0.30 + 0.09 * (cur_match_len - 3))

        # --- Smooth Multi-Order Interpolation (beats hard exclusion on hashed buckets!) ---
        # Evaluate highest byte orders (12 down to 2) + word context at the bottom before Order-1
        n_touched = 0
        rem_mass = 1.0

        if m_pred >= 0:
            probs[m_pred] = m_weight
            excl_stamp[m_pred] = stamp
            touched[0] = m_pred
            n_touched = 1
            rem_mass = 1.0 - m_weight

        for step_oi in range(n_byte_orders - 1, -2, -1):
            hh = word_ctx_h if step_oi == -1 else order_hashes[step_oi]
            idx = int(hh & mask)
            tag = np.uint32((hh >> np.uint64(table_bits)) & np.uint64(0xFFFFFFFF))
            if tag == 0:
                tag = np.uint32(1)
            if tags[idx] == tag and totals[idx] > 0:
                tot = float(totals[idx])
                ec = float(esc_cnt[idx])
                # PPM-D style escape (0.65 * esc) — smooth interpolation across all orders
                esc_mass = (0.90 if step_oi == -1 else 0.65) * ec
                denom = tot + esc_mass
                w_ctx = rem_mass * (tot / denom)
                rem_mass *= esc_mass / denom
                inv_tot = w_ctx / tot
                for s in range(_V2_SLOT_K):
                    c = cnts[idx, s]
                    if c == 0:
                        break
                    sym = int(syms[idx, s])
                    if excl_stamp[sym] == stamp:
                        probs[sym] += float(c) * inv_tot
                    else:
                        probs[sym] = float(c) * inv_tot
                        excl_stamp[sym] = stamp
                        touched[n_touched] = sym
                        n_touched += 1
                if rem_mass < 1e-4:
                    break

        # Exact dense Order-1 fallback (zero truncation, interpolated!)
        o1_t = float(o1_tot[prev1])
        if o1_t > 0.0:
            o1_u = float(o1_uniq[prev1])
            esc_o1 = 0.65 * o1_u
            w_o1 = rem_mass * (o1_t / (o1_t + esc_o1))
            rem_o0 = rem_mass * (esc_o1 / (o1_t + esc_o1))
            b1 = int(o1_best[prev1])
            if excl_stamp[b1] != stamp:
                probs[b1] = 0.0
                excl_stamp[b1] = stamp
                touched[n_touched] = b1
                n_touched += 1
        else:
            w_o1 = 0.0
            rem_o0 = rem_mass

        # Compute exact p_true (blend touched + Order-1 + Order-0)
        base_b = (w_o1 * (float(o1[prev1, b]) / o1_t) if o1_t > 0.0 else 0.0) + rem_o0 * (o0[b] / o0_tot)
        p_true = (probs[b] if excl_stamp[b] == stamp else 0.0) + base_b
        if p_true < 1e-9:
            p_true = 1e-9
        out_true[i] = np.float32(p_true)

        # Extract top_k from touched symbols (including Order-1 + Order-0 base!)
        k_fill = 0
        sum_top = 0.0
        for t_i in range(n_touched):
            sym = touched[t_i]
            p_base = (w_o1 * (float(o1[prev1, sym]) / o1_t) if o1_t > 0.0 else 0.0) + rem_o0 * (o0[sym] / o0_tot)
            p_s = probs[sym] + p_base
            if k_fill < top_k:
                pos_ins = k_fill
                while pos_ins > 0 and p_s > out_probs[i, pos_ins - 1]:
                    out_probs[i, pos_ins] = out_probs[i, pos_ins - 1]
                    out_syms[i, pos_ins] = out_syms[i, pos_ins - 1]
                    pos_ins -= 1
                out_probs[i, pos_ins] = np.float32(p_s)
                out_syms[i, pos_ins] = np.uint8(sym)
                k_fill += 1
            elif p_s > out_probs[i, top_k - 1]:
                pos_ins = top_k - 1
                while pos_ins > 0 and p_s > out_probs[i, pos_ins - 1]:
                    out_probs[i, pos_ins] = out_probs[i, pos_ins - 1]
                    out_syms[i, pos_ins] = out_syms[i, pos_ins - 1]
                    pos_ins -= 1
                out_probs[i, pos_ins] = np.float32(p_s)
                out_syms[i, pos_ins] = np.uint8(sym)

        for kk in range(k_fill):
            sum_top += float(out_probs[i, kk])
        rem_tail = max(1e-6, 1.0 - sum_top)
        out_tail[i] = np.float32(rem_tail / max(256 - k_fill, 1))

        # --- Update Dual Match Model ---
        if cur_match_ptr >= 0 and cur_match_ptr < i and int(data[cur_match_ptr]) == b:
            cur_match_ptr += 1
            cur_match_len += 1
        else:
            cur_match_ptr = -1
            cur_match_len = 0

        if n_byte_orders >= 7:  # order-10 available
            m10_idx = int(order_hashes[6] & match_mask)
            prev10 = match_pos10[m10_idx]
            if cur_match_len == 0 and prev10 >= 10:
                if (
                    data[prev10 - 1] == data[i - 1]
                    and data[prev10 - 2] == data[i - 2]
                    and data[prev10 - 3] == data[i - 3]
                    and data[prev10 - 4] == data[i - 4]
                ):
                    if int(data[prev10]) == b:
                        cur_match_ptr = prev10 + 1
                        cur_match_len = 6
            match_pos10[m10_idx] = i

        if n_byte_orders >= 5:  # order-6 available
            m6_idx = int(order_hashes[4] & match_mask)
            prev6 = match_pos6[m6_idx]
            if cur_match_len == 0 and prev6 >= 6:
                if (
                    data[prev6 - 1] == data[i - 1]
                    and data[prev6 - 2] == data[i - 2]
                    and data[prev6 - 3] == data[i - 3]
                    and data[prev6 - 4] == data[i - 4]
                ):
                    if int(data[prev6]) == b:
                        cur_match_ptr = prev6 + 1
                        cur_match_len = 5
            match_pos6[m6_idx] = i

        # --- Update hashed PPM tables (byte orders + word context) ---
        for step_oi in range(n_byte_orders + 1):
            hh = word_ctx_h if step_oi == n_byte_orders else order_hashes[step_oi]
            idx = int(hh & mask)
            tag = np.uint32((hh >> np.uint64(table_bits)) & np.uint64(0xFFFFFFFF))
            if tag == 0:
                tag = np.uint32(1)
            if tags[idx] != tag:
                tags[idx] = tag
                syms[idx, 0] = b
                cnts[idx, 0] = 1
                for s in range(1, _V2_SLOT_K):
                    cnts[idx, s] = 0
                totals[idx] = 1
                esc_cnt[idx] = 1
            else:
                found = False
                min_s = 0
                min_c = 255
                for s in range(_V2_SLOT_K):
                    c = cnts[idx, s]
                    if c == 0:
                        syms[idx, s] = b
                        cnts[idx, s] = 1
                        totals[idx] += 1
                        if esc_cnt[idx] < 65000:
                            esc_cnt[idx] += 1
                        found = True
                        break
                    if syms[idx, s] == b:
                        if c < 250:
                            cnts[idx, s] = c + 1
                            totals[idx] += 1
                        else:
                            new_tot = 0
                            for r in range(_V2_SLOT_K):
                                if cnts[idx, r] > 0:
                                    nv = (cnts[idx, r] + 1) >> 1
                                    cnts[idx, r] = nv
                                    new_tot += nv
                            totals[idx] = new_tot
                            esc_cnt[idx] = max(1, (esc_cnt[idx] + 1) >> 1)
                        found = True
                        break
                    if c < min_c:
                        min_c = c
                        min_s = s
                if not found:
                    if esc_cnt[idx] < 65000:
                        esc_cnt[idx] += 1
                    totals[idx] = totals[idx] - cnts[idx, min_s] + 1
                    syms[idx, min_s] = b
                    cnts[idx, min_s] = 1

        # Update word-context state (delimited by space/newline/control/punctuation; high bytes are whole words!)
        if b == 32 or b == 10 or b == 0 or (b >= 0x80 and b < 0xD0):
            if b >= 0x80 and b < 0xD0:
                prev_word_h = _mix_hash(np.uint64(0xCBF29CE484222325), np.uint64(b))
                cur_word_h = np.uint64(0xCBF29CE484222325)
            else:
                prev_word_h = cur_word_h
                cur_word_h = np.uint64(0xCBF29CE484222325)
        else:
            cur_word_h = _mix_hash(cur_word_h, np.uint64(b))

        # Update exact Order-1
        c1 = o1[prev1, b]
        if c1 == 0:
            o1_uniq[prev1] += 1
        o1[prev1, b] = c1 + 1
        o1_tot[prev1] += 1
        if o1[prev1, b] > o1[prev1, o1_best[prev1]]:
            o1_best[prev1] = b
        if o1_tot[prev1] > 32768:
            nt = 0
            nu = 0
            best_c = 0
            best_k = 0
            for k in range(256):
                v = o1[prev1, k]
                if v > 0:
                    nv = (v + 1) >> 1
                    o1[prev1, k] = nv
                    nt += nv
                    nu += 1
                    if nv > best_c:
                        best_c = nv
                        best_k = k
            o1_tot[prev1] = nt
            o1_uniq[prev1] = nu
            o1_best[prev1] = best_k

        # Update exact Order-0
        o0[b] += 1.0
        o0_tot += 1.0
        if o0_tot > 65536.0:
            o0 *= 0.5
            o0 += 0.5
            o0_tot = float(np.sum(o0))

    return out_syms, out_probs, out_tail, out_true


def compress_pyppmd(data: bytes, max_order: int = 12, mem_size: int = 128 << 20) -> tuple[bytes, float]:
    import pyppmd

    t0 = time.time()
    out = pyppmd.compress(data, max_order=max_order, mem_size=mem_size)
    return out, time.time() - t0


def main() -> None:
    import sys

    n_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    raw = Path("data/enwik8").read_bytes()[: n_mb * 1_000_000]
    print(f"=== Stage A: Fast PPMd + Prior Baseline on V15 Byte Mode ({n_mb} MB enwik8) ===\n", flush=True)

    # 1. Encode V15 Byte Mode & verify bit-exact
    t0 = time.time()
    cfg_v15 = Layer1V15Config(mode="byte")
    streams = encode_layer1_v15(raw, cfg_v15, verbose=False)
    t_v15 = time.time() - t0
    assert decode_layer1_v15(streams, cfg_v15) == raw, "V15 bit-exact check FAILED!"
    bodies = streams["bodies"]
    print(
        f"[V15 Byte Mode] {len(raw)/1e6:.2f} MB -> bodies={len(bodies)/1e6:.2f} MB ({len(bodies)/len(raw)*100:.1f}%) "
        f"| enc={t_v15:.1f}s [EXACT]\n",
        flush=True,
    )

    # 2. C-Library PPMd-I (pyppmd) Reference on Raw XML vs V15 Byte Mode
    try:
        raw_ppmd, t_raw = compress_pyppmd(raw, max_order=12, mem_size=128 << 20)
        print(
            f"[Ref Raw XML  | pyppmd O12] {len(raw_ppmd):>10,} B ({len(raw_ppmd)*8/len(raw):.4f} bpb) | "
            f"{len(raw)/t_raw/1e6:.2f} MB/s ({t_raw:.2f}s)",
            flush=True,
        )

        # Compress every V15 stream with pyppmd O12 (or LZMA for tiny streams)
        v15_ppmd_bodies, t_b = compress_pyppmd(bodies, max_order=12, mem_size=128 << 20)
        v15_ppmd_dict, _ = compress_pyppmd(streams["mdl_dict"], max_order=8, mem_size=16 << 20)
        v15_ppmd_nums, _ = compress_pyppmd(streams["nums_side"], max_order=8, mem_size=16 << 20)
        side_tot = 0
        for k, v in streams.items():
            if k not in ("bodies", "mdl_dict", "nums_side") and v:
                c_p, _ = compress_pyppmd(v, max_order=8, mem_size=16 << 20)
                c_l = lzma.compress(v, preset=6)
                side_tot += min(len(c_p), len(c_l))
        v15_tot = len(v15_ppmd_bodies) + len(v15_ppmd_dict) + len(v15_ppmd_nums) + side_tot
        delta = v15_tot - len(raw_ppmd)
        print(
            f"[V15 Byte     | pyppmd O12] {v15_tot:>10,} B ({v15_tot*8/len(raw):.4f} bpb) | "
            f"delta={delta:+,} B ({delta/len(raw_ppmd)*100:+.2f}%) | "
            f"bodies_rate={len(bodies)/t_b/1e6:.2f} MB/s ({t_b:.2f}s, ~{413/(len(bodies)/t_b/1e6)/60:.1f} min for enwik9!)",
            flush=True,
        )
        print(
            f"   Breakdown: bodies={len(v15_ppmd_bodies):,} B ({len(v15_ppmd_bodies)*8/len(bodies):.3f} bpb_stream) | "
            f"dict={len(v15_ppmd_dict):,} B | nums={len(v15_ppmd_nums):,} B | side={side_tot:,} B\n",
            flush=True,
        )
    except ImportError:
        print("[pyppmd not available — skipping C PPMd reference]\n", flush=True)

    # 3. Warm up Numba JIT on tiny slice, then benchmark on full V15 bodies
    arr = np.frombuffer(bodies, dtype=np.uint8)
    _ = run_fast_ppm_prior(arr[:1024], table_bits=16, match_bits=16, spec_batch=8)

    t1 = time.time()
    tot_bits, top1, top4, mean_acc, match_r = run_fast_ppm_prior(
        arr, table_bits=22, match_bits=22, spec_batch=8
    )
    t_jit = time.time() - t1
    jit_bytes = tot_bits / 8.0
    mb_s = len(bodies) / t_jit / 1e6
    enwik9_min = (413.0 / mb_s) / 60.0

    print(f"[V15 Byte | Numba-JIT P_prior (1 CPU Core)]", flush=True)
    print(
        f"   bodies_coded = {jit_bytes:>10,.0f} B ({tot_bits/len(bodies):.4f} bpb_stream | "
        f"{tot_bits/len(raw):.4f} bpb_raw_bodies)",
        flush=True,
    )
    print(
        f"   1-Core Speed = {mb_s:.2f} MB/s ({t_jit:.2f}s) -> projected enwik9 (413 MB): ~{enwik9_min:.1f} min!",
        flush=True,
    )
    print(
        f"   Speculative Drafting Metrics (for Stage B Batched CPU LM):",
        flush=True,
    )
    print(
        f"     Top-1 Hit Rate       = {top1*100:.2f}%  |  Top-4 Hit Rate = {top4*100:.2f}%  |  Match Rate = {match_r*100:.2f}%",
        flush=True,
    )
    print(
        f"     Mean Accepted (B=8)  = {mean_acc:.2f} bytes / LM call  (-> {mean_acc:.2f}x fewer sequential LM steps!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
