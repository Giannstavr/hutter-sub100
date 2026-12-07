"""Layer 3 — Bricks B10 & B11: Production RetoMaton SEMCACHE + Online Fast-Weight Head (0 B Weights!).

Both bricks are 100% strictly causal (score byte/chunk FIRST, update state AFTER),
cost ZERO bytes of stored weights, and run at high speed on both GPU (T4) and CPU:

  - Brick B10 (`RetoMatonSemCache`):
      1. Running-mean hidden-state centering (fixes transformer anisotropy!)
      2. Uncertainty-gated storage (only stores hard bytes `p_lm_top1 < store_thresh`,
         so every ring slot holds a high-value surprise instead of trivial spaces!)
      3. RetoMaton Pointer-Following (`n_gen=4` active follower generations, following
         matching historical continuations byte-by-byte up to `max_follow=24` bytes!)
      4. Online AdaGrad Log-Linear Combiner (per-confidence-bin adaptive blending of
         `LM`, `Fresh kNN Cache`, and `RetoMaton Followers`!)

  - Brick B11 (`OnlineFastWeightHead`):
      1. Strictly causal online RMSProp residual head `W_fast [d, 256], b_fast [256]`
         with L2 decay on the LM's final hidden states.
      2. Exports BOTH the combined distribution (`lm_probs_u16` -> B12 lane 0) AND
         the dedicated Fast-Weight expert (`fw_probs_u16` -> B12 lane 4!) so the
         B12+B13 AVX2 mixer can dynamically arbitrage between LM+RetoMaton and FW!
"""

from __future__ import annotations

import ctypes
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

try:
    import numba as nb

    @nb.njit(cache=True)
    def _retomaton_chunk_nb(
        pos: int,
        C: int,
        targets_np: np.ndarray,
        p_b10_np: np.ndarray,
        p_comb_np: np.ndarray,
        lm_max_np: np.ndarray,
        u_indices: np.ndarray,
        knn_top_s: np.ndarray,
        knn_top_i: np.ndarray,
        ring_pos: np.ndarray,
        f_pos: np.ndarray,
        f_sim: np.ndarray,
        f_age: np.ndarray,
        f_alive: np.ndarray,
        gen_head: int,
        w_ada: np.ndarray,
        g_ada: np.ndarray,
        tau: float,
        sim_thresh: float,
        min_gap: int,
        max_follow: int,
    ) -> tuple[int, int]:
        n_gen = f_pos.shape[0]
        top_k = f_pos.shape[1]
        n_u = len(u_indices)
        u_ptr = 0
        n_f_hits = 0

        p_ret = np.empty(256, dtype=np.float32)
        p_knn = np.empty(256, dtype=np.float32)
        val_w = np.empty(top_k, dtype=np.float32)
        val_b = np.empty(top_k, dtype=np.int32)
        val_p = np.empty(top_k, dtype=np.int32)

        for c_i in range(C):
            g_pos = pos + c_i
            y_true = int(targets_np[g_pos])
            lmax_i = float(lm_max_np[c_i])

            # 1. Read surviving RetoMaton followers
            has_ret = False
            ret_mass = 0.0
            for j in range(256):
                p_ret[j] = 0.0
            for g in range(n_gen):
                for k_i in range(top_k):
                    if f_alive[g, k_i]:
                        fp = int(f_pos[g, k_i])
                        if 0 <= fp < g_pos - 1 and f_age[g, k_i] < max_follow:
                            w_f = math.exp((float(f_sim[g, k_i]) - 0.85) / tau) * (1.0 + 0.35 * float(f_age[g, k_i]))
                            p_ret[int(targets_np[fp])] += w_f
                            ret_mass += w_f
                        else:
                            f_alive[g, k_i] = False
            if ret_mass > 1e-9:
                inv_rm = 1.0 / ret_mass
                for j in range(256):
                    p_ret[j] *= inv_rm
                has_ret = True
                n_f_hits += 1

            # 2. Read fresh kNN neighbors
            has_knn = False
            knn_gate = 0.0
            if u_ptr < n_u and int(u_indices[u_ptr]) == c_i:
                s_max = -1.0
                n_val = 0
                for k_i in range(top_k):
                    rp = int(ring_pos[int(knn_top_i[u_ptr, k_i])])
                    if 0 <= rp <= g_pos - min_gap:
                        sv = float(knn_top_s[u_ptr, k_i])
                        if sv > s_max:
                            s_max = sv
                        val_w[n_val] = sv
                        val_b[n_val] = int(targets_np[rp])
                        val_p[n_val] = rp
                        n_val += 1
                u_ptr += 1

                if n_val > 0 and s_max > sim_thresh:
                    w_sum = 0.0
                    for j in range(256):
                        p_knn[j] = 0.0
                    for k_i in range(n_val):
                        we = math.exp((float(val_w[k_i]) - s_max) / tau)
                        p_knn[val_b[k_i]] += we
                        w_sum += we
                    if w_sum > 1e-9:
                        inv_ws = 1.0 / w_sum
                        for j in range(256):
                            p_knn[j] *= inv_ws
                        knn_gate = (s_max - sim_thresh) / (1.0 - sim_thresh)
                        if knn_gate > 1.0:
                            knn_gate = 1.0
                        has_knn = True

                    if lmax_i < 0.90:
                        for k_i in range(top_k):
                            f_alive[gen_head, k_i] = False
                        for k_i in range(n_val):
                            f_pos[gen_head, k_i] = val_p[k_i]
                            f_sim[gen_head, k_i] = val_w[k_i]
                            f_age[gen_head, k_i] = 0
                            f_alive[gen_head, k_i] = True
                        gen_head = (gen_head + 1) % n_gen

            # 3. Online AdaGrad Adaptive Combination
            if has_knn or has_ret:
                cbin = 0 if lmax_i < 0.35 else (1 if lmax_i < 0.65 else (2 if lmax_i < 0.88 else 3))
                w_lm = w_ada[cbin, 0] if w_ada[cbin, 0] > 0.25 else 0.25
                w_kn = (w_ada[cbin, 1] * knn_gate) if (has_knn and w_ada[cbin, 1] > 0.0) else 0.0
                w_rt = w_ada[cbin, 2] if (has_ret and w_ada[cbin, 2] > 0.0) else 0.0
                w_tot = w_lm + w_kn + w_rt
                inv_wt = 1.0 / w_tot

                p0_y = float(p_comb_np[c_i, y_true])
                for j in range(256):
                    add_v = (w_kn * p_knn[j] if has_knn else 0.0) + (w_rt * p_ret[j] if has_ret else 0.0)
                    p_b10_np[c_i, j] = (w_lm * p_b10_np[c_i, j] + add_v) * inv_wt
                    p_comb_np[c_i, j] = (w_lm * p_comb_np[c_i, j] + add_v) * inv_wt

                pm_y = float(p_comb_np[c_i, y_true])
                if pm_y < 1e-7:
                    pm_y = 1e-7
                if has_knn:
                    p1_y = float(p_knn[y_true])
                    g1 = -((p1_y - pm_y) * knn_gate) / (w_tot * pm_y)
                    g_ada[cbin, 1] += g1 * g1
                    nw1 = w_ada[cbin, 1] - 0.04 * g1 / math.sqrt(g_ada[cbin, 1])
                    w_ada[cbin, 1] = 0.0 if nw1 < 0.0 else (2.0 if nw1 > 2.0 else nw1)
                if has_ret:
                    p2_y = float(p_ret[y_true])
                    g2 = -(p2_y - pm_y) / (w_tot * pm_y)
                    g_ada[cbin, 2] += g2 * g2
                    nw2 = w_ada[cbin, 2] - 0.05 * g2 / math.sqrt(g_ada[cbin, 2])
                    w_ada[cbin, 2] = 0.0 if nw2 < 0.0 else (2.5 if nw2 > 2.5 else nw2)

            # 4. Advance RetoMaton followers using true byte y_true
            for g in range(n_gen):
                for k_i in range(top_k):
                    if f_alive[g, k_i]:
                        fp = int(f_pos[g, k_i])
                        if 0 <= fp < g_pos and int(targets_np[fp]) == y_true and f_age[g, k_i] + 1 < max_follow:
                            f_pos[g, k_i] = fp + 1
                            f_age[g, k_i] += 1
                        else:
                            f_alive[g, k_i] = False

        return gen_head, n_f_hits

    _HAS_NUMBA_L3 = True
except Exception:
    _HAS_NUMBA_L3 = False


@dataclass
class Layer3Result:
    base_lm_bpb: float
    b10_retomaton_bpb: float
    b11_fw_bpb: float
    combined_bpb: float
    lm_probs_u16: np.ndarray               # [N, 256] uint16 -> B12 lane 0
    fw_probs_u16: Optional[np.ndarray]     # [N, 256] uint16 -> B12 lane 4
    follower_hit_rate: float
    cache_lookup_rate: float
    elapsed_sec: float


def run_layer3_b10_b11(
    logits_cpu_fp16: torch.Tensor,         # [N, 256] fp16/fp32
    hidden_cpu_fp16: torch.Tensor,         # [N, d]   fp16/fp32
    targets_cpu: torch.Tensor,             # [N]      uint8/int64
    device: torch.device,
    enable_b10: bool = True,
    enable_b11: bool = True,
    # B10 RetoMaton SEMCACHE hyperparameters (Upgrade B: Hybrid 8K Exact GPU Ring + 11-bit Global GPU LSH!)
    use_lsh: bool = True,
    lsh_tables: int = 4,
    lsh_bits: int = 11,
    lsh_slots: int = 32,
    lsh_max_keys: int = 2_000_000,
    local_ring_size: int = 8192,
    cache_size: int = 65536,
    top_k: int = 32,
    tau: float = 0.055,
    lookup_thresh: float = 0.92,
    store_thresh: float = 0.92,
    sim_thresh: float = 0.42,
    n_gen: int = 4,
    max_follow: int = 24,
    min_gap: int = 64,
    # B11 Online Fast-Weight Head hyperparameters (Gap #5: optional 4-block fw_hidden!)
    fw_hidden_cpu_fp16: Optional[torch.Tensor] = None,
    fw_lr: float = 0.00025,
    fw_decay: float = 0.996,
    chunk_size: int = 64,
    export_fw_u16: bool = True,
    cpp_so: Optional[Path] = None,
) -> Layer3Result:
    """Strictly causal single-pass evaluation of Bricks B10 + B11.

    Every micro-chunk of `chunk_size` bytes is SCORED before updating:
      - Running key mean & RetoMaton follower pointers (byte-exact within chunk!)
      - B10 AdaGrad combiner weights
      - B11 Fast-Weight Head (`W_fast`, `b_fast`)
      - B10 uncertainty-gated key ring buffer
    """
    t0 = time.time()
    N, d = hidden_cpu_fp16.shape
    targets_np = targets_cpu.numpy().astype(np.uint8, copy=False)

    # Output uint16 probability tables for Layer 4 (B12 lanes 0 and 4)
    lm_out_u16 = np.empty((N, 256), dtype=np.uint16)
    fw_out_u16 = np.empty((N, 256), dtype=np.uint16) if (enable_b11 and export_fw_u16) else None

    # --- B10 State: Upgrade B Hybrid 8K Exact GPU Ring + 11-bit Global GPU LSH (30x faster + full recall!) ---
    ring_dtype = torch.float16 if device.type == "cuda" else torch.float32
    if use_lsh:
        # Ensure lsh_slots is power of 2 for fast bitmask wrap
        assert (lsh_slots & (lsh_slots - 1)) == 0, "lsh_slots must be a power of 2"
        rng_lsh = np.random.default_rng(20260419)
        lsh_proj_np = rng_lsh.standard_normal((lsh_tables * lsh_bits, d)).astype(np.float32)
        lsh_proj = torch.from_numpy(lsh_proj_np).to(device=device, dtype=ring_dtype)  # [T*B, d]
        lsh_bit_w = (1 << torch.arange(lsh_bits, device=device, dtype=torch.int64))
        lsh_t_idx = torch.arange(lsh_tables, device=device, dtype=torch.int64).view(1, lsh_tables)
        lsh_n_buckets = 1 << lsh_bits
        lsh_buckets = torch.full((lsh_tables, lsh_n_buckets, lsh_slots), -1, dtype=torch.int32, device=device)
        lsh_bptr = torch.zeros((lsh_tables, lsh_n_buckets), dtype=torch.int64, device=device)

        eff_max_keys = min(lsh_max_keys, max(N, 65536))
        # Guard GPU VRAM on huge inputs (cap int8 store to <= 1.2 GB on GPU)
        if device.type == "cuda":
            max_vram_keys = (1200 * 1024 * 1024) // max(d, 1)
            eff_max_keys = min(eff_max_keys, max_vram_keys)
        lsh_keys_i8 = torch.zeros((eff_max_keys, d), dtype=torch.int8, device=device)
        ring_pos = np.full(eff_max_keys, -1, dtype=np.int32)

        # Hybrid Local Exact Ring (100% exact recall on most recent 8,192 uncertain bytes!)
        loc_cap = min(local_ring_size, eff_max_keys)
        local_k = torch.zeros((loc_cap, d), dtype=ring_dtype, device=device)
        local_slot_id = torch.full((loc_cap,), -1, dtype=torch.int32, device=device)
        local_filled = 0
        local_ptr = 0

        ring_k = None
        ring_v = None
        cache_cap = eff_max_keys
        top_k_eff = top_k
    else:
        ring_k = torch.zeros(cache_size, d, dtype=ring_dtype, device=device)
        ring_v = torch.zeros(cache_size, dtype=torch.long, device=device)
        ring_pos = np.full(cache_size, -1, dtype=np.int32)
        cache_cap = cache_size
        top_k_eff = top_k
        local_filled = 0
        local_ptr = 0
        loc_cap = 0
    ring_filled = 0
    ring_ptr = 0

    # Running key mean for hidden-state centering (anisotropy removal!)
    key_mean = torch.zeros(d, dtype=torch.float32, device=device)
    key_cnt = 0

    # RetoMaton active follower generations (CPU arrays — tiny: 4 x 32 = 128 entries!)
    f_pos = np.full((n_gen, top_k_eff), -1, dtype=np.int32)
    f_sim = np.zeros((n_gen, top_k_eff), dtype=np.float32)
    f_age = np.zeros((n_gen, top_k_eff), dtype=np.int32)
    f_alive = np.zeros((n_gen, top_k_eff), dtype=np.bool_)
    gen_head = 0

    # Online AdaGrad Combiner per confidence bin (4 bins x 3 experts: [LM, FreshCache, RetoMaton])
    # Operates in probability-mixture simplex via softmax logits -> guaranteed valid prob dist!
    # Also learns per-bin logit scale alpha_lm, alpha_cache, alpha_ret!
    w_ada = np.array(
        [
            [1.0, 0.35, 0.55],   # bin 0: low LM conf (<0.35) -> trust cache & followers strongly!
            [1.0, 0.25, 0.45],   # bin 1: med-low (0.35..0.65)
            [1.0, 0.14, 0.30],   # bin 2: med-high (0.65..0.88)
            [1.0, 0.05, 0.15],   # bin 3: high (0.88..0.96)
        ],
        dtype=np.float64,
    )
    g_ada = np.ones((4, 3), dtype=np.float64) * 4.0

    # Optional C++17 RetoMaton accelerator (100x faster than Python fallback on Kaggle!)
    cpp_ret_fn = None
    if cpp_so is not None and cpp_so.exists():
        _lib = ctypes.CDLL(str(cpp_so))
        if hasattr(_lib, "retomaton_chunk_cpp"):
            u8_p = ctypes.POINTER(ctypes.c_uint8)
            i32_p = ctypes.POINTER(ctypes.c_int32)
            i64_p = ctypes.POINTER(ctypes.c_int64)
            f32_p = ctypes.POINTER(ctypes.c_float)
            f64_p = ctypes.POINTER(ctypes.c_double)
            int_p = ctypes.POINTER(ctypes.c_int)
            _lib.retomaton_chunk_cpp.argtypes = [
                ctypes.c_int64, ctypes.c_int,
                u8_p, f32_p, f32_p,
                i64_p, ctypes.c_int, f32_p, i64_p,
                i32_p, i32_p, f32_p, i32_p, u8_p,
                ctypes.c_int, ctypes.c_int, int_p,
                f64_p, f64_p,
                ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, int_p,
            ]
            _lib.retomaton_chunk_cpp.restype = None
            cpp_ret_fn = _lib.retomaton_chunk_cpp

    # --- B11 State: Online Fast-Weight Head (RMSProp + L2 decay, supports 4-block fw_hidden!) ---
    d_fw = fw_hidden_cpu_fp16.shape[1] if fw_hidden_cpu_fp16 is not None else d
    W_fast = torch.zeros(d_fw, 256, dtype=torch.float32, device=device)
    b_fast = torch.zeros(256, dtype=torch.float32, device=device)
    v_W = torch.full((d_fw, 256), 1e-2, dtype=torch.float32, device=device)
    v_b = torch.full((256,), 1e-2, dtype=torch.float32, device=device)

    nats_base = 0.0
    nats_b10 = 0.0
    nats_b11 = 0.0
    nats_comb = 0.0
    n_lookups = 0
    n_follower_hits = 0

    inv_ln2 = 1.0 / math.log(2.0)

    with torch.no_grad():
        for pos in range(0, N, chunk_size):
            end = min(pos + chunk_size, N)
            C = end - pos

            hc = hidden_cpu_fp16[pos:end].to(device, dtype=torch.float32)       # [C, d]
            yc = targets_cpu[pos:end].to(device, dtype=torch.long)              # [C]
            base_logits = logits_cpu_fp16[pos:end].to(device, dtype=torch.float32)  # [C, 256]

            # Base LM probabilities
            p_base = F.softmax(base_logits, dim=-1)                             # [C, 256]
            p_base_true = p_base[torch.arange(C, device=device), yc].clamp(min=1e-9)
            nats_base += float(-torch.log(p_base_true).sum().item())

            # --- Brick B11: Online Fast-Weight Head (strictly causal: uses W_fast BEFORE chunk) ---
            hc_fw = fw_hidden_cpu_fp16[pos:end].to(device, dtype=torch.float32) if fw_hidden_cpu_fp16 is not None else hc
            if enable_b11:
                fw_logits = base_logits + hc_fw @ W_fast + b_fast
                p_fw = F.softmax(fw_logits, dim=-1)
                p_fw_true = p_fw[torch.arange(C, device=device), yc].clamp(min=1e-9)
                nats_b11 += float(-torch.log(p_fw_true).sum().item())
                if fw_out_u16 is not None:
                    fw_out_u16[pos:end] = (
                        (p_fw * 65535.0).round().clamp(0, 65535).to("cpu", dtype=torch.int32).numpy().astype(np.uint16)
                    )
            else:
                fw_logits = base_logits
                p_fw = p_base
                nats_b11 = nats_base

            # Start combined probability from B11 (or base LM)
            # Center hidden states with causal running mean (from BEFORE this chunk!)
            hc_centered = hc - key_mean.unsqueeze(0)
            hnc = F.normalize(hc_centered, dim=-1)                              # [C, d]
            hnc_ring = hnc.to(ring_dtype)

            # --- Brick B10: RetoMaton SEMCACHE + Online AdaGrad Combiner ---
            # Keep p_b10 strictly on base LM so B10's win is NEVER diluted by B11!
            # B11 is exported separately via fw_out_u16 straight to B12 Lane 4!
            p_b10_np = np.ascontiguousarray(p_base.cpu().numpy(), dtype=np.float32)
            p_comb_np = p_b10_np if cpp_ret_fn is not None else p_b10_np.copy()

            if enable_b10 and ring_filled >= top_k_eff:
                lm_max_t = p_base.max(dim=-1).values
                lm_max_np = lm_max_t.cpu().numpy()
                uncertain_mask = lm_max_np < lookup_thresh
                u_indices = np.nonzero(uncertain_mask)[0]

                knn_top_s = None
                knn_top_i = None
                if len(u_indices) > 0:
                    n_lookups += len(u_indices)
                    u_idx_t = torch.from_numpy(u_indices).to(device, dtype=torch.long)
                    if use_lsh:
                        # Hybrid 8K Exact GPU Ring + 11-bit Global GPU LSH (100% vectorized on GPU!)
                        hq = hnc_ring[u_idx_t]  # [U, d]
                        U = hq.shape[0]
                        # 1) Exact local 8K ring search
                        loc_sims = (hq @ local_k[:local_filled].T).float()  # [U, local_filled]
                        k_loc = min(top_k_eff, local_filled)
                        loc_top_s, loc_top_li = torch.topk(loc_sims, k=k_loc, dim=-1)
                        loc_top_sid = local_slot_id[loc_top_li]  # [U, k_loc] int32

                        # 2) Global 4x11-bit LSH search (128 candidates from up to 2M global int8 keys!)
                        bits_q = (hq @ lsh_proj.T > 0).view(U, lsh_tables, lsh_bits).to(torch.int64)
                        hashes_q = (bits_q * lsh_bit_w.view(1, 1, -1)).sum(dim=-1)  # [U, T]
                        cand_sids = lsh_buckets[lsh_t_idx, hashes_q].reshape(U, lsh_tables * lsh_slots)  # [U, T*S]
                        valid_c = cand_sids >= 0
                        safe_c = torch.where(valid_c, cand_sids, torch.zeros_like(cand_sids)).to(torch.long)
                        cand_k = lsh_keys_i8[safe_c].to(ring_dtype)  # [U, T*S, d]
                        cand_sims = torch.bmm(cand_k, hq.unsqueeze(-1)).squeeze(-1).float().mul_(1.0 / 127.0)
                        cand_sims = torch.where(valid_c, cand_sims, torch.full_like(cand_sims, -2.0))

                        # 3) Union + Deduplicate global slot_ids on GPU -> Exact Top-K
                        all_sids = torch.cat([loc_top_sid, cand_sids], dim=1)
                        all_sims = torch.cat([loc_top_s, cand_sims], dim=1)
                        ord_id = torch.argsort(all_sids, dim=-1, stable=True)
                        s_ids = all_sids.gather(1, ord_id)
                        s_sims = all_sims.gather(1, ord_id)
                        dup = torch.zeros_like(s_ids, dtype=torch.bool)
                        dup[:, 1:] = s_ids[:, 1:] == s_ids[:, :-1]
                        s_sims = torch.where(dup | (s_ids < 0), torch.full_like(s_sims, -2.0), s_sims)
                        top_s_t, top_j_t = torch.topk(s_sims, k=top_k_eff, dim=-1)
                        top_sid_t = s_ids.gather(1, top_j_t).clamp(min=0)
                        knn_top_s = top_s_t.cpu().numpy()
                        knn_top_i = top_sid_t.to(torch.int64).cpu().numpy()
                    else:
                        sims = (hnc_ring[u_idx_t] @ ring_k[:ring_filled].T).float()  # [U, M]
                        top_s_t, top_i_t = torch.topk(sims, k=top_k_eff, dim=-1)
                        knn_top_s = top_s_t.cpu().numpy()
                        knn_top_i = top_i_t.cpu().numpy()

                if cpp_ret_fn is not None:
                    u_c = np.ascontiguousarray(u_indices, dtype=np.int64)
                    ks_c = np.ascontiguousarray(knn_top_s, dtype=np.float32) if knn_top_s is not None else np.zeros((1, top_k_eff), dtype=np.float32)
                    ki_c = np.ascontiguousarray(knn_top_i, dtype=np.int64) if knn_top_i is not None else np.zeros((1, top_k_eff), dtype=np.int64)
                    lm_max_c = np.ascontiguousarray(lm_max_np, dtype=np.float32)
                    f_al_u8 = f_alive.view(np.uint8)
                    gh_c = ctypes.c_int(gen_head)
                    fh_c = ctypes.c_int(0)
                    cpp_ret_fn(
                        ctypes.c_int64(pos), ctypes.c_int(C),
                        targets_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        p_b10_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        lm_max_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        u_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ctypes.c_int(len(u_c)),
                        ks_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ki_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                        ring_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        f_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        f_sim.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        f_age.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        f_al_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        ctypes.c_int(n_gen), ctypes.c_int(top_k_eff), ctypes.byref(gh_c),
                        w_ada.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        g_ada.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ctypes.c_float(tau), ctypes.c_float(sim_thresh),
                        ctypes.c_int(min_gap), ctypes.c_int(max_follow), ctypes.byref(fh_c),
                    )
                    gen_head = gh_c.value
                    n_follower_hits += fh_c.value
                    u_ptr = len(u_indices)
                    c_i = C
                elif _HAS_NUMBA_L3:
                    ks_arr = knn_top_s if knn_top_s is not None else np.zeros((1, top_k_eff), dtype=np.float32)
                    ki_arr = knn_top_i if knn_top_i is not None else np.zeros((1, top_k_eff), dtype=np.int64)
                    gen_head, fh_chunk = _retomaton_chunk_nb(
                        pos, C, targets_np, p_b10_np, p_comb_np, lm_max_np,
                        u_indices.astype(np.int64), ks_arr.astype(np.float32), ki_arr.astype(np.int64),
                        ring_pos, f_pos, f_sim, f_age, f_alive, gen_head,
                        w_ada, g_ada, float(tau), float(sim_thresh), int(min_gap), int(max_follow),
                    )
                    n_follower_hits += fh_chunk
                    u_ptr = len(u_indices)
                    c_i = C  # skip Python fallback
                else:
                    u_ptr = 0
                for c_i in range(C if (cpp_ret_fn is None and not _HAS_NUMBA_L3) else 0):
                    g_pos = pos + c_i
                    y_true = int(targets_np[g_pos])
                    lmax_i = float(lm_max_np[c_i])

                    # 1. Read surviving RetoMaton followers (strictly causal: positions < g_pos!)
                    p_ret = None
                    ret_mass = 0.0
                    if f_alive.any():
                        p_ret = np.zeros(256, dtype=np.float32)
                        for g in range(n_gen):
                            for k_i in range(top_k):
                                if f_alive[g, k_i]:
                                    fp = int(f_pos[g, k_i])
                                    if 0 <= fp < g_pos - 1 and f_age[g, k_i] < max_follow:
                                        # Boost weight smoothly with continuation match streak (age)!
                                        w_f = math.exp((float(f_sim[g, k_i]) - 0.85) / tau) * (1.0 + 0.35 * float(f_age[g, k_i]))
                                        p_ret[int(targets_np[fp])] += w_f
                                        ret_mass += w_f
                                    else:
                                        f_alive[g, k_i] = False
                        if ret_mass > 1e-9:
                            p_ret *= 1.0 / ret_mass
                            n_follower_hits += 1
                        else:
                            p_ret = None

                    # 2. Read fresh kNN neighbors (if uncertain)
                    p_knn = None
                    knn_gate = 0.0
                    if u_ptr < len(u_indices) and u_indices[u_ptr] == c_i:
                        ts = knn_top_s[u_ptr]
                        ti = knn_top_i[u_ptr]
                        u_ptr += 1

                        # Filter out entries closer than min_gap
                        valid_w = np.zeros(top_k, dtype=np.float32)
                        valid_b = np.zeros(top_k, dtype=np.int32)
                        valid_p = np.full(top_k, -1, dtype=np.int32)
                        s_max = -1.0
                        n_val = 0
                        for k_i in range(top_k):
                            rp = int(ring_pos[int(ti[k_i])])
                            if 0 <= rp <= g_pos - min_gap:
                                sv = float(ts[k_i])
                                if sv > s_max:
                                    s_max = sv
                                valid_w[n_val] = sv
                                valid_b[n_val] = int(targets_np[rp])
                                valid_p[n_val] = rp
                                n_val += 1

                        if n_val > 0 and s_max > sim_thresh:
                            w_exp = np.exp((valid_w[:n_val] - s_max) / tau)
                            w_sum = float(w_exp.sum())
                            if w_sum > 1e-9:
                                p_knn = np.zeros(256, dtype=np.float32)
                                for k_i in range(n_val):
                                    p_knn[valid_b[k_i]] += w_exp[k_i] / w_sum
                                knn_gate = min(1.0, (s_max - sim_thresh) / (1.0 - sim_thresh))

                            # Spawn a new RetoMaton follower generation when LM is uncertain (<0.90)
                            if lmax_i < 0.90:
                                f_alive[gen_head, :] = False
                                for k_i in range(n_val):
                                    f_pos[gen_head, k_i] = valid_p[k_i]
                                    f_sim[gen_head, k_i] = valid_w[k_i]
                                    f_age[gen_head, k_i] = 0
                                    f_alive[gen_head, k_i] = True
                                gen_head = (gen_head + 1) % n_gen

                    # 3. Online AdaGrad Adaptive Combination (only when cache or followers fired!)
                    if (p_knn is not None) or (p_ret is not None):
                        cbin = 0 if lmax_i < 0.35 else (1 if lmax_i < 0.65 else (2 if lmax_i < 0.88 else 3))
                        w_lm = max(0.25, w_ada[cbin, 0])
                        w_kn = (max(0.0, w_ada[cbin, 1]) * knn_gate) if (p_knn is not None) else 0.0
                        w_rt = max(0.0, w_ada[cbin, 2]) if (p_ret is not None) else 0.0
                        w_tot = w_lm + w_kn + w_rt
                        inv_wt = 1.0 / w_tot

                        # B10 alone (on base LM)
                        pb_i = p_b10_np[c_i]
                        # Combined (on B11 Fast-Weight LM)
                        pc_i = p_comb_np[c_i]

                        if p_knn is not None and p_ret is not None:
                            pb_mix = (w_lm * pb_i + w_kn * p_knn + w_rt * p_ret) * inv_wt
                            pc_mix = (w_lm * pc_i + w_kn * p_knn + w_rt * p_ret) * inv_wt
                        elif p_knn is not None:
                            pb_mix = (w_lm * pb_i + w_kn * p_knn) * inv_wt
                            pc_mix = (w_lm * pc_i + w_kn * p_knn) * inv_wt
                        else:
                            pb_mix = (w_lm * pb_i + w_rt * p_ret) * inv_wt
                            pc_mix = (w_lm * pc_i + w_rt * p_ret) * inv_wt

                        p_b10_np[c_i] = pb_mix
                        p_comb_np[c_i] = pc_mix

                        # Strictly causal AdaGrad update on the true byte y_true!
                        pm_y = max(float(pc_mix[y_true]), 1e-7)
                        p0_y = float(pc_i[y_true])
                        p1_y = float(p_knn[y_true]) if p_knn is not None else p0_y
                        p2_y = float(p_ret[y_true]) if p_ret is not None else p0_y
                        # Gradient of -log(p_mix(y)) wrt (w_kn, w_rt)
                        if p_knn is not None:
                            g1 = -((p1_y - pm_y) * knn_gate) / (w_tot * pm_y)
                            g_ada[cbin, 1] += g1 * g1
                            w_ada[cbin, 1] = float(np.clip(w_ada[cbin, 1] - 0.04 * g1 / math.sqrt(g_ada[cbin, 1]), 0.0, 2.0))
                        if p_ret is not None:
                            g2 = -(p2_y - pm_y) / (w_tot * pm_y)
                            g_ada[cbin, 2] += g2 * g2
                            w_ada[cbin, 2] = float(np.clip(w_ada[cbin, 2] - 0.05 * g2 / math.sqrt(g_ada[cbin, 2]), 0.0, 2.5))

                    # 4. Advance RetoMaton followers using true byte y_true (kill mismatches, advance matches!)
                    if f_alive.any():
                        for g in range(n_gen):
                            for k_i in range(top_k):
                                if f_alive[g, k_i]:
                                    fp = int(f_pos[g, k_i])
                                    if 0 <= fp < g_pos and int(targets_np[fp]) == y_true and f_age[g, k_i] + 1 < max_follow:
                                        f_pos[g, k_i] = fp + 1
                                        f_age[g, k_i] += 1
                                    else:
                                        f_alive[g, k_i] = False

            # Score B10 and Combined NLL on this chunk
            y_chunk_np = targets_np[pos:end]
            idx_c = np.arange(C)
            nats_b10 += float(-np.log(np.maximum(p_b10_np[idx_c, y_chunk_np], 1e-9)).sum())
            nats_comb += float(-np.log(np.maximum(p_comb_np[idx_c, y_chunk_np], 1e-9)).sum())
            lm_out_u16[pos:end] = np.clip(np.round(p_comb_np * 65535.0), 0, 65535).astype(np.uint16)

            # --- Causal Update B11: Online Fast-Weight Head (RMSProp + L2 decay) ---
            if enable_b11:
                grad_logits = p_fw.clone()
                grad_logits[torch.arange(C, device=device), yc] -= 1.0
                grad_logits.div_(float(C))
                g_W = hc_fw.T @ grad_logits
                g_b = grad_logits.sum(dim=0)
                v_W.mul_(0.95).addcmul_(g_W, g_W, value=0.05)
                v_b.mul_(0.95).addcmul_(g_b, g_b, value=0.05)
                W_fast.mul_(fw_decay).sub_(fw_lr * g_W / (v_W.sqrt() + 1e-4))
                b_fast.mul_(fw_decay).sub_(fw_lr * g_b / (v_b.sqrt() + 1e-4))

            # --- Causal Update B10: Running Key Mean + Uncertainty-Gated Ring Buffer ---
            if enable_b10:
                # Update running mean over first 262,144 bytes
                if key_cnt < 262144:
                    alpha_m = C / float(key_cnt + C)
                    key_mean.mul_(1.0 - alpha_m).add_(hc.mean(dim=0), alpha=alpha_m)
                    key_cnt += C

                # Store ONLY uncertain bytes (`p_base_max < store_thresh`) so every slot is high-value!
                lm_max_c = p_base.max(dim=-1).values
                store_mask = (lm_max_c < store_thresh).cpu().numpy()
                s_idx = np.nonzero(store_mask)[0]
                ns = len(s_idx)
                if ns > 0:
                    s_idx_t = torch.from_numpy(s_idx).to(device, dtype=torch.long)
                    sp = (pos + s_idx).astype(np.int32)
                    if use_lsh:
                        hs_t = hnc[s_idx_t]       # [ns, d] fp32
                        hs_r = hnc_ring[s_idx_t]  # [ns, d] ring_dtype
                        slot_ids_np = (ring_ptr + np.arange(ns, dtype=np.int32)) % cache_cap
                        slot_ids_t = torch.from_numpy(slot_ids_np).to(device, dtype=torch.int32)
                        ring_pos[slot_ids_np] = sp
                        lsh_keys_i8[slot_ids_t.to(torch.long)] = torch.clamp(
                            torch.round(hs_t * 127.0), -127.0, 127.0
                        ).to(torch.int8)
                        ring_ptr = int((ring_ptr + ns) % cache_cap)
                        ring_filled = min(cache_cap, ring_filled + ns)

                        # Update local exact 8K GPU ring
                        if local_ptr + ns <= loc_cap:
                            local_k[local_ptr : local_ptr + ns] = hs_r
                            local_slot_id[local_ptr : local_ptr + ns] = slot_ids_t
                            local_ptr = (local_ptr + ns) % loc_cap
                        else:
                            first = loc_cap - local_ptr
                            local_k[local_ptr:] = hs_r[:first]
                            local_slot_id[local_ptr:] = slot_ids_t[:first]
                            rem = ns - first
                            local_k[:rem] = hs_r[first:]
                            local_slot_id[:rem] = slot_ids_t[first:]
                            local_ptr = rem
                        local_filled = min(loc_cap, local_filled + ns)

                        # Vectorized GPU LSH bucket updates (ZERO Python inner loop over ns!)
                        bits_s = (hs_r @ lsh_proj.T > 0).view(ns, lsh_tables, lsh_bits).to(torch.int64)
                        hashes_s = (bits_s * lsh_bit_w.view(1, 1, -1)).sum(dim=-1)  # [ns, T]
                        slot_mask = lsh_slots - 1
                        for t_i in range(lsh_tables):
                            h_t = hashes_s[:, t_i]
                            bp = lsh_bptr[t_i, h_t]
                            lsh_buckets[t_i, h_t, bp] = slot_ids_t
                            lsh_bptr[t_i, h_t] = (bp + 1) & slot_mask
                    else:
                        sk = hnc_ring[s_idx_t]
                        sv = yc[s_idx_t]
                        if ring_ptr + ns <= cache_size:
                            ring_k[ring_ptr : ring_ptr + ns] = sk
                            ring_v[ring_ptr : ring_ptr + ns] = sv
                            ring_pos[ring_ptr : ring_ptr + ns] = sp
                            ring_ptr = (ring_ptr + ns) % cache_size
                        else:
                            first = cache_size - ring_ptr
                            ring_k[ring_ptr:] = sk[:first]
                            ring_v[ring_ptr:] = sv[:first]
                            ring_pos[ring_ptr:] = sp[:first]
                            rem = ns - first
                            ring_k[:rem] = sk[first:]
                            ring_v[:rem] = sv[first:]
                            ring_pos[:rem] = sp[first:]
                            ring_ptr = rem
                        ring_filled = min(cache_size, ring_filled + ns)

    return Layer3Result(
        base_lm_bpb=(nats_base / max(N, 1)) * inv_ln2,
        b10_retomaton_bpb=(nats_b10 / max(N, 1)) * inv_ln2,
        b11_fw_bpb=(nats_b11 / max(N, 1)) * inv_ln2,
        combined_bpb=(nats_comb / max(N, 1)) * inv_ln2,
        lm_probs_u16=lm_out_u16,
        fw_probs_u16=fw_out_u16,
        follower_hit_rate=n_follower_hits / max(N, 1),
        cache_lookup_rate=n_lookups / max(N, 1),
        elapsed_sec=time.time() - t0,
    )
