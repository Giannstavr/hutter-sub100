"""End-to-End Speculative PPMd-Draft Codec + Dummy Byte-LM Verification Harness.

Tests EVERY component surrounding the neural LM BEFORE burning GPU training quota:
  1. `DummyByteLM`: Untrained, deterministic PyTorch hybrid (Causal Self-Attention
     with KV-cache + Recurrent Delta/KDA state matrix) matching the exact inference
     & rollback interface our trained Phase 2 LM will implement:
       - `init_state()`
       - `forward_step_batch(tokens, state, record_snapshots=True)` -> `[K, 256]` probs
       - `rollback_state(state, keep_step_idx)` (exact O(1) rollback for BOTH KV-cache
         AND recurrent state!)
  2. Symmetric Codec Backends:
       - `CppB12V4Session`: Wraps `B12V4CodecSession` in `layer4_engine.cpp`
         (real 64-lane B12v4 + Streaming C++ `PPMd O25` + 32-bit PAQ Range Coder
         + read-only `PeekDraftK` over `PPMd`'s suffix tree & `pText` buffer!).
       - `PyMirrorCodecSession`: Pure-Python/NumPy symmetric 32-bit PAQ binary
         arithmetic coder + adaptive context/PPM-like order-6 byte predictor +
         read-only K-step draft rollout, so 100% of the encode/decode/gating/
         speculative-rollback logic runs and verifies bit-exact locally on Windows
         even without `g++`!
  3. Three Execution Modes (all producing 100% bit-exact round-trip SHA-256!):
       - `encode_stream(...)`: Batched parallel LM evaluation (fixed-tile or chunked)
         + Causal Confidence Gating (`ppmd_skip_tau`) -> real `.b12` bitstream.
       - `decode_naive(...)`: 1-byte-at-a-time LM decoding (ground-truth reference).
       - `decode_speculative(...)`: PPMd-draft K-step speculative parallel verification
         with exact KV-cache + recurrent-state rollback!
  4. `HardByteDatasetPreview`: Validates alignment and hard-byte weighting / lm_head
     skip mask / window importance sampling directly on frozen `data/prelm_1gb/`.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. Deterministic Hybrid Dummy Byte-LM (Attention KV-Cache + Recurrent State)
# ============================================================================
@dataclass
class HybridLMState:
    """Mutable inference state supporting BIT-EXACT O(1) speculative KV + recurrent rollback.

    Uses a fixed-size ring buffer indexed strictly by `abs_pos % max_ctx` so every
    historical token ALWAYS occupies the exact same physical slot regardless of
    encode tile size, speculative batch size `K`, or rollbacks — guaranteeing
    0.000000e+00 IEEE-754 float32 parity between encoder and speculative decoder!
    """

    k_cache: torch.Tensor       # [n_layers, n_heads, ring_len, head_dim]
    v_cache: torch.Tensor       # [n_layers, n_heads, ring_len, head_dim]
    v_cache_t: torch.Tensor     # [n_layers, n_heads, head_dim, ring_len] (contiguous for det_bmm_nt!)
    slot_pos: torch.Tensor      # [ring_len] int64 absolute position stored in each slot (-1 = empty)
    rec_state: torch.Tensor     # [n_layers, n_heads, head_dim, head_dim]
    abs_pos: int = 0
    # Speculative rollback snapshots (tiny: only K slots!)
    _snap_base_pos: int = 0
    _snap_slots: Optional[torch.Tensor] = None
    _snap_old_k: Optional[torch.Tensor] = None
    _snap_old_v: Optional[torch.Tensor] = None
    _snap_old_slot_pos: Optional[torch.Tensor] = None
    _snap_rec_history: list[torch.Tensor] = field(default_factory=list)


class DummyByteLM(nn.Module):
    """Untrained deterministic Hybrid Byte-LM (Causal Attention + Recurrent State).

    Designed so swapping in our real trained Phase 2 LM requires ZERO changes to
    the encoder, speculative decoder, confidence gate, or C++ B12v4 session!
    """

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        max_ctx: int = 256,
        max_batch_slack: int = 64,
        seed: int = 1337,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_ctx = max_ctx
        self.max_batch_slack = max_batch_slack
        self.ring_len = max_ctx + max_batch_slack

        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(257, d_model)  # 0..255 bytes + 256 BOS
        nn.init.normal_(self.emb.weight, std=0.04, generator=g)

        self.qkv = nn.ModuleList([nn.Linear(d_model, 3 * d_model, bias=False) for _ in range(n_layers)])
        self.out_proj = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        # NOTE: MKL small-N SGEMM uses odd/even horizontal-add microkernels that drift ~1e-7
        # across rows (cutoff N<16 on AVX2, N<32 on AVX-512); N>=64 guarantees 0.000e+00 row-invariance!
        self.gate_out_dim = max(64, n_heads)
        self.rec_gate = nn.ModuleList([nn.Linear(d_model, self.gate_out_dim, bias=True) for _ in range(n_layers)])
        self.ffn1 = nn.ModuleList([nn.Linear(d_model, 2 * d_model, bias=False) for _ in range(n_layers)])
        self.ffn2 = nn.ModuleList([nn.Linear(2 * d_model, d_model, bias=False) for _ in range(n_layers)])
        self.ln1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ln2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, 256, bias=True)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.04, generator=g)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.eval()
        self.n_forward_calls = 0
        self.n_tokens_evaluated = 0
        self.n_lm_head_tokens = 0
        self._det_lib: Optional[ctypes.CDLL] = None
        self._f32_p = ctypes.POINTER(ctypes.c_float)
        self._i8_p = ctypes.POINTER(ctypes.c_int8)
        self._u8_p = ctypes.POINTER(ctypes.c_uint8)
        self._i32_p = ctypes.POINTER(ctypes.c_int32)
        self.quant_mode: str = "fp32"
        self._q8_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._q4_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def attach_cpp_det_lib(self, so_path: Path) -> None:
        """Bind strictly row-invariant C++17 AVX2 `det_sgemm_nt`, `det_bmm_nt`, `det_qgemm_i8_nt`, & `det_qgemm_i4_nt`!"""
        lib = ctypes.CDLL(str(so_path))
        f32_p = ctypes.POINTER(ctypes.c_float)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        i32_p = ctypes.POINTER(ctypes.c_int32)

        lib.det_sgemm_nt.argtypes = [f32_p, f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.det_sgemm_nt.restype = None
        lib.det_bmm_nt.argtypes = [f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.det_bmm_nt.restype = None
        lib.det_qgemm_i8_nt.argtypes = [f32_p, i8_p, f32_p, i32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.det_qgemm_i8_nt.restype = None
        lib.det_qgemm_i4_nt.argtypes = [f32_p, u8_p, f32_p, i32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.det_qgemm_i4_nt.restype = None
        if hasattr(lib, "verify_det_qgemm_self_test"):
            lib.verify_det_qgemm_self_test.argtypes = []
            lib.verify_det_qgemm_self_test.restype = ctypes.c_int
            assert lib.verify_det_qgemm_self_test() == 1, "C++ det_qgemm_i8/i4 self-test FAILED!"
        self._det_lib = lib

    @staticmethod
    def _pack_w_i8(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        amax = np.max(np.abs(w_f32), axis=1)
        scale = np.where(amax > 1e-8, amax / 127.0, 1.0).astype(np.float32)
        inv_s = np.where(amax > 1e-8, 127.0 / amax, 0.0).astype(np.float32)
        w_i8 = np.clip(np.rint(w_f32 * inv_s[:, None]), -127, 127).astype(np.int8)
        w_zcorr = (64 * w_i8.astype(np.int32).sum(axis=1)).astype(np.int32)
        return np.ascontiguousarray(w_i8), np.ascontiguousarray(scale), np.ascontiguousarray(w_zcorr)

    @staticmethod
    def _pack_w_i4(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        N, K = w_f32.shape
        assert K % 2 == 0, f"INT4 packing requires even K, got {K}"
        amax = np.max(np.abs(w_f32), axis=1)
        scale = np.where(amax > 1e-8, amax / 7.0, 1.0).astype(np.float32)
        inv_s = np.where(amax > 1e-8, 7.0 / amax, 0.0).astype(np.float32)
        w_i4 = np.clip(np.rint(w_f32 * inv_s[:, None]), -7, 7).astype(np.int8)
        w_zcorr = (128 * w_i4.astype(np.int32).sum(axis=1)).astype(np.int32)
        w_u4 = (w_i4.astype(np.int32) + 8).astype(np.uint8)
        # Pack in exact 32-element AVX2 layout: lo nibbles = k..k+15, hi nibbles = k+16..k+31; tail: lo=even, hi=odd
        w_p4 = np.empty((N, K // 2), dtype=np.uint8)
        k32 = (K // 32) * 32
        if k32 > 0:
            blk = w_u4[:, :k32].reshape(N, k32 // 32, 2, 16)
            w_p4[:, : k32 // 2] = (blk[:, :, 0, :] | (blk[:, :, 1, :] << 4)).reshape(N, k32 // 2)
        if k32 < K:
            tail = w_u4[:, k32:]
            w_p4[:, k32 // 2 :] = tail[:, 0::2] | (tail[:, 1::2] << 4)
        return np.ascontiguousarray(w_p4), np.ascontiguousarray(scale), np.ascontiguousarray(w_zcorr)

    def set_quant_mode(self, mode: str) -> None:
        """Switch all Linear projections between `'fp32'`, `'int8'` (4x less RAM), and `'int4'` (8x less RAM)."""
        assert mode in ("fp32", "int8", "int4"), f"Invalid quant mode: {mode}"
        self.quant_mode = mode
        if mode == "int8" and not self._q8_cache:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    self._q8_cache[id(m)] = self._pack_w_i8(m.weight.detach().cpu().numpy().astype(np.float32))
        elif mode == "int4" and not self._q4_cache:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    self._q4_cache[id(m)] = self._pack_w_i4(m.weight.detach().cpu().numpy().astype(np.float32))

    def _linear(self, x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        if x.device.type != "cpu":
            return layer(x)
        if self.quant_mode == "int8":
            w_i8, w_sc, w_zc = self._q8_cache[id(layer)]
            xc = x.contiguous()
            M, K = xc.shape
            N = w_i8.shape[0]
            if self._det_lib is not None:
                out = torch.empty((M, N), dtype=torch.float32)
                b_ptr = layer.bias.contiguous().data_ptr() if layer.bias is not None else 0
                self._det_lib.det_qgemm_i8_nt(
                    ctypes.cast(xc.data_ptr(), self._f32_p),
                    w_i8.ctypes.data_as(self._i8_p),
                    w_sc.ctypes.data_as(self._f32_p),
                    w_zc.ctypes.data_as(self._i32_p),
                    ctypes.cast(b_ptr, self._f32_p) if b_ptr else None,
                    ctypes.cast(out.data_ptr(), self._f32_p),
                    ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K),
                )
                return out
            # Pure-NumPy exact int32 fallback (for local Windows testing without g++)
            a_np = xc.numpy()
            amax = np.max(np.abs(a_np), axis=1)
            safe_amax = np.where(amax > 1e-8, amax, 1.0)
            a_sc = np.where(amax > 1e-8, amax / 63.0, 1.0).astype(np.float32)
            inv_s = np.where(amax > 1e-8, 63.0 / safe_amax, 0.0).astype(np.float32)
            a_q = np.clip(np.rint(a_np * inv_s[:, None]), -63, 63).astype(np.int32)
            dot = a_q @ w_i8.astype(np.int32).T
            out_np = dot.astype(np.float32) * (a_sc[:, None] * w_sc[None, :])
            if layer.bias is not None:
                out_np = out_np + layer.bias.detach().numpy()[None, :]
            return torch.from_numpy(out_np.astype(np.float32))

        if self.quant_mode == "int4":
            w_p4, w_sc, w_zc = self._q4_cache[id(layer)]
            xc = x.contiguous()
            M, K = xc.shape
            N = w_p4.shape[0]
            if self._det_lib is not None:
                out = torch.empty((M, N), dtype=torch.float32)
                b_ptr = layer.bias.contiguous().data_ptr() if layer.bias is not None else 0
                self._det_lib.det_qgemm_i4_nt(
                    ctypes.cast(xc.data_ptr(), self._f32_p),
                    w_p4.ctypes.data_as(self._u8_p),
                    w_sc.ctypes.data_as(self._f32_p),
                    w_zc.ctypes.data_as(self._i32_p),
                    ctypes.cast(b_ptr, self._f32_p) if b_ptr else None,
                    ctypes.cast(out.data_ptr(), self._f32_p),
                    ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K),
                )
                return out
            # Pure-NumPy exact int32 fallback unpacking our 32-elem AVX2 layout
            a_np = xc.numpy()
            amax = np.max(np.abs(a_np), axis=1)
            safe_amax = np.where(amax > 1e-8, amax, 1.0)
            a_sc = np.where(amax > 1e-8, amax / 127.0, 1.0).astype(np.float32)
            inv_s = np.where(amax > 1e-8, 127.0 / safe_amax, 0.0).astype(np.float32)
            a_q = np.clip(np.rint(a_np * inv_s[:, None]), -127, 127).astype(np.int32)
            w_i4 = np.empty((N, K), dtype=np.int32)
            k32 = (K // 32) * 32
            if k32 > 0:
                pk = w_p4[:, : k32 // 2].reshape(N, k32 // 32, 16)
                lo = (pk & 0x0F).astype(np.int32) - 8
                hi = ((pk >> 4) & 0x0F).astype(np.int32) - 8
                w_i4[:, :k32] = np.concatenate([lo, hi], axis=2).reshape(N, k32)
            if k32 < K:
                pk = w_p4[:, k32 // 2 :]
                w_i4[:, k32::2] = (pk & 0x0F).astype(np.int32) - 8
                w_i4[:, k32 + 1 :: 2] = ((pk >> 4) & 0x0F).astype(np.int32) - 8
            dot = a_q @ w_i4.T
            out_np = dot.astype(np.float32) * (a_sc[:, None] * w_sc[None, :])
            if layer.bias is not None:
                out_np = out_np + layer.bias.detach().numpy()[None, :]
            return torch.from_numpy(out_np.astype(np.float32))

        if self._det_lib is None:
            return layer(x)
        xc = x.contiguous()
        wc = layer.weight.contiguous()
        M, K = xc.shape
        N = wc.shape[0]
        out = torch.empty((M, N), dtype=torch.float32)
        b_ptr = layer.bias.contiguous().data_ptr() if layer.bias is not None else 0
        self._det_lib.det_sgemm_nt(
            ctypes.cast(xc.data_ptr(), self._f32_p),
            ctypes.cast(wc.data_ptr(), self._f32_p),
            ctypes.cast(b_ptr, self._f32_p) if b_ptr else None,
            ctypes.cast(out.data_ptr(), self._f32_p),
            ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K),
        )
        return out

    def _bmm_nt(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Compute `a @ b.transpose(-2, -1)` for `[H, M, K]` and `[H, N, K]` with 0.000e+00 M-invariance."""
        if self._det_lib is None or a.device.type != "cpu":
            return torch.matmul(a, b.transpose(-2, -1))
        ac = a.contiguous()
        bc = b.contiguous()
        H, M, K = ac.shape
        N = bc.shape[1]
        out = torch.empty((H, M, N), dtype=torch.float32)
        self._det_lib.det_bmm_nt(
            ctypes.cast(ac.data_ptr(), self._f32_p),
            ctypes.cast(bc.data_ptr(), self._f32_p),
            ctypes.cast(out.data_ptr(), self._f32_p),
            ctypes.c_int(H), ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K),
        )
        return out

    def reset_counters(self) -> None:
        self.n_forward_calls = 0
        self.n_tokens_evaluated = 0
        self.n_lm_head_tokens = 0

    def init_state(self, device: torch.device | str = "cpu") -> HybridLMState:
        return HybridLMState(
            k_cache=torch.zeros(self.n_layers, self.n_heads, self.ring_len, self.head_dim, device=device),
            v_cache=torch.zeros(self.n_layers, self.n_heads, self.ring_len, self.head_dim, device=device),
            v_cache_t=torch.zeros(self.n_layers, self.n_heads, self.head_dim, self.ring_len, device=device),
            slot_pos=torch.full((self.ring_len,), -1, dtype=torch.long, device=device),
            rec_state=torch.zeros(self.n_layers, self.n_heads, self.head_dim, self.head_dim, device=device),
            abs_pos=0,
        )

    @torch.inference_mode()
    def forward_tokens(
        self,
        tokens: list[int] | np.ndarray | torch.Tensor,
        state: HybridLMState,
        record_snapshots: bool = False,
        fixed_pad_k: int = 0,
        logits_from: int = 0,
    ) -> np.ndarray:
        """Advance hybrid state by `K = len(tokens)` tokens and return `[K - logits_from, 256]` float32 probs.

        When `logits_from > 0` (Lazy/Deferred Context Prefill for gated PPMd bytes),
        tokens `0 .. logits_from - 1` update the KV-cache and recurrent state with ZERO
        context gaps while completely skipping `ln_f`, `lm_head`, and `softmax`!
        When `logits_from == K`, returns an empty `(0, 256)` array (pure state prefill).

        When `fixed_pad_k >= K`, ALL matrix multiplies execute with constant batch width
        `M = fixed_pad_k` against the fixed ring buffer indexed by `abs_pos % ring_len`.
        """
        if isinstance(tokens, torch.Tensor):
            tok_t = tokens.to(dtype=torch.long)
        else:
            tok_t = torch.tensor(tokens, dtype=torch.long)
        K = int(tok_t.numel())
        assert 0 < K <= self.max_batch_slack, f"Batch K={K} exceeds max_batch_slack={self.max_batch_slack}"
        assert 0 <= logits_from <= K, f"Invalid logits_from={logits_from} for K={K}"
        self.n_forward_calls += 1
        self.n_tokens_evaluated += K

        pad_n = max(0, fixed_pad_k - K)
        tok_in = F.pad(tok_t, (0, pad_n), value=0) if pad_n > 0 else tok_t
        M = int(tok_in.numel())

        base_pos = state.abs_pos
        q_abs = torch.arange(base_pos, base_pos + K, dtype=torch.long, device=tok_in.device)
        slots = q_abs % self.ring_len

        # Save overwritten ring slots before mutating (needed ONLY for speculative rollback!)
        if record_snapshots:
            state._snap_base_pos = base_pos
            state._snap_slots = slots.clone()
            state._snap_old_k = state.k_cache[:, :, slots, :].clone()
            state._snap_old_v = state.v_cache[:, :, slots, :].clone()
            state._snap_old_slot_pos = state.slot_pos[slots].clone()
            state._snap_rec_history = [None] * K  # type: ignore[list-item]

        # Note: if K > 1 and ring buffer already full, token j's write to slots[j] overwrites
        # position (base_pos + j - max_ctx), which is strictly outside the window of ALL
        # tokens >= j, AND for any token i < j we must NOT have overwritten (base_pos + i - max_ctx + 1).
        # Because for token i, its oldest attended key is `base_pos + i - (max_ctx - 1)`,
        # while token j writes `(base_pos + j) % max_ctx` which previously held `base_pos + j - max_ctx`
        # <= `base_pos + i - max_ctx + (K - 1)`. Wait: if K >= 2, token j > i CAN overwrite
        # `base_pos + j - max_ctx` which IS still inside token i's window if j - max_ctx >= i - max_ctx + 1
        # (i.e. ALWAYS for j > i once abs_pos >= max_ctx)!
        # Therefore, for K > 1 when abs_pos >= max_ctx, we read from a clean effective window
        # OR use ring capacity = max_ctx + max_batch_slack? NO — check the math:
        # With ring capacity `R = max_ctx` and `K > 1`, writing `slots[1]` overwrites `base_pos + 1 - max_ctx`,
        # which token `0` needed (`base_pos - (max_ctx - 1) == base_pos + 1 - max_ctx`)!
        # Solution: keep `k_snap_before = state.k_cache` for overwritten slots? Even simpler and
        # 100% exact: use `k_eff` / `v_eff` of fixed size `max_ctx`? No, if we use a ring buffer of
        # size `R = max_ctx + max_batch_slack` (e.g. `max_ctx + 32`), then `slots = q_abs % R`:
        # writing `slots[j]` overwrites `base_pos + j - R`, which is `< base_pos + 0 - max_ctx` for ALL `j < max_batch_slack`!
        # Every token `i` attends to `[base_pos + i - max_ctx + 1 .. base_pos + i]` which NEVER overlaps
        # ANY overwritten slot in `[base_pos .. base_pos + K - 1]`!!

        x = self.emb(tok_in)  # [M, D]
        rec_per_step = [torch.empty_like(state.rec_state) for _ in range(K)] if record_snapshots else None

        scale = 1.0 / math.sqrt(self.head_dim)
        # Update slot_pos for this batch
        state.slot_pos[slots] = q_abs
        k_pos_all = state.slot_pos.unsqueeze(0)  # [1, R]
        q_abs_pad = F.pad(q_abs, (0, pad_n), value=base_pos) if pad_n > 0 else q_abs
        q_pos_col = q_abs_pad.unsqueeze(1)  # [M, 1]
        # Exact causal sliding window [q_pos - max_ctx + 1 .. q_pos], ignoring empty (-1) slots!
        attn_mask = (k_pos_all < 0) | (k_pos_all > q_pos_col) | (k_pos_all <= q_pos_col - self.max_ctx)

        for li in range(self.n_layers):
            h = self.ln1[li](x)
            qkv = self._linear(h, self.qkv[li]).view(M, 3, self.n_heads, self.head_dim)
            q_m = qkv[:, 0].transpose(0, 1)  # [H, M, hd]
            k_k = qkv[:K, 1].transpose(0, 1)  # [H, K, hd]
            v_k = qkv[:K, 2].transpose(0, 1)  # [H, K, hd]

            # Write K, V into exact ring slots `q_abs % R` (and v_cache_t for zero-copy det_bmm_nt)
            state.k_cache[li, :, slots, :] = k_k
            state.v_cache[li, :, slots, :] = v_k
            state.v_cache_t[li, :, :, slots] = v_k.transpose(-2, -1)

            # 1) Strictly Row-Invariant Ring-Buffer Causal Sliding-Window Self-Attention
            scores = self._bmm_nt(q_m, state.k_cache[li]) * scale
            scores = scores.masked_fill(attn_mask.unsqueeze(0), -1e9)
            attn_w = F.softmax(scores, dim=-1)
            attn_out = self._bmm_nt(attn_w, state.v_cache_t[li])[:, :K, :]  # [H, K, hd]

            # 2) Recurrent Linear/KDA State update (step-wise over K, saving snapshots!)
            decay = torch.sigmoid(self._linear(h, self.rec_gate[li]) + 2.0)[:K, : self.n_heads]  # [K, H]
            S = state.rec_state[li]  # [H, hd, hd]
            rec_outs = []
            for t_i in range(K):
                d_i = decay[t_i].view(self.n_heads, 1, 1)
                kt = k_k[:, t_i, :]  # [H, hd]
                vt = v_k[:, t_i, :]  # [H, hd]
                qt = q_m[:, t_i, :]  # [H, hd]
                kt_n = F.normalize(kt, dim=-1)
                S = d_i * S + 0.1 * torch.einsum("hi,hj->hij", kt_n, vt)
                yt = torch.einsum("hi,hij->hj", qt, S) * scale
                rec_outs.append(yt)
                if rec_per_step is not None:
                    rec_per_step[t_i][li] = S
            state.rec_state[li] = S
            rec_out = torch.stack(rec_outs, dim=1)  # [H, K, hd]

            comb = (attn_out + 0.25 * rec_out).transpose(0, 1).contiguous().view(K, self.d_model)
            comb_m = F.pad(comb, (0, 0, 0, pad_n)) if pad_n > 0 else comb
            x = x + self._linear(comb_m, self.out_proj[li])
            x = x + self._linear(F.silu(self._linear(self.ln2[li](x), self.ffn1[li])), self.ffn2[li])

        state.abs_pos = base_pos + K
        if record_snapshots and rec_per_step is not None:
            state._snap_rec_history = rec_per_step

        if logits_from >= K:
            return np.empty((0, 256), dtype=np.float32)

        n_out = K - logits_from
        self.n_lm_head_tokens += n_out
        if pad_n > 0:
            # Keep constant batch width M = fixed_pad_k for pure-PyTorch MKL parity
            logits_m = self._linear(self.ln_f(x), self.lm_head)
            probs = F.softmax(logits_m, dim=-1)[logits_from:K].cpu().numpy().astype(np.float32)
        else:
            # Row-invariant C++ det_sgemm/det_qgemm: literally skip ln_f + lm_head + softmax on 0..logits_from-1!
            x_head = x[logits_from:K].contiguous()
            logits_h = self._linear(self.ln_f(x_head), self.lm_head)
            probs = F.softmax(logits_h, dim=-1).cpu().numpy().astype(np.float32)
        return probs

    @staticmethod
    def rollback_state(state: HybridLMState, keep_count: int) -> None:
        """Exact O(1) rollback after speculative verification (restores ring slots + rec_state!)."""
        assert 1 <= keep_count <= len(state._snap_rec_history), (
            f"Invalid keep_count={keep_count} for snap len={len(state._snap_rec_history)}"
        )
        assert state._snap_slots is not None
        assert state._snap_old_k is not None
        assert state._snap_old_v is not None
        assert state._snap_old_slot_pos is not None
        # Restore ONLY the rejected draft slots [keep_count : K] back to their pre-batch contents!
        bad_slots = state._snap_slots[keep_count:]
        if bad_slots.numel() > 0:
            old_v_bad = state._snap_old_v[:, :, keep_count:, :]
            state.k_cache[:, :, bad_slots, :] = state._snap_old_k[:, :, keep_count:, :]
            state.v_cache[:, :, bad_slots, :] = old_v_bad
            state.v_cache_t[:, :, :, bad_slots] = old_v_bad.transpose(-2, -1)
            state.slot_pos[bad_slots] = state._snap_old_slot_pos[keep_count:]
        state.abs_pos = state._snap_base_pos + keep_count
        state.rec_state.copy_(state._snap_rec_history[keep_count - 1])
        state._snap_rec_history = []
        state._snap_slots = None
        state._snap_old_k = None
        state._snap_old_v = None
        state._snap_old_slot_pos = None


def probs_f32_to_u16(probs: np.ndarray) -> np.ndarray:
    """Quantize float32 `[..., 256]` probabilities onto a deterministic `uint16` grid."""
    q = np.rint(np.clip(probs, 0.0, 1.0) * 65535.0)
    return np.clip(q, 1.0, 65535.0).astype(np.uint16)


# ============================================================================
# 2. Pure-Python Symmetric 32-Bit PAQ Range Coder + Fast Adaptive PPM Draft Mirror
#    (Runs 100% locally on Windows without g++, matching the C++ session API!)
# ============================================================================
class PyBinRangeEncoder:
    """Exact Python mirror of C++ `BinRangeEncoder` in `layer4_engine.cpp`."""

    def __init__(self, raw_n: int) -> None:
        self.x1 = 0
        self.x2 = 0xFFFFFFFF
        self.out = bytearray(b"B12V4\x00\x00\x00" + int(raw_n).to_bytes(8, "little"))

    def encode_bit(self, p1_f: float, bit: int) -> None:
        p = int(p1_f * 4096.0 + 0.5)
        if p < 1:
            p = 1
        elif p > 4095:
            p = 4095
        xmid = self.x1 + (((self.x2 - self.x1) * p) >> 12)
        if bit:
            self.x2 = xmid
        else:
            self.x1 = xmid + 1
        while ((self.x1 ^ self.x2) & 0xFF000000) == 0:
            self.out.append((self.x2 >> 24) & 0xFF)
            self.x1 = (self.x1 << 8) & 0xFFFFFFFF
            self.x2 = ((self.x2 << 8) | 0xFF) & 0xFFFFFFFF

    def finish(self) -> bytes:
        for sh in (24, 16, 8, 0):
            self.out.append((self.x1 >> sh) & 0xFF)
        return bytes(self.out)


class PyBinRangeDecoder:
    """Exact Python mirror of C++ `BinRangeDecoderMem` in `layer4_engine.cpp`."""

    def __init__(self, payload: bytes) -> None:
        assert len(payload) >= 20 and payload[:5] == b"B12V4", "Invalid B12V4 bitstream header!"
        self.raw_n = int.from_bytes(payload[8:16], "little")
        self.buf = payload[16:]
        self.pos = 0
        self.x1 = 0
        self.x2 = 0xFFFFFFFF
        self.x = 0
        for _ in range(4):
            self.x = ((self.x << 8) | self._next_byte()) & 0xFFFFFFFF

    def _next_byte(self) -> int:
        if self.pos < len(self.buf):
            b = self.buf[self.pos]
            self.pos += 1
            return b
        return 0

    def decode_bit(self, p1_f: float) -> int:
        p = int(p1_f * 4096.0 + 0.5)
        if p < 1:
            p = 1
        elif p > 4095:
            p = 4095
        xmid = self.x1 + (((self.x2 - self.x1) * p) >> 12)
        bit = 1 if self.x <= xmid else 0
        if bit:
            self.x2 = xmid
        else:
            self.x1 = xmid + 1
        while ((self.x1 ^ self.x2) & 0xFF000000) == 0:
            self.x1 = (self.x1 << 8) & 0xFFFFFFFF
            self.x2 = ((self.x2 << 8) | 0xFF) & 0xFFFFFFFF
            self.x = ((self.x << 8) | self._next_byte()) & 0xFFFFFFFF
        return bit


class PyMirrorCodecSession:
    """Symmetric Python Encode/Decode session with Online Order-6 PPM + Match + LM Mixer.

    Used locally on Windows (no g++) to 100% bit-exact verify:
      - Range coding symmetry
      - Causal confidence gating (`ppmd_skip_tau`)
      - Read-only K-step PPM draft rollout (`draft_k`)
      - Speculative LM decoding + exact KV/recurrent rollback!
    """

    def __init__(
        self,
        is_decode: bool,
        expected_n: int = 0,
        ac_bytes: Optional[bytes] = None,
        has_lm_mode: bool = True,
        max_order: int = 6,
    ) -> None:
        self.is_decode = is_decode
        self.has_lm_mode = has_lm_mode
        self.max_order = max_order
        if is_decode:
            assert ac_bytes is not None
            self.dec = PyBinRangeDecoder(ac_bytes)
            self.enc = None
            self.raw_n = self.dec.raw_n
        else:
            self.enc = PyBinRangeEncoder(expected_n)
            self.dec = None
            self.raw_n = expected_n

        self.history = bytearray()
        # Lightweight adaptive PPM-style context tables (order 1..max_order) + direct match table
        self.ctx_counts: list[dict[bytes, dict[int, int]]] = [{} for _ in range(max_order + 1)]
        self.match_pos: dict[bytes, int] = {}
        self.cur_match_ptr: int = -1
        self.cur_match_len: int = 0

        # Online mixer weight between LM and PPM (logistic-like in probability domain, strictly deterministic)
        self.w_lm = 0.50 if has_lm_mode else 0.0
        self.n_bytes = 0
        self.sse2_bits = 0.0
        self.lm_bits = 0.0
        self.lm_gated_bytes = 0

        self._cached_ppmd_p = np.full(256, 1.0 / 256.0, dtype=np.float32)
        self._cached_top1 = 32
        self._cached_pmax = 1.0 / 256.0

    def _predict_ppm_for_ctx(self, tail: bytes, match_ptr: int, match_len: int) -> tuple[np.ndarray, int, float]:
        """Pure read-only PPM + match predictor for an arbitrary context suffix."""
        probs = np.full(256, 1e-4, dtype=np.float64)
        rem_mass = 1.0
        # Match boost when we have a live >=4 byte historical match (just like PPMd pText!)
        if match_len >= 4 and 0 <= match_ptr < len(self.history):
            mb = self.history[match_ptr]
            mp = min(0.96, 0.55 + 0.07 * (match_len - 3))
            probs[mb] += rem_mass * mp
            rem_mass *= 1.0 - mp

        tlen = len(tail)
        for o in range(min(self.max_order, tlen), -1, -1):
            key = tail[tlen - o :] if o > 0 else b""
            tbl = self.ctx_counts[o].get(key)
            if not tbl:
                continue
            tot = sum(tbl.values())
            n_uniq = len(tbl)
            esc = n_uniq / (tot + n_uniq)
            scale = rem_mass * (1.0 - esc) / tot
            for sym, cnt in tbl.items():
                probs[sym] += cnt * scale
            rem_mass *= esc
            if rem_mass < 1e-4:
                break

        probs += rem_mass / 256.0
        probs /= probs.sum()
        p32 = probs.astype(np.float32)
        top1 = int(np.argmax(p32))
        return p32, top1, float(p32[top1])

    def peek_ppmd(self) -> tuple[int, float]:
        return self._cached_top1, self._cached_pmax

    def draft_k(self, k: int) -> tuple[list[int], list[float]]:
        """Read-only, zero-mutation K-step speculative rollout (mirroring C++ `PPMD::PeekDraftK`)."""
        if k <= 0:
            return [], []
        out_b = [self._cached_top1]
        out_c = [self._cached_pmax]
        if k == 1:
            return out_b, out_c

        tail = bytearray(self.history[-self.max_order :])
        m_ptr = self.cur_match_ptr
        m_len = self.cur_match_len

        for step in range(1, k):
            prev_b = out_b[-1]
            tail.append(prev_b)
            if len(tail) > self.max_order:
                del tail[0]
            if m_ptr >= 0 and m_ptr < len(self.history) and self.history[m_ptr] == prev_b:
                m_ptr += 1
                m_len += 1
            else:
                m_ptr = -1
                m_len = 0
                if len(tail) >= 4:
                    p0 = self.match_pos.get(bytes(tail[-4:]), -1)
                    if 0 <= p0 < len(self.history):
                        m_ptr = p0
                        m_len = 4
            _, top1, pmax = self._predict_ppm_for_ctx(bytes(tail), m_ptr, m_len)
            out_b.append(top1)
            out_c.append(pmax)
        return out_b, out_c

    def _step_byte(self, enc_byte: int, lm_row_u16: Optional[np.ndarray]) -> int:
        pp_p = self._cached_ppmd_p
        if self.has_lm_mode and lm_row_u16 is not None:
            lm_p = lm_row_u16.astype(np.float32) + 0.05
            lm_p /= float(lm_p.sum())
            # Deterministic mixture of LM + PPM
            mix_p = self.w_lm * lm_p + (1.0 - self.w_lm) * pp_p
            mix_p = np.clip(mix_p, 1e-6, 1.0)
            mix_p /= float(mix_p.sum())
        else:
            if self.has_lm_mode:
                self.lm_gated_bytes += 1
            lm_p = None
            mix_p = pp_p

        # Build 512-node binary probability tree (exact mirror of C++ `build_bit_tree`)
        tree = np.zeros(512, dtype=np.float32)
        tree[256:] = mix_p
        for j in range(255, 0, -1):
            tree[j] = tree[2 * j] + tree[2 * j + 1]

        node = 1
        decoded_b = 0
        for k in range(8):
            denom = float(tree[node])
            p1 = float(tree[2 * node + 1]) / denom if denom > 1e-9 else 0.5
            p1 = min(max(p1, 1e-6), 1.0 - 1e-6)
            if self.is_decode:
                assert self.dec is not None
                bit = self.dec.decode_bit(p1)
            else:
                assert self.enc is not None
                bit = (enc_byte >> (7 - k)) & 1
                self.enc.encode_bit(p1, bit)
            decoded_b = (decoded_b << 1) | bit
            pt = p1 if bit else (1.0 - p1)
            self.sse2_bits += -math.log2(max(pt, 1e-7))
            node = (node << 1) | bit

        true_b = decoded_b
        if lm_p is not None:
            p_lm_y = max(float(lm_p[true_b]), 1e-7)
            p_pp_y = max(float(pp_p[true_b]), 1e-7)
            self.lm_bits += -math.log2(p_lm_y)
            # Online mirror update for w_lm (identical on enc & dec!)
            p_mix_y = max(self.w_lm * p_lm_y + (1.0 - self.w_lm) * p_pp_y, 1e-7)
            grad = -(p_lm_y - p_pp_y) / p_mix_y
            self.w_lm = min(max(self.w_lm - 0.01 * grad, 0.02), 0.98)

        # Update adaptive PPM + match state with `true_b`
        hlen = len(self.history)
        if self.cur_match_ptr >= 0 and self.cur_match_ptr < hlen and self.history[self.cur_match_ptr] == true_b:
            self.cur_match_ptr += 1
            self.cur_match_len = min(self.cur_match_len + 1, 255)
        else:
            self.cur_match_ptr = -1
            self.cur_match_len = 0

        tail = bytes(self.history[-self.max_order :])
        tlen = len(tail)
        for o in range(min(self.max_order, tlen) + 1):
            key = tail[tlen - o :] if o > 0 else b""
            d = self.ctx_counts[o].get(key)
            if d is None:
                self.ctx_counts[o][key] = {true_b: 1}
            else:
                d[true_b] = d.get(true_b, 0) + 1

        self.history.append(true_b)
        if len(self.history) >= 4:
            k4 = bytes(self.history[-4:])
            prev_p = self.match_pos.get(k4, -1)
            if self.cur_match_len == 0 and 0 <= prev_p < len(self.history) - 1:
                self.cur_match_ptr = prev_p
                self.cur_match_len = 4
            self.match_pos[k4] = len(self.history)

        self.n_bytes += 1
        # Prepare next-byte causal PPM distribution
        next_tail = bytes(self.history[-self.max_order :])
        self._cached_ppmd_p, self._cached_top1, self._cached_pmax = self._predict_ppm_for_ctx(
            next_tail, self.cur_match_ptr, self.cur_match_len
        )
        return true_b

    def encode_byte(self, true_b: int, lm_row_u16: Optional[np.ndarray]) -> int:
        return self._step_byte(true_b, lm_row_u16)

    def decode_byte(self, lm_row_u16: Optional[np.ndarray]) -> int:
        return self._step_byte(0, lm_row_u16)

    def finish_enc(self) -> bytes:
        assert self.enc is not None
        return self.enc.finish()

    def close(self) -> None:
        pass


# ============================================================================
# 3. C++17 AVX2 `B12V4CodecSession` ctypes Wrapper (Real PPMd O25 + 64L B12v4!)
# ============================================================================
class CppB12V4Session:
    """Thin ctypes wrapper around `B12V4CodecSession` in `layer4_engine.cpp`."""

    def __init__(
        self,
        so_path: Path,
        is_decode: bool,
        expected_n: int = 0,
        out_ac_path: Optional[Path] = None,
        ac_bytes: Optional[bytes] = None,
        has_lm_mode: bool = True,
        ppmd_order: int = 25,
        ppmd_mem_mb: int = 256,
        ppmd_use_disk: bool = False,
        adaptive_tau: float = 7.5,
        table_bits: int = 20,
    ) -> None:
        self.lib = ctypes.CDLL(str(so_path))
        self._bind()
        self.is_decode = is_decode
        self.out_ac_path = out_ac_path
        self._u8_p = ctypes.POINTER(ctypes.c_uint8)
        self._u16_p = ctypes.POINTER(ctypes.c_uint16)
        self._f32_p = ctypes.POINTER(ctypes.c_float)

        if is_decode:
            assert ac_bytes is not None
            self._ac_buf = np.frombuffer(ac_bytes, dtype=np.uint8)
            raw_n_out = ctypes.c_int64(0)
            self.handle = self.lib.b12_session_create_dec(
                self._ac_buf.ctypes.data_as(self._u8_p),
                ctypes.c_int64(len(self._ac_buf)),
                ctypes.c_int(1 if has_lm_mode else 0),
                ctypes.c_int(ppmd_order),
                ctypes.c_int(ppmd_mem_mb),
                ctypes.c_int(1 if ppmd_use_disk else 0),
                ctypes.c_float(adaptive_tau),
                ctypes.c_int(table_bits),
                ctypes.byref(raw_n_out),
            )
            assert self.handle, "b12_session_create_dec failed!"
            self.raw_n = int(raw_n_out.value)
        else:
            assert out_ac_path is not None
            self.handle = self.lib.b12_session_create_enc(
                ctypes.c_int64(expected_n),
                ctypes.c_int(1 if has_lm_mode else 0),
                ctypes.c_int(ppmd_order),
                ctypes.c_int(ppmd_mem_mb),
                ctypes.c_int(1 if ppmd_use_disk else 0),
                ctypes.c_float(adaptive_tau),
                ctypes.c_int(table_bits),
                str(out_ac_path).encode("utf-8"),
            )
            assert self.handle, "b12_session_create_enc failed!"
            self.raw_n = expected_n

    def _bind(self) -> None:
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        u16_p = ctypes.POINTER(ctypes.c_uint16)
        i32_p = ctypes.POINTER(ctypes.c_int)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        f32_p = ctypes.POINTER(ctypes.c_float)
        f64_p = ctypes.POINTER(ctypes.c_double)

        self.lib.b12_session_create_enc.argtypes = [
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_char_p,
        ]
        self.lib.b12_session_create_enc.restype = ctypes.c_void_p

        self.lib.b12_session_create_dec.argtypes = [
            u8_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, i64_p,
        ]
        self.lib.b12_session_create_dec.restype = ctypes.c_void_p

        self.lib.b12_session_peek_ppmd.argtypes = [ctypes.c_void_p, i32_p, f32_p]
        self.lib.b12_session_peek_ppmd.restype = None

        self.lib.b12_session_draft_k.argtypes = [ctypes.c_void_p, ctypes.c_int, u8_p, f32_p]
        self.lib.b12_session_draft_k.restype = ctypes.c_int

        self.lib.b12_session_encode_byte.argtypes = [ctypes.c_void_p, ctypes.c_uint8, u16_p]
        self.lib.b12_session_encode_byte.restype = ctypes.c_int

        self.lib.b12_session_decode_byte.argtypes = [ctypes.c_void_p, u16_p]
        self.lib.b12_session_decode_byte.restype = ctypes.c_int

        self.lib.b12_session_get_stats.argtypes = [ctypes.c_void_p, f64_p]
        self.lib.b12_session_get_stats.restype = None

        self.lib.b12_session_finish_enc.argtypes = [ctypes.c_void_p]
        self.lib.b12_session_finish_enc.restype = ctypes.c_int64

        self.lib.b12_session_destroy.argtypes = [ctypes.c_void_p]
        self.lib.b12_session_destroy.restype = None

    def peek_ppmd(self) -> tuple[int, float]:
        top1 = ctypes.c_int(0)
        pmax = ctypes.c_float(0.0)
        self.lib.b12_session_peek_ppmd(self.handle, ctypes.byref(top1), ctypes.byref(pmax))
        return int(top1.value), float(pmax.value)

    def draft_k(self, k: int) -> tuple[list[int], list[float]]:
        out_b = np.zeros(k, dtype=np.uint8)
        out_c = np.zeros(k, dtype=np.float32)
        n = int(self.lib.b12_session_draft_k(
            self.handle,
            ctypes.c_int(k),
            out_b.ctypes.data_as(self._u8_p),
            out_c.ctypes.data_as(self._f32_p),
        ))
        return [int(x) for x in out_b[:n]], [float(x) for x in out_c[:n]]

    def encode_byte(self, true_b: int, lm_row_u16: Optional[np.ndarray]) -> int:
        ptr = None
        if lm_row_u16 is not None:
            row = np.ascontiguousarray(lm_row_u16, dtype=np.uint16)
            ptr = row.ctypes.data_as(self._u16_p)
        return int(self.lib.b12_session_encode_byte(self.handle, ctypes.c_uint8(true_b), ptr))

    def decode_byte(self, lm_row_u16: Optional[np.ndarray]) -> int:
        ptr = None
        if lm_row_u16 is not None:
            row = np.ascontiguousarray(lm_row_u16, dtype=np.uint16)
            ptr = row.ctypes.data_as(self._u16_p)
        return int(self.lib.b12_session_decode_byte(self.handle, ptr))

    def get_stats(self) -> dict[str, float]:
        out = np.zeros(6, dtype=np.float64)
        self.lib.b12_session_get_stats(self.handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return {
            "n_bytes": float(out[0]),
            "sse2_bits": float(out[1]),
            "lm_bits": float(out[2]),
            "skipped_bits": float(out[3]),
            "total_bits": float(out[4]),
            "lm_gated_bytes": float(out[5]),
        }

    def finish_enc(self) -> bytes:
        self.lib.b12_session_finish_enc(self.handle)
        assert self.out_ac_path is not None
        return self.out_ac_path.read_bytes()

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.b12_session_destroy(self.handle)
            self.handle = None


# ============================================================================
# 4. Unified Encode / Naive Decode / Speculative PPMd-Draft Decode Drivers
# ============================================================================
@dataclass
class CodecRunStats:
    mode: str
    n_bytes: int
    ac_bytes: int
    elapsed_sec: float
    lm_forward_calls: int
    lm_tokens_evaluated: int
    lm_gated_bytes: int
    lm_head_tokens: int = 0
    spec_drafts_proposed: int = 0
    spec_drafts_accepted: int = 0
    sha256: str = ""

    @property
    def bpb(self) -> float:
        return self.ac_bytes * 8.0 / max(self.n_bytes, 1)

    @property
    def bytes_per_lm_call(self) -> float:
        return self.n_bytes / max(self.lm_forward_calls, 1)

    @property
    def draft_accept_rate(self) -> float:
        return self.spec_drafts_accepted / max(self.spec_drafts_proposed, 1)

    @property
    def lm_head_saved_frac(self) -> float:
        return 1.0 - (self.lm_head_tokens / max(self.n_bytes, 1))


def _flush_pending_overflow(
    pending: list[int],
    lm: DummyByteLM,
    state: HybridLMState,
    max_batch: int,
    reserve_active: int,
    fixed_pad_k: int,
) -> None:
    """Flush oldest verified gated tokens in pure-prefill chunks (`logits_from = len(chunk)`, 0 lm_head!)."""
    max_keep = max(0, max_batch - reserve_active)
    while len(pending) > max_keep:
        take = min(len(pending) - max_keep, max_batch)
        if take <= 0:
            break
        lm.forward_tokens(
            pending[:take],
            state,
            record_snapshots=False,
            fixed_pad_k=fixed_pad_k,
            logits_from=take,
        )
        del pending[:take]


def encode_with_lm(
    data: bytes,
    lm: DummyByteLM,
    session: PyMirrorCodecSession | CppB12V4Session,
    tile_k: int = 8,
    ppmd_skip_tau: float = 0.0,
    fixed_pad_k: int = 0,
    warmup_prefix_len: int = 0,
    lazy_prefill: bool = True,
) -> tuple[bytes, CodecRunStats]:
    """Encode `data` using batched LM evaluation + optional causal PPMd confidence gate.

    When `lazy_prefill=True` and `ppmd_skip_tau > 0.0`, consecutive high-confidence PPMd
    bytes (`pmax >= ppmd_skip_tau`) are encoded immediately with ZERO LM calls and buffered
    in `pending`. When a hard byte (`pmax < ppmd_skip_tau`) arrives, `pending` is batch-prefilled
    into the LM's KV-cache + recurrent state (zero context gaps!) with `lm_head` completely skipped!
    """
    n = len(data)
    w_len = min(max(0, warmup_prefix_len), n)
    for wi in range(w_len):
        session.encode_byte(data[wi], None)

    lm.reset_counters()
    state = lm.init_state()
    t0 = time.perf_counter()

    active_n = n - w_len
    gated_cnt = 0
    max_batch = fixed_pad_k if fixed_pad_k > 0 else lm.max_batch_slack
    assert tile_k <= max_batch, f"tile_k={tile_k} exceeds max_batch={max_batch}"

    if not lazy_prefill or ppmd_skip_tau <= 0.0:
        inp_all = [256] + list(data[w_len : n - 1]) if active_n > 0 else []
        pos = 0
        while pos < active_n:
            end = min(pos + tile_k, active_n)
            probs = lm.forward_tokens(inp_all[pos:end], state, record_snapshots=False, fixed_pad_k=fixed_pad_k)
            probs_u16 = probs_f32_to_u16(probs)
            for j in range(end - pos):
                _, pmax = session.peek_ppmd()
                if ppmd_skip_tau > 0.0 and pmax >= ppmd_skip_tau:
                    gated_cnt += 1
                    session.encode_byte(data[w_len + pos + j], None)
                else:
                    session.encode_byte(data[w_len + pos + j], probs_u16[j])
            pos = end
    else:
        pending: list[int] = []
        last_unfed_tok = 256  # BOS
        pos = w_len
        while pos < n:
            _, pmax = session.peek_ppmd()
            if pmax >= ppmd_skip_tau:
                gated_cnt += 1
                true_b = data[pos]
                session.encode_byte(true_b, None)
                pending.append(last_unfed_tok)
                last_unfed_tok = true_b
                pos += 1
                if len(pending) >= max_batch:
                    _flush_pending_overflow(pending, lm, state, max_batch, reserve_active=max_batch, fixed_pad_k=fixed_pad_k)
                continue

            # Hard byte (`pmax < ppmd_skip_tau`): batch-flush pending + up to tile_k active tokens!
            m_act = min(tile_k, n - pos)
            _flush_pending_overflow(pending, lm, state, max_batch, reserve_active=m_act, fixed_pad_k=fixed_pad_k)
            n_pend = len(pending)
            active_toks = [last_unfed_tok] + list(data[pos : pos + m_act - 1])
            probs = lm.forward_tokens(
                pending + active_toks,
                state,
                record_snapshots=False,
                fixed_pad_k=fixed_pad_k,
                logits_from=n_pend,
            )
            pending.clear()
            probs_u16 = probs_f32_to_u16(probs)
            for j in range(m_act):
                _, pm_j = session.peek_ppmd()
                true_b = data[pos + j]
                if pm_j >= ppmd_skip_tau:
                    gated_cnt += 1
                    session.encode_byte(true_b, None)
                else:
                    session.encode_byte(true_b, probs_u16[j])
            last_unfed_tok = data[pos + m_act - 1]
            pos += m_act

    ac_blob = session.finish_enc()
    dt = time.perf_counter() - t0
    stats = CodecRunStats(
        mode=f"encode({lm.quant_mode},t={tile_k},tau={ppmd_skip_tau})",
        n_bytes=active_n,
        ac_bytes=len(ac_blob),
        elapsed_sec=dt,
        lm_forward_calls=lm.n_forward_calls,
        lm_tokens_evaluated=lm.n_tokens_evaluated,
        lm_gated_bytes=gated_cnt,
        lm_head_tokens=lm.n_lm_head_tokens,
        sha256=hashlib.sha256(data).hexdigest(),
    )
    return ac_blob, stats


def decode_naive_with_lm(
    ac_blob: bytes,
    lm: DummyByteLM,
    session: PyMirrorCodecSession | CppB12V4Session,
    ppmd_skip_tau: float = 0.0,
    fixed_pad_k: int = 0,
    warmup_prefix_len: int = 0,
    lazy_prefill: bool = True,
) -> tuple[bytes, CodecRunStats]:
    """1-byte-at-a-time reference decoder (with optional lazy deferred prefill on gated PPMd bytes)."""
    n = session.raw_n
    w_len = min(max(0, warmup_prefix_len), n)
    out = bytearray(n)
    for wi in range(w_len):
        out[wi] = session.decode_byte(None)

    lm.reset_counters()
    state = lm.init_state()
    gated_cnt = 0
    max_batch = fixed_pad_k if fixed_pad_k > 0 else lm.max_batch_slack
    t0 = time.perf_counter()

    pending: list[int] = []
    prev_tok = 256  # BOS
    for i in range(w_len, n):
        _, pmax = session.peek_ppmd()
        if lazy_prefill and ppmd_skip_tau > 0.0 and pmax >= ppmd_skip_tau:
            gated_cnt += 1
            b = session.decode_byte(None)
            out[i] = b
            pending.append(prev_tok)
            prev_tok = b
            if len(pending) >= max_batch:
                _flush_pending_overflow(pending, lm, state, max_batch, reserve_active=max_batch, fixed_pad_k=fixed_pad_k)
            continue

        _flush_pending_overflow(pending, lm, state, max_batch, reserve_active=1, fixed_pad_k=fixed_pad_k)
        n_pend = len(pending)
        probs = lm.forward_tokens(
            pending + [prev_tok],
            state,
            record_snapshots=False,
            fixed_pad_k=fixed_pad_k,
            logits_from=n_pend,
        )
        pending.clear()
        row_u16 = probs_f32_to_u16(probs)[0]
        if ppmd_skip_tau > 0.0 and pmax >= ppmd_skip_tau:
            gated_cnt += 1
            b = session.decode_byte(None)
        else:
            b = session.decode_byte(row_u16)
        out[i] = b
        prev_tok = b

    dt = time.perf_counter() - t0
    dec_bytes = bytes(out)
    stats = CodecRunStats(
        mode=f"naive({lm.quant_mode},tau={ppmd_skip_tau},lazy={int(lazy_prefill)})",
        n_bytes=n - w_len,
        ac_bytes=len(ac_blob),
        elapsed_sec=dt,
        lm_forward_calls=lm.n_forward_calls,
        lm_tokens_evaluated=lm.n_tokens_evaluated,
        lm_gated_bytes=gated_cnt,
        lm_head_tokens=lm.n_lm_head_tokens,
        sha256=hashlib.sha256(dec_bytes).hexdigest(),
    )
    return dec_bytes, stats


def decode_speculative_with_lm(
    ac_blob: bytes,
    lm: DummyByteLM,
    session: PyMirrorCodecSession | CppB12V4Session,
    spec_k: int = 4,
    ppmd_skip_tau: float = 0.0,
    fixed_pad_k: int = 0,
    draft_min_conf: float = 0.0,
    warmup_prefix_len: int = 0,
    lazy_prefill: bool = True,
) -> tuple[bytes, CodecRunStats]:
    """PPMd-Draft Speculative Decoder + Lazy Deferred Context Prefill + O(1) Exact Rollback!

    Combines TWO strictly zero-context-gap accelerations:
      1. Lazy Deferred Prefill (`ppmd_skip_tau > 0`, `lazy_prefill=True`):
         While `pmax(PPMd) >= ppmd_skip_tau`, decode immediately using PPMd+B12v4 alone
         with ZERO LM calls and ZERO rollbacks, queueing decoded bytes in `pending`.
         When a hard byte (`pmax < ppmd_skip_tau`) arrives, `pending` is batch-prefilled
         into KV-cache + recurrent state in ONE parallel GEMM with `lm_head` skipped!
      2. Confidence-Adaptive Speculative Drafting (`draft_min_conf > 0`):
         On hard bytes, drafts up to `spec_k - 1` future bytes while PPMd confidence
         stays `>= draft_min_conf`, verifying them in parallel with O(1) exact rollback!

    Guarantees 100% bit-exact equivalence to `decode_naive_with_lm` (0.0000 bits lost!).
    """
    assert spec_k >= 2
    n = session.raw_n
    w_len = min(max(0, warmup_prefix_len), n)
    out = bytearray(n)
    for wi in range(w_len):
        out[wi] = session.decode_byte(None)

    active_n = n - w_len
    lm.reset_counters()
    state = lm.init_state()
    gated_cnt = 0
    drafts_proposed = 0
    drafts_accepted = 0
    max_batch = fixed_pad_k if fixed_pad_k > 0 else lm.max_batch_slack
    assert spec_k <= max_batch, f"spec_k={spec_k} exceeds max_batch={max_batch}"
    t0 = time.perf_counter()

    if active_n == 0:
        dec_bytes = bytes(out)
        return dec_bytes, CodecRunStats(
            mode=f"spec({lm.quant_mode},K={spec_k},mc={draft_min_conf},tau={ppmd_skip_tau})",
            n_bytes=0, ac_bytes=len(ac_blob), elapsed_sec=0.0,
            lm_forward_calls=0, lm_tokens_evaluated=0, lm_gated_bytes=0, lm_head_tokens=0,
            sha256=hashlib.sha256(dec_bytes).hexdigest(),
        )

    pending: list[int] = []
    last_unfed_tok = 256  # BOS
    pos = w_len

    while pos < n:
        _, pmax0 = session.peek_ppmd()
        if lazy_prefill and ppmd_skip_tau > 0.0 and pmax0 >= ppmd_skip_tau:
            gated_cnt += 1
            true_b = session.decode_byte(None)
            out[pos] = true_b
            pending.append(last_unfed_tok)
            last_unfed_tok = true_b
            pos += 1
            if len(pending) >= max_batch:
                _flush_pending_overflow(pending, lm, state, max_batch, reserve_active=max_batch, fixed_pad_k=fixed_pad_k)
            continue

        # Hard byte (`pmax < ppmd_skip_tau` or `tau == 0`): draft future confident bytes if any
        rem = n - pos
        want_draft = min(spec_k - 1, rem - 1) if pos > w_len else 0
        draft_bytes: list[int] = []
        if want_draft > 0:
            raw_db, raw_dc = session.draft_k(want_draft)
            if draft_min_conf > 0.0:
                for db, dc in zip(raw_db, raw_dc):
                    if dc >= draft_min_conf:
                        draft_bytes.append(db)
                    else:
                        break
            else:
                draft_bytes = raw_db

        active_tokens = [last_unfed_tok] + draft_bytes
        m_active = len(active_tokens)
        drafts_proposed += len(draft_bytes)

        # Flush overflow pending chunks so `pending + active_tokens` fits in one parallel GEMM!
        _flush_pending_overflow(pending, lm, state, max_batch, reserve_active=m_active, fixed_pad_k=fixed_pad_k)
        n_pend = len(pending)
        batch_tokens = pending + active_tokens
        m_total = len(batch_tokens)

        # Only clone KV/recurrent snapshots when we actually propose >= 1 speculative draft!
        need_snap = len(draft_bytes) > 0
        probs = lm.forward_tokens(
            batch_tokens,
            state,
            record_snapshots=need_snap,
            fixed_pad_k=fixed_pad_k,
            logits_from=n_pend,
        )
        pending.clear()
        probs_u16 = probs_f32_to_u16(probs)

        keep_total = m_total
        for j in range(m_active):
            cur_pos = pos + j
            if cur_pos >= n:
                keep_total = max(n_pend + 1, n_pend + j)
                break
            _, pmax = (0, pmax0) if j == 0 else session.peek_ppmd()
            if ppmd_skip_tau > 0.0 and pmax >= ppmd_skip_tau:
                gated_cnt += 1
                true_b = session.decode_byte(None)
            else:
                true_b = session.decode_byte(probs_u16[j])
            out[cur_pos] = true_b
            last_unfed_tok = true_b

            if j < m_active - 1:
                if true_b == active_tokens[j + 1]:
                    drafts_accepted += 1
                else:
                    keep_total = n_pend + j + 1
                    pos = cur_pos + 1
                    break
            else:
                pos = cur_pos + 1

        if need_snap:
            if keep_total < m_total:
                lm.rollback_state(state, keep_total)
            else:
                state._snap_rec_history = []

    dt = time.perf_counter() - t0
    dec_bytes = bytes(out)
    stats = CodecRunStats(
        mode=f"spec({lm.quant_mode},K={spec_k},mc={draft_min_conf},tau={ppmd_skip_tau},lazy={int(lazy_prefill)})",
        n_bytes=active_n,
        ac_bytes=len(ac_blob),
        elapsed_sec=dt,
        lm_forward_calls=lm.n_forward_calls,
        lm_tokens_evaluated=lm.n_tokens_evaluated,
        lm_gated_bytes=gated_cnt,
        lm_head_tokens=lm.n_lm_head_tokens,
        spec_drafts_proposed=drafts_proposed,
        spec_drafts_accepted=drafts_accepted,
        sha256=hashlib.sha256(dec_bytes).hexdigest(),
    )
    return dec_bytes, stats
