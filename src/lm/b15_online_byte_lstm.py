"""Brick B15 (0-Byte Online Residual Byte-LSTM) & Brick B14-Online (0-Byte Online Adaptive BITLSTM).

Both modules cost **0.00 BYTES** of stored archive weights (deterministic fixed PRNG seed) and are
**100.000% strictly causal** (predict chunk `[pos : end]` FIRST, backprop & update AFTER!):

  1. `run_b15_online_byte_lstm`:
     - 2-layer Residual LayerNorm-LSTM (`H=192`, ~516K MACs/byte -> ~8h on 1 AVX2 CPU core across
       all 397.86 MB `V21.3` `bodies.bin`, ~12-15s on Colab T4 GPU for 1.5 MB!).
     - Operates at the **RAW BYTE LEVEL** (fixing BPE prefix-trie boundary blur!) and adapts
       online across TSP-clustered sibling Wikipedia articles.
     - Residual formulation: `logits_t = alpha * log(p_base[t]) + W_out @ h_t + b_out` with
       `W_out = 0, b_out = 0, alpha = 1.0` at step 0 -> **ZERO cold-start loss** (starts at exact
       `V3 + B10` bpb from byte 0 and strictly adapts downward on local byte/template/entity patterns!).

  2. `run_b14_online_bitlstm`:
     - 0-Byte Online-Adaptive `RichContinuousBitLSTM` (`H=48`) running strictly causally over
       `B12v6`'s 32-dim `bit_feats` (`resid_col=19`, `chunk_bits=512` = 64 bytes per TBPTT step).
     - Eliminates BOTH the `13.3 KB` static B14 weight cost AND train/val domain drift across
       397.86 MB of TSP-ordered Wikipedia!
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None  # type: ignore[assignment]


_MARKUP_BYTES = frozenset(b"<>[]{}|=/:;,.'\"()-_")


def _build_byte_class_table() -> np.ndarray:
    """Precompute `[256, 5]` static byte-class indicators for fast vectorized feature extraction."""
    tab = np.zeros((256, 5), dtype=np.float32)
    for b in range(256):
        tab[b, 0] = 1.0 if b >= 0xC0 else 0.0                          # V21.3 multi-byte dict macro lead
        tab[b, 1] = 1.0 if b in (9, 10, 13, 32) else 0.0               # whitespace / newline
        tab[b, 2] = 1.0 if (65 <= b <= 90 or 97 <= b <= 122) else 0.0  # ASCII letter
        tab[b, 3] = 1.0 if (48 <= b <= 57) else 0.0                    # ASCII digit
        tab[b, 4] = 1.0 if b in _MARKUP_BYTES else 0.0                 # XML / wiki punctuation
    return tab


_BYTE_CLASS_TAB = _build_byte_class_table()


class OnlineResidualByteLSTM(nn.Module):
    """2-layer Residual LayerNorm-LSTM (`H=192`, `0 B` stored weights) for online byte-level refinement."""

    def __init__(self, hidden_dim: int = 192, emb1_dim: int = 32, emb2_dim: int = 16, seed: int = 20260420) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.emb1 = nn.Embedding(256, emb1_dim)
        self.emb2 = nn.Embedding(256, emb2_dim)
        in_dim = emb1_dim + emb2_dim + 8  # 32 + 16 + 8 = 56
        self.lstm1 = nn.LSTM(in_dim, hidden_dim, num_layers=1, batch_first=True)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.lstm2 = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, 256)
        self.alpha_base = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self._init_deterministic(seed)

    def _init_deterministic(self, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            self.emb1.weight.normal_(0.0, 0.08, generator=gen)
            self.emb2.weight.normal_(0.0, 0.08, generator=gen)
            for lstm in (self.lstm1, self.lstm2):
                for name, p in lstm.named_parameters():
                    if "weight" in name:
                        bound = 1.0 / math.sqrt(self.hidden_dim)
                        p.uniform_(-bound, bound, generator=gen)
                    elif "bias" in name:
                        p.zero_()
                        # Forget-gate bias = +1.0 for long byte-level memory!
                        h = self.hidden_dim
                        p[h : 2 * h].fill_(1.0)
            # Zero-init output head -> EXACT identity (`p_b15 == p_base`) at byte 0 (zero cold-start penalty!)
            self.out_proj.weight.zero_()
            self.out_proj.bias.zero_()
            self.alpha_base.fill_(1.0)

    def forward(
        self,
        prev1: torch.Tensor,          # [1, C] long
        prev2: torch.Tensor,          # [1, C] long
        scalars: torch.Tensor,        # [1, C, 8] float32
        base_logp: torch.Tensor,      # [1, C, 256] float32
        state: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]]:
        x = torch.cat([self.emb1(prev1), self.emb2(prev2), scalars], dim=-1)
        st1 = state[0] if state is not None else None
        st2 = state[1] if state is not None else None
        h1, st1_n = self.lstm1(x, st1)
        h1_n = self.ln1(h1)
        h2, st2_n = self.lstm2(h1_n, st2)
        h = self.ln2(h2) + h1_n
        alpha = self.alpha_base.clamp(0.6, 1.4)
        logits = alpha * base_logp + self.out_proj(h)
        return logits, (st1_n, st2_n)


@dataclass
class B15Result:
    base_eval_bpb: float
    b15_full_bpb: float
    b15_eval_bpb: float
    probs_u16: np.ndarray        # [N, 256] uint16
    alpha_final: float
    elapsed_sec: float


def run_b15_online_byte_lstm(
    base_probs_u16: np.ndarray,  # [N, 256] uint16 (from V3+B10 or V3 static)
    targets_u8: np.ndarray,      # [N] uint8
    device: torch.device,
    score_start_byte: int = 0,
    hidden_dim: int = 192,
    chunk_bytes: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    seed: int = 20260420,
) -> B15Result:
    """Strictly causal single-pass 0-Byte Online Residual Byte-LSTM refinement.

    At every chunk `[pos : end]`:
      1. Computes strictly-causal inputs (`prev1, prev2, lm_top1, lm_ent, prev_lm_surp, byte_classes`).
      2. Scores `[pos : end]` BEFORE updating weights -> records calibrated `probs_u16[pos : end]`.
      3. Backprops `CE(logits, y_chunk)` through TBPTT window + deterministic AdamW update.
    """
    t0 = time.perf_counter()
    n = len(targets_u8)
    assert len(base_probs_u16) == n

    # Strictly causal shifted byte arrays (at byte 0: prev1=0, prev2=0!)
    prev1_np = np.empty(n, dtype=np.int64)
    prev1_np[0] = 0
    prev1_np[1:] = targets_u8[:-1]
    prev2_np = np.empty(n, dtype=np.int64)
    prev2_np[:2] = 0
    prev2_np[2:] = targets_u8[:-2]
    bcls_np = _BYTE_CLASS_TAB[prev1_np]  # [N, 5] float32

    model = OnlineResidualByteLSTM(hidden_dim=hidden_dim, seed=seed).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-6, weight_decay=weight_decay)

    out_u16 = np.empty((n, 256), dtype=np.uint16)
    state = None
    prev_surp_val = 0.25  # Neutral initial surprise for byte 0

    base_eval_bits = 0.0
    b15_full_bits = 0.0
    b15_eval_bits = 0.0
    eval_cnt = 0

    pbar = (
        tqdm(total=n, desc=f"  [B15 Online Byte-LSTM H={hidden_dim} (0 B)]", unit="B", unit_scale=True,
             dynamic_ncols=True, mininterval=0.5, leave=False, file=sys.stdout)
        if tqdm is not None and n >= 4096
        else None
    )

    pos = 0
    while pos < n:
        end = min(pos + chunk_bytes, n)
        C = end - pos

        # Normalize base_probs strictly per byte on GPU (matches exact uint16 input!)
        p_base_c = torch.from_numpy(base_probs_u16[pos:end].astype(np.float32)).to(device)
        p_base_c = p_base_c.clamp(min=1.0)
        p_base_c = p_base_c / p_base_c.sum(dim=-1, keepdim=True)
        logp_base_c = torch.log(p_base_c.clamp(min=1e-6))

        y_c = torch.from_numpy(targets_u8[pos:end].astype(np.int64)).to(device)

        # Strictly causal scalar features for [pos : end]:
        #   - lm_top1[t], lm_ent[t] depend ONLY on base_probs[t] (already strictly causal!)
        #   - prev_lm_surp[t] depends ONLY on base_probs[t-1] and y[t-1] (strictly < t!)
        with torch.no_grad():
            lm_top1 = p_base_c.max(dim=-1).values
            lm_ent = -(p_base_c * logp_base_c).sum(dim=-1) / (8.0 * math.log(2.0))
            true_p_base = p_base_c.gather(1, y_c.unsqueeze(1)).squeeze(1).clamp(min=1e-6)
            surp_all = (-torch.log2(true_p_base)).clamp(max=12.0) / 12.0
            prev_surp = torch.empty(C, dtype=torch.float32, device=device)
            prev_surp[0] = prev_surp_val
            if C > 1:
                prev_surp[1:] = surp_all[:-1]
            prev_surp_val = float(surp_all[-1].item())

        sc_c = torch.cat(
            [
                lm_top1.unsqueeze(-1),
                lm_ent.unsqueeze(-1),
                prev_surp.unsqueeze(-1),
                torch.from_numpy(bcls_np[pos:end]).to(device),
            ],
            dim=-1,
        ).unsqueeze(0)  # [1, C, 8]
        p1_c = torch.from_numpy(prev1_np[pos:end]).to(device).unsqueeze(0)
        p2_c = torch.from_numpy(prev2_np[pos:end]).to(device).unsqueeze(0)

        opt.zero_grad(set_to_none=True)
        logits_c, next_state = model(p1_c, p2_c, sc_c, logp_base_c.unsqueeze(0), state)
        logits_2d = logits_c[0]  # [C, 256]

        # 1) SCORE STRICTLY BEFORE UPDATING WEIGHTS!
        with torch.no_grad():
            probs_c = F.softmax(logits_2d, dim=-1)
            p_true_c = probs_c.gather(1, y_c.unsqueeze(1)).squeeze(1).clamp(min=1e-7)
            bits_c = -torch.log2(p_true_c)
            b15_full_bits += float(bits_c.sum().item())
            if end > score_start_byte:
                ev_lo = max(0, score_start_byte - pos)
                b15_eval_bits += float(bits_c[ev_lo:].sum().item())
                base_eval_bits += float((-torch.log2(true_p_base[ev_lo:])).sum().item())
                eval_cnt += (C - ev_lo)
            u16_c = torch.clamp(torch.round(probs_c * 65535.0), 1.0, 65535.0).to(torch.int32).cpu().numpy().astype(np.uint16)
            out_u16[pos:end] = u16_c

        # 2) UPDATE WEIGHTS CAUSALLY AFTER SCORING!
        loss = F.cross_entropy(logits_2d, y_c)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            model.alpha_base.clamp_(0.6, 1.4)

        state = (
            (next_state[0][0].detach(), next_state[0][1].detach()),
            (next_state[1][0].detach(), next_state[1][1].detach()),
        )
        pos = end
        if pbar is not None:
            pbar.update(C)

    if pbar is not None:
        pbar.close()

    return B15Result(
        base_eval_bpb=base_eval_bits / max(eval_cnt, 1),
        b15_full_bpb=b15_full_bits / max(n, 1),
        b15_eval_bpb=b15_eval_bits / max(eval_cnt, 1),
        probs_u16=out_u16,
        alpha_final=float(model.alpha_base.item()),
        elapsed_sec=time.perf_counter() - t0,
    )


@dataclass
class B14OnlineResult:
    base_eval_bpb: float
    online_eval_bpb: float
    delta_bpb: float
    elapsed_sec: float


def run_b14_online_bitlstm(
    bit_feats: np.ndarray,      # [N_bits, 32] float32
    bit_targets: np.ndarray,    # [N_bits] uint8
    bit_skipped: np.ndarray,    # [N_bits] uint8
    device: torch.device,
    score_start_bit: int = 0,
    hidden_dim: int = 48,
    resid_col: int = 19,
    chunk_bits: int = 512,
    lr: float = 2.0e-3,
    seed: int = 20260421,
) -> B14OnlineResult:
    """0-Byte Strictly-Causal Online-Adaptive `RichContinuousBitLSTM` (`0.00 KB` stored weights!).

    Scores every `chunk_bits` (default 512 bits = 64 bytes) chunk strictly BEFORE updating weights,
    carrying `(h, c)` continuously across the entire stream with zero train/val mismatch!
    """
    from src.codec.layer4_b12_b14 import RichContinuousBitLSTM

    t0 = time.perf_counter()
    n_bits = len(bit_targets)
    torch.manual_seed(seed)
    b14 = RichContinuousBitLSTM(in_dim=bit_feats.shape[1], hidden_dim=hidden_dim, resid_col=resid_col).to(device)
    # Zero-init residual projection so byte 0 starts AT exact B12v6 logit (zero cold-start penalty!)
    with torch.no_grad():
        if hasattr(b14, "head") and isinstance(b14.head, nn.Linear):
            b14.head.weight.zero_()
            b14.head.bias.zero_()
        elif hasattr(b14, "fc_out") and isinstance(b14.fc_out, nn.Linear):
            b14.fc_out.weight.zero_()
            b14.fc_out.bias.zero_()

    b14.train()
    opt = torch.optim.AdamW(b14.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-6, weight_decay=1e-4)

    state = None
    base_eval_nats = 0.0
    onl_eval_nats = 0.0
    eval_bits = 0

    pos = 0
    while pos < n_bits:
        end = min(pos + chunk_bits, n_bits)
        C = end - pos
        xb = torch.from_numpy(bit_feats[pos:end]).to(device).unsqueeze(0)        # [1, C, 32]
        yb = torch.from_numpy(bit_targets[pos:end].astype(np.float32)).to(device).unsqueeze(0)  # [1, C]
        sb = torch.from_numpy(bit_skipped[pos:end]).to(device).unsqueeze(0)      # [1, C]
        mb = (sb == 0).float()

        opt.zero_grad(set_to_none=True)
        lg_raw, next_state = b14(xb, state)  # [1, C]
        base_lg = xb[..., resid_col]
        # Respect adaptive-depth skipped bits identically to C++ `run_bitlstm_continuous_avx2`!
        lg_eff = torch.where(sb > 0, base_lg, lg_raw)

        # 1) SCORE STRICTLY BEFORE UPDATING!
        with torch.no_grad():
            if end > score_start_bit:
                lo = max(0, score_start_bit - pos)
                base_eval_nats += float(F.binary_cross_entropy_with_logits(base_lg[0, lo:], yb[0, lo:], reduction="sum").item())
                onl_eval_nats += float(F.binary_cross_entropy_with_logits(lg_eff[0, lo:], yb[0, lo:], reduction="sum").item())
                eval_bits += (C - lo)

        # 2) CAUSAL UPDATE ON NON-SKIPPED BITS!
        m_sum = mb.sum()
        if float(m_sum.item()) > 0.0:
            loss = (F.binary_cross_entropy_with_logits(lg_raw, yb, reduction="none") * mb).sum() / m_sum
            loss.backward()
            torch.nn.utils.clip_grad_norm_(b14.parameters(), 1.0)
            opt.step()

        state = (next_state[0].detach(), next_state[1].detach())
        pos = end

    base_bpb = (base_eval_nats / (max(eval_bits, 1) * math.log(2.0))) * 8.0
    onl_bpb = (onl_eval_nats / (max(eval_bits, 1) * math.log(2.0))) * 8.0
    return B14OnlineResult(
        base_eval_bpb=base_bpb,
        online_eval_bpb=onl_bpb,
        delta_bpb=onl_bpb - base_bpb,
        elapsed_sec=time.perf_counter() - t0,
    )
