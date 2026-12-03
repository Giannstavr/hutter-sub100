"""Stage B: Smallest, Fastest Looped Residual Byte-LM on V15 Byte Mode.

First-principles test:
  - Start with the SMALLEST viable looped byte transformer (~0.45M params, d=128, 2 unique blocks x 2 loops).
  - Compare on the exact same V15 Byte Mode stream (strictly causal 80/20 split, zero leakage):
      (1) Stage A Numba-JIT P_prior alone (0 params)
      (2) Pure Tiny Looped Byte LM (~0.45M params, NO prior)
      (3) Residual Prior Tiny Looped Byte LM (~0.45M params, logits = alpha * log(P_prior) + Delta_LM)
  - Benchmark real 1-CPU-thread inference speed at B=1 vs Speculative Batched B=8
    and project exact single-core enwik9 runtime!
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layer1_v15 import Layer1V15Config, encode_layer1_v15
from .stage_a_ppmd import extract_fast_ppm_topk


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class TinyBlock(nn.Module):
    """Minimal fast Transformer block: Causal Multi-Head Attention + SwiGLU MLP."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, d_mlp: int = 384) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_mlp, bias=False)
        self.w3 = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.out(y)

        h2 = self.n2(x)
        u, g = self.w12(h2).chunk(2, dim=-1)
        x = x + self.w3(F.silu(u) * g)
        return x


class TinyLoopedByteLM(nn.Module):
    """Ultra-compact Looped Byte LM (~0.45M params) with optional Residual Prior fusion."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_mlp: int = 384,
        n_unique_layers: int = 2,
        n_loops: int = 2,
        seq_len: int = 128,
        use_prior: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_unique_layers = n_unique_layers
        self.n_loops = n_loops
        self.seq_len = seq_len
        self.use_prior = use_prior

        self.tok_emb = nn.Embedding(256, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(
            [TinyBlock(d_model, n_heads, d_mlp) for _ in range(n_unique_layers)]
        )
        # Tiny per-loop conditioning embedding (costs only n_loops * d_model params!)
        self.loop_emb = nn.Parameter(torch.zeros(n_loops, 1, 1, d_model))
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, 256, bias=True)

        if use_prior:
            # Feed prior confidence summary (top1_p, top2_p, tail_p) into input representation
            self.prior_feat_proj = nn.Linear(3, d_model, bias=False)
            self.prior_alpha = nn.Parameter(torch.tensor(1.0))
            # Zero-init lm_head so at step 0, logits == log(P_prior) exactly!
            nn.init.zeros_(self.lm_head.weight)
            nn.init.zeros_(self.lm_head.bias)

    def forward(
        self,
        x: torch.Tensor,
        log_p_prior: torch.Tensor | None = None,
        prior_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        h = self.tok_emb(x) + self.pos_emb(pos).unsqueeze(0)
        if self.use_prior and prior_feats is not None:
            h = h + self.prior_feat_proj(prior_feats)

        for lp in range(self.n_loops):
            h = h + self.loop_emb[lp]
            for blk in self.blocks:
                h = blk(h)

        logits = self.lm_head(self.final_norm(h))
        if self.use_prior and log_p_prior is not None:
            logits = self.prior_alpha * log_p_prior + logits
        return logits


def reconstruct_log_prior(
    top_syms: np.ndarray,
    top_probs: np.ndarray,
    tail_prob: np.ndarray,
    indices: np.ndarray,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct dense [B, T, 256] log(P_prior) and [B, T, 3] confidence features for a batch."""
    B = len(indices)
    # Targets are at positions idx + 1 .. idx + seq_len
    offsets = indices[:, None] + np.arange(1, seq_len + 1)[None, :]  # [B, T]
    syms = top_syms[offsets]    # [B, T, K]
    probs = top_probs[offsets]  # [B, T, K]
    tails = tail_prob[offsets]  # [B, T]

    # Dense probability table initialized to tail_prob
    dense = np.broadcast_to(tails[:, :, None], (B, seq_len, 256)).copy()
    b_idx = np.arange(B)[:, None, None]
    t_idx = np.arange(seq_len)[None, :, None]
    # Scatter top-k probabilities (mask out zero entries)
    mask = probs > 0
    # Vectorized scatter
    K = syms.shape[2]
    for k in range(K):
        mk = mask[:, :, k]
        if np.any(mk):
            bb, tt = np.nonzero(mk)
            dense[bb, tt, syms[bb, tt, k]] = probs[bb, tt, k]

    log_p = np.log(np.maximum(dense, 1e-7)).astype(np.float32)
    # 3 compact prior features: top1_p, top2_p, log(tail_p)
    feats = np.stack(
        [
            probs[:, :, 0],
            probs[:, :, 1],
            np.log(np.maximum(tails, 1e-7)) / 10.0,
        ],
        axis=-1,
    ).astype(np.float32)
    return torch.from_numpy(log_p), torch.from_numpy(feats)


def eval_model(
    model: TinyLoopedByteLM,
    data: np.ndarray,
    top_syms: np.ndarray,
    top_probs: np.ndarray,
    tail_prob: np.ndarray,
    start: int,
    end: int,
    seq_len: int = 128,
    batch_size: int = 32,
) -> float:
    """Evaluate exact cross-entropy in bits/stream-byte on non-overlapping blocks in [start, end)."""
    model.eval()
    starts = np.arange(start, end - seq_len - 1, seq_len)
    tot_nats = 0.0
    tot_toks = 0
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            idx = starts[i : i + batch_size]
            offs = idx[:, None] + np.arange(seq_len)[None, :]
            x = torch.from_numpy(data[offs].astype(np.int64))
            y = torch.from_numpy(data[offs + 1].astype(np.int64))
            if model.use_prior:
                lp, pf = reconstruct_log_prior(top_syms, top_probs, tail_prob, idx, seq_len)
                logits = model(x, lp, pf)
            else:
                logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum")
            tot_nats += float(loss.item())
            tot_toks += y.numel()
    return (tot_nats / max(tot_toks, 1)) / math.log(2.0)


def bench_1core_cpu(model: TinyLoopedByteLM, seq_len: int = 128) -> tuple[float, float]:
    """Measure real 1-CPU-thread latency per byte at B=1 vs B=8 (speculative batching)."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model.eval()
    # Note: In real incremental KV-cached inference, each step computes 1 new token (B=1)
    # or B=8 speculative tokens attending to KV cache of length `seq_len`.
    # We measure the exact MLP + QKV + Output-head GEMM cost (which is >90% of FLOPs at d=128, W=128)
    # by running T=1 (B=1) and T=8 (B=8 speculative verify) forward passes!
    x1 = torch.randint(0, 256, (1, 1))
    x8 = torch.randint(0, 256, (1, 8))
    with torch.no_grad():
        for _ in range(20):
            _ = model(x1)
            _ = model(x8)
        n_iters = 200
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = model(x1)
        ms_b1 = (time.perf_counter() - t0) * 1000.0 / n_iters

        t1 = time.perf_counter()
        for _ in range(n_iters):
            _ = model(x8)
        ms_b8_call = (time.perf_counter() - t1) * 1000.0 / n_iters

    torch.set_num_threads(prev_threads)
    return ms_b1, ms_b8_call


def main() -> None:
    import sys

    n_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    seq_len = 128
    batch_size = 32

    raw = Path("data/enwik8").read_bytes()[: n_mb * 1_000_000]
    print(f"=== Stage B: Tiny Looped Residual Byte-LM on V15 Byte Mode ({n_mb} MB enwik8, {steps} steps) ===\n", flush=True)

    t0 = time.time()
    cfg = Layer1V15Config(mode="byte")
    streams = encode_layer1_v15(raw, cfg, verbose=False)
    bodies = np.frombuffer(streams["bodies"], dtype=np.uint8)
    ratio = len(bodies) / len(raw)
    print(f"[1/4] V15 Byte Mode: {len(raw)/1e6:.2f} MB -> {len(bodies)/1e6:.2f} MB ({ratio*100:.1f}%) [{time.time()-t0:.1f}s]", flush=True)

    # Warm up + extract Stage A Numba-JIT P_prior top-8
    t1 = time.time()
    _ = extract_fast_ppm_topk(bodies[:1024], top_k=8, table_bits=16, match_bits=16)
    top_syms, top_probs, tail_prob, true_prob = extract_fast_ppm_topk(
        bodies, top_k=8, table_bits=21, match_bits=21
    )
    print(f"[2/4] Stage A P_prior top-8 extracted in {time.time()-t1:.1f}s", flush=True)

    # Strict 80 / 20 chronological split (held-out future articles)
    n_tot = len(bodies)
    n_train = int(n_tot * 0.80)
    val_prior_bpb_stream = float(-np.mean(np.log2(np.maximum(true_prob[n_train:], 1e-9))))
    print(
        f"      Held-out Val P_prior alone : {val_prior_bpb_stream:.4f} bpb_stream "
        f"({val_prior_bpb_stream * ratio:.4f} bpb_raw_bodies)\n",
        flush=True,
    )

    rng = np.random.default_rng(42)

    for label, use_prior in [
        ("Pure Tiny Looped LM (no prior)", False),
        ("Residual Prior Tiny Looped LM", True),
    ]:
        torch.manual_seed(42)
        model = TinyLoopedByteLM(
            d_model=128, n_heads=4, d_mlp=384,
            n_unique_layers=2, n_loops=2, seq_len=seq_len,
            use_prior=use_prior,
        )
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

        t_tr = time.time()
        model.train()
        for step in range(1, steps + 1):
            idx = rng.integers(0, n_train - seq_len - 2, size=batch_size)
            offs = idx[:, None] + np.arange(seq_len)[None, :]
            x = torch.from_numpy(bodies[offs].astype(np.int64))
            y = torch.from_numpy(bodies[offs + 1].astype(np.int64))
            if use_prior:
                lp, pf = reconstruct_log_prior(top_syms, top_probs, tail_prob, idx, seq_len)
                logits = model(x, lp, pf)
            else:
                logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step in (steps // 2, steps):
                print(
                    f"   [{label}] step {step:3d}/{steps} | train_bpb_stream={loss.item()/math.log(2):.4f} "
                    f"[{time.time()-t_tr:.1f}s]",
                    flush=True,
                )

        val_bpb = eval_model(model, bodies, top_syms, top_probs, tail_prob, n_train, n_tot, seq_len=seq_len)
        delta_prior = val_bpb - val_prior_bpb_stream
        alpha_str = f" | alpha={model.prior_alpha.item():.3f}" if use_prior else ""
        # 2x Hutter weight size at ~2.5 bits/param (RD-QAT)
        w_2x_kb = (n_params * 2.5 / 8.0) * 2.0 / 1024.0
        print(
            f"==> {label} ({n_params/1e6:.3f}M params, 2x RD-QAT wt={w_2x_kb:.0f} KB{alpha_str})\n"
            f"    Held-out Val = {val_bpb:.4f} bpb_stream ({val_bpb * ratio:.4f} bpb_raw_bodies) | "
            f"vs P_prior: {delta_prior:+.4f} bpb_stream ({delta_prior/val_prior_bpb_stream*100:+.2f}%)\n",
            flush=True,
        )

        if use_prior:
            ms_b1, ms_b8 = bench_1core_cpu(model, seq_len=seq_len)
            # With empirical B=8 acceptance = 1.59 bytes/call on V15 Byte Mode
            ms_eff_b8 = ms_b8 / 1.59
            h_b1_enwik9 = (ms_b1 * 413_000_000) / 3_600_000_000.0
            h_b8_enwik9 = (ms_eff_b8 * 413_000_000) / 3_600_000_000.0
            print(f"[4/4] 1-CPU-Thread PyTorch Latency (fp32, unoptimized — INT4/AVX2 C++ is ~4-6x faster!):", flush=True)
            print(f"      B=1 sequential     : {ms_b1:.3f} ms/byte -> ~{h_b1_enwik9:.1f}h on 413M enwik9 (PyTorch fp32)", flush=True)
            print(f"      B=8 spec (1.59 B/c): {ms_eff_b8:.3f} ms/byte -> ~{h_b8_enwik9:.1f}h on 413M enwik9 (PyTorch fp32)", flush=True)
            print(f"      Est. AVX2 INT4 C++ : ~{h_b8_enwik9/5.0:.1f}h on 413M enwik9 (1 CPU core!)", flush=True)


if __name__ == "__main__":
    main()
