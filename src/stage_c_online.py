"""Stage C: Upgraded Prior v2 + 0.51M Residual LM + 0-Byte Online Adaptation (TinySEMCACHE + Fast-Weight Head).

Measures EVERY zero-weight lever on the exact same 5 MB enwik8 (V15 Byte Mode, 80/20 causal split):
  1. Stage A Prior v2 (PPM-D + Exact Exclusion + Word Context + Dual Match) vs Prior v1
  2. Stage B 0.509M Looped Residual LM on Prior v2 (311 KB at 2x RD-QAT)
  3. Stage C1: + 0-Byte TinySEMCACHE (16k rolling L2-norm hidden-state similarity cache)
  4. Stage C2: + 0-Byte Online Fast-Weight Head (causal RMSProp residual linear head W_fast)
  5. Stage C3: + BOTH Stacked (TinySEMCACHE + Online Fast-Weight Head)

Zero leakage: every online update happens strictly AFTER scoring each causal micro-chunk.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .layer1_v15 import Layer1V15Config, encode_layer1_v15
from .stage_a_ppmd import extract_fast_ppm_topk_v2
from .stage_b_tiny_lm import TinyLoopedByteLM, reconstruct_log_prior


def forward_with_hidden(
    model: TinyLoopedByteLM,
    x: torch.Tensor,
    log_p_prior: torch.Tensor,
    prior_feats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run TinyLoopedByteLM and return (logits [B,T,256], final_hidden [B,T,d])."""
    B, T = x.shape
    pos = torch.arange(T, device=x.device)
    h = model.tok_emb(x) + model.pos_emb(pos).unsqueeze(0)
    if model.use_prior and prior_feats is not None:
        h = h + model.prior_feat_proj(prior_feats)
    for lp in range(model.n_loops):
        h = h + model.loop_emb[lp]
        for blk in model.blocks:
            h = blk(h)
    h_norm = model.final_norm(h)
    logits = model.lm_head(h_norm)
    if model.use_prior and log_p_prior is not None:
        logits = model.prior_alpha * log_p_prior + logits
    return logits, h_norm


def extract_eval_states(
    model: TinyLoopedByteLM,
    data: np.ndarray,
    top_syms: np.ndarray,
    top_probs: np.ndarray,
    tail_prob: np.ndarray,
    start: int,
    end: int,
    seq_len: int = 128,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect (logits [N,256], hidden [N,d], targets [N]) strictly causally across held-out [start, end)."""
    model.eval()
    starts = np.arange(start, end - seq_len - 1, seq_len)
    all_logits: list[torch.Tensor] = []
    all_h: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            idx = starts[i : i + batch_size]
            offs = idx[:, None] + np.arange(seq_len)[None, :]
            x = torch.from_numpy(data[offs].astype(np.int64))
            y = torch.from_numpy(data[offs + 1].astype(np.int64))
            lp, pf = reconstruct_log_prior(top_syms, top_probs, tail_prob, idx, seq_len)
            logits, h_norm = forward_with_hidden(model, x, lp, pf)
            all_logits.append(logits.reshape(-1, 256))
            all_h.append(h_norm.reshape(-1, h_norm.shape[-1]))
            all_y.append(y.reshape(-1))
    return torch.cat(all_logits, dim=0), torch.cat(all_h, dim=0), torch.cat(all_y, dim=0)


def eval_stage_c_causal(
    base_logits: torch.Tensor,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    use_cache: bool = False,
    use_fast_weights: bool = False,
    cache_size: int = 16384,
    top_k: int = 32,
    tau: float = 0.08,
    max_lambda: float = 0.35,
    sim_thresh: float = 0.45,
    fw_lr: float = 0.0015,
    fw_decay: float = 0.999,
    chunk_size: int = 64,
) -> tuple[float, float]:
    """Strictly causal online evaluation of TinySEMCACHE and/or Online Fast-Weight Head.

    Every chunk of `chunk_size` bytes is SCORED first, then used to update the cache / fast weights.
    Zero lookahead, zero leakage, 0 bytes of stored weights!
    """
    N, d = hidden.shape
    h_norm = F.normalize(hidden, dim=-1)

    # Ring buffer for TinySEMCACHE
    ring_k = torch.zeros(cache_size, d, dtype=torch.float32)
    ring_v = torch.zeros(cache_size, dtype=torch.long)
    ring_filled = 0
    ring_ptr = 0

    # Online Fast-Weight Head: W_fast [d, 256], b_fast [256] + RMSProp accumulator
    W_fast = torch.zeros(d, 256, dtype=torch.float32)
    b_fast = torch.zeros(256, dtype=torch.float32)
    v_W = torch.full((d, 256), 1e-4, dtype=torch.float32)
    v_b = torch.full((256,), 1e-4, dtype=torch.float32)

    tot_nats = 0.0
    t0 = time.time()

    with torch.no_grad():
        for pos in range(0, N, chunk_size):
            end = min(pos + chunk_size, N)
            C = end - pos
            hc = hidden[pos:end]         # [C, d]
            hnc = h_norm[pos:end]        # [C, d]
            yc = targets[pos:end]        # [C]
            logits = base_logits[pos:end].clone()

            # 1. Apply Online Fast-Weight Head (strictly causal: uses W_fast from BEFORE this chunk)
            if use_fast_weights:
                logits = logits + hc @ W_fast + b_fast

            probs = F.softmax(logits, dim=-1)

            # 2. Apply TinySEMCACHE (strictly causal: queries only states stored BEFORE this chunk)
            if use_cache and ring_filled >= top_k:
                keys = ring_k[:ring_filled]   # [M, d]
                vals = ring_v[:ring_filled]   # [M]
                sims = hnc @ keys.T           # [C, M]
                top_s, top_idx = torch.topk(sims, k=top_k, dim=-1)  # [C, K]
                top_y = vals[top_idx]         # [C, K]
                w = F.softmax(top_s / tau, dim=-1)  # [C, K]

                # Scatter weighted neighbor probabilities into [C, 256]
                p_cache = torch.zeros(C, 256, dtype=torch.float32)
                p_cache.scatter_add_(1, top_y, w)

                # Similarity-gated interpolation lambda_t in [0, max_lambda]
                max_sim = top_s[:, 0:1]       # [C, 1]
                gate = torch.clamp((max_sim - sim_thresh) / (1.0 - sim_thresh), 0.0, 1.0)
                lam = max_lambda * gate
                probs = (1.0 - lam) * probs + lam * p_cache

            # Score exact NLL on this chunk
            p_true = probs[torch.arange(C), yc].clamp(min=1e-9)
            tot_nats += float(-torch.log(p_true).sum().item())

            # 3. Causal Update: Fast-Weight Head (exact cross-entropy gradient on logits)
            if use_fast_weights:
                # Recompute softmax of (base + fast) for exact CE gradient wrt fast weights
                p_fw = F.softmax(logits, dim=-1)
                grad_logits = p_fw
                grad_logits[torch.arange(C), yc] -= 1.0
                grad_logits /= C  # mean gradient over micro-chunk

                g_W = hc.T @ grad_logits      # [d, 256]
                g_b = grad_logits.sum(dim=0)  # [256]

                v_W.mul_(0.95).addcmul_(g_W, g_W, value=0.05)
                v_b.mul_(0.95).addcmul_(g_b, g_b, value=0.05)

                W_fast.mul_(fw_decay).sub_(fw_lr * g_W / (v_W.sqrt() + 1e-4))
                b_fast.mul_(fw_decay).sub_(fw_lr * g_b / (v_b.sqrt() + 1e-4))

            # 4. Causal Update: TinySEMCACHE ring buffer
            if use_cache:
                if ring_ptr + C <= cache_size:
                    ring_k[ring_ptr : ring_ptr + C] = hnc
                    ring_v[ring_ptr : ring_ptr + C] = yc
                    ring_ptr = (ring_ptr + C) % cache_size
                else:
                    first = cache_size - ring_ptr
                    ring_k[ring_ptr:] = hnc[:first]
                    ring_v[ring_ptr:] = yc[:first]
                    rem = C - first
                    ring_k[:rem] = hnc[first:]
                    ring_v[:rem] = yc[first:]
                    ring_ptr = rem
                ring_filled = min(cache_size, ring_filled + C)

    bpb = (tot_nats / N) / math.log(2.0)
    return bpb, time.time() - t0


def main() -> None:
    import sys

    n_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 250
    seq_len = 128
    batch_size = 32

    raw = Path("data/enwik8").read_bytes()[: n_mb * 1_000_000]
    print(f"=== Stage A v2 + Stage B (0.51M) + Stage C (0-Byte Online) on {n_mb} MB enwik8 ===\n", flush=True)

    t0 = time.time()
    cfg = Layer1V15Config(mode="byte")
    streams = encode_layer1_v15(raw, cfg, verbose=False)
    bodies = np.frombuffer(streams["bodies"], dtype=np.uint8)
    ratio = len(bodies) / len(raw)
    n_tot = len(bodies)
    n_train = int(n_tot * 0.80)
    print(f"[1/4] V15 Byte Mode: {len(raw)/1e6:.2f} MB -> {n_tot/1e6:.2f} MB ({ratio*100:.1f}%) [{time.time()-t0:.1f}s]", flush=True)

    # Stage A v2 Prior (PPM-D + Exclusion + Word Context + Dual Match)
    t1 = time.time()
    _ = extract_fast_ppm_topk_v2(bodies[:1024], top_k=8, table_bits=16, match_bits=16)
    t1 = time.time()
    top_syms, top_probs, tail_prob, true_prob = extract_fast_ppm_topk_v2(
        bodies, top_k=8, table_bits=22, match_bits=22
    )
    t_p2 = time.time() - t1
    val_prior_v2 = float(-np.mean(np.log2(np.maximum(true_prob[n_train:], 1e-9))))
    print(
        f"[2/4] Stage A Prior v2 extracted in {t_p2:.1f}s ({n_tot/t_p2/1e6:.2f} MB/s)\n"
        f"      Held-out Val Prior v2 : {val_prior_v2:.4f} bpb_stream ({val_prior_v2*ratio:.4f} bpb_raw_bodies) "
        f"[vs Prior v1: 4.4722 -> {val_prior_v2 - 4.4722:+.4f} bpb_stream!]\n",
        flush=True,
    )

    # Train exact 0.509M Residual Prior Tiny Looped LM on Prior v2
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = TinyLoopedByteLM(
        d_model=128, n_heads=4, d_mlp=384,
        n_unique_layers=2, n_loops=2, seq_len=seq_len,
        use_prior=True,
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
        lp, pf = reconstruct_log_prior(top_syms, top_probs, tail_prob, idx, seq_len)
        logits = model(x, lp, pf)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (steps // 2, steps):
            print(
                f"   [Stage B 0.51M on Prior v2] step {step:3d}/{steps} | train={loss.item()/math.log(2):.4f} bpb_stream "
                f"[{time.time()-t_tr:.1f}s]",
                flush=True,
            )

    print(f"\n[3/4] Extracting held-out causal states ({n_tot - n_train:,} V15 bytes)...", flush=True)
    base_logits, hidden, targets = extract_eval_states(
        model, bodies, top_syms, top_probs, tail_prob, n_train, n_tot, seq_len=seq_len
    )

    print(f"[4/4] Running Stage C 0-Byte Online Adaptation Ablation (0 B extra weights!):\n", flush=True)
    results = []
    for name, uc, ufw in [
        ("Stage B Base (0.51M + Prior v2)", False, False),
        ("Stage C1 (+ 0-B TinySEMCACHE)", True, False),
        ("Stage C2 (+ 0-B Fast-Weight Head)", False, True),
        ("Stage C3 (+ BOTH Stacked!)", True, True),
    ]:
        bpb, sec = eval_stage_c_causal(
            base_logits, hidden, targets,
            use_cache=uc, use_fast_weights=ufw,
        )
        results.append((name, bpb, sec))
        base_bpb = results[0][1]
        delta = bpb - base_bpb
        print(
            f"  {name:<36} | {bpb:.4f} bpb_stream ({bpb*ratio:.4f} bpb_raw_bodies) | "
            f"vs Base: {delta:+.4f} ({delta/base_bpb*100:+.2f}%) | {sec:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
