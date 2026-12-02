"""E02 v2: 0-Byte Super-Online Test-Time Training (TTT) & Adaptive Neural Cache.

Upgrades toy E02 (-0.0094 nats/B) with two proven dynamic-evaluation mechanisms:
  1. RMSProp-Preconditioned Dynamic Evaluation (Krause et al., 2018) on the last
     2 layers + final_norm + lm_head (chunked every C=32 bytes, <15% CPU cost,
     0 bytes of binary weight penalty, strictly causal).
  2. Similarity-Gated 32k Continuous Neural Cache: blends cache probabilities
     proportionally to sigmoid((max_sim - sim_thresh) / 0.05) so novel tokens
     receive ~0% cache noise while repeated entities/phrases get strong boosts.
"""

from __future__ import annotations

import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import HutterByteLM, OnlineHeadAdapter, compute_causal_order1_prior


class AdaptiveNeuralCache:
    """Similarity-gated top-k neural cache (0-byte binary cost, strictly causal)."""

    def __init__(
        self,
        d_model: int,
        capacity: int = 32768,
        top_k: int = 64,
        temperature: float = 0.08,
        max_weight: float = 0.25,
        sim_threshold: float = 0.78,
    ) -> None:
        self.d_model = d_model
        self.capacity = capacity
        self.top_k = top_k
        self.temperature = temperature
        self.max_weight = max_weight
        self.sim_threshold = sim_threshold
        self.keys: torch.Tensor | None = None
        self.vals: torch.Tensor | None = None
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def predict_and_update_chunk(
        self,
        hiddens: torch.Tensor,
        logits: torch.Tensor,
        targets: torch.Tensor,
        vocab_size: int,
    ) -> float:
        """Strictly causal step-by-step gated cache evaluation over a chunk (T, D)."""
        device = logits.device
        if self.keys is None:
            self.keys = torch.zeros(self.capacity, self.d_model, device=device, dtype=torch.float32)
            self.vals = torch.zeros(self.capacity, dtype=torch.long, device=device)

        h_norms = F.normalize(hiddens.detach().float(), dim=-1)
        base_probs = F.softmax(logits.detach().float(), dim=-1).clamp(min=1e-9)
        t_len = h_norms.size(0)
        total_nll = 0.0

        for i in range(t_len):
            h = h_norms[i]
            bp = base_probs[i]
            tgt = int(targets[i].item())

            if self.filled > 0:
                k_valid = self.keys[: self.filled]
                v_valid = self.vals[: self.filled]
                sims = torch.matmul(k_valid, h)
                k_eff = min(self.top_k, self.filled)
                top_sims, top_idx = torch.topk(sims, k=k_eff)
                max_sim = float(top_sims[0].item())
                # Similarity-gated mixing weight: ~0 when no strong match exists
                gate = self.max_weight / (1.0 + math.exp(-(max_sim - self.sim_threshold) / 0.05))
                if gate > 1e-4:
                    attn = F.softmax(top_sims / self.temperature, dim=0)
                    cache_probs = torch.zeros(vocab_size, device=device, dtype=torch.float32)
                    cache_probs.scatter_add_(0, v_valid[top_idx], attn)
                    mixed = (1.0 - gate) * bp + gate * cache_probs
                else:
                    mixed = bp
            else:
                mixed = bp

            total_nll -= math.log(max(1e-9, float(mixed[tgt].item())))

            # Strictly causal update AFTER predicting target[i]
            self.keys[self.ptr] = h
            self.vals[self.ptr] = tgt
            self.ptr = (self.ptr + 1) % self.capacity
            self.filled = min(self.filled + 1, self.capacity)

        return total_nll


def _select_online_params(model: HutterByteLM) -> list[nn.Parameter]:
    """Select fast-to-adapt top layers (last 2 blocks + loop adapters + final_norm + lm_head)."""
    params: list[nn.Parameter] = []
    seen: set[int] = set()

    def _add_module(mod: nn.Module | None) -> None:
        if mod is None:
            return
        for p in mod.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)

    # Always adapt final norm & lm_head
    _add_module(model.final_norm)
    _add_module(model.lm_head)
    if model.patch_size > 1:
        _add_module(model.local_norm)
        _add_module(model.local_blocks)
    else:
        # Adapt last 2 unique blocks (or last 4 loop adapters + last 2 blocks)
        n_adapt = min(2, len(model.blocks))
        for blk in model.blocks[-n_adapt:]:
            _add_module(blk)
        if model.loop_adapters is not None:
            for ad in model.loop_adapters[-4:]:
                _add_module(ad)
    return params


def evaluate_dynamic_eval_ttt(
    model: HutterByteLM,
    eval_bytes: np.ndarray,
    device: torch.device,
    seq_len: int = 256,
    use_prior: bool = False,
    max_eval_bytes: int = 131_072,
    chunk_size: int = 32,
    lr: float = 1.5e-4,
    decay_to_base: float = 0.01,
    rms_beta: float = 0.99,
    rms_eps: float = 1e-4,
    cache_capacity: int = 32768,
    online_head_lr: float = 0.02,
) -> dict[str, float]:
    """Strictly causal RMSProp Dynamic Evaluation + OnlineHead + Similarity-Gated 32k Cache.

    Evaluates on a contiguous slice (default 128 KB) using a cloned copy of the
    model so the caller's trained weights are never mutated.
    """
    work_model = copy.deepcopy(model).to(device)
    work_model.eval()

    # Freeze all parameters except the fast online subset (last 2 blocks + head)
    for p in work_model.parameters():
        p.requires_grad_(False)
    online_params = _select_online_params(work_model)
    for p in online_params:
        p.requires_grad_(True)

    base_params = [p.detach().clone() for p in online_params]
    rms_v = [torch.full_like(p, 1e-4) for p in online_params]

    n = min(len(eval_bytes) - 1, max_eval_bytes)
    h_dim = work_model.cfg.d_local if work_model.cfg.patch_size > 1 else work_model.cfg.d_model
    cache_frozen = AdaptiveNeuralCache(d_model=h_dim, capacity=cache_capacity)
    cache_ttt = AdaptiveNeuralCache(d_model=h_dim, capacity=cache_capacity)
    cache_all3 = AdaptiveNeuralCache(d_model=h_dim, capacity=cache_capacity)
    head_adapter = OnlineHeadAdapter(
        d_model=h_dim,
        vocab_size=work_model.cfg.vocab_size,
        lr=online_head_lr,
        weight_decay=1e-3,
        device=device,
    )

    frozen_nll = 0.0
    frozen_cached_nll = 0.0
    ttt_nll = 0.0
    ttt_cached_nll = 0.0
    all3_nll = 0.0
    total_tokens = 0

    # First pass: frozen baseline (+ gated cache) on exact same sliding chunks
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            ctx_start = max(0, end - seq_len)
            x = torch.from_numpy(eval_bytes[ctx_start:end].astype(np.int64)).unsqueeze(0).to(device)
            y = torch.from_numpy(eval_bytes[start + 1 : end + 1].astype(np.int64)).to(device)
            prior = compute_causal_order1_prior(x, work_model.cfg.vocab_size) if use_prior else None
            logits, hidden = model(x, prior_probs=prior, return_hidden=True)
            c_len = end - start
            c_logits = logits[0, -c_len:, :].float()
            c_hidden = hidden[0, -c_len:, :].float()
            frozen_nll += float(F.cross_entropy(c_logits, y, reduction="sum").item())
            frozen_cached_nll += cache_frozen.predict_and_update_chunk(c_hidden, c_logits, y, work_model.cfg.vocab_size)

    # Second pass: strictly causal RMSProp Dynamic Evaluation + OnlineHead + AdaptiveNeuralCache
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        ctx_start = max(0, end - seq_len)
        x = torch.from_numpy(eval_bytes[ctx_start:end].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(eval_bytes[start + 1 : end + 1].astype(np.int64)).to(device)
        prior = compute_causal_order1_prior(x, work_model.cfg.vocab_size) if use_prior else None

        for p in online_params:
            p.grad = None

        # Predict strictly BEFORE updating on y!
        logits, hidden = work_model(x, prior_probs=prior, return_hidden=True)
        c_len = end - start
        c_logits = logits[0, -c_len:, :].float()
        c_hidden = hidden[0, -c_len:, :].float()
        loss_sum = F.cross_entropy(c_logits, y, reduction="sum")
        ttt_nll += float(loss_sum.item())
        ttt_cached_nll += cache_ttt.predict_and_update_chunk(c_hidden, c_logits, y, work_model.cfg.vocab_size)

        # Stacked 3-way: DynamicEval logits -> token-by-token OnlineHead -> AdaptiveNeuralCache
        with torch.no_grad():
            head_logits = torch.empty_like(c_logits)
            for ti in range(c_len):
                p_i = head_adapter.predict_and_update(c_hidden[ti], c_logits[ti], int(y[ti].item()))
                head_logits[ti] = torch.log(p_i)
            all3_nll += cache_all3.predict_and_update_chunk(c_hidden, head_logits, y, work_model.cfg.vocab_size)

        total_tokens += c_len

        # Now compute causal gradient on observed chunk y and apply RMSProp + base-weight decay
        (loss_sum / max(1, c_len)).backward()
        torch.nn.utils.clip_grad_norm_(online_params, 0.5)
        with torch.no_grad():
            for p, p0, v in zip(online_params, base_params, rms_v):
                if p.grad is None:
                    continue
                g = p.grad
                v.mul_(rms_beta).addcmul_(g, g, value=1.0 - rms_beta)
                step = g / (v.sqrt() + rms_eps)
                p.add_(step, alpha=-lr)
                # Smooth exponential decay back toward pretrained base weights
                p.add_(p0 - p, alpha=decay_to_base)

    denom = max(1, total_tokens)
    f_nats = frozen_nll / denom
    fc_nats = frozen_cached_nll / denom
    t_nats = ttt_nll / denom
    tc_nats = ttt_cached_nll / denom
    a3_nats = all3_nll / denom
    return {
        "eval_bytes": total_tokens,
        "online_params_adapted": sum(p.numel() for p in online_params),
        "frozen_nats": f_nats,
        "adaptive_cache_nats": fc_nats,
        "adaptive_cache_gain_nats": f_nats - fc_nats,
        "dynamic_eval_ttt_nats": t_nats,
        "dynamic_eval_ttt_gain_nats": f_nats - t_nats,
        "ttt_plus_cache_nats": tc_nats,
        "ttt_plus_cache_gain_nats": f_nats - tc_nats,
        "stacked_all3_nats": a3_nats,
        "stacked_all3_gain_nats": f_nats - a3_nats,
    }
