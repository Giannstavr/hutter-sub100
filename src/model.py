"""Modular byte-level hybrid Transformer for Hutter Prize rate-distortion research.

Baseline mirrors fx2-cmix-T's proven design:
- Byte-level vocabulary (V=256 for raw enwik8, V=205 for fx2-cmix preprocessed streams)
- RoPE + QK-norm + ReLU^2 MLP + Logit softcapping
- Hybrid blocks: gated linear/delta recurrence + sliding-window causal attention
- Optional external prior (PPMd) probability fusion

Toggleable research Kill-Shots:
1. `entropy_routing` (Kill-Shot 1): Deterministic prior-entropy gating that skips
   deep layers on predictable bytes (H(prior) < threshold), reporting exact
   `active_flops_ratio` so models can be compared at identical CPU runtime.
2. `OnlineHeadAndCache` (Kill-Shot 2): 0-byte-cost online output-head SGD +
   RAM-resident continuous neural cache (kNN-LM) during single-pass evaluation.
3. `entropy_qat` (Kill-Shot 3): Symmetric INT4 (-7..7) with differentiable Shannon
   weight-entropy regularization targeting ~1.5-2.0 bits/param.
4. `num_experts > 1` (Kill-Shot 4): Top-1 Sparse MoE FFN multiplying capacity
   at identical active CPU FLOPs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantization import QuantizedLinear


@dataclass
class ModelConfig:
    vocab_size: int = 256
    d_model: int = 192
    n_layers: int = 12
    n_heads: int = 4
    d_mlp: int = 768
    window_size: int = 256
    linear_layer_ratio: float = 0.75  # 75% gated linear/delta, 25% sliding attention
    logit_softcap: float = 30.0

    # Kill-Shot toggles
    qat_enabled: bool = True
    act_quant: bool = False
    learnable_scale: bool = False
    entropy_reg: bool = False
    entropy_routing: bool = False
    entropy_threshold_bits: float = 1.25  # bytes below this exit early after fast_layers
    fast_layers: int = 3
    num_experts: int = 1  # >1 enables Top-1 Sparse MoE FFN
    use_prior_input: bool = False  # fuse external PPMd/n-gram probability vector


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


_ROPE_CACHE: dict[tuple[int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
_CAUSAL_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to (B, H, T, D) with cached cos/sin tables."""
    _, _, t, d = x.shape
    key = (t, d, x.device, x.dtype)
    cached = _ROPE_CACHE.get(key)
    if cached is None:
        half = d // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, device=x.device, dtype=torch.float32) / half
        )
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        angles = torch.outer(pos, freqs)  # (T, half)
        cos = angles.cos().to(x.dtype).view(1, 1, t, half)
        sin = angles.sin().to(x.dtype).view(1, 1, t, half)
        _ROPE_CACHE[key] = (cos, sin)
    else:
        cos, sin = cached
    half = d // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _get_causal_mask(t: int, window_size: int, device: torch.device) -> torch.Tensor:
    key = (t, window_size, device)
    mask = _CAUSAL_CACHE.get(key)
    if mask is None:
        idx = torch.arange(t, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        mask = (diff >= 0) & (diff < window_size)
        _CAUSAL_CACHE[key] = mask
    return mask


class SlidingWindowAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.window_size = cfg.window_size
        self.qkv = QuantizedLinear(
            cfg.d_model, 3 * cfg.d_model, bias=False,
            qat_enabled=cfg.qat_enabled, act_quant=cfg.act_quant,
            learnable_scale=cfg.learnable_scale, entropy_reg=cfg.entropy_reg,
        )
        self.out = QuantizedLinear(
            cfg.d_model, cfg.d_model, bias=False,
            qat_enabled=cfg.qat_enabled, act_quant=cfg.act_quant,
            learnable_scale=cfg.learnable_scale, entropy_reg=cfg.entropy_reg,
        )
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(self.q_norm(q).transpose(1, 2))
        k = apply_rope(self.k_norm(k).transpose(1, 2))
        v = v.transpose(1, 2)

        # Sliding-window causal mask (cached)
        mask = _get_causal_mask(t, self.window_size, x.device)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(attn_out.transpose(1, 2).contiguous().view(b, t, c))


class GatedLinearDeltaAttention(nn.Module):
    """Fast O(T) gated linear attention / decay-state block (CPU-friendly proxy for Kimi Linear)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkvg = QuantizedLinear(
            cfg.d_model, 4 * cfg.d_model, bias=False,
            qat_enabled=cfg.qat_enabled, act_quant=cfg.act_quant,
            learnable_scale=cfg.learnable_scale, entropy_reg=cfg.entropy_reg,
        )
        self.decay = QuantizedLinear(
            cfg.d_model, cfg.n_heads, bias=True,
            qat_enabled=cfg.qat_enabled, act_quant=cfg.act_quant,
            learnable_scale=cfg.learnable_scale, entropy_reg=cfg.entropy_reg,
        )
        self.out = QuantizedLinear(
            cfg.d_model, cfg.d_model, bias=False,
            qat_enabled=cfg.qat_enabled, act_quant=cfg.act_quant,
            learnable_scale=cfg.learnable_scale, entropy_reg=cfg.entropy_reg,
        )
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkvg = self.qkvg(x).view(b, t, 4, self.n_heads, self.head_dim)
        q, k, v, g = qkvg.unbind(dim=2)
        q = F.silu(self.q_norm(q)).transpose(1, 2)  # (B, H, T, D)
        k = F.silu(self.k_norm(k)).transpose(1, 2)
        v = v.transpose(1, 2)
        g = torch.sigmoid(g).transpose(1, 2)

        # Exponential decay weights per head: alpha in (0, 1)
        log_alpha = F.logsigmoid(self.decay(x)).transpose(1, 2)  # (B, H, T)
        cum_log = torch.cumsum(log_alpha, dim=-1)  # (B, H, T)
        # Parallel causal decay matrix for training on GPU (O(T^2) per chunk, O(T) recurrent at CPU inference)
        diff_log = cum_log.unsqueeze(-1) - cum_log.unsqueeze(-2)  # (B, H, T, T)
        causal = _get_causal_mask(t, t, x.device)
        decay_mat = torch.where(causal, diff_log.clamp(min=-30.0, max=0.0).exp(), torch.zeros_like(diff_log))

        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        scores = scores * decay_mat
        denom = scores.abs().sum(dim=-1, keepdim=True).clamp(min=1.0)
        y = torch.matmul(scores / denom, v) * g
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))


class ReLU2MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.up = QuantizedLinear(
            cfg.d_model, cfg.d_mlp, bias=False,
            qat_enabled=cfg.qat_enabled, act_quant=cfg.act_quant,
            learnable_scale=cfg.learnable_scale, entropy_reg=cfg.entropy_reg,
        )
        self.down = QuantizedLinear(
            cfg.d_mlp, cfg.d_model, bias=False,
            qat_enabled=cfg.qat_enabled, act_quant=cfg.act_quant,
            learnable_scale=cfg.learnable_scale, entropy_reg=cfg.entropy_reg,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.relu(self.up(x)).square())


class Top1SparseMoEMLP(nn.Module):
    """Kill-Shot 4: Top-1 Sparse MoE FFN (constant active CPU FLOPs, Nx capacity)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.router = nn.Linear(cfg.d_model, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList([ReLU2MLP(cfg) for _ in range(cfg.num_experts)])
        self.last_aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        flat = x.reshape(-1, c)
        logits = self.router(flat)
        probs = F.softmax(logits, dim=-1)
        top_w, top_idx = probs.max(dim=-1)  # Top-1 routing

        # Standard Switch-Transformer load-balancing auxiliary loss
        one_hot = F.one_hot(top_idx, num_classes=self.num_experts).float()
        frac_tokens = one_hot.mean(dim=0)
        mean_prob = probs.mean(dim=0)
        self.last_aux_loss = self.num_experts * (frac_tokens * mean_prob).sum()

        out = torch.zeros_like(flat)
        for e_idx, expert in enumerate(self.experts):
            mask = top_idx == e_idx
            if mask.any():
                out[mask] = expert(flat[mask]) * top_w[mask].unsqueeze(-1)
        return out.view(b, t, c)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, use_linear: bool) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = GatedLinearDeltaAttention(cfg) if use_linear else SlidingWindowAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = Top1SparseMoEMLP(cfg) if cfg.num_experts > 1 else ReLU2MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class HutterByteLM(nn.Module):
    """Modular byte-level LM supporting all 4 Hutter Prize Kill-Shots."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_norm = RMSNorm(cfg.d_model)
        if cfg.use_prior_input:
            self.prior_proj = QuantizedLinear(
                cfg.vocab_size, cfg.d_model, bias=False,
                qat_enabled=cfg.qat_enabled, act_quant=cfg.act_quant,
                learnable_scale=cfg.learnable_scale, entropy_reg=cfg.entropy_reg,
            )
        else:
            self.prior_proj = None

        # Assign 75% linear / 25% sliding-window layers (matching fx2-cmix-T)
        n_attn = max(1, int(round(cfg.n_layers * (1.0 - cfg.linear_layer_ratio))))
        attn_positions = set(
            int(round((i + 1) * cfg.n_layers / (n_attn + 1))) for i in range(n_attn)
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg, use_linear=(i not in attn_positions)) for i in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = QuantizedLinear(
            cfg.d_model, cfg.vocab_size, bias=False,
            qat_enabled=cfg.qat_enabled, act_quant=cfg.act_quant,
            learnable_scale=cfg.learnable_scale, entropy_reg=cfg.entropy_reg,
        )
        self.last_active_flops_ratio: float = 1.0

    def _softcap(self, logits: torch.Tensor) -> torch.Tensor:
        if self.cfg.logit_softcap > 0:
            return self.cfg.logit_softcap * torch.tanh(logits / self.cfg.logit_softcap)
        return logits

    def forward(
        self,
        tokens: torch.Tensor,
        prior_probs: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = self.emb_norm(self.tok_emb(tokens))
        if self.prior_proj is not None and prior_probs is not None:
            x = x + self.prior_proj(prior_probs)

        # Kill-Shot 1: Deterministic entropy-gated dynamic depth
        # When prior_probs is provided (e.g., PPMd), compute H(prior) BEFORE seeing target byte.
        if self.cfg.entropy_routing and prior_probs is not None:
            fast_n = min(self.cfg.fast_layers, len(self.blocks))
            for blk in self.blocks[:fast_n]:
                x = blk(x)

            p_clamped = prior_probs.clamp(min=1e-9)
            prior_entropy_bits = -(p_clamped * torch.log2(p_clamped)).sum(dim=-1)  # (B, T)
            hard_mask = (prior_entropy_bits >= self.cfg.entropy_threshold_bits).unsqueeze(-1)
            hard_frac = float(hard_mask.float().mean().item())
            self.last_active_flops_ratio = (
                fast_n + hard_frac * (len(self.blocks) - fast_n)
            ) / max(1, len(self.blocks))

            # Only update deep residual stream for hard bytes (exact deterministic gating)
            x_deep = x
            for blk in self.blocks[fast_n:]:
                x_deep = blk(x_deep)
            x = torch.where(hard_mask, x_deep, x)
        else:
            self.last_active_flops_ratio = 1.0
            for blk in self.blocks:
                x = blk(x)

        h = self.final_norm(x)
        logits = self._softcap(self.lm_head(h))
        if return_hidden:
            return logits, h
        return logits

    def moe_aux_loss(self) -> torch.Tensor:
        losses = [
            blk.mlp.last_aux_loss
            for blk in self.blocks
            if isinstance(blk.mlp, Top1SparseMoEMLP) and blk.mlp.last_aux_loss is not None
        ]
        if not losses:
            return torch.tensor(0.0, device=self.tok_emb.weight.device)
        return torch.stack(losses).mean()


class ContinuousNeuralCache:
    """Kill-Shot 2: 0-byte-overhead RAM-resident neural cache (kNN-LM) for single-pass decoding."""

    def __init__(self, d_model: int, capacity: int = 8192, temperature: float = 0.1, weight: float = 0.08) -> None:
        self.d_model = d_model
        self.capacity = capacity
        self.temperature = temperature
        self.weight = weight
        self.keys: torch.Tensor | None = None
        self.vals: torch.Tensor | None = None
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def predict_and_update(
        self,
        hidden: torch.Tensor,
        base_logits: torch.Tensor,
        target: int,
        vocab_size: int,
    ) -> torch.Tensor:
        """Mix base probability distribution with cache, then store (hidden, target)."""
        device = base_logits.device
        if self.keys is None:
            self.keys = torch.zeros(self.capacity, self.d_model, device=device)
            self.vals = torch.zeros(self.capacity, dtype=torch.long, device=device)

        h_norm = F.normalize(hidden.detach().float(), dim=-1)
        base_probs = F.softmax(base_logits.float(), dim=-1)

        if self.filled > 0:
            k_valid = self.keys[: self.filled]
            v_valid = self.vals[: self.filled]
            sims = torch.matmul(k_valid, h_norm) / self.temperature
            attn = F.softmax(sims, dim=0)
            cache_probs = torch.zeros(vocab_size, device=device)
            cache_probs.scatter_add_(0, v_valid, attn)
            mixed = (1.0 - self.weight) * base_probs + self.weight * cache_probs
        else:
            mixed = base_probs

        # Update ring buffer AFTER predicting (strictly causal!)
        self.keys[self.ptr] = h_norm
        self.vals[self.ptr] = target
        self.ptr = (self.ptr + 1) % self.capacity
        self.filled = min(self.filled + 1, self.capacity)
        return mixed.clamp(min=1e-9)


class OnlineHeadAdapter:
    """Kill-Shot 3: 0-byte-overhead online SGD on a zero-initialized residual output head.

    Because delta_w and delta_b start at exact zeros, 0 bytes are stored in the
    compressor/decompressor binaries. Both compressor and decompressor run the
    identical strictly-causal update after observing each true byte.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        lr: float = 0.02,
        weight_decay: float = 1e-3,
        device: torch.device | None = None,
    ) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.delta_w = torch.zeros(vocab_size, d_model, device=device)
        self.delta_b = torch.zeros(vocab_size, device=device)

    @torch.no_grad()
    def predict_and_update(
        self,
        hidden: torch.Tensor,
        base_logits: torch.Tensor,
        target: int,
    ) -> torch.Tensor:
        """Predict next-byte probabilities with residual head, then apply causal SGD."""
        h = F.normalize(hidden.detach().float(), dim=-1)
        if self.delta_w.device != h.device:
            self.delta_w = self.delta_w.to(h.device)
            self.delta_b = self.delta_b.to(h.device)

        adj_logits = base_logits.float() + torch.matmul(self.delta_w, h) + self.delta_b
        probs = F.softmax(adj_logits, dim=-1).clamp(min=1e-9)

        # Cross-entropy gradient w.r.t. adj_logits: (probs - one_hot(target))
        grad = probs.clone()
        grad[target] -= 1.0

        # Online SGD with L2 decay back toward the frozen pretrained head (||h|| == 1 -> stable!)
        decay = 1.0 - self.lr * self.weight_decay
        self.delta_w.mul_(decay).sub_(self.lr * torch.outer(grad, h))
        self.delta_b.mul_(decay).sub_(self.lr * grad)
        return probs


def compute_causal_order1_prior(
    tokens: torch.Tensor,
    vocab_size: int = 256,
    smoothing: float = 0.5,
) -> torch.Tensor:
    """Fast strictly-causal order-1 byte bigram prior for Kill-Shot 1 ablations.

    For each position t in a sequence, computes the empirical P(next_byte | tokens[t])
    using ONLY transitions observed strictly BEFORE position t within the sequence.
    Acts as a fast, zero-disk-footprint proxy for PPMd prior probabilities on enwik8.

    Args:
        tokens: Long tensor of shape (B, T) with values in [0, vocab_size).
    Returns:
        prior_probs: Float tensor of shape (B, T, vocab_size).
    """
    b, t = tokens.shape
    device = tokens.device
    prior = torch.full((b, t, vocab_size), 1.0 / vocab_size, device=device, dtype=torch.float32)
    if t <= 1:
        return prior

    # Vectorized causal bigram counts per batch element:
    # Transition i -> i+1 is observed at step i+1, so it is available for predicting from step >= i+1.
    prev_tok = tokens[:, :-1]  # (B, T-1)
    next_tok = tokens[:, 1:]   # (B, T-1)

    counts = torch.full((b, vocab_size, vocab_size), smoothing, device=device, dtype=torch.float32)
    totals = torch.full((b, vocab_size), smoothing * vocab_size, device=device, dtype=torch.float32)
    batch_idx = torch.arange(b, device=device)

    for step in range(t):
        if step > 0:
            p = prev_tok[:, step - 1]
            n = next_tok[:, step - 1]
            counts[batch_idx, p, n] += 1.0
            totals[batch_idx, p] += 1.0
        ctx = tokens[:, step]  # (B,)
        prior[:, step, :] = counts[batch_idx, ctx, :] / totals[batch_idx, ctx].unsqueeze(-1)

    return prior
