"""Symmetric INT4 (-7..7) QAT and Entropy-Regularized Rate-Distortion QAT.

Matches fx2-cmix-T's exact AVX2-friendly symmetric quantization scheme:
- 15 integer levels: -7, -6, ..., 0, ..., 6, 7 (uncompressed: log2(15) = 3.907 bits;
  packed uniform: ~3.81-3.91 bits/param).
- Per-input-channel scale (required for AVX2 int8 VPMADDUBSW matmuls).

Kill-Shot 3 extension (Entropy-Regularized Rate-Distortion QAT):
- During training, adds a differentiable Shannon-entropy loss H(q(W)) over the
  15 discrete bins. This pushes redundant weights toward {0, -1, +1} while
  preserving full {-7..7} dynamic range for outlier weights.
- At startup, entropy-coded weights unpack into standard int8 RAM arrays,
  requiring ZERO changes to AVX2 int8 matmul throughput while cutting weight
  storage from ~3.81 bits/param down to ~1.5-2.0 bits/param.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .scoring import shannon_entropy_bits

Q_MIN = -7
Q_MAX = 7
NUM_LEVELS = Q_MAX - Q_MIN + 1  # 15 levels: -7..7


def quantize_per_in_channel(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-input-channel quantization to {-7, ..., 7} with STE.

    Args:
        weight: Tensor of shape (out_features, in_features).
    Returns:
        (w_dequant_ste, q_int) where w_dequant_ste has straight-through gradients
        and q_int holds integer values in [-7, 7].
    """
    # Per-input-channel scale: shape (1, in_features)
    max_abs = weight.detach().abs().amax(dim=0, keepdim=True).clamp(min=1e-6)
    scale = max_abs / float(Q_MAX)
    q_scaled = weight / scale
    q_rounded = q_scaled.clamp(Q_MIN, Q_MAX).round()
    # Straight-through estimator
    q_ste = q_scaled + (q_rounded - q_scaled).detach()
    w_dequant = q_ste * scale
    return w_dequant, q_rounded.detach().to(torch.int8)


def soft_weight_entropy_loss(weight: torch.Tensor, temperature: float = 0.25) -> torch.Tensor:
    """Differentiable proxy for empirical Shannon entropy (bits/param) over -7..7."""
    max_abs = weight.detach().abs().amax(dim=0, keepdim=True).clamp(min=1e-6)
    scale = max_abs / float(Q_MAX)
    q_scaled = (weight / scale).clamp(Q_MIN, Q_MAX)

    centers = torch.arange(Q_MIN, Q_MAX + 1, device=weight.device, dtype=weight.dtype)
    # Soft assignment to the 15 discrete quantization bins
    # Shape: (num_weights, 15)
    dists = -((q_scaled.reshape(-1, 1) - centers.view(1, -1)) ** 2) / (2.0 * (temperature ** 2))
    probs = F.softmax(dists, dim=-1).mean(dim=0).clamp(min=1e-9)
    entropy_bits = -(probs * torch.log2(probs)).sum()
    return entropy_bits


class QuantizedLinear(nn.Linear):
    """Drop-in nn.Linear with symmetric INT4 (-7..7) QAT and optional entropy penalty."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        qat_enabled: bool = True,
        entropy_reg: bool = False,
        entropy_temp: float = 0.25,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.qat_enabled = qat_enabled
        self.entropy_reg = entropy_reg
        self.entropy_temp = entropy_temp
        self.last_entropy_bits: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_enabled:
            w_q, _ = quantize_per_in_channel(self.weight)
            if self.entropy_reg and self.training:
                self.last_entropy_bits = soft_weight_entropy_loss(self.weight, self.entropy_temp)
            else:
                self.last_entropy_bits = None
            return F.linear(x, w_q, self.bias)
        self.last_entropy_bits = None
        return F.linear(x, self.weight, self.bias)

    @torch.no_grad()
    def empirical_weight_bits(self) -> tuple[int, float]:
        """Return (num_params, exact_empirical_shannon_bits_per_param)."""
        _, q_int = quantize_per_in_channel(self.weight)
        shifted = (q_int.to(torch.int64) - Q_MIN).reshape(-1)
        counts = torch.bincount(shifted, minlength=NUM_LEVELS).tolist()
        return int(self.weight.numel()), shannon_entropy_bits(counts)


def collect_weight_entropy_loss(model: nn.Module) -> torch.Tensor:
    """Average differentiable weight entropy (bits/param) across all QuantizedLinear layers."""
    losses = []
    for m in model.modules():
        if isinstance(m, QuantizedLinear) and m.last_entropy_bits is not None:
            losses.append(m.last_entropy_bits)
    if not losses:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    return torch.stack(losses).mean()


@torch.no_grad()
def measure_model_weight_bits(model: nn.Module) -> tuple[int, float]:
    """Measure exact empirical Shannon entropy (bits/param) across quantized layers.

    Non-quantized parameters (norms/embeddings if unquantized) are accounted at
    16 bits/param (fp16) conservatively.
    """
    total_params = 0
    total_bits = 0.0
    quantized_param_ids: set[int] = set()

    for m in model.modules():
        if isinstance(m, QuantizedLinear):
            n, bpp = m.empirical_weight_bits()
            total_params += n
            total_bits += n * bpp
            quantized_param_ids.add(id(m.weight))

    for p in model.parameters():
        if id(p) not in quantized_param_ids:
            n = int(p.numel())
            total_params += n
            total_bits += n * 16.0

    avg_bpp = total_bits / max(1, total_params)
    return total_params, avg_bpp
