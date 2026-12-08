"""Exact Hutter Prize rate-distortion accounting and payout estimation.

Official Hutter Prize objective (enwik9 = 1,000,000,000 bytes):
    Total Score = size(compressor) + size(decompressor) + size(archive)

Key structural facts (verified against fx2-cmix-T, July 2026):
- Current world record: 100,424,672 bytes (Vladimir Ivanov, fx2-cmix-T).
- Next winning threshold (-1%): 99,420,425 bytes.
- Payout rate: EUR 5,000 per 1% improvement below current record.
- Static pretrained weights bundled in both compressor and decompressor
  incur a 2x byte penalty. Online adaptation incurs 0 bytes of weight penalty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

ENWIK9_BYTES = 1_000_000_000
ENWIK8_BYTES = 100_000_000
CURRENT_RECORD_BYTES = 100_424_672
NEXT_WINNING_THRESHOLD_BYTES = 99_420_425
EUR_PER_PERCENT = 5_000.0
FX2_CMIX_T_WEIGHT_BYTES_SINGLE = 2_950_000  # ~2.9 MB per binary (~5.9 MB combined)
FX2_CMIX_T_FIXED_OVERHEAD_BYTES = 1_500_000  # approximate non-weight binary overhead


def nats_to_bpb(nats_per_byte: float) -> float:
    """Convert natural-log cross-entropy (nats/byte) to bits/byte."""
    return nats_per_byte / math.log(2.0)


def bpb_to_bytes(bpb: float, num_bytes: int) -> float:
    """Convert bits/byte over a stream of `num_bytes` into compressed bytes."""
    return (bpb * num_bytes) / 8.0


def shannon_entropy_bits(counts: list[int]) -> float:
    """Exact empirical Shannon entropy (bits/symbol) of a discrete histogram."""
    total = sum(counts)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            entropy -= p * math.log2(p)
    return entropy


def compressed_weight_bytes(num_params: int, bits_per_param: float, overhead_bytes: int = 4096) -> int:
    """Estimate entropy-coded single-copy weight storage size in bytes."""
    return int(math.ceil((num_params * bits_per_param) / 8.0)) + overhead_bytes


@dataclass
class HutterScoreReport:
    stream_bytes: int
    val_nats_per_byte: float
    val_bpb: float
    stream_compressed_bytes: float
    num_params: int
    bits_per_param: float
    single_weight_bytes: int
    double_weight_penalty_bytes: int
    total_effective_bytes: float
    active_flops_ratio: float

    def projected_enwik9_delta_bytes(
        self,
        baseline_nats_per_byte: float,
        baseline_double_weight_bytes: int = 2 * FX2_CMIX_T_WEIGHT_BYTES_SINGLE,
        enwik9_stream_bytes: int = 600_000_000,
    ) -> float:
        """Project net byte change on enwik9 relative to baseline (negative = better)."""
        delta_bpb = nats_to_bpb(self.val_nats_per_byte - baseline_nats_per_byte)
        delta_stream_bytes = bpb_to_bytes(delta_bpb, enwik9_stream_bytes)
        delta_weight_bytes = self.double_weight_penalty_bytes - baseline_double_weight_bytes
        return delta_stream_bytes + delta_weight_bytes

    def summary(self) -> str:
        return (
            f"val_loss={self.val_nats_per_byte:.4f} nats/B ({self.val_bpb:.4f} bpb) | "
            f"stream={self.stream_compressed_bytes / 1e6:.3f} MB | "
            f"params={self.num_params / 1e6:.2f}M @ {self.bits_per_param:.2f} b/p | "
            f"2x_weights={self.double_weight_penalty_bytes / 1e6:.3f} MB | "
            f"effective_total={self.total_effective_bytes / 1e6:.3f} MB | "
            f"active_flops={self.active_flops_ratio:.2%}"
        )


def evaluate_hutter_score(
    val_nats_per_byte: float,
    stream_bytes: int,
    num_params: int,
    bits_per_param: float,
    active_flops_ratio: float = 1.0,
    binary_copies: int = 2,
) -> HutterScoreReport:
    """Compute exact rate-distortion score including 2x static weight penalty."""
    val_bpb = nats_to_bpb(val_nats_per_byte)
    stream_comp = bpb_to_bytes(val_bpb, stream_bytes)
    single_w = compressed_weight_bytes(num_params, bits_per_param)
    double_w = binary_copies * single_w
    return HutterScoreReport(
        stream_bytes=stream_bytes,
        val_nats_per_byte=val_nats_per_byte,
        val_bpb=val_bpb,
        stream_compressed_bytes=stream_comp,
        num_params=num_params,
        bits_per_param=bits_per_param,
        single_weight_bytes=single_w,
        double_weight_penalty_bytes=double_w,
        total_effective_bytes=stream_comp + double_w,
        active_flops_ratio=active_flops_ratio,
    )


def estimate_prize_eur(projected_enwik9_bytes: float) -> float:
    """Estimate Hutter Prize payout in EUR for a projected enwik9 total size."""
    if projected_enwik9_bytes > NEXT_WINNING_THRESHOLD_BYTES:
        return 0.0
    improvement_pct = (1.0 - projected_enwik9_bytes / CURRENT_RECORD_BYTES) * 100.0
    return max(0.0, improvement_pct * EUR_PER_PERCENT)
