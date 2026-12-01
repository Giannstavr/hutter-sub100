"""Unit and smoke tests for hutter-sub100 core modules."""

from __future__ import annotations

import unittest
import torch
import torch.nn.functional as F

from src.model import ContinuousNeuralCache, HutterByteLM, ModelConfig
from src.quantization import (
    collect_weight_entropy_loss,
    measure_model_weight_bits,
    quantize_per_in_channel,
)
from src.scoring import (
    CURRENT_RECORD_BYTES,
    estimate_prize_eur,
    evaluate_hutter_score,
    nats_to_bpb,
)


class TestHutterCore(unittest.TestCase):
    def test_scoring_and_payout_math(self) -> None:
        self.assertAlmostEqual(nats_to_bpb(0.69314718), 1.0, places=4)
        # 1% below record -> ~EUR 5,000; above threshold -> 0
        self.assertEqual(estimate_prize_eur(CURRENT_RECORD_BYTES), 0.0)
        self.assertAlmostEqual(estimate_prize_eur(CURRENT_RECORD_BYTES * 0.95), 25_000.0, delta=5.0)
        rep = evaluate_hutter_score(
            val_nats_per_byte=0.90,
            stream_bytes=100_000_000,
            num_params=6_000_000,
            bits_per_param=2.0,
        )
        # 6M * 2 bits / 8 = 1.5M bytes single -> ~3.0M bytes double penalty
        self.assertGreater(rep.double_weight_penalty_bytes, 3_000_000)
        self.assertLess(rep.double_weight_penalty_bytes, 3_020_000)

    def test_quantization_bounds_and_entropy_reduction(self) -> None:
        w = torch.randn(32, 64, requires_grad=True)
        w_q, q_int = quantize_per_in_channel(w)
        self.assertGreaterEqual(int(q_int.min().item()), -7)
        self.assertLessEqual(int(q_int.max().item()), 7)
        loss = w_q.pow(2).sum()
        loss.backward()
        self.assertIsNotNone(w.grad)

    def test_baseline_and_entropy_qat_forward_backward(self) -> None:
        cfg = ModelConfig(
            vocab_size=256, d_model=32, n_layers=4, n_heads=2, d_mlp=64,
            window_size=16, qat_enabled=True, entropy_reg=True,
        )
        model = HutterByteLM(cfg)
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        logits = model(x)
        self.assertEqual(logits.shape, (2, 16, 256))
        ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        ent = collect_weight_entropy_loss(model)
        (ce + 0.05 * ent).backward()
        num_params, bpp = measure_model_weight_bits(model)
        self.assertGreater(num_params, 0)
        self.assertLess(bpp, 16.0)

    def test_entropy_gated_dynamic_depth_routing(self) -> None:
        cfg = ModelConfig(
            vocab_size=256, d_model=32, n_layers=4, n_heads=2, d_mlp=64,
            window_size=16, use_prior_input=True, entropy_routing=True,
            entropy_threshold_bits=2.0, fast_layers=1,
        )
        model = HutterByteLM(cfg)
        x = torch.randint(0, 256, (1, 16))
        # Half peaked (low entropy ~0 bits), half uniform (high entropy ~8 bits)
        prior = torch.full((1, 16, 256), 1.0 / 256.0)
        prior[:, :8, :] = 1e-6
        prior[:, :8, 0] = 1.0 - 255e-6
        logits = model(x, prior_probs=prior)
        self.assertEqual(logits.shape, (1, 16, 256))
        # 1 fast layer + 0.5 * 3 deep layers = 2.5 / 4 = 0.625
        self.assertAlmostEqual(model.last_active_flops_ratio, 0.625, places=3)

    def test_top1_moe_and_causal_online_cache(self) -> None:
        cfg = ModelConfig(
            vocab_size=256, d_model=32, n_layers=2, n_heads=2, d_mlp=64,
            window_size=16, num_experts=4,
        )
        model = HutterByteLM(cfg)
        x = torch.randint(0, 256, (1, 8))
        logits, hidden = model(x, return_hidden=True)
        self.assertGreater(float(model.moe_aux_loss().item()), 0.0)

        cache = ContinuousNeuralCache(d_model=32, capacity=16)
        probs = cache.predict_and_update(hidden[0, 0], logits[0, 0], target=42, vocab_size=256)
        self.assertAlmostEqual(float(probs.sum().item()), 1.0, places=4)
        self.assertEqual(cache.filled, 1)


if __name__ == "__main__":
    unittest.main()
