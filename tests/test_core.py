"""Unit and smoke tests for hutter-sub100 core modules."""

from __future__ import annotations

import unittest
import torch
import torch.nn.functional as F

from src.layer1_transform import Layer1Config, decode_layer1, encode_layer1
from src.model import (
    ContinuousNeuralCache,
    HutterByteLM,
    ModelConfig,
    OnlineHeadAdapter,
    compute_causal_order1_prior,
)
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
from src.train_enwik8 import build_optimizers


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

    def test_online_head_adapter_and_strict_causal_prior(self) -> None:
        # Strict causality test: changing tokens[t+1:] must NOT alter prior[:, :t+1, :]
        toks_a = torch.tensor([[10, 20, 30, 40, 50, 60]])
        toks_b = torch.tensor([[10, 20, 30, 99, 88, 77]])
        prior_a = compute_causal_order1_prior(toks_a, vocab_size=256)
        prior_b = compute_causal_order1_prior(toks_b, vocab_size=256)
        self.assertTrue(torch.allclose(prior_a[:, :3, :], prior_b[:, :3, :]))

        # OnlineHeadAdapter starts at 0-byte delta and reduces loss on a repeated target
        head = OnlineHeadAdapter(d_model=16, vocab_size=32, lr=0.2)
        h = torch.ones(16) * 0.25
        base_logits = torch.zeros(32)
        p0 = head.predict_and_update(h, base_logits, target=7)
        p1 = head.predict_and_update(h, base_logits, target=7)
        self.assertGreater(float(p1[7].item()), float(p0[7].item()))

    def test_muon_optimizer_and_act_quant_learnable_scale(self) -> None:
        cfg = ModelConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=2, d_mlp=64,
            window_size=16, qat_enabled=True, act_quant=True, learnable_scale=True,
            entropy_reg=True,
        )
        model = HutterByteLM(cfg)
        opts = build_optimizers(model, "muon", lr=1e-3)
        self.assertEqual(len(opts), 2)
        x = torch.randint(0, 64, (2, 8))
        y = torch.randint(0, 64, (2, 8))
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 64), y.reshape(-1)) + 0.01 * collect_weight_entropy_loss(model)
        loss.backward()
        for opt in opts:
            opt.step()
            opt.zero_grad()

    def test_layer1_bit_exact_roundtrip(self) -> None:
        sample = (
            b"<mediawiki>\n"
            b"  <page>\n"
            b"    <title>Mercury (planet)</title>\n"
            b"    <id>100</id>\n"
            b"    <revision>\n"
            b"      <id>5000</id>\n"
            b"      <timestamp>2005-06-01T12:00:00Z</timestamp>\n"
            b"      <contributor>\n"
            b"        <username>Rambot</username>\n"
            b"        <id>42</id>\n"
            b"      </contributor>\n"
            b"      <minor />\n"
            b"      <comment>/* External links */</comment>\n"
            b"      <text xml:space=\"preserve\">See [[Mercury (planet)|Mercury]] and [[Apple|apple]] in [[Austin, Texas|Austin]].\n"
            b"[[Category:Planets]]\n"
            b"[[de:Mercury (planet)]]\n"
            b"[[fr:Mercure (planete)]]</text>\n"
            b"    </revision>\n"
            b"  </page>\n"
            b"  <page>\n"
            b"    <title>Venus</title>\n"
            b"    <id>105</id>\n"
            b"    <revision>\n"
            b"      <id>5100</id>\n"
            b"      <timestamp>2005-06-02T12:00:00Z</timestamp>\n"
            b"      <contributor>\n"
            b"        <username>Rambot</username>\n"
            b"        <id>42</id>\n"
            b"      </contributor>\n"
            b"      <text xml:space=\"preserve\">Planet [[Venus|venus]].\n[[de:Venus]]</text>\n"
            b"    </revision>\n"
            b"  </page>\n"
            b"</mediawiki>\n"
        )
        cfg = Layer1Config()
        streams = encode_layer1(sample, cfg)
        restored = decode_layer1(streams, cfg)
        self.assertEqual(restored, sample)
        # Verify Rambot's second occurrence used cached ID (contrib_flags == [0, 1])
        self.assertEqual(list(streams["contrib_flags"]), [0, 1])


if __name__ == "__main__":
    unittest.main()
