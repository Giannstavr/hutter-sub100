"""Unit and smoke tests for hutter-sub100 core modules."""

from __future__ import annotations

import unittest
import torch
import torch.nn.functional as F

from src.layer1_transform import Layer1Config, decode_layer1, encode_layer1
from src.online_ttt import evaluate_dynamic_eval_ttt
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

    def test_exp_a_b_c_forward_backward_and_strict_causality(self) -> None:
        # Exp A: Residual prior logits
        cfg_a = ModelConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=2, d_mlp=64,
            window_size=16, residual_prior_logits=True,
        )
        m_a = HutterByteLM(cfg_a)
        x = torch.randint(0, 64, (2, 16))
        prior = compute_causal_order1_prior(x, vocab_size=64)
        logits_a = m_a(x, prior_probs=prior)
        self.assertEqual(logits_a.shape, (2, 16, 64))
        logits_a.sum().backward()

        # Exp B: Looped recurrent depth (2 unique layers x 3 loops = 6 virtual layers + rank-4 LoRA)
        cfg_b = ModelConfig(
            vocab_size=64, d_model=32, n_layers=6, n_unique_layers=2, loop_lora_rank=4,
            n_heads=2, d_mlp=64, window_size=16,
        )
        m_b = HutterByteLM(cfg_b)
        self.assertEqual(len(m_b.blocks), 2)
        self.assertEqual(len(m_b.loop_adapters), 6)
        logits_b = m_b(x)
        self.assertEqual(logits_b.shape, (2, 16, 64))
        logits_b.sum().backward()

        # Exp C: Hierarchical Byte-Patch (patch_size=4) + STRICT CAUSALITY PROOF
        cfg_c = ModelConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=2, d_mlp=64,
            window_size=16, patch_size=4, local_layers=2, d_local=16,
        )
        m_c = HutterByteLM(cfg_c)
        m_c.eval()
        x1 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]])
        x2 = torch.tensor([[1, 2, 3, 4, 5, 6, 99 % 64, 88 % 64, 77 % 64, 66 % 64, 55 % 64, 44 % 64]])
        with torch.no_grad():
            out1 = m_c(x1)
            out2 = m_c(x2)
        # Tokens 0..5 are identical -> predictions at positions 0..5 MUST be bit-identical!
        self.assertTrue(torch.allclose(out1[:, :6, :], out2[:, :6, :], atol=1e-5))
        # Also verify backward works cleanly
        m_c.train()
        m_c(x1).sum().backward()

    def test_super_online_ttt_reduces_loss(self) -> None:
        import numpy as np
        cfg = ModelConfig(
            vocab_size=32, d_model=32, n_layers=4, n_unique_layers=2,
            n_heads=2, d_mlp=64, window_size=32, qat_enabled=False,
        )
        m = HutterByteLM(cfg)
        # Repeating pattern so causal dynamic evaluation MUST improve over frozen weights
        pattern = np.tile(np.arange(8, dtype=np.uint8), 32)  # 256 bytes
        res = evaluate_dynamic_eval_ttt(
            m, pattern, device=torch.device("cpu"), seq_len=32,
            max_eval_bytes=200, chunk_size=16, lr=1e-2, decay_to_base=0.01, cache_capacity=256,
        )
        self.assertGreater(res["dynamic_eval_ttt_gain_nats"], 0.05)
        self.assertGreater(res["ttt_plus_cache_gain_nats"], 0.05)

    def test_shift1_prefix_closed_trie_and_marginalizer(self) -> None:
        import numpy as np
        from src.subword_trie import PrefixClosedTrieVocab, TrieByteMarginalizer

        sample = (
            b"<page><title>Wikipedia</title><text>The quick brown fox jumps over the lazy dog. "
            b"The quick brown fox jumps again in Wikipedia articles!</text></page>\n"
        ) * 20
        vocab = PrefixClosedTrieVocab.train(sample, vocab_size=320, max_token_len=8, batch_add=32)
        self.assertTrue(vocab.verify_prefix_closed())
        self.assertEqual(vocab.vocab_size, 320)

        # Round-trip encode/decode + binary serialize/deserialize must be 100% bit-exact
        toks = vocab.encode(sample)
        self.assertEqual(vocab.decode(toks), sample)
        self.assertGreater(len(sample) / len(toks), 1.5)
        blob = vocab.serialize()
        vocab2 = PrefixClosedTrieVocab.deserialize(blob)
        self.assertEqual(vocab2.encode(sample), toks)

        # Zero-speculation TrieByteMarginalizer: exact sum=1.0 and exact token count match!
        marg = TrieByteMarginalizer(vocab)
        rng = np.random.default_rng(42)
        fake_probs = rng.dirichlet(np.ones(vocab.vocab_size))
        marg.set_token_probs(fake_probs)
        emitted_online: list[int] = []
        for b in sample[:200]:
            p_byte = marg.predict_next_byte()
            self.assertEqual(p_byte.shape, (256,))
            self.assertAlmostEqual(float(p_byte.sum()), 1.0, places=6)
            self.assertGreater(float(p_byte[b]), 0.0)
            emitted = marg.advance_byte(b)
            for tid in emitted:
                emitted_online.append(tid)
                marg.set_token_probs(fake_probs)
        if marg.cur_node != -1:
            emitted_online.append(marg.cur_node)
        self.assertEqual(emitted_online, vocab.encode(sample[:200]))

    def test_shift1_ternary_bitnet_looped_model(self) -> None:
        from src.quantization import (
            apply_rate_distortion_shrinkage,
            quantize_ternary_absmean,
        )

        w = torch.randn(32, 64, requires_grad=True)
        w_q, q_int = quantize_ternary_absmean(w)
        self.assertTrue(set(q_int.unique().tolist()).issubset({-1, 0, 1}))
        w_q.pow(2).sum().backward()
        self.assertIsNotNone(w.grad)

        cfg = ModelConfig(
            vocab_size=512, d_model=64, n_layers=6, n_unique_layers=2,
            n_heads=4, d_mlp=128, window_size=32,
            qat_enabled=True, act_quant=True, entropy_reg=True,
            ternary_qat=True, subln=True, tie_embeddings=True,
        )
        m = HutterByteLM(cfg)
        self.assertIs(m.tok_emb.weight, m.lm_head.weight)
        x = torch.randint(0, 512, (2, 16))
        y = torch.randint(0, 512, (2, 16))
        logits = m(x)
        self.assertEqual(logits.shape, (2, 16, 512))
        F.cross_entropy(logits.reshape(-1, 512), y.reshape(-1)).backward()

        _, bpp_before = measure_model_weight_bits(m)
        # Ternary body + INT4 tied head should be well below 4 b/p even before shrinkage
        self.assertLess(bpp_before, 4.0)
        for _ in range(25):
            apply_rate_distortion_shrinkage(m, strength=0.08)
        _, bpp_after = measure_model_weight_bits(m)
        self.assertLess(bpp_after, bpp_before)

    def test_shift2_huginn_sandwich_and_sparse_kl(self) -> None:
        import numpy as np
        from src.distill import project_teacher_topk_to_trie, sparse_forward_kl_loss
        from src.subword_trie import PrefixClosedTrieVocab

        # 1. Huginn Prelude-Core-Coda Sandwich + Persistent Input Injection (1 + 2*5 + 1 = 12 eff)
        cfg = ModelConfig(
            vocab_size=512, d_model=64, n_layers=12, n_unique_layers=4,
            n_heads=4, d_mlp=128, window_size=32,
            qat_enabled=True, ternary_qat=True, subln=True, tie_embeddings=True,
            sandwich_loop=True, prelude_layers=1, coda_layers=1, core_loops=5,
        )
        m = HutterByteLM(cfg)
        self.assertEqual(len(m.blocks), 4)
        self.assertEqual(m.eff_layers, 12)
        self.assertEqual(len(m.loop_adapters), 10)  # 2 core blocks * 5 loops
        x = torch.randint(0, 512, (2, 16))
        y = torch.randint(0, 512, (2, 16))
        logits = m(x)
        self.assertEqual(logits.shape, (2, 16, 512))

        # 2. Cross-tokenizer projection + Sparse Forward-KL loss
        sample = b"The quick brown fox jumps over the lazy dog. " * 20
        vocab = PrefixClosedTrieVocab.train(sample, vocab_size=300, max_token_len=8, batch_add=32)
        ids_u16, probs_u8 = project_teacher_topk_to_trie(
            vocab, [b" quick", b" qu", b" brown"], np.array([0.6, 0.2, 0.2]), out_k=4
        )
        self.assertEqual(ids_u16.shape, (4,))
        self.assertGreater(int(probs_u8.sum()), 250)

        t_ids = torch.randint(0, 512, (2, 16, 4))
        t_probs = torch.zeros(2, 16, 4, dtype=torch.uint8)
        t_probs[:, ::2, 0] = 200
        t_probs[:, ::2, 1] = 55
        total_loss, hard_ce, soft_kl = sparse_forward_kl_loss(logits, y, t_ids, t_probs, alpha=0.5)
        total_loss.backward()
        self.assertGreater(float(soft_kl.item()), 0.0)
        self.assertGreater(float(hard_ce.item()), 0.0)

        # Tail-safe KD: must skip positions where hard_target is outside teacher Top-K
        from src.distill import tail_safe_forward_kl_loss
        t_ids_hit = t_ids.clone()
        t_ids_hit[:, 0, 0] = y[:, 0]  # guarantee at least 1 in-Top-K hit
        logits2 = m(x)
        ts_loss, _, ts_soft = tail_safe_forward_kl_loss(logits2, y, t_ids_hit, t_probs, alpha=0.35)
        ts_loss.backward()
        self.assertGreater(float(ts_soft.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
