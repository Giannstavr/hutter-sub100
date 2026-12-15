# `SOLOMON-HYBRID` — Clean-Slate Bitter-Lesson Compression Research (`enwik8` / `enwik9`)

Clean-slate Bitter-Lesson compression architecture targeting `~80 MB` on `enwik9` under Hutter Prize rules (`1 CPU core`, `≤ 49.05 h` i7 / `54.18 h` Zen-3, `≤ 10 GiB RAM`, `≤ 100 GB disk`, `S = |comp9| + |archive9|`), derived through two full rounds of adversarial multi-agent theory & empirical kill-switch verification.

## Quick Start on Google Colab (`v7 TURBO-MXU` — `< 10 min/epoch` Full `1,000 MB enwik9` Engine + Auto Google Drive Sync!)

Run directly in a Google Colab cell (auto-detects **TPU `v5e-1` / `v6e-1` BF16 w/ native Pallas `SplashAttention` MQA**, **GPU T4/L4/A100/H100 w/ Block-128 Banded SWA**, or **CPU**; mirrors every strict-best float & EC-LSQ checkpoint, W6 export, BPE merge table, and summary JSON directly to mounted Google Drive via `--drive-dir auto`!):

```bash
# 1. 90-Second Live TPU v5e-1 Roofline Sweep (ZERO download! Measures exact enwik9 min/epoch across 13 configs: 6L/8L, B64/B128, T512/T1024, V4096/V8192, Splash vs fused_bwd vs Banded, MAIN & EC-LSQ!):
!git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v7_enwik9.py --bench-only

# 2. Full 1,000 MB enwik9 Infinite-Epoch Streaming Run (S2_MAIN + Spike-Laplace EC-LSQ S2_QAT, auto Drive sync!):
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v7_enwik9.py --dataset enwik9 --layers 8 --vocab 4096 --batch-size 128

# 3. Ultra-Fast 6L or BPE-8192 enwik9 Variant (replace flags with the fastest sub-10m/ep winner from Step 1!):
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v7_enwik9.py --dataset enwik9 --layers 8 --vocab 8192 --batch-size 128

# (Legacy v6.3 enwik8 zero-shot quantization audit on saved 10.17 MB Drive float checkpoint):
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v6_breakthrough.py \
    --quant-audit --resume-ckpt /content/drive/MyDrive/solomon_hybrid_v61_ckpts/solomon_v61_main_best.npz
```

## Research Reports (Swarm Theory & Empirical Kill-Switches)

- **[Phase I — `cmix-neif-brainfreeze` Autopsy & Breakthrough Theory](docs/hutter_prize_breakthrough_theory.md):** First-principles dissection of the Dec 2026 #1 LTCB / Hutter Prize solution (`92.38 MB` HP / `88.87 MB` LTCB) and clean-slate theoretical synthesis.
- **[Phase II — `SOLOMON-HYBRID` Monograph & 3-Bucket Brick-Wall Proof](docs/solomon_hybrid_phase2_monograph.md):** Rigorous cross-field kill log, `~76–78 MB` information-theoretic floor derivation, 7-gate hardware/math sign-off, and Tier-1 implementation plan.
- **[Stages S0, S1 & S2 — Verified Silicon & Live TPU `enwik8`/`enwik9` Empirical Report](docs/s0_s1_empirical_results.md):** All real AVX2 C++20 microbenchmarks, 1M-step adversarial Potter-RLS SPD proof, 0-ULP GCC/Clang/JAX determinism check, and live TPU `v5e-1` runs (`v1`–`v6.3` + `v7 TURBO-MXU` pivot).

## Repository Structure

| Directory | Contents | Verified Status |
| --- | --- | --- |
| `docs/` | Phase I, Phase II, and Stage S0/S1/S2 markdown monographs & live TPU empirical reports | Complete |
| `s0_silicon/` | `detmath.hpp`, `s0_bench.cpp` — AVX2 `W6A7 4×1` (`20.4–22.5 MAC/cyc`, `0` sat errors), `1M`-step Stabilized Potter-RLS (`0` NaNs vs naive Woodbury crash @ step `2,244`), Sparse-PV `SWA1024`, `3 GiB` `64`-way prefetch (`4.7×` MLP), `B=64` FWHT (`0x09a2b284aa11d00d` GCC == Clang == JAX), `CDF-24` rANS | **100% PASS** (GCC 13.3 + Clang 18.1) |
| `s1_enwik8/` | `s1c_miniphy_v2_tfidf.cpp` (`-765.8 KB` `gzip-1`, `100%` bit-exact bijection), `s1a_hpyp_dense_verify.cpp` (`2.21–2.40 bpb` in `120 MiB`), `s1_skip_curve.cpp` (safe `m ≥ 48 B`), `s1_rls_lofi_w2part.py` (`BONG/LoFi` `2.15×` SGD), `s1d_w2part_verify.py` (Böhning Cholesky `W_2-part` `η = 2.38×`) | **100% PASS** on real `enwik8` |
| `tpu_v5e/` | **`v7 TURBO-MXU` (`enwik9`-native):** `solomon_v7_turbo.py` (128-lane MXU `d=512, H=4×128, mlp=1536`, native Pallas `SplashAttention` MQA + `LocalMask` + `SegmentIds`, Cut-Cross-Entropy chunked LM head, BF16 `ReLU²` MLP, BF16-MXU `FWHT-64`, exact Spike-and-Laplace $H_2(p_0)$ `EC-LSQ`), `run_v7_enwik9.py` (async double-buffered `< 250 MB` HBM `enwik9` streamer + `--bench-only` 13-config roofline sweep + Drive sync), `miniphy_onion_v7.cpp`, `bpe_codec_v7.cpp` (`V=4096/8192`), `extract_hpyp_tok_v7.cpp` (compact `16 B/tok` `BAYES-RAM`), `test_v7_cpu.py` (`7/7` PASS) — plus `v6.3` `enwik8` archive (`solomon_v6_model.py`, `run_v6_breakthrough.py`) | **`v7` C++20 + `7/7` JAX Proofs 100% PASS**; live `v6.1` hit **`0.81352 bpb` (`10.169 MB`) BF16** & `v6.3` `EC-LSQ` hit `1.03948 bpb` (`3.306 MB` rANS, `0` NaN)! |

## Reproducing Stage S0 & Pre-Flight Locally (x86-64 AVX2)

```bash
# Stage S0: AVX2 silicon, 1M-step Potter-RLS SPD & determinism benchmark
g++ -O3 -std=c++20 -mavx2 -ffp-contract=off -mrecip=none -fno-math-errno -fno-builtin \
  s0_silicon/s0_bench.cpp -o /tmp/s0_bench && taskset -c 0 /tmp/s0_bench

# Stage S2-v7 TURBO-MXU Pre-Flight: SplashAttention (2xJIT + fused_bwd), 21.5M causality, Cut-CE parity, 8L streaming, Spike-Laplace EC-LSQ & async wrap-slicer
python3 tpu_v5e/test_v7_cpu.py
```
