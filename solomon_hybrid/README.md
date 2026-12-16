# `SOLOMON-HYBRID` — Clean-Slate Bitter-Lesson Compression Research (`enwik8` / `enwik9`)

Clean-slate Bitter-Lesson compression architecture targeting `~80 MB` on `enwik9` under Hutter Prize rules (`1 CPU core`, `≤ 49.05 h` i7 / `54.18 h` Zen-3, `≤ 10 GiB RAM`, `≤ 100 GB disk`, `S = |comp9| + |archive9|`), derived through two full rounds of adversarial multi-agent theory & empirical kill-switch verification.

## Quick Start on Google Colab (`v7.2 TURBO-MXU` — Hadamard-Basis Discrete-Laplace QAT + `K`-Expert Giant-RAM BONG!)

Run directly in a Google Colab cell (auto-detects **TPU `v5e-1` / `v6e-1` BF16 w/ native Pallas `SplashAttention-256` MQA**, **GPU T4/L4/A100/H100 w/ Block-128 Banded SWA**, or **CPU**; mirrors every strict-best float & EC-LSQ checkpoint, W6 export, BPE merge table, and summary JSON directly to mounted Google Drive via `--drive-dir auto`!):

```bash
# 1. 45-Second Live TPU v5e-1 v7.2 QAT & Splash256 Speedup Sweep (ZERO download! Measures 1GB & 500MB QAT cycle time):
!git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v7_enwik9.py --bench-only

# 2. Zero-Retraining Giant-RAM K=32 Topic-Routed Online BONG Eval directly on saved 96.917 MB Drive BF16 checkpoint (~3 min):
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v7_enwik9.py \
    --dataset enwik9 --layers 6 --vocab 8192 --only EVAL --bong-experts 32 \
    --resume-ckpt /content/drive/MyDrive/solomon_hybrid_v7_ckpts/solomon_v7_enwik9_main_best_v71_6L_V8K.npz \
    --run-tag eval_bf16_bong32

# 3. Launch v7.2 Move-1 Hadamard-Basis Unimodal Discrete-Laplace S2_QAT directly from saved 96.917 MB Drive BF16 checkpoint
#    (ZERO float retraining! Cures v7.1's 4.5%-zero repulsion bug, ~4.2m per 500 MB QAT cycle, + K=32 online BONG eval!):
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v7_enwik9.py \
    --dataset enwik9 --layers 6 --vocab 8192 --only S2_QAT --bong-experts 32 \
    --resume-ckpt /content/drive/MyDrive/solomon_hybrid_v7_ckpts/solomon_v7_enwik9_main_best_v71_6L_V8K.npz \
    --run-tag v72_dlap_6L_V8K
```

## Research Reports (Swarm Theory & Empirical Kill-Switches)

- **[Phase I — `cmix-neif-brainfreeze` Autopsy & Breakthrough Theory](docs/hutter_prize_breakthrough_theory.md):** First-principles dissection of the Dec 2026 #1 LTCB / Hutter Prize solution (`92.38 MB` HP / `88.87 MB` LTCB) and clean-slate theoretical synthesis.
- **[Phase II — `SOLOMON-HYBRID` Monograph & 3-Bucket Brick-Wall Proof](docs/solomon_hybrid_phase2_monograph.md):** Rigorous cross-field kill log, `~76–78 MB` information-theoretic floor derivation, 7-gate hardware/math sign-off, and Tier-1 implementation plan.
- **[Stages S0, S1 & S2 — Verified Silicon & Live TPU `enwik8`/`enwik9` Empirical Report](docs/s0_s1_empirical_results.md):** All real AVX2 C++20 microbenchmarks, 1M-step adversarial Potter-RLS SPD proof, 0-ULP GCC/Clang/JAX determinism check, and live TPU `v5e-1` runs (`v1`–`v7.1` full `1,000 MB enwik9` `96.917 MB` BF16 + `v7.2` Move-1).

## Repository Structure

| Directory | Contents | Verified Status |
| --- | --- | --- |
| `docs/` | Phase I, Phase II, and Stage S0/S1/S2 markdown monographs & live TPU empirical reports | Complete |
| `s0_silicon/` | `detmath.hpp`, `s0_bench.cpp` — AVX2 `W6A7 4×1` (`20.4–22.5 MAC/cyc`, `0` sat errors), `1M`-step Stabilized Potter-RLS (`0` NaNs vs naive Woodbury crash @ step `2,244`), Sparse-PV `SWA1024`, `3 GiB` `64`-way prefetch (`4.7×` MLP), `B=64` FWHT (`0x09a2b284aa11d00d` GCC == Clang == JAX), `CDF-24` rANS | **100% PASS** (GCC 13.3 + Clang 18.1) |
| `s1_enwik8/` | `s1c_miniphy_v2_tfidf.cpp` (`-765.8 KB` `gzip-1`, `100%` bit-exact bijection), `s1a_hpyp_dense_verify.cpp` (`2.21–2.40 bpb` in `120 MiB`), `s1_skip_curve.cpp` (safe `m ≥ 48 B`), `s1_rls_lofi_w2part.py` (`BONG/LoFi` `2.15×` SGD), `s1d_w2part_verify.py` (Böhning Cholesky `W_2-part` `η = 2.38×`) | **100% PASS** on real `enwik8` |
| `tpu_v5e/` | **`v7.2 TURBO-MXU` (`enwik9`-native):** `solomon_v7_turbo.py` (128-lane MXU `d=512, H=4×128, mlp=1536`, Pallas `SplashAttention-256` MQA + `fused_bwd` + BF16 NeoX RoPE, Zero-Scatter Convex $P_{\text{mix}}$, Hadamard-basis `W~ = H_64 W` QAT, `128×128` `diag(H64,H64)` MXU FWHT, pure-BF16 `@jax.custom_vjp` `ste_quant_act`, Exact Unimodal Discrete Laplace `EC-LSQ`), `run_v7_enwik9.py` (async double-buffered `enwik9` streamer, half-epoch continuous QAT cycling, Giant-RAM `K`-expert Voronoi+RBF online `BONG/LoFi`, `--only EVAL`, Drive sync), `miniphy_onion_v7.cpp`, `bpe_codec_v7.cpp`, `extract_hpyp_tok_v7.cpp`, `test_v7_cpu.py` (`9/9` PASS) | **Live `v7.1` FULL `enwik9` hit `0.77533 bpb` (`96.917 MB` BF16!) at `8m21s/ep` (`40.7%` MFU); `v7.2` `9/9` proofs + 5-gate E2E 100% PASS!** |

## Reproducing Stage S0 & Pre-Flight Locally (x86-64 AVX2)

```bash
# Stage S0: AVX2 silicon, 1M-step Potter-RLS SPD & determinism benchmark
g++ -O3 -std=c++20 -mavx2 -ffp-contract=off -mrecip=none -fno-math-errno -fno-builtin \
  s0_silicon/s0_bench.cpp -o /tmp/s0_bench && taskset -c 0 /tmp/s0_bench

# Stage S2-v7.2 TURBO-MXU Pre-Flight: 9/9 proofs (FWHT-128x128, custom_vjp A7, Splash256-fbwd, 21.1M causality, Convex P_mix, 8L streaming, Discrete Laplace Zero-Repulsion, Hadamard-Basis equivalence, K-expert BONG causality & non-forgetting)
python3 tpu_v5e/test_v7_cpu.py
```
