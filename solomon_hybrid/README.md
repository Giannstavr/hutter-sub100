# `SOLOMON-HYBRID` — Clean-Slate Bitter-Lesson Compression Research (`enwik8` / `enwik9`)

Clean-slate Bitter-Lesson compression architecture targeting `~80 MB` on `enwik9` under Hutter Prize rules (`1 CPU core`, `≤ 49.05 h` i7 / `54.18 h` Zen-3, `≤ 10 GiB RAM`, `≤ 100 GB disk`, `S = |comp9| + |archive9|`), derived through two full rounds of adversarial multi-agent theory & empirical kill-switch verification.

## Quick Start on Google Colab (Real-Time Live Progress + Auto Google Drive Persistence!)

Run directly in a Google Colab cell (auto-detects **Tesla T4 FP16**, **L4 / A100 / H100 BF16**, **TPU v5e-1 / v6e-1 BF16**, or **CPU**; pins Colab's CUDA/TPU `jaxlib`; mirrors every strict-best float & QAT checkpoint, W6 export, BPE merge table, and summary JSON directly to mounted Google Drive via `--drive-dir auto`!):

```bash
# 1. enwik8 HP/LTCB Push — EC-LSQ W6A7 directly from saved 10.17 MB Drive float model (NO float retraining!):
!git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v6_breakthrough.py \
    --only S2_QAT --resume-ckpt /content/drive/MyDrive/solomon_hybrid_v61_ckpts/solomon_v61_main_best.npz \
    --w6-step-mult 0.24 --rate-lambda 0.28 --run-tag ecls_lam028

# 2. enwik9-Calibrated Low-Distortion Anchor — EC-LSQ W6A7 at enwik9's true 2*W/1GB rate weight:
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v6_breakthrough.py \
    --only S2_QAT --resume-ckpt /content/drive/MyDrive/solomon_hybrid_v61_ckpts/solomon_v61_main_best.npz \
    --w6-step-mult 0.20 --rate-lambda 0.08 --run-tag ecls_enwik9_lam008

# 3. 45s Zero-Shot Quantization Audit on any float OR EC-LSQ checkpoint (NO retraining!):
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v6_breakthrough.py \
    --quant-audit --resume-ckpt /content/drive/MyDrive/solomon_hybrid_v61_ckpts/solomon_v61_main_best.npz

# 4. Full from-scratch 100M enwik8 Infinite-Epoch Streaming Run (S2_MAIN + S2_QAT EC-LSQ, auto Drive sync):
!git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v6_breakthrough.py
```

## Research Reports (Swarm Theory & Empirical Kill-Switches)

- **[Phase I — `cmix-neif-brainfreeze` Autopsy & Breakthrough Theory](docs/hutter_prize_breakthrough_theory.md):** First-principles dissection of the Dec 2026 #1 LTCB / Hutter Prize solution (`92.38 MB` HP / `88.87 MB` LTCB) and clean-slate theoretical synthesis.
- **[Phase II — `SOLOMON-HYBRID` Monograph & 3-Bucket Brick-Wall Proof](docs/solomon_hybrid_phase2_monograph.md):** Rigorous cross-field kill log, `~76–78 MB` information-theoretic floor derivation, 7-gate hardware/math sign-off, and Tier-1 implementation plan.
- **[Stages S0, S1 & S2 — Verified Silicon & Live TPU `enwik8` Empirical Report](docs/s0_s1_empirical_results.md):** All real AVX2 C++20 microbenchmarks, 1M-step adversarial Potter-RLS SPD proof, 0-ULP GCC/Clang/JAX determinism check, and real `100 MB` `enwik8` Stage S1/S2 live TPU `v5e-1` runs (`v1`–`v6.3`).

## Repository Structure

| Directory | Contents | Verified Status |
| --- | --- | --- |
| `docs/` | Phase I, Phase II, and Stage S0/S1/S2 markdown monographs & live TPU empirical reports | Complete |
| `s0_silicon/` | `detmath.hpp`, `s0_bench.cpp` — AVX2 `W6A7 4×1` (`20.4–22.5 MAC/cyc`, `0` sat errors), `1M`-step Stabilized Potter-RLS (`0` NaNs vs naive Woodbury crash @ step `2,244`), Sparse-PV `SWA1024`, `3 GiB` `64`-way prefetch (`4.7×` MLP), `B=64` FWHT (`0x09a2b284aa11d00d` GCC == Clang == JAX), `CDF-24` rANS | **100% PASS** (GCC 13.3 + Clang 18.1) |
| `s1_enwik8/` | `s1c_miniphy_v2_tfidf.cpp` (`-765.8 KB` `gzip-1`, `100%` bit-exact bijection), `s1a_hpyp_dense_verify.cpp` (`2.21–2.40 bpb` in `120 MiB`), `s1_skip_curve.cpp` (safe `m ≥ 48 B`), `s1_rls_lofi_w2part.py` (`BONG/LoFi` `2.15×` SGD), `s1d_w2part_verify.py` (Böhning Cholesky `W_2-part` `η = 2.38×`) | **100% PASS** on real `enwik8` |
| `tpu_v5e/` | `solomon_v6_model.py` (`15.88M` 8L unique streaming core, exact `SWA-KV` + `GLA-M` carry, **v6.3 Entropy-Constrained LSQ (`EC-LSQ`)** across all 61 quantized matrices with 0 B archive overhead, dead-column-safe smooth Charbonnier RD-QAT), `run_v6_breakthrough.py` (`v6.3` infinite-epoch plateau + Drive auto-sync + `--quant-audit` + seamless float→EC-LSQ resume + streaming `EXACT-100M` + Online `BONG/LoFi`), `bpe_codec_v6.cpp`, `extract_hpyp_tok_v6.cpp`, `test_v6_cpu.py` (`10/10` PASS) | **10/10 CPU Pre-Flight PASS**; live `v6.1` hit **`0.81352 bpb` (`10.169 MB`) BF16** & `v6.2` 13-mode audit proved `A7 = +0.0105 bpb` & FWHT `= -0.035 bpb`! |

## Reproducing Stage S0 & Pre-Flight Locally (x86-64 AVX2)

```bash
# Stage S0: AVX2 silicon, 1M-step Potter-RLS SPD & determinism benchmark
g++ -O3 -std=c++20 -mavx2 -ffp-contract=off -mrecip=none -fno-math-errno -fno-builtin \
  s0_silicon/s0_bench.cpp -o /tmp/s0_bench && taskset -c 0 /tmp/s0_bench

# Stage S2-v6.3 Pre-Flight: Exact 8L streaming parity, dead-column fix, granular quant, plateau & EC-LSQ 61-matrix proofs
python3 tpu_v5e/test_v6_cpu.py
```
