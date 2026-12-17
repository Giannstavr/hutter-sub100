# `SOLOMON-HYBRID` — Hutter Prize Compression Research (`enwik8` / `enwik9`)

Compression research targeting **`< 92.38 MB` → `~80–85 MB`** on `enwik9` under strict Hutter Prize rules (`1 CPU core`, `≤ 54.18 h` Zen-3, `≤ 10 GiB RAM`, `≤ 100 GB disk`, `S_HP = Payload + 2*W + 2*Binary`, 100% SHA-256 bit-exact).

## Quick Start on Google Colab TPU `v5e-1` (`v9 APEX` — Strategy A)

`SOLOMON-HYBRID v9 APEX` fuses the strongest verified components in this repository (**`V21.3` bit-exact structural preprocessor** + **C++17 `2 GiB PPMd O25` + `ExactSuffix` dual-prior** + **native Mosaic TPU Pallas `KDA` (`128×128` continuous state)**) with our TPU `v5e-1` rocket (**`Splash256` `W=2048` MQA SWA**, **QK-Norm**, **Value Embeddings**, **Logit Softcap**, **Block-2 `AttnRes`**, **Surgical `FastMuon`**, **Centered RMSNorm WD**, **Outlier-Clipping Per-Column EC-LSQ**, **Unsigned `U8` `ReLU²`**, **Stage 3 Frozen-`q` `Brainfreeze` Polish**, and **Online In-HBM Full-Vocab KL Distillation**):

```bash
# 1. 45-Second Live TPU v5e-1 v9 APEX Roofline Sweep (ZERO download! Exact 199.2M-tok V21.3 1 GB min/epoch):
!git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v9_apex_enwik9.py --bench-only

# 2. Launch Full Strategy A `v9 APEX` on 1 GB enwik9 (auto-reuses V21.3 on Drive or builds once, runs
#    bit-exact BPE-4096 + 2 GiB PPMd O25, then MAIN -> QAT -> Frozen-q POLISH -> 100% EXACT S_HP!):
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v9_apex_enwik9.py \
    --preset v9_12L_D256 --vocab 4096 --batch 32 --seq-len 1024 \
    --only ALL --drive-dir /content/drive/MyDrive/solomon_hybrid_v9_ckpts

# 3. Optional Phase-2 Booster: Train 104.5M BF16 Teacher (`v9_teacher_24L_D640`) then distill into Student
#    via Online In-HBM Full-Vocab Exact-KL Distillation (`--teacher-ckpt ... --kd-alpha 0.5`):
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v9_apex_enwik9.py \
    --preset v9_teacher_24L_D640 --vocab 4096 --batch 16 --seq-len 1024 --only MAIN \
    --drive-dir /content/drive/MyDrive/solomon_hybrid_v9_ckpts
```

## Research Reports (Swarm Theory & Empirical Kill-Switches)

- **[Phase I — `cmix-neif-brainfreeze` Autopsy & Breakthrough Theory](docs/hutter_prize_breakthrough_theory.md):** First-principles dissection of the Dec 2026 #1 LTCB / Hutter Prize solution (`92.38 MB` HP / `88.87 MB` LTCB) and clean-slate theoretical synthesis.
- **[Phase II — `SOLOMON-HYBRID` Monograph & 3-Bucket Brick-Wall Proof](docs/solomon_hybrid_phase2_monograph.md):** Rigorous cross-field kill log, `~76–78 MB` information-theoretic floor derivation, 7-gate hardware/math sign-off, and Tier-1 implementation plan.
- **[Stages S0, S1 & S2 — Verified Silicon & Live TPU `enwik8`/`enwik9` Empirical Report](docs/s0_s1_empirical_results.md):** All real AVX2 C++20 microbenchmarks, 1M-step adversarial Potter-RLS SPD proof, 0-ULP GCC/Clang/JAX determinism check, live TPU `v5e-1` runs (`v1`–`v8`), `_H64x2_NP` `27,122×` TPU backward-bug discovery & fix, and `v9 APEX` verification.

## Repository Structure

| Directory | Contents | Verified Status |
| --- | --- | --- |
| `docs/` | Phase I, Phase II, and Stage S0/S1/S2 markdown monographs & live TPU empirical reports | Complete |
| `s0_silicon/` | `detmath.hpp`, `s0_bench.cpp` — AVX2 `W6A7 4×1` (`20.4–22.5 MAC/cyc`), `1M`-step Stabilized Potter-RLS (`0` NaNs), Sparse-PV `SWA1024`, `3 GiB` `64`-way prefetch (`4.7×` MLP), `B=64` FWHT (`0x09a2b284aa11d00d` GCC == Clang == JAX), `CDF-24` rANS | **100% PASS** |
| `s1_enwik8/` | `s1c_miniphy_v2_tfidf.cpp`, `s1a_hpyp_dense_verify.cpp`, `s1_skip_curve.cpp`, `s1_rls_lofi_w2part.py`, `s1d_w2part_verify.py` | **100% PASS** |
| `tpu_v5e/` | **`v9 APEX` (Strategy A):** `extract_ppmd_tok_v9.cpp` (strictly causal C++17 `PPMd O25` + `PPMd`-byte-filtered Token-O2/O1 + 64-tok `ExactSuffix`), `solomon_v9_apex.py` (3:1 native Mosaic TPU Pallas `KDA` + `Splash256` SWA `W=2048` + ValueEmb + QK-Norm + Softcap + Block-2 AttnRes + Surgical `FastMuon` + Centered Norm-WD + Outlier-Clipping EC-LSQ + `U8 ReLU²` + Stage 3 Frozen-`q` Polish + Online Full-Vocab KD), `run_v9_apex_enwik9.py`, `test_v9_cpu.py` (`8/8` proofs), plus `v8`/`v7` baselines & Move 2C Neural-RAM (`neural_ram_v8.cpp`) | **`v9 APEX` `8/8` CPU proofs + C++ `FutureLeak=0` + Full `V21.3->MAIN->QAT->POLISH->EVAL` E2E 100% PASS!** |

## Reproducing Local Pre-Flight Proofs (CPU)

```bash
# 1. C++17 PPMd O25 + ExactSuffix Zero-Future-Leak Self-Test
g++ -O3 -std=c++17 -I../src/cpp/ppmd ../src/cpp/ppmd/ppmd.cpp tpu_v5e/extract_ppmd_tok_v9.cpp -o /tmp/extract_ppmd_tok_v9 && /tmp/extract_ppmd_tok_v9 --self-test

# 2. SOLOMON-HYBRID v9 APEX 8-Proof CPU Verification Suite
JAX_PLATFORMS=cpu python3 -u tpu_v5e/test_v9_cpu.py
```
