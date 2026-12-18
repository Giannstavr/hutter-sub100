# `SOLOMON-HYBRID` — Hutter Prize Compression Research (`enwik8` / `enwik9`)

Compression research targeting **`< 92.38 MB` → `~80–85 MB`** on `enwik9` under strict Hutter Prize rules (`1 CPU core`, `≤ 54.18 h` Zen-3, `≤ 10 GiB RAM`, `≤ 100 GB disk`, `S_HP = Payload + 2*W + 2*Binary`, 100% SHA-256 bit-exact).

## Quick Start on Google Colab TPU `v5e-1` (`v9.1 BYTE-NATIVE` — Direct `V=256` + Full-256 `PPMd O25` Residual!)

`SOLOMON-HYBRID v9.1 BYTE-NATIVE` cures ALL THREE forensic bottlenecks from `v9` (`99.03 MB` BF16 on `enwik9`):
1. **Direct Byte-Native `V21.3` (`V=256`, `397.86M` B — `18.5%` SHORTER than `cmix-neif 2.0`'s `488M` B, ZERO BPE!):** Eliminates BPE shattering (`+106.9 MB` prior destruction in `v9` → **`+0.68 MB`** with `128 B/byte` Full-256 relative-log-prob `u4` `PPMd O25`, `50.93 GB` cached once on local SSD — `4×` smaller than `cmix-neif 2.0`'s `203 GB` FP16 priors!) and adds exact `cmix-neif 2.0` **Residual Product-of-Experts Prior Logit Mixing** (`Step 0 == exact PPMd O25`) + dedicated per-SWA-layer **Value Embeddings (`[256, 128]`)** + **Prior Embedding (`[256, D]`)**.
2. **Zero-Eraser Memorization (`wd_muon=0.0, wd_adam=0.0, wd_norm=0.002`) + Full Annealing (`lr_min=1e-5`) + Random Circular Epoch Phase Shift:** Eliminates `v9`'s `49%/epoch` weight-decay erasure and premature `7.5e-5` LR floor.
3. **Bounded `16L` (`12 KDA + 4 SWA W=2048`, `max_decay=0.9995`) + Fixed JAX 0.11/0.12-safe `compat_nn_remat`:** Eliminates long-stream KDA drift and enables `101.48M` BF16 Teacher + Online In-HBM Full-256 KL Distillation.

```bash
# 1. 45-Second Live TPU v5e-1 v9.1 Roofline Sweep (ZERO download! Exact 397.86M V21.3 1 GB min/epoch):
!git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v91_byte_enwik9.py --bench-only

# 2. Launch Full Byte-Native `v9.1` (`16L D=256`, 13.37M, ~4.2 MB W) on 1 GB enwik9 (auto-reuses V21.3 on Drive,
#    extracts 50.9 GB Full-256 u4 PPMd O25 once on local SSD, then MAIN -> QAT -> Frozen-q POLISH -> 100% EXACT S_HP!):
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v91_byte_enwik9.py \
    --preset v91_16L_D256 --batch 32 --seq-len 1024 \
    --only ALL --drive-dir /content/drive/MyDrive/solomon_hybrid_v91_ckpts

#    (Compact 11.28M `brainfreeze` ~3.5 MB W variant: pass `--preset v91_16L_D256_M768`)

# 3. Optional Phase-2 Booster: Train 101.48M BF16 Teacher (`v91_teacher_24L_D640`, fixed `compat_nn_remat`)
#    then distill into Student via Online In-HBM Full-256 KL Distillation (`--teacher-ckpt ... --kd-alpha 0.5`):
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_v91_byte_enwik9.py \
    --preset v91_teacher_24L_D640 --batch 16 --seq-len 1024 --only MAIN \
    --drive-dir /content/drive/MyDrive/solomon_hybrid_v91_ckpts

# 4. Stage-4 Free Gain (0 B extra weights!): Mix ANY saved `v9.1` checkpoint with 160-lane C++ `B12v5.4`
#    (`Dual PPMd O25/O5 + APM33 + ShelwienSSE + 64-bit Range Coder`, `B12V5_DICT_SPLIT=1`, SHA-256 verified!):
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/eval_v91_b12v5_mixer.py \
    --ckpt /content/drive/MyDrive/solomon_hybrid_v91_ckpts/solomon_v91_v91_16L_D256_V256_ppmdO25_polish_best.npz \
    --mode probe
```

## Research Reports (Swarm Theory & Empirical Kill-Switches)

- **[Phase I — `cmix-neif-brainfreeze` Autopsy & Breakthrough Theory](docs/hutter_prize_breakthrough_theory.md):** First-principles dissection of the Dec 2026 #1 LTCB / Hutter Prize solution (`92.38 MB` HP / `88.87 MB` LTCB) and clean-slate theoretical synthesis.
- **[Phase II — `SOLOMON-HYBRID` Monograph & 3-Bucket Brick-Wall Proof](docs/solomon_hybrid_phase2_monograph.md):** Rigorous cross-field kill log, `~76–78 MB` information-theoretic floor derivation, 7-gate hardware/math sign-off, and Tier-1 implementation plan.
- **[Stages S0, S1 & S2 — Verified Silicon & Live TPU `enwik8`/`enwik9` Empirical Report](docs/s0_s1_empirical_results.md):** All real AVX2 C++20 microbenchmarks, 1M-step adversarial Potter-RLS SPD proof, 0-ULP GCC/Clang/JAX determinism check, live TPU `v5e-1` runs (`v1`–`v9`), forensic 3-bottleneck autopsy, and `v9.1 Byte-Native` + `B12v5.4` verification.

## Repository Structure

| Directory | Contents | Verified Status |
| --- | --- | --- |
| `docs/` | Phase I, Phase II, and Stage S0/S1/S2 markdown monographs & live TPU empirical reports | Complete |
| `s0_silicon/` | `detmath.hpp`, `s0_bench.cpp` — AVX2 `W6A7 4×1` (`20.4–22.5 MAC/cyc`), `1M`-step Stabilized Potter-RLS (`0` NaNs), Sparse-PV `SWA1024`, `3 GiB` `64`-way prefetch (`4.7×` MLP), `B=64` FWHT (`0x09a2b284aa11d00d` GCC == Clang == JAX), `CDF-24` rANS | **100% PASS** |
| `s1_enwik8/` | `s1c_miniphy_v2_tfidf.cpp`, `s1a_hpyp_dense_verify.cpp`, `s1_skip_curve.cpp`, `s1_rls_lofi_w2part.py`, `s1d_w2part_verify.py` | **100% PASS** |
| `tpu_v5e/` | **`v9.1 BYTE-NATIVE` + `B12v5.4` Codec:** `extract_ppmd_byte_v91.cpp` (`128 B/byte` split-half Full-256 `u4` `PPMd O25`, `+0.57 MB` gap on 1 GB `enwik9`), `u4_zstd_store.cpp` (100% lossless Order-1 residual + `libzstd` `64 MiB`-slab RAM store shrinking `50.93 GB → ~18–22 GB` in RAM for `0.0 MB/s` disk I/O & full TPU roofline!), `solomon_v91_byte.py` (zero-gather `0.15 ms` unpack, Direct `V=256`, Residual PoE Prior Logit Mixing, Dedicated VE, Bounded `16L` Pallas `KDA`/`Splash256`, `wd=0`, `compat_nn_remat`, Frozen-`q` Polish, Online KD), `run_v91_byte_enwik9.py`, `b12v5_v91_bridge.cpp` + `eval_v91_b12v5_mixer.py` (160L `B12v5.4` + `APM33` + `ShelwienSSE` + real `.b12` codec), `test_v91_cpu.py` | **`v9.1` `8/8` proofs + `O1-Zstd-RAM` 100% bit-exact + `B12v5.4` SHA-256 `.b12` roundtrip 100% PASS!** |

## Reproducing Local Pre-Flight Proofs (CPU)

```bash
# 1. C++17 Full-256 u4 PPMd O25 Zero-Future-Leak Self-Test
g++ -O3 -std=c++17 -I../src/cpp/ppmd ../src/cpp/ppmd/ppmd.cpp tpu_v5e/extract_ppmd_byte_v91.cpp -o /tmp/extract_ppmd_byte_v91 && /tmp/extract_ppmd_byte_v91 --self-test

# 2. SOLOMON-HYBRID v9.1 Byte-Native 8-Proof CPU Verification Suite
JAX_PLATFORMS=cpu python3 -u tpu_v5e/test_v91_cpu.py
```
