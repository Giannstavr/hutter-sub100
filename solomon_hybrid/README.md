# `SOLOMON-HYBRID` — Clean-Slate Bitter-Lesson Compression Research (`enwik8` / `enwik9`)

Clean-slate Bitter-Lesson compression architecture targeting `~80 MB` on `enwik9` under Hutter Prize rules (`1 CPU core`, `≤ 49.05 h` i7 / `54.18 h` Zen-3, `≤ 10 GiB RAM`, `≤ 100 GB disk`, `S = |comp9| + |archive9|`), derived through two full rounds of adversarial multi-agent theory & empirical kill-switch verification.

## Quick Start on Google Colab (Real-Time Live Progress!)

Run directly in a Google Colab cell (auto-detects **Tesla T4 FP16**, **L4 / A100 / H100 BF16**, **TPU v5e-1 / v6e-1 BF16**, or **CPU**; pins Colab's CUDA/TPU `jaxlib`; runs **v5 Stage S2 Full-100M `enwik8` MDL** with **NO val split**, real strictly-causal `r = 4` chunking [`T = 2048 B` context!], 5-way `u8` `BAYES-RAM`, sparsity-invariant active-sigma `W6A7` RD-QAT targeting `<= 2.4 MB/copy`, exact full-`100M` sweep, and 1-pass strictly-causal online `BONG/LoFi`!):

```bash
# Already cloned runtime (reuses cached ./data/ automatically!):
!git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_s1_neural_live.py

# Fresh runtime:
!git clone https://github.com/Giannstavr/hutter-sub100.git
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_s1_neural_live.py
```

Useful CLI modes:
```bash
# 45-second v5 r=4 Roofline & OOM-safety sweep (1-loop, 3-loop, QAT)
!git -C hutter-sub100 pull && python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_s1_neural_live.py --bench-only

# Longer Stage S2 convergence run (6,400 steps = 8.4 epochs over ALL 100M bytes + 2,400 RD-QAT steps!)
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_s1_neural_live.py --steps 6400 --qat-steps 2400

# Run only 1-loop + QAT + exact 100M sweep + online BONG/LoFi
!python -u hutter-sub100/solomon_hybrid/tpu_v5e/run_s1_neural_live.py --only S2_1LOOP,S2_QAT --steps 6400 --qat-steps 2400
```

## Research Reports (Swarm Theory & Empirical Kill-Switches)

- **[Phase I — `cmix-neif-brainfreeze` Autopsy & Breakthrough Theory](docs/hutter_prize_breakthrough_theory.md):** First-principles dissection of the Dec 2026 #1 LTCB / Hutter Prize solution (`92.38 MB` HP / `88.87 MB` LTCB) and clean-slate theoretical synthesis.
- **[Phase II — `SOLOMON-HYBRID` Monograph & 3-Bucket Brick-Wall Proof](docs/solomon_hybrid_phase2_monograph.md):** Rigorous cross-field kill log, `~76–78 MB` information-theoretic floor derivation, 7-gate hardware/math sign-off, and Tier-1 implementation plan.
- **[Stages S0 & S1 — Verified Silicon & Real-`enwik8` Empirical Report](docs/s0_s1_empirical_results.md):** All real AVX2 C++20 microbenchmarks, 1M-step adversarial Potter-RLS SPD proof, 0-ULP GCC/Clang/JAX determinism check, and real `100 MB` `enwik8` kill-switches.

## Repository Structure

| Directory | Contents | Verified Status |
| --- | --- | --- |
| `docs/` | Phase I, Phase II, and Stage S0/S1 markdown monographs & empirical reports | Complete |
| `s0_silicon/` | `detmath.hpp`, `s0_bench.cpp` — AVX2 `W6A7 4×1` (`20.4–22.5 MAC/cyc`, `0` sat errors), `1M`-step Stabilized Potter-RLS (`0` NaNs vs naive Woodbury crash @ step `2,244`), Sparse-PV `SWA1024`, `3 GiB` `64`-way prefetch (`4.7×` MLP), `B=64` FWHT (`0x09a2b284aa11d00d` GCC == Clang == JAX), `CDF-24` rANS | **100% PASS** (GCC 13.3 + Clang 18.1) |
| `s1_enwik8/` | `s1c_miniphy_v2_tfidf.cpp` (`-765.8 KB` `gzip-1`, `100%` bit-exact bijection), `s1a_hpyp_dense_verify.cpp` (`2.21–2.40 bpb` in `120 MiB`), `s1_skip_curve.cpp` (safe `m ≥ 48 B`), `s1_rls_lofi_w2part.py` (`BONG/LoFi` `2.15×` SGD), `s1d_w2part_verify.py` (Böhning Cholesky `W_2-part` `η = 2.38×`) | **100% PASS** on real `enwik8` |
| `tpu_v5e/` | `solomon_jax_model.py` (`7.76M` unique params = `2.28 MB @ 2.35 bpp`, `nn.remat`, FP16/BF16 safe), `run_s1_neural_live.py` (unbuffered real-time runner), `extract_hpyp_hier.cpp`, `bpe_byte_kd.py`, `nres_tuner.py`, `test_solomon_jax_cpu.py` (`7/7` PASS), `SOLOMON_HYBRID_Colab_GPU_TPU.ipynb` | **7/7 CPU Pre-Flight PASS**; ready for Colab GPU/TPU |

## Reproducing Stage S0 & S1 Locally (x86-64 AVX2)

```bash
# Stage S0: AVX2 silicon, 1M-step Potter-RLS SPD & determinism benchmark
g++ -O3 -std=c++20 -mavx2 -ffp-contract=off -mrecip=none -fno-math-errno -fno-builtin \
  s0_silicon/s0_bench.cpp -o /tmp/s0_bench && taskset -c 0 /tmp/s0_bench

# Stage S1-PreFlight: Universal BF16/FP16/remat/QAT JAX unit tests (CPU)
python3 tpu_v5e/test_solomon_jax_cpu.py
```
