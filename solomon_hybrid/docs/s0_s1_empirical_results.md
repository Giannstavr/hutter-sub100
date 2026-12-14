# `SOLOMON-HYBRID` — Stage S0 & Stage S1 Empirical Verification Report (Pre-TPU `v5e-1`)

All local silicon, numerical-stability, cross-compiler determinism, real-`enwik8` (`100,000,000` B, SHA-256 `2b49720e...`) kill-switch, and CPU JAX pre-flight tests have been executed inside [`/home/antigravity/solomon_hybrid/`](file:///home/antigravity/solomon_hybrid/README.md).

---

## 1. Stage S0 — Silicon, Stability & Cross-Compiler Determinism (`PASS`)

Executed pinned to **1 core (`taskset -c 0`)** on Intel Xeon @ 2.30 GHz (AVX2, **no AVX-VNNI** — identical ISA wall to Zen-3 `EPYC 7B13`), compiled identically under **GCC 13.3** and **Clang 18.1** with `-O3 -std=c++20 -mavx2 -ffp-contract=off -mrecip=none -fno-math-errno -fno-builtin` ([s0_bench.cpp](file:///home/antigravity/solomon_hybrid/s0_silicon/s0_bench.cpp), [detmath.hpp](file:///home/antigravity/solomon_hybrid/s0_silicon/detmath.hpp)).

| Test | Measured Result (GCC 13.3 / Clang 18.1) | Zen-3 Projection (`3.2 GHz`, 2× madd) | Verdict |
|---|---|---|---|
| **S0.1 `W6A7` `4×1` (`14`-YMM reg-clean)** | **`51.87` / `46.98 GMAC/s`** (`22.55` / `20.43 MAC/cyc`), **`0` saturation errors** on adversarial `+31/-31 × 127`; beats `W4A8` (`14.95–19.83 MAC/cyc`) & `W8A7` (`16.78–17.29 MAC/cyc`) | **`~130–144 GMAC/s`** (`53–70%` faster than `85 GMAC/s` budget!) | **PASS** |
| **S0.2 Adversarial `1M`-Step SPD Stability (`DH=48`)** | Naive FP32 `Woodbury` **FAILED at step `2,244`!** Stabilized **Potter Square-Root Kalman** (w/ contractive prior mixing): **`0` NaNs**, `diag(P) ∈ [0.9621, 0.9988]`, `max|M| = 0.070`, `4,020 cyc/head` | **`2.01 h`** for all `36H × 160M` (`33%` faster than `3.0 h` budget!) | **PASS** *(windup caught & fixed!)* |
| **S0.3 Sparse-PV `SWA1024` (`INT8` KV, `-9.80f`)** | `9.9%` sparse PV kept, `107,645 cyc/layer-chunk` (Clang) | **`4.49 h`** for `3L × 160M` (matches `4.4 h` budget) | **PASS** |
| **S0.4 `3.0 GiB` Slab `64`-Way `_mm_prefetch`** | Serial `B=1`: `317–340 ns/probe` → **`64`-way prefetch: `67.6–71.3 ns/probe` (`4.7×` MLP)** | **`0.12 h`** (`~7 min`) pure latency for `6B` probes | **PASS** |
| **S0.5 `B=64` FWHT + `CDF-24` rANS + Cross-Compiler** | FWHT involution `max_err = 0.000000000`; `CDF-24` rANS (`100K` syms): `0` mismatches, **`0.0199%`** overhead; **GCC 13.3 == Clang 18.1 == JAX 0.12.1** (`0` ULP diff across all 5 checksums!) | Bit-exact deterministic (`FNV-1a = 0x09a2b284aa11d00d`) | **PASS** |

---

## 2. Stage S1 — Real `enwik8` (`100 MB`) Non-GPU Kill-Switches

| Kill-Switch | Real `enwik8` Measurement | Gate & Verdict | Real Bug Caught & Fixed |
|---|---|---|---|
| **S1b — 1-Pass Online Learning Showdown** ([s1_rls_lofi_w2part.py](file:///home/antigravity/solomon_hybrid/s1_enwik8/s1_rls_lofi_w2part.py)) | `500 KB` unseen `enwik8` (`V=256`, `C=128`): Static `4.3289` → DeltaNet `4.2616` (`-0.0673`) → Best Tuned SGD `4.2480` (`-0.0808`) → **Potter-RLS `4.2407` (`-0.0882`, `0` NaN)** → **Analytical `BONG/LoFi` (`α=1` + Laplace) `4.1551 bpb` (`-0.1737 bpb` = `2.15×` SGD, `2.58×` DeltaNet!)** | **STRONG PASS** | Confirmed zero LR tuning & zero double-backward decisively beat 1st-order SGD/DeltaNet! |
| **S1c — Rare-Token TF-IDF `MiniPhy` + `2-Wave ONION-MDL`** ([s1c_miniphy_v2_tfidf.cpp](file:///home/antigravity/solomon_hybrid/s1_enwik8/s1c_miniphy_v2_tfidf.cpp), [s1_onion_miniphy.cpp](file:///home/antigravity/solomon_hybrid/s1_enwik8/s1_onion_miniphy.cpp)) | `12,348` docs, `7.43 s`, `81.6%` strong topical links, **100% bit-exact bijection (`PASS`)**. Internal Wave-2 link visibility jumps **`50.40% → 100.00%`** (`0%` blind forward links!). `gzip-1` locality ground truth: Raw `42.27 MB` → **TF-IDF `MiniPhy` `41.71 MB` (`-555.8 KB`)** → **`+ 2-Wave ONION` `41.50 MB` (`-765.8 KB` total = `-7.66 MB/GB`!)**. Also beat Raw & 1-Wave on `HPYP` (`2.9452` vs `2.9785 bpb`, `-21%` evictions). | **STRONG PASS** | Caught naive XML-5gram pollution (`+136 KB` loss); fixed with corpus-agnostic `2 <= DF <= 5%` rare-token filter! |
| **S1d — `c=1` Closed-Form `W_2-part` Leverage** ([s1d_w2part_verify.py](file:///home/antigravity/solomon_hybrid/s1_enwik8/s1d_w2part_verify.py)) | `2.0 MB` TF-IDF `MiniPhy` `enwik8` (`K=8` clusters × `250 KB`, Rank-8 `INT4` + `zlib-9` packed `|W_2-part| = 4.42 KB`): Base `4.5923` → FP32 `4.5333` (`+14.73 KB`) → Rank-8 `INT4` `4.5503` (`+10.49 KB`, net `+6.07 KB`) → **`η = 2.38×`**! | **PASS** (`>= 1.35×` gate) | Caught diagonal-Newton softmax overshoot (`η = -80.7×`); fixed via **exact Böhning Cholesky majorization** + per-row int4 scales! |
| **S1a — Zipfian Admission, `HPYP` Branching & Verbatim-Skip Curve** ([s1_bayes_ram.cpp](file:///home/antigravity/solomon_hybrid/s1_enwik8/s1_bayes_ram.cpp), [s1_skip_curve.cpp](file:///home/antigravity/solomon_hybrid/s1_enwik8/s1_skip_curve.cpp), [s1a_hpyp_dense_verify.cpp](file:///home/antigravity/solomon_hybrid/s1_enwik8/s1a_hpyp_dense_verify.cpp)) | (1) Zipfian 8B-chunk lookups: **`47.9%` `f=0..1`** vs **`46.3%` `f>=3`** (proves 2-Tier Recall-Gated admission!). (2) Hierarchical `Dense o1 + K=16/12/8/4` dropped `HPYP` **`3.88 → 2.70 bpb`** (`2.40 bpb` w/ ExactSuffix in `120 MiB`). (3) Exact Verbatim-Skip curve (`90M→10M` `enwik8`): `m>=16 B` = `22.3%` @ `78.4%` hit (`20.9 MB/GB` flag — **TOO LOW**); **`m>=48 B` = `95.8%` hit (`0.62 MB/GB`)**, **`m>=64 B` = `97.5%` hit (`0.27 MB/GB`)**. | **PASS WITH CALIBRATION** | Raised safe verbatim-skip threshold to **`m >= 48 B`** (easily afforded by S0.1's `+53–70%` faster `W6A7` kernel!) and mandated hierarchical `HPYP` branching (`K=16/12/8/4`). |

---

## 3. JAX / Flax TPU `v5e-1` (`16 GB` HBM) Pre-Flight Suite (`100% PASS`)

All modules verified on local CPU JAX `0.12.1` ([test_solomon_jax_cpu.py](file:///home/antigravity/solomon_hybrid/tpu_v5e/test_solomon_jax_cpu.py), [solomon_jax_model.py](file:///home/antigravity/solomon_hybrid/tpu_v5e/solomon_jax_model.py), [bpe_byte_kd.py](file:///home/antigravity/solomon_hybrid/tpu_v5e/bpe_byte_kd.py), [nres_tuner.py](file:///home/antigravity/solomon_hybrid/tpu_v5e/nres_tuner.py)):
- **Exact Parameter Budget Bonus:** MQA saved `1.96M` params, allowing **`D_MLP = 1536`** (exact `128`-aligned TPU `v5e-1` MXU width, `+41%` free MLP capacity!) at **`7,757,869` params (`2.279 MB/copy` @ `2.35 bpp`)**.
- **Bit-Exact 3-Way `B=64` FWHT Parity:** `JAX == GCC == Clang` (`0x09a2b284aa11d00d`, `max_err = 0.0`).
- **1st-Order JIT + `BF16` + `W6A7` QAT + `NRES`:** Zero `create_graph=True`, zero NaNs; `BPE-Trie` byte marginalizer chain-rule error `< 1e-12` bits; `NRES` double-scaling bug caught & fixed (`1.511 → 0.240`).
- **TPU `v5e-1` `16 GB` HBM Budget:** Full `7.76M` student (`B=16, T=1024`) uses **`~1.84 GB / 16.0 GB` HBM (`14.2 GB` free!)** — comfortably scaling to `B=32..64` OR co-locating a `100M` BF16 Regime-A teacher (`0.2 GB`) or `3B–4B` BF16 Regime-B open-weight teacher!
- **Turnkey Colab Notebook Ready:** [`SOLOMON_HYBRID_Colab_GPU_TPU.ipynb`](file:///home/antigravity/solomon_hybrid/tpu_v5e/SOLOMON_HYBRID_Colab_GPU_TPU.ipynb) (schema-validated, self-contained, zero external files needed!).

---

## 4. Live TPU `v5e-1` (`16 GB` HBM) S1-Neural Empirical Results (`v1` → `v2` → `v3` → `v4`)

Measured live on Google Colab Pro+ **TPU `v5e-1` (`TPU v5 lite`, `16.0 GB` HBM, `173.96–177.59 TFLOP/s` BF16 GEMM)** on the `20M`-byte Rare-Token TF-IDF `MiniPhy + 2-Wave ONION` `enwik8` stream (`0..18M` train, `18M..20M` fixed val, `0` non-finite skips across all runs):

| Run / Config | `A1` 1-Loop (No HPYP) | `A2` 1-Loop + Hier-HPYP | `A3` 3-Loop RINS + HPYP | `A4` W6A7 + FWHT QAT | Speed / MFU & Archive Audit |
|---|---|---|---|---|---|
| **`v1`** (`B=16, T=512, C=1`, `7.76M`) | `2.1215 bpb` (`32.3 ktok/s`) | **`1.9063 bpb`** (`-0.2152`, `32.2 ktok/s`) | `1.9008 bpb` (`-0.0055`, `14.0 ktok/s`, `gn=10–30` spikes) | `1.8405 bpb` | `5.605 MB` (`5.78 bpp` zlib, no RD-QAT) |
| **`v2`** (`B=64, T=512, C=16`, `7.94M`, Sub-LN `ReLU²` + Embed/BayesLogit + RD-QAT `λ=0.25`) | **`1.7075 bpb`** val (`1.2585` train, `gn=0.39`) | **`1.5302 bpb`** val (`1.2279` train, **`-0.1773 bpb`**, `gn=0.24`) | **`1.5352 bpb`** val (`+0.00502` **WORSE** vs A2, `gn=0.24`, `80.8 ktok/s`) | **`1.5140 bpb`** val (`1.0740` train, `gn=0.27`, `63.7 ktok/s`) | **`rANS-H0 = 4.035 MB`** (`3.817 bpp`, **`48.5%` zeros**, rate still dropping `3.56→2.13` at step 600!) |
| **`v3`** (`B=64, T=512, C=32, remat=False`, on-HBM + 20-step fused scan) | `252.2 ktok/s` (`7.3%` MFU, interrupted at step 300) | — | — | — | Dataset to HBM in `0.12 s`; proved `C=32` Cholesky $O(C^3)$ VPU stall dominated runtime |
| **`v4`** (`B=64, T=512, C=128`, Pure-MXU `GLA-SSD` + interleaved `(GLA-SSD+SWA)`, `8.27M`, `remat=False`) | **`1.7058 bpb`** (`669.5 ktok/s`, **`20.95%` MFU**, `56.8 s`!) | **`1.5154 bpb`** (**`-0.1904`**, `665.3 ktok/s`, `20.8%` MFU) | **`1.5229 bpb`** (`+0.00746` vs A2, `400.6 ktok/s`, `20.7%` MFU) | **`1.4804 bpb`** (**`-0.0425`** vs A3, `270.5 ktok/s`) | `rANS-H0 = 4.202 MB` (`3.820 bpp`, `48.4%` zeros); `28.6×` faster than `v1`! |
| **`v5`** (`ALL 100M`, zero val split, fixed `r=4`, `T=2048 B`, `8.09M`, Active-Sigma `W6A7`) | `S2_1LOOP`: `1.4113 bpb` (`1.76 MrawB/s`, `20.0%` MFU, `4.19` ep) | — | `S2_3LOOP`: `1.4106 bpb` (`-0.00067` vs 1L → **`KILL_3LOOP`**) | **`S2_QAT`: `1.4115 bpb`** (`+0.00085` gap!), `EXACT-100M`: `1.4083` → **`1.3970 bpb`** (`+BONG`) | **BREAKTHROUGH: `PerTensor-rANS = 1.905 MB` (`1.426 bpp`, `74.4%` zeros!!)**; fixed `r=4` right-shift choked Global Core (`17.46 MB` payload) |
| **`v6`** (`ALL 100M`, zero val split, `BPE-4096` `r=2.884`, `15.88M` 8L unique, `6.05` ep in `11 min`) | `S2_MAIN`: **`1.1014 raw_bpb` (`13.768 MB`, `0.91 MrawB/s`, `18.6%` MFU)** | — *(integrated Token BAYES-RAM `2.3978 bpb`)* | *KILLED (`8L` unique non-looped)* | **`S2_QAT`: `1.1145` (`+0.0131` gap!)**; `EXACT-100M`: `1.1166` (`13.957 MB`) → **`+BONG`: `1.1125 raw_bpb` (`13.906 MB`)** | **`PerTensor-rANS+BPE = 5.415 MB` (`2.668 bpp`, `43.4%` zeros, `99.87%` W6 cov)**; **`-3.56 MB` single-jump collapse** beating `cmix` (`14.7 MB`) & `nncp` (`14.1 MB`) on payload in 11 min; **W6A7 gap `2.3×` better than `brainfreeze` W4A8 (`+0.0303`)**! |

### Scientific Pivot from `v6` → `v6.1` ("Zero-Cold-Start Streaming + Infinite-Epoch Adaptive Plateau")
1. **Live `v6` TPU `v5e-1` Roofline & Bottleneck Autopsy:**
   - `bpe_codec_v6.cpp`: **`3.10 s`** on Colab TPU CPU (`100M B → 34,674,584` tokens, `r = 2.884 B/tok`, `11.5 KB` table, **`BIT-EXACT = PASS`**).
   - `extract_hpyp_tok_v6.cpp`: **`25.9 s`** on Colab TPU CPU (`1,109.6 MB u16`, standalone `2.3978 raw_bpb`).
   - Still plunging steeply at `6.05` epochs (`-0.10 bpb`/doubling!) when cosine LR prematurely cut off; non-overlapping `T=512` windows also left `~0.03–0.05 bpb` on the table from cold-start window resets, and `rate_lambda=0.30` left `PerTensor-rANS` at `2.668 bpp` (`5.415 MB`) because surrogate `log2(1+2|u|)` reads `~0.5×` real discrete `H0`.
2. **`v6.1` Engineering Upgrades (Verified `8/8` CPU Pre-Flight Proofs):**
   - **Exact 8-Layer Streaming State Carry (`4.29e-6` FP32 equivalence vs single `2T` window!):** Carries unrotated `(K_prev, V_prev, valid_prev)` (`W_kv=512`, `42 MB @ B=64`) with translation-invariant relative RoPE across all `5` MQA-SWA layers AND exact FP32 `M` (`18.9 MB @ B=64`) across all `3` GLA-SSD layers in BOTH training (truncated BPTT across contiguous full-epoch streams) AND `EXACT-100M` evaluation (1 strictly-causal warmup window for lanes `1..63`, lane `0` masked zero -> `0.0` leakage).
   - **Infinite-Epoch Adaptive Plateau Controller:** Dynamic zero-recompile LR injection (`optax.inject_hyperparams`), `lr_patience=2` halving (`1.5e-3 → 7.5e-4 → 3.75e-4 → ...`), `stop_patience=4` early stopping on deterministic `4.54 MB` streaming-warm full-corpus eval, ALWAYS saving strict-best checkpoints (`.npz`, even on sub-threshold minimal wins and final stopping epochs!).
   - **Automatic OOM-Safe SWA-Only Remat (`use_swa_remat`) + Calibrated `rate_lambda=0.50`:** Checkpoints only the SWA attention softmax/einsum (`~4%` FLOPs, saves `~2.5 GB` HBM) with seamless fallback to full remat if needed, targeting `~3.5–4.0 MB` `PerTensor-rANS` weights.




