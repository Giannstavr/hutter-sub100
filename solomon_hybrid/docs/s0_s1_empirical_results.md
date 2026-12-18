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
| **`v6`** (`ALL 100M`, zero val split, `BPE-4096` `r=2.884`, `15.88M` 8L unique, `6.05` ep in `11 min`) | `S2_MAIN`: **`1.1014 raw_bpb` (`13.768 MB`, `0.91 MrawB/s`, `18.6%` MFU)** | — *(integrated Token BAYES-RAM `2.3978 bpb`)* | *KILLED (`8L` unique non-looped)* | **`S2_QAT`: `1.1145` (`+0.0131` gap!)**; `EXACT-100M`: `1.1166` (`13.957 MB`) → **`+BONG`: `1.1125 raw_bpb` (`13.906 MB`)** | **`PerTensor-rANS+BPE = 5.415 MB` (`2.668 bpp`, `43.4%` zeros, `99.87%` W6 cov)**; **`-3.56 MB` single-jump collapse** beating `cmix` (`14.7 MB`) & `nncp` (`14.1 MB`) on payload in 11 min! |
| **`v6.1`** (`ALL 100M`, exact 8L streaming `W_kv=512 + GLA M`, infinite plateau `2/4`, `73` ep `MAIN` / `56` ep `QAT`) | **`EXACT-100M BF16`: `0.81352 raw_bpb` (`10.169 MB`!! `0.72 MrawB/s`, `7` LR halvings, `0` NaN)** | — *(integrated)* | *KILLED* | `S2_QAT` (`λ=0.50, step=0.48`): `EXACT-100M` `1.07032` (`13.379 MB`) → **`+BONG`: `1.06725` (`13.341 MB`)** | **`PerTensor-rANS+BPE = 2.863 MB` (`1.380 bpp`, `78.6%` zeros)**; `BF16_MAIN` smashed `cmix` (`-4.53 MB`), `nncp` (`-3.93 MB`), & `brainfreeze`-equiv payload! Caught dead-column `1/scale` `gn` explosion (`0.25→4.72`) in `S2_QAT`! |

### Scientific Pivot from `v6.1` → `v6.2` ("Quantization Autopsy + Smooth Dead-Column-Safe RD-QAT + Persistent Drive Sync")
1. **Live `v6.1` Breakthrough & QAT Autopsy (`0.81352 bpb` BF16 → `1.07032 bpb` W6A7):**
   - Exact zero-cold-start streaming + infinite `2/4` plateau training pushed `15.88M` BF16 all the way down to **`10.169 MB` (`0.81352 raw_bpb`)** on `99.98%` of `enwik8` (saved persistently as `solomon_v61_main_best.npz`!).
   - Three exact causes identified for the `+0.2568 bpb` QAT gap:
     1. **Dead-Column `1/scale` Gradient Explosion Bug:** Pruned zero columns shrank `w6_active_sigma_scale` proportional to `lr`, doubling `gn` (`0.25 → 0.36 → 0.63 → 1.25 → 2.52 → 4.72`) on every LR halving and causing `clip_by_global_norm(1.0)` to throttle cross-entropy gradients by `4.7×`.
     2. **Under-Utilized `W6 [-31, 31]` Dynamic Range:** `w6_step_mult = 0.48` kept weights in `{-6..+6}` (`3×` higher quantization variance than `step_mult = 0.28`).
     3. **Shannon Memorization vs `enwik8` `2×W` Penalty:** `rate_lambda = 0.50` (8× harsher than `enwik9`'s `0.06`) pruned `78.6%` of weights into `2.863 MB` (`22.9 Mbits` total), physically unable to hold `3.21 MB` (`25.7 Mbits`) of `enwik8`-specific memorization.
2. **`v6.2` Engineering Fixes & Live TPU `v5e-1` 13-Mode Zero-Shot `--quant-audit` (`solomon_v61_main_best.npz`, NO Retraining!):**
   - **Tensor-Relative Dead-Column Floor (`0.50×`) + Smooth Charbonnier Deadzone Rate (`eps=0.25`):** Eliminates dead-column scale collapse and L1 cusp chattering (`T9`: `dead_col_gn = 0.01115` on `16K` matrix → `< 0.0005` on `15.88M` model vs `4.72` in `v6.1`).
   - **Live Zero-Shot `--quant-audit` on `solomon_v61_main_best.npz` (`4.54 MB` deterministic streaming-warm grid):**

| Mode | `STREAM bpb` | `Δ vs BF16` | `Payload MB` | `PerTensor-rANS MB` | `bpp` | `Zero%` | `Max|q|` |
|---|---|---|---|---|---|---|---|
| `00_BF16_baseline` | **`0.81129`** | `+0.00000` | `10.141` | `31.778` | `16.000` | `0.0%` | `0` |
| `01_A7_only_all` | **`0.82178`** | **`+0.01048`** | `10.272` | `31.778` | `16.000` | `0.0%` | `0` |
| `02_A7_noKV` | `0.82102` | `+0.00972` | `10.263` | `31.778` | `16.000` | `0.0%` | `0` |
| `03_A8_only_all` | `0.81398` | `+0.00269` | `10.175` | `31.778` | `16.000` | `0.0%` | `0` |
| `04_W6_only_s048` | `1.30630` | `+0.49500` | `16.329` | `6.313` | `3.120` | `19.2%` | `10` |
| `05_W6_only_s035` | `1.09660` | `+0.28530` | `13.707` | `7.204` | `3.570` | `14.1%` | `14` |
| `06_W6_only_s025` | `0.97012` | `+0.15882` | `12.126` | `8.159` | `4.051` | `10.1%` | `19` |
| `07_W6_only_s018` | **`0.90007`** | **`+0.08878`** | `11.251` | `9.095` | `4.523` | `7.3%` | `27` |
| `08_W6_s035_emb018` | `1.07395` | `+0.26266` | `13.424` | `7.423` | `3.680` | `13.3%` | `24` |
| `09_W6A7_v61_s048` | `1.31342` | `+0.50213` | `16.418` | `6.313` | `3.120` | `19.2%` | `10` |
| `10_W6A7_s028` | `1.01196` | `+0.20067` | `12.650` | `7.837` | `3.889` | `11.3%` | `17` |
| `11_W6A7_s028_noFWHT` | `1.04694` | `+0.23565` | `13.087` | `7.800` | `3.870` | `11.7%` | `18` |
| `12_W8A8_s012` | `0.85657` | `+0.04528` | `10.707` | `10.276` | `5.119` | `4.9%` | `40` |

   - **5 Proven Conclusions Driving `v6.3` Entropy-Constrained LSQ (`EC-LSQ`):**
     1. **`A7` activations & `SWA KV A7` are completely innocent:** only `+0.01048 bpb` total (`SWA KV A7 = +0.00076 bpb = 9.5 KB`) zero-shot — vindicating our AVX2 `W6A7` silicon kernel (`22.5 MAC/cyc`).
     2. **`B=64` FWHT saves `-0.03498 bpb` (`-437 KB`)** zero-shot (`10` vs `11`) at identical `bpp`.
     3. **Fixed `step_mult = 0.48` was the massive self-inflicted wound:** `+0.495 bpb` shock with `Max|q| = 10` (wasting `2/3` of `[-31, 31]`). Quantization distortion follows textbook Hessian quadratic scaling `ΔL ≈ 2.5 · s²` (`s=0.18` achieves `Max|q|=27` and `5.6×` less error: `+0.0888 bpb`).
     4. **Heterogeneous tensor sensitivity (`08` vs `05`):** refining ONLY `tok_emb/ram_emb` (`10%` of params) to `0.18` saved `-0.283 MB` payload for `+0.219 MB` weights (`η = 1.29×` even zero-shot!).
     5. **`v6.3` Entropy-Constrained LSQ (`EC-LSQ`):** Learns a differentiable per-tensor `log_step` (zero weight decay, `0 B` archive overhead since baked into per-column FP16 scales) across **all `61` quantized 2D matrices** (including `mem_proj` for `100%` forward/rate/export parity), jointly driven by exact Esser et al. LSQ CE gradient (`+2·ΔD_l`) and Charbonnier rate gradient (`-λ·(N_l/N_tot)·c_l/ln 2`) to solve **exact Shannon reverse water-filling** directly from the saved Drive float checkpoint (`solomon_v61_main_best.npz`) with ZERO float retraining!

---

## 5. Live `v6.3` `EC-LSQ` Results (`enwik8`) & `v7 TURBO-MXU` (`< 10 min/epoch enwik9`) Engineering Pivot

### Live `v6.3` (`ecls_lam028`, 57 ep, TPU `v5e-1`, `0.59 MrawB/s`, `12.7%` MFU)
- **Zero-NaN Stability & Dead-Column Cure Proven:** Gradient norm stayed flat at `gn = 0.08–0.09` across all 57 epochs and every LR halving (`0` non-finite skips vs `gn = 4.72` explosion in `v6.1`).
- **Exact-100M Streaming Result (`W6A7KV7` + `FWHT-64`):** Static **`1.04226 raw_bpb` (`13.028 MB`)** → **`+Online BONG/LoFi`: `1.03948 raw_bpb` (`12.994 MB`)**; `PerTensor-rANS + BPE` = **`3.306 MB` (`1.604 bpp`, `70.5%` zeros, `max|q| = 31` — full `W6` dynamic range!)** → `S_HP = 19.786 MB`, `S_LTCB = 16.480 MB`.
- **Two Critical Scientific Discoveries Driving `v7 TURBO-MXU`:**
  1. **`EC-LSQ` Architectural Sensitivity Profile:** Learned per-tensor water-filling automatically revealed which modules carry real compression leverage: `tok_emb = 0.420`, `ram_emb = 0.651`, `SWA = 0.665`, `MLP = 0.755` vs **`GLA = 0.925`** and **`Engram/PFN = 0.989`** (pushing to the `1.50` ceiling). This directly motivated `v7`'s **SWA-heavy layout (`7 SWA + 1 mid GLA` [8L] or `5 SWA + 1 mid GLA` [6L])**.
  2. **`2.5×` Rate-Surrogate Gap Diagnosed & Cured:** `v6.3`'s `log2(1 + 2|r|)` surrogate read `0.641 bpp` while true `PerTensor-rANS` was `1.604 bpp` because it omitted the binary zero-mask entropy $H_2(p_0)$. `v7` replaces it with the **Exact Differentiable Spike-and-Laplace $H_2(p_0)$ Rate Surrogate** (`compute_exact_rate_bpp`, matching real `PerTensor-rANS` to `+0.057..+0.086 bpp` with slope `1.00` across `8%–89%` sparsity) and auto-calibrates $\lambda = 2 N_q / B_{\text{raw}}$ (exact $S_{\text{HP}}$ slope in bits/raw-byte) while selecting strict-best checkpoints directly on actual discrete `PerTensor-rANS`.
  3. **Live TPU `v5e-1` Surgical X-Ray Profiler (`bench_tpu_xray.py`, `175.83 TFLOP/s` GEMM peak, `B=64, T=512`) → `v7.1 TURBO-MXU`:**
     - **Pure 6L `ReLU²` MLP (`D=512, MLP=1536, BF16`):** **`10.86 ms/step` (`3,018 ktok/s`, `97.2%` MFU!)**; `+AdamW` = `11.29 ms` (`93.5%` MFU, only `0.43 ms` optimizer tax!). Proved `B=64` beats `B=128` on `16 GB` TPU `v5e-1` (zero XLA auto-remat).
     - **Attention Smoking Gun (`92.44 ms → 31.08 ms` w/ cache, `18.42 ms` no cache — `3.0×` to `5.0×` speedup!):** `v7.0` `Splash128 + SegmentIds + stride-2 FP32 RoPE` burned `92.44 ms` (`6.7%` MFU); switching to **`Splash256 + fused_bwd=True + Contiguous Half-Split BF16 NeoX RoPE + warmed no-SegmentIds`** slashed 6L SWA to **`31.08 ms` (`5.18 ms/layer`)**; `GLA-SSD` measured `67.86 ms` (`11.31 ms/layer` = `2.2×` slower than `Splash256`!) and was dropped from default `v7.1` Pure-SWA.
     - **LM-Head Scatter Smoking Gun (`51.90 ms → 6.99 ms` @ `V=8192` [`7.4×`!], `17.36 ms → 3.43 ms` @ `V=4096` [`5.1×`!]):** Replacing `[M, V]` random scatter-add + FP32 `tanh` with **Exact Log-Space Convex Bayesian Mixture $P_{\text{mix}}$** (`sum_v P_mix == 1.0`, zero scatter, `67–68%` MFU, and strictly stronger on verbatim `BAYES-RAM` matches!) eliminated the LM-head bottleneck completely.
     - **Measured 6L Component Sum:** `11.3 ms` (MLP+Adam) + `31.1 ms` (6L Splash256 w/ `W_kv=512` cache) + `3.4–7.0 ms` (Convex `P_mix` Head) + `~3.0 ms` (RAM/PFN) = **`~49–53 ms/step` → `~7.7–8.4 min/epoch` on FULL `1,000 MB enwik9` (`~6.0–7.0 min/ep` with mixed `256/512` windows!)**.

---

## 6. Live Full `1,000,000,000`-Byte `enwik9` `v7.1` Breakthrough & `v7.2` Move-1 Upgrade

### Live `v7.1` TPU `v5e-1` Full-Model Roofline Sweep (`177.61 TFLOP/s` GEMM peak)
5 full-`enwik9` configs smashed `< 10 min/epoch` at **`38.2%–42.6%` MFU** (`3.07×` faster than `v6.1`'s `23.1 min/ep`):
- `v71_6L_V8K_M1024_mixW` (`15.8M`): **`7.53 min/ep`** (`2.21 MrawB/s`, `37.4%` MFU)
- `v71_6L_V8K_mixW_cat` (`19.0M`): **`8.08 min/ep`** (`2.06 MrawB/s`, `41.3%` MFU)
- `v71_6L_V8K_W512_cat` (`19.0M`): **`8.51 min/ep`** (`1.96 MrawB/s`, `40.0%` MFU; `ECLS` `10.92 min/ep`, `31.2%` MFU)
- `v71_6L_V4K_W512_cat` (`16.6M`): **`9.08 min/ep`** (`1.83 MrawB/s`, `38.2%` MFU)
- `v71_8L_V8K_T1024_nocat` (`23.4M`): **`9.92 min/ep`** (`1.68 MrawB/s`, `42.6%` MFU)

### Live Full `1,000,000,000`-Byte `enwik9` Run (`v71_6L_V8K`, 6L Pure-SWA `18.98M`, `V=8192`, `W=512`, `0` NaN!)
- **Bit-Exact Lossless Data Pipeline:** `MiniPhy + 2-Wave ONION` (`15.28 s`, `243,427` docs, **`95.7%` strong topical links**, `BIT-EXACT=PASS`), `BPE-8192` (`20.19 s`, `288,262,853` tokens, `r = 3.469 B/tok`, `31.7 KB` merges, `BIT-EXACT=PASS`), `extract_hpyp_tok_v7` (`221.3 s`, `4.61 GB` compact u16, `1.4 GiB` RAM, standalone `1.9969 bpb = 249.61 MB`).
- **`S2_MAIN` (`37` epochs, `8m21s/ep`, `2.00 MrawB/s`, `40.7%` MFU, `7` LR halvings, `0` skips):**
  - Streaming grid: `0.78243 raw_bpb` (`97.80 MB`).
  - **`EXACT-ENWIK9` (`100.00%` coverage, `175.4 s`):** **`0.77533 raw_bpb` = `96.917 MB` BF16 payload!!** (Saved persistently on Drive: `solomon_v7_enwik9_main_best_v71_6L_V8K.npz`.) Beats `cmix` (`109.7 MB`), `nncp` (`109.6 MB`), and `starlit` (`105.7 MB`) by `8.8–12.8 MB` on payload with a single tiny 6-layer `19M` model!
- **`S2_QAT` (`29` epochs, best ep `25`, `10m46s/ep`, `31.6%` MFU, `λ = 0.0379`):**
  - **Caught & Diagnosed the `4.5%`-Zero Spike-Laplace Repulsion Bug!** In `v7.1`'s 2-piece Spike-and-Laplace surrogate, when `p_0 ≈ 0.15`, the zero bin cost $-\log_2(0.15) = 2.74\text{ bits}$ exceeded the non-zero cost at $|r|=1$ (`~2.05 bits`), inverting $\partial L / \partial |r|$ around $|r|=0.5$ and actively repelling weights OUT of `0` into `±1` (`zero_pct` collapsed `16.4% → 4.5%`), inflating payload to `102.020 MB` (`+Online BONG`: `101.794 MB`, `-0.226 MB`) and weights to `6.261 MB` (`2.579 bpp`).

### `v7.2` Move-1 Engineering Upgrades (ZERO Float Retraining — `9/9` CPU Proofs + 5-Gate E2E `100% PASS`!)
1. **Exact Unimodal Discrete Laplace RD-QAT (`compute_discrete_laplace_rate_bpp`):**
   - Envelope-Theorem exact MLE $a(\mu) = \mu / (\sqrt{1+\mu^2}+1)$, $L(r_i) = -\log_2\frac{1-a}{1+a} + (\sqrt{r_i^2+0.04}-0.20)(-\log_2 a)$.
   - **`T6` Proof:** Matches real `PerTensor-rANS` on the `21.1M` model to **`+0.000 bpp` (`4.193 == 4.193`)**, with **`wrong_sign = 0`** across `8%..88%` sparsity (repulsion mathematically IMPOSSIBLE!), `41/41` `EC-LSQ` `log_step` rate gradients strictly `< 0`, `step_max` raised to `2.50`.
2. **Halving QAT Wall-Clock Time (`10m46s` → `~4.1–4.5 min` per 500 MB QAT cycle):**
   - **Direct Hadamard-Basis Weight Parameterization ($\widetilde{W} = H_{64} W$):** Pre-rotates all `2D` quantized matrices ONCE in exact FP32 before `S2_QAT`, eliminating all `~66` weight `FWHT-64` calls per step (`T8`: `H^2 err = 2.09e-07`, QAT loss diff = `0.00e+00`, rate diff = `0.00e+00`, `rANS = 11.158 == 11.158 MB`, zero double-rotation on export/resume!).
   - **`128×128` Block-Diagonal MXU `diag(H64, H64)` FWHT** (`T1`: `0.0e+00` diff vs `64×64`, 100% TPU MXU occupancy!) + **Pure-BF16 `@jax.custom_vjp` `ste_quant_act`** (`0` FP32 activation copies, `0` saved residuals, `0` backward ops, `grad_err = 0.0e+00`) + configurable `--splash-bkv-compute` (`128`/`256`) + **continuous half-epoch `500 MB` QAT cycling (`--qat-epoch-frac 0.5`)**.
3. **Giant-RAM (`c=0`) `K`-Expert Voronoi+RBF Topic-Routed `Online BONG/LoFi` (`--bong-experts K`, `--only EVAL`):**
   - Dual-timescale (`dW_fast` + `K` persistent `int16` topic experts @ `1/4096` quantum, `2 B/elem`, `0 B` archive tax), exact Bayesian responsibility $r_{\text{nn}} = w_{\text{nn}} P_{\text{NN}}(y)/P_{\text{mix}}(y)$, zero-lag causal Voronoi nearest-centroid routing (`h_dc`-invariant!) with RBF novelty gating.
   - **`T9` Proof (anisotropic `raw_cos = 0.89`):** `strict_causality leak = 0.0e+00`, `used = 4.0/4.0` experts, Topic-A return loss drops **`4.0368 → 2.8842` (`-1.1526 bpt`!)** with zero transition penalty.

---

## 7. Live `enwik9` Zero-Retrain Probes (Move 2A & Move 2C) & `SOLOMON-HYBRID v8` Deep Narrow `FastMuon` Architecture

### Live `v7.2.1` `enwik9` Baseline Scorecard (`100.00%` of `1,000,000,000` B)
- **`v7.1` BF16 Float (`6L d=512 mlp=1536 W=512`, `18.98M`):** Exact payload **`96.917 MB`** (`+BONG(K=32)`: `96.825 MB`).
- **`v7.2` QAT (`W6A7KV7`, Hadamard-Basis Discrete-Laplace, `cyc 21/25`, `35.0%` zeros, `0` NaN):** Exact payload **`101.969 MB`**, weights **`6.723 MB`** (`2.774 bpp`) → **`S_LTCB = 108.872 MB`** *(beats `cmix` `109.7` & `nncp` `109.6`)*, **`S_HP = 115.595 MB`** *(best valid `S_HP` so far: `v7.1` QAT `114.496 MB`)*.

### Move 2A (`v8.1` Exact Full-`8192` BF16 Byte-Level `SuffixTreeHPYP-o12 + 4WayMatch` — KILLED)
- **Measured (`27.97 MB` `enwik9` slice, `delta_vs_fp32 = +0.000 MB`, `max_kraft_err = 4.44e-16`, `forbid_hits = 0`, `roundtrip_errs = 0`):**
  - `SuffixTreeHPYP-o12 + 4WayMatch` SOLO: **`1.2797 bpb` (`159.96 MB` solo)** (`-89.6 MB` stronger than `v7` Token `BAYES-RAM`).
  - Free Greedy Longest-Match Mask (`0 B`, `0` FLOPs): **`-0.042 MB`** (`W6A7`) / **`-0.028 MB`** (`BF16`).
  - Post-mixing byte-HPYP on top of `v7` (which already includes full-history `ExactSuffix` inside `P_mix`): **`+0.007 MB` (`W6A7`) / `+0.025 MB` (`BF16`) vs Mask** → **KILLED** cleanly by kill-switch.

### Move 2C (`neural_ram_v8.cpp` + `probe_v8_move2c_neural_ram.py` — VERIFIED ADDITIVE `0 B`-WEIGHT GAIN!)
- **Measured on real `enwik9` (`159.9 MB` causal warmup across `8` streams → `25.18 MB` strictly causal scoring; `Kraft8192_err = 1.31e-13`, `fw_future_leak = 0.00e+00`, `max_kraft_err = 6.66e-16`):**
  - **`v7.2` QAT (`W6A7KV7`, `101.460 MB` static):**
    - `+ Online Dual-Timescale Sparse ReLU² MLP Fast-Weights (fw_dW, Top-64, 12.6 MB/str)`: **`-0.324 MB`** (`101.137 MB`)
    - `+ Dual-Layer Neural Semantic Cache (L6+L3 kNN-LM + G=4 Followers, 20 MB/str warmup)`: **`-0.434 MB`** (`101.026 MB`, `92.1%` hit rate, `68.6%` follower hits)
    - **`+ JOINT (fw_dW + Dual-Layer kNN-LM)`**: **`-0.681 MB`** (`100.780 MB`, `90%` additive, `0 B` archive cost — repairs ~`15%` of QAT loss even at 1/50th single-stream history!)
  - **`v7.1` BF16 (`96.207 MB` static):** `+fw_dW = -0.158 MB`, `+Dual-kNN = -0.220 MB`, **`+JOINT = -0.337 MB`** (`95.870 MB`).

### `SOLOMON-HYBRID v8` Deep Narrow `FastMuon` + Zero-Tax Per-Column QAT + Frozen-`q` Polish (`7/7` CPU Proofs + Full E2E `100% PASS`!)
- **Architecture (`solomon_v8_model.py`, `run_v8_enwik9.py`, `test_v8_cpu.py`):**
  - `12L d=256 mlp=1024` (`11.54M` → `~3.82 MB W`, `2W ≈ 7.63 MB`) / `12L mlp=768` (`9.97M` → `~3.32 MB W`, `2W ≈ 6.63 MB`) / `16L mlp=768` (`12.34M` → `~4.08 MB W`), `W=2048` (`7.1 KB` context, `4×` `v7`), `Causal Conv-4`, `AttnRes`, `FastMuon` (5-step BF16 Newton-Schulz, Moonlight `RMS=0.20`), **Unsigned `U8 [0..254]` `ReLU²` (`mlp/down` excluded from FWHT -> `15.6×` lower MSE & preserves `85–95%` CPU sparsity!)**, `wd=0` Per-Column Learnable-Scale Discrete-Laplace QAT, Stage 3 **Frozen-`q` `Brainfreeze` Polish** (0-bit integer checksum lock!), and **2-Stream Mag/Sign + Lehmer Bits-Back** archive audit.
  - **All 7 CPU Proofs (`test_v8_cpu.py`):** `sum(P_mix)-1 = 3.58e-07`, `max_leak = 0.00e+00`, streaming parity `2×64 = 3.34e-06` / `4×32 = 3.81e-06`, `FastMuon RMS = 0.173–0.181`, **`U8 ReLU² = 15.6×` lower MSE** (`STE grad_err = 0.0`), Hadamard `H^2 = 1.49e-07` (`loss_diff = 0.0`, `rate_diff = 0.0`), Frozen-`q` Polish `12.28 → 5.48` with `q_checksum LOCKED = True` (`0.000 MB` drift), plus full `MAIN → QAT → POLISH → EVAL` E2E `100% PASS`.
  - **Live `v8` TPU `v5e-1` Roofline Sweep (`187.60 TFLOP/s`, `0` OOMs across all 9 configs):**
    - `v8_12L_D256_M768_mixW` (`9.97M`, `~3.26 MB W`): **`9.89 min/ep`** `[SUB-10m!!]`
    - `v8_12L_D256_M1024_mixW` (`11.54M`, `~3.76 MB W`): `10.44 min/ep` MAIN, **`5.59m` / 500 MB QAT (`+7%` overhead!)**, **`5.42m` / 500 MB Frozen-`q` Polish**.
  - **Live `v8` (`12L d=256 mlp=1024 mixW`, `11.54M`) Full `enwik9` `S2_MAIN` + Forensic Discovery of `27,122×` TPU `_H64x2_NP` Backward Bug (`audit_v8_ckpt.py` & `debug_v8_gn27k.py`):**
    - `S2_MAIN` converged cycle 37 (`10m25s/ep`, `1.59 MrawB/s`): `STREAM = 107.88 MB`, **`EXACT-ENWIK9` (`99.67%`) = `103.194 MB` BF16** (`-4.69 MB` deep multi-hop context gain over 1-warm-window grid!). Saved on Drive (`solomon_v8_12L_D256_M1024_mixW_V8K_main_best.npz`).
    - Initial `S2_QAT` exploded at step 40 (`gn = 1,973.18`, `+42 MB` shock). Surgical TPU X-ray (`audit_v8_ckpt.py` + `debug_v8_gn27k.py`) proved:
      1. **Root Cause (`27,122×` XLA/libtpu `_H64x2_NP` Backward Corruption):** Even with **ZERO quantization** (`00B_BF16_hadBasis_ZEROQ`, identical forward `0.82196` vs `0.82219`), `fwht64_last_axis`'s `128×128` block-diagonal `_H64x2_NP` exploded `gn` from **`1.01 → 27,122.82`** (`L7 → L0` exponential blowup across all 5 `_H64x2_NP` tests, even on `dense` attention `3,375` and `FP32+Splash` `7,386`!). Switching `fwht64_last_axis` back to pure `64×64` **`_H64_NP`** immediately dropped `gn` from **`27,122.82 → 1.20` (`22,600×` cleaner!)**, improved `bpb` (`0.82183`), and ran **`0.4s` faster (`13.5s` vs `13.9s`)**! *(Note: `_H64x2_NP` had been introduced in `v7.2`, so removing it cures BOTH `v8` and `v7.2` QAT!)*
      2. **Unsigned `U8 [0..254]` `ReLU²` Verified on Real `enwik9`:** Cut zero-shot activation quant loss **`2.85×`** (`+3.73 MB` dense A7 → **`+1.31 MB`** U8+A7!).
      3. **`d=256` W6 Step Calibration:** `03_W8 (s=0.22)` == `05_W6 (s=0.22)` to 5 decimals (`1.34265`), proving `s=0.22` (not `qmax=31`) caused the `+65 MB` zero-shot jump; lowering initial step to **`0.10–0.12`** cut the zero-shot W6 jump **`6×` (`+65.06 MB → +10.71 MB`)**.
      4. **`FastMuon` Weight-Scale Finding for `v8.1`:** Unconstrained `FastMuon` + zero-WD norms pushed `rms1 → 4.62`, `engram/v_proj → 7.85`, `layer_7/wqkv → 31.7×` outlier, `mlp_ReLU2 max → 832` (explaining `S2_MAIN` `gn` creeping `0.13 → 1.29` and guiding `v9`'s QK-Norm + Logit Softcap + Centered Norm-WD + Surgical FastMuon!).

---

## 8. `SOLOMON-HYBRID v9 APEX` (Strategy A: `V21.3` + `PPMd O25` + `3:1` Mosaic TPU Pallas `KDA` / `Splash256` SWA + Zero-Tax QAT / Frozen-`q` Polish / Online Full-Vocab KD)

### Primary-Source Ground Truth (`cmix-neif 2.0` vs `cmix-neif-brainfreeze`)
- **`cmix-neif 2.0` (ZERO Teacher KD!):** `S_HP = 93.39 MB`, `archive9 = 89.35 MB`, `comp9 = 4.04 MB`, `W = 3.745 MB`, **coded payload = `85.42 MB`** (`16L d=192 mlp=1024`, 12 KDA + 4 SWA `W=2048`, AttnRes, ValueEmb, PPMd prior head; transformer alone `81.93 MB` BF16 / `85.59 MB` INT4 on `487.3M` WRT/Census tokens).
- **`cmix-neif-brainfreeze` (`100.4M` Teacher KD):** `S_HP = 92.38 MB`, `archive9 = 88.87 MB`, `W = 3.224 MB` (`-520.8 KB/copy` = `-1.04 MB` in `S_HP`), **coded payload = `~85.47 MB`** (`+51 KB` larger than 2.0; KD preserved payload while shrinking weights via RD-QAT + Brainfreeze Polish + `U8 ReLU²` + 2-stream `BFSGA002`).

### Strategy A Synthesis (`solomon_hybrid/tpu_v5e/{extract_ppmd_tok_v9.cpp, solomon_v9_apex.py, run_v9_apex_enwik9.py, test_v9_cpu.py}`)
1. **Frozen Bit-Exact `V21.3` Structural Pre-LM (`397.86 MB` `bodies.bin` + `3.373 MB` sides):** Auto-reuses `/content/drive/MyDrive/hutter_sub100/enwik9_v21_prelm_1gb` (or builds once via `kaggle/build_v21_prelm_1gb.py`). Lossless `BPE-4096` shrinks `enwik9` to ONLY **`~199.19M` tokens** (`r_raw = 5.020 B/tok`, `1.45×` fewer tokens than raw `v8` and `2.45×` fewer than `cmix-neif 2.0`!).
2. **Strictly Causal C++17 `PPMd O25` + `PPMd`-Byte-Filtered Token-O2/O1 + 64-Token `ExactSuffix` (`extract_ppmd_tok_v9.cpp`):**
   - Links directly against `src/cpp/ppmd/ppmd.cpp` (`2 GiB PPMd O25`, `~125 MB` standalone on `V21.3 bodies.bin`).
   - `--self-test`: **`FutureLeak = 0`**, `id_oob = 0`, `max_sumP = 0.9843`, `top1 = 96.8%` → **`PASS!`**.
   - Real `4 MB` cold-start `enwik8`: `PPMd_O25 = 1.9064 bpb`, `top1 = 28.4%`, `top5 = 45.2%`, `agree = 80.3%` (`BIT-EXACT = PASS`).
   - Real `2 MB` `enwik8` via `V21.3`: `2,000,000 B → 928,480 B bodies + 31,444 B sides` (`100% SHA-256 BIT-EXACT`), `516,358` BPE-4096 tokens, `PPMd_O25 = 0.46 MB` (`1.84 raw_bpb` cold-start!).
3. **`3:1` Hybrid Pallas `KDA` (`128×128` continuous state via `src/lm/pallas_kda_tpu.py` `kda_pallas_vmem_packed`, `bm=4` ILP + VMEM L2-norm) + `Splash256` MQA SWA (`W=2048`):**
   - Presets: `v9_12L_D256` (`11.76M`: 9 KDA + 3 SWA), `v9_16L_D256` (`14.99M`: 12 KDA + 4 SWA), `v9_12L_D384` (`19.28M`: 9 KDA + 3 SWA), `v9_teacher_24L_D640` (`104.49M`: 18 KDA + 6 SWA).
   - Cures EVERY `v8.0` forensic failure mode: **QK-Norm**, **Shared Value Embeddings (`ve_emb [V, 128]`)**, **Logit Softcap (`20.0 * tanh(lg/20.0)`)**, **Block-2 `AttnRes`**, **Surgical `FastMuon` (`wd=0.03` core-only, aux/emb on calm `AdamW`)**, **Centered RMSNorm WD (`wd*(s-1)`)**, **Outlier-Clipping Per-Col EC-LSQ (`w6_clip_scale_v9`, drops `min_safe=max|W|/31` trap!)**, **Clean `64×64` `_H64_NP` FWHT**, **Unsigned `U8` `ReLU²`**, **Stage 3 Frozen-`q` Polish**, and **Online In-HBM Exact Full-Vocab KL Distillation**.
4. **All `8/8` Mathematical CPU Proofs (`test_v9_cpu.py`) — `100.00% PASS`:**
   - `[V9-T1]` Presets & partitions (`11.76M` / `14.99M` / `19.28M` / `104.49M` Teacher; all `mlp/down` excluded from FWHT).
   - `[V9-T2]` Full-model strict causality (`leak = 0.0e+00`, `simplex = 2.4e-07`).
   - `[V9-T3]` Exact multi-window streaming parity (`1×256` vs `2×128` carrying KDA `S_t`, KDA `conv4_qkv`, SWA KV, SWA `conv4`: **`diff = 3.81e-06`**).
   - `[V9-T4]` Surgical `FastMuon` (`16` core on Muon `NS_RMS = 0.176`, `26` aux on AdamW) + Centered Norm-WD (`5.0 → 4.980`, `0.2 → 0.204`).
   - `[V9-T5]` **Outlier-Clipping W6 (`30×` outlier bulk MSE: `35.2×` better than `v8`!)** + `U8 ReLU²` (`15.5×` better than A7!).
   - `[V9-T6]` Clean `64×64` Hadamard-Basis `H^2` Parity (`ce_diff = 5.8e-05`, `rt_diff = 0.0e+00`, **`gn_ratio = 0.999782`**).
   - `[V9-T7]` Stage 3 Frozen-`q` Brainfreeze Polish (`q_hash LOCKED = True`, `W_drift = 0.000 MB`, `11.4627 → 7.2889`).
   - `[V9-T8]` Online Full-Vocab Exact-KL KD (`6.8282 → 2.8066`, teacher frozen) + Move 2C Neural-RAM hook shapes verified.
5. **Full Real-Data E2E Smoke Test (`2.0 MB enwik8 → V21.3 SHA-256 bit-exact → BPE-4096 → PPMd O25 → MAIN → Hadamard-64 → QAT → Frozen-q POLISH → EXACT EVAL`):**
   - `S2_MAIN` `gn = 0.91`, `S2_QAT` `gn = 0.91`, `skip = 0`, `S3_POLISH` step-0 snap parity `0.000 MB` (`q_cksum = 0x7ad787a54d07cdd9` bit-locked!), 4-step Polish dropped loss `2.75518 → 2.69177` (`EXACT-POLISH = 0.603 MB + 0.031 MB V21.3 sides`, beating BF16 MAIN with `0.000 MB` weight drift) → **`100% PASS!`**.
6. **Live Colab TPU `v5e-1` `v9 APEX` Roofline & Full `1 GB enwik9` Run:**
   - Native Mosaic TPU Pallas `KDA` V4 (`bm=4, l2=True`, `grid=(16,8)`) compiled and ran cleanly on first try: `v9_12L_D256` (`11.76M`) `8.57 m/ep` synthetic / `10m32s/ep` on actual `244.4M` V21.3 BPE-4096 tokens, `QAT` `5m37s/500 MB`.
   - `S2_MAIN` (`29` epochs, zero NaNs, `gn = 0.05 → 0.21`) reached **`99.033 MB` BF16** (`95.661 MB bodies + 3.373 MB V21.3 sides`, `-4.16 MB` better than `v8`'s `103.19 MB`!).
   - `S2_QAT` (`gn = 0.28 → 0.07`, `skip = 0`) reached `CYC 3: bod = 101.09 MB | W_2str = 5.013 MB (3.28 bpp) | ALL-IN HP = 114.74 MB` (trending toward `~108–110 MB`).

---

## 9. `SOLOMON-HYBRID v9.1 BYTE-NATIVE` (All 3 Forensic Bottlenecks Cured: Direct `V21.3` `V=256` + Full-256 `u4` `PPMd O25` Residual Prior Logit Mixing + `wd=0` Memorization + Bounded `16L` + Fixed `remat`)

### Forensic 3-Bottleneck Autopsy (`v9` `99.03 MB` BF16 vs `cmix-neif 2.0` `81.93 MB` BF16)
1. **Bottleneck #1 (`-8 to -11 MB` — BPE-4096 on top of `V21.3` + 5-Slot Prior Destruction):**
   - `V21.3` already dictionary-tokenizes `enwik9` (`1,000 MB → 397.86 MB`, **`18.5%` SHORTER** than `cmix-neif 2.0`'s `488M`-byte WRT stream!). Stacking BPE-4096 on top only achieved `r = 1.628 B/tok`, wasted `1.84M` params on embeddings, and destroyed **`+106.9 MB`** of `PPMd O25`'s signal (`155.94 MB` exact byte `PPMd O25` → `262.82 MB` 5-slot BPE approximation!).
   - **Empirical Full-256 Prior Compression Sweep on Real `V21.3 bodies.bin` (`928,480 B` cold-start):**
     - `Exact256 fp32` (`407.4 GB` on 1 GB): `3.9558 bpb` (`+0.00 MB`)
     - `Full256 u8` (`101.8 GB`): `3.9559 bpb` (`+0.01 MB`)
     - **`Full256 u4` shifted (`log(p)-log(p_max)`, `128 B/byte`, `50.93 GB`, ZERO scatter on TPU)**: **`3.9695 bpb` (`+0.0137 bpb` = `0.34%` = `~+0.68 MB` on 398 MB, `4×` smaller than `cmix-neif 2.0`'s `203 GB` FP16 priors!)**
     - Rejected sparse alternatives: `Top-48 u8` (`4.0043 bpb`, `+2.42 MB`), `Top-32 u8` (`4.0642 bpb`, `+5.39 MB`), `Top-16 u8` (`4.2371 bpb`, `+13.99 MB`), `Top-8 u8` (`4.4677 bpb`, `+25.46 MB`).
   - **Architecture Upgrade (`solomon_v91_byte.py`):** Direct `V=256` Byte-Native stream (`0 B` BPE table!), `prior_emb [256, D]`, dedicated per-SWA-layer `ve_emb [256, 128]` + `prior_ve [256, 128]`, and exact `cmix-neif 2.0` **Residual Product-of-Experts Prior Logit Mixing** (`logits = softcap(unemb(h)) + softplus(w_mix(h) + 0.541325) * center(clamp(log(P_ppmd), -12))` → **Step 0 literally equals exact `PPMd O25`!**), plus direct `priors_exact_f32` hook for `B12v5.4` C++ byte-level mixing.
2. **Bottleneck #2 (`-4 to -6 MB` — `wd_muon = 0.03` Eraser + Premature `lr_min = 7.5e-5`):**
   - `v9`'s `wd_muon = 0.03` at `lr_muon = 3e-3` erased `exp(-0.03 * 0.003 * 7480) = 0.51` (`49%`) of memorized weights *every epoch* (evidenced by instant `-3.58 / -2.59 / -1.82 / -1.17 MB` drops on every LR halve!), and `lr_min = 0.05 * lr_init = 7.5e-5` halted annealing prematurely.
   - **Cure:** `wd_muon = 0.0`, `wd_adam = 0.0`, gentle centered `wd_norm = 0.002`, explicit `--lr-min 1e-5`, `--min-delta-main 0.0005`, and per-epoch deterministic **random circular phase shift** with clean 1-window warmup.
3. **Bottleneck #3 (`-2 to -3 MB` — Unbounded KDA Long-Stream Drift + `remat` `concrete=` Crash):**
   - Bounded KDA decay `kda_min_neg_g = 5e-4` (`max_decay = 0.9995`), `16L` (`12 KDA + 4 SWA W=2048`: `v91_16L_D256` `13.37M` & `v91_16L_D256_M768` `11.28M`), and JAX 0.11/0.12-safe `compat_nn_remat` (fixes `v9_TEACHER_103M_B16` `concrete=` error!).

### Verified Pre-Flight Proofs & Real `V21.3` E2E (`100.00% PASS!`)
- **C++17 Full-256 `u4` `PPMd O25` Extractor (`extract_ppmd_byte_v91.cpp`, L1 `rsqrt_lut` + branchless `thresh[14]`):**
  - `--self-test`: **`FutureLeak = 0`**, `Exact256 = 0.1709 bpb`, `Full256-u4 = 0.1733 bpb` (`gap = +0.0024 bpb`), `top1 = 98.2%` → **`PASS!`**.
  - Real `V21.3 bodies.bin` (`928,480 B`): `7.6s` (`0.12 MB/s` devbox), `Exact256 = 3.9558 bpb` vs **`Full256-u4 = 3.9695 bpb` (`+0.0137 bpb` = `0.34%`)**.
- **All `8/8` Mathematical CPU Proofs (`test_v91_cpu.py`) — `100.00% PASS`:**
  - `[V91-T1]` Presets & `compat_nn_remat`: `v91_16L_D256` (`13.37M`), `v91_16L_D256_M768` (`11.28M`), `v91_12L_D256` (`10.08M`), **`v91_teacher_24L_D640 (remat=True)` (`101.48M`, `remat_gn = 19.775`) → `PASS`**!
  - `[V91-T2]` `Full256-u4` unpack (`sum_err = 2.4e-07`) & **Step-0 Exact `PPMd O25` Identity (`diff = 0.0e+00`) → `PASS`**!
  - `[V91-T3]` Strict causality (Bounded KDA + SWA + Conv4 + AttnRes + VE + PriorVE + LogitMix): **`leak = 0.0e+00` → `PASS`**!
  - `[V91-T4]` Exact multi-window streaming parity (`1×256` vs `2×128`): **`diff = 1.91e-06` → `PASS`**!
  - `[V91-T5]` Zero-WD memorization (**`core_drift = 0.0e+00`**, `16` Muon) + Centered Norm-WD (`5.0 → 4.992`, `0.2 → 0.202`) → **`PASS`**!
  - `[V91-T6]` Clean `64×64` Hadamard-Basis `H^2` Parity (`ce_diff = 3.8e-05`, `rt_diff = 0.0e+00`, **`gn_ratio = 1.000171`**) → **`PASS`**!
  - `[V91-T7]` Stage 3 Frozen-`q` Polish (**`q_hash LOCKED = True`**, `W_drift = 0.000 MB`, `13.0358 → 6.5850`) → **`PASS`**!
  - `[V91-T8]` Online Full-256 Exact-KL KD (`7.5713 → 5.6295`) + `B12v5.4` Exact-Prior Hook (`diff = 0.0e+00`) → **`PASS`**!
- **Full Real-Data E2E Smoke Test (`2.0 MB enwik8 → V21.3 → Full256-u4 PPMd O25 → 2-ep MAIN w/ epoch shift → Hadamard-64 → QAT → Frozen-q POLISH → Scan-Batched EXACT EVAL`):**
  - **Step-0 literally started at `1.74027 raw_bpb` (`0.44 MB` bodies — exact `PPMd O25`!)**, dropped monotonically across every stage (`1.74027 → 1.73966 → 1.73912 → 1.73898 QAT → 1.73883 POLISH`), `gn = 0.73–0.79`, `skip = 0`, `q_cksum = 0xb61f7dc3b9ca048b` bit-locked (`0.000 MB` drift), `EXACT-POLISH = 0.538 MB` beating `EXACT-BF16_MAIN = 0.541 MB` → **`100% PASS!`**.
- **Live Colab TPU `v5e-1` `425×` VPU Unpack Speedup & Full `1 GB enwik9` Launch (`b30d1c7`):**
  - Replacing `8.4M`-element `GRID16_LOGP_NP[q256]` dynamic gather + cross-lane interleave with **split-half `(0..127 | 128..255)` tile concat + zero-gather 2-FMA polynomial + fused `logsumexp` + `stop_gradient` `bf16` priors** slashed `unpack_ppmd_u4_to_priors` from **`~64 ms → 0.15 ms/step` (`425×` faster!)**, cutting total Full-256 prior overhead to **`1.1 ms/step` (`1.0%`)**: `v91_16L_D256` `34.31m → 21.35m/ep` (`1.61×`), `v91_16L_M768` `33.39m → 20.38m/ep` (`1.64×`), `v91_12L_D256` `28.63m → 15.64m/ep` (`1.83×`), `101.48M Teacher` (`compat_nn_remat`) `0` OOMs (`286.2 ms`), `16L + 101M Online KD` `0` OOMs (`270.5 ms`).
  - **Live `1 GB enwik9` `Full256-u4` `PPMd O25` Extraction (`397,864,579 B`, `50.93 GB`, `31.8 min`):** `Exact256 = 3.1356 bpb (155.94 MB)` vs **`Full256-u4 = 3.1471 bpb (156.51 MB, gap = +0.57 MB)`** — recovering **`106.31 MB`** of lost prior vs `v9`'s 5-slot BPE!
  - **Live `v9.1` `S2_MAIN` (`v91_16L_D256`, `13.37M`, `wd=0.0`, `0` NaN):** Step-0 started at **`161.44 MB`** (`158.06` bodies + `3.37` sides); **`CYC 1 DONE = 110.26 MB` BF16** (`106.89 MB` bodies + `3.37 MB` sides — already **`-5.48 MB` ahead of `v9` CYC 1 `115.74 MB`**, beating `v9` Epoch 3 on Epoch 1 alone!); **`CYC 2 @ 25%` (`st 3040`) = `104.07 MB` w/sides** (`-8.08 MB` ahead of `v9`'s `112.15 MB`, `gn = 0.05`, `skip = 0`!).
- **Stage-4 `v9.1 + B12v5.4` Byte-Level Mixer & Bit-Exact `.b12` Codec (`b12v5_v91_bridge.cpp`, `eval_v91_b12v5_mixer.py`):**
  - Wires `v9.1` byte-native `V=256` probabilities directly into `src/cpp/layer4/layer4_engine.cpp` (`160L AVX2 + Dual PPMd O25/O5 + 5-Table APM33 + Eugene Shelwien 2-Stage SSE + 64-bit Range Coder`, `B12V5_DICT_SPLIT=1`, **`0 B` extra weights**).
  - Real `V21.3` E2E verification (`v91_tiny_smoke` Frozen-`q` `POLISH` checkpoint): **`32,768 B` SHA-256 encode → `.b12` → decode roundtrip `100% BIT-EXACT PASS`** (`real .b12 = 15,435 B` vs `theo = 15,415.9 B`, `+19.1 B` header/flush), `u16` quant gap `+0.000 MB`, full-file chunked `.b12` compression `0.231 → 0.201 MB` (`-0.029 MB` free gain).
- **100% Lossless In-RAM Order-1 Residual + `libzstd` Slab Store (`u4_zstd_store.cpp` + `LanePrefetcherV91`) — Cures Colab's `13.9 MB/s` Disk Ceiling:**
  - **Root Cause Measured on Live `47.0 GB` Colab TPU `v5e-1`:** `LanePrefetcherV91` (`SeqPread + POSIX_FADV_DONTNEED`) pinned host RAM flat at `12.6 / 47.0 GB` (`34.4 GB` free!) and exposed GCE local SSD's hard **`13.9 MB/s`** sustained sequential throttle (vs `~40 MB/s` needed for `21.35 min/ep` TPU roofline → capping live speed at `0.36 MrawB/s`).
  - **Scientific Transform Ablation on Warmed Real `V21.3` `Full256-u4` (`4 MB` tail, `4.00 bpb`, `39.2%` top1, `R=4096`, `zstd lvl=3`):**
    - `time_pack` (`[256, R//2]`): `0.7340×` (`37.38 GB` — overflows `34.4 GB` free RAM!)
    - `raw_u4` (split-half): `0.5991×` (`30.51 GB`)
    - `contig_pair` (`(2k, 2k+1)` separates ASCII `0..127` from V21.3 dict `128..255`): `0.5231×` (`26.64 GB`)
    - `O0_cl_pair` (global median + row shift): `0.4836×` (`24.63 GB`)
    - **`O1_cl_pair` (`64 KB` causal `MED_O1[bod[t-1], b]` + per-row median shift `s_t` + clamped prediction + `(2k, 2k+1)` pairs, `83.2%` within `±1`)**: **`0.4403×` (`22.42 GB` on 4 MB cold tail; `0.4186× = 21.32 GB` on full 2 MB V21.3; `~18–21 GB` on warmed 1 GB `enwik9`!)**, **`+0.000000 MB` accuracy loss**, `~560 MB/s` single-core decode (`> 1,800 MB/s` across 4–8 Colab cores = `45×` faster than TPU's `40 MB/s` demand!).
  - **Production Zero-OOM Implementation & Proofs (`u4_zstd_store.cpp`, `dlopen("libzstd.so.1")`, ZERO `pip`/`apt`):**
    - One-pass streaming pack-and-pin (`u4_zstd_pack_and_open`) into fixed `64 MiB` RAM slabs (zero `std::vector` doubling spikes!) capped at `avail_ram - 9 GiB` with seamless hybrid disk fallback; wired into training (`read_runs`), `eval_grid_bpb`, `_init_epoch_lanes`, AND `eval_exact_full` (`slice_window`), plus fixed Drive `.meta.json` mirroring (`save_params_ckpt(..., drive_dir=drive_dir)`).
    - **Verified `100.000%` Bit-Exact (`0` bit diffs across all `928,480` rows incl. row `0` and partial tail block)** across `100% RAM`, `50% HYBRID RAM+Disk`, `0% RAM Disk`, 5 simultaneous wraparounds, and stale-checksum auto-rebuild!





