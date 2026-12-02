# `hutter-sub100` — Master Research Roadmap & Live Status

**Goal:** Beat BOTH the official Hutter Prize record (`100,424,672` B, `fx2-cmix-T`) **AND** the entire pending verification queue (`cmix-neif 2.0` @ **`93,388,956` B**, submitted Oct 30, 2026) by ≥ 1% → **Must beat `≤ 92,455,066` B (`92.45 MB`)**, targeting **`86–89 MB`** (€20,000–€37,000+ Hutter Prize payout) under strict official rules (1 CPU core, ≤ ~50h, ≤ 10 GB RAM, bit-exact Intel/AMD, GPLv3).

### Real Competitive Frontier (Verified Dec 2026)
- **Official Paid Record:** `fx2-cmix-T` (Jul 24, 2026) = `100,424,672` B (€37,300)
- **Pending Verification Queue (5 claims, €35,898 total):**
  1. `zmix 1.0` (Sep 14, 2026): `99,312,424` B
  2. `cmix-lex-transformer lexth11c` (Sep 27, 2026): `99,313,750` B *(€0 — blocked by zmix)*
  3. `cmix-neif 1.0` (Oct 5, 2026): `95,914,051` B
  4. `cmix-neif-beehive` (Oct 23, 2026): `94,705,591` B
  5. **`cmix-neif 2.0` (Oct 30, 2026): `93,388,956` B** ← **REAL TARGET TO BEAT (`≤ 92.45 MB`)!**
- **Unrestricted LTCB (non-Hutter, 24.3 GiB RAM / 95h):** `Ex-Girlfriend 2.0` = `88,983,124` B

---

## 1. PROVEN & VERIFIED WINS (Keep 100%)

| # | Innovation | Layer | Verified Result | Est. `enwik9` Impact | Code |
|---|---|---|---|---|---|
| **W1** | **Layer 1 `V14d` Algorithmic Preprocessor** (Columnar XML + 32-Knot `rid→ts` Spline + `user↔id` Bijection + Self/Short-Title + URL Split + Years/Dates + IW Split + 1B Markup + **Decoupled Semantic TSP** + **P3 Context-Predictive Case Folding** + **`1×` Wikipedia-Learned Alpha-Sorted 48k 1B/2B/3B MDL Dict**) | Layer 1 (Pre-LLM) | **Full 100 MB `enwik8` 100% bit-exact verified (`100,000,000 B`)!** `23,015,512 B` (`1.8412 bpb`) vs Champion `fx2-cmix` `23,609,584 B` (`1.8888 bpb`) = **`-594,072 B` (`-2.52%` total / `-1.77%` archive-only)** & **`-24.6%` shorter LLM stream** (`55.87 → 42.14 MB`, `1.33×` faster Layer 2!). Also proven in `N3` to **HELP Layer 2 Transformer** (`-6.11%` to `-7.57%` better end-to-end stream in 4 ep!). | **`-1.2 to -1.6 MB`** on Layer 1 alone + **`1.33×` faster** Layer 2 | `src/layer1_v14.py` |
| **W2** | **Decoupled Outlier-Preserving Proximal RD-QAT (`E01c`)** | Layer 2 (Weights) | Beats `B0` loss (`1.0829` vs `1.1001`, `-1.56%`) **AND** cuts weight size `-28.1%` (`3.52 → 2.53 b/p`, `-1.434 MB` `2×` penalty), **0% CPU slowdown**; plugs straight into Champion's `FX2TFWC2` range coder (`2.066 b/p` / `1.300 b/p`, plus `-2.08%` via `FX2TFWC3`) | **`-2.0 to -3.5 MB`** (or `2×` more params in same weight budget) | `src/quantization.py`, `src/weight_coder_v3.py` |
| **W3** | **Looped Recurrent-Depth Wide Transformer + Per-Loop Rank-8 LoRA (`Exp B`)** | Layer 2 (Arch) | **Lowest MDL total yet (`7.032 MB`, `-22.3%` vs `B0` `9.048 MB`)**; `4 unique wide blocks d=288 × 3 loops` matched `B0` loss with **40% smaller `2×` weight penalty (`3.055 MB`)** | **`-2.0 to -3.5 MB`** (packs wider/deeper brain into tiny weights) | `src/model.py` (`LoopAdapter`, `n_unique_layers`) |
| **W4** | **0-Byte `DynamicEval` (`lr=1.5e-4`) + `AdaptiveNeuralCache` (32k Similarity-Gated Top-k)** | Layer 2 (Online) | **MASSIVE 0-BYTE BREAKTHROUGH in `N4`:** `DynamicEval` (`-0.04550 nats/B`, `-2.07%`) + `AdaptiveNeuralCache` (`-0.05589 nats/B`, `-2.54%`) stacked **81% orthogonally** to **`-0.08224 nats/B` (`-3.74%` stream bits for 0 B weights!)** — **`8.7×` stronger** than v1 `E02`! | **`-1.8 to -3.0 MB`** (`0 MB` weights!) | `src/online_ttt.py`, `src/model.py` |
| **W5** | **Speculative Batched Single-Core CPU Decompression (`B=6..12`)** | Layer 3 (Systems / CPU) | **PROVEN ON 1 CPU THREAD:** `13M` model at `B=12` (`2.12 ms/tok`) is **2× faster** than `6M` at `B=1` (`4.35 ms/tok`)! Real net bit-exact decompression speedup: **`1.65×`** (order-4 `58%`), **`2.32×`** (order-12 PPMd `72%`), **`2.75×`** (`78%`)! | **`2.3–2.8×` free CPU speedup** → unlocks **13M–20M** model inside 50h! | `src/bench_speculative_cpu.py` |

---

## 2. RUNNING RIGHT NOW & NEXT MILESTONES

| # | Innovation | Layer | Status & Exact Next Action | Est. `enwik9` Impact |
|---|---|---|---|---|
| **N4** | **End-to-End `V14d` + `Exp B` (`4.44M` `4×3 d=288`) + Stacked 0-Byte TTT (`DynamicEval lr=1.5e-4` + `AdaptiveNeuralCache`)** | Layer 1 + 2 + Online | **DONE (`2026-12-02`)!** `V14d` (`20 MB → 8.40 MB`, `42%`) + `Exp B` (`4.44M`, `13.6 min`) + **Stacked 0-Byte TTT (`-0.08224 nats/B` = `-3.74%` FREE!)** achieved `1.4678 bpb` end-to-end (`7.199 MB` MDL = `-20.4%` vs `B0` `9.048 MB`). | **Calibrated `1 GB` projection: `~91.0 – 94.8 MB` (conservative) / `~87.5 – 91.5 MB` (with `16M` speculative CPU model)!** |
| **C1** | **Phase C — Base on `cmix-neif 2.0` (`93.39 MB`, GPLv3) + Port Our 4 Unique Weapons** | Full Stack (PyTorch + C++ AVX2) | **ACTIVE NOW.** Real `./cmix` `V14d` benchmark running on Kaggle Linux x86-64; `phase_c/fx2_rd_qat_patch.py` verified **`-1.84 to -2.47 MB`** pure `2×` weight savings on real `6m-q4-fp32.tfwc2`. Next: clone `cmix-neif 2.0` (`93.39 MB`) and port our 4 unique weapons that `cmix-neif 2.0` lacks: (1) `Layer 1 V14d`, (2) `Decoupled RD-QAT`, (3) `Looped-Wide Exp B`, (4) `Speculative Batched CPU B=8` (`2.3–2.8×` faster → unlocks larger brain + wider INT8 `SEMCACHE` inside `10 GB / 50h`). | **Target: `86 – 89 MB` inside `≤ 10 GB / ≤ 50h`** (`-4.5%` to `-7.5%` below `cmix-neif 2.0` = €22k–€37k!) |

---

## 3. TESTED / DEFERRED FOR LATER STAGE

| # | Idea | Status | Diagnosis / When to Revisit |
|---|---|---|---|
| **F1** | **Residual Prior Logits (`Exp A`: `log(P_prior) + Δ_LM`)** | Tested on weak order-1 bigram (`1.0887`, tied `E01c`) | Re-test directly on **real order-12 PPMd probabilities** inside `fx2-cmix-transformer-v1` (where PPMd is ~`1.3 bpb`, not `5.0 bpb`). |
| **F2** | **Hierarchical Byte-Patch Transformer (`Exp C`, `P=4`)** | Fast (`33%` FLOPs/B, 17.5 min), but diverged at step ~500 in FP16 | Debug in FP32 / 10-sec local repro only if `V14d` + Speculative `B=8` still needs more CPU headroom. |
| **F3** | **Top-1 Sparse MoE FFN (`E04`, 4 experts + RD-QAT)** | Built in `model.py`, not yet run | Test if we want extra factual memorization capacity at constant CPU FLOPs. |
| **F4** | **PPMd-Entropy-Gated Dynamic Depth (`E03`)** | Built in `model.py`, not yet run | Best tested once hooked to real order-12 PPMd probabilities inside `fx2-cmix`. |
| **F5** | **Offline Frontier-Teacher KL Distillation** | Planned for final `enwik9` run | Train a larger teacher (or open-weights 7B) offline on GPU to generate soft probability targets → free `~2–4%` loss drop at 0 runtime cost. |
| **F6** | **`P2` 3-Byte Link-Graph Article Pointers** | Tested on 25 MB (`+464 B`, only 4% title match rate) | Re-test on full 1 GB `enwik9` where title match rate jumps from `4% → ~80%`. |

---

## 4. DISCARDED (Proven Worse by Ablation — Do Not Repeat)
- Splitting Wiki tables/templates out of `bodies` (`V6`, `+25.9 KB` worse — destroys table↔prose mutual information).
- Per-article MTF wikilink cache for LZMA (`V7`, `+1.8 KB` worse — LZMA already has 32 MB window).
- HTML entity unescaping with raw `"` escaping (`F1`, `+4.5 KB`) & LCP piped-link length-prefix (`F2`, `+2.3 KB`).
- Aggressive RMSProp `DynamicEval` `lr=1.5e-3` across `2.67M` params (`N3`, `+0.167 nats/B` overshoot — fixed to `1.5e-4` in `N4`).
