# `hutter-sub100` — Custom Path A: 15-Brick Master Tracker

**Goal:** Build our own clean, fast, custom Hutter Prize compressor (`V17` Byte Mode + Looped Hybrid Transformer + `SEMCACHE`/RetoMaton + Fast-Weights + AVX2 Classical Bit-Mixer + Continuous `BITLSTM`) brick by brick, porting every high-ROI compression advantage from `cmix-neif 2.0` and `Ex-Girlfriend 2.0` without legacy bloat — and going beyond them — to beat **`92.45 MB`** (`cmix-neif 2.0` `93.39 MB` - 1%) inside **1 CPU core, ≤ 10 GiB RAM, ≤ 50h**.

**Current Verified Baselines:**
- **Layer 1 (`100 MB strat100 = 1/10th enwik9`):** `V16` `18,339,043 B` → `V17` `18,269,250 B` → `V18` `18,199,724 B` → `V19` `18,172,482 B` → **`V20` `17,781,129 B` (`1.4502 bpb` @ 256 MB PPMd, `dec=16.1s` / `6.10 MB/s`, 100% bit-exact!)**
- **FULL `1,000,000,000 B` (`1 GB`) GLOBAL `enwik9` (NO LM, 1-Core CPU!):** **`V20 + B12v4 (64L AVX2) + Streaming PPMd O25 (8 GB RAM)` = `140,085,451 B` (`140.085 MB`, `1.1207 bpb_raw`!!)** — **`-27.03 MB` crush** over `V20 + PPMd O12 (1 GB)` (`167.116 MB`) in just **`3.37 hours`** (`29.0 KB/s`) on 1 CPU core!
- **Full Neural Stack (`25 MB enwik8`, `2× T4`, `12 ep`, `9.874M` INT4 `2.999 b/p`!):** **`2.6432 bpb_stream` (`-31.60%` vs `PPMd O20`!!, `C++ AVX2 INT8 B14 = 2.6291`)** — `V20` (`9.91 MB`) + `16L` `3:1` Delta-KDA/`W=2048` + `B9` INT4 (`2.999 b/p`, `33.9%` zeros!) + `B10/B11` + `64L B12v4` (`-0.0507`, `62.4 KB/s`!) + `B14` Continuous `BITLSTM-48`!

---

## The 15 Bricks Checklist

### Layer 1: Pre-LLM & Stream Structure
- [x] **B1+ — Multi-Bot Template & Columnar Arithmetic Extractor (`src/brick_b1_bot_templates.py`, wired into `src/layer1_v17.py`)** *(VERIFIED 100% BIT-EXACT on FULL `1,000,000,000 B` `data/enwik9`! Strips `79.99 MB` raw across `33,761` `dem1`, `32,862` `dem2`, `32,861` `dem3`, `32,046` `dem4`, `29,245` `geog`, `23,632` `mapit` (`17,584` deduped), `22,853` `lead`, `21,664` `coord`, `1,766` UT Austin maps, `34` `yearbox`. Shrinks `V16` bodies `401.63 → 368.35 MB` (`-33.28 MB`, `-8.29%`), saves **`-2.76 MB`** Zstd-6 on top of `V16` across full 1 GB (`-1.73 MB` / `-14.1%` in Chunk 6 alone!), decodes full 1 GB in `2.6 min` (`6.37 MB/s`)!)*
- [x] **B2 — Dictionary Front-Coding + Side-Stream Squeezes + Semantic Pre-LLM `V19` (`src/layer1_v18.py`, `src/layer1_v19.py`)** *(`V18`: Front-Coded `mdl_dict` `-26.3%` + Year-Delta Binary `nums_side` `-7.2%` = `-69.5 KB` on `strat100`. **`V19` (VERIFIED 100% BIT-EXACT on FULL `1,000,000,000 B` `enwik9`!):** adds `V5 lcp_suffix_pipes`, C-speed XML entity decoding `&quot;/&lt;/&gt;` + Wiki/HTML markup tokens, Exact Repeated Boilerplate Line Table `b1_boilerplate`, and 4 zero-body-impact side-stream squeezes (`url_domains` prefix+MTF32, `nums_oth` 3d+4d `uint16`, `cats` MTF-32, `comments` MTF-16) → **`-18.36 MB` bodies (`368.36 → 350.00 MB`, `-51.63 MB` vs `V16`!)**, **`-27.2 KB` PPMd on `strat100`** (`18,172,482 B`, `1.4821 bpb`), **`-1.37 MB` Zstd-6 on 1 GB**, **`dec=2.5 min` (`6.65 MB/s`)**!)*
- [~] **B3 — Reversible Text Rules + Zero-Cost Fed Context Prompts** (`B3a` `#Section`/`Namespace:` link folding + `B3b` category sort-key title/biographical copy marks **VERIFIED in `V16`** on 100 MB `enwik8`; zero-cost LM prompts pending)
- [~] **B4 — Metadata Predictors + IPv4 Packing + Grammar Automaton** (`B4b` binary 4-byte IPv4 packing **VERIFIED in `V16`** on 100 MB `enwik8`; `B4a` linear `rid(pid)` cut `+1.6 KB`; grammar bit-skipping pending)

### Layer 2: Transformer Architecture, Inputs & Weight Compression *(Active Now!)*
- [ ] **B5 — Attention Residuals (`AttnRes`)** (switched to **Gated AttnRes** preserving identity skip at step 0; ready in `ae91028`)
- [ ] **B6 — Value Embeddings + Shared KV (GQA-2)** (upgraded from MQA-1 to **2-head GQA** + token value embedding; ready in `ae91028`)
- [ ] **B7 — Rich Per-Byte Inputs to Transformer** (full 256-way PPMd distribution projection + longest-match byte & match-length channel; ready in `ae91028`)
- [~] **B8 — Hybrid Linear Attention (`KDA` / Gated DeltaNet)** *(DEFERRED: plain GLA tested `+0.1306 bpb` worse & `3×` slower than fused RoPE MQA! Only revisit with true Householder KDA Triton/CUDA kernels!)*
- [x] **B9 — Real Proximal RD-QAT (`-7..7` INT4 STE + Entropy Loss)** *(VERIFIED: `3.0533 FP16 → 3.0505 INT4 QAT` = **0.000 bpb loss**, cutting weights `3.87 → 3.02 b/p` with `30.6%` zeros!)*

### Layer 3: Online Retrieval & Adaptation (`0 B` Stored Weights) *(BUILT & VERIFIED!)*
- [x] **B10 — Production `SEMCACHE` + RetoMaton Pointer-Following + Online AdaGrad (`src/layer3_b10_b11.py`)** *(Running-mean hidden-state centering + uncertainty-gated 65K ring buffer + `4`-generation RetoMaton pointer-following up to `24 B` + per-confidence-bin Online AdaGrad combiner + 100× Numba-JIT chunk accelerator! Locally verified `-2.26 bpb` on 131 KB `V18` bodies w/ `71.9%` follower hit rate; wired into Kaggle runner!)*
- [x] **B11 — Online Fast-Weight Head (`src/layer3_b10_b11.py`)** *(Strictly causal RMSProp + L2-decay residual head `W_fast [d, 256], b_fast [256]` at `0 B` stored weights; exports BOTH combined `lm_probs_u16` (B12 lane 0) AND separate Fast-Weight expert `fw_probs_u16` directly into **B12 Lane 4**! Locally verified orthogonal stacking with `B10` (`-2.62 bpb` combined)!)*

### Layer 4: Classical Context Bank, Mixer & `BITLSTM` *(BUILT & VERIFIED!)*
- [x] **B12 — Deep Classical Context Bank (`src/cpp_layer4/layer4_engine.cpp` + `src/layer4_b12_b14.py`)** *(32-lane AVX2 bank: 5-order Byte+Word Match w/ bit-mismatch recovery, 10 sparse word orders, Dense O1 + O2/O3/O4/O6 + Skip-(1,3)/(2,4) + Double-Indirect + Bracket stack + Wiki Grammar-Match (piped links + title echo) + Line-Col + Run-Len! Uses **Nibble-Coalesced 16-Byte Cache-Line Blocks + Zero-Cost Slot-0 Collision Tags** = `4×` fewer DRAM misses & zero hash-collision pollution + 1-byte 256-state PAQ automaton + pre-stretched StateMaps!)*
- [x] **B13 — 2-Stage E2E Neural Bit-Mixer + Adaptive Depth + Bayes4 + Dual SSE** *(16 flat L2/L3-hot AVX2 L0 mixers `~1 MB` total, selective RMS column preconditioning on lanes `6..31`, L1 base + 64 additive context rows with E2E backprop, Bayesian 4-expert fixed-share, 2-stage linear-interpolated Shelwien SSE, and 16-feature warmed-up Adaptive Depth fast-path gate! **Locally verified on 2 MB `V16` `enwik8`:** Pure classical `B12+B13` hits **`3.6326 bpb_stream`**, **beating `pyppmd O12` (`3.8169`) by `-0.1843 bpb` (`-4.83%`) with ZERO PPMd and ZERO Transformer**; Adaptive Depth `tau=7.5` costs only **`+0.0004 bpb`**!)*
- [x] **B14 — Rich-Input Continuous-State `BITLSTM-48` (NEVER Reset!)** *(Reads 32-dim rich B12+B13 features: all 16 L0 logits + L1/Bayes/SSE1/SSE2 + raw experts + surprise/entropy/V15-zone. Trained w/ Stateful TBPTT, evaluated in a single continuous no-reset pass, + built-in **AVX2 LUT-tanh C++ INT8 inference kernel**! Locally verified **`-0.0194 bpb`** on top of `B12+B13` for only **`14.2 KB` LZMA-9 weights** → **`3.6132 bpb_stream`** (`-5.34%` vs `pyppmd O12`)! Wired into `kaggle/run_v15_ppmd_residual.py` for full C++ AVX2 + LM A/B!)*

### Layer 5: Executable Packaging
- [ ] **B15 — Custom 2-Stage x86-64 Self-Extracting Packer** (Crinkler/oneKpaq + PAQ x86-64 instruction-length decoder; `~395 KB` total stub; `-0.25 MB`)

---

## Verified Milestone Log

| Date | Milestone | Benchmark Slice | `bpb_stream` | vs. `PPMd O12` | Params (`2×` wt) | Notes |
|---|---|---|---:|---:|---:|---|
| 2026-12-03 | `V15` + Real C++ `PPMd O12` alone | `25 MB enwik8` | `3.7369` | `0.00%` | `0` (`0 MB`) | `~160–172 MB` est on `enwik9` |
| 2026-12-03 | `+ Imp #1–3` (`0.49M` `2×2` RoPE) | `25 MB enwik8` | `3.0517` | `-18.34%` | `0.49M` (`0.32 MB`) | `~131–140 MB` est on `enwik9` |
| 2026-12-04 | `+ Imp #4` (`1.54M` `3×3` RoPE) | `25 MB enwik8` | `2.8423` | `-23.94%` | `1.54M` (`0.96 MB`) | `~125–135 MB` est on `enwik9` |
| 2026-12-05 | `B5–B9` w/ plain GLA (`1.60M`) | `25 MB enwik8` | `2.9729` | `-20.44%` | `1.60M` (`1.51 MB`) | *B9 QAT verified; plain GLA dropped* |
| 2026-12-05 | **Layer 1 `V16` + Numba-JIT** | `100 MB enwik8` | `1.8304` *(total)* | `-3.09%` vs `fx2` | `0` | `22,880,568 B`, `dec=12.4s` (`3.8×` faster) |
| 2026-12-05 | **Layer 1 `V17` (`V16 + B1+`)** | **`1,000 MB enwik9`** | — | `-8.29%` bodies | `0` | **100% bit-exact**, `-33.28 MB` bodies, `-2.76 MB` Zstd-6 |
| 2026-12-06 | **Bricks `B12+B13+B14` v3 (no LM/PPMd!)** | `strat10` `V18` | **`3.3549`** | **`-4.84%`** | `0` *(no LM)* | O5+O8, 2-way Match (`40.1%`), `rate_lut`, L1 AdaGrad! |
| 2026-12-06 | **Layer 1 `V18` (`V17 + FC-Dict + YrNums`)** | **`100 MB strat100`** | **`1.4844`** *(total)* | `-139.3 KB` vs `V16` | `0` | **`18,199,724 B`**, `dec=11.5s` (`8.53 MB/s`), **100% EXACT**! |
| 2026-12-06 | `V16 + B5/B6(GQA-2)/B7/B9` (`ae91028`, `2× T4`) | `25 MB enwik8` | `2.8776` | `-23.01%` | `1.54M` (`1.61 MB` INT4!) | `3.09 b/p` (`28.3%` zeros), `18.4m`; old 8-in mixer only `-0.0039`! |
| 2026-12-06 | **FULL STACK: `V18 + B5/B6(MHA+VE)/B7/B9 + B10/B11 + B12/B13/B14 v3`** (`949110b`) | **`25 MB enwik8`** | **`2.8277`** | **`-24.39%`** | `1.79M` (`2.06 MB` INT4!) | **NEW RECORD!** `B10` `-0.0317`, `B11` `-0.0170`, `B12+B13` **`-0.0454`** (`12×` Legacy!), `B14` `-0.0080` (`INT8 -0.0076`, `60.7 KB/s` 1-core!), `3.08 b/p`! |
| 2026-12-06 | **Layer 1 `V19` (`src/layer1_v19.py`)** | **`100 MB strat100`** | **`1.4821`** *(total)* | **`-27.2 KB` vs `V18`** | `0` | **`18,172,482 B`** (`-166.6 KB` vs `V16`), `-1.71 MB` bodies; **`B12+B13` verified `-1,036 B` on `strat10` (NOT noisy!)** |
| 2026-12-06 | **Layer 1 `V19` FULL 1 GB** | **`1,000 MB enwik9`** | — | **`-4.98%` bodies** | `0` | **100% BIT-EXACT**, **`350.00 MB` bodies (`-51.63 MB` vs `V16`!)**, **`-1.37 MB` Zstd-6 vs `V18`**, **`dec=150.5s` (`6.65 MB/s`)**! |
| 2026-12-06 | **Layer 1 `V20` (`V19 + V20-A` Taxobox Tree + SuccBox)** | **`100 MB strat100`** | **`1.4502`** *(256MB)* | **`-6.9 KB` vs `V19`** | `0` | **`17,781,129 B`** (`18,165,573 B` @ 128MB, `741` zero-bit taxo predictions!), `dec=16.1s` (`6.10 MB/s`), **100% EXACT**! |
| 2026-12-06 | **Global Single-Pass `V20` (`1×200M` vs `2×100M`)** | **`200 MB enwik9`** | **`1.6382`** *(256MB)* | **`-469.7 KB`!** | `0` | **`40,954,940 B`** vs `41,424,683 B` (`-262.6 KB` PPMd + `-207.2 KB` side), **100% EXACT** (`~-4 to -6.5 MB` on full 1 GB)! |
| 2026-12-06 | **FULL 1 GB GLOBAL SINGLE-PASS (`V18` / `V19` / `V20`)** | **`1,000 MB enwik9`** | **`1.3369`** *(1GB PPMd)* | **`-400.2 KB` (`V18→V20`)** | `0` *(NO LM!)* | **100% SHA-256 BIT-EXACT!** `V18`: `167.516 MB` (`372.49 MB` bodies) → `V19`: `167.156 MB` (`353.81 MB`) → **`V20`: `167.116 MB` (`352.00 MB` bodies, `11,835` 0-bit taxo preds, `dec=200s`, peak RSS `2.4 GB`!)** |
| 2026-12-06 | **Gap #1+#2: `V20` + `B12v4 (64L AVX2)` + `Streaming PPMd O25 (4 GB)`** | **`100 MB enwik8`** | **`3.2933`** *(bodies)* | **`-10.81%` vs `1GB O12`** | `0` *(NO LM!)* | **`18,083,235 B` (`18.083 MB`, `1.4467 bpb_raw`!!)** vs `20.057 MB` (`-1.974 MB`!), `31.6 KB/s` 1-core (`20.9m`, ~`3.1h` on 1 GB; projects **`~151 MB` NO-LM on 1 GB `enwik9`**!) |
| 2026-12-07 | **FULL 1 GB NO-LM RECORD: `V20 + B12v4 (64L AVX2) + Streaming PPMd O25 (8 GB)`** | **`1,000 MB enwik9`** | **`2.7616`** *(bodies)* | **`-18.2%` vs `1GB O12`** | `0` *(NO LM!)* | **`140,085,451 B` (`140.085 MB`, `1.1207 bpb_raw`!!)** (`121.51 MB` bodies + `18.57 MB` side) — **`-27.03 MB` crush** vs `167.12 MB` in just **`3.37h`** (`29.0 KB/s` 1-core)! |
| 2026-12-07 | **FULL NEURAL RECORD: `V20 + 9.87M Delta-KDA/W2048 INT4 + B10/B11 + 64L B12v4 + B14`** (`8ecff57`) | **`25 MB enwik8`** | **`2.6432`** *(INT8 `2.6291`!)* | **`-31.60%` vs `PPMd O20`** | `9.874M` (`8.18 MB` `2×`, **`2.999 b/p`**!) | **NEW ALL-TIME RECORD!** `33.9%` zeros, `B12v4-64L` **`-0.0507`** (`62.4 KB/s`!), `B14` `-0.0064` (`64.2 KB/s`!), still plunging at 12 ep! *(Note: 16-bit LSH too sparse on 25 MB: `-0.0034` vs `-0.0317` exact ring -> switch to hybrid 8K ring + 11-bit GPU LSH!)* |
