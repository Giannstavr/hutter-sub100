# `hutter-sub100` — Custom Path A: 15-Brick Master Tracker

**Goal:** Build our own clean, fast, custom Hutter Prize compressor (`V15` Byte Mode + Looped Hybrid Transformer + Classical Bit-Mixer + `BITLSTM`) brick by brick, porting every high-ROI compression advantage from `cmix-neif 2.0` and `Ex-Girlfriend 2.0` without legacy bloat, to beat **`92.45 MB`** (`cmix-neif 2.0` `93.39 MB` - 1%) inside **1 CPU core, ≤ 10 GiB RAM, ≤ 50h**.

**Current Verified Baseline (`25 MB enwik8`, `10.27 MB V15`, `12` ep, `W=1024`, `1.54M` looped):**
- `Real C++ PPMd O12` alone: `3.7369 bpb_stream` (`1.7460 bpb` total)
- `V15 + Imp #1–3 + 1.54M RoPE 3×3`: **`2.8423 bpb_stream`** (`-23.94%` vs PPMd, est. `~125–135 MB` on `1 GB enwik9`, `~6–8h` 1-core AVX2)

---

## The 15 Bricks Checklist

### Layer 1: Pre-LLM & Stream Structure
- [x] **B1+ — Multi-Bot Template & Columnar Arithmetic Extractor (`src/brick_b1_bot_templates.py`, wired into `src/layer1_v17.py`)** *(VERIFIED 100% BIT-EXACT on FULL `1,000,000,000 B` `data/enwik9`! Strips `79.99 MB` raw across `33,761` `dem1`, `32,862` `dem2`, `32,861` `dem3`, `32,046` `dem4`, `29,245` `geog`, `23,632` `mapit` (`17,584` deduped), `22,853` `lead`, `21,664` `coord`, `1,766` UT Austin maps, `34` `yearbox`. Shrinks `V16` bodies `401.63 → 368.35 MB` (`-33.28 MB`, `-8.29%`), saves **`-2.76 MB`** Zstd-6 on top of `V16` across full 1 GB (`-1.73 MB` / `-14.1%` in Chunk 6 alone!), decodes full 1 GB in `2.6 min` (`6.37 MB/s`)!)*
- [ ] **B2 — Dictionary & Contributors Coded as Articles 1–2** (+ PPMd pre-warming on dict codes/stems; `-0.3 to -0.6 MB`)
- [~] **B3 — Reversible Text Rules + Zero-Cost Fed Context Prompts** (`B3a` `#Section`/`Namespace:` link folding + `B3b` category sort-key title/biographical copy marks **VERIFIED in `V16`** on 100 MB `enwik8`; zero-cost LM prompts pending)
- [~] **B4 — Metadata Predictors + IPv4 Packing + Grammar Automaton** (`B4b` binary 4-byte IPv4 packing **VERIFIED in `V16`** on 100 MB `enwik8`; `B4a` linear `rid(pid)` cut `+1.6 KB`; grammar bit-skipping pending)

### Layer 2: Transformer Architecture, Inputs & Weight Compression *(Active Now!)*
- [ ] **B5 — Attention Residuals (`AttnRes`)** (switched to **Gated AttnRes** preserving identity skip at step 0; ready in `ae91028`)
- [ ] **B6 — Value Embeddings + Shared KV (GQA-2)** (upgraded from MQA-1 to **2-head GQA** + token value embedding; ready in `ae91028`)
- [ ] **B7 — Rich Per-Byte Inputs to Transformer** (full 256-way PPMd distribution projection + longest-match byte & match-length channel; ready in `ae91028`)
- [~] **B8 — Hybrid Linear Attention (`KDA` / Gated DeltaNet)** *(DEFERRED: plain GLA tested `+0.1306 bpb` worse & `3×` slower than fused RoPE MQA! Only revisit with true Householder KDA Triton/CUDA kernels!)*
- [x] **B9 — Real Proximal RD-QAT (`-7..7` INT4 STE + Entropy Loss)** *(VERIFIED: `3.0533 FP16 → 3.0505 INT4 QAT` = **0.000 bpb loss**, cutting weights `3.87 → 3.02 b/p` with `30.6%` zeros!)*

### Layer 3: Online Retrieval & Adaptation (`0 B` Stored Weights)
- [ ] **B10 — Production `SEMCACHE` + RetoMaton Pointer-Following + End-Stage AdaGrad** (4-bit LSH/SimHash ring buffer, byte-by-byte continuation following up to 24B, AdaGrad logistic end-stage; `-2.5 to -4.0 MB`)
- [ ] **B11 — Online Fast-Weight Head on MLP Blocks** (`Ex-GF 1.0/2.0`: online fast weights on last MLP blocks fed as separate expert to bit-mixer; `-0.8 to -1.5 MB`)

### Layer 4: Classical Context Bank, Mixer & `BITLSTM` *(BUILT & VERIFIED!)*
- [x] **B12 — Deep Classical Context Bank (`src/cpp_layer4/layer4_engine.cpp` + `src/layer4_b12_b14.py`)** *(32-lane AVX2 bank: 5-order Byte+Word Match w/ bit-mismatch recovery, 10 sparse word orders, Dense O1 + O2/O3/O4/O6 + Skip-(1,3)/(2,4) + Double-Indirect + Bracket stack + Wiki Grammar-Match (piped links + title echo) + Line-Col + Run-Len! Uses **Nibble-Coalesced 16-Byte Cache-Line Blocks + Zero-Cost Slot-0 Collision Tags** = `4×` fewer DRAM misses & zero hash-collision pollution + 1-byte 256-state PAQ automaton + pre-stretched StateMaps!)*
- [x] **B13 — 2-Stage E2E Neural Bit-Mixer + Adaptive Depth + Bayes4 + Dual SSE** *(16 flat L2/L3-hot AVX2 L0 mixers `~1 MB` total, selective RMS column preconditioning on lanes `6..31`, L1 base + 64 additive context rows with E2E backprop, Bayesian 4-expert fixed-share, 2-stage linear-interpolated Shelwien SSE, and 16-feature warmed-up Adaptive Depth fast-path gate! **Locally verified on 2 MB `V16` `enwik8`:** Pure classical `B12+B13` hits **`3.6326 bpb_stream`**, **beating `pyppmd O12` (`3.8169`) by `-0.1843 bpb` (`-4.83%`) with ZERO PPMd and ZERO Transformer**; Adaptive Depth `tau=7.5` costs only **`+0.0004 bpb`**!)*
- [x] **B14 — Rich-Input Continuous-State `BITLSTM-48` (NEVER Reset!)** *(Reads 32-dim rich B12+B13 features: all 16 L0 logits + L1/Bayes/SSE1/SSE2 + raw experts + surprise/entropy/V15-zone. Trained w/ Stateful TBPTT, evaluated in a single continuous no-reset pass, + built-in **AVX2 LUT-tanh C++ INT8 inference kernel**! Locally verified **`-0.0194 bpb`** on top of `B12+B13` for only **`14.2 KB` LZMA-9 weights** → **`3.6132 bpb_stream`** (`-5.34%` vs `pyppmd O12`)! Wired into `kaggle/run_v15_ppmd_residual.py` for full C++ AVX2 + LM A/B!)*

### Layer 5: Executable Packaging
- [ ] **B15 — Custom 2-Stage x86-64 Self-Extracting Packer** (Crinkler/oneKpaq + PAQ x86-64 instruction-length decoder; `~395 KB` total stub; `-0.25 MB`)

---

## Verified Milestone Log

| Date | Milestone | `25 MB` `bpb_stream` | vs. `PPMd O12` | Params (`2×` wt) | Est. `1 GB enwik9` `S` |
|---|---|---:|---:|---:|---:|
| 2026-12-03 | `V15` + Real C++ `PPMd O12` alone | `3.7369` | `0.00%` | `0` (`0 MB`) | `~160–172 MB` |
| 2026-12-03 | `+ Imp #1–3` (`0.49M` `2×2` RoPE) | `3.0517` | `-18.34%` | `0.49M` (`0.32 MB`) | `~131–140 MB` |
| 2026-12-04 | `+ Imp #4` (`1.54M` `3×3` RoPE) | `2.8423` | `-23.94%` | `1.54M` (`0.96 MB`) | `~125–135 MB` |
| 2026-12-05 | `B5–B9` w/ plain GLA (`1.60M`) | `2.9729` *(GLA hurt!)* | `-20.44%` | `1.60M` (`1.51 MB` exact) | *B9 QAT verified; GLA dropped* |
| *Next* | **`V16 + B5 (Gated) + B6 (GQA-2) + B7 + B9`** (`ae91028`, `eff_B=32` on `2× T4`) | *ready to run* | — | `1.54M` | *measuring...* |
