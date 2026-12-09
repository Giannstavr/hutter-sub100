# `hutter-sub100` — Master Research Roadmap, Frozen 1 GB Pipeline & Gap Audit

**Last Updated:** 2026-12-08  
**Goal:** Beat BOTH the official Hutter Prize record (`100,424,672` B, `fx2-cmix-T`) **AND** the entire pending verification queue (`cmix-neif 2.0` @ **`93,388,956` B**, submitted Oct 30, 2026) by ≥ 1% → **Must beat `≤ 92,455,066` B (`92.45 MB`)**, targeting **`86–90 MB`** under strict official Hutter Prize rules (**1 CPU core, ≤ ~50h, ≤ 10 GiB RAM, 100% bit-exact Intel/AMD x86-64, GPLv3**).

### Real Competitive Frontier (Verified Dec 2026)
- **Official Paid Record:** `fx2-cmix-T` (Jul 24, 2026) = `100,424,672` B
- **Pending Verification Queue:**
  1. `zmix 1.0`: `99,312,424` B
  2. `cmix-lex-transformer lexth11c`: `99,313,750` B
  3. `cmix-neif 1.0`: `95,914,051` B
  4. `cmix-neif-beehive`: `94,705,591` B
  5. **`cmix-neif 2.0` (Oct 30, 2026): `93,388,956` B** ← **REAL TARGET TO BEAT (`≤ 92.45 MB`)!**
- **Unrestricted LTCB (non-Hutter, 24.3 GiB RAM / 95h):** `Ex-Girlfriend 2.0` = `88,983,124` B

---

## 1. OUR CURRENT BEST END-TO-END 1 GB `enwik9` PIPELINE (PROVEN, REAL ARITHMETIC-CODED, ZERO LM!)

**Current Verified Real Compressed Total (NO LM YET):** **`137,307,857` B (`137.308 MB` | `1.0985 bpb_raw`)**  
**Remaining Gap to Beat Hutter Queue (`≤ 92.455 MB`):** **`-44.85 MB`** (to be delivered by Phase 2 Neural LM + `B10`/`B11` + `B14` `BITLSTM-48`, minus compressed 2× LM weight penalty!).

### Exact Dataflow (`1,000,000,000 B` `enwik9` → Compressed Streams)
```text
enwik9 (1,000,000,000 B | sha256=159b85351e5f76e6...)
   │
   ▼  [Stage 1] Layer 1 V20 Preprocessor (src/preproc/layer1_v20.py) — 100% SHA-256 BIT-EXACT VERIFIED on full 1 GB!
      • Columnar XML + 32-knot rid→ts spline + user↔id bijection + redirects + URL/IW/nums splits
      • V19 B1+ Bot Template Stripping (79.99 MB stripped) + V20-A Taxobox & Succession Boxes (3.44 MB stripped)
      • Link-Graph + Category + Rare-Word Global Greedy TSP Reordering (172,343 articles, 242s)
      • P3 Context-Predictive Case Folding + 1× 48k Alpha-Sorted MDL Dictionary (0x80..0xFF)
      • Runtime: enc=768.3s (12.8m), dec=193.2s (3.2m), RSS=1.4 GB
   ├──▶ bodies.bin (352,001,901 B = 35.20% of raw enwik9 — FROZEN!)
   │       │
   │       ▼  [Stage 4] C++17 AVX2 B12v4-64L + Streaming PPMd O25 + Real 32-bit PAQ Range Coder
   │          (src/cpp/layer4/layer4_engine.cpp + src/cpp/ppmd/ppmd.cpp)
   │          • 64 AVX2 lanes (PPMd O25 + 52 Nibble-Coalesced tables + 5-Order 2-Way Match + Wiki Grammar + SSE1/SSE2)
   │          • Runtime: 2.68h (36.5 KB/s), 14 GB PPMd O25 (NOTE: see Gap #3 for ≤10 GiB Hutter RAM rule!)
   │       └──▶ bodies_b12v4_o25.b12 = 121,693,705 B (121.694 MB | 2.7659 bpb_s)
   │            + Deterministic 1 GB Per-Byte Maps:
   │              • prelm_byte_bits_u8.bin (352,001,901 B) — exact B12v4+PPMd bit cost per byte
   │              • ppmd_byte_diag_u8.bin  (352,001,901 B) — exact PPMd O25 top-1 HIT/MISS flag + bits
   │
   └──▶ sides_raw/ (74 raw streams, 74.02 MB)
           │
           ▼  [Stage 2] Side-Stream Squeeze v2 (src/preproc/side_stream_squeeze.py) — 100% BIT-EXACT VERIFIED on all 74 1 GB streams!
              • 13 pure-integer lossless transforms (0 body impact!): RID-sorted causal EMA ts_res (-279 KB),
                columnar Census tables (-171 KB), redirect-split rids (-66 KB), nums_oth_lo bucketing (-65 KB),
                MTF-host reversed-TLD url_paths bucketing (-58 KB), Fenwick circular-delta content_perm (-51 KB),
                RID-order MTF usernames/comments (-80 KB), planar microdeg coords (-24 KB), etc.
              • Runtime: enc=5.6s, dec=5.8s, 74 → 122 streams (120 non-empty)
           ▼  [Stage 3] Per-Stream Best of (LZMA-6, PPMd7 O12/O16, B12v4-64L + PPMd O25 >= 20 KB)
              • Runtime: 1,309s (21.8 min), RSS=0.5 GB
           └──▶ sides_v2_compressed/ (120 real compressed files) = 15,614,152 B on disk (15.614 MB, -1.082 MB vs v1!)
```

### Frozen 1 GB Pre-LM Artifacts (Saved Locally & on Kaggle!)
- **Kaggle Dataset (v3, 201 files, `ready`):** `stavrosgiannopoulos/enwik9-v20-prelm-1gb`
- **Local Mirror (`.gitignore`d):** `data/prelm_1gb/`
  - `bodies.bin` (`352,001,901 B`)
  - `bodies_b12v4_o25.b12` (`121,693,705 B`)
  - `prelm_byte_bits_u8.bin` (`352,001,901 B`)
  - `ppmd_byte_diag_u8.bin` (`352,001,901 B`)
  - `sides_raw/` (`74` raw streams, `74.02 MB`)
  - `sides_v2_compressed/` (`120` compressed streams, `15,614,152 B`) + `sides_v2_results.json`
  - `meta.json` & `enwik9_global_cpu_results.json`

### Key 1 GB Per-Byte Difficulty & PPMd Findings (Measured Across All `352,001,901` Bytes)
- **PPMd O25 Top-1 HIT:** `173,274,227 B` (**49.23%**) → carry only **`13.77 MB` (`11.3%`)** of `121.69 MB` (`0.636 bpb` mean)
- **PPMd O25 Top-1 MISS:** `178,727,674 B` (**50.77%**) → carry **`107.92 MB` (`88.7%`)** of `121.69 MB` (`~4.83 bpb` mean)!
- **Consecutive HIT streaks:** Mean `2.81 B`, max `51,647 B`; `40.81%` of bytes in runs `≥ 2`, `27.10%` in runs `≥ 4`, `16.39%` in runs `≥ 8`.
- **Causal Confidence Gate (LOCKED at `tau = 0.90`):** Skips `69.21M / 352.00M` bytes (**`19.66%`**) at `96.70%` PPMd accuracy (`~0.35–0.49 MB` est. max LM cost), cutting decode LM calls `352.00M → 282.89M` (`-19.6%`, Lazy alone) and **`221.17M`** (**`-37.2%`**, `1.59 B/call`) with Adaptive Speculative (`mc=0.45`), and encode calls to **`40.30M`** (`8.74 B/call`, `tile=8`) — all with **ZERO gaps in the LM context window**!
- **GPU Hard-Byte Training Focus:** Trivial `< 0.25 bit` bytes = `26.5%` of bytes carrying only `0.5%` of bits; `≥ 2.0 bit` bytes = `48.6%` carrying `90.7%` (`110.42 MB`) of all bits!

---

## 2. ALL PROVEN & VERIFIED WINS (KEEP 100%)

| # | Innovation | Layer | Verified Result | Code |
|---|---|---|---|---|
| **W1** | **Layer 1 `V20` Preprocessor** (Columnar XML + B1+ Bots + Taxobox/Succession + Link-Graph TSP + P3 Case + 1× 48k MDL Dict) | Layer 1 (Pre-LM) | **Full 1 GB `enwik9` 100% SHA-256 bit-exact!** Shrinks `1,000 MB → 352.00 MB` bodies (`-64.8%`!). `enc=12.8m`, `dec=3.2m`, `1.4 GB` RSS. | `src/preproc/layer1_v20.py`, `layer1_v19.py`, `brick_b1_bot_templates.py`, `brick_v20a_taxo_succ.py` |
| **W2** | **Side-Stream Squeeze v2 + `B12v4-O25 >= 20 KB`** | Layer 1 (Sides) | **100% bit-exact on all 74 real 1 GB side-streams!** Crushed compressed sides `18.57 MB → 16.70 MB → 15.614 MB` (`-1.082 MB` in 21.8 min, `0.5 GB` RSS, 0 body impact!). | `src/preproc/side_stream_squeeze.py`, `kaggle/run_enwik9_global_cpu.py` |
| **W3** | **C++17 AVX2 `B12v4-64L` + Streaming `PPMd O25` + Real 32-bit PAQ Range Coder** | Layer 4 (Mixer/AC) | **Full 1 GB `enwik9` real arithmetic-coded NO-LM = `137.308 MB`** (`121.694 MB` bodies + `15.614 MB` sides). Fixed `ppmd.cpp` `HeapStart` leak & dead `ConvertSQ` loop (`+26%` faster → `36.5 KB/s`). | `src/cpp/layer4/layer4_engine.cpp`, `src/cpp/ppmd/ppmd.cpp` |
| **W4** | **Symmetric C++ `B12V4CodecSession` + Read-Only `PPMd::PeekDraftK` + Strictly Row-Invariant AVX2 `det_sgemm_nt`** | Layer 2↔4 (Codec/CPU) | **100% SHA-256 bit-exact verified on Kaggle Xeon C++ with `DummyByteLM`!** Literal **`0.000e+00`** IEEE-754 parity across `M=1`, `M=4`, `M=8`, and 250 mixed odd/even rollbacks with **ZERO padding**! `encode(tile=8)` = `3.31×` faster; Causal Gate (`tau=0.90`) 100% synced. | `src/cpp/layer4/layer4_engine.cpp`, `src/cpp/ppmd/ppmd.cpp`, `src/codec/speculative_codec.py`, `kaggle/test_speculative_cpp_dummy.py` |
| **W5** | **Decoupled Outlier-Preserving Proximal `RD-QAT`** (`strength=0.0025–0.0030`) | Layer 2 (Weights) | Verified on `enwik8`: beats baseline loss (`1.0724` vs `1.1001`) AND crushes `9.21M` weights to `2.23 b/p` (`-2.35 MB` `2×` weight penalty vs `cmix-neif 2.0`), 0% CPU slowdown. | `src/lm/quantization.py`, `src/lm/weight_coder_v3.py` |
| **W6** | **Looped Recurrent-Depth Wide Transformer + Per-Loop Rank-8 LoRA (`Exp B`)** | Layer 2 (Arch) | Lowest MDL on `enwik8` (`7.032 MB`, `-22.3%` vs `B0`); packs `3×` effective depth into `40%` smaller `2×` weight penalty. | `src/lm/model.py`, `src/lm/hybrid_lm_b5_b9.py` |
| **W7** | **0-Byte Online Adaptation (`DynamicEval lr=1.5e-4` + `AdaptiveNeuralCache` / GPU Hybrid `B10` + `B11`)** | Layer 3 (Online) | Verified on `enwik8` (`N4`): stacked **81% orthogonally** to **`-0.08224 nats/B` (`-3.74%` stream bits for 0 B weights!)**. GPU Hybrid `8K` Exact + `4×11b` LSH implemented. | `src/lm/online_ttt.py`, `src/lm/layer3_b10_b11.py` |

---

## 3. HONEST GAP AUDIT — WHAT MUST BE CLOSED BEFORE PHASE 2 LM TRAINING!

Do **NOT** leave engineering debt behind before launching GPU LM training. Here is every concrete gap in our current 1 GB pipeline, ranked by priority:

### P0 — Critical Pre-LLM Pipeline Gaps
1. ~~**Gap 1 — Unified Single-File Archiver (`enwik9 → ONE .h100 file → SHA-256 bit-exact`)**~~ — **CLOSED & VERIFIED (`b4368bb`)!** Built `src/codec/hutter_archiver.py` (`hdr=2,028 B` for all 121 1 GB streams → `enwik9_prelm_137mb.h100` = `137,309,885 B`). Decompressed **ALL 122 real 1 GB saved side files** (`101 .b12 + 14 .ppmd7 + 5 .xz`) → **74/74 SHA-256 bit-exact** in `19.8m`, AND proved **5 MB raw Wikipedia XML → `.h100` (`1.061 MB`) → 100% SHA-256 bit-exact** (`68s` enc / `64s` dec)!
2. ~~**Gap 2 — Unify Batch `B12v4` Encoder & Streaming `B12V4CodecSession` + `B11` Hook**~~ — **CLOSED & VERIFIED (`b4368bb`)!** Shared `update_w1_base_adagrad`, wired `fw_probs_u16` (`B11`), added zero-Python `b12_decode_buffer_nolm`, and proved 100% SHA-256 batch→stream cross-decode!
3. **Gap 3 — Strict Hutter Prize `≤ 10 GiB` RAM Budget Verification for `PPMd O25` (OPEN — can run anytime alongside Phase 2):**
   - **Problem:** Our `137.310 MB` Pre-LM run used **`14 GB` `PPMd O25`** (`~16 GB` RSS). Official Hutter Prize caps RAM at **`≤ 10 GiB` (`10,240 MiB`)**.
   - **Fix:** Benchmark `B12v4 (tb=22) + PPMd O25` at **`6–7 GB`** RAM on 1 GB `bodies.bin` so our final submission stays strictly `≤ 9.5 GiB` peak RAM (leaving `2–3 GB` for INT4 LM + KV-cache + `B10`/`B11` + `B12v4`!).

### P1 — Speed & Compression Pre-LLM Optimizations
4. ~~**Gap 4 — Confidence-Adaptive Speculative Drafting (`draft_min_conf = 0.45 / 0.60`)**~~ — **CLOSED & VERIFIED (`3224300`)!** Flipped speculative decode from `0.55×` (blind) to **`1.44×` real speedup (`2.10 B/call`, `55–65%` draft acc, `0.000` bits lost)** on warmed-up 128 KB `PPMd O25` (`tau=0.90` gated **`35.4%`** of bytes, 100% SHA-256 bit-exact!).
5. ~~**Gap 5 — C++ AVX2 Quantized INT8 & Packed-INT4 `det_qgemm`**~~ — **CLOSED & VERIFIED (`3224300`)!** Built `det_qgemm_i8_nt` (`4×` less RAM) and `det_qgemm_i4_nt` (**`8×` less RAM**, native Brick B9 format) with exact `int32` associativity: **literal `0.000e+00`** parity across `M=1, M=8`, and 250 mixed rollbacks for FP32, INT8, & INT4; **`1.79×`** combined decode speedup even inside Python loop (proving Python dispatch is ~92% of wall time → pure C++ INT4 loop + Subword Prefix-Trie reaches `~9–14 KB/s` = `7–11h` on 1 CPU core!).
6. ~~**Gap 6 — Free `-39 KB` `iw_targets` Side-Stream Fix**~~ — **CLOSED & VERIFIED (`b4368bb`)!** `bucket_iw_targets=False` by default (`74/74` real 1 GB bit-exact verified).

### P2 — Phase 2 Real LM Training & Layer 3/4 Integration (AFTER P0/P1 Are Closed!)
7. **Gap 7 — Architecture A/B on Frozen `bodies.bin` (25 MB slice on Kaggle `2× T4`, then full 352 MB):**
   - **Candidate A:** **Subword Prefix-Trie Hybrid LM** (`4K–8K` vocab on `bodies.bin` → `~2.7×` fewer steps, `~2.7×` longer context, `~2.7×` faster train & CPU decode, exact byte probabilities via Prefix Trie!) + Hard-Byte Loss Weighting from `prelm_byte_bits_u8.bin` + Proximal `RD-QAT`.
   - **Candidate B:** **Byte-Level Hybrid LM** (`KDA + Attn + DepthQuery`) directly on `bodies.bin` + Hard-Byte Loss Weighting + `p_max >= 0.90` skip + Proximal `RD-QAT`.
8. **Gap 8 — Wire Layer 3 (`B10` RetoMaton + `B11` Fast-Weight) & Layer 4 (`B14` Continuous `BITLSTM-48` INT8)** directly into the symmetric `B12V4CodecSession` encode/decode pipeline so every single compression gain is 100% bit-exact decodable.

---

## 4. DISCARDED / PROVEN WORSE (DO NOT REPEAT)
- Splitting Wiki tables/templates out of `bodies` (`V6`, `+25.9 KB` worse).
- Per-article MTF wikilink cache for LZMA (`V7`, `+1.8 KB` worse).
- HTML entity unescaping with raw `"` escaping (`F1`, `+4.5 KB`) & LCP piped-link length-prefix (`F2`, `+2.3 KB`).
- Interleaving `url_domains\turl_paths` (`+63.1 KB` worse; host-TLD bucketing won `-57.5 KB`).
- Bucketing `comments` by `user|RID` (`+13.6 KB` worse; RID order + dedup + MTF-16 won `-35.2 KB`).
- Stripping `#REDIRECT [[` from `redirect_bodies` (`+15.2 KB` worse).
- Bucketing `iw_targets` by `iw_langs` when using `B12v4+O25` (`+38.8 KB` worse; cross-language prefix sharing wins unbucketed).
- `B12v4` `table_bits=24` on 352 MB `bodies.bin` (`2.7659` vs `2.7616` at `tb=22` due to cold-start dilution — keep `tb=22`!).
- Explicit 1-bit `PPMd HIT/MISS` flag without LM (`~29 MB` binary entropy → forfeits `~6–10 MB` of LM savings; use Speculative PPMd Decoding + Causal `p_max >= 0.90` gate instead!).
- Top-16 truncated `PPMd` prior on `V20` bodies (`+0.256 bpb_s` loss due to dense `0x80..0xFF` dictionary tokens).
- Blind fixed-`K` speculative drafting on uncertain/cold `PPMd` (`0.78×` at `K=4`, `0.55×` at `K=8`; use confidence-adaptive drafting!).
- Unfused PyTorch `nn.Linear(..., N)` with `N < 32` or raw MKL/OpenBLAS SGEMM in lossless codecs (`~1e-7` odd/even row drift → decode crashes; always use strictly row-invariant C++ `det_sgemm_nt` / `det_qgemm`!).
- Aggressive RMSProp `DynamicEval` `lr=1.5e-3` (`+0.167 nats/B` overshoot — keep `lr=1.5e-4`).
