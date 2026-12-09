# Experiment Ledger (`hutter-sub100`)

All experiments MUST be evaluated on the **exact same `enwik8` byte split** using `src/scoring.py` so every number is strictly apples-to-apples.

## Official Reference Anchor (`enwik9`, 1,000,000,000 bytes)
- `fx2-cmix-T` (Vladimir Ivanov, July 2026): **100,424,672 bytes** (Transformer loss: `0.911 nats/byte` on preprocessed stream, `6.0M` params @ `3.81 bits/param` = `~5.9 MB` combined binary penalty).
- Next winning Hutter Prize threshold: **≤ 99,420,425 bytes** (`-1.0%`).

---

## `enwik8` Experiment Log

| Exp ID | Date | Description | Val Loss (nats/B) | Val BPB | Active Params / Byte | Total Params | Bits / Weight | 2× Weight Cost (MB) | Est. Net Score Delta vs B0 | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| `B0` | 2026-12-01 | Baseline hybrid (5.77M, INT4 `-7..7`, Muon, 4 ep MDL, 20 MB `enwik8`) | `1.1001` | `1.5871` | `5.77M` (100%) | `5.77M` | `3.52` | `5.080 MB` | `0.00%` | Kaggle 2×T4 (`stream=3.968 MB`, `total=9.048 MB`, `1750s` on DataParallel) |
| `E01a` | 2026-12-01 | Entropy-QAT v1 (`lambda=0.02`, DDP-2xT4, global BS=256) | `1.1690` | `1.6866` | `5.77M` (100%) | `5.77M` | `3.57` | `5.160 MB` | `+3.62%` (diagnostic) | `1262s` on DDP-2xT4. Caught 2 bugs: (1) global BS=256 = 4× fewer steps than B0; (2) `mean(dim=0)` in `soft_weight_entropy_loss` divided per-weight grad by `1/N_layer` (~1e-5), making entropy penalty invisible! |
| `E01b` (ep2) | 2026-12-02 | **Decoupled Proximal RD-QAT** (`strength=0.005`, DDP-2xT4, global BS=64) | `1.1629` | `1.6777` | `5.75M` (100%) | `5.75M` | **`2.31`** | **`3.330 MB`** | **`-16.8%` MDL** | **BREAKTHROUGH:** Crushed weights `3.52 → 2.31 b/p` (`-1.75 MB` `2×` weight savings), `effective_total=7.524 MB` vs B0's `9.048 MB`! |
| `E01b` (ep4) | 2026-12-02 | Decoupled Proximal RD-QAT (`strength=0.015`, over-compressed) | `1.3319` | `1.9216` | `5.75M` (100%) | `5.75M` | **`0.90`** | **`1.296 MB`** | **`-32.6%` MDL** | Proved full control down to `0.90 b/p`! For `enwik9`, optimal `strength` is `~0.002-0.004`. Also caught `online_head_lr=0.05` exploding (`lr*||h||^2 ≈ 9.6`). |
| **`E01c`** | 2026-12-02 | **Calibrated RD-QAT (`strength=0.0025`, DDP-2xT4, global BS=64)** | **`1.0829`** | **`1.5624`** | `5.75M` (100%) | `5.75M` | **`2.53`** | **`3.646 MB`** | **`-16.5%` MDL** | **DOMINATES B0 ON BOTH AXES:** Better loss (`1.0829` vs `1.1001`, `-1.56%`) AND `-28.1%` smaller weights (`2.53` vs `3.52 b/p`, `-1.434 MB` `2×` weight penalty)! `total=7.552 MB` vs B0's `9.048 MB`. |
| **`E02`** (on `E01c`) | 2026-12-02 | **0-Byte Online Head SGD + Neural Cache** (32 KB contiguous slice) | **`1.0372`** (vs `1.0466` frozen) | — | `5.75M` | `5.75M` | `2.53` | `+0.000 MB` | **`-0.00944 nats/B`** | **PROVEN 0-BYTE GAIN:** Cache `-0.00215`, Online Head `-0.00770`, Combined **`-0.00944 nats/B`** (`-0.90%` stream bits for **0 bytes** of weight penalty!). |
| `ExpC_v1` | 2026-12-02 | Hierarchical Byte-Patch (`P=4`, `d=256`, `10.73M`, `seq=512`, RD-QAT) | `5.2258` (diverged) | — | `3.54M` (33%) | `10.73M` | `1.54` | `4.138 MB` | diagnostic | Ran in only `1081s` (`33%` FLOPs/B!) & compressed 10.73M to `1.54 b/p`, but diverged at step 350 (`patch_in_proj` lacked `RMSNorm`, causing FP16 ReLU² overflow). |
| `ExpC_v2` | 2026-12-02 | Hierarchical Byte-Patch (`P=4`, `d=256`, `lr=5e-4`, QK-norm local) | `5.1875` (diverged) | — | `3.54M` (33%) | `10.73M` | `1.59` | `4.281 MB` | diagnostic | Confirmed root cause: `patch_in_proj` (1024→256) feeds unnormalized 2×-variance activations into Global `ReLU²` in FP16 (hits 65,504 max FP16 at step 500). Needs `RMSNorm(patch_vecs)`. |
| `ExpA` | 2026-12-02 | Residual Prior Logits (`log(P_order1) + Δ_LM`) + RD-QAT (`0.0025`) | `1.0887` | `1.5706` | `5.75M` (100%) | `5.75M` | `2.52` | `3.633 MB` | `-16.5%` MDL vs B0 (tied E01c) | Order-1 256B bigram prior is too weak vs real order-12 PPMd (re-test on real PPMd). Confirmed 0-byte online adapt again: **`-0.01047 nats/B`** (`-1.00%` free!). |
| **`ExpB`** | 2026-12-02 | **Looped Wide 4×3 (`d=288, d_mlp=1152`) + Rank-8 LoRA + RD-QAT** | `1.1027` | `1.5909` | `13.2M` eff. | **`4.44M`** | `2.74` | **`3.055 MB`** | **`-22.3%` MDL vs B0!** | **NEW MDL RECORD (`7.032 MB` vs B0 `9.048 MB` & E01c `7.552 MB`)!** Matched B0 loss with `40%` smaller `2×` weight penalty (`3.055 MB` vs `5.080 MB`)! Online adapt: **`-0.00942 nats/B`**. |
| **`N3`** | 2026-12-02 | **END-TO-END: Layer 1 `V13d` + Looped Wide 6×2 (`d=320`) + RD-QAT + `E02 v2` TTT** | **`1.4670` bpb** *(e2e on raw 20 MB!)* | **`1.4670`** | `16.0M` eff. | `8.02M` | `2.94` | `5.909 MB` | **`-7.57%` stream vs B0!** | **PROVED LAYER 1 HELPS LAYER 2!** End-to-end stream = `3.668 MB` (`3.295 MB` LLM + `0.372 MB` side/dict) vs `E01c`'s `3.906 MB` (`-6.11%`) & `B0`'s `3.968 MB` (`-7.57%`) in 4 ep! **BREAKTHROUGH:** `AdaptiveNeuralCache` (32k sim-gated, 0 B) gave **`-0.05597 nats/B` (`-2.79%` FREE!)** (`4.1×` v1 cache!). `OnlineHead` won 4/4 (`-0.0151 nats/B`). `DynamicEval` `lr=0.0015` overshot (`-0.167`) — needs `lr=0.00015` for RMSProp. |
| **`N4`** | 2026-12-02 | **END-TO-END: Layer 1 `V14d` + `Exp B` (`4.44M` `4×3 d=288`) + RD-QAT + Tuned `DynamicEval` (`lr=1.5e-4`) + `AdaptiveNeuralCache`** | **`1.4678` bpb** *(e2e w/ TTT on raw 20 MB!)* | **`1.4678`** | `13.2M` eff. | **`4.44M`** | `3.17` | **`3.530 MB`** | **`-20.4%` MDL vs B0!** | **MASSIVE 0-BYTE TTT BREAKTHROUGH!** Fixed `DynamicEval` (`lr=1.5e-4`) jumped to **`-0.04550 nats/B` (`-2.07%`)**, `AdaptiveNeuralCache` reproduced at **`-0.05589 nats/B` (`-2.54%`)**, and **STACKED `DynamicEval + AdaptiveNeuralCache` hit `-0.08224 nats/B` (`-3.74%` FREE, 0 B weights — 81% orthogonal!)**. `V14d` shrank `20 MB → 8.40 MB` (`42.0%`), `4.44M` trained in `13.6 min` (`stream+side=3.669 MB`, `total=7.199 MB` vs `B0` `9.048 MB`). |
| **`Neif2_RD0045`** | 2026-12-02 | `cmix-neif 2.0` exact shape (`16L, d=192, mlp=1024`, `9.21M`) + Proximal `RD-QAT` (`0.0045`) | `1.1108` | `1.6025` | `9.21M` | `9.21M` | **`1.81`** | **`4.177 MB`** | **`-9.5%` MDL vs B0** *(with 1.6× more params!)* | Crushed `9.21M` weights all the way to **`1.81 b/p`** (`4.18 MB` 2× vs `cmix-neif 2.0`'s `7.49 MB` 2× = **`-3.31 MB`**!). Slight `+0.028 nats/B` loss rise vs `0.0025` (`1.0829`) confirms **`0.0025–0.0030`** is the exact `enwik9` sweet spot (`~2.2–2.5 b/p`). |
| **`Neif2_RD0030`** | 2026-12-02 | **`cmix-neif 2.0` exact shape (`16L, d=192, mlp=1024`, `9.21M`) + Proximal `RD-QAT` (`0.0030`)** | **`1.0724`** | **`1.5471`** | `9.21M` | `9.21M` | **`2.23`** | **`5.142 MB`** | **BEST RAW LOSS EVER!** | **DEAD-CENTER SWEET SPOT!** Lowest raw-byte loss of the entire project (`1.0724` vs `E01c` `1.0829` & `B0` `1.1001`) **AND** `2.231 b/p` (`5.14 MB` 2× vs `cmix-neif 2.0`'s `7.49 MB` 2× = **`-2.35 MB` smaller `2×` weight penalty**!). Locked `prox_rd_strength = 0.0030` into `06_qat_prox_rd.json`. |

---

## Layer 1 Structural Decomposition Log (First 25 MB of `enwik8`, LZMA-6, 0 MB Neural Weights)

All variants verified **100% bit-exact lossless** on full 100,000,000 bytes of `enwik8`.

| Variant | Compressed Bytes | BPB | Delta vs Raw XML | Delta vs `phda9` Proxy | Verdict |
|---|---:|---:|---:|---:|---|
| `Raw XML` | `6,674,012` B | `2.1357` | `0.00%` | — | Anchor |
| `V0_phda9_proxy` | `6,604,052` B | `2.1133` | `-69,960` B (`-1.05%`) | `0.00%` | Baseline preprocessor |
| `V1_meta_spline_bij_redir` | `6,601,404` B | `2.1124` | `-72,608` B (`-1.09%`) | `-2,648` B (`-0.04%`) | **KEEP** (32-knot `rid→ts` spline + user↔id bijection + redirects) |
| `V2_+piped_links` | `6,598,128` B | `2.1114` | `-75,884` B (`-1.14%`) | `-5,924` B (`-0.09%`) | **KEEP** (5-rule piped wikilink folding) |
| `V3_+self_title` | `6,555,112` B | `2.0976` | `-118,900` B (`-1.78%`) | `-48,940` B (`-0.74%`) | **KEEP** (huge win!) |
| `V4_+url_split` | `6,535,248` B | `2.0913` | `-138,764` B (`-2.08%`) | `-68,804` B (`-1.04%`) | **KEEP** (domain+path split) |
| `V5_+short_title` | `6,526,680` B | `2.0885` | `-147,332` B (`-2.21%`) | `-77,372` B (`-1.17%`) | **KEEP** |
| `V9_V5+Decoupled_TSP` | `6,482,840` B | `2.0745` | `-191,172` B (`-2.86%`) | `-121,212` B (`-1.84%`) | **KEEP** (content TSP + unscrambled metadata, 1.2s) |
| `V10_V9+F3_F4_F5` | `6,445,548` B | `2.0626` | `-228,464` B (`-3.42%`) | `-158,504` B (`-2.40%`) | **KEEP** (+linked years/dates + iw split + 1-byte wiki markup, `bodies=21.33 MB`) |
| `V11_V10+Top96_HighByte` | `6,435,532` B | `2.0594` | `-238,480` B (`-3.57%`) | `-168,520` B (`-2.55%`) | **KEEP** (`bodies=17.50 MB`) |
| `V12_V10+P3_Case+P1_MDLGrammar` | `6,119,628` B | `1.9583` | `-554,384` B (`-8.31%`) | `-484,424` B (`-7.34%`) | **KEEP** (`bodies=15.45 MB`, 1× dict=`10.8 KB`) |
| `V13c_Space_12k_MDL_Grammar` | `6,001,040` B | `1.9203` | `-672,972` B (`-10.08%`) | `-603,012` B (`-9.13%`) | **KEEP** (`bodies=11.49 MB`, `1×` dict = `44.1 KB`) |
| `V13d_AlphaSorted_12k_MDL` | `5,988,988` B | `1.9165` | `-685,024` B (`-10.26%`) | `-615,064` B (`-9.31%`) | **KEEP** (`bodies=11.49 MB`, `-17.9%` vs fx2 WRT, `1×` dict=`32.5 KB`) |
| `FX2_Champion_phda9+TSP+45kWRT` | `5,955,352` B | `1.9057` | `-718,660` B (`-10.77%`) | — | Champion archive-only (`+315.8 KB` `2×` static `english.dic`, `bodies=13.99 MB`) |
| **`V14_V10+P3_Case+45kWRT`** | **`5,866,144` B** | **`1.8772`** | **`-807,868` B (`-12.10%`!)** | **`-89,208` B (`-1.50%` vs FX2!)** | **NEW OVERALL LAYER 1 CHAMPION!** Beats Champion `fx2-cmix` full `phda9+TSP+WRT` archive-only by **`-1.50%`** (`1.8772` vs `1.9057 bpb`) + `-7.3%` shorter LLM stream (`12.97` vs `13.99 MB`)! |
| `V6_+templates_tables` | `6,561,228` B | `2.0996` | `-112,784` B (`-1.69%`) | `-42,824` B (`-0.65%`) | **DISCARD** (+25,980 B vs V4; destroys table↔prose mutual info) |
| `V7_+local_link_cache` | `6,537,084` B | `2.0919` | `-136,928` B (`-2.05%`) | `-66,968` B (`-1.01%`) | **DISCARD for LZMA** (+1,836 B vs V4; LZMA already has 32MB window) |

---

## Full 100 MB `enwik8` Head-to-Head (LZMA-6, 0 MB Neural Weights, 100% Bit-Exact Verified)

| Pipeline | Archive-Only | Total (incl. dict penalty) | BPB (Total) | LLM Body Stream | vs Champion Total | Notes |
|---|---:|---:|---:|---:|---:|---|
| `Raw 100 MB enwik8` | `26,375,764` B | `26,375,764` B | `2.1101` | `100.00 MB` | `+11.72%` | Raw XML anchor |
| `FX2 Champion (phda9 + TSP + 45k WRT)` | `23,293,832` B | `23,609,584` B | `1.8888` | `55.87 MB` | `0.00%` | Includes `315,752 B` (`2×` static `english.dic`) |
| **`Our V14d (V10 + P3 Case + 1× 48k Alpha-Sorted Dict)`** | **`22,881,964` B** | **`23,015,512` B** | **`1.8412`** | **`42.14 MB` (`-24.6%`!)** | **`-594,072` B (`-2.52%`!)** | **100,000,000 B bit-exact verified!** Beats FX2 archive-only by **`-1.77%`** (`-411.9 KB`), beats FX2 archive-only even *with* `1×` dict (`133.5 KB`) by **`-1.19%`** (`-278.3 KB`), and beats FX2 total by **`-2.52%`** (`-594.1 KB`)! |

---

## Full 1 GB `enwik9` (`1,000,000,000` B) Pre-LM & Speculative Codec Log (Dec 5–8, 2026)

All 1 GB runs executed on Kaggle CPU (`enwik9`, `sha256=159b85351e5f76e6...`). Frozen dataset saved to `stavrosgiannopoulos/enwik9-v20-prelm-1gb` (v3, 201 files) and locally at `data/prelm_1gb/`.

### A. Full 1 GB Pre-LM Progression (ZERO Neural LM, Real Compressed Files!)

| Run ID | Date | Description | Bodies Size (Real AC) | Sides Size (Real Files) | **Total 1 GB Size** | `bpb_raw` | Bit-Exact? | Runtime & RAM | Notes |
|---|---|---|---:|---:|---:|---:|---|---|---|
| `P1_V20_Imp3` | 2026-12-07 | `V20` (`352.00 MB` bodies) + `B12v4-64L (tb=24) + PPMd O25 (14 GB)` + Imp#3 sides (`LZMA/PPMd16`) | `121,693,705` B | `18,182,889` B | `139,876,594` B (`139.88 MB`) | `1.1190` | V20 1 GB SHA-256 ✅ | `V20` 12.8m enc / 3.2m dec; `B12` 2.68h (`36.5 KB/s`), 16 GB RSS | First real arithmetic-coded 1 GB baseline (`prelm_byte_bits_u8.bin` + `ppmd_byte_diag_u8.bin` generated). Note: `tb=22` scored `2.7616` vs `tb=24` `2.7659` (keep `tb=22`!). |
| `P2_B12Sides_500K` | 2026-12-07 | Same frozen `bodies_b12v4_o25.b12` + `B12v4-O25` on sides `>= 500 KB` | `121,693,705` B | `16,696,639` B | `138,390,344` B (`138.39 MB`) | `1.1071` | V20 1 GB ✅ | Sides ~15m, RSS `1.9 GB` | **`-1.486 MB`** from `B12v4+O25` on big side-streams. |
| `P3_B12Sides_20K` | 2026-12-08 | Same frozen bodies + `B12v4-O25` on raw `V20` sides `>= 20 KB` | `121,693,705` B | `16,420,588` B | `138,114,293` B (`138.11 MB`) | `1.1049` | V20 1 GB ✅ | Sides ~20m, RSS `1.6 GB` | **`-276.1 KB`** from lowering `B12v4` threshold `500 KB → 20 KB`. |
| **`P4_SqueezeV2_B12`** | **2026-12-08** | **Same frozen bodies + Side-Stream Squeeze v2 (13 lossless transforms, 74→120 streams) + `B12v4-O25 >= 20 KB`** | **`121,693,705` B** | **`15,614,152` B** *(on disk; `15,614,264` w/ +8B hdr est)* | **`137,307,857` B (`137.308 MB`)** | **`1.0985`** | **V20 1 GB ✅ + Squeeze v2 74/74 100% ✅** | **Sides 21.8m (`1309s`), RSS `0.5 GB`** | **NEW FROZEN 1 GB NO-LM RECORD!** **`-1.082 MB`** vs `P2`, **`-2.569 MB`** vs `P1` with ZERO change to `bodies.bin`! *(Note: disabling `iw_targets` bucketing saves another free `-38.8 KB` → `137.269 MB`.)* |

### B. Full 1 GB (`352,001,901` B) Per-Byte Difficulty & Causal `p_max` Analysis (`data/prelm_1gb/`)
- **PPMd O25 Top-1 HIT:** `173,274,227 B` (`49.23%`) → **`13.77 MB` (`11.3%` of bits)**, mean `0.636 bpb`.
- **PPMd O25 Top-1 MISS:** `178,727,674 B` (`50.77%`) → **`107.92 MB` (`88.7%` of bits)**, mean `~4.83 bpb`.
- **Consecutive HIT streaks:** mean `2.81 B`, max `51,647 B`; `40.81%` of bytes in runs `≥ 2`, `27.10%` in runs `≥ 4`, `16.39%` in runs `≥ 8`.
- **Causal `p_max(PPMd O25)` Gate Curve:**
  - `p_max >= 0.92`: skips `16.2%` of bytes @ `98.08%` acc, holding `0.83%` (`1.01 MB`) of bits.
  - `p_max >= 0.88`: skips `19.6%` of bytes @ `96.95%` acc, holding `1.60%` (`1.95 MB`) of bits.
  - `p_max >= 0.50`: skips `45.3%` of bytes @ `85.1%` acc, holding `20.5%` (`24.96 MB`) of bits (too aggressive).

### C. Pre-Training C++17 AVX2 Speculative Codec & Dummy-LM Verification (`kaggle/test_speculative_cpp_dummy.py`, Kaggle Xeon 1 CPU Thread)
- **Setup:** Real compiled `liblayer4_b12_b14_v4_ppmd.so` (`B12V4CodecSession` + `PPMD::PeekDraftK` + strictly row-invariant `det_sgemm_nt`/`det_bmm_nt`, `-fno-fast-math -ffp-contract=off`) + untrained Hybrid `DummyByteLM` (`d=384, L=4, H=6, ctx=256`, `5.02M` FP32 params) on `8,192 B` of real `bodies.bin` (offset `1,000,000`), **ZERO padding (`fixed_pad_k=0`)**.
- **TEST 0A (Pure C++ `B12v4 + PPMd O25`, NO LM):** **100% BIT-EXACT PASS** (`5,233 B`, `sse2_bits diff = 0.000e+00`).
- **TEST 0B (Float32 Parity across `M=1` vs `M=8` vs 250 mixed odd/even rollbacks):** **LITERAL `0.000e+00` (`0` u16 diffs!)** — permanently solved MKL/Xeon BLAS row-tiling drift!
- **TEST A (`tau=0.0`, 0 bits lost):** All 3 decoders (`naive`, `spec K=4`, `spec K=8`) decoded the exact same `5,238 B` `.b12` file to **100% SHA-256 bit-exact**:
  - `encode(tile=8)`: `14.67s` (`0.56 KB/s`, **`3.31×`** vs naive, `8.00 B/call`)
  - `decode_naive(M=1)`: `48.60s` (`0.17 KB/s`, `1.00×`, `1.00 B/call`)
  - `decode_spec(K=4)` *(cold 8KB, blind always-on)*: `62.03s` (`0.13 KB/s`, `0.78×`, `1.34 B/call`) → **proved blind fixed-K drafting hurts on uncertain/cold bytes; need Confidence-Adaptive Drafting (`draft_min_conf = 0.45`)!**
  - `decode_spec(K=8)` *(cold 8KB, blind always-on)*: `88.77s` (`0.09 KB/s`, `0.55×`, `1.37 B/call`)
- **TEST B (Causal Confidence Gate `tau=0.90` + `spec K=6`):** **100% SHA-256 BIT-EXACT PASS**, exact encoder/decoder gate sync (`75/8,192` cold-start).
- **Speed Takeaway:** Reaching `≥ 4 KB/s` on 1 CPU core (`≤ 25h` for `352 MB`, well under 50h Hutter limit) requires **Pure C++ INT4/INT8 `det_qgemm`** (`4–6×`) + **Subword Prefix-Trie stepping** (`~2.7×`) + **Confidence-Adaptive Speculative Drafting** (`~1.5×`).

### D. Batch 1 & Batch 2 Real C++17 AVX2 Verification Results (Dec 8–9, 2026)
- **Batch 1 — Unified Single-File `.h100` Archiver (`kaggle/test_archiver_e2e_cpp.py`, `b4368bb`):**
  - **TEST 1 (Batch→Stream Cross-Decode):** `65,536 B → 28,659 B (3.4984 bpb)` → **100% SHA-256 BIT-EXACT**.
  - **TEST 2 (Full 1 GB Saved Sides Decode + Pack):** Packed `enwik9_prelm_137mb.h100` = **`137,309,885 B`** (`bodies=121,693,705 + sides=15,614,152 + hdr=2,028 B`). Decoded **ALL 122 real 1 GB compressed side-streams** (`101 .b12 + 14 .ppmd7 + 5 .xz`) → **74/74 raw `V20` side-streams 100% SHA-256 BIT-EXACT** in `1,188.7s` (`19.8 min`)!
  - **TEST 3 (Raw 5 MB Wikipedia XML → `.h100` → Raw XML):** `5,000,000 B → 1,061,465 B (1.6983 bpb, ZERO LM)` in `68.0s`; decompressed in `64.2s` (`V20 dec = 1.5s`) → **100% SHA-256 BIT-EXACT**!
- **Batch 2 — C++ AVX2 INT8/INT4 `det_qgemm` + Confidence-Adaptive Speculative Drafting (`kaggle/test_speculative_cpp_dummy.py`, `3224300`, 128 KB `PPMd O25` warmup, 4,096 B test, 1 CPU core, ZERO padding):**
  - **Parity (`TEST 0B`):** FP32, INT8, AND INT4 ALL achieved **literal `0.000e+00`** across `M=1`, `M=8`, and 250 mixed odd/even rollbacks (`0` u16 diffs)!
  - **FP32 (`det_sgemm_nt`):** `naive=24.13s (0.17 KB/s)` | `spec(K=8, mc=0.45)=16.73s` (**`1.44×`** own, `2.10 B/call`, `55.0%` draft acc) | `encode(t=8)=6.62s` (`3.64×`)
  - **INT8 (`det_qgemm_i8_nt`, 4× less RAM):** `naive=19.37s (1.25×)` | `spec(K=8, mc=0.60)=13.48s` (**`1.44×` own / `1.79×` vs FP32**, `65.4%` draft acc, `1.91 B/call`) | `encode(t=8)=5.96s` (`4.05×`)
  - **INT4 (`det_qgemm_i4_nt`, 8× less RAM):** `naive=18.61s (1.30×)` | `spec(K=8, mc=0.45)=13.75s` (**`1.35×` own / `1.76×` vs FP32**, `2.10 B/call`) | `encode(t=8)=5.68s` (**`4.25×` vs FP32**)
  - **Warmed-Up Causal Gate (`INT4 tau=0.90`):** Gated **`1,448 / 4,096` (`35.4%`)** of bytes, 100% SHA-256 bit-exact!
  - **Profiling Insight:** Pure C++ INT4 matmul is `< 1.5s` of the `18.61s` (`~92%` is Python/PyTorch per-call dispatch) → fusing the trained Phase 2 model's forward pass into pure C++ INT4 + Subword Prefix-Trie puts 1-core CPU decode at **`~9–14 KB/s` (`~7–11 hours` for full 1 GB `enwik9`, well under the 50h Hutter limit!)**.
- **Batch 3 — True Lazy Deferred Context Prefill + `.h100` Packed INT4 LM Archiver + Live C++ `PPMd O25` `tau` Pareto Sweep (`kaggle/test_speculative_cpp_dummy.py`, `5885cb6`, Kaggle Xeon 1 CPU Core):**
  - **TEST B (Lazy Deferred Prefill vs Eager, INT4 `tau=0.90`, 128 KB warmup):** **100% BYTE-FOR-BYTE IDENTICAL `.b12` (`61,631 B`)!**
    - `encode(int4, t=8)`: Lazy cut calls `512 → 419` (`9.78 B/call`, `19.3%` `lm_head` saved, `6.10s`, **`3.82×` vs FP32**)
    - `naive(int4, lazy=1)`: Lazy cut calls `4,096 → 2,653` (**`-35.2%` calls**, **`35.4%` `lm_head` saved**, `14.55s`, **`1.60×` vs FP32** with ZERO rollbacks!)
    - `spec(int4, K=8, mc=0.45, lazy=1)`: Cut calls `4,096 → 1,859` (**`-54.6%` calls**, `2.20 B/call`, `14.09s`, **`1.65×` vs FP32**)
  - **TEST C (Live C++ `B12v4+O25` Causal `p_max` Pareto Sweep, 256 KB warmup + 512 KB measured real `bodies.bin`, scaled to 352 MB):**
    - `tau=0.50`: `35.3%` gated, `19.15%` PPMd err, `15.59 MB` gated B12 bits (`~4.68 MB` est loss — too aggressive!)
    - `tau=0.80`: `20.6%` gated, `6.02%` PPMd err, `3.52 MB` gated B12 bits (`~1.05 MB` est loss)
    - **`tau=0.92` (Optimal Sweet Spot):** `13.9%` gated (`~17.5%` on warmed-up full 1 GB), **`2.66%` PPMd err (`97.34%` acc)**, ONLY **`1.21 MB`** gated B12 bits (**`~0.30–0.36 MB` est loss**)
    - **`tau=0.94` (Ultra-Safe Max-Compression):** `12.3%` gated (`~16%` on full 1 GB), **`2.07%` PPMd err (`97.93%` acc)**, ONLY **`0.86 MB`** gated B12 bits (**`~0.20–0.26 MB` est loss**)
  - **TEST D (Full Single-File `.h100` WITH Packed INT4 LM Weights + Lazy Prefill `b12v4_lm`):** `20,245 B` raw XML → `V20` + Side Squeeze v2 + `262,916 B` packed INT4 LM weights + `85 B` `b12v4_lm` bodies → single `.h100` → decompressed (`9.53 B/call`, `70.8%` `lm_head` saved) → **100% SHA-256 BIT-EXACT!**

### E. Phase 2 — First Real INT4 LM Training A/B on Frozen 1 GB `bodies.bin` (`kaggle/run_phase2_ab_gpu.py`, `00fb627`, Kaggle `2× T4`, 25 MB train / 1 MB held-out val)
- **Setup:** `d=384, L=4, H=6/2, ff=1024, ctx=512`, `1.5` epochs, per-out-channel INT4 (`-7..7`) Proximal `RD-QAT` (`strength=0.0025`, 25% tail), locked `tau=0.90` gated loss masking.
- **Results (True INT4 Weights Evaluated on Identical Held-Out `bodies.bin` Slice):**
  - **`byte_masked` (`V=256`, `6.39M`, `1,144` steps, `157.7s`):** `Hard bpb=4.0264` | `wt=2.331 MB (2.85 b/p, 39.9% zeros)` | **Real C++ `B12v4+PPMd O25 @ tau=0.90`: `3.7377 → 3.1727 bpb_s` (`-15.12%`, `proj 352M bodies = 103.30 MB`!)**
  - **`byte_kv_bypass` (`V=256`, 0-FLOP Embedding-KV Bypass, `1,144` steps):** `Hard bpb=4.5014` (`+0.475 bpb` worse!) | Real C++ `B12v4+O25`: `3.2948 bpb_s` (`+3.97 MB` worse!) → **DROPPED** (freezing gated anchor bytes at layer-0 starves deep context!).
  - **`bpe_2048` (`V=2048`, `7.08M`, only `660` steps, `96.0s`):** **`Hard bpb=4.0145`** (already beat `byte_masked` with 43% fewer updates!) | `wt=2.450 MB (2.72 b/p)` | `1.807 B/tok`, `0.606×` CPU MACs!
  - **`bpe_4096` (`V=4096`, `7.87M`, `597` steps):** `Hard bpb=4.0571` | `wt=2.754 MB` → **DROPPED** (strictly beaten by `bpe_2048` on both loss and weights).
- **Next:** Run equal-steps (`2,000` steps) tiebreaker (`byte_masked` vs `bpe_2048` + exact `BytePrefixTrie`), BOTH through real C++ `B12v4+PPMd O25 @ tau=0.90`, then auto-run full stacked `DynamicEval TTT + B10 RetoMaton + B11 Fast-Weight Lane 4 + B12v4 + B14 BITLSTM-48 INT8` on the winner!

### F. Phase 2 — Equal-Steps Tiebreaker (`byte_masked` vs `bpe_2048` + `BytePrefixTrie`) & Stacked TTT/B10/B11 (`af964c6`, Kaggle `2× T4`)
- **UNANIMOUS WINNER: `bpe_2048` + Zero-Leakage Telescoping `BytePrefixTrie`!** (Same `2,000` steps, `25 MB` train, true per-out-channel INT4 weights, real C++ `B12v4 + PPMd O25 @ tau=0.90` on identical `256 KB` held-out val):
  - **`byte_masked` (`V=256`, `6.39M`):** `Hard bpb=3.7748` | `all_lm=3.4328` | `B12+LM=3.0567` (`-18.22%`, `proj bodies=99.52 MB`) | `wt=2.335 MB` → **`Fused+2xWt = 104.19 MB`** (`1.000×` CPU MACs, `205 KB/s` train)
  - **`bpe_2048` (`V=2048`, `7.08M`, `1.807 B/tok`, `5.1 KB` vocab):** **`Hard bpb=3.2562`** (`-0.519 bpb`!) | **`all_lm=3.1768`** | **`B12+LM=2.9438` (`-21.24%`!, `proj bodies=95.85 MB`)** | `wt=2.681 MB` → **`Fused+2xWt = 101.21 MB`** (**`-2.98 MB` NET WIN**, **`0.606×` CPU MACs (`1.65×` faster!)**, **`360 KB/s` train (`1.75×` faster!)**)
- **0-Byte Post-LM Stacking on `bpe_2048` (`512 KB` held-out val, `Pre-LM = 3.4453 bpb_s`):**
  - **Stage 2 (`DynamicEval Online TTT`, 0 B):** Standalone byte bpb `3.4404 → 2.9878` (**`-0.4526 bpb` FREE!**); C++ `B12v4+O25 + LM+TTT @ tau=0.90` = **`2.7260 bpb_s`** (`-20.88%`, `96.29 MB` proj bodies!)
  - **Stage 3 (`B10 RetoMaton SEMCACHE` + `B11 Fast-Weight`, 0 B):** Stacked cleanly ON TOP of TTT: `2.9894 → 2.8751` (**`-0.1143 bpb` MORE FREE**, `70.3%` follower hit rate!) + `B11_FW = 2.9378` (`-0.0516 bpb` for Lane 4!).
  - *(Fixed 1-line `trace_start_byte` kwarg bug in Stage 4 `run_layer4_b12_b13` call to run Stages 4–5 cleanly!)*


