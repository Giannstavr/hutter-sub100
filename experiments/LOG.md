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

## Paradigm Shift 1: Prepended-Space Prefix-Closed Trie (`V=4096`) + Looped-Wide (`4×3 d=384`) + BitNet b1.58 Ternary vs. INT4 RD-QAT (`20 MB enwik8`, 4-ep MDL, 2×T4 DDP + Real x86-64 AVX2)

| Run | Precision / Arch | Unique → Eff Params | Bits/Param (`1×` / `2×` Wt) | Held-Out `val_bpb` (`nats/B`) | `100 MB` MDL | `1 GB enwik9` Stream+`2×`Wt | 1-Core AVX2 (`enwik9`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Neif2_RD0030` (Byte ref) | INT4 RD-QAT, `16L d=192` | `9.21M → 9.21M` | `2.231 b/p` (`2.57` / `5.14 MB`) | `1.5471` (`1.0724`) | `24.48 MB` | `198.5 MB` | `~49.2h` (maxed) |
| **`Shift 1 Ternary` (`V=4096`)** | **1.58-bit BitNet + SubLN, `4×3 d=384`** | **`9.19M → 27.6M`** | **`1.848 b/p` (`1.454` body; `2.12` / `4.27 MB`)** | `1.5531` (`1.0765`) | **`23.69 MB` (#1 at 100MB!)** | `198.4 MB` | **`25.2–25.9h` (`1.9×` faster!)** |
| **`Shift 1 INT4` (`V=4096`)** | **INT4 RD-QAT, `4×3 d=384`** | **`9.18M → 27.5M`** | **`2.868 b/p` (`3.29` / `6.61 MB`)** | **`1.4683` (`1.0177`)** | `24.96 MB` | **`190.1 MB` (`-8.4 MB` vs Neif2!)** | **`33.2–35.0h` (`1.4×` faster!)** |

**Key Takeaways (Verified):**
- **Subword `V=4096` + Looped-Wide (`4×3 d=384`) is a verified breakthrough:** At identical `9.2M` stored params and 4-ep `20 MB` `enwik8` budget, **Shift 1 INT4 smashed `Neif2_RD0030` by `-0.0788 bpb` (`-5.1%` lower entropy, `1.4683` vs `1.5471 bpb`)** while running **`1.4×` faster on 1 CPU core** (`33–35h` vs `49.2h`) with `8.5 KB` LZMA vocab and 100% bit-exact lossless round-trip (`2.816 B/tok`).
- **Rate-distortion crossover (Ternary vs. INT4):** Ternary (`1.848 b/p`, `4.27 MB` `2×`, `25.2h` AVX2) wins at `100 MB` (`23.69 MB`), while INT4 (`1.4683 bpb`, `6.61 MB` `2×`) wins decisively at `1 GB enwik9` (`-8.3 MB` over equal-param Ternary). At *equal* `6.6 MB` `2×` weight budget, Ternary would hold `~14.5M` unique (`~43.5M` eff.) params.
- **Honest Online Trie-Byte caveat:** With a dumb static order-1 bigram boundary prior, standalone `TrieByteMarginalizer` had a `+0.37–0.39 bpb` gap vs. direct token coding (`1.7988` vs `1.4110 bpb`) on internal boundaries — proving that either `cmix` must supply the non-child boundary prior (where `cmix` is already near-optimal on spaces/punctuation) OR we should also evaluate direct subword-token mixing.


---

## Paradigm Shift 2: `Qwen2.5-1.5B` Teacher Cache (`0.7721 bpb` ceiling) + Equal-Footprint (`~6.6 MB 2×`) INT4 vs. 1.58-bit Ternary Battle (`20 MB enwik8`, 4-ep MDL, 2×T4 DDP)

| Run (`~6.6 MB 2×` EQUAL Budget) | Precision / Arch | Unique Params | Bits/Param (`2×` Wt) | Held-Out `val_bpb` (`nats/B`) | `100 MB` MDL | `1 GB enwik9` Stream+`2×`Wt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-1.5B` (Teacher ceiling) | FP16 1.5B zero-shot | `1,540M` | — | **`0.7721`** (`0.5352`) | — | — |
| **`Shift 1 INT4` (baseline)** | **INT4 RD-QAT, `4×3` uniform `d=384`, hard CE** | **`9.18M`** | `2.868 b/p` (`6.61 MB`) | **`1.4683`** (`1.0177`) | `24.96 MB` | **`190.10 MB` (#1!)** |
| `Shift 2 INT4` (`int4_huginn`) | INT4 RD-QAT, `1+2×5+1` Huginn `d=384`, Qwen Top-8 renorm | `9.17M` | `2.844 b/p` (`6.55 MB`) | `1.4718` (`1.0202`) | `24.95 MB` | `190.52 MB` |
| `Shift 2 Ternary` (`ternary_huginn_eq`) | 1.58-bit BitNet + SubLN, `1+2×5+1` Huginn `d=512`, Qwen Top-8 renorm | `15.59M` | `1.700 b/p` (`6.65 MB`) | `1.5027` (`1.0416`) | `25.43 MB` | `194.49 MB` |

**Decisive Findings (Verified):**
- **INT4 RD-QAT decisively beats 1.58-bit Ternary even at EQUAL `~6.6 MB 2×` weight footprint:** Giving Ternary `70%` more params (`15.59M d=512` vs `9.17M d=384`) still lost by `+0.0309 bpb` (`+3.97 MB` on `enwik9`) and trained `1.75×` slower. **Lock in INT4 RD-QAT (`{-7..7}` + decoupled proximal shrinkage)!**
- **Two exact bugs identified in Shift 2 v1 (`1.4718` vs `1.4683 bpb`):** (1) Renormalizing truncated Top-8 Qwen probs to `1.0` injects tail-truncation bias into compression log-loss; must use unnormalized mass-weighted KD (`(1 - m)` on true target). (2) `1+2×5+1` Huginn at `n_unique=4` under-utilizes `50%` of unique weights (`Prelude` + `Coda` run `1×` instead of `3×`); `4×3` uniform looping maximizes effective params per stored byte.
- **Reusable Teacher Cache Saved Locally:** `data/shift2_qwen_cache/shift2_qwen15b_v4096_cache.npz` (`71.29 MB` compressed, `3.64M` aligned positions).

### Shift 2 v2 & Shift 3 Verified Follow-Ups (`2026-12-03`)
- **`Shift 2 v2` (`4×3` uniform INT4 `d=384` + tail-safe annealed `Qwen2.5-1.5B` KD, `α: 0.35 → 0.0`):** **`1.4663 bpb`** (`1.0163 nats/B`, `2.871 b/p`, `6.62 MB` `2×`, **`189.90 MB`** `enwik9` Stream+`2×`Wt) — **NEW #1 MODEL OF ENTIRE PROJECT!** Beat identical hard-CE Shift 1 INT4 (`1.4683 bpb`) by **`-0.0020 bpb` FREE (`0` runtime bytes, `0` extra CPU time)**, confirming our Top-8 tail-truncation + `4×3` diagnosis.
- **`Shift 3` (Strictly Causal Cross-Article RAG vs. Sequential Prev-Page Carry-Over on `327` held-out `enwik8` pages, `0` extra weight bytes):**
  - Blank reset (`cmix-neif 2.0` default): `0.8597 bpb`
  - **Sequential prev-page KV carry-over:** **`0.8449 bpb` (`-0.0148 bpb` / `-1.72%` FREE, `0` extra CPU time!)**
  - Naive RAG prefill (`A_sim[:224]`): `0.8548 bpb` (loses to prev-page carry-over; threshold-gated `sim ≥ 20` on `0.6%` pages gives `0.8446 bpb`).
