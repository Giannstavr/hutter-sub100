# `hutter-sub100` — Master Research Roadmap & Live Status

**Goal:** Beat BOTH the official Hutter Prize record (`100,424,672` B, `fx2-cmix-T`) **AND** the entire pending verification queue (`cmix-neif 2.0` @ **`93,388,956` B**, submitted Oct 30, 2026) by ≥ 1% → **Must beat `≤ 92,455,066` B (`92.45 MB`)**, targeting **`80–87 MB`** (€35,000–€70,000+ payout) under strict official rules (`1 CPU core`, `≤ ~50–54.5h`, `≤ 10 GiB RAM`, bit-exact Intel/AMD `-mrecip=none`, GPLv3, `2×` weight penalty).

### Real Competitive Frontier (Verified Dec 2026)
- **Official Paid Record:** `fx2-cmix-T` (Jul 24, 2026) = `100,424,672` B (€37,300)
- **Pending Verification Queue (5 claims, €35,898 total):**
  1. `zmix 1.0` (Sep 14, 2026): `99,312,424` B
  2. `cmix-lex-transformer lexth11c` (Sep 27, 2026): `99,313,750` B *(€0 — blocked by zmix)*
  3. `cmix-neif 1.0` (Oct 5, 2026): `95,914,051` B
  4. `cmix-neif-beehive` (Oct 23, 2026): `94,705,591` B
  5. **`cmix-neif 2.0` (Oct 30, 2026): `93,388,956` B** (`89.35 MB` archive + `4.04 MB` binaries, `9.77 GiB` RAM, `49.2h` / `54.5h` limit) ← **REAL TARGET TO BEAT (`≤ 92.45 MB`)!**
- **Unrestricted LTCB (non-Hutter, 24.3 GiB RAM / 95h):** `Ex-Girlfriend 2.0` = `88,983,124` B

---

## 1. LOCKED-IN MODEL BLUEPRINT (Verified by Controlled Ablations)

- **Architecture:** Hybrid Transformer (`75%` Gated Linear/KDA recurrence + `25%` Sliding-Window Attention), `ReLU²` 2-matrix FFN, RoPE, QK-Norm, logit softcapping.
- **Looping:** **Uniform `4×3` Looped-Wide** (`4` unique wide blocks × `3` loops = `12` effective layers + rank-8 per-loop `LoopAdapter`s) — recycles `100%` of weights `3×` for `1×` storage.
- **Quantization:** **INT4 (`{-7..7}`) + Decoupled Outlier-Preserving Proximal RD-QAT (`~2.2–2.8 b/p`)** — decisively beat 1.58-bit Ternary even at equal `~6.6 MB` `2×` weight footprint (`-0.0309 bpb` / `-3.97 MB` on `enwik9`).
- **Size:** `~9M–12M` unique stored params (`27M–36M` effective) → `~5.1–6.6 MB` `2×` penalty (smaller than `cmix-neif 2.0`'s `7.49 MB`!).

---

## 2. PROVEN & VERIFIED WINS (Keep 100%)

| # | Innovation | Layer | Verified Result (`enwik8` / Real AVX2) | Est. `enwik9` Impact | Code |
|---|---|---|---|---|---|
| **W1** | **Shift 1: Prepended-Space Prefix-Closed Trie (`V=4096`) + `4×3` Looped-Wide INT4 (`d=384`)** | Tokenization + Arch | **NEW #1 (`1.4683 bpb` vs `Neif2_RD0030` `1.5471 bpb` = `-5.1%` entropy!)** at identical `9.2M` unique params (`27.5M` eff, `6.61 MB` `2×`, `8.5 KB` LZMA vocab, `2.82 B/tok`, 100% lossless). Real x86-64 AVX2: **`33–35h` Broadwell (`~23–25h` EPYC Milan) — `1.4×` faster than `cmix-neif 2.0`!** *(Needs real `./cmix` gatekeeper test below.)* | **`-6 to -8 MB`** + **`20h+` CPU headroom** | `src/subword_trie.py`, `src/model.py` |
| **W2** | **Decoupled Proximal RD-QAT (`Neif2_RD0030`)** | Weights | On `cmix-neif 2.0`'s exact `9.21M` byte shape: **`2.231 b/p` (`5.14 MB` `2×` vs `cmix-neif 2.0`'s `3.20 b/p` / `7.49 MB` `2×` = `-2.35 MB` free!)** at `1.5471 bpb`, `0%` CPU slowdown. | **`-2.35 MB`** pure weight win | `src/quantization.py`, `phase_c/apply_hutter_neif2_patches.py` |
| **W3** | **Uniform Looped-Wide + Rank-8 LoRA (`Exp B`)** | Arch | `4` unique blocks × `3` loops gives `3×` effective depth for `1×` storage (`-22.3%` MDL vs `B0`; beat `1+2×5+1` Huginn Sandwich at `n_unique=4`). | **`-2.5 to -4.0 MB`** | `src/model.py` |
| **W4** | **0-Byte Online TTT (`N4`: `DynamicEval` + `32k` Sim-Gated Neural Cache)** | Online | Stacked **81% orthogonally** to **`-0.08224 nats/B` (`-3.74%` stream bits for `0` weight bytes!)**. Now CPU-affordable when paired with Shift 1's `20h+` headroom! | **`-1.8 to -3.0 MB`** (`0` weight bytes) | `src/online_ttt.py` |
| **W5** | **Sequential Prev-Page KV Carry-Over (Shift 3 Control B)** | Context | Simply **not resetting KV cache** between `<page>` articles saved **`-0.0148 bpb` (`-1.72%`)** on held-out `enwik8` pages for **`0` bytes & `0` extra CPU time**! | **`-0.8 to -1.5 MB`** (free!) | `kaggle/run_shift3_causal_rag.py` |
| **W6** | **Real `cmix-neif 2.0` `B=16` Compression Batching** | Systems / AVX2 | Verified `0.000e+00` bit-exact on real `cmix-neif 2.0` C++ (`AttnKind::KVI8`): **`1.54×` faster compression** (`49.2h → 31.9h`). | Saves `17h` on compression | `kaggle/run_spec_b8_cmix_neif.py` |
| **W7** | **US Census 2000 `Nimmt()` Patch** | Preprocessor | Safe fix covering `34,912` Census pages (`122.85 MB` raw) in `external/hutter-neif2-build`. | Small safe win | `external/hutter-neif2-build/src/readalike_prepr/censblock_seite.h` |

---

## 3. RUNNING RIGHT NOW & ZERO-REGRET NEXT MILESTONES (All $0 on Kaggle Before Any Cloud Spend!)

| # | Milestone | Status | Exact Goal / Decision Gate |
|---|---|---|---|
| **S2-v2** | **Shift 2 v2: Tail-Safe Annealed `Qwen2.5-1.5B` Forward-KL (`hutter-shift-2-v2-clean-kd`)** | **RUNNING NOW (2×T4)** | Reuses our locally saved `Qwen2.5-1.5B` cache (`data/shift2_qwen_cache/shift2_qwen15b_v4096_cache.npz`, `0.7721 bpb` ceiling) with `in_top8` + `p_max` gating and `α: 0.35 → 0.0` annealing on exact `4×3` INT4. Apples-to-apples vs. **`1.4683 bpb`**. |
| **G1** | **DECISIVE Real-`./cmix` Gatekeeper Test (Kaggle CPU, $0)** | **NEXT** | Feed `Shift 1 (V=4096 + TrieByteMarginalizer using p_cmix at internal boundaries)` vs. `Byte-level Looped-Wide` into **REAL `./cmix`** on `enwik8`. **Settles Direction B (`80–85 MB` Subword + `cmix`) vs. Direction A (`87–90 MB` Byte-level drop-in into `cmix-neif 2.0`) with 100% certainty!** |
| **S4** | **Mixture-of-Recursions (MoR) Adaptive Early-Exit Router** | Planned | Exit easy tokens after 2 of 3 loops → `~1.3–1.6×` faster 1-core CPU inference (unlocks wider `d=448–512` INT4 inside `≤ 50h`). |
| **P1** | **Final `enwik9` Production Train & Real `./cmix` Submission Build** | After G1 passes | Only spend cloud GPU budget *after* G1 + S2-v2 prove the winning end-to-end architecture on `enwik8`! |

---

## 4. DISCARDED / HONEST NEGATIVE FINDINGS (Do Not Repeat)

- **1.58-bit Ternary (`BitNet b1.58`) on `1 GB enwik9`:** Even at **equal `~6.6 MB` `2×` weight footprint** (`15.59M d=512` Ternary vs. `9.17M d=384` INT4), Ternary lost by `+0.0309 bpb` (`+3.97 MB` on `enwik9`) and trained `1.75×` slower. *(Only wins at 100 MB scale.)*
- **`V14d` space-absorption feeding real `./cmix`:** Lost `+10.09%` (`402 KB` vs `365 KB` on 2 MB `enwik8`) because `cmix`'s `fxcmv1.cpp` word models hardcode `if (c == ' ')` (`0x20`) and expect code bytes strictly in `0x80..0xFF`. Never delete `0x20` spaces when feeding `cmix`.
- **Speculative `B=8` *decompression* on `cmix-neif 2.0`:** `0.63×–0.74×` *slower* because 12 sequential KDA linear-attention state updates cap raw `B=8` speedup at `1.52×`. Keep `B=16` for *compression* only.
- **`1+2×5+1` Huginn Sandwich at `n_unique=4`:** Under-utilizes 50% of unique weights (Prelude + Coda run `1×` instead of `3×`); `4×3` uniform looping wins.
- **Naive Cross-Article RAG (`A_sim[:224]` prefill):** Lost to simple sequential previous-page carry-over (`0.8548` vs `0.8449 bpb`) on `enwik8`.
- **Top-8 Renormalized Teacher KD (`Shift 2 v1`):** Truncating and renormalizing uncertain teacher distributions to `1.0` injects tail bias into lossless log-loss (`1.4718` vs `1.4683 bpb`). Fixed in `Shift 2 v2`.
- **Earlier Layer 1 / Training Dead Ends:** Ripping tables/Taxoboxes/Succession Boxes into side-streams (`V6`, `+1.08%`), in-place unit-conversion regexes (~15 KB), gradient-based entropy penalty with Muon (`E01a`), `DynamicEval lr=1.5e-3` overshoot (`N3`).
