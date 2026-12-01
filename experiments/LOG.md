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
| **`V9_V5+Decoupled_TSP`** | **`6,482,840` B** | **`2.0745`** | **`-191,172` B (`-2.86%`)** | **`-121,212` B (`-1.84%`)** | **KEEP — NEW LAYER 1 CHAMPION** (content TSP + unscrambled metadata, 1.2s) |
| `V6_+templates_tables` | `6,561,228` B | `2.0996` | `-112,784` B (`-1.69%`) | `-42,824` B (`-0.65%`) | **DISCARD** (+25,980 B vs V4; destroys table↔prose mutual info) |
| `V7_+local_link_cache` | `6,537,084` B | `2.0919` | `-136,928` B (`-2.05%`) | `-66,968` B (`-1.01%`) | **DISCARD for LZMA** (+1,836 B vs V4; LZMA already has 32MB window) |
