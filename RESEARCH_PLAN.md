# Methodical Research Plan — `hutter-sub100`

## 1. Strict Rules & Target Math

Official Hutter Prize constraints (`http://prize.hutter1.net/hrules.htm`):
- **Target:** Lossless compression of `enwik9` (`1,000,000,000` bytes).
- **Score:** `Total = size(compressor) + size(decompressor) + size(archive)`.
  - Every `1.0 MB` of static pretrained weights costs **`~2.0 MB`** in the official score (unless derived online).
- **Runtime:** Single CPU core, `≤ ~50 hours` on reference hardware (`70,000 / Geekbench5`), **NO GPU at runtime**.
- **Memory:** `≤ 10 GB RAM`, `≤ 100 GB HDD`.
- **Portability:** Exact determinism across Intel & AMD CPUs (compile with `-mrecip=none`; zero `RCPPS`/`RSQRTPS`).
- **Offline Training:** Allowed (demonstrated by `fx2-cmix-T`, July 2026: 26 hrs on 8× RTX 5090s → `100,424,672` bytes, €37,300 prize).
- **Payout:** €5,000 per 1% improvement below the current record (`100,424,672` bytes). First winning threshold: `≤ 99,420,425` bytes.

### Exact Conversion Math
For `N = 1,000,000,000` bytes (`enwik9`):
- `1 nat/byte = 1 / ln(2) = 1.442695 bits/byte`.
- Saving **0.01 nats/byte** across the preprocessed stream (~480M–650M bytes after dictionary/word preprocessing, or 1B raw bytes) saves roughly **~0.87–1.80 MB** of archive size!
- In `fx2-cmix-T`, replacing the LSTM (`1.23 nats/byte`) with the 6M Transformer (`0.911 nats/byte`, `-0.319 nats/byte`) plus `+5.9 MB` weight penalty yielded a net **~8.43% (~9.2 MB)** end-to-end gain over `cmix-lex` / **7.46%** over `fx2-cmix`.

---

## 2. Zero-Dollar Validation Protocol (14-Day Kaggle 2×T4 Roadmap)

**Golden Rule:** Do **NOT** spend \$1 on vast.ai until our Kaggle 2×T4 `enwik8` experiments prove a clear, reproducible net win (`ΔTotal Score`) at `≤ 1.0×` CPU FLOPs.

### Phase A — Exact Baseline Reproduction (Days 1–2)
1. Clone `astOwOlfo/fx2-cmix-transformer-v1` into `external/` (gitignored) to inspect exact `cmix` preprocessing, `V=205` byte stream, PPMd feature dump format, and AVX2 `cpp_infer` timing.
2. Run our clean PyTorch baseline (`baseline_ref`) on `enwik8` (first 100 MB of `enwik9`) on Kaggle 2×T4 GPUs.
3. Log exact:
   - Validation cross-entropy (`nats/byte` and `bits/byte`)
   - Active FLOPs / byte (CPU time proxy)
   - Entropy-coded weight size (`MB`, counted `2×`)
   - Projected `enwik9` net score delta vs `100.42 MB`.

### Phase B — Independent Ablation of Each Kill-Shot (Days 3–10)
Run **one change at a time** against the identical `enwik8` split and log every run in `experiments/LOG.md`:

| Exp ID | Kill-Shot | Hypothesis | Pass Criterion |
|---|---|---|---|
| **E01** | **Entropy-Regularized QAT** | Add differentiable weight-entropy penalty $\lambda H(W)$ over `-7..7` bins + rANS coding | Cut weight bits/param from `3.81` → `≤ 1.80` with `< 0.5%` loss increase |
| **E02** | **0-Byte Online Head + Neural Cache** | Continuous kNN-LM cache (recent 32k–64k hidden states) + fast online SGD on output head | Beat frozen baseline by `≥ 0.015 nats/byte` at `0 bytes` weight cost & `< 3%` CPU overhead |
| **E03** | **Entropy-Gated Dynamic Depth** | Route low-entropy bytes (`H(prior) < τ`) to early exit; spend saved FLOPs on 2–3× wider/deeper model for hard bytes | Beat baseline loss by `≥ 0.025 nats/byte` at **≤ 1.0× active FLOPs/byte** |
| **E04** | **Top-1 Sparse MoE FFN** | 4-expert top-1 FFN with entropy-coded sub-2-bit weights | Beat dense baseline at identical active FLOPs/byte and net positive total score after `2×` weight cost |
| **E05** | **Combined Stack + Distillation** | Combine all winning levers + offline teacher KL-distillation on `enwik8` | Net projected `enwik9` beat **≥ 3–5% (`< 96 MB`)** |

### Phase C — C++ AVX2 Verification & Go/No-Go Gate (Days 11–14)
1. Port the winning PyTorch model + entropy-coded weight unpacker + online head/cache into `fx2-cmix-transformer-v1`'s `cpp_infer` C++ AVX2 runtime.
2. Verify bit-exact match between PyTorch `fp32` reference and C++ AVX2 inference (`-mrecip=none`).
3. Benchmark single-core CPU throughput on `enwik8` (must extrapolate to **< 46 hours** on `enwik9`, `< 9.5 GB` RAM).
4. **Hard Go/No-Go Gate for vast.ai:** Only rent vast.ai spot GPUs (est. \$80–\$150) for the full `enwik9` run if:
   - End-to-end `enwik8` compression (with real `cmix` + arithmetic coder!) beats `fx2-cmix-T` cleanly, AND
   - Projected `enwik9` total size is **< 97 MB** (≥ €15,000+ expected payout).
