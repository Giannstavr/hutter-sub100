# hutter-sub100

**Mission:** Methodical, open-source research effort to shatter the **100 MB sound barrier** on the [Hutter Prize](http://prize.hutter1.net/) (`enwik9`, 1,000,000,000 bytes of English Wikipedia), targeting **< 95 MB** first and pushing into the **80s MB**—using **\$0 upfront** (Kaggle 2×T4 GPUs for all prototyping and ablations on `enwik8`) before any final `enwik9` run.

---

## Current World Record Baseline (July 2026)

- **Champion:** [`astOwOlfo/fx2-cmix-transformer-v1`](https://github.com/astOwOlfo/fx2-cmix-transformer-v1) (Vladimir Ivanov)
- **Record Size:** **100,424,672 bytes** (~100.42 MB, 9.95× compression; next prize threshold: **≤ 99,420,425 bytes**)
- **Architecture:** 12 layers (`d_model=192`, `d_mlp=768`, $\text{ReLU}^2$), 75% Kimi Linear (Delta Attention) + 25% sliding-window attention (1024), `V=205` preprocessed bytes fed jointly with PPMd probabilities.
- **Weights:** ~6M parameters, symmetric 4-bit QAT (`-7..7`, `3.81 bits/param`), **~2.9 MB per binary (~5.9 MB combined penalty)**, 100% frozen at runtime.
- **Constraints:** Single CPU core, ≤ ~50 hours runtime, ≤ 10 GB RAM, no GPU at runtime (offline GPU training is allowed).

---

## Our 4 Architectural Kill-Shots

Every hypothesis directly attacks an unexploited gap in `fx2-cmix-T` while optimizing the **exact Hutter Prize rate-distortion objective**:

$$\text{Total Score} = \text{Archive Bytes} + 2 \times \text{Compressed Weight Bytes} + \text{Fixed Binary Overhead}$$

1. **PPMd-Entropy-Gated Dynamic Depth (Adaptive Compute):**  
   `fx2-cmix-T` runs all 12 layers on every byte—even when PPMd already predicts the next byte with >95% confidence. Because both compressor and decompressor observe identical PPMd probabilities *before* reading the true byte, PPMd entropy $H(\text{PPMd})$ acts as a **0-bit deterministic compute router**: easy bytes exit early, freeing CPU FLOPs for a 2–3× wider/deeper model on hard, high-entropy bytes.
2. **Entropy-Regularized Rate-Distortion QAT (`~1.5–2.0 bits/weight`):**  
   Weights are unpacked once at startup into normal `int8` RAM matrices (preserving AVX2 `VPMADDUBSW` speed). Adding a differentiable Shannon-entropy penalty $\lambda H(W)$ during QAT keeps the full `-7..7` dynamic range for important outlier weights while compressing weight storage from `3.81 bits/param` down to `~1.5–2.0 bits/param` via entropy coding—halving the 2× binary penalty or packing 2× more parameters into the same footprint.
3. **0-Byte-Overhead Online Adaptation (Cross-Article Carry + Neural Cache + Fast Head):**  
   `fx2-cmix-T` resets context between articles and freezes all weights. Carrying recurrent state across semantically ordered articles + adding a RAM-resident Continuous Neural Cache (`kNN-LM`) and lightweight online SGD on the tiny output head costs **0 bytes** of binary weight penalty and <2% CPU overhead while crushing local entity entropy.
4. **Top-1 Sparse MoE FFN + Offline Frontier Teacher Distillation:**  
   Sparse top-1 routed FFNs multiply factual capacity at **identical single-core CPU FLOPs**, while offline KL-distillation from an open frontier teacher packs vastly higher semantic density per bit of weight.

---

## Repository Structure

```text
hutter-sub100/
├── README.md                     # Project overview & quickstart
├── RESEARCH_PLAN.md              # Detailed roadmap, exact rules, and Go/No-Go gates
├── requirements.txt              # Python dependencies (Kaggle 2xT4 compatible)
├── src/
│   ├── scoring.py                # Exact Hutter Prize rate-distortion & weight-bit accounting
│   ├── quantization.py           # Symmetric INT4 QAT + Entropy-Regularized Rate-Distortion QAT
│   ├── model.py                  # Modular hybrid byte-LM with toggles for Kill-Shots 1–4
│   └── train_enwik8.py           # Reproducible enwik8 training, ablation, and evaluation loop
├── kaggle/
│   └── kaggle_enwik8_runner.py   # Ready-to-run Kaggle 2xT4 entrypoint
├── scripts/
│   ├── download_enwik8.py        # Downloads & verifies official enwik8 (100 MB)
│   └── clone_baseline.sh         # Clones upstream fx2-cmix-transformer-v1 into external/
├── experiments/
│   └── LOG.md                    # Strict experiment ledger (apples-to-apples comparisons)
└── tests/
    └── test_core.py              # Unit & smoke tests for scoring, QAT, routing, and model
```

---

## Quickstart

### Local Verification (CPU)
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Kaggle 2×T4 (`enwik8` Baseline & Ablations)
```bash
python scripts/download_enwik8.py
python src/train_enwik8.py --exp-name baseline_6m --epochs 2 --max-bytes 10000000
```

See [RESEARCH_PLAN.md](RESEARCH_PLAN.md) for the full 14-day zero-dollar protocol and Go/No-Go gate before any `enwik9` run.
