# `hutter-sub100`

Open-source lossless compression engine targeting the [Hutter Prize](http://prize.hutter1.net/) on **`enwik9`** (`1,000,000,000` bytes of English Wikipedia) under strict official rules (**1 CPU core, ≤ 10 GiB RAM, ≤ 50h, 100% bit-exact x86-64, GPLv3**), aiming to beat **`cmix-neif 2.0` (`93.39 MB`)** by ≥ 1% (**`≤ 92.45 MB`**).

---

## Current Verified 1 GB `enwik9` Pre-LM Baseline (ZERO Neural LM Yet!)

- **Single-File `.h100` Archive:** **`137,309,885 B` (`137.310 MB` | `1.0985 bpb_raw`)**
  - `bodies_b12v4_o25.b12`: `121,693,705 B` (`V20` `352.00 MB` bodies → C++17 AVX2 `B12v4-64L + PPMd O25` real 32-bit PAQ range coding)
  - `sides_v2_compressed/` (`120` streams): `15,614,152 B` (Side-Stream Squeeze v2 + `B12v4-O25`, **122/122 decompressed 100% SHA-256 bit-exact**)
  - `.h100` container header + manifest: `2,028 B`
- **Frozen 1 GB Dataset (Kaggle v3, 201 files):** `stavrosgiannopoulos/enwik9-v20-prelm-1gb` (`bodies.bin`, `bodies_b12v4_o25.b12`, `prelm_byte_bits_u8.bin`, `ppmd_byte_diag_u8.bin`, `sides_raw/`, `sides_v2_compressed/`)
- **C++17 AVX2 Speculative Codec Verified (`DummyByteLM`):** Literal **`0.000e+00`** IEEE-754 parity across `M=1`, `M=8`, and mixed rollbacks for FP32, INT8 (`4×` less RAM), and Packed-INT4 (`8×` less RAM), with **`1.44×`–`1.79×`** real confidence-adaptive speculative decode speedup.

See [MASTER_ROADMAP.md](MASTER_ROADMAP.md) and [docs/LOG.md](docs/LOG.md) for the full architecture, roadmap, and verified experiment ledger.

---

## Repository Structure

```text
hutter-sub100/
├── README.md                              # Project overview & quickstart
├── MASTER_ROADMAP.md                      # Live roadmap, 1 GB pipeline & gap tracker
├── requirements.txt                       # Python dependencies
├── docs/
│   └── LOG.md                             # Full experiment ledger (enwik8 + 1 GB enwik9)
├── src/
│   ├── preproc/                           # Layer 1 V20 XML preprocessor & Side-Stream Squeeze v2
│   │   ├── layer1_v20.py                  # Top-level Layer 1 V20 entrypoint
│   │   ├── layer1_v5.py .. layer1_v19.py  # Modular structural/dictionary/MTF transforms
│   │   ├── layer1_algorithmic.py          # XML parser, rid->ts spline, user<->id bijection
│   │   ├── layer1_transform.py            # Varints, URL/IW/date/number transforms
│   │   ├── layer1_reorder.py              # Link-graph + category + rare-word greedy TSP
│   │   ├── brick_b1_bot_templates.py      # US Census / geography / coordinate bot stripper
│   │   ├── brick_v20a_taxo_succ.py        # Taxobox & succession-box stripper
│   │   └── side_stream_squeeze.py         # Side-Stream Squeeze v2 (13 integer transforms)
│   ├── codec/                             # Unified archiver, C++ bindings & speculative codec
│   │   ├── hutter_archiver.py             # Single-file .h100 compress/decompress/pack/verify CLI
│   │   ├── speculative_codec.py           # Hybrid DummyByteLM (FP32/INT8/INT4) & adaptive spec decode
│   │   └── layer4_b12_b14.py              # C++ compiler/ctypes wrapper + B14 continuous BITLSTM
│   ├── cpp/                               # C++17 AVX2 core compression & deterministic GEMM kernels
│   │   ├── layer4/layer4_engine.cpp       # B12v4-64L, PAQ range coder, B12V4CodecSession, det_qgemm_i8/i4
│   │   └── ppmd/                          # cmix PPMd O25 + read-only PeekDraftK rollout
│   └── lm/                                # Phase 2 neural LM, RD-QAT, weight coding & online TTT
│       ├── hybrid_lm_b5_b9.py             # Hybrid KDA + Attention + DepthQuery Byte-LM
│       ├── model.py                       # Looped wide Transformer (Exp B) & AdaptiveNeuralCache
│       ├── quantization.py                # Decoupled outlier-preserving proximal RD-QAT
│       ├── weight_coder_v3.py             # FX2TFWC3 weight entropy coder (2x weight penalty)
│       ├── layer3_b10_b11.py              # GPU Hybrid 8K Exact + 4x11b LSH (B10) & Fast-Weight (B11)
│       ├── online_ttt.py                  # 0-byte DynamicEval online test-time training
│       └── scoring.py                     # Exact MDL (stream + 2x weights) scoring
├── kaggle/                                # Reproducible Kaggle CPU & 2xT4 GPU runners
│   ├── run_enwik9_global_cpu.py           # Full 1 GB enwik9 Pre-LM & fast --sides-only-dir runner
│   ├── test_archiver_e2e_cpp.py           # C++ E2E .h100 & 122-side decompression verifier
│   ├── test_speculative_cpp_dummy.py      # 1-core CPU FP32/INT8/INT4 & adaptive speculative benchmark
│   └── run_v15_ppmd_residual.py           # Phase 2 GPU LM trainer & evaluator
└── tests/
    └── test_dummy_lm_pipeline.py          # Local CPU determinism, speculative & memmap verification
```

---

## Quickstart

### Compress / Decompress a Single `.h100` Archive
```bash
python -m src.codec.hutter_archiver compress enwik9 out.h100
python -m src.codec.hutter_archiver decompress out.h100 enwik9_recovered
```

### Local Pre-Training Verification Suite
```bash
pip install -r requirements.txt
python -u tests/test_dummy_lm_pipeline.py
```

### Kaggle C++17 AVX2 Verification (CPU Notebook w/ `enwik9-v20-prelm-1gb`)
```bash
python -u kaggle/test_archiver_e2e_cpp.py --mb 5
python -u kaggle/test_speculative_cpp_dummy.py
```
