# Experiment Ledger (`hutter-sub100`)

All experiments MUST be evaluated on the **exact same `enwik8` byte split** using `src/scoring.py` so every number is strictly apples-to-apples.

## Official Reference Anchor (`enwik9`, 1,000,000,000 bytes)
- `fx2-cmix-T` (Vladimir Ivanov, July 2026): **100,424,672 bytes** (Transformer loss: `0.911 nats/byte` on preprocessed stream, `6.0M` params @ `3.81 bits/param` = `~5.9 MB` combined binary penalty).
- Next winning Hutter Prize threshold: **≤ 99,420,425 bytes** (`-1.0%`).

---

## `enwik8` Experiment Log

| Exp ID | Date | Description | Val Loss (nats/B) | Val BPB | Active Params / Byte | Total Params | Bits / Weight | 2× Weight Cost (MB) | Est. Net Score Delta vs B0 | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| `B0` | *pending* | Baseline hybrid (6M, 4-bit `-7..7`, frozen) | — | — | — | — | 3.81 | ~5.72 MB | 0.00% | First Kaggle 2×T4 run |
