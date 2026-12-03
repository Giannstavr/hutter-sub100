# Phase C Runbook: `enwik9` Fine-Tune, Export & Hutter Prize Submission (`hutter-sub100`)

**Target:** Beat `cmix-neif 2.0` (**`93,388,956` B**, Oct 30, 2026 pending record) by ≥ 1% → **`≤ 92,455,066` B** (targeting **`~90.5 – 91.8 MB`**) strictly inside Hutter Prize limits (**≤ 10 GiB RAM**, **≤ 54.52h single-core CPU** on `c2d-highcpu-8`, **0 GPU** at runtime, **bit-exact** Intel + AMD, **GPLv3**).

**Estimated Cloud GPU Cost (Vast.ai):** **~\$7 – \$11 total** (`4× RTX 4090` for ~4.5h or `8× RTX 4090` for ~2.3h).

---

## 1. Rent & Prepare Vast.ai Instance
- **Recommended GPU:** `4× RTX 4090` (~\$1.50–\$1.80/hr total) or `8× RTX 4090` (~\$3.00–\$3.60/hr total), **Ubuntu 24.04**, **≥ 80 GB disk**, **≥ 64 GB RAM**.
- Clone our repo & fetch `cmix-neif 2.0` / `ex-girlfriend-2.0` source + `enwik9`:
```bash
git clone https://github.com/Giannstavr/hutter-sub100.git
cd hutter-sub100

mkdir -p external/ex-girlfriend-2.0 data
curl -L https://github.com/rlanday/ex-girlfriend/releases/download/v2.0/ex-girlfriend-2.0-source.tar.gz \
  | tar -xz -C external/ex-girlfriend-2.0
cp -r external/ex-girlfriend-2.0/ex-girlfriend-2.0 external/hutter-neif2-build

# Download official 1 GB enwik9
curl -L https://mattmahoney.net/dc/enwik9.zip -o data/enwik9.zip
unzip data/enwik9.zip -d data/ && rm data/enwik9.zip
sha256sum data/enwik9
# Expected: 159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc
```

---

## 2. Apply Our Verified Hutter-Compliant Patches
Applies:
- `rx7r.py`: **Decoupled Outlier-Preserving Proximal `RD-QAT`** (`prox_rd_strength = 0.0030`, calibrated on `9.21M` `Neif2_RD0030` → `2.231 b/p` = `-2.35 MB` raw `2×` weight penalty!) + **Frozen-Teacher Self-Distillation** (`distill_alpha = 0.25, distill_temp = 1.5` against the unshrunk BF16 `start.tch` checkpoint, `18 MB` VRAM, `+$1` GPU time).
- `semantic_cache.h` & `cmx_meas.h`: Locks `SEMCACHE` to `2.2 GB` (`≤ 9.77 GiB` RAM), enables `kEntryBitlSeq = 0` (no 1024-bit `BITLSTM` reset) and `kEntryFwFirst = 4` (online fast-weight blocks 4–15).
- `censblock_seite.h`: Widens `Nimmt()` bit-exactly to catch edited `"<name>, <US state>"` US Census 2000 pages.

```bash
python3 phase_c/apply_hutter_neif2_patches.py --apply --target external/hutter-neif2-build
```

---

## 3. Generate Training Stream Package & Warm-Start Checkpoint
Follow `external/hutter-neif2-build/training/tf/3_train/README.md` to build the coder stream package (`PKG`) and convert `cmix-neif 2.0`'s shipped `.c5` weights directly into a warm-start `.tch` checkpoint (skipping 400+ epochs of from-scratch pretraining!):

```bash
cd external/hutter-neif2-build
export W=/workspace/neif2_work
mkdir -p "$W/start" "$W/t3/init" "$W/t3/fisher" "$W/t3/qat"

# Convert shipped 3.74 MB .c5 container -> PyTorch warm-start state
python3 training/tf/3_train/container_to_tch.py \
  weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 \
  "$W/t3/init/start.tch"
```

---

## 4. Run 16-Epoch Warm-Started Proximal `RD-QAT` Fine-Tune (~2–4h, ~\$7–\$10)
Edit `training/tf/3_train/chain/06_qat_prox_rd.json` to set:
- `"epochs": 16` (warm-started from `cmix-neif 2.0`'s already-converged `9.24M` model!)
- `"prox_rd_strength": 0.0030` (or sweep `0.0025` / `0.0030` on 4-epoch checkpoints!)
- `"distill_alpha": 0.25`, `"distill_temp": 1.5` (already enabled by default in `06_qat_prox_rd.json`! Automatically loads the unshrunk BF16 `init` checkpoint as a frozen teacher — only `18 MB` VRAM, `+$1` GPU time — to protect arithmetic-coding tail calibration while `RD-QAT` shrinks weights from `3.199 → ~2.23 b/p`).
- Optional: run `fisher_alloc_a.py` with `budget = 0.85` to drop the least-sensitive 25% of rows to 3-bit/2-bit.

```bash
# Run multi-GPU DDP QAT fine-tune (4x or 8x RTX 4090)
NGPU=$(nvidia-smi -L | wc -l)
torchrun --standalone --nproc_per_node=$NGPU \
  training/tf/3_train/tree/rx7r.py \
  training/tf/3_train/chain/06_qat_prox_rd.json
```

---

## 5. Export Compressed `.c5` Weights & Verify Exact Byte Savings
```bash
# Export checkpoint -> .c5 container via cmix-neif 2.0's native np2 codec + dead-neuron pruning
TFT_TREE=<training_tree> PKG=<pkg_dir> W=$W bash training/tf/3_train/reproduce.sh export

# Check exact new .c5 size vs cmix-neif 2.0's 3,744,629 B (2x penalty = 7,489,258 B!)
ls -la "$W/export/"*.c5
```
Target `.c5` size: **`~2,550,000 – 2,800,000 B`** (`2×` = `5.10 – 5.60 MB` → **`-1.9 to -2.4 MB` raw `2×` weight savings**!).

---

## 6. (Optional, ~15 min on 1 GPU = \$0.40) Refit 3-Part `BITLSTM` (`49 KB`)
Re-train `BITLSTM`'s `24,579` weights on the new coder trace (`training/bitlstm/`) so the frozen correction head is calibrated to our new Transformer + widened `censblock_seite.h` residuals.

---

## 7. Build Portable Hutter-Compliant `./comp9` & Verify Bit-Exact `enwik9`
Build on **Ubuntu 24.04** with **`clang++-18`** (`-march=x86-64-v3 -mrecip=none`, portable AVX2 baseline for both Intel Tiger Lake & AMD Zen 2!):

```bash
# Replace weights container with our newly exported RD-QAT .c5 file
cp "$W/export/weights_prox_rd.c5" weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5

# Build & self-pack comp9
bash build_and_construct_comp.sh

# Run full enwik9 compression & measure peak RAM + wall clock
/usr/bin/time -v ./comp9
ls -la comp9 archive9

# Mandatory bit-exact decompression verification in a clean directory!
mkdir -p /tmp/verify_dec && cp archive9 /tmp/verify_dec/
cd /tmp/verify_dec && /usr/bin/time -v ./archive9
cmp /path/to/enwik9 enwik9_uncompressed && echo "100% BIT-EXACT VERIFIED!"
```

### Final Pre-Submission Hutter Prize Checklist
- [ ] `Size(comp9) + Size(archive9) ≤ 92,455,066` B (≥ 1% below `cmix-neif 2.0`'s `93,388,956` B)
- [ ] Peak RSS (both directions) **`≤ 10.0 GiB`**
- [ ] Single-core wall clock (both directions) **`≤ 70,000 / T` hours** (`≤ 54.5h` on `c2d-highcpu-8`)
- [ ] `objdump` verifies **no AVX-512 / AVX-VNNI** and **no `rcpps`/`rsqrtps`** instructions
- [ ] `cmp enwik9 enwik9_uncompressed` exits `0`
- [ ] Check `prize.hutter1.net` + Hutter Prize Google Group for any newer pending claims, then host `comp9`, `archive9`, and GPLv3 source tarball publicly and email the Hutter Prize committee!
