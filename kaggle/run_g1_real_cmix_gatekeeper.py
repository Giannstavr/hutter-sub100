"""G1 DECISIVE REAL `./cmix` GATEKEEPER TEST (Direction A Byte-Level vs. Direction B Subword V=4096).

Compiles the ACTUAL `fx2-cmix-transformer-v1` C++ binary (`./cmix`) on Kaggle Linux x86-64
and runs an exact, 100% apples-to-apples head-to-head compression benchmark on the SAME
500,000 held-out bytes (`enwik8[18MB : 18.5MB]`) using `./cmix -n --load-transformer-probs`:

  1. Pure `./cmix -n` (no Transformer, standard cmix LSTM + 2,500 models)
  2. Direction A: Byte-Level 9.21M (`Neif2`, 16L d=192) -> REAL `./cmix`
  3. Direction B1: Subword V=4096 9.18M (`Shift 2 v2`, 4x3 d=384) + TrieByteMarginalizer (order-1 prior) -> REAL `./cmix`
  4. Direction B2: Subword V=4096 9.18M (`Shift 2 v2`, 4x3 d=384) + TrieByteMarginalizer (REAL cmix PPMd prior!) -> REAL `./cmix`

Plus verifies 100% bit-exact `./cmix -d` decompression round-trip!
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

REPO_ROOT = Path(__file__).resolve().parent.parent
FX2_ROOT = REPO_ROOT / "external" / "fx2-cmix-transformer-v1"


def _bundle_fx2_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(FX2_ROOT / "makefile", arcname="fx2/makefile")
        for sub in ("src", "cpp_infer"):
            for p in (FX2_ROOT / sub).rglob("*"):
                if p.is_file() and p.suffix in (".cpp", ".h", ".hpp", ".c", ".cc", ".inc"):
                    zf.write(p, arcname="fx2/" + str(p.relative_to(FX2_ROOT)))
    raw = buf.getvalue()
    print(f"Bundled fx2-cmix C++ source: {len(raw)/1024:.1f} KB zip", flush=True)
    return base64.b64encode(raw).decode("ascii")


def build_remote_script(val_slice_bytes: int = 500_000) -> str:
    b64 = _bundle_fx2_b64()
    return f'''import base64, glob, io, math, os, shutil, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

t0 = time.time()
if not os.path.exists("/tmp/hutter-sub100"):
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/Giannstavr/hutter-sub100.git", "/tmp/hutter-sub100"],
        check=True,
    )
sys.path.insert(0, "/tmp/hutter-sub100")
from src.model import HutterByteLM, ModelConfig
from src.subword_trie import PrefixClosedTrieVocab, TrieByteMarginalizer

# 1. Extract & compile REAL ./cmix (fx2-cmix-transformer-v1)
work = Path("/tmp/g1_cmix")
work.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode("{b64}")), "r") as zf:
    zf.extractall(work)
fx2_dir = work / "fx2"

compiler = next((c for c in ("clang++-17", "clang++", "g++") if shutil.which(c)), None)
assert compiler is not None, "No C++ compiler found!"
mk = (fx2_dir / "makefile").read_text(encoding="utf-8")
if "g++" in compiler:
    mk = mk.replace("clang++", compiler).replace("-ffp-model=fast", "").replace("-Wno-unknown-escape-sequence", "")
else:
    mk = mk.replace("clang++", compiler)
(fx2_dir / "makefile").write_text(mk, encoding="utf-8")
print(f"Compiling REAL ./cmix with {{compiler}}...", flush=True)
subprocess.run(["make", "-j4"], cwd=str(fx2_dir), check=True)
cmix_bin = str(fx2_dir / "cmix")
print(f"Compiled {{cmix_bin}} in {{time.time()-t0:.1f}}s!", flush=True)

# 2. Load enwik8[18MB : 18MB + {val_slice_bytes}] held-out slice
if not os.path.exists("/tmp/enwik8"):
    urllib.request.urlretrieve("http://mattmahoney.net/dc/enwik8.zip", "/tmp/enwik8.zip")
    with zipfile.ZipFile("/tmp/enwik8.zip", "r") as zf:
        zf.extractall("/tmp")
raw_all = open("/tmp/enwik8", "rb").read(20_000_000)
train_bytes = raw_all[:18_000_000]
val_bytes = raw_all[18_000_000 : 18_000_000 + {val_slice_bytes}]
val_path = str(work / "val_slice.bin")
Path(val_path).write_bytes(val_bytes)
vocab_bytes = np.array(sorted(set(val_bytes)), dtype=np.int64)
V_cmix = len(vocab_bytes)
print(f"Held-out val slice: {{len(val_bytes):,}} bytes | cmix unique byte vocab V={{V_cmix}}", flush=True)

# 3. Extract REAL cmix PPMd probabilities (ppmd.fp16) + run Pure cmix baseline
ppmd_fp16_path = str(work / "ppmd.fp16")
out_ppmd_tmp = str(work / "out_ppmd.cmix")
subprocess.run([cmix_bin, "-n", "--ppmd-only", "--save-ppmd-probs", ppmd_fp16_path, val_path, out_ppmd_tmp], check=True)
ppmd_probs_v = np.fromfile(ppmd_fp16_path, dtype=np.float16).reshape(len(val_bytes), V_cmix)
print(f"Extracted REAL cmix PPMd probs: shape={{ppmd_probs_v.shape}}", flush=True)

# Expand PPMd probs to 256-way for TrieByteMarginalizer boundary prior
ppmd_256 = np.full((len(val_bytes), 256), 1e-6, dtype=np.float32)
ppmd_256[:, vocab_bytes] = np.maximum(ppmd_probs_v.astype(np.float32), 1e-6)
ppmd_256 /= ppmd_256.sum(axis=1, keepdims=True)

out_pure = str(work / "out_pure_cmix.cmix")
t_c = time.time()
subprocess.run([cmix_bin, "-n", val_path, out_pure], check=True)
sz_pure = os.path.getsize(out_pure)
print(f"[Baseline 0] Pure ./cmix -n: {{sz_pure:,}} B ({{8*sz_pure/len(val_bytes):.4f}} bpb) in {{time.time()-t_c:.1f}}s", flush=True)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def find_file(pattern):
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        raise FileNotFoundError(f"Missing {{pattern}}")
    return hits[0]

# 4. Direction A: Byte-Level 9.21M (Neif2) -> float16 probs -> REAL ./cmix
byte_ckpt_path = find_file("/kaggle/input/**/g1_byte_neif2.pt")
print(f"Loading Direction A byte checkpoint: {{byte_ckpt_path}}", flush=True)
ck_a = torch.load(byte_ckpt_path, map_location=device, weights_only=False)
m_a = HutterByteLM(ModelConfig(**ck_a["cfg"])).to(device)
m_a.load_state_dict(ck_a["state_dict"])
m_a.eval()

val_arr = np.frombuffer(val_bytes, dtype=np.uint8).astype(np.int64)
byte_probs_256 = np.full((len(val_bytes), 256), 1.0 / 256.0, dtype=np.float32)
# Sliding chunk inference with 256-byte overlap so every byte has >=256 context!
STRIDE = 256
WIN = 512
with torch.no_grad():
    # First chunk (0..WIN-1)
    x0 = torch.from_numpy(val_arr[:WIN]).unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg0 = m_a(x0)[0].float()
    pr0 = F.softmax(lg0, dim=-1).cpu().numpy()
    byte_probs_256[1 : min(WIN, len(val_bytes))] = pr0[: min(WIN, len(val_bytes)) - 1]
    # Remaining chunks with stride 256
    starts = list(range(STRIDE, len(val_bytes) - 1, STRIDE))
    for i in range(0, len(starts), 16):
        batch_s = starts[i : i + 16]
        xs = []
        for s in batch_s:
            seg = val_arr[s : s + WIN]
            if len(seg) < WIN:
                seg = np.pad(seg, (0, WIN - len(seg)))
            xs.append(seg)
        xb = torch.from_numpy(np.stack(xs)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lgb = m_a(xb).float()
        prb = F.softmax(lgb, dim=-1).cpu().numpy()
        for bi, s in enumerate(batch_s):
            # Positions STRIDE..WIN-1 predict bytes (s+STRIDE+1 .. s+WIN) -> wait:
            # pos t in [STRIDE-1 .. WIN-2] predicts byte s + t + 1 in [s+STRIDE .. s+WIN-1]!
            for t in range(STRIDE - 1, WIN - 1):
                dst = s + t + 1
                if dst < len(val_bytes):
                    byte_probs_256[dst] = prb[bi, t]

# Exact standalone byte NLL + write float16 for real ./cmix
nll_a = -np.log2(np.maximum(byte_probs_256[np.arange(len(val_bytes)), val_arr], 1e-12)).mean()
dirA_v = byte_probs_256[:, vocab_bytes]
dirA_v = np.maximum(dirA_v, 1e-6)
dirA_v /= dirA_v.sum(axis=1, keepdims=True)
dirA_fp16 = str(work / "dirA_byte.fp16")
dirA_v.astype(np.float16).tofile(dirA_fp16)

out_dirA = str(work / "out_dirA.cmix")
subprocess.run([cmix_bin, "-n", "--transformer", "dummy", "--load-transformer-probs", dirA_fp16, val_path, out_dirA], check=True)
sz_dirA = os.path.getsize(out_dirA)
print(f"[Direction A] Byte 9.2M standalone={{nll_a:.4f}} bpb | REAL ./cmix={{sz_dirA:,}} B ({{8*sz_dirA/len(val_bytes):.4f}} bpb)", flush=True)
del m_a, ck_a
torch.cuda.empty_cache()

# 5. Direction B: Subword V=4096 9.18M (Shift 2 v2) + TrieByteMarginalizer -> REAL ./cmix
cache_path = find_file("/kaggle/input/**/shift2_qwen15b_v4096_cache.npz")
sub_ckpt_path = find_file("/kaggle/input/**/shift2_v2_int4.pt")
print(f"Loading Direction B subword checkpoint: {{sub_ckpt_path}}", flush=True)
cache = np.load(cache_path)
vocab = PrefixClosedTrieVocab.deserialize(cache["vocab_blob"].tobytes())
ck_b = torch.load(sub_ckpt_path, map_location=device, weights_only=False)
m_b = HutterByteLM(ModelConfig(**ck_b["cfg"])).to(device)
m_b.load_state_dict(ck_b["state_dict"])
m_b.eval()

val_toks = np.asarray(vocab.encode(val_bytes), dtype=np.int64)
assert vocab.decode(val_toks.tolist()) == val_bytes
n_toks = len(val_toks)
tok_probs = np.full((n_toks, vocab.vocab_size), 1.0 / vocab.vocab_size, dtype=np.float32)

with torch.no_grad():
    x0 = torch.from_numpy(val_toks[:WIN]).unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg0 = m_b(x0)[0].float()
    pr0 = F.softmax(lg0, dim=-1).cpu().numpy()
    tok_probs[1 : min(WIN, n_toks)] = pr0[: min(WIN, n_toks) - 1]
    starts = list(range(STRIDE, n_toks - 1, STRIDE))
    for i in range(0, len(starts), 16):
        batch_s = starts[i : i + 16]
        xs = []
        for s in batch_s:
            seg = val_toks[s : s + WIN]
            if len(seg) < WIN:
                seg = np.pad(seg, (0, WIN - len(seg)))
            xs.append(seg)
        xb = torch.from_numpy(np.stack(xs)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lgb = m_b(xb).float()
        prb = F.softmax(lgb, dim=-1).cpu().numpy()
        for bi, s in enumerate(batch_s):
            for t in range(STRIDE - 1, WIN - 1):
                dst = s + t + 1
                if dst < n_toks:
                    tok_probs[dst] = prb[bi, t]

tok_nll_bpb = -np.log2(np.maximum(tok_probs[np.arange(1, n_toks), val_toks[1:]], 1e-12)).sum() / len(val_bytes)
print(f"Direction B pure token-level NLL on 500KB: {{tok_nll_bpb:.4f}} bpb ({{n_toks:,}} tokens)", flush=True)

# Order-1 bigram prior from train_bytes[:2MB] for B1
bg = np.ones((256, 256), dtype=np.float64)
tb = np.frombuffer(train_bytes[:2_000_000], dtype=np.uint8)
np.add.at(bg, (tb[:-1], tb[1:]), 1.0)
bg /= bg.sum(axis=1, keepdims=True)

def run_trie_marginalizer(use_ppmd: bool) -> tuple[np.ndarray, float]:
    marg = TrieByteMarginalizer(vocab)
    marg.set_token_probs(tok_probs[0])
    tok_cur = 1
    out_v = np.zeros((len(val_bytes), V_cmix), dtype=np.float16)
    bits = 0.0
    prev_b = 0
    for idx, b in enumerate(val_bytes):
        prior = ppmd_256[idx] if use_ppmd else bg[prev_b]
        p256 = marg.predict_next_byte(boundary_prior=prior)
        bits += -math.log2(max(float(p256[b]), 1e-12))
        pv = np.maximum(p256[vocab_bytes], 1e-6)
        pv /= pv.sum()
        out_v[idx] = pv.astype(np.float16)
        emitted = marg.advance_byte(b)
        for _tid in emitted:
            if tok_cur < n_toks:
                marg.set_token_probs(tok_probs[tok_cur])
                tok_cur += 1
        prev_b = b
    return out_v, bits / len(val_bytes)

print("Running TrieByteMarginalizer B1 (order-1 prior) and B2 (REAL cmix PPMd prior)...", flush=True)
dirB1_v, nll_b1 = run_trie_marginalizer(use_ppmd=False)
dirB2_v, nll_b2 = run_trie_marginalizer(use_ppmd=True)

dirB1_fp16 = str(work / "dirB1_o1.fp16")
dirB2_fp16 = str(work / "dirB2_ppmd.fp16")
dirB1_v.tofile(dirB1_fp16)
dirB2_v.tofile(dirB2_fp16)

out_dirB1 = str(work / "out_dirB1.cmix")
out_dirB2 = str(work / "out_dirB2.cmix")
subprocess.run([cmix_bin, "-n", "--transformer", "dummy", "--load-transformer-probs", dirB1_fp16, val_path, out_dirB1], check=True)
subprocess.run([cmix_bin, "-n", "--transformer", "dummy", "--load-transformer-probs", dirB2_fp16, val_path, out_dirB2], check=True)
sz_dirB1 = os.path.getsize(out_dirB1)
sz_dirB2 = os.path.getsize(out_dirB2)

# Verify 100% bit-exact decompression on Direction B2!
dec_path = str(work / "val_dec.bin")
subprocess.run([cmix_bin, "-d", "--transformer", "dummy", "--load-transformer-probs", dirB2_fp16, out_dirB2, dec_path], check=True)
assert Path(dec_path).read_bytes() == val_bytes, "BIT-EXACT DECOMPRESSION FAILED!"

print("\\n" + "=" * 76, flush=True)
print("G1 DECISIVE REAL ./cmix GATEKEEPER RESULT (500,000 held-out enwik8 bytes)", flush=True)
print("=" * 76, flush=True)
print(f"Pure ./cmix -n (no TF):           {{sz_pure:,}} B  ({{8*sz_pure/len(val_bytes):.4f}} bpb)", flush=True)
print(f"Dir A (Byte 9.2M + ./cmix):       {{sz_dirA:,}} B  ({{8*sz_dirA/len(val_bytes):.4f}} bpb) | standalone={{nll_a:.4f}} bpb | vs pure={{sz_dirA-sz_pure:+,}} B", flush=True)
print(f"Dir B1 (V4096+O1Trie + ./cmix):   {{sz_dirB1:,}} B  ({{8*sz_dirB1/len(val_bytes):.4f}} bpb) | standalone={{nll_b1:.4f}} bpb | vs DirA={{sz_dirB1-sz_dirA:+,}} B", flush=True)
print(f"Dir B2 (V4096+PPMdTrie + ./cmix): {{sz_dirB2:,}} B  ({{8*sz_dirB2/len(val_bytes):.4f}} bpb) | standalone={{nll_b2:.4f}} bpb | vs DirA={{sz_dirB2-sz_dirA:+,}} B", flush=True)
print(f"Bit-exact ./cmix -d roundtrip:    100% EXACT!", flush=True)
print(f"Total elapsed: {{time.time()-t0:.1f}}s", flush=True)
'''


def push_g1_gatekeeper() -> None:
    api = KaggleApi()
    api.authenticate()
    slug = "hutter-g1-real-cmix-gatekeeper"
    d = Path(r"C:\Users\stavr\.gemini\antigravity\brain\59a90987-abfb-4b44-aadd-0b99ab029a65\scratch\kaggle_g1") / slug
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "main.py").write_text(build_remote_script(500_000), encoding="utf-8")
    meta = {
        "id": f"stavrosgiannopoulos/{slug}",
        "title": slug,
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [
            "stavrosgiannopoulos/hutter-shift-2-qwen-cache",
            "stavrosgiannopoulos/hutter-shift-2-v2-clean-kd",
            "stavrosgiannopoulos/hutter-g1-byte-neif2-9m",
        ],
        "model_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    res = api.kernels_push(str(d), None, "NvidiaTeslaT4")
    v = getattr(res, "versionNumber", getattr(res, "version_number", "?"))
    print(f"[{slug}] url={getattr(res, 'url', '?')} v={v} err={getattr(res, 'error', None)}", flush=True)


if __name__ == "__main__":
    push_g1_gatekeeper()
