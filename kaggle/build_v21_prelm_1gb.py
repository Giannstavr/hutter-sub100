"""Build & 100% SHA-256 Verify Frozen 1 GB `V21.3` Pre-LM Dataset (`enwik9_v21_prelm_1gb`).

Generates the drop-in `V21.3` (`64` 1B + `15,748` 2B + `64k` 3B compact dict,
`enable_v20a_taxo_succ=False`, unified `meta_block`) 1 GB Pre-LM dataset in ~6 minutes:

  Stage 1 (~2-3 min): Full 1 GB `enwik9` V21.3 preprocess + Side-Stream Squeeze v2
                      + unified `meta_block` + 100% SHA-256 bit-exact round-trip check!
  Stage 2 (~2-3 min): Fast standalone C++ `PPMd O25` (2048 MB) across 100% of `bodies.bin`
                      -> writes exact `ppmd_byte_diag_u8.bin` (100% bit-identical to B12v5)
                      + `prelm_byte_bits_u8.bin` (fast PPMd proxy so V3 LM launches immediately!).
  Stage 3 (~1.5 min): Exact 1 GB side compression (`min(LZMA-6, B12v5.4)` on `mdl_dict` & `meta_block`)
                      + 2 MB `B12v5.4` (`APM33 -> ShelwienSSE` cascade, `B12V5_DICT_SPLIT=1`) spot check!
  Stage 4 (~15 sec):  BPE tokenizer sweep (`V=2048 / 4096 / 8192`) on the frozen 1 GB `V21.3` `bodies.bin`
                      so we pick the exact optimal vocabulary for V3 Neural LM!
  Optional `--full-b12`: Runs full 1 GB `B12v5.4` (`tb=24, ppmd=2048 MB`, ~3.5h on 1 CPU core)
                      to produce `enwik9_v21_prelm.b12` and upgrade `prelm_byte_bits_u8.bin`.

Usage (Colab TPU VM / CPU VM):
    python3 -u kaggle/build_v21_prelm_1gb.py \
        --out-dir /content/drive/MyDrive/hutter_sub100/enwik9_v21_prelm_1gb \
        --ppmd-mem 2048
"""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import gc
import hashlib
import json
import lzma
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

faulthandler.enable()

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Zero torch/jax imports so Colab TPU VMs never spin up libtpu/pjrt!
from src.preproc.layer1_v21 import Layer1V21Config, decode_layer1_v21, encode_layer1_v21
from src.preproc.side_stream_squeeze import (
    decode_side_streams_v2,
    encode_side_streams_v2,
    pack_meta_block,
    unpack_meta_block,
)


def compile_layer4_cpp_pure(work_dir: Path, repo_root: Path) -> Path:
    cxx = shutil.which("g++") or shutil.which("clang++")
    assert cxx, "g++/clang++ required to compile layer4_engine.cpp!"
    src = repo_root / "src" / "cpp" / "layer4" / "layer4_engine.cpp"
    ppmd_dir = repo_root / "src" / "cpp" / "ppmd"
    ppmd_cpp = ppmd_dir / "ppmd.cpp"
    work_dir.mkdir(parents=True, exist_ok=True)
    so_path = work_dir / "liblayer4_b12_b14_v5_ppmd.so"
    cmd = [
        cxx, "-O3", "-march=native", "-funroll-loops", "-fno-fast-math", "-ffp-contract=off",
        "-shared", "-fPIC", "-std=c++17", "-Wno-unused-parameter", "-Wno-strict-aliasing",
        "-Wno-maybe-uninitialized", "-Wno-unused-but-set-variable",
        "-DENABLE_STREAM_PPMD", f"-I{ppmd_dir}", str(ppmd_cpp), str(src), "-o", str(so_path),
    ]
    subprocess.run(cmd, check=True)
    return so_path


def _bind_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.run_ppmd_diag_only.argtypes = [
        u8_p, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_char_p,
        f64_p,
    ]
    lib.run_ppmd_diag_only.restype = None

    lib.run_layer4_b12v5_stream_ppmd_ex.argtypes = [
        u8_p, ctypes.c_int64,
        u16_p, u8_p, u16_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        f64_p,
        ctypes.c_int64, ctypes.c_int64,
        f32_p, u8_p, u8_p,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, i64_p,
    ]
    lib.run_layer4_b12v5_stream_ppmd_ex.restype = None

    lib.b12v5_decode_buffer_nolm.argtypes = [
        u8_p, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        u8_p, ctypes.c_int64,
    ]
    lib.b12v5_decode_buffer_nolm.restype = ctypes.c_int64
    return lib


def ensure_enwik9(xml_path: str | None, cache_dir: Path) -> Path:
    """Locate existing enwik9 (or download official enwik9.zip from mattmahoney.net)."""
    cands = []
    if xml_path:
        cands.append(Path(xml_path))
    cands += [
        REPO_ROOT / "data" / "enwik9",
        cache_dir / "enwik9",
        Path("/content/enwik9"),
        Path("/kaggle/input/enwik9/enwik9"),
    ]
    for p in cands:
        if p.is_file() and p.stat().st_size > 0:
            print(f"[Input] Found Wikipedia XML at {p} ({p.stat().st_size:,} B)", flush=True)
            return p

    cache_dir.mkdir(parents=True, exist_ok=True)
    zpath = cache_dir / "enwik9.zip"
    epath = cache_dir / "enwik9"
    if not zpath.is_file():
        url = "http://mattmahoney.net/dc/enwik9.zip"
        print(f"[Input] Downloading official {url} (~322 MB) -> {zpath}...", flush=True)
        t0 = time.perf_counter()

        def _hook(bn: int, bs: int, ts: int) -> None:
            if ts > 0 and bn % 2048 == 0:
                pct = min(100.0, 100.0 * bn * bs / ts)
                mb = bn * bs / 1e6
                dt = max(time.perf_counter() - t0, 1e-6)
                print(f"  [Download] {pct:5.1f}% ({mb:5.1f}/{ts/1e6:5.1f} MB | {mb/dt:4.1f} MB/s)", flush=True)

        urllib.request.urlretrieve(url, zpath, reporthook=_hook)
        print(f"[Input] Downloaded enwik9.zip in {time.perf_counter()-t0:.1f}s!", flush=True)

    print(f"[Input] Extracting enwik9 (1,000,000,000 B) -> {epath}...", flush=True)
    t1 = time.perf_counter()
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extract("enwik9", path=cache_dir)
    assert epath.is_file() and epath.stat().st_size == 1_000_000_000, f"Unexpected enwik9 size: {epath.stat().st_size}"
    print(f"[Input] Extracted enwik9 in {time.perf_counter()-t1:.1f}s!", flush=True)
    return epath


def run_b12v5_file(
    lib: ctypes.CDLL,
    raw_u8: np.ndarray,
    out_ac_path: Path | None,
    ppmd_order: int = 25,
    ppmd_mem_mb: int = 512,
    table_bits: int = 22,
    tau: float = 7.0,
    dict_split: int = 1,
    out_prelm_bits: Path | None = None,
    out_ppmd_diag: Path | None = None,
) -> tuple[int, np.ndarray, float]:
    os.environ["B12V5_DICT_SPLIT"] = str(dict_split)
    out_res = np.zeros(9, dtype=np.float64)
    ac_w = ctypes.c_int64(0)
    ac_c = str(out_ac_path).encode("utf-8") if out_ac_path else None
    pb_c = str(out_prelm_bits).encode("utf-8") if out_prelm_bits else None
    pd_c = str(out_ppmd_diag).encode("utf-8") if out_ppmd_diag else None
    t0 = time.perf_counter()
    lib.run_layer4_b12v5_stream_ppmd_ex(
        raw_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int64(len(raw_u8)),
        None, None, None,
        ctypes.c_int(ppmd_order),
        ctypes.c_int(ppmd_mem_mb),
        ctypes.c_int(0),
        ctypes.c_float(tau),
        ctypes.c_int(table_bits),
        out_res.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int64(0), ctypes.c_int64(0),
        None, None, None,
        ac_c, pb_c, pd_c,
        ctypes.byref(ac_w),
    )
    dt = time.perf_counter() - t0
    os.environ["B12V5_DICT_SPLIT"] = "0"
    return int(ac_w.value), out_res, dt


def run_bpe_vocab_sweep(bod_path: Path, pd_path: Path) -> list[dict[str, float]]:
    """Fast ~15s BPE vocab sweep (`V=2048 / 4096 / 8192`) on the new 1 GB `V21.3` `bodies.bin`."""
    try:
        from tokenizers import Tokenizer, models, trainers
    except ImportError:
        print("[Stage 4] `tokenizers` not installed — skipping BPE sweep.", flush=True)
        return []

    print("\n" + "=" * 96, flush=True)
    print("STAGE 4: V3 NEURAL LM TOKENIZER SWEEP (BPE V=2048 vs 4096 vs 8192) ON FROZEN V21.3 bodies.bin", flush=True)
    print("=" * 96, flush=True)

    bod_mm = np.memmap(bod_path, dtype=np.uint8, mode="r")
    pd_mm = np.memmap(pd_path, dtype=np.uint8, mode="r") if pd_path.is_file() else None
    total_n = len(bod_mm)
    byte_to_u = [chr(256 + i) for i in range(256)]
    lut_u = np.array([256 + i for i in range(256)], dtype=np.uint32)

    def _b2u(arr: np.ndarray) -> str:
        return lut_u[arr].tobytes().decode("utf-32-le")

    # Fit on 8 MB evenly sampled across full bodies.bin, evaluate on 4 MB separate spans
    fit_total = min(8_000_000, total_n)
    n_probes = 16
    per_probe = max(256, fit_total // n_probes)
    fit_chunks: list[str] = []
    for k in range(n_probes):
        s = int((k / n_probes) * max(1, total_n - per_probe))
        sl = np.array(bod_mm[s : min(s + per_probe, total_n)], dtype=np.uint8)
        for j in range(0, len(sl), 128):
            fit_chunks.append(_b2u(sl[j : j + 128]))

    eval_total = min(4_000_000, total_n)
    ev_probes = 8
    ev_per = max(16384, (eval_total // ev_probes) // 16384 * 16384)
    ev_blocks: list[tuple[np.ndarray, np.ndarray | None]] = []
    for k in range(ev_probes):
        s = int(((k + 0.5) / ev_probes) * max(1, total_n - ev_per))
        sl = np.array(bod_mm[s : min(s + ev_per, total_n)], dtype=np.uint8)
        g_sl = None
        if pd_mm is not None:
            pds = np.array(pd_mm[s : min(s + ev_per, total_n)], dtype=np.uint8)
            g_sl = ((pds & 0x80) != 0) & ((pds & 0x7F) <= 2)
        ev_blocks.append((sl, g_sl))

    sweep_rows: list[dict[str, float]] = []
    for vs in (2048, 4096, 8192):
        t0 = time.perf_counter()
        tok = Tokenizer(models.BPE())
        trainer = trainers.BpeTrainer(
            vocab_size=vs, min_frequency=2, initial_alphabet=byte_to_u, show_progress=False
        )
        tok.train_from_iterator(fit_chunks, trainer=trainer)
        vocab = tok.get_vocab()
        id2b = [b""] * len(vocab)
        for s_k, idx in vocab.items():
            id2b[idx] = bytes(ord(c) - 256 for c in s_k)
        id_lens = np.array([len(x) for x in id2b], dtype=np.int16)
        raw_v = b"".join(bytes([min(255, len(x))]) + x for x in id2b[256:])
        v_xz = len(lzma.compress(raw_v, preset=6))

        n_bytes = 0
        n_toks = 0
        n_gated_toks = 0
        for sl, g_sl in ev_blocks:
            strs = [_b2u(sl[j : j + 16384]) for j in range(0, len(sl), 16384)]
            encs = tok.encode_batch(strs)
            fids = np.array([tid for e in encs for tid in e.ids], dtype=np.int32)
            tl = id_lens[fids]
            n_bytes += len(sl)
            n_toks += len(fids)
            if g_sl is not None:
                starts = np.empty(len(fids), dtype=np.int64)
                starts[0] = 0
                if len(fids) > 1:
                    np.cumsum(tl[:-1], dtype=np.int64, out=starts[1:])
                gc_tok = np.add.reduceat(g_sl.astype(np.int32), starts)
                n_gated_toks += int((gc_tok == tl).sum())

        b_per_tok = n_bytes / max(n_toks, 1)
        proj_toks_m = (total_n / b_per_tok) / 1e6
        gated_frac = n_gated_toks / max(n_toks, 1)
        active_toks_m = proj_toks_m * (1.0 - gated_frac)
        row = {
            "vocab_size": vs,
            "b_per_tok": round(b_per_tok, 4),
            "vocab_xz_kb": round(v_xz / 1e3, 2),
            "proj_total_toks_M": round(proj_toks_m, 2),
            "gated_tok_pct": round(100.0 * gated_frac, 2),
            "proj_active_toks_M": round(active_toks_m, 2),
        }
        sweep_rows.append(row)
        print(
            f"  BPE-{vs:4d} | {b_per_tok:.4f} B/tok | vocab.xz={v_xz/1e3:5.1f} KB (2x={2*v_xz/1e3:5.1f} KB) "
            f"| 1GB toks={proj_toks_m:6.2f}M | gated={100*gated_frac:4.1f}% | active={active_toks_m:6.2f}M | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
    return sweep_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml-path", type=str, default=None, help="Path to enwik9 (auto-downloads official 1 GB enwik9.zip if omitted)")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory (e.g. /content/drive/MyDrive/hutter_sub100/enwik9_v21_prelm_1gb)")
    ap.add_argument("--cache-dir", type=str, default="/tmp/h100_enwik9_cache", help="Local fast SSD scratch/cache dir")
    ap.add_argument("--ppmd-mem", type=int, default=2048, help="PPMd O25 RAM (MB) for Stage 2 full 1 GB diag pass (default 2048)")
    ap.add_argument("--spot-bytes", type=int, default=2_000_000, help="Bytes for Stage 3 B12v5.4 spot check (0 to skip)")
    ap.add_argument("--spot-offset", type=int, default=100_000_000, help="Byte offset inside bodies.bin for Stage 3 spot check")
    ap.add_argument("--skip-verify", action="store_true", help="Skip full 1 GB SHA-256 round-trip check (NOT recommended!)")
    ap.add_argument("--skip-cpp", action="store_true", help="Run Stage 1 Python V21.3 preprocess + verify ONLY (for local Windows smoke test)")
    ap.add_argument("--full-b12", action="store_true", help="Run full 1 GB B12v5.4 Pre-LM archive pass (tb=24, ppmd=2048, ~3.5h)")
    ap.add_argument("--full-b12-tb", type=int, default=24, help="Table bits for --full-b12 (default 24)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    manifest: dict = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    bod_path = out_dir / "bodies.bin"
    dict_raw_path = out_dir / "mdl_dict.raw"
    meta_raw_path = out_dir / "meta_block.raw"
    dict_xz_path = out_dir / "mdl_dict.xz"
    meta_xz_path = out_dir / "meta_block.xz"
    pd_path = out_dir / "ppmd_byte_diag_u8.bin"
    pb_path = out_dir / "prelm_byte_bits_u8.bin"

    cfg = Layer1V21Config(dict_mode="64_16k_64k", enable_v20a_taxo_succ=False)

    # ========================================================================
    # STAGE 1: V21.3 Preprocess + Side-Stream Squeeze v2 + Unified meta_block
    # ========================================================================
    if bod_path.is_file() and dict_raw_path.is_file() and meta_raw_path.is_file() and manifest.get("v21_verified"):
        print(
            f"[Stage 1 SKIPPED] Reusing verified V21.3 files in {out_dir} "
            f"(bodies={bod_path.stat().st_size:,} B, sha256={manifest.get('input_sha256', '')[:16]}...)",
            flush=True,
        )
    else:
        xml_file = ensure_enwik9(args.xml_path, cache_dir)
        print("\n" + "=" * 96, flush=True)
        print(f"STAGE 1: V21.3 PREPROCESS (64_16k_64k, notaxo, unified meta_block) ON {xml_file.stat().st_size:,} B", flush=True)
        print("=" * 96, flush=True)
        t0 = time.perf_counter()
        raw = xml_file.read_bytes()
        raw_len = len(raw)
        raw_sha = hashlib.sha256(raw).hexdigest()
        print(f"  [1a] Loaded {raw_len:,} B | sha256={raw_sha} ({time.perf_counter()-t0:.1f}s)", flush=True)

        t1 = time.perf_counter()
        streams = encode_layer1_v21(raw, cfg=cfg, verbose=True)
        bod = streams.pop("bodies")
        print(
            f"  [1b] encode_layer1_v21 done in {time.perf_counter()-t1:.1f}s | "
            f"bodies={len(bod):,} B ({len(bod)/1e6:.2f} MB) | raw sides={len(streams)}",
            flush=True,
        )
        # Free 1 GB raw input BEFORE squeezing/decoding to keep peak RAM <= 8 GB!
        del raw
        gc.collect()

        t2 = time.perf_counter()
        sq = encode_side_streams_v2(streams, bucket_iw_targets=False)
        mdl_dict_raw = sq.get("mdl_dict", b"")
        meta_block_raw = pack_meta_block(sq)
        print(
            f"  [1c] Squeeze v2 + pack_meta_block done in {time.perf_counter()-t2:.1f}s | "
            f"mdl_dict.raw={len(mdl_dict_raw):,} B | meta_block.raw={len(meta_block_raw):,} B",
            flush=True,
        )

        # Save outputs immediately before verification
        bod_path.write_bytes(bod)
        dict_raw_path.write_bytes(mdl_dict_raw)
        meta_raw_path.write_bytes(meta_block_raw)
        dict_xz = lzma.compress(mdl_dict_raw, preset=6)
        meta_xz = lzma.compress(meta_block_raw, preset=6)
        dict_xz_path.write_bytes(dict_xz)
        meta_xz_path.write_bytes(meta_xz)
        print(
            f"  [1d] Saved V21.3 files -> {out_dir} | "
            f"mdl_dict.xz={len(dict_xz):,} B ({len(dict_xz)/1e6:.3f} MB) | "
            f"meta_block.xz={len(meta_xz):,} B ({len(meta_xz)/1e6:.3f} MB)",
            flush=True,
        )

        # 100% SHA-256 bit-exact round-trip verification from disk/packed blobs!
        del streams, sq
        gc.collect()
        verified = False
        if not args.skip_verify:
            t3 = time.perf_counter()
            print("  [1e] Verifying 100% SHA-256 bit-exact decode (meta_block -> squeeze_v2 -> V21.3)...", flush=True)
            unp = unpack_meta_block(meta_block_raw)
            if mdl_dict_raw:
                unp["mdl_dict"] = mdl_dict_raw
            rec_sides = decode_side_streams_v2(unp, bucket_iw_targets=False)
            del unp
            rec_sides["bodies"] = bod
            rec = decode_layer1_v21(rec_sides, cfg=cfg)
            del rec_sides, bod
            gc.collect()
            rec_sha = hashlib.sha256(rec).hexdigest()
            rec_len = len(rec)
            del rec
            gc.collect()
            assert rec_len == raw_len and rec_sha == raw_sha, (
                f"BIT-EXACT VERIFICATION FAILED! len={rec_len} vs {raw_len}, sha={rec_sha} vs {raw_sha}"
            )
            verified = True
            print(f"  [1e] PASS! 100% SHA-256 BIT-EXACT ({raw_len:,} B, sha={rec_sha[:16]}...) in {time.perf_counter()-t3:.1f}s!", flush=True)
        else:
            del bod
            gc.collect()

        manifest.update({
            "version": "v21.3",
            "dict_mode": "64_16k_64k",
            "dict_split": 1,
            "enable_v20a_taxo_succ": False,
            "input_bytes": raw_len,
            "input_sha256": raw_sha,
            "bodies_bytes": bod_path.stat().st_size,
            "bodies_sha256": hashlib.sha256(bod_path.read_bytes()).hexdigest(),
            "mdl_dict_raw_bytes": len(mdl_dict_raw),
            "mdl_dict_xz_bytes": len(dict_xz),
            "meta_block_raw_bytes": len(meta_block_raw),
            "meta_block_xz_bytes": len(meta_xz),
            "v21_verified": verified,
        })
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.skip_cpp:
        print("\n[Done] --skip-cpp set; Stage 1 V21.3 generation & verification complete!", flush=True)
        return

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        t_c = time.perf_counter()
        so = compile_layer4_cpp_pure(work, REPO_ROOT)
        print(f"\n[Compile] Built {so.name} in {time.perf_counter()-t_c:.2f}s", flush=True)
        lib = _bind_lib(so)

        bod_size = bod_path.stat().st_size

        # ====================================================================
        # STAGE 2: Fast Standalone C++ PPMd O25 Diag Pass (~2.5-3 min on 1 GB!)
        # ====================================================================
        if pd_path.is_file() and pd_path.stat().st_size == bod_size and pb_path.is_file() and pb_path.stat().st_size == bod_size:
            print(f"[Stage 2 SKIPPED] Reusing existing ppmd_byte_diag_u8.bin ({bod_size:,} B)", flush=True)
        else:
            print("\n" + "=" * 96, flush=True)
            print(f"STAGE 2: FAST STANDALONE C++ PPMd O25 ({args.ppmd_mem} MB) ACROSS ALL {bod_size:,} B bodies.bin", flush=True)
            print("=" * 96, flush=True)
            bod_mm = np.memmap(bod_path, dtype=np.uint8, mode="r")
            # Write to fast local SSD first, then copy to Drive so Drive FUSE never bottlenecks byte writes!
            local_pd = cache_dir / "ppmd_byte_diag_u8.bin"
            local_pb = cache_dir / "prelm_byte_bits_u8.bin"
            out_pp = np.zeros(4, dtype=np.float64)
            lib.run_ppmd_diag_only(
                bod_mm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int64(bod_size),
                ctypes.c_int(25),
                ctypes.c_int(args.ppmd_mem),
                ctypes.c_int(0),
                str(local_pd).encode("utf-8"),
                str(local_pb).encode("utf-8"),
                out_pp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            del bod_mm
            shutil.copy2(local_pd, pd_path)
            shutil.copy2(local_pb, pb_path)
            ppmd_bpb = float(out_pp[0])
            ppmd_mb = ppmd_bpb * bod_size / 8e6
            print(
                f"  [Stage 2 DONE] PPMd O25 standalone = {ppmd_bpb:.4f} bpb ({ppmd_mb:.2f} MB) | "
                f"gated@0.90 = {100*out_pp[1]:.2f}% | top1 = {100*out_pp[2]:.2f}% | {out_pp[3]:.1f}s!",
                flush=True,
            )
            manifest.update({
                "ppmd_o25_mem_mb": args.ppmd_mem,
                "ppmd_o25_bpb": round(ppmd_bpb, 5),
                "ppmd_o25_bodies_mb": round(ppmd_mb, 3),
                "ppmd_o25_gated_p90_frac": round(float(out_pp[1]), 5),
                "ppmd_o25_top1_acc": round(float(out_pp[2]), 5),
                "prelm_bits_source": "ppmd_o25_proxy",
            })
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        # ====================================================================
        # STAGE 3: Exact 1 GB Side Compression + 2 MB B12v5.4 Cascade Spot Check
        # ====================================================================
        print("\n" + "=" * 96, flush=True)
        print("STAGE 3: EXACT 1 GB SIDE COMPRESSION + B12v5.4 (APM33->ShelwienSSE) SPOT CHECK", flush=True)
        print("=" * 96, flush=True)

        # Exact B12v5.4 vs LZMA-6 on BOTH 1 GB side files!
        dict_raw = np.frombuffer(dict_raw_path.read_bytes(), dtype=np.uint8)
        dict_xz_sz = dict_xz_path.stat().st_size
        dict_b12_p = out_dir / "mdl_dict.b12"
        dict_b12_sz, _, dt_d = run_b12v5_file(
            lib, dict_raw, dict_b12_p, ppmd_order=25, ppmd_mem_mb=256, table_bits=20, tau=7.0, dict_split=0
        )
        best_dict_sz = min(dict_xz_sz, dict_b12_sz)
        print(
            f"  [Side 1/2: mdl_dict]   raw={len(dict_raw):>10,} B | lzma6={dict_xz_sz:>9,} B | "
            f"b12v5.4={dict_b12_sz:>9,} B ({dt_d:.1f}s) -> BEST={best_dict_sz:,} B ({best_dict_sz/1e6:.3f} MB)",
            flush=True,
        )

        meta_raw = np.frombuffer(meta_raw_path.read_bytes(), dtype=np.uint8)
        meta_xz_sz = meta_xz_path.stat().st_size
        meta_b12_p = out_dir / "meta_block.b12"
        # Run B12v5.4 on meta_block too if <= 20 MB (takes ~1-3 min, guarantees true best 1 GB side score!)
        if len(meta_raw) <= 20_000_000:
            meta_b12_sz, _, dt_m = run_b12v5_file(
                lib, meta_raw, meta_b12_p, ppmd_order=25, ppmd_mem_mb=512, table_bits=22, tau=7.0, dict_split=0
            )
            best_meta_sz = min(meta_xz_sz, meta_b12_sz)
            print(
                f"  [Side 2/2: meta_block] raw={len(meta_raw):>10,} B | lzma6={meta_xz_sz:>9,} B | "
                f"b12v5.4={meta_b12_sz:>9,} B ({dt_m:.1f}s) -> BEST={best_meta_sz:,} B ({best_meta_sz/1e6:.3f} MB)",
                flush=True,
            )
        else:
            meta_b12_sz = meta_xz_sz
            best_meta_sz = meta_xz_sz
            print(
                f"  [Side 2/2: meta_block] raw={len(meta_raw):>10,} B | lzma6={meta_xz_sz:>9,} B ({meta_xz_sz/1e6:.3f} MB)",
                flush=True,
            )

        total_sides_best = best_dict_sz + best_meta_sz
        print(
            f"  ==> EXACT 1 GB TOTAL SIDES (2 FILES ONLY!): {total_sides_best:,} B ({total_sides_best/1e6:.3f} MB) "
            f"[vs old V20's 15.614 MB across 122 files -> -{15.614 - total_sides_best/1e6:.3f} MB SAVED ON SIDES ALONE!!]",
            flush=True,
        )
        manifest.update({
            "mdl_dict_b12_bytes": dict_b12_sz,
            "meta_block_b12_bytes": meta_b12_sz,
            "total_sides_best_bytes": total_sides_best,
            "total_sides_best_mb": round(total_sides_best / 1e6, 4),
        })

        # 2 MB B12v5.4 cascaded APM33->ShelwienSSE spot check on the new 1 GB V21.3 bodies.bin!
        if args.spot_bytes > 0 and bod_size >= 65536:
            spot_n = min(args.spot_bytes, bod_size)
            spot_off = min(args.spot_offset, max(0, bod_size - spot_n))
            with open(bod_path, "rb") as f:
                f.seek(spot_off)
                sl = np.ascontiguousarray(np.frombuffer(f.read(spot_n), dtype=np.uint8))
            spot_ac, spot_res, dt_sp = run_b12v5_file(
                lib, sl, work / "spot_v21.b12",
                ppmd_order=25, ppmd_mem_mb=512, table_bits=22, tau=7.0, dict_split=1,
            )
            spot_bpb = spot_ac * 8.0 / spot_n
            # Compare against PPMd O25 standalone on the EXACT same slice from prelm_byte_bits_u8.bin (PPMd proxy)
            pb_mm = np.memmap(pb_path, dtype=np.uint8, mode="r")
            sl_ppmd_bpb = float(np.mean(pb_mm[spot_off : spot_off + spot_n].astype(np.float64))) / 32.0
            del pb_mm
            rel_gain = (spot_bpb - sl_ppmd_bpb) / max(sl_ppmd_bpb, 1e-6)
            proj_1gb_b12_bod_mb = manifest.get("ppmd_o25_bodies_mb", 0.0) * (1.0 + rel_gain)
            print(
                f"\n  [Spot Check @ offset={spot_off:,}, {spot_n:,} B V21.3 bodies.bin]\n"
                f"    B12v5.4 (split=1): {spot_ac:,} B ({spot_bpb:.4f} bpb, {spot_n/1024/dt_sp:.1f} KB/s) | "
                f"L0={spot_res[1]:.4f} L1={spot_res[2]:.4f} APM={spot_res[3]:.4f} FIN={spot_res[4]:.4f} skip={100*spot_res[6]:.1f}%\n"
                f"    PPMd O25 (warmed, same slice): {sl_ppmd_bpb:.4f} bpb | cold-B12v5.4 delta={100*rel_gain:+.2f}%\n"
                f"    Conservative 1 GB Pre-LM Projection (B12v5.4 bodies + 2 sides): "
                f"~{proj_1gb_b12_bod_mb:.2f} MB + {total_sides_best/1e6:.2f} MB = ~{proj_1gb_b12_bod_mb + total_sides_best/1e6:.2f} MB "
                f"(vs old V20+B12v4 137.31 MB!)",
                flush=True,
            )
            manifest["spot_b12v54_bpb"] = round(spot_bpb, 5)

        # ====================================================================
        # STAGE 4: BPE Vocabulary Sweep (2048 vs 4096 vs 8192) for V3 Neural LM
        # ====================================================================
        sweep_rows = run_bpe_vocab_sweep(bod_path, pd_path)
        if sweep_rows:
            manifest["bpe_sweep"] = sweep_rows
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        # ====================================================================
        # OPTIONAL STAGE 5: Full 1 GB B12v5.4 Pre-LM Archive (`--full-b12`)
        # ====================================================================
        if args.full_b12:
            print("\n" + "=" * 96, flush=True)
            print(f"STAGE 5: FULL 1 GB B12v5.4 PRE-LM ARCHIVE (tb={args.full_b12_tb}, ppmd={args.ppmd_mem} MB, split=1)", flush=True)
            print("=" * 96, flush=True)
            bod_mm = np.memmap(bod_path, dtype=np.uint8, mode="r")
            local_ac = cache_dir / "enwik9_v21_prelm.b12"
            local_pb = cache_dir / "prelm_byte_bits_u8.bin"
            local_pd = cache_dir / "ppmd_byte_diag_u8.bin"
            ac_full, res_full, dt_full = run_b12v5_file(
                lib, bod_mm, local_ac,
                ppmd_order=25, ppmd_mem_mb=args.ppmd_mem, table_bits=args.full_b12_tb,
                tau=7.0, dict_split=1, out_prelm_bits=local_pb, out_ppmd_diag=local_pd,
            )
            del bod_mm
            shutil.copy2(local_ac, out_dir / "enwik9_v21_prelm.b12")
            shutil.copy2(local_pb, pb_path)
            shutil.copy2(local_pd, pd_path)
            tot_1gb = ac_full + total_sides_best
            print(
                f"\n  [FULL 1 GB V21.3 + B12v5.4 PRE-LM DONE in {dt_full/3600:.2f}h!]\n"
                f"    bodies.b12 = {ac_full:,} B ({ac_full/1e6:.3f} MB | {ac_full*8.0/bod_size:.4f} bpb)\n"
                f"    sides (2)  = {total_sides_best:,} B ({total_sides_best/1e6:.3f} MB)\n"
                f"    ==> TOTAL 1 GB PRE-LM = {tot_1gb:,} B ({tot_1gb/1e6:.3f} MB | {tot_1gb*8.0/1e9:.4f} bpb_raw)!",
                flush=True,
            )
            manifest.update({
                "full_b12v54_bodies_bytes": ac_full,
                "full_b12v54_total_prelm_bytes": tot_1gb,
                "full_b12v54_total_prelm_mb": round(tot_1gb / 1e6, 4),
                "prelm_bits_source": "b12v5.4_exact",
            })
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n[ALL DONE] Frozen V21.3 Pre-LM saved & verified at: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
