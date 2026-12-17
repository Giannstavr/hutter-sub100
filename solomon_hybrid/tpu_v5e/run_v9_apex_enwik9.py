#!/usr/bin/env python3
"""
SOLOMON-HYBRID v9 APEX LIVE TRAINER (STRATEGY A: V21.3 + PPMd-O25 + 3:1 PALLAS KDA/SWA + QAT/POLISH/KD)
========================================================================================================
End-to-end Strategy A pipeline on TPU v5e-1 / GPU / CPU targeting sub-92.38 MB -> ~85 MB Hutter Prize:

  Stage 0 (`--bench-only`): 45s TPU v5e-1 roofline sweep on exact 199.19M-tok V21.3 enwik9 budget
                            (12L D=256, 16L D=256, 12L D=384, 103M Teacher, Online-KD!)
  Data Prep (cached once) : Auto-detects existing V21.3 `enwik9_v21_prelm_1gb` on Drive/local
                            (397.86 MB bodies.bin + 3.373 MB frozen sides) OR builds it via
                            `kaggle/build_v21_prelm_1gb.py`, then runs bit-exact BPE-4096 (~5s)
                            + strictly causal C++17 `PPMd O25` (2 GiB) + `ExactSuffix` (~3.5m)!
  Stage 1 (`S2_MAIN`)     : 3:1 Hybrid Pallas-KDA + Splash256-SWA (W=2048) + ValueEmb + QK-Norm
                            + Softcap + Block-2 AttnRes + Surgical FastMuon + Centered Norm-WD!
                            (Supports optional Online In-HBM Full-Vocab Teacher KL Distillation!)
  Stage 2 (`S2_QAT`)      : wd=0.0 Outlier-Clipping Per-Col EC-LSQ + Clean 64x64 Hadamard Basis
                            + Unsigned U8 ReLU^2 + Exact Unimodal Discrete Laplace RD-QAT!
  Stage 3 (`S3_POLISH`)   : Stage 3 Frozen-q Brainfreeze Polish (q_int 100% checksum-locked ->
                            0.000 MB weight drift; tunes BF16 scales/norms/biases/Conv4/AttnRes!)
  Stage 4 (`EVAL`)        : 100.00% exact full-corpus streaming evaluation + 2-Stream + Lehmer audit
                            with 100% ALL-IN Hutter Prize S_HP (Payload + V21.3 Sides + 2*W + 0.25MB)!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

try:
    import flax.linen as _flax_chk  # noqa: F401
    import optax  # noqa: E402
except Exception:
    import importlib.metadata as _md
    _pin_names = {"jax", "jaxlib", "libtpu", "libtpu-nightly", "jax-tpu", "jax-cuda12-plugin", "jax-cuda12-pjrt"}
    _inst = {d.metadata["Name"].lower(): d.version for d in _md.distributions() if d.metadata.get("Name")}
    _pins = [f"{k}=={_inst[k]}" for k in sorted(_pin_names) if k in _inst]
    _pf = Path("/tmp/colab_jax_pins.txt")
    _pf.write_text("\n".join(_pins) + "\n")
    print(f"[setup] Installing/upgrading Flax & Optax while pinning {_pins}...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "-c", str(_pf), "--upgrade-strategy", "only-if-needed", "flax", "optax"],
        check=False,
    )
    import optax  # noqa: E402

import numpy as np  # noqa: E402

from run_v7_enwik9 import (  # noqa: E402
    load_params_ckpt,
    mirror_to_drive,
    save_params_ckpt,
    slice_single_window_host,
    slice_super_batch_host,
)
from solomon_v9_apex import (  # noqa: E402
    SolomonV9ApexModel,
    SolomonV9Config,
    audit_v9_archive_2stream,
    build_v9_optimizer,
    compute_discrete_laplace_rate_bpp_v9,
    compute_frozen_q_checksum_v9,
    count_params_v9,
    detect_runtime_profile,
    init_stream_state_v9,
    is_quant_matrix_v9,
    make_v9_preset,
    reset_stream_state_v9_where,
    snap_to_frozen_q_v9,
    transform_params_hadamard_v9,
)

BINARY_OVERHEAD_MB = 0.25  # 2 * ~125 KB C++ decompressor binary (honest conservative allowance)


# ============================================================================
# 1. Data Prep: V21.3 Frozen Pre-LM + Bit-Exact BPE-4096 + Causal PPMd O25
# ============================================================================

def _find_existing_v21_dir(v21_dir_arg: str, data_dir: Path) -> Optional[Path]:
    cands: List[Path] = []
    if v21_dir_arg:
        cands.append(Path(v21_dir_arg))
    cands += [
        Path("/content/drive/MyDrive/hutter_sub100/enwik9_v21_prelm_1gb"),
        Path("/content/drive/MyDrive/solomon_hybrid_v9_data/enwik9_v21_prelm_1gb"),
        data_dir / "enwik9_v21_prelm_1gb",
        REPO_ROOT / "data" / "enwik9_v21_prelm_1gb",
    ]
    for p in cands:
        if (p / "bodies.bin").is_file() and (p / "bodies.bin").stat().st_size > 0:
            return p
    return None


def _read_v21_accounting(v21_dir: Path, raw_bytes_override: int, sides_bytes_override: int) -> Tuple[int, int]:
    """Read exact `raw_bytes_total` and `sides_bytes` from V21.3 `manifest.json` (zero hidden bytes!)."""
    man_p = v21_dir / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else {}
    raw_bytes = raw_bytes_override if raw_bytes_override > 0 else int(man.get("input_bytes", 1_000_000_000))
    if sides_bytes_override >= 0:
        sides_bytes = sides_bytes_override
    elif "total_sides_best_bytes" in man:
        sides_bytes = int(man["total_sides_best_bytes"])
    else:
        # Fallback: sum best of (.b12, .xz) for mdl_dict and meta_block directly from disk
        def _best_sz(stem: str) -> int:
            szs = [
                (v21_dir / f"{stem}{ext}").stat().st_size
                for ext in (".b12", ".xz")
                if (v21_dir / f"{stem}{ext}").is_file()
            ]
            return min(szs) if szs else 0
        sides_bytes = _best_sz("mdl_dict") + _best_sz("meta_block")
    return raw_bytes, sides_bytes


def _compile_bpe_v7(build_dir: Path) -> Path:
    exe = build_dir / "bpe_codec_v7"
    src = SCRIPT_DIR / "bpe_codec_v7.cpp"
    if not exe.is_file() or exe.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["g++", "-O3", "-std=c++17", str(src), "-o", str(exe)], check=True)
    return exe


def _compile_ppmd_v9(build_dir: Path) -> Path:
    exe = build_dir / "extract_ppmd_tok_v9"
    src = SCRIPT_DIR / "extract_ppmd_tok_v9.cpp"
    ppmd_dir = REPO_ROOT / "src" / "cpp" / "ppmd"
    ppmd_cpp = ppmd_dir / "ppmd.cpp"
    if not exe.is_file() or exe.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            [
                "g++", "-O3", "-march=native", "-funroll-loops", "-fno-fast-math", "-ffp-contract=off",
                "-std=c++17", "-Wno-unused-parameter", "-Wno-strict-aliasing", "-Wno-maybe-uninitialized",
                f"-I{ppmd_dir}", str(ppmd_cpp), str(src), "-o", str(exe),
            ],
            check=True,
        )
    return exe


def prepare_v9_data(
    args,
    data_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, int, int, int, int]:
    """Prepare or load cached V21.3 `bodies.bin` -> bit-exact BPE -> strictly causal PPMd O25 dual-prior!
    Returns `(tok_mm, hf_mm, raw_bytes_total, bodies_bytes, sides_bytes, merge_table_bytes)`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    build_dir = data_dir / "bin"
    build_dir.mkdir(parents=True, exist_ok=True)

    # 1. Locate or build V21.3 bodies.bin (+ frozen sides)
    if args.custom_bodies:
        bod_path = Path(args.custom_bodies)
        assert bod_path.is_file(), f"Missing --custom-bodies file: {bod_path}"
        bodies_bytes = bod_path.stat().st_size
        raw_bytes_total = args.raw_bytes_total if args.raw_bytes_total > 0 else bodies_bytes
        sides_bytes = max(0, args.sides_bytes)
        tag_data = bod_path.stem
        print(
            f"[v9-data] Using custom bodies={bod_path} ({bodies_bytes:,} B) | "
            f"raw_total={raw_bytes_total:,} B | sides={sides_bytes:,} B",
            flush=True,
        )
    else:
        v21_dir = _find_existing_v21_dir(args.v21_dir, data_dir)
        if v21_dir is None:
            # Prefer Drive target if mounted so V21.3 is built ONCE and persisted forever!
            if args.v21_dir:
                v21_dir = Path(args.v21_dir)
            elif Path("/content/drive/MyDrive").is_dir():
                v21_dir = Path("/content/drive/MyDrive/hutter_sub100/enwik9_v21_prelm_1gb")
            else:
                v21_dir = data_dir / "enwik9_v21_prelm_1gb"
            v21_dir.mkdir(parents=True, exist_ok=True)
            print(f"[v9-data] V21.3 cache not found -> building frozen V21.3 Pre-LM at {v21_dir}...", flush=True)
            cmd = [
                sys.executable, "-u", str(REPO_ROOT / "kaggle" / "build_v21_prelm_1gb.py"),
                "--out-dir", str(v21_dir),
                "--cache-dir", str(data_dir / "v21_cache"),
                "--ppmd-mem", str(args.ppmd_mem),
                "--spot-bytes", "0",
            ]
            xml_found = args.raw_xml
            if not xml_found:
                for cand in (
                    Path("data/enwik9"),
                    Path("/content/data/enwik9"),
                    REPO_ROOT / "data" / "enwik9",
                    Path("/tmp/h100_enwik9_cache/enwik9"),
                ):
                    if cand.is_file() and cand.stat().st_size == 1_000_000_000:
                        xml_found = str(cand)
                        break
            if xml_found:
                cmd += ["--xml-path", xml_found]
            if args.skip_v21_cpp:
                cmd += ["--skip-cpp"]
            subprocess.run(cmd, check=True)
        bod_path = v21_dir / "bodies.bin"
        bodies_bytes = bod_path.stat().st_size
        raw_bytes_total, sides_bytes = _read_v21_accounting(v21_dir, args.raw_bytes_total, args.sides_bytes)
        tag_data = f"v21_{bodies_bytes // 1_000_000}m"
        print(
            f"[v9-data] V21.3 READY at {v21_dir} | bodies={bodies_bytes:,} B ({bodies_bytes/1e6:.2f} MB) | "
            f"raw_total={raw_bytes_total:,} B | V21.3_sides={sides_bytes:,} B ({sides_bytes/1e6:.3f} MB)",
            flush=True,
        )

    # Copy bodies.bin to fast local SSD if it's sitting on slow Google Drive FUSE!
    local_bod = data_dir / f"{tag_data}_bodies.bin"
    if str(bod_path).startswith("/content/drive"):
        if (not local_bod.is_file()) or local_bod.stat().st_size != bodies_bytes:
            t_cp = time.time()
            print(f"[v9-data] Staging bodies.bin from Drive -> fast local SSD ({local_bod})...", flush=True)
            shutil.copy2(bod_path, local_bod)
            print(f"[v9-data] Staged {bodies_bytes/1e6:.2f} MB in {time.time()-t_cp:.1f}s!", flush=True)
        work_bod = local_bod
    else:
        work_bod = bod_path

    # 2. Lossless Bit-Exact BPE-V (`bpe_codec_v7.cpp`)
    V = int(args.vocab)
    tok_path = data_dir / f"{tag_data}_bpe{V}.u16"
    mrg_path = data_dir / f"{tag_data}_bpe{V}.merges"
    if (not tok_path.is_file()) or (not mrg_path.is_file()) or tok_path.stat().st_size == 0:
        bpe_exe = _compile_bpe_v7(build_dir)
        sample_b = min(bodies_bytes, 12_000_000)
        print(f"[v9-data] Running lossless bit-exact BPE-{V} on {work_bod} ({bodies_bytes:,} B)...", flush=True)
        subprocess.run([str(bpe_exe), str(work_bod), str(tok_path), str(mrg_path), str(V), str(sample_b)], check=True)
    else:
        n_tok_chk = tok_path.stat().st_size // 2
        print(
            f"[v9-data] Using cached {tok_path.name} ({n_tok_chk:,} tokens, "
            f"r_bod={bodies_bytes/max(1,n_tok_chk):.3f} B/tok, r_raw={raw_bytes_total/max(1,n_tok_chk):.3f} rawB/tok)",
            flush=True,
        )
    merge_table_bytes = mrg_path.stat().st_size
    n_tok = tok_path.stat().st_size // 2

    # 3. Strictly Causal C++17 PPMd O25 + PPMd-Filtered O2/O1 + 64-tok ExactSuffix Dual-Prior!
    hf_path = data_dir / f"{tag_data}_bpe{V}_ppmdO{args.ppmd_order}_m{args.ppmd_mem}.u16"
    expected_hf_bytes = n_tok * 16
    if (not hf_path.is_file()) or hf_path.stat().st_size != expected_hf_bytes:
        ppmd_exe = _compile_ppmd_v9(build_dir)
        # Always verify zero-future-leak self-test before extracting!
        subprocess.run([str(ppmd_exe), "--self-test"], check=True)
        print(
            f"[v9-data] Extracting {n_tok:,} causal 16B/tok PPMd-O{args.ppmd_order} ({args.ppmd_mem} MB) "
            f"+ ExactSuffix rows ({expected_hf_bytes/1e6:.1f} MB u16)...",
            flush=True,
        )
        subprocess.run(
            [str(ppmd_exe), str(work_bod), str(tok_path), str(mrg_path), str(hf_path), str(args.ppmd_order), str(args.ppmd_mem)],
            check=True,
        )
    else:
        print(f"[v9-data] Using cached {hf_path.name} ({expected_hf_bytes/1e6:.1f} MB u16)", flush=True)

    tok_mm = np.memmap(tok_path, dtype=np.uint16, mode="r", shape=(n_tok,))
    hf_mm = np.memmap(hf_path, dtype=np.uint16, mode="r", shape=(n_tok, 8))
    return tok_mm, hf_mm, raw_bytes_total, bodies_bytes, sides_bytes, merge_table_bytes


# ============================================================================
# 2. 45-Second TPU v5e-1 Roofline & HBM OOM-Safety Sweep (EXACT 199.19M V21.3!)
# ============================================================================

def run_v9_roofline_sweep(args, profile: Dict[str, Any], dt_c) -> None:
    print("\n=== RUNNING SOLOMON-HYBRID v9 APEX TPU/GPU ROOFLINE SWEEP (EXACT 1,000 MB V21.3 enwik9!) ===", flush=True)
    # Verified V21.3 BPE-4096 token count on 1,000,000,000 B enwik9: ~199.19M tokens (r_raw = 5.020 B/tok!)
    toks_enwik9 = 199_190_000.0 if args.vocab == 4096 else 174_000_000.0
    r_raw = 1_000_000_000.0 / toks_enwik9
    ks = min(20, max(4, args.super_steps // 2))
    rng_np = np.random.default_rng(42)

    # (tag, preset, B, T, mode, remat, with_kd)
    configs = [
        ("v9_12L_D256_B32_MAIN",    "v9_12L_D256",         32, 1024, "MAIN",   False, False),
        ("v9_12L_D256_B64_MAIN",    "v9_12L_D256",         64, 1024, "MAIN",   False, False),
        ("v9_16L_D256_B32_MAIN",    "v9_16L_D256",         32, 1024, "MAIN",   False, False),
        ("v9_12L_D384_B32_MAIN",    "v9_12L_D384",         32, 1024, "MAIN",   False, False),
        ("v9_12L_D256_B32_QAT",     "v9_12L_D256",         32, 1024, "QAT",    False, False),
        ("v9_16L_D256_B32_QAT",     "v9_16L_D256",         32, 1024, "QAT",    False, False),
        ("v9_12L_D256_B32_POLISH",  "v9_12L_D256",         32, 1024, "POLISH", False, False),
        ("v9_TEACHER_103M_B16",     "v9_teacher_24L_D640", 16, 1024, "MAIN",   True,  False),
        ("v9_12L_D256+103M_KD",     "v9_12L_D256",         32, 1024, "MAIN",   False, True),
    ]

    for tag, preset, bb, tt, mode, use_rem, with_kd in configs:
        try:
            is_qat = (mode == "QAT")
            is_pol = (mode == "POLISH")
            cfg_b = make_v9_preset(
                preset,
                vocab_size=args.vocab,
                quant_w_bits=(6 if (is_qat or is_pol) else 0),
                quant_act_bits=(7 if (is_qat or is_pol) else 0),
                quant_kv_bits=(7 if (is_qat or is_pol) else 0),
                weights_in_hadamard_basis=(is_qat or is_pol),
                learn_col_step=is_qat,
                freeze_q=is_pol,
                use_remat=use_rem,
                dtype=dt_c,
            )
            mod = SolomonV9ApexModel(cfg_b)
            st0 = init_stream_state_v9(cfg_b, bb)
            xb = jnp.asarray(rng_np.integers(0, args.vocab, size=(bb, tt), dtype=np.uint16), dtype=jnp.int32)
            yb = jnp.asarray(rng_np.integers(0, args.vocab, size=(bb, tt), dtype=np.uint16), dtype=jnp.int32)
            hfb = jnp.asarray(rng_np.integers(0, args.vocab, size=(bb, tt, 8), dtype=np.uint16))
            pr = mod.init(jax.random.PRNGKey(0), xb, hfb, st0, yb, True)["params"]
            np_cnt = count_params_v9(pr)
            n_q_cnt = sum(int(x.size) for kp, x in jax.tree_util.tree_flatten_with_path(pr)[0] if is_quant_matrix_v9(kp, x))
            est_w_mb = (n_q_cnt * 2.55 / 8.0 + 95_000) / 1e6

            tea_mod, tea_pr, tea_st0 = None, None, None
            if with_kd:
                t_cfg = make_v9_preset("v9_teacher_24L_D640", vocab_size=args.vocab, use_remat=False, dtype=dt_c)
                tea_mod = SolomonV9ApexModel(t_cfg)
                tea_st0 = init_stream_state_v9(t_cfg, bb)
                tea_pr = jax.tree_util.tree_map(
                    lambda x: x.astype(dt_c),
                    tea_mod.init(jax.random.PRNGKey(1), xb[:1], hfb[:1], return_logits=True)["params"],
                )

            tx = build_v9_optimizer(
                pr, lr_adam=1.5e-3, muon_lr_mult=2.0,
                wd_muon=(0.03 if mode == "MAIN" else 0.0),
                wd_adam=(0.01 if mode == "MAIN" else 0.0),
                wd_norm=(0.01 if mode == "MAIN" else 0.0),
                use_muon=(mode == "MAIN"), freeze_q=is_pol,
            )
            os_s = tx.init(pr)
            xs_k = jax.device_put(jnp.broadcast_to(xb[None], (ks, bb, tt)))
            ys_k = jax.device_put(jnp.broadcast_to(yb[None], (ks, bb, tt)))
            hfs_k = jax.device_put(jnp.broadcast_to(hfb[None], (ks, bb, tt, 8)))
            rst_k = jax.device_put(jnp.zeros((ks, bb), dtype=bool))
            lam_b = 2.0 * n_q_cnt / 1e9

            @jax.jit
            def run_k(p, ost, sst, tp, tst, xs, ys, hfs, rsts):
                def body(carry, inp):
                    pp, oo, ss, ts = carry
                    xw, yw, hfw, rw = inp
                    ss = reset_stream_state_v9_where(ss, rw)
                    t_lg = None
                    if with_kd:
                        ts = reset_stream_state_v9_where(ts, rw)
                        t_lg, ts = tea_mod.apply({"params": tp}, xw, hfw, ts, None, True, True)
                        t_lg = jax.lax.stop_gradient(t_lg)
                        ts = jax.lax.stop_gradient(ts)

                    def lf(prm):
                        ce, nst = mod.apply(
                            {"params": prm}, xw, hfw, ss, yw, True,
                            teacher_logits=t_lg, kd_alpha=(0.5 if with_kd else 0.0),
                        )
                        loss = ce / r_raw
                        if is_qat:
                            loss = loss + lam_b * compute_discrete_laplace_rate_bpp_v9(
                                prm, step_mult=cfg_b.w6_step_mult, qmax=cfg_b.eff_w_qmax,
                                use_fwht=True, fast_bf16=True, weights_in_hadamard_basis=True,
                            )
                        return loss, jax.lax.stop_gradient(nst)

                    (l, nst), g = jax.value_and_grad(lf, has_aux=True)(pp)
                    u, noo = tx.update(g, oo, pp)
                    return (optax.apply_updates(pp, u), noo, nst, ts), l

                (pp, oo, st_c, ts_c), ls = jax.lax.scan(body, (p, ost, sst, tst), (xs, ys, hfs, rsts))
                return pp, oo, st_c, ts_c, ls[-1]

            t0 = time.time()
            pr, os_s, st0, tea_st0, lv = run_k(pr, os_s, st0, tea_pr, tea_st0, xs_k, ys_k, hfs_k, rst_k)
            jax.block_until_ready(lv)
            t_comp = time.time() - t0

            t1 = time.time()
            n_rep = 3
            for _ in range(n_rep):
                pr, os_s, st0, tea_st0, lv = run_k(pr, os_s, st0, tea_pr, tea_st0, xs_k, ys_k, hfs_k, rst_k)
            jax.block_until_ready(lv)
            dt_s = (time.time() - t1) / (n_rep * ks)
            ktok_s = (bb * tt / dt_s) / 1e3
            mraw_s = ktok_s * r_raw / 1e3
            min_ep = (toks_enwik9 / (bb * tt)) * dt_s / 60.0
            cyc_str = f" | 500MB={min_ep*0.5:4.2f}m" if (is_qat or is_pol) else "             "
            tag_sub = " [ROCKET <8m!!]" if min_ep < 8.0 else (" [SUB-10m!!]" if min_ep < 10.0 else "")
            print(
                f"  [{tag:24s} | {np_cnt/1e6:6.2f}M (~{est_w_mb:4.2f}MB W)] comp={t_comp:4.1f}s | {dt_s*1e3:5.1f}ms | "
                f"{ktok_s:5.1f} ktok/s = {mraw_s:4.2f} MrawB/s | 1GB={min_ep:5.2f}m{cyc_str}{tag_sub}",
                flush=True,
            )
            del pr, os_s, st0, tea_pr, tea_st0, xs_k, ys_k, hfs_k, rst_k
        except Exception as e:
            print(f"  [{tag:24s}] FAILED: {str(e)[:140]}", flush=True)


# ============================================================================
# 3. Main Strategy A Trainer (MAIN -> QAT -> POLISH -> EXACT-ENWIK9)
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="SOLOMON-HYBRID v9 APEX Strategy-A Live Trainer")
    ap.add_argument(
        "--preset", type=str, default="v9_12L_D256",
        choices=["v9_12L_D256", "v9_16L_D256", "v9_12L_D384", "v9_16L_D256_M1280", "v9_teacher_24L_D640", "v9_tiny_smoke"],
    )
    ap.add_argument("--vocab", type=int, default=4096, choices=[4096, 8192])
    ap.add_argument("--swa-every", type=int, default=4, help="4 => 3:1 KDA:SWA hybrid (12 KDA + 4 SWA for 16L)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--swa-window", type=int, default=2048)
    ap.add_argument("--swa-cache-len", type=int, default=1024)
    ap.add_argument("--logit-softcap", type=float, default=20.0)
    ap.add_argument("--super-steps", type=int, default=40)
    ap.add_argument("--remat", action="store_true")
    # Data & V21.3 / PPMd controls
    ap.add_argument("--v21-dir", type=str, default="", help="Existing V21.3 enwik9_v21_prelm_1gb dir (auto-detected on Drive if empty)")
    ap.add_argument("--raw-xml", type=str, default="", help="Optional raw XML path if building V21.3 fresh")
    ap.add_argument("--skip-v21-cpp", action="store_true", help="Skip Stage 2/3 C++ inside build_v21_prelm_1gb.py (fast smoke test)")
    ap.add_argument("--custom-bodies", type=str, default="", help="Bypass V21.3 and train directly on a custom bodies.bin")
    ap.add_argument("--raw-bytes-total", type=int, default=0, help="Override original raw corpus bytes (default from V21.3 manifest)")
    ap.add_argument("--sides-bytes", type=int, default=-1, help="Override V21.3 frozen sides bytes (-1 = read manifest.json)")
    ap.add_argument("--ppmd-order", type=int, default=25)
    ap.add_argument("--ppmd-mem", type=int, default=2048)
    # Optimizer & Infinite Plateau Schedule
    ap.add_argument("--lr-main", type=float, default=1.5e-3)
    ap.add_argument("--muon-lr-mult", type=float, default=2.0)
    ap.add_argument("--wd-muon", type=float, default=0.03)
    ap.add_argument("--wd-adam", type=float, default=0.01)
    ap.add_argument("--wd-norm", type=float, default=0.01)
    ap.add_argument("--no-muon", action="store_true")
    ap.add_argument("--lr-qat", type=float, default=5.0e-4)
    ap.add_argument("--lr-polish", type=float, default=4.0e-4)
    ap.add_argument("--main-max-epochs", type=int, default=0, help="0 => INFINITE plateau early-stopping")
    ap.add_argument("--qat-max-epochs", type=int, default=0, help="0 => INFINITE plateau early-stopping")
    ap.add_argument("--polish-max-cycles", type=int, default=8)
    ap.add_argument("--qat-epoch-frac", type=float, default=0.5)
    ap.add_argument("--lr-patience", type=int, default=2)
    ap.add_argument("--stop-patience", type=int, default=4)
    ap.add_argument("--min-delta-main", type=float, default=0.0010)
    ap.add_argument("--min-delta-qat", type=float, default=0.0006)
    # Quantization knobs
    ap.add_argument("--quant-w-bits", type=int, default=6, choices=[0, 6, 8])
    ap.add_argument("--quant-act-bits", type=int, default=7, choices=[0, 7, 8])
    ap.add_argument("--quant-kv-bits", type=int, default=7, choices=[0, 7, 8])
    ap.add_argument("--w6-step-mult", type=float, default=0.16)
    ap.add_argument("--rate-lambda", type=float, default=-1.0, help="-1 => exact auto 2*N_q/B_raw S_HP slope!")
    # Optional Online In-HBM Exact Full-Vocab Teacher KL Distillation!
    ap.add_argument("--teacher-ckpt", type=str, default="", help="Optional frozen BF16 Teacher .npz for Online In-HBM KL KD!")
    ap.add_argument("--teacher-preset", type=str, default="v9_teacher_24L_D640")
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=1.0)
    # Execution & Persistence
    ap.add_argument("--only", type=str, default="ALL", choices=["ALL", "MAIN", "QAT", "POLISH", "QAT_POLISH", "EVAL"])
    ap.add_argument("--resume-ckpt", type=str, default="")
    ap.add_argument("--run-tag", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="data_v9")
    ap.add_argument("--out-dir", type=str, default="v9_out")
    ap.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/solomon_hybrid_v9_ckpts")
    ap.add_argument("--eval-streams", type=int, default=32)
    ap.add_argument("--max-steps-per-cycle", type=int, default=0, help="0 => full epoch; >0 caps steps/cycle for smoke tests")
    ap.add_argument("--eval-max-win", type=int, default=0, help="0 => 100%% exact eval; >0 caps windows/stream for smoke tests")
    ap.add_argument("--bench-only", action="store_true")
    args = ap.parse_args()

    profile = detect_runtime_profile()
    if profile["backend"] == "cpu":
        dt_c = jnp.float32
    else:
        dt_c = jnp.bfloat16 if profile["dtype_name"] == "bfloat16" else jnp.float16

    tag = args.run_tag.strip() or f"{args.preset}_V{args.vocab//1024}K_ppmdO{args.ppmd_order}"
    drive_dir: Optional[Path] = None
    if args.drive_dir:
        dp = Path(args.drive_dir)
        if dp.parent.exists():
            dp.mkdir(parents=True, exist_ok=True)
            drive_dir = dp

    print("=" * 116, flush=True)
    print(f"SOLOMON-HYBRID v9 APEX (STRATEGY A: V21.3 + PPMd-O{args.ppmd_order} + 3:1 PALLAS KDA/SWA) | JAX {jax.__version__}", flush=True)
    print(
        f"Hardware: {profile['backend'].upper()} ({profile['device_kind']}, {profile['vram_gb']:.1f} GB) | Preset={args.preset} | "
        f"Tag={tag} | B={args.batch}, T={args.seq_len}, W={args.swa_window}, kv={args.swa_cache_len}, softcap={args.logit_softcap} | "
        f"SurgicalFastMuon={not args.no_muon} (wd={args.wd_muon}, norm_wd={args.wd_norm})",
        flush=True,
    )
    if args.teacher_ckpt:
        print(f"[KD] Online In-HBM Full-Vocab KL Distillation ACTIVE: teacher={args.teacher_ckpt} ({args.teacher_preset}, alpha={args.kd_alpha})", flush=True)
    if drive_dir is not None:
        print(f"[drive] Persistent Google Drive mirror ACTIVE -> {drive_dir}", flush=True)
    print("=" * 116, flush=True)

    # Quick GEMM benchmark
    if profile["backend"] != "cpu":
        a = jnp.ones((2048, 2048), dtype=dt_c)
        b = jnp.ones((2048, 2048), dtype=dt_c)
        mm = jax.jit(lambda x, y: jnp.matmul(x, y, preferred_element_type=jnp.float32))
        mm(a, b).block_until_ready()
        t0 = time.time()
        for _ in range(10):
            mm(a, b).block_until_ready()
        tf = 10 * (2 * 2048**3) / max(1e-6, time.time() - t0) / 1e12
        print(f"[bench] Measured {profile['backend'].upper()} ({profile['device_kind']}) {dt_c} GEMM: {tf:.2f} TFLOP/s", flush=True)

    if args.bench_only:
        run_v9_roofline_sweep(args, profile, dt_c)
        return

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_np, hf_np, raw_bytes_total, bodies_bytes, sides_bytes, merge_table_bytes = prepare_v9_data(args, data_dir)
    n_tok = int(tok_np.shape[0])
    raw_bytes_per_tok = float(raw_bytes_total) / float(n_tok)
    scale_mb = float(raw_bytes_total) / 8e6  # 125.0 MB per raw_bpb on 1 GB enwik9!
    sides_mb = float(sides_bytes) / 1e6

    print(
        f"[v9-accounting] N_tok={n_tok:,} | bodies={bodies_bytes/1e6:.2f} MB | raw_total={raw_bytes_total/1e6:.2f} MB "
        f"(r_raw={raw_bytes_per_tok:.4f} rawB/tok) | V21.3_sides={sides_mb:.3f} MB | binary={BINARY_OVERHEAD_MB:.2f} MB",
        flush=True,
    )

    b_run = int(args.batch)
    t_seq = int(args.seq_len)
    ks = int(args.super_steps)
    toks_per_step = b_run * t_seq
    full_epoch_steps = max(ks, int(math.ceil(n_tok / toks_per_step / ks)) * ks)

    def _mk_cfg(mode: str, preset_name: str = "") -> SolomonV9Config:
        is_qat = (mode == "QAT")
        is_pol = (mode == "POLISH")
        return make_v9_preset(
            preset_name or args.preset,
            vocab_size=args.vocab,
            swa_every=args.swa_every,
            swa_window=args.swa_window,
            swa_cache_len=args.swa_cache_len,
            logit_softcap=args.logit_softcap,
            attn_impl=("dense" if profile["backend"] == "cpu" else "auto"),
            quant_w_bits=(args.quant_w_bits if (is_qat or is_pol) else 0),
            quant_act_bits=(args.quant_act_bits if (is_qat or is_pol) else 0),
            quant_kv_bits=(args.quant_kv_bits if (is_qat or is_pol) else 0),
            use_u8_relusq=True,
            use_fwht=True,
            weights_in_hadamard_basis=(is_qat or is_pol),
            learn_col_step=is_qat,
            freeze_q=is_pol,
            w6_step_mult=args.w6_step_mult,
            use_remat=bool(args.remat or ((preset_name or args.preset) == "v9_teacher_24L_D640" and mode == "MAIN")),
            dtype=dt_c,
        )

    # Optional Frozen BF16 Teacher in TPU HBM for Online Full-Vocab KL Distillation!
    teacher_mod: Optional[SolomonV9ApexModel] = None
    teacher_params: Optional[Any] = None
    teacher_cfg: Optional[SolomonV9Config] = None
    if args.teacher_ckpt:
        tp = Path(args.teacher_ckpt)
        assert tp.is_file(), f"Missing --teacher-ckpt: {tp}"
        teacher_cfg = _mk_cfg("MAIN", preset_name=args.teacher_preset)
        teacher_mod = SolomonV9ApexModel(teacher_cfg)
        t_tmpl = teacher_mod.init(
            jax.random.PRNGKey(99), jnp.zeros((1, t_seq), dtype=jnp.int32), jnp.zeros((1, t_seq, 8), dtype=jnp.uint16),
            return_logits=True,
        )["params"]
        teacher_params = jax.tree_util.tree_map(lambda x: x.astype(dt_c), load_params_ckpt(tp, t_tmpl))
        print(f"[KD] Loaded frozen {args.teacher_preset} ({count_params_v9(teacher_params):,} params, {dt_c}) into HBM!", flush=True)

    # Deterministic Streaming-Warm Eval Grid spanning 0%..100% of V21.3 corpus (ZERO cold start!)
    n_grid_chains = min(16, max(1, (n_tok - 4 * t_seq) // (max(1, b_run * 3 * t_seq))))
    grid_starts = np.linspace(t_seq, max(t_seq + 1, n_tok - 4 * t_seq - 2), max(1, n_grid_chains * b_run), dtype=np.int64)
    grid_chains = grid_starts.reshape(max(1, n_grid_chains), b_run)
    grid_raw_mb = grid_chains.size * 2 * t_seq * raw_bytes_per_tok / 1e6
    print(
        f"[eval] Deterministic Streaming-Warm Grid: {grid_chains.shape[0]} chains x 2 scored win (+1 warm) x {b_run}x{t_seq} "
        f"= {grid_raw_mb:.2f} raw MB spanning 0%..100%!",
        flush=True,
    )

    def eval_exact_full(params_e, cfg_e: SolomonV9Config, label: str) -> float:
        """Exact 100.00% contiguous multi-stream corpus pass over ALL N_tok tokens."""
        S_ev = min(int(args.eval_streams), max(1, (n_tok - 2) // (2 * t_seq)))
        mod_e = SolomonV9ApexModel(cfg_e)
        n_total_win = (n_tok - 1) // t_seq
        win_per_s = n_total_win // S_ev
        if args.eval_max_win > 0:
            win_per_s = min(win_per_s, int(args.eval_max_win))
        usable_toks = S_ev * win_per_s * t_seq

        @jax.jit
        def step_ev(p, st, xw, yw, hfw):
            return mod_e.apply({"params": p}, xw, hfw, st, yw, True)

        st_e = init_stream_state_v9(cfg_e, S_ev)
        starts_s = np.arange(S_ev, dtype=np.int64) * ((n_total_win // S_ev) * t_seq)
        t0 = time.time()
        tot_bpt_sum = 0.0
        for wi in range(win_per_s):
            pos_w = starts_s + wi * t_seq
            xw, yw, hfw = slice_single_window_host(tok_np, hf_np, pos_w, t_seq)
            ce_v, st_e = step_ev(params_e, st_e, jnp.asarray(xw), jnp.asarray(yw), jnp.asarray(hfw))
            tot_bpt_sum += float(ce_v)
            if (wi + 1) % max(1, win_per_s // 5) == 0 or (wi + 1 == win_per_s):
                cur_bpb = (tot_bpt_sum / (wi + 1)) / raw_bytes_per_tok
                print(
                    f"    [EXACT-{label} {100.0*(wi+1)/win_per_s:5.1f}%] "
                    f"bodies={cur_bpb*scale_mb:.3f} MB + sides={sides_mb:.3f} MB = {cur_bpb*scale_mb + sides_mb:.3f} MB "
                    f"({cur_bpb:.5f} raw_bpb | {time.time()-t0:.1f}s)",
                    flush=True,
                )
        final_bpb = (tot_bpt_sum / max(1, win_per_s)) / raw_bytes_per_tok
        print(
            f"  ==> [EXACT 100% {label}] ({usable_toks:,}/{n_tok:,} tok, {time.time()-t0:.1f}s) "
            f"bodies={final_bpb*scale_mb:.3f} MB + V21.3_sides={sides_mb:.3f} MB = {final_bpb*scale_mb + sides_mb:.3f} MB!",
            flush=True,
        )
        return final_bpb

    def run_stage(
        stage_name: str,
        mode: str,
        params_init: Any,
        cfg_s: SolomonV9Config,
        lr_init: float,
        max_cycles: int,
        cycle_frac: float,
        min_delta: float,
        patience_lr: int,
        patience_stop: int,
        ckpt_path: Path,
        rate_lambda: float = 0.0,
        q_lock_checksum: Optional[int] = None,
    ) -> Tuple[Any, float, Dict[str, Any]]:
        is_main = (mode == "MAIN")
        is_qat = (mode == "QAT")
        is_pol = (mode == "POLISH")
        use_kd_here = bool((teacher_mod is not None) and (teacher_params is not None) and (args.kd_alpha > 0.0) and (not is_pol))
        mod = SolomonV9ApexModel(cfg_s)

        cyc_steps = max(ks, int(math.ceil(full_epoch_steps * cycle_frac / ks)) * ks)
        if args.max_steps_per_cycle > 0:
            cyc_steps = max(ks, min(cyc_steps, int(args.max_steps_per_cycle) // ks * ks))
        n_super = max(1, cyc_steps // ks)
        cyc_raw_mb = cyc_steps * toks_per_step * raw_bytes_per_tok / 1e6

        tx = build_v9_optimizer(
            params_init,
            lr_adam=lr_init,
            muon_lr_mult=args.muon_lr_mult,
            wd_muon=(args.wd_muon if is_main else 0.0),
            wd_adam=(args.wd_adam if is_main else 0.0),
            wd_norm=(args.wd_norm if is_main else 0.0),
            use_muon=(is_main and (not args.no_muon)),
            scale_lr_mult=3.0,
            freeze_q=is_pol,
            clip_norm=1.0,
        )
        opt_state = tx.init(params_init)

        print(
            f"\n>>> [{stage_name}] mode={mode} | Params={count_params_v9(params_init):,} | "
            f"cyc={cyc_steps} st ({n_super}x{ks}, {cyc_raw_mb:.1f} raw MB) | lr={lr_init:.2e} | "
            f"lam={rate_lambda:.5f} | KD={use_kd_here} | pat={patience_lr}/{patience_stop}",
            flush=True,
        )

        @jax.jit
        def eval_chain_fn(p, xw0, hfw0, xw1, yw1, hfw1, xw2, yw2, hfw2):
            st0 = init_stream_state_v9(cfg_s, b_run)
            _, st1 = mod.apply({"params": p}, xw0, hfw0, st0, yw1, True)  # warm-only window
            ce1, st2 = mod.apply({"params": p}, xw1, hfw1, st1, yw1, True)
            ce2, _ = mod.apply({"params": p}, xw2, hfw2, st2, yw2, True)
            return 0.5 * (ce1 + ce2) / raw_bytes_per_tok

        def eval_grid_bpb(p) -> float:
            vals = []
            for ci in range(grid_chains.shape[0]):
                pos0 = grid_chains[ci]
                x0, _, h0 = slice_single_window_host(tok_np, hf_np, pos0 - t_seq, t_seq)
                x1, y1, h1 = slice_single_window_host(tok_np, hf_np, pos0, t_seq)
                x2, y2, h2 = slice_single_window_host(tok_np, hf_np, pos0 + t_seq, t_seq)
                vals.append(
                    float(
                        eval_chain_fn(
                            p,
                            jnp.asarray(x0), jnp.asarray(h0),
                            jnp.asarray(x1), jnp.asarray(y1), jnp.asarray(h1),
                            jnp.asarray(x2), jnp.asarray(y2), jnp.asarray(h2),
                        )
                    )
                )
            return float(np.mean(vals))

        @jax.jit
        def warm_lanes_fn(p, st, xw, hfw, rst):
            st = reset_stream_state_v9_where(st, rst)
            _, nst = mod.apply({"params": p}, xw, hfw, st, xw, True)
            return jax.lax.stop_gradient(nst)

        @jax.jit
        def warm_tea_fn(tp, ts, xw, hfw, rst):
            if not use_kd_here:
                return ts
            ts = reset_stream_state_v9_where(ts, rst)
            _, nts = teacher_mod.apply({"params": tp}, xw, hfw, ts, None, True, True)
            return jax.lax.stop_gradient(nts)

        @jax.jit
        def super_step_fn(p, ost, sst, tp, tst, xs, ys, hfs, rsts):
            def body(carry, inp):
                pp, oo, ss, ts = carry
                xw, yw, hfw, rw = inp
                ss = reset_stream_state_v9_where(ss, rw)
                t_lg = None
                if use_kd_here:
                    ts = reset_stream_state_v9_where(ts, rw)
                    t_lg, ts = teacher_mod.apply({"params": tp}, xw, hfw, ts, None, True, True)
                    t_lg = jax.lax.stop_gradient(t_lg)
                    ts = jax.lax.stop_gradient(ts)

                def loss_fn(prm):
                    ce_bpt, nst = mod.apply(
                        {"params": prm}, xw, hfw, ss, yw, True,
                        teacher_logits=t_lg,
                        kd_alpha=(args.kd_alpha if use_kd_here else 0.0),
                        kd_temp=args.kd_temp,
                    )
                    bpb = ce_bpt / raw_bytes_per_tok
                    rate = jnp.array(0.0, dtype=jnp.float32)
                    if is_qat and rate_lambda > 0.0:
                        rate = compute_discrete_laplace_rate_bpp_v9(
                            prm,
                            step_mult=cfg_s.w6_step_mult,
                            emb_step_mult=cfg_s.eff_emb_step_mult,
                            qmax=cfg_s.eff_w_qmax,
                            use_fwht=cfg_s.use_fwht,
                            fast_bf16=(dt_c == jnp.bfloat16),
                            weights_in_hadamard_basis=cfg_s.weights_in_hadamard_basis,
                        )
                        tot = bpb + rate_lambda * rate
                    else:
                        tot = bpb
                    return tot, (bpb, rate, jax.lax.stop_gradient(nst))

                (_, (bpb_v, rate_v, nst)), grads = jax.value_and_grad(loss_fn, has_aux=True)(pp)
                gn = optax.global_norm(grads)
                finite = jnp.isfinite(bpb_v) & jnp.isfinite(gn)
                updates, new_oo = tx.update(grads, oo, pp)
                new_pp = optax.apply_updates(pp, updates)
                pp_out = jax.tree_util.tree_map(lambda a, b: jnp.where(finite, a, b), new_pp, pp)
                oo_out = jax.tree_util.tree_map(lambda a, b: jnp.where(finite, a, b), new_oo, oo)
                return (pp_out, oo_out, nst, ts), (bpb_v, gn, rate_v, jnp.where(finite, 0, 1))

            (p_f, o_f, s_f, t_f), (bpbs, gns, rates, skips) = jax.lax.scan(
                body, (p, ost, sst, tst), (xs, ys, hfs, rsts)
            )
            return p_f, o_f, s_f, t_f, jnp.mean(bpbs), jnp.mean(gns), jnp.mean(rates), jnp.sum(skips)

        params = params_init
        best_params = params_init
        best_strict = float("inf")
        best_anchor = float("inf")
        best_audit: Dict[str, Any] = {}
        no_imp = 0
        no_imp_lr = 0
        cur_lr = float(lr_init)
        lr_min = max(1e-5, lr_init * 0.05)
        warmup_steps = min(200, max(20, cyc_steps // 10))
        global_step = 0
        cyc = 0

        if is_pol:
            b0 = eval_grid_bpb(params)
            au0 = audit_v9_archive_2stream(params, cfg_s, merge_table_bytes)
            hp0 = b0 * scale_mb + sides_mb + 2.0 * au0["two_stream_archive_mb"] + BINARY_OVERHEAD_MB
            best_strict = hp0 / scale_mb
            best_anchor = best_strict
            best_audit = au0
            save_params_ckpt(ckpt_path, params, meta={
                "tag": tag, "preset": args.preset, "mode": mode, "cycle": 0, "stream_bpb": round(b0, 6),
                "weights_in_hadamard_basis": bool(cfg_s.weights_in_hadamard_basis),
                "freeze_q": True, "q_checksum": hex(q_lock_checksum or 0),
                "sides_mb": round(sides_mb, 4), "audit": au0,
            })
            mirror_to_drive(ckpt_path, drive_dir)
            print(
                f"    [POLISH STEP-0 SNAP PARITY] bodies={b0*scale_mb:.2f} + sides={sides_mb:.2f} = {b0*scale_mb+sides_mb:.2f} MB | "
                f"W_2str={au0['two_stream_archive_mb']:.3f} MB ({au0['two_stream_bpp']:.3f} bpp) | "
                f"ALL-IN HP~{hp0:.2f} MB | q_cksum={hex(q_lock_checksum or 0)} [SAVED STEP-0]",
                flush=True,
            )

        lane_stride = max(1, (n_tok - 2 * t_seq - 4) // b_run)
        pos_lanes = np.asarray([t_seq + b * lane_stride for b in range(b_run)], dtype=np.int64)
        st_train = init_stream_state_v9(cfg_s, b_run)
        tea_train = init_stream_state_v9(teacher_cfg, b_run) if use_kd_here else None
        xw_init, _, hfw_init = slice_single_window_host(tok_np, hf_np, pos_lanes - t_seq, t_seq)
        z_rst = jnp.zeros((b_run,), dtype=bool)
        st_train = warm_lanes_fn(params, st_train, jnp.asarray(xw_init), jnp.asarray(hfw_init), z_rst)
        if use_kd_here:
            tea_train = warm_tea_fn(teacher_params, tea_train, jnp.asarray(xw_init), jnp.asarray(hfw_init), z_rst)

        with ThreadPoolExecutor(max_workers=1) as pool:
            while max_cycles <= 0 or cyc < max_cycles:
                cyc += 1
                t_c0 = time.time()
                t_steady = None
                st_steady = 0

                fut = pool.submit(slice_super_batch_host, tok_np, hf_np, pos_lanes, ks, t_seq)
                for si in range(n_super):
                    xs_h, ys_h, hfs_h, rst_h, pos_lanes = fut.result()
                    if si + 1 < n_super:
                        fut = pool.submit(slice_super_batch_host, tok_np, hf_np, pos_lanes, ks, t_seq)

                    eff_lr = cur_lr * min(1.0, float(global_step + ks) / float(max(1, warmup_steps)))
                    opt_state.hyperparams["lr_adam"] = jnp.asarray(eff_lr, dtype=jnp.float32)

                    params, opt_state, st_train, tea_train, b_v, g_v, r_v, sk_v = super_step_fn(
                        params, opt_state, st_train, teacher_params, tea_train,
                        jnp.asarray(xs_h), jnp.asarray(ys_h), jnp.asarray(hfs_h), jnp.asarray(rst_h),
                    )
                    global_step += ks
                    if si == 0 and cyc == 1:
                        jax.block_until_ready(b_v)
                        print(
                            f"    [cyc 1 st {ks:4d}/{cyc_steps}] XLA compiled+{ks} st in {time.time()-t_c0:.1f}s | "
                            f"batch={float(b_v):.4f} ({float(b_v)*scale_mb+sides_mb:.2f}M w/sides) | "
                            f"gn={float(g_v):.2f} | rate={float(r_v):.2f} | skip={int(sk_v)}",
                            flush=True,
                        )
                        t_steady = time.time()
                        st_steady = ks
                    elif si == 0:
                        t_steady = time.time()
                        st_steady = 0
                    if (si + 1) % max(1, n_super // 4) == 0 or (si + 1 == n_super):
                        if si + 1 < n_super and t_steady is not None:
                            dt_st = max(1e-3, time.time() - t_steady)
                            mraw_s = ((si + 1) * ks - st_steady) * toks_per_step * raw_bytes_per_tok / 1e6 / dt_st
                            print(
                                f"    [cyc {cyc:2d} st {(si+1)*ks:4d}/{cyc_steps}] batch={float(b_v):.4f} "
                                f"({float(b_v)*scale_mb+sides_mb:.2f}M) | gn={float(g_v):.2f} | "
                                f"rate={float(r_v):.2f} | lr={eff_lr:.2e} | {mraw_s:.2f} MrawB/s",
                                flush=True,
                            )

                if is_pol and q_lock_checksum is not None:
                    ck_now = compute_frozen_q_checksum_v9(params)
                    assert ck_now == q_lock_checksum, f"FATAL: Frozen-q drifted! {hex(ck_now)} != {hex(q_lock_checksum)}"

                t_ev0 = time.time()
                val_bpb = eval_grid_bpb(params)
                dt_ev = time.time() - t_ev0
                dt_cyc = time.time() - t_c0
                mraw_cyc = cyc_steps * toks_per_step * raw_bytes_per_tok / 1e6 / max(0.1, dt_cyc)
                bod_mb = val_bpb * scale_mb
                pay_mb = bod_mb + sides_mb

                if is_qat or is_pol:
                    aud = audit_v9_archive_2stream(params, cfg_s, merge_table_bytes)
                    hp_est = pay_mb + 2.0 * aud["two_stream_archive_mb"] + BINARY_OVERHEAD_MB
                    ltcb_est = pay_mb + aud["two_stream_archive_mb"] + BINARY_OVERHEAD_MB
                    metric = hp_est / scale_mb
                    extra = (
                        f" | W_2str={aud['two_stream_archive_mb']:.3f}MB ({aud['two_stream_bpp']:.2f}bpp, "
                        f"{aud['zero_sparsity_pct']:.1f}%z) | ALL-IN HP~{hp_est:.2f} LTCB~{ltcb_est:.2f}"
                    )
                else:
                    aud = {}
                    metric = val_bpb
                    extra = f" | BF16_Pay(bod+sides)={pay_mb:.2f} MB"

                saved_tag = ""
                if metric < best_strict:
                    best_strict = metric
                    best_params = jax.tree_util.tree_map(lambda x: x, params)
                    best_audit = aud
                    meta = {
                        "tag": tag, "preset": args.preset, "mode": mode, "cycle": cyc,
                        "stream_bpb": round(val_bpb, 6), "bodies_mb": round(bod_mb, 3),
                        "sides_mb": round(sides_mb, 4),
                        "weights_in_hadamard_basis": bool(cfg_s.weights_in_hadamard_basis),
                        "freeze_q": bool(cfg_s.freeze_q), "audit": aud,
                    }
                    save_params_ckpt(ckpt_path, best_params, meta=meta)
                    mirror_to_drive(ckpt_path, drive_dir)
                    saved_tag = " [SAVED BEST]"

                if metric <= best_anchor - min_delta:
                    best_anchor = metric
                    no_imp = 0
                    no_imp_lr = 0
                    status_s = "IMPROVED (>=thr)"
                else:
                    no_imp += 1
                    no_imp_lr += 1
                    status_s = f"plateau ({no_imp}/{patience_stop})"

                print(
                    f"  * [CYC {cyc:2d} DONE in {int(dt_cyc)//60}m{int(dt_cyc)%60:02d}s | ev {dt_ev:.1f}s] "
                    f"bod={bod_mb:.2f}M ({val_bpb:.5f}){extra} | lr={cur_lr:.2e} | "
                    f"{mraw_cyc:.2f} MrawB/s | {status_s}{saved_tag}",
                    flush=True,
                )

                if no_imp >= patience_stop:
                    print(f"  [EARLY STOP] {stage_name} converged cleanly at cycle {cyc}!", flush=True)
                    break
                if no_imp_lr >= patience_lr:
                    new_lr = max(lr_min, cur_lr * 0.5)
                    if new_lr < cur_lr:
                        print(f"  [LR HALVE] {cur_lr:.2e} -> {new_lr:.2e}", flush=True)
                        cur_lr = new_lr
                    no_imp_lr = 0

        return best_params, best_strict, best_audit

    # =========================================================================
    # EXECUTE REQUESTED STAGES: MAIN -> QAT -> POLISH -> EXACT FULL AUDIT
    # =========================================================================
    ckpt_main = out_dir / f"solomon_v9_{tag}_main_best.npz"
    ckpt_qat = out_dir / f"solomon_v9_{tag}_qat_best.npz"
    ckpt_pol = out_dir / f"solomon_v9_{tag}_polish_best.npz"

    cfg_main = _mk_cfg("MAIN")
    cfg_qat = _mk_cfg("QAT")
    cfg_pol = _mk_cfg("POLISH")

    dummy_x = jnp.zeros((1, t_seq), dtype=jnp.int32)
    dummy_hf = jnp.zeros((1, t_seq, 8), dtype=jnp.uint16)

    params_cur = None
    cur_mode = "MAIN"

    if args.resume_ckpt:
        rp = Path(args.resume_ckpt)
        rm = rp.with_suffix(".meta.json")
        r_meta = json.loads(rm.read_text()) if rm.exists() else {}
        r_mode = str(r_meta.get("mode", "POLISH" if "polish" in rp.name else ("QAT" if "qat" in rp.name else "MAIN")))
        tmpl_cfg = cfg_pol if r_mode == "POLISH" else (cfg_qat if r_mode == "QAT" else cfg_main)
        tmpl = SolomonV9ApexModel(tmpl_cfg).init(jax.random.PRNGKey(0), dummy_x, dummy_hf)["params"]
        params_cur = load_params_ckpt(rp, tmpl)
        cur_mode = r_mode
        print(f"[resume] Loaded {count_params_v9(params_cur):,} params (mode={cur_mode}) from {rp}", flush=True)

    if args.only in ("ALL", "MAIN"):
        if params_cur is None:
            params_cur = SolomonV9ApexModel(cfg_main).init(jax.random.PRNGKey(0), dummy_x, dummy_hf)["params"]
        params_cur, _, _ = run_stage(
            f"S2_MAIN ({tag})", "MAIN", params_cur, cfg_main,
            lr_init=args.lr_main, max_cycles=args.main_max_epochs, cycle_frac=1.0,
            min_delta=args.min_delta_main, patience_lr=args.lr_patience, patience_stop=args.stop_patience,
            ckpt_path=ckpt_main,
        )
        cur_mode = "MAIN"
        eval_exact_full(params_cur, cfg_main, "BF16_MAIN")

    if args.only in ("ALL", "QAT", "QAT_POLISH"):
        assert params_cur is not None, "Need MAIN checkpoint (via --resume-ckpt or --only ALL) to run QAT!"
        if cur_mode == "MAIN":
            t_r = time.time()
            params_had = transform_params_hadamard_v9(params_cur)
            print(f"    [basis] Pre-rotated FWHT-enabled 2D matrices into clean 64x64 Hadamard basis in {time.time()-t_r:.2f}s!", flush=True)
            tmpl_qat = SolomonV9ApexModel(cfg_qat).init(jax.random.PRNGKey(0), dummy_x, dummy_hf)["params"]

            def _merge(t_node, s_node):
                if isinstance(t_node, Mapping) and isinstance(s_node, Mapping):
                    return {k: (_merge(tv, s_node[k]) if k in s_node else tv) for k, tv in t_node.items()}
                return s_node

            params_cur = _merge(tmpl_qat, params_had)
        n_q = sum(int(x.size) for kp, x in jax.tree_util.tree_flatten_with_path(params_cur)[0] if is_quant_matrix_v9(kp, x))
        lam_eff = (2.0 * float(n_q) / float(raw_bytes_total)) if args.rate_lambda < 0.0 else args.rate_lambda
        params_cur, _, aud_qat = run_stage(
            f"S2_QAT ({tag})", "QAT", params_cur, cfg_qat,
            lr_init=args.lr_qat, max_cycles=args.qat_max_epochs, cycle_frac=args.qat_epoch_frac,
            min_delta=args.min_delta_qat, patience_lr=args.lr_patience, patience_stop=args.stop_patience,
            ckpt_path=ckpt_qat, rate_lambda=lam_eff,
        )
        cur_mode = "QAT"

    if args.only in ("ALL", "POLISH", "QAT_POLISH"):
        assert params_cur is not None, "Need QAT checkpoint (via --resume-ckpt or --only ALL) to run POLISH!"
        if cur_mode != "POLISH":
            params_cur, q_cksum = snap_to_frozen_q_v9(params_cur, cfg_qat)
            print(f"    [freeze-q] Snapped & permanently locked ALL discrete integer weights q_int (checksum={hex(q_cksum)})!", flush=True)
        else:
            q_cksum = compute_frozen_q_checksum_v9(params_cur)
        params_cur, _, aud_pol = run_stage(
            f"S3_POLISH ({tag})", "POLISH", params_cur, cfg_pol,
            lr_init=args.lr_polish, max_cycles=args.polish_max_cycles, cycle_frac=args.qat_epoch_frac,
            min_delta=0.0004, patience_lr=2, patience_stop=3,
            ckpt_path=ckpt_pol, rate_lambda=0.0, q_lock_checksum=q_cksum,
        )
        cur_mode = "POLISH"

    if args.only in ("ALL", "QAT", "POLISH", "QAT_POLISH", "EVAL"):
        assert params_cur is not None, "Pass --resume-ckpt for --only EVAL!"
        eval_cfg = cfg_pol if cur_mode == "POLISH" else (cfg_qat if cur_mode == "QAT" else cfg_main)
        raw_bpb = eval_exact_full(params_cur, eval_cfg, cur_mode)
        bod_mb = raw_bpb * scale_mb
        pay_mb = bod_mb + sides_mb
        if cur_mode in ("QAT", "POLISH"):
            aud = audit_v9_archive_2stream(params_cur, eval_cfg, merge_table_bytes)
            w_h0 = aud["h0_archive_mb"]
            w_2s = aud["two_stream_archive_mb"]
            print("\n" + "=" * 116, flush=True)
            print(f"FINAL EXACT ALL-IN HUTTER PRIZE SCORECARD | SOLOMON-HYBRID v9 APEX ({tag} | {cur_mode})", flush=True)
            print(f"  Neural Bodies Payload (100% exact) : {bod_mb:7.3f} MB ({raw_bpb:.5f} raw_bpb)", flush=True)
            print(f"  V21.3 Frozen Sides (dict + meta)   : {sides_mb:7.3f} MB (1x in archive9, ZERO hidden bytes!)", flush=True)
            print(f"  Total Compressed Payload           : {pay_mb:7.3f} MB", flush=True)
            print(f"  Weights (PerTensor H0 rANS)        : {w_h0:7.3f} MB ({aud['h0_bpp']:.3f} bpp, {aud['zero_sparsity_pct']:.1f}% zeros, max|q|={aud['max_abs_q']})", flush=True)
            print(f"  Weights (2-Stream + Lehmer)        : {w_2s:7.3f} MB ({aud['two_stream_bpp']:.3f} bpp | scales={aud['col_scale_kb']}KB, 1D={aud['unquant_kb']}KB, lehmer=-{aud['lehmer_credit_kb']}KB)", flush=True)
            print(f"  Binary Overhead (2x decompressor)  : {BINARY_OVERHEAD_MB:7.3f} MB", flush=True)
            print(f"  ==> S_LTCB (Pay + W_2s + bin)      : {pay_mb + w_2s + BINARY_OVERHEAD_MB:7.3f} MB", flush=True)
            print(f"  ==> S_HP   (Pay + 2*W_2s + bin)    : {pay_mb + 2.0*w_2s + BINARY_OVERHEAD_MB:7.3f} MB  [World #1 = 92.38 MB | Prev Best = 114.50 MB]", flush=True)
            print("=" * 116, flush=True)


if __name__ == "__main__":
    main()
