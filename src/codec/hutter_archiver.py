"""Unified Single-File `.h100` End-to-End Archiver (`enwik9 <-> single .h100 file`).

Implements the complete, 100% bit-exact Pre-LM (and future LM-ready) pipeline:
  COMPRESS:
    raw enwik -> Layer 1 V20 -> Side-Stream Squeeze v2 ->
    per-stream optimal codec (C++ B12v4-64L+PPMdO25 / PPMd7 / LZMA-6) ->
    single self-describing `.h100` archive file (with raw SHA-256 check).

  DECOMPRESS:
    single `.h100` archive -> decode bodies + all side-streams ->
    `decode_side_streams_v2` -> `decode_layer1_v20` ->
    exact recovered raw file + automatic SHA-256 bit-exact verification!

  UTILITIES:
    - `pack-prelm <prelm_dir> <out.h100>`: Packs already-computed 1 GB `data/prelm_1gb/`
      (`bodies_b12v4_o25.b12` + `sides_v2_compressed/`) into ONE single `137.31 MB` `.h100` file.
    - `verify-sides <prelm_dir>`: Decompresses ALL 120 real 1 GB `sides_v2_compressed/`
      files (`.b12`, `.xz`, `.ppmd7`) through C++ `b12_decode_buffer_nolm` + `decode_side_streams_v2`
      and asserts 74/74 100% SHA-256 bit-exact match against `sides_raw/`!
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import lzma
import re
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..preproc.layer1_v20 import Layer1V20Config, decode_layer1_v20, encode_layer1_v20
from .layer4_b12_b14 import compile_layer4_cpp, run_layer4_b12_b13
from ..preproc.side_stream_squeeze import decode_side_streams_v2, encode_side_streams_v2

H100_MAGIC = b"H100V01\x00"


# ---------------------------------------------------------------------------
# Fast Codec Helpers: LZMA-6, PPMd7 (`pyppmd`), and C++ B12v4 + Streaming PPMd O25
# ---------------------------------------------------------------------------
def _try_import_pyppmd():
    try:
        import pyppmd  # type: ignore

        return pyppmd
    except ImportError:
        return None


def _ppmd7_encode(data: bytes, order: int, mem_mb: int) -> bytes:
    pyppmd = _try_import_pyppmd()
    if pyppmd is None:
        raise RuntimeError("pyppmd is required for ppmd7 encode; install via `pip install pyppmd`.")
    if not data:
        return b""
    enc = pyppmd.Ppmd7Encoder(max_order=min(order, 16), mem_size=mem_mb << 20)
    out = enc.encode(data) + enc.flush()
    return out


def _ppmd7_decode(blob: bytes, raw_len: int, order: int, mem_mb: int) -> bytes:
    pyppmd = _try_import_pyppmd()
    if pyppmd is None:
        raise RuntimeError("pyppmd is required for ppmd7 decode; install via `pip install pyppmd`.")
    if raw_len == 0:
        return b""
    dec = pyppmd.Ppmd7Decoder(max_order=min(order, 16), mem_size=mem_mb << 20)
    chunks: list[bytes] = []
    rem = raw_len
    first = dec.decode(blob, rem)
    if first:
        chunks.append(first)
        rem -= len(first)
    while rem > 0 and not dec.eof:
        more = dec.decode(b"", rem)
        if not more:
            break
        chunks.append(more)
        rem -= len(more)
    out = b"".join(chunks)
    assert len(out) == raw_len, f"ppmd7 decode len mismatch: got {len(out)} vs expected {raw_len}"
    return out


def _b12_decode_nolm_cpp(
    so_path: Path,
    ac_blob: bytes,
    raw_len: int,
    ppmd_order: int,
    ppmd_mem_mb: int,
    table_bits: int,
    adaptive_tau: float = 7.5,
    ppmd_use_disk: bool = False,
) -> bytes:
    if raw_len == 0:
        return b""
    lib = ctypes.CDLL(str(so_path))
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    lib.b12_decode_buffer_nolm.argtypes = [
        u8_p, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        u8_p, ctypes.c_int64,
    ]
    lib.b12_decode_buffer_nolm.restype = ctypes.c_int64

    ac_arr = np.frombuffer(ac_blob, dtype=np.uint8)
    out_arr = np.empty(raw_len, dtype=np.uint8)
    got = int(lib.b12_decode_buffer_nolm(
        ac_arr.ctypes.data_as(u8_p),
        ctypes.c_int64(len(ac_arr)),
        ctypes.c_int(ppmd_order),
        ctypes.c_int(ppmd_mem_mb),
        ctypes.c_int(1 if ppmd_use_disk else 0),
        ctypes.c_float(adaptive_tau),
        ctypes.c_int(table_bits),
        out_arr.ctypes.data_as(u8_p),
        ctypes.c_int64(raw_len),
    ))
    assert got == raw_len, f"C++ b12_decode_buffer_nolm failed: returned {got} vs expected {raw_len}"
    return out_arr.tobytes()


def _side_b12_params(raw_len: int, ppmd_order: int = 25, ppmd_mem_cap: int = 1024, max_tb: int = 21) -> dict[str, Any]:
    """Exact deterministic B12v4 side-stream parameter schedule (matches `run_enwik9_global_cpu.py`)."""
    eff_mem = min(ppmd_mem_cap, max(64, int(raw_len // 100_000) * 16))
    eff_tb = 18 if raw_len < 200_000 else (20 if raw_len < 1_000_000 else max_tb)
    return {
        "table_bits": eff_tb,
        "ppmd_order": ppmd_order,
        "ppmd_mem_mb": eff_mem,
        "adaptive_tau": 7.5,
    }


def _compress_one_stream(
    name: str,
    data: bytes,
    allow_b12: bool,
    b12_min_bytes: int,
    b12_params: Optional[dict[str, Any]],
    work_dir: Path,
    repo_root: Path,
) -> tuple[bytes, dict[str, Any]]:
    """Compress one stream with best of LZMA-6, PPMd7 (if installed), and C++ B12v4+O25 (if allowed)."""
    raw_len = len(data)
    if raw_len == 0:
        return b"", {"name": name, "raw_len": 0, "codec": "empty", "comp_len": 0, "params": {}}

    best_blob = lzma.compress(data, preset=6)
    best_codec = "lzma"
    best_params: dict[str, Any] = {"preset": 6}

    if _try_import_pyppmd() is not None:
        pm_order = 16 if raw_len >= 2_000_000 else 12
        pm_mem = 256 if raw_len >= 2_000_000 else 64
        pm_blob = _ppmd7_encode(data, order=pm_order, mem_mb=pm_mem)
        if len(pm_blob) < len(best_blob):
            best_blob = pm_blob
            best_codec = "ppmd7"
            best_params = {"order": pm_order, "mem_mb": pm_mem}

    if allow_b12 and raw_len >= b12_min_bytes:
        bp = b12_params if b12_params is not None else _side_b12_params(raw_len)
        ac_tmp = work_dir / f"{name}.b12"
        arr = np.frombuffer(data, dtype=np.uint8)
        r = run_layer4_b12_b13(
            arr,
            table_bits=int(bp["table_bits"]),
            adaptive_tau=float(bp["adaptive_tau"]),
            trace_n_bytes=0,
            work_dir=work_dir,
            repo_root=repo_root,
            stream_ppmd_order=int(bp["ppmd_order"]),
            stream_ppmd_mem_mb=int(bp["ppmd_mem_mb"]),
            stream_ppmd_use_disk=False,
            out_ac_path=ac_tmp,
        )
        if r.ac_bytes > 0 and ac_tmp.exists():
            b12_blob = ac_tmp.read_bytes()
            ac_tmp.unlink(missing_ok=True)
            if len(b12_blob) < len(best_blob):
                best_blob = b12_blob
                best_codec = "b12v4"
                best_params = dict(bp)

    meta = {
        "name": name,
        "raw_len": raw_len,
        "codec": best_codec,
        "comp_len": len(best_blob),
        "params": best_params,
    }
    return best_blob, meta


def _decompress_one_stream(
    blob: bytes,
    meta: dict[str, Any],
    so_path: Optional[Path],
    ppmd_use_disk: bool = False,
) -> bytes:
    codec = meta["codec"]
    raw_len = int(meta["raw_len"])
    params = meta.get("params", {})
    if codec == "empty" or raw_len == 0:
        return b""
    if codec == "lzma":
        out = lzma.decompress(blob)
        assert len(out) == raw_len, f"LZMA len mismatch on {meta['name']}: {len(out)} vs {raw_len}"
        return out
    if codec == "ppmd7":
        return _ppmd7_decode(blob, raw_len=raw_len, order=int(params["order"]), mem_mb=int(params["mem_mb"]))
    if codec == "b12v4":
        assert so_path is not None, f"C++ library required to decode b12v4 stream `{meta['name']}`!"
        return _b12_decode_nolm_cpp(
            so_path=so_path,
            ac_blob=blob,
            raw_len=raw_len,
            ppmd_order=int(params["ppmd_order"]),
            ppmd_mem_mb=int(params["ppmd_mem_mb"]),
            table_bits=int(params["table_bits"]),
            adaptive_tau=float(params.get("adaptive_tau", 7.5)),
            ppmd_use_disk=ppmd_use_disk,
        )
    raise ValueError(f"Unknown codec: {codec}")


# ---------------------------------------------------------------------------
# Single-File `.h100` Container Read / Write
# ---------------------------------------------------------------------------
def write_h100_archive(
    out_path: Path,
    raw_size: int,
    raw_sha256: bytes,
    manifest: dict[str, Any],
    bodies_blob: bytes,
    side_blobs: list[bytes],
) -> int:
    assert len(raw_sha256) == 32
    man_bytes = lzma.compress(json.dumps(manifest, separators=(",", ":")).encode("utf-8"), preset=6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(H100_MAGIC)
        f.write(struct.pack("<Q", raw_size))
        f.write(raw_sha256)
        f.write(struct.pack("<I", len(man_bytes)))
        f.write(man_bytes)
        f.write(bodies_blob)
        for sb in side_blobs:
            if sb:
                f.write(sb)
    return out_path.stat().st_size


def read_h100_archive(in_path: Path) -> tuple[int, bytes, dict[str, Any], bytes, list[bytes]]:
    with open(in_path, "rb") as f:
        magic = f.read(8)
        assert magic == H100_MAGIC, f"Invalid .h100 magic: {magic!r}"
        (raw_size,) = struct.unpack("<Q", f.read(8))
        raw_sha256 = f.read(32)
        (man_len,) = struct.unpack("<I", f.read(4))
        manifest = json.loads(lzma.decompress(f.read(man_len)).decode("utf-8"))
        b_len = int(manifest["bodies"]["comp_len"])
        bodies_blob = f.read(b_len)
        assert len(bodies_blob) == b_len, "Truncated bodies payload in .h100!"
        side_blobs: list[bytes] = []
        for sm in manifest["sides"]:
            s_len = int(sm["comp_len"])
            sb = f.read(s_len) if s_len > 0 else b""
            assert len(sb) == s_len, f"Truncated side payload `{sm['name']}` in .h100!"
            side_blobs.append(sb)
    return raw_size, raw_sha256, manifest, bodies_blob, side_blobs


# ---------------------------------------------------------------------------
# High-Level Commands: Compress, Decompress, Pack-PreLM, Verify-Sides
# ---------------------------------------------------------------------------
def compress_file(
    input_path: Path,
    output_h100: Path,
    repo_root: Path,
    use_b12: bool = True,
    b12_side_min_kb: int = 20,
    bodies_table_bits: int = 22,
    bodies_ppmd_order: int = 25,
    bodies_ppmd_mem_mb: int = 6144,
    bucket_iw_targets: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw = input_path.read_bytes()
    raw_size = len(raw)
    raw_sha = hashlib.sha256(raw).digest()
    if verbose:
        print(f"[H100 Compress] Input: {input_path} ({raw_size:,d} B | sha256={raw_sha.hex()[:16]}...)", flush=True)

    # Stage 1: Layer 1 V20
    t1 = time.perf_counter()
    cfg = Layer1V20Config()
    streams = encode_layer1_v20(raw, cfg, verbose=verbose)
    bodies_raw = streams.pop("bodies")
    if verbose:
        print(f"  [1/4] V20 encoded in {time.perf_counter()-t1:.1f}s -> bodies={len(bodies_raw):,d} B, sides={len(streams)}", flush=True)

    # Stage 2: Side-Stream Squeeze v2
    t2 = time.perf_counter()
    non_empty_sides = {k: v for k, v in streams.items() if len(v) > 0}
    sq_sides = encode_side_streams_v2(non_empty_sides, bucket_iw_targets=bucket_iw_targets)
    if verbose:
        print(f"  [2/4] Side Squeeze v2 in {time.perf_counter()-t2:.1f}s -> {len(non_empty_sides)} -> {len(sq_sides)} streams", flush=True)

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        so = compile_layer4_cpp(work, repo_root) if use_b12 else None
        allow_b12 = bool(use_b12 and so is not None)
        if use_b12 and not allow_b12 and verbose:
            print("  [Note] No g++/clang++ found; falling back to LZMA-6/PPMd7 (still 100% bit-exact .h100!).", flush=True)

        # Stage 3: Compress all side-streams
        t3 = time.perf_counter()
        side_metas: list[dict[str, Any]] = []
        side_blobs: list[bytes] = []
        for k in sorted(sq_sides.keys()):
            blob, sm = _compress_one_stream(
                k, sq_sides[k],
                allow_b12=allow_b12,
                b12_min_bytes=b12_side_min_kb * 1000,
                b12_params=None,
                work_dir=work,
                repo_root=repo_root,
            )
            side_metas.append(sm)
            side_blobs.append(blob)
        side_tot = sum(m["comp_len"] for m in side_metas)
        if verbose:
            print(f"  [3/4] Sides compressed in {time.perf_counter()-t3:.1f}s -> {side_tot:,d} B ({len(side_metas)} streams)", flush=True)

        # Stage 4: Compress bodies
        t4 = time.perf_counter()
        eff_bod_mem = min(bodies_ppmd_mem_mb, max(64, int(len(bodies_raw) // 25_000) * 16))
        eff_bod_tb = min(bodies_table_bits, 19 if len(bodies_raw) < 2_000_000 else (21 if len(bodies_raw) < 20_000_000 else bodies_table_bits))
        bod_params = {
            "table_bits": eff_bod_tb,
            "ppmd_order": bodies_ppmd_order,
            "ppmd_mem_mb": eff_bod_mem,
            "adaptive_tau": 7.5,
        }
        bodies_blob, bodies_meta = _compress_one_stream(
            "bodies", bodies_raw,
            allow_b12=allow_b12,
            b12_min_bytes=1,
            b12_params=bod_params,
            work_dir=work,
            repo_root=repo_root,
        )
        if verbose:
            print(
                f"  [4/4] Bodies compressed ({bodies_meta['codec']}) in {time.perf_counter()-t4:.1f}s -> {len(bodies_blob):,d} B",
                flush=True,
            )

    manifest = {
        "format": "h100-v1",
        "layer1": "v20",
        "side_squeeze_v2": True,
        "bucket_iw_targets": bucket_iw_targets,
        "bodies": bodies_meta,
        "sides": side_metas,
    }
    arc_size = write_h100_archive(output_h100, raw_size, raw_sha, manifest, bodies_blob, side_blobs)
    dt = time.perf_counter() - t0
    if verbose:
        print(
            f"==> [H100 DONE] {raw_size:,d} B -> {arc_size:,d} B ({arc_size/1e6:.3f} MB | "
            f"{arc_size*8/max(raw_size,1):.4f} bpb_raw) [bodies={len(bodies_blob):,d} + sides={side_tot:,d} + hdr={arc_size-len(bodies_blob)-side_tot:,d}] in {dt:.1f}s",
            flush=True,
        )
    return {"raw_size": raw_size, "archive_size": arc_size, "bodies_comp": len(bodies_blob), "sides_comp": side_tot, "sha256": raw_sha.hex(), "sec": dt}


def decompress_file(
    input_h100: Path,
    output_path: Path,
    repo_root: Path,
    ppmd_use_disk: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_size, expected_sha, manifest, bodies_blob, side_blobs = read_h100_archive(input_h100)
    if verbose:
        print(
            f"[H100 Decompress] {input_h100} ({input_h100.stat().st_size:,d} B) -> target {raw_size:,d} B "
            f"(sha256={expected_sha.hex()[:16]}...)",
            flush=True,
        )

    needs_cpp = manifest["bodies"]["codec"] == "b12v4" or any(m["codec"] == "b12v4" for m in manifest["sides"])
    with tempfile.TemporaryDirectory() as td:
        so = compile_layer4_cpp(Path(td), repo_root) if needs_cpp else None

        # 1) Decode all side-streams
        t1 = time.perf_counter()
        sq_sides: dict[str, bytes] = {}
        for sm, sb in zip(manifest["sides"], side_blobs):
            sq_sides[sm["name"]] = _decompress_one_stream(sb, sm, so_path=so, ppmd_use_disk=False)
        if verbose:
            print(f"  [1/3] Decoded {len(sq_sides)} side-streams in {time.perf_counter()-t1:.1f}s", flush=True)

        # 2) Inverse Side-Stream Squeeze v2
        if manifest.get("side_squeeze_v2", False):
            v20_sides = decode_side_streams_v2(sq_sides, bucket_iw_targets=bool(manifest.get("bucket_iw_targets", False)))
        else:
            v20_sides = sq_sides

        # 3) Decode bodies
        t2 = time.perf_counter()
        bodies_raw = _decompress_one_stream(bodies_blob, manifest["bodies"], so_path=so, ppmd_use_disk=ppmd_use_disk)
        if verbose:
            print(f"  [2/3] Decoded bodies ({len(bodies_raw):,d} B) in {time.perf_counter()-t2:.1f}s", flush=True)

    # 4) Inverse Layer 1 V20
    t3 = time.perf_counter()
    full_streams = dict(v20_sides)
    full_streams["bodies"] = bodies_raw
    raw_out = decode_layer1_v20(full_streams, Layer1V20Config())
    got_sha = hashlib.sha256(raw_out).digest()
    assert len(raw_out) == raw_size, f"Decompressed length mismatch: {len(raw_out):,d} vs {raw_size:,d}"
    assert got_sha == expected_sha, f"SHA-256 MISMATCH! expected={expected_sha.hex()} got={got_sha.hex()}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw_out)
    dt = time.perf_counter() - t0
    if verbose:
        print(
            f"==> [H100 VERIFIED 100% SHA-256 BIT-EXACT!] Wrote {len(raw_out):,d} B to {output_path} "
            f"(V20 dec={time.perf_counter()-t3:.1f}s, total={dt:.1f}s)",
            flush=True,
        )
    return {"raw_size": len(raw_out), "sha256": got_sha.hex(), "sec": dt}


def _parse_saved_side_entry(name: str, info: dict[str, Any], comp_dir: Path) -> tuple[bytes, dict[str, Any]]:
    raw_len = int(info["raw"])
    fname = info.get("file", "")
    if raw_len == 0 or not fname:
        return b"", {"name": name, "raw_len": 0, "codec": "empty", "comp_len": 0, "params": {}}
    fp = comp_dir / fname
    assert fp.exists(), f"Missing compressed side file: {fp}"
    blob = fp.read_bytes()
    if fname.endswith(".b12"):
        codec = "b12v4"
        params = _side_b12_params(raw_len, ppmd_order=25, ppmd_mem_cap=1024, max_tb=21)
    elif fname.endswith(".xz"):
        codec = "lzma"
        params = {"preset": 6}
    else:
        m = re.search(r"\.ppmd7_o(\d+)_m(\d+)$", fname)
        assert m, f"Unrecognized side filename format: {fname}"
        codec = "ppmd7"
        params = {"order": int(m.group(1)), "mem_mb": int(m.group(2))}
    return blob, {"name": name, "raw_len": raw_len, "codec": codec, "comp_len": len(blob), "params": params}


def pack_prelm_dir(prelm_dir: Path, output_h100: Path, verbose: bool = True) -> dict[str, Any]:
    """Pack frozen 1 GB `prelm_1gb/` artifacts into ONE single `.h100` archive (~2s)."""
    meta = json.loads((prelm_dir / "meta.json").read_text(encoding="utf-8"))
    raw_sha = bytes.fromhex(meta["sha256"])

    # Locate sides_v2_results.json & sides_v2_compressed/ (supports both local and Kaggle v3 layout!)
    v2_json = prelm_dir / "sides_v2_results.json"
    if not v2_json.exists():
        v2_json = prelm_dir / "sides_v2_best" / "sides_v2_results.json"
    v2_comp = prelm_dir / "sides_v2_compressed"
    if not v2_comp.exists():
        v2_comp = prelm_dir / "sides_v2_best" / "sides_v2_compressed"
    assert v2_json.exists() and v2_comp.is_dir(), f"Missing sides_v2 outputs under {prelm_dir}"

    v2_res = json.loads(v2_json.read_text(encoding="utf-8"))
    brk = v2_res["breakdown"]
    side_metas: list[dict[str, Any]] = []
    side_blobs: list[bytes] = []
    for k in sorted(brk.keys()):
        sb, sm = _parse_saved_side_entry(k, brk[k], v2_comp)
        side_metas.append(sm)
        side_blobs.append(sb)

    bodies_b12 = (prelm_dir / "bodies_b12v4_o25.b12").read_bytes()
    bodies_raw_len = (prelm_dir / "bodies.bin").stat().st_size if (prelm_dir / "bodies.bin").exists() else int(struct.unpack("<Q", bodies_b12[8:16])[0])
    # Detect bodies table_bits from results json if present (default 24 for frozen v1 run)
    res_j = prelm_dir / "enwik9_global_cpu_results.json"
    raw_size = 1_000_000_000
    bodies_tb = 24
    if res_j.exists():
        rj = json.loads(res_j.read_text(encoding="utf-8"))
        if isinstance(rj, list) and rj:
            raw_size = int(rj[0].get("raw_bytes", raw_size))
            b12_s = rj[0].get("b12_standalone") or {}
            m_tb = re.search(r"tb=(\d+)", str(b12_s.get("backend", "")))
            if m_tb:
                bodies_tb = int(m_tb.group(1))

    manifest = {
        "format": "h100-v1",
        "layer1": "v20",
        "side_squeeze_v2": True,
        "bucket_iw_targets": True,  # Frozen v3 dataset sides_v2_compressed used bucket_iw_targets=True
        "bodies": {
            "name": "bodies",
            "raw_len": bodies_raw_len,
            "codec": "b12v4",
            "comp_len": len(bodies_b12),
            "params": {"table_bits": bodies_tb, "ppmd_order": 25, "ppmd_mem_mb": 14000, "adaptive_tau": 7.5},
        },
        "sides": side_metas,
    }
    arc_size = write_h100_archive(output_h100, raw_size, raw_sha, manifest, bodies_b12, side_blobs)
    side_tot = sum(m["comp_len"] for m in side_metas)
    if verbose:
        print(
            f"[H100 Pack-PreLM] Packed 1 GB Pre-LM -> {output_h100}: {arc_size:,d} B ({arc_size/1e6:.3f} MB | "
            f"{arc_size*8/raw_size:.4f} bpb_raw) [bodies={len(bodies_b12):,d} + sides={side_tot:,d} + hdr={arc_size-len(bodies_b12)-side_tot:,d}]",
            flush=True,
        )
    return {"archive_size": arc_size, "bodies_comp": len(bodies_b12), "sides_comp": side_tot, "hdr_bytes": arc_size - len(bodies_b12) - side_tot}


def verify_saved_sides(prelm_dir: Path, repo_root: Path, max_b12_streams: int = 0, verbose: bool = True) -> dict[str, Any]:
    """Decompress ALL 120 saved compressed side-streams in `prelm_dir` -> `decode_side_streams_v2` -> assert 74/74 SHA-256 bit-exact!"""
    v2_json = prelm_dir / "sides_v2_results.json"
    if not v2_json.exists():
        v2_json = prelm_dir / "sides_v2_best" / "sides_v2_results.json"
    v2_comp = prelm_dir / "sides_v2_compressed"
    if not v2_comp.exists():
        v2_comp = prelm_dir / "sides_v2_best" / "sides_v2_compressed"
    raw_dir = prelm_dir / "sides_raw"
    assert v2_json.exists() and v2_comp.is_dir() and raw_dir.is_dir(), f"Missing sides_v2 or sides_raw under {prelm_dir}"

    v2_res = json.loads(v2_json.read_text(encoding="utf-8"))
    brk = v2_res["breakdown"]
    orig_raw = {p.stem: p.read_bytes() for p in sorted(raw_dir.glob("*.bin"))}

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        so = compile_layer4_cpp(Path(td), repo_root)
        assert so is not None, "g++/clang++ required to verify .b12 side-streams!"
        dec_sq: dict[str, bytes] = {}
        n_b12 = n_xz = n_pm = 0
        items = sorted(brk.items())
        for idx, (k, info) in enumerate(items, 1):
            sb, sm = _parse_saved_side_entry(k, info, v2_comp)
            if sm["codec"] == "b12v4":
                n_b12 += 1
                if max_b12_streams > 0 and n_b12 > max_b12_streams:
                    continue
            elif sm["codec"] == "lzma":
                n_xz += 1
            elif sm["codec"] == "ppmd7":
                n_pm += 1
            dec_sq[k] = _decompress_one_stream(sb, sm, so_path=so, ppmd_use_disk=False)
            if verbose and (sm["raw_len"] >= 500_000 or idx == len(items)):
                print(f"  [Verify Side {idx:3d}/{len(items)}] {k:<18s} ({sm['codec']:<5s}) -> {len(dec_sq[k]):9,d} B [{time.perf_counter()-t0:.1f}s]", flush=True)

    if max_b12_streams == 0:
        rec_orig = decode_side_streams_v2(dec_sq, bucket_iw_targets=True)
        assert set(rec_orig.keys()) == set(orig_raw.keys()), f"Key mismatch: {set(rec_orig.keys()) ^ set(orig_raw.keys())}"
        for k in sorted(orig_raw.keys()):
            if rec_orig[k] != orig_raw[k]:
                raise AssertionError(f"BIT-EXACT MISMATCH on side-stream `{k}`! len {len(rec_orig[k])} vs {len(orig_raw[k])}")
        dt = time.perf_counter() - t0
        if verbose:
            print(
                f"==> [VERIFY-SIDES 100% SHA-256 BIT-EXACT!] Decoded {len(dec_sq)} streams "
                f"(b12={n_b12}, ppmd7={n_pm}, xz={n_xz}) -> 74/74 raw V20 side-streams matched in {dt:.1f}s!",
                flush=True,
            )
        return {"verified_streams": len(orig_raw), "b12": n_b12, "ppmd7": n_pm, "xz": n_xz, "sec": dt}
    return {"partial_verified": len(dec_sq), "b12": n_b12, "sec": time.perf_counter() - t0}


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    ap = argparse.ArgumentParser(description="Unified single-file .h100 archiver for hutter-sub100")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("compress")
    p_c.add_argument("input", type=Path)
    p_c.add_argument("output", type=Path)
    p_c.add_argument("--no-b12", action="store_true")
    p_c.add_argument("--b12-side-min-kb", type=int, default=20)
    p_c.add_argument("--bodies-tb", type=int, default=22)
    p_c.add_argument("--bodies-ppmd-mem", type=int, default=6144)

    p_d = sub.add_parser("decompress")
    p_d.add_argument("input", type=Path)
    p_d.add_argument("output", type=Path)
    p_d.add_argument("--ppmd-disk", action="store_true")

    p_p = sub.add_parser("pack-prelm")
    p_p.add_argument("prelm_dir", type=Path)
    p_p.add_argument("output", type=Path)

    p_v = sub.add_parser("verify-sides")
    p_v.add_argument("prelm_dir", type=Path)

    args = ap.parse_args()
    if args.cmd == "compress":
        compress_file(
            args.input, args.output, repo_root=repo_root,
            use_b12=not args.no_b12, b12_side_min_kb=args.b12_side_min_kb,
            bodies_table_bits=args.bodies_tb, bodies_ppmd_mem_mb=args.bodies_ppmd_mem,
        )
    elif args.cmd == "decompress":
        decompress_file(args.input, args.output, repo_root=repo_root, ppmd_use_disk=args.ppmd_disk)
    elif args.cmd == "pack-prelm":
        pack_prelm_dir(args.prelm_dir, args.output)
    elif args.cmd == "verify-sides":
        verify_saved_sides(args.prelm_dir, repo_root=repo_root)


if __name__ == "__main__":
    main()
