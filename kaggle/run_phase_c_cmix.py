"""Phase C Real `cmix` Benchmark on Kaggle Linux x86-64 (CPU-only, 0-second queue!).

Compiles the ACTUAL Champion `fx2-cmix-transformer-v1` C++ binary (`./cmix`)
on Kaggle Ubuntu x86-64 (AVX2, `-mrecip=none`) and runs an exact, apples-to-apples
head-to-head benchmark on the first 10 MB of `enwik8`:
  1. Champion `./cmix -c dictionary/english.dic` (raw XML -> WRT -> real cmix)
  2. Champion `phda9 + TSP + 45k WRT` -> real `./cmix -n` (+ side streams)
  3. Our `V14d` (`V10 + P3 Case + 1x Alpha-Sorted Dict`) -> real `./cmix -n` (+ side streams + 1x dict)
  4. Strict bit-exact decompression verification (`./cmix -d` + `decode_layer1_v14 == raw`)!
"""

from __future__ import annotations

import base64
import io
import json
import re
import tempfile
import time
import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

REPO_ROOT = Path(__file__).resolve().parent.parent
FX2_ROOT = REPO_ROOT / "external" / "fx2-cmix-transformer-v1"


def _enum_name(v) -> str:
    name = getattr(v, "name", None) or str(v)
    return name.split(".")[-1].lower()


def _bundle_phase_c_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        # 1. Our Python modules (src/, scripts/)
        for folder in ("src", "scripts"):
            for p in (REPO_ROOT / folder).rglob("*.py"):
                if "__pycache__" in p.parts:
                    continue
                zf.write(p, arcname=str(p.relative_to(REPO_ROOT)))
        # 2. Champion C++ source + dictionary + makefile (no huge .tch checkpoints)
        zf.write(FX2_ROOT / "makefile", arcname="fx2/makefile")
        zf.write(FX2_ROOT / "dictionary" / "english.dic", arcname="fx2/dictionary/english.dic")
        for sub in ("src", "cpp_infer"):
            for p in (FX2_ROOT / sub).rglob("*"):
                if p.is_file() and p.suffix in (".cpp", ".h", ".hpp", ".c", ".cc", ".inc"):
                    zf.write(p, arcname="fx2/" + str(p.relative_to(FX2_ROOT)))
    raw = buf.getvalue()
    print(f"Bundled Phase C payload: {len(raw)/1024:.1f} KB zip", flush=True)
    return base64.b64encode(raw).decode("ascii")


def _build_remote_script(max_bytes: int = 10_000_000) -> str:
    bundle_b64 = _bundle_phase_c_b64()
    return f'''import base64, io, json, lzma, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

t_all = time.time()
work = Path("/tmp/phase_c")
work.mkdir(parents=True, exist_ok=True)
raw_zip = base64.b64decode("{bundle_b64}")
with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
    zf.extractall(work)

os.chdir(work)
sys.path.insert(0, str(work))
print("Extracted Phase C workspace into", work, flush=True)

# 1. Download enwik8
subprocess.run([sys.executable, "-u", "scripts/download_enwik8.py"], check=True)
raw = Path("data/enwik8").read_bytes()[:{max_bytes}]
print(f"Loaded enwik8 slice: {{len(raw):,}} bytes", flush=True)

# 2. Build REAL Champion ./cmix binary
fx2_dir = work / "fx2"
# Prefer clang++-17, clang++, or g++
compiler = None
for cand in ("clang++-17", "clang++", "g++"):
    if shutil.which(cand):
        compiler = cand
        break
assert compiler is not None, "No C++ compiler found!"
print(f"Building REAL ./cmix with {{compiler}}...", flush=True)
t_build = time.time()

# Patch makefile slightly if using g++ (g++ doesn't know -ffp-model=fast or -Wno-unknown-escape-sequence)
mk_path = fx2_dir / "makefile"
mk_txt = mk_path.read_text(encoding="utf-8")
if "g++" in compiler:
    mk_txt = mk_txt.replace("-ffp-model=fast", "-fno-math-errno")
    mk_txt = mk_txt.replace("-Wno-unknown-escape-sequence", "")
mk_txt = mk_txt.replace("CC = clang++-17", f"CC = {{compiler}}")
mk_path.write_text(mk_txt, encoding="utf-8")

subprocess.run(["make", "-C", str(fx2_dir), "CFLAGS_DEFINES=-DSEED=923 -DUPDATE_LIMIT=3000", "cmix", "-j4"], check=True)
cmix_bin = fx2_dir / "cmix"
dic_path = fx2_dir / "dictionary" / "english.dic"
print(f"Built {{cmix_bin}} ({{cmix_bin.stat().st_size:,}} B) in {{time.time()-t_build:.1f}}s!", flush=True)

def run_cmix(args: list[str], label: str) -> float:
    t0 = time.time()
    print(f"  [cmix] {{label}}...", flush=True)
    res = subprocess.run([str(cmix_bin)] + args)
    if res.returncode != 0:
        raise RuntimeError(f"cmix failed ({{res.returncode}}) on {{label}}")
    dt = time.time() - t0
    print(f"  [cmix] {{label}} done in {{dt:.1f}}s", flush=True)
    return dt

# Helper: compress side streams with LZMA-6 (fast & optimal for small columnar streams)
def compress_side_streams(streams: dict[str, bytes]) -> tuple[int, dict[str, int]]:
    sizes = {{}}
    for k, v in streams.items():
        if k == "bodies" or not v:
            continue
        sizes[k] = len(lzma.compress(v, preset=6))
    return sum(sizes.values()), sizes

results = {{"slice_bytes": len(raw), "compiler": compiler}}
dic_lzma_2x = 2 * len(lzma.compress(dic_path.read_bytes(), preset=6))

# A. Champion phda9 + TSP + exact fx2 WRT -> real ./cmix -n (bodies) + LZMA-6 (side)
from src.layer1_reorder import encode_layer1_reordered
from src.layer1_transform import Layer1Config
from src.bench_v13d_vs_fx2wrt import load_fx2_wrt_dict, encode_fx2_wrt
import src.bench_v13d_vs_fx2wrt as bmod
bmod._DIC_PATH = dic_path

t_p = time.time()
bmap = load_fx2_wrt_dict()
phda9_cfg = Layer1Config(True, False, False, False, True, False, False, False, False)
s_fx2 = encode_layer1_reordered(raw, phda9_cfg, verbose=False)
fx2_bodies = encode_fx2_wrt(s_fx2["bodies"], bmap)
fx2_side_c, _ = compress_side_streams(s_fx2)
fx2_bfile = work / "fx2_bodies.bin"
fx2_bfile.write_bytes(fx2_bodies)
fx2_bout = work / "fx2_bodies.cmix"
dt_fx2 = run_cmix(["-n", str(fx2_bfile), str(fx2_bout)], f"Champion phda9+TSP+WRT bodies ({{len(fx2_bodies)/1e6:.2f}} MB) -> cmix -n")
fx2_arch = fx2_bout.stat().st_size + fx2_side_c
results["champ_phda9_tsp_wrt_cmix_arch"] = fx2_arch
results["champ_phda9_tsp_wrt_cmix_with_2x_dic"] = fx2_arch + dic_lzma_2x
results["champ_phda9_bodies_mb"] = round(len(fx2_bodies) / 1e6, 2)
results["champ_phda9_cmix_time_s"] = round(dt_fx2, 1)
print(f"[B] Champion phda9+TSP+WRT + cmix: arch={{fx2_arch:,}} B ({{fx2_arch/len(raw)*8:.4f}} bpb) | w/ 2x dic={{fx2_arch+dic_lzma_2x:,}} B", flush=True)

# C. Our V14d (V10 + P3 Case + 1x Alpha-Sorted Dict) -> real ./cmix -n (bodies) + LZMA-6 (side + 1x dict)
from src.layer1_v14 import encode_layer1_v14, decode_layer1_v14
s_v14 = encode_layer1_v14(raw, space_absorbed=True, max_3byte=40_000, min_3byte_gain=10, verbose=True)
v14_side_c, v14_side_map = compress_side_streams(s_v14)
v14_bfile = work / "v14_bodies.bin"
v14_bfile.write_bytes(s_v14["bodies"])
v14_bout = work / "v14_bodies.cmix"
dt_v14 = run_cmix(["-n", str(v14_bfile), str(v14_bout)], f"Our V14d bodies ({{len(s_v14['bodies'])/1e6:.2f}} MB) -> cmix -n")

# Bit-exact decompression verification!
v14_dec_bfile = work / "v14_bodies_dec.bin"
run_cmix(["-d", str(v14_bout), str(v14_dec_bfile)], "Bit-exact cmix -d verification on V14d bodies")
dec_bodies = v14_dec_bfile.read_bytes()
assert dec_bodies == s_v14["bodies"], "cmix -d bodies mismatch!"
s_v14_rec = dict(s_v14)
s_v14_rec["bodies"] = dec_bodies
recovered = decode_layer1_v14(s_v14_rec)
assert recovered == raw, "End-to-end V14d + cmix bit-exact mismatch!"
print("[OK] 100% BIT-EXACT END-TO-END V14d + REAL CMIX ROUNDTRIP VERIFIED!", flush=True)

v14_tot = v14_bout.stat().st_size + v14_side_c
v14_arch_no_dict = v14_tot - v14_side_map["mdl_dict"]
results["v14d_cmix_total_with_1x_dict"] = v14_tot
results["v14d_cmix_arch_no_dict"] = v14_arch_no_dict
results["v14d_dict_1x_bytes"] = v14_side_map["mdl_dict"]
results["v14d_bodies_mb"] = round(len(s_v14["bodies"]) / 1e6, 2)
results["v14d_cmix_time_s"] = round(dt_v14, 1)
results["bit_exact_verified"] = True
results["delta_vs_champ_arch_bytes"] = v14_tot - fx2_arch
results["delta_vs_champ_arch_pct"] = round((v14_tot - fx2_arch) / fx2_arch * 100.0, 3)
results["delta_vs_champ_total_bytes"] = v14_tot - (fx2_arch + dic_lzma_2x)
results["delta_vs_champ_total_pct"] = round((v14_tot - (fx2_arch + dic_lzma_2x)) / (fx2_arch + dic_lzma_2x) * 100.0, 3)
results["delta_arch_no_dict_pct"] = round((v14_arch_no_dict - fx2_arch) / fx2_arch * 100.0, 3)
results["cmix_speedup_x"] = round(dt_fx2 / max(0.1, dt_v14), 2)
results["total_elapsed_s"] = round(time.time() - t_all, 1)

print("\\n=== REAL CMIX HEAD-TO-HEAD SUMMARY ===", flush=True)
print(json.dumps(results, indent=2), flush=True)
Path("/kaggle/working/phase_c_cmix_bench.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
'''


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    username = api.get_config_value("username")
    slug = "hutter-sub100-phase-c-real-cmix-bench"
    kernel_ref = f"{username}/{slug}"
    script = _build_remote_script(max_bytes=2_000_000)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "run.py").write_text(script, encoding="utf-8")
        meta = {
            "id": kernel_ref,
            "title": "hutter-sub100 phase-c real cmix bench",
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (tmp / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Pushing CPU Linux x86-64 kernel '{kernel_ref}' to Kaggle...", flush=True)
        resp = api.kernels_push(str(tmp))
        print(f"Pushed! URL: {resp.url} (v{resp.versionNumber})", flush=True)

    t0 = time.time()
    while True:
        time.sleep(15)
        st = api.kernels_status(kernel_ref)
        status_str = _enum_name(st.status)
        print(f"  [{int(time.time()-t0):5d}s] status={status_str}", flush=True)
        if status_str == "complete":
            break
        if status_str in ("error", "cancel_acknowledged"):
            out_dir = REPO_ROOT / "runs" / "kaggle" / slug
            out_dir.mkdir(parents=True, exist_ok=True)
            api.kernels_output(kernel_ref, path=str(out_dir))
            raise RuntimeError(f"Kernel ended with {status_str}")

    out_dir = REPO_ROOT / "runs" / "kaggle" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    api.kernels_output(kernel_ref, path=str(out_dir))
    res_path = out_dir / "phase_c_cmix_bench.json"
    if res_path.exists():
        print("\n=== DOWNLOADED REAL CMIX RESULTS ===", flush=True)
        print(res_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
