"""Automated Kaggle 2xT4 CLI launcher, live status poller, and output fetcher.

Uses your authenticated local Kaggle CLI credentials (~/.kaggle/kaggle.json or
KAGGLE_API_TOKEN) to push private 2xT4 GPU jobs, monitor status in real time,
and download results into runs/kaggle/<slug>/.

Usage:
    python -u kaggle/run_remote.py --stage smoke
    python -u kaggle/run_remote.py --stage baseline --mode mdl
    python -u kaggle/run_remote.py --stage e01_entropy_qat --mode mdl
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_stages() -> dict[str, list[str]]:
    spec = importlib.util.spec_from_file_location(
        "_hutter_kaggle_stages", REPO_ROOT / "kaggle" / "kaggle_enwik8_runner.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.STAGES


STAGES = _load_stages()


def _enum_name(v) -> str:
    name = getattr(v, "name", None) or str(v)
    return name.split(".")[-1].lower()


def _bundle_repo_b64() -> str:
    """Zip local src/ and scripts/ into base64 so Kaggle runs exact local code without git push."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder in ("src", "scripts"):
            root = REPO_ROOT / folder
            for p in root.rglob("*.py"):
                if "__pycache__" in p.parts:
                    continue
                zf.write(p, arcname=str(p.relative_to(REPO_ROOT)))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_smoke_script() -> str:
    return '''import json, platform, time, torch
t0 = time.time()
n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
gpus = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
info = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu_count": n_gpus,
    "gpus": gpus,
}
print("Environment:", json.dumps(info, indent=2), flush=True)
if n_gpus > 0:
    # Quick FP16 matmul throughput check across all visible GPUs
    for i in range(n_gpus):
        dev = torch.device(f"cuda:{i}")
        a = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
        b = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
        torch.cuda.synchronize(dev)
        ts = time.time()
        for _ in range(20):
            c = a @ b
        torch.cuda.synchronize(dev)
        dt = time.time() - ts
        tflops = (20 * 2 * (2048 ** 3)) / (dt * 1e12)
        info[f"gpu_{i}_fp16_tflops"] = round(tflops, 2)
        print(f"GPU {i} ({gpus[i]}): {tflops:.2f} FP16 TFLOPS", flush=True)
info["elapsed_s"] = round(time.time() - t0, 2)
with open("/kaggle/working/smoke_result.json", "w") as f:
    json.dump(info, f, indent=2)
print("SMOKE TEST COMPLETE!", flush=True)
'''


def _build_stage_script(stage: str, mode: str, extra_args: list[str]) -> str:
    bundle_b64 = _bundle_repo_b64()
    stage_args = STAGES[stage] + ["--mode", mode, "--out-dir", "/kaggle/working/runs"] + extra_args
    return f'''import base64, io, os, subprocess, sys, torch, zipfile
from pathlib import Path

work = Path("/tmp/hutter_sub100")
work.mkdir(parents=True, exist_ok=True)
raw = base64.b64decode("{bundle_b64}")
with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
    zf.extractall(work)

os.chdir(work)
print("Extracted local hutter-sub100 into", work, flush=True)
subprocess.run([sys.executable, "-u", "scripts/download_enwik8.py"], check=True)
n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
if n_gpus > 1:
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nproc_per_node", str(n_gpus),
        "-m", "src.train_enwik8",
    ] + {stage_args!r}
else:
    cmd = [sys.executable, "-u", "-m", "src.train_enwik8"] + {stage_args!r}
print(f"Launching on {{n_gpus}} GPUs:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
'''


def run_kaggle_job(stage: str, mode: str = "mdl", extra_args: list[str] | None = None, poll_sec: int = 10) -> Path:
    api = KaggleApi()
    api.authenticate()
    username = api.get_config_value(api.CONFIG_NAME_USER)
    if not username:
        raise RuntimeError("Could not determine Kaggle username from credentials.")

    clean_stage = re.sub(r"[^a-z0-9]+", "-", stage.lower()).strip("-")
    slug_name = f"hutter-sub100-{clean_stage}"
    kernel_ref = f"{username}/{slug_name}"

    script_code = _build_smoke_script() if stage == "smoke" else _build_stage_script(stage, mode, extra_args or [])

    with tempfile.TemporaryDirectory(prefix="hutter_kg_") as tmp:
        tmp_dir = Path(tmp)
        script_file = tmp_dir / "main.py"
        script_file.write_text(script_code, encoding="utf-8")

        metadata = {
            "id": kernel_ref,
            "title": slug_name,
            "code_file": "main.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (tmp_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        print(f"Pushing private 2xT4 GPU kernel '{kernel_ref}' to Kaggle...", flush=True)
        res = api.kernels_push(str(tmp_dir), None, "NvidiaTeslaT4")
        err = getattr(res, "error", None)
        if err:
            raise RuntimeError(f"Kaggle push failed: {err}")
        print(f"Pushed! URL: {getattr(res, 'url', kernel_ref)} (v{getattr(res, 'versionNumber', getattr(res, 'version_number', '?'))})", flush=True)

    # Poll status until terminal state
    t0 = time.time()
    last_status = ""
    while True:
        st = api.kernels_status(kernel_ref)
        status_str = _enum_name(st.status)
        elapsed = time.time() - t0
        if status_str != last_status or int(elapsed) % 30 < poll_sec:
            print(f"  [{elapsed:5.0f}s] status={status_str}", flush=True)
            last_status = status_str
        if status_str in ("complete", "error", "cancel_acknowledged"):
            if status_str != "complete":
                raise RuntimeError(f"Kaggle kernel ended with status={status_str}: {getattr(st, 'failure_message', '')}")
            break
        time.sleep(poll_sec)

    out_dir = REPO_ROOT / "runs" / "kaggle" / slug_name
    out_dir.mkdir(parents=True, exist_ok=True)
    files, _ = api.kernels_output(kernel_ref, path=str(out_dir), force=True, quiet=False)
    print(f"Downloaded outputs to {out_dir}: {files}", flush=True)
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Push & monitor hutter-sub100 jobs on Kaggle 2xT4 GPUs.")
    p.add_argument("--stage", choices=["smoke"] + list(STAGES.keys()), default="smoke")
    p.add_argument("--mode", choices=["mdl", "val"], default="mdl")
    p.add_argument("--poll-sec", type=int, default=10)
    args, extra = p.parse_known_args()
    run_kaggle_job(stage=args.stage, mode=args.mode, extra_args=extra, poll_sec=args.poll_sec)


if __name__ == "__main__":
    main()
