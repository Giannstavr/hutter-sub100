"""Kaggle 2xT4 entrypoint for running apples-to-apples enwik8 ablations.

Usage inside a Kaggle 2xT4 notebook cell:
    !git clone https://github.com/Giannstavr/hutter-sub100.git
    %cd hutter-sub100
    !python kaggle/kaggle_enwik8_runner.py --stage baseline
"""

from __future__ import annotations

import argparse
import subprocess
import sys


STAGES = {
    "baseline": [
        "--exp-name", "B0_baseline_6m_int4",
        "--d-model", "192", "--n-layers", "12", "--d-mlp", "768",
        "--max-bytes", "20000000", "--epochs", "2", "--qat",
    ],
    "e01_entropy_qat": [
        "--exp-name", "E01_entropy_qat_6m",
        "--d-model", "192", "--n-layers", "12", "--d-mlp", "768",
        "--max-bytes", "20000000", "--epochs", "2", "--qat",
        "--entropy-reg", "--entropy-lambda", "0.02",
    ],
    "e02_online_cache": [
        "--exp-name", "E02_online_cache_6m",
        "--d-model", "192", "--n-layers", "12", "--d-mlp", "768",
        "--max-bytes", "20000000", "--epochs", "2", "--qat",
        "--eval-online-cache",
    ],
    "e04_sparse_moe": [
        "--exp-name", "E04_top1_moe_4x_entropy_qat",
        "--d-model", "192", "--n-layers", "12", "--d-mlp", "768",
        "--num-experts", "4", "--max-bytes", "20000000", "--epochs", "2",
        "--qat", "--entropy-reg", "--entropy-lambda", "0.02",
    ],
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=list(STAGES.keys()), default="baseline")
    args = p.parse_args()

    subprocess.run([sys.executable, "scripts/download_enwik8.py"], check=True)
    cmd = [sys.executable, "-m", "src.train_enwik8"] + STAGES[args.stage]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
