"""Kaggle 2xT4 entrypoint for running apples-to-apples enwik8 ablations.

Usage inside a Kaggle 2xT4 notebook cell:
    !git clone https://github.com/Giannstavr/hutter-sub100.git
    %cd hutter-sub100
    !python kaggle/kaggle_enwik8_runner.py --stage baseline --mode mdl
"""

from __future__ import annotations

import argparse
import subprocess
import sys


STAGES = {
    "baseline": [
        "--exp-name", "B0_baseline_6m_int4",
        "--d-model", "192", "--n-layers", "12", "--n-heads", "3", "--d-mlp", "768",
        "--max-bytes", "20000000", "--epochs", "4", "--batch-size", "128",
        "--optimizer", "muon", "--qat", "--learnable-scale",
    ],
    "e01_entropy_qat": [
        "--exp-name", "E01c_rd_qat_0025_online",
        "--d-model", "192", "--n-layers", "12", "--n-heads", "3", "--d-mlp", "768",
        "--max-bytes", "20000000", "--epochs", "4", "--batch-size", "32",
        "--optimizer", "muon", "--qat",
        "--entropy-reg", "--entropy-lambda", "0.0025",
        "--eval-online-cache", "--eval-online-head",
    ],
    "e02_online_adapt": [
        "--exp-name", "E02_online_adapt_6m",
        "--d-model", "192", "--n-layers", "12", "--n-heads", "3", "--d-mlp", "768",
        "--max-bytes", "20000000", "--epochs", "4", "--batch-size", "128",
        "--optimizer", "muon", "--qat", "--learnable-scale",
        "--eval-online-cache", "--eval-online-head",
    ],
    "e03_entropy_routing": [
        "--exp-name", "E03_entropy_routing_wider",
        "--d-model", "240", "--n-layers", "12", "--n-heads", "4", "--d-mlp", "960",
        "--max-bytes", "20000000", "--epochs", "4", "--batch-size", "128",
        "--optimizer", "muon", "--qat", "--learnable-scale",
        "--use-prior-input", "--entropy-routing", "--entropy-threshold-bits", "2.5", "--fast-layers", "3",
    ],
    "e04_sparse_moe": [
        "--exp-name", "E04_top1_moe_4x_entropy_qat",
        "--d-model", "192", "--n-layers", "12", "--n-heads", "3", "--d-mlp", "768",
        "--num-experts", "4", "--max-bytes", "20000000", "--epochs", "4", "--batch-size", "32",
        "--optimizer", "muon", "--qat",
        "--entropy-reg", "--entropy-lambda", "0.0025",
    ],
    # Transformative Breakthroughs (Exp A, B, C) — apples-to-apples vs B0 & E01c!
    "exp_a_residual_prior": [
        "--exp-name", "ExpA_residual_prior_rd_qat",
        "--d-model", "192", "--n-layers", "12", "--n-heads", "3", "--d-mlp", "768",
        "--max-bytes", "20000000", "--epochs", "4", "--batch-size", "32",
        "--optimizer", "muon", "--qat",
        "--entropy-reg", "--entropy-lambda", "0.0025",
        "--residual-prior-logits", "--eval-online-cache", "--eval-online-head",
    ],
    "exp_b_looped_wide": [
        "--exp-name", "ExpB_looped_4x3_d288_lora8_rd_qat",
        "--d-model", "288", "--n-layers", "12", "--n-unique-layers", "4", "--loop-lora-rank", "8",
        "--n-heads", "4", "--d-mlp", "1152",
        "--max-bytes", "20000000", "--epochs", "4", "--batch-size", "32",
        "--optimizer", "muon", "--qat",
        "--entropy-reg", "--entropy-lambda", "0.0025",
        "--eval-online-cache", "--eval-online-head",
    ],
    "exp_b_scaled_6x2": [
        "--exp-name", "ExpB2_looped_6x2_d320_lora8_rd_qat_ttt",
        "--d-model", "320", "--n-layers", "12", "--n-unique-layers", "6", "--loop-lora-rank", "8",
        "--n-heads", "5", "--d-mlp", "1280",
        "--max-bytes", "20000000", "--epochs", "4", "--batch-size", "32",
        "--optimizer", "muon", "--qat",
        "--entropy-reg", "--entropy-lambda", "0.0025",
        "--eval-online-cache", "--eval-online-head", "--eval-ttt",
    ],
    "n3_v13_plus_expb2": [
        "--exp-name", "N3_Layer1V13_plus_ExpB2_TTT",
        "--d-model", "320", "--n-layers", "12", "--n-unique-layers", "6", "--loop-lora-rank", "8",
        "--n-heads", "5", "--d-mlp", "1280",
        "--max-bytes", "20000000", "--epochs", "4", "--batch-size", "32",
        "--optimizer", "muon", "--qat",
        "--entropy-reg", "--entropy-lambda", "0.0025",
        "--use-layer1-v13", "--eval-online-cache", "--eval-online-head", "--eval-ttt",
    ],
    "n4_v14_expb_ttt": [
        "--exp-name", "N4_Layer1V14d_ExpB_4x3_StackedTTT",
        "--d-model", "288", "--n-layers", "12", "--n-unique-layers", "4", "--loop-lora-rank", "8",
        "--n-heads", "4", "--d-mlp", "1152",
        "--max-bytes", "20000000", "--epochs", "4", "--batch-size", "32",
        "--optimizer", "muon", "--qat",
        "--entropy-reg", "--entropy-lambda", "0.0025",
        "--use-layer1-v14", "--eval-online-cache", "--eval-online-head", "--eval-ttt",
    ],
    "exp_c_patch_transformer": [
        "--exp-name", "ExpC_patch4_d256_megabyte_rd_qat",
        "--d-model", "256", "--n-layers", "12", "--n-heads", "4", "--d-mlp", "1024",
        "--patch-size", "4", "--local-layers", "2", "--d-local", "128",
        "--seq-len", "512", "--max-bytes", "20000000", "--epochs", "4", "--batch-size", "16",
        "--optimizer", "muon", "--qat",
        "--entropy-reg", "--entropy-lambda", "0.0025",
        "--eval-online-cache", "--eval-online-head",
    ],
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=list(STAGES.keys()), default="baseline")
    p.add_argument("--mode", choices=["val", "mdl"], default="mdl")
    args = p.parse_args()

    subprocess.run([sys.executable, "scripts/download_enwik8.py"], check=True)
    cmd = [sys.executable, "-m", "src.train_enwik8", "--mode", args.mode] + STAGES[args.stage]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
