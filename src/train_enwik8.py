"""Reproducible enwik8 training & Hutter rate-distortion evaluation harness.

Designed for free Kaggle 2xT4 GPUs (30 hrs/week) and local CPU smoke tests.
Logs exact validation cross-entropy, empirical Shannon bits/weight, 2x binary
weight penalty, active FLOPs ratio, and optional 0-byte online neural cache gain.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .model import ContinuousNeuralCache, HutterByteLM, ModelConfig
from .quantization import collect_weight_entropy_loss, measure_model_weight_bits
from .scoring import evaluate_hutter_score


class ByteChunkDataset(Dataset):
    def __init__(self, data: np.ndarray, seq_len: int) -> None:
        self.data = data
        self.seq_len = seq_len
        self.num_chunks = max(0, (len(data) - 1) // seq_len)

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len + 1]
        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))
        return x, y


def evaluate_model(
    model: HutterByteLM,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    flops_ratios = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            total_loss += float(loss.item())
            total_tokens += int(y.numel())
            flops_ratios.append(model.last_active_flops_ratio)
    mean_nats = total_loss / max(1, total_tokens)
    mean_flops = float(np.mean(flops_ratios)) if flops_ratios else 1.0
    return mean_nats, mean_flops


def evaluate_online_cache_slice(
    model: HutterByteLM,
    val_bytes: np.ndarray,
    device: torch.device,
    seq_len: int,
    max_eval_bytes: int = 32768,
    cache_capacity: int = 4096,
) -> tuple[float, float]:
    """Compare frozen vs 0-byte-cost ContinuousNeuralCache on a contiguous validation slice."""
    model.eval()
    n = min(len(val_bytes) - 1, max_eval_bytes)
    cache = ContinuousNeuralCache(d_model=model.cfg.d_model, capacity=cache_capacity)
    frozen_nll = 0.0
    cached_nll = 0.0

    with torch.no_grad():
        for start in range(0, n, seq_len):
            end = min(start + seq_len, n)
            x = torch.from_numpy(val_bytes[start:end].astype(np.int64)).unsqueeze(0).to(device)
            y = val_bytes[start + 1 : end + 1].astype(np.int64)
            logits, hidden = model(x, return_hidden=True)
            logits = logits.squeeze(0)
            hidden = hidden.squeeze(0)
            for i in range(len(y)):
                tgt = int(y[i])
                base_probs = F.softmax(logits[i].float(), dim=-1).clamp(min=1e-9)
                frozen_nll -= math.log(float(base_probs[tgt].item()))
                mixed = cache.predict_and_update(hidden[i], logits[i], tgt, model.cfg.vocab_size)
                cached_nll -= math.log(float(mixed[tgt].item()))

    return frozen_nll / max(1, n), cached_nll / max(1, n)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & evaluate hutter-sub100 models on enwik8.")
    p.add_argument("--data-path", type=str, default="data/enwik8")
    p.add_argument("--exp-name", type=str, default="baseline_6m")
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--max-bytes", type=int, default=100_000_000)
    p.add_argument("--val-bytes", type=int, default=5_000_000)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-mlp", type=int, default=768)
    p.add_argument("--num-experts", type=int, default=1)
    p.add_argument("--qat", action="store_true", default=True)
    p.add_argument("--no-qat", dest="qat", action="store_false")
    p.add_argument("--entropy-reg", action="store_true", default=False)
    p.add_argument("--entropy-lambda", type=float, default=0.01)
    p.add_argument("--moe-aux-weight", type=float, default=0.01)
    p.add_argument("--eval-online-cache", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run scripts/download_enwik8.py first.")

    raw = np.fromfile(data_path, dtype=np.uint8)[: args.max_bytes]
    val_size = min(args.val_bytes, len(raw) // 10)
    train_data = raw[:-val_size]
    val_data = raw[-val_size:]

    train_ds = ByteChunkDataset(train_data, args.seq_len)
    val_ds = ByteChunkDataset(val_data, args.seq_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=2)

    cfg = ModelConfig(
        vocab_size=256,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_mlp=args.d_mlp,
        window_size=args.seq_len,
        qat_enabled=args.qat,
        entropy_reg=args.entropy_reg,
        num_experts=args.num_experts,
    )
    model = HutterByteLM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_ce = 0.0
        steps = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                loss = ce
                if args.entropy_reg:
                    loss = loss + args.entropy_lambda * collect_weight_entropy_loss(model)
                if args.num_experts > 1:
                    loss = loss + args.moe_aux_weight * model.moe_aux_loss()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_ce += float(ce.item())
            steps += 1

        val_nats, active_flops = evaluate_model(model, val_loader, device, use_amp)
        num_params, bpp_weights = measure_model_weight_bits(model)
        report = evaluate_hutter_score(
            val_nats_per_byte=val_nats,
            stream_bytes=len(val_data),
            num_params=num_params,
            bits_per_param=bpp_weights,
            active_flops_ratio=active_flops,
        )
        print(
            f"[Epoch {epoch}/{args.epochs}] train_ce={running_ce / max(1, steps):.4f} | "
            f"{report.summary()} | elapsed={time.time() - t0:.1f}s"
        )

    out = {
        "exp_name": args.exp_name,
        "val_nats_per_byte": val_nats,
        "val_bpb": report.val_bpb,
        "num_params": num_params,
        "bits_per_param": bpp_weights,
        "double_weight_penalty_bytes": report.double_weight_penalty_bytes,
        "active_flops_ratio": active_flops,
    }

    if args.eval_online_cache:
        f_nats, c_nats = evaluate_online_cache_slice(model, val_data, device, args.seq_len)
        out["online_cache_frozen_nats"] = f_nats
        out["online_cache_cached_nats"] = c_nats
        out["online_cache_gain_nats"] = f_nats - c_nats
        print(f"[Online Cache] frozen={f_nats:.4f} -> cached={c_nats:.4f} (gain={f_nats - c_nats:+.4f} nats/B)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.exp_name}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
