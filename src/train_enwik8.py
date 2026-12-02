"""Reproducible enwik8 training & Hutter rate-distortion evaluation harness.

Designed for free Kaggle 2xT4 GPUs (30 hrs/week) and local CPU smoke tests.
Supports both:
  - `--mode val`: Held-out validation split (measures generalization / inductive bias)
  - `--mode mdl`: Exact Hutter Prize MDL regime (trains & scores on the target slice,
    directly trading off stream_compressed_bytes + 2 * compressed_weight_bytes)

Logs exact cross-entropy, empirical Shannon bits/weight, 2x binary weight penalty,
active FLOPs ratio, and optional 0-byte online neural cache + online head SGD gains.
"""

from __future__ import annotations

import argparse
import json
import lzma
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from .layer1_v5 import Layer1V5Config, encode_layer1_v5
from .layer1_v13 import encode_layer1_v13
from .layer1_v14 import encode_layer1_v14
from .model import (
    ContinuousNeuralCache,
    HutterByteLM,
    ModelConfig,
    OnlineHeadAdapter,
    compute_causal_order1_prior,
)
from .online_ttt import evaluate_dynamic_eval_ttt
from .quantization import (
    apply_rate_distortion_shrinkage,
    collect_weight_entropy_loss,
    measure_model_weight_bits,
)
from .scoring import evaluate_hutter_score


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz iteration to compute orthogonalized update for Muon."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Lightweight Muon optimizer for 2D hidden matrices (matching fx2-cmix-T's optimizer choice)."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, nesterov: bool = True, weight_decay: float = 0.0) -> None:
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(mu).add_(g)
                update = g.add(buf, alpha=mu) if nesterov else buf
                update = zeropower_via_newtonschulz5(update)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr * scale)
        return loss


def build_optimizers(model: nn.Module, opt_name: str, lr: float) -> list[torch.optim.Optimizer]:
    if opt_name == "adamw":
        return [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)]
    if opt_name == "muon":
        muon_params = []
        adam_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if (
                p.ndim == 2
                and "tok_emb" not in name
                and "lm_head" not in name
                and "local_" not in name
                and "patch_" not in name
                and "global_to_local" not in name
                and "loop_adapters" not in name
            ):
                muon_params.append(p)
            else:
                adam_params.append(p)
        opts: list[torch.optim.Optimizer] = []
        if muon_params:
            opts.append(Muon(muon_params, lr=lr * 10.0, momentum=0.95, weight_decay=0.01))
        if adam_params:
            opts.append(torch.optim.AdamW(adam_params, lr=lr, weight_decay=0.01))
        return opts
    raise ValueError(f"Unknown optimizer: {opt_name}")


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
    model: nn.Module,
    raw_model: HutterByteLM,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    use_prior: bool,
    is_ddp: bool = False,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    flops_ratios = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            prior = compute_causal_order1_prior(x, raw_model.cfg.vocab_size) if use_prior else None
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x, prior_probs=prior) if prior is not None else model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            total_loss += float(loss.item())
            total_tokens += int(y.numel())
            flops_ratios.append(raw_model.last_active_flops_ratio)
    if is_ddp:
        stats = torch.tensor([total_loss, float(total_tokens)], device=device, dtype=torch.float64)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss = float(stats[0].item())
        total_tokens = int(stats[1].item())
    mean_nats = total_loss / max(1, total_tokens)
    mean_flops = float(np.mean(flops_ratios)) if flops_ratios else 1.0
    return mean_nats, mean_flops


def evaluate_online_adaptation_slice(
    model: HutterByteLM,
    eval_bytes: np.ndarray,
    device: torch.device,
    seq_len: int,
    use_prior: bool = False,
    use_cache: bool = True,
    use_online_head: bool = True,
    max_eval_bytes: int = 32768,
    cache_capacity: int = 4096,
    online_head_lr: float = 0.02,
) -> dict[str, float]:
    """Compare frozen vs 0-byte-cost online adaptation (Neural Cache + Online Head SGD)."""
    model.eval()
    n = min(len(eval_bytes) - 1, max_eval_bytes)
    h_dim = model.cfg.d_local if model.cfg.patch_size > 1 else model.cfg.d_model
    cache = ContinuousNeuralCache(d_model=h_dim, capacity=cache_capacity) if use_cache else None
    head = (
        OnlineHeadAdapter(
            d_model=h_dim,
            vocab_size=model.cfg.vocab_size,
            lr=online_head_lr,
            device=device,
        )
        if use_online_head
        else None
    )

    frozen_nll = 0.0
    cached_nll = 0.0
    head_nll = 0.0
    combined_nll = 0.0

    with torch.no_grad():
        for start in range(0, n, seq_len):
            end = min(start + seq_len, n)
            x = torch.from_numpy(eval_bytes[start:end].astype(np.int64)).unsqueeze(0).to(device)
            y = eval_bytes[start + 1 : end + 1].astype(np.int64)
            prior = compute_causal_order1_prior(x, model.cfg.vocab_size) if use_prior else None
            logits, hidden = model(x, prior_probs=prior, return_hidden=True)
            logits = logits.squeeze(0)
            hidden = hidden.squeeze(0)
            for i in range(len(y)):
                tgt = int(y[i])
                base_probs = F.softmax(logits[i].float(), dim=-1).clamp(min=1e-9)
                frozen_nll -= math.log(float(base_probs[tgt].item()))

                c_probs = base_probs
                if cache is not None:
                    c_probs = cache.predict_and_update(hidden[i], logits[i], tgt, model.cfg.vocab_size)
                    cached_nll -= math.log(float(c_probs[tgt].item()))

                h_probs = base_probs
                if head is not None:
                    h_probs = head.predict_and_update(hidden[i], logits[i], tgt)
                    head_nll -= math.log(float(h_probs[tgt].item()))

                if cache is not None and head is not None:
                    comb = (0.5 * c_probs + 0.5 * h_probs).clamp(min=1e-9)
                    combined_nll -= math.log(float(comb[tgt].item()))

    denom = max(1, n)
    res: dict[str, float] = {"frozen_nats": frozen_nll / denom}
    if cache is not None:
        res["cached_nats"] = cached_nll / denom
        res["cache_gain_nats"] = res["frozen_nats"] - res["cached_nats"]
    if head is not None:
        res["online_head_nats"] = head_nll / denom
        res["online_head_gain_nats"] = res["frozen_nats"] - res["online_head_nats"]
    if cache is not None and head is not None:
        res["combined_online_nats"] = combined_nll / denom
        res["combined_online_gain_nats"] = res["frozen_nats"] - res["combined_online_nats"]
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & evaluate hutter-sub100 models on enwik8.")
    p.add_argument("--data-path", type=str, default="data/enwik8")
    p.add_argument("--exp-name", type=str, default="baseline_6m")
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--mode", choices=["val", "mdl"], default="val", help="val=held-out split; mdl=fit & score target slice")
    p.add_argument("--max-bytes", type=int, default=20_000_000)
    p.add_argument("--val-bytes", type=int, default=2_000_000)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--optimizer", choices=["adamw", "muon"], default="muon")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--n-heads", type=int, default=3)
    p.add_argument("--d-mlp", type=int, default=768)
    p.add_argument("--num-experts", type=int, default=1)
    p.add_argument("--qat", action="store_true", default=True)
    p.add_argument("--no-qat", dest="qat", action="store_false")
    p.add_argument("--act-quant", action="store_true", default=False)
    p.add_argument("--learnable-scale", action="store_true", default=False)
    p.add_argument("--entropy-reg", action="store_true", default=False)
    p.add_argument("--entropy-lambda", type=float, default=0.01)
    p.add_argument("--use-prior-input", action="store_true", default=False)
    p.add_argument("--residual-prior-logits", action="store_true", default=False)
    p.add_argument("--n-unique-layers", type=int, default=0)
    p.add_argument("--loop-lora-rank", type=int, default=8)
    p.add_argument("--patch-size", type=int, default=1)
    p.add_argument("--local-layers", type=int, default=2)
    p.add_argument("--d-local", type=int, default=128)
    p.add_argument("--entropy-routing", action="store_true", default=False)
    p.add_argument("--entropy-threshold-bits", type=float, default=2.5)
    p.add_argument("--fast-layers", type=int, default=3)
    p.add_argument("--moe-aux-weight", type=float, default=0.01)
    p.add_argument("--eval-online-cache", action="store_true", default=False)
    p.add_argument("--eval-online-head", action="store_true", default=False)
    p.add_argument("--eval-ttt", action="store_true", default=False)
    p.add_argument("--use-layer1-v11", action="store_true", default=False)
    p.add_argument("--use-layer1-v13", action="store_true", default=False)
    p.add_argument("--use-layer1-v14", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Detect torchrun DDP environment
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1 and torch.cuda.is_available()
    is_main = rank == 0

    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        n_gpus = world_size
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0

    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run scripts/download_enwik8.py first.")

    raw = np.fromfile(data_path, dtype=np.uint8)[: args.max_bytes]
    orig_raw_bytes = len(raw)
    layer1_side_compressed_bytes = 0
    if args.use_layer1_v11 or args.use_layer1_v13 or args.use_layer1_v14:
        tag = "v14" if args.use_layer1_v14 else ("v13" if args.use_layer1_v13 else "v11")
        l1_cache_path = Path("/tmp") / f"l1_{tag}_{orig_raw_bytes}.bodies"
        l1_side_path = Path("/tmp") / f"l1_{tag}_{orig_raw_bytes}.side.json"
        if is_main:
            t_l1 = time.time()
            if args.use_layer1_v14:
                streams = encode_layer1_v14(raw.tobytes(), space_absorbed=True, max_3byte=40_000, min_3byte_gain=10, verbose=True)
            elif args.use_layer1_v13:
                streams = encode_layer1_v13(raw.tobytes(), n_2byte=12192, sort_dict2_alpha=True, verbose=True)
            else:
                l1_cfg = Layer1V5Config(False, False, True, True, True, True)
                streams = encode_layer1_v5(raw.tobytes(), l1_cfg, verbose=True)
            side_c = sum(len(lzma.compress(v, preset=6)) for k, v in streams.items() if k != "bodies" and v)
            l1_cache_path.parent.mkdir(parents=True, exist_ok=True)
            l1_cache_path.write_bytes(streams["bodies"])
            l1_side_path.write_text(json.dumps({"side_compressed_bytes": side_c}), encoding="utf-8")
            print(
                f"[Layer 1 {tag.upper()}] {orig_raw_bytes/1e6:.2f} MB -> bodies={len(streams['bodies'])/1e6:.2f} MB "
                f"({len(streams['bodies'])/orig_raw_bytes:.1%}) | side_lzma={side_c:,} B [{time.time()-t_l1:.1f}s]",
                flush=True,
            )
        if is_ddp:
            dist.barrier()
        raw = np.fromfile(l1_cache_path, dtype=np.uint8)
        layer1_side_compressed_bytes = int(json.loads(l1_side_path.read_text(encoding="utf-8"))["side_compressed_bytes"])

    if args.mode == "mdl":
        train_data = raw
        eval_data = raw
    else:
        val_size = min(args.val_bytes, len(raw) // 10)
        train_data = raw[:-val_size]
        eval_data = raw[-val_size:]

    train_ds = ByteChunkDataset(train_data, args.seq_len)
    eval_ds = ByteChunkDataset(eval_data, args.seq_len)
    num_workers = 2 if device.type == "cuda" else 0
    pin = device.type == "cuda"
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if is_ddp else None
    eval_sampler = DistributedSampler(eval_ds, num_replicas=world_size, rank=rank, shuffle=False) if is_ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=eval_sampler,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
    )

    need_prior = args.use_prior_input or args.entropy_routing or args.residual_prior_logits
    cfg = ModelConfig(
        vocab_size=256,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_mlp=args.d_mlp,
        window_size=args.seq_len,
        logit_softcap=15.0,
        qat_enabled=args.qat,
        act_quant=args.act_quant,
        learnable_scale=args.learnable_scale,
        entropy_reg=args.entropy_reg,
        entropy_routing=args.entropy_routing,
        entropy_threshold_bits=args.entropy_threshold_bits,
        fast_layers=args.fast_layers,
        num_experts=args.num_experts,
        use_prior_input=args.use_prior_input,
        residual_prior_logits=args.residual_prior_logits,
        n_unique_layers=args.n_unique_layers,
        loop_lora_rank=args.loop_lora_rank,
        patch_size=args.patch_size,
        local_layers=args.local_layers,
        d_local=args.d_local,
    )
    raw_model = HutterByteLM(cfg).to(device)
    if is_ddp:
        model: nn.Module = DDP(
            raw_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=(args.num_experts > 1 or args.entropy_routing),
        )
    elif n_gpus > 1 and not args.entropy_routing:
        model = nn.DataParallel(raw_model)
    else:
        model = raw_model

    optimizers = build_optimizers(raw_model, args.optimizer, args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    t0 = time.time()
    total_steps_per_epoch = len(train_loader)
    log_every = max(1, total_steps_per_epoch // 10)
    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        running_ce = 0.0
        steps = 0
        ep_t0 = time.time()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            prior = compute_causal_order1_prior(x, cfg.vocab_size) if need_prior else None
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x, prior_probs=prior) if prior is not None else model(x)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                loss = ce
                if args.num_experts > 1:
                    loss = loss + args.moe_aux_weight * raw_model.moe_aux_loss()
            scaler.scale(loss).backward()
            for opt in optimizers:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            for opt in optimizers:
                scaler.step(opt)
            scaler.update()
            if args.entropy_reg and epoch >= 2:
                # Smooth ramp after Epoch 1 warmup so features form before RD compression
                ramp = min(1.0, (epoch - 1) / max(1, args.epochs - 1))
                apply_rate_distortion_shrinkage(raw_model, args.entropy_lambda * ramp)

            running_ce += float(ce.item())
            steps += 1
            if is_main and (steps % log_every == 0 or steps == total_steps_per_epoch):
                ep_elapsed = time.time() - ep_t0
                ep_eta = (ep_elapsed / steps) * (total_steps_per_epoch - steps)
                print(
                    f"  [Epoch {epoch}/{args.epochs} | {steps}/{total_steps_per_epoch} ({steps/total_steps_per_epoch:5.1%})] "
                    f"ce={running_ce / steps:.4f} | ETA ~{ep_eta:.0f}s",
                    flush=True,
                )

        eval_nats, active_flops = evaluate_model(
            model, raw_model, eval_loader, device, use_amp, need_prior, is_ddp=is_ddp
        )
        if is_main:
            num_params, bpp_weights = measure_model_weight_bits(raw_model)
            report = evaluate_hutter_score(
                val_nats_per_byte=eval_nats,
                stream_bytes=len(eval_data),
                num_params=num_params,
                bits_per_param=bpp_weights,
                active_flops_ratio=active_flops,
            )
            dist_tag = f"DDP-{world_size}xGPU" if is_ddp else f"gpus={max(1, n_gpus)}"
            print(
                f"[Epoch {epoch}/{args.epochs} | mode={args.mode} | opt={args.optimizer} | {dist_tag}] "
                f"train_ce={running_ce / max(1, steps):.4f} | {report.summary()} | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()

    if is_main:
        out: dict[str, object] = {
            "exp_name": args.exp_name,
            "mode": args.mode,
            "optimizer": args.optimizer,
            "world_size": world_size,
            "orig_raw_bytes": orig_raw_bytes,
            "use_layer1_v11": args.use_layer1_v11,
            "use_layer1_v13": args.use_layer1_v13,
            "use_layer1_v14": args.use_layer1_v14,
            "layer1_side_compressed_bytes": layer1_side_compressed_bytes,
            "eval_stream_bytes": len(eval_data),
            "val_nats_per_byte": eval_nats,
            "val_bpb": report.val_bpb,
            "stream_compressed_bytes": report.stream_compressed_bytes,
            "end_to_end_stream_bytes": report.stream_compressed_bytes + layer1_side_compressed_bytes,
            "end_to_end_bpb_on_orig": ((report.stream_compressed_bytes + layer1_side_compressed_bytes) * 8.0) / orig_raw_bytes,
            "num_params": num_params,
            "bits_per_param": bpp_weights,
            "double_weight_penalty_bytes": report.double_weight_penalty_bytes,
            "total_effective_bytes": report.total_effective_bytes + layer1_side_compressed_bytes,
            "active_flops_ratio": active_flops,
        }

        if args.eval_online_cache or args.eval_online_head:
            online_res = evaluate_online_adaptation_slice(
                raw_model,
                eval_data,
                device,
                args.seq_len,
                use_prior=need_prior,
                use_cache=args.eval_online_cache,
                use_online_head=args.eval_online_head,
            )
            out["online_adaptation"] = online_res
            print("[Online Adaptation]", json.dumps(online_res, indent=2), flush=True)

        if args.eval_ttt:
            ttt_res = evaluate_dynamic_eval_ttt(
                raw_model,
                eval_data,
                device,
                seq_len=args.seq_len,
                use_prior=need_prior,
            )
            out["super_online_ttt"] = ttt_res
            print("[Super-Online TTT (E02 v2)]", json.dumps(ttt_res, indent=2), flush=True)

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / f"{args.exp_name}.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
