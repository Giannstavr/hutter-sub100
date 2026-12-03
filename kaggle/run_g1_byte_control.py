"""G1 Gatekeeper (Step 1): Apples-to-Apples Byte-Level 9.2M Control (`cmix-neif 2.0` shape)
trained on the EXACT same enwik8[:18MB] split as Shift 2 v2 (V=4096, 9.18M).

Saves `/kaggle/working/g1_byte_neif2.pt` so Step 2 (`run_g1_real_cmix_gatekeeper.py`)
can feed BOTH models into REAL `./cmix --load-transformer-probs` on the exact same
held-out `enwik8[18MB:18.5MB]` bytes!
"""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
import zipfile

WORKER_CODE = r'''
import math
import os
import sys
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, "/tmp/hutter-sub100")
from src.model import HutterByteLM, ModelConfig
from src.quantization import apply_rate_distortion_shrinkage, measure_model_weight_bits
from src.scoring import evaluate_hutter_score, nats_to_bpb
from src.train_enwik8 import Muon

def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t0 = time.time()
    raw = np.frombuffer(open("/tmp/enwik8", "rb").read(20_000_000), dtype=np.uint8)
    train_b = raw[:18_000_000].astype(np.int64)
    val_b = raw[18_000_000:20_000_000].astype(np.int64)

    # Exact cmix-neif 2.0 shape: 16L, d=192, d_mlp=1024, 9.21M params, INT4 RD-QAT
    cfg = ModelConfig(
        vocab_size=256,
        d_model=192,
        n_layers=16,
        n_unique_layers=0,
        n_heads=4,
        d_mlp=1024,
        window_size=512,
        linear_layer_ratio=0.75,
        logit_softcap=30.0,
        qat_enabled=True,
        act_quant=True,
        learnable_scale=False,
        entropy_reg=True,
    )
    torch.manual_seed(42)
    model = HutterByteLM(cfg).to(device)

    muon_params, adam_params = [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim == 2 and "emb" not in name and "lm_head" not in name and "decay" not in name:
            muon_params.append(p)
        else:
            adam_params.append(p)

    muon_lr, adam_lr = 0.020, 2.0e-3
    opt_muon = Muon(muon_params, lr=muon_lr, momentum=0.95)
    opt_adam = torch.optim.AdamW(adam_params, lr=adam_lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    prox_strength = 0.0030
    epochs = 2  # 2 epochs of 18M bytes = 36M byte-steps (~16 min on 2xT4, same wall-clock as Shift 2 v2!)
    seq_len = 512
    batch_size = 16

    n_seqs = (len(train_b) - 1) // seq_len
    steps_per_epoch = n_seqs // (batch_size * world_size)
    total_steps = steps_per_epoch * epochs

    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"=== G1 Byte Control (Neif2 9.2M, 16L d=192) on 18MB enwik8 | "
            f"params={n_params:,} | steps/ep={steps_per_epoch} | total_steps={total_steps} ===",
            flush=True,
        )

    ddp_model = DDP(model, device_ids=[local_rank])
    scaler = torch.amp.GradScaler("cuda")
    seq_starts = np.arange(0, n_seqs * seq_len, seq_len, dtype=np.int64)
    offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]

    global_step = 0
    t_train = time.time()
    for ep in range(epochs):
        rng = np.random.default_rng(42 + ep)
        perm = rng.permutation(n_seqs)
        ddp_model.train()
        ep_loss = 0.0
        for step in range(steps_per_epoch):
            global_step += 1
            warmup = max(1, int(0.05 * total_steps))
            if global_step <= warmup:
                lr_mult = global_step / warmup
            else:
                prog = (global_step - warmup) / max(1, total_steps - warmup)
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in opt_muon.param_groups:
                g["lr"] = muon_lr * lr_mult
            for g in opt_adam.param_groups:
                g["lr"] = adam_lr * lr_mult

            idx_start = (step * world_size + rank) * batch_size
            starts = seq_starts[perm[idx_start : idx_start + batch_size]]
            chunk = torch.from_numpy(train_b[starts[:, None] + offsets]).to(device, non_blocking=True)
            x, y = chunk[:, :-1], chunk[:, 1:]

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = ddp_model(x)
                loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(opt_muon)
            scaler.unscale_(opt_adam)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt_muon)
            scaler.step(opt_adam)
            scaler.update()

            if global_step > warmup:
                apply_rate_distortion_shrinkage(model, prox_strength * lr_mult)

            ep_loss += float(loss.item())
            if rank == 0 and (step + 1) % max(1, steps_per_epoch // 4) == 0:
                el = time.time() - t_train
                eta = el * (total_steps - global_step) / max(1, global_step)
                print(
                    f"  ep {ep+1}/{epochs} step {step+1}/{steps_per_epoch} "
                    f"loss={ep_loss/(step+1):.4f} nats/B ({nats_to_bpb(ep_loss/(step+1)):.4f} bpb) | "
                    f"elapsed={el:.0f}s ETA={eta:.0f}s",
                    flush=True,
                )

    dist.barrier()
    dist.destroy_process_group()
    if rank != 0:
        return

    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, "/kaggle/working/g1_byte_neif2.pt")

    model.eval()
    total_nats = 0.0
    val_n_seqs = (len(val_b) - 1) // seq_len
    with torch.no_grad():
        for i in range(0, val_n_seqs, batch_size):
            b_end = min(val_n_seqs, i + batch_size)
            starts = np.arange(i, b_end, dtype=np.int64) * seq_len
            chunk = torch.from_numpy(val_b[starts[:, None] + offsets]).to(device)
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            total_nats += float(F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1), reduction="sum").item())

    eval_bytes = val_n_seqs * seq_len
    val_nats_per_byte = total_nats / eval_bytes
    val_bpb = nats_to_bpb(val_nats_per_byte)
    total_params, avg_bpp = measure_model_weight_bits(model)
    rep = evaluate_hutter_score(val_nats_per_byte, 100_000_000, total_params, avg_bpp)
    print(f"\n=== G1 Byte Control Complete: val={val_bpb:.4f} bpb ({val_nats_per_byte:.4f} nats/B) | {avg_bpp:.3f} b/p | 2x={rep.double_weight_penalty_bytes/1e6:.2f} MB ===", flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    if not os.path.exists("/tmp/hutter-sub100"):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/Giannstavr/hutter-sub100.git", "/tmp/hutter-sub100"],
            check=True,
        )
    if not os.path.exists("/tmp/enwik8"):
        urllib.request.urlretrieve("http://mattmahoney.net/dc/enwik8.zip", "/tmp/enwik8.zip")
        with zipfile.ZipFile("/tmp/enwik8.zip", "r") as zf:
            zf.extractall("/tmp")

    with open("/tmp/g1_byte_worker.py", "w") as f:
        f.write(WORKER_CODE)
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--master_port=29531", "/tmp/g1_byte_worker.py"],
        check=True,
    )


if __name__ == "__main__":
    main()
