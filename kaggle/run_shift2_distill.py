"""Paradigm Shift 2 (Stage 2): Equal-Footprint (~6.6 MB 2x) Huginn Sandwich Looped Battle
with Cached Qwen2.5-1.5B Forward-KL Distillation on 20 MB enwik8 (2xT4 DDP).

Two controlled equal-footprint (~6.6 MB 2x weight budget) modes:
- SHIFT2_MODE="int4_huginn":
    9.2M unique -> 27.5M eff (1 Prelude + 2 Core x 5 + 1 Coda = 12L, d=384, d_mlp=1536),
    INT4 RD-QAT (~2.8 b/p -> ~6.6 MB 2x) + Qwen2.5-1.5B Forward-KL (alpha=0.5).
- SHIFT2_MODE="ternary_huginn_eq":
    15.8M unique -> 47.4M eff (1 Prelude + 2 Core x 5 + 1 Coda = 12L, d=512, d_mlp=2048),
    1.58-bit BitNet b1.58 + SubLN (~1.45 b/p body -> ~6.6 MB 2x EQUAL FOOTPRINT!)
    + Qwen2.5-1.5B Forward-KL (alpha=0.5).
"""

from __future__ import annotations

import os
import subprocess
import sys

SHIFT2_MODE = os.environ.get("SHIFT2_MODE", "int4_huginn")

WORKER_CODE = r'''
import glob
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
from src.distill import sparse_forward_kl_loss
from src.model import HutterByteLM, ModelConfig
from src.quantization import QuantizedLinear, apply_rate_distortion_shrinkage, measure_model_weight_bits
from src.scoring import evaluate_hutter_score, nats_to_bpb
from src.subword_trie import PrefixClosedTrieVocab
from src.train_enwik8 import Muon

MODE = os.environ.get("SHIFT2_MODE", "int4_huginn")
IS_TERNARY = ("ternary" in MODE)

def find_cache_file() -> str:
    candidates = [
        "/kaggle/input/hutter-shift-2-qwen-cache/shift2_qwen15b_v4096_cache.npz",
        "/kaggle/working/shift2_qwen15b_v4096_cache.npz",
    ] + glob.glob("/kaggle/input/**/shift2_qwen15b_v4096_cache.npz", recursive=True)
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not find shift2_qwen15b_v4096_cache.npz in {candidates}")

def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t0 = time.time()
    cache_path = find_cache_file()
    if rank == 0:
        print(f"=== Shift 2 ({MODE.upper()}) loading teacher cache: {cache_path} ===", flush=True)
    cache = np.load(cache_path)
    vocab = PrefixClosedTrieVocab.deserialize(cache["vocab_blob"].tobytes())
    train_toks = cache["train_toks"].astype(np.int64)
    val_toks = cache["val_toks"].astype(np.int64)
    teacher_ids = cache["teacher_ids"]        # (N_train, 8) uint16
    teacher_probs = cache["teacher_probs"]    # (N_train, 8) uint8

    # Equal ~6.6 MB 2x weight footprint architectures:
    # INT4:    d=384, d_mlp=1536, n_heads=6 (~9.2M unique -> 27.5M eff @ ~2.8 b/p -> ~6.6 MB 2x)
    # TERNARY: d=512, d_mlp=2048, n_heads=8 (~15.8M unique -> 47.4M eff @ ~1.65 b/p -> ~6.6 MB 2x)
    d_model = 512 if IS_TERNARY else 384
    d_mlp = 2048 if IS_TERNARY else 1536
    n_heads = 8 if IS_TERNARY else 6

    cfg = ModelConfig(
        vocab_size=vocab.vocab_size,
        d_model=d_model,
        n_layers=12,
        n_unique_layers=4,
        loop_lora_rank=8,
        n_heads=n_heads,
        d_mlp=d_mlp,
        window_size=512,
        linear_layer_ratio=0.75,
        logit_softcap=30.0,
        qat_enabled=True,
        act_quant=True,
        learnable_scale=False,
        entropy_reg=True,
        ternary_qat=IS_TERNARY,
        subln=IS_TERNARY,
        tie_embeddings=True,
        sandwich_loop=True,
        prelude_layers=1,
        coda_layers=1,
        core_loops=5,
    )
    torch.manual_seed(42)
    model = HutterByteLM(cfg).to(device)

    muon_params, adam_params = [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim == 2 and "emb" not in name and "lm_head" not in name and "loop_adapters" not in name and "decay" not in name:
            muon_params.append(p)
        else:
            adam_params.append(p)

    muon_lr = 0.012 if IS_TERNARY else 0.020
    adam_lr = 2.0e-3
    opt_muon = Muon(muon_params, lr=muon_lr, momentum=0.95)
    opt_adam = torch.optim.AdamW(adam_params, lr=adam_lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    prox_strength = 0.0020 if IS_TERNARY else 0.0030
    kd_alpha = 0.50
    epochs = 4
    seq_len = 512
    batch_size = 12 if IS_TERNARY else 16  # keep T4 16GB VRAM safe at d=512

    n_seqs = (len(train_toks) - 1) // seq_len
    steps_per_epoch = n_seqs // (batch_size * world_size)
    total_steps = steps_per_epoch * epochs

    if rank == 0:
        n_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
        aligned_pct = 100.0 * float((teacher_probs.sum(axis=-1) > 0).mean())
        print(
            f"Model: {n_params:,} unique params (Huginn 1+2x5+1=12L, d={d_model}) | "
            f"KD alpha={kd_alpha} ({aligned_pct:.1f}% aligned) | "
            f"steps/ep={steps_per_epoch} | total_steps={total_steps}",
            flush=True,
        )

    ddp_model = DDP(model, device_ids=[local_rank])
    scaler = torch.amp.GradScaler("cuda")
    usable = n_seqs * seq_len
    seq_starts = np.arange(0, usable, seq_len, dtype=np.int64)
    offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]

    global_step = 0
    t_train = time.time()
    for ep in range(epochs):
        rng = np.random.default_rng(42 + ep)
        perm = rng.permutation(n_seqs)
        ddp_model.train()
        ep_hard, ep_soft = 0.0, 0.0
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
            batch_ids = perm[idx_start : idx_start + batch_size]
            starts = seq_starts[batch_ids]
            pos_grid = starts[:, None] + offsets
            chunk = torch.from_numpy(train_toks[pos_grid]).to(device, non_blocking=True)
            x, y = chunk[:, :-1], chunk[:, 1:]
            # Teacher targets correspond to target positions pos_grid[:, 1:]
            tgt_pos = pos_grid[:, 1:]
            t_ids = torch.from_numpy(teacher_ids[tgt_pos].astype(np.int64)).to(device, non_blocking=True)
            t_pr = torch.from_numpy(teacher_probs[tgt_pos]).to(device, non_blocking=True)

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = ddp_model(x)
                loss, hard_ce, soft_kl = sparse_forward_kl_loss(
                    logits, y, t_ids, t_pr, alpha=kd_alpha, temperature=1.0
                )

            scaler.scale(loss).backward()
            scaler.unscale_(opt_muon)
            scaler.unscale_(opt_adam)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt_muon)
            scaler.step(opt_adam)
            scaler.update()

            if global_step > warmup:
                apply_rate_distortion_shrinkage(model, prox_strength * lr_mult)

            ep_hard += float(hard_ce.item())
            ep_soft += float(soft_kl.item())
            if rank == 0 and (step + 1) % max(1, steps_per_epoch // 4) == 0:
                el = time.time() - t_train
                eta = el * (total_steps - global_step) / max(1, global_step)
                print(
                    f"  ep {ep+1}/{epochs} step {step+1}/{steps_per_epoch} "
                    f"hard={ep_hard/(step+1):.4f} soft_kl={ep_soft/(step+1):.4f} | "
                    f"elapsed={el:.0f}s ETA={eta:.0f}s",
                    flush=True,
                )

    dist.barrier()
    dist.destroy_process_group()
    if rank != 0:
        return

    # Save trained student checkpoint for future Shift 3 / cmix tests!
    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, f"/kaggle/working/shift2_{MODE}.pt")

    # Exact Evaluation on held-out 2MB val
    model.eval()
    total_nats = 0.0
    val_n_seqs = (len(val_toks) - 1) // seq_len
    with torch.no_grad():
        for i in range(0, val_n_seqs, batch_size):
            b_end = min(val_n_seqs, i + batch_size)
            starts = np.arange(i, b_end, dtype=np.int64) * seq_len
            chunk = torch.from_numpy(val_toks[starts[:, None] + offsets]).to(device)
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            nll = F.cross_entropy(logits.float().reshape(-1, vocab.vocab_size), y.reshape(-1), reduction="sum")
            total_nats += float(nll.item())

    eval_bytes = sum(len(vocab.tokens[t]) for t in val_toks[: val_n_seqs * seq_len + 1]) - len(vocab.tokens[val_toks[0]])
    val_nats_per_byte = total_nats / eval_bytes
    val_bpb = nats_to_bpb(val_nats_per_byte)

    total_params, avg_bpp = measure_model_weight_bits(model)
    vocab_bytes = vocab.compressed_size_bytes()
    rep = evaluate_hutter_score(
        val_nats_per_byte=val_nats_per_byte,
        stream_bytes=100_000_000,
        num_params=total_params,
        bits_per_param=avg_bpp,
    )
    wt2x_mb = (rep.double_weight_penalty_bytes + 2 * vocab_bytes) / 1e6
    enwik9_proj_mb = (val_bpb * 1_000_000_000 / 8.0) / 1e6 + wt2x_mb

    print("\n" + "=" * 72, flush=True)
    print(f"SHIFT 2 RESULT: {MODE.upper()} (Huginn 1+2x5+1 + Qwen2.5-1.5B KL)", flush=True)
    print("=" * 72, flush=True)
    print(f"Held-Out Val NLL:          {val_nats_per_byte:.4f} nats/B  ({val_bpb:.4f} bpb)", flush=True)
    print(f"Model ({total_params/1e6:.2f}M unique):      {avg_bpp:.3f} b/p | 2x_wt={wt2x_mb:.2f} MB", flush=True)
    print(f"100 MB MDL Total:          {(rep.total_effective_bytes + 2*vocab_bytes)/1e6:.2f} MB", flush=True)
    print(f"1 GB enwik9 Stream+2xWt:   {enwik9_proj_mb:.2f} MB", flush=True)
    print(f"--- Reference Baselines (same 20MB 4-ep protocol) ---", flush=True)
    print(f"  Neif2_RD0030 (Byte 9.2M):         1.5471 bpb | 2x=5.14 MB | enwik9=198.5 MB", flush=True)
    print(f"  Shift 1 Ternary (9.2M, hard CE):  1.5531 bpb | 2x=4.27 MB | enwik9=198.4 MB", flush=True)
    print(f"  Shift 1 INT4    (9.2M, hard CE):  1.4683 bpb | 2x=6.61 MB | enwik9=190.1 MB", flush=True)
    print(f"  THIS RUN ({MODE}):         {val_bpb:.4f} bpb | 2x={wt2x_mb:.2f} MB | enwik9={enwik9_proj_mb:.2f} MB", flush=True)
    print(f"Total elapsed: {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    if not os.path.exists("/tmp/hutter-sub100"):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/Giannstavr/hutter-sub100.git", "/tmp/hutter-sub100"],
            check=True,
        )
    with open("/tmp/shift2_worker.py", "w") as f:
        f.write(WORKER_CODE)
    env = os.environ.copy()
    env["SHIFT2_MODE"] = SHIFT2_MODE
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--nproc_per_node=2", "--master_port=29523",
        "/tmp/shift2_worker.py",
    ]
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
