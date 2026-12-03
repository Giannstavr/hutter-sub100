"""Paradigm Shift 2 v2: Tail-Safe, Confidence-Weighted, Annealed Qwen2.5-1.5B Forward-KL
on our #1 Shift 1 architecture (4x3 uniform INT4 RD-QAT, d=384, V=4096).

Exact 100% apples-to-apples comparison against Shift 1 INT4 (1.4683 bpb, 6.61 MB 2x):
- IDENTICAL 4x3 uniform looping (9.18M unique -> 27.5M eff)
- IDENTICAL V=4096 Trie, 20MB enwik8 split, 4 epochs, Muon + AdamW, prox_rd=0.0030
- ONLY change: Tail-safe confidence-weighted Qwen2.5-1.5B Forward-KL (alpha=0.35 -> 0.0
  annealed over the final 25% of training so final calibration is 100% exact lossless CE!)
"""

from __future__ import annotations

import os
import subprocess
import sys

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
from src.distill import tail_safe_forward_kl_loss
from src.model import HutterByteLM, ModelConfig
from src.quantization import apply_rate_distortion_shrinkage, measure_model_weight_bits
from src.scoring import evaluate_hutter_score, nats_to_bpb
from src.subword_trie import PrefixClosedTrieVocab
from src.train_enwik8 import Muon

def find_cache_file() -> str:
    candidates = [
        "/kaggle/input/hutter-shift-2-qwen-cache/shift2_qwen15b_v4096_cache.npz",
    ] + glob.glob("/kaggle/input/**/shift2_qwen15b_v4096_cache.npz", recursive=True)
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not find cache in {candidates}")

def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t0 = time.time()
    cache = np.load(find_cache_file())
    vocab = PrefixClosedTrieVocab.deserialize(cache["vocab_blob"].tobytes())
    train_toks = cache["train_toks"].astype(np.int64)
    val_toks = cache["val_toks"].astype(np.int64)
    teacher_ids = cache["teacher_ids"]
    teacher_probs = cache["teacher_probs"]

    # EXACT Shift 1 INT4 architecture (4x3 uniform, d=384, d_mlp=1536)
    cfg = ModelConfig(
        vocab_size=vocab.vocab_size,
        d_model=384,
        n_layers=12,
        n_unique_layers=4,
        loop_lora_rank=8,
        n_heads=6,
        d_mlp=1536,
        window_size=512,
        linear_layer_ratio=0.75,
        logit_softcap=30.0,
        qat_enabled=True,
        act_quant=True,
        learnable_scale=False,
        entropy_reg=True,
        ternary_qat=False,
        subln=False,
        tie_embeddings=True,
        sandwich_loop=False,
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

    muon_lr, adam_lr = 0.020, 2.0e-3
    opt_muon = Muon(muon_params, lr=muon_lr, momentum=0.95)
    opt_adam = torch.optim.AdamW(adam_params, lr=adam_lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    prox_strength = 0.0030
    kd_alpha_max = 0.35
    epochs = 4
    seq_len = 512
    batch_size = 16

    n_seqs = (len(train_toks) - 1) // seq_len
    steps_per_epoch = n_seqs // (batch_size * world_size)
    total_steps = steps_per_epoch * epochs

    if rank == 0:
        print(
            f"=== Shift 2 v2: 4x3 INT4 + Tail-Safe Annealed Qwen2.5-1.5B KD (alpha {kd_alpha_max}->0) ===",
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

            # Anneal KD alpha -> 0 over final 25% of training for exact lossless calibration!
            frac = global_step / total_steps
            if frac <= 0.75:
                cur_alpha = kd_alpha_max
            else:
                cur_alpha = kd_alpha_max * max(0.0, (1.0 - frac) / 0.25)

            idx_start = (step * world_size + rank) * batch_size
            starts = seq_starts[perm[idx_start : idx_start + batch_size]]
            pos_grid = starts[:, None] + offsets
            chunk = torch.from_numpy(train_toks[pos_grid]).to(device, non_blocking=True)
            x, y = chunk[:, :-1], chunk[:, 1:]
            tgt_pos = pos_grid[:, 1:]
            t_ids = torch.from_numpy(teacher_ids[tgt_pos].astype(np.int64)).to(device, non_blocking=True)
            t_pr = torch.from_numpy(teacher_probs[tgt_pos]).to(device, non_blocking=True)

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = ddp_model(x)
                loss, hard_ce, soft_kl = tail_safe_forward_kl_loss(
                    logits, y, t_ids, t_pr, alpha=cur_alpha, temperature=1.0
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
                    f"  ep {ep+1}/{epochs} step {step+1}/{steps_per_epoch} alpha={cur_alpha:.2f} "
                    f"hard={ep_hard/(step+1):.4f} soft_kl={ep_soft/(step+1):.4f} | "
                    f"elapsed={el:.0f}s ETA={eta:.0f}s",
                    flush=True,
                )

    dist.barrier()
    dist.destroy_process_group()
    if rank != 0:
        return

    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, "/kaggle/working/shift2_v2_int4.pt")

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
            total_nats += float(F.cross_entropy(logits.float().reshape(-1, vocab.vocab_size), y.reshape(-1), reduction="sum").item())

    eval_bytes = sum(len(vocab.tokens[t]) for t in val_toks[: val_n_seqs * seq_len + 1]) - len(vocab.tokens[val_toks[0]])
    val_nats_per_byte = total_nats / eval_bytes
    val_bpb = nats_to_bpb(val_nats_per_byte)

    total_params, avg_bpp = measure_model_weight_bits(model)
    vocab_bytes = vocab.compressed_size_bytes()
    rep = evaluate_hutter_score(val_nats_per_byte, 100_000_000, total_params, avg_bpp)
    wt2x_mb = (rep.double_weight_penalty_bytes + 2 * vocab_bytes) / 1e6
    enwik9_proj_mb = (val_bpb * 1_000_000_000 / 8.0) / 1e6 + wt2x_mb

    print("\n" + "=" * 72, flush=True)
    print("SHIFT 2 v2 RESULT: 4x3 INT4 + Tail-Safe Annealed Qwen2.5-1.5B KD", flush=True)
    print("=" * 72, flush=True)
    print(f"Held-Out Val NLL:          {val_nats_per_byte:.4f} nats/B  ({val_bpb:.4f} bpb)", flush=True)
    print(f"Model ({total_params/1e6:.2f}M unique):      {avg_bpp:.3f} b/p | 2x_wt={wt2x_mb:.2f} MB", flush=True)
    print(f"100 MB MDL Total:          {(rep.total_effective_bytes + 2*vocab_bytes)/1e6:.2f} MB", flush=True)
    print(f"1 GB enwik9 Stream+2xWt:   {enwik9_proj_mb:.2f} MB", flush=True)
    print(f"--- Direct Apples-to-Apples vs Shift 1 INT4 (identical 4x3 model!) ---", flush=True)
    print(f"  Shift 1 INT4 (hard CE):   1.4683 bpb | 2x=6.61 MB | enwik9=190.10 MB", flush=True)
    print(f"  Shift 2 v2 (Clean KD):    {val_bpb:.4f} bpb | 2x={wt2x_mb:.2f} MB | enwik9={enwik9_proj_mb:.2f} MB (delta={val_bpb - 1.4683:+.4f} bpb)", flush=True)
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
    with open("/tmp/shift2_v2_worker.py", "w") as f:
        f.write(WORKER_CODE)
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--master_port=29527", "/tmp/shift2_v2_worker.py"],
        check=True,
    )


if __name__ == "__main__":
    main()
