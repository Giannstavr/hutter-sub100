"""Kaggle 2xT4 DDP benchmark for Paradigm Shift 1:
Prepended-Space Prefix-Closed Trie (V=4096) + 1.58-bit Ternary (BitNet b1.58 2B4T)
vs INT4 RD-QAT on Looped-Wide (4x3 = 12L, d=384, d_mlp=1536, tie_embeddings=True).

Exact apples-to-apples 20 MB enwik8 (18 MB train / 2 MB val, 4 epochs MDL) benchmark
against B0 (9.048 MB), E01c (7.552 MB), Exp B (7.032 MB), and Neif2_RD0030 (1.5471 bpb).
"""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
import zipfile

SHIFT1_MODE = os.environ.get("SHIFT1_MODE", "ternary")  # "ternary" or "int4"

TRAIN_WORKER_CODE = r'''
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
from src.quantization import QuantizedLinear, apply_rate_distortion_shrinkage, measure_model_weight_bits
from src.scoring import evaluate_hutter_score, nats_to_bpb
from src.subword_trie import PrefixClosedTrieVocab, TrieByteMarginalizer
from src.train_enwik8 import Muon

MODE = os.environ.get("SHIFT1_MODE", "ternary")
IS_TERNARY = (MODE == "ternary")

def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t0 = time.time()
    raw_bytes = open("/tmp/enwik8", "rb").read(20_000_000)
    train_bytes = raw_bytes[:18_000_000]
    val_bytes = raw_bytes[18_000_000:20_000_000]

    vocab_path = "/tmp/trie_v4096.bin"
    if rank == 0:
        print(f"=== Shift 1 ({MODE.upper()}) on 20MB enwik8 (2xT4 DDP) ===", flush=True)
        print("Building Prepended-Space Prefix-Closed Trie V=4096 on 3MB train sample...", flush=True)
        vocab = PrefixClosedTrieVocab.train(
            train_bytes[:3_000_000], vocab_size=4096, max_token_len=10, batch_add=128, verbose=True
        )
        assert vocab.verify_prefix_closed(), "Prefix-closed check failed!"
        with open(vocab_path, "wb") as f:
            f.write(vocab.serialize())
        print(f"Vocab built in {time.time()-t0:.1f}s | LZMA size={vocab.compressed_size_bytes():,} B", flush=True)
    dist.barrier()
    vocab = PrefixClosedTrieVocab.deserialize(open(vocab_path, "rb").read())

    # Encode full 18MB train and 2MB val
    t_enc = time.time()
    train_toks = np.asarray(vocab.encode(train_bytes), dtype=np.int64)
    val_toks = np.asarray(vocab.encode(val_bytes), dtype=np.int64)
    if rank == 0:
        assert vocab.decode(val_toks.tolist()) == val_bytes, "VAL LOSSLESS ROUNDTRIP FAILED!"
        print(
            f"Encoded in {time.time()-t_enc:.1f}s | "
            f"train_toks={len(train_toks):,} ({len(train_bytes)/len(train_toks):.3f} B/tok) | "
            f"val_toks={len(val_toks):,} ({len(val_bytes)/len(val_toks):.3f} B/tok) | LOSSLESS=EXACT",
            flush=True,
        )

    # Model config: 4 unique x 3 loops = 12 effective layers, d=384, d_mlp=1536, tied V=4096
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
        ternary_qat=IS_TERNARY,
        subln=IS_TERNARY,
        tie_embeddings=True,
    )
    torch.manual_seed(42)
    model = HutterByteLM(cfg).to(device)

    # Deduplicated Muon (2D hidden body) + AdamW (tied emb/head, norms, decay, LoRA)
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

    # Slightly gentler Muon LR for 1.58-bit STE stability (per BitNet + Muon literature)
    muon_lr = 0.012 if IS_TERNARY else 0.020
    adam_lr = 2.0e-3
    opt_muon = Muon(muon_params, lr=muon_lr, momentum=0.95)
    opt_adam = torch.optim.AdamW(adam_params, lr=adam_lr, betas=(0.9, 0.95), weight_decay=0.01)

    prox_strength = 0.0020 if IS_TERNARY else 0.0030
    epochs = 4
    seq_len = 512
    batch_size = 16  # per GPU -> 32 global = 16,384 tokens/step (~48 KB text/step!)

    n_seqs = (len(train_toks) - 1) // seq_len
    steps_per_epoch = n_seqs // (batch_size * world_size)
    total_steps = steps_per_epoch * epochs

    if rank == 0:
        n_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
        print(
            f"Model: {n_params:,} unique params (3x looped -> ~{n_params*3/1e6:.1f}M eff) | "
            f"muon_params={sum(p.numel() for p in muon_params):,} | "
            f"steps/ep={steps_per_epoch} | total_steps={total_steps}",
            flush=True,
        )

    ddp_model = DDP(model, device_ids=[local_rank])
    scaler = torch.amp.GradScaler("cuda")

    # Reshape train tokens into (n_seqs, seq_len + 1)
    usable = n_seqs * seq_len
    seq_starts = np.arange(0, usable, seq_len, dtype=np.int64)

    global_step = 0
    t_train = time.time()
    for ep in range(epochs):
        rng = np.random.default_rng(42 + ep)
        perm = rng.permutation(n_seqs)
        ddp_model.train()
        ep_loss = 0.0
        for step in range(steps_per_epoch):
            global_step += 1
            # Cosine LR schedule with 5% linear warmup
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
            # Build (B, seq_len + 1) tensor
            offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
            chunk = torch.from_numpy(train_toks[starts[:, None] + offsets]).to(device, non_blocking=True)
            x, y = chunk[:, :-1], chunk[:, 1:]

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = ddp_model(x)
                loss = F.cross_entropy(logits.reshape(-1, vocab.vocab_size), y.reshape(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(opt_muon)
            scaler.unscale_(opt_adam)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt_muon)
            scaler.step(opt_adam)
            scaler.update()

            # Decoupled proximal RD shrinkage (ramped after warmup)
            if global_step > warmup:
                apply_rate_distortion_shrinkage(model, prox_strength * lr_mult)

            ep_loss += float(loss.item())
            if rank == 0 and (step + 1) % max(1, steps_per_epoch // 4) == 0:
                elapsed = time.time() - t_train
                eta = elapsed * (total_steps - global_step) / max(1, global_step)
                print(
                    f"  ep {ep+1}/{epochs} step {step+1}/{steps_per_epoch} "
                    f"loss={ep_loss/(step+1):.4f} nats/tok | "
                    f"elapsed={elapsed:.0f}s ETA={eta:.0f}s",
                    flush=True,
                )

    # IMPORTANT: Destroy DDP BEFORE rank-0 evaluation to avoid NCCL timeout!
    dist.barrier()
    dist.destroy_process_group()

    if rank != 0:
        return

    # === Exact Evaluation on full 2MB held-out val ===
    model.eval()
    total_nats = 0.0
    total_toks_eval = 0
    val_n_seqs = (len(val_toks) - 1) // seq_len
    with torch.no_grad():
        for i in range(0, val_n_seqs, batch_size):
            b_end = min(val_n_seqs, i + batch_size)
            starts = np.arange(i, b_end, dtype=np.int64) * seq_len
            offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
            chunk = torch.from_numpy(val_toks[starts[:, None] + offsets]).to(device)
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            nll = F.cross_entropy(logits.float().reshape(-1, vocab.vocab_size), y.reshape(-1), reduction="sum")
            total_nats += float(nll.item())
            total_toks_eval += int(y.numel())

    # Exact byte count covered by those evaluated tokens (excluding first token of each chunk)
    eval_bytes = sum(len(vocab.tokens[t]) for t in val_toks[: val_n_seqs * seq_len + 1]) - len(vocab.tokens[val_toks[0]])
    val_nats_per_byte = total_nats / eval_bytes
    val_bpb = nats_to_bpb(val_nats_per_byte)

    # Breakdown of weight bits: ternary body vs INT4 tied head vs norms/LoRA
    body_params, body_bits = 0, 0.0
    head_params, head_bits = 0, 0.0
    zero_fracs = []
    for name, m in model.named_modules():
        if isinstance(m, QuantizedLinear):
            n, bpp = m.empirical_weight_bits()
            if m.ternary_mode:
                body_params += n
                body_bits += n * bpp
                # Zero fraction
                from src.quantization import quantize_ternary_absmean
                _, qi = quantize_ternary_absmean(m.weight, m.weight_scale)
                zero_fracs.append(float((qi == 0).float().mean().item()))
            else:
                head_params += n
                head_bits += n * bpp

    total_params, avg_bpp = measure_model_weight_bits(model)
    vocab_bytes = vocab.compressed_size_bytes()
    rep = evaluate_hutter_score(
        val_nats_per_byte=val_nats_per_byte,
        stream_bytes=100_000_000,  # 100 MB enwik8 scale for direct comparison!
        num_params=total_params,
        bits_per_param=avg_bpp,
    )
    total_with_vocab_mb = (rep.total_effective_bytes + 2 * vocab_bytes) / 1e6

    # Also verify Zero-Speculation Online TrieByteMarginalizer on first 40 KB of val!
    # Using a simple online adaptive order-0/order-1 byte prior for internal boundaries
    marg = TrieByteMarginalizer(vocab)
    # Build causal order-1 byte counts from train_bytes[:1_000_000] as simple boundary prior
    bg_cnt = np.ones((256, 256), dtype=np.float64)
    tb_arr = np.frombuffer(train_bytes[:1_000_000], dtype=np.uint8)
    np.add.at(bg_cnt, (tb_arr[:-1], tb_arr[1:]), 1.0)
    bg_probs = bg_cnt / bg_cnt.sum(axis=1, keepdims=True)

    # Precompute exact Transformer token distributions on first 16 chunks (8192 tokens ~ 24 KB)
    probe_toks = val_toks[: 512 * 16 + 1]
    probe_probs = []
    with torch.no_grad():
        for c_idx in range(16):
            x_c = torch.from_numpy(probe_toks[c_idx * 512 : (c_idx + 1) * 512]).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(x_c)[0].float()
            pr = F.softmax(lg, dim=-1).cpu().numpy()
            probe_probs.append(pr)
    probe_probs = np.concatenate(probe_probs, axis=0)  # (8192, V)

    # Walk byte-by-byte through the exact bytes of probe_toks[1:4001] (~12 KB)
    probe_bytes = vocab.decode(probe_toks[1:4001].tolist())
    marg = TrieByteMarginalizer(vocab)
    marg.set_token_probs(probe_probs[0])
    tok_cursor = 1
    byte_nll_bits = 0.0
    prev_b = vocab.tokens[probe_toks[0]][-1]
    for b in probe_bytes:
        p_b = marg.predict_next_byte(boundary_prior=bg_probs[prev_b])
        byte_nll_bits += -math.log2(max(float(p_b[b]), 1e-12))
        emitted = marg.advance_byte(b)
        for _tid in emitted:
            if tok_cursor < len(probe_probs):
                marg.set_token_probs(probe_probs[tok_cursor])
                tok_cursor += 1
        prev_b = b
    online_trie_bpb = byte_nll_bits / len(probe_bytes)
    tok_probe_nats = sum(
        -math.log(max(float(probe_probs[k, probe_toks[k + 1]]), 1e-12))
        for k in range(4000)
    )
    tok_probe_bpb = (tok_probe_nats / math.log(2.0)) / len(probe_bytes)

    print("\n" + "=" * 72, flush=True)
    print(f"SHIFT 1 RESULT: {MODE.upper()} + Looped-Wide (4x3 d=384) + Trie V=4096", flush=True)
    print("=" * 72, flush=True)
    print(f"Token-level Val NLL:        {val_nats_per_byte:.4f} nats/B  ({val_bpb:.4f} bpb)", flush=True)
    print(f"Online Trie-Byte Probe:     {online_trie_bpb:.4f} bpb (vs token-level {tok_probe_bpb:.4f} bpb on same 12KB; gap={online_trie_bpb - tok_probe_bpb:+.4f} bpb)", flush=True)
    if body_params > 0:
        print(f"Ternary Body ({body_params/1e6:.2f}M):       {body_bits/body_params:.3f} b/p  (mean zero_frac={100*np.mean(zero_fracs):.1f}%)", flush=True)
    if head_params > 0:
        print(f"INT4 Head/Other ({head_params/1e6:.2f}M):   {head_bits/head_params:.3f} b/p", flush=True)
    print(f"Overall Model ({total_params/1e6:.2f}M):     {avg_bpp:.3f} b/p | 1x={(total_params*avg_bpp/8)/1e6:.3f} MB | 2x={rep.double_weight_penalty_bytes/1e6:.3f} MB", flush=True)
    print(f"Trie Vocab LZMA:            {vocab_bytes:,} B (2x={2*vocab_bytes/1e6:.4f} MB)", flush=True)
    print(f"--- 100 MB enwik8 Hutter MDL Comparison (20MB 4-ep protocol) ---", flush=True)
    print(f"  B0  (Byte INT4 3.3M):     val=1.969 bpb | 2x_wt=3.19 MB | TOTAL=27.80 MB (ref 20MB->9.048 MB)", flush=True)
    print(f"  Exp B (Byte Loop 4.4M):   val=1.752 bpb | 2x_wt=2.65 MB | TOTAL=24.55 MB (ref 20MB->7.032 MB)", flush=True)
    print(f"  Neif2_RD0030 (Byte 9.2M): val=1.547 bpb | 2x_wt=5.14 MB | TOTAL=24.48 MB (ref 20MB->9.01 MB)", flush=True)
    print(f"  THIS RUN ({MODE.upper()}):       val={val_bpb:.4f} bpb | 2x_wt={(rep.double_weight_penalty_bytes+2*vocab_bytes)/1e6:.2f} MB | TOTAL_100M={total_with_vocab_mb:.2f} MB | TOTAL_20M={(val_bpb*20e6/8 + rep.double_weight_penalty_bytes + 2*vocab_bytes)/1e6:.3f} MB", flush=True)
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
    if not os.path.exists("/tmp/enwik8"):
        print("Downloading enwik8.zip...", flush=True)
        urllib.request.urlretrieve("http://mattmahoney.net/dc/enwik8.zip", "/tmp/enwik8.zip")
        with zipfile.ZipFile("/tmp/enwik8.zip", "r") as zf:
            zf.extractall("/tmp")

    with open("/tmp/shift1_worker.py", "w") as f:
        f.write(TRAIN_WORKER_CODE)

    env = os.environ.copy()
    env["SHIFT1_MODE"] = SHIFT1_MODE
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--nproc_per_node=2", "--master_port=29517",
        "/tmp/shift1_worker.py",
    ]
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
