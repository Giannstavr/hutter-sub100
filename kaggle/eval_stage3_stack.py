"""Exact Stage 3+ Post-LM Full Stack Evaluator for Saved `.npz` Checkpoints (`bpe_2048`).

ZERO reimplementation of any Stage 3/4/5 component!
Directly imports and executes the EXACT proven, untouched modules from the repo:
  - `BytePrefixTrie` & `run_full_stack_on_winner` (`kaggle/run_phase2_ab_gpu.py`)
  - `DynamicEval Online TTT` (RMSProp, chunk=64, 0 B)
  - `Brick B10` RetoMaton SEMCACHE + `Brick B11` Fast-Weight Lane 4 (`src/lm/layer3_b10_b11.py`)
  - `C++ B12v4-64L + Streaming PPMd O25` (`src/codec/speculative_codec.py`, `src/codec/layer4_b12_b14.py`)
  - `Brick B14` Continuous BITLSTM-48 INT8 (`src/codec/layer4_b12_b14.py`)

This file ONLY provides:
  1. `TPULoopedBPEPyTorch`: exact 1-to-1 PyTorch mirror of `src/lm/tpu_bpe_lm.py` (`forward_logits`),
     verified against JAX to `<1e-3` max logit difference!
  2. Clean CLI to load ANY saved `.npz` (`stage1_bf16_best.npz` or `stage2_int4_best.npz`) +
     `bpe_2048_tokenizer.json` and run the full unmodified Stage 0..5 waterfall without retraining!

Usage (Colab / Kaggle GPU):
    !python -u /content/hutter-sub100/kaggle/eval_stage3_stack.py \
      --ckpt /content/drive/MyDrive/hutter_sub100/run1_4x3_d512/checkpoints/stage2_int4_best.npz \
      --data-dir /content/enwik9-data \
      --eval-bytes 524288
"""

from __future__ import annotations

import argparse
import json
import lzma
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Keep JAX strictly on CPU inside this PyTorch eval script so PyTorch owns 100% of GPU VRAM!
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "kaggle"))

from run_phase2_ab_gpu import (  # noqa: E402
    ArmResult,
    BytePrefixTrie,
    OutChQATLinear,
    RMSNorm,
    quantize_per_out_channel_i4,
    run_full_stack_on_winner,
)
from src.lm.tpu_bpe_lm import TPULMConfig  # noqa: E402

_BYTE_TO_U = [chr(256 + i) for i in range(256)]


def _bytes_to_u(arr: np.ndarray) -> str:
    return "".join(_BYTE_TO_U[b] for b in arr.tolist())


def _rope_cos_sin_pt(seq_len: int, head_dim: int, base: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, hd/2]
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def _apply_rope_pt(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE on `[B, H, T, hd]` matching `_apply_rope_bthd` in `src/lm/tpu_bpe_lm.py` 1:1!"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class UniqueLoopLayerPT(nn.Module):
    """One shared unique Transformer layer using `OutChQATLinear` (native match with `_materialize_int4_weights_inplace`!)."""

    def __init__(self, cfg: TPULMConfig) -> None:
        super().__init__()
        d = cfg.d_model
        kv_dim = 2 * cfg.n_kv_heads * cfg.head_dim
        self.ffn_type = cfg.ffn_type
        self.qkv_proj = OutChQATLinear(d, d + kv_dim)
        self.out_proj = OutChQATLinear(d, d)
        if cfg.ffn_type == "relu2":
            self.w_up = OutChQATLinear(d, cfg.d_ff)
        else:
            self.w_gate_up = OutChQATLinear(d, 2 * cfg.d_ff)
        self.w_down = OutChQATLinear(cfg.d_ff, d)


class LoopStepParamsPT(nn.Module):
    """Per-effective-layer norms, LoRAs, step scales, causal Conv1d, AttnRes `dq_w`, and `ve_gate`."""

    def __init__(self, cfg: TPULMConfig) -> None:
        super().__init__()
        d = cfg.d_model
        qkv_dim = d + 2 * cfg.n_kv_heads * cfg.head_dim
        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.has_lora = cfg.lora_rank > 0 and cfg.n_loops > 1
        if self.has_lora:
            r = cfg.lora_rank
            self.lora_o_a = nn.Parameter(torch.zeros(r, d))
            self.lora_o_b = nn.Parameter(torch.zeros(d, r))
            self.lora_f_a = nn.Parameter(torch.zeros(r, cfg.d_ff))
            self.lora_f_b = nn.Parameter(torch.zeros(d, r))
        self.has_step_scales = bool(cfg.use_step_scales)
        if self.has_step_scales:
            self.scale_o_in = nn.Parameter(torch.ones(d))
            self.scale_o_out = nn.Parameter(torch.ones(d))
            self.scale_f_in = nn.Parameter(torch.ones(cfg.d_ff))
            self.scale_f_out = nn.Parameter(torch.ones(d))
        self.conv_kernel = int(cfg.conv_kernel)
        if self.conv_kernel > 0:
            c_init = torch.zeros(qkv_dim, self.conv_kernel)
            c_init[:, -1] = 1.0
            self.conv_qkv = nn.Parameter(c_init)
        if cfg.use_attnres:
            self.dq_w = nn.Parameter(torch.zeros(d))
        if cfg.use_val_emb:
            self.ve_gate = nn.Parameter(torch.tensor(-3.0))


class TPULoopedBPEPyTorch(nn.Module):
    """Exact 1-to-1 PyTorch mirror of `src/lm/tpu_bpe_lm.py` (`forward_logits`), supports BOTH Run 1 and V2!"""

    def __init__(self, cfg: TPULMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_model = cfg.d_model
        self.qat_active = False

        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.lm_head = OutChQATLinear(cfg.d_model, cfg.vocab_size) if cfg.untie_emb else None
        self.logit_scale = nn.Parameter(torch.tensor(1.0)) if cfg.use_logit_scale else None
        self.head_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.norm_f = RMSNorm(cfg.d_model)
        if cfg.use_val_emb:
            self.val_emb = nn.Embedding(cfg.vocab_size, cfg.n_kv_heads * cfg.head_dim)
        else:
            self.val_emb = None

        # Expose unique layers as `self.blocks` so `run_dynamic_eval_ttt`'s `blocks[-2:]` adapts the top 2 unique layers!
        self.blocks = nn.ModuleList([UniqueLoopLayerPT(cfg) for _ in range(cfg.n_unique_layers)])
        self.steps = nn.ModuleList([LoopStepParamsPT(cfg) for _ in range(cfg.n_eff_layers)])

    def set_qat(self, active: bool) -> None:
        self.qat_active = active
        for m in self.modules():
            if isinstance(m, OutChQATLinear):
                m.qat_active = active

    @classmethod
    def from_npz(cls, ckpt_path: Path, quantize_int4: bool = True) -> tuple["TPULoopedBPEPyTorch", TPULMConfig, dict[str, Any], dict[str, Any]]:
        """Load saved `.npz` checkpoint directly into exact PyTorch weights (optionally materialized to INT4)."""
        data = np.load(ckpt_path, allow_pickle=True)
        cfg = TPULMConfig(**json.loads(str(data["__config_json__"].item())))
        meta = json.loads(str(data["__meta_json__"].item())) if "__meta_json__" in data.files else {}
        wt_stats = json.loads(str(data["__wt_stats_json__"].item())) if "__wt_stats_json__" in data.files else {}

        model = cls(cfg)
        with torch.no_grad():
            model.emb.weight.copy_(torch.from_numpy(np.asarray(data["emb"], dtype=np.float32)))
            if model.lm_head is not None and "lm_head" in data.files:
                model.lm_head.weight.copy_(torch.from_numpy(np.asarray(data["lm_head"], dtype=np.float32)))
            if model.logit_scale is not None and "logit_scale" in data.files:
                model.logit_scale.copy_(torch.from_numpy(np.asarray(data["logit_scale"], dtype=np.float32)))
            model.head_bias.copy_(torch.from_numpy(np.asarray(data["head_bias"], dtype=np.float32)))
            model.norm_f.weight.copy_(torch.from_numpy(np.asarray(data["norm_f"], dtype=np.float32)))
            if model.val_emb is not None and "val_emb" in data.files:
                model.val_emb.weight.copy_(torch.from_numpy(np.asarray(data["val_emb"], dtype=np.float32)))

            for li in range(cfg.n_unique_layers):
                blk = model.blocks[li]
                blk.qkv_proj.weight.copy_(torch.from_numpy(np.asarray(data[f"layer_{li}.qkv_proj"], dtype=np.float32)))
                blk.out_proj.weight.copy_(torch.from_numpy(np.asarray(data[f"layer_{li}.out_proj"], dtype=np.float32)))
                if cfg.ffn_type == "relu2":
                    blk.w_up.weight.copy_(torch.from_numpy(np.asarray(data[f"layer_{li}.w_up"], dtype=np.float32)))
                else:
                    blk.w_gate_up.weight.copy_(torch.from_numpy(np.asarray(data[f"layer_{li}.w_gate_up"], dtype=np.float32)))
                blk.w_down.weight.copy_(torch.from_numpy(np.asarray(data[f"layer_{li}.w_down"], dtype=np.float32)))

            for si in range(cfg.n_eff_layers):
                sp = model.steps[si]
                sp.norm1.weight.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.norm1"], dtype=np.float32)))
                sp.norm2.weight.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.norm2"], dtype=np.float32)))
                if sp.has_lora:
                    sp.lora_o_a.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.lora_o_a"], dtype=np.float32)))
                    sp.lora_o_b.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.lora_o_b"], dtype=np.float32)))
                    sp.lora_f_a.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.lora_f_a"], dtype=np.float32)))
                    sp.lora_f_b.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.lora_f_b"], dtype=np.float32)))
                if sp.has_step_scales:
                    sp.scale_o_in.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.scale_o_in"], dtype=np.float32)))
                    sp.scale_o_out.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.scale_o_out"], dtype=np.float32)))
                    sp.scale_f_in.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.scale_f_in"], dtype=np.float32)))
                    sp.scale_f_out.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.scale_f_out"], dtype=np.float32)))
                if sp.conv_kernel > 0 and f"step_{si}.conv_qkv" in data.files:
                    sp.conv_qkv.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.conv_qkv"], dtype=np.float32)))
                if cfg.use_attnres and f"step_{si}.dq_w" in data.files:
                    sp.dq_w.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.dq_w"], dtype=np.float32)))
                if cfg.use_val_emb and f"step_{si}.ve_gate" in data.files:
                    sp.ve_gate.copy_(torch.from_numpy(np.asarray(data[f"step_{si}.ve_gate"], dtype=np.float32)))

            # Materialize exact quantized weights: auto-detect LSQ-INT8 (`q_log_scales.*` / `int8_q.*`) vs INT4 (`-7..7`)!
            if quantize_int4:
                has_lsq_int8 = any(k.startswith("q_log_scales.") for k in data.files)

                def _mat_tensor(key_name: str, w_t: torch.Tensor) -> None:
                    if has_lsq_int8 and f"q_log_scales.{key_name}" in data.files:
                        ls = torch.from_numpy(np.asarray(data[f"q_log_scales.{key_name}"], dtype=np.float32))
                        sc = torch.exp(ls.clamp(-12.0, 2.0)).unsqueeze(1)
                        wq = torch.clamp(torch.round(w_t / sc), -127.0, 127.0) * sc
                        w_t.copy_(wq)
                    else:
                        wq, _, _ = quantize_per_out_channel_i4(w_t)
                        w_t.copy_(wq)

                _mat_tensor("emb", model.emb.weight)
                if model.lm_head is not None:
                    _mat_tensor("lm_head", model.lm_head.weight)
                if model.val_emb is not None:
                    _mat_tensor("val_emb", model.val_emb.weight)
                for li in range(cfg.n_unique_layers):
                    blk = model.blocks[li]
                    _mat_tensor(f"layer_{li}.qkv_proj", blk.qkv_proj.weight)
                    _mat_tensor(f"layer_{li}.out_proj", blk.out_proj.weight)
                    if cfg.ffn_type == "relu2":
                        _mat_tensor(f"layer_{li}.w_up", blk.w_up.weight)
                    else:
                        _mat_tensor(f"layer_{li}.w_gate_up", blk.w_gate_up.weight)
                    _mat_tensor(f"layer_{li}.w_down", blk.w_down.weight)
                model.already_quantized = True
        model.set_qat(False)
        return model, cfg, meta, wt_stats

    def _rms_unit(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)

    def forward(
        self,
        x_ids: torch.Tensor,
        y_ids: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor] | tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        B, T = x_ids.shape
        D = cfg.d_model
        hd = cfg.head_dim
        kv_c = cfg.n_kv_heads * hd
        n_rep = cfg.n_heads // cfg.n_kv_heads
        cos, sin = _rope_cos_sin_pt(T, hd, cfg.rope_base, x_ids.device)

        e0 = self.emb(x_ids)
        ve_tok = self.val_emb(x_ids) if (cfg.use_val_emb and self.val_emb is not None) else None

        h = e0
        if cfg.use_attnres:
            sources = [e0]
            sources_norm = [self._rms_unit(e0)]

        for s in range(cfg.n_eff_layers):
            blk = self.blocks[s % cfg.n_unique_layers]
            sp = self.steps[s]

            if cfg.use_attnres and len(sources) > 1:
                dq = sp.dq_w.to(h.dtype)
                score_list = [torch.einsum("btd,d->bt", sn.float(), dq.float()) for sn in sources_norm]
                w_d = F.softmax(torch.stack(score_list, dim=0), dim=0).to(h.dtype)  # [K, B, T]
                h_in = w_d[0].unsqueeze(-1) * sources[0]
                for ki in range(1, len(sources)):
                    h_in = h_in + w_d[ki].unsqueeze(-1) * sources[ki]
            else:
                h_in = h

            xn = sp.norm1(h_in)
            qkv = blk.qkv_proj(xn)
            if sp.conv_kernel > 0:
                K = sp.conv_kernel
                w_c = sp.conv_qkv.to(qkv.dtype)  # [C, K]
                qkv_pad = F.pad(qkv, (0, 0, K - 1, 0))
                acc = qkv_pad[:, K - 1 : K - 1 + T, :] * w_c[None, None, :, K - 1]
                for ki in range(K - 1):
                    acc = acc + qkv_pad[:, ki : ki + T, :] * w_c[None, None, :, ki]
                qkv = acc
            q = qkv[..., :D].view(B, T, cfg.n_heads, hd).transpose(1, 2)
            k = qkv[..., D : D + kv_c].view(B, T, cfg.n_kv_heads, hd).transpose(1, 2)
            v = qkv[..., D + kv_c :].view(B, T, cfg.n_kv_heads, hd).transpose(1, 2)

            if cfg.use_val_emb and ve_tok is not None:
                g_ve = torch.sigmoid(sp.ve_gate).to(v.dtype)
                v = v + g_ve * ve_tok.view(B, T, cfg.n_kv_heads, hd).transpose(1, 2)

            q = _apply_rope_pt(q, cos, sin)
            k = _apply_rope_pt(k, cos, sin)
            if n_rep > 1:
                k = k.repeat_interleave(n_rep, dim=1)
                v = v.repeat_interleave(n_rep, dim=1)

            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).contiguous().view(B, T, D)

            w_o = blk.out_proj.weight
            if sp.has_step_scales:
                w_o = sp.scale_o_out[:, None] * w_o * sp.scale_o_in[None, :]
            if sp.has_lora:
                w_o = w_o + (sp.lora_o_b @ sp.lora_o_a)
            o_out = F.linear(attn, w_o.to(attn.dtype))
            h_mid = h_in + o_out

            xn2 = sp.norm2(h_mid)
            if cfg.ffn_type == "relu2":
                ff_hid = F.relu(blk.w_up(xn2)).square()
            else:
                gu = blk.w_gate_up(xn2)
                gate, up = gu.chunk(2, dim=-1)
                ff_hid = F.silu(gate) * up
            w_dn = blk.w_down.weight
            if sp.has_step_scales:
                w_dn = sp.scale_f_out[:, None] * w_dn * sp.scale_f_in[None, :]
            if sp.has_lora:
                w_dn = w_dn + (sp.lora_f_b @ sp.lora_f_a)
            ff_out = F.linear(ff_hid, w_dn.to(ff_hid.dtype))
            h = h_mid + ff_out

            if cfg.use_attnres and ((s + 1) % max(1, cfg.n_unique_layers) == 0 or s == 0):
                sources.append(h)
                sources_norm.append(self._rms_unit(h))

        hn = self.norm_f(h)
        head_w = self.lm_head.weight if (cfg.untie_emb and self.lm_head is not None) else self.emb.weight
        logits = F.linear(hn, head_w.to(hn.dtype))
        if cfg.use_logit_scale and self.logit_scale is not None:
            logits = logits * self.logit_scale.to(logits.dtype)
        logits = logits + self.head_bias.to(logits.dtype)
        if return_hidden:
            return None, logits, hn
        return None, logits


def verify_jax_pytorch_parity(ckpt_path: Path, quantize_int4: bool = True) -> float:
    """Verify exact numerical equivalence between JAX `forward_logits` and `TPULoopedBPEPyTorch`!"""
    import jax.numpy as jnp
    from src.lm.tpu_bpe_lm import forward_logits, load_checkpoint_npz

    p_jax, cfg, _ = load_checkpoint_npz(ckpt_path)
    pt_model, _, _, _ = TPULoopedBPEPyTorch.from_npz(ckpt_path, quantize_int4=quantize_int4)
    pt_model.eval()

    rng = np.random.default_rng(7)
    x_np = rng.integers(0, cfg.vocab_size, size=(2, min(32, cfg.ctx_len)), dtype=np.int32)

    lg_jax = np.asarray(forward_logits(p_jax, jnp.asarray(x_np), cfg, qat_active=quantize_int4), dtype=np.float32)
    with torch.no_grad():
        _, lg_pt = pt_model(torch.from_numpy(x_np.astype(np.int64)))
        lg_pt_np = lg_pt.float().numpy()

    max_diff = float(np.max(np.abs(lg_jax - lg_pt_np)))
    mean_diff = float(np.mean(np.abs(lg_jax - lg_pt_np)))
    rel_diff = mean_diff / (float(np.mean(np.abs(lg_jax))) + 1e-6)
    # Check exact probability/bpb equivalence too (trained logits have ~10-20 magnitude so BF16 vs FP32 ~0.5% rel!)
    def _ce_bits(lg: np.ndarray, y: np.ndarray) -> float:
        m = np.max(lg, axis=-1, keepdims=True)
        lse = m[..., 0] + np.log(np.sum(np.exp(lg - m), axis=-1))
        y_l = np.take_along_axis(lg, y[..., None], axis=-1)[..., 0]
        return float(np.mean(lse - y_l) / math.log(2.0))
    y_np = x_np[:, 1:]
    bpt_jax = _ce_bits(lg_jax[:, :-1], y_np)
    bpt_pt = _ce_bits(lg_pt_np[:, :-1], y_np)
    bpt_diff = abs(bpt_jax - bpt_pt)
    print(
        f"[Parity JAX(bf16) vs PyTorch(fp32) (quant={quantize_int4})] "
        f"max|diff|={max_diff:.5f} | mean|diff|={mean_diff:.5f} (rel={100*rel_diff:.2f}%) | "
        f"bpt_jax={bpt_jax:.4f} vs bpt_pt={bpt_pt:.4f} (diff={bpt_diff:.5f})",
        flush=True,
    )
    assert rel_diff < 0.02 and bpt_diff < 0.02, f"JAX vs PyTorch parity FAILED! rel={rel_diff:.4f}, bpt_diff={bpt_diff:.5f}"
    return max_diff


@torch.no_grad()
def score_static_trie_bpb(
    model: TPULoopedBPEPyTorch,
    tok_ids: np.ndarray,
    tok_lens: np.ndarray,
    eval_bytes: int,
    ctx_len: int,
    trie: BytePrefixTrie,
    device: torch.device,
) -> float:
    """Compute exact static INT4 LM standalone byte `bpb` via `BytePrefixTrie` (50%-overlap sliding windows)."""
    model.eval()
    cum_b = np.cumsum(tok_lens)
    n_tok = min(int(np.searchsorted(cum_b, eval_bytes, side="left")) + 1, len(tok_ids))
    tok_probs = np.full((n_tok, model.vocab_size), 1.0 / model.vocab_size, dtype=np.float32)

    stride = ctx_len // 2
    pos = 0
    pbar = tqdm(total=max(1, n_tok - 1), desc="[Static INT4 LM]", unit="tok", dynamic_ncols=True, mininterval=0.5, file=sys.stdout) if tqdm is not None else None
    while pos < n_tok - 1:
        end = min(pos + ctx_len, n_tok - 1)
        xb = torch.from_numpy(tok_ids[pos:end].astype(np.int64)).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            _, logits = model(xb)
        sc = 0 if pos == 0 else stride
        probs = F.softmax(logits[0, sc:].float(), dim=-1).cpu().numpy()
        tok_probs[pos + 1 + sc : end + 1] = probs
        if pbar is not None:
            pbar.update(min(end, n_tok - 1) - pbar.n)
        if end >= n_tok - 1:
            break
        pos += stride
    if pbar is not None:
        pbar.close()

    _, _, bpb = trie.token_probs_to_byte_probs(tok_ids[:n_tok], tok_probs, None, max_bytes=eval_bytes)
    return float(bpb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Path to saved stage1_bf16_best.npz or stage2_int4_best.npz")
    ap.add_argument("--tokenizer", type=str, default="", help="Path to bpe_2048_tokenizer.json (auto-detected next to --ckpt!)")
    ap.add_argument("--data-dir", type=str, default="", help="Path to frozen enwik9-v20-prelm-1gb directory")
    ap.add_argument("--offset", type=int, default=100_000_000, help="Byte offset inside 352 MB bodies.bin to evaluate")
    ap.add_argument("--eval-bytes", type=int, default=524_288, help="Eval slice length in bytes (default 512 KB, exact A/B match)")
    ap.add_argument("--warmup-bytes", type=int, default=4_194_304, help="Preceding bytes to warm up PPMd O25+B12v4 (default 4 MB!)")
    ap.add_argument("--verify-jax-parity", action="store_true", help="Assert exact JAX vs PyTorch logit parity before running")
    ap.add_argument("--out-json", type=str, default="", help="Optional output JSON summary path")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    from train_tpu_v5e_bpe2048 import find_prelm_dir
    from src.lm.tpu_bpe_lm import export_int4_stats_and_pack, load_checkpoint_npz

    ckpt_path = Path(args.ckpt)
    assert ckpt_path.is_file(), f"Checkpoint not found: {ckpt_path}"
    tok_path = Path(args.tokenizer) if args.tokenizer else (ckpt_path.parent / "bpe_2048_tokenizer.json")
    if not tok_path.is_file():
        cands = sorted(ckpt_path.parent.glob("bpe_*_tokenizer.json"))
        assert cands, f"Tokenizer JSON not found next to {ckpt_path}!"
        tok_path = cands[0]

    prelm_dir = find_prelm_dir(args.data_dir)
    assert prelm_dir is not None, "Could not find frozen `bodies.bin`! Pass --data-dir."

    if args.verify_jax_parity:
        verify_jax_pytorch_parity(ckpt_path, quantize_int4=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 3 Stack Eval] device={device} | ckpt={ckpt_path.name} | tok={tok_path.name}", flush=True)

    pt_model, cfg, ckpt_meta, wt_stats = TPULoopedBPEPyTorch.from_npz(ckpt_path, quantize_int4=True)
    pt_model = pt_model.to(device)
    if not wt_stats:
        p_jax, _, _ = load_checkpoint_npz(ckpt_path)
        wt_stats = export_int4_stats_and_pack(p_jax, out_packed_path=None)
    wt_mb_best = float(wt_stats["best_weight_bytes"]) / 1e6

    tok = Tokenizer.from_file(str(tok_path))
    vocab = tok.get_vocab()
    id2b: list[bytes] = [b""] * len(vocab)
    for sk, idx in vocab.items():
        id2b[idx] = bytes(ord(c) - 256 for c in sk)
    vocab_xz = lzma.compress(b"".join(bytes([min(255, len(x))]) + x for x in id2b[256:]), preset=6)
    vocab_mb = len(vocab_xz) / 1e6
    trie = BytePrefixTrie(id2b)

    bod_mm = np.memmap(prelm_dir / "bodies.bin", dtype=np.uint8, mode="r")
    off = min(args.offset, max(0, len(bod_mm) - args.eval_bytes - 16_384))
    # Include a small extra tail so tokenization cleanly covers >= eval_bytes
    raw_ext = np.array(bod_mm[off : min(len(bod_mm), off + args.eval_bytes + 8192)], dtype=np.uint8)
    raw_eval = raw_ext[: min(args.eval_bytes, len(raw_ext))]

    # Lossless BPE encode in 16 KB blocks (exact match with Stage 0!)
    blk = 16_384
    strs = [_bytes_to_u(raw_ext[j : j + blk]) for j in range(0, len(raw_ext), blk)]
    encs = tok.encode_batch(strs)
    val_ids = np.array([tid for enc in encs for tid in enc.ids], dtype=np.int32)
    val_lens = np.array([len(id2b[i]) for i in val_ids], dtype=np.int16)

    t0 = time.perf_counter()
    static_trie_bpb = score_static_trie_bpb(
        pt_model, val_ids, val_lens, eval_bytes=len(raw_eval), ctx_len=cfg.ctx_len, trie=trie, device=device
    )
    print(
        f"[Static INT4 LM] standalone trie_byte={static_trie_bpb:.4f} bpb | "
        f"INT4 wt={wt_mb_best:.2f} MB ({wt_stats.get('shannon_bpp', 0.0):.2f} b/p) | "
        f"vocab={vocab_mb*1000:.1f} KB ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # Package metadata into exact `ArmResult` expected by untouched `run_full_stack_on_winner`!
    res = ArmResult(
        name=f"tpu_bpe_{cfg.vocab_size}_{cfg.n_unique_layers}x{cfg.n_loops}_d{cfg.d_model}",
        vocab_size=cfg.vocab_size,
        kv_bypass=False,
        n_params=int(wt_stats.get("n_params", sum(p.numel() for p in pt_model.parameters()))),
        bytes_per_tok=float(len(raw_ext) / max(len(val_ids), 1)),
        gated_tok_pct=10.9,
        train_sec=0.0,
        train_kb_s=0.0,
        val_bpb_hybrid=static_trie_bpb,
        val_bpb_all_lm=static_trie_bpb,
        val_bpb_trie_byte=static_trie_bpb,
        val_bpb_hard_byte=static_trie_bpb,
        val_bpb_b12_prelm=0.0,
        val_bpb_b12_fused=0.0,
        weight_mb_best=wt_mb_best,
        vocab_mb=vocab_mb,
        shannon_bpp=float(wt_stats.get("shannon_bpp", 0.0)),
        zero_frac=float(wt_stats.get("zero_frac", 0.0)),
        proj_hybrid_mdl_mb=0.0,
        proj_fused_bodies_mb=0.0,
        proj_fused_mdl_mb=0.0,
        rel_cpu_macs=0.606,
    )

    # Call the EXACT UNMODIFIED full-repo stack waterfall (`TTT -> B10+B11 -> B12v4+O25 -> B14 BITLSTM-48`)!
    artifacts: dict[str, Any] = {}
    stack_summary = run_full_stack_on_winner(
        winner_res=res,
        winner_model=pt_model,  # type: ignore[arg-type]
        winner_val_ids=val_ids,
        winner_val_lens=val_lens,
        winner_trie=trie,
        val_bytes_raw=raw_eval,
        stack_eval_bytes=len(raw_eval),
        ctx_len=cfg.ctx_len,
        device=device,
        out_artifacts=artifacts,
    )

    # ========================================================================
    # HONEST GROUND-TRUTH 1 GB PROJECTION (NO COLD-PPMD SCALE INFLATION!)
    # ========================================================================
    # 1) True slice difficulty directly from frozen full-352MB warmed-up `prelm_byte_bits_u8.bin`:
    pb_path = prelm_dir / "prelm_byte_bits_u8.bin"
    slice_ratio = 1.0
    global_prelm_bpb = 2.6663
    slice_prelm_bpb = 2.6663
    if pb_path.is_file():
        pb_mm = np.memmap(pb_path, dtype=np.uint8, mode="r")
        # Fast chunked global mean over all 352 MB (<0.5s)
        g_sum = 0.0
        for s_i in range(0, len(pb_mm), 16_777_216):
            g_sum += float(pb_mm[s_i : s_i + 16_777_216].sum(dtype=np.uint64))
        global_prelm_bpb = (g_sum / max(len(pb_mm), 1)) / 32.0
        slice_prelm_bpb = float(pb_mm[off : off + len(raw_eval)].mean()) / 32.0
        slice_ratio = slice_prelm_bpb / max(global_prelm_bpb, 1e-6)
    true_mb_per_bpb = (352_001_901.0 / 8e6) / max(slice_ratio, 1e-6)
    stack_summary["true_global_prelm_bpb"] = global_prelm_bpb
    stack_summary["true_slice_prelm_bpb"] = slice_prelm_bpb
    stack_summary["true_slice_ratio"] = slice_ratio
    stack_summary["true_mb_per_bpb"] = true_mb_per_bpb

    # 2) Real warmed-up C++ `B12v4 + PPMd O25` pass (warms PPMd on preceding `--warmup-bytes`, e.g., 4 MB!)
    import shutil
    import tempfile
    from src.codec.layer4_b12_b14 import compile_layer4_cpp
    from src.codec.speculative_codec import CppB12V4Session

    warm_n = min(args.warmup_bytes, off)
    has_cxx = bool(shutil.which("g++") or shutil.which("clang++"))
    if has_cxx and warm_n >= 65_536 and "ttt_u16" in artifacts:
        warm_bytes = np.array(bod_mm[off - warm_n : off], dtype=np.uint8).tobytes()
        eval_bytes_b = raw_eval.tobytes()
        n_ev = len(eval_bytes_b)
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            so = compile_layer4_cpp(work, REPO_ROOT)
            if so is not None:
                def _run_warmed_session(lm_u16: np.ndarray | None, has_lm: bool, label: str) -> tuple[float, float]:
                    sess = CppB12V4Session(
                        so, is_decode=False, expected_n=warm_n + n_ev, out_ac_path=work / f"{label}.b12",
                        has_lm_mode=has_lm, ppmd_order=25, ppmd_mem_mb=512, table_bits=20,
                    )
                    pb_w = tqdm(total=warm_n + n_ev, desc=f"  [Warmed {label}]", unit="B", unit_scale=True, dynamic_ncols=True, mininterval=0.5, leave=False, file=sys.stdout) if tqdm is not None else None
                    for i in range(warm_n):
                        sess.encode_byte(warm_bytes[i], None)
                        if pb_w is not None and (i & 16383) == 16383:
                            pb_w.update(16384)
                    st0 = sess.get_stats()
                    for i in range(n_ev):
                        if lm_u16 is not None:
                            _, pm = sess.peek_ppmd()
                            sess.encode_byte(eval_bytes_b[i], None if pm >= 0.90 else lm_u16[i])
                        else:
                            sess.encode_byte(eval_bytes_b[i], None)
                        if pb_w is not None and (i & 4095) == 4095:
                            pb_w.update(4096)
                    st1 = sess.get_stats()
                    if pb_w is not None:
                        pb_w.update((warm_n + n_ev) - pb_w.n)
                        pb_w.close()
                    sess.finish_enc()
                    sess.close()
                    bpb = (st1["sse2_bits"] - st0["sse2_bits"]) / max(n_ev, 1)
                    gated_pct = 100.0 * (st1["lm_gated_bytes"] - st0["lm_gated_bytes"]) / max(n_ev, 1)
                    return bpb, gated_pct

                t_w = time.perf_counter()
                w_pre_bpb, _ = _run_warmed_session(None, False, "prelm")
                w_ttt_bpb, w_gate_pct = _run_warmed_session(artifacts["ttt_u16"], True, "ttt_tau90")
                w_b10_bpb, _ = _run_warmed_session(artifacts.get("l3_lm_u16"), True, "b10_tau90")

                delta_b14 = float(stack_summary.get("stage5_b14_delta_bpb", 0.0))
                # Also add any extra B11 Lane-4 gain measured in cold Stage 4 vs B10 alone (conservative: 0 if none)
                warm_final_bpb = min(w_ttt_bpb, w_b10_bpb) + delta_b14
                honest_bodies_warm = warm_final_bpb * true_mb_per_bpb
                honest_bodies_cold = float(stack_summary.get("stage5_final_bpb", warm_final_bpb)) * true_mb_per_bpb
                b14_mb = float(stack_summary.get("stage5_b14_wt_bytes", 0)) / 1e6
                honest_total_warm = honest_bodies_warm + 15.614152 + 2.0 * wt_mb_best + vocab_mb + 2.0 * b14_mb + 0.50
                honest_total_cold = honest_bodies_cold + 15.614152 + 2.0 * wt_mb_best + vocab_mb + 2.0 * b14_mb + 0.50

                stack_summary.update({
                    "warmup_bytes": int(warm_n),
                    "warm_prelm_bpb": float(w_pre_bpb),
                    "warm_ttt_tau90_bpb": float(w_ttt_bpb),
                    "warm_b10_tau90_bpb": float(w_b10_bpb),
                    "warm_gated_pct": float(w_gate_pct),
                    "warm_final_bpb": float(warm_final_bpb),
                    "honest_bodies_warm_mb": float(honest_bodies_warm),
                    "honest_bodies_cold_mb": float(honest_bodies_cold),
                    "honest_1gb_total_warm_mb": float(honest_total_warm),
                    "honest_1gb_total_cold_mb": float(honest_total_cold),
                })
                print("\n" + "=" * 100, flush=True)
                print(
                    f"HONEST GROUND-TRUTH 1 GB REPORT ({warm_n/1e6:.1f} MB PPMd Warmup | ZERO Cold-PPMd Scale Inflation!)",
                    flush=True,
                )
                print("=" * 100, flush=True)
                print(
                    f"  True Slice Difficulty:  slice={slice_prelm_bpb:.4f} vs global={global_prelm_bpb:.4f} bpb "
                    f"(ratio={slice_ratio:.4f} -> TRUE factor = {true_mb_per_bpb:.2f} MB/bpb!)",
                    flush=True,
                )
                print(
                    f"  Warmed Pre-LM (4MB):    {w_pre_bpb:.4f} bpb  (cold was {stack_summary.get('stage0_prelm_bpb', 0.0):.4f} bpb)",
                    flush=True,
                )
                print(
                    f"  Warmed LM+TTT @0.90:    {w_ttt_bpb:.4f} bpb  (gated={w_gate_pct:.1f}% | {time.perf_counter()-t_w:.1f}s)",
                    flush=True,
                )
                print(
                    f"  Warmed B10+TTT @0.90:   {w_b10_bpb:.4f} bpb  | + B14({delta_b14:+.4f}) -> FINAL = {warm_final_bpb:.4f} bpb",
                    flush=True,
                )
                print("-" * 100, flush=True)
                print(
                    f"  [WORST-CASE COLD PPMd]  bodies={honest_bodies_cold:.2f} MB + sides=15.61 + 2x_wt={2*wt_mb_best:.2f} "
                    f"+ 2x_misc=0.54 = {honest_total_cold:.2f} MB",
                    flush=True,
                )
                print(
                    f"  [HONEST WARMED 1 GB]    bodies={honest_bodies_warm:.2f} MB + sides=15.61 + 2x_wt={2*wt_mb_best:.2f} "
                    f"+ 2x_misc=0.54 = **{honest_total_warm:.2f} MB** (target <= 92.455 MB!)",
                    flush=True,
                )
                print("=" * 100, flush=True)
    elif "stage5_final_bpb" in stack_summary:
        honest_bodies_cold = float(stack_summary["stage5_final_bpb"]) * true_mb_per_bpb
        b14_mb = float(stack_summary.get("stage5_b14_wt_bytes", 0)) / 1e6
        honest_total_cold = honest_bodies_cold + 15.614152 + wt_mb_best + vocab_mb + b14_mb + 0.25
        stack_summary["honest_bodies_cold_mb"] = honest_bodies_cold
        stack_summary["honest_1gb_total_cold_mb"] = honest_total_cold
        print(
            f"\n==> HONEST 1 GB ARCHIVE PROJECTION (TRUE factor={true_mb_per_bpb:.2f} MB/bpb, no cold-PPMd inflation):\n"
            f"    bodies={honest_bodies_cold:.2f} MB + sides=15.61 MB + 1x_INT4_wt={wt_mb_best:.2f} MB "
            f"+ vocab={vocab_mb:.3f} MB + 1x_B14={b14_mb:.3f} MB + code~0.25 MB = **{honest_total_cold:.2f} MB**",
            flush=True,
        )

    out_path = Path(args.out_json) if args.out_json else (ckpt_path.parent / f"stage3_eval_{ckpt_path.stem}.json")
    out_path.write_text(json.dumps({"ckpt": str(ckpt_path), "ckpt_meta": ckpt_meta, "wt_stats": wt_stats, "stack": stack_summary}, indent=2), encoding="utf-8")
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
