"""Paradigm Shift 2: Cross-Tokenizer Sparse Forward-KL Distillation (ByteDistill / Trie Projection).

Projects top-K next-token probabilities from ANY large pretrained LLM teacher
(e.g., Qwen2.5-1.5B / 3B / 7B, Llama-3 8B) onto our student's PrefixClosedTrieVocab
at every aligned byte boundary, and trains the student with exact Forward-KL
cross-entropy (mathematically identical to minimizing expected arithmetic-coding bpb!).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .subword_trie import PrefixClosedTrieVocab


def project_teacher_topk_to_trie(
    vocab: PrefixClosedTrieVocab,
    teacher_cand_bytes: list[bytes],
    teacher_cand_probs: np.ndarray,
    out_k: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Project one teacher position's top-M byte candidates onto PrefixClosedTrieVocab.

    Each teacher candidate byte-string `s` is mapped via Maximal-Munch from Trie root
    to its first student token ID `tid`. Probabilities colliding on the same `tid` are
    summed, and the top-`out_k` student tokens are returned as `(ids_u16, probs_u8)`
    where `probs_u8` sums to 255 (exact compact storage: 3 bytes per entry).
    """
    children = vocab.children
    acc: dict[int, float] = {}
    for s, p in zip(teacher_cand_bytes, teacher_cand_probs):
        if not s or p <= 0.0:
            continue
        node = s[0]
        ch = children[node]
        for b in s[1:]:
            nxt = ch.get(b)
            if nxt is None:
                break
            node = nxt
            ch = children[node]
        acc[node] = acc.get(node, 0.0) + float(p)

    if not acc:
        ids = np.zeros(out_k, dtype=np.uint16)
        probs = np.zeros(out_k, dtype=np.uint8)
        return ids, probs

    # Sort descending by probability and keep top out_k
    top = sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[:out_k]
    ids = np.zeros(out_k, dtype=np.uint16)
    raw_p = np.zeros(out_k, dtype=np.float64)
    for idx, (tid, p) in enumerate(top):
        ids[idx] = tid
        raw_p[idx] = p

    s_p = float(raw_p.sum())
    if s_p > 0.0:
        raw_p /= s_p
    # Quantize to uint8 summing cleanly to ~255
    probs_u8 = np.clip(np.round(raw_p * 255.0), 0, 255).astype(np.uint8)
    if probs_u8.sum() == 0:
        probs_u8[0] = 255
    return ids, probs_u8


def sparse_forward_kl_loss(
    student_logits: torch.Tensor,
    hard_targets: torch.Tensor,
    teacher_ids: torch.Tensor,
    teacher_probs_u8: torch.Tensor,
    alpha: float = 0.5,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combined Hard CE + Sparse Forward-KL distillation loss.

    Args:
        student_logits: (B, T, V) float/half logits from student.
        hard_targets:   (B, T) int64 ground-truth student next-token IDs.
        teacher_ids:    (B, T, K) int64 aligned teacher top-K student token IDs.
        teacher_probs_u8: (B, T, K) uint8/float quantized probabilities (0 if unaligned).
        alpha:          Weight on Forward-KL soft loss at aligned positions.
        temperature:    Softmax temperature (1.0 = exact compression cross-entropy!).

    Returns:
        (total_loss, hard_ce, soft_kl_ce)
    """
    v = student_logits.size(-1)
    logits_f = student_logits.float()
    hard_ce_tok = F.cross_entropy(logits_f.reshape(-1, v), hard_targets.reshape(-1), reduction="none")
    hard_ce = hard_ce_tok.mean()

    if alpha <= 0.0:
        return hard_ce, hard_ce, torch.zeros_like(hard_ce)

    t_probs = teacher_probs_u8.float()
    t_sum = t_probs.sum(dim=-1, keepdim=True)  # (B, T, 1)
    aligned = (t_sum.squeeze(-1) > 0.5)        # (B, T) bool
    if not aligned.any():
        return hard_ce, hard_ce, torch.zeros_like(hard_ce)

    t_probs_norm = t_probs / t_sum.clamp(min=1.0)
    log_p_s = F.log_softmax(logits_f / temperature, dim=-1)
    gathered_log_p = log_p_s.gather(dim=-1, index=teacher_ids.long())
    soft_ce_tok = -(t_probs_norm * gathered_log_p).sum(dim=-1) * (temperature * temperature)

    # At aligned positions: (1 - alpha) * hard + alpha * soft; at unaligned: 1.0 * hard
    hard_ce_2d = hard_ce_tok.view_as(aligned)
    mixed = torch.where(aligned, (1.0 - alpha) * hard_ce_2d + alpha * soft_ce_tok, hard_ce_2d)
    total_loss = mixed.mean()
    soft_kl_mean = soft_ce_tok[aligned].mean()
    return total_loss, hard_ce, soft_kl_mean


def tail_safe_forward_kl_loss(
    student_logits: torch.Tensor,
    hard_targets: torch.Tensor,
    teacher_ids: torch.Tensor,
    teacher_probs_u8: torch.Tensor,
    alpha: float = 0.25,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tail-safe, confidence-weighted Forward-KL loss for lossless compression.

    Fixes Top-K renormalization bias:
    1. Only applies teacher KL on positions where the true target is INSIDE teacher Top-K
       (never penalizes the student on tail events where teacher missed!).
    2. Scales per-position KL weight by teacher Top-1 confidence `p_max` (when teacher
       is flat/uncertain, tail mass outside Top-K is large, so weight drops smoothly).
    """
    v = student_logits.size(-1)
    logits_f = student_logits.float()
    hard_ce_tok = F.cross_entropy(logits_f.reshape(-1, v), hard_targets.reshape(-1), reduction="none")
    hard_ce = hard_ce_tok.mean()

    if alpha <= 0.0:
        return hard_ce, hard_ce, torch.zeros_like(hard_ce)

    t_probs = teacher_probs_u8.float()
    t_sum = t_probs.sum(dim=-1, keepdim=True)
    aligned = t_sum.squeeze(-1) > 0.5
    t_ids_long = teacher_ids.long()
    in_topk = (t_ids_long == hard_targets.unsqueeze(-1)).any(dim=-1)
    valid = aligned & in_topk
    if not valid.any():
        return hard_ce, hard_ce, torch.zeros_like(hard_ce)

    t_probs_norm = t_probs / t_sum.clamp(min=1.0)
    # Confidence weight: p_max in [0, 1] (top-1 mass of teacher's top-K)
    p_max = t_probs_norm[..., 0].clamp(0.0, 1.0)
    w_kd = torch.where(valid, alpha * p_max, torch.zeros_like(p_max))

    log_p_s = F.log_softmax(logits_f / temperature, dim=-1)
    gathered_log_p = log_p_s.gather(dim=-1, index=t_ids_long)
    soft_ce_tok = -(t_probs_norm * gathered_log_p).sum(dim=-1) * (temperature * temperature)

    hard_ce_2d = hard_ce_tok.view_as(valid)
    mixed = (1.0 - w_kd) * hard_ce_2d + w_kd * soft_ce_tok
    return mixed.mean(), hard_ce, soft_ce_tok[valid].mean()
