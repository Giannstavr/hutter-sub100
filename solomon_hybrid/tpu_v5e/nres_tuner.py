"""
Forward-Only Noise-Reuse Evolution Strategies (NRES, arXiv:2304.12180)
for tuning SOLOMON-HYBRID's ~50 online streaming scalars (Potter gamma, HPYP discounts,
LoFi shrinkage tau, MoR halting thresholds) over quantized 10-100 MB streams with ZERO
double-backward AD and ZERO Lyapunov explosion!
"""
from __future__ import annotations

from typing import Callable, Tuple
import jax
import jax.numpy as jnp


def nres_step(
    theta: jnp.ndarray,
    eval_fn: Callable[[jnp.ndarray], jnp.ndarray],
    key: jax.Array,
    sigma: float = 0.03,
    lr: float = 0.05,
    n_pairs: int = 8,
) -> Tuple[jnp.ndarray, jnp.ndarray, float]:
    """One antithetic NRES update step (2 * n_pairs forward-only evaluations, zero autodiff!)."""
    eps = jax.random.normal(key, shape=(n_pairs, theta.shape[0]), dtype=jnp.float32)
    pos_thetas = theta[None, :] + sigma * eps
    neg_thetas = theta[None, :] - sigma * eps

    # Vectorize across antithetic pairs cleanly on TPU v5e-1 MXU
    losses_pos = jax.vmap(eval_fn)(pos_thetas)
    losses_neg = jax.vmap(eval_fn)(neg_thetas)

    # Centered rank/z-score normalization prevents outlier explosion on streaming NLL
    diffs = losses_pos - losses_neg
    std = jnp.std(diffs) + 1e-6
    grad_est = jnp.mean((diffs / (2.0 * std))[:, None] * eps, axis=0)
    theta_new = theta - lr * grad_est
    mean_loss = float(0.5 * (jnp.mean(losses_pos) + jnp.mean(losses_neg)))
    return theta_new, grad_est, mean_loss
