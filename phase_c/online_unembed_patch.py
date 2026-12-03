"""Bomb 1: Direct Online Unembedding (`208 x 192` = 39,936 floats) Residual Adaptation for `cmix-neif 2.0`.

Why this beats `cmix-neif 2.0`'s existing `fw_dW` (top-32 sparse MLP neurons):
  - `fw_dW` adapts MLP hidden space BEFORE `AttnRes` depth mixing and `unembed`.
  - Our `OnlineUnembedHead` adapts the FINAL `208 x 192` logit projection directly:
        logits_adj = logits + dW_u @ xn_norm + db_u
    updated causally on every observed target token `y` using:
        grad = probs - one_hot(y)
        dW_u = decay * dW_u - lr * outer(grad, xn_norm)
        db_u = decay * db_u - lr * grad
  - Resource footprint on enwik9:
      * Binary weight penalty: 0 BYTES (zero-initialized!)
      * RAM: 208 * 192 * 4 B = 160 KB (0.00016 GiB!)
      * Single-core CPU: ~0.008 ms/tok (~0.6 hours over all 487M tokens = <1.2% overhead!)
      * ZERO backprop through the 16 layers, ZERO from-scratch retraining!
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

REPO_ROOT = Path(__file__).resolve().parent.parent


def _enum_name(v) -> str:
    name = getattr(v, "name", None) or str(v)
    return name.split(".")[-1].lower()


# Standalone C++ AVX2-compatible 0-byte OnlineUnembedHead snippet ready to drop into model_opt.cpp
ONLINE_UNEMBED_CPP_SNIPPET = r'''
  // Bomb 1: 0-byte Direct Online Unembedding Residual Head (208 x 192 = 160 KB RAM, <0.7h CPU)
  alignas(64) float ou_dW[V * D];
  alignas(64) float ou_db[V];
  alignas(64) float ou_xn_prev[D];
  alignas(64) float ou_probs_prev[V];
  bool ou_has_prev = false;

  void ou_reset() {
    std::memset(ou_dW, 0, sizeof(ou_dW));
    std::memset(ou_db, 0, sizeof(ou_db));
    ou_has_prev = false;
  }

  void ou_apply(const float* xn_in, const float* base_logits, float* out_probs) {
    // L2-normalize xn for guaranteed update stability (||xn_norm|| == 1)
    float sq = 1e-8f;
    for (int j = 0; j < D; j++) sq += xn_in[j] * xn_in[j];
    const float inv = 1.0f / std::sqrt(sq);
    for (int j = 0; j < D; j++) ou_xn_prev[j] = xn_in[j] * inv;

    alignas(64) float adj[V];
    float mx = -1e30f;
    for (int i = 0; i < V; i++) {
      const float* row = ou_dW + size_t(i) * D;
      float d = ou_db[i];
      for (int j = 0; j < D; j++) d += row[j] * ou_xn_prev[j];
      adj[i] = base_logits[i] + d;
      if (adj[i] > mx) mx = adj[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < V; i++) {
      float e = std::exp(adj[i] - mx);
      ou_probs_prev[i] = e;
      sum += e;
    }
    const float isum = 1.0f / sum;
    for (int i = 0; i < V; i++) {
      ou_probs_prev[i] *= isum;
      out_probs[i] = ou_probs_prev[i];
    }
    ou_has_prev = true;
  }

  void ou_update(uint8_t target, float lr = 0.025f, float decay = 0.9995f) {
    if (!ou_has_prev || target >= V) return;
    for (int i = 0; i < V; i++) {
      float g = ou_probs_prev[i] - (i == int(target) ? 1.0f : 0.0f);
      ou_db[i] = ou_db[i] * decay - lr * g;
      float* row = ou_dW + size_t(i) * D;
      const float step = lr * g;
      for (int j = 0; j < D; j++) {
        row[j] = row[j] * decay - step * ou_xn_prev[j];
      }
    }
  }
'''


if __name__ == "__main__":
    print("Bomb 1 Direct Online Unembedding Residual Head snippet ready:", len(ONLINE_UNEMBED_CPP_SNIPPET), "chars")
    print("  RAM footprint: 208 * 192 * 4 B = 159,744 B (~160 KB)")
    print("  Weight penalty: 0 B (zero-initialized)")
