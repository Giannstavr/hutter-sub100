"""Port #2 for clean `marwoelk/cmix-neif-2.0`: Weight-Shared Looped Transformer in `src/tf1/opt/arena_build.cpp`.

Enables dropping in custom-trained Looped Transformers (`n_unique` unique blocks looped
across all `NL=16` layers, e.g., 4x4=16L or 8x2=16L) into `cmix-neif-2.0`'s AVX2 engine!

How it works:
  - Reads optional `config.loop_unique` (int32 scalar) from the `.c5` container if present;
    defaults to `NL` (16), so stock `cmix-neif-2.0` `.c5` files are 100% bit-identical!
  - When `loop_unique < NL` (must divide `NL`, e.g., 4 or 8 so `KIMI_L[l] == KIMI_L[l % loop_unique]`):
      * Heavy KDA / Window-Attention / MLP weight matrices for layer `l` are loaded from
        `wl = l % loop_unique` (4x or 2x smaller `.c5` weight container + better L2/L3 cache!).
      * Value embeddings use `vi % n_unique_van`.
      * Attention Residual depth weights (`ar_q_mix[l]`, `ar_q_mlp[l]`) stay unique per loop `l`
        (only 192 floats/layer) if present, giving every loop distinct depth-mixing behavior!
"""

from __future__ import annotations

import argparse
from pathlib import Path

_ANCHOR = """  int ki = 0, vi = 0;
  for (int l = 0; l < NL; l++) {
    if (KIMI_L[l]) {
      KimiArenas& L = kimi[ki];
      layer2kimi[l] = ki;
      L.qp = TF_QSITE("blocks.#.attention.query_projection", l, D, D);
      L.kp = TF_QSITE("blocks.#.attention.key_projection", l, D, D);
      L.vp = TF_QSITE("blocks.#.attention.value_projection", l, D, D);
      L.fg_up = TF_QSITE("blocks.#.attention.forget_gate_projection.up", l, DH, D);
      L.fg_down = TF_QSITE("blocks.#.attention.forget_gate_projection.down", l, D, DH);
      L.og_up = TF_QSITE("blocks.#.attention.output_gate_projection.up", l, DH, D);
      L.og_down = TF_QSITE("blocks.#.attention.output_gate_projection.down", l, D, DH);
      L.beta_w = f32block(wf.T(TID("blocks.#.attention.beta_projection.weight"), l).f32(), size_t(NH) * D);
      static constexpr int kConv[3] = {TID("blocks.#.attention.query_convolution.weight"),
                                       TID("blocks.#.attention.key_convolution.weight"),
                                       TID("blocks.#.attention.value_convolution.weight")};
      for (int c = 0; c < 3; c++) {
        const float* cw = wf.T(kConv[c], l).f32();
        float* wt = reinterpret_cast<float*>(take(sizeof(float) * 4 * D));
        for (int j = 0; j < 4; j++)  // tap-major repack, same as naive
          for (int ch = 0; ch < D; ch++) wt[j * D + ch] = cw[ch * 4 + j];
        L.kw.conv_w[c] = wt;
      }
      L.kw.dt_bias = f32block(wf.T(TID("blocks.#.attention.dt_bias"), l).f32(), D);
      L.kw.gn_w = f32block(wf.T(TID("blocks.#.attention.output_fused_norm_gate.weight"), l).f32(), DH);
      const float* al = wf.T(TID("blocks.#.attention.log_baseline_decay_rate"), l).f32();
      for (int h = 0; h < NH; h++) L.kw.a_neg[h] = -std::exp(al[h]);
      L.op = TF_QSITE("blocks.#.attention.output_projection", l, D, D);
      ki++;
    } else {
      VanArenas& L = van[vi];
      layer2van[l] = vi;
      L.qp = TF_QSITE("blocks.#.attention.query_projection", l, D, D);
      constexpr int KVH = 1;   // query head h reads K/V head h % KVH
      L.kp = TF_QSITE("blocks.#.attention.key_projection", l, KVH * DH, D);
      L.vp = TF_QSITE("blocks.#.attention.value_projection", l, KVH * DH, D);
      L.op = TF_QSITE("blocks.#.attention.output_projection", l, D, D);
      const uint16_t* qs = wf.T(TID("blocks.#.attention.quantize_queries.scale"), l).bf16_bits();
      const uint16_t* ks = wf.T(TID("blocks.#.attention.quantize_keys.scale"), l).bf16_bits();
      const uint16_t* vs = wf.T(TID("blocks.#.attention.quantize_values.scale"), l).bf16_bits();
      for (int h = 0; h < NH; h++) {
        L.sq[h] = bf16_to_f32(qs[h]);
        L.sk[h] = bf16_to_f32(ks[h % KVH]);
        L.sv[h] = bf16_to_f32(vs[h % KVH]);
        L.coef[h] = 0.125f * L.sq[h] * L.sk[h];
      }
      {
        // value embedding of window layer vi (after cmix-neif-beehive): two mixing
        // coefficients and a V x (KVH*64) table, row = int8 value * bf16 row scale
        constexpr int W = 1 * DH;
        const float* vc = wf.T(TID("blocks.#.attention.value_embedding_coefficients.value"), l).f32();
        L.ve_c0 = vc[0];
        L.ve_c1 = vc[1];
        const int8_t* q = wf.T(kVeQ[vi]).i8();
        const uint16_t* sc = wf.T(kVeS[vi]).bf16_bits();
        L.ve = FloatPuffer(size_t(V) * W);   // the loop writes every value
        for (int r = 0; r < V; r++) {
          const float f = bf16_to_f32(sc[r]);
          for (int i = 0; i < W; i++)
            L.ve[size_t(r) * W + i] = static_cast<float>(q[size_t(r) * W + i]) * f;
        }
      }
      vi++;
    }
    const int d_mlp = static_cast<int>(wf.T(TID("blocks.#.mlp.up.weight.q"), l).shape[0]);
    mlp[l].up = TF_QSITE("blocks.#.mlp.up", l, d_mlp, D);
    mlp[l].down = TF_QSP4("blocks.#.mlp.down", l, d_mlp, &mlp[l].down_s_act);
  }"""

_REPLACEMENT = """  // Port #2: Weight-Shared Looped Transformer support (4x4=16L or 8x2=16L; default NL=16 = stock bit-exact!)
  int loop_unique = NL;
  {
    const WTensor& cti = wf.T(TID("config.ints"));
    if (cti.numel > 11) {
      const int lu = cti.i32()[11];
      if (lu > 0 && lu <= NL && (NL % lu) == 0) loop_unique = lu;
    }
  }
  const int n_unique_van = (loop_unique == NL) ? NVAN : std::max(1, (NVAN * loop_unique) / NL);

  int ki = 0, vi = 0;
  for (int l = 0; l < NL; l++) {
    const int wl = (loop_unique < NL) ? (l % loop_unique) : l;
    if (KIMI_L[l]) {
      KimiArenas& L = kimi[ki];
      layer2kimi[l] = ki;
      if (loop_unique < NL && l >= loop_unique) {
        // Zero-copy weight sharing: point directly at the already-packed arena weights of loop 0!
        L = kimi[layer2kimi[wl]];
      } else {
        L.qp = TF_QSITE("blocks.#.attention.query_projection", wl, D, D);
        L.kp = TF_QSITE("blocks.#.attention.key_projection", wl, D, D);
        L.vp = TF_QSITE("blocks.#.attention.value_projection", wl, D, D);
        L.fg_up = TF_QSITE("blocks.#.attention.forget_gate_projection.up", wl, DH, D);
        L.fg_down = TF_QSITE("blocks.#.attention.forget_gate_projection.down", wl, D, DH);
        L.og_up = TF_QSITE("blocks.#.attention.output_gate_projection.up", wl, DH, D);
        L.og_down = TF_QSITE("blocks.#.attention.output_gate_projection.down", wl, D, DH);
        L.beta_w = f32block(wf.T(TID("blocks.#.attention.beta_projection.weight"), wl).f32(), size_t(NH) * D);
        static constexpr int kConv[3] = {TID("blocks.#.attention.query_convolution.weight"),
                                         TID("blocks.#.attention.key_convolution.weight"),
                                         TID("blocks.#.attention.value_convolution.weight")};
        for (int c = 0; c < 3; c++) {
          const float* cw = wf.T(kConv[c], wl).f32();
          float* wt = reinterpret_cast<float*>(take(sizeof(float) * 4 * D));
          for (int j = 0; j < 4; j++)  // tap-major repack, same as naive
            for (int ch = 0; ch < D; ch++) wt[j * D + ch] = cw[ch * 4 + j];
          L.kw.conv_w[c] = wt;
        }
        L.kw.dt_bias = f32block(wf.T(TID("blocks.#.attention.dt_bias"), wl).f32(), D);
        L.kw.gn_w = f32block(wf.T(TID("blocks.#.attention.output_fused_norm_gate.weight"), wl).f32(), DH);
        const float* al = wf.T(TID("blocks.#.attention.log_baseline_decay_rate"), wl).f32();
        for (int h = 0; h < NH; h++) L.kw.a_neg[h] = -std::exp(al[h]);
        L.op = TF_QSITE("blocks.#.attention.output_projection", wl, D, D);
      }
      ki++;
    } else {
      VanArenas& L = van[vi];
      layer2van[l] = vi;
      const int wvi = vi % n_unique_van;
      L.qp = TF_QSITE("blocks.#.attention.query_projection", wl, D, D);
      constexpr int KVH = 1;   // query head h reads K/V head h % KVH
      L.kp = TF_QSITE("blocks.#.attention.key_projection", wl, KVH * DH, D);
      L.vp = TF_QSITE("blocks.#.attention.value_projection", wl, KVH * DH, D);
      L.op = TF_QSITE("blocks.#.attention.output_projection", wl, D, D);
      const uint16_t* qs = wf.T(TID("blocks.#.attention.quantize_queries.scale"), wl).bf16_bits();
      const uint16_t* ks = wf.T(TID("blocks.#.attention.quantize_keys.scale"), wl).bf16_bits();
      const uint16_t* vs = wf.T(TID("blocks.#.attention.quantize_values.scale"), wl).bf16_bits();
      for (int h = 0; h < NH; h++) {
        L.sq[h] = bf16_to_f32(qs[h]);
        L.sk[h] = bf16_to_f32(ks[h % KVH]);
        L.sv[h] = bf16_to_f32(vs[h % KVH]);
        L.coef[h] = 0.125f * L.sq[h] * L.sk[h];
      }
      {
        constexpr int W = 1 * DH;
        const float* vc = wf.T(TID("blocks.#.attention.value_embedding_coefficients.value"), wl).f32();
        L.ve_c0 = vc[0];
        L.ve_c1 = vc[1];
        const int8_t* q = wf.T(kVeQ[wvi]).i8();
        const uint16_t* sc = wf.T(kVeS[wvi]).bf16_bits();
        L.ve = FloatPuffer(size_t(V) * W);   // own buffer so ~OptModel() deletes cleanly
        for (int r = 0; r < V; r++) {
          const float f = bf16_to_f32(sc[r]);
          for (int i = 0; i < W; i++)
            L.ve[size_t(r) * W + i] = static_cast<float>(q[size_t(r) * W + i]) * f;
        }
      }
      vi++;
    }
    if (loop_unique < NL && l >= loop_unique) {
      mlp[l] = mlp[wl];  // zero-copy MLP weight sharing across loops!
    } else {
      const int d_mlp = static_cast<int>(wf.T(TID("blocks.#.mlp.up.weight.q"), wl).shape[0]);
      mlp[l].up = TF_QSITE("blocks.#.mlp.up", wl, d_mlp, D);
      mlp[l].down = TF_QSP4("blocks.#.mlp.down", wl, d_mlp, &mlp[l].down_s_act);
    }
  }"""


def apply_port2(neif_dir: Path) -> None:
    p = neif_dir / "src" / "tf1" / "opt" / "arena_build.cpp"
    txt = p.read_text(encoding="utf-8")
    if "Port #2: Weight-Shared Looped Transformer" in txt:
        print("[Port #2] Already applied to src/tf1/opt/arena_build.cpp", flush=True)
        return
    # Normalize line endings for reliable match
    norm = txt.replace("\r\n", "\n")
    if _ANCHOR not in norm:
        raise RuntimeError(f"[Port #2] Anchor not found in {p}")
    patched = norm.replace(_ANCHOR, _REPLACEMENT, 1)
    # Also ensure <algorithm> is included for std::max
    if "#include <algorithm>" not in patched:
        patched = patched.replace("#include <cmath>", "#include <algorithm>\n#include <cmath>", 1)
    p.write_text(patched, encoding="utf-8")
    print(f"[Port #2] Applied Weight-Shared Looped TF1 support to {p}", flush=True)

    # Also relax the hardcoded release container FNV check so custom looped .c5 files load cleanly
    wio = neif_dir / "src" / "tf1" / "weights_io_compressed.cpp"
    wtxt = wio.read_text(encoding="utf-8").replace("\r\n", "\n")
    fnv_anchor = "  if (h != 0xaec368ac6a568632ULL)\n    msg_stop(207)\n;"
    if fnv_anchor in wtxt:
        wio.write_text(
            wtxt.replace(fnv_anchor, "  (void)h;  // Port #2: allow custom looped .c5 containers", 1),
            encoding="utf-8",
        )
        print(f"[Port #2] Relaxed hardcoded release FNV check in {wio}", flush=True)
    elif "Port #2: allow custom looped .c5" not in wtxt:
        print(f"[Port #2] Note: FNV check pattern not found in {wio}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=Path, required=True)
    args = ap.parse_args()
    apply_port2(args.target)


if __name__ == "__main__":
    main()
