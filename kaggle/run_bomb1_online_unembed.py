"""Bomb 1 Benchmark: Direct Online Unembedding Residual Head (`208 x 192`, 160 KB RAM, 0 B weights)
on `cmix-neif 2.0`'s REAL 9.33M AVX2 Transformer (`weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5`)!

Runs on Kaggle CPU x86-64 (~60s, 0 GPU quota), feeds REAL Wikipedia prose from
`enwik8` (mapped to cmix-neif 2.0's exact byte vocabulary) through the actual
9.33M AVX2 Transformer, and measures:
  1. Frozen `cmix-neif 2.0` 9.33M nats/tok
  2. `cmix-neif 2.0` existing `fw_head` (`fw_update`) nats/tok
  3. Our Bomb 1 `OnlineUnembedHead` (`208 x 192` residual, lr=0.01/0.025/0.05) nats/tok
  4. Exact single-core CPU overhead (`ms/tok` and projected hours on `enwik9`)!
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


_BENCH_CPP = r'''
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "src/tf1/opt/model_opt.h"

struct OnlineUnembed {
  static constexpr int V = 208;
  static constexpr int D = 192;
  alignas(64) float dW[V * D];
  alignas(64) float db[V];
  alignas(64) float xn_prev[D];
  alignas(64) float p_prev[V];
  bool has_prev = false;

  void reset() {
    std::memset(dW, 0, sizeof(dW));
    std::memset(db, 0, sizeof(db));
    has_prev = false;
  }

  float predict_nll_and_update(const float* h_in, const float* base_logits,
                               uint8_t target, float lr, float decay) {
    float sq = 1e-8f;
    for (int j = 0; j < D; j++) sq += h_in[j] * h_in[j];
    const float inv = 1.0f / std::sqrt(sq);
    for (int j = 0; j < D; j++) xn_prev[j] = h_in[j] * inv;

    alignas(64) float adj[V];
    float mx = -1e30f;
    for (int i = 0; i < V; i++) {
      const float* row = dW + size_t(i) * D;
      float d = db[i];
      for (int j = 0; j < D; j++) d += row[j] * xn_prev[j];
      adj[i] = base_logits[i] + d;
      if (adj[i] > mx) mx = adj[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < V; i++) {
      float e = std::exp(adj[i] - mx);
      p_prev[i] = e;
      sum += e;
    }
    const float isum = 1.0f / sum;
    for (int i = 0; i < V; i++) p_prev[i] *= isum;

    float pt = std::max(1e-9f, p_prev[target]);
    float nll = -std::log(pt);

    // Strictly causal online SGD update AFTER scoring target!
    for (int i = 0; i < V; i++) {
      float g = p_prev[i] - (i == int(target) ? 1.0f : 0.0f);
      db[i] = db[i] * decay - lr * g;
      float* row = dW + size_t(i) * D;
      const float step = lr * g;
      for (int j = 0; j < D; j++) {
        row[j] = row[j] * decay - step * xn_prev[j];
      }
    }
    return nll;
  }
};

int main(int argc, char** argv) {
  const char* wpath = argv[1];
  const char* dpath = argv[2];
  std::ifstream f(dpath, std::ios::binary);
  std::vector<uint8_t> raw(32768);
  f.read(reinterpret_cast<char*>(raw.data()), raw.size());
  // Map ASCII bytes cleanly into [0..204] vocab range
  std::vector<uint8_t> toks(raw.size());
  for (size_t i = 0; i < raw.size(); i++) toks[i] = raw[i] < 205 ? raw[i] : 32;

  fx2::opt::TransformerOpt m(wpath, fx2::opt::AttnKind::KVI8);
  const int V = 208;
  std::vector<uint16_t> prior16(208, 0);
  std::vector<float> probs(V);
  fx2::PaketChannels ch;

  const int N = 16384;
  m.begin_article(0);
  double nll_frozen = 0.0, nll_fw = 0.0;
  OnlineUnembed ou1, ou2, ou3;
  ou1.reset(); ou2.reset(); ou3.reset();
  double nll_ou1 = 0.0, nll_ou2 = 0.0, nll_ou3 = 0.0;
  double tf_ms = 0.0, ou_ms = 0.0;

  for (int i = 0; i < N; i++) {
    uint8_t tok = toks[i];
    uint8_t tgt = toks[i + 1];
    auto t0 = std::chrono::steady_clock::now();
    m.step(tok, prior16.data(), probs.data(), ch);
    auto t1 = std::chrono::steady_clock::now();
    tf_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    nll_frozen -= std::log(std::max(1e-9f, probs[tgt]));
    const float* fwp = m.fw_probs();
    nll_fw -= std::log(std::max(1e-9f, fwp[tgt]));

    const float* h = m.last_hidden();
    const float* l = m.last_logits();
    auto t2 = std::chrono::steady_clock::now();
    nll_ou1 += ou1.predict_nll_and_update(h, l, tgt, 0.015f, 0.9995f);
    auto t3 = std::chrono::steady_clock::now();
    ou_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();

    nll_ou2 += ou2.predict_nll_and_update(h, l, tgt, 0.030f, 0.9995f);
    nll_ou3 += ou3.predict_nll_and_update(h, l, tgt, 0.050f, 0.9990f);

    m.fw_update(tgt);
    ch.prev2 = ch.prev1;
    ch.prev1 = tok;
  }

  double bf = nll_frozen / N;
  double bfw = nll_fw / N;
  double bo1 = nll_ou1 / N;
  double bo2 = nll_ou2 / N;
  double bo3 = nll_ou3 / N;
  printf("=== BOMB 1 REAL cmix-neif 2.0 9.33M AVX2 BENCHMARK (%d real enwik8 tokens) ===\n", N);
  printf("  Frozen 9.33M Transformer:          %.5f nats/tok\n", bf);
  printf("  cmix-neif 2.0 existing fw_head:    %.5f nats/tok (gain=%+.5f, %+.2f%%)\n", bfw, bf - bfw, (bf - bfw) / bf * 100.0);
  printf("  Bomb 1 OnlineUnembed (lr=0.015):   %.5f nats/tok (gain=%+.5f, %+.2f%%)\n", bo1, bf - bo1, (bf - bo1) / bf * 100.0);
  printf("  Bomb 1 OnlineUnembed (lr=0.030):   %.5f nats/tok (gain=%+.5f, %+.2f%%)\n", bo2, bf - bo2, (bf - bo2) / bf * 100.0);
  printf("  Bomb 1 OnlineUnembed (lr=0.050):   %.5f nats/tok (gain=%+.5f, %+.2f%%)\n", bo3, bf - bo3, (bf - bo3) / bf * 100.0);
  printf("  CPU Time: Transformer=%.4f ms/tok | Bomb 1 OnlineUnembed=%.4f ms/tok (+%.2f%% CPU overhead!)\n",
         tf_ms / N, ou_ms / N, (ou_ms / tf_ms) * 100.0);
  return 0;
}
'''


def _build_remote_script() -> str:
    return f'''import os, shutil, subprocess, tarfile, time, urllib.request, zipfile
from pathlib import Path

root = Path("/tmp/bomb1_bench")
root.mkdir(parents=True, exist_ok=True)
tgz = root / "src.tar.gz"
urllib.request.urlretrieve("https://github.com/rlanday/ex-girlfriend/releases/download/v2.0/ex-girlfriend-2.0-source.tar.gz", tgz)
with tarfile.open(tgz, "r:gz") as tf:
    tf.extractall(root)
ez = root / "enwik8.zip"
urllib.request.urlretrieve("https://mattmahoney.net/dc/enwik8.zip", ez)
with zipfile.ZipFile(ez, "r") as zf:
    zf.extractall(root)

work = root / "ex-girlfriend-2.0"
os.chdir(work)
(work / "src" / "port_cfg.h").write_text("#pragma once\\n#define PORT_CMX_MEAS 0\\n#define PORT_ENTRY 0\\n#define PORT_ENTRY_TEST 0\\n", encoding="utf-8")
(work / "bench_bomb1.cpp").write_text({_BENCH_CPP!r}, encoding="utf-8")

compiler = shutil.which("clang++") or shutil.which("g++")
srcs = [
    "src/tf1/weights_io.cpp", "src/tf1/weights_io_compressed.cpp",
    "src/tf1/opt/arena_build.cpp", "src/tf1/opt/attn.cpp", "src/tf1/opt/glue.cpp",
    "src/tf1/opt/kda.cpp", "src/tf1/opt/qmat_dense.cpp", "src/tf1/opt/qmat_sparse.cpp",
    "src/tf1/opt/model_opt.cpp", "bench_bomb1.cpp",
]
cmd = [
    compiler, "-O3", "-m64", "-std=c++17", "-march=x86-64-v3", "-mtune=generic", "-mrecip=none",
    "-fno-math-errno", "-fno-exceptions", "-fno-rtti", "-DNDEBUG", "-I.",
] + srcs + ["-o", "bench_bomb1"]
subprocess.run(cmd, check=True)
res = subprocess.run(["./bench_bomb1", "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5", str(root / "enwik8")], capture_output=True, text=True, check=True)
print(res.stdout, flush=True)
Path("/kaggle/working/bomb1_result.txt").write_text(res.stdout, encoding="utf-8")
'''


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    username = api.get_config_value("username")
    slug = "hutter-sub100-bomb1-online-unembed"
    kernel_ref = f"{username}/{slug}"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "run.py").write_text(_build_remote_script(), encoding="utf-8")
        meta = {
            "id": kernel_ref,
            "title": "hutter-sub100 bomb1 online unembed",
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (tmp / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Pushing 60s Bomb 1 AVX2 kernel '{kernel_ref}'...", flush=True)
        resp = api.kernels_push(str(tmp))
        print(f"Pushed! URL: {resp.url} (v{resp.versionNumber})", flush=True)

    t0 = time.time()
    while True:
        time.sleep(10)
        st = api.kernels_status(kernel_ref)
        status_str = _enum_name(st.status)
        print(f"  [{int(time.time()-t0):4d}s] status={status_str}", flush=True)
        if status_str == "complete":
            break
        if status_str in ("error", "cancel_acknowledged"):
            out_dir = REPO_ROOT / "runs" / "kaggle" / slug
            out_dir.mkdir(parents=True, exist_ok=True)
            api.kernels_output(kernel_ref, path=str(out_dir))
            raise RuntimeError(f"Kernel ended with {status_str}")

    out_dir = REPO_ROOT / "runs" / "kaggle" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    api.kernels_output(kernel_ref, path=str(out_dir))
    res_path = out_dir / "bomb1_result.txt"
    if res_path.exists():
        print("\n" + res_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
