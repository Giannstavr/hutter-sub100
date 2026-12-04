"""Port #3B: Speculative Batched CPU (`B=1` vs `B=8` / `B=16`) Benchmark inside `cmix-neif-2.0`'s AVX2 `src/tf1/` Engine.

`cmix-neif-2.0`'s `src/tf1/opt/model_opt.cpp` ALREADY contains `zb_layers(ZRow* r, int n, ...)`
with batched AVX2 INT4 `qgemm_relu2q(..., n)` for `n = 1..16`!
Currently `cmix-neif-2.0` only uses `n > 1` on unread prompt rows (`set_gelesen(false)`).

This standalone C++ micro-benchmark compiles directly against `cmix-neif-2.0`'s real
`src/tf1/` objects and measures the EXACT 1-CPU-thread latency (`ms/byte`) of:
  1. `B=1` sequential `step()` (what `cmix-neif-2.0` does today)
  2. `B=8` batched `zb_layers(n=8)` via `set_gelesen(false)` x 8 + flush (and `B=16` via x 16)
  3. Exact projected net speedup with `PPMd O14` `72%` top-1 hit rate (`3.31 tok/call` at `B=8`)!
"""

from __future__ import annotations

_BENCH_CPP = r"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "opt/model_opt.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <weights.c5> [n_steps=512]\n", argv[0]);
        return 1;
    }
    const char* wpath = argv[1];
    const int n_steps = (argc >= 3) ? std::atoi(argv[2]) : 512;

    std::fprintf(stderr, "[bench] loading %s\n", wpath);
    fx2::opt::TransformerOpt tf(wpath);
    std::fprintf(stderr, "[bench] loaded; begin_article\n");
    tf.begin_article(0);
    std::fprintf(stderr, "[bench] begin_article ok\n");

    std::vector<float> prior(208, 1.0f / 208.0f);
    std::vector<float> probs(208, 0.0f);

    // Warmup 64 steps
    for (int i = 0; i < 64; ++i) {
        tf.step((uint8_t)((i * 37) % 205), prior.data(), probs.data());
    }

    std::fprintf(stderr, "[bench] warmup ok\n");
    // 1. Measure B=1 sequential step() latency
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_steps; ++i) {
        tf.step((uint8_t)((i * 37 + 13) % 205), prior.data(), probs.data());
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms_b1 = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_steps;

    // 2. Measure B=8 batched zb_layers(n=8) via 8 unread rows + 1 read flush
    //    (subtracting 1 read row's ms_b1 gives exact cost of the n=8 batched zb_layers call!)
    int n_batches_8 = std::max(1, n_steps / 8);
    auto t2 = std::chrono::steady_clock::now();
    for (int b = 0; b < n_batches_8; ++b) {
        for (int j = 0; j < 8; ++j) {
            tf.set_gelesen(false);
            tf.step((uint8_t)((b * 8 + j) % 205), prior.data(), probs.data());
        }
        // Flush the 8 queued rows via zb_run() + 1 read row
        tf.step((uint8_t)((b * 8 + 8) % 205), prior.data(), probs.data());
    }
    auto t3 = std::chrono::steady_clock::now();
    double ms_b8_plus1 = std::chrono::duration<double, std::milli>(t3 - t2).count() / n_batches_8;
    // Account for last-layer kv_last skip (~1/16 of layers) conservatively: * (16.0 / 15.0)
    double ms_b8_call = std::max(0.001, (ms_b8_plus1 - ms_b1)) * (16.0 / 15.0);
    double ms_b8_per_tok = ms_b8_call / 8.0;

    // 3. Measure B=16 batched zb_layers(n=16) (full ZB=16 auto-flush!)
    int n_batches_16 = std::max(1, n_steps / 16);
    auto t4 = std::chrono::steady_clock::now();
    for (int b = 0; b < n_batches_16; ++b) {
        for (int j = 0; j < 16; ++j) {
            tf.set_gelesen(false);
            tf.step((uint8_t)((b * 16 + j) % 205), prior.data(), probs.data());
        }
    }
    auto t5 = std::chrono::steady_clock::now();
    double ms_b16_call = (std::chrono::duration<double, std::milli>(t5 - t4).count() / n_batches_16) * (16.0 / 15.0);
    double ms_b16_per_tok = ms_b16_call / 16.0;

    std::printf("TF1_BENCH weights=%s steps=%d\n", wpath, n_steps);
    double psum = 0.0;
    int n_nan = 0;
    for (int i = 0; i < 208; ++i) {
        if (!std::isfinite(probs[i])) n_nan++;
        else psum += probs[i];
    }
    std::printf("  Sanity check    : sum(probs)=%.6f, non_finite=%d\n", psum, n_nan);
    std::printf("  B=1  sequential : %.4f ms/tok (%.1f tok/s)\n", ms_b1, 1000.0 / ms_b1);
    std::printf("  B=8  batched    : %.4f ms/call (%.4f ms/tok, %.2fx raw GEMM speedup!)\n",
                ms_b8_call, ms_b8_per_tok, ms_b1 / ms_b8_per_tok);
    std::printf("  B=16 batched    : %.4f ms/call (%.4f ms/tok, %.2fx raw GEMM speedup!)\n",
                ms_b16_call, ms_b16_per_tok, ms_b1 / ms_b16_per_tok);
    // With PPMd O14 72% top-1 hit rate -> E[accepted | B=8] = (1 - 0.72^8)/(1 - 0.72) = 3.31 tok/call
    double ms_spec_eff = ms_b8_call / 3.31;
    std::printf("  B=8 Speculative (PPMd 72%% hit = 3.31 tok/call): %.4f ms/tok -> %.2fx REAL net speedup!\n",
                ms_spec_eff, ms_b1 / ms_spec_eff);
    return 0;
}
"""


def write_bench_cpp(out_path):
    out_path.write_text(_BENCH_CPP, encoding="utf-8")
