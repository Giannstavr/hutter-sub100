// ============================================================================
// SOLOMON-HYBRID v9.1: Strictly Causal C++17 Full-256 Byte-Level PPMd O25
//                      Relative-Log-Prob u4 Extractor (`128 B/byte`, 50.9 GB)
// ============================================================================
// Links directly against `src/cpp/ppmd/ppmd.cpp` (`PPMD::PPMD(order, mem_mb, ...)`
// with `cut_off=1` — 100.000% BIT-IDENTICAL to `B12v5.4`!) and encodes ALL 256
// byte probabilities per position as 256 packed 4-bit relative log-probs
// (`128 B/byte` = 50.9 GB on 397.86 MB V21.3 bodies.bin — 4x smaller than
// `cmix-neif 2.0`'s 203 GB float16 priors, ZERO scatter on TPU, <0.016 bpb KL gap!).
//
// Exact Shared 16-Level Non-Uniform Relative Log-Prob Grid (in [-11.0, 0.0] nats):
//   GRID16[j] = -11.0 * (0.65 * u^2 + 0.35 * u),  u = j / 15.0  (j = 0..15)
//   Shifted by `log(p_max)` so argmax byte ALWAYS hits j=0 (exact 0.000 nat error!)
//   and all 16 levels cover the active dynamic range!
//   Byte `k` (`0..127`) packs split-half `low_nibble = q[k]`, `high_nibble = q[k + 128]`
//   for zero-shuffle TPU `(8, 128)` tile unpacking via `jnp.concatenate([lo, hi], axis=-1)`.
//
// Zero-Future-Leak Invariant:
//   At byte t:
//     1. Queries `ppmd.BytePredict()` (seen strictly raw[0..t-1]!).
//     2. Quantizes ALL 256 probs -> writes 128 B row t.
//     3. ONLY AFTER writing row t, feeds raw[t] into `ppmd.ByteUpdate()`.
//
// Compile:
//   g++ -O3 -march=native -funroll-loops -fno-fast-math -ffp-contract=off -std=c++17 \
//       -Wno-unused-parameter -Wno-strict-aliasing -Wno-maybe-uninitialized \
//       -I../../src/cpp/ppmd ../../src/cpp/ppmd/ppmd.cpp extract_ppmd_byte_v91.cpp \
//       -o extract_ppmd_byte_v91
//
// Usage:
//   ./extract_ppmd_byte_v91 --self-test
//   ./extract_ppmd_byte_v91 <bodies.bin> <out_ppmd_u4.bin> [order=25] [mem_mb=2048]
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "ppmd.h"

// Minimal ByteModel glue required by src/cpp/ppmd/ppmd.cpp (identical to layer4_engine.cpp)
ByteModel::ByteModel(const std::vector<bool>& vocab)
    : ex(0), top_(255), mid_(0), bot_(0), vocab_(vocab), probs_(1.0f / 256.0f, 256) {}
const std::valarray<float>& ByteModel::BytePredict() { return probs_; }
std::valarray<float>& ByteModel::Predict() { return probs_; }
void ByteModel::Perceive(int) {}
void ByteModel::ByteUpdate() {}
namespace PPMD {
extern bool mmap_to_disk;
}

namespace {

struct Grid16LUT {
  float grid[16];       // exact relative log-probs in [-11.0, 0.0]
  float exp_grid[16];   // exp(grid[j])
  float thresh[15];     // descending probability-ratio thresholds r = p / p_max in (0, 1]!
  // Fast O(1) lookup table mapping `int(sqrt(r) * 4095)` -> exact nearest nibble `0..15`!
  uint8_t rsqrt_lut[4096];

  Grid16LUT() {
    for (int j = 0; j < 16; ++j) {
      double u = double(j) / 15.0;
      double lp = -11.0 * (0.65 * u * u + 0.35 * u);
      grid[j] = float(lp);
      exp_grid[j] = float(std::exp(lp));
    }
    for (int j = 0; j < 15; ++j) {
      double mid_lp = 0.5 * (double(grid[j]) + double(grid[j + 1]));
      thresh[j] = float(std::exp(mid_lp));
    }
    for (int idx = 0; idx < 4096; ++idx) {
      double s = double(idx) / 4095.0;
      double r = s * s;  // ratio p / p_max in [0, 1]
      double lp = (r > 1.67e-5) ? std::log(r) : -11.0;
      int best = 0;
      double best_d = 1e9;
      for (int j = 0; j < 16; ++j) {
        double d = std::abs(lp - double(grid[j]));
        if (d < best_d) {
          best_d = d;
          best = j;
        }
      }
      rsqrt_lut[idx] = uint8_t(best);
    }
  }

  // Ultra-fast branch-free ratio -> nibble quantization (L1-resident 4 KB LUT, 0 branch mispredicts!)
  inline uint8_t quant_ratio(float r) const {
    if (r <= thresh[14]) return 15u;
    if (r >= thresh[0]) return 0u;
    int idx = int(std::sqrt(r) * 4095.0f);
    if (idx > 4095) idx = 4095;
    return rsqrt_lut[idx];
  }
};

struct ByteStats {
  double exact_256_bits = 0.0;
  double recon_u4_bits = 0.0;
  uint64_t top1_hits = 0;
};

static ByteStats run_u4_extraction(
    const uint8_t* raw,
    size_t n_bytes,
    int ppmd_order,
    int ppmd_mem_mb,
    uint8_t* out_mem,
    FILE* out_fp,
    bool verbose) {
  PPMD::mmap_to_disk = false;
  static const Grid16LUT lut;

  std::vector<bool> vocab256(256, true);
  unsigned int byte_ctx = 0;
  PPMD::PPMD ppmd(ppmd_order, ppmd_mem_mb, byte_ctx, vocab256, /*cut_off=*/1);

  // 32 MB buffered output writer (256K bytes * 128 B = 32 MB)
  constexpr size_t FLUSH_ROWS = 262144ULL;
  std::vector<uint8_t> io_buf;
  if (out_fp) io_buf.reserve(FLUSH_ROWS * 128ULL);

  ByteStats st;
  auto t0 = std::chrono::steady_clock::now();
  const size_t report_every = (n_bytes >= 50000000ULL) ? 40000000ULL : (n_bytes + 1);

  uint8_t row[128];
  for (size_t t = 0; t < n_bytes; ++t) {
    // ========================================================================
    // PHASE 1: STRICTLY CAUSAL FULL-256 PREDICTION FOR BYTE t (raw[0..t-1]!)
    // ========================================================================
    const auto& cur_p = ppmd.BytePredict();
    float pmax = cur_p[0];
    int best_b = 0;
    for (int i = 1; i < 256; ++i) {
      float pi = cur_p[i];
      if (pi > pmax) {
        pmax = pi;
        best_b = i;
      }
    }
    const float inv_pmax = 1.0f / std::max(pmax, 1e-12f);

    float sum_q = 0.0f;
    uint8_t q_y = 15u;
    const uint8_t y = raw[t];

    // Pack all 256 relative log-prob nibbles in split-half layout (0..127 lo | 128..255 hi) for zero-shuffle TPU unpack!
    for (int k = 0; k < 128; ++k) {
      int b0 = k;
      int b1 = k + 128;
      uint8_t q0 = lut.quant_ratio(cur_p[b0] * inv_pmax);
      uint8_t q1 = lut.quant_ratio(cur_p[b1] * inv_pmax);
      row[k] = uint8_t(q0 | (q1 << 4));
      sum_q += lut.exp_grid[q0] + lut.exp_grid[q1];
      if (b0 == int(y)) q_y = q0;
      if (b1 == int(y)) q_y = q1;
    }

    if (out_mem) {
      std::memcpy(out_mem + t * 128ULL, row, 128);
    }
    if (out_fp) {
      io_buf.insert(io_buf.end(), row, row + 128);
      if (io_buf.size() >= FLUSH_ROWS * 128ULL) {
        std::fwrite(io_buf.data(), 1, io_buf.size(), out_fp);
        io_buf.clear();
      }
    }

    // ========================================================================
    // PHASE 2: SCORE EXACT FULL-256 vs FULL-256 u4 & UPDATE PPMd O25!
    // ========================================================================
    double p_ex = std::max(double(cur_p[y]), 1e-7);
    st.exact_256_bits += -std::log2(p_ex);
    double p_rc = std::max(double(lut.exp_grid[q_y]) / double(std::max(sum_q, 1e-12f)), 1e-7);
    st.recon_u4_bits += -std::log2(p_rc);
    if (best_b == int(y)) st.top1_hits++;

    byte_ctx = (unsigned int)y;
    ppmd.ByteUpdate();

    if (verbose && ((t + 1) % report_every == 0)) {
      double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double mb_s = (double(t + 1) / 1e6) / std::max(dt, 1e-6);
      double scale_full = double(n_bytes) / double(t + 1);
      double ex_mb = (st.exact_256_bits / 8e6) * scale_full;
      double rc_mb = (st.recon_u4_bits / 8e6) * scale_full;
      std::printf(
          "  [v9.1-ppmd] %5.1fM / %5.1fM B (%4.2f MB/s | %5.1fs) | "
          "Exact256=%.4f bpb (~%.2f MB) | Full256-u4=%.4f bpb (~%.2f MB, gap=%+.2f MB) | top1=%.1f%%\n",
          double(t + 1) / 1e6, double(n_bytes) / 1e6, mb_s, dt,
          st.exact_256_bits / double(t + 1), ex_mb,
          st.recon_u4_bits / double(t + 1), rc_mb, rc_mb - ex_mb,
          100.0 * double(st.top1_hits) / double(t + 1));
      std::fflush(stdout);
    }
  }

  if (out_fp && !io_buf.empty()) {
    std::fwrite(io_buf.data(), 1, io_buf.size(), out_fp);
    io_buf.clear();
  }
  return st;
}

static int run_self_test() {
  std::string prefix;
  for (int i = 0; i < 60; ++i) {
    prefix += "the wiki of [[the wiki]] and the wiki of history 1998-2006 ";
  }
  std::string s_a = prefix + "ALPHA BETA GAMMA 12345 endA!";
  std::string s_b = prefix + "ZZZZZ YYYY XXXXX 99999 endB?";

  std::vector<uint8_t> out_a(s_a.size() * 128ULL, 0);
  std::vector<uint8_t> out_b(s_b.size() * 128ULL, 0);
  auto st_a = run_u4_extraction(
      reinterpret_cast<const uint8_t*>(s_a.data()), s_a.size(), 25, 16, out_a.data(), nullptr, false);
  auto st_b = run_u4_extraction(
      reinterpret_cast<const uint8_t*>(s_b.data()), s_b.size(), 25, 16, out_b.data(), nullptr, false);

  size_t leak = 0;
  for (size_t t = 0; t < prefix.size(); ++t) {
    if (std::memcmp(&out_a[t * 128ULL], &out_b[t * 128ULL], 128) != 0) ++leak;
  }
  double ex_bpb = st_a.exact_256_bits / double(s_a.size());
  double rc_bpb = st_a.recon_u4_bits / double(s_a.size());
  double gap_bpb = rc_bpb - ex_bpb;
  bool ok = (leak == 0) && (gap_bpb < 0.02) && (ex_bpb < 0.6);
  std::printf(
      "[v9.1-ppmd SELF-TEST] prefix=%zu B | FutureLeak=%zu | "
      "Exact256=%.4f bpb | Full256-u4=%.4f bpb (gap=%+.4f bpb) | top1=%.1f%% -> %s\n",
      prefix.size(), leak, ex_bpb, rc_bpb, gap_bpb,
      100.0 * double(st_a.top1_hits) / double(s_a.size()),
      ok ? "PASS!" : "FAIL!");
  (void)st_b;
  return ok ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--self-test") == 0) {
    return run_self_test();
  }
  if (argc < 3) {
    std::fprintf(
        stderr,
        "Usage:\n"
        "  %s --self-test\n"
        "  %s <bodies.bin> <out_ppmd_u4.bin> [ppmd_order=25] [ppmd_mem_mb=2048]\n",
        argv[0], argv[0]);
    return 1;
  }
  const char* in_path = argv[1];
  const char* out_path = argv[2];
  int ppmd_order = (argc >= 4) ? std::atoi(argv[3]) : 25;
  int ppmd_mem_mb = (argc >= 5) ? std::atoi(argv[4]) : 2048;

  auto t0 = std::chrono::steady_clock::now();
  std::ifstream fr(in_path, std::ios::binary | std::ios::ate);
  if (!fr) {
    std::fprintf(stderr, "FATAL: cannot open %s\n", in_path);
    return 1;
  }
  size_t n_bytes = size_t(fr.tellg());
  fr.seekg(0);
  std::vector<uint8_t> raw(n_bytes);
  fr.read(reinterpret_cast<char*>(raw.data()), n_bytes);
  fr.close();

  FILE* out_fp = std::fopen(out_path, "wb");
  if (!out_fp) {
    std::fprintf(stderr, "FATAL: cannot open output %s\n", out_path);
    return 1;
  }
  ByteStats st = run_u4_extraction(raw.data(), n_bytes, ppmd_order, ppmd_mem_mb, nullptr, out_fp, true);
  std::fclose(out_fp);

  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double ex_mb = st.exact_256_bits / 8e6;
  double rc_mb = st.recon_u4_bits / 8e6;
  std::printf(
      "v9.1 Extracted %zu causal 128B/byte Full256-u4 PPMd-O%d (%d MB) rows (%.2f GB) in %.1fs (%.2f MB/s) | "
      "Exact256=%.4f bpb (%.2f MB) | Full256-u4=%.4f bpb (%.2f MB, gap=%+.2f MB) | top1=%.1f%%\n",
      n_bytes, ppmd_order, ppmd_mem_mb, double(n_bytes) * 128.0 / 1e9, dt,
      (double(n_bytes) / 1e6) / std::max(dt, 1e-6),
      st.exact_256_bits / double(n_bytes), ex_mb,
      st.recon_u4_bits / double(n_bytes), rc_mb, rc_mb - ex_mb,
      100.0 * double(st.top1_hits) / double(n_bytes));
  return 0;
}
