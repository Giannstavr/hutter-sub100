#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

static inline uint64_t sm64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

int main() {
  std::ifstream f("/home/antigravity/solomon_hybrid/data/enwik8_onion_tfidf.bin", std::ios::binary);
  std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  const size_t N = d.size(), EVAL = 90000000;
  std::vector<uint32_t> ht16(1 << 24, ~0u); // 64 MB exact 16-byte hash
  const uint64_t mask = (1ULL << 24) - 1;
  uint32_t mp = 0; int ml = 0;
  const int th[6] = {16, 20, 24, 32, 48, 64};
  uint64_t tot[6] = {}, hit[6] = {};
  for (size_t i = 16; i < N; ++i) {
    if (ml > 0) { if (d[mp - 1] == d[i - 1]) ml++; else ml = 0; }
    uint64_t a, b; std::memcpy(&a, d.data() + i - 16, 8); std::memcpy(&b, d.data() + i - 8, 8);
    uint64_t h = sm64(a ^ sm64(b));
    if (ml == 0) {
      uint32_t pp = ht16[h & mask];
      if (pp != ~0u && pp >= 16 && std::memcmp(d.data() + pp - 16, d.data() + i - 16, 16) == 0) {
        mp = pp; ml = 16;
        // Look backward to find true exact match length up to 128!
        while (ml < 128 && pp >= uint32_t(ml + 1) && i >= size_t(ml + 1) && d[pp - ml - 1] == d[i - ml - 1]) ml++;
      }
    }
    if (i >= EVAL && ml > 0) {
      bool ok = (d[mp] == d[i]);
      for (int k = 0; k < 6; ++k) if (ml >= th[k]) { tot[k]++; if (ok) hit[k]++; }
    }
    if (ml > 0) mp++;
    ht16[h & mask] = uint32_t(i);
  }
  std::printf("EXACT CAUSAL VERBATIM-SPAN SKIPPING CURVE (Full 90M warm -> 10M eval on enwik8_onion_tfidf.bin):\n");
  for (int k = 0; k < 6; ++k) {
    double pct = 100.0 * tot[k] / double(N - EVAL);
    double acc = tot[k] ? 100.0 * hit[k] / double(tot[k]) : 0.0;
    double p = acc / 100.0;
    double h2 = (p > 0 && p < 1) ? (-p * std::log2(p) - (1 - p) * std::log2(1 - p)) : 0.0;
    // Escape-only cost (Global Core fires ONLY on mismatch -> extra cost is solely the 1-bit match/escape flag H2!)
    double flag_mb_gb = h2 * (pct / 100.0) * 125.0;
    std::printf("  m >= %2d raw B : %5.2f%% bytes skipped | %6.2f%% next-byte hit | 1-bit flag entropy = %5.2f MB/GB\n",
                th[k], pct, acc, flag_mb_gb);
  }
  return 0;
}
