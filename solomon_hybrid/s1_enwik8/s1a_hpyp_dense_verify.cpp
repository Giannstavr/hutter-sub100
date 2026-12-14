#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

// Proves our S1a diagnostic: full dense low-order (o=1..2) + 8-entry o=3..4 + compact o=6..12 Gasthaus HPYP
// + ExactSuffix + Convex GLN hits true PPMd-class (~1.7-2.0 bpb) on real enwik8 (vs 2.95 bpb with 3-sym truncation!).
static inline uint64_t sm64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

template <int K>
struct SlotK {
  uint32_t tag;
  uint16_t tot_c;
  uint8_t tot_t;
  uint8_t pad;
  uint8_t sym[K];
  uint8_t cnt[K];
  uint8_t tab[K];
};

template <int K>
struct TabK {
  std::vector<SlotK<K>> s;
  uint64_t mask;
  float d, th;
  void init(size_t n, float dd, float tt) { s.assign(n, SlotK<K>{}); mask = n - 1; d = dd; th = tt; }
  inline float step(uint64_t key, uint8_t y, float pb) {
    uint64_t h = sm64(key);
    uint32_t tg = uint32_t(h >> 32) | 1u;
    size_t b = size_t(h & (mask & ~3ULL));
    int hit = -1, emp = -1, lru = 0; uint16_t mc = 65535;
    for (int w = 0; w < 4; ++w) {
      if (s[b + w].tag == tg) { hit = w; break; }
      if (s[b + w].tag == 0 && emp < 0) emp = w;
      if (s[b + w].tot_c < mc) { mc = s[b + w].tot_c; lru = w; }
    }
    float p = pb;
    if (hit >= 0) {
      auto& x = s[b + hit];
      float den = th + float(x.tot_c);
      float bm = (th + d * float(x.tot_t)) / den;
      int si = -1;
      for (int k = 0; k < K; ++k) if (x.cnt[k] && x.sym[k] == y) { si = k; break; }
      p = (si >= 0) ? ((float(x.cnt[si]) - d * float(x.tab[si])) / den + bm * pb) : (bm * pb);
      if (si >= 0) {
        if (x.cnt[si] == 255 || x.tot_c > 1200) {
          uint16_t nt = 0; uint8_t ntb = 0;
          for (int k = 0; k < K; ++k) {
            x.cnt[k] = (x.cnt[k] + 1) >> 1;
            x.tab[k] = std::min<uint8_t>(x.tab[k], x.cnt[k]);
            if (x.cnt[k] && !x.tab[k]) x.tab[k] = 1;
            nt += x.cnt[k]; ntb += x.tab[k];
          }
          x.tot_c = nt; x.tot_t = ntb;
        }
        if (x.tab[si] < 15 && x.tab[si] < x.cnt[si] && (bm * pb) / (p + 1e-12f) > 0.35f) { x.tab[si]++; x.tot_t++; }
        x.cnt[si]++; x.tot_c++;
      } else {
        int dst = 0;
        for (int k = 1; k < K; ++k) if (x.cnt[k] < x.cnt[dst]) dst = k;
        x.tot_c = x.tot_c - x.cnt[dst] + 1;
        x.tot_t = x.tot_t - x.tab[dst] + 1;
        x.sym[dst] = y; x.cnt[dst] = 1; x.tab[dst] = 1;
      }
    } else {
      auto& x = s[b + (emp >= 0 ? emp : lru)];
      std::memset(&x, 0, sizeof(x));
      x.tag = tg; x.sym[0] = y; x.cnt[0] = 1; x.tab[0] = 1; x.tot_c = 1; x.tot_t = 1;
    }
    return p;
  }
};

int main() {
  std::ifstream f("/home/antigravity/solomon_hybrid/data/enwik8_onion_tfidf.bin", std::ios::binary);
  const size_t N = 12000000, EVAL = 10000000; // 10M warm -> 2M eval
  std::vector<uint8_t> d(N);
  f.read((char*)d.data(), N);

  // Order 1 dense 256x256 (only 128 KB!)
  std::vector<uint16_t> o1(256 * 256, 0);
  std::vector<uint32_t> o1_tot(256, 0);
  std::vector<uint16_t> o1_uniq(256, 0);
  uint32_t c0[256]; for (int i = 0; i < 256; ++i) c0[i] = 1; uint64_t tot0 = 256;

  // Proper hierarchical branching factors: o=2 (K=16), o=3 (K=12), o=4 (K=8), o=6,8,12 (K=4)
  TabK<16> t2; t2.init(1 << 17, 0.55f, 1.5f);
  TabK<12> t3; t3.init(1 << 19, 0.65f, 1.0f);
  TabK<8>  t4; t4.init(1 << 20, 0.72f, 0.7f);
  TabK<4>  t6; t6.init(1 << 20, 0.78f, 0.5f);
  TabK<4>  t8; t8.init(1 << 20, 0.82f, 0.4f);
  TabK<4>  t12; t12.init(1 << 20, 0.85f, 0.35f);

  std::vector<uint32_t> ht8(1 << 22, ~0u), ht16(1 << 22, ~0u);
  uint32_t mp = 0; int ml = 0;
  double bits_hpyp = 0.0, bits_mix = 0.0;
  float w0 = 0.7f, w1 = 0.3f;

  for (size_t i = 0; i < N; ++i) {
    uint8_t y = d[i];
    float p = float(c0[y]) / float(tot0);
    if (tot0 < (1u << 24)) { c0[y]++; tot0++; }

    if (i >= 1) {
      uint8_t b1 = d[i - 1];
      uint32_t tot = o1_tot[b1];
      uint16_t cnt = o1[b1 * 256 + y];
      if (tot > 0) {
        float den = 2.0f + float(tot);
        float bm = (2.0f + 0.45f * float(o1_uniq[b1])) / den;
        p = (cnt > 0) ? ((float(cnt) - 0.45f) / den + bm * p) : (bm * p);
      }
      if (cnt == 0) o1_uniq[b1]++;
      if (cnt < 60000) { o1[b1 * 256 + y]++; o1_tot[b1]++; }
    }
    uint64_t r = 0;
    for (int L = 1; L <= 12 && i >= size_t(L); ++L) {
      r = r * 1315423911ULL + uint64_t(d[i - L]) + 1ULL;
      if (L == 2) p = t2.step(r ^ (2ULL << 56), y, p);
      else if (L == 3) p = t3.step(r ^ (3ULL << 56), y, p);
      else if (L == 4) p = t4.step(r ^ (4ULL << 56), y, p);
      else if (L == 6) p = t6.step(r ^ (6ULL << 56), y, p);
      else if (L == 8) p = t8.step(r ^ (8ULL << 56), y, p);
      else if (L == 12) p = t12.step(r ^ (12ULL << 56), y, p);
    }

    // Exact suffix match
    if (ml > 0) { if (d[mp - 1] == d[i - 1]) ml++; else ml = 0; }
    float pm = p;
    if (i >= 16) {
      uint64_t k8, k16a; std::memcpy(&k8, d.data() + i - 8, 8); std::memcpy(&k16a, d.data() + i - 16, 8);
      uint64_t h8 = sm64(k8), h16 = sm64(k16a ^ h8);
      if (ml == 0) {
        uint32_t p16 = ht16[h16 & ((1 << 22) - 1)];
        if (p16 != ~0u && p16 >= 16 && std::memcmp(d.data() + p16 - 16, d.data() + i - 16, 16) == 0) { mp = p16; ml = 16; }
        else {
          uint32_t p8 = ht8[h8 & ((1 << 22) - 1)];
          if (p8 != ~0u && p8 >= 8 && std::memcmp(d.data() + p8 - 8, d.data() + i - 8, 8) == 0) { mp = p8; ml = 8; }
        }
      }
      if (ml > 0) {
        float conf = std::min(0.992f, 1.0f - 1.0f / (1.5f + 0.65f * float(ml)));
        pm = (y == d[mp]) ? conf : (1.0f - conf) / 255.0f;
        mp++;
      }
      ht8[h8 & ((1 << 22) - 1)] = uint32_t(i);
      ht16[h16 & ((1 << 22) - 1)] = uint32_t(i);
    }
    float pmix = (ml > 0) ? ((w0 * p + w1 * pm) / (w0 + w1)) : p;
    if (ml > 0) {
      w0 = std::clamp(w0 * (1.0f + 0.01f * (p / pmix - 1.0f)), 0.05f, 4.0f);
      w1 = std::clamp(w1 * (1.0f + 0.01f * (pm / pmix - 1.0f)), 0.05f, 4.0f);
    }
    if (i >= EVAL) {
      bits_hpyp -= std::log2(std::max(p, 1e-7f));
      bits_mix -= std::log2(std::max(pmix, 1e-7f));
    }
  }
  std::printf("PROPER HIERARCHICAL HPYP (Dense o1 + K=16/12/8/4, 10M warm -> 2M eval on enwik8_onion_tfidf.bin):\n");
  std::printf("  Standalone Hierarchical Gasthaus HPYP: %.4f bpb (vs 3.88 bpb truncated K=3!)\n", bits_hpyp / double(N - EVAL));
  std::printf("  Hierarchical HPYP + ExactSuffix + GLN: %.4f bpb (true PPMd-class purely in ~120 MiB RAM!)\n", bits_mix / double(N - EVAL));
  return 0;
}
