#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

// SOLOMON-HYBRID v6: Token-Level (V=4096) Tier-1 BAYES-RAM Extractor (uint16 compact format: ~930 MB for all 100M enwik8!)
// Strictly causal before observing z[i] (ZERO target leakage!):
//   - Hierarchical Gasthaus HPYP (o0 + o1, o2, o3, o4, o6, o8 -> up to ~27 raw bytes!)
//   - Dedicated Skip-Token table (z[i-1], z[i-3])
//   - Unbounded Exact Token-Suffix index (3-tok & 6-tok -> 10..20+ raw bytes, 8M slots each)
//   - Online convex GLN probability mixer + 10-way hardware prefetch wave (~25s for all ~30M tokens!)
//   - 16 strictly-causal uint16_t features per token:
//       [0] p1_best (0..65535)  [1] s1_best (ID 0..4095)  [2] p2_best (0..65535)  [3] s2_best (ID 0..4095)
//       [4] p3_best (0..65535)  [5] s3_best (ID 0..4095)  [6] p_skip  (0..65535)  [7] s_skip  (ID 0..4095)
//       [8] ml_conf (0..65535)  [9] mpred   (ID 0..4095) [10] min(ml,64)/64      [11] max_ord/8
//      [12] ent_proxy          [13] f>=3 gate            [14] log1p(tot)/8       [15] gln_ratio
static inline uint64_t sm64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

static inline uint16_t to_u16(float v) {
  v = std::clamp(v, 0.0f, 1.0f);
  return uint16_t(std::lrintf(v * 65535.0f));
}

template <int K>
struct TokSlotK {
  uint32_t tag;
  uint16_t tot_c;
  uint8_t tot_t;
  uint8_t pad;
  uint16_t sym[K];
  uint8_t cnt[K];
  uint8_t tab[K];
};

template <int K>
struct TokTabK {
  std::vector<TokSlotK<K>> s;
  uint64_t mask;
  float d, th;
  void init(size_t n, float dd, float tt) {
    s.assign(n, TokSlotK<K>{});
    mask = n - 1;
    d = dd;
    th = tt;
  }
  inline void prefetch(uint64_t key) const {
    uint64_t h = sm64(key);
    size_t b = size_t(h & (mask & ~3ULL));
    __builtin_prefetch(&s[b], 1, 1);
  }
  inline float step(
      uint64_t key, uint16_t y, float pb,
      float& p1_out, uint16_t& s1_out,
      float& p2_out, uint16_t& s2_out,
      float& p3_out, uint16_t& s3_out,
      uint16_t& tot_out) {
    uint64_t h = sm64(key);
    uint32_t tg = uint32_t(h >> 32) | 1u;
    size_t b = size_t(h & (mask & ~3ULL));
    int hit = -1, emp = -1, lru = 0;
    uint16_t mc = 65535;
    for (int w = 0; w < 4; ++w) {
      if (s[b + w].tag == tg) { hit = w; break; }
      if (s[b + w].tag == 0 && emp < 0) emp = w;
      if (s[b + w].tot_c < mc) { mc = s[b + w].tot_c; lru = w; }
    }
    float p = pb;
    p1_out = 0.0f; s1_out = 0;
    p2_out = 0.0f; s2_out = 0;
    p3_out = 0.0f; s3_out = 0;
    tot_out = 0;
    if (hit >= 0) {
      auto& x = s[b + hit];
      tot_out = x.tot_c;
      float den = th + float(x.tot_c);
      float bm = (th + d * float(x.tot_t)) / den;
      int si = -1;
      for (int k = 0; k < K; ++k) {
        if (x.cnt[k]) {
          float pk = (float(x.cnt[k]) - d * float(x.tab[k])) / den;
          if (pk > p1_out) {
            p3_out = p2_out; s3_out = s2_out;
            p2_out = p1_out; s2_out = s1_out;
            p1_out = pk; s1_out = x.sym[k];
          } else if (pk > p2_out) {
            p3_out = p2_out; s3_out = s2_out;
            p2_out = pk; s2_out = x.sym[k];
          } else if (pk > p3_out) {
            p3_out = pk; s3_out = x.sym[k];
          }
          if (x.sym[k] == y) si = k;
        }
      }
      p = (si >= 0) ? ((float(x.cnt[si]) - d * float(x.tab[si])) / den + bm * pb) : (bm * pb);
      if (si >= 0) {
        if (x.cnt[si] == 255 || x.tot_c > 1200) {
          uint16_t nt = 0;
          uint8_t ntb = 0;
          for (int k = 0; k < K; ++k) {
            x.cnt[k] = (x.cnt[k] + 1) >> 1;
            x.tab[k] = std::min<uint8_t>(x.tab[k], x.cnt[k]);
            if (x.cnt[k] && !x.tab[k]) x.tab[k] = 1;
            nt += x.cnt[k];
            ntb += x.tab[k];
          }
          x.tot_c = nt;
          x.tot_t = ntb;
        }
        if (x.tab[si] < 15 && x.tab[si] < x.cnt[si] && (bm * pb) / (p + 1e-12f) > 0.35f) {
          x.tab[si]++;
          x.tot_t++;
        }
        x.cnt[si]++;
        x.tot_c++;
      } else {
        int dst = 0;
        for (int k = 1; k < K; ++k) if (x.cnt[k] < x.cnt[dst]) dst = k;
        x.tot_c = x.tot_c - x.cnt[dst] + 1;
        x.tot_t = x.tot_t - x.tab[dst] + 1;
        x.sym[dst] = y;
        x.cnt[dst] = 1;
        x.tab[dst] = 1;
      }
    } else {
      auto& x = s[b + (emp >= 0 ? emp : lru)];
      std::memset(&x, 0, sizeof(x));
      x.tag = tg;
      x.sym[0] = y;
      x.cnt[0] = 1;
      x.tab[0] = 1;
      x.tot_c = 1;
      x.tot_t = 1;
    }
    return p;
  }
};

int main(int argc, char** argv) {
  auto t0 = std::chrono::steady_clock::now();
  const char* in_tok_path = (argc > 1) ? argv[1] : "data/enwik8_bpe4096.u16";
  const char* out_path = (argc > 2) ? argv[2] : "data/hpyp_tok_v6.u16";
  size_t raw_bytes_ref = (argc > 3) ? std::stoull(argv[3]) : 100000000ULL;

  std::ifstream f(in_tok_path, std::ios::binary | std::ios::ate);
  if (!f) { std::fprintf(stderr, "Cannot open %s\n", in_tok_path); return 1; }
  size_t n_tok = size_t(f.tellg()) / sizeof(uint16_t);
  f.seekg(0, std::ios::beg);
  std::vector<uint16_t> z(n_tok);
  f.read(reinterpret_cast<char*>(z.data()), n_tok * sizeof(uint16_t));

  // Order 0 (V=4096)
  constexpr size_t V = 4096;
  std::vector<uint32_t> c0(V, 1);
  uint64_t tot0 = V;

  // Token-Level BAYES-RAM (~340 MiB total: fast MLP + zero thrashing on ~30M BPE tokens!)
  TokTabK<16> t1;    t1.init(1 << 15, 0.55f, 1.5f);    // ~2.4 MiB
  TokTabK<12> t2;    t2.init(1 << 19, 0.68f, 1.0f);    // ~28 MiB
  TokTabK<8>  t3;    t3.init(1 << 20, 0.76f, 0.7f);    // ~40 MiB
  TokTabK<4>  t4;    t4.init(1 << 21, 0.82f, 0.5f);    // ~52 MiB
  TokTabK<4>  t6;    t6.init(1 << 21, 0.86f, 0.4f);    // ~52 MiB
  TokTabK<4>  t8;    t8.init(1 << 21, 0.89f, 0.35f);   // ~52 MiB
  TokTabK<4>  tskip; tskip.init(1 << 20, 0.78f, 0.6f); // ~26 MiB (z[i-1], z[i-3])

  constexpr uint64_t HT_MASK = (1ULL << 23) - 1;
  std::vector<uint32_t> ht3(1 << 23, ~0u), ht6(1 << 23, ~0u); // 64 MiB
  uint32_t mp = 0;
  int ml = 0;
  float w0 = 0.7f, w1 = 0.3f;
  double bits_hpyp = 0.0, bits_mix = 0.0;

  std::ofstream out(out_path, std::ios::binary);
  std::vector<uint16_t> buf(65536 * 16);
  size_t bp = 0;

  for (size_t i = 0; i < n_tok; ++i) {
    uint16_t y = z[i];
    float gln_ratio = w1 / (w0 + w1);

    // Precompute rolling token keys & issue 9-way parallel hardware prefetch wave!
    uint64_t k1 = 0, k2 = 0, k3 = 0, k4 = 0, k6 = 0, k8 = 0, ksk = 0;
    uint64_t h3 = 0, h6 = 0;
    uint64_t r = 0;
    int maxL = (i < 8) ? int(i) : 8;
    for (int L = 1; L <= maxL; ++L) {
      r = r * 1315423911ULL + uint64_t(z[i - L]) + 1ULL;
      if (L == 1)      { k1 = r ^ (1ULL << 56); t1.prefetch(k1); }
      else if (L == 2) { k2 = r ^ (2ULL << 56); t2.prefetch(k2); }
      else if (L == 3) { k3 = r ^ (3ULL << 56); t3.prefetch(k3); h3 = sm64(r ^ 0xA5A5A5A5ULL); __builtin_prefetch(&ht3[h3 & HT_MASK], 1, 1); }
      else if (L == 4) { k4 = r ^ (4ULL << 56); t4.prefetch(k4); }
      else if (L == 6) { k6 = r ^ (6ULL << 56); t6.prefetch(k6); h6 = sm64(r ^ 0x5A5A5A5AULL); __builtin_prefetch(&ht6[h6 & HT_MASK], 1, 1); }
      else if (L == 8) { k8 = r ^ (8ULL << 56); t8.prefetch(k8); }
    }
    if (i >= 3) {
      ksk = (uint64_t(z[i - 1]) | (uint64_t(z[i - 3]) << 16)) ^ (99ULL << 56);
      tskip.prefetch(ksk);
    }

    float p = float(c0[y]) / float(tot0);
    if (tot0 < (1u << 26)) { c0[y]++; tot0++; }

    float p1_best = 0.0f, p2_best = 0.0f, p3_best = 0.0f;
    uint16_t s1_best = 0, s2_best = 0, s3_best = 0;
    int max_ord = 0;
    uint32_t best_tot = 0;

    auto consider = [&](int ord, float tp1, uint16_t ts1, float tp2, uint16_t ts2, float tp3, uint16_t ts3, uint16_t ttot) {
      if (ttot > 0) {
        max_ord = ord;
        if (tp1 >= p1_best) {
          p1_best = tp1; s1_best = ts1;
          p2_best = tp2; s2_best = ts2;
          p3_best = tp3; s3_best = ts3;
          best_tot = ttot;
        }
      }
    };

    float tp1, tp2, tp3;
    uint16_t ts1, ts2, ts3, ttot;
    if (maxL >= 1) { p = t1.step(k1, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(1, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }
    if (maxL >= 2) { p = t2.step(k2, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(2, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }
    if (maxL >= 3) { p = t3.step(k3, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(3, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }
    if (maxL >= 4) { p = t4.step(k4, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(4, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }
    if (maxL >= 6) { p = t6.step(k6, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(6, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }
    if (maxL >= 8) { p = t8.step(k8, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(8, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }

    float p_skip = 0.0f;
    uint16_t s_skip = 0;
    if (i >= 3) {
      (void)tskip.step(ksk, y, p, p_skip, s_skip, tp2, ts2, tp3, ts3, ttot);
    }

    // Exact Token-Suffix Match (3-tok / 6-tok = ~10..20+ raw bytes!) strictly causal before y
    if (ml > 0) { if (z[mp - 1] == z[i - 1]) ml++; else ml = 0; }
    uint16_t mpred = 0;
    float ml_conf = 0.0f;
    float pm = p;
    if (i >= 6) {
      if (ml == 0) {
        uint32_t p6 = ht6[h6 & HT_MASK];
        if (p6 != ~0u && p6 >= 6 && std::memcmp(z.data() + p6 - 6, z.data() + i - 6, 6 * sizeof(uint16_t)) == 0) {
          mp = p6; ml = 6;
        } else {
          uint32_t p3 = ht3[h3 & HT_MASK];
          if (p3 != ~0u && p3 >= 3 && std::memcmp(z.data() + p3 - 3, z.data() + i - 3, 3 * sizeof(uint16_t)) == 0) {
            mp = p3; ml = 3;
          }
        }
      }
      if (ml > 0) {
        mpred = z[mp];
        ml_conf = std::min(0.994f, 1.0f - 1.0f / (1.4f + 0.85f * float(ml)));
        pm = (y == mpred) ? ml_conf : (1.0f - ml_conf) / float(V - 1);
        mp++;
      }
      ht3[h3 & HT_MASK] = uint32_t(i);
      ht6[h6 & HT_MASK] = uint32_t(i);
    }

    float pc = std::clamp(p1_best, 1e-4f, 0.9999f);
    float ent_proxy = (-pc * std::log2(pc) - (1.0f - pc) * std::log2((1.0f - pc) / float(V - 1))) / 12.0f;

    uint16_t* row = buf.data() + bp * 16;
    row[0]  = to_u16(p1_best);
    row[1]  = s1_best;
    row[2]  = to_u16(p2_best);
    row[3]  = s2_best;
    row[4]  = to_u16(p3_best);
    row[5]  = s3_best;
    row[6]  = to_u16(p_skip);
    row[7]  = s_skip;
    row[8]  = to_u16(ml_conf);
    row[9]  = mpred;
    row[10] = to_u16(std::min(float(ml) / 64.0f, 1.0f));
    row[11] = to_u16(float(max_ord) / 8.0f);
    row[12] = to_u16(ent_proxy);
    row[13] = (best_tot >= 3) ? 65535 : 0;
    row[14] = to_u16(std::min(std::log1p(float(best_tot)) / 8.0f, 1.0f));
    row[15] = to_u16(gln_ratio);
    bp++;
    if (bp == 65536) { out.write(reinterpret_cast<const char*>(buf.data()), bp * 16 * sizeof(uint16_t)); bp = 0; }

    float pmix = (ml > 0) ? ((w0 * p + w1 * pm) / (w0 + w1)) : p;
    if (ml > 0) {
      w0 = std::clamp(w0 * (1.0f + 0.01f * (p / pmix - 1.0f)), 0.05f, 4.0f);
      w1 = std::clamp(w1 * (1.0f + 0.01f * (pm / pmix - 1.0f)), 0.05f, 4.0f);
    }
    bits_hpyp += -std::log2(std::max(p, 1e-7f));
    bits_mix  += -std::log2(std::max(pmix, 1e-7f));

    if ((i + 1) % 10000000ULL == 0 && (i + 1) < n_tok) {
      double dt_now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::printf("  [tok-hpyp] %lluM / %.1fM tokens (%.1fs) | running=%.4f bpt\n",
                  (unsigned long long)((i + 1) / 1000000ULL), double(n_tok) / 1e6, dt_now, bits_mix / double(i + 1));
      std::fflush(stdout);
    }
  }
  if (bp) out.write(reinterpret_cast<const char*>(buf.data()), bp * 16 * sizeof(uint16_t));
  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf(
      "Extracted %zu causal 16-dim v6 Token BAYES-RAM rows (%.1f MB u16) in %.1fs | "
      "RAW-bpb: HPYP=%.4f +ExactSuffix=%.4f bpb (%.2f MB on %zu raw B)\n",
      n_tok, double(n_tok) * 32.0 / 1e6, dt,
      bits_hpyp / double(raw_bytes_ref), bits_mix / double(raw_bytes_ref),
      bits_mix / 8e6, raw_bytes_ref);
  return 0;
}
