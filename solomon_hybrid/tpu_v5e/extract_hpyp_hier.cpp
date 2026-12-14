#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

// SOLOMON-HYBRID v5 Tier-1 BAYES-RAM Extractor (uint8 compact format: 1.60 GB for all 100M enwik8 bytes!)
// Features:
//   - Hierarchical Gasthaus HPYP (Dense o1 + orders 2, 3, 4, 6, 8, 12, 16) in ~740 MiB RAM
//   - Dedicated Skip-Byte context table (d[i-1], d[i-3], d[i-4], d[i-5])
//   - Unbounded ExactSuffix match index (8B / 16B, 16M slots each) + safe m >= 48B skip gate
//   - Online convex GLN probability mixer
//   - Emits 16 strictly-causal uint8 features [0..255] computed strictly BEFORE observing d[i] (ZERO leakage!):
//       [0] p1_best     [1] s1_best (exact byte)  [2] p2_best       [3] s2_best (exact byte)
//       [4] max_ord/16  [5] ent_proxy             [6] f>=3 gate     [7] log1p(tot)/8
//       [8] min(ml,64)  [9] mpred (exact byte)    [10] ml_conf      [11] ml>=48 skip gate
//       [12] p3_best    [13] s3_best (exact byte) [14] p_skip       [15] s_skip (exact byte)
static inline uint64_t sm64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

static inline uint8_t to_u8(float v) {
  v = std::clamp(v, 0.0f, 1.0f);
  return uint8_t(std::lrintf(v * 255.0f));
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
  void init(size_t n, float dd, float tt) {
    s.assign(n, SlotK<K>{});
    mask = n - 1;
    d = dd;
    th = tt;
  }
  inline void prefetch(uint64_t key) const {
    uint64_t h = sm64(key);
    size_t b = size_t(h & (mask & ~3ULL));
    __builtin_prefetch(&s[b], 1, 1);
  }
  // Computes causal top-3 stats BEFORE observing y, returns HPYP prob(y), then updates with y.
  inline float step(
      uint64_t key, uint8_t y, float pb,
      float& p1_out, uint8_t& s1_out,
      float& p2_out, uint8_t& s2_out,
      float& p3_out, uint8_t& s3_out,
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
  size_t lim = (argc > 1) ? std::stoull(argv[1]) : 100000000ULL;
  const char* in_path = (argc > 2) ? argv[2] : "data/enwik8_onion_tfidf.bin";
  const char* out_path = (argc > 3) ? argv[3] : "data/hpyp_feats_v5.u8";
  std::ifstream f(in_path, std::ios::binary);
  if (!f) { std::fprintf(stderr, "Cannot open %s\n", in_path); return 1; }
  std::vector<uint8_t> d(lim);
  f.read((char*)d.data(), lim);
  lim = size_t(f.gcount());

  // Order 0 + Dense Order 1 (128 KB)
  uint32_t c0[256];
  for (int i = 0; i < 256; ++i) c0[i] = 1;
  uint64_t tot0 = 256;
  std::vector<uint16_t> o1(256 * 256, 0);
  std::vector<uint32_t> o1_tot(256, 0);
  std::vector<uint16_t> o1_uniq(256, 0);
  std::vector<uint8_t> o1_top1(256, 0);
  std::vector<uint16_t> o1_top1_c(256, 0);

  // Right-sized v5 Tier-1 BAYES-RAM (~370 MiB total: fits 100M enwik8 cleanly with high MLP!)
  TabK<16> t2;    t2.init(1 << 17, 0.55f, 1.5f);     // 7.5 MiB
  TabK<12> t3;    t3.init(1 << 19, 0.65f, 1.0f);     // 23 MiB
  TabK<8>  t4;    t4.init(1 << 21, 0.72f, 0.7f);     // 67 MiB
  TabK<4>  t6;    t6.init(1 << 21, 0.78f, 0.5f);     // 42 MiB
  TabK<4>  t8;    t8.init(1 << 21, 0.82f, 0.4f);     // 42 MiB
  TabK<4>  t12;   t12.init(1 << 21, 0.85f, 0.35f);   // 42 MiB
  TabK<4>  t16;   t16.init(1 << 21, 0.88f, 0.30f);   // 42 MiB
  TabK<4>  tskip; tskip.init(1 << 20, 0.75f, 0.6f);  // 21 MiB (skip-byte d[i-1],d[i-3],d[i-4],d[i-5])

  // 8M-slot ExactSuffix tables (32 MiB each = 64 MiB)
  constexpr uint64_t HT_MASK = (1ULL << 23) - 1;
  std::vector<uint32_t> ht8(1 << 23, ~0u), ht16(1 << 23, ~0u);
  uint32_t mp = 0;
  int ml = 0;
  float w0 = 0.7f, w1 = 0.3f;
  double bits_hpyp_all = 0.0, bits_mix_all = 0.0;
  double bits_hpyp_tail = 0.0, bits_mix_tail = 0.0;
  size_t tail_start = (lim > 10000000) ? (lim - 10000000) : 0;

  std::ofstream out(out_path, std::ios::binary);
  std::vector<uint8_t> buf(65536 * 16);
  size_t bp = 0;

  for (size_t i = 0; i < lim; ++i) {
    uint8_t y = d[i];

    // Precompute all rolling keys & launch 10-way parallel hardware prefetch wave BEFORE DRAM stalls!
    uint64_t k2 = 0, k3 = 0, k4 = 0, k6 = 0, k8h = 0, k12 = 0, k16 = 0, ksk = 0;
    uint64_t h8 = 0, h16 = 0;
    uint64_t r = 0;
    int maxL = (i < 16) ? int(i) : 16;
    for (int L = 1; L <= maxL; ++L) {
      r = r * 1315423911ULL + uint64_t(d[i - L]) + 1ULL;
      if (L == 2)       { k2  = r ^ (2ULL << 56);  t2.prefetch(k2); }
      else if (L == 3)  { k3  = r ^ (3ULL << 56);  t3.prefetch(k3); }
      else if (L == 4)  { k4  = r ^ (4ULL << 56);  t4.prefetch(k4); }
      else if (L == 6)  { k6  = r ^ (6ULL << 56);  t6.prefetch(k6); }
      else if (L == 8)  { k8h = r ^ (8ULL << 56);  t8.prefetch(k8h); }
      else if (L == 12) { k12 = r ^ (12ULL << 56); t12.prefetch(k12); }
      else if (L == 16) { k16 = r ^ (16ULL << 56); t16.prefetch(k16); }
    }
    if (i >= 5) {
      ksk = (uint64_t(d[i - 1]) | (uint64_t(d[i - 3]) << 8) | (uint64_t(d[i - 4]) << 16) | (uint64_t(d[i - 5]) << 24)) ^ (99ULL << 56);
      tskip.prefetch(ksk);
    }
    if (i >= 16) {
      uint64_t s8, s16a;
      std::memcpy(&s8, d.data() + i - 8, 8);
      std::memcpy(&s16a, d.data() + i - 16, 8);
      h8 = sm64(s8);
      h16 = sm64(s16a ^ h8);
      __builtin_prefetch(&ht8[h8 & HT_MASK], 1, 1);
      __builtin_prefetch(&ht16[h16 & HT_MASK], 1, 1);
    }

    float p = float(c0[y]) / float(tot0);
    if (tot0 < (1u << 24)) { c0[y]++; tot0++; }

    float p1_best = 0.0f, p2_best = 0.0f, p3_best = 0.0f;
    uint8_t s1_best = 0, s2_best = 0, s3_best = 0;
    int max_ord = 0;
    uint32_t best_tot = 0;

    if (i >= 1) {
      uint8_t b1 = d[i - 1];
      uint32_t tot = o1_tot[b1];
      uint16_t cnt = o1[b1 * 256 + y];
      if (tot > 0) {
        float den = 2.0f + float(tot);
        float bm = (2.0f + 0.45f * float(o1_uniq[b1])) / den;
        p1_best = std::max(0.0f, (float(o1_top1_c[b1]) - 0.45f) / den);
        s1_best = o1_top1[b1];
        max_ord = 1;
        best_tot = tot;
        p = (cnt > 0) ? ((float(cnt) - 0.45f) / den + bm * p) : (bm * p);
      }
      if (cnt == 0) o1_uniq[b1]++;
      if (cnt < 60000) {
        uint16_t nc = ++o1[b1 * 256 + y];
        o1_tot[b1]++;
        if (nc > o1_top1_c[b1]) { o1_top1_c[b1] = nc; o1_top1[b1] = y; }
      }
    }

    auto consider = [&](int ord, float tp1, uint8_t ts1, float tp2, uint8_t ts2, float tp3, uint8_t ts3, uint16_t ttot) {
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
    uint8_t ts1, ts2, ts3;
    uint16_t ttot;
    if (maxL >= 2)  { p = t2.step(k2, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(2, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }
    if (maxL >= 3)  { p = t3.step(k3, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(3, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }
    if (maxL >= 4)  { p = t4.step(k4, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(4, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }
    if (maxL >= 6)  { p = t6.step(k6, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(6, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }
    if (maxL >= 8)  { p = t8.step(k8h, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(8, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }
    if (maxL >= 12) { p = t12.step(k12, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(12, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }
    if (maxL >= 16) { p = t16.step(k16, y, p, tp1, ts1, tp2, ts2, tp3, ts3, ttot); consider(16, tp1, ts1, tp2, ts2, tp3, ts3, ttot); }

    // Dedicated Skip-Byte channel (d[i-1], d[i-3], d[i-4], d[i-5])
    float p_skip = 0.0f;
    uint8_t s_skip = 0;
    if (i >= 5) {
      (void)tskip.step(ksk, y, p, p_skip, s_skip, tp2, ts2, tp3, ts3, ttot);
    }

    // Exact suffix match (8B / 16B) strictly causal before observing y
    if (ml > 0) { if (d[mp - 1] == d[i - 1]) ml++; else ml = 0; }
    uint8_t mpred = 0;
    float ml_conf = 0.0f;
    float pm = p;
    if (i >= 16) {
      if (ml == 0) {
        uint32_t p16 = ht16[h16 & HT_MASK];
        if (p16 != ~0u && p16 >= 16 && std::memcmp(d.data() + p16 - 16, d.data() + i - 16, 16) == 0) {
          mp = p16; ml = 16;
        } else {
          uint32_t p8 = ht8[h8 & HT_MASK];
          if (p8 != ~0u && p8 >= 8 && std::memcmp(d.data() + p8 - 8, d.data() + i - 8, 8) == 0) {
            mp = p8; ml = 8;
          }
        }
      }
      if (ml > 0) {
        mpred = d[mp];
        ml_conf = std::min(0.992f, 1.0f - 1.0f / (1.5f + 0.65f * float(ml)));
        pm = (y == mpred) ? ml_conf : (1.0f - ml_conf) / 255.0f;
        mp++;
      }
      ht8[h8 & HT_MASK] = uint32_t(i);
      ht16[h16 & HT_MASK] = uint32_t(i);
    }

    // Strictly causal entropy proxy from p1_best
    float pc = std::clamp(p1_best, 1e-4f, 0.9999f);
    float ent_proxy = (-pc * std::log2(pc) - (1.0f - pc) * std::log2((1.0f - pc) / 255.0f)) / 8.0f;

    uint8_t* row = buf.data() + bp * 16;
    row[0]  = to_u8(p1_best);
    row[1]  = s1_best;
    row[2]  = to_u8(p2_best);
    row[3]  = s2_best;
    row[4]  = to_u8(float(max_ord) / 16.0f);
    row[5]  = to_u8(ent_proxy);
    row[6]  = (best_tot >= 3) ? 255 : 0;                              // S1a Recall-Gated (f >= 3) gate
    row[7]  = to_u8(std::min(std::log1p(float(best_tot)) / 8.0f, 1.0f));
    row[8]  = to_u8(std::min(float(ml) / 64.0f, 1.0f));
    row[9]  = mpred;
    row[10] = to_u8(ml_conf);
    row[11] = (ml >= 48) ? 255 : 0;                                   // S1a verified safe m >= 48 B skip gate
    row[12] = to_u8(p3_best);
    row[13] = s3_best;
    row[14] = to_u8(p_skip);
    row[15] = s_skip;
    bp++;
    if (bp == 65536) { out.write((char*)buf.data(), bp * 16); bp = 0; }

    // Online GLN update AFTER observing y
    float pmix = (ml > 0) ? ((w0 * p + w1 * pm) / (w0 + w1)) : p;
    if (ml > 0) {
      w0 = std::clamp(w0 * (1.0f + 0.01f * (p / pmix - 1.0f)), 0.05f, 4.0f);
      w1 = std::clamp(w1 * (1.0f + 0.01f * (pm / pmix - 1.0f)), 0.05f, 4.0f);
    }
    double bh = -std::log2(std::max(p, 1e-7f));
    double bm_v = -std::log2(std::max(pmix, 1e-7f));
    bits_hpyp_all += bh;
    bits_mix_all += bm_v;
    if (i >= tail_start) {
      bits_hpyp_tail += bh;
      bits_mix_tail += bm_v;
    }
    if ((i + 1) % 25000000ULL == 0 && (i + 1) < lim) {
      double dt_now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::printf("  [hpyp] %lluM / %lluM bytes (%.1fs) | running +ExactSuffix=%.4f bpb\n",
                  (unsigned long long)((i + 1) / 1000000ULL), (unsigned long long)(lim / 1000000ULL),
                  dt_now, bits_mix_all / double(i + 1));
      std::fflush(stdout);
    }
  }
  if (bp) out.write((char*)buf.data(), bp * 16);
  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double n_tail = double(lim - tail_start);
  std::printf(
      "Extracted %zu causal 16-dim v5 BAYES-RAM rows (%.1f MB u8) in %.1fs | "
      "ALL-%lluM: HPYP=%.4f +ExactSuffix=%.4f bpb (%.2f MB) | tail-10M: %.4f bpb\n",
      lim, double(lim) * 16.0 / 1e6, dt,
      (unsigned long long)(lim / 1000000ULL), bits_hpyp_all / double(lim), bits_mix_all / double(lim),
      bits_mix_all / 8e6, bits_mix_tail / n_tail);
  return 0;
}
