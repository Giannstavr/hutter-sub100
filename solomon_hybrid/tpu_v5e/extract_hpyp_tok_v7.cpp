#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

// SOLOMON-HYBRID v7: Compact 16 B/tok (8 x uint16) enwik8/enwik9 Token BAYES-RAM Extractor
//   Usage: ./extract_hpyp_tok_v7 <in_tok.u16> <out_hf8.u16> <raw_bytes> [vocab_size=4096]
//   - 2x SMALLER on disk & PCIe than v6 (16 B/tok -> ~5.4 GB for ALL 340M enwik9 tokens, ~555 MB for enwik8!).
//   - Auto-scales hash tables: ~340 MiB on enwik8 (<80M tok), ~2.2 GiB on enwik9 (>=80M tok, <<10 GiB HP RAM!).
//   - Strictly causal before observing z[i] (ZERO target leakage!):
//       u16[0] = s1_best (0..V-1)    u16[1] = s2_best (0..V-1)    u16[2] = s3_best (0..V-1)
//       u16[3] = s_skip  (0..V-1)    u16[4] = mpred   (0..V-1)
//       u16[5] = (p1_u8 << 8) | p2_u8
//       u16[6] = (p3_u8 << 8) | p_skip_u8
//       u16[7] = (ml_conf_u8 << 8) | meta_u8
//                where meta_u8 = (ml_bkt[0..7] << 5) | (ord_bkt[0..7] << 2) | (f3_gate << 1) | gln_hi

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
  const char* in_tok_path = (argc > 1) ? argv[1] : "data/enwik9_bpe4096.u16";
  const char* out_path = (argc > 2) ? argv[2] : "data/hpyp_tok_v7.u16";
  const size_t raw_bytes_ref = (argc > 3) ? std::stoull(argv[3]) : 1000000000ULL;
  const size_t V = (argc > 4) ? std::stoull(argv[4]) : 4096ULL;

  std::ifstream f(in_tok_path, std::ios::binary | std::ios::ate);
  if (!f) { std::fprintf(stderr, "Cannot open %s\n", in_tok_path); return 1; }
  const size_t n_tok = size_t(f.tellg()) / sizeof(uint16_t);
  f.seekg(0, std::ios::beg);
  std::vector<uint16_t> z(n_tok);
  f.read(reinterpret_cast<char*>(z.data()), n_tok * sizeof(uint16_t));

  const bool is_enwik9 = (n_tok >= 80000000ULL);
  const int sh = is_enwik9 ? 2 : 0;  // 4x wider HPYP & suffix tables on enwik9 (~1.4 GiB vs ~340 MiB!)

  std::vector<uint32_t> c0(V, 1);
  uint64_t tot0 = V;

  TokTabK<16> t1;    t1.init(1ULL << (15 + (sh ? 1 : 0)), 0.55f, 1.5f);
  TokTabK<12> t2;    t2.init(1ULL << (19 + sh), 0.68f, 1.0f);
  TokTabK<8>  t3;    t3.init(1ULL << (20 + sh), 0.76f, 0.7f);
  TokTabK<4>  t4;    t4.init(1ULL << (21 + sh), 0.82f, 0.5f);
  TokTabK<4>  t6;    t6.init(1ULL << (21 + sh), 0.86f, 0.4f);
  TokTabK<4>  t8;    t8.init(1ULL << (21 + sh), 0.89f, 0.35f);
  TokTabK<4>  tskip; tskip.init(1ULL << (20 + sh), 0.78f, 0.6f);

  const size_t ht_sz = 1ULL << (23 + sh);  // 64 MiB on enwik8, 256 MiB on enwik9
  const uint64_t HT_MASK = ht_sz - 1;
  std::vector<uint32_t> ht3(ht_sz, ~0u), ht6(ht_sz, ~0u);
  uint32_t mp = 0;
  int ml = 0;
  float w0 = 0.7f, w1 = 0.3f;
  double bits_hpyp = 0.0, bits_mix = 0.0;

  std::ofstream out(out_path, std::ios::binary);
  std::vector<uint16_t> buf(65536 * 8);
  size_t bp = 0;
  const size_t log_every = is_enwik9 ? 50000000ULL : 10000000ULL;

  for (size_t i = 0; i < n_tok; ++i) {
    uint16_t y = z[i];
    float gln_ratio = w1 / (w0 + w1);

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
    if (tot0 < (1u << 28)) { c0[y]++; tot0++; }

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
    if (i >= 3) (void)tskip.step(ksk, y, p, p_skip, s_skip, tp2, ts2, tp3, ts3, ttot);

    // Exact Token-Suffix Match (3-tok / 6-tok) strictly causal before y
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

    uint8_t ml_bkt = (ml == 0) ? 0 : (ml < 4) ? 1 : (ml < 8) ? 2 : (ml < 16) ? 3 : (ml < 32) ? 4 : (ml < 64) ? 5 : (ml < 128) ? 6 : 7;
    uint8_t ord_bkt = uint8_t(std::min(7, max_ord));
    uint8_t meta_u8 = uint8_t((ml_bkt << 5) | (ord_bkt << 2) | ((best_tot >= 3 ? 1 : 0) << 1) | (gln_ratio >= 0.40f ? 1 : 0));

    uint16_t* row = buf.data() + bp * 8;
    row[0] = s1_best;
    row[1] = s2_best;
    row[2] = s3_best;
    row[3] = s_skip;
    row[4] = mpred;
    row[5] = uint16_t((uint16_t(to_u8(p1_best)) << 8) | uint16_t(to_u8(p2_best)));
    row[6] = uint16_t((uint16_t(to_u8(p3_best)) << 8) | uint16_t(to_u8(p_skip)));
    row[7] = uint16_t((uint16_t(to_u8(ml_conf)) << 8) | uint16_t(meta_u8));
    bp++;
    if (bp == 65536) { out.write(reinterpret_cast<const char*>(buf.data()), bp * 8 * sizeof(uint16_t)); bp = 0; }

    float pmix = (ml > 0) ? ((w0 * p + w1 * pm) / (w0 + w1)) : p;
    if (ml > 0) {
      w0 = std::clamp(w0 * (1.0f + 0.01f * (p / pmix - 1.0f)), 0.05f, 4.0f);
      w1 = std::clamp(w1 * (1.0f + 0.01f * (pm / pmix - 1.0f)), 0.05f, 4.0f);
    }
    bits_hpyp += -std::log2(std::max(p, 1e-7f));
    bits_mix  += -std::log2(std::max(pmix, 1e-7f));

    if ((i + 1) % log_every == 0 && (i + 1) < n_tok) {
      double dt_now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::printf("  [v7-hpyp] %lluM / %.1fM tokens (%.1fs) | running=%.4f bpt\n",
                  (unsigned long long)((i + 1) / 1000000ULL), double(n_tok) / 1e6, dt_now, bits_mix / double(i + 1));
      std::fflush(stdout);
    }
  }
  if (bp) out.write(reinterpret_cast<const char*>(buf.data()), bp * 8 * sizeof(uint16_t));
  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf(
      "v7 Extracted %zu compact 16B/tok BAYES-RAM rows (%.1f MB u16, %s tables) in %.1fs | "
      "RAW-bpb: HPYP=%.4f +ExactSuffix=%.4f bpb (%.2f MB on %zu raw B)\n",
      n_tok, double(n_tok) * 16.0 / 1e6, is_enwik9 ? "1.4GiB-enwik9" : "340MiB-enwik8", dt,
      bits_hpyp / double(raw_bytes_ref), bits_mix / double(raw_bytes_ref),
      bits_mix / 8e6, raw_bytes_ref);
  return 0;
}
