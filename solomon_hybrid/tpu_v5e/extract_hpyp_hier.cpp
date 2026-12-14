#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

// Verified S1a Hierarchical Gasthaus HPYP (Dense o1 + K=16/12/8/4) + ExactSuffix (8/16B) + Convex GLN
// Emits 16 strictly-causal quantized int16 features (scaled by 32767, range [-1, 1]) per byte i
// computed strictly BEFORE observing d[i] (zero target leakage!).
static inline uint64_t sm64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

static inline int16_t to_i16(float v) {
  v = std::clamp(v, -1.0f, 1.0f);
  return int16_t(std::lrintf(v * 32767.0f));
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
  // Computes causal top-2 stats BEFORE observing y, returns HPYP prob(y), then updates with y.
  inline float step(
      uint64_t key, uint8_t y, float pb,
      float& p1_out, uint8_t& s1_out, float& p2_out, uint8_t& s2_out, uint16_t& tot_out) {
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
    p1_out = 0.0f; s1_out = 0; p2_out = 0.0f; s2_out = 0; tot_out = 0;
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
            p2_out = p1_out; s2_out = s1_out;
            p1_out = pk; s1_out = x.sym[k];
          } else if (pk > p2_out) {
            p2_out = pk; s2_out = x.sym[k];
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
  size_t lim = (argc > 1) ? std::stoull(argv[1]) : 20000000ULL;
  const char* in_path = (argc > 2) ? argv[2] : "data/enwik8_onion_tfidf.bin";
  const char* out_path = (argc > 3) ? argv[3] : "data/hpyp_feats.i16";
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

  // Verified S1a hierarchical branching factors (~120 MiB RAM total)
  TabK<16> t2; t2.init(1 << 17, 0.55f, 1.5f);
  TabK<12> t3; t3.init(1 << 19, 0.65f, 1.0f);
  TabK<8>  t4; t4.init(1 << 20, 0.72f, 0.7f);
  TabK<4>  t6; t6.init(1 << 20, 0.78f, 0.5f);
  TabK<4>  t8; t8.init(1 << 20, 0.82f, 0.4f);
  TabK<4>  t12; t12.init(1 << 20, 0.85f, 0.35f);

  std::vector<uint32_t> ht8(1 << 22, ~0u), ht16(1 << 22, ~0u);
  uint32_t mp = 0;
  int ml = 0;
  float w0 = 0.7f, w1 = 0.3f;
  double bits_hpyp = 0.0, bits_mix = 0.0;
  size_t eval_start = (lim > 2000000) ? (lim - 2000000) : 0;

  std::ofstream out(out_path, std::ios::binary);
  std::vector<int16_t> buf(65536 * 16);
  size_t bp = 0;

  for (size_t i = 0; i < lim; ++i) {
    uint8_t y = d[i];
    // Record causal GLN weight BEFORE observing y
    float gln_ratio = w1 / (w0 + w1);

    float p = float(c0[y]) / float(tot0);
    if (tot0 < (1u << 24)) { c0[y]++; tot0++; }

    float p1_best = 0.0f, p2_best = 0.0f;
    uint8_t s1_best = 0, s2_best = 0;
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

    auto consider = [&](int ord, float tp1, uint8_t ts1, float tp2, uint8_t ts2, uint16_t ttot) {
      if (ttot > 0) {
        max_ord = ord;
        if (tp1 >= p1_best) {
          p1_best = tp1; s1_best = ts1; p2_best = tp2; s2_best = ts2; best_tot = ttot;
        }
      }
    };

    uint64_t r = 0;
    for (int L = 1; L <= 12 && i >= size_t(L); ++L) {
      r = r * 1315423911ULL + uint64_t(d[i - L]) + 1ULL;
      float tp1 = 0.0f, tp2 = 0.0f;
      uint8_t ts1 = 0, ts2 = 0;
      uint16_t ttot = 0;
      if (L == 2) { p = t2.step(r ^ (2ULL << 56), y, p, tp1, ts1, tp2, ts2, ttot); consider(2, tp1, ts1, tp2, ts2, ttot); }
      else if (L == 3) { p = t3.step(r ^ (3ULL << 56), y, p, tp1, ts1, tp2, ts2, ttot); consider(3, tp1, ts1, tp2, ts2, ttot); }
      else if (L == 4) { p = t4.step(r ^ (4ULL << 56), y, p, tp1, ts1, tp2, ts2, ttot); consider(4, tp1, ts1, tp2, ts2, ttot); }
      else if (L == 6) { p = t6.step(r ^ (6ULL << 56), y, p, tp1, ts1, tp2, ts2, ttot); consider(6, tp1, ts1, tp2, ts2, ttot); }
      else if (L == 8) { p = t8.step(r ^ (8ULL << 56), y, p, tp1, ts1, tp2, ts2, ttot); consider(8, tp1, ts1, tp2, ts2, ttot); }
      else if (L == 12) { p = t12.step(r ^ (12ULL << 56), y, p, tp1, ts1, tp2, ts2, ttot); consider(12, tp1, ts1, tp2, ts2, ttot); }
    }

    // Exact suffix match (8B / 16B) strictly causal before observing y
    if (ml > 0) { if (d[mp - 1] == d[i - 1]) ml++; else ml = 0; }
    uint8_t mpred = 0;
    float ml_conf = 0.0f;
    float pm = p;
    if (i >= 16) {
      uint64_t k8, k16a;
      std::memcpy(&k8, d.data() + i - 8, 8);
      std::memcpy(&k16a, d.data() + i - 16, 8);
      uint64_t h8 = sm64(k8), h16 = sm64(k16a ^ h8);
      if (ml == 0) {
        uint32_t p16 = ht16[h16 & ((1 << 22) - 1)];
        if (p16 != ~0u && p16 >= 16 && std::memcmp(d.data() + p16 - 16, d.data() + i - 16, 16) == 0) {
          mp = p16; ml = 16;
        } else {
          uint32_t p8 = ht8[h8 & ((1 << 22) - 1)];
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
      ht8[h8 & ((1 << 22) - 1)] = uint32_t(i);
      ht16[h16 & ((1 << 22) - 1)] = uint32_t(i);
    }

    // Strictly causal entropy proxy from p1_best
    float pc = std::clamp(p1_best, 1e-4f, 0.9999f);
    float ent_proxy = (-pc * std::log2(pc) - (1.0f - pc) * std::log2((1.0f - pc) / 255.0f)) / 8.0f;

    int16_t* row = buf.data() + bp * 16;
    row[0]  = to_i16(p1_best);
    row[1]  = to_i16(float(s1_best) / 255.0f);
    row[2]  = to_i16(p2_best);
    row[3]  = to_i16(float(s2_best) / 255.0f);
    row[4]  = to_i16(float(max_ord) / 12.0f);
    row[5]  = to_i16(ent_proxy);
    row[6]  = to_i16((best_tot >= 3) ? 1.0f : 0.0f);               // S1a Recall-Gated (f >= 3) gate
    row[7]  = to_i16(std::min(std::log1p(float(best_tot)) / 8.0f, 1.0f));
    row[8]  = to_i16(std::min(float(ml) / 64.0f, 1.0f));
    row[9]  = to_i16(float(mpred) / 255.0f);
    row[10] = to_i16(ml_conf);
    row[11] = to_i16((ml >= 48) ? 1.0f : 0.0f);                    // S1a verified safe m >= 48 B skip gate!
    row[12] = to_i16((i > 0) ? float(d[i - 1]) / 255.0f : 0.0f);
    row[13] = to_i16((i > 1) ? float(d[i - 2]) / 255.0f : 0.0f);
    row[14] = to_i16((i > 0 && d[i - 1] <= 32) ? 1.0f : 0.0f);
    row[15] = to_i16(gln_ratio);
    bp++;
    if (bp == 65536) { out.write((char*)buf.data(), bp * 16 * sizeof(int16_t)); bp = 0; }

    // Online GLN update AFTER observing y
    float pmix = (ml > 0) ? ((w0 * p + w1 * pm) / (w0 + w1)) : p;
    if (ml > 0) {
      w0 = std::clamp(w0 * (1.0f + 0.01f * (p / pmix - 1.0f)), 0.05f, 4.0f);
      w1 = std::clamp(w1 * (1.0f + 0.01f * (pm / pmix - 1.0f)), 0.05f, 4.0f);
    }
    if (i >= eval_start) {
      bits_hpyp -= std::log2(std::max(p, 1e-7f));
      bits_mix -= std::log2(std::max(pmix, 1e-7f));
    }
  }
  if (bp) out.write((char*)buf.data(), bp * 16 * sizeof(int16_t));
  double n_eval = double(lim - eval_start);
  std::printf(
      "Extracted %zu causal 16-dim Hierarchical HPYP+ExactSuffix rows (%.1f MB) | tail-2M HPYP=%.4f bpb | +ExactSuffix+GLN=%.4f bpb\n",
      lim, double(lim) * 32.0 / 1e6, bits_hpyp / n_eval, bits_mix / n_eval);
  return 0;
}
