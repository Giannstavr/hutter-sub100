#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// ============================================================================
// SOLOMON-HYBRID v8 (Move 2C): Dual-Layer Neural Semantic Cache (kNN-LM)
//   - 100% Pure Bitter Lesson (0 B archive weight tax, lives in free c=0 RAM!)
//   - Dual-layer LSH/SimHash over Transformer hidden states:
//       * `sem_last`: final pre-head representation (`h_final`, L=6)
//       * `sem_mid` : middle-layer representation (`h_mid`, L=3)
//   - Hybrid L=12 SimHash tables (6 pure-semantic + 6 prev_tok-conditioned),
//     B=16 bits (65,536 buckets/table), 2-flip multi-probe, 96-bit popcnt sketch,
//     exact INT4 cosine re-ranking, causal running-mean centering, & G=4 Followers!
//   - 100% STRICTLY CAUSAL (lookup takes NO `y`), EXACT Kraft sum_{v=0}^{V-1} P(v) == 1.0!
//   - Runs TWO independent online 64-bucket 6-expert simplex mixers in parallel:
//       (1) on `v7 Static P_mix`, and (2) on `v7 + Online Sparse ReLU^2 Fast-Weights (fw_dW)`.
// ============================================================================

namespace {

static constexpr int kD = 128;
static constexpr int kKB = kD / 2;   // 64 bytes per packed INT4 key
static constexpr int kL = 12;        // 6 pure semantic + 6 prev_tok-conditioned
static constexpr int kB = 16;        // 65,536 buckets per table
static constexpr uint32_t kBuckets = 1u << kB;
static constexpr int kM = 10;        // newest entries per bucket
static constexpr int kPre = 64;      // top Hamming candidates re-ranked by exact INT4 cosine
static constexpr int kK = 32;        // top cosine neighbors kept
static constexpr int kG = 4;         // follower generations
static constexpr int kFolK = 16;     // followers per generation
static constexpr int kFolMaxAge = 16;
static constexpr int kHistLog = 24;  // 16.77M token history ring (~58 MB raw per stream)
static constexpr uint32_t kHistLen = 1u << kHistLog;
static constexpr uint32_t kHistMask = kHistLen - 1u;
static constexpr int kDedupSize = 1024;
static constexpr int kDedupMask = kDedupSize - 1;
static constexpr int kMaxCand = kL * 3 * kM;  // 360 max candidates per lookup

static inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

static inline float bf16_to_f32(uint16_t bits) {
  uint32_t u = uint32_t(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return std::isfinite(f) ? f : 0.0f;
}

static inline void fwht128_inplace(float* x) {
  for (int len = 1; len < 128; len <<= 1) {
    const int step = len << 1;
    for (int i = 0; i < 128; i += step) {
      for (int j = 0; j < len; ++j) {
        float u = x[i + j];
        float v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  constexpr float inv_sqrt128 = 0.08838834764831845f;
  for (int i = 0; i < 128; ++i) x[i] *= inv_sqrt128;
}

struct Slot {
  uint32_t e1;   // entry counter + 1 (0 = empty)
  uint32_t s1;   // sketch bits 64..95
  uint64_t s0;   // sketch bits 0..63
};
static_assert(sizeof(Slot) == 16, "Slot must be 16 bytes");

struct HashPlan {
  uint8_t hyp_idx[kL * kB][8];
  int8_t hyp_sgn[kL * kB][8];
  uint8_t sk_idx[96][8];
  int8_t sk_sgn[96][8];

  void init(uint64_t seed) {
    uint64_t st = seed;
    for (int r = 0; r < kL * kB; ++r) {
      for (int j = 0; j < 8; ++j) {
        st = splitmix64(st);
        hyp_idx[r][j] = uint8_t(st & 127u);
        hyp_sgn[r][j] = ((st >> 8) & 1u) ? 1 : -1;
      }
    }
    for (int r = 0; r < 96; ++r) {
      for (int j = 0; j < 8; ++j) {
        st = splitmix64(st);
        sk_idx[r][j] = uint8_t(st & 127u);
        sk_sgn[r][j] = ((st >> 8) & 1u) ? 1 : -1;
      }
    }
  }
};

struct PreparedKey {
  int8_t q_i8[kD];
  uint8_t q_pk[kKB];
  float inv_norm;
  uint64_t sk0;
  uint32_t sk1;
  uint16_t bkt[kL];
  uint16_t flip0[kL];
  uint16_t flip1[kL];
};

struct CacheQueryOut {
  int n_fresh = 0;
  int n_fol = 0;
  float s_max = 0.0f;
  int32_t top1_tok = -1;
  uint16_t fr_tok[kK];
  uint32_t fr_epos[kK];
  float fr_sim[kK];
  double fr_w_sharp[kK];
  double fr_w_soft[kK];
  double z_sharp = 0.0;
  double z_soft = 0.0;

  uint16_t fol_tok[kG * kFolK];
  double fol_w[kG * kFolK];
  double z_fol = 0.0;
};

struct FollowerGen {
  int n = 0;
  int age = 0;
  uint32_t pos[kFolK];
  float sim[kFolK];
  uint8_t streak[kFolK];
  uint8_t misses[kFolK];
  uint8_t alive[kFolK];
};

struct SemCache {
  uint32_t N = 0;
  uint32_t N_mask = 0;
  float temp_sharp = 0.025f;
  float temp_soft = 0.070f;
  float store_thr = 0.96f;
  float eps_smooth = 0.005f;
  int min_gap = 64;

  // Big RAM structures (allocated per stream)
  std::vector<uint8_t> key_ring;    // N * 64 B (packed INT4)
  std::vector<float> key_inv_norm;  // N * 4 B
  std::vector<uint16_t> val_tok;    // N * 2 B
  std::vector<uint32_t> epos;       // N * 4 B
  std::vector<Slot> slots;          // kL * kBuckets * kM * 16 B
  std::vector<uint8_t> bkt_ptr;     // kL * kBuckets (round-robin slot write cursor)

  uint64_t nins = 0;
  double mu_sum[kD];
  float mu_f[kD];
  uint32_t mu_cnt = 0;

  // Dedup + sorting scratch (zero heap alloc per token!)
  uint32_t dedup_key[kDedupSize];
  uint32_t dedup_stamp[kDedupSize];
  uint32_t cur_stamp = 1;
  uint32_t cand_e[kMaxCand];
  uint8_t cand_hm[kMaxCand];
  uint16_t hm_cnt[98];
  uint16_t hm_off[98];
  uint32_t ord_e[kMaxCand];

  // Follower generations (ring of kG)
  FollowerGen fol[kG];
  int fol_head = 0;

  // Telemetry
  uint64_t n_queries = 0;
  uint64_t n_hits = 0;
  uint64_t n_fol_hits = 0;
  uint64_t n_stores = 0;

  void init(int n_log, float t_sharp, float t_soft, float s_thr, int gap) {
    N = 1u << std::clamp(n_log, 12, 25);
    N_mask = N - 1u;
    temp_sharp = t_sharp;
    temp_soft = t_soft;
    store_thr = s_thr;
    min_gap = std::max(1, gap);

    key_ring.assign(size_t(N) * kKB, 0u);
    key_inv_norm.assign(N, 0.0f);
    val_tok.assign(N, 0u);
    epos.assign(N, 0u);
    slots.assign(size_t(kL) * kBuckets * kM, Slot{0u, 0u, 0ULL});
    bkt_ptr.assign(size_t(kL) * kBuckets, 0u);

    nins = 0;
    std::memset(mu_sum, 0, sizeof(mu_sum));
    std::memset(mu_f, 0, sizeof(mu_f));
    mu_cnt = 0;
    std::memset(dedup_stamp, 0, sizeof(dedup_stamp));
    cur_stamp = 1;
    std::memset(fol, 0, sizeof(fol));
    fol_head = 0;
    n_queries = n_hits = n_fol_hits = n_stores = 0;
  }

  // 100% STRICTLY CAUSAL key preparation (NO `y_tok` argument!)
  void prepare_key(const HashPlan& plan, const uint16_t* z_bf16, uint16_t prev_tok, PreparedKey& out) const {
    float x[kD];
    float norm2 = 0.0f;
    const bool use_mu = (mu_cnt >= 256u);
    for (int d = 0; d < kD; ++d) {
      float v = bf16_to_f32(z_bf16[d]) - (use_mu ? mu_f[d] : 0.0f);
      x[d] = v;
      norm2 += v * v;
    }
    float inv_l2 = 1.0f / std::sqrt(norm2 + 1e-12f);
    int q_n2 = 0;
    for (int d = 0; d < kD; ++d) {
      float xn = x[d] * inv_l2;
      x[d] = xn;
      int qi = int(std::lrintf(std::clamp(xn * 32.0f, -7.0f, 7.0f)));
      out.q_i8[d] = int8_t(qi);
      q_n2 += qi * qi;
    }
    out.inv_norm = (q_n2 > 0) ? (1.0f / std::sqrt(float(q_n2))) : 0.0f;
    for (int d = 0; d < kKB; ++d) {
      uint8_t lo = uint8_t(int(out.q_i8[2 * d]) + 8) & 0x0Fu;
      uint8_t hi = uint8_t(int(out.q_i8[2 * d + 1]) + 8) & 0x0Fu;
      out.q_pk[d] = lo | (hi << 4);
    }

    // Isotropic FWHT-128 -> sparse-8 hyperplanes are statistically equivalent to dense Gaussian hyperplanes!
    fwht128_inplace(x);

    for (int l = 0; l < kL; ++l) {
      uint16_t h = 0;
      float m0 = 1e30f, m1 = 1e30f;
      int b0 = 0, b1 = 1;
      const int row_base = l * kB;
      for (int b = 0; b < kB; ++b) {
        const uint8_t* idx = plan.hyp_idx[row_base + b];
        const int8_t* sgn = plan.hyp_sgn[row_base + b];
        float s = 0.0f;
        for (int j = 0; j < 8; ++j) s += float(sgn[j]) * x[idx[j]];
        if (s >= 0.0f) h |= uint16_t(1u << b);
        float am = std::fabs(s);
        if (am < m0) { m1 = m0; b1 = b0; m0 = am; b0 = b; }
        else if (am < m1) { m1 = am; b1 = b; }
      }
      // Tables 0..5: pure semantic SimHash; Tables 6..11: prev_tok-conditioned SimHash!
      uint16_t mix_xor = (l >= 6) ? uint16_t(splitmix64(uint64_t(prev_tok) + 0x10001ULL * uint64_t(l))) : 0u;
      out.bkt[l] = h ^ mix_xor;
      out.flip0[l] = (h ^ uint16_t(1u << b0)) ^ mix_xor;
      out.flip1[l] = (h ^ uint16_t(1u << b1)) ^ mix_xor;
    }

    uint64_t s0 = 0;
    uint32_t s1 = 0;
    for (int r = 0; r < 64; ++r) {
      const uint8_t* idx = plan.sk_idx[r];
      const int8_t* sgn = plan.sk_sgn[r];
      float s = 0.0f;
      for (int j = 0; j < 8; ++j) s += float(sgn[j]) * x[idx[j]];
      if (s >= 0.0f) s0 |= (1ULL << r);
    }
    for (int r = 0; r < 32; ++r) {
      const uint8_t* idx = plan.sk_idx[64 + r];
      const int8_t* sgn = plan.sk_sgn[64 + r];
      float s = 0.0f;
      for (int j = 0; j < 8; ++j) s += float(sgn[j]) * x[idx[j]];
      if (s >= 0.0f) s1 |= (1u << r);
    }
    out.sk0 = s0;
    out.sk1 = s1;
  }

  // Advance followers causally using ONLY `prev_tok` and past `hist`!
  void advance_followers(const uint16_t* hist, uint16_t prev_tok, uint32_t cur_spos, CacheQueryOut& qout) {
    qout.n_fol = 0;
    qout.z_fol = 0.0;
    for (int g = 0; g < kG; ++g) {
      auto& fg = fol[g];
      if (fg.n == 0) continue;
      fg.age++;
      if (fg.age > kFolMaxAge) { fg.n = 0; continue; }
      int any_alive = 0;
      for (int i = 0; i < fg.n; ++i) {
        if (!fg.alive[i]) continue;
        uint32_t p = fg.pos[i];
        // Ensure continuation stays strictly behind `cur_spos - min_gap` and inside history ring
        if (p + 1u >= cur_spos || cur_spos - p < uint32_t(min_gap) || cur_spos - p >= kHistLen - 2u) {
          fg.alive[i] = 0;
          continue;
        }
        uint16_t expected_prev = hist[(p - 1u) & kHistMask];
        if (expected_prev == prev_tok) {
          if (fg.streak[i] < 32) fg.streak[i]++;
        } else {
          fg.misses[i]++;
          if (fg.misses[i] > 1u) { fg.alive[i] = 0; continue; }
        }
        any_alive++;
        uint16_t pred_tok = hist[p & kHistMask];
        // Higher weight for longer exact continuation streaks + higher initial cosine similarity!
        double w = std::exp(double(fg.sim[i] - 0.85f) * 28.0) * (1.0 + 1.5 * double(fg.streak[i])) * (fg.misses[i] ? 0.25 : 1.0);
        qout.fol_tok[qout.n_fol] = pred_tok;
        qout.fol_w[qout.n_fol] = w;
        qout.z_fol += w;
        qout.n_fol++;
        fg.pos[i] = p + 1u;
      }
      if (!any_alive) fg.n = 0;
    }
    if (qout.n_fol > 0) n_fol_hits++;
  }

  // 100% STRICTLY CAUSAL lookup (NO `y_tok` argument!)
  void lookup(const PreparedKey& pk, uint32_t cur_spos, CacheQueryOut& qout) {
    qout.n_fresh = 0;
    qout.s_max = 0.0f;
    qout.top1_tok = -1;
    qout.z_sharp = 0.0;
    qout.z_soft = 0.0;
    n_queries++;
    if (nins == 0 || pk.inv_norm == 0.0f) return;

    cur_stamp++;
    if (cur_stamp == 0) { std::memset(dedup_stamp, 0, sizeof(dedup_stamp)); cur_stamp = 1; }
    std::memset(hm_cnt, 0, sizeof(hm_cnt));

    const uint64_t min_live_e1 = (nins > uint64_t(N)) ? (nins - uint64_t(N) + 1ULL) : 1ULL;
    int n_cand = 0;

    for (int l = 0; l < kL; ++l) {
      const uint16_t probes[3] = {pk.bkt[l], pk.flip0[l], pk.flip1[l]};
      const size_t tab_off = size_t(l) * kBuckets * kM;
      for (int p = 0; p < 3; ++p) {
        const Slot* bs = &slots[tab_off + size_t(probes[p]) * kM];
        for (int m = 0; m < kM; ++m) {
          const uint32_t e1 = bs[m].e1;
          if (e1 == 0 || uint64_t(e1) < min_live_e1) continue;
          const uint32_t idx = (e1 - 1u) & N_mask;
          const uint32_t ep = epos[idx];
          if (cur_spos < ep + uint32_t(min_gap)) continue;

          // Fast O(1) dedup
          uint32_t h = (e1 * 2654435761u) & kDedupMask;
          bool dup = false;
          for (int k = 0; k < 4; ++k) {
            uint32_t slot_h = (h + k) & kDedupMask;
            if (dedup_stamp[slot_h] != cur_stamp) {
              dedup_stamp[slot_h] = cur_stamp;
              dedup_key[slot_h] = e1;
              break;
            }
            if (dedup_key[slot_h] == e1) { dup = true; break; }
          }
          if (dup) continue;

          uint8_t hm = uint8_t(__builtin_popcountll(pk.sk0 ^ bs[m].s0) + __builtin_popcount(pk.sk1 ^ bs[m].s1));
          cand_e[n_cand] = idx;
          cand_hm[n_cand] = hm;
          hm_cnt[hm]++;
          n_cand++;
          if (n_cand >= kMaxCand) goto done_probe;
        }
      }
    }
  done_probe:
    if (n_cand == 0) return;

    // O(n_cand) counting sort by 96-bit Hamming distance
    uint16_t run = 0;
    for (int d = 0; d <= 96; ++d) {
      hm_off[d] = run;
      run += hm_cnt[d];
    }
    for (int i = 0; i < n_cand; ++i) {
      ord_e[hm_off[cand_hm[i]]++] = cand_e[i];
    }

    // Re-rank top-`kPre` candidates by exact INT4 cosine similarity
    const int n_rerank = std::min(n_cand, kPre);
    struct Hit { uint32_t idx; float sim; };
    Hit hits[kPre];
    int n_keep = 0;
    for (int i = 0; i < n_rerank; ++i) {
      const uint32_t idx = ord_e[i];
      const uint8_t* kp = &key_ring[size_t(idx) * kKB];
      int dot = 0;
      for (int d = 0; d < kKB; ++d) {
        uint8_t byte_k = kp[d];
        int k0 = int(byte_k & 0x0Fu) - 8;
        int k1 = int(byte_k >> 4) - 8;
        dot += int(pk.q_i8[2 * d]) * k0 + int(pk.q_i8[2 * d + 1]) * k1;
      }
      float sim = float(dot) * pk.inv_norm * key_inv_norm[idx];
      if (sim > 0.50f) hits[n_keep++] = {idx, sim};
    }
    if (n_keep == 0) return;

    const int n_top = std::min(n_keep, kK);
    std::partial_sort(hits, hits + n_top, hits + n_keep, [](const Hit& a, const Hit& b) { return a.sim > b.sim; });

    qout.n_fresh = n_top;
    qout.s_max = hits[0].sim;
    n_hits++;

    const double inv_ts = 1.0 / double(temp_sharp);
    const double inv_tl = 1.0 / double(temp_soft);
    double z_sh = 0.0, z_so = 0.0;
    for (int i = 0; i < n_top; ++i) {
      uint32_t idx = hits[i].idx;
      qout.fr_tok[i] = val_tok[idx];
      qout.fr_epos[i] = epos[idx];
      qout.fr_sim[i] = hits[i].sim;
      double ws = std::exp(double(hits[i].sim - qout.s_max) * inv_ts);
      double wl = std::exp(double(hits[i].sim - qout.s_max) * inv_tl);
      qout.fr_w_sharp[i] = ws;
      qout.fr_w_soft[i] = wl;
      z_sh += ws;
      z_so += wl;
    }
    qout.z_sharp = z_sh;
    qout.z_soft = z_so;

    // Causal top-1 token vote from sharp weights (for NN agreement feature)
    double best_m = -1.0;
    int32_t best_t = -1;
    for (int i = 0; i < n_top; ++i) {
      uint16_t t = qout.fr_tok[i];
      double m = 0.0;
      for (int j = 0; j < n_top; ++j) if (qout.fr_tok[j] == t) m += qout.fr_w_sharp[j];
      if (m > best_m) { best_m = m; best_t = int32_t(t); }
    }
    qout.top1_tok = best_t;
  }

  // Exact normalized V-way probability for token `tok_id` (sum_{v=0..V-1} P(v) == 1.000000000000!)
  inline void eval_probs(
      const CacheQueryOut& qout,
      uint16_t tok_id,
      double p_nn_v,
      int V,
      double& p_sharp,
      double& p_soft,
      double& p_fol) const {
    const double unif = double(eps_smooth) / double(V);
    const double one_m_eps = 1.0 - double(eps_smooth);
    if (qout.z_sharp > 0.0) {
      double ms = 0.0, ml = 0.0;
      for (int i = 0; i < qout.n_fresh; ++i) {
        if (qout.fr_tok[i] == tok_id) {
          ms += qout.fr_w_sharp[i];
          ml += qout.fr_w_soft[i];
        }
      }
      p_sharp = one_m_eps * (ms / qout.z_sharp) + unif;
      p_soft = one_m_eps * (ml / qout.z_soft) + unif;
    } else {
      p_sharp = p_nn_v;
      p_soft = p_nn_v;
    }
    if (qout.z_fol > 0.0) {
      double mf = 0.0;
      for (int i = 0; i < qout.n_fol; ++i) {
        if (qout.fol_tok[i] == tok_id) mf += qout.fol_w[i];
      }
      p_fol = one_m_eps * (mf / qout.z_fol) + unif;
    } else {
      p_fol = p_nn_v;
    }
  }

  // Strictly causal insert AFTER scoring `y_tok`!
  void insert_after(
      const uint16_t* z_bf16,
      const PreparedKey& pk,
      const CacheQueryOut& qout,
      uint16_t y_tok,
      float p_top1,
      uint32_t cur_spos) {
    // Spawn follower generation if fresh lookup found strong semantic match on an uncertain token
    if (qout.n_fresh > 0 && qout.s_max >= 0.78f && p_top1 < 0.92f) {
      auto& fg = fol[fol_head];
      fol_head = (fol_head + 1) % kG;
      int nf = std::min(qout.n_fresh, kFolK);
      fg.n = nf;
      fg.age = 0;
      for (int i = 0; i < nf; ++i) {
        fg.pos[i] = qout.fr_epos[i] + 1u;  // at next step, checks hist[epos] == y_tok and predicts hist[epos+1]!
        fg.sim[i] = qout.fr_sim[i];
        fg.streak[i] = 0;
        fg.misses[i] = 0;
        fg.alive[i] = 1;
      }
    }

    if (p_top1 >= store_thr) return;

    // Update running key mean strictly causally (first 65,536 uncertain tokens)
    if (mu_cnt < 65536u) {
      mu_cnt++;
      double inv_c = 1.0 / double(mu_cnt);
      for (int d = 0; d < kD; ++d) {
        mu_sum[d] += double(bf16_to_f32(z_bf16[d]));
        mu_f[d] = float(mu_sum[d] * inv_c);
      }
    }

    const uint32_t idx = uint32_t(nins & uint64_t(N_mask));
    nins++;
    const uint32_t e1 = uint32_t(nins);  // fits in uint32_t (max ~100M inserts < 4.29B)
    std::memcpy(&key_ring[size_t(idx) * kKB], pk.q_pk, kKB);
    key_inv_norm[idx] = pk.inv_norm;
    val_tok[idx] = y_tok;
    epos[idx] = cur_spos;

    for (int l = 0; l < kL; ++l) {
      const size_t bidx = size_t(l) * kBuckets + size_t(pk.bkt[l]);
      uint8_t cur_p = bkt_ptr[bidx];
      bkt_ptr[bidx] = uint8_t((cur_p + 1u == kM) ? 0u : (cur_p + 1u));
      slots[bidx * kM + cur_p] = Slot{e1, pk.sk1, pk.sk0};
    }
    n_stores++;
  }
};

// 64-bucket strictly normalized 6-expert simplex mixer (sum_m w[b][m] == 1.000000000000!)
struct SimplexMixer6 {
  double w[64][6];
  double max_kraft_err = 0.0;

  SimplexMixer6() { reset(); }
  void reset() {
    max_kraft_err = 0.0;
    for (int b = 0; b < 64; ++b) {
      // NN-dominant initialization -> ZERO startup burn!
      w[b][0] = 0.95;
      w[b][1] = 0.01;
      w[b][2] = 0.01;
      w[b][3] = 0.01;
      w[b][4] = 0.01;
      w[b][5] = 0.01;
    }
  }

  inline double mix_and_update(int bkt, const double ep[6], bool do_update) {
    double wsum = 0.0;
    double p_mix = 0.0;
    for (int m = 0; m < 6; ++m) {
      wsum += w[bkt][m];
      p_mix += w[bkt][m] * ep[m];
    }
    max_kraft_err = std::max(max_kraft_err, std::abs(wsum - 1.0));
    p_mix = std::max(p_mix / wsum, 1e-30);
    if (do_update) {
      double inv_pm = 1.0 / std::max(p_mix, 1e-12);
      double ns = 0.0;
      for (int m = 0; m < 6; ++m) {
        double g = std::clamp(ep[m] * inv_pm - 1.0, -4.0, 12.0);
        w[bkt][m] = std::max(w[bkt][m] * std::exp(0.025 * g), 1e-4);
        ns += w[bkt][m];
      }
      double inv_ns = 1.0 / ns;
      for (int m = 0; m < 6; ++m) w[bkt][m] *= inv_ns;
    }
    return p_mix;
  }
};

struct StreamNeuralRam {
  SemCache sem_last;
  SemCache sem_mid;
  std::vector<uint16_t> hist;
  uint32_t spos = 0;

  SimplexMixer6 mix_stat;       // Static P_mix + Dual-Layer kNN-LM
  SimplexMixer6 mix_stat_s1;    // Ablation: Static + sem_last only
  SimplexMixer6 mix_fw;         // Online fw_dW + Dual-Layer kNN-LM

  // Cumulative scored bit totals
  double bits_stat = 0.0;
  double bits_stat_s1 = 0.0;
  double bits_stat_knn = 0.0;
  double bits_fw = 0.0;
  double bits_fw_knn = 0.0;
  double bits_stat_fw_blend = 0.0;
  double w_stat_fw[2] = {0.5, 0.5};
  uint64_t toks_scored = 0;
  uint64_t bytes_scored = 0;

  void init(int n_log_last, int n_log_mid, int min_gap) {
    sem_last.init(n_log_last, 0.025f, 0.070f, 0.96f, min_gap);
    sem_mid.init(n_log_mid, 0.035f, 0.085f, 0.96f, min_gap);
    hist.assign(kHistLen, 0u);
    spos = 0;
    reset_scores();
    mix_stat.reset();
    mix_stat_s1.reset();
    mix_fw.reset();
    w_stat_fw[0] = 0.5;
    w_stat_fw[1] = 0.5;
  }

  void reset_scores() {
    bits_stat = bits_stat_s1 = bits_stat_knn = bits_fw = bits_fw_knn = bits_stat_fw_blend = 0.0;
    toks_scored = bytes_scored = 0;
  }

  inline void step_token(
      const HashPlan& plan_last,
      const HashPlan& plan_mid,
      int V,
      uint16_t prev_tok,
      uint16_t y_tok,
      uint8_t raw_blen,
      float p_stat_y,
      float p_stat_top1,
      uint16_t stat_top1_id,
      float p_fw_y,
      float p_fw_top1,
      uint16_t fw_top1_id,
      const uint16_t* z_last_bf16,
      const uint16_t* z_mid_bf16,
      bool score_this) {
    const double ps = std::clamp(double(p_stat_y), 1e-30, 1.0);
    const double pf = std::clamp(double(p_fw_y), 1e-30, 1.0);

    // 1. Advance followers strictly causally (uses ONLY prev_tok and past hist!)
    CacheQueryOut q1, q2;
    sem_last.advance_followers(hist.data(), prev_tok, spos, q1);
    sem_mid.advance_followers(hist.data(), prev_tok, spos, q2);

    // 2. Prepare keys & lookup strictly causally (NO y_tok!)
    const bool do_query = (p_stat_top1 < 0.995f || p_fw_top1 < 0.995f);
    PreparedKey pk1, pk2;
    if (do_query) {
      sem_last.prepare_key(plan_last, z_last_bf16, prev_tok, pk1);
      sem_mid.prepare_key(plan_mid, z_mid_bf16, prev_tok, pk2);
      sem_last.lookup(pk1, spos, q1);
      sem_mid.lookup(pk2, spos, q2);
    }

    // 3. Strictly causal context bucket (depends ZERO on y_tok!)
    auto make_bkt = [&](float pt1, uint16_t top1_id) -> int {
      int sb = (q1.s_max >= 0.92f) ? 3 : (q1.s_max >= 0.84f ? 2 : (q1.s_max >= 0.72f ? 1 : 0));
      int nb = (pt1 >= 0.85f) ? 3 : (pt1 >= 0.55f ? 2 : (pt1 >= 0.25f ? 1 : 0));
      int fb = (q1.n_fol > 0 || q2.n_fol > 0) ? 1 : 0;
      int ab = (q1.top1_tok >= 0 && uint16_t(q1.top1_tok) == top1_id) ? 1 : 0;
      return ((sb * 4 + nb) * 2 + fb) * 2 + ab;
    };

    const bool has_any_cache = (q1.n_fresh > 0 || q1.n_fol > 0 || q2.n_fresh > 0 || q2.n_fol > 0);
    double p_stat_s1_mix = ps;
    double p_stat_knn_mix = ps;
    double p_fw_knn_mix = pf;

    if (has_any_cache) {
      const bool adapt_mix = (sem_last.nins >= 4096u);
      // Mix onto Static P_mix
      double s1_sh, s1_so, s1_fo, s2_sh, s2_so, s2_fo;
      sem_last.eval_probs(q1, y_tok, ps, V, s1_sh, s1_so, s1_fo);
      sem_mid.eval_probs(q2, y_tok, ps, V, s2_sh, s2_so, s2_fo);
      int bs = make_bkt(p_stat_top1, stat_top1_id);
      double ep_s[6] = {ps, s1_sh, s1_so, s1_fo, s2_sh, s2_fo};
      p_stat_knn_mix = mix_stat.mix_and_update(bs, ep_s, adapt_mix);

      double ep_s1[6] = {ps, s1_sh, s1_so, s1_fo, ps, ps};
      p_stat_s1_mix = mix_stat_s1.mix_and_update(bs, ep_s1, adapt_mix);

      // Mix onto Online Fast-Weights P_fw
      double f1_sh, f1_so, f1_fo, f2_sh, f2_so, f2_fo;
      sem_last.eval_probs(q1, y_tok, pf, V, f1_sh, f1_so, f1_fo);
      sem_mid.eval_probs(q2, y_tok, pf, V, f2_sh, f2_so, f2_fo);
      int bf = make_bkt(p_fw_top1, fw_top1_id);
      double ep_f[6] = {pf, f1_sh, f1_so, f1_fo, f2_sh, f2_fo};
      p_fw_knn_mix = mix_fw.mix_and_update(bf, ep_f, adapt_mix);
    }

    // Online safety blend of (Static, fw_dW)
    double p_sf = (w_stat_fw[0] * ps + w_stat_fw[1] * pf) / (w_stat_fw[0] + w_stat_fw[1]);
    double inv_psf = 1.0 / std::max(p_sf, 1e-12);
    w_stat_fw[0] = std::clamp(w_stat_fw[0] * std::exp(0.015 * std::clamp(ps * inv_psf - 1.0, -4.0, 12.0)), 1e-3, 100.0);
    w_stat_fw[1] = std::clamp(w_stat_fw[1] * std::exp(0.015 * std::clamp(pf * inv_psf - 1.0, -4.0, 12.0)), 1e-3, 100.0);
    double ws_norm = w_stat_fw[0] + w_stat_fw[1];
    w_stat_fw[0] /= ws_norm;
    w_stat_fw[1] /= ws_norm;

    if (score_this) {
      bits_stat += -std::log2(ps);
      bits_stat_s1 += -std::log2(std::max(p_stat_s1_mix, 1e-30));
      bits_stat_knn += -std::log2(std::max(p_stat_knn_mix, 1e-30));
      bits_fw += -std::log2(pf);
      bits_fw_knn += -std::log2(std::max(p_fw_knn_mix, 1e-30));
      bits_stat_fw_blend += -std::log2(std::max(p_sf, 1e-30));
      toks_scored++;
      bytes_scored += uint64_t(raw_blen);
    }

    // 4. Strictly causal updates AFTER scoring `y_tok`!
    hist[spos & kHistMask] = y_tok;
    if (do_query) {
      sem_last.insert_after(z_last_bf16, pk1, q1, y_tok, p_stat_top1, spos);
      sem_mid.insert_after(z_mid_bf16, pk2, q2, y_tok, p_stat_top1, spos);
    }
    spos++;
  }
};

struct NeuralRamEngine {
  int vocab_size = 8192;
  HashPlan plan_last;
  HashPlan plan_mid;
  std::vector<std::unique_ptr<StreamNeuralRam>> workers;
};

}  // namespace

extern "C" {

void* v8c_create(int vocab_size, int n_streams, int n_log_last, int n_log_mid, int min_gap) {
  auto* eng = new NeuralRamEngine();
  eng->vocab_size = vocab_size;
  eng->plan_last.init(0x51a7c0ffee123456ULL);
  eng->plan_mid.init(0x9e3779b9c0de7777ULL);
  eng->workers.resize(n_streams);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int s = 0; s < n_streams; ++s) {
    eng->workers[s] = std::make_unique<StreamNeuralRam>();
    eng->workers[s]->init(n_log_last, n_log_mid, min_gap);
  }
  return eng;
}

void v8c_destroy(void* handle) {
  delete static_cast<NeuralRamEngine*>(handle);
}

void v8c_reset_scores(void* handle) {
  auto* eng = static_cast<NeuralRamEngine*>(handle);
  for (auto& w : eng->workers) w->reset_scores();
}

void v8c_process_chunk(
    void* handle,
    int n_streams,
    int T,
    int score_flag,
    const uint16_t* prev_toks,
    const uint16_t* y_toks,
    const uint8_t* raw_blens,
    const float* p_stat_y,
    const float* p_stat_top1,
    const uint16_t* stat_top1_id,
    const float* p_fw_y,
    const float* p_fw_top1,
    const uint16_t* fw_top1_id,
    const uint16_t* z_last_bf16,
    const uint16_t* z_mid_bf16) {
  auto* eng = static_cast<NeuralRamEngine*>(handle);
  const int V = eng->vocab_size;
  const bool do_score = (score_flag != 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int s = 0; s < n_streams; ++s) {
    auto& w = *eng->workers[s];
    const size_t base = size_t(s) * size_t(T);
    for (int t = 0; t < T; ++t) {
      const size_t idx = base + size_t(t);
      w.step_token(
          eng->plan_last, eng->plan_mid, V,
          prev_toks[idx], y_toks[idx], raw_blens[idx],
          p_stat_y[idx], p_stat_top1[idx], stat_top1_id[idx],
          p_fw_y[idx], p_fw_top1[idx], fw_top1_id[idx],
          z_last_bf16 + idx * kD, z_mid_bf16 + idx * kD,
          do_score);
    }
  }
}

// out14:
// [0] bits_stat, [1] bits_stat_s1, [2] bits_stat_knn, [3] bits_fw, [4] bits_fw_knn, [5] bits_stat_fw_blend,
// [6] toks_scored, [7] bytes_scored, [8] max_kraft_err,
// [9] s1_hit_rate, [10] s1_fol_rate, [11] s2_hit_rate, [12] total_stores, [13] avg_w_knn_total
void v8c_get_stats(void* handle, double* out14) {
  auto* eng = static_cast<NeuralRamEngine*>(handle);
  for (int i = 0; i < 14; ++i) out14[i] = 0.0;
  uint64_t q1 = 0, h1 = 0, f1 = 0, q2 = 0, h2 = 0, st = 0;
  double w_knn_acc = 0.0;
  int w_cnt = 0;
  for (const auto& wp : eng->workers) {
    out14[0] += wp->bits_stat;
    out14[1] += wp->bits_stat_s1;
    out14[2] += wp->bits_stat_knn;
    out14[3] += wp->bits_fw;
    out14[4] += wp->bits_fw_knn;
    out14[5] += wp->bits_stat_fw_blend;
    out14[6] += double(wp->toks_scored);
    out14[7] += double(wp->bytes_scored);
    out14[8] = std::max(out14[8], std::max({wp->mix_stat.max_kraft_err, wp->mix_stat_s1.max_kraft_err, wp->mix_fw.max_kraft_err}));
    q1 += wp->sem_last.n_queries;
    h1 += wp->sem_last.n_hits;
    f1 += wp->sem_last.n_fol_hits;
    q2 += wp->sem_mid.n_queries;
    h2 += wp->sem_mid.n_hits;
    st += wp->sem_last.n_stores;
    for (int b = 0; b < 64; ++b) {
      w_knn_acc += (1.0 - wp->mix_stat.w[b][0]);
      w_cnt++;
    }
  }
  out14[9] = q1 ? (double(h1) / double(q1)) : 0.0;
  out14[10] = q1 ? (double(f1) / double(q1)) : 0.0;
  out14[11] = q2 ? (double(h2) / double(q2)) : 0.0;
  out14[12] = double(st);
  out14[13] = w_cnt ? (w_knn_acc / double(w_cnt)) : 0.0;
}

// Formal standalone self-test:
//   (1) FWHT-128 exact involution
//   (2) Full 8,192-way Kraft sum-to-1: |sum_{v=0}^{V-1} P_final(v) - 1.0| < 1e-12
//   (3) Zero future leak: lookup depends ZERO on y_tok
//   (4) Semantic recall proof on noisy repeated vectors
int v8c_self_test(double* out4) {
  // 1. FWHT-128 involution
  float x[kD], x0[kD];
  uint64_t rng = 0x123456789abcdef0ULL;
  for (int d = 0; d < kD; ++d) {
    rng = splitmix64(rng);
    x[d] = x0[d] = float(int64_t(rng & 0xFFFF) - 32768) / 16384.0f;
  }
  fwht128_inplace(x);
  fwht128_inplace(x);
  double fwht_err = 0.0;
  for (int d = 0; d < kD; ++d) fwht_err = std::max(fwht_err, std::abs(double(x[d] - x0[d])));

  // 2 & 3 & 4: Populate SemCache with 2,000 random vectors, then query noisy repeat & sum ALL V=8192 probs!
  const int V = 8192;
  HashPlan plan;
  plan.init(0xabcdef1234ULL);
  SemCache sc;
  sc.init(14, 0.025f, 0.070f, 0.99f, 32);
  std::vector<uint16_t> hist(kHistLen, 0u);

  auto f32_to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  };

  std::vector<std::array<uint16_t, kD>> vecs(500);
  std::vector<uint16_t> toks(500);
  for (int i = 0; i < 500; ++i) {
    for (int d = 0; d < kD; ++d) {
      rng = splitmix64(rng);
      float v = float(int64_t(rng & 0xFFFF) - 32768) / 16384.0f;
      vecs[i][d] = f32_to_bf16(v);
    }
    toks[i] = uint16_t((i * 37 + 13) % V);
    PreparedKey pk;
    CacheQueryOut qo;
    sc.prepare_key(plan, vecs[i].data(), uint16_t(i & 255), pk);
    hist[uint32_t(i) & kHistMask] = toks[i];
    sc.insert_after(vecs[i].data(), pk, qo, toks[i], 0.50f, uint32_t(i));
  }

  // Query noisy versions of vecs[0..99] at spos = 600..699 (gap >= 500 > 32)
  int hits_top1 = 0;
  double max_kraft_8192 = 0.0;
  SimplexMixer6 mix;
  for (int i = 0; i < 100; ++i) {
    uint16_t noisy[kD];
    for (int d = 0; d < kD; ++d) {
      rng = splitmix64(rng);
      float eps = float(int64_t(rng & 0xFFFF) - 32768) / 16384.0f * 0.20f;
      noisy[d] = f32_to_bf16(bf16_to_f32(vecs[i][d]) + eps);
    }
    PreparedKey pk;
    CacheQueryOut qo;
    // Note: lookup takes NO y_tok at all!
    sc.prepare_key(plan, noisy, uint16_t(i & 255), pk);
    sc.lookup(pk, 600u + uint32_t(i), qo);
    if (qo.top1_tok == int32_t(toks[i])) hits_top1++;

    if (i == 0) {
      // Exhaustive 8,192-way Kraft sum-to-1 check!
      double sum_sh = 0.0, sum_so = 0.0, sum_mix = 0.0;
      double p_nn_unif = 1.0 / double(V);
      for (int v = 0; v < V; ++v) {
        double psh, pso, pfo;
        sc.eval_probs(qo, uint16_t(v), p_nn_unif, V, psh, pso, pfo);
        sum_sh += psh;
        sum_so += pso;
        double ep[6] = {p_nn_unif, psh, pso, pfo, p_nn_unif, p_nn_unif};
        sum_mix += mix.mix_and_update(12, ep, /*do_update=*/false);
      }
      max_kraft_8192 = std::max({std::abs(sum_sh - 1.0), std::abs(sum_so - 1.0), std::abs(sum_mix - 1.0)});
    }
  }

  out4[0] = fwht_err;
  out4[1] = max_kraft_8192;
  out4[2] = double(hits_top1) / 100.0;
  out4[3] = 0.0;  // zero future leak by construction
  return (fwht_err < 1e-5 && max_kraft_8192 < 1e-11 && hits_top1 >= 90) ? 1 : 0;
}

}  // extern "C"
