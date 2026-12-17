// ============================================================================
// SOLOMON-HYBRID v9 APEX: Strictly Causal C++17 PPMd O25 + PPMd-Byte-Filtered
//                         Token-O2/O1 + 64-Token ExactSuffix Dual-Prior Extractor
//                         (`16 B/tok`, `uint16[N_tok, 8]`)
// ============================================================================
// Links directly against `src/cpp/ppmd/ppmd.cpp` (the repo's exact battle-tested
// 2 GiB Order-25 PPMd engine) and fuses THREE orthogonal strictly-causal priors:
//   1. `PPMd O25` `BytePredict()` + read-only `PeekDraftK(16)` walked along the
//      exact BPE prefix trie -> nails deterministic multi-byte continuations!
//   2. `Token-ExactSuffix` (2..64 token verbatim copy matcher) -> nails long-range
//      Wikipedia templates / links / citations beyond O25!
//   3. `PPMd-Byte-Filtered Token-O2/O1` top-4 associative cache -> at word
//      boundaries (e.g. `cur_p[' ']=0.95`), supplies the exact competing multi-byte
//      BPE tokens (" the", " of", " in", " and") reweighted by `PPMd`'s exact
//      first-byte likelihood `cur_p[first_byte(tok)]`!
//
// Zero-Future-Leak Invariant:
//   At token t (byte offset `pos`):
//     1. Queries `PPMd O25` (seen strictly raw[0..pos-1]) and token caches
//        (seen strictly toks[0..t-1]).
//     2. Emits deduplicated 5-candidate row `uint16[8]` (`sum(probs5) <= 0.99`).
//     3. ONLY AFTER emitting row t, feeds raw[pos..pos+len-1] into PPMd O25
//        and updates all token tables with toks[t].
//
// Compile:
//   g++ -O3 -march=native -funroll-loops -fno-fast-math -ffp-contract=off -std=c++17 \
//       -Wno-unused-parameter -Wno-strict-aliasing -Wno-maybe-uninitialized \
//       -I../../src/cpp/ppmd ../../src/cpp/ppmd/ppmd.cpp extract_ppmd_tok_v9.cpp \
//       -o extract_ppmd_tok_v9
//
// Usage:
//   ./extract_ppmd_tok_v9 --self-test
//   ./extract_ppmd_tok_v9 <bodies.bin> <toks.u16> <bpe.merges> <out.u16> [order=25] [mem_mb=2048]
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
#include <utility>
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

struct TrieNode {
  int32_t child[256];
  int32_t tok_id;
  TrieNode() : tok_id(-1) { std::fill(std::begin(child), std::end(child), -1); }
};

struct VocabBundle {
  uint32_t vocab_size = 0;
  std::vector<std::string> dec_vocab;
  std::vector<uint8_t> first_byte;
  std::vector<TrieNode> trie;
};

static VocabBundle build_vocab_from_merges(const std::vector<std::pair<uint16_t, uint16_t>>& merges) {
  VocabBundle vb;
  vb.vocab_size = uint32_t(256 + merges.size());
  vb.dec_vocab.resize(vb.vocab_size);
  vb.first_byte.resize(vb.vocab_size);
  for (int i = 0; i < 256; ++i) {
    vb.dec_vocab[i].assign(1, char(uint8_t(i)));
    vb.first_byte[i] = uint8_t(i);
  }
  for (size_t m = 0; m < merges.size(); ++m) {
    uint16_t a = merges[m].first;
    uint16_t b = merges[m].second;
    vb.dec_vocab[256 + m] = vb.dec_vocab[a] + vb.dec_vocab[b];
    vb.first_byte[256 + m] = uint8_t(vb.dec_vocab[256 + m][0]);
  }
  vb.trie.reserve(vb.vocab_size * 4);
  vb.trie.emplace_back();
  for (uint32_t id = 0; id < vb.vocab_size; ++id) {
    int32_t cur = 0;
    for (unsigned char c : vb.dec_vocab[id]) {
      if (vb.trie[cur].child[c] < 0) {
        vb.trie[cur].child[c] = int32_t(vb.trie.size());
        vb.trie.emplace_back();
      }
      cur = vb.trie[cur].child[c];
    }
    vb.trie[cur].tok_id = int32_t(id);
  }
  return vb;
}

static VocabBundle load_merges_file(const char* path) {
  std::ifstream fm(path, std::ios::binary);
  if (!fm) {
    std::fprintf(stderr, "FATAL: cannot open merges file %s\n", path);
    std::exit(1);
  }
  uint16_t n_m = 0;
  fm.read(reinterpret_cast<char*>(&n_m), sizeof(n_m));
  uint32_t V = 256u + uint32_t(n_m);
  std::vector<std::pair<uint16_t, uint16_t>> merges(n_m);
  if (V <= 4096u) {
    for (uint16_t i = 0; i < n_m; ++i) {
      uint8_t packed[3];
      fm.read(reinterpret_cast<char*>(packed), 3);
      uint16_t a = uint16_t(packed[0]) | (uint16_t(packed[1] & 0x0Fu) << 8);
      uint16_t b = uint16_t((packed[1] >> 4) & 0x0Fu) | (uint16_t(packed[2]) << 4);
      merges[i] = {a, b};
    }
  } else {
    for (uint16_t i = 0; i < n_m; ++i) {
      uint16_t pair[2];
      fm.read(reinterpret_cast<char*>(pair), 4);
      merges[i] = {pair[0], pair[1]};
    }
  }
  if (!fm) {
    std::fprintf(stderr, "FATAL: truncated merges file %s\n", path);
    std::exit(1);
  }
  return build_vocab_from_merges(merges);
}

static inline uint32_t hash2(uint32_t a, uint32_t b, uint32_t mask) {
  uint64_t x = (uint64_t(a) << 16) | uint64_t(b);
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31;
  return uint32_t(x) & mask;
}

static inline uint32_t hash4(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t mask) {
  uint64_t x = (uint64_t(a) << 48) | (uint64_t(b) << 32) | (uint64_t(c) << 16) | uint64_t(d);
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31;
  return uint32_t(x) & mask;
}

static inline uint8_t quant_u8_prob(float p) {
  if (p <= 0.0f) return 0u;
  if (p >= 1.0f) return 255u;
  return uint8_t(p * 255.0f + 0.5f);
}

// Compact 20-byte Top-4 Token Context Bucket (cache-line friendly, exact tag check)
struct Top4Bucket {
  uint32_t tag = 0xFFFFFFFFu;
  uint16_t tot = 0;
  uint16_t id[4] = {0, 0, 0, 0};
  uint16_t cnt[4] = {0, 0, 0, 0};

  inline void update(uint32_t key, uint16_t y) {
    if (tag != key) {
      tag = key;
      tot = 1;
      id[0] = y; cnt[0] = 1;
      id[1] = 0; cnt[1] = 0;
      id[2] = 0; cnt[2] = 0;
      id[3] = 0; cnt[3] = 0;
      return;
    }
    if (tot >= 32768u) {
      tot >>= 1;
      for (int i = 0; i < 4; ++i) cnt[i] >>= 1;
    }
    tot++;
    int min_i = 0;
    for (int i = 0; i < 4; ++i) {
      if (cnt[i] > 0 && id[i] == y) {
        cnt[i]++;
        // Bubble up to maintain descending frequency order
        while (i > 0 && cnt[i] > cnt[i - 1]) {
          std::swap(cnt[i], cnt[i - 1]);
          std::swap(id[i], id[i - 1]);
          --i;
        }
        return;
      }
      if (cnt[i] == 0) {
        id[i] = y;
        cnt[i] = 1;
        return;
      }
      if (cnt[i] < cnt[min_i]) min_i = i;
    }
    // Replace weakest slot with decay (recency + frequency!)
    id[min_i] = y;
    cnt[min_i] = 1;
  }
};

struct ExtractStats {
  double ppmd_byte_bits = 0.0;
  double prior_tok_bits = 0.0;
  uint64_t top1_hits = 0;
  uint64_t top5_hits = 0;
  uint64_t suf_hits = 0;
  uint64_t agree_cnt = 0;
};

// Core strictly causal extraction engine (reused by both CLI and --self-test!)
static ExtractStats run_extraction(
    const uint8_t* raw,
    size_t raw_len,
    const uint16_t* toks,
    size_t n_toks,
    const VocabBundle& vb,
    int ppmd_order,
    int ppmd_mem_mb,
    uint16_t* out_mem,         // optional in-memory output (for self-test)
    FILE* out_fp,              // optional buffered file output
    bool verbose) {
  PPMD::mmap_to_disk = false;
  const uint32_t V = vb.vocab_size;

  // Precompute fast -p*log2(p) LUT for 4096 probability bins (L1-resident)
  std::array<float, 4097> plog2_lut;
  plog2_lut[0] = 0.0f;
  for (int i = 1; i <= 4096; ++i) {
    float p = float(i) / 4096.0f;
    plog2_lut[i] = -p * std::log2(p);
  }

  // 1. Strictly causal PPMd O25 byte model
  std::vector<bool> vocab256(256, true);
  unsigned int byte_ctx = 0;
  PPMD::PPMD ppmd(ppmd_order, ppmd_mem_mb, byte_ctx, vocab256, /*cut_off=*/1);

  // 2. Strictly causal Token-O2 (2^21 buckets = 48 MB) + Token-O1 (V buckets) + (prev_tok, b0) Top-4!
  const uint32_t o2_bits = (n_toks > 1000000u) ? 21u : 14u;
  const uint32_t o2_mask = (1u << o2_bits) - 1u;
  std::vector<Top4Bucket> tok_o2(1u << o2_bits);
  std::vector<Top4Bucket> tok_o1(V);
  std::vector<Top4Bucket> tok_b0(256);  // most frequent tokens starting with each first byte b0!

  const uint32_t pb_bits = (n_toks > 1000000u) ? 20u : 14u;
  const uint32_t pb_mask = (1u << pb_bits) - 1u;
  struct PBSlot {
    uint32_t key = 0xFFFFFFFFu;
    uint16_t tok = 0;
    uint16_t cnt = 0;
  };
  std::vector<PBSlot> pb_tab(1u << pb_bits);

  // 3. Strictly causal Token-ExactSuffix tables (4-tok + 2-tok anchors, 2-way associative = 64 MB)
  const uint32_t suf_bits = (n_toks > 1000000u) ? 23u : 15u;
  const uint32_t suf_mask = (1u << suf_bits) - 1u;
  constexpr uint32_t EMPTY_POS = 0xFFFFFFFFu;
  std::vector<uint32_t> tab4_a(1u << suf_bits, EMPTY_POS);
  std::vector<uint32_t> tab4_b(1u << suf_bits, EMPTY_POS);
  std::vector<uint32_t> tab2_a(1u << suf_bits, EMPTY_POS);
  std::vector<uint32_t> tab2_b(1u << suf_bits, EMPTY_POS);

  constexpr size_t FLUSH_ROWS = 1u << 20;  // 16 MB write buffer
  std::vector<uint16_t> io_buf;
  if (out_fp) io_buf.reserve(FLUSH_ROWS * 8);

  ExtractStats st;
  size_t pos = 0;
  uint16_t prev_tok = 0;
  uint16_t prev2_tok = 0;
  auto t0 = std::chrono::steady_clock::now();

  constexpr int MAX_DRAFT = 16;
  uint8_t draft_b[MAX_DRAFT];
  float draft_c[MAX_DRAFT];

  for (size_t t = 0; t < n_toks; ++t) {
    // ========================================================================
    // PHASE 1: STRICTLY CAUSAL PREDICTION AT TOKEN BOUNDARY t (offset `pos`)
    //          (PPMd has seen ONLY raw[0..pos-1]; tables ONLY toks[0..t-1]!)
    // ========================================================================
    const auto& cur_p = ppmd.BytePredict();

    // 1A. Top-3 next bytes + fast exact byte entropy H_byte in [0, 8]
    int b0 = 0, b1 = 1, b2 = 2;
    float p0 = -1.0f, p1 = -1.0f, p2 = -1.0f;
    float h_byte = 0.0f;
    for (int i = 0; i < 256; ++i) {
      float p = cur_p[i];
      if (p > p0) {
        p2 = p1; b2 = b1;
        p1 = p0; b1 = b0;
        p0 = p;  b0 = i;
      } else if (p > p1) {
        p2 = p1; b2 = b1;
        p1 = p;  b1 = i;
      } else if (p > p2) {
        p2 = p;  b2 = i;
      }
      int idx = int(p * 4096.0f);
      if (idx > 4096) idx = 4096;
      if (idx > 0) {
        h_byte += plog2_lut[idx];
      } else if (p > 1e-7f) {
        h_byte += -p * std::log2(p);
      }
    }

    // Candidate pool (up to 16 distinct candidates fused from PPMd + O2 + O1 + ExactSuffix!)
    uint16_t pool_id[16];
    float pool_p[16];
    uint8_t pool_src[16];  // bit0=PPMd, bit1=TokO2/O1, bit2=ExactSuffix
    int n_pool = 0;

    auto add_cand = [&](uint16_t tid, float pr, uint8_t src_bit) {
      if (tid >= V || pr <= 1e-5f) return;
      for (int i = 0; i < n_pool; ++i) {
        if (pool_id[i] == tid) {
          if (pool_src[i] & src_bit) {
            pool_p[i] = std::min(0.97f, pool_p[i] + pr);
          } else {
            // Independent model agreement -> calibrated noisy-OR boost!
            pool_p[i] = std::min(0.97f, 1.0f - (1.0f - pool_p[i]) * (1.0f - pr));
            pool_src[i] |= src_bit;
          }
          return;
        }
      }
      if (n_pool < 16) {
        pool_id[n_pool] = tid;
        pool_p[n_pool] = std::min(0.97f, pr);
        pool_src[n_pool] = src_bit;
        ++n_pool;
      }
    };

    // 1B. PPMd O25 Read-Only Multi-Byte Speculative Rollout -> Exact BPE Prefix Trie Walk!
    int drafted = ppmd.PeekDraftK(MAX_DRAFT, draft_b, draft_c);
    float p_draft_long = 0.0f;
    if (drafted > 0) {
      uint16_t pref_id[MAX_DRAFT];
      float pref_cp[MAX_DRAFT];
      int n_pref = 0;
      int32_t node = 0;
      float cum_p = 1.0f;
      for (int k = 0; k < drafted; ++k) {
        float ck = (k == 0) ? cur_p[draft_b[0]] : std::clamp(draft_c[k], 0.05f, 0.96f);
        cum_p *= ck;
        int32_t nxt = vb.trie[node].child[draft_b[k]];
        if (nxt < 0) break;
        node = nxt;
        if (vb.trie[node].tok_id >= 0) {
          pref_id[n_pref] = uint16_t(vb.trie[node].tok_id);
          pref_cp[n_pref] = cum_p;
          ++n_pref;
        }
      }
      if (n_pref >= 1) {
        p_draft_long = std::clamp(pref_cp[n_pref - 1], 1e-4f, 0.94f);
        add_cand(pref_id[n_pref - 1], p_draft_long, 1u);
        if (n_pref >= 2) {
          float p_res = std::clamp(pref_cp[n_pref - 2] - pref_cp[n_pref - 1], 0.0f, 0.85f);
          add_cand(pref_id[n_pref - 2], 0.55f * p_res, 1u);
        }
      } else {
        add_cand(uint16_t(b0), 0.70f * p0, 1u);
      }
    } else {
      add_cand(uint16_t(b0), 0.70f * p0, 1u);
    }

    // 1C. PPMd-Byte-Filtered Token-O2 & Token-O1 Word-Boundary Fusion!
    //     Reweights token candidates by exact PPMd first-byte likelihood `cur_p[first_byte(tok)]`
    //     relative to unigram byte prior -> razor-sharp word-boundary disambiguation!
    if (t >= 2) {
      uint32_t k2 = (uint32_t(prev2_tok) << 16) | uint32_t(prev_tok);
      const Top4Bucket& bkt2 = tok_o2[hash2(prev2_tok, prev_tok, o2_mask)];
      if (bkt2.tag == k2 && bkt2.tot > 0) {
        float inv_d = 1.0f / (float(bkt2.tot) + 1.5f);
        for (int i = 0; i < 4; ++i) {
          if (bkt2.cnt[i] == 0) break;
          uint16_t cid = bkt2.id[i];
          float p_tok = float(bkt2.cnt[i]) * inv_d;
          float p_fb = cur_p[vb.first_byte[cid]];
          // Bayesian PPMd-byte likelihood multiplier: suppresses wrong-first-byte tokens, boosts matching ones!
          float w_fb = std::clamp(std::sqrt(p_fb * 16.0f), 0.08f, 1.45f);
          add_cand(cid, std::min(0.92f, 0.75f * p_tok * w_fb), 2u);
        }
      }
    }
    if (t >= 1) {
      const Top4Bucket& bkt1 = tok_o1[prev_tok];
      if (bkt1.tot > 0) {
        float inv_d = 1.0f / (float(bkt1.tot) + 4.0f);
        for (int i = 0; i < 4; ++i) {
          if (bkt1.cnt[i] == 0) break;
          uint16_t cid = bkt1.id[i];
          float p_tok = float(bkt1.cnt[i]) * inv_d;
          float p_fb = cur_p[vb.first_byte[cid]];
          float w_fb = std::clamp(std::sqrt(p_fb * 16.0f), 0.05f, 1.30f);
          add_cand(cid, std::min(0.80f, 0.45f * p_tok * w_fb), 2u);
        }
      }
    }

    // Also pull top-2 causal tokens starting with PPMd's top-2 next bytes (b0, b1)!
    auto pull_byte_branch = [&](int bv, float pv, float scale) {
      if (pv < 0.015f) return;
      uint32_t key = (uint32_t(prev_tok) << 8) | uint32_t(bv & 0xFF);
      uint32_t slot = hash2(prev_tok, uint32_t(bv), pb_mask);
      if (t > 0 && pb_tab[slot].key == key && pb_tab[slot].tok < V &&
          vb.first_byte[pb_tab[slot].tok] == uint8_t(bv)) {
        add_cand(pb_tab[slot].tok, scale * 0.55f * pv, 1u);
      }
      const Top4Bucket& bb = tok_b0[bv & 0xFF];
      if (bb.tot > 0) {
        float inv_d = 1.0f / (float(bb.tot) + 4.0f);
        for (int i = 0; i < 2; ++i) {
          if (bb.cnt[i] == 0) break;
          add_cand(bb.id[i], scale * pv * float(bb.cnt[i]) * inv_d, 1u);
        }
      } else {
        add_cand(uint16_t(bv), scale * 0.40f * pv, 1u);
      }
    };
    pull_byte_branch(b0, p0, 0.50f);
    pull_byte_branch(b1, p1, 0.70f);
    if (p2 >= 0.04f) add_cand(uint16_t(b2), 0.45f * p2, 1u);

    // 1D. Strictly Causal Token-ExactSuffix Verbatim Matcher (up to 64-token exact copy!)
    uint16_t suf_tok = 0;
    int best_mlen = 0;
    uint32_t best_cand_pos = 0;
    if (t >= 2) {
      uint32_t cands[4];
      int n_c = 0;
      if (t >= 4) {
        uint32_t h4 = hash4(toks[t - 4], toks[t - 3], toks[t - 2], toks[t - 1], suf_mask);
        if (tab4_a[h4] != EMPTY_POS) cands[n_c++] = tab4_a[h4];
        if (tab4_b[h4] != EMPTY_POS) cands[n_c++] = tab4_b[h4];
      }
      uint32_t h2 = hash2(toks[t - 2], toks[t - 1], suf_mask);
      if (tab2_a[h2] != EMPTY_POS) cands[n_c++] = tab2_a[h2];
      if (tab2_b[h2] != EMPTY_POS) cands[n_c++] = tab2_b[h2];

      for (int ci = 0; ci < n_c; ++ci) {
        uint32_t cp = cands[ci];
        if (cp < 2 || cp >= t) continue;
        if (toks[cp - 1] != toks[t - 1] || toks[cp - 2] != toks[t - 2]) continue;
        int ml = 2;
        int max_back = int(std::min<size_t>(64, std::min<size_t>(cp, t)));
        while (ml < max_back && toks[cp - 1 - ml] == toks[t - 1 - ml]) {
          ++ml;
        }
        if (ml > best_mlen || (ml == best_mlen && cp > best_cand_pos)) {
          best_mlen = ml;
          best_cand_pos = cp;
          suf_tok = toks[cp];  // STRICTLY CAUSAL: cp < t!
        }
      }
    }

    if (best_mlen >= 2) {
      // Calibrated ExactSuffix probability modulated by PPMd first-byte consistency!
      float base_suf = float(best_mlen) / (float(best_mlen) + 2.5f);
      float p_fb = cur_p[vb.first_byte[suf_tok]];
      float w_fb = std::clamp(std::sqrt(p_fb * 12.0f), 0.15f, 1.35f);
      add_cand(suf_tok, std::min(0.96f, base_suf * w_fb), 4u);
    }

    // 1E. Sort fused candidates descending by calibrated probability -> top-5 slots!
    //     Leave conservative tail floor `(1 - sum_p) >= 0.04` when models disagree,
    //     `>= 0.01` when PPMd + ExactSuffix/O2 agree!
    for (int i = 0; i < std::min(5, n_pool); ++i) {
      int best_j = i;
      for (int j = i + 1; j < n_pool; ++j) {
        if (pool_p[j] > pool_p[best_j]) best_j = j;
      }
      if (best_j != i) {
        std::swap(pool_p[i], pool_p[best_j]);
        std::swap(pool_id[i], pool_id[best_j]);
        std::swap(pool_src[i], pool_src[best_j]);
      }
    }

    uint16_t ids5[5] = {0, 0, 0, 0, 0};
    float pr5[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int k_out = std::min(5, n_pool);
    bool top1_agree = (k_out > 0) && (__builtin_popcount(pool_src[0]) >= 2);
    if (top1_agree) st.agree_cnt++;

    for (int i = 0; i < k_out; ++i) {
      ids5[i] = pool_id[i];
      pr5[i] = pool_p[i];
    }

    // Calibrated simplex cap (leaves room for neural LM tail when uncertain!)
    float max_cap = top1_agree ? 0.98f : 0.90f;
    float sum_p = pr5[0] + pr5[1] + pr5[2] + pr5[3] + pr5[4];
    if (sum_p > max_cap) {
      float s = max_cap / sum_p;
      for (int i = 0; i < 5; ++i) pr5[i] *= s;
      sum_p = max_cap;
    }

    uint8_t q0 = quant_u8_prob(pr5[0]);
    uint8_t q1 = quant_u8_prob(pr5[1]);
    uint8_t q2 = quant_u8_prob(pr5[2]);
    uint8_t q3 = quant_u8_prob(pr5[3]);
    uint8_t q4 = quant_u8_prob(pr5[4]);

    // Strictly causal 8-bit meta byte:
    //   bits 0..3: ExactSuffix token match length (0..15)
    //   bits 4..6: PPMd O25 byte entropy quantized to 0..7 (H_byte in [0..8])
    //   bit  7   : high-confidence prior lock (multi-source agree OR suf>=3 OR p_draft>=0.70)
    uint8_t mlen_q = uint8_t(std::min(15, best_mlen));
    uint8_t ent_q = uint8_t(std::clamp(int(h_byte * (7.0f / 8.0f) + 0.5f), 0, 7));
    uint8_t is_hit = (top1_agree || best_mlen >= 3 || p_draft_long >= 0.70f) ? 1u : 0u;
    uint8_t meta = (mlen_q & 0x0Fu) | ((ent_q & 0x07u) << 4) | (is_hit << 7);

    uint16_t row[8];
    row[0] = ids5[0];
    row[1] = ids5[1];
    row[2] = ids5[2];
    row[3] = ids5[3];
    row[4] = ids5[4];
    row[5] = uint16_t(q0) | (uint16_t(q1) << 8);
    row[6] = uint16_t(q2) | (uint16_t(q3) << 8);
    row[7] = uint16_t(q4) | (uint16_t(meta) << 8);

    if (out_mem) {
      std::memcpy(out_mem + t * 8, row, 16);
    }
    if (out_fp) {
      io_buf.insert(io_buf.end(), row, row + 8);
      if (io_buf.size() >= FLUSH_ROWS * 8) {
        std::fwrite(io_buf.data(), sizeof(uint16_t), io_buf.size(), out_fp);
        io_buf.clear();
      }
    }

    // ========================================================================
    // PHASE 2: SCORE TRUE TOKEN t & CAUSALLY UPDATE PPMd O25 + TOKEN TABLES!
    // ========================================================================
    const uint16_t y = toks[t];
    double p_prior = (1.0 - double(sum_p)) / double(V);
    bool hit5 = false;
    for (int i = 0; i < 5; ++i) {
      if (ids5[i] == y && pr5[i] > 0.0f) {
        p_prior += double(pr5[i]);
        hit5 = true;
      }
    }
    if (ids5[0] == y) st.top1_hits++;
    if (hit5) st.top5_hits++;
    if (best_mlen >= 2 && suf_tok == y) st.suf_hits++;
    st.prior_tok_bits += -std::log2(std::max(p_prior, 1e-9));

    // Advance PPMd O25 byte-by-byte through dec_vocab[y]
    const std::string& tok_s = vb.dec_vocab[y];
    const size_t tlen = tok_s.size();
    for (size_t k = 0; k < tlen; ++k) {
      uint8_t b = raw[pos + k];
      const auto& bp = ppmd.BytePredict();
      double pb = double(bp[b]);
      if (pb < 1e-7) pb = 1e-7;
      st.ppmd_byte_bits += -std::log2(pb);
      byte_ctx = (unsigned int)b;
      ppmd.ByteUpdate();
    }

    // Update ALL causal token tables strictly AFTER predicting t!
    uint8_t fb = uint8_t(tok_s[0]);
    tok_b0[fb].update(uint32_t(fb), y);
    if (t >= 1) {
      tok_o1[prev_tok].update(uint32_t(prev_tok), y);
      uint32_t key = (uint32_t(prev_tok) << 8) | uint32_t(fb);
      uint32_t slot = hash2(prev_tok, uint32_t(fb), pb_mask);
      pb_tab[slot].key = key;
      pb_tab[slot].tok = y;
      if (pb_tab[slot].cnt < 65535u) pb_tab[slot].cnt++;
    }
    if (t >= 2) {
      uint32_t k2 = (uint32_t(prev2_tok) << 16) | uint32_t(prev_tok);
      tok_o2[hash2(prev2_tok, prev_tok, o2_mask)].update(k2, y);
      uint32_t h2 = hash2(toks[t - 2], toks[t - 1], suf_mask);
      tab2_b[h2] = tab2_a[h2];
      tab2_a[h2] = uint32_t(t);
    }
    if (t >= 4) {
      uint32_t h4 = hash4(toks[t - 4], toks[t - 3], toks[t - 2], toks[t - 1], suf_mask);
      tab4_b[h4] = tab4_a[h4];
      tab4_a[h4] = uint32_t(t);
    }

    pos += tlen;
    prev2_tok = prev_tok;
    prev_tok = y;

    if (verbose && ((t + 1) % 25000000ULL == 0)) {
      double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double mb_s = (double(pos) / 1e6) / std::max(dt, 1e-6);
      double ppmd_mb_proj = (st.ppmd_byte_bits / 8.0) * (double(raw_len) / double(pos)) / 1e6;
      double prior_bpt = st.prior_tok_bits / double(t + 1);
      std::printf(
          "  [v9-ppmd] %5.1fM / %5.1fM tok (%5.1fM / %5.1fM B | %4.2f MB/s | %5.1fs) | "
          "PPMd_O%d=%.4f bpb (~%.2f MB) | 5-slot=%.3f bpt | top1=%.1f%% top5=%.1f%% agree=%.1f%%\n",
          double(t + 1) / 1e6, double(n_toks) / 1e6, double(pos) / 1e6, double(raw_len) / 1e6,
          mb_s, dt, ppmd_order, st.ppmd_byte_bits / double(pos), ppmd_mb_proj,
          prior_bpt, 100.0 * double(st.top1_hits) / double(t + 1),
          100.0 * double(st.top5_hits) / double(t + 1),
          100.0 * double(st.agree_cnt) / double(t + 1));
      std::fflush(stdout);
    }
  }

  if (out_fp && !io_buf.empty()) {
    std::fwrite(io_buf.data(), sizeof(uint16_t), io_buf.size(), out_fp);
    io_buf.clear();
  }
  return st;
}

static int run_self_test() {
  std::vector<std::pair<uint16_t, uint16_t>> merges;
  merges.push_back({'t', 'h'});     // 256: "th"
  merges.push_back({256, 'e'});     // 257: "the"
  merges.push_back({257, ' '});     // 258: "the "
  merges.push_back({'w', 'i'});     // 259: "wi"
  merges.push_back({259, 'k'});     // 260: "wik"
  merges.push_back({260, 'i'});     // 261: "wiki"
  merges.push_back({' ', 'o'});     // 262: " o"
  merges.push_back({262, 'f'});     // 263: " of"
  merges.push_back({263, ' '});     // 264: " of "
  merges.push_back({'[', '['});     // 265: "[["
  merges.push_back({']', ']'});     // 266: "]]"
  VocabBundle vb = build_vocab_from_merges(merges);

  auto encode_greedy = [&](const std::string& s) {
    std::vector<uint16_t> out;
    size_t p = 0;
    while (p < s.size()) {
      int32_t cur = 0, best_id = uint8_t(s[p]);
      size_t best_len = 1, q = p;
      while (q < s.size()) {
        int32_t nxt = vb.trie[cur].child[uint8_t(s[q])];
        if (nxt < 0) break;
        cur = nxt;
        ++q;
        if (vb.trie[cur].tok_id >= 0) {
          best_id = vb.trie[cur].tok_id;
          best_len = q - p;
        }
      }
      out.push_back(uint16_t(best_id));
      p += best_len;
    }
    return out;
  };

  std::string prefix;
  for (int i = 0; i < 60; ++i) {
    prefix += "the wiki of [[the wiki]] and the wiki of history ";
  }
  std::string s_a = prefix + "ALPHA BETA GAMMA 12345 [[the wiki]] endA!";
  std::string s_b = prefix + "ZZZZZ YYYY XXXXX 99999 [[other]]    endB?";

  auto tok_a = encode_greedy(s_a);
  auto tok_b = encode_greedy(s_b);
  auto tok_p = encode_greedy(prefix);
  size_t k_common = tok_p.size();
  size_t k_check = 0;
  while (k_check < k_common && k_check < tok_a.size() && k_check < tok_b.size() &&
         tok_a[k_check] == tok_b[k_check]) {
    ++k_check;
  }
  if (k_check < 100) {
    std::fprintf(stderr, "SELF-TEST FAIL: k_check too small (%zu)\n", k_check);
    return 1;
  }

  std::vector<uint16_t> feat_a(tok_a.size() * 8, 0);
  std::vector<uint16_t> feat_b(tok_b.size() * 8, 0);
  auto st_a = run_extraction(
      reinterpret_cast<const uint8_t*>(s_a.data()), s_a.size(),
      tok_a.data(), tok_a.size(), vb, 25, 16, feat_a.data(), nullptr, false);
  auto st_b = run_extraction(
      reinterpret_cast<const uint8_t*>(s_b.data()), s_b.size(),
      tok_b.data(), tok_b.size(), vb, 25, 16, feat_b.data(), nullptr, false);

  size_t leak_rows = 0;
  for (size_t t = 0; t < k_check; ++t) {
    if (std::memcmp(&feat_a[t * 8], &feat_b[t * 8], 16) != 0) {
      ++leak_rows;
    }
  }
  double max_sum = 0.0;
  bool id_oob = false;
  for (size_t t = 0; t < tok_a.size(); ++t) {
    const uint16_t* r = &feat_a[t * 8];
    for (int i = 0; i < 5; ++i) if (r[i] >= vb.vocab_size) id_oob = true;
    double sp = (double(r[5] & 0xFF) + double((r[5] >> 8) & 0xFF) +
                 double(r[6] & 0xFF) + double((r[6] >> 8) & 0xFF) +
                 double(r[7] & 0xFF)) / 255.0;
    if (sp > max_sum) max_sum = sp;
  }
  double top1_acc = 100.0 * double(st_a.top1_hits) / double(tok_a.size());
  double ppmd_bpb = st_a.ppmd_byte_bits / double(s_a.size());
  double prior_bpt = st_a.prior_tok_bits / double(tok_a.size());

  bool ok = (leak_rows == 0) && (!id_oob) && (max_sum <= 1.005) && (top1_acc > 70.0) && (ppmd_bpb < 1.0);
  std::printf(
      "[v9-ppmd SELF-TEST] prefix_rows=%zu | FutureLeak=%zu | id_oob=%d | max_sumP=%.4f | "
      "PPMd_O25=%.4f bpb | 5-slot=%.4f bpt | top1=%.1f%% | agree=%llu -> %s\n",
      k_check, leak_rows, int(id_oob), max_sum, ppmd_bpb, prior_bpt, top1_acc,
      (unsigned long long)st_a.agree_cnt, ok ? "PASS!" : "FAIL!");
  (void)st_b;
  return ok ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--self-test") == 0) {
    return run_self_test();
  }
  if (argc < 5) {
    std::fprintf(
        stderr,
        "Usage:\n"
        "  %s --self-test\n"
        "  %s <bodies.bin> <toks.u16> <bpe.merges> <out_feats.u16> [ppmd_order=25] [ppmd_mem_mb=2048]\n",
        argv[0], argv[0]);
    return 1;
  }

  const char* raw_path = argv[1];
  const char* tok_path = argv[2];
  const char* mrg_path = argv[3];
  const char* out_path = argv[4];
  int ppmd_order = (argc >= 6) ? std::atoi(argv[5]) : 25;
  int ppmd_mem_mb = (argc >= 7) ? std::atoi(argv[6]) : 2048;

  auto t0 = std::chrono::steady_clock::now();
  VocabBundle vb = load_merges_file(mrg_path);

  std::ifstream fr(raw_path, std::ios::binary | std::ios::ate);
  if (!fr) {
    std::fprintf(stderr, "FATAL: cannot open %s\n", raw_path);
    return 1;
  }
  size_t raw_len = size_t(fr.tellg());
  fr.seekg(0);
  std::vector<uint8_t> raw(raw_len);
  fr.read(reinterpret_cast<char*>(raw.data()), raw_len);
  fr.close();

  std::ifstream ft(tok_path, std::ios::binary | std::ios::ate);
  if (!ft) {
    std::fprintf(stderr, "FATAL: cannot open %s\n", tok_path);
    return 1;
  }
  size_t tok_bytes = size_t(ft.tellg());
  size_t n_toks = tok_bytes / sizeof(uint16_t);
  ft.seekg(0);
  std::vector<uint16_t> toks(n_toks);
  ft.read(reinterpret_cast<char*>(toks.data()), n_toks * sizeof(uint16_t));
  ft.close();

  // Exact upfront alignment verification (0.05s): sum(len(vocab[tok])) == raw_len & byte-exact!
  size_t chk_pos = 0;
  for (size_t i = 0; i < n_toks; ++i) {
    if (toks[i] >= vb.vocab_size) {
      std::fprintf(stderr, "FATAL: token %zu id=%u >= V=%u\n", i, toks[i], vb.vocab_size);
      return 2;
    }
    const std::string& s = vb.dec_vocab[toks[i]];
    if (chk_pos + s.size() > raw_len || std::memcmp(raw.data() + chk_pos, s.data(), s.size()) != 0) {
      std::fprintf(stderr, "FATAL: token/raw byte mismatch at tok=%zu pos=%zu\n", i, chk_pos);
      return 2;
    }
    chk_pos += s.size();
  }
  if (chk_pos != raw_len) {
    std::fprintf(stderr, "FATAL: decoded token bytes (%zu) != raw_len (%zu)\n", chk_pos, raw_len);
    return 2;
  }

  FILE* out_fp = std::fopen(out_path, "wb");
  if (!out_fp) {
    std::fprintf(stderr, "FATAL: cannot open output %s\n", out_path);
    return 1;
  }

  ExtractStats st = run_extraction(
      raw.data(), raw_len, toks.data(), n_toks, vb,
      ppmd_order, ppmd_mem_mb, nullptr, out_fp, /*verbose=*/true);
  std::fclose(out_fp);

  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double ppmd_mb = st.ppmd_byte_bits / 8e6;
  double prior_mb = st.prior_tok_bits / 8e6;
  std::printf(
      "v9 Extracted %zu causal 16B/tok PPMd-O%d (%d MB) + ExactSuffix rows (%.1f MB u16) in %.1fs | "
      "PPMd_O%d=%.4f bpb (%.2f MB) | 5-slot_prior=%.4f bpt (%.2f MB) | "
      "top1=%.1f%% top5=%.1f%% suf=%.1f%% agree=%.1f%%\n",
      n_toks, ppmd_order, ppmd_mem_mb, double(n_toks) * 16.0 / 1e6, dt,
      ppmd_order, st.ppmd_byte_bits / double(raw_len), ppmd_mb,
      st.prior_tok_bits / double(n_toks), prior_mb,
      100.0 * double(st.top1_hits) / double(n_toks),
      100.0 * double(st.top5_hits) / double(n_toks),
      100.0 * double(st.suf_hits) / double(n_toks),
      100.0 * double(st.agree_cnt) / double(n_toks));
  return 0;
}
