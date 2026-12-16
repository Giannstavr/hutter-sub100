#include "ppmd_giant_ram_v8.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// ============================================================================
// SOLOMON-HYBRID v8.1 (Move 2A): Fast C++20 Shared Library (`libbpe_trie_v8.so`)
//   - Exact loader for bpe_codec_v7.cpp `.merges` (V=4096 12-bit or V=8192 16-bit)
//   - TWO modes:
//     (A) EXACT FULL-VOCAB BF16 (`v8_score_chunk_bf16_full`): ZERO top-K tail tax (0.000 MB!),
//         exact O(|nodes|) bottom-up trie marginalization (1e-12 chain-rule parity!)
//     (B) O(K) Sparse top-K + uniform tail (`v8_score_chunk`): low-PCIe streaming fallback
//   - Free Exact Greedy Longest-Match Forbidden-First-Byte Mask (0 B, 0 FLOPs, self-checked!)
//   - OpenMP multi-stream Giant-RAM SuffixTreeHPYP-o12 + 4-Way ByteMatch
//   - 5-Expert Contextual 16-Bucket PoE + Linear GLN (P_NN, P_RAM, PoE(0.75,0.25), PoE(0.35,0.65), PoE(0.6,0.6))
// ============================================================================

using namespace solomon_v8;

namespace {

static inline double bf16_to_double(uint16_t bits) {
  uint32_t u = uint32_t(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return (std::isfinite(f) && f > 0.0f) ? double(f) : 0.0;
}

struct FiveExpertMixer {
  // 16 buckets = (ram_strength_bkt 0..3) x (nn_conf_bkt 0..3)
  // 5 strictly normalized experts: [P_NN, P_RAM, PoE(0.75,0.25), PoE(0.35,0.65), PoE(0.60,0.60)]
  double w[16][5];
  double w_eot[4][2];
  FiveExpertMixer() { reset(); }
  void reset() {
    for (int b = 0; b < 16; ++b) {
      w[b][0] = 2.0;  // start neural-biased for instant convergence on strong pretrained LMs!
      w[b][1] = 0.5;
      w[b][2] = 1.5;
      w[b][3] = 0.5;
      w[b][4] = 1.0;
    }
    for (int b = 0; b < 4; ++b) { w_eot[b][0] = 3.0; w_eot[b][1] = 0.5; }
  }
};

struct FastSparseTrie {
  BpeByteTrie base;
  std::vector<int32_t> parent;
  std::vector<uint32_t> subtree_tok_cnt;
  std::vector<std::array<uint64_t, 4>> forbid_first_byte;

  bool load_merges_file(const char* path) {
    std::ifstream fm(path, std::ios::binary);
    if (!fm) return false;
    uint16_t n_m = 0;
    fm.read(reinterpret_cast<char*>(&n_m), sizeof(n_m));
    if (!fm) return false;
    const int V = 256 + int(n_m);
    std::vector<std::pair<uint16_t, uint16_t>> merges(n_m);
    if (V <= 4096) {
      for (int i = 0; i < int(n_m); ++i) {
        uint8_t p[3];
        fm.read(reinterpret_cast<char*>(p), 3);
        uint16_t a = uint16_t(p[0]) | (uint16_t(p[1] & 0x0Fu) << 8);
        uint16_t b = uint16_t((p[1] >> 4) & 0x0Fu) | (uint16_t(p[2]) << 4);
        merges[i] = {a, b};
      }
    } else {
      for (int i = 0; i < int(n_m); ++i) {
        uint16_t pair[2];
        fm.read(reinterpret_cast<char*>(pair), 4);
        merges[i] = {pair[0], pair[1]};
      }
    }
    if (!fm) return false;
    base.build_from_merges(merges);
    init_aux();
    return true;
  }

  void init_aux() {
    const size_t nn = base.nodes.size();
    parent.assign(nn, -1);
    subtree_tok_cnt.assign(nn, 0);
    for (size_t u = 0; u < nn; ++u) {
      if (base.nodes[u].tok_id >= 0) subtree_tok_cnt[u] = 1;
      const int start = base.nodes[u].first_edge;
      const int ne = base.nodes[u].n_edges;
      for (int e = 0; e < ne; ++e) parent[base.edges[start + e].child] = int32_t(u);
    }
    for (int idx = int(base.bfs_order.size()) - 1; idx >= 0; --idx) {
      int32_t u = base.bfs_order[idx];
      uint32_t cnt = subtree_tok_cnt[u];
      const int start = base.nodes[u].first_edge;
      const int ne = base.nodes[u].n_edges;
      for (int e = 0; e < ne; ++e) cnt += subtree_tok_cnt[base.edges[start + e].child];
      subtree_tok_cnt[u] = cnt;
    }

    forbid_first_byte.assign(base.vocab_size, {0, 0, 0, 0});
    for (int t = 0; t < base.vocab_size; ++t) {
      int32_t u = base.tok_node[t];
      const int start = base.nodes[u].first_edge;
      const int ne = base.nodes[u].n_edges;
      for (int e = 0; e < ne; ++e) {
        uint8_t c = base.edges[start + e].byte_val;
        int32_t ch = base.edges[start + e].child;
        if (base.nodes[ch].tok_id >= 0) {
          forbid_first_byte[t][c >> 6] |= (1ULL << (c & 63));
        }
      }
    }
  }

  inline bool is_forbidden_first(int32_t prev_tok, uint8_t c) const {
    if (prev_tok < 0 || prev_tok >= base.vocab_size) return false;
    return (forbid_first_byte[prev_tok][c >> 6] >> (c & 63)) & 1ULL;
  }
};

struct StreamWorker {
  SuffixTreeHPYP hpyp;
  ByteMatch4Way matcher;
  FiveExpertMixer mixer;
  uint32_t byte_pos = 0;
  int32_t prev_tok = -1;

  // Buffers for both exact dense & sparse top-K trie marginalization (zero heap alloc per token!)
  std::vector<double> dense_p;
  std::vector<double> dense_sub;
  std::vector<double> delta_mass;
  std::vector<uint32_t> stamp;
  uint32_t cur_stamp = 1;

  // Scratch arrays for 5-expert child probabilities (max 256 edges per node!)
  double edge_pn[256];
  double edge_pr[256];

  // Strictly causal per-byte RAM distribution cache (depends ONLY on raw[0..cached_ram_pos-1], ZERO y dependence!)
  // Ensures EOT=1 at end of token t and j=0 of token t+1 share the EXACT same RAM state with zero double-query!
  uint64_t cached_ram_pos = ~0ULL;
  double cached_ram_dist[256];
  uint8_t cached_mpred = 0;
  float cached_p_mhit = 0.0f;
  int cached_ml = 0;
  int cached_causal_ord = 0;
  uint64_t cached_h6 = 0, cached_h12 = 0, cached_h24 = 0;

  // Cumulative stats
  double bits_qnn_direct = 0.0;
  double bits_qnn_trie = 0.0;
  double bits_qnn_masked = 0.0;
  double bits_byte_mix = 0.0;
  double bits_ram_only = 0.0;
  double max_chain_err = 0.0;
  double max_kraft_err = 0.0;
  uint64_t toks_scored = 0;
  uint64_t bytes_scored = 0;
  uint64_t roundtrip_errs = 0;
  uint64_t forbid_hits = 0;

  void init(size_t vocab_size, size_t n_trie_nodes, size_t arena_bytes, int max_order, size_t match_buckets_pow2, uint32_t start_b) {
    hpyp.init(arena_bytes, max_order);
    matcher.init(match_buckets_pow2);
    mixer.reset();
    byte_pos = start_b;
    prev_tok = -1;
    cached_ram_pos = ~0ULL;
    max_kraft_err = 0.0;
    dense_p.assign(vocab_size, 0.0);
    dense_sub.assign(n_trie_nodes, 0.0);
    delta_mass.assign(n_trie_nodes, 0.0);
    stamp.assign(n_trie_nodes, 0);
    cur_stamp = 1;
  }

  // 100% STRICTLY CAUSAL query at `pos` — takes NO `y` and NO `tok_id`!
  inline void ensure_ram_at(const uint8_t* raw, uint32_t pos) {
    if (cached_ram_pos == uint64_t(pos)) return;
    hpyp.predict_dist_causal();
    matcher.query(raw, pos, cached_mpred, cached_p_mhit, cached_ml, cached_h6, cached_h12, cached_h24);
    cached_causal_ord = int(hpyp.last_causal_order);
    if (cached_ml > 0) {
      int mb = std::clamp((cached_ml < 10) ? (cached_ml - 6) : (cached_ml < 26 ? 4 + (cached_ml - 10) / 2 : 12 + std::min(19, (cached_ml - 26) / 4)), 0, 31);
      int reg = std::min(7, mb / 4);
      double w_p = double(matcher.wm_ppm[reg]) / double(matcher.wm_ppm[reg] + matcher.wm_mat[reg]);
      double w_m = 1.0 - w_p;
      double p_other = (1.0 - double(cached_p_mhit)) / 255.0;
      for (int c = 0; c < 256; ++c) {
        cached_ram_dist[c] = w_p * double(hpyp.last_dist[c]) + w_m * ((c == cached_mpred) ? double(cached_p_mhit) : p_other);
      }
    } else {
      for (int c = 0; c < 256; ++c) cached_ram_dist[c] = double(hpyp.last_dist[c]);
    }
    cached_ram_pos = uint64_t(pos);
  }

  // Strictly symmetric binary EOT distribution: P_mix(EOT=0) + P_mix(EOT=1) == 1.0000000000000000 IDENTICALLY!
  inline void eval_eot(
      const FastSparseTrie& ft,
      int32_t u,
      double p_tok_u,
      double m_u,
      double& p_eot_nn,
      double& p_cont_nn,
      double& p_eot_ram,
      double& p_cont_ram,
      double& p_eot_mix,
      double& p_cont_mix,
      int& eb) const {
    const int start = ft.base.nodes[u].first_edge;
    const int ne = ft.base.nodes[u].n_edges;
    p_eot_nn = std::clamp(p_tok_u / m_u, 1e-24, 1.0 - 1e-15);
    p_cont_nn = 1.0 - p_eot_nn;
    double ram_in = 0.0;
    for (int e = 0; e < ne; ++e) ram_in += cached_ram_dist[ft.base.edges[start + e].byte_val];
    p_cont_ram = std::clamp(ram_in, 0.02, 0.98);
    p_eot_ram = 1.0 - p_cont_ram;
    eb = (cached_ml >= 10) ? 3 : (cached_causal_ord >= 6 ? 2 : (cached_causal_ord >= 3 ? 1 : 0));
    double w0 = mixer.w_eot[eb][0];
    double w1 = mixer.w_eot[eb][1];
    double inv_w = 1.0 / (w0 + w1);
    p_cont_mix = (w0 * p_cont_nn + w1 * p_cont_ram) * inv_w;
    p_eot_mix = (w0 * p_eot_nn + w1 * p_eot_ram) * inv_w;
  }

  template <typename GetSubMassFn, typename GetTokProbFn>
  void walk_and_mix_token(
      const FastSparseTrie& ft,
      const uint8_t* raw,
      uint64_t raw_len,
      int32_t tok_id,
      double q_tok_direct,
      GetSubMassFn&& get_sub_mass,
      GetTokProbFn&& get_tok_prob) {
    double b_direct = -std::log2(std::max(q_tok_direct, 1e-30));
    const auto& bytes = ft.base.tok_bytes[tok_id];
    int32_t u = 0;
    double b_trie_unmasked = 0.0;
    double b_trie_masked = 0.0;
    double b_mix = 0.0;
    double b_ram = 0.0;

    for (size_t j = 0; j < bytes.size(); ++j) {
      uint8_t y = bytes[j];
      if (byte_pos >= raw_len || raw[byte_pos] != y) roundtrip_errs++;

      double m_u = std::max(get_sub_mass(u), 1e-30);
      const int start = ft.base.nodes[u].first_edge;
      const int ne = ft.base.nodes[u].n_edges;
      const bool apply_forbid = (j == 0 && prev_tok >= 0);

      // Strictly causal Giant-RAM query BEFORE seeing `y` (cached across token boundaries!)
      ensure_ram_at(raw, byte_pos);

      // EOT=0 check (only at depth >= 1 where node `u` is also a valid token; identical math to EOT=1!)
      if (ft.base.nodes[u].tok_id >= 0 && ne > 0) {
        double p_eot_nn, p_cont_nn, p_eot_ram, p_cont_ram, p_eot_mix, p_cont_mix;
        int eb;
        eval_eot(ft, u, get_tok_prob(ft.base.nodes[u].tok_id), m_u,
                 p_eot_nn, p_cont_nn, p_eot_ram, p_cont_ram, p_eot_mix, p_cont_mix, eb);
        max_kraft_err = std::max(max_kraft_err, std::abs((p_eot_mix + p_cont_mix) - 1.0));
        b_trie_unmasked += -std::log2(p_cont_nn);
        b_trie_masked += -std::log2(p_cont_nn);
        b_mix += -std::log2(std::max(p_cont_mix, 1e-24));
        mixer.w_eot[eb][0] = std::clamp(mixer.w_eot[eb][0] * (1.0 + 0.02 * (p_cont_nn / std::max(p_cont_mix, 1e-12) - 1.0)), 0.05, 32.0);
        mixer.w_eot[eb][1] = std::clamp(mixer.w_eot[eb][1] * (1.0 + 0.02 * (p_cont_ram / std::max(p_cont_mix, 1e-12) - 1.0)), 0.05, 32.0);
      }

      double cont_nn_unm = 0.0;
      double cont_nn_msk = 0.0;
      double cont_ram_msk = 0.0;
      double max_nn_c = 0.0;
      double max_ram_c = 0.0;
      double p_nn_y_num = 0.0;
      double p_ram_y_num = 0.0;
      int32_t next_u = -1;
      int n_valid = 0;
      int y_valid_idx = -1;

      for (int e = 0; e < ne; ++e) {
        uint8_t c = ft.base.edges[start + e].byte_val;
        int32_t ch = ft.base.edges[start + e].child;
        double mn = std::max(get_sub_mass(ch), 1e-30);
        cont_nn_unm += mn;
        if (apply_forbid && ft.is_forbidden_first(prev_tok, c)) {
          if (c == y) { forbid_hits++; next_u = ch; p_nn_y_num = mn; }
          continue;
        }
        double pr = std::max(cached_ram_dist[c], 1e-12);
        cont_nn_msk += mn;
        cont_ram_msk += pr;
        if (mn > max_nn_c) max_nn_c = mn;
        if (pr > max_ram_c) max_ram_c = pr;
        edge_pn[n_valid] = mn;
        edge_pr[n_valid] = pr;
        if (c == y) {
          p_nn_y_num = mn;
          p_ram_y_num = pr;
          next_u = ch;
          y_valid_idx = n_valid;
        }
        n_valid++;
      }

      double p_nn_unm_c = std::clamp(p_nn_y_num / std::max(cont_nn_unm, 1e-30), 1e-24, 1.0);
      double p_nn_msk_c = std::clamp(p_nn_y_num / std::max(cont_nn_msk, 1e-30), 1e-24, 1.0);
      double p_ram_c = std::clamp(p_ram_y_num / std::max(cont_ram_msk, 1e-30), 1e-24, 1.0);

      double p_blend = p_nn_msk_c;
      if (n_valid > 1 && y_valid_idx >= 0) {
        double inv_nn = 1.0 / std::max(cont_nn_msk, 1e-30);
        double inv_ram = 1.0 / std::max(cont_ram_msk, 1e-30);
        // 5 strictly normalized experts: [P_NN, P_RAM, PoE(0.75,0.25), PoE(0.35,0.65), PoE(0.60,0.60)]
        double z2 = 0.0, z3 = 0.0, z4 = 0.0;
        double y2 = 0.0, y3 = 0.0, y4 = 0.0;
        for (int i = 0; i < n_valid; ++i) {
          double pn = std::max(edge_pn[i] * inv_nn, 1e-20);
          double pr = std::max(edge_pr[i] * inv_ram, 1e-20);
          double lpn = std::log(pn);
          double lpr = std::log(pr);
          double v2 = std::exp(0.75 * lpn + 0.25 * lpr);
          double v3 = std::exp(0.35 * lpn + 0.65 * lpr);
          double v4 = std::exp(0.60 * lpn + 0.60 * lpr);
          z2 += v2; z3 += v3; z4 += v4;
          if (i == y_valid_idx) { y2 = v2; y3 = v3; y4 = v4; }
        }
        double e_p[5] = {
            p_nn_msk_c,
            p_ram_c,
            std::clamp(y2 / std::max(z2, 1e-30), 1e-24, 1.0),
            std::clamp(y3 / std::max(z3, 1e-30), 1e-24, 1.0),
            std::clamp(y4 / std::max(z4, 1e-30), 1e-24, 1.0),
        };
        // 100% STRICTLY CAUSAL 16-bucket context (depends ONLY on past bytes & NN/RAM certainty, ZERO y!)
        double top_ram = max_ram_c * inv_ram;
        double top_nn = max_nn_c * inv_nn;
        int ram_bkt = (cached_ml >= 12 || top_ram >= 0.85) ? 3 : (top_ram >= 0.50 ? 2 : (cached_causal_ord >= 4 ? 1 : 0));
        int nn_bkt = (top_nn >= 0.90) ? 3 : (top_nn >= 0.60 ? 2 : (top_nn >= 0.25 ? 1 : 0));
        int bkt = ram_bkt * 4 + nn_bkt;
        double wsum = 0.0, pnum = 0.0;
        for (int m = 0; m < 5; ++m) { wsum += mixer.w[bkt][m]; pnum += mixer.w[bkt][m] * e_p[m]; }
        p_blend = pnum / wsum;
        double inv_pb = 1.0 / std::max(p_blend, 1e-12);
        for (int m = 0; m < 5; ++m) {
          mixer.w[bkt][m] = std::clamp(mixer.w[bkt][m] * (1.0 + 0.02 * (e_p[m] * inv_pb - 1.0)), 0.01, 32.0);
        }
      }

      b_trie_unmasked += -std::log2(p_nn_unm_c);
      b_trie_masked += -std::log2(p_nn_msk_c);
      b_mix += -std::log2(std::max(p_blend, 1e-24));

      // Strictly causal state advance AFTER scoring byte `y`!
      float p_ppm_y = hpyp.predict(y, /*fill_dist=*/false);
      float p_ram_y_raw = matcher.blend_and_update(
          y, p_ppm_y, cached_mpred, cached_p_mhit, cached_ml, byte_pos, cached_h6, cached_h12, cached_h24);
      b_ram += -std::log2(std::max(double(p_ram_y_raw), 1e-24));
      hpyp.update(raw, byte_pos, y);
      byte_pos++;
      cached_ram_pos = ~0ULL;
      u = next_u;
    }

    // Final EOT=1 bit (if `u` has children) — calls EXACT SAME ensure_ram_at() + eval_eot() as EOT=0!
    // NOTE: cached_ram_pos stays valid for j=0 of the NEXT token (zero redundant query & exact matcher state!)
    if (ft.base.nodes[u].n_edges > 0) {
      double m_u = std::max(get_sub_mass(u), 1e-30);
      ensure_ram_at(raw, byte_pos);
      double p_eot_nn, p_cont_nn, p_eot_ram, p_cont_ram, p_eot_mix, p_cont_mix;
      int eb;
      eval_eot(ft, u, q_tok_direct, m_u,
               p_eot_nn, p_cont_nn, p_eot_ram, p_cont_ram, p_eot_mix, p_cont_mix, eb);
      max_kraft_err = std::max(max_kraft_err, std::abs((p_eot_mix + p_cont_mix) - 1.0));
      b_trie_unmasked += -std::log2(p_eot_nn);
      b_trie_masked += -std::log2(p_eot_nn);
      b_mix += -std::log2(std::max(p_eot_mix, 1e-24));
      mixer.w_eot[eb][0] = std::clamp(mixer.w_eot[eb][0] * (1.0 + 0.02 * (p_eot_nn / std::max(p_eot_mix, 1e-12) - 1.0)), 0.05, 32.0);
      mixer.w_eot[eb][1] = std::clamp(mixer.w_eot[eb][1] * (1.0 + 0.02 * (p_eot_ram / std::max(p_eot_mix, 1e-12) - 1.0)), 0.05, 32.0);
    }

    if (ft.base.nodes[u].tok_id != tok_id) roundtrip_errs++;
    max_chain_err = std::max(max_chain_err, std::abs(b_direct - b_trie_unmasked));
    bits_qnn_direct += b_direct;
    bits_qnn_trie += b_trie_unmasked;
    bits_qnn_masked += b_trie_masked;
    bits_byte_mix += b_mix;
    bits_ram_only += b_ram;
    toks_scored++;
    bytes_scored += bytes.size();
    prev_tok = tok_id;
  }

  // Exact FULL-VOCAB BF16 scoring (ZERO top-K tail tax!)
  void score_one_token_dense_bf16(
      const FastSparseTrie& ft,
      const uint8_t* raw,
      uint64_t raw_len,
      int32_t tok_id,
      const uint16_t* p_bf16) {
    const int V = ft.base.vocab_size;
    double sum_p = 0.0;
    for (int t = 0; t < V; ++t) {
      double pv = std::max(bf16_to_double(p_bf16[t]), 1e-22);
      dense_p[t] = pv;
      sum_p += pv;
    }
    double inv_s = 1.0 / sum_p;
    std::fill(dense_sub.begin(), dense_sub.end(), 0.0);
    for (int t = 0; t < V; ++t) {
      double pv = dense_p[t] * inv_s;
      dense_p[t] = pv;
      dense_sub[ft.base.tok_node[t]] += pv;
    }
    const auto& bfs = ft.base.bfs_order;
    const auto& nodes = ft.base.nodes;
    const auto& edges = ft.base.edges;
    for (int idx = int(bfs.size()) - 1; idx >= 0; --idx) {
      int32_t u = bfs[idx];
      double s = dense_sub[u];
      const int start = nodes[u].first_edge;
      const int ne = nodes[u].n_edges;
      for (int e = 0; e < ne; ++e) s += dense_sub[edges[start + e].child];
      dense_sub[u] = s;
    }
    walk_and_mix_token(
        ft, raw, raw_len, tok_id, dense_p[tok_id],
        [&](int32_t u) -> double { return dense_sub[u]; },
        [&](int32_t tid) -> double { return dense_p[tid]; });
  }

  // Sparse top-K + uniform tail scoring
  void score_one_token_sparse(
      const FastSparseTrie& ft,
      const uint8_t* raw,
      uint64_t raw_len,
      int32_t tok_id,
      const uint16_t* top_ids,
      const float* top_p,
      int K) {
    const int V = ft.base.vocab_size;
    double sum_top = 0.0;
    for (int k = 0; k < K; ++k) sum_top += double(std::max(top_p[k], 0.0f));
    double tail_mass = std::max(1.0 - sum_top, 1e-9);
    double inv_norm = 1.0 / (sum_top + tail_mass);
    double p_u = (tail_mass * inv_norm) / double(std::max(1, V - K));

    cur_stamp++;
    if (cur_stamp == 0) { std::fill(stamp.begin(), stamp.end(), 0); cur_stamp = 1; }
    for (int k = 0; k < K; ++k) {
      int32_t tid = int32_t(top_ids[k]);
      double pt = double(std::max(top_p[k], 0.0f)) * inv_norm;
      double d = pt - p_u;
      int32_t u = ft.base.tok_node[tid];
      while (u >= 0) {
        if (stamp[u] != cur_stamp) { stamp[u] = cur_stamp; delta_mass[u] = d; }
        else delta_mass[u] += d;
        u = ft.parent[u];
      }
    }

    auto get_tp = [&](int32_t tid) -> double {
      for (int k = 0; k < K; ++k) if (int32_t(top_ids[k]) == tid) return double(std::max(top_p[k], 0.0f)) * inv_norm;
      return p_u;
    };
    auto get_sm = [&](int32_t u) -> double {
      double dm = (stamp[u] == cur_stamp) ? delta_mass[u] : 0.0;
      return p_u * double(ft.subtree_tok_cnt[u]) + dm;
    };
    walk_and_mix_token(ft, raw, raw_len, tok_id, get_tp(tok_id), get_sm, get_tp);
  }
};

struct MixerEngine {
  FastSparseTrie trie;
  const uint8_t* raw_ptr = nullptr;
  uint64_t raw_len = 0;
  std::vector<std::unique_ptr<StreamWorker>> workers;
};

}  // namespace

extern "C" {

void* v8_create(
    const char* merges_path,
    const uint8_t* raw_ptr,
    uint64_t raw_len,
    int n_streams,
    const uint32_t* stream_byte_starts,
    int max_order,
    int arena_mb_per_stream,
    int match_log2) {
  auto* eng = new MixerEngine();
  if (!eng->trie.load_merges_file(merges_path)) {
    delete eng;
    return nullptr;
  }
  eng->raw_ptr = raw_ptr;
  eng->raw_len = raw_len;
  eng->workers.resize(n_streams);
  const size_t arena_b = size_t(arena_mb_per_stream) << 20;
  const size_t match_b = 1ULL << std::clamp(match_log2, 14, 23);
  const size_t n_nodes = eng->trie.base.nodes.size();
  const size_t v_sz = size_t(eng->trie.base.vocab_size);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int s = 0; s < n_streams; ++s) {
    eng->workers[s] = std::make_unique<StreamWorker>();
    eng->workers[s]->init(v_sz, n_nodes, arena_b, max_order, match_b, stream_byte_starts[s]);
  }
  return eng;
}

void v8_destroy(void* handle) {
  delete static_cast<MixerEngine*>(handle);
}

void v8_warmup_bytes(void* handle, const uint32_t* from_b, const uint32_t* to_b) {
  auto* eng = static_cast<MixerEngine*>(handle);
  const int ns = int(eng->workers.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int s = 0; s < ns; ++s) {
    auto& w = *eng->workers[s];
    for (uint32_t i = from_b[s]; i < to_b[s] && i < eng->raw_len; ++i) {
      uint8_t y = eng->raw_ptr[i];
      float pp = w.hpyp.predict(y, false);
      uint8_t mp = 0; float ph = 0.0f; int ml = 0;
      uint64_t h6 = 0, h12 = 0, h24 = 0;
      w.matcher.query(eng->raw_ptr, i, mp, ph, ml, h6, h12, h24);
      (void)w.matcher.blend_and_update(y, pp, mp, ph, ml, i, h6, h12, h24);
      w.hpyp.update(eng->raw_ptr, i, y);
    }
    w.byte_pos = to_b[s];
    w.cached_ram_pos = ~0ULL;
  }
}

void v8_set_prev_toks(void* handle, const int32_t* prev_toks) {
  auto* eng = static_cast<MixerEngine*>(handle);
  for (size_t s = 0; s < eng->workers.size(); ++s) eng->workers[s]->prev_tok = prev_toks[s];
}

// Mode A: EXACT FULL-VOCAB BF16 (ZERO top-K tail tax!)
void v8_score_chunk_bf16_full(
    void* handle,
    int n_streams,
    int T,
    int V,
    const uint16_t* tok_ids,
    const uint16_t* p_bf16_all) {
  auto* eng = static_cast<MixerEngine*>(handle);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int s = 0; s < n_streams; ++s) {
    auto& w = *eng->workers[s];
    const size_t base_st = size_t(s) * size_t(T);
    for (int t = 0; t < T; ++t) {
      size_t idx = base_st + size_t(t);
      w.score_one_token_dense_bf16(
          eng->trie, eng->raw_ptr, eng->raw_len,
          int32_t(tok_ids[idx]), p_bf16_all + idx * size_t(V));
    }
  }
}

// Mode B: Sparse top-K + uniform tail
void v8_score_chunk(
    void* handle,
    int n_streams,
    int T,
    int K,
    const uint16_t* tok_ids,
    const uint16_t* top_ids,
    const float* top_p) {
  auto* eng = static_cast<MixerEngine*>(handle);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int s = 0; s < n_streams; ++s) {
    auto& w = *eng->workers[s];
    const size_t base_st = size_t(s) * size_t(T);
    for (int t = 0; t < T; ++t) {
      size_t idx = base_st + size_t(t);
      w.score_one_token_sparse(
          eng->trie, eng->raw_ptr, eng->raw_len,
          int32_t(tok_ids[idx]), top_ids + idx * size_t(K), top_p + idx * size_t(K), K);
    }
  }
}

void v8_get_stats(void* handle, double* out10) {
  auto* eng = static_cast<MixerEngine*>(handle);
  for (int i = 0; i < 10; ++i) out10[i] = 0.0;
  for (const auto& wp : eng->workers) {
    out10[0] += wp->bits_qnn_direct;
    out10[1] += wp->bits_qnn_trie;
    out10[2] += wp->bits_qnn_masked;
    out10[3] += wp->bits_byte_mix;
    out10[4] += wp->bits_ram_only;
    out10[5] = std::max(out10[5], wp->max_chain_err);
    out10[6] += double(wp->toks_scored);
    out10[7] += double(wp->bytes_scored);
    out10[8] += double(wp->roundtrip_errs);
    out10[9] += double(wp->forbid_hits);
  }
}

double v8_get_max_kraft_err(void* handle) {
  auto* eng = static_cast<MixerEngine*>(handle);
  double mx = 0.0;
  for (const auto& wp : eng->workers) mx = std::max(mx, wp->max_kraft_err);
  return mx;
}

int v8_build_tok_byte_offsets(const char* merges_path, const uint16_t* toks, uint64_t n_tok, uint32_t* out_offsets) {
  FastSparseTrie ft;
  if (!ft.load_merges_file(merges_path)) return 0;
  uint32_t pos = 0;
  for (uint64_t i = 0; i < n_tok; ++i) {
    out_offsets[i] = pos;
    pos += uint32_t(ft.base.tok_bytes[toks[i]].size());
  }
  out_offsets[n_tok] = pos;
  return 1;
}

}  // extern "C"
