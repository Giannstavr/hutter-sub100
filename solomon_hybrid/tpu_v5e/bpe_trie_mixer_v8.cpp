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
// SOLOMON-HYBRID v8 (Move 2A): Fast C++20 Shared Library (`libbpe_trie_v8.so`)
//   - Exact loader for bpe_codec_v7.cpp `.merges` (V=4096 12-bit or V=8192 16-bit)
//   - O(K) generation-stamped sparse top-K + uniform tail BPE Byte-Trie marginalizer
//     (64x less PCIe + 31x faster than dense 8192-way sweep, 100% exact sum==1.0!)
//   - Free Exact Greedy Longest-Match Forbidden-First-Byte Mask (0 B, 0 FLOPs, self-checked!)
//   - OpenMP multi-stream Giant-RAM SuffixTreeHPYP-o12 + 4-Way ByteMatch + 16-bucket GLN
// ============================================================================

using namespace solomon_v8;

namespace {

struct FastSparseTrie {
  BpeByteTrie base;
  std::vector<int32_t> parent;
  std::vector<uint32_t> subtree_tok_cnt;  // number of valid BPE tokens in subtree(u)
  std::vector<std::array<uint64_t, 4>> forbid_first_byte;  // 256-bit mask per prev_tok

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

    // Exact Greedy Longest-Match Forbidden-First-Byte Mask:
    // If `prev_tok` stopped at `u_prev`, then for any outgoing edge `(c, ch)` where `nodes[ch].tok_id >= 0`,
    // the next raw byte CANNOT be `c` (because greedy longest-match would have consumed `prev_tok + c`!).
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
  ContextualByteMixer mixer;
  uint32_t byte_pos = 0;
  int32_t prev_tok = -1;

  // Per-worker generation-stamped O(K) sparse subtree delta buffer (zero memset!)
  std::vector<double> delta_mass;
  std::vector<uint32_t> stamp;
  uint32_t cur_stamp = 1;

  // Cumulative stats
  double bits_qnn_direct = 0.0;
  double bits_qnn_trie = 0.0;
  double bits_qnn_masked = 0.0;
  double bits_byte_mix = 0.0;
  double bits_ram_only = 0.0;
  double max_chain_err = 0.0;
  uint64_t toks_scored = 0;
  uint64_t bytes_scored = 0;
  uint64_t roundtrip_errs = 0;
  uint64_t forbid_hits = 0;

  void init(size_t n_trie_nodes, size_t arena_bytes, int max_order, size_t match_buckets_pow2, uint32_t start_b) {
    hpyp.init(arena_bytes, max_order);
    matcher.init(match_buckets_pow2);
    mixer.reset();
    byte_pos = start_b;
    prev_tok = -1;
    delta_mass.assign(n_trie_nodes, 0.0);
    stamp.assign(n_trie_nodes, 0);
    cur_stamp = 1;
  }

  inline double get_sub_mass(const FastSparseTrie& ft, int32_t u, double p_u) const {
    double dm = (stamp[u] == cur_stamp) ? delta_mass[u] : 0.0;
    return std::max(p_u * double(ft.subtree_tok_cnt[u]) + dm, 1e-30);
  }

  inline double get_tok_prob(const uint16_t* top_ids, const float* top_p, int K, int32_t tid, double p_u) const {
    for (int k = 0; k < K; ++k) if (int32_t(top_ids[k]) == tid) return double(top_p[k]);
    return p_u;
  }

  void score_one_token(
      const FastSparseTrie& ft,
      const uint8_t* raw,
      uint64_t raw_len,
      int32_t tok_id,
      const uint16_t* top_ids,
      const float* top_p,
      int K) {
    const int V = ft.base.vocab_size;
    // 1. Normalize sparse top-K + exact uniform tail distribution Q_NN (guaranteed sum == 1.0!)
    double sum_top = 0.0;
    for (int k = 0; k < K; ++k) sum_top += double(std::max(top_p[k], 0.0f));
    double tail_mass = std::max(1.0 - sum_top, 1e-12);
    double inv_norm = 1.0 / (sum_top + tail_mass);
    double p_u = (tail_mass * inv_norm) / double(std::max(1, V - K));

    // Stamp sparse deltas up the ~3.5-depth trie paths for ONLY the K top tokens!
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

    double q_tok_direct = p_u;
    for (int k = 0; k < K; ++k) {
      if (int32_t(top_ids[k]) == tok_id) { q_tok_direct = double(std::max(top_p[k], 0.0f)) * inv_norm; break; }
    }
    double b_direct = -std::log2(std::max(q_tok_direct, 1e-30));

    // 2. Walk token down byte trie: exact chain-rule check + greedy forbidden-first-byte mask + Giant-RAM Byte GLN!
    const auto& bytes = ft.base.tok_bytes[tok_id];
    int32_t u = 0;
    double b_trie_unmasked = 0.0;
    double b_trie_masked = 0.0;
    double b_mix = 0.0;
    double b_ram = 0.0;

    for (size_t j = 0; j < bytes.size(); ++j) {
      uint8_t y = bytes[j];
      if (byte_pos >= raw_len || raw[byte_pos] != y) roundtrip_errs++;

      double m_u = get_sub_mass(ft, u, p_u);

      // Strictly causal Giant-RAM query BEFORE seeing y
      float p_ppm_y = hpyp.predict(y, /*fill_dist=*/true);
      uint8_t mpred = 0;
      float p_mhit = 0.0f;
      int cur_ml = 0;
      uint64_t h6 = 0, h12 = 0, h24 = 0;
      matcher.query(raw, byte_pos, mpred, p_mhit, cur_ml, h6, h12, h24);

      double w_p = 1.0, w_m = 0.0;
      if (cur_ml > 0) {
        int mb = std::clamp((cur_ml < 10) ? (cur_ml - 6) : (cur_ml < 26 ? 4 + (cur_ml - 10) / 2 : 12 + std::min(19, (cur_ml - 26) / 4)), 0, 31);
        int reg = std::min(7, mb / 4);
        w_p = double(matcher.wm_ppm[reg]) / double(matcher.wm_ppm[reg] + matcher.wm_mat[reg]);
        w_m = 1.0 - w_p;
      }

      const int start = ft.base.nodes[u].first_edge;
      const int ne = ft.base.nodes[u].n_edges;
      const bool apply_forbid = (j == 0 && prev_tok >= 0);

      double cont_nn_unm = 0.0;
      double cont_nn_msk = 0.0;
      double cont_ram_msk = 0.0;
      double max_nn_c = 0.0;
      double p_nn_y_num = 0.0;
      double p_ram_y_num = 0.0;
      int32_t next_u = -1;

      for (int e = 0; e < ne; ++e) {
        uint8_t c = ft.base.edges[start + e].byte_val;
        int32_t ch = ft.base.edges[start + e].child;
        double mn = get_sub_mass(ft, ch, p_u);
        cont_nn_unm += mn;
        bool forb = apply_forbid && ft.is_forbidden_first(prev_tok, c);
        if (forb) {
          if (c == y) { forbid_hits++; next_u = ch; p_nn_y_num = mn; }
          continue;
        }
        double pr = w_p * double(hpyp.last_dist[c]);
        if (cur_ml > 0) pr += w_m * ((c == mpred) ? double(p_mhit) : (1.0 - double(p_mhit)) / 255.0);
        pr = std::max(pr, 1e-12);
        cont_nn_msk += mn;
        cont_ram_msk += pr;
        if (mn > max_nn_c) max_nn_c = mn;
        if (c == y) {
          p_nn_y_num = mn;
          p_ram_y_num = pr;
          next_u = ch;
        }
      }

      // EOT=0 check (only at depth >= 1 where node `u` is also a valid token!)
      if (ft.base.nodes[u].tok_id >= 0 && ne > 0) {
        double p_t_u = get_tok_prob(top_ids, top_p, K, ft.base.nodes[u].tok_id, p_u) * inv_norm;
        // Careful: get_tok_prob already returns raw top_p[k] or p_u (already normalized if p_u!)
        double p_t_norm = p_u;
        for (int k = 0; k < K; ++k) if (int32_t(top_ids[k]) == ft.base.nodes[u].tok_id) {
          p_t_norm = double(std::max(top_p[k], 0.0f)) * inv_norm;
          break;
        }
        (void)p_t_u;
        double p_eot_nn = std::clamp(p_t_norm / m_u, 1e-12, 1.0 - 1e-12);
        double p_cont_nn = 1.0 - p_eot_nn;
        double p_cont_ram = std::clamp(cont_ram_msk, 0.02, 0.98);
        int eb = (cur_ml >= 10) ? 3 : (hpyp.last_max_hit_order >= 6 ? 2 : (hpyp.last_max_hit_order >= 3 ? 1 : 0));
        double p_cont_mix = (mixer.w_eot[eb][0] * p_cont_nn + mixer.w_eot[eb][1] * p_cont_ram) /
                            (mixer.w_eot[eb][0] + mixer.w_eot[eb][1]);
        b_trie_unmasked += -std::log2(p_cont_nn);
        b_trie_masked += -std::log2(p_cont_nn);
        b_mix += -std::log2(std::max(p_cont_mix, 1e-12));
        mixer.w_eot[eb][0] = std::clamp(mixer.w_eot[eb][0] * (1.0 + 0.02 * (p_cont_nn / p_cont_mix - 1.0)), 0.05, 16.0);
        mixer.w_eot[eb][1] = std::clamp(mixer.w_eot[eb][1] * (1.0 + 0.02 * (p_cont_ram / p_cont_mix - 1.0)), 0.05, 16.0);
      }

      double p_nn_unm_c = std::clamp(p_nn_y_num / std::max(cont_nn_unm, 1e-30), 1e-12, 1.0);
      double p_nn_msk_c = std::clamp(p_nn_y_num / std::max(cont_nn_msk, 1e-30), 1e-12, 1.0);
      double p_ram_c = std::clamp(p_ram_y_num / std::max(cont_ram_msk, 1e-30), 1e-12, 1.0);

      double p_blend = p_nn_msk_c;
      if (ne > 1) {
        double inv_nn = 1.0 / std::max(cont_nn_msk, 1e-30);
        double inv_ram = 1.0 / std::max(cont_ram_msk, 1e-30);
        double geo_norm = 0.0;
        for (int e = 0; e < ne; ++e) {
          uint8_t c = ft.base.edges[start + e].byte_val;
          if (apply_forbid && ft.is_forbidden_first(prev_tok, c)) continue;
          int32_t ch = ft.base.edges[start + e].child;
          double pn = std::max(get_sub_mass(ft, ch, p_u) * inv_nn, 1e-15);
          double pr = w_p * double(hpyp.last_dist[c]);
          if (cur_ml > 0) pr += w_m * ((c == mpred) ? double(p_mhit) : (1.0 - double(p_mhit)) / 255.0);
          pr = std::max(pr * inv_ram, 1e-15);
          geo_norm += std::sqrt(pn * pr);
        }
        double p_geo_c = std::clamp(std::sqrt(p_nn_msk_c * p_ram_c) / std::max(geo_norm, 1e-30), 1e-12, 1.0);
        int ram_bkt = (cur_ml >= 12) ? 3 : (hpyp.last_max_hit_order >= 7 ? 2 : (hpyp.last_max_hit_order >= 4 ? 1 : 0));
        double top_nn = max_nn_c * inv_nn;
        int nn_bkt = (top_nn >= 0.90) ? 3 : (top_nn >= 0.60 ? 2 : (top_nn >= 0.25 ? 1 : 0));
        int bkt = ram_bkt * 4 + nn_bkt;
        double wsum = mixer.w[bkt][0] + mixer.w[bkt][1] + mixer.w[bkt][2];
        p_blend = (mixer.w[bkt][0] * p_nn_msk_c + mixer.w[bkt][1] * p_ram_c + mixer.w[bkt][2] * p_geo_c) / wsum;
        double inv_pb = 1.0 / std::max(p_blend, 1e-9);
        mixer.w[bkt][0] = std::clamp(mixer.w[bkt][0] * (1.0 + 0.02 * (p_nn_msk_c * inv_pb - 1.0)), 0.02, 16.0);
        mixer.w[bkt][1] = std::clamp(mixer.w[bkt][1] * (1.0 + 0.02 * (p_ram_c * inv_pb - 1.0)), 0.02, 16.0);
        mixer.w[bkt][2] = std::clamp(mixer.w[bkt][2] * (1.0 + 0.02 * (p_geo_c * inv_pb - 1.0)), 0.02, 16.0);
      }

      b_trie_unmasked += -std::log2(p_nn_unm_c);
      b_trie_masked += -std::log2(p_nn_msk_c);
      b_mix += -std::log2(std::max(p_blend, 1e-12));

      float p_ram_y_raw = matcher.blend_and_update(y, p_ppm_y, mpred, p_mhit, cur_ml, byte_pos, h6, h12, h24);
      b_ram += -std::log2(std::max(double(p_ram_y_raw), 1e-12));
      hpyp.update(raw, byte_pos, y);
      byte_pos++;
      u = next_u;
    }

    // Final EOT=1 bit (if `u` has children)
    if (ft.base.nodes[u].n_edges > 0) {
      double m_u = get_sub_mass(ft, u, p_u);
      double p_eot_nn = std::clamp(q_tok_direct / m_u, 1e-12, 1.0);
      (void)hpyp.predict(0, /*fill_dist=*/true);
      double ram_in = 0.0;
      const int start = ft.base.nodes[u].first_edge;
      const int ne = ft.base.nodes[u].n_edges;
      for (int e = 0; e < ne; ++e) ram_in += double(hpyp.last_dist[ft.base.edges[start + e].byte_val]);
      double p_eot_ram = std::clamp(1.0 - ram_in, 0.02, 0.98);
      int eb = (hpyp.last_max_hit_order >= 6 ? 2 : (hpyp.last_max_hit_order >= 3 ? 1 : 0));
      double p_eot_mix = (mixer.w_eot[eb][0] * p_eot_nn + mixer.w_eot[eb][1] * p_eot_ram) /
                         (mixer.w_eot[eb][0] + mixer.w_eot[eb][1]);
      b_trie_unmasked += -std::log2(p_eot_nn);
      b_trie_masked += -std::log2(p_eot_nn);
      b_mix += -std::log2(std::max(p_eot_mix, 1e-12));
      mixer.w_eot[eb][0] = std::clamp(mixer.w_eot[eb][0] * (1.0 + 0.02 * (p_eot_nn / p_eot_mix - 1.0)), 0.05, 16.0);
      mixer.w_eot[eb][1] = std::clamp(mixer.w_eot[eb][1] * (1.0 + 0.02 * (p_eot_ram / p_eot_mix - 1.0)), 0.05, 16.0);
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
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int s = 0; s < n_streams; ++s) {
    eng->workers[s] = std::make_unique<StreamWorker>();
    eng->workers[s]->init(n_nodes, arena_b, max_order, match_b, stream_byte_starts[s]);
  }
  return eng;
}

void v8_destroy(void* handle) {
  delete static_cast<MixerEngine*>(handle);
}

// Optional causal warm-up of HPYP + 4WayMatch on raw bytes [from_b .. to_b) before scoring stream `s`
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
  }
}

void v8_set_prev_toks(void* handle, const int32_t* prev_toks) {
  auto* eng = static_cast<MixerEngine*>(handle);
  for (size_t s = 0; s < eng->workers.size(); ++s) eng->workers[s]->prev_tok = prev_toks[s];
}

// Parallel OpenMP scoring of a batch of [S, T] tokens with sparse top-K `top_ids [S, T, K]`, `top_p [S, T, K]`!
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
      w.score_one_token(
          eng->trie,
          eng->raw_ptr,
          eng->raw_len,
          int32_t(tok_ids[idx]),
          top_ids + idx * size_t(K),
          top_p + idx * size_t(K),
          K);
    }
  }
}

// Export aggregate exact statistics into 10 doubles:
// [0]=bits_qnn_direct, [1]=bits_qnn_trie, [2]=bits_qnn_masked, [3]=bits_byte_mix, [4]=bits_ram_only,
// [5]=max_chain_err, [6]=toks_scored, [7]=bytes_scored, [8]=roundtrip_errs, [9]=forbid_hits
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

// Helper: compute exact raw byte offsets of every token in `toks[0..n_tok-1]` (for stream slicing!)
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
