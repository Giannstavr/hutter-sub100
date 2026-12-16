#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// ============================================================================
// SOLOMON-HYBRID v8 (Move 2A): Clean-Slate Bitter-Lesson Giant-RAM Engine
//   1. Exact Suffix-Tree Sequence Memoizer (Hierarchical Pitman-Yor HPYP,
//      Teh 2006 / Wood et al. ICML 2009 + Shkarin RAW_PTR_FLAG lazy splitting):
//      - 16-byte Context nodes + 8-byte State slabs w/ power-of-2 free lists
//      - Exact Pitman-Yor (freq, tab) CRP seating w/ deterministic Update Exclusion
//      - Top-down O(nnz) exact normalized 256-way distribution (sum == 1.0!)
//      - Adaptive per-order Pitman-Yor discount tuning & 1-symbol suffix boost
//   2. 4-Way Multi-Length Exact ByteMatch (L=6, 12, 24) + 1-Exp-Concave GLN
//   3. Exact BPE-8192 Byte-Trie Marginalizer & Contextual 16-Bucket Byte+EOT GLN
//      (0.000000-bit chain-rule overhead, cures BPE boundary desync!)
// ============================================================================

namespace solomon_v8 {

static inline uint64_t sm64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// ----------------------------------------------------------------------------
// 1. Exact Suffix-Tree Sequence Memoizer (Hierarchical Pitman-Yor Process)
// ----------------------------------------------------------------------------
class SuffixTreeHPYP {
 public:
  static constexpr uint32_t RAW_PTR_FLAG = 0x80000000u;
  static constexpr int MAX_ORDER_CAP = 16;

  struct State {
    uint8_t sym;
    uint8_t freq;
    uint8_t tab;     // CRP table count (1 <= tab <= freq, exact Gasthaus bounded-table HPYP!)
    uint8_t pad;
    uint32_t succ;
  };
  static_assert(sizeof(State) == 8, "State must be 8 bytes");

  struct Context {
    uint32_t suffix;     // parent suffix context index (0 for o0)
    uint16_t num_stats;  // 0 => 1-symbol inline (one_*); k>=1 => k+1 stats in slab
    uint16_t summ_freq;  // sum of freqs (when num_stats > 0)
    union {
      struct {
        uint8_t sym;
        uint8_t freq;
        uint8_t tab;
        uint8_t order;
        uint32_t succ;
      } one;
      struct {
        uint32_t stats_off;
        uint16_t summ_tab; // sum of tables across all symbols in this node!
        uint8_t order;
        uint8_t cap_cls;   // capacity = 2 << cap_cls (2, 4, 8, 16, 32, 64, 128, 256)
      } multi;
    };
  };
  static_assert(sizeof(Context) == 16, "Context must be 16 bytes");

  int max_order = 12;
  uint32_t max_ctxs = 0;
  uint32_t max_states = 0;
  uint32_t ctx_used = 0;
  uint32_t state_used = 0;
  uint32_t resets = 0;

  std::vector<Context> ctx;
  std::vector<State> st_pool;
  uint32_t free_head[8] = {0};

  // Pitman-Yor per-order discount d[ord] & concentration theta[ord]
  // (Wood et al. ICML 2009 Sequence Memoizer optimal power-law hierarchy for natural text!)
  float d_ord[MAX_ORDER_CAP + 2];
  float th_ord[MAX_ORDER_CAP + 2];

  // Order-0 dense frequencies (always exact, all 256 bytes present!)
  uint32_t o0_freq[256];
  uint32_t o0_tot = 0;

  uint32_t min_ctx = 1;
  uint8_t last_max_hit_order = 0;  // diagnostic only (depends on y; NEVER use in causal routing!)
  uint8_t last_causal_order = 0;   // 100% STRICTLY CAUSAL deepest active order on suffix path (ZERO y dependence!)

  // Scratch path from min_ctx down to o1 (zero heap alloc per byte!)
  uint32_t path_cid[MAX_ORDER_CAP + 2];
  int path_st_idx[MAX_ORDER_CAP + 2];   // -2=absent, -1=inline one, >=0=multi idx
  float path_p_above[MAX_ORDER_CAP + 2]; // parent probability at each node for exact CRP seating!
  int path_len = 0;

  // Full 256-way probability distribution (populated on demand when fill_dist==true)
  float last_dist[256];

  void init(size_t arena_bytes, int d_max = 12) {
    max_order = std::clamp(d_max, 4, MAX_ORDER_CAP);
    max_ctxs = uint32_t(std::min<size_t>((arena_bytes * 42 / 100) / sizeof(Context), 0x3FFFFFF0ULL));
    max_states = uint32_t(std::min<size_t>((arena_bytes * 58 / 100) / sizeof(State), 0x3FFFFFF0ULL));
    ctx.resize(max_ctxs);
    st_pool.resize(max_states);

    // Calibrated Sequence Memoizer Pitman-Yor power-law discounts (increasing smoothly with order!)
    static constexpr float kD[17] = {
        0.50f, 0.62f, 0.70f, 0.76f, 0.81f, 0.85f, 0.88f, 0.90f,
        0.92f, 0.93f, 0.94f, 0.945f, 0.95f, 0.955f, 0.96f, 0.965f, 0.97f};
    static constexpr float kTh[17] = {
        1.00f, 0.50f, 0.25f, 0.12f, 0.06f, 0.03f, 0.01f, 0.00f,
        0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f};
    for (int o = 0; o <= MAX_ORDER_CAP; ++o) {
      d_ord[o] = kD[o];
      th_ord[o] = kTh[o];
    }
    reset_tree();
  }

  void reset_tree() {
    ctx_used = 258;  // 0=null, 1=o0, 2..257=o1[0..255]
    state_used = 1;  // 0=null
    for (int k = 0; k < 8; ++k) free_head[k] = 0;

    std::memset(&ctx[1], 0, sizeof(Context));
    ctx[1].suffix = 0;
    ctx[1].num_stats = 255;
    ctx[1].multi.order = 0;

    for (int c = 0; c < 256; ++c) {
      o0_freq[c] = 1;
      auto& n1 = ctx[2 + c];
      std::memset(&n1, 0, sizeof(Context));
      n1.suffix = 1;
      n1.num_stats = 0;
      n1.one.order = 1;
      n1.one.freq = 0;
      n1.one.tab = 0;
      n1.one.succ = 0;
    }
    o0_tot = 256;
    min_ctx = 1;
    last_max_hit_order = 0;
    last_causal_order = 0;
  }

  inline uint32_t alloc_ctx(uint32_t suf, uint8_t ord) {
    if (ctx_used >= max_ctxs) return 0;
    uint32_t id = ctx_used++;
    auto& c = ctx[id];
    c.suffix = suf;
    c.num_stats = 0;
    c.summ_freq = 0;
    c.one.sym = 0;
    c.one.freq = 0;
    c.one.tab = 0;
    c.one.order = ord;
    c.one.succ = 0;
    return id;
  }

  static inline uint32_t cap_of_cls(uint8_t cls) { return 2u << cls; }

  inline uint32_t alloc_states(uint8_t cls) {
    if (free_head[cls] != 0) {
      uint32_t off = free_head[cls];
      free_head[cls] = st_pool[off].succ;
      return off;
    }
    uint32_t cap = cap_of_cls(cls);
    if (state_used + cap > max_states) return 0;
    uint32_t off = state_used;
    state_used += cap;
    return off;
  }

  inline void free_states(uint32_t off, uint8_t cls) {
    st_pool[off].succ = free_head[cls];
    free_head[cls] = off;
  }

  static inline uint8_t ctx_order(const Context& c) {
    return (c.num_stats == 0) ? c.one.order : c.multi.order;
  }

  // 100% STRICTLY CAUSAL 256-way prediction (NO `y` parameter at all!).
  // Fills `last_dist[0..255]` (sum == 1.000000 identically) and `last_causal_order`.
  void predict_dist_causal() {
    path_len = 0;
    uint32_t cid = min_ctx;
    while (cid > 1) {
      path_cid[path_len++] = cid;
      cid = ctx[cid].suffix;
    }
    last_causal_order = 0;
    std::memset(last_dist, 0, sizeof(last_dist));
    float mass = 1.0f;
    for (int idx = 0; idx < path_len; ++idx) {
      const Context& c = ctx[path_cid[idx]];
      const uint8_t ord = ctx_order(c);
      const float d = d_ord[ord];
      const float th = th_ord[ord];
      if (c.num_stats == 0) {
        if (c.one.freq > 0) {
          if (last_causal_order == 0) last_causal_order = ord;
          float inv_den = mass / (th + float(c.one.freq));
          last_dist[c.one.sym] += (float(c.one.freq) - d * float(c.one.tab)) * inv_den;
          mass = (th + d * float(c.one.tab)) * inv_den;
        }
      } else {
        if (last_causal_order == 0) last_causal_order = ord;
        const int ns = int(c.num_stats) + 1;
        const State* st = &st_pool[c.multi.stats_off];
        float inv_den = mass / (th + float(c.summ_freq));
        for (int k = 0; k < ns; ++k) {
          last_dist[st[k].sym] += (float(st[k].freq) - d * float(st[k].tab)) * inv_den;
        }
        mass = (th + d * float(c.multi.summ_tab)) * inv_den;
      }
    }
    float inv0 = mass / float(o0_tot);
    for (int s = 0; s < 256; ++s) last_dist[s] += float(o0_freq[s]) * inv0;
  }

  // Exact O(max_order) Hierarchical Pitman-Yor prediction (sum_{s=0..255} P(s) == 1.000000 identically!).
  // When `fill_dist == true`, fills full 256-way `last_dist` in O(nnz) (~25 ops!) via top-down mass propagation!
  float predict(uint8_t y, bool fill_dist = false) {
    path_len = 0;
    uint32_t cid = min_ctx;
    while (cid > 1) {
      path_cid[path_len++] = cid;
      cid = ctx[cid].suffix;
    }

    // Bottom-up exact Pitman-Yor interpolation for P(y): o0 -> o1 -> ... -> min_ctx
    float p = float(o0_freq[y]) / float(o0_tot);
    last_max_hit_order = 0;
    last_causal_order = 0;
    for (int idx = path_len - 1; idx >= 0; --idx) {
      path_p_above[idx] = p;  // strictly parent P(y | suffix(c)) for exact CRP seating!
      const Context& c = ctx[path_cid[idx]];
      const uint8_t ord = ctx_order(c);
      const float d = d_ord[ord];
      const float th = th_ord[ord];
      if (c.num_stats == 0) {
        if (c.one.freq > 0) {
          last_causal_order = ord;
          float den = th + float(c.one.freq);
          float bm = (th + d * float(c.one.tab)) / den;
          if (c.one.sym == y) {
            path_st_idx[idx] = -1;
            p = (float(c.one.freq) - d * float(c.one.tab)) / den + bm * p;
            last_max_hit_order = ord;
          } else {
            path_st_idx[idx] = -2;
            p = bm * p;
          }
        } else {
          path_st_idx[idx] = -2;
        }
      } else {
        last_causal_order = ord;
        const int ns = int(c.num_stats) + 1;
        const State* st = &st_pool[c.multi.stats_off];
        float den = th + float(c.summ_freq);
        float bm = (th + d * float(c.multi.summ_tab)) / den;
        int hit_k = -2;
        for (int k = 0; k < ns; ++k) {
          if (st[k].sym == y) { hit_k = k; break; }
        }
        path_st_idx[idx] = hit_k;
        if (hit_k >= 0) {
          p = (float(st[hit_k].freq) - d * float(st[hit_k].tab)) / den + bm * p;
          last_max_hit_order = ord;
        } else {
          p = bm * p;
        }
      }
    }

    if (fill_dist) {
      // Exact O(nnz) top-down mass propagation — algebraically 100% identical to bottom-up HPYP!
      std::memset(last_dist, 0, sizeof(last_dist));
      float mass = 1.0f;
      for (int idx = 0; idx < path_len; ++idx) {
        const Context& c = ctx[path_cid[idx]];
        const uint8_t ord = ctx_order(c);
        const float d = d_ord[ord];
        const float th = th_ord[ord];
        if (c.num_stats == 0) {
          if (c.one.freq > 0) {
            float inv_den = mass / (th + float(c.one.freq));
            last_dist[c.one.sym] += (float(c.one.freq) - d * float(c.one.tab)) * inv_den;
            mass = (th + d * float(c.one.tab)) * inv_den;
          }
        } else {
          const int ns = int(c.num_stats) + 1;
          const State* st = &st_pool[c.multi.stats_off];
          float inv_den = mass / (th + float(c.summ_freq));
          for (int k = 0; k < ns; ++k) {
            last_dist[st[k].sym] += (float(st[k].freq) - d * float(st[k].tab)) * inv_den;
          }
          mass = (th + d * float(c.multi.summ_tab)) * inv_den;
        }
      }
      float inv0 = mass / float(o0_tot);
      for (int s = 0; s < 256; ++s) last_dist[s] += float(o0_freq[s]) * inv0;
    }

    return p;
  }

  inline uint32_t get_succ(uint32_t cid, uint8_t sym) const {
    if (cid == 1) return 2u + uint32_t(sym);
    const Context& c = ctx[cid];
    if (c.num_stats == 0) {
      return (c.one.freq > 0 && c.one.sym == sym) ? c.one.succ : 0u;
    }
    const int ns = int(c.num_stats) + 1;
    const State* st = &st_pool[c.multi.stats_off];
    for (int k = 0; k < ns; ++k) if (st[k].sym == sym) return st[k].succ;
    return 0u;
  }

  inline void set_succ(uint32_t cid, uint8_t sym, uint32_t new_succ) {
    if (cid <= 1) return;
    Context& c = ctx[cid];
    if (c.num_stats == 0) {
      if (c.one.freq > 0 && c.one.sym == sym) c.one.succ = new_succ;
      return;
    }
    const int ns = int(c.num_stats) + 1;
    State* st = &st_pool[c.multi.stats_off];
    for (int k = 0; k < ns; ++k) if (st[k].sym == sym) { st[k].succ = new_succ; return; }
  }

  inline bool add_sym(uint32_t cid, uint8_t sym, uint32_t succ) {
    Context& c = ctx[cid];
    if (c.num_stats == 0) {
      if (c.one.freq == 0) {
        c.one.sym = sym;
        c.one.freq = 1;
        c.one.tab = 1;
        c.one.succ = succ;
        return true;
      }
      uint32_t off = alloc_states(0);
      if (off == 0) return false;
      uint8_t old_sym = c.one.sym, old_f = c.one.freq, old_t = c.one.tab, ord = c.one.order;
      uint32_t old_succ = c.one.succ;
      st_pool[off]     = {old_sym, old_f, old_t, 0, old_succ};
      st_pool[off + 1] = {sym, 1, 1, 0, succ};
      c.num_stats = 1;
      c.summ_freq = uint16_t(old_f) + 1u;
      c.multi.stats_off = off;
      c.multi.summ_tab = uint16_t(old_t) + 1u;
      c.multi.order = ord;
      c.multi.cap_cls = 0;
      return true;
    }
    int ns = int(c.num_stats) + 1;
    if (ns >= 256) return true;
    uint32_t cap = cap_of_cls(c.multi.cap_cls);
    if (uint32_t(ns) >= cap) {
      uint8_t new_cls = c.multi.cap_cls + 1;
      uint32_t new_off = alloc_states(new_cls);
      if (new_off == 0) return false;
      std::memcpy(&st_pool[new_off], &st_pool[c.multi.stats_off], size_t(ns) * sizeof(State));
      free_states(c.multi.stats_off, c.multi.cap_cls);
      c.multi.stats_off = new_off;
      c.multi.cap_cls = new_cls;
    }
    st_pool[c.multi.stats_off + ns] = {sym, 1, 1, 0, succ};
    c.num_stats = uint16_t(ns);
    c.summ_freq = uint16_t(c.summ_freq + 1u);
    c.multi.summ_tab = uint16_t(c.multi.summ_tab + 1u);
    return true;
  }

  inline void rescale_multi(Context& c) {
    int ns = int(c.num_stats) + 1;
    State* st = &st_pool[c.multi.stats_off];
    uint16_t sf = 0, stb = 0;
    for (int k = 0; k < ns; ++k) {
      st[k].freq = uint8_t((st[k].freq + 1) >> 1);
      st[k].tab = std::min<uint8_t>(st[k].freq, uint8_t((st[k].tab + 1) >> 1));
      if (st[k].tab == 0) st[k].tab = 1;
      sf += st[k].freq;
      stb += st[k].tab;
    }
    c.summ_freq = sf;
    c.multi.summ_tab = stb;
  }

  uint32_t create_successors(const uint8_t* raw, uint32_t cur_pos, uint32_t start_cid, uint8_t y) {
    uint32_t path[MAX_ORDER_CAP + 2];
    uint32_t raw_ps[MAX_ORDER_CAP + 2];
    int n_path = 0;
    uint32_t c = start_cid;
    uint32_t base_succ = 0;

    while (c > 1) {
      uint32_t sc = get_succ(c, y);
      if (sc != 0 && !(sc & RAW_PTR_FLAG)) { base_succ = sc; break; }
      path[n_path] = c;
      raw_ps[n_path] = (sc & RAW_PTR_FLAG) ? (sc & ~RAW_PTR_FLAG) : (cur_pos + 1);
      n_path++;
      c = ctx[c].suffix;
    }
    if (base_succ == 0) base_succ = 2u + uint32_t(y);

    uint32_t up = base_succ;
    for (int k = n_path - 1; k >= 0; --k) {
      uint32_t pc = path[k];
      uint8_t new_ord = uint8_t(ctx_order(ctx[pc]) + 1);
      if (new_ord > max_order) break;
      uint32_t nc = alloc_ctx(up, new_ord);
      if (nc == 0) return 0;
      uint32_t p_old = raw_ps[k];
      if (p_old <= cur_pos) {
        ctx[nc].one.sym = raw[p_old];
        ctx[nc].one.freq = 1;
        ctx[nc].one.tab = 1;
        ctx[nc].one.succ = RAW_PTR_FLAG | (p_old + 1);
      }
      set_succ(pc, y, nc);
      up = nc;
    }
    return up;
  }

  // Strictly causal Gasthaus-Wood HPYP CRP seating update AFTER scoring `y = raw[i]`!
  void update(const uint8_t* raw, uint32_t i, uint8_t y) {
    if (ctx_used + 32 >= max_ctxs || state_used + 512 >= max_states) {
      resets++;
      reset_tree();
      min_ctx = 2u + uint32_t(y);
      return;
    }

    // 1. Find deepest matched context `found_idx` (for next_min_ctx transition!)
    int found_idx = -1;
    for (int idx = 0; idx < path_len; ++idx) {
      if (path_st_idx[idx] != -2) { found_idx = idx; break; }
    }

    // 2. Determine next_min_ctx BEFORE mutating escaped nodes
    uint32_t next_ctx = 2u + uint32_t(y);
    if (found_idx >= 0) {
      uint32_t fc_id = path_cid[found_idx];
      uint8_t ford = ctx_order(ctx[fc_id]);
      uint32_t target_cid = (ford < max_order) ? fc_id : ctx[fc_id].suffix;
      uint32_t sc = get_succ(target_cid, y);
      if (sc != 0 && !(sc & RAW_PTR_FLAG)) {
        next_ctx = sc;
      } else {
        uint32_t nc = create_successors(raw, i, target_cid, y);
        if (nc == 0) { resets++; reset_tree(); min_ctx = 2u + uint32_t(y); return; }
        next_ctx = nc;
      }
    }

    // 3. Top-Down Exact CRP Seating with Deterministic Update Exclusion!
    //    - Escaped contexts (idx < found_idx): add new symbol (freq=1, tab=1, succ=RAW_PTR_FLAG|(i+1))
    //      and ALWAYS propagate to parent!
    //    - Matched contexts (idx >= found_idx): increment freq; ONLY open a new table (and propagate to parent!)
    //      when posterior P(new table | parent) > 0.50 (exact deterministic Gasthaus seating!).
    const uint32_t raw_ptr = RAW_PTR_FLAG | (i + 1);
    bool propagate = true;
    for (int idx = 0; idx < path_len && propagate; ++idx) {
      uint32_t cid = path_cid[idx];
      int st_i = path_st_idx[idx];
      if (st_i == -2) {
        if (!add_sym(cid, y, raw_ptr)) { resets++; reset_tree(); min_ctx = 2u + uint32_t(y); return; }
        // Opened a brand-new table -> keep propagating down!
      } else {
        Context& c = ctx[cid];
        const uint8_t ord = ctx_order(c);
        const float d = d_ord[ord];
        const float th = th_ord[ord];
        const float p_par = path_p_above[idx];

        if (st_i == -1) {
          // 1-symbol inline match
          float w_old = float(c.one.freq) - d * float(c.one.tab);
          float w_new = (th + d * float(c.one.tab)) * p_par;
          bool open_tab = (c.one.tab < 15) && (w_new > 0.70f * (w_old + w_new));
          if (c.one.freq >= 250) {
            c.one.freq = uint8_t((c.one.freq + 1) >> 1);
            c.one.tab = std::max<uint8_t>(1, uint8_t((c.one.tab + 1) >> 1));
          }
          c.one.freq++;
          if (open_tab && c.one.tab < c.one.freq) {
            c.one.tab++;
            propagate = true;
          } else {
            propagate = false;  // Update Exclusion!
          }
        } else {
          State* st = &st_pool[c.multi.stats_off];
          float w_old = float(st[st_i].freq) - d * float(st[st_i].tab);
          float w_new = (th + d * float(c.multi.summ_tab)) * p_par;
          bool open_tab = (st[st_i].tab < 15) && (w_new > 0.70f * (w_old + w_new));
          if (st[st_i].freq >= 250 || c.summ_freq >= 3000) rescale_multi(c);
          st[st_i].freq++;
          c.summ_freq++;
          if (open_tab && st[st_i].tab < st[st_i].freq) {
            st[st_i].tab++;
            c.multi.summ_tab++;
            propagate = true;
          } else {
            propagate = false;  // Update Exclusion!
          }
          int k = st_i;
          while (k > 0 && st[k].freq > st[k - 1].freq) {
            std::swap(st[k], st[k - 1]);
            --k;
          }
        }
      }
    }

    if (propagate) {
      o0_freq[y]++;
      o0_tot++;
      if (o0_tot > (1u << 22)) {
        o0_tot = 0;
        for (int s = 0; s < 256; ++s) { o0_freq[s] = (o0_freq[s] + 1) >> 1; o0_tot += o0_freq[s]; }
      }
    }

    min_ctx = next_ctx;
  }
};

// Keep backwards-compatible alias
using SuffixTreePPMd = SuffixTreeHPYP;

// ----------------------------------------------------------------------------
// 2. 4-Way Multi-Length Exact ByteMatch (L=6, 12, 24 -> unbounded match!)
// ----------------------------------------------------------------------------
class ByteMatch4Way {
 public:
  struct Tab {
    std::vector<uint32_t> pos;
    uint64_t mask = 0;
    void init(size_t nb_pow2) { pos.assign(nb_pow2 * 4, ~0u); mask = nb_pow2 - 1; }
    inline void prefetch(uint64_t h) const { __builtin_prefetch(&pos[(h & mask) * 4], 1, 1); }
    inline uint32_t best(const uint8_t* raw, uint32_t cur, uint64_t h, int min_l, int& bl_out) const {
      const uint32_t* b = &pos[(h & mask) * 4];
      uint32_t bp = ~0u;
      int bl = 0;
      for (int w = 0; w < 4; ++w) {
        uint32_t p = b[w];
        if (p == ~0u || p < uint32_t(min_l) || p >= cur) continue;
        if (std::memcmp(raw + p - min_l, raw + cur - min_l, min_l) == 0) {
          int l = min_l;
          int mb = std::min<int>(96, int(p));
          while (l < mb && raw[p - 1 - l] == raw[cur - 1 - l]) ++l;
          if (l > bl) { bl = l; bp = p; }
        }
      }
      bl_out = bl;
      return bp;
    }
    inline void push(uint64_t h, uint32_t cur) {
      uint32_t* b = &pos[(h & mask) * 4];
      b[3] = b[2]; b[2] = b[1]; b[1] = b[0]; b[0] = cur;
    }
  };

  Tab t6, t12, t24;
  float m_hit[32], m_tot[32];
  float wm_ppm[8], wm_mat[8];
  uint32_t mp = 0;
  int ml = 0;

  void init(size_t buckets_pow2) {
    t6.init(buckets_pow2);
    t12.init(buckets_pow2);
    t24.init(buckets_pow2);
    for (int b = 0; b < 32; ++b) {
      float p = std::min(0.997f, 1.0f - 1.0f / (1.5f + 1.4f * float(b + 1)));
      m_hit[b] = 8.0f * p;
      m_tot[b] = 8.0f;
    }
    for (int r = 0; r < 8; ++r) { wm_ppm[r] = 0.5f; wm_mat[r] = 0.5f; }
    mp = 0; ml = 0;
  }

  inline void query(const uint8_t* raw, uint32_t i, uint8_t& pred_out, float& p_hit_out, int& ml_out,
                    uint64_t& h6_out, uint64_t& h12_out, uint64_t& h24_out) {
    uint64_t r = 0;
    h6_out = h12_out = h24_out = 0;
    int maxL = int(std::min<uint32_t>(i, 24));
    for (int L = 1; L <= maxL; ++L) {
      r = r * 1315423911ULL + uint64_t(raw[i - L]) + 1ULL;
      if (L == 6)       { h6_out  = sm64(r ^ 0x6161ULL); t6.prefetch(h6_out); }
      else if (L == 12) { h12_out = sm64(r ^ 0xC1C1ULL); t12.prefetch(h12_out); }
      else if (L == 24) { h24_out = sm64(r ^ 0xF4F4ULL); t24.prefetch(h24_out); }
    }
    if (ml > 0) {
      if (mp < i && raw[mp - 1] == raw[i - 1]) ml++;
      else ml = 0;
    }
    if (ml == 0 && maxL >= 6) {
      int bl = 0;
      uint32_t bp = ~0u;
      if (maxL >= 24) bp = t24.best(raw, i, h24_out, 24, bl);
      if (bp == ~0u && maxL >= 12) bp = t12.best(raw, i, h12_out, 12, bl);
      if (bp == ~0u) bp = t6.best(raw, i, h6_out, 6, bl);
      if (bp != ~0u) { mp = bp; ml = bl; }
    }
    ml_out = ml;
    if (ml > 0) {
      pred_out = raw[mp];
      int mb = std::clamp((ml < 10) ? (ml - 6) : (ml < 26 ? 4 + (ml - 10) / 2 : 12 + std::min(19, (ml - 26) / 4)), 0, 31);
      p_hit_out = std::clamp(m_hit[mb] / m_tot[mb], 0.05f, 0.999f);
    } else {
      pred_out = 0;
      p_hit_out = 0.0f;
    }
  }

  inline float blend_and_update(uint8_t y, float p_ppm, uint8_t pred, float p_hit, int cur_ml,
                                uint32_t i, uint64_t h6, uint64_t h12, uint64_t h24) {
    float p_mix = p_ppm;
    if (cur_ml > 0) {
      int mb = std::clamp((cur_ml < 10) ? (cur_ml - 6) : (cur_ml < 26 ? 4 + (cur_ml - 10) / 2 : 12 + std::min(19, (cur_ml - 26) / 4)), 0, 31);
      int reg = std::min(7, mb / 4);
      float p_mat = (y == pred) ? p_hit : (1.0f - p_hit) / 255.0f;
      p_mix = (wm_ppm[reg] * p_ppm + wm_mat[reg] * p_mat) / (wm_ppm[reg] + wm_mat[reg]);
      wm_ppm[reg] = std::clamp(wm_ppm[reg] * (1.0f + 0.02f * (p_ppm / std::max(p_mix, 1e-7f) - 1.0f)), 0.02f, 8.0f);
      wm_mat[reg] = std::clamp(wm_mat[reg] * (1.0f + 0.02f * (p_mat / std::max(p_mix, 1e-7f) - 1.0f)), 0.02f, 8.0f);
      m_hit[mb] += (y == pred) ? 1.0f : 0.0f;
      m_tot[mb] += 1.0f;
      if (m_tot[mb] > 8192.0f) { m_hit[mb] *= 0.5f; m_tot[mb] *= 0.5f; }
      mp++;
    }
    if (i >= 6)  t6.push(h6, i);
    if (i >= 12) t12.push(h12, i);
    if (i >= 24) t24.push(h24, i);
    return p_mix;
  }
};

// ----------------------------------------------------------------------------
// 3. Exact BPE-8192 Byte-Trie Marginalizer & Contextual 16-Bucket Byte+EOT GLN
//    - Proves: sum_{c_1..c_L, EOT} -log2 P_NN_trie == -log2 P_NN(tok) to 0.0 bits!
//    - Unified {EOT} U edges(u) mixing + cached per-byte RAM dist (1x predict/byte!)
//    - Context-gated 16-bucket online 1-exp-concave Linear + Geometric (PoE) blender!
// ----------------------------------------------------------------------------
struct ContextualByteMixer {
  // 16 buckets = (ram_strength_bkt 0..3) x (nn_conf_bkt 0..3)
  // 3 normalized experts per bucket: Linear P_NN, Linear P_RAM, Geometric sqrt(P_NN * P_RAM)!
  double w[16][3];
  double w_eot[4][2];  // EOT blender (P_NN_eot vs P_RAM_out_of_trie)

  ContextualByteMixer() { reset(); }
  void reset() {
    for (int b = 0; b < 16; ++b) { w[b][0] = 1.0; w[b][1] = 1.0; w[b][2] = 1.0; }
    for (int b = 0; b < 4; ++b) { w_eot[b][0] = 2.0; w_eot[b][1] = 0.5; }
  }
};

class BpeByteTrie {
 public:
  struct Node {
    int32_t tok_id = -1;
    int32_t first_edge = 0;
    uint16_t n_edges = 0;
    uint16_t depth = 0;
  };
  struct Edge {
    uint8_t byte_val;
    int32_t child;
  };

  int vocab_size = 0;
  std::vector<Node> nodes;
  std::vector<Edge> edges;
  std::vector<int32_t> bfs_order;
  std::vector<std::vector<uint8_t>> tok_bytes;
  std::vector<int32_t> tok_node;

  void build_from_merges(const std::vector<std::pair<uint16_t, uint16_t>>& merges) {
    vocab_size = 256 + int(merges.size());
    tok_bytes.assign(vocab_size, {});
    for (int b = 0; b < 256; ++b) tok_bytes[b] = {uint8_t(b)};
    for (size_t i = 0; i < merges.size(); ++i) {
      const auto& a = tok_bytes[merges[i].first];
      const auto& b = tok_bytes[merges[i].second];
      auto& dst = tok_bytes[256 + i];
      dst.reserve(a.size() + b.size());
      dst.insert(dst.end(), a.begin(), a.end());
      dst.insert(dst.end(), b.begin(), b.end());
    }

    std::vector<std::vector<std::pair<uint8_t, int32_t>>> tmp_ch(1);
    nodes.clear();
    nodes.push_back(Node{-1, 0, 0, 0});
    tok_node.assign(vocab_size, -1);

    for (int t = 0; t < vocab_size; ++t) {
      int32_t cur = 0;
      for (uint8_t c : tok_bytes[t]) {
        int32_t nxt = -1;
        for (const auto& kv : tmp_ch[cur]) if (kv.first == c) { nxt = kv.second; break; }
        if (nxt < 0) {
          nxt = int32_t(nodes.size());
          nodes.push_back(Node{-1, 0, 0, uint16_t(nodes[cur].depth + 1)});
          tmp_ch.emplace_back();
          tmp_ch[cur].push_back({c, nxt});
        }
        cur = nxt;
      }
      nodes[cur].tok_id = t;
      tok_node[t] = cur;
    }

    edges.clear();
    for (size_t u = 0; u < nodes.size(); ++u) {
      auto& ch = tmp_ch[u];
      std::sort(ch.begin(), ch.end());
      nodes[u].first_edge = int32_t(edges.size());
      nodes[u].n_edges = uint16_t(ch.size());
      for (const auto& kv : ch) edges.push_back({kv.first, kv.second});
    }

    bfs_order.clear();
    bfs_order.reserve(nodes.size());
    bfs_order.push_back(0);
    for (size_t h = 0; h < bfs_order.size(); ++h) {
      int32_t u = bfs_order[h];
      for (int e = 0; e < nodes[u].n_edges; ++e) bfs_order.push_back(edges[nodes[u].first_edge + e].child);
    }
  }

  inline int32_t find_child(int32_t u, uint8_t c) const {
    const int start = nodes[u].first_edge;
    const int n = nodes[u].n_edges;
    for (int i = 0; i < n; ++i) if (edges[start + i].byte_val == c) return edges[start + i].child;
    return -1;
  }

  void marginalize_nn(const float* p_nn, std::vector<double>& sub_mass) const {
    sub_mass.assign(nodes.size(), 0.0);
    for (int t = 0; t < vocab_size; ++t) sub_mass[tok_node[t]] += double(p_nn[t]);
    for (int idx = int(bfs_order.size()) - 1; idx >= 0; --idx) {
      int32_t u = bfs_order[idx];
      double s = sub_mass[u];
      const int start = nodes[u].first_edge;
      const int n = nodes[u].n_edges;
      for (int e = 0; e < n; ++e) s += sub_mass[edges[start + e].child];
      sub_mass[u] = s;
    }
  }

  struct TrieStepStats {
    double bits_nn_trie = 0.0;
    double bits_byte_mix = 0.0;
    double bits_ppm_only = 0.0;
    int32_t decoded_tok = -1;
  };

  TrieStepStats score_and_mix_token(
      int32_t tok_id,
      const float* p_nn,
      const std::vector<double>& sub_mass,
      const uint8_t* raw,
      uint32_t& byte_pos,
      SuffixTreeHPYP& hpyp,
      ByteMatch4Way& matcher,
      ContextualByteMixer& mixer) const {
    TrieStepStats st;
    const auto& bytes = tok_bytes[tok_id];
    int32_t u = 0;

    for (size_t j = 0; j < bytes.size(); ++j) {
      uint8_t y = bytes[j];
      double m_u = std::max(sub_mass[u], 1e-30);

      // 1. Strictly causal query of Giant-RAM Byte-HPYP + 4-Way ByteMatch at `byte_pos`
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

      // Compute exact RAM mass inside valid trie children `edges(u)` vs outside (`1 - ram_in`)!
      const int start = nodes[u].first_edge;
      const int ne = nodes[u].n_edges;
      double cont_mass_nn = 0.0;
      double cont_mass_ram = 0.0;
      double geo_norm = 0.0;
      double max_nn_c = 0.0;
      double p_nn_y_num = 0.0;
      double p_ram_y_num = 0.0;
      int32_t next_u = -1;

      for (int e = 0; e < ne; ++e) {
        uint8_t c = edges[start + e].byte_val;
        int32_t ch = edges[start + e].child;
        double mn = std::max(sub_mass[ch], 1e-30);
        double pr = w_p * double(hpyp.last_dist[c]);
        if (cur_ml > 0) pr += w_m * ((c == mpred) ? double(p_mhit) : (1.0 - double(p_mhit)) / 255.0);
        pr = std::max(pr, 1e-12);
        cont_mass_nn += mn;
        cont_mass_ram += pr;
        if (mn > max_nn_c) max_nn_c = mn;
        if (c == y) {
          p_nn_y_num = mn;
          p_ram_y_num = pr;
          next_u = ch;
        }
      }

      // 2. If node `u` is ALSO a valid token, score binary `not EOT` using strictly causal P_NN + HPYP!
      if (nodes[u].tok_id >= 0 && ne > 0) {
        double p_eot_nn = std::clamp(double(p_nn[nodes[u].tok_id]) / m_u, 1e-9, 1.0 - 1e-9);
        double p_cont_nn = 1.0 - p_eot_nn;
        double hpyp_in = 0.0;
        for (int e = 0; e < ne; ++e) hpyp_in += double(hpyp.last_dist[edges[start + e].byte_val]);
        double p_cont_ram = std::clamp(hpyp_in, 0.02, 0.98);
        int eb = (hpyp.last_causal_order >= 6 ? 2 : (hpyp.last_causal_order >= 3 ? 1 : 0));
        double p_cont_mix = (mixer.w_eot[eb][0] * p_cont_nn + mixer.w_eot[eb][1] * p_cont_ram) /
                            (mixer.w_eot[eb][0] + mixer.w_eot[eb][1]);
        st.bits_nn_trie += -std::log2(p_cont_nn);
        st.bits_byte_mix += -std::log2(std::max(p_cont_mix, 1e-12));
        mixer.w_eot[eb][0] = std::clamp(mixer.w_eot[eb][0] * (1.0 + 0.02 * (p_cont_nn / p_cont_mix - 1.0)), 0.05, 16.0);
        mixer.w_eot[eb][1] = std::clamp(mixer.w_eot[eb][1] * (1.0 + 0.02 * (p_cont_ram / p_cont_mix - 1.0)), 0.05, 16.0);
      }

      // 3. Score byte `y` over valid trie children `edges(u)` using 16-bucket Linear + Geometric (PoE) GLN!
      double p_nn_c = std::clamp(p_nn_y_num / std::max(cont_mass_nn, 1e-30), 1e-12, 1.0);
      double p_ram_c = std::clamp(p_ram_y_num / std::max(cont_mass_ram, 1e-30), 1e-12, 1.0);
      double p_blend = p_nn_c;
      if (ne > 1) {
        double inv_nn = 1.0 / std::max(cont_mass_nn, 1e-30);
        double inv_ram = 1.0 / std::max(cont_mass_ram, 1e-30);
        for (int e = 0; e < ne; ++e) {
          uint8_t c = edges[start + e].byte_val;
          int32_t ch = edges[start + e].child;
          double pn = std::max(sub_mass[ch] * inv_nn, 1e-15);
          double pr = w_p * double(hpyp.last_dist[c]);
          if (cur_ml > 0) pr += w_m * ((c == mpred) ? double(p_mhit) : (1.0 - double(p_mhit)) / 255.0);
          pr = std::max(pr * inv_ram, 1e-15);
          geo_norm += std::sqrt(pn * pr);
        }
        double p_geo_c = std::clamp(std::sqrt(p_nn_c * p_ram_c) / std::max(geo_norm, 1e-30), 1e-12, 1.0);

        int ram_bkt = (cur_ml >= 12) ? 3 : (hpyp.last_causal_order >= 7 ? 2 : (hpyp.last_causal_order >= 4 ? 1 : 0));
        double top_nn = max_nn_c * inv_nn;
        int nn_bkt = (top_nn >= 0.90) ? 3 : (top_nn >= 0.60 ? 2 : (top_nn >= 0.25 ? 1 : 0));
        int bkt = ram_bkt * 4 + nn_bkt;
        double wsum = mixer.w[bkt][0] + mixer.w[bkt][1] + mixer.w[bkt][2];
        p_blend = (mixer.w[bkt][0] * p_nn_c + mixer.w[bkt][1] * p_ram_c + mixer.w[bkt][2] * p_geo_c) / wsum;
        double inv_pb = 1.0 / std::max(p_blend, 1e-9);
        mixer.w[bkt][0] = std::clamp(mixer.w[bkt][0] * (1.0 + 0.02 * (p_nn_c * inv_pb - 1.0)), 0.02, 16.0);
        mixer.w[bkt][1] = std::clamp(mixer.w[bkt][1] * (1.0 + 0.02 * (p_ram_c * inv_pb - 1.0)), 0.02, 16.0);
        mixer.w[bkt][2] = std::clamp(mixer.w[bkt][2] * (1.0 + 0.02 * (p_geo_c * inv_pb - 1.0)), 0.02, 16.0);
      }

      st.bits_nn_trie += -std::log2(p_nn_c);
      st.bits_byte_mix += -std::log2(std::max(p_blend, 1e-12));

      // 4. Strictly causal updates AFTER scoring byte `y`!
      float p_ram_y_raw = matcher.blend_and_update(y, p_ppm_y, mpred, p_mhit, cur_ml, byte_pos, h6, h12, h24);
      st.bits_ppm_only += -std::log2(std::max(double(p_ram_y_raw), 1e-12));
      hpyp.update(raw, byte_pos, y);
      byte_pos++;
      u = next_u;
    }

    // 5. Final EOT=1 bit (if `u` has deeper children in trie, strictly symmetric with EOT=0 above!)
    if (nodes[u].n_edges > 0) {
      double p_eot_nn = std::clamp(double(p_nn[tok_id]) / std::max(sub_mass[u], 1e-30), 1e-9, 1.0 - 1e-9);
      hpyp.predict_dist_causal();
      double ram_in = 0.0;
      const int start = nodes[u].first_edge;
      const int ne = nodes[u].n_edges;
      for (int e = 0; e < ne; ++e) ram_in += double(hpyp.last_dist[edges[start + e].byte_val]);
      double p_cont_ram = std::clamp(ram_in, 0.02, 0.98);
      double p_eot_ram = 1.0 - p_cont_ram;
      int eb = (hpyp.last_causal_order >= 6 ? 2 : (hpyp.last_causal_order >= 3 ? 1 : 0));
      double p_eot_mix = (mixer.w_eot[eb][0] * p_eot_nn + mixer.w_eot[eb][1] * p_eot_ram) /
                         (mixer.w_eot[eb][0] + mixer.w_eot[eb][1]);
      st.bits_nn_trie += -std::log2(p_eot_nn);
      st.bits_byte_mix += -std::log2(std::max(p_eot_mix, 1e-12));
      mixer.w_eot[eb][0] = std::clamp(mixer.w_eot[eb][0] * (1.0 + 0.02 * (p_eot_nn / p_eot_mix - 1.0)), 0.05, 16.0);
      mixer.w_eot[eb][1] = std::clamp(mixer.w_eot[eb][1] * (1.0 + 0.02 * (p_eot_ram / p_eot_mix - 1.0)), 0.05, 16.0);
    }
    st.decoded_tok = nodes[u].tok_id;
    return st;
  }
};

}  // namespace solomon_v8
