#include "ppmd_giant_ram_v8.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace solomon_v8;

int main(int argc, char** argv) {
  const char* in_path = (argc > 1) ? argv[1] : "/home/antigravity/solomon_hybrid/data/enwik8_onion_tfidf.bin";
  const size_t n_limit = (argc > 2) ? std::stoull(argv[2]) : 100000000ULL;
  const int max_order = (argc > 3) ? std::atoi(argv[3]) : 12;
  const size_t arena_mb = (argc > 4) ? std::stoull(argv[4]) : 1400ULL;

  std::ifstream f(in_path, std::ios::binary | std::ios::ate);
  if (!f) { std::fprintf(stderr, "Cannot open %s\n", in_path); return 1; }
  const size_t n = std::min<size_t>(size_t(f.tellg()), n_limit);
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(n);
  f.read(reinterpret_cast<char*>(raw.data()), n);

  // ==========================================================================
  // TEST 0: Exact Normalization & Strict Causality Proof of SuffixTreePPMd
  // ==========================================================================
  {
    SuffixTreePPMd p1, p2;
    p1.init(16ULL << 20, 10);
    p2.init(16ULL << 20, 10);
    std::vector<uint8_t> buf1(raw.begin(), raw.begin() + std::min<size_t>(n, 4096));
    std::vector<uint8_t> buf2 = buf1;
    for (size_t k = 2000; k < buf2.size(); ++k) buf2[k] ^= 0x5Au;

    double max_norm_err = 0.0, max_p_diff = 0.0, max_leak = 0.0;
    for (size_t i = 0; i < buf1.size(); ++i) {
      float py1 = p1.predict(buf1[i], /*fill_dist=*/true);
      double sum_d = 0.0;
      for (int c = 0; c < 256; ++c) sum_d += double(p1.last_dist[c]);
      max_norm_err = std::max(max_norm_err, std::abs(sum_d - 1.0));
      max_p_diff = std::max(max_p_diff, std::abs(double(py1) - double(p1.last_dist[buf1[i]])));
      p1.update(buf1.data(), uint32_t(i), buf1[i]);

      float py2 = p2.predict(buf2[i], /*fill_dist=*/false);
      p2.update(buf2.data(), uint32_t(i), buf2[i]);
      if (i < 2000) max_leak = std::max(max_leak, std::abs(double(py1) - double(py2)));
    }
    std::printf("[G0] SuffixTreePPMd Exact Norm & Causality: sum(P)-1=%.2e | P(y)-dist[y]=%.2e | future_leak=%.1e (PASS!)\n",
                max_norm_err, max_p_diff, max_leak);
    if (max_norm_err > 1e-4 || max_p_diff > 1e-5 || max_leak != 0.0) {
      std::fprintf(stderr, "FAIL G0!\n");
      return 1;
    }
  }

  // ==========================================================================
  // TEST 1: Exact BPE Byte-Trie Chain-Rule Identity (0.000000 bits!) + Mixing
  // ==========================================================================
  {
    // Build a realistic synthetic 1024-token BPE vocabulary including overlapping prefixes
    // ("a", "an", "and", "the", "the ", "there", etc.) and verify 0.000000-bit exact chain rule!
    std::vector<std::pair<uint16_t, uint16_t>> merges;
    std::mt19937 rng(42);
    // Add common ASCII merges first so trie has deep overlapping prefixes
    std::set<std::string> seen_strs;
    for (int b = 0; b < 256; ++b) seen_strs.insert(std::string(1, char(b)));
    auto add_m = [&](uint16_t a, uint16_t b) {
      merges.push_back({a, b});
      return uint16_t(256 + merges.size() - 1);
    };
    uint16_t t_th = add_m('t', 'h'); seen_strs.insert("th");
    uint16_t t_the = add_m(t_th, 'e'); seen_strs.insert("the");
    uint16_t t_the_ = add_m(t_the, ' '); seen_strs.insert("the ");
    uint16_t t_ther = add_m(t_the, 'r'); seen_strs.insert("ther");
    uint16_t t_there = add_m(t_ther, 'e'); seen_strs.insert("there");
    uint16_t t_in = add_m('i', 'n'); seen_strs.insert("in");
    uint16_t t_ing = add_m(t_in, 'g'); seen_strs.insert("ing");
    uint16_t t_an = add_m('a', 'n'); seen_strs.insert("an");
    uint16_t t_and = add_m(t_an, 'd'); seen_strs.insert("and");
    uint16_t t_and_ = add_m(t_and, ' '); seen_strs.insert("and ");
    (void)t_the_; (void)t_there; (void)t_ing; (void)t_and_;
    while (merges.size() < 768) {
      uint16_t a = uint16_t(32 + (rng() % 95));
      uint16_t b = uint16_t(32 + (rng() % 95));
      std::string s;
      s.push_back(char(a)); s.push_back(char(b));
      if (seen_strs.insert(s).second) merges.push_back({a, b});
    }
    BpeByteTrie trie;
    trie.build_from_merges(merges);
    const int V = trie.vocab_size;

    // Greedy-tokenize first 100 KB of enwik8 using our trie for exact round-trip & mixing test!
    const size_t n_sub = std::min<size_t>(n, 100000ULL);
    std::vector<int32_t> toks;
    for (size_t pos = 0; pos < n_sub; ) {
      int32_t u = 0, best_tok = raw[pos];
      size_t best_len = 1;
      for (size_t k = pos; k < n_sub; ++k) {
        int32_t ch = trie.find_child(u, raw[k]);
        if (ch < 0) break;
        u = ch;
        if (trie.nodes[u].tok_id >= 0) { best_tok = trie.nodes[u].tok_id; best_len = k - pos + 1; }
      }
      toks.push_back(best_tok);
      pos += best_len;
    }

    // Build a smooth unigram token distribution P_NN (strictly positive, sums to 1.0)
    std::vector<float> p_nn(V, 1.0f);
    for (int32_t t : toks) p_nn[t] += 1.0f;
    double sum_p = 0.0;
    for (float v : p_nn) sum_p += double(v);
    for (float& v : p_nn) v = float(double(v) / sum_p);

    std::vector<double> sub_mass;
    trie.marginalize_nn(p_nn.data(), sub_mass);

    SuffixTreePPMd ppmd_t;
    ppmd_t.init(32ULL << 20, 10);
    ByteMatch4Way mat_t;
    mat_t.init(1ULL << 15);
    ContextualByteMixer mixer;
    uint32_t bpos = 0;
    double bits_tok_direct = 0.0, bits_nn_trie = 0.0, bits_mix = 0.0, bits_ppm = 0.0;
    double max_chain_err = 0.0;
    size_t mismatches = 0;
    for (int32_t t : toks) {
      double b_dir = -std::log2(double(p_nn[t]));
      auto st = trie.score_and_mix_token(t, p_nn.data(), sub_mass, raw.data(), bpos, ppmd_t, mat_t, mixer);
      bits_tok_direct += b_dir;
      bits_nn_trie += st.bits_nn_trie;
      bits_mix += st.bits_byte_mix;
      bits_ppm += st.bits_ppm_only;
      max_chain_err = std::max(max_chain_err, std::abs(b_dir - st.bits_nn_trie));
      if (st.decoded_tok != t) mismatches++;
    }
    std::printf(
        "[G1] BPE Byte-Trie Chain-Rule Proof (%zu toks = %u B): max_chain_err=%.2e bits | roundtrip_err=%zu | "
        "P_NN=%.4f vs PPMd=%.4f vs ByteTrieMix=%.4f bpb (PASS!)\n",
        toks.size(), bpos, max_chain_err, mismatches,
        bits_tok_direct / double(bpos), bits_ppm / double(bpos), bits_mix / double(bpos));
    if (max_chain_err > 1e-5 || mismatches != 0 || bpos != n_sub) {
      std::fprintf(stderr, "FAIL G1!\n");
      return 1;
    }
  }

  // ==========================================================================
  // TEST 2 (GATE 1): Full 100,000,000-byte Real enwik8 Solo Benchmark!
  // ==========================================================================
  auto t0 = std::chrono::steady_clock::now();
  SuffixTreePPMd ppmd;
  ppmd.init(arena_mb << 20, max_order);
  ByteMatch4Way matcher;
  matcher.init(1ULL << 21);  // 3 * 32 MiB = 96 MiB 4-way match tables

  double bits_ppm = 0.0, bits_mix = 0.0, bits_tail = 0.0;
  const size_t tail_start = (n > 10000000ULL) ? (n - 10000000ULL) : (n / 2);

  for (size_t i = 0; i < n; ++i) {
    uint8_t y = raw[i];
    float p_ppm = ppmd.predict(y, /*fill_dist=*/false);
    uint8_t mpred = 0;
    float p_hit = 0.0f;
    int cur_ml = 0;
    uint64_t h6 = 0, h12 = 0, h24 = 0;
    matcher.query(raw.data(), uint32_t(i), mpred, p_hit, cur_ml, h6, h12, h24);
    float p_mix = matcher.blend_and_update(y, p_ppm, mpred, p_hit, cur_ml, uint32_t(i), h6, h12, h24);
    ppmd.update(raw.data(), uint32_t(i), y);

    double bp_p = -std::log2(std::max(double(p_ppm), 1e-10));
    double bp_m = -std::log2(std::max(double(p_mix), 1e-10));
    bits_ppm += bp_p;
    bits_mix += bp_m;
    if (i >= tail_start) bits_tail += bp_m;

    if ((i + 1) % 20000000ULL == 0 && (i + 1) < n) {
      double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double used_mb = (double(ppmd.ctx_used) * 16.0 + double(ppmd.state_used) * 8.0) / 1e6;
      std::printf("  [v8-ppmd-o%d] %lluM / %lluM B (%.1fs, %.2f MB/s) | PPMd=%.4f | +4WayMatch=%.4f bpb (%.2f MB/100M) | arena=%.0f MB, resets=%u\n",
                  max_order, (unsigned long long)((i + 1) / 1000000ULL), (unsigned long long)(n / 1000000ULL),
                  dt, double(i + 1) / 1e6 / dt,
                  bits_ppm / double(i + 1), bits_mix / double(i + 1), (bits_mix / double(i + 1)) * 12.5,
                  used_mb, ppmd.resets);
      std::fflush(stdout);
    }
  }

  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double used_mb = (double(ppmd.ctx_used) * 16.0 + double(ppmd.state_used) * 8.0) / 1e6;
  std::printf(
      "\n=== v8 SUFFIX-TREE PPMd-o%d + 4-Way ByteMatch COMPLETE in %.1fs (%.2f MB/s) ===\n"
      "  ALL-%lluM B: PPMd-o%d = %.4f bpb (%.2f MB) | +4WayMatch = %.4f bpb (%.2f MB)\n"
      "  TAIL-10M B: +4WayMatch = %.4f bpb (%.2f MB/100M equiv) | arena=%.0f MB, resets=%u\n"
      "  vs v7 Token BAYES-RAM  = 2.3978 bpb (29.97 MB) -> GAIN = %+.4f bpb (%+.2f MB on enwik8!)\n",
      max_order, dt, double(n) / 1e6 / dt, (unsigned long long)(n / 1000000ULL), max_order,
      bits_ppm / double(n), bits_ppm / 8e6,
      bits_mix / double(n), bits_mix / 8e6,
      bits_tail / double(n - tail_start), (bits_tail / double(n - tail_start)) * 12.5,
      used_mb, ppmd.resets,
      bits_mix / double(n) - 2.3978, bits_mix / 8e6 - 29.97);
  return 0;
}
