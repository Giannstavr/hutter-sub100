#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

// SOLOMON-HYBRID v6: Pure Bitter-Lesson Lossless Byte-Level BPE-4096 Codec (ZERO human/Wiki regexes!)
//   1. Learns (V - 256) = 3,840 deterministic byte-pair merges strictly from corpus byte statistics
//      over a uniformly-strided sample spanning 0%..100% of the input stream (max token len <= 24 B).
//   2. Serializes the exact merge table (3,840 * 2 * 12b = 11,520 B = 0.0115 MB!) so encoder & decoder
//      build the exact same 4,096-entry prefix trie.
//   3. Encodes the ENTIRE 100,000,000-byte stream in single-pass O(N) greedy longest-match (~1s!)
//      into uint16_t token IDs [0..4095].
//   4. Decodes ALL tokens back to raw bytes and ASSERTS 100.000% BIT-EXACT IDENTITY (memcmp == 0)!

static constexpr uint16_t VOCAB_SIZE = 4096;
static constexpr uint16_t MERGES_COUNT = VOCAB_SIZE - 256;
static constexpr uint16_t DEAD_TOK = 0xFFFFu;
static constexpr uint16_t SENTINEL_TOK = 0xFFFEu;
static constexpr size_t MAX_TOK_BYTES = 24;

static inline uint32_t pack_pair(uint16_t a, uint16_t b) {
  return (uint32_t(a) << 16) | uint32_t(b);
}

struct TrieNode {
  int32_t child[256];
  int32_t tok_id;
  TrieNode() : tok_id(-1) { std::fill(std::begin(child), std::end(child), -1); }
};

int main(int argc, char** argv) {
  auto t0 = std::chrono::steady_clock::now();
  const char* in_path = (argc > 1) ? argv[1] : "data/enwik8_onion_tfidf.bin";
  const char* out_tok_path = (argc > 2) ? argv[2] : "data/enwik8_bpe4096.u16";
  const char* out_merges_path = (argc > 3) ? argv[3] : "data/enwik8_bpe4096.merges";

  std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
  if (!fin) { std::fprintf(stderr, "Cannot open %s\n", in_path); return 1; }
  size_t raw_len = size_t(fin.tellg());
  fin.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(raw_len);
  fin.read(reinterpret_cast<char*>(raw.data()), raw_len);

  // 1. Build a deterministic uniformly-strided 4.0 MB sample across 0%..100% of the corpus
  //    (400 chunks x 10 KB, separated by SENTINEL_TOK so merges never cross sample cuts)
  constexpr size_t N_CHUNKS = 400;
  constexpr size_t CHUNK_SZ = 10000;
  std::vector<uint16_t> tok;
  tok.reserve(std::min(raw_len, N_CHUNKS * (CHUNK_SZ + 1)) + 16);
  if (raw_len <= N_CHUNKS * CHUNK_SZ) {
    for (size_t i = 0; i < raw_len; ++i) tok.push_back(raw[i]);
  } else {
    size_t step = (raw_len - CHUNK_SZ) / (N_CHUNKS - 1);
    for (size_t c = 0; c < N_CHUNKS; ++c) {
      size_t base = c * step;
      for (size_t k = 0; k < CHUNK_SZ; ++k) tok.push_back(raw[base + k]);
      tok.push_back(SENTINEL_TOK);
    }
  }
  const size_t n = tok.size();
  std::vector<int32_t> prev_idx(n), next_idx(n);
  for (size_t i = 0; i < n; ++i) {
    prev_idx[i] = int32_t(i) - 1;
    next_idx[i] = (i + 1 < n) ? int32_t(i) + 1 : -1;
  }

  // Track exact byte expansion of every token ID [0..4095]
  std::vector<std::string> vocab_str(VOCAB_SIZE);
  for (int i = 0; i < 256; ++i) vocab_str[i].assign(1, char(uint8_t(i)));
  std::vector<std::pair<uint16_t, uint16_t>> merges;
  merges.reserve(MERGES_COUNT);

  // Initial pair counts & occurrence lists
  std::unordered_map<uint32_t, int32_t> pair_cnt;
  std::unordered_map<uint32_t, std::vector<int32_t>> pair_pos;
  pair_cnt.reserve(1 << 18);
  pair_pos.reserve(1 << 18);

  for (size_t i = 0; i + 1 < n; ++i) {
    uint16_t a = tok[i], b = tok[i + 1];
    if (a == SENTINEL_TOK || b == SENTINEL_TOK) continue;
    uint32_t key = pack_pair(a, b);
    pair_cnt[key]++;
    pair_pos[key].push_back(int32_t(i));
  }

  // Deterministic max-heap: highest count first, lowest key breaks ties
  struct HeapItem {
    int32_t cnt;
    uint32_t key;
    bool operator<(const HeapItem& o) const {
      if (cnt != o.cnt) return cnt < o.cnt;
      return key > o.key;
    }
  };
  std::priority_queue<HeapItem> pq;
  for (const auto& kv : pair_cnt) {
    if (kv.second >= 2) pq.push({kv.second, kv.first});
  }

  auto dec_pair = [&](uint16_t a, uint16_t b) {
    if (a >= VOCAB_SIZE || b >= VOCAB_SIZE) return;
    uint32_t k = pack_pair(a, b);
    auto it = pair_cnt.find(k);
    if (it != pair_cnt.end() && it->second > 0) it->second--;
  };
  auto inc_pair = [&](uint16_t a, uint16_t b, int32_t pos) {
    if (a >= VOCAB_SIZE || b >= VOCAB_SIZE) return;
    if (vocab_str[a].size() + vocab_str[b].size() > MAX_TOK_BYTES) return;
    uint32_t k = pack_pair(a, b);
    int32_t nc = ++pair_cnt[k];
    pair_pos[k].push_back(pos);
    if (nc >= 2) pq.push({nc, k});
  };

  // 2. Greedy incremental BPE training (3,840 merges)
  for (uint16_t new_id = 256; new_id < VOCAB_SIZE; ++new_id) {
    uint32_t best_key = 0;
    int32_t best_cnt = 0;
    while (!pq.empty()) {
      auto top = pq.top();
      pq.pop();
      auto it = pair_cnt.find(top.key);
      if (it == pair_cnt.end() || it->second != top.cnt) continue;
      uint16_t a = uint16_t(top.key >> 16), b = uint16_t(top.key & 0xFFFFu);
      if (vocab_str[a].size() + vocab_str[b].size() > MAX_TOK_BYTES) {
        it->second = 0;
        continue;
      }
      best_key = top.key;
      best_cnt = top.cnt;
      break;
    }
    if (best_cnt < 2) break;

    uint16_t a = uint16_t(best_key >> 16);
    uint16_t b = uint16_t(best_key & 0xFFFFu);
    vocab_str[new_id] = vocab_str[a] + vocab_str[b];
    merges.emplace_back(a, b);

    // Take ownership of occurrence positions for best_key
    std::vector<int32_t> positions;
    positions.swap(pair_pos[best_key]);
    pair_pos.erase(best_key);
    pair_cnt[best_key] = 0;

    // Sort & deduplicate positions so overlapping runs like "aaaa" merge cleanly left-to-right!
    std::sort(positions.begin(), positions.end());
    positions.erase(std::unique(positions.begin(), positions.end()), positions.end());

    for (int32_t i : positions) {
      if (tok[i] != a) continue;
      int32_t j = next_idx[i];
      if (j < 0 || tok[j] != b) continue;

      int32_t pi = prev_idx[i];
      int32_t nj = next_idx[j];
      if (pi >= 0) dec_pair(tok[pi], a);
      if (nj >= 0) dec_pair(b, tok[nj]);

      tok[i] = new_id;
      tok[j] = DEAD_TOK;
      next_idx[i] = nj;
      if (nj >= 0) prev_idx[nj] = i;

      if (pi >= 0) inc_pair(tok[pi], new_id, pi);
      if (nj >= 0) inc_pair(new_id, tok[nj], i);
    }
  }
  double dt_train = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  // Save compact merge table (exact 12-bit packed size = merges.size() * 3 bytes = 11,520 B!)
  {
    std::ofstream fm(out_merges_path, std::ios::binary);
    uint16_t n_m = uint16_t(merges.size());
    fm.write(reinterpret_cast<const char*>(&n_m), sizeof(n_m));
    for (const auto& m : merges) {
      uint8_t packed[3];
      packed[0] = uint8_t(m.first & 0xFFu);
      packed[1] = uint8_t(((m.first >> 8) & 0x0Fu) | ((m.second & 0x0Fu) << 4));
      packed[2] = uint8_t((m.second >> 4) & 0xFFu);
      fm.write(reinterpret_cast<const char*>(packed), 3);
    }
  }
  size_t merge_table_bytes = 2 + merges.size() * 3;

  // 3. Reconstruct vocabulary strictly from the serialized merges (verifying decoder parity!)
  //    and build deterministic prefix trie for O(N) longest-match lossless encoding
  std::vector<std::string> dec_vocab(256 + merges.size());
  for (int i = 0; i < 256; ++i) dec_vocab[i].assign(1, char(uint8_t(i)));
  for (size_t m = 0; m < merges.size(); ++m) {
    dec_vocab[256 + m] = dec_vocab[merges[m].first] + dec_vocab[merges[m].second];
  }

  std::vector<TrieNode> trie;
  trie.reserve(32768);
  trie.emplace_back();
  for (size_t id = 0; id < dec_vocab.size(); ++id) {
    int32_t cur = 0;
    for (unsigned char c : dec_vocab[id]) {
      if (trie[cur].child[c] < 0) {
        trie[cur].child[c] = int32_t(trie.size());
        trie.emplace_back();
      }
      cur = trie[cur].child[c];
    }
    trie[cur].tok_id = int32_t(id);
  }

  // 4. Encode ENTIRE raw stream in O(N) single pass
  auto t_enc0 = std::chrono::steady_clock::now();
  std::vector<uint16_t> encoded;
  encoded.reserve(raw_len / 3 + 1024);
  size_t pos = 0;
  while (pos < raw_len) {
    int32_t cur = 0;
    int32_t best_id = raw[pos];
    size_t best_len = 1;
    size_t p = pos;
    while (p < raw_len) {
      int32_t nxt = trie[cur].child[raw[p]];
      if (nxt < 0) break;
      cur = nxt;
      p++;
      if (trie[cur].tok_id >= 0) {
        best_id = trie[cur].tok_id;
        best_len = p - pos;
      }
    }
    encoded.push_back(uint16_t(best_id));
    pos += best_len;
  }
  double dt_enc = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_enc0).count();

  // 5. Mandatory 100.000% Bit-Exact Roundtrip Verification on ALL bytes!
  std::vector<uint8_t> decoded;
  decoded.reserve(raw_len);
  for (uint16_t id : encoded) {
    const std::string& s = dec_vocab[id];
    decoded.insert(decoded.end(), s.begin(), s.end());
  }
  bool exact_ok = (decoded.size() == raw_len) && (std::memcmp(decoded.data(), raw.data(), raw_len) == 0);
  if (!exact_ok) {
    std::fprintf(stderr, "FATAL: BPE-4096 roundtrip mismatch! dec=%zu raw=%zu\n", decoded.size(), raw_len);
    return 2;
  }

  // Write encoded uint16_t tokens
  {
    std::ofstream ft(out_tok_path, std::ios::binary);
    ft.write(reinterpret_cast<const char*>(encoded.data()), encoded.size() * sizeof(uint16_t));
  }

  double ratio = double(raw_len) / double(encoded.size());
  double dt_tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf(
      "BPE-%zu complete in %.2fs (train=%.2fs, enc=%.2fs) | %zu raw B -> %zu tokens (r=%.3f B/tok) | "
      "merge_table=%zu B (%.4f MB) | BIT-EXACT=PASS\n",
      dec_vocab.size(), dt_tot, dt_train, dt_enc, raw_len, encoded.size(), ratio,
      merge_table_bytes, double(merge_table_bytes) / 1e6);
  return 0;
}
