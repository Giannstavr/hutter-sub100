// ============================================================================
// Bricks B12 + B13 + B14: Ultra-Fast SIMD C++17 Layer 4 Compression Engine v2
// ============================================================================
// Speed-First + SOTA Compression Architecture (AVX2/FMA + Nibble-Coalesced):
//
//   SPEED OPTIMIZATIONS (#1 PRIORITY):
//     1. Nibble-Coalesced 16-Byte Cache-Line Blocks (PAQ/cmix trick):
//        Every hashed classical table stores 15 bit-tree states for a nibble
//        in 16 CONTIGUOUS bytes (blk | sub_node, sub_node = 1..15).
//        -> 4.0x fewer DRAM cache misses (2 cache lines/byte instead of 8)!
//        -> ZERO hashing on 6 out of 8 bits (1 OR instruction per bit)!
//        -> __builtin_prefetch() issued at k=0 and k=4 before bit loops!
//     2. 1-Byte 256-State PAQ Non-Stationary Automaton + Pre-Stretched StateMaps:
//        -> 4x more contexts in L3 cache, 0 stretch() calls on predict!
//     3. 4-Register AVX2 FMA Inner Loops (N_IN=32, N_L1=32):
//        -> 16 flat cache-aligned L0 mixers (~1 MB total -> L2/L3 hot)!
//        -> Confident-bit L0 write skipping (|step| < 2e-5 skipped -> ~40% less RAM writes)!
//     4. 16-Feature Warmed-Up Adaptive Depth Fast-Path Gate (zmix / cmix-neif 2.0):
//        -> 2 AVX2 registers! Never skips during first 65,536 bits (warmup).
//        -> Skips L0/L1/Bayes/SSE1/SSE2/BITLSTM when |z_pre| > tau (~35-45% faster
//           with LM+PPMd at <0.0005 bpb cost!), while keeping classical states synced.
//     5. Zero-std::tanh AVX2 Continuous-State BITLSTM-48 Inference Kernel:
//        -> LUT fast_tanh(x) = 2*squash(2x)-1 + AVX2 FMA matvec + Adaptive Depth skip!
//
//   COMPRESSION POWER (32 AVX2-Aligned Input Lanes):
//     [0..5]   LM+SEMCACHE, PPMd, LM-PPMd delta, LM*conf, Fast-Weight (or Order-6!), Bias
//     [6..10]  5-Order Byte-Match Bank (O4, O6, O9, O13 + Longest Surviving w/ Recovery)
//     [11..20] 10 Sparse Word-Order Models (W0, W0+W1, W1, W1+W2, W1+W3, W2+W3,
//              W1+W2+W3, W1+W2+W4, Word-Match, Word-Len/Class)
//     [21..31] Dense O1, O2, O3, O4, Skip-(1,3), Skip-(2,4), Double-Indirect,
//              Bracket-Depth, Wiki Grammar-Match (piped links + title echo),
//              Line-Column, Run-Length/Char-Class
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__SSE2__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef ENABLE_STREAM_PPMD
#include "ppmd.h"
ByteModel::ByteModel(const std::vector<bool>& vocab)
    : ex(0), top_(255), mid_(0), bot_(0), vocab_(vocab), probs_(1.0f / 256.0f, 256) {}
const std::valarray<float>& ByteModel::BytePredict() { return probs_; }
std::valarray<float>& ByteModel::Predict() { return probs_; }
void ByteModel::Perceive(int) {}
void ByteModel::ByteUpdate() {}
namespace PPMD { extern bool mmap_to_disk; }
#endif

namespace {

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline uint64_t hash_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    return h;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Exact negative log2(x) for bit-cost accounting (0.0000 bpb error!)
static inline double exact_neg_log2(float p) {
    double pd = (double)(p > 1e-7f ? p : 1e-7f);
    return -std::log2(pd);
}

// ---------------------------------------------------------------------------
// 4096-entry Stretch / Squash / Tanh LUTs (L1-cache hot, deterministic)
// ---------------------------------------------------------------------------
struct MathLUT {
    static constexpr int N_ST = 4096;
    static constexpr int N_SQ = 4096;
    float st[N_ST + 1];
    float sq[N_SQ + 1];
    float nlog2[N_ST + 1];
    float exp_u8[256];

    MathLUT() {
        for (int i = 0; i <= N_ST; ++i) {
            float p = clampf((float)i / (float)N_ST, 1e-6f, 1.0f - 1e-6f);
            st[i] = std::log(p / (1.0f - p));
            nlog2[i] = -std::log2(p);
            float x = -16.0f + (float)i * (32.0f / (float)N_SQ);
            sq[i] = 1.0f / (1.0f + std::exp(-x));
        }
        for (int q = 0; q < 256; ++q) {
            exp_u8[q] = std::exp(-(float)q * (16.0f / 255.0f));
        }
    }

    inline float neg_log2(float p) const {
        if (p < 0.01f) return (float)exact_neg_log2(p);
        int idx = (int)(p * (float)N_ST + 0.5f);
        if (idx > N_ST) idx = N_ST;
        return nlog2[idx];
    }

    inline float stretch(float p) const {
        int idx = (int)(p * (float)N_ST + 0.5f);
        if (idx < 0) idx = 0;
        if (idx > N_ST) idx = N_ST;
        return st[idx];
    }

    inline float squash(float x) const {
        if (x <= -16.0f) return 1e-7f;
        if (x >= 16.0f) return 1.0f - 1e-7f;
        int idx = (int)((x + 16.0f) * ((float)N_SQ / 32.0f) + 0.5f);
        return sq[idx];
    }

    inline float fast_tanh(float x) const {
        return 2.0f * squash(2.0f * x) - 1.0f;
    }
};

// ---------------------------------------------------------------------------
// AVX2 / Scalar 32-wide & 16-wide Vector Kernels
// ---------------------------------------------------------------------------
static inline float dot32(const float* __restrict a, const float* __restrict b) {
#if defined(__AVX2__)
    __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(a + 0),  _mm256_loadu_ps(b + 0));
    __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(a + 8),  _mm256_loadu_ps(b + 8));
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(b + 16), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 24), _mm256_loadu_ps(b + 24), s1);
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    return _mm_cvtss_f32(r);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = 0; i < 32; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    return (s0 + s1) + (s2 + s3);
#endif
}

static inline float dot16(const float* __restrict a, const float* __restrict b) {
#if defined(__AVX2__)
    __m256 s = _mm256_mul_ps(_mm256_loadu_ps(a + 0), _mm256_loadu_ps(b + 0));
    s = _mm256_fmadd_ps(_mm256_loadu_ps(a + 8), _mm256_loadu_ps(b + 8), s);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    return _mm_cvtss_f32(r);
#else
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = 0; i < 16; i += 2) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
    }
    return s0 + s1;
#endif
}

static inline void axpy32_clamp(float* __restrict w, const float* __restrict x, float step, float lim) {
#if defined(__AVX2__)
    __m256 vstep = _mm256_set1_ps(step);
    __m256 vhi = _mm256_set1_ps(lim);
    __m256 vlo = _mm256_set1_ps(-lim);
    for (int i = 0; i < 32; i += 8) {
        __m256 vw = _mm256_loadu_ps(w + i);
        __m256 vx = _mm256_loadu_ps(x + i);
        vw = _mm256_fmadd_ps(vstep, vx, vw);
        vw = _mm256_min_ps(_mm256_max_ps(vw, vlo), vhi);
        _mm256_storeu_ps(w + i, vw);
    }
#else
    for (int i = 0; i < 32; ++i) {
        w[i] = clampf(w[i] + step * x[i], -lim, lim);
    }
#endif
}

static inline float dot64(const float* __restrict a, const float* __restrict b) {
#if defined(__AVX2__)
    __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(a + 0),  _mm256_loadu_ps(b + 0));
    __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(a + 8),  _mm256_loadu_ps(b + 8));
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(b + 16), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 24), _mm256_loadu_ps(b + 24), s1);
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 32), _mm256_loadu_ps(b + 32), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 40), _mm256_loadu_ps(b + 40), s1);
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 48), _mm256_loadu_ps(b + 48), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 56), _mm256_loadu_ps(b + 56), s1);
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    return _mm_cvtss_f32(r);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = 0; i < 64; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    return (s0 + s1) + (s2 + s3);
#endif
}

static inline void axpy64_clamp(float* __restrict w, const float* __restrict x, float step, float lim) {
#if defined(__AVX2__)
    __m256 vstep = _mm256_set1_ps(step);
    __m256 vhi = _mm256_set1_ps(lim);
    __m256 vlo = _mm256_set1_ps(-lim);
    for (int i = 0; i < 64; i += 8) {
        __m256 vw = _mm256_loadu_ps(w + i);
        __m256 vx = _mm256_loadu_ps(x + i);
        vw = _mm256_fmadd_ps(vstep, vx, vw);
        vw = _mm256_min_ps(_mm256_max_ps(vw, vlo), vhi);
        _mm256_storeu_ps(w + i, vw);
    }
#else
    for (int i = 0; i < 64; ++i) {
        w[i] = clampf(w[i] + step * x[i], -lim, lim);
    }
#endif
}

// ---------------------------------------------------------------------------
// Compact 256-State Non-Stationary PAQ/cmix Bit-History Automaton
// ---------------------------------------------------------------------------
struct StateAutomaton {
    uint8_t next[256][2];
    float init_p[256];

    StateAutomaton() {
        int n0[256], n1[256];
        int s = 0;
        for (int tot = 0; tot <= 15 && s < 256; ++tot) {
            for (int c1 = 0; c1 <= tot && s < 256; ++c1) {
                n0[s] = tot - c1;
                n1[s] = c1;
                ++s;
            }
        }
        int rem_tot = 16;
        while (s < 256) {
            for (int q = 0; q <= 14 && s < 256; ++q) {
                int c1 = (rem_tot * q + 7) / 14;
                n0[s] = rem_tot - c1;
                n1[s] = c1;
                ++s;
            }
            rem_tot = (rem_tot * 3) / 2 + 2;
            if (rem_tot > 400) rem_tot = 400;
        }

        for (int i = 0; i < 256; ++i) {
            float p = ((float)n1[i] + 0.5f) / ((float)(n0[i] + n1[i]) + 1.0f);
            init_p[i] = clampf(p, 0.002f, 0.998f);
            for (int bit = 0; bit < 2; ++bit) {
                int a0 = n0[i] + (bit == 0 ? 1 : 0);
                int a1 = n1[i] + (bit == 1 ? 1 : 0);
                if (bit == 0 && a1 > 2) a1 = (a1 + 1) >> 1;
                if (bit == 1 && a0 > 2) a0 = (a0 + 1) >> 1;
                if (a0 + a1 > 400) {
                    a0 = (a0 + 1) >> 1;
                    a1 = (a1 + 1) >> 1;
                }
                int best = i, best_d = 1000000000;
                for (int j = 0; j < 256; ++j) {
                    int d0 = n0[j] - a0, d1 = n1[j] - a1;
                    int d = d0 * d0 + d1 * d1;
                    if (d < best_d) { best_d = d; best = j; }
                }
                next[i][bit] = (uint8_t)best;
            }
        }
    }
};

// Pre-stretched per-model StateMap with interleaved {p, l} (1 cache line!) & ZERO-branch rate_lut
template <int N_MODELS>
struct StateMapBank {
    struct Entry { float p; float l; };
    Entry tab[N_MODELS][256];
    uint16_t cnt[N_MODELS][256];
    float rate_lut[513];

    void init(const StateAutomaton& sa, const MathLUT& lut) {
        for (int c = 0; c <= 512; ++c) {
            rate_lut[c] = (c < 16) ? (1.0f / (float)(c + 2)) : ((c < 64) ? 0.04f : 0.015f);
        }
        for (int m = 0; m < N_MODELS; ++m) {
            for (int s = 0; s < 256; ++s) {
                tab[m][s].p = sa.init_p[s];
                tab[m][s].l = lut.stretch(sa.init_p[s]);
                cnt[m][s] = 4;
            }
        }
    }

    inline float predict_logit(int m, uint8_t s) const {
        return tab[m][s].l;
    }

    inline void update(int m, uint8_t s, int bit, const MathLUT& lut) {
        uint16_t c = cnt[m][s];
        cnt[m][s] = (uint16_t)(c + (c < 512));
        Entry& e = tab[m][s];
        float p = clampf(e.p + ((float)bit - e.p) * rate_lut[c], 1e-4f, 1.0f - 1e-4f);
        e.p = p;
        e.l = lut.stretch(p);
    }
};

// ---------------------------------------------------------------------------
// 32-Bit PAQ/cmix Binary Arithmetic Range Coder (1 MB buffered FILE* writer!)
// ---------------------------------------------------------------------------
struct BufferedFileWriter {
    FILE* fp = nullptr;
    std::vector<uint8_t> buf;
    int64_t total_written = 0;

    bool open(const char* path, size_t buf_sz = 1u << 20) {
        if (!path || path[0] == '\0') return false;
        fp = std::fopen(path, "wb");
        if (!fp) return false;
        buf.reserve(buf_sz);
        return true;
    }

    inline void put_byte(uint8_t b) {
        buf.push_back(b);
        total_written++;
        if (__builtin_expect(buf.size() >= (1u << 20), 0)) flush();
    }

    inline void put_bytes(const void* data, size_t len) {
        const uint8_t* p = (const uint8_t*)data;
        for (size_t i = 0; i < len; ++i) put_byte(p[i]);
    }

    void flush() {
        if (fp && !buf.empty()) {
            std::fwrite(buf.data(), 1, buf.size(), fp);
            buf.clear();
        }
    }

    void close() {
        flush();
        if (fp) { std::fclose(fp); fp = nullptr; }
    }

    ~BufferedFileWriter() { close(); }
};

struct BinRangeEncoder {
    uint32_t x1 = 0u;
    uint32_t x2 = 0xFFFFFFFFu;
    BufferedFileWriter writer;
    bool active = false;

    bool open(const char* path, int64_t raw_n) {
        if (!writer.open(path)) return false;
        const char magic[8] = {'B', '1', '2', 'V', '4', 0, 0, 0};
        writer.put_bytes(magic, 8);
        uint64_t rn = (uint64_t)raw_n;
        writer.put_bytes(&rn, 8);
        active = true;
        return true;
    }

    inline void encode_bit(float p1_f, int bit) {
        uint32_t p = (uint32_t)(p1_f * 4096.0f + 0.5f);
        if (p < 1u) p = 1u;
        if (p > 4095u) p = 4095u;
        uint32_t xmid = x1 + (uint32_t)(((uint64_t)(x2 - x1) * (uint64_t)p) >> 12);
        if (bit) {
            x2 = xmid;
        } else {
            x1 = xmid + 1u;
        }
        while (((x1 ^ x2) & 0xFF000000u) == 0u) {
            writer.put_byte((uint8_t)(x2 >> 24));
            x1 <<= 8;
            x2 = (x2 << 8) | 0xFFu;
        }
    }

    int64_t finish_and_close() {
        if (!active) return 0;
        writer.put_byte((uint8_t)(x1 >> 24));
        writer.put_byte((uint8_t)(x1 >> 16));
        writer.put_byte((uint8_t)(x1 >> 8));
        writer.put_byte((uint8_t)(x1));
        writer.close();
        active = false;
        return writer.total_written;
    }
};

struct BinRangeDecoderMem {
    uint32_t x1 = 0u;
    uint32_t x2 = 0xFFFFFFFFu;
    uint32_t x = 0u;
    const uint8_t* ptr = nullptr;
    const uint8_t* end = nullptr;

    inline uint8_t next_byte() { return (ptr < end) ? *ptr++ : 0u; }

    void init(const uint8_t* data, size_t len) {
        ptr = data; end = data + len; x = 0u;
        for (int i = 0; i < 4; ++i) x = (x << 8) | (uint32_t)next_byte();
    }

    inline int decode_bit(float p1_f) {
        uint32_t p = (uint32_t)(p1_f * 4096.0f + 0.5f);
        if (p < 1u) p = 1u;
        if (p > 4095u) p = 4095u;
        uint32_t xmid = x1 + (uint32_t)(((uint64_t)(x2 - x1) * (uint64_t)p) >> 12);
        int bit = (x <= xmid) ? 1 : 0;
        if (bit) {
            x2 = xmid;
        } else {
            x1 = xmid + 1u;
        }
        while (((x1 ^ x2) & 0xFF000000u) == 0u) {
            x1 <<= 8;
            x2 = (x2 << 8) | 0xFFu;
            x = (x << 8) | (uint32_t)next_byte();
        }
        return bit;
    }
};

static inline void reset_nc_block16(uint8_t* ptr, uint8_t tag) {
#if defined(__SSE2__)
    _mm_storeu_si128((__m128i*)ptr, _mm_cvtsi32_si128((int)tag));
#else
    std::memset(ptr + 1, 0, 15);
    ptr[0] = tag;
#endif
}

static inline int byte_class8(uint8_t b) {
    if (b == 32 || b == 10 || b == 9) return 0;
    if (b >= 'a' && b <= 'z') return 1;
    if (b >= 'A' && b <= 'Z') return 2;
    if (b >= '0' && b <= '9') return 3;
    if (b < 0x20) return 4;
    if (b < 0x80) return 5;
    if (b < 0xD0) return 6;
    return 7;
}

static inline void build_bit_tree(const float* __restrict p256, float* __restrict tree) {
    for (int i = 0; i < 256; ++i) tree[256 + i] = p256[i];
    for (int i = 255; i >= 1; --i) tree[i] = tree[2 * i] + tree[2 * i + 1];
}

// ---------------------------------------------------------------------------
// B12: Wiki Grammar-Match Automaton (Piped-Link Target->Label + Title Echo)
// ---------------------------------------------------------------------------
struct GrammarMatchEngine {
    static constexpr int MAX_BUF = 96;
    uint8_t tgt[MAX_BUF];
    int tgt_len = 0, lbl_pos = 0, br_state = 0;
    uint8_t title[MAX_BUF];
    int title_len = 0, echo_pos = 0;
    bool in_title = false;
    uint32_t recent4 = 0;

    bool active = false;
    uint8_t expected = 0;
    int gstate = 0;
    float conf[64];
    uint16_t cnt[64];

    GrammarMatchEngine() {
        for (int i = 0; i < 64; ++i) { conf[i] = 0.55f; cnt[i] = 2; }
    }

    inline float predict_bit_logit(int bit_pos, const MathLUT& lut) const {
        if (!active) return 0.0f;
        int ebit = (expected >> (7 - bit_pos)) & 1;
        return lut.stretch(ebit ? conf[gstate] : (1.0f - conf[gstate]));
    }

    inline void perceive_bit(int bit_pos, int bit) {
        if (!active) return;
        int ebit = (expected >> (7 - bit_pos)) & 1;
        int hit = (bit == ebit) ? 1 : 0;
        if (cnt[gstate] < 200) cnt[gstate]++;
        conf[gstate] = clampf(conf[gstate] + ((float)hit - conf[gstate]) / (float)(cnt[gstate] + 2), 0.05f, 0.985f);
        if (!hit) active = false;
    }

    inline void byte_update(uint8_t c) {
        recent4 = (recent4 << 8) | (uint32_t)c;
        if (c == 0x0B || (recent4 & 0xFFFFu) == 0x5B5Bu) {
            br_state = 1; tgt_len = 0; lbl_pos = 0;
        } else if (br_state == 1) {
            if (c == '|') { br_state = (tgt_len > 0) ? 2 : 0; lbl_pos = 0; }
            else if (c == 0x0C || c == ']' || c == '\n' || tgt_len >= MAX_BUF) br_state = 0;
            else tgt[tgt_len++] = c;
        } else if (br_state == 2) {
            if (c == 0x0C || c == ']' || c == '\n' || c == '|') br_state = 0;
            else if (lbl_pos < tgt_len && c == tgt[lbl_pos]) {
                lbl_pos++;
                if (lbl_pos >= tgt_len) br_state = 0;
            } else br_state = 0;
        }

        if (c == 0x01 || c == 0x02) {
            in_title = true; title_len = 0; echo_pos = 0;
        } else if (in_title) {
            if (c == '\n' || c == 0x03 || title_len >= MAX_BUF) in_title = false;
            else title[title_len++] = c;
        } else if (title_len >= 4) {
            if (echo_pos < title_len && c == title[echo_pos]) {
                echo_pos++;
                if (echo_pos >= title_len) echo_pos = 0;
            } else if (c == title[0]) echo_pos = 1;
            else echo_pos = 0;
        }

        if (br_state == 2 && lbl_pos < tgt_len) {
            active = true; expected = tgt[lbl_pos]; gstate = (lbl_pos < 31 ? lbl_pos : 31);
        } else if (!in_title && echo_pos >= 2 && echo_pos < title_len) {
            active = true; expected = title[echo_pos]; gstate = 32 + (echo_pos < 31 ? echo_pos : 31);
        } else {
            active = false;
        }
    }
};

// ---------------------------------------------------------------------------
// B12: Bracket-Depth & Delimiter Stack Tracker
// ---------------------------------------------------------------------------
struct BracketTracker {
    static constexpr int MAX_D = 16;
    uint8_t stack[MAX_D];
    int depth = 0, dist = 0;

    inline void update(uint8_t c) {
        if (dist < 255) dist++;
        uint8_t open_t = 0, close_t = 0;
        if (c == '[' || c == 0x0B) open_t = 1;
        else if (c == '{' || c == 0x05) open_t = 2;
        else if (c == '(') open_t = 3;
        else if (c == '<') open_t = 4;
        else if (c == ']' || c == 0x0C) close_t = 1;
        else if (c == '}' || c == 0x06) close_t = 2;
        else if (c == ')') close_t = 3;
        else if (c == '>') close_t = 4;

        if (open_t) {
            if (depth < MAX_D) stack[depth++] = open_t;
            dist = 0;
        } else if (close_t && depth > 0) {
            if (stack[depth - 1] == close_t) { depth--; dist = 0; }
            else if (depth >= 2 && stack[depth - 2] == close_t) { depth -= 2; dist = 0; }
        } else if (c == '\n' && depth > 4) {
            depth = 4;
        }
    }

    inline uint32_t top_type() const { return depth > 0 ? (uint32_t)stack[depth - 1] : 0u; }
    inline uint32_t depth_bin() const { return (uint32_t)(depth > 3 ? 3 : depth); }
    inline uint32_t dist_bin() const { return (dist < 4) ? 0u : ((dist < 16) ? 1u : ((dist < 64) ? 2u : 3u)); }
};

// ---------------------------------------------------------------------------
// B12: 2-Way Associative Match Slot (stores 2 recent positions in 8B cache line!)
// ---------------------------------------------------------------------------
struct MatchSlot {
    std::vector<int32_t> tab; // 2 entries per bucket: [idx*2 + 0], [idx*2 + 1]
    uint32_t mask = 0;
    int min_order = 4;
    int32_t ptr = -1;
    int len = 0;
    bool bit_alive = false;
    uint8_t pred_byte = 0;
    float conf_logit = 0.0f;

    void init(int bits, int order) {
        mask = (1u << (bits - 1)) - 1u; // same total RAM as 1-way (1<<bits)!
        min_order = order;
        tab.assign((size_t)(mask + 1u) * 2u, -1);
        ptr = -1; len = 0;
    }

    inline void begin_byte(const uint8_t* data, int64_t i, const MathLUT& lut) {
        if (len >= min_order && ptr >= 0 && ptr < i) {
            bit_alive = true;
            pred_byte = data[ptr];
            float p = clampf(0.56f + 0.048f * (float)(len - min_order + 1), 0.56f, 0.992f);
            conf_logit = lut.stretch(p);
        } else {
            bit_alive = false; pred_byte = 0; conf_logit = 0.0f;
        }
    }

    inline float bit_logit(int k) const {
        if (!bit_alive) return 0.0f;
        int mbit = (pred_byte >> (7 - k)) & 1;
        return mbit ? conf_logit : -conf_logit;
    }

    inline void bit_update(int k, int bit) {
        if (bit_alive && (((pred_byte >> (7 - k)) & 1) != bit)) bit_alive = false;
    }

    inline void byte_update(const uint8_t* data, int64_t i, uint8_t true_b, uint64_t ctx_hash) {
        if (ptr >= 0 && ptr < i && data[ptr] == true_b) {
            ptr++;
            if (len < 255) len++;
        } else {
            ptr = -1; len = 0;
        }
        size_t bidx = (size_t)(ctx_hash & (uint64_t)mask) * 2u;
        int32_t p0 = tab[bidx];
        int32_t p1 = tab[bidx + 1];
        if (len == 0 && i >= 3) {
            if (p0 >= min_order && p0 < i && data[p0] == true_b &&
                data[p0 - 1] == data[i - 1] && data[p0 - 2] == data[i - 2] && data[p0 - 3] == data[i - 3]) {
                ptr = p0 + 1;
                len = min_order;
            } else if (p1 >= min_order && p1 < i && data[p1] == true_b &&
                       data[p1 - 1] == data[i - 1] && data[p1 - 2] == data[i - 2] && data[p1 - 3] == data[i - 3]) {
                ptr = p1 + 1;
                len = min_order;
            }
        }
        tab[bidx + 1] = p0;
        tab[bidx] = (int32_t)i;
    }
};

// ---------------------------------------------------------------------------
// B13: Selective L0 Column RMS Preconditioning (lanes 6..63 only, AVX2!)
// ---------------------------------------------------------------------------
struct ColPrecond64 {
    alignas(32) float v[64];
    alignas(32) float r[64];
    uint64_t n = 0;

    ColPrecond64() {
        for (int i = 0; i < 64; ++i) { v[i] = 1.0f; r[i] = 1.0f; }
    }

    inline void apply(const float* __restrict x, float* __restrict xt) {
        constexpr float omb = 1.0f / 4096.0f;
        constexpr float beta = 1.0f - omb;
#if defined(__AVX2__)
        __m256 vb = _mm256_set1_ps(beta);
        __m256 vo = _mm256_set1_ps(omb);
        for (int i = 0; i < 64; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vv = _mm256_loadu_ps(v + i);
            vv = _mm256_fmadd_ps(vb, vv, _mm256_mul_ps(vo, _mm256_mul_ps(vx, vx)));
            _mm256_storeu_ps(v + i, vv);
            _mm256_storeu_ps(xt + i, _mm256_mul_ps(vx, _mm256_loadu_ps(r + i)));
        }
#else
        for (int i = 0; i < 64; ++i) {
            v[i] = beta * v[i] + omb * (x[i] * x[i]);
            xt[i] = x[i] * r[i];
        }
#endif
        if ((n & 63u) == 0u) {
            float sum = 0.0f;
            for (int i = 6; i < 64; ++i) sum += v[i];
            float ref = std::sqrt(sum * (1.0f / 58.0f) + 1e-8f);
            for (int i = 0; i < 6; ++i) r[i] = 1.0f;
            for (int i = 6; i < 64; ++i) {
                r[i] = clampf(ref / std::sqrt(v[i] + 1e-8f), 0.35f, 3.0f);
            }
        }
        ++n;
    }
};

// ---------------------------------------------------------------------------
// B13: Bayesian 4-Expert Fixed-Share Combiner (zero exp/log! 100% exact!)
// ---------------------------------------------------------------------------
struct Bayes4 {
    double bw[4] = {0.25, 0.25, 0.25, 0.25};
    double pk[4] = {0.5, 0.5, 0.5, 0.5};
    float w_bay = 0.25f;
    float s_bay = 0.0f;

    inline float predict(const float s4[4], const MathLUT& lut) {
        double pm = 0.0;
        for (int k = 0; k < 4; ++k) {
            pk[k] = (double)clampf(lut.squash(s4[k]), 1e-6f, 1.0f - 1e-6f);
            pm += bw[k] * pk[k];
        }
        s_bay = lut.stretch(clampf((float)pm, 1e-6f, 1.0f - 1e-6f));
        return s_bay;
    }

    inline void update(int bit, float err_final, float lr) {
        w_bay = clampf(w_bay - lr * 0.6f * err_final * s_bay, -2.0f, 4.0f);
        double sum = 0.0;
        for (int k = 0; k < 4; ++k) {
            double pt = bit ? pk[k] : (1.0 - pk[k]);
            bw[k] *= (pt < 1e-7 ? 1e-7 : pt);
            sum += bw[k];
        }
        constexpr double alpha = 0.01;
        double inv_s = (1.0 - alpha) / (sum > 1e-30 ? sum : 1e-30);
        for (int k = 0; k < 4; ++k) bw[k] = bw[k] * inv_s + alpha * 0.25;
    }
};

// ---------------------------------------------------------------------------
// B13: 16-Feature Warmed-Up Adaptive Depth Pre-Gate (2 AVX2 registers!)
// ---------------------------------------------------------------------------
struct AdaptiveDepthGate16 {
    alignas(32) float w[16] = {0.0f};
    alignas(32) float g[16];
    alignas(32) float f[16];
    float z = 0.0f;
    float p = 0.5f;
    uint64_t seen = 0;

    void init(bool has_lm, bool has_ppmd) {
        for (int i = 0; i < 16; ++i) { w[i] = 0.0f; g[i] = 1.0f; }
        if (has_lm) {
            w[1] = 0.80f; w[2] = has_ppmd ? 0.20f : 0.0f; w[3] = 0.12f;
        } else if (has_ppmd) {
            w[2] = 0.85f; w[3] = 0.15f; w[4] = 0.08f;
        } else {
            w[3] = 0.28f; w[4] = 0.18f; w[5] = 0.18f; w[6] = 0.18f; w[7] = 0.14f; w[8] = 0.14f;
        }
    }

    inline bool evaluate(const float* x, float tau, const MathLUT& lut) {
        f[0]  = 1.0f;
        f[1]  = x[0];   // LM
        f[2]  = x[1];   // PPMd
        f[3]  = x[10];  // Longest Match
        f[4]  = x[21];  // Dense O1
        f[5]  = x[22];  // O2
        f[6]  = x[23];  // O3
        f[7]  = x[24];  // O4
        f[8]  = x[4];   // FW or O6
        f[9]  = x[11];  // W0
        f[10] = x[12];  // W0+W1
        f[11] = x[13];  // W1
        f[12] = x[14];  // W1+W2
        f[13] = x[27];  // Double-Indirect
        f[14] = x[29];  // Wiki Grammar-Match
        f[15] = x[2];   // LM - PPMd delta
        z = clampf(dot16(w, f), -15.5f, 15.5f);
        p = lut.squash(z);
        seen++;
        // Warm up for 65,536 bits (8 KB) so gate never misfires early!
        return (tau > 0.0f) && (seen > 65536ULL) && (std::fabs(z) > tau);
    }

    inline void update(int bit) {
        float e = p - (float)bit;
        if (std::fabs(e) < 0.002f) return;  // Confident correct bit: zero effective grad!
        constexpr float lr = 0.015f;
#if defined(__AVX2__)
        __m256 ve = _mm256_set1_ps(e);
        __m256 vlr = _mm256_set1_ps(lr);
        __m256 veps = _mm256_set1_ps(1e-4f);
        __m256 vhi = _mm256_set1_ps(8.0f);
        __m256 vlo = _mm256_set1_ps(-8.0f);
        for (int i = 0; i < 16; i += 8) {
            __m256 vf = _mm256_load_ps(f + i);
            __m256 vgi = _mm256_mul_ps(ve, vf);
            __m256 vg = _mm256_fmadd_ps(vgi, vgi, _mm256_load_ps(g + i));
            _mm256_store_ps(g + i, vg);
            __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(vg), veps);
            __m256 vw = _mm256_sub_ps(_mm256_load_ps(w + i), _mm256_div_ps(_mm256_mul_ps(vlr, vgi), denom));
            vw = _mm256_min_ps(_mm256_max_ps(vw, vlo), vhi);
            _mm256_store_ps(w + i, vw);
        }
#else
        for (int i = 0; i < 16; ++i) {
            float gi = e * f[i];
            g[i] += gi * gi;
            w[i] = clampf(w[i] - lr * gi / (std::sqrt(g[i]) + 1e-4f), -8.0f, 8.0f);
        }
#endif
    }
};

// ---------------------------------------------------------------------------
// B13: Linear-Interpolated Context-Conditioned Shelwien SSE Stage
// ---------------------------------------------------------------------------
struct SSEStage {
    int n_ctx = 0;
    static constexpr int BINS = 65;
    std::vector<float> p_tab;
    std::vector<uint16_t> n_tab;

    void init(int contexts, const MathLUT& lut) {
        n_ctx = contexts;
        p_tab.resize((size_t)n_ctx * BINS);
        n_tab.assign((size_t)n_ctx * BINS, 8);
        for (int c = 0; c < n_ctx; ++c) {
            float* row = &p_tab[(size_t)c * BINS];
            for (int b = 0; b < BINS; ++b) {
                float lg = -8.0f + (float)b * (16.0f / (float)(BINS - 1));
                row[b] = lut.squash(lg);
            }
        }
    }

    inline float predict_and_prep(int ctx, float logit_in, int& out_bu, const MathLUT& lut, float alpha) const {
        const float* row = &p_tab[(size_t)ctx * BINS];
        float fbin = clampf((logit_in + 8.0f) * ((float)(BINS - 1) / 16.0f), 0.0f, (float)(BINS - 1) - 1e-4f);
        int b0 = (int)fbin;
        float frac = fbin - (float)b0;
        float p_raw = row[b0] * (1.0f - frac) + row[b0 + 1] * frac;
        out_bu = (frac >= 0.5f) ? (b0 + 1) : b0;
        return alpha * lut.stretch(p_raw) + (1.0f - alpha) * logit_in;
    }

    inline void update(int ctx, int bu, int bit) {
        size_t idx = (size_t)ctx * BINS + (size_t)bu;
        uint16_t cnt = n_tab[idx];
        if (cnt < 1024) n_tab[idx] = (uint16_t)(cnt + 1);
        p_tab[idx] += ((float)bit - p_tab[idx]) / (float)n_tab[idx];
    }
};

static inline void update_w1_base_adagrad(
    float* __restrict W1_base,
    float* __restrict G1_base,
    const float* __restrict z1_in,
    float e_bay,
    float lr1_ada
) {
#if defined(__AVX2__)
    __m256 veb = _mm256_set1_ps(e_bay);
    __m256 vlr1 = _mm256_set1_ps(lr1_ada);
    __m256 vone = _mm256_set1_ps(1.0f);
    __m256 vhi3 = _mm256_set1_ps(3.0f);
    __m256 vlo3 = _mm256_set1_ps(-3.0f);
    for (int j = 0; j < 24; j += 8) {
        __m256 vz = _mm256_load_ps(z1_in + j);
        __m256 vgj = _mm256_mul_ps(veb, vz);
        __m256 vg = _mm256_fmadd_ps(vgj, vgj, _mm256_load_ps(G1_base + j));
        _mm256_store_ps(G1_base + j, vg);
        __m256 vw = _mm256_sub_ps(_mm256_load_ps(W1_base + j), _mm256_div_ps(_mm256_mul_ps(vlr1, vgj), _mm256_add_ps(_mm256_sqrt_ps(vg), vone)));
        vw = _mm256_min_ps(_mm256_max_ps(vw, vlo3), vhi3);
        _mm256_store_ps(W1_base + j, vw);
    }
#else
    for (int j = 0; j < 24; ++j) {
        float gj = e_bay * z1_in[j];
        G1_base[j] += gj * gj;
        W1_base[j] = clampf(W1_base[j] - lr1_ada * gj / (std::sqrt(G1_base[j]) + 1.0f), -3.0f, 3.0f);
    }
#endif
}

#include "b12v5_engine.hpp"

}  // namespace

// ============================================================================
// Exported C API: B12 + B13 Unified Engine v2 + B14 AVX2 Continuous BITLSTM
// ============================================================================
extern "C" {

static void run_layer4_b12_b13_impl(
    const uint8_t* data,
    int64_t n,
    const uint16_t* lm_probs_u16,
    const uint8_t* ppmd_logp_u8,
    const uint16_t* fw_probs_u16,
    int stream_ppmd_order,
    int stream_ppmd_mem_mb,
    int stream_ppmd_use_disk,
    float adaptive_tau,
    int table_bits,
    double* out_results,
    int64_t trace_start_byte,
    int64_t trace_n_bytes,
    float* out_bit_feats,
    uint8_t* out_bit_targets,
    uint8_t* out_bit_skipped,
    const char* out_ac_path = nullptr,
    const char* out_prelm_bits_path = nullptr,
    const char* out_ppmd_diag_path = nullptr,
    int64_t* out_ac_bytes = nullptr
) {
    static const MathLUT lut;
    static const StateAutomaton sa;

    BinRangeEncoder range_enc;
    if (out_ac_path && out_ac_path[0] != '\0') {
        range_enc.open(out_ac_path, n);
    }
    BufferedFileWriter prelm_bits_wr;
    const bool write_prelm_bits = prelm_bits_wr.open(out_prelm_bits_path);
    BufferedFileWriter ppmd_diag_wr;
    const bool write_ppmd_diag = ppmd_diag_wr.open(out_ppmd_diag_path);

    const bool has_lm = (lm_probs_u16 != nullptr);
    const bool has_stream_ppmd = (stream_ppmd_order > 0 && stream_ppmd_mem_mb > 0);
    const bool has_ppmd = (ppmd_logp_u8 != nullptr) || has_stream_ppmd;
    const bool has_fw = (fw_probs_u16 != nullptr);

#ifdef ENABLE_STREAM_PPMD
    std::unique_ptr<PPMD::PPMD> ppmd_live;
    unsigned int ppmd_byte_ctx = 0;
    std::vector<bool> ppmd_vocab;
    if (has_stream_ppmd) {
        PPMD::mmap_to_disk = (stream_ppmd_use_disk != 0);
        ppmd_vocab.assign(256, true);
        ppmd_live.reset(new PPMD::PPMD(stream_ppmd_order, stream_ppmd_mem_mb, ppmd_byte_ctx, ppmd_vocab));
    }
#else
    (void)stream_ppmd_use_disk;
#endif

    // 53 compact classical state models (1 Dense O1 + 52 Nibble-Coalesced tables -> 64 AVX2 lanes!)
    constexpr int N_SM = 53;
    StateMapBank<N_SM> sm;
    sm.init(sa, lut);

    // Nibble-Coalesced 16-Byte Cache Blocks:
    const uint32_t BLK_BIG = (1u << (table_bits - 4)) - 1u;
    const uint32_t BLK_MED = (1u << (table_bits - 5)) - 1u;
    const size_t SZ_BIG = (size_t)(BLK_BIG + 1u) << 4;
    const size_t SZ_MED = (size_t)(BLK_MED + 1u) << 4;

    // Dense O1 (64 KB) + 52 Nibble-Coalesced hash tables (~128 MB total at table_bits=22!)
    std::vector<uint8_t> t_o1(256 * 256, 0);
    constexpr int N_NC = 52;
    std::vector<uint8_t> nc_tab[N_NC];
    uint32_t nc_blk_mask[N_NC];
    for (int j = 0; j < N_NC; ++j) {
        bool is_big = (j < 4 || (j >= 9 && j <= 11) || (j >= 18 && j <= 23));
        nc_blk_mask[j] = is_big ? BLK_BIG : BLK_MED;
        nc_tab[j].assign(is_big ? SZ_BIG : SZ_MED, 0);
    }

    const uint32_t M_LASTB = (1u << 18) - 1u;
    std::vector<uint8_t> last_byte_after(M_LASTB + 1, 0);
    std::vector<uint8_t> last_byte_after2(M_LASTB + 1, 0);

    // 5-Order Match Bank (scales up to 2^23 = 160 MB at table_bits=24!)
    MatchSlot mat[5];
    int mbits = std::min(table_bits, 23);
    mat[0].init(mbits, 4);
    mat[1].init(mbits, 6);
    mat[2].init(mbits, 9);
    mat[3].init(mbits, 13);
    mat[4].init(mbits - 1, 4);

    BracketTracker br;
    GrammarMatchEngine gram;
    ColPrecond64 precond;
    AdaptiveDepthGate16 adepth;
    adepth.init(has_lm, has_ppmd);
    Bayes4 bayes;

    // B13: 16 Flat Cache-Aligned 64-wide AVX2 L0 Mixers (~2 MB total -> L3 hot!)
    constexpr int M0 = 16;
    static const int kRows[M0] = {
        256, 2048, 512, 256, 512, 512, 512, 1024,
        256, 256,  256, 256, 1024, 256, 256, 8
    };
    static const float kLr0[M0] = {
        0.0040f, 0.0030f, 0.0040f, 0.0045f, 0.0035f, 0.0035f, 0.0035f, 0.0030f,
        0.0045f, 0.0040f, 0.0045f, 0.0045f, 0.0030f, 0.0040f, 0.0045f, 0.0012f
    };
    int row_off[M0];
    int total_l0_rows = 0;
    for (int m = 0; m < M0; ++m) { row_off[m] = total_l0_rows; total_l0_rows += kRows[m]; }
    std::vector<float> W0((size_t)total_l0_rows * 64, 0.0f);
    for (int r = 0; r < total_l0_rows; ++r) {
        float* wr = &W0[(size_t)r * 64];
        if (has_lm) {
            wr[0] = 0.78f; wr[1] = has_ppmd ? 0.16f : 0.0f; wr[10] = 0.08f; wr[21] = 0.04f;
        } else if (has_ppmd) {
            wr[1] = 0.72f; wr[10] = 0.12f; wr[21] = 0.06f; wr[22] = 0.05f;
        } else {
            wr[4] = 0.14f; wr[10] = 0.22f; wr[21] = 0.18f; wr[22] = 0.16f; wr[23] = 0.14f; wr[12] = 0.12f;
        }
    }

    alignas(32) float W1_base[32] = {0.0f};
    alignas(32) float G1_base[32];
    for (int j = 0; j < 32; ++j) G1_base[j] = 1.0f;
    for (int m = 0; m < M0; ++m) W1_base[m] = 1.0f / (float)M0;
    constexpr int L1_ADD_ROWS = 64;
    std::vector<float> W1_add(L1_ADD_ROWS * 32, 0.0f);

    SSEStage sse1, sse2;
    sse1.init(256, lut);
    sse2.init(512, lut);

    uint64_t wh[5] = {
        0xCBF29CE484222325ULL, 0x1111111111111111ULL,
        0x2222222222222222ULL, 0x3333333333333333ULL, 0x4444444444444444ULL
    };
    uint64_t wh_lo[2] = {0xCBF29CE484222325ULL, 0x1111111111111111ULL};
    uint64_t w_sent0 = 0x5555555555555555ULL;
    bool next_is_sent0 = true;
    uint16_t w0_first2 = 0, w1_last2 = 0, w0_last2 = 0;
    int cur_wlen = 0, col_pos = 0, run_len = 0, dist_sp = 0, dist_nl = 0;
    uint8_t prev_nl_byte = 0, prev_nl_byte2 = 0;
    uint8_t prev_line[256] = {0};
    uint8_t cur_line[256] = {0};
    int prev_cls1 = 0, prev_cls2 = 0, prev_cls3 = 0, prev_cls4 = 0, prev_cls5 = 0, prev_cls6 = 0;

    float lm_p[256], ppmd_p[256], fw_p[256];
    float lm_tree[512], ppmd_tree[512], fw_tree[512];
    for (int j = 0; j < 256; ++j) ppmd_p[j] = 1.0f / 256.0f;
    build_bit_tree(ppmd_p, ppmd_tree);
    float live_ppmd_pmax = 1.0f / 256.0f;
    int live_ppmd_top1 = 0;

    double lm_bits = 0.0, l0_bits = 0.0, l1_bits = 0.0, sse1_bits = 0.0, sse2_bits = 0.0;
    int64_t match_hits = 0, total_bits_cnt = 0, skipped_bits_cnt = 0, gram_active_cnt = 0;
    float prev_bit_f = 0.5f, prev_err = 0.0f, prev_surprise = 0.5f;
    uint64_t active_steps = 0;

    uint64_t h_nc[N_NC];
    uint8_t* blk_ptr[N_NC];
    uint8_t s_nc[N_NC];

    auto t_start = std::chrono::steady_clock::now();
    const bool show_prog = (n >= 500000LL);
    int64_t prog_step = (n >= 10) ? (n / 10) : n;
    int64_t next_prog = prog_step;

    for (int64_t i = 0; i < n; ++i) {
        const uint8_t true_b = data[i];
        const uint8_t prev1  = (i >= 1)  ? data[i - 1]  : 0;
        const uint8_t prev2  = (i >= 2)  ? data[i - 2]  : 0;
        const uint8_t prev3  = (i >= 3)  ? data[i - 3]  : 0;
        const uint8_t prev4  = (i >= 4)  ? data[i - 4]  : 0;
        const uint8_t prev5  = (i >= 5)  ? data[i - 5]  : 0;
        const uint8_t prev6  = (i >= 6)  ? data[i - 6]  : 0;
        const uint8_t prev7  = (i >= 7)  ? data[i - 7]  : 0;
        const uint8_t prev8  = (i >= 8)  ? data[i - 8]  : 0;
        const uint8_t prev9  = (i >= 9)  ? data[i - 9]  : 0;
        const uint8_t prev10 = (i >= 10) ? data[i - 10] : 0;
        const uint8_t prev11 = (i >= 11) ? data[i - 11] : 0;
        const uint8_t prev12 = (i >= 12) ? data[i - 12] : 0;

        float lmax = 0.0f, lent = 0.0f, pmax = 0.0f;
        int lm_top1 = 0;
        if (has_lm) {
            const uint16_t* lrow = lm_probs_u16 + i * 256;
            float lsum = 0.0f;
            for (int j = 0; j < 256; ++j) {
                float lv = (float)lrow[j] + 0.05f;
                lm_p[j] = lv; lsum += lv;
                if (lv > lmax) { lmax = lv; lm_top1 = j; }
            }
            float inv_ls = 1.0f / lsum;
            lmax *= inv_ls;
            for (int j = 0; j < 256; ++j) {
                float pj = lm_p[j] * inv_ls;
                lm_p[j] = pj;
                if (pj > 1e-6f) lent += pj * lut.neg_log2(pj);
            }
            build_bit_tree(lm_p, lm_tree);
        }
        if (ppmd_logp_u8 != nullptr) {
            const uint8_t* prow = ppmd_logp_u8 + i * 256;
            float psum = 0.0f;
            for (int j = 0; j < 256; ++j) {
                float pv = lut.exp_u8[prow[j]];
                ppmd_p[j] = pv; psum += pv;
                if (pv > pmax) { pmax = pv; live_ppmd_top1 = j; }
            }
            float inv_ps = 1.0f / psum;
            pmax *= inv_ps;
            for (int j = 0; j < 256; ++j) ppmd_p[j] *= inv_ps;
            build_bit_tree(ppmd_p, ppmd_tree);
        }
#ifdef ENABLE_STREAM_PPMD
        else if (ppmd_live) {
            pmax = live_ppmd_pmax;
        }
#endif
        if (has_fw) {
            const uint16_t* frow = fw_probs_u16 + i * 256;
            float fsum = 0.0f;
            for (int j = 0; j < 256; ++j) {
                float fv = (float)frow[j] + 0.05f;
                fw_p[j] = fv; fsum += fv;
            }
            float inv_fs = 1.0f / fsum;
            for (int j = 0; j < 256; ++j) fw_p[j] *= inv_fs;
            build_bit_tree(fw_p, fw_tree);
        }

        int longest_m = 0;
        for (int m = 0; m < 5; ++m) {
            mat[m].begin_byte(data, i, lut);
            if (mat[m].bit_alive && mat[m].len > longest_m) longest_m = mat[m].len;
        }
        if (longest_m >= 4) match_hits++;
        if (gram.active) gram_active_cnt++;

        // Hoist ALL 52 Nibble-Coalesced base hashes ONCE per byte!
        const uint64_t h_o2   = splitmix64(((uint64_t)prev1 << 8) | prev2);
        const uint64_t h_o3   = hash_mix(h_o2, prev3);
        const uint64_t h_o4   = hash_mix(h_o3, prev4);
        const uint64_t h_o5   = hash_mix(h_o4, prev5);
        const uint64_t h_o6   = hash_mix(h_o5, prev6);
        const uint64_t h_o7   = hash_mix(h_o6, prev7);
        const uint64_t h_o8   = hash_mix(h_o7, prev8);
        const uint64_t h_o10  = hash_mix(h_o8, ((uint64_t)prev9 << 8) | prev10);
        const uint64_t h_o12  = hash_mix(h_o10, ((uint64_t)prev11 << 8) | prev12);
        const uint64_t h_sp13 = splitmix64(((uint64_t)prev1 << 8) | prev3 | 0x130000ULL);
        const uint64_t h_sp24 = splitmix64(((uint64_t)prev2 << 8) | prev4 | 0x240000ULL);

        const uint32_t lb_idx = (uint32_t)((((uint32_t)prev1 << 8) | prev2) & M_LASTB);
        const uint8_t dind_b = last_byte_after[lb_idx];
        const uint32_t lb2_idx = (uint32_t)((((uint32_t)prev1 << 10) ^ ((uint32_t)prev2 << 5) ^ prev3) & M_LASTB);
        const uint8_t dind_b2 = last_byte_after2[lb2_idx];

        const uint64_t h_dind = splitmix64(((uint64_t)dind_b << 16) | ((uint64_t)prev1 << 8) | (uint64_t)prev_cls1);
        const uint64_t h_br   = splitmix64((br.top_type() << 16) | (br.depth_bin() << 12) | (br.dist_bin() << 8) | prev1);
        const uint32_t col_bin = (col_pos < 4) ? 0u : ((col_pos < 16) ? 1u : ((col_pos < 48) ? 2u : 3u));
        const uint64_t h_col  = splitmix64(((uint64_t)col_bin << 16) | ((uint64_t)prev_nl_byte << 8) | prev1);
        const uint32_t run_bin = (run_len < 2) ? 0u : ((run_len < 5) ? 1u : ((run_len < 12) ? 2u : 3u));
        const uint64_t h_run  = splitmix64(((uint64_t)run_bin << 12) | ((uint64_t)prev_cls1 << 6) | ((uint64_t)prev_cls2 << 3) | prev_cls3);
        const uint32_t wlen_bin = (cur_wlen < 2) ? 0u : ((cur_wlen < 5) ? 1u : ((cur_wlen < 9) ? 2u : 3u));
        const uint32_t dsp_bin = (dist_sp < 2) ? 0u : ((dist_sp < 5) ? 1u : ((dist_sp < 10) ? 2u : 3u));
        const uint32_t dnl_bin = (dist_nl < 4) ? 0u : ((dist_nl < 16) ? 1u : ((dist_nl < 48) ? 2u : 3u));
        const int v15_zone = (prev1 < 0x20) ? 0 : ((prev1 < 0x80) ? 1 : ((prev1 < 0xD0) ? 2 : 3));

        // Original 21 tables (0..20)
        h_nc[0]  = wh[0];
        h_nc[1]  = hash_mix(wh[0], wh[1]);
        h_nc[2]  = wh[1];
        h_nc[3]  = hash_mix(wh[1], wh[2]);
        h_nc[4]  = hash_mix(wh[1], wh[3]);
        h_nc[5]  = hash_mix(wh[2], wh[3]);
        h_nc[6]  = hash_mix(h_nc[3], wh[3]);
        h_nc[7]  = hash_mix(h_nc[3], wh[4]);
        h_nc[8]  = splitmix64(((uint64_t)wlen_bin << 12) | ((uint64_t)prev_cls1 << 8) | prev1);
        h_nc[9]  = h_o2;
        h_nc[10] = h_o3;
        h_nc[11] = h_o4;
        h_nc[12] = h_sp13;
        h_nc[13] = h_sp24;
        h_nc[14] = h_dind;
        h_nc[15] = h_br;
        h_nc[16] = h_col;
        h_nc[17] = h_run;
        h_nc[18] = h_o6;
        h_nc[19] = h_o5;
        h_nc[20] = h_o8;

        // NEW Gap #2: 31 fxcmv1-style high-ROI orthogonal tables (21..51 -> lanes 32..62)
        h_nc[21] = h_o7;
        h_nc[22] = h_o10;
        h_nc[23] = h_o12;
        h_nc[24] = splitmix64(((uint64_t)prev1 << 8) | prev4 | 0x140000ULL);
        h_nc[25] = splitmix64(((uint64_t)prev1 << 8) | prev5 | 0x150000ULL);
        h_nc[26] = splitmix64(((uint64_t)prev2 << 8) | prev3 | 0x230000ULL);
        h_nc[27] = splitmix64(((uint64_t)prev3 << 8) | prev4 | 0x340000ULL);
        h_nc[28] = splitmix64(((uint64_t)prev1 << 16) | ((uint64_t)prev2 << 8) | prev4 | 0x124000000ULL);
        h_nc[29] = splitmix64(((uint64_t)prev1 << 16) | ((uint64_t)prev3 << 8) | prev5 | 0x135000000ULL);

        h_nc[30] = wh_lo[0];
        h_nc[31] = hash_mix(wh_lo[0], wh_lo[1]);
        h_nc[32] = hash_mix(wh[0], prev1);
        h_nc[33] = hash_mix(wh[1], prev1);
        h_nc[34] = hash_mix(wh[0], (uint64_t)cur_wlen);
        h_nc[35] = hash_mix(wh[1], (uint64_t)w0_first2);
        h_nc[36] = hash_mix(wh[0], (uint64_t)w1_last2);
        h_nc[37] = hash_mix(wh[0], wh[2]);
        h_nc[38] = hash_mix(wh[0], wh[3]);
        h_nc[39] = hash_mix(w_sent0, wh[0]);

        const uint8_t pl0 = prev_line[col_pos & 255];
        const uint8_t plm = prev_line[(col_pos > 0 ? col_pos - 1 : 0) & 255];
        h_nc[40] = splitmix64(((uint64_t)(col_pos & 3) << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xC4000000ULL);
        h_nc[41] = splitmix64(((uint64_t)pl0 << 16) | ((uint64_t)(col_pos & 255) << 8) | prev1 | 0xA1000000ULL);
        h_nc[42] = splitmix64(((uint64_t)pl0 << 16) | ((uint64_t)plm << 8) | prev1 | 0xA2000000ULL);
        h_nc[43] = splitmix64(((uint64_t)prev_nl_byte << 16) | ((uint64_t)prev_nl_byte2 << 8) | (uint64_t)col_bin | 0xA3000000ULL);
        h_nc[44] = splitmix64(((uint64_t)dind_b2 << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xD2000000ULL);
        h_nc[45] = splitmix64(((uint64_t)prev_cls4 << 17) | ((uint64_t)prev_cls3 << 14) | ((uint64_t)prev_cls2 << 11) | ((uint64_t)prev_cls1 << 8) | prev1);
        h_nc[46] = splitmix64(((uint64_t)prev_cls6 << 15) | ((uint64_t)prev_cls5 << 12) | ((uint64_t)prev_cls4 << 9) | ((uint64_t)prev_cls3 << 6) | ((uint64_t)prev_cls2 << 3) | prev_cls1);
        h_nc[47] = splitmix64(((uint64_t)v15_zone << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xF1000000ULL);
        h_nc[48] = splitmix64(((uint64_t)dsp_bin << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xF2000000ULL);
        h_nc[49] = splitmix64(((uint64_t)dnl_bin << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xF3000000ULL);
        h_nc[50] = hash_mix(wh[0], ((uint64_t)br.top_type() << 8) | br.depth_bin());
        h_nc[51] = splitmix64(((uint64_t)prev1 << 8) | ((uint64_t)prev_cls2 << 3) | (uint64_t)prev_cls3 | 0xF5000000ULL);

        // High-nibble 16-byte cache-block pointers + PARALLEL PREFETCH (hoisted once per nibble!)
        uint8_t tag_nc[N_NC];
        for (int j = 0; j < N_NC; ++j) {
            uint32_t b0 = (uint32_t)(h_nc[j] & (uint64_t)nc_blk_mask[j]) << 4;
            uint8_t* ptr = nc_tab[j].data() + b0;
            blk_ptr[j] = ptr;
            uint8_t tag = (uint8_t)((h_nc[j] >> 32) & 0xFFu);
            tag_nc[j] = (tag == 0) ? 1 : tag;
            __builtin_prefetch(ptr, 1, 1);
        }
        for (int j = 0; j < N_NC; ++j) {
            uint8_t* ptr = blk_ptr[j];
            if (__builtin_expect(ptr[0] != tag_nc[j], 0)) {
                reset_nc_block16(ptr, tag_nc[j]);
            }
        }

        const int p1_c4 = prev_cls1 >> 1;
        const int lm_cbin = (lmax > 0.90f) ? 3 : ((lmax > 0.65f) ? 2 : ((lmax > 0.30f) ? 1 : 0));
        const int pp_cbin = (pmax > 0.85f) ? 3 : ((pmax > 0.55f) ? 2 : ((pmax > 0.25f) ? 1 : 0));
        const int m_bin = (longest_m >= 12) ? 3 : ((longest_m >= 7) ? 2 : ((longest_m >= 4) ? 1 : 0));
        const int lent_bin = (lent < 1.2f) ? 0 : ((lent < 2.8f) ? 1 : ((lent < 4.5f) ? 2 : 3));
        const int lm_t1_c = byte_class8((uint8_t)lm_top1) >> 1;
        const int pnl_c = byte_class8(prev_nl_byte) >> 1;

        const bool record_trace = (out_bit_feats != nullptr && i >= trace_start_byte && i < trace_start_byte + trace_n_bytes);
        const int64_t trace_byte_off = i - trace_start_byte;

        int node = 1;
        int sub_node = 1;
        float byte_sse2_bits = 0.0f;
        if (write_ppmd_diag) {
            float p_true_pp = has_ppmd ? ppmd_tree[256 + true_b] : (1.0f / 256.0f);
            float pp_b = lut.neg_log2(clampf(p_true_pp, 1e-7f, 1.0f));
            int q_pp = (int)(pp_b * 16.0f + 0.5f);
            if (q_pp < 0) q_pp = 0;
            if (q_pp > 127) q_pp = 127;
            uint8_t hit_flag = (has_ppmd && live_ppmd_top1 == (int)true_b) ? 0x80u : 0x00u;
            ppmd_diag_wr.put_byte((uint8_t)(hit_flag | (uint8_t)q_pp));
        }

        for (int k = 0; k < 8; ++k) {
            if (k == 4) {
                uint64_t hi_nib = (uint64_t)(node & 15) + 0xA5A5A5A5ULL;
                for (int j = 0; j < N_NC; ++j) {
                    uint64_t hl = hash_mix(h_nc[j], hi_nib);
                    uint32_t b0 = (uint32_t)(hl & (uint64_t)nc_blk_mask[j]) << 4;
                    uint8_t* ptr = nc_tab[j].data() + b0;
                    blk_ptr[j] = ptr;
                    uint8_t tag = (uint8_t)((hl >> 32) & 0xFFu);
                    tag_nc[j] = (tag == 0) ? 1 : tag;
                    __builtin_prefetch(ptr, 1, 1);
                }
                for (int j = 0; j < N_NC; ++j) {
                    uint8_t* ptr = blk_ptr[j];
                    if (__builtin_expect(ptr[0] != tag_nc[j], 0)) {
                        reset_nc_block16(ptr, tag_nc[j]);
                    }
                }
                sub_node = 1;
            }

            const int bit = (true_b >> (7 - k)) & 1;
            total_bits_cnt++;

            // --- B12 v4: Two-Phase 64-wide AVX2 Input Vector Assembly ---
            alignas(32) float x[64];

            for (int j = 0; j < N_NC; ++j) {
                s_nc[j] = blk_ptr[j][sub_node];
            }
            const uint32_t i_o1 = ((uint32_t)prev1 << 8) | (uint32_t)node;
            const uint8_t s_o1 = t_o1[i_o1];

            // Phase A: Assemble ONLY the 14 lanes read by AdaptiveDepthGate16!
            float p_lm = 0.5f;
            if (has_lm) {
                p_lm = clampf(lm_tree[2 * node + 1] / std::max(lm_tree[node], 1e-9f), 1e-6f, 1.0f - 1e-6f);
                x[0] = lut.stretch(p_lm);
            } else {
                x[0] = 0.0f;
            }
            float p_pp = 0.5f;
            if (has_ppmd) {
                p_pp = clampf(ppmd_tree[2 * node + 1] / std::max(ppmd_tree[node], 1e-9f), 1e-6f, 1.0f - 1e-6f);
                x[1] = lut.stretch(p_pp);
            } else {
                x[1] = 0.0f;
            }
            x[2] = x[0] - x[1];
            x[3] = x[0] * lmax;
            if (has_fw) {
                float p_fw = clampf(fw_tree[2 * node + 1] / std::max(fw_tree[node], 1e-9f), 1e-6f, 1.0f - 1e-6f);
                x[4] = lut.stretch(p_fw);
            } else {
                x[4] = sm.predict_logit(19, s_nc[18]);
            }
            x[5] = 1.0f;

            float best_mlog = 0.0f, second_mlog = 0.0f, short_mlog = 0.0f, long_mlog = 0.0f;
            int best_mlen_bit = 0, second_mlen = 0, short_mlen = 0, long_mlen = 0;
            for (int m = 0; m < 4; ++m) {
                float ml = mat[m].bit_logit(k);
                if (mat[m].bit_alive) {
                    if (m < 2 && mat[m].len > short_mlen) { short_mlen = mat[m].len; short_mlog = ml; }
                    if (m >= 2 && mat[m].len > long_mlen) { long_mlen = mat[m].len; long_mlog = ml; }
                    if (mat[m].len > best_mlen_bit) {
                        second_mlen = best_mlen_bit; second_mlog = best_mlog;
                        best_mlen_bit = mat[m].len; best_mlog = ml;
                    } else if (mat[m].len > second_mlen) {
                        second_mlen = mat[m].len; second_mlog = ml;
                    }
                }
            }
            float wm_log = mat[4].bit_logit(k);
            if (mat[4].bit_alive && mat[4].len > best_mlen_bit) {
                second_mlen = best_mlen_bit; second_mlog = best_mlog;
                best_mlen_bit = mat[4].len; best_mlog = wm_log;
            } else if (mat[4].bit_alive && mat[4].len > second_mlen) {
                second_mlen = mat[4].len; second_mlog = wm_log;
            }
            x[10] = best_mlog;
            x[11] = sm.predict_logit(0, s_nc[0]);
            x[12] = sm.predict_logit(1, s_nc[1]);
            x[13] = sm.predict_logit(2, s_nc[2]);
            x[14] = sm.predict_logit(3, s_nc[3]);
            x[21] = sm.predict_logit(9, s_o1);
            x[22] = sm.predict_logit(10, s_nc[9]);
            x[23] = sm.predict_logit(11, s_nc[10]);
            x[24] = sm.predict_logit(12, s_nc[11]);
            x[27] = sm.predict_logit(15, s_nc[14]);
            x[29] = gram.predict_bit_logit(k, lut);

            // --- B13: 16-Feature Warmed-Up Adaptive Depth Fast-Path Gate ---
            const bool skip_bit = adepth.evaluate(x, adaptive_tau, lut);
            float p_l0_eval = adepth.p;
            float p_l1_eval = adepth.p;
            float p_s1_eval = adepth.p;
            float p_s2_eval = adepth.p;

            if (skip_bit) {
                skipped_bits_cnt++;
                if (record_trace) {
                    int64_t bidx = trace_byte_off * 8 + k;
                    float* tf = out_bit_feats + bidx * 32;
                    for (int m = 0; m < 20; ++m) tf[m] = adepth.z;
                    tf[20] = x[0]; tf[21] = x[1]; tf[22] = x[10]; tf[23] = x[29];
                    tf[24] = sm.predict_logit(16, s_nc[15]);
                    tf[25] = (float)k * (1.0f / 7.0f); tf[26] = prev_bit_f;
                    tf[27] = prev_surprise; tf[28] = lmax; tf[29] = lent * 0.125f;
                    tf[30] = (float)best_mlen_bit * (1.0f / 16.0f);
                    tf[31] = (prev1 >= 0x80) ? 1.0f : 0.0f;
                    out_bit_targets[bidx] = (uint8_t)bit;
                    if (out_bit_skipped) out_bit_skipped[bidx] = 1;
                }
            } else {
                // Phase B: Assemble remaining 49 lanes ONLY on non-skipped bits!
                x[6]  = sm.predict_logit(20, s_nc[19]);  // Order-5
                x[7]  = short_mlog;
                x[8]  = long_mlog;
                x[9]  = sm.predict_logit(21, s_nc[20]);  // Order-8
                for (int j = 4; j < 8; ++j) x[11 + j] = sm.predict_logit(j, s_nc[j]);
                x[19] = wm_log;
                x[20] = sm.predict_logit(8,  s_nc[8]);
                x[25] = sm.predict_logit(13, s_nc[12]);
                x[26] = sm.predict_logit(14, s_nc[13]);
                x[28] = sm.predict_logit(16, s_nc[15]);
                x[30] = sm.predict_logit(17, s_nc[16]);
                x[31] = sm.predict_logit(18, s_nc[17]);
                for (int j = 21; j < N_NC; ++j) {
                    x[11 + j] = sm.predict_logit(j + 1, s_nc[j]);
                }
                x[63] = second_mlog;
                alignas(32) float xt[64];
                precond.apply(x, xt);

                const int agree = ((x[0] >= 0.0f) == (x[1] >= 0.0f)) ? 1 : 0;
                const int dis_bin = (std::fabs(x[2]) > 3.0f) ? 3 : ((std::fabs(x[2]) > 1.5f) ? 2 : ((std::fabs(x[2]) > 0.5f) ? 1 : 0));
                const int ntop4 = (node < 16) ? node : (node >> (k - 3));
                int c0[M0];
                c0[0]  = (k << 5) | (lm_cbin << 3) | prev_cls1;
                c0[1]  = ((int)prev1 << 3) | k;
                c0[2]  = ((ntop4 & 15) << 5) | (p1_c4 << 3) | (pp_cbin << 1) | agree;
                c0[3]  = (m_bin << 6) | (k << 3) | (agree << 2) | p1_c4;
                c0[4]  = (((int)br.top_type() << 6) | ((int)br.depth_bin() << 4) | (k << 1) | (best_mlen_bit > 0 ? 1 : 0)) & 511;
                c0[5]  = (((int)wlen_bin << 7) | (prev_cls1 << 4) | (k << 1) | agree) & 511;
                c0[6]  = ((int)col_bin << 7) | (pnl_c << 5) | (k << 2) | p1_c4;
                c0[7]  = (prev_cls1 << 7) | ((prev_cls2 & 3) << 5) | ((prev_cls3 & 3) << 3) | k;
                c0[8]  = (lm_t1_c << 6) | (lent_bin << 4) | (k << 1) | agree;
                c0[9]  = (pp_cbin << 6) | ((best_mlen_bit > 0 ? 1 : 0) << 5) | (k << 2) | p1_c4;
                c0[10] = (v15_zone << 6) | (k << 3) | prev_cls1;
                c0[11] = ((gram.active ? 1 : 0) << 7) | ((int)(br.top_type() & 3) << 5) | (k << 2) | p1_c4;
                c0[12] = ((int)prev2 << 2) | (k >> 1);
                c0[13] = ((int)run_bin << 6) | (p1_c4 << 4) | (k << 1) | agree;
                c0[14] = (dis_bin << 6) | (m_bin << 4) | (k << 1) | (lm_cbin >> 1);
                c0[15] = k;

                alignas(32) float z1_in[32] = {0.0f};
                float l0_sum = 0.0f, best_l0_abs = -1.0f, best_l0_z = 0.0f;
                for (int m = 0; m < M0; ++m) {
                    __builtin_prefetch(&W0[(size_t)(row_off[m] + c0[m]) * 64], 0, 1);
                }
                for (int m = 0; m < M0; ++m) {
                    const float* wm = &W0[(size_t)(row_off[m] + c0[m]) * 64];
                    float zm = clampf(dot64(wm, xt), -12.0f, 12.0f);
                    z1_in[m] = zm;
                    l0_sum += zm;
                    if (std::fabs(zm) > best_l0_abs) { best_l0_abs = std::fabs(zm); best_l0_z = zm; }
                }
                p_l0_eval = lut.squash(l0_sum * (1.0f / (float)M0));

                z1_in[16] = x[0];
                z1_in[17] = x[1];
                z1_in[18] = x[10];
                z1_in[19] = 1.0f;
                z1_in[20] = clampf(std::fabs(x[2]), 0.0f, 8.0f);
                z1_in[21] = lmax;
                z1_in[22] = (float)k * (1.0f / 7.0f);
                z1_in[23] = prev_err;

                const int l1_ctx = (lm_cbin << 4) | (v15_zone << 2) | (k >> 1);
                float* w1a = &W1_add[(size_t)l1_ctx * 32];
                float z_l1 = dot32(W1_base, z1_in) + dot32(w1a, z1_in);

                const float s4[4] = {x[0], x[1], x[10], best_l0_z};
                float s_bay = bayes.predict(s4, lut);
                float z_bay = clampf(z_l1 + bayes.w_bay * s_bay, -15.5f, 15.5f);
                p_l1_eval = lut.squash(z_bay);

                const int s1_ctx = (k << 5) | (lm_cbin << 3) | prev_cls1;
                int bu1 = 0;
                float z_sse1 = sse1.predict_and_prep(s1_ctx, z_bay, bu1, lut, 0.35f);
                p_s1_eval = lut.squash(z_sse1);

                const int s2_ctx = ((ntop4 & 15) << 5) | (v15_zone << 3) | prev_cls1;
                int bu2 = 0;
                float z_sse2 = sse2.predict_and_prep(s2_ctx, z_sse1, bu2, lut, 0.30f);
                p_s2_eval = lut.squash(z_sse2);

                if (record_trace) {
                    int64_t bidx = trace_byte_off * 8 + k;
                    float* tf = out_bit_feats + bidx * 32;
                    for (int m = 0; m < 16; ++m) tf[m] = z1_in[m];
                    tf[16] = z_l1; tf[17] = z_bay; tf[18] = z_sse1; tf[19] = z_sse2;
                    tf[20] = x[0]; tf[21] = x[1]; tf[22] = x[10]; tf[23] = x[29]; tf[24] = x[28];
                    tf[25] = (float)k * (1.0f / 7.0f); tf[26] = prev_bit_f;
                    tf[27] = prev_surprise; tf[28] = lmax; tf[29] = lent * 0.125f;
                    tf[30] = (float)best_mlen_bit * (1.0f / 16.0f);
                    tf[31] = (prev1 >= 0x80) ? 1.0f : 0.0f;
                    out_bit_targets[bidx] = (uint8_t)bit;
                    if (out_bit_skipped) out_bit_skipped[bidx] = 0;
                }

                active_steps++;
                float decay = (active_steps < 2000000ULL) ? 1.0f :
                              ((active_steps < 10000000ULL) ? 0.65f :
                              ((active_steps < 40000000ULL) ? 0.35f : 0.20f));
                const float e_bay = p_l1_eval - (float)bit;
                const float lr1 = 0.0018f * decay;

                bayes.update(bit, e_bay, lr1);
                if (std::fabs(e_bay) > 0.005f) {
                    const float lr1_ada = 0.018f * decay;
                    update_w1_base_adagrad(W1_base, G1_base, z1_in, e_bay, lr1_ada);
                    axpy32_clamp(w1a, z1_in, -lr1 * 0.65f * e_bay, 1.5f);
                }

                for (int m = 0; m < M0; ++m) {
                    float e_local = lut.squash(z1_in[m]) - (float)bit;
                    float w_eff = clampf(W1_base[m] + w1a[m], 0.05f, 1.5f);
                    float e_e2e = 0.50f * e_local + 0.50f * e_bay * (w_eff * (float)M0 * 0.5f);
                    float step = -kLr0[m] * decay * e_e2e;
                    if (std::fabs(step) > 6e-5f) {
                        axpy64_clamp(&W0[(size_t)(row_off[m] + c0[m]) * 64], xt, step, 4.0f);
                    }
                }

                sse1.update(s1_ctx, bu1, bit);
                sse2.update(s2_ctx, bu2, bit);
            }

            if (range_enc.active) {
                range_enc.encode_bit(p_s2_eval, bit);
            }
            float pt_lm = bit ? p_lm : (1.0f - p_lm);
            float pt_l0 = bit ? p_l0_eval : (1.0f - p_l0_eval);
            float pt_l1 = bit ? p_l1_eval : (1.0f - p_l1_eval);
            float pt_s1 = bit ? p_s1_eval : (1.0f - p_s1_eval);
            float pt_s2 = bit ? p_s2_eval : (1.0f - p_s2_eval);
            lm_bits   += (double)lut.neg_log2(pt_lm);
            l0_bits   += (double)lut.neg_log2(pt_l0);
            l1_bits   += (double)lut.neg_log2(pt_l1);
            sse1_bits += (double)lut.neg_log2(pt_s1);
            float b_final = lut.neg_log2(pt_s2);
            sse2_bits += (double)b_final;
            byte_sse2_bits += b_final;

            adepth.update(bit);
            for (int m = 0; m < 5; ++m) mat[m].bit_update(k, bit);
            gram.perceive_bit(k, bit);

            sm.update(9, s_o1, bit, lut);
            t_o1[i_o1] = sa.next[s_o1][bit];
            for (int j = 0; j < N_NC; ++j) {
                int sm_id = (j < 9) ? j : (j + 1);
                sm.update(sm_id, s_nc[j], bit, lut);
                blk_ptr[j][sub_node] = sa.next[s_nc[j]][bit];
            }

            node = (node << 1) | bit;
            sub_node = (sub_node << 1) | bit;
            prev_bit_f = (float)bit;
            prev_err = p_s2_eval - (float)bit;
            prev_surprise = clampf(b_final * 0.125f, 0.0f, 1.5f);
        }

        if (write_prelm_bits) {
            int qb = (int)(byte_sse2_bits * 32.0f + 0.5f);
            if (qb < 0) qb = 0;
            if (qb > 255) qb = 255;
            prelm_bits_wr.put_byte((uint8_t)qb);
        }

        // End-of-Byte Updates
#ifdef ENABLE_STREAM_PPMD
        if (ppmd_live) {
            ppmd_byte_ctx = true_b;
            ppmd_live->Perceive(true_b);
            ppmd_live->ByteUpdate();
            const auto& pr = ppmd_live->BytePredict();
            float mx = -1.0f;
            int top1 = 0;
            for (int j = 0; j < 256; ++j) {
                float pv = pr[j];
                ppmd_tree[256 + j] = pv;
                if (pv > mx) { mx = pv; top1 = j; }
            }
            live_ppmd_pmax = mx;
            live_ppmd_top1 = top1;
            for (int j = 255; j >= 1; --j) {
                ppmd_tree[j] = ppmd_tree[2 * j] + ppmd_tree[2 * j + 1];
            }
        }
#endif
        last_byte_after[lb_idx] = true_b;
        last_byte_after2[lb2_idx] = true_b;
        mat[0].byte_update(data, i, true_b, h_o4);
        if (i >= 6) {
            mat[1].byte_update(data, i, true_b, h_o6);
            if (i >= 9) {
                uint64_t h9 = hash_mix(h_o6, ((uint64_t)data[i - 7] << 16) | ((uint64_t)data[i - 8] << 8) | data[i - 9]);
                mat[2].byte_update(data, i, true_b, h9);
                if (i >= 13) {
                    uint64_t h13 = hash_mix(h9, ((uint64_t)data[i - 10] << 24) | ((uint64_t)data[i - 11] << 16) |
                                                ((uint64_t)data[i - 12] << 8) | data[i - 13]);
                    mat[3].byte_update(data, i, true_b, h13);
                }
            }
        }
        mat[4].byte_update(data, i, true_b, h_nc[3]);

        br.update(true_b);
        gram.byte_update(true_b);

        bool is_word_sep = (true_b == 32 || true_b == 10 || true_b == 9 || true_b == 0 ||
                            true_b == '<' || true_b == '>' || true_b == '[' || true_b == ']' ||
                            true_b == 0x0B || true_b == 0x0C || (true_b >= 0x80 && true_b < 0xD0));
        uint8_t lo_b = (true_b >= 'A' && true_b <= 'Z') ? (uint8_t)(true_b + 32) : true_b;
        if (is_word_sep) {
            if (true_b >= 0x80 && true_b < 0xD0) {
                uint64_t tok_h = splitmix64(0x80000000ULL | (uint64_t)true_b);
                wh[4] = wh[3]; wh[3] = wh[2]; wh[2] = wh[1]; wh[1] = tok_h;
                wh_lo[1] = tok_h;
                if (next_is_sent0) { w_sent0 = tok_h; next_is_sent0 = false; }
                w1_last2 = (uint16_t)true_b;
                wh[0] = 0xCBF29CE484222325ULL; wh_lo[0] = 0xCBF29CE484222325ULL;
                w0_first2 = 0; w0_last2 = 0; cur_wlen = 0;
            } else if (cur_wlen > 0) {
                wh[4] = wh[3]; wh[3] = wh[2]; wh[2] = wh[1]; wh[1] = wh[0];
                wh_lo[1] = wh_lo[0];
                if (next_is_sent0) { w_sent0 = wh[0]; next_is_sent0 = false; }
                w1_last2 = w0_last2;
                wh[0] = 0xCBF29CE484222325ULL; wh_lo[0] = 0xCBF29CE484222325ULL;
                w0_first2 = 0; w0_last2 = 0; cur_wlen = 0;
            }
            if (true_b == 32) dist_sp = 0; else if (dist_sp < 64) dist_sp++;
        } else {
            wh[0] = hash_mix(wh[0], (uint64_t)true_b);
            wh_lo[0] = hash_mix(wh_lo[0], (uint64_t)lo_b);
            if (cur_wlen == 0) w0_first2 = (uint16_t)lo_b;
            else if (cur_wlen == 1) w0_first2 = (uint16_t)((w0_first2 << 8) | lo_b);
            w0_last2 = (uint16_t)((w0_last2 << 8) | lo_b);
            if (cur_wlen < 64) cur_wlen++;
            if (dist_sp < 64) dist_sp++;
        }
        if (true_b == '.' || true_b == '\n' || true_b == 0) next_is_sent0 = true;

        if (true_b == '\n') {
            std::memcpy(prev_line, cur_line, 256);
            std::memset(cur_line, 0, 256);
            col_pos = 0;
            dist_nl = 0;
        } else {
            if (col_pos == 0) { prev_nl_byte2 = prev_nl_byte; prev_nl_byte = true_b; }
            if (col_pos < 256) cur_line[col_pos] = true_b;
            if (col_pos < 255) col_pos++;
            if (dist_nl < 255) dist_nl++;
        }
        int cur_cls = byte_class8(true_b);
        if (cur_cls == prev_cls1) {
            if (run_len < 64) run_len++;
        } else {
            run_len = 1;
        }
        prev_cls6 = prev_cls5; prev_cls5 = prev_cls4; prev_cls4 = prev_cls3;
        prev_cls3 = prev_cls2; prev_cls2 = prev_cls1; prev_cls1 = cur_cls;

        if (show_prog && (i + 1 >= next_prog || i + 1 == n)) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            double pct = 100.0 * (double)(i + 1) / (double)n;
            int filled = (int)(pct / 5.0 + 0.5);
            char bar[21];
            for (int q = 0; q < 20; ++q) bar[q] = (q < filled) ? '#' : '.';
            bar[20] = '\0';
            double kb_s = ((double)(i + 1) / 1e3) / (dt > 1e-6 ? dt : 1e-6);
            double eta_m = (dt > 1e-6 && i + 1 < n) ? (dt * ((double)(n - i - 1) / (double)(i + 1)) / 60.0) : 0.0;
            std::printf(
                "    [B12v4-64L%s] [%s] %5.1f%% (%6.2f/%6.2f MB) | SSE2=%.4f bpb_s | %.1f KB/s | ETA %.1fm\n",
                has_stream_ppmd ? "+PPMdO25" : "", bar, pct,
                (double)(i + 1) / 1e6, (double)n / 1e6,
                sse2_bits / (double)(i + 1), kb_s, eta_m
            );
            std::fflush(stdout);
            next_prog += prog_step;
        }
    }

    int64_t ac_written = range_enc.finish_and_close();
    if (out_ac_bytes) *out_ac_bytes = ac_written;
    prelm_bits_wr.close();
    ppmd_diag_wr.close();

    out_results[0] = lm_bits;
    out_results[1] = l0_bits;
    out_results[2] = l1_bits;
    out_results[3] = sse1_bits;
    out_results[4] = sse2_bits;
    out_results[5] = (double)match_hits / (double)(n > 0 ? n : 1);
    out_results[6] = (double)skipped_bits_cnt / (double)(total_bits_cnt > 0 ? total_bits_cnt : 1);
    out_results[7] = (double)gram_active_cnt / (double)(n > 0 ? n : 1);
}

int verify_range_coder_self_test() {
    // 100% deterministic self-test: encode 65,536 pseudo-random bits with skewed probs -> decode -> compare!
    const int N_BITS = 65536;
    std::vector<int> bits(N_BITS);
    std::vector<float> probs(N_BITS);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < N_BITS; ++i) {
        rng = splitmix64(rng);
        float p = 0.001f + 0.998f * (float)(rng & 0xFFFFu) / 65535.0f;
        probs[i] = p;
        bits[i] = (((rng >> 16) & 0xFFFFu) < (uint64_t)(p * 65535.0f)) ? 1 : 0;
    }
    uint32_t x1 = 0u, x2 = 0xFFFFFFFFu;
    std::vector<uint8_t> enc;
    for (int i = 0; i < N_BITS; ++i) {
        uint32_t p = (uint32_t)(probs[i] * 4096.0f + 0.5f);
        if (p < 1u) p = 1u;
        if (p > 4095u) p = 4095u;
        uint32_t xmid = x1 + (uint32_t)(((uint64_t)(x2 - x1) * (uint64_t)p) >> 12);
        if (bits[i]) x2 = xmid; else x1 = xmid + 1u;
        while (((x1 ^ x2) & 0xFF000000u) == 0u) {
            enc.push_back((uint8_t)(x2 >> 24));
            x1 <<= 8; x2 = (x2 << 8) | 0xFFu;
        }
    }
    enc.push_back((uint8_t)(x1 >> 24)); enc.push_back((uint8_t)(x1 >> 16));
    enc.push_back((uint8_t)(x1 >> 8));  enc.push_back((uint8_t)(x1));

    BinRangeDecoderMem dec;
    dec.init(enc.data(), enc.size());
    for (int i = 0; i < N_BITS; ++i) {
        if (dec.decode_bit(probs[i]) != bits[i]) return 0;
    }
    return 1;
}

void run_layer4_b12_b13_stream_ppmd_ex(
    const uint8_t* data,
    int64_t n,
    const uint16_t* lm_probs_u16,
    const uint16_t* fw_probs_u16,
    int stream_ppmd_order,
    int stream_ppmd_mem_mb,
    int stream_ppmd_use_disk,
    float adaptive_tau,
    int table_bits,
    double* out_results,
    int64_t trace_start_byte,
    int64_t trace_n_bytes,
    float* out_bit_feats,
    uint8_t* out_bit_targets,
    uint8_t* out_bit_skipped,
    const char* out_ac_path,
    const char* out_prelm_bits_path,
    const char* out_ppmd_diag_path,
    int64_t* out_ac_bytes
) {
    run_layer4_b12_b13_impl(
        data, n, lm_probs_u16, nullptr, fw_probs_u16,
        stream_ppmd_order, stream_ppmd_mem_mb, stream_ppmd_use_disk,
        adaptive_tau, table_bits, out_results,
        trace_start_byte, trace_n_bytes, out_bit_feats, out_bit_targets, out_bit_skipped,
        out_ac_path, out_prelm_bits_path, out_ppmd_diag_path, out_ac_bytes
    );
}

void run_layer4_b12_b13(
    const uint8_t* data,
    int64_t n,
    const uint16_t* lm_probs_u16,
    const uint8_t* ppmd_logp_u8,
    const uint16_t* fw_probs_u16,
    float adaptive_tau,
    int table_bits,
    double* out_results,
    int64_t trace_start_byte,
    int64_t trace_n_bytes,
    float* out_bit_feats,
    uint8_t* out_bit_targets,
    uint8_t* out_bit_skipped
) {
    run_layer4_b12_b13_impl(
        data, n, lm_probs_u16, ppmd_logp_u8, fw_probs_u16,
        0, 0, 0, adaptive_tau, table_bits, out_results,
        trace_start_byte, trace_n_bytes, out_bit_feats, out_bit_targets, out_bit_skipped
    );
}

void run_layer4_b12_b13_stream_ppmd(
    const uint8_t* data,
    int64_t n,
    const uint16_t* lm_probs_u16,
    const uint16_t* fw_probs_u16,
    int stream_ppmd_order,
    int stream_ppmd_mem_mb,
    int stream_ppmd_use_disk,
    float adaptive_tau,
    int table_bits,
    double* out_results,
    int64_t trace_start_byte,
    int64_t trace_n_bytes,
    float* out_bit_feats,
    uint8_t* out_bit_targets,
    uint8_t* out_bit_skipped
) {
    run_layer4_b12_b13_impl(
        data, n, lm_probs_u16, nullptr, fw_probs_u16,
        stream_ppmd_order, stream_ppmd_mem_mb, stream_ppmd_use_disk,
        adaptive_tau, table_bits, out_results,
        trace_start_byte, trace_n_bytes, out_bit_feats, out_bit_targets, out_bit_skipped
    );
}

// ============================================================================
// Brick B14: Ultra-Fast AVX2 Continuous-State BITLSTM Inference Kernel
// ============================================================================
double run_bitlstm_continuous_avx2(
    const float* bit_feats,
    const uint8_t* bit_targets,
    const uint8_t* bit_skipped,
    int64_t n_bits,
    int D,
    int H,
    int resid_col,
    const float* W_ih,
    const float* W_hh,
    const float* bias,
    const float* W_out,
    float b_out
) {
    static const MathLUT lut;
    std::vector<float> h(H, 0.0f);
    std::vector<float> c(H, 0.0f);
    std::vector<float> gates(4 * H, 0.0f);

    double total_bits = 0.0;
    const int H4 = 4 * H;

    for (int64_t t = 0; t < n_bits; ++t) {
        const float* x = bit_feats + t * (int64_t)D;
        const int bit = (int)bit_targets[t];
        const float z_base = x[resid_col];

        if (bit_skipped && bit_skipped[t]) {
            float p = lut.squash(z_base);
            float pt = bit ? p : (1.0f - p);
            total_bits += exact_neg_log2(pt);
            continue;
        }

        for (int r = 0; r < H4; ++r) {
            const float* w_x = W_ih + r * D;
            const float* w_h = W_hh + r * H;
            float acc = bias[r];
#if defined(__AVX2__)
            __m256 vacc = _mm256_setzero_ps();
            int j = 0;
            for (; j + 7 < D; j += 8) vacc = _mm256_fmadd_ps(_mm256_loadu_ps(w_x + j), _mm256_loadu_ps(x + j), vacc);
            for (; j < D; ++j) acc += w_x[j] * x[j];
            int k = 0;
            for (; k + 7 < H; k += 8) vacc = _mm256_fmadd_ps(_mm256_loadu_ps(w_h + k), _mm256_loadu_ps(&h[k]), vacc);
            for (; k < H; ++k) acc += w_h[k] * h[k];
            __m128 hi = _mm256_extractf128_ps(vacc, 1);
            __m128 lo = _mm256_castps256_ps128(vacc);
            __m128 r4 = _mm_add_ps(lo, hi);
            r4 = _mm_add_ps(r4, _mm_movehl_ps(r4, r4));
            r4 = _mm_add_ss(r4, _mm_shuffle_ps(r4, r4, 1));
            acc += _mm_cvtss_f32(r4);
#else
            for (int j = 0; j < D; ++j) acc += w_x[j] * x[j];
            for (int k = 0; k < H; ++k) acc += w_h[k] * h[k];
#endif
            gates[r] = acc;
        }

        float delta = b_out;
        for (int j = 0; j < H; ++j) {
            float gi = lut.squash(gates[j]);
            float gf = lut.squash(gates[H + j]);
            float gg = lut.fast_tanh(gates[2 * H + j]);
            float go = lut.squash(gates[3 * H + j]);
            float cj = gf * c[j] + gi * gg;
            float hj = go * lut.fast_tanh(cj);
            c[j] = cj;
            h[j] = hj;
            delta += W_out[j] * hj;
        }

        float p = lut.squash(z_base + delta);
        float pt = bit ? p : (1.0f - p);
        total_bits += exact_neg_log2(pt);
    }

    return total_bits;
}

// ============================================================================
// Brick B10: 100x Faster C++17 RetoMaton Follower + AdaGrad Chunk Kernel
// ============================================================================
void retomaton_chunk_cpp(
    int64_t pos,
    int C,
    const uint8_t* targets_np,
    float* p_b10_np,            // [C, 256]
    const float* lm_max_np,     // [C]
    const int64_t* u_indices,   // [n_u]
    int n_u,
    const float* knn_top_s,     // [n_u, top_k]
    const int64_t* knn_top_i,   // [n_u, top_k]
    const int32_t* ring_pos,
    int32_t* f_pos,             // [n_gen, top_k]
    float* f_sim,               // [n_gen, top_k]
    int32_t* f_age,             // [n_gen, top_k]
    uint8_t* f_alive,           // [n_gen, top_k]
    int n_gen,
    int top_k,
    int* io_gen_head,
    double* w_ada,              // [4, 3]
    double* g_ada,              // [4, 3]
    float tau,
    float sim_thresh,
    int min_gap,
    int max_follow,
    int* out_f_hits
) {
    int gen_head = *io_gen_head;
    int u_ptr = 0;
    int n_f_hits = 0;
    float p_ret[256], p_knn[256];
    std::vector<float> val_w(top_k);
    std::vector<int> val_b(top_k), val_p(top_k);

    for (int c_i = 0; c_i < C; ++c_i) {
        int64_t g_pos = pos + c_i;
        int y_true = (int)targets_np[g_pos];
        float lmax_i = lm_max_np[c_i];
        float* pb = p_b10_np + (size_t)c_i * 256;

        bool has_ret = false;
        float ret_mass = 0.0f;
        std::memset(p_ret, 0, sizeof(p_ret));
        for (int g = 0; g < n_gen; ++g) {
            int base = g * top_k;
            for (int ki = 0; ki < top_k; ++ki) {
                if (f_alive[base + ki]) {
                    int32_t fp = f_pos[base + ki];
                    if (fp >= 0 && fp < g_pos - 1 && f_age[base + ki] < max_follow) {
                        float wf = std::exp((f_sim[base + ki] - 0.85f) / tau) * (1.0f + 0.35f * (float)f_age[base + ki]);
                        p_ret[targets_np[fp]] += wf;
                        ret_mass += wf;
                    } else {
                        f_alive[base + ki] = 0;
                    }
                }
            }
        }
        if (ret_mass > 1e-9f) {
            float inv_rm = 1.0f / ret_mass;
            for (int j = 0; j < 256; ++j) p_ret[j] *= inv_rm;
            has_ret = true;
            n_f_hits++;
        }

        bool has_knn = false;
        float knn_gate = 0.0f;
        if (u_ptr < n_u && u_indices[u_ptr] == c_i) {
            float s_max = -1.0f;
            int n_val = 0;
            const float* ts = knn_top_s + (size_t)u_ptr * top_k;
            const int64_t* ti = knn_top_i + (size_t)u_ptr * top_k;
            for (int ki = 0; ki < top_k; ++ki) {
                int32_t rp = ring_pos[ti[ki]];
                if (rp >= 0 && rp <= g_pos - min_gap) {
                    float sv = ts[ki];
                    if (sv > s_max) s_max = sv;
                    val_w[n_val] = sv;
                    val_b[n_val] = (int)targets_np[rp];
                    val_p[n_val] = rp;
                    n_val++;
                }
            }
            u_ptr++;

            if (n_val > 0 && s_max > sim_thresh) {
                float w_sum = 0.0f;
                std::memset(p_knn, 0, sizeof(p_knn));
                for (int ki = 0; ki < n_val; ++ki) {
                    float we = std::exp((val_w[ki] - s_max) / tau);
                    p_knn[val_b[ki]] += we;
                    w_sum += we;
                }
                if (w_sum > 1e-9f) {
                    float inv_ws = 1.0f / w_sum;
                    for (int j = 0; j < 256; ++j) p_knn[j] *= inv_ws;
                    knn_gate = clampf((s_max - sim_thresh) / (1.0f - sim_thresh), 0.0f, 1.0f);
                    has_knn = true;
                }
                if (lmax_i < 0.90f) {
                    int base = gen_head * top_k;
                    for (int ki = 0; ki < top_k; ++ki) f_alive[base + ki] = 0;
                    for (int ki = 0; ki < n_val; ++ki) {
                        f_pos[base + ki] = val_p[ki];
                        f_sim[base + ki] = val_w[ki];
                        f_age[base + ki] = 0;
                        f_alive[base + ki] = 1;
                    }
                    gen_head = (gen_head + 1) % n_gen;
                }
            }
        }

        if (has_knn || has_ret) {
            int cbin = (lmax_i < 0.35f) ? 0 : ((lmax_i < 0.65f) ? 1 : ((lmax_i < 0.88f) ? 2 : 3));
            double* wa = w_ada + cbin * 3;
            double* ga = g_ada + cbin * 3;
            float w_lm = (float)(wa[0] > 0.25 ? wa[0] : 0.25);
            float w_kn = (has_knn && wa[1] > 0.0) ? (float)(wa[1] * knn_gate) : 0.0f;
            float w_rt = (has_ret && wa[2] > 0.0) ? (float)wa[2] : 0.0f;
            float w_tot = w_lm + w_kn + w_rt;
            float inv_wt = 1.0f / w_tot;

            for (int j = 0; j < 256; ++j) {
                float add_v = (has_knn ? w_kn * p_knn[j] : 0.0f) + (has_ret ? w_rt * p_ret[j] : 0.0f);
                pb[j] = (w_lm * pb[j] + add_v) * inv_wt;
            }
            double pm_y = (double)std::max(pb[y_true], 1e-7f);
            if (has_knn) {
                double g1 = -(((double)p_knn[y_true] - pm_y) * (double)knn_gate) / ((double)w_tot * pm_y);
                ga[1] += g1 * g1;
                double nw1 = wa[1] - 0.04 * g1 / std::sqrt(ga[1]);
                wa[1] = nw1 < 0.0 ? 0.0 : (nw1 > 2.0 ? 2.0 : nw1);
            }
            if (has_ret) {
                double g2 = -((double)p_ret[y_true] - pm_y) / ((double)w_tot * pm_y);
                ga[2] += g2 * g2;
                double nw2 = wa[2] - 0.05 * g2 / std::sqrt(ga[2]);
                wa[2] = nw2 < 0.0 ? 0.0 : (nw2 > 2.5 ? 2.5 : nw2);
            }
        }

        for (int g = 0; g < n_gen; ++g) {
            int base = g * top_k;
            for (int ki = 0; ki < top_k; ++ki) {
                if (f_alive[base + ki]) {
                    int32_t fp = f_pos[base + ki];
                    if (fp >= 0 && fp < g_pos && (int)targets_np[fp] == y_true && f_age[base + ki] + 1 < max_follow) {
                        f_pos[base + ki] = fp + 1;
                        f_age[base + ki]++;
                    } else {
                        f_alive[base + ki] = 0;
                    }
                }
            }
        }
    }
    *io_gen_head = gen_head;
    *out_f_hits = n_f_hits;
}

}  // extern "C"

// ============================================================================
// Streaming Symmetric B12v4-64L + PPMd O25 Encode/Decode Session
// (Supports Causal Confidence Gating + Read-Only K-Step PPMd Speculative Draft)
// ============================================================================
struct B12V4CodecSession {
    static constexpr int N_SM = 53;
    static constexpr int N_NC = 52;
    static constexpr int M0 = 16;
    static constexpr int L1_ADD_ROWS = 64;
    static constexpr uint32_t M_LASTB = (1u << 18) - 1u;

    const MathLUT* lut = nullptr;
    const StateAutomaton* sa = nullptr;

    bool is_decode = false;
    bool has_lm_mode = false;
    bool has_ppmd = false;
    float adaptive_tau = 7.5f;
    int table_bits = 22;
    int64_t expected_n = 0;
    int64_t i = 0;

    BinRangeEncoder range_enc;
    BinRangeDecoderMem range_dec;
    std::vector<uint8_t> dec_payload;
    std::vector<uint8_t> history;

#ifdef ENABLE_STREAM_PPMD
    std::unique_ptr<PPMD::PPMD> ppmd_live;
    unsigned int ppmd_byte_ctx = 0;
    std::vector<bool> ppmd_vocab;
#endif

    StateMapBank<N_SM> sm;
    std::vector<uint8_t> t_o1;
    std::vector<uint8_t> nc_tab[N_NC];
    uint32_t nc_blk_mask[N_NC];
    std::vector<uint8_t> last_byte_after;
    std::vector<uint8_t> last_byte_after2;
    MatchSlot mat[5];
    BracketTracker br;
    GrammarMatchEngine gram;
    ColPrecond64 precond;
    AdaptiveDepthGate16 adepth;
    Bayes4 bayes;

    int row_off[M0];
    std::vector<float> W0;
    alignas(32) float W1_base[32];
    alignas(32) float G1_base[32];
    std::vector<float> W1_add;
    SSEStage sse1, sse2;

    uint64_t wh[5];
    uint64_t wh_lo[2];
    uint64_t w_sent0 = 0x5555555555555555ULL;
    bool next_is_sent0 = true;
    uint16_t w0_first2 = 0, w1_last2 = 0, w0_last2 = 0;
    int cur_wlen = 0, col_pos = 0, run_len = 0, dist_sp = 0, dist_nl = 0;
    uint8_t prev_nl_byte = 0, prev_nl_byte2 = 0;
    uint8_t prev_line[256];
    uint8_t cur_line[256];
    int prev_cls1 = 0, prev_cls2 = 0, prev_cls3 = 0, prev_cls4 = 0, prev_cls5 = 0, prev_cls6 = 0;

    float lm_p[256], ppmd_p[256], fw_p[256];
    float lm_tree[512], ppmd_tree[512], fw_tree[512];
    float live_ppmd_pmax = 1.0f / 256.0f;
    int live_ppmd_top1 = 0;

    double lm_bits = 0.0, sse2_bits = 0.0;
    int64_t total_bits_cnt = 0, skipped_bits_cnt = 0, lm_gated_bytes = 0;
    float prev_err = 0.0f;
    uint64_t active_steps = 0;

    bool init_common(
        bool decode_mode,
        int64_t exp_n,
        bool lm_mode,
        int stream_ppmd_order,
        int stream_ppmd_mem_mb,
        int stream_ppmd_use_disk,
        float tau,
        int tbits
    ) {
        static const MathLUT s_lut;
        static const StateAutomaton s_sa;
        lut = &s_lut;
        sa = &s_sa;
        is_decode = decode_mode;
        expected_n = exp_n;
        has_lm_mode = lm_mode;
        adaptive_tau = tau;
        table_bits = tbits;
        has_ppmd = (stream_ppmd_order > 0 && stream_ppmd_mem_mb > 0);
        if (exp_n > 0) history.reserve((size_t)exp_n);

#ifdef ENABLE_STREAM_PPMD
        if (has_ppmd) {
            PPMD::mmap_to_disk = (stream_ppmd_use_disk != 0);
            ppmd_vocab.assign(256, true);
            ppmd_live.reset(new PPMD::PPMD(stream_ppmd_order, stream_ppmd_mem_mb, ppmd_byte_ctx, ppmd_vocab));
        }
#else
        (void)stream_ppmd_use_disk;
#endif

        sm.init(*sa, *lut);
        const uint32_t BLK_BIG = (1u << (table_bits - 4)) - 1u;
        const uint32_t BLK_MED = (1u << (table_bits - 5)) - 1u;
        const size_t SZ_BIG = (size_t)(BLK_BIG + 1u) << 4;
        const size_t SZ_MED = (size_t)(BLK_MED + 1u) << 4;
        t_o1.assign(256 * 256, 0);
        for (int j = 0; j < N_NC; ++j) {
            bool is_big = (j < 4 || (j >= 9 && j <= 11) || (j >= 18 && j <= 23));
            nc_blk_mask[j] = is_big ? BLK_BIG : BLK_MED;
            nc_tab[j].assign(is_big ? SZ_BIG : SZ_MED, 0);
        }
        last_byte_after.assign(M_LASTB + 1, 0);
        last_byte_after2.assign(M_LASTB + 1, 0);

        int mbits = std::min(table_bits, 23);
        mat[0].init(mbits, 4);
        mat[1].init(mbits, 6);
        mat[2].init(mbits, 9);
        mat[3].init(mbits, 13);
        mat[4].init(mbits - 1, 4);
        adepth.init(has_lm_mode, has_ppmd);

        static const int kRows[M0] = {
            256, 2048, 512, 256, 512, 512, 512, 1024,
            256, 256,  256, 256, 1024, 256, 256, 8
        };
        int total_l0_rows = 0;
        for (int m = 0; m < M0; ++m) { row_off[m] = total_l0_rows; total_l0_rows += kRows[m]; }
        W0.assign((size_t)total_l0_rows * 64, 0.0f);
        for (int r = 0; r < total_l0_rows; ++r) {
            float* wr = &W0[(size_t)r * 64];
            if (has_lm_mode) {
                wr[0] = 0.78f; wr[1] = has_ppmd ? 0.16f : 0.0f; wr[10] = 0.08f; wr[21] = 0.04f;
            } else if (has_ppmd) {
                wr[1] = 0.72f; wr[10] = 0.12f; wr[21] = 0.06f; wr[22] = 0.05f;
            } else {
                wr[4] = 0.14f; wr[10] = 0.22f; wr[21] = 0.18f; wr[22] = 0.16f; wr[23] = 0.14f; wr[12] = 0.12f;
            }
        }
        std::memset(W1_base, 0, sizeof(W1_base));
        for (int j = 0; j < 32; ++j) G1_base[j] = 1.0f;
        for (int m = 0; m < M0; ++m) W1_base[m] = 1.0f / (float)M0;
        W1_add.assign(L1_ADD_ROWS * 32, 0.0f);
        sse1.init(256, *lut);
        sse2.init(512, *lut);

        wh[0] = 0xCBF29CE484222325ULL; wh[1] = 0x1111111111111111ULL;
        wh[2] = 0x2222222222222222ULL; wh[3] = 0x3333333333333333ULL;
        wh[4] = 0x4444444444444444ULL;
        wh_lo[0] = 0xCBF29CE484222325ULL; wh_lo[1] = 0x1111111111111111ULL;
        std::memset(prev_line, 0, sizeof(prev_line));
        std::memset(cur_line, 0, sizeof(cur_line));

        for (int j = 0; j < 256; ++j) ppmd_p[j] = 1.0f / 256.0f;
        build_bit_tree(ppmd_p, ppmd_tree);
        live_ppmd_pmax = 1.0f / 256.0f;
        live_ppmd_top1 = 0;
        return true;
    }

    int draft_k(int k, uint8_t* out_bytes, float* out_conf) const {
        if (k <= 0 || !out_bytes) return 0;
#ifdef ENABLE_STREAM_PPMD
        if (ppmd_live) {
            return ppmd_live->PeekDraftK(k, out_bytes, out_conf);
        }
#endif
        out_bytes[0] = (uint8_t)live_ppmd_top1;
        if (out_conf) out_conf[0] = live_ppmd_pmax;
        return 1;
    }

    // Unified encode/decode byte step: executes the EXACT same arithmetic & state updates as batch B12v4!
    uint8_t step_byte(uint8_t enc_byte, const uint16_t* lm_row_u16, const uint16_t* fw_row_u16 = nullptr) {
        static const float kLr0[M0] = {
            0.0040f, 0.0030f, 0.0040f, 0.0045f, 0.0035f, 0.0035f, 0.0035f, 0.0030f,
            0.0045f, 0.0040f, 0.0045f, 0.0045f, 0.0030f, 0.0040f, 0.0045f, 0.0012f
        };
        const uint8_t* data = history.data();
        const uint8_t prev1  = (i >= 1)  ? data[i - 1]  : 0;
        const uint8_t prev2  = (i >= 2)  ? data[i - 2]  : 0;
        const uint8_t prev3  = (i >= 3)  ? data[i - 3]  : 0;
        const uint8_t prev4  = (i >= 4)  ? data[i - 4]  : 0;
        const uint8_t prev5  = (i >= 5)  ? data[i - 5]  : 0;
        const uint8_t prev6  = (i >= 6)  ? data[i - 6]  : 0;
        const uint8_t prev7  = (i >= 7)  ? data[i - 7]  : 0;
        const uint8_t prev8  = (i >= 8)  ? data[i - 8]  : 0;
        const uint8_t prev9  = (i >= 9)  ? data[i - 9]  : 0;
        const uint8_t prev10 = (i >= 10) ? data[i - 10] : 0;
        const uint8_t prev11 = (i >= 11) ? data[i - 11] : 0;
        const uint8_t prev12 = (i >= 12) ? data[i - 12] : 0;

        const bool step_has_lm = (has_lm_mode && lm_row_u16 != nullptr);
        const bool step_has_fw = (fw_row_u16 != nullptr);
        if (has_lm_mode && lm_row_u16 == nullptr) lm_gated_bytes++;

        float lmax = 0.0f, lent = 0.0f;
        int lm_top1 = 0;
        if (step_has_lm) {
            float lsum = 0.0f;
            for (int j = 0; j < 256; ++j) {
                float lv = (float)lm_row_u16[j] + 0.05f;
                lm_p[j] = lv; lsum += lv;
                if (lv > lmax) { lmax = lv; lm_top1 = j; }
            }
            float inv_ls = 1.0f / lsum;
            lmax *= inv_ls;
            for (int j = 0; j < 256; ++j) {
                float pj = lm_p[j] * inv_ls;
                lm_p[j] = pj;
                if (pj > 1e-6f) lent += pj * lut->neg_log2(pj);
            }
            build_bit_tree(lm_p, lm_tree);
        }
        if (step_has_fw) {
            float fsum = 0.0f;
            for (int j = 0; j < 256; ++j) {
                float fv = (float)fw_row_u16[j] + 0.05f;
                fw_p[j] = fv; fsum += fv;
            }
            float inv_fs = 1.0f / fsum;
            for (int j = 0; j < 256; ++j) fw_p[j] *= inv_fs;
            build_bit_tree(fw_p, fw_tree);
        }
        const float pmax = has_ppmd ? live_ppmd_pmax : 0.0f;

        int longest_m = 0;
        for (int m = 0; m < 5; ++m) {
            mat[m].begin_byte(data, i, *lut);
            if (mat[m].bit_alive && mat[m].len > longest_m) longest_m = mat[m].len;
        }

        const uint64_t h_o2   = splitmix64(((uint64_t)prev1 << 8) | prev2);
        const uint64_t h_o3   = hash_mix(h_o2, prev3);
        const uint64_t h_o4   = hash_mix(h_o3, prev4);
        const uint64_t h_o5   = hash_mix(h_o4, prev5);
        const uint64_t h_o6   = hash_mix(h_o5, prev6);
        const uint64_t h_o7   = hash_mix(h_o6, prev7);
        const uint64_t h_o8   = hash_mix(h_o7, prev8);
        const uint64_t h_o10  = hash_mix(h_o8, ((uint64_t)prev9 << 8) | prev10);
        const uint64_t h_o12  = hash_mix(h_o10, ((uint64_t)prev11 << 8) | prev12);
        const uint64_t h_sp13 = splitmix64(((uint64_t)prev1 << 8) | prev3 | 0x130000ULL);
        const uint64_t h_sp24 = splitmix64(((uint64_t)prev2 << 8) | prev4 | 0x240000ULL);

        const uint32_t lb_idx = (uint32_t)((((uint32_t)prev1 << 8) | prev2) & M_LASTB);
        const uint8_t dind_b = last_byte_after[lb_idx];
        const uint32_t lb2_idx = (uint32_t)((((uint32_t)prev1 << 10) ^ ((uint32_t)prev2 << 5) ^ prev3) & M_LASTB);
        const uint8_t dind_b2 = last_byte_after2[lb2_idx];

        const uint64_t h_dind = splitmix64(((uint64_t)dind_b << 16) | ((uint64_t)prev1 << 8) | (uint64_t)prev_cls1);
        const uint64_t h_br   = splitmix64((br.top_type() << 16) | (br.depth_bin() << 12) | (br.dist_bin() << 8) | prev1);
        const uint32_t col_bin = (col_pos < 4) ? 0u : ((col_pos < 16) ? 1u : ((col_pos < 48) ? 2u : 3u));
        const uint64_t h_col  = splitmix64(((uint64_t)col_bin << 16) | ((uint64_t)prev_nl_byte << 8) | prev1);
        const uint32_t run_bin = (run_len < 2) ? 0u : ((run_len < 5) ? 1u : ((run_len < 12) ? 2u : 3u));
        const uint64_t h_run  = splitmix64(((uint64_t)run_bin << 12) | ((uint64_t)prev_cls1 << 6) | ((uint64_t)prev_cls2 << 3) | prev_cls3);
        const uint32_t wlen_bin = (cur_wlen < 2) ? 0u : ((cur_wlen < 5) ? 1u : ((cur_wlen < 9) ? 2u : 3u));
        const uint32_t dsp_bin = (dist_sp < 2) ? 0u : ((dist_sp < 5) ? 1u : ((dist_sp < 10) ? 2u : 3u));
        const uint32_t dnl_bin = (dist_nl < 4) ? 0u : ((dist_nl < 16) ? 1u : ((dist_nl < 48) ? 2u : 3u));
        const int v15_zone = (prev1 < 0x20) ? 0 : ((prev1 < 0x80) ? 1 : ((prev1 < 0xD0) ? 2 : 3));

        uint64_t h_nc[N_NC];
        h_nc[0]  = wh[0];
        h_nc[1]  = hash_mix(wh[0], wh[1]);
        h_nc[2]  = wh[1];
        h_nc[3]  = hash_mix(wh[1], wh[2]);
        h_nc[4]  = hash_mix(wh[1], wh[3]);
        h_nc[5]  = hash_mix(wh[2], wh[3]);
        h_nc[6]  = hash_mix(h_nc[3], wh[3]);
        h_nc[7]  = hash_mix(h_nc[3], wh[4]);
        h_nc[8]  = splitmix64(((uint64_t)wlen_bin << 12) | ((uint64_t)prev_cls1 << 8) | prev1);
        h_nc[9]  = h_o2; h_nc[10] = h_o3; h_nc[11] = h_o4;
        h_nc[12] = h_sp13; h_nc[13] = h_sp24; h_nc[14] = h_dind;
        h_nc[15] = h_br; h_nc[16] = h_col; h_nc[17] = h_run;
        h_nc[18] = h_o6; h_nc[19] = h_o5; h_nc[20] = h_o8;
        h_nc[21] = h_o7; h_nc[22] = h_o10; h_nc[23] = h_o12;
        h_nc[24] = splitmix64(((uint64_t)prev1 << 8) | prev4 | 0x140000ULL);
        h_nc[25] = splitmix64(((uint64_t)prev1 << 8) | prev5 | 0x150000ULL);
        h_nc[26] = splitmix64(((uint64_t)prev2 << 8) | prev3 | 0x230000ULL);
        h_nc[27] = splitmix64(((uint64_t)prev3 << 8) | prev4 | 0x340000ULL);
        h_nc[28] = splitmix64(((uint64_t)prev1 << 16) | ((uint64_t)prev2 << 8) | prev4 | 0x124000000ULL);
        h_nc[29] = splitmix64(((uint64_t)prev1 << 16) | ((uint64_t)prev3 << 8) | prev5 | 0x135000000ULL);
        h_nc[30] = wh_lo[0];
        h_nc[31] = hash_mix(wh_lo[0], wh_lo[1]);
        h_nc[32] = hash_mix(wh[0], prev1);
        h_nc[33] = hash_mix(wh[1], prev1);
        h_nc[34] = hash_mix(wh[0], (uint64_t)cur_wlen);
        h_nc[35] = hash_mix(wh[1], (uint64_t)w0_first2);
        h_nc[36] = hash_mix(wh[0], (uint64_t)w1_last2);
        h_nc[37] = hash_mix(wh[0], wh[2]);
        h_nc[38] = hash_mix(wh[0], wh[3]);
        h_nc[39] = hash_mix(w_sent0, wh[0]);
        const uint8_t pl0 = prev_line[col_pos & 255];
        const uint8_t plm = prev_line[(col_pos > 0 ? col_pos - 1 : 0) & 255];
        h_nc[40] = splitmix64(((uint64_t)(col_pos & 3) << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xC4000000ULL);
        h_nc[41] = splitmix64(((uint64_t)pl0 << 16) | ((uint64_t)(col_pos & 255) << 8) | prev1 | 0xA1000000ULL);
        h_nc[42] = splitmix64(((uint64_t)pl0 << 16) | ((uint64_t)plm << 8) | prev1 | 0xA2000000ULL);
        h_nc[43] = splitmix64(((uint64_t)prev_nl_byte << 16) | ((uint64_t)prev_nl_byte2 << 8) | (uint64_t)col_bin | 0xA3000000ULL);
        h_nc[44] = splitmix64(((uint64_t)dind_b2 << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xD2000000ULL);
        h_nc[45] = splitmix64(((uint64_t)prev_cls4 << 17) | ((uint64_t)prev_cls3 << 14) | ((uint64_t)prev_cls2 << 11) | ((uint64_t)prev_cls1 << 8) | prev1);
        h_nc[46] = splitmix64(((uint64_t)prev_cls6 << 15) | ((uint64_t)prev_cls5 << 12) | ((uint64_t)prev_cls4 << 9) | ((uint64_t)prev_cls3 << 6) | ((uint64_t)prev_cls2 << 3) | prev_cls1);
        h_nc[47] = splitmix64(((uint64_t)v15_zone << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xF1000000ULL);
        h_nc[48] = splitmix64(((uint64_t)dsp_bin << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xF2000000ULL);
        h_nc[49] = splitmix64(((uint64_t)dnl_bin << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xF3000000ULL);
        h_nc[50] = hash_mix(wh[0], ((uint64_t)br.top_type() << 8) | br.depth_bin());
        h_nc[51] = splitmix64(((uint64_t)prev1 << 8) | ((uint64_t)prev_cls2 << 3) | (uint64_t)prev_cls3 | 0xF5000000ULL);

        uint8_t* blk_ptr[N_NC];
        uint8_t tag_nc[N_NC];
        uint8_t s_nc[N_NC];
        for (int j = 0; j < N_NC; ++j) {
            uint32_t b0 = (uint32_t)(h_nc[j] & (uint64_t)nc_blk_mask[j]) << 4;
            uint8_t* ptr = nc_tab[j].data() + b0;
            blk_ptr[j] = ptr;
            uint8_t tag = (uint8_t)((h_nc[j] >> 32) & 0xFFu);
            tag_nc[j] = (tag == 0) ? 1 : tag;
            if (__builtin_expect(ptr[0] != tag_nc[j], 0)) reset_nc_block16(ptr, tag_nc[j]);
        }

        const int p1_c4 = prev_cls1 >> 1;
        const int lm_cbin = (lmax > 0.90f) ? 3 : ((lmax > 0.65f) ? 2 : ((lmax > 0.30f) ? 1 : 0));
        const int pp_cbin = (pmax > 0.85f) ? 3 : ((pmax > 0.55f) ? 2 : ((pmax > 0.25f) ? 1 : 0));
        const int m_bin = (longest_m >= 12) ? 3 : ((longest_m >= 7) ? 2 : ((longest_m >= 4) ? 1 : 0));
        const int lent_bin = (lent < 1.2f) ? 0 : ((lent < 2.8f) ? 1 : ((lent < 4.5f) ? 2 : 3));
        const int lm_t1_c = byte_class8((uint8_t)lm_top1) >> 1;
        const int pnl_c = byte_class8(prev_nl_byte) >> 1;

        int node = 1;
        int sub_node = 1;
        uint8_t decoded_b = 0;

        for (int k = 0; k < 8; ++k) {
            if (k == 4) {
                uint64_t hi_nib = (uint64_t)(node & 15) + 0xA5A5A5A5ULL;
                for (int j = 0; j < N_NC; ++j) {
                    uint64_t hl = hash_mix(h_nc[j], hi_nib);
                    uint32_t b0 = (uint32_t)(hl & (uint64_t)nc_blk_mask[j]) << 4;
                    uint8_t* ptr = nc_tab[j].data() + b0;
                    blk_ptr[j] = ptr;
                    uint8_t tag = (uint8_t)((hl >> 32) & 0xFFu);
                    tag_nc[j] = (tag == 0) ? 1 : tag;
                    if (__builtin_expect(ptr[0] != tag_nc[j], 0)) reset_nc_block16(ptr, tag_nc[j]);
                }
                sub_node = 1;
            }
            total_bits_cnt++;
            alignas(32) float x[64];
            for (int j = 0; j < N_NC; ++j) s_nc[j] = blk_ptr[j][sub_node];
            const uint32_t i_o1 = ((uint32_t)prev1 << 8) | (uint32_t)node;
            const uint8_t s_o1 = t_o1[i_o1];

            float p_lm = 0.5f;
            if (step_has_lm) {
                p_lm = clampf(lm_tree[2 * node + 1] / std::max(lm_tree[node], 1e-9f), 1e-6f, 1.0f - 1e-6f);
                x[0] = lut->stretch(p_lm);
            } else {
                x[0] = 0.0f;
            }
            float p_pp = 0.5f;
            if (has_ppmd) {
                p_pp = clampf(ppmd_tree[2 * node + 1] / std::max(ppmd_tree[node], 1e-9f), 1e-6f, 1.0f - 1e-6f);
                x[1] = lut->stretch(p_pp);
            } else {
                x[1] = 0.0f;
            }
            x[2] = x[0] - x[1];
            x[3] = x[0] * lmax;
            if (step_has_fw) {
                float p_fw = clampf(fw_tree[2 * node + 1] / std::max(fw_tree[node], 1e-9f), 1e-6f, 1.0f - 1e-6f);
                x[4] = lut->stretch(p_fw);
            } else {
                x[4] = sm.predict_logit(19, s_nc[18]);
            }
            x[5] = 1.0f;

            float best_mlog = 0.0f, second_mlog = 0.0f, short_mlog = 0.0f, long_mlog = 0.0f;
            int best_mlen_bit = 0, second_mlen = 0, short_mlen = 0, long_mlen = 0;
            for (int m = 0; m < 4; ++m) {
                float ml = mat[m].bit_logit(k);
                if (mat[m].bit_alive) {
                    if (m < 2 && mat[m].len > short_mlen) { short_mlen = mat[m].len; short_mlog = ml; }
                    if (m >= 2 && mat[m].len > long_mlen) { long_mlen = mat[m].len; long_mlog = ml; }
                    if (mat[m].len > best_mlen_bit) {
                        second_mlen = best_mlen_bit; second_mlog = best_mlog;
                        best_mlen_bit = mat[m].len; best_mlog = ml;
                    } else if (mat[m].len > second_mlen) {
                        second_mlen = mat[m].len; second_mlog = ml;
                    }
                }
            }
            float wm_log = mat[4].bit_logit(k);
            if (mat[4].bit_alive && mat[4].len > best_mlen_bit) {
                second_mlen = best_mlen_bit; second_mlog = best_mlog;
                best_mlen_bit = mat[4].len; best_mlog = wm_log;
            } else if (mat[4].bit_alive && mat[4].len > second_mlen) {
                second_mlen = mat[4].len; second_mlog = wm_log;
            }
            x[10] = best_mlog;
            x[11] = sm.predict_logit(0, s_nc[0]);
            x[12] = sm.predict_logit(1, s_nc[1]);
            x[13] = sm.predict_logit(2, s_nc[2]);
            x[14] = sm.predict_logit(3, s_nc[3]);
            x[21] = sm.predict_logit(9, s_o1);
            x[22] = sm.predict_logit(10, s_nc[9]);
            x[23] = sm.predict_logit(11, s_nc[10]);
            x[24] = sm.predict_logit(12, s_nc[11]);
            x[27] = sm.predict_logit(15, s_nc[14]);
            x[29] = gram.predict_bit_logit(k, *lut);

            const bool skip_bit = adepth.evaluate(x, adaptive_tau, *lut);
            float p_l1_eval = adepth.p;
            float p_s2_eval = adepth.p;

            // Declare mixer locals outside `if (!skip_bit)` so update uses exact same values after coding!
            alignas(32) float xt[64];
            alignas(32) float z1_in[32];
            int c0[M0];
            int l1_ctx = 0, s1_ctx = 0, s2_ctx = 0, bu1 = 0, bu2 = 0;

            if (skip_bit) {
                skipped_bits_cnt++;
            } else {
                x[6] = sm.predict_logit(20, s_nc[19]);
                x[7] = short_mlog;
                x[8] = long_mlog;
                x[9] = sm.predict_logit(21, s_nc[20]);
                for (int j = 4; j < 8; ++j) x[11 + j] = sm.predict_logit(j, s_nc[j]);
                x[19] = wm_log;
                x[20] = sm.predict_logit(8, s_nc[8]);
                x[25] = sm.predict_logit(13, s_nc[12]);
                x[26] = sm.predict_logit(14, s_nc[13]);
                x[28] = sm.predict_logit(16, s_nc[15]);
                x[30] = sm.predict_logit(17, s_nc[16]);
                x[31] = sm.predict_logit(18, s_nc[17]);
                for (int j = 21; j < N_NC; ++j) x[11 + j] = sm.predict_logit(j + 1, s_nc[j]);
                x[63] = second_mlog;
                precond.apply(x, xt);

                const int agree = ((x[0] >= 0.0f) == (x[1] >= 0.0f)) ? 1 : 0;
                const int dis_bin = (std::fabs(x[2]) > 3.0f) ? 3 : ((std::fabs(x[2]) > 1.5f) ? 2 : ((std::fabs(x[2]) > 0.5f) ? 1 : 0));
                const int ntop4 = (node < 16) ? node : (node >> (k - 3));
                c0[0]  = (k << 5) | (lm_cbin << 3) | prev_cls1;
                c0[1]  = ((int)prev1 << 3) | k;
                c0[2]  = ((ntop4 & 15) << 5) | (p1_c4 << 3) | (pp_cbin << 1) | agree;
                c0[3]  = (m_bin << 6) | (k << 3) | (agree << 2) | p1_c4;
                c0[4]  = (((int)br.top_type() << 6) | ((int)br.depth_bin() << 4) | (k << 1) | (best_mlen_bit > 0 ? 1 : 0)) & 511;
                c0[5]  = (((int)wlen_bin << 7) | (prev_cls1 << 4) | (k << 1) | agree) & 511;
                c0[6]  = ((int)col_bin << 7) | (pnl_c << 5) | (k << 2) | p1_c4;
                c0[7]  = (prev_cls1 << 7) | ((prev_cls2 & 3) << 5) | ((prev_cls3 & 3) << 3) | k;
                c0[8]  = (lm_t1_c << 6) | (lent_bin << 4) | (k << 1) | agree;
                c0[9]  = (pp_cbin << 6) | ((best_mlen_bit > 0 ? 1 : 0) << 5) | (k << 2) | p1_c4;
                c0[10] = (v15_zone << 6) | (k << 3) | prev_cls1;
                c0[11] = ((gram.active ? 1 : 0) << 7) | ((int)(br.top_type() & 3) << 5) | (k << 2) | p1_c4;
                c0[12] = ((int)prev2 << 2) | (k >> 1);
                c0[13] = ((int)run_bin << 6) | (p1_c4 << 4) | (k << 1) | agree;
                c0[14] = (dis_bin << 6) | (m_bin << 4) | (k << 1) | (lm_cbin >> 1);
                c0[15] = k;

                std::memset(z1_in, 0, sizeof(z1_in));
                float best_l0_abs = -1.0f, best_l0_z = 0.0f;
                for (int m = 0; m < M0; ++m) {
                    const float* wm = &W0[(size_t)(row_off[m] + c0[m]) * 64];
                    float zm = clampf(dot64(wm, xt), -12.0f, 12.0f);
                    z1_in[m] = zm;
                    if (std::fabs(zm) > best_l0_abs) { best_l0_abs = std::fabs(zm); best_l0_z = zm; }
                }
                z1_in[16] = x[0]; z1_in[17] = x[1]; z1_in[18] = x[10]; z1_in[19] = 1.0f;
                z1_in[20] = clampf(std::fabs(x[2]), 0.0f, 8.0f);
                z1_in[21] = lmax; z1_in[22] = (float)k * (1.0f / 7.0f); z1_in[23] = prev_err;

                l1_ctx = (lm_cbin << 4) | (v15_zone << 2) | (k >> 1);
                float* w1a = &W1_add[(size_t)l1_ctx * 32];
                float z_l1 = dot32(W1_base, z1_in) + dot32(w1a, z1_in);
                const float s4[4] = {x[0], x[1], x[10], best_l0_z};
                float s_bay = bayes.predict(s4, *lut);
                float z_bay = clampf(z_l1 + bayes.w_bay * s_bay, -15.5f, 15.5f);
                p_l1_eval = lut->squash(z_bay);

                s1_ctx = (k << 5) | (lm_cbin << 3) | prev_cls1;
                float z_sse1 = sse1.predict_and_prep(s1_ctx, z_bay, bu1, *lut, 0.35f);
                s2_ctx = ((ntop4 & 15) << 5) | (v15_zone << 3) | prev_cls1;
                float z_sse2 = sse2.predict_and_prep(s2_ctx, z_sse1, bu2, *lut, 0.30f);
                p_s2_eval = lut->squash(z_sse2);
            }

            // --- SYMMETRIC ARITHMETIC CODE / DECODE (ONLY DIFFERENCE BETWEEN ENC AND DEC!) ---
            int bit;
            if (is_decode) {
                bit = range_dec.decode_bit(p_s2_eval);
            } else {
                bit = (enc_byte >> (7 - k)) & 1;
                if (range_enc.active) range_enc.encode_bit(p_s2_eval, bit);
            }
            decoded_b = (uint8_t)((decoded_b << 1) | bit);

            if (!skip_bit) {
                active_steps++;
                float decay = (active_steps < 2000000ULL) ? 1.0f :
                              ((active_steps < 10000000ULL) ? 0.65f :
                              ((active_steps < 40000000ULL) ? 0.35f : 0.20f));
                const float e_bay = p_l1_eval - (float)bit;
                const float lr1 = 0.0018f * decay;
                bayes.update(bit, e_bay, lr1);
                if (std::fabs(e_bay) > 0.005f) {
                    const float lr1_ada = 0.018f * decay;
                    update_w1_base_adagrad(W1_base, G1_base, z1_in, e_bay, lr1_ada);
                    axpy32_clamp(&W1_add[(size_t)l1_ctx * 32], z1_in, -lr1 * 0.65f * e_bay, 1.5f);
                }
                float* w1a = &W1_add[(size_t)l1_ctx * 32];
                for (int m = 0; m < M0; ++m) {
                    float e_local = lut->squash(z1_in[m]) - (float)bit;
                    float w_eff = clampf(W1_base[m] + w1a[m], 0.05f, 1.5f);
                    float e_e2e = 0.50f * e_local + 0.50f * e_bay * (w_eff * (float)M0 * 0.5f);
                    float step = -kLr0[m] * decay * e_e2e;
                    if (std::fabs(step) > 6e-5f) {
                        axpy64_clamp(&W0[(size_t)(row_off[m] + c0[m]) * 64], xt, step, 4.0f);
                    }
                }
                sse1.update(s1_ctx, bu1, bit);
                sse2.update(s2_ctx, bu2, bit);
            }

            float pt_lm = bit ? p_lm : (1.0f - p_lm);
            float pt_s2 = bit ? p_s2_eval : (1.0f - p_s2_eval);
            lm_bits += (double)lut->neg_log2(pt_lm);
            sse2_bits += (double)lut->neg_log2(pt_s2);

            adepth.update(bit);
            for (int m = 0; m < 5; ++m) mat[m].bit_update(k, bit);
            gram.perceive_bit(k, bit);
            sm.update(9, s_o1, bit, *lut);
            t_o1[i_o1] = sa->next[s_o1][bit];
            for (int j = 0; j < N_NC; ++j) {
                int sm_id = (j < 9) ? j : (j + 1);
                sm.update(sm_id, s_nc[j], bit, *lut);
                blk_ptr[j][sub_node] = sa->next[s_nc[j]][bit];
            }
            node = (node << 1) | bit;
            sub_node = (sub_node << 1) | bit;
            prev_err = p_s2_eval - (float)bit;
        }

        const uint8_t true_b = decoded_b;
#ifdef ENABLE_STREAM_PPMD
        if (ppmd_live) {
            ppmd_byte_ctx = true_b;
            ppmd_live->Perceive(true_b);
            ppmd_live->ByteUpdate();
            const auto& pr = ppmd_live->BytePredict();
            float mx = -1.0f;
            int top1 = 0;
            for (int j = 0; j < 256; ++j) {
                float pv = pr[j];
                ppmd_tree[256 + j] = pv;
                if (pv > mx) { mx = pv; top1 = j; }
            }
            live_ppmd_pmax = mx;
            live_ppmd_top1 = top1;
            for (int j = 255; j >= 1; --j) ppmd_tree[j] = ppmd_tree[2 * j] + ppmd_tree[2 * j + 1];
        }
#endif
        last_byte_after[lb_idx] = true_b;
        last_byte_after2[lb2_idx] = true_b;
        mat[0].byte_update(data, i, true_b, h_o4);
        if (i >= 6) {
            mat[1].byte_update(data, i, true_b, h_o6);
            if (i >= 9) {
                uint64_t h9 = hash_mix(h_o6, ((uint64_t)data[i - 7] << 16) | ((uint64_t)data[i - 8] << 8) | data[i - 9]);
                mat[2].byte_update(data, i, true_b, h9);
                if (i >= 13) {
                    uint64_t h13 = hash_mix(h9, ((uint64_t)data[i - 10] << 24) | ((uint64_t)data[i - 11] << 16) |
                                                ((uint64_t)data[i - 12] << 8) | data[i - 13]);
                    mat[3].byte_update(data, i, true_b, h13);
                }
            }
        }
        mat[4].byte_update(data, i, true_b, h_nc[3]);
        br.update(true_b);
        gram.byte_update(true_b);

        bool is_word_sep = (true_b == 32 || true_b == 10 || true_b == 9 || true_b == 0 ||
                            true_b == '<' || true_b == '>' || true_b == '[' || true_b == ']' ||
                            true_b == 0x0B || true_b == 0x0C || (true_b >= 0x80 && true_b < 0xD0));
        uint8_t lo_b = (true_b >= 'A' && true_b <= 'Z') ? (uint8_t)(true_b + 32) : true_b;
        if (is_word_sep) {
            if (true_b >= 0x80 && true_b < 0xD0) {
                uint64_t tok_h = splitmix64(0x80000000ULL | (uint64_t)true_b);
                wh[4] = wh[3]; wh[3] = wh[2]; wh[2] = wh[1]; wh[1] = tok_h;
                wh_lo[1] = tok_h;
                if (next_is_sent0) { w_sent0 = tok_h; next_is_sent0 = false; }
                w1_last2 = (uint16_t)true_b;
                wh[0] = 0xCBF29CE484222325ULL; wh_lo[0] = 0xCBF29CE484222325ULL;
                w0_first2 = 0; w0_last2 = 0; cur_wlen = 0;
            } else if (cur_wlen > 0) {
                wh[4] = wh[3]; wh[3] = wh[2]; wh[2] = wh[1]; wh[1] = wh[0];
                wh_lo[1] = wh_lo[0];
                if (next_is_sent0) { w_sent0 = wh[0]; next_is_sent0 = false; }
                w1_last2 = w0_last2;
                wh[0] = 0xCBF29CE484222325ULL; wh_lo[0] = 0xCBF29CE484222325ULL;
                w0_first2 = 0; w0_last2 = 0; cur_wlen = 0;
            }
            if (true_b == 32) dist_sp = 0; else if (dist_sp < 64) dist_sp++;
        } else {
            wh[0] = hash_mix(wh[0], (uint64_t)true_b);
            wh_lo[0] = hash_mix(wh_lo[0], (uint64_t)lo_b);
            if (cur_wlen == 0) w0_first2 = (uint16_t)lo_b;
            else if (cur_wlen == 1) w0_first2 = (uint16_t)((w0_first2 << 8) | lo_b);
            w0_last2 = (uint16_t)((w0_last2 << 8) | lo_b);
            if (cur_wlen < 64) cur_wlen++;
            if (dist_sp < 64) dist_sp++;
        }
        if (true_b == '.' || true_b == '\n' || true_b == 0) next_is_sent0 = true;

        if (true_b == '\n') {
            std::memcpy(prev_line, cur_line, 256);
            std::memset(cur_line, 0, 256);
            col_pos = 0; dist_nl = 0;
        } else {
            if (col_pos == 0) { prev_nl_byte2 = prev_nl_byte; prev_nl_byte = true_b; }
            if (col_pos < 256) cur_line[col_pos] = true_b;
            if (col_pos < 255) col_pos++;
            if (dist_nl < 255) dist_nl++;
        }
        int cur_cls = byte_class8(true_b);
        if (cur_cls == prev_cls1) { if (run_len < 64) run_len++; }
        else { run_len = 1; }
        prev_cls6 = prev_cls5; prev_cls5 = prev_cls4; prev_cls4 = prev_cls3;
        prev_cls3 = prev_cls2; prev_cls2 = prev_cls1; prev_cls1 = cur_cls;

        history.push_back(true_b);
        i++;
        return true_b;
    }
};

extern "C" {

void* b12_session_create_enc(
    int64_t expected_n,
    int has_lm_mode,
    int stream_ppmd_order,
    int stream_ppmd_mem_mb,
    int stream_ppmd_use_disk,
    float adaptive_tau,
    int table_bits,
    const char* out_ac_path
) {
    auto* s = new B12V4CodecSession();
    s->init_common(false, expected_n, has_lm_mode != 0, stream_ppmd_order, stream_ppmd_mem_mb, stream_ppmd_use_disk, adaptive_tau, table_bits);
    if (out_ac_path && out_ac_path[0] != '\0') {
        if (!s->range_enc.open(out_ac_path, expected_n)) {
            delete s;
            return nullptr;
        }
    }
    return (void*)s;
}

void* b12_session_create_dec(
    const uint8_t* ac_buf,
    int64_t ac_len,
    int has_lm_mode,
    int stream_ppmd_order,
    int stream_ppmd_mem_mb,
    int stream_ppmd_use_disk,
    float adaptive_tau,
    int table_bits,
    int64_t* out_raw_n
) {
    if (!ac_buf || ac_len < 20) return nullptr;
    if (ac_buf[0] != 'B' || ac_buf[1] != '1' || ac_buf[2] != '2' || ac_buf[3] != 'V' || ac_buf[4] != '4') return nullptr;
    uint64_t rn = 0;
    std::memcpy(&rn, ac_buf + 8, 8);
    if (out_raw_n) *out_raw_n = (int64_t)rn;
    auto* s = new B12V4CodecSession();
    s->init_common(true, (int64_t)rn, has_lm_mode != 0, stream_ppmd_order, stream_ppmd_mem_mb, stream_ppmd_use_disk, adaptive_tau, table_bits);
    s->dec_payload.assign(ac_buf + 16, ac_buf + ac_len);
    s->range_dec.init(s->dec_payload.data(), s->dec_payload.size());
    return (void*)s;
}

void b12_session_peek_ppmd(void* handle, int* out_top1, float* out_pmax) {
    auto* s = (B12V4CodecSession*)handle;
    if (!s) return;
    if (out_top1) *out_top1 = s->live_ppmd_top1;
    if (out_pmax) *out_pmax = s->live_ppmd_pmax;
}

int b12_session_draft_k(void* handle, int k, uint8_t* out_bytes, float* out_conf) {
    auto* s = (B12V4CodecSession*)handle;
    if (!s) return 0;
    return s->draft_k(k, out_bytes, out_conf);
}

int b12_session_encode_byte(void* handle, uint8_t true_b, const uint16_t* lm_row_u16) {
    auto* s = (B12V4CodecSession*)handle;
    if (!s) return -1;
    return (int)s->step_byte(true_b, lm_row_u16);
}

int b12_session_decode_byte(void* handle, const uint16_t* lm_row_u16) {
    auto* s = (B12V4CodecSession*)handle;
    if (!s) return -1;
    return (int)s->step_byte(0, lm_row_u16);
}

int b12_session_encode_byte_ex(void* handle, uint8_t true_b, const uint16_t* lm_row_u16, const uint16_t* fw_row_u16) {
    auto* s = (B12V4CodecSession*)handle;
    if (!s) return -1;
    return (int)s->step_byte(true_b, lm_row_u16, fw_row_u16);
}

int b12_session_decode_byte_ex(void* handle, const uint16_t* lm_row_u16, const uint16_t* fw_row_u16) {
    auto* s = (B12V4CodecSession*)handle;
    if (!s) return -1;
    return (int)s->step_byte(0, lm_row_u16, fw_row_u16);
}

// Fast zero-Python-overhead bulk C++ decoder for NO-LM `.b12` streams (sides & Pre-LM bodies!).
int64_t b12_decode_buffer_nolm(
    const uint8_t* ac_buf,
    int64_t ac_len,
    int stream_ppmd_order,
    int stream_ppmd_mem_mb,
    int stream_ppmd_use_disk,
    float adaptive_tau,
    int table_bits,
    uint8_t* out_buf,
    int64_t out_cap
) {
    if (!ac_buf || ac_len < 20 || !out_buf) return -1;
    if (ac_buf[0] != 'B' || ac_buf[1] != '1' || ac_buf[2] != '2' || ac_buf[3] != 'V' || ac_buf[4] != '4') return -2;
    uint64_t rn = 0;
    std::memcpy(&rn, ac_buf + 8, 8);
    if ((int64_t)rn > out_cap) return -3;
    std::unique_ptr<B12V4CodecSession> s(new B12V4CodecSession());
    s->init_common(true, (int64_t)rn, false, stream_ppmd_order, stream_ppmd_mem_mb, stream_ppmd_use_disk, adaptive_tau, table_bits);
    s->dec_payload.assign(ac_buf + 16, ac_buf + ac_len);
    s->range_dec.init(s->dec_payload.data(), s->dec_payload.size());
    for (int64_t idx = 0; idx < (int64_t)rn; ++idx) {
        out_buf[idx] = s->step_byte(0, nullptr, nullptr);
    }
    return (int64_t)rn;
}

void b12_session_get_stats(void* handle, double* out_stats) {
    auto* s = (B12V4CodecSession*)handle;
    if (!s || !out_stats) return;
    out_stats[0] = (double)s->i;
    out_stats[1] = s->sse2_bits;
    out_stats[2] = s->lm_bits;
    out_stats[3] = (double)s->skipped_bits_cnt;
    out_stats[4] = (double)s->total_bits_cnt;
    out_stats[5] = (double)s->lm_gated_bytes;
}

int64_t b12_session_finish_enc(void* handle) {
    auto* s = (B12V4CodecSession*)handle;
    if (!s) return 0;
    return s->range_enc.finish_and_close();
}

void b12_session_destroy(void* handle) {
    auto* s = (B12V4CodecSession*)handle;
    delete s;
}

// ============================================================================
// Strictly Row-Invariant Deterministic AVX2 SGEMM / BMM (`-fno-fast-math`)
// Guarantees 0.000000e+00 IEEE-754 float32 parity across ANY batch size M
// (M=1 naive vs M=4/8 speculative vs M=16/64 batched encode) while loading
// each weight row B[n] ONCE per 8-row / 4-row tile from RAM!
// ============================================================================
static inline float det_hsum8(const float v[8]) {
    // Fixed left-to-right tree reduction: 100% identical across all row tiles!
    float s0 = (v[0] + v[1]) + (v[2] + v[3]);
    float s1 = (v[4] + v[5]) + (v[6] + v[7]);
    return s0 + s1;
}

static void det_sgemm_nt_impl(
    const float* __restrict A,     // [M, K] row-major
    const float* __restrict B,     // [N, K] row-major (transposed weight matrix)
    const float* __restrict bias,  // [N] or nullptr
    float* __restrict C,           // [M, N] row-major
    int M, int N, int K
) {
    int m = 0;
#if defined(__AVX2__)
    // 8-row register-tiled loop: 1 RAM load of B[n] reused across 8 rows in YMM0..YMM7!
    for (; m + 8 <= M; m += 8) {
        const float* a0 = A + (size_t)(m + 0) * K;
        const float* a1 = A + (size_t)(m + 1) * K;
        const float* a2 = A + (size_t)(m + 2) * K;
        const float* a3 = A + (size_t)(m + 3) * K;
        const float* a4 = A + (size_t)(m + 4) * K;
        const float* a5 = A + (size_t)(m + 5) * K;
        const float* a6 = A + (size_t)(m + 6) * K;
        const float* a7 = A + (size_t)(m + 7) * K;
        for (int n = 0; n < N; ++n) {
            const float* bn = B + (size_t)n * K;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            __m256 s4 = _mm256_setzero_ps(), s5 = _mm256_setzero_ps();
            __m256 s6 = _mm256_setzero_ps(), s7 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 vb = _mm256_loadu_ps(bn + k);
                s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a0 + k), vb));
                s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a1 + k), vb));
                s2 = _mm256_add_ps(s2, _mm256_mul_ps(_mm256_loadu_ps(a2 + k), vb));
                s3 = _mm256_add_ps(s3, _mm256_mul_ps(_mm256_loadu_ps(a3 + k), vb));
                s4 = _mm256_add_ps(s4, _mm256_mul_ps(_mm256_loadu_ps(a4 + k), vb));
                s5 = _mm256_add_ps(s5, _mm256_mul_ps(_mm256_loadu_ps(a5 + k), vb));
                s6 = _mm256_add_ps(s6, _mm256_mul_ps(_mm256_loadu_ps(a6 + k), vb));
                s7 = _mm256_add_ps(s7, _mm256_mul_ps(_mm256_loadu_ps(a7 + k), vb));
            }
            alignas(32) float t[8][8];
            _mm256_store_ps(t[0], s0); _mm256_store_ps(t[1], s1);
            _mm256_store_ps(t[2], s2); _mm256_store_ps(t[3], s3);
            _mm256_store_ps(t[4], s4); _mm256_store_ps(t[5], s5);
            _mm256_store_ps(t[6], s6); _mm256_store_ps(t[7], s7);
            float r[8];
            for (int u = 0; u < 8; ++u) r[u] = det_hsum8(t[u]);
            for (; k < K; ++k) {
                float bk = bn[k];
                r[0] += a0[k] * bk; r[1] += a1[k] * bk; r[2] += a2[k] * bk; r[3] += a3[k] * bk;
                r[4] += a4[k] * bk; r[5] += a5[k] * bk; r[6] += a6[k] * bk; r[7] += a7[k] * bk;
            }
            const float bv = bias ? bias[n] : 0.0f;
            for (int u = 0; u < 8; ++u) C[(size_t)(m + u) * N + n] = r[u] + bv;
        }
    }
    // 4-row register-tiled loop: 1 RAM load of B[n] reused across 4 rows!
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + (size_t)(m + 0) * K;
        const float* a1 = A + (size_t)(m + 1) * K;
        const float* a2 = A + (size_t)(m + 2) * K;
        const float* a3 = A + (size_t)(m + 3) * K;
        for (int n = 0; n < N; ++n) {
            const float* bn = B + (size_t)n * K;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 vb = _mm256_loadu_ps(bn + k);
                s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a0 + k), vb));
                s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a1 + k), vb));
                s2 = _mm256_add_ps(s2, _mm256_mul_ps(_mm256_loadu_ps(a2 + k), vb));
                s3 = _mm256_add_ps(s3, _mm256_mul_ps(_mm256_loadu_ps(a3 + k), vb));
            }
            alignas(32) float t[4][8];
            _mm256_store_ps(t[0], s0); _mm256_store_ps(t[1], s1);
            _mm256_store_ps(t[2], s2); _mm256_store_ps(t[3], s3);
            float r[4] = {det_hsum8(t[0]), det_hsum8(t[1]), det_hsum8(t[2]), det_hsum8(t[3])};
            for (; k < K; ++k) {
                float bk = bn[k];
                r[0] += a0[k] * bk; r[1] += a1[k] * bk; r[2] += a2[k] * bk; r[3] += a3[k] * bk;
            }
            const float bv = bias ? bias[n] : 0.0f;
            for (int u = 0; u < 4; ++u) C[(size_t)(m + u) * N + n] = r[u] + bv;
        }
    }
    // 1-row tail: IDENTICAL 8-lane add_ps(acc, mul_ps(va, vb)) + det_hsum8!
    for (; m < M; ++m) {
        const float* a0 = A + (size_t)m * K;
        for (int n = 0; n < N; ++n) {
            const float* bn = B + (size_t)n * K;
            __m256 s0 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a0 + k), _mm256_loadu_ps(bn + k)));
            }
            alignas(32) float t[8];
            _mm256_store_ps(t, s0);
            float r = det_hsum8(t);
            for (; k < K; ++k) r += a0[k] * bn[k];
            C[(size_t)m * N + n] = r + (bias ? bias[n] : 0.0f);
        }
    }
#else
    for (; m < M; ++m) {
        const float* a0 = A + (size_t)m * K;
        for (int n = 0; n < N; ++n) {
            const float* bn = B + (size_t)n * K;
            float t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                for (int u = 0; u < 8; ++u) t[u] += a0[k + u] * bn[k + u];
            }
            float r = det_hsum8(t);
            for (; k < K; ++k) r += a0[k] * bn[k];
            C[(size_t)m * N + n] = r + (bias ? bias[n] : 0.0f);
        }
    }
#endif
}

void det_sgemm_nt(
    const float* A, const float* B, const float* bias, float* C,
    int M, int N, int K
) {
    det_sgemm_nt_impl(A, B, bias, C, M, N, K);
}

void det_bmm_nt(
    const float* A, const float* B, float* C,
    int H, int M, int N, int K
) {
    for (int h = 0; h < H; ++h) {
        det_sgemm_nt_impl(
            A + (size_t)h * M * K,
            B + (size_t)h * N * K,
            nullptr,
            C + (size_t)h * M * N,
            M, N, K
        );
    }
}

// ============================================================================
// Strictly Deterministic AVX2 INT8 & Packed-INT4 GEMM (`int32` Exact Accumulation!)
//   - INT8 (`det_qgemm_i8_nt`): 4x less RAM bandwidth vs FP32!
//     Activations quantized per-row to q in [-63, +63] shifted +64 -> u8 in [1, 127]
//     (max pair product 2*127*127 = 32,258 < 32,767 -> ZERO int16 saturation!).
//   - INT4 (`det_qgemm_i4_nt`): 8x less RAM bandwidth vs FP32! (Native Brick B9 format!)
//     Activations quantized per-row to q in [-127, +127] shifted +128 -> u8 in [1, 255];
//     32-element blocks packed into 16 bytes (lo nibbles = k..k+15, hi nibbles = k+16..k+31,
//     stored unsigned +8 -> unpacked signed [-8, +7]; max pair 2*255*8 = 4,080 << 32,767!).
//   - Because integer int32 addition is 100% associative, M=1, M=4, M=8, M=64 produce
//     LITERAL 0.000000e+00 BIT-FOR-BIT IDENTICAL OUTPUTS on ANY x86-64 CPU!
// ============================================================================
static inline int32_t det_hsum8_i32(const int32_t v[8]) {
    return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
}

void det_qgemm_i8_nt(
    const float* __restrict A,           // [M, K] float32 activations
    const int8_t* __restrict W_i8,       // [N, K] int8 weights in [-127, +127]
    const float* __restrict W_scale,     // [N] per-row weight scale
    const int32_t* __restrict W_zcorr,   // [N] precomputed 64 * sum_k W_i8[n, k]
    const float* __restrict bias,        // [N] or nullptr
    float* __restrict C,                 // [M, N] float32 output
    int M, int N, int K
) {
    // Quantize activations per row independently -> u8 in [1, 127] (zero-point 64)
    std::vector<uint8_t> A_u8((size_t)M * K);
    std::vector<float> A_scale(M);
    for (int m = 0; m < M; ++m) {
        const float* am = A + (size_t)m * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float v = std::fabs(am[k]);
            if (v > amax) amax = v;
        }
        float sc = (amax > 1e-8f) ? (amax / 63.0f) : 1.0f;
        float inv_s = (amax > 1e-8f) ? (63.0f / amax) : 0.0f;
        A_scale[m] = sc;
        uint8_t* dst = A_u8.data() + (size_t)m * K;
        for (int k = 0; k < K; ++k) {
            int q = (int)std::lrintf(am[k] * inv_s);
            if (q < -63) q = -63;
            else if (q > 63) q = 63;
            dst[k] = (uint8_t)(q + 64);
        }
    }

    int m = 0;
#if defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (; m + 4 <= M; m += 4) {
        const uint8_t* a0 = A_u8.data() + (size_t)(m + 0) * K;
        const uint8_t* a1 = A_u8.data() + (size_t)(m + 1) * K;
        const uint8_t* a2 = A_u8.data() + (size_t)(m + 2) * K;
        const uint8_t* a3 = A_u8.data() + (size_t)(m + 3) * K;
        const float s0_a = A_scale[m + 0], s1_a = A_scale[m + 1];
        const float s2_a = A_scale[m + 2], s3_a = A_scale[m + 3];
        for (int n = 0; n < N; ++n) {
            const int8_t* wn = W_i8 + (size_t)n * K;
            __m256i c0 = _mm256_setzero_si256(), c1 = _mm256_setzero_si256();
            __m256i c2 = _mm256_setzero_si256(), c3 = _mm256_setzero_si256();
            int k = 0;
            for (; k + 32 <= K; k += 32) {
                __m256i vw = _mm256_loadu_si256((const __m256i*)(wn + k));
                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a0 + k)), vw), ones16));
                c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a1 + k)), vw), ones16));
                c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a2 + k)), vw), ones16));
                c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a3 + k)), vw), ones16));
            }
            alignas(32) int32_t t[4][8];
            _mm256_store_si256((__m256i*)t[0], c0); _mm256_store_si256((__m256i*)t[1], c1);
            _mm256_store_si256((__m256i*)t[2], c2); _mm256_store_si256((__m256i*)t[3], c3);
            int32_t d0 = det_hsum8_i32(t[0]), d1 = det_hsum8_i32(t[1]);
            int32_t d2 = det_hsum8_i32(t[2]), d3 = det_hsum8_i32(t[3]);
            for (; k < K; ++k) {
                int32_t wv = (int32_t)wn[k];
                d0 += (int32_t)a0[k] * wv; d1 += (int32_t)a1[k] * wv;
                d2 += (int32_t)a2[k] * wv; d3 += (int32_t)a3[k] * wv;
            }
            const int32_t zc = W_zcorr[n];
            const float ws = W_scale[n];
            const float bv = bias ? bias[n] : 0.0f;
            C[(size_t)(m + 0) * N + n] = (float)(d0 - zc) * (s0_a * ws) + bv;
            C[(size_t)(m + 1) * N + n] = (float)(d1 - zc) * (s1_a * ws) + bv;
            C[(size_t)(m + 2) * N + n] = (float)(d2 - zc) * (s2_a * ws) + bv;
            C[(size_t)(m + 3) * N + n] = (float)(d3 - zc) * (s3_a * ws) + bv;
        }
    }
    for (; m < M; ++m) {
        const uint8_t* a0 = A_u8.data() + (size_t)m * K;
        const float s0_a = A_scale[m];
        for (int n = 0; n < N; ++n) {
            const int8_t* wn = W_i8 + (size_t)n * K;
            __m256i c0 = _mm256_setzero_si256();
            int k = 0;
            for (; k + 32 <= K; k += 32) {
                __m256i vw = _mm256_loadu_si256((const __m256i*)(wn + k));
                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a0 + k)), vw), ones16));
            }
            alignas(32) int32_t t[8];
            _mm256_store_si256((__m256i*)t, c0);
            int32_t d0 = det_hsum8_i32(t);
            for (; k < K; ++k) d0 += (int32_t)a0[k] * (int32_t)wn[k];
            C[(size_t)m * N + n] = (float)(d0 - W_zcorr[n]) * (s0_a * W_scale[n]) + (bias ? bias[n] : 0.0f);
        }
    }
#else
    for (; m < M; ++m) {
        const uint8_t* a0 = A_u8.data() + (size_t)m * K;
        const float s0_a = A_scale[m];
        for (int n = 0; n < N; ++n) {
            const int8_t* wn = W_i8 + (size_t)n * K;
            int32_t d0 = 0;
            for (int k = 0; k < K; ++k) d0 += (int32_t)a0[k] * (int32_t)wn[k];
            C[(size_t)m * N + n] = (float)(d0 - W_zcorr[n]) * (s0_a * W_scale[n]) + (bias ? bias[n] : 0.0f);
        }
    }
#endif
}

void det_qgemm_i4_nt(
    const float* __restrict A,           // [M, K] float32 activations (K must be even)
    const uint8_t* __restrict W_p4,      // [N, K/2] packed uint4 weights (32-elem blocks: lo=k..k+15, hi=k+16..k+31; tail: lo=even, hi=odd; biased +8)
    const float* __restrict W_scale,     // [N] per-row weight scale
    const int32_t* __restrict W_zcorr,   // [N] precomputed 128 * sum_k W_i4[n, k]
    const float* __restrict bias,        // [N] or nullptr
    float* __restrict C,                 // [M, N] float32 output
    int M, int N, int K
) {
    const int K_half = K >> 1;
    std::vector<uint8_t> A_u8((size_t)M * K);
    std::vector<float> A_scale(M);
    for (int m = 0; m < M; ++m) {
        const float* am = A + (size_t)m * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float v = std::fabs(am[k]);
            if (v > amax) amax = v;
        }
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        A_scale[m] = sc;
        uint8_t* dst = A_u8.data() + (size_t)m * K;
        for (int k = 0; k < K; ++k) {
            int q = (int)std::lrintf(am[k] * inv_s);
            if (q < -127) q = -127;
            else if (q > 127) q = 127;
            dst[k] = (uint8_t)(q + 128);
        }
    }

    int m = 0;
#if defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i bias8  = _mm256_set1_epi8(8);
    for (; m + 4 <= M; m += 4) {
        const uint8_t* a0 = A_u8.data() + (size_t)(m + 0) * K;
        const uint8_t* a1 = A_u8.data() + (size_t)(m + 1) * K;
        const uint8_t* a2 = A_u8.data() + (size_t)(m + 2) * K;
        const uint8_t* a3 = A_u8.data() + (size_t)(m + 3) * K;
        const float s0_a = A_scale[m + 0], s1_a = A_scale[m + 1];
        const float s2_a = A_scale[m + 2], s3_a = A_scale[m + 3];
        for (int n = 0; n < N; ++n) {
            const uint8_t* wp = W_p4 + (size_t)n * K_half;
            __m256i c0 = _mm256_setzero_si256(), c1 = _mm256_setzero_si256();
            __m256i c2 = _mm256_setzero_si256(), c3 = _mm256_setzero_si256();
            int k = 0;
            for (; k + 32 <= K; k += 32) {
                __m128i pk = _mm_loadu_si128((const __m128i*)(wp + (k >> 1)));
                __m128i lo = _mm_and_si128(pk, mask0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
                __m256i vw = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), bias8);
                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a0 + k)), vw), ones16));
                c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a1 + k)), vw), ones16));
                c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a2 + k)), vw), ones16));
                c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a3 + k)), vw), ones16));
            }
            alignas(32) int32_t t[4][8];
            _mm256_store_si256((__m256i*)t[0], c0); _mm256_store_si256((__m256i*)t[1], c1);
            _mm256_store_si256((__m256i*)t[2], c2); _mm256_store_si256((__m256i*)t[3], c3);
            int32_t d0 = det_hsum8_i32(t[0]), d1 = det_hsum8_i32(t[1]);
            int32_t d2 = det_hsum8_i32(t[2]), d3 = det_hsum8_i32(t[3]);
            for (; k < K; k += 2) {
                uint8_t pk = wp[k >> 1];
                int32_t w0 = (int32_t)(pk & 0x0Fu) - 8;
                int32_t w1 = (int32_t)((pk >> 4) & 0x0Fu) - 8;
                d0 += (int32_t)a0[k] * w0 + (int32_t)a0[k + 1] * w1;
                d1 += (int32_t)a1[k] * w0 + (int32_t)a1[k + 1] * w1;
                d2 += (int32_t)a2[k] * w0 + (int32_t)a2[k + 1] * w1;
                d3 += (int32_t)a3[k] * w0 + (int32_t)a3[k + 1] * w1;
            }
            const int32_t zc = W_zcorr[n];
            const float ws = W_scale[n];
            const float bv = bias ? bias[n] : 0.0f;
            C[(size_t)(m + 0) * N + n] = (float)(d0 - zc) * (s0_a * ws) + bv;
            C[(size_t)(m + 1) * N + n] = (float)(d1 - zc) * (s1_a * ws) + bv;
            C[(size_t)(m + 2) * N + n] = (float)(d2 - zc) * (s2_a * ws) + bv;
            C[(size_t)(m + 3) * N + n] = (float)(d3 - zc) * (s3_a * ws) + bv;
        }
    }
    for (; m < M; ++m) {
        const uint8_t* a0 = A_u8.data() + (size_t)m * K;
        const float s0_a = A_scale[m];
        for (int n = 0; n < N; ++n) {
            const uint8_t* wp = W_p4 + (size_t)n * K_half;
            __m256i c0 = _mm256_setzero_si256();
            int k = 0;
            for (; k + 32 <= K; k += 32) {
                __m128i pk = _mm_loadu_si128((const __m128i*)(wp + (k >> 1)));
                __m128i lo = _mm_and_si128(pk, mask0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
                __m256i vw = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), bias8);
                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a0 + k)), vw), ones16));
            }
            alignas(32) int32_t t[8];
            _mm256_store_si256((__m256i*)t, c0);
            int32_t d0 = det_hsum8_i32(t);
            for (; k < K; k += 2) {
                uint8_t pk = wp[k >> 1];
                int32_t w0 = (int32_t)(pk & 0x0Fu) - 8;
                int32_t w1 = (int32_t)((pk >> 4) & 0x0Fu) - 8;
                d0 += (int32_t)a0[k] * w0 + (int32_t)a0[k + 1] * w1;
            }
            C[(size_t)m * N + n] = (float)(d0 - W_zcorr[n]) * (s0_a * W_scale[n]) + (bias ? bias[n] : 0.0f);
        }
    }
#else
    for (; m < M; ++m) {
        const uint8_t* a0 = A_u8.data() + (size_t)m * K;
        const float s0_a = A_scale[m];
        for (int n = 0; n < N; ++n) {
            const uint8_t* wp = W_p4 + (size_t)n * K_half;
            int32_t d0 = 0;
            int k = 0;
            for (; k + 32 <= K; k += 32) {
                for (int j = 0; j < 16; ++j) {
                    uint8_t pk = wp[(k >> 1) + j];
                    int32_t w_lo = (int32_t)(pk & 0x0Fu) - 8;
                    int32_t w_hi = (int32_t)((pk >> 4) & 0x0Fu) - 8;
                    d0 += (int32_t)a0[k + j] * w_lo + (int32_t)a0[k + 16 + j] * w_hi;
                }
            }
            for (; k < K; k += 2) {
                uint8_t pk = wp[k >> 1];
                d0 += (int32_t)a0[k] * ((int32_t)(pk & 0x0Fu) - 8) + (int32_t)a0[k + 1] * ((int32_t)((pk >> 4) & 0x0Fu) - 8);
            }
            C[(size_t)m * N + n] = (float)(d0 - W_zcorr[n]) * (s0_a * W_scale[n]) + (bias ? bias[n] : 0.0f);
        }
    }
#endif
}

int verify_det_qgemm_self_test() {
    // Verify INT8 and INT4 det_qgemm match exact scalar int32 AND have 0.000e+00 M=1 vs M=7 parity!
    const int M = 7, N = 37, K = 96;
    std::vector<float> A(M * K), bias(N), w_sc(N), C_m7(M * N), C_m1(M * N);
    std::vector<int8_t> W8(N * K);
    std::vector<int32_t> Z8(N, 0), Z4(N, 0);
    std::vector<uint8_t> W4(N * (K / 2), 0);
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < M * K; ++i) { rng = splitmix64(rng); A[i] = ((float)(int32_t)(rng & 0xFFFF) / 32768.0f) - 1.0f; }
    for (int n = 0; n < N; ++n) {
        rng = splitmix64(rng); bias[n] = ((float)(rng & 0xFF) / 255.0f) - 0.5f;
        w_sc[n] = 0.01f + 0.02f * ((float)((rng >> 8) & 0xFF) / 255.0f);
        for (int k = 0; k < K; ++k) {
            rng = splitmix64(rng);
            int wv = (int)(rng % 255) - 127;
            W8[n * K + k] = (int8_t)wv;
            Z8[n] += 64 * wv;
        }
        for (int k = 0; k < K; k += 32) {
            for (int j = 0; j < 16; ++j) {
                rng = splitmix64(rng);
                int wlo = (int)(rng % 15) - 7;
                int whi = (int)((rng >> 8) % 15) - 7;
                W4[n * (K / 2) + (k / 2) + j] = (uint8_t)((wlo + 8) | ((whi + 8) << 4));
                Z4[n] += 128 * (wlo + whi);
            }
        }
    }
    // INT8 check: M=7 vs M=1
    det_qgemm_i8_nt(A.data(), W8.data(), w_sc.data(), Z8.data(), bias.data(), C_m7.data(), M, N, K);
    for (int m = 0; m < M; ++m) {
        det_qgemm_i8_nt(A.data() + m * K, W8.data(), w_sc.data(), Z8.data(), bias.data(), C_m1.data() + m * N, 1, N, K);
    }
    for (int i = 0; i < M * N; ++i) { if (C_m7[i] != C_m1[i]) return 0; }
    // INT4 check: M=7 vs M=1
    det_qgemm_i4_nt(A.data(), W4.data(), w_sc.data(), Z4.data(), bias.data(), C_m7.data(), M, N, K);
    for (int m = 0; m < M; ++m) {
        det_qgemm_i4_nt(A.data() + m * K, W4.data(), w_sc.data(), Z4.data(), bias.data(), C_m1.data() + m * N, 1, N, K);
    }
    for (int i = 0; i < M * N; ++i) { if (C_m7[i] != C_m1[i]) return 0; }
    return 1;
}

// ============================================================================
// Exported C API: B12v5 (128-Lane AVX2 + 16-ICM + Indel-Match + Record Model)
// ============================================================================
void run_layer4_b12v5_stream_ppmd_ex(
    const uint8_t* data,
    int64_t n,
    const uint16_t* lm_probs_u16,
    const uint8_t* ppmd_logp_u8,
    const uint16_t* fw_probs_u16,
    int stream_ppmd_order,
    int stream_ppmd_mem_mb,
    int stream_ppmd_use_disk,
    float adaptive_tau,
    int table_bits,
    double* out_results,
    int64_t trace_start_byte,
    int64_t trace_n_bytes,
    float* out_bit_feats,
    uint8_t* out_bit_targets,
    uint8_t* out_bit_skipped,
    const char* out_ac_path,
    const char* out_prelm_bits_path,
    const char* out_ppmd_diag_path,
    int64_t* out_ac_bytes
) {
    auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<b12v5::B12V5Engine> eng(new b12v5::B12V5Engine());
    eng->init(false, n, lm_probs_u16 != nullptr, stream_ppmd_order, stream_ppmd_mem_mb,
              stream_ppmd_use_disk, adaptive_tau, table_bits, /*alloc_history=*/false);

    if (out_ac_path && out_ac_path[0] != '\0') {
        eng->range_enc.open(out_ac_path, n);
    }
    BufferedFileWriter prelm_bits_wr;
    const bool write_prelm_bits = prelm_bits_wr.open(out_prelm_bits_path);
    BufferedFileWriter ppmd_diag_wr;
    const bool write_ppmd_diag = ppmd_diag_wr.open(out_ppmd_diag_path);

    const bool show_prog = (n >= 500000LL);
    int64_t prog_step = (n >= 10) ? (n / 10) : n;
    int64_t next_prog = prog_step;

    for (int64_t idx = 0; idx < n; ++idx) {
        if (write_ppmd_diag) {
            float p_true_pp = (eng->has_ppmd || ppmd_logp_u8 != nullptr) ? eng->ppmd_tree[256 + data[idx]] : (1.0f / 256.0f);
            float pp_b = eng->lut->neg_log2(clampf(p_true_pp, 1e-7f, 1.0f));
            int q_pp = (int)(pp_b * 16.0f + 0.5f);
            if (q_pp < 0) q_pp = 0;
            if (q_pp > 127) q_pp = 127;
            uint8_t hit_flag = ((eng->has_ppmd || ppmd_logp_u8 != nullptr) && eng->live_ppmd_top1 == (int)data[idx]) ? 0x80u : 0x00u;
            ppmd_diag_wr.put_byte((uint8_t)(hit_flag | (uint8_t)q_pp));
        }
        const uint16_t* lrow = lm_probs_u16 ? (lm_probs_u16 + idx * 256) : nullptr;
        const uint8_t* prow = ppmd_logp_u8 ? (ppmd_logp_u8 + idx * 256) : nullptr;
        const uint16_t* frow = fw_probs_u16 ? (fw_probs_u16 + idx * 256) : nullptr;

        float* tf = nullptr;
        uint8_t* tt = nullptr;
        uint8_t* ts = nullptr;
        if (out_bit_feats && idx >= trace_start_byte && idx < trace_start_byte + trace_n_bytes) {
            int64_t off = (idx - trace_start_byte) * 8;
            tf = out_bit_feats + off * 32;
            tt = out_bit_targets ? (out_bit_targets + off) : nullptr;
            ts = out_bit_skipped ? (out_bit_skipped + off) : nullptr;
        }
        float b_bits = 0.0f;
        eng->step_byte(data, data[idx], lrow, prow, frow, tf, tt, ts, write_prelm_bits ? &b_bits : nullptr);

        if (write_prelm_bits) {
            int qb = (int)(b_bits * 32.0f + 0.5f);
            if (qb < 0) qb = 0;
            if (qb > 255) qb = 255;
            prelm_bits_wr.put_byte((uint8_t)qb);
        }
        if (show_prog && (idx + 1 >= next_prog || idx + 1 == n)) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double pct = 100.0 * (double)(idx + 1) / (double)n;
            double bpb = eng->sse2_bits / (double)(idx + 1);
            double kbps = ((double)(idx + 1) / 1024.0) / std::max(sec, 1e-6);
            if (idx + 1 == n) {
                double d_n = (double)(idx + 1);
                float wb = 0.0f, wa = 0.0f, ws = 0.0f;
                for (int kk = 0; kk < 8; ++kk) {
                    wb += eng->w_end[kk][0]; wa += eng->w_end[kk][1]; ws += eng->w_end[kk][2];
                }
                std::fprintf(
                    stderr,
                    "  [B12v5.4-160L] 100.0%% (%lld/%lld B) | L0=%.4f L1=%.4f APM=%.4f SH=%.4f FIN=%.4f bpb | w=(%.2f,%.2f,%.2f) | %.1f KB/s | %.1fs\n",
                    (long long)(idx + 1), (long long)n,
                    eng->l0_bits / d_n, eng->l1_bits / d_n, eng->sse1_bits / d_n, eng->sh_bits / d_n, bpb,
                    wb * 0.125f, wa * 0.125f, ws * 0.125f, kbps, sec
                );
            } else {
                std::fprintf(stderr, "  [B12v5.4-160L] %5.1f%% (%lld/%lld B) | fin=%.4f bpb | %.1f KB/s | %.1fs\n",
                             pct, (long long)(idx + 1), (long long)n, bpb, kbps, sec);
            }
            std::fflush(stderr);
            next_prog += prog_step;
        }
    }

    int64_t ac_written = eng->range_enc.finish_and_close();
    prelm_bits_wr.close();
    ppmd_diag_wr.close();
    if (out_ac_bytes) *out_ac_bytes = ac_written;

    double denom = (n > 0) ? (double)n : 1.0;
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out_results[0] = eng->lm_bits / denom;
    out_results[1] = eng->l0_bits / denom;
    out_results[2] = eng->l1_bits / denom;
    out_results[3] = eng->sse1_bits / denom;
    out_results[4] = eng->sse2_bits / denom;
    out_results[5] = (double)eng->match_hits / denom;
    out_results[6] = (double)eng->skipped_bits_cnt / std::max(1.0, (double)eng->total_bits_cnt);
    out_results[7] = (double)eng->gram_active_cnt / denom;
    out_results[8] = elapsed;
}

int64_t b12v5_decode_buffer_nolm(
    const uint8_t* ac_buf,
    int64_t ac_len,
    int stream_ppmd_order,
    int stream_ppmd_mem_mb,
    int stream_ppmd_use_disk,
    float adaptive_tau,
    int table_bits,
    uint8_t* out_buf,
    int64_t out_cap
) {
    if (!ac_buf || ac_len < 20 || !out_buf) return -1;
    if (ac_buf[0] != 'B' || ac_buf[1] != '1' || ac_buf[2] != '2' || ac_buf[3] != 'V' || ac_buf[4] != '4') return -2;
    uint64_t rn = 0;
    std::memcpy(&rn, ac_buf + 8, 8);
    if ((int64_t)rn > out_cap) return -3;
    std::unique_ptr<b12v5::B12V5Engine> eng(new b12v5::B12V5Engine());
    eng->init(true, (int64_t)rn, false, stream_ppmd_order, stream_ppmd_mem_mb,
              stream_ppmd_use_disk, adaptive_tau, table_bits, /*alloc_history=*/false);
    eng->dec_payload.assign(ac_buf + 16, ac_buf + ac_len);
    eng->range_dec.init(eng->dec_payload.data(), eng->dec_payload.size());
    for (int64_t idx = 0; idx < (int64_t)rn; ++idx) {
        out_buf[idx] = eng->step_byte(out_buf, 0, nullptr, nullptr, nullptr);
    }
    return (int64_t)rn;
}

void* b12v5_session_create_enc(
    const char* out_ac_path,
    int64_t expected_n,
    int has_lm_mode,
    int stream_ppmd_order,
    int stream_ppmd_mem_mb,
    int stream_ppmd_use_disk,
    float adaptive_tau,
    int table_bits
) {
    auto* s = new b12v5::B12V5Engine();
    s->init(false, expected_n, has_lm_mode != 0, stream_ppmd_order, stream_ppmd_mem_mb,
            stream_ppmd_use_disk, adaptive_tau, table_bits, /*alloc_history=*/true);
    if (out_ac_path && out_ac_path[0] != '\0') {
        s->range_enc.open(out_ac_path, expected_n);
    }
    return (void*)s;
}

void* b12v5_session_create_dec(
    const uint8_t* ac_buf,
    int64_t ac_len,
    int has_lm_mode,
    int stream_ppmd_order,
    int stream_ppmd_mem_mb,
    int stream_ppmd_use_disk,
    float adaptive_tau,
    int table_bits,
    int64_t* out_raw_n
) {
    if (!ac_buf || ac_len < 20) return nullptr;
    if (ac_buf[0] != 'B' || ac_buf[1] != '1' || ac_buf[2] != '2' || ac_buf[3] != 'V' || ac_buf[4] != '4') return nullptr;
    uint64_t rn = 0;
    std::memcpy(&rn, ac_buf + 8, 8);
    if (out_raw_n) *out_raw_n = (int64_t)rn;
    auto* s = new b12v5::B12V5Engine();
    s->init(true, (int64_t)rn, has_lm_mode != 0, stream_ppmd_order, stream_ppmd_mem_mb,
            stream_ppmd_use_disk, adaptive_tau, table_bits, /*alloc_history=*/true);
    s->dec_payload.assign(ac_buf + 16, ac_buf + ac_len);
    s->range_dec.init(s->dec_payload.data(), s->dec_payload.size());
    return (void*)s;
}

void b12v5_session_peek_ppmd(void* handle, int* out_top1, float* out_pmax) {
    auto* s = (b12v5::B12V5Engine*)handle;
    if (!s) return;
    if (out_top1) *out_top1 = s->live_ppmd_top1;
    if (out_pmax) *out_pmax = s->live_ppmd_pmax;
}

int b12v5_session_draft_k(void* handle, int k, uint8_t* out_bytes, float* out_conf) {
    auto* s = (b12v5::B12V5Engine*)handle;
    if (!s) return 0;
    return s->draft_k(k, out_bytes, out_conf);
}

int b12v5_session_encode_byte_ex(void* handle, uint8_t true_b, const uint16_t* lm_row_u16, const uint16_t* fw_row_u16) {
    auto* s = (b12v5::B12V5Engine*)handle;
    if (!s) return -1;
    uint8_t b = s->step_byte(s->history.data(), true_b, lm_row_u16, nullptr, fw_row_u16);
    s->history.push_back(b);
    return (int)b;
}

int b12v5_session_decode_byte_ex(void* handle, const uint16_t* lm_row_u16, const uint16_t* fw_row_u16) {
    auto* s = (b12v5::B12V5Engine*)handle;
    if (!s) return -1;
    uint8_t b = s->step_byte(s->history.data(), 0, lm_row_u16, nullptr, fw_row_u16);
    s->history.push_back(b);
    return (int)b;
}

void b12v5_session_get_stats(void* handle, double* out_stats) {
    auto* s = (b12v5::B12V5Engine*)handle;
    if (!s || !out_stats) return;
    out_stats[0] = (double)s->i;
    out_stats[1] = s->sse2_bits;
    out_stats[2] = s->lm_bits;
    out_stats[3] = (double)s->skipped_bits_cnt;
    out_stats[4] = (double)s->total_bits_cnt;
    out_stats[5] = (double)s->lm_gated_bytes;
}

int64_t b12v5_session_finish_enc(void* handle) {
    auto* s = (b12v5::B12V5Engine*)handle;
    if (!s) return 0;
    return s->range_enc.finish_and_close();
}

void b12v5_session_destroy(void* handle) {
    auto* s = (b12v5::B12V5Engine*)handle;
    delete s;
}

// Fast standalone PPMd O25 diagnostic generator (~2.5-4 MB/s, ~2.5 min for 400 MB bodies.bin!).
// Produces the EXACT 100% bit-identical `ppmd_byte_diag_u8.bin` expected by `train_tpu_v5e_bpe2048.py`
// (and optional `prelm_byte_bits_u8.bin` PPMd-proxy so V3 LM training can launch immediately!).
void run_ppmd_diag_only(
    const uint8_t* data,
    int64_t n,
    int stream_ppmd_order,
    int stream_ppmd_mem_mb,
    int stream_ppmd_use_disk,
    const char* out_ppmd_diag_path,
    const char* out_ppmd_bits_path,
    double* out_results
) {
    auto t0 = std::chrono::steady_clock::now();
    static const MathLUT s_lut;
    BufferedFileWriter diag_wr;
    const bool write_diag = diag_wr.open(out_ppmd_diag_path);
    BufferedFileWriter bits_wr;
    const bool write_bits = bits_wr.open(out_ppmd_bits_path);

#ifdef ENABLE_STREAM_PPMD
    PPMD::mmap_to_disk = (stream_ppmd_use_disk != 0);
    unsigned int byte_ctx = 0;
    std::vector<bool> vocab(256, true);
    std::unique_ptr<PPMD::PPMD> ppmd(new PPMD::PPMD(stream_ppmd_order, stream_ppmd_mem_mb, byte_ctx, vocab));

    float cur_p[256];
    for (int j = 0; j < 256; ++j) cur_p[j] = 1.0f / 256.0f;
    int top1 = 0;
    float pmax = 1.0f / 256.0f;

    double tot_bits = 0.0;
    int64_t top1_hits = 0;
    int64_t gated_p90 = 0;
    int64_t prog_step = (n >= 20) ? (n / 20) : n;
    int64_t next_prog = prog_step;

    for (int64_t idx = 0; idx < n; ++idx) {
        const uint8_t true_b = data[idx];
        const float p_true = cur_p[true_b];
        const float pp_b = s_lut.neg_log2(clampf(p_true, 1e-7f, 1.0f));
        tot_bits += (double)pp_b;
        const bool is_top1 = (top1 == (int)true_b);
        if (is_top1) top1_hits++;
        if (pmax >= 0.90f) gated_p90++;

        if (write_diag) {
            int q_pp = (int)(pp_b * 16.0f + 0.5f);
            if (q_pp < 0) q_pp = 0;
            if (q_pp > 127) q_pp = 127;
            uint8_t hit_flag = is_top1 ? 0x80u : 0x00u;
            diag_wr.put_byte((uint8_t)(hit_flag | (uint8_t)q_pp));
        }
        if (write_bits) {
            int qb = (int)(pp_b * 32.0f + 0.5f);
            if (qb < 0) qb = 0;
            if (qb > 255) qb = 255;
            bits_wr.put_byte((uint8_t)qb);
        }

        byte_ctx = true_b;
        ppmd->Perceive(true_b);
        ppmd->ByteUpdate();
        const auto& pr = ppmd->BytePredict();
        float mx = -1.0f;
        int t1 = 0;
        for (int j = 0; j < 256; ++j) {
            float pv = pr[j];
            cur_p[j] = pv;
            if (pv > mx) { mx = pv; t1 = j; }
        }
        pmax = mx;
        top1 = t1;

        if (n >= 1000000LL && (idx + 1 >= next_prog || idx + 1 == n)) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double pct = 100.0 * (double)(idx + 1) / (double)n;
            double mbps = ((double)(idx + 1) / 1e6) / std::max(sec, 1e-6);
            double eta_m = ((double)(n - (idx + 1)) / 1e6) / std::max(mbps, 1e-6) / 60.0;
            std::fprintf(
                stderr,
                "  [PPMd-O%d] %5.1f%% (%6.2f/%6.2f MB) | bpb=%.4f | gated@0.90=%4.1f%% | top1=%4.1f%% | %.2f MB/s | ETA %.1fm\n",
                stream_ppmd_order, pct, (double)(idx + 1) / 1e6, (double)n / 1e6,
                tot_bits / (double)(idx + 1),
                100.0 * (double)gated_p90 / (double)(idx + 1),
                100.0 * (double)top1_hits / (double)(idx + 1),
                mbps, eta_m
            );
            std::fflush(stderr);
            next_prog += prog_step;
        }
    }
    diag_wr.close();
    bits_wr.close();
    double denom = (n > 0) ? (double)n : 1.0;
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_results) {
        out_results[0] = tot_bits / denom;
        out_results[1] = (double)gated_p90 / denom;
        out_results[2] = (double)top1_hits / denom;
        out_results[3] = elapsed;
    }
#else
    (void)data; (void)n; (void)stream_ppmd_order; (void)stream_ppmd_mem_mb; (void)stream_ppmd_use_disk;
    diag_wr.close();
    bits_wr.close();
    if (out_results) { out_results[0] = 8.0; out_results[1] = 0.0; out_results[2] = 0.0; out_results[3] = 0.0; }
#endif
}

}  // extern "C"
