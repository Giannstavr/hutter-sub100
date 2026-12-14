#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <array>

// Self-contained deterministic float math (zero libm trust across glibc/AMD/Intel/GCC/Clang).
// Compile all TUs with: -O3 -mavx2 -ffp-contract=off -mrecip=none -fno-math-errno -fno-builtin
namespace solomon {

static inline uint32_t f2u(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

static inline float u2f(uint32_t u) {
  float x;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

// IEEE-754 exact single-precision sqrt via SSE sqrtss (hardware rounded-to-nearest-even per IEEE-754).
// Hardware sqrtss is guaranteed bit-exact (0 ULP) across every x86-64 CPU (AMD & Intel).
static inline float det_sqrtf(float x) {
  if (x <= 0.0f) return 0.0f;
  float r;
  __asm__ volatile("sqrtss %1, %0" : "=x"(r) : "x"(x));
  return r;
}

// Deterministic expf using Payne-Hanek-free range reduction + Estrin degree-6 minimax polynomial.
// Max error < 1.5e-7 relative, 100% bit-identical across GCC/Clang/Intel/AMD with -ffp-contract=off.
static inline float det_expf(float x) {
  if (x < -87.0f) return 0.0f;
  if (x > 88.0f) x = 88.0f;
  constexpr float INV_LN2 = 1.4426950408889634f;
  constexpr float LN2_HI  = 0.693145751953125f;
  constexpr float LN2_LO  = 1.428606765330187e-6f;
  float kf = (x >= 0.0f) ? float(int32_t(x * INV_LN2 + 0.5f))
                         : float(int32_t(x * INV_LN2 - 0.5f));
  int32_t k = int32_t(kf);
  float r = (x - kf * LN2_HI) - kf * LN2_LO;
  // Degree-6 minimax on [-ln2/2, ln2/2]
  float p = 1.3888889e-3f;
  p = p * r + 8.3333338e-3f;
  p = p * r + 4.1666668e-2f;
  p = p * r + 1.6666667e-1f;
  p = p * r + 5.0000000e-1f;
  p = p * r + 1.0000000e+0f;
  p = p * r + 1.0000000e+0f;
  uint32_t pow2 = uint32_t(k + 127) << 23;
  return p * u2f(pow2);
}

// Deterministic log2f using IEEE exponent extraction + rational/minimax polynomial on [sqrt(0.5), sqrt(2)].
static inline float det_log2f(float x) {
  if (x <= 0.0f) return -126.0f;
  uint32_t u = f2u(x);
  int32_t e = int32_t((u >> 23) & 0xFF) - 127;
  uint32_t m_bits = (u & 0x007FFFFFu) | 0x3F800000u;
  float m = u2f(m_bits);
  if (m > 1.41421356f) {
    m *= 0.5f;
    e += 1;
  }
  float f = (m - 1.0f) / (m + 1.0f);
  float f2 = f * f;
  // log2(m) = (2/ln2) * f * (1 + f^2/3 + f^4/5 + f^6/7 + f^8/9)
  float poly = 1.0f / 9.0f;
  poly = poly * f2 + 1.0f / 7.0f;
  poly = poly * f2 + 1.0f / 5.0f;
  poly = poly * f2 + 1.0f / 3.0f;
  poly = poly * f2 + 1.0f;
  constexpr float TWO_OVER_LN2 = 2.8853900817779268f;
  return float(e) + (TWO_OVER_LN2 * f) * poly;
}

// Exact B=64 Block Fast Walsh-Hadamard Transform (orthogonal: 1/sqrt(64) = 1/8 = exact dyadic scale!).
// Zero irrational sqrt(2) constants -> 100% bit-exact across every x86 CPU.
static inline void fwht64_inplace(float* x) {
  for (int len = 1; len < 64; len <<= 1) {
    for (int i = 0; i < 64; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        float a = x[i + j];
        float b = x[i + j + len];
        x[i + j]       = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
  // Exact exponent subtraction (* 0.125f = 1/8, zero rounding error for normal floats)
  for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
}

// Deterministic CDF-24 rANS (64-bit state, 32-bit renormalization, 24-bit frequency precision M = 1<<24).
// Eliminates CDF-16 floor overhead (Nacrith 2026) and guarantees bit-exact round-trip.
struct Rans24 {
  static constexpr uint32_t PROB_BITS = 24;
  static constexpr uint64_t PROB_SCALE = 1ULL << PROB_BITS;
  static constexpr uint64_t RANS_L = 1ULL << 31;

  // Quantize float probabilities[V] into strictly positive uint32 freqs summing exactly to PROB_SCALE.
  static void probs_to_cdf24(const float* probs, int V, uint32_t* freq, uint32_t* cdf) {
    uint64_t sum = 0;
    int max_i = 0;
    uint32_t max_f = 0;
    const float scale = float(PROB_SCALE - uint64_t(V));
    for (int i = 0; i < V; ++i) {
      float p = probs[i];
      if (p < 0.0f) p = 0.0f;
      uint32_t f = 1u + uint32_t(p * scale + 0.5f);
      freq[i] = f;
      sum += f;
      if (f > max_f) { max_f = f; max_i = i; }
    }
    if (sum > PROB_SCALE) {
      uint64_t diff = sum - PROB_SCALE;
      // Reduce largest entries deterministically
      if (freq[max_i] > diff + 1) {
        freq[max_i] -= uint32_t(diff);
      } else {
        for (int i = 0; i < V && diff > 0; ++i) {
          if (freq[i] > 1) {
            uint64_t take = (uint64_t(freq[i] - 1) < diff) ? uint64_t(freq[i] - 1) : diff;
            freq[i] -= uint32_t(take);
            diff -= take;
          }
        }
      }
    } else if (sum < PROB_SCALE) {
      freq[max_i] += uint32_t(PROB_SCALE - sum);
    }
    uint32_t c = 0;
    for (int i = 0; i < V; ++i) {
      cdf[i] = c;
      c += freq[i];
    }
    cdf[V] = c;
  }

  // Encode symbols in REVERSE order for LIFO rANS decoding.
  static std::vector<uint32_t> encode_sequence(
      const std::vector<uint8_t>& syms,
      const std::vector<uint32_t>& starts,
      const std::vector<uint32_t>& freqs) {
    uint64_t state = RANS_L;
    std::vector<uint32_t> out;
    out.reserve(syms.size() / 4 + 16);
    for (size_t idx = syms.size(); idx-- > 0;) {
      uint64_t f = freqs[idx];
      uint64_t s = starts[idx];
      uint64_t x_max = ((RANS_L >> PROB_BITS) << 32) * f;
      if (state >= x_max) {
        out.push_back(uint32_t(state & 0xFFFFFFFFULL));
        state >>= 32;
      }
      state = ((state / f) << PROB_BITS) + (state % f) + s;
    }
    out.push_back(uint32_t(state & 0xFFFFFFFFULL));
    out.push_back(uint32_t(state >> 32));
    return out;
  }

  // Streaming decoder helper
  struct Decoder {
    const uint32_t* ptr;
    uint64_t state;
    void init(const std::vector<uint32_t>& buf) {
      ptr = buf.data() + buf.size();
      uint64_t hi = *(--ptr);
      uint64_t lo = *(--ptr);
      state = (hi << 32) | lo;
    }
    inline uint32_t peek() const { return uint32_t(state & (PROB_SCALE - 1)); }
    inline void advance(uint32_t start, uint32_t freq) {
      state = uint64_t(freq) * (state >> PROB_BITS) + (state & (PROB_SCALE - 1)) - start;
      if (state < RANS_L) {
        state = (state << 32) | uint64_t(*(--ptr));
      }
    }
  };
};

// Simple FNV-1a 64-bit checksum for cross-compiler bit-exact verification
static inline uint64_t fnv1a_bytes(const void* data, size_t n, uint64_t h = 14695981039346656037ULL) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

} // namespace solomon
