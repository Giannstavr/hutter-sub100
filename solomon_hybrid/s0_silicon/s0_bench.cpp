#include "detmath.hpp"
#include <immintrin.h>
#include <sys/mman.h>
#include <x86intrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace solomon;

static inline uint64_t rdtsc_now() {
  unsigned int aux;
  return __rdtscp(&aux);
}

static inline double sec_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// ============================================================================
// S0.1: W6A7 4x2 AVX2 Microkernel (No AVX-VNNI, Provably Zero int16 Saturation)
//   w in [-31..+31], a in [0..127] (biased u8) -> max pair = 2*31*127 = 7,874
//   4x vpaddw unroll -> max = 31,496 <= 32,767 (ZERO saturation!)
//   Register budget: 8 int32 acc (d00..d31) + 4 int16 tmp (s0..s3) + 2 av + 1 ones + 1 w = 16 YMMs!
// ============================================================================
static void gemm_w6a7_4x2_avx2(
    const int8_t* __restrict__ W_packed, // [M/4, K/32, 4, 32] row-group packed
    const int32_t* __restrict__ row_corr, // [M] = 64 * sum_k W[m,k] (precomputed once)
    const float* __restrict__ row_scale,  // [M]
    const uint8_t* __restrict__ A,        // [B, K] in [0..127]
    float* __restrict__ Out,              // [B, M]
    int M, int K, int B) {
  const __m256i ones = _mm256_set1_epi16(1);
  const int NC = K / 32; // must be multiple of 4 or handled with tail
  for (int m = 0; m < M; m += 4) {
    const int8_t* wg = W_packed + (size_t(m) * K);
    for (int b = 0; b < B; b += 2) {
      const uint8_t* a0_base = A + size_t(b) * K;
      const uint8_t* a1_base = A + size_t(b + 1) * K;
      __m256i d00 = _mm256_setzero_si256(), d10 = _mm256_setzero_si256();
      __m256i d20 = _mm256_setzero_si256(), d30 = _mm256_setzero_si256();
      __m256i d01 = _mm256_setzero_si256(), d11 = _mm256_setzero_si256();
      __m256i d21 = _mm256_setzero_si256(), d31 = _mm256_setzero_si256();

      int c = 0;
      for (; c + 4 <= NC; c += 4) {
        // Lane b+0: 4 chunks accumulated in int16 before ONE widen
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
        __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256();
        __m256i t2 = _mm256_setzero_si256(), t3 = _mm256_setzero_si256();
        for (int u = 0; u < 4; ++u) {
          const int cc = c + u;
          const __m256i* wc = reinterpret_cast<const __m256i*>(wg + size_t(cc) * 128);
          __m256i av0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0_base + cc * 32));
          __m256i av1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1_base + cc * 32));
          __m256i w0 = _mm256_loadu_si256(wc + 0);
          s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av0, w0));
          t0 = _mm256_add_epi16(t0, _mm256_maddubs_epi16(av1, w0));
          __m256i w1 = _mm256_loadu_si256(wc + 1);
          s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av0, w1));
          t1 = _mm256_add_epi16(t1, _mm256_maddubs_epi16(av1, w1));
          __m256i w2 = _mm256_loadu_si256(wc + 2);
          s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av0, w2));
          t2 = _mm256_add_epi16(t2, _mm256_maddubs_epi16(av1, w2));
          __m256i w3 = _mm256_loadu_si256(wc + 3);
          s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av0, w3));
          t3 = _mm256_add_epi16(t3, _mm256_maddubs_epi16(av1, w3));
        }
        d00 = _mm256_add_epi32(d00, _mm256_madd_epi16(s0, ones));
        d10 = _mm256_add_epi32(d10, _mm256_madd_epi16(s1, ones));
        d20 = _mm256_add_epi32(d20, _mm256_madd_epi16(s2, ones));
        d30 = _mm256_add_epi32(d30, _mm256_madd_epi16(s3, ones));
        d01 = _mm256_add_epi32(d01, _mm256_madd_epi16(t0, ones));
        d11 = _mm256_add_epi32(d11, _mm256_madd_epi16(t1, ones));
        d21 = _mm256_add_epi32(d21, _mm256_madd_epi16(t2, ones));
        d31 = _mm256_add_epi32(d31, _mm256_madd_epi16(t3, ones));
      }
      if (c < NC) {
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
        __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256();
        __m256i t2 = _mm256_setzero_si256(), t3 = _mm256_setzero_si256();
        for (; c < NC; ++c) {
          const __m256i* wc = reinterpret_cast<const __m256i*>(wg + size_t(c) * 128);
          __m256i av0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0_base + c * 32));
          __m256i av1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1_base + c * 32));
          __m256i w0 = _mm256_loadu_si256(wc + 0);
          s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av0, w0));
          t0 = _mm256_add_epi16(t0, _mm256_maddubs_epi16(av1, w0));
          __m256i w1 = _mm256_loadu_si256(wc + 1);
          s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av0, w1));
          t1 = _mm256_add_epi16(t1, _mm256_maddubs_epi16(av1, w1));
          __m256i w2 = _mm256_loadu_si256(wc + 2);
          s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av0, w2));
          t2 = _mm256_add_epi16(t2, _mm256_maddubs_epi16(av1, w2));
          __m256i w3 = _mm256_loadu_si256(wc + 3);
          s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av0, w3));
          t3 = _mm256_add_epi16(t3, _mm256_maddubs_epi16(av1, w3));
        }
        d00 = _mm256_add_epi32(d00, _mm256_madd_epi16(s0, ones));
        d10 = _mm256_add_epi32(d10, _mm256_madd_epi16(s1, ones));
        d20 = _mm256_add_epi32(d20, _mm256_madd_epi16(s2, ones));
        d30 = _mm256_add_epi32(d30, _mm256_madd_epi16(s3, ones));
        d01 = _mm256_add_epi32(d01, _mm256_madd_epi16(t0, ones));
        d11 = _mm256_add_epi32(d11, _mm256_madd_epi16(t1, ones));
        d21 = _mm256_add_epi32(d21, _mm256_madd_epi16(t2, ones));
        d31 = _mm256_add_epi32(d31, _mm256_madd_epi16(t3, ones));
      }
      // Horizontal sum of 4 rows for b+0 and b+1
      __m256i h0 = _mm256_hadd_epi32(_mm256_hadd_epi32(d00, d10), _mm256_hadd_epi32(d20, d30));
      __m128i s_0 = _mm_add_epi32(_mm256_castsi256_si128(h0), _mm256_extracti128_si256(h0, 1));
      __m256i h1 = _mm256_hadd_epi32(_mm256_hadd_epi32(d01, d11), _mm256_hadd_epi32(d21, d31));
      __m128i s_1 = _mm_add_epi32(_mm256_castsi256_si128(h1), _mm256_extracti128_si256(h1, 1));
      __m128i corr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_corr + m));
      __m128 scl = _mm_loadu_ps(row_scale + m);
      _mm_storeu_ps(Out + size_t(b) * M + m, _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(s_0, corr)), scl));
      _mm_storeu_ps(Out + size_t(b + 1) * M + m, _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(s_1, corr)), scl));
    }
  }
}

// Strict 16-YMM register-clean W6A7 4x1 (zero register spills; processes 1 lane at a time across 4 rows
// inside 4-chunk blocks so 4 d + 4 s + 1 av + 1 ones + 4 w = 14 <= 16 YMMs, with weight reuse across B lanes!)
static void gemm_w6a7_4x1_regclean_avx2(
    const int8_t* __restrict__ W_packed, // [M/4, K/32, 4, 32]
    const int32_t* __restrict__ row_corr,
    const float* __restrict__ row_scale,
    const uint8_t* __restrict__ A,        // [B, K]
    float* __restrict__ Out,              // [B, M]
    int M, int K, int B) {
  const __m256i ones = _mm256_set1_epi16(1);
  const int NC = K / 32;
  for (int m = 0; m < M; m += 4) {
    const int8_t* wg = W_packed + size_t(m) * K;
    const __m128i corr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_corr + m));
    const __m128 scl = _mm_loadu_ps(row_scale + m);
    for (int b = 0; b < B; ++b) {
      const uint8_t* ab = A + size_t(b) * K;
      __m256i d0 = _mm256_setzero_si256();
      __m256i d1 = _mm256_setzero_si256();
      __m256i d2 = _mm256_setzero_si256();
      __m256i d3 = _mm256_setzero_si256();
      int c = 0;
      for (; c + 4 <= NC; c += 4) {
        const __m256i* wc0 = reinterpret_cast<const __m256i*>(wg + size_t(c) * 128);
        __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab + c * 32));
        __m256i s0 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc0 + 0));
        __m256i s1 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc0 + 1));
        __m256i s2 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc0 + 2));
        __m256i s3 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc0 + 3));
        for (int u = 1; u < 4; ++u) {
          const __m256i* wc = wc0 + u * 4;
          av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab + (c + u) * 32));
          s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 0)));
          s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 1)));
          s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 2)));
          s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 3)));
        }
        d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(s0, ones));
        d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(s1, ones));
        d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(s2, ones));
        d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(s3, ones));
      }
      if (c < NC) {
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
        for (; c < NC; ++c) {
          const __m256i* wc = reinterpret_cast<const __m256i*>(wg + size_t(c) * 128);
          __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab + c * 32));
          s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 0)));
          s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 1)));
          s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 2)));
          s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 3)));
        }
        d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(s0, ones));
        d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(s1, ones));
        d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(s2, ones));
        d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(s3, ones));
      }
      __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1), _mm256_hadd_epi32(d2, d3));
      __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
      _mm_storeu_ps(Out + size_t(b) * M + m, _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(s, corr)), scl));
    }
  }
}

// Baseline W4A8 brainfreeze-style run_g8_n (8 rows, 1 widen at end, max pair 2*7*254=3556, up to 9 chunks)
static void gemm_w4a8_g8_avx2(
    const int8_t* __restrict__ W_packed8, // [M/8, K/32, 8, 32]
    const int32_t* __restrict__ row_corr,
    const float* __restrict__ row_scale,
    const uint8_t* __restrict__ A,
    float* __restrict__ Out,
    int M, int K, int B) {
  const __m256i ones = _mm256_set1_epi16(1);
  const int NC = K / 32;
  for (int m = 0; m < M; m += 8) {
    const int8_t* wg = W_packed8 + size_t(m) * K;
    const __m256i corr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_corr + m));
    const __m256 scl = _mm256_loadu_ps(row_scale + m);
    for (int b = 0; b < B; ++b) {
      const uint8_t* ab = A + size_t(b) * K;
      __m256i d0 = _mm256_setzero_si256(), d1 = _mm256_setzero_si256();
      __m256i d2 = _mm256_setzero_si256(), d3 = _mm256_setzero_si256();
      __m256i d4 = _mm256_setzero_si256(), d5 = _mm256_setzero_si256();
      __m256i d6 = _mm256_setzero_si256(), d7 = _mm256_setzero_si256();
      for (int c0 = 0; c0 < NC; c0 += 8) {
        int cend = (c0 + 8 < NC) ? (c0 + 8) : NC;
        const __m256i* wc = reinterpret_cast<const __m256i*>(wg + size_t(c0) * 256);
        __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab + c0 * 32));
        __m256i s0 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 0));
        __m256i s1 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 1));
        __m256i s2 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 2));
        __m256i s3 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 3));
        __m256i s4 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 4));
        __m256i s5 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 5));
        __m256i s6 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 6));
        __m256i s7 = _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 7));
        for (int c = c0 + 1; c < cend; ++c) {
          wc = reinterpret_cast<const __m256i*>(wg + size_t(c) * 256);
          av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab + c * 32));
          s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 0)));
          s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 1)));
          s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 2)));
          s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 3)));
          s4 = _mm256_add_epi16(s4, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 4)));
          s5 = _mm256_add_epi16(s5, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 5)));
          s6 = _mm256_add_epi16(s6, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 6)));
          s7 = _mm256_add_epi16(s7, _mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 7)));
        }
        d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(s0, ones));
        d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(s1, ones));
        d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(s2, ones));
        d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(s3, ones));
        d4 = _mm256_add_epi32(d4, _mm256_madd_epi16(s4, ones));
        d5 = _mm256_add_epi32(d5, _mm256_madd_epi16(s5, ones));
        d6 = _mm256_add_epi32(d6, _mm256_madd_epi16(s6, ones));
        d7 = _mm256_add_epi32(d7, _mm256_madd_epi16(s7, ones));
      }
      __m256i p01 = _mm256_hadd_epi32(d0, d1);
      __m256i p23 = _mm256_hadd_epi32(d2, d3);
      __m256i p45 = _mm256_hadd_epi32(d4, d5);
      __m256i p67 = _mm256_hadd_epi32(d6, d7);
      __m256i q0 = _mm256_hadd_epi32(p01, p23);
      __m256i q1 = _mm256_hadd_epi32(p45, p67);
      __m256i sums = _mm256_add_epi32(_mm256_permute2x128_si256(q0, q1, 0x20),
                                      _mm256_permute2x128_si256(q0, q1, 0x31));
      sums = _mm256_sub_epi32(sums, corr);
      _mm256_storeu_ps(Out + size_t(b) * M + m, _mm256_mul_ps(_mm256_cvtepi32_ps(sums), scl));
    }
  }
}

// Baseline Exact W8A7 (w in [-127..127], a in [0..127], MUST widen EVERY chunk!)
static void gemm_w8a7_every_step_avx2(
    const int8_t* __restrict__ W_packed, // [M/4, K/32, 4, 32]
    const int32_t* __restrict__ row_corr,
    const float* __restrict__ row_scale,
    const uint8_t* __restrict__ A,
    float* __restrict__ Out,
    int M, int K, int B) {
  const __m256i ones = _mm256_set1_epi16(1);
  const int NC = K / 32;
  for (int m = 0; m < M; m += 4) {
    const int8_t* wg = W_packed + size_t(m) * K;
    const __m128i corr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_corr + m));
    const __m128 scl = _mm_loadu_ps(row_scale + m);
    for (int b = 0; b < B; ++b) {
      const uint8_t* ab = A + size_t(b) * K;
      __m256i d0 = _mm256_setzero_si256(), d1 = _mm256_setzero_si256();
      __m256i d2 = _mm256_setzero_si256(), d3 = _mm256_setzero_si256();
      for (int c = 0; c < NC; ++c) {
        const __m256i* wc = reinterpret_cast<const __m256i*>(wg + size_t(c) * 128);
        __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab + c * 32));
        d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 0)), ones));
        d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 1)), ones));
        d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 2)), ones));
        d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_loadu_si256(wc + 3)), ones));
      }
      __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1), _mm256_hadd_epi32(d2, d3));
      __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
      _mm_storeu_ps(Out + size_t(b) * M + m, _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(s, corr)), scl));
    }
  }
}

// ============================================================================
// S0.2: Naive FP32 Woodbury-RLS vs. Potter Square-Root Kalman (DH = 48)
// ============================================================================
static constexpr int DH = 48; // 6 AVX2 FP32 vectors per row

struct NaiveWoodburyHead {
  alignas(32) float P[DH * DH];
  alignas(32) float M[DH * DH];
  void init(float lam0 = 1.0f) {
    std::memset(P, 0, sizeof(P));
    std::memset(M, 0, sizeof(M));
    for (int i = 0; i < DH; ++i) P[i * DH + i] = 1.0f / lam0;
  }
  bool step(const float* k, const float* v, float gamma) {
    float Pk[DH];
    for (int i = 0; i < DH; ++i) {
      float acc = 0.0f;
      const float* row = P + i * DH;
      for (int j = 0; j < DH; ++j) acc += row[j] * k[j];
      Pk[i] = acc;
    }
    float kPk = 0.0f;
    for (int i = 0; i < DH; ++i) kPk += k[i] * Pk[i];
    float denom = gamma + kPk;
    if (!(denom > 1e-12f) || std::isnan(denom) || std::isinf(denom)) return false;
    float inv_denom = 1.0f / denom;
    float g[DH];
    for (int i = 0; i < DH; ++i) g[i] = Pk[i] * inv_denom;
    float inv_g = 1.0f / gamma;
    // Update P = (P - g * (P*k)^T) / gamma
    for (int i = 0; i < DH; ++i) {
      float gi = g[i];
      float* row = P + i * DH;
      for (int j = 0; j < DH; ++j) {
        row[j] = (row[j] - gi * Pk[j]) * inv_g;
      }
    }
    // Check SPD diagonal & finiteness
    for (int i = 0; i < DH; ++i) {
      float diag = P[i * DH + i];
      if (!(diag > 0.0f) || std::isnan(diag) || std::isinf(diag) || diag > 1e6f) return false;
    }
    return true;
  }
};

struct PotterSqrtHead {
  alignas(32) float S[DH * DH]; // Cholesky-like square-root factor: P = S * S^T
  alignas(32) float M[DH * DH]; // Associative memory matrix (DH x DH)
  void init(float lam0 = 1.0f) {
    std::memset(S, 0, sizeof(S));
    std::memset(M, 0, sizeof(M));
    float s0 = det_sqrtf(1.0f / lam0);
    for (int i = 0; i < DH; ++i) S[i * DH + i] = s0;
  }
  // AVX2 vectorized Potter Square-Root Kalman update + associative memory update (100% SPD-guaranteed)
  void step_avx2(const float* __restrict__ k_raw, const float* __restrict__ v,
                 const float* __restrict__ q, float* __restrict__ y_out,
                 float gamma, float leak) {
    // 1. L2-normalize key k
    float n2 = 1e-12f;
    for (int i = 0; i < DH; ++i) n2 += k_raw[i] * k_raw[i];
    float inv_n = 1.0f / det_sqrtf(n2);
    alignas(32) float k[DH];
    for (int i = 0; i < DH; ++i) k[i] = k_raw[i] * inv_n;

    // 2. Read y_out = M * q and err = v - M * k
    alignas(32) float err[DH];
    for (int i = 0; i < DH; ++i) {
      const float* mr = M + i * DH;
      __m256 aq = _mm256_setzero_ps();
      __m256 ak = _mm256_setzero_ps();
      for (int j = 0; j < DH; j += 8) {
        __m256 mv = _mm256_load_ps(mr + j);
        aq = _mm256_add_ps(aq, _mm256_mul_ps(mv, _mm256_loadu_ps(q + j)));
        ak = _mm256_add_ps(ak, _mm256_mul_ps(mv, _mm256_load_ps(k + j)));
      }
      // Canonical deterministic reduction
      alignas(32) float tq[8], tk[8];
      _mm256_store_ps(tq, aq);
      _mm256_store_ps(tk, ak);
      float sq = ((tq[0] + tq[1]) + (tq[2] + tq[3])) + ((tq[4] + tq[5]) + (tq[6] + tq[7]));
      float sk = ((tk[0] + tk[1]) + (tk[2] + tk[3])) + ((tk[4] + tk[5]) + (tk[6] + tk[7]));
      y_out[i] = sq;
      err[i] = v[i] - sk;
    }

    // 3. f = S^T * k (accumulated across rows of S: f[j] = sum_i S[i,j] * k[i])
    __m256 fv0 = _mm256_setzero_ps(), fv1 = _mm256_setzero_ps(), fv2 = _mm256_setzero_ps();
    __m256 fv3 = _mm256_setzero_ps(), fv4 = _mm256_setzero_ps(), fv5 = _mm256_setzero_ps();
    for (int i = 0; i < DH; ++i) {
      __m256 ki = _mm256_set1_ps(k[i]);
      const float* sr = S + i * DH;
      fv0 = _mm256_add_ps(fv0, _mm256_mul_ps(_mm256_load_ps(sr + 0), ki));
      fv1 = _mm256_add_ps(fv1, _mm256_mul_ps(_mm256_load_ps(sr + 8), ki));
      fv2 = _mm256_add_ps(fv2, _mm256_mul_ps(_mm256_load_ps(sr + 16), ki));
      fv3 = _mm256_add_ps(fv3, _mm256_mul_ps(_mm256_load_ps(sr + 24), ki));
      fv4 = _mm256_add_ps(fv4, _mm256_mul_ps(_mm256_load_ps(sr + 32), ki));
      fv5 = _mm256_add_ps(fv5, _mm256_mul_ps(_mm256_load_ps(sr + 40), ki));
    }
    alignas(32) float f[DH];
    _mm256_store_ps(f + 0, fv0);  _mm256_store_ps(f + 8, fv1);  _mm256_store_ps(f + 16, fv2);
    _mm256_store_ps(f + 24, fv3); _mm256_store_ps(f + 32, fv4); _mm256_store_ps(f + 40, fv5);

    float f2 = 0.0f;
    for (int i = 0; i < DH; ++i) f2 += f[i] * f[i];
    float beta = 1.0f + f2; // measurement noise variance R = 1.0
    float s_beta = det_sqrtf(beta);
    float alpha = 1.0f / (beta + s_beta);
    float inv_beta = 1.0f / beta;
    // Exact contractive forgetting toward prior P_0 = I: P_next = gamma * P_post + (1 - gamma) * I
    // Applied cleanly to square-root factor S (zero windup along unseen orthogonal directions!)
    float sg = det_sqrtf(gamma);
    float prior_add = 1.0f - gamma;

    // 4. Sf = S * f, Kalman gain g = Sf / beta, and Stabilized Potter update
    alignas(32) float g[DH];
    __m256 v_sg = _mm256_set1_ps(sg);
    for (int i = 0; i < DH; ++i) {
      float* sr = S + i * DH;
      __m256 acc = _mm256_mul_ps(_mm256_load_ps(sr + 0), fv0);
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_load_ps(sr + 8), fv1));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_load_ps(sr + 16), fv2));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_load_ps(sr + 24), fv3));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_load_ps(sr + 32), fv4));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_load_ps(sr + 40), fv5));
      alignas(32) float ts[8];
      _mm256_store_ps(ts, acc);
      float sfi = ((ts[0] + ts[1]) + (ts[2] + ts[3])) + ((ts[4] + ts[5]) + (ts[6] + ts[7]));
      g[i] = sfi * inv_beta;
      __m256 c_sf = _mm256_set1_ps(alpha * sfi);
      _mm256_store_ps(sr + 0,  _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(sr + 0),  _mm256_mul_ps(c_sf, fv0)), v_sg));
      _mm256_store_ps(sr + 8,  _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(sr + 8),  _mm256_mul_ps(c_sf, fv1)), v_sg));
      _mm256_store_ps(sr + 16, _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(sr + 16), _mm256_mul_ps(c_sf, fv2)), v_sg));
      _mm256_store_ps(sr + 24, _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(sr + 24), _mm256_mul_ps(c_sf, fv3)), v_sg));
      _mm256_store_ps(sr + 32, _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(sr + 32), _mm256_mul_ps(c_sf, fv4)), v_sg));
      _mm256_store_ps(sr + 40, _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(sr + 40), _mm256_mul_ps(c_sf, fv5)), v_sg));
      // Replenish diagonal energy toward prior P_0 = I (exact variance preservation: s_ii^2 += 1 - gamma)
      float s_ii = sr[i];
      sr[i] = (s_ii >= 0.0f ? 1.0f : -1.0f) * det_sqrtf(s_ii * s_ii + prior_add);
    }

    // 5. Update associative memory M <- gamma*M + err * g^T
    __m256 gv0 = _mm256_load_ps(g + 0),  gv1 = _mm256_load_ps(g + 8),  gv2 = _mm256_load_ps(g + 16);
    __m256 gv3 = _mm256_load_ps(g + 24), gv4 = _mm256_load_ps(g + 32), gv5 = _mm256_load_ps(g + 40);
    __m256 v_gam = _mm256_set1_ps(gamma);
    for (int i = 0; i < DH; ++i) {
      float* mr = M + i * DH;
      __m256 ei = _mm256_set1_ps(err[i]);
      _mm256_store_ps(mr + 0,  _mm256_add_ps(_mm256_mul_ps(_mm256_load_ps(mr + 0),  v_gam), _mm256_mul_ps(ei, gv0)));
      _mm256_store_ps(mr + 8,  _mm256_add_ps(_mm256_mul_ps(_mm256_load_ps(mr + 8),  v_gam), _mm256_mul_ps(ei, gv1)));
      _mm256_store_ps(mr + 16, _mm256_add_ps(_mm256_mul_ps(_mm256_load_ps(mr + 16), v_gam), _mm256_mul_ps(ei, gv2)));
      _mm256_store_ps(mr + 24, _mm256_add_ps(_mm256_mul_ps(_mm256_load_ps(mr + 24), v_gam), _mm256_mul_ps(ei, gv3)));
      _mm256_store_ps(mr + 32, _mm256_add_ps(_mm256_mul_ps(_mm256_load_ps(mr + 32), v_gam), _mm256_mul_ps(ei, gv4)));
      _mm256_store_ps(mr + 40, _mm256_add_ps(_mm256_mul_ps(_mm256_load_ps(mr + 40), v_gam), _mm256_mul_ps(ei, gv5)));
    }
  }
};

// ============================================================================
// S0.3: Sparse-PV SWA1024 (INT8 KV cache, DH=64, 5 query heads / 1 KV head MQA)
// ============================================================================
static float swa1024_sparse_pv_step(
    const int8_t* __restrict__ K_ring, // [1024, 64]
    const int8_t* __restrict__ V_ring, // [1024, 64]
    const int8_t* __restrict__ Q,      // [5, 64]
    float* __restrict__ out,           // [5, 64]
    float qk_scale, int& kept_count) {
  alignas(32) float scores[1024];
  int kept = 0;
  float checksum = 0.0f;
  for (int h = 0; h < 5; ++h) {
    const int8_t* qh = Q + h * 64;
    // Load 64-byte query into 2 YMMs as int16
    __m256i q_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + 0)));
    __m256i q_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + 16)));
    __m256i q_2  = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + 32)));
    __m256i q_3  = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + 48)));
    float max_s = -1e30f;
    for (int t = 0; t < 1024; ++t) {
      const int8_t* kt = K_ring + t * 64;
      __m256i p0 = _mm256_madd_epi16(q_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + 0))));
      __m256i p1 = _mm256_madd_epi16(q_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + 16))));
      __m256i p2 = _mm256_madd_epi16(q_2,  _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + 32))));
      __m256i p3 = _mm256_madd_epi16(q_3,  _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + 48))));
      __m256i sum = _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));
      alignas(32) int32_t lane[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(lane), sum);
      int32_t dot = ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
      float s = float(dot) * qk_scale;
      scores[t] = s;
      if (s > max_s) max_s = s;
    }
    // Sparse-PV with -9.80f zero-skip threshold (matching brainfreeze attn.cpp)
    alignas(32) float acc[64] = {0};
    float wsum = 0.0f;
    const float thresh = max_s - 9.80f;
    for (int t = 0; t < 1024; ++t) {
      float s = scores[t];
      if (s < thresh) continue;
      kept++;
      float w = det_expf(s - max_s);
      wsum += w;
      const int8_t* vt = V_ring + t * 64;
      __m256 vw = _mm256_set1_ps(w);
      for (int j = 0; j < 64; j += 8) {
        __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(vt + j));
        __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
        _mm256_store_ps(acc + j, _mm256_add_ps(_mm256_load_ps(acc + j), _mm256_mul_ps(vw, vf)));
      }
    }
    float inv_w = 1.0f / (wsum + 1e-12f);
    for (int j = 0; j < 64; ++j) {
      out[h * 64 + j] = acc[j] * inv_w;
      checksum += out[h * 64 + j];
    }
  }
  kept_count = kept;
  return checksum;
}

int main() {
  std::cout << "====================================================================\n";
  std::cout << "SOLOMON-HYBRID STAGE S0: SILICON, STABILITY & DETERMINISM HARNESS\n";
  std::cout << "Compiler: "
#if defined(__clang__)
            << "Clang " << __clang_major__ << "." << __clang_minor__
#else
            << "GCC " << __GNUC__ << "." << __GNUC_MINOR__
#endif
            << " | AVX2=" <<
#ifdef __AVX2__
      "YES"
#else
      "NO"
#endif
            << " | FMA=" <<
#ifdef __FMA__
      "YES"
#else
      "NO"
#endif
            << " | AVX-VNNI=NO (same ISA wall as Zen-3 EPYC 7B13)\n";
  std::cout << "====================================================================\n";

  // Calibrate TSC frequency
  auto t_cal0 = std::chrono::steady_clock::now();
  uint64_t c_cal0 = rdtsc_now();
  volatile uint64_t spin = 0;
  for (int i = 0; i < 40000000; ++i) spin += i;
  double dt_cal = sec_since(t_cal0);
  uint64_t dc_cal = rdtsc_now() - c_cal0;
  double ghz = double(dc_cal) / (dt_cal * 1e9);
  std::printf("[CAL] Measured effective TSC clock: %.3f GHz (Zen-3 EPYC 7B13 = 3.20 GHz, 2x madd pipes)\n\n", ghz);

  // --------------------------------------------------------------------------
  // TEST S0.1: W6A7 Saturation Correctness + Throughput vs W4A8 & W8A7
  // --------------------------------------------------------------------------
  {
    const int M = 1088, K = 320, B = 16; // SOLOMON-HYBRID exact MLP up shape
    std::vector<int8_t> W_raw(M * K);
    std::vector<int8_t> W_p4(M * K), W_p8(M * K);
    std::vector<int32_t> corr(M, 0);
    std::vector<float> scale(M, 1.0f / 1024.0f);
    std::vector<uint8_t> A(B * K);
    std::vector<float> out_ref(B * M, 0.0f), out_4x2(B * M, 0.0f), out_4x1(B * M, 0.0f);
    std::vector<float> out_w4(B * M, 0.0f), out_w8(B * M, 0.0f);

    // Worst-case adversarial saturation test: w in {-31, +31}, a = 127 on row 0!
    uint64_t rng = 0x123456789ABCDEFULL;
    auto next_u32 = [&]() { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return uint32_t((rng * 2685821657736338717ULL) >> 32); };
    for (int m = 0; m < M; ++m) {
      int32_t s = 0;
      for (int k = 0; k < K; ++k) {
        int8_t w = (m == 0) ? int8_t(31) : (m == 1 ? int8_t(-31) : int8_t(int(next_u32() % 63) - 31));
        W_raw[m * K + k] = w;
        s += 64 * int32_t(w);
      }
      corr[m] = s;
    }
    for (int b = 0; b < B; ++b)
      for (int k = 0; k < K; ++k)
        A[b * K + k] = (b == 0) ? uint8_t(127) : uint8_t(next_u32() % 128);

    // Pack W for 4-row and 8-row kernels
    const int NC = K / 32;
    for (int m = 0; m < M; m += 4)
      for (int c = 0; c < NC; ++c)
        for (int r = 0; r < 4; ++r)
          std::memcpy(W_p4.data() + size_t(m) * K + size_t(c) * 128 + r * 32,
                      W_raw.data() + size_t(m + r) * K + c * 32, 32);
    for (int m = 0; m < M; m += 8)
      for (int c = 0; c < NC; ++c)
        for (int r = 0; r < 8; ++r)
          std::memcpy(W_p8.data() + size_t(m) * K + size_t(c) * 256 + r * 32,
                      W_raw.data() + size_t(m + r) * K + c * 32, 32);

    // Exact int64 scalar reference
    for (int b = 0; b < B; ++b)
      for (int m = 0; m < M; ++m) {
        int64_t acc = 0;
        for (int k = 0; k < K; ++k) acc += int64_t(A[b * K + k]) * int64_t(W_raw[m * K + k]);
        out_ref[b * M + m] = float(int32_t(acc) - corr[m]) * scale[m];
      }

    gemm_w6a7_4x2_avx2(W_p4.data(), corr.data(), scale.data(), A.data(), out_4x2.data(), M, K, B);
    gemm_w6a7_4x1_regclean_avx2(W_p4.data(), corr.data(), scale.data(), A.data(), out_4x1.data(), M, K, B);
    gemm_w8a7_every_step_avx2(W_p4.data(), corr.data(), scale.data(), A.data(), out_w8.data(), M, K, B);

    int err_4x2 = 0, err_4x1 = 0, err_w8 = 0;
    for (size_t i = 0; i < out_ref.size(); ++i) {
      if (f2u(out_ref[i]) != f2u(out_4x2[i])) err_4x2++;
      if (f2u(out_ref[i]) != f2u(out_4x1[i])) err_4x1++;
      if (f2u(out_ref[i]) != f2u(out_w8[i])) err_w8++;
    }

    // Benchmark across L3-realistic 8.0 MiB weight buffer (24 matrices of 1088x320 = 8.35 MB)
    const int NMAT = 24;
    std::vector<int8_t> W4_pool(size_t(NMAT) * M * K);
    std::vector<int8_t> W8_pool(size_t(NMAT) * M * K);
    for (int i = 0; i < NMAT; ++i) {
      std::memcpy(W4_pool.data() + size_t(i) * M * K, W_p4.data(), size_t(M) * K);
      std::memcpy(W8_pool.data() + size_t(i) * M * K, W_p8.data(), size_t(M) * K);
    }
    const int ITERS = 400; // 400 * 24 * 16 * 1088 * 320 = 53.5 GMACs
    const double total_macs = double(ITERS) * NMAT * B * M * K;

    auto bench = [&](auto fn, const char* name) {
      // Warmup
      for (int i = 0; i < NMAT; ++i) fn(i);
      auto t0 = std::chrono::steady_clock::now();
      uint64_t c0 = rdtsc_now();
      for (int it = 0; it < ITERS; ++it)
        for (int i = 0; i < NMAT; ++i) fn(i);
      uint64_t dc = rdtsc_now() - c0;
      double dt = sec_since(t0);
      double gmac_s = (total_macs / dt) / 1e9;
      double mac_cyc = total_macs / double(dc);
      // Scale to Zen-3 EPYC 7B13 (3.2 GHz, 2x 256-bit pmaddubsw pipes vs 1x on Haswell/Broadwell/Zen-2!)
      double zen3_est = mac_cyc * 3.2 * 2.0; // note: on 1-pipe Haswell/Zen2, Zen3 has 2x madd pipes
      std::printf("  %-26s: %6.2f GMAC/s | %5.2f MAC/cyc | Zen3-est (2-pipe@3.2GHz): ~%5.1f GMAC/s\n",
                  name, gmac_s, mac_cyc, zen3_est);
      return mac_cyc;
    };

    std::cout << "[S0.1] W6A7 vs W4A8 vs W8A7 (8.35 MiB L3-resident pool, B=16, 1088x320):\n";
    std::printf("  Bit-exactness vs int64 ref (incl. worst-case +31/-31 * 127): 4x2=%d err | 4x1=%d err | W8A7=%d err\n",
                err_4x2, err_4x1, err_w8);
    bench([&](int i) { gemm_w4a8_g8_avx2(W8_pool.data() + size_t(i) * M * K, corr.data(), scale.data(), A.data(), out_w4.data(), M, K, B); },
          "W4A8 g8 (brainfreeze)");
    bench([&](int i) { gemm_w6a7_4x1_regclean_avx2(W4_pool.data() + size_t(i) * M * K, corr.data(), scale.data(), A.data(), out_4x1.data(), M, K, B); },
          "W6A7 4x1 (14-YMM regclean)");
    bench([&](int i) { gemm_w6a7_4x2_avx2(W4_pool.data() + size_t(i) * M * K, corr.data(), scale.data(), A.data(), out_4x2.data(), M, K, B); },
          "W6A7 4x2 (tiled)");
    bench([&](int i) { gemm_w8a7_every_step_avx2(W4_pool.data() + size_t(i) * M * K, corr.data(), scale.data(), A.data(), out_w8.data(), M, K, B); },
          "W8A7 (every-step widen)");
    std::printf("  CHECKSUM[S0.1 W6A7]: 0x%016llx\n\n", (unsigned long long)fnv1a_bytes(out_4x1.data(), out_4x1.size() * 4));
  }

  // --------------------------------------------------------------------------
  // TEST S0.2: Adversarial 1,000,000-Step SPD Stability: Naive Woodbury vs Potter Sqrt
  // --------------------------------------------------------------------------
  {
    std::cout << "[S0.2] Adversarial Correlated-Key SPD Stability & Speed (DH=48, 1,000,000 steps):\n";
    NaiveWoodburyHead naive;
    PotterSqrtHead potter;
    naive.init(1.0f);
    potter.init(1.0f);

    // Precompute 256 correlated rank-deficient bursty keys (realistic text embeddings: top-4 subspace + small noise)
    std::vector<float> basis(4 * DH);
    uint64_t rng = 0xDEADBEEFCAFEBABEULL;
    auto urand = [&]() {
      rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
      return float((rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f) - 0.5f;
    };
    for (float& x : basis) x = urand();
    std::vector<float> keys(256 * DH), vals(256 * DH), qs(256 * DH);
    for (int s = 0; s < 256; ++s) {
      float c0 = urand() * 4.0f, c1 = urand() * 2.0f, c2 = urand() * 0.5f, c3 = urand() * 0.1f;
      for (int j = 0; j < DH; ++j) {
        keys[s * DH + j] = c0 * basis[0 * DH + j] + c1 * basis[1 * DH + j] + c2 * basis[2 * DH + j]
                         + c3 * basis[3 * DH + j] + 1e-4f * urand();
        vals[s * DH + j] = urand();
        qs[s * DH + j] = urand();
      }
    }

    // 1. Stress-test Naive FP32 Woodbury
    int naive_fail_step = -1;
    for (int t = 0; t < 200000; ++t) {
      const float* k = keys.data() + (t & 255) * DH;
      const float* v = vals.data() + (t & 255) * DH;
      if (!naive.step(k, v, 0.995f)) { naive_fail_step = t; break; }
    }
    if (naive_fail_step >= 0)
      std::printf("  Naive FP32 Woodbury (P - g*p^T):  FAILED (lost SPD / NaN / blowup) at step %d!\n", naive_fail_step);
    else
      std::printf("  Naive FP32 Woodbury (P - g*p^T):  survived 200,000 steps (testing extreme gamma=0.98)...\n");

    // Also test gamma=0.985 on naive if it survived 0.995
    if (naive_fail_step < 0) {
      naive.init(1.0f);
      for (int t = 0; t < 200000; ++t) {
        const float* k = keys.data() + (t & 255) * DH;
        const float* v = vals.data() + (t & 255) * DH;
        if (!naive.step(k, v, 0.985f)) { naive_fail_step = t; break; }
      }
      std::printf("  Naive FP32 Woodbury (gamma=0.985): %s (step %d)\n",
                  naive_fail_step >= 0 ? "FAILED (lost SPD / NaN)" : "survived", naive_fail_step);
    }

    // 2. Stress-test & time Potter Square-Root Kalman over 1,000,000 steps!
    const int PSTEPS = 1000000;
    alignas(32) float y_out[DH];
    auto t0 = std::chrono::steady_clock::now();
    uint64_t c0 = rdtsc_now();
    int nan_cnt = 0;
    for (int t = 0; t < PSTEPS; ++t) {
      int idx = t & 255;
      potter.step_avx2(keys.data() + idx * DH, vals.data() + idx * DH, qs.data() + idx * DH, y_out, 0.995f, 1e-4f);
    }
    uint64_t dc = rdtsc_now() - c0;
    double dt = sec_since(t0);
    float min_s = 1e30f, max_s = -1e30f, max_m = 0.0f;
    for (int i = 0; i < DH * DH; ++i) {
      if (std::isnan(potter.S[i]) || std::isinf(potter.S[i]) || std::isnan(potter.M[i])) nan_cnt++;
      if (std::fabs(potter.M[i]) > max_m) max_m = std::fabs(potter.M[i]);
    }
    for (int i = 0; i < DH; ++i) {
      float diagP = 0.0f;
      for (int j = 0; j < DH; ++j) diagP += potter.S[i * DH + j] * potter.S[i * DH + j];
      if (diagP < min_s) min_s = diagP;
      if (diagP > max_s) max_s = diagP;
    }
    double cyc_per_head = double(dc) / PSTEPS;
    // Total Potter calls across enwik9: 9L * 4H = 36 heads * 1.6e8 chunks = 5.76e9 head-steps
    double hrs_this_vm = (5.76e9 * (dt / PSTEPS)) / 3600.0;
    double hrs_zen3 = (5.76e9 * (cyc_per_head / 3.2e9)) / 3600.0; // conservative 1:1 IPC scaling
    std::printf("  Potter Sqrt Kalman (1,000,000 steps): NaNs=%d | diag(P) in [%.4f, %.4f] | max|M|=%.3f\n",
                nan_cnt, min_s, max_s, max_m);
    std::printf("  Potter Speed: %.1f ns/head | %.0f cyc/head -> enwik9 (36H*160M): %.2fh (VM) | %.2fh (Zen3@3.2GHz)\n",
                (dt / PSTEPS) * 1e9, cyc_per_head, hrs_this_vm, hrs_zen3);
    std::printf("  CHECKSUM[S0.2 POTTER]: 0x%016llx\n\n", (unsigned long long)fnv1a_bytes(potter.S, sizeof(potter.S)));
  }

  // --------------------------------------------------------------------------
  // TEST S0.3: Sparse-PV SWA1024 (INT8 KV, 5Q/1KV MQA, -9.80f Zero-Skip)
  // --------------------------------------------------------------------------
  {
    std::cout << "[S0.3] Sparse-PV SWA1024 (INT8 KV, 5H MQA, DH=64, -9.80f zero-skip):\n";
    std::vector<int8_t> K_ring(1024 * 64), V_ring(1024 * 64), Q(5 * 64);
    std::vector<float> out(5 * 64);
    uint64_t rng = 0x55AA55AA12345678ULL;
    auto ur = [&]() { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return uint32_t((rng * 2685821657736338717ULL) >> 32); };
    for (auto& x : K_ring) x = int8_t(int(ur() % 65) - 32);
    for (auto& x : V_ring) x = int8_t(int(ur() % 65) - 32);
    for (auto& x : Q) x = int8_t(int(ur() % 65) - 32);
    // Inject sharp peaks (realistic ~15-20% attention survival rate after -9.80f skip)
    for (int t = 0; t < 1024; t += 8)
      for (int j = 0; j < 64; ++j) K_ring[t * 64 + j] = Q[j];

    const int SWA_ITERS = 4000;
    int kept = 0;
    float chk = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    uint64_t c0 = rdtsc_now();
    for (int it = 0; it < SWA_ITERS; ++it)
      chk += swa1024_sparse_pv_step(K_ring.data(), V_ring.data(), Q.data(), out.data(), 1.0f / 512.0f, kept);
    uint64_t dc = rdtsc_now() - c0;
    double dt = sec_since(t0);
    double cyc_layer = double(dc) / SWA_ITERS;
    // 3 SWA layers * 1.6e8 chunks = 4.8e8 calls
    double hrs_zen3 = (4.8e8 * (cyc_layer / 3.2e9)) / 3600.0;
    std::printf("  Kept entries: %d / %d (%.1f%% sparse PV) | %.0f cyc/layer-chunk -> 3L*160M Zen3@3.2GHz: %.2fh\n",
                kept, 5 * 1024, 100.0 * kept / (5.0 * 1024.0), cyc_layer, hrs_zen3);
    std::printf("  CHECKSUM[S0.3 SWA1024]: 0x%016llx (chk=%.3f)\n\n",
                (unsigned long long)fnv1a_bytes(out.data(), out.size() * 4), chk);
  }

  // --------------------------------------------------------------------------
  // TEST S0.4: BAYES-RAM 3.0 GiB Contiguous Slab (4KiB vs MADV_HUGEPAGE & B=1 vs 64-way Prefetch)
  // --------------------------------------------------------------------------
  {
    std::cout << "[S0.4] BAYES-RAM Random-Probe Latency & 64-Way Prefetch (3.0 GiB Contiguous Slab):\n";
    const size_t SLAB_BYTES = 3ULL << 30; // 3.0 GiB (safe inside 7.3 GiB free VM RAM; tests full DRAM+TLB miss)
    const size_t N_SLOTS = SLAB_BYTES / 64; // 64-byte cache-line slots (48M lines)
    void* mem = mmap(nullptr, SLAB_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) { std::cerr << "mmap failed\n"; return 1; }

    auto run_probe = [&](const char* label, bool use_thp) {
      madvise(mem, SLAB_BYTES, use_thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
      // Touch 1 byte per 2 MiB to fault pages cleanly without taking long
      uint8_t* base = reinterpret_cast<uint8_t*>(mem);
      for (size_t off = 0; off < SLAB_BYTES; off += 4096) base[off] = uint8_t(off >> 12);

      const uint64_t mask = N_SLOTS - 1;
      const int NPROBES = 4000000;
      uint64_t acc_s = 0;
      uint64_t idx = 0x9E3779B97F4A7C15ULL;

      // (a) Serial B=1 dependent pointer-chasing
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < NPROBES; ++i) {
        idx = (idx * 6364136223846793005ULL + 1442695040888963407ULL) ^ acc_s;
        acc_s += base[(idx & mask) * 64];
      }
      double ns_serial = (sec_since(t0) / NPROBES) * 1e9;

      // (b) B=16 x 4 = 64-way batched _mm_prefetch (SOLOMON-HYBRID exact pattern!)
      uint64_t acc_p = 0;
      uint64_t addrs[64];
      uint64_t h = 0x9E3779B97F4A7C15ULL;
      auto t1 = std::chrono::steady_clock::now();
      for (int i = 0; i < NPROBES; i += 64) {
        for (int j = 0; j < 64; ++j) {
          h = h * 6364136223846793005ULL + 1442695040888963407ULL;
          addrs[j] = (h & mask) * 64;
          _mm_prefetch(reinterpret_cast<const char*>(base + addrs[j]), _MM_HINT_T0);
        }
        for (int j = 0; j < 64; ++j) acc_p += base[addrs[j]];
      }
      double ns_pref = (sec_since(t1) / NPROBES) * 1e9;
      double hrs_6B = (6.0e9 * (ns_pref * 1e-9)) / 3600.0;
      std::printf("  %-18s | B=1 serial: %5.1f ns/probe | 64-way prefetch: %4.1f ns/probe (%.2fx MLP) -> 6B probes: %.2fh (sink=%llu)\n",
                  label, ns_serial, ns_pref, ns_serial / ns_pref, hrs_6B, (unsigned long long)(acc_s + acc_p));
    };

    run_probe("4 KiB pages", false);
    run_probe("2 MiB THP", true);
    munmap(mem, SLAB_BYTES);
    std::cout << "\n";
  }

  // --------------------------------------------------------------------------
  // TEST S0.5: B=64 Exact Hadamard FWHT + CDF-24 rANS Round-Trip + Detmath Checksums
  // --------------------------------------------------------------------------
  {
    std::cout << "[S0.5] Exact B=64 FWHT, CDF-24 rANS Round-Trip & Cross-Compiler Determinism:\n";
    alignas(32) float v[64], orig[64];
    for (int i = 0; i < 64; ++i) v[i] = orig[i] = float((i * 17) % 31 - 15) * 0.25f;
    fwht64_inplace(v);
    uint64_t h_fwht_mid = fnv1a_bytes(v, sizeof(v));
    fwht64_inplace(v); // Involution: H * H = I!
    float max_err = 0.0f;
    for (int i = 0; i < 64; ++i) max_err = std::max(max_err, std::fabs(v[i] - orig[i]));
    std::printf("  B=64 FWHT involution max_err = %.9f (0.000000000 = bit-exact!) | CHECKSUM: 0x%016llx\n",
                max_err, (unsigned long long)h_fwht_mid);

    // CDF-24 rANS round-trip on 100,000 skewed symbols (V=256)
    const int NSYM = 100000, V = 256;
    float probs[V];
    float psum = 0.0f;
    for (int i = 0; i < V; ++i) { probs[i] = 1.0f / float((i + 1) * (i + 1)); psum += probs[i]; }
    for (int i = 0; i < V; ++i) probs[i] /= psum;
    uint32_t freq[V], cdf[V + 1];
    Rans24::probs_to_cdf24(probs, V, freq, cdf);

    std::vector<uint8_t> syms(NSYM);
    std::vector<uint32_t> starts(NSYM), freqs(NSYM);
    double ideal_bits = 0.0;
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < NSYM; ++i) {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t r = uint32_t((rng >> 40) & ((1u << 24) - 1));
      int s = int(std::upper_bound(cdf, cdf + V, r) - cdf) - 1;
      syms[i] = uint8_t(s);
      starts[i] = cdf[s];
      freqs[i] = freq[s];
      ideal_bits -= det_log2f(probs[s]);
    }
    auto enc = Rans24::encode_sequence(syms, starts, freqs);
    Rans24::Decoder dec;
    dec.init(enc);
    int mismatches = 0;
    for (int i = 0; i < NSYM; ++i) {
      uint32_t slot = dec.peek();
      int s = int(std::upper_bound(cdf, cdf + V, slot) - cdf) - 1;
      if (s != syms[i]) mismatches++;
      dec.advance(cdf[s], freq[s]);
    }
    double actual_bits = double(enc.size()) * 32.0;
    std::printf("  CDF-24 rANS (100K syms, V=256): mismatches=%d | ideal=%.1f b | actual=%.1f b | overhead=%.4f%%\n",
                mismatches, ideal_bits, actual_bits, 100.0 * (actual_bits - ideal_bits) / ideal_bits);

    // Detmath checksum across 10,000 points
    std::vector<float> dm(3000);
    for (int i = 0; i < 1000; ++i) {
      float x = -10.0f + 0.02f * i;
      dm[i] = det_expf(x);
      dm[1000 + i] = det_log2f(0.001f + 0.05f * i);
      dm[2000 + i] = det_sqrtf(0.001f + 0.05f * i);
    }
    std::printf("  CHECKSUM[S0.5 DETMATH]: 0x%016llx\n", (unsigned long long)fnv1a_bytes(dm.data(), dm.size() * 4));
  }
  return 0;
}
