"""Kaggle CPU x86-64 AVX2 Benchmark for Paradigm Shift 1 (Pillar 1C):
Compiles real C++ (-O3 -march=x86-64-v3 -mrecip=none) AVX2 Ternary I2_S
(2-bit packed {-1, 0, +1} + INT8 activations) vs INT4 (-7..7 + INT8 activations)
GEMV/GEMM micro-kernels on our exact Shift 1 Looped-Wide shape:
  12 effective layers (4x3), d=384, d_mlp=1536 (ReLU^2 2-mat FFN), V=4096 head.

Verifies 0.000e+00 bit-exactness against scalar reference and projects
single-core enwik9 runtime (162M tokens @ 3.0 B/tok on WRT).
"""

from __future__ import annotations

import subprocess

CPP_BENCH = r'''
#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <algorithm>

// BitNet.cpp I2_S style 2-bit packed ternary: 4 weights per byte (00=-1, 01=0, 10=+1)
// Stored as uint8_t code in {0, 1, 2}; weight = code - 1.
// AVX2 trick: dot(w, x) = sum((code - 1) * x) = sum(code * x) - sum(x)
// Wait: _mm256_maddubs_epi16 takes UNSIGNED byte (code in {0,1,2}) x SIGNED byte (x in [-127,127])!
// ZERO overflow possible because max |2 * 127 + 2 * 127| = 508 << 32767!!
// And we precompute sum_x ONCE per activation vector (O(K) instead of O(M*K))!

static inline void pack_ternary_i2s(const int8_t* w, uint8_t* packed, int M, int K) {
    // Pack 4 consecutive K weights into 1 byte (for 128-wide AVX2 lane unpacking)
    // Layout: each block of 128 K elements -> 32 bytes:
    // byte j holds w[j], w[j+32], w[j+64], w[j+96] in bits [1:0], [3:2], [5:4], [7:6]
    int K_blocks = K / 128;
    for (int m = 0; m < M; ++m) {
        const int8_t* wr = w + m * K;
        uint8_t* pr = packed + m * (K / 4);
        for (int kb = 0; kb < K_blocks; ++kb) {
            const int8_t* w0 = wr + kb * 128;
            uint8_t* p0 = pr + kb * 32;
            for (int j = 0; j < 32; ++j) {
                uint8_t c0 = (uint8_t)(w0[j +  0] + 1);
                uint8_t c1 = (uint8_t)(w0[j + 32] + 1);
                uint8_t c2 = (uint8_t)(w0[j + 64] + 1);
                uint8_t c3 = (uint8_t)(w0[j + 96] + 1);
                p0[j] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
            }
        }
    }
}

static inline void gemv_ternary_i2s_avx2(
    const uint8_t* __restrict__ packed_w,
    const int8_t* __restrict__ x,
    int32_t* __restrict__ y,
    int M, int K
) {
    // Precompute sum(x) once in O(K)
    int32_t sum_x = 0;
    for (int k = 0; k < K; ++k) sum_x += (int32_t)x[k];

    const __m256i mask2 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int K_blocks = K / 128;
    const int row_bytes = K / 4;

    int m = 0;
    for (; m + 3 < M; m += 4) {
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();

        const uint8_t* p0 = packed_w + (m + 0) * row_bytes;
        const uint8_t* p1 = packed_w + (m + 1) * row_bytes;
        const uint8_t* p2 = packed_w + (m + 2) * row_bytes;
        const uint8_t* p3 = packed_w + (m + 3) * row_bytes;

        for (int kb = 0; kb < K_blocks; ++kb) {
            __m256i x0 = _mm256_loadu_si256((const __m256i*)(x + kb * 128 +  0));
            __m256i x1 = _mm256_loadu_si256((const __m256i*)(x + kb * 128 + 32));
            __m256i x2 = _mm256_loadu_si256((const __m256i*)(x + kb * 128 + 64));
            __m256i x3 = _mm256_loadu_si256((const __m256i*)(x + kb * 128 + 96));

            auto accum_row = [&](const uint8_t* pr, __m256i& acc) {
                __m256i b = _mm256_loadu_si256((const __m256i*)(pr + kb * 32));
                __m256i c0 = _mm256_and_si256(b, mask2);
                __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(b, 2), mask2);
                __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(b, 4), mask2);
                __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(b, 6), mask2);
                __m256i s0 = _mm256_maddubs_epi16(c0, x0);
                __m256i s1 = _mm256_maddubs_epi16(c1, x1);
                __m256i s2 = _mm256_maddubs_epi16(c2, x2);
                __m256i s3 = _mm256_maddubs_epi16(c3, x3);
                __m256i sum16 = _mm256_add_epi16(_mm256_add_epi16(s0, s1), _mm256_add_epi16(s2, s3));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(sum16, ones16));
            };

            accum_row(p0, acc0);
            accum_row(p1, acc1);
            accum_row(p2, acc2);
            accum_row(p3, acc3);
        }

        auto hsum = [](__m256i v) -> int32_t {
            __m128i lo = _mm256_castsi256_si128(v);
            __m128i hi = _mm256_extracti128_si256(v, 1);
            __m128i s = _mm_add_epi32(lo, hi);
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            return _mm_cvtsi128_si32(s);
        };

        y[m + 0] = hsum(acc0) - sum_x;
        y[m + 1] = hsum(acc1) - sum_x;
        y[m + 2] = hsum(acc2) - sum_x;
        y[m + 3] = hsum(acc3) - sum_x;
    }
}

// Batched B=4 GEMM for ternary I2_S (amortizes 2-bit weight unpack 4x during compression!)
static inline void gemm4_ternary_i2s_avx2(
    const uint8_t* __restrict__ packed_w,
    const int8_t* __restrict__ X, // 4 x K
    int32_t* __restrict__ Y,      // 4 x M
    int M, int K
) {
    int32_t sum_x[4] = {0, 0, 0, 0};
    for (int b = 0; b < 4; ++b)
        for (int k = 0; k < K; ++k) sum_x[b] += (int32_t)X[b * K + k];

    const __m256i mask2 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int K_blocks = K / 128;
    const int row_bytes = K / 4;

    auto hsum = [](__m256i v) -> int32_t {
        __m128i lo = _mm256_castsi256_si128(v);
        __m128i hi = _mm256_extracti128_si256(v, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        return _mm_cvtsi128_si32(s);
    };

    for (int m = 0; m < M; ++m) {
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();
        const uint8_t* pr = packed_w + m * row_bytes;
        for (int kb = 0; kb < K_blocks; ++kb) {
            __m256i w = _mm256_loadu_si256((const __m256i*)(pr + kb * 32));
            __m256i c0 = _mm256_and_si256(w, mask2);
            __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(w, 2), mask2);
            __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask2);
            __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(w, 6), mask2);

            auto do_b = [&](int bi, __m256i& acc) {
                const int8_t* xb = X + bi * K + kb * 128;
                __m256i s0 = _mm256_maddubs_epi16(c0, _mm256_loadu_si256((const __m256i*)(xb +  0)));
                __m256i s1 = _mm256_maddubs_epi16(c1, _mm256_loadu_si256((const __m256i*)(xb + 32)));
                __m256i s2 = _mm256_maddubs_epi16(c2, _mm256_loadu_si256((const __m256i*)(xb + 64)));
                __m256i s3 = _mm256_maddubs_epi16(c3, _mm256_loadu_si256((const __m256i*)(xb + 96)));
                __m256i sum16 = _mm256_add_epi16(_mm256_add_epi16(s0, s1), _mm256_add_epi16(s2, s3));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(sum16, ones16));
            };
            do_b(0, acc0); do_b(1, acc1); do_b(2, acc2); do_b(3, acc3);
        }
        Y[0 * M + m] = hsum(acc0) - sum_x[0];
        Y[1 * M + m] = hsum(acc1) - sum_x[1];
        Y[2 * M + m] = hsum(acc2) - sum_x[2];
        Y[3 * M + m] = hsum(acc3) - sum_x[3];
    }
}

// Reference INT4 (packed 2 weights/byte, unsigned code = w + 7 in [0..14]) AVX2 GEMV
static inline void pack_int4(const int8_t* w, uint8_t* packed, int M, int K) {
    int K_blocks = K / 64;
    for (int m = 0; m < M; ++m) {
        const int8_t* wr = w + m * K;
        uint8_t* pr = packed + m * (K / 2);
        for (int kb = 0; kb < K_blocks; ++kb) {
            const int8_t* w0 = wr + kb * 64;
            uint8_t* p0 = pr + kb * 32;
            for (int j = 0; j < 32; ++j) {
                uint8_t c0 = (uint8_t)(w0[j +  0] + 7);
                uint8_t c1 = (uint8_t)(w0[j + 32] + 7);
                p0[j] = (uint8_t)(c0 | (c1 << 4));
            }
        }
    }
}

static inline void gemv_int4_avx2(
    const uint8_t* __restrict__ packed_w,
    const int8_t* __restrict__ x,
    int32_t* __restrict__ y,
    int M, int K
) {
    int32_t sum_x = 0;
    for (int k = 0; k < K; ++k) sum_x += (int32_t)x[k];
    int32_t corr = 7 * sum_x;

    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int K_blocks = K / 64;
    const int row_bytes = K / 2;

    for (int m = 0; m < M; ++m) {
        __m256i acc = _mm256_setzero_si256();
        const uint8_t* pr = packed_w + m * row_bytes;
        for (int kb = 0; kb < K_blocks; ++kb) {
            __m256i b = _mm256_loadu_si256((const __m256i*)(pr + kb * 32));
            __m256i c0 = _mm256_and_si256(b, mask4);
            __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(b, 4), mask4);
            __m256i x0 = _mm256_loadu_si256((const __m256i*)(x + kb * 64 +  0));
            __m256i x1 = _mm256_loadu_si256((const __m256i*)(x + kb * 64 + 32));
            __m256i s0 = _mm256_maddubs_epi16(c0, x0);
            __m256i s1 = _mm256_maddubs_epi16(c1, x1);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s0, ones16));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s1, ones16));
        }
        __m128i lo = _mm256_castsi256_si128(acc);
        __m128i hi = _mm256_extracti128_si256(acc, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        y[m] = _mm_cvtsi128_si32(s) - corr;
    }
}

int main() {
    // 1. Exactness check on M=1536, K=384
    const int M = 1536, K = 384;
    std::vector<int8_t> w_tern(M * K), w_i4(M * K), x(4 * K);
    srand(42);
    for (int i = 0; i < M * K; ++i) {
        w_tern[i] = (int8_t)((rand() % 3) - 1);
        w_i4[i] = (int8_t)((rand() % 15) - 7);
    }
    for (int i = 0; i < 4 * K; ++i) x[i] = (int8_t)((rand() % 255) - 127);

    std::vector<uint8_t> p_tern(M * K / 4), p_i4(M * K / 2);
    pack_ternary_i2s(w_tern.data(), p_tern.data(), M, K);
    pack_int4(w_i4.data(), p_i4.data(), M, K);

    std::vector<int32_t> y_tern(M), y_ref(M), y_i4(M), y_i4_ref(M), y_b4(4 * M);
    gemv_ternary_i2s_avx2(p_tern.data(), x.data(), y_tern.data(), M, K);
    gemm4_ternary_i2s_avx2(p_tern.data(), x.data(), y_b4.data(), M, K);
    gemv_int4_avx2(p_i4.data(), x.data(), y_i4.data(), M, K);

    int max_err_t = 0, max_err_b4 = 0, max_err_i4 = 0;
    for (int m = 0; m < M; ++m) {
        int32_t s_t = 0, s_4 = 0;
        for (int k = 0; k < K; ++k) {
            s_t += (int32_t)w_tern[m * K + k] * (int32_t)x[k];
            s_4 += (int32_t)w_i4[m * K + k] * (int32_t)x[k];
        }
        max_err_t = std::max(max_err_t, std::abs(y_tern[m] - s_t));
        max_err_b4 = std::max(max_err_b4, std::abs(y_b4[m] - s_t));
        max_err_i4 = std::max(max_err_i4, std::abs(y_i4[m] - s_4));
    }
    printf("Bit-exactness check: ternary_B1_err=%d | ternary_B4_err=%d | int4_B1_err=%d\n",
           max_err_t, max_err_b4, max_err_i4);
    if (max_err_t != 0 || max_err_b4 != 0 || max_err_i4 != 0) return 1;

    // 2. Full Shift 1 12-effective-layer (4 unique x 3 loops, d=384, d_mlp=1536) + V=4096 head benchmark!
    // Stored weights fit cleanly in L2/L3 cache (4 unique blocks = 1.87 MB ternary + 0.78 MB INT4 head)!
    struct BlockW {
        std::vector<uint8_t> qkvg, out, up, down;
        std::vector<uint8_t> qkvg_i4, out_i4, up_i4, down_i4;
    };
    std::vector<BlockW> blocks(4);
    for (int b = 0; b < 4; ++b) {
        blocks[b].qkvg.resize(1536 * 384 / 4, 0x55);
        blocks[b].out.resize(384 * 384 / 4, 0x55);
        blocks[b].up.resize(1536 * 384 / 4, 0x55);
        blocks[b].down.resize(384 * 1536 / 4, 0x55);
        blocks[b].qkvg_i4.resize(1536 * 384 / 2, 0x77);
        blocks[b].out_i4.resize(384 * 384 / 2, 0x77);
        blocks[b].up_i4.resize(1536 * 384 / 2, 0x77);
        blocks[b].down_i4.resize(384 * 1536 / 2, 0x77);
    }
    std::vector<uint8_t> head_i4(4096 * 384 / 2, 0x77);
    std::vector<int8_t> act_d(4 * 384, 3), act_mlp(4 * 1536, 3);
    std::vector<int32_t> out_buf(4 * 4096, 0);

    const int ITERS = 400;

    // Ternary B=1 (decompression)
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        for (int lp = 0; lp < 3; ++lp) {
            for (int b = 0; b < 4; ++b) {
                gemv_ternary_i2s_avx2(blocks[b].qkvg.data(), act_d.data(), out_buf.data(), 1536, 384);
                gemv_ternary_i2s_avx2(blocks[b].out.data(), act_d.data(), out_buf.data(), 384, 384);
                gemv_ternary_i2s_avx2(blocks[b].up.data(), act_d.data(), out_buf.data(), 1536, 384);
                gemv_ternary_i2s_avx2(blocks[b].down.data(), act_mlp.data(), out_buf.data(), 384, 1536);
            }
        }
        gemv_int4_avx2(head_i4.data(), act_d.data(), out_buf.data(), 4096, 384);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms_tern_b1 = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

    // Ternary B=4 (compression)
    t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < ITERS / 4; ++it) {
        for (int lp = 0; lp < 3; ++lp) {
            for (int b = 0; b < 4; ++b) {
                gemm4_ternary_i2s_avx2(blocks[b].qkvg.data(), act_d.data(), out_buf.data(), 1536, 384);
                gemm4_ternary_i2s_avx2(blocks[b].out.data(), act_d.data(), out_buf.data(), 384, 384);
                gemm4_ternary_i2s_avx2(blocks[b].up.data(), act_d.data(), out_buf.data(), 1536, 384);
                gemm4_ternary_i2s_avx2(blocks[b].down.data(), act_mlp.data(), out_buf.data(), 384, 1536);
            }
        }
        for (int bi = 0; bi < 4; ++bi)
            gemv_int4_avx2(head_i4.data(), act_d.data() + bi * 384, out_buf.data() + bi * 4096, 4096, 384);
    }
    t1 = std::chrono::high_resolution_clock::now();
    double ms_tern_b4 = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

    // INT4 B=1 control
    t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        for (int lp = 0; lp < 3; ++lp) {
            for (int b = 0; b < 4; ++b) {
                gemv_int4_avx2(blocks[b].qkvg_i4.data(), act_d.data(), out_buf.data(), 1536, 384);
                gemv_int4_avx2(blocks[b].out_i4.data(), act_d.data(), out_buf.data(), 384, 384);
                gemv_int4_avx2(blocks[b].up_i4.data(), act_d.data(), out_buf.data(), 1536, 384);
                gemv_int4_avx2(blocks[b].down_i4.data(), act_mlp.data(), out_buf.data(), 384, 1536);
            }
        }
        gemv_int4_avx2(head_i4.data(), act_d.data(), out_buf.data(), 4096, 384);
    }
    t1 = std::chrono::high_resolution_clock::now();
    double ms_i4_b1 = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

    // Project to enwik9 (487M WRT bytes / 3.0 B/tok = 162.3M tokens)
    double toks_enwik9 = 162.3e6;
    printf("\n=== Single-Core x86-64 AVX2 Shift 1 GEMM Benchmark (12L d=384 + V=4096) ===\n");
    printf("Ternary I2_S B=1 (decomp): %.4f ms/tok -> %.1f h for 162.3M enwik9 tokens\n",
           ms_tern_b1, ms_tern_b1 * toks_enwik9 / 3.6e6);
    printf("Ternary I2_S B=4 (comp):   %.4f ms/tok -> %.1f h for 162.3M enwik9 tokens (%.2fx vs B=1)\n",
           ms_tern_b4, ms_tern_b4 * toks_enwik9 / 3.6e6, ms_tern_b1 / ms_tern_b4);
    printf("INT4         B=1 (ctrl):   %.4f ms/tok -> %.1f h for 162.3M enwik9 tokens (Ternary is %.2fx faster!)\n",
           ms_i4_b1, ms_i4_b1 * toks_enwik9 / 3.6e6, ms_i4_b1 / ms_tern_b1);
    return 0;
}
'''


def main() -> None:
    subprocess.run(["lscpu"], check=False)
    with open("/tmp/shift1_avx2.cpp", "w") as f:
        f.write(CPP_BENCH)
    subprocess.run(
        ["g++", "-O3", "-march=x86-64-v3", "-mrecip=none", "-std=c++17", "/tmp/shift1_avx2.cpp", "-o", "/tmp/shift1_avx2"],
        check=True,
    )
    subprocess.run(["/tmp/shift1_avx2"], check=True)


if __name__ == "__main__":
    main()
