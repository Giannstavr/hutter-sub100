#pragma once
// ============================================================================
// Brick B12v5.4: 160-Lane AVX2 Context Mixer + Full-256 Reachable PAQ8 STA1
//                + Zero-State Masking + Zero-Quantization Dense StationaryMaps
//                + 8-Way SIMD AssocNC8 (128B) + 4-Way RunICM4 + 8x Indirect4
//                + Dual PPMd (Long O25 + Fast Local O5) + WordRecency Tracker
//                + 6-Order 4-Way Indel-Recovery Match Bank + Record Stride
//                + Configurable Multi-Byte Dict Word/Title/Bracket Trackers
//                + 24 Per-Row-Adaptive L0 Mixers -> 6-Bank Convex L1 -> Bayes4
//                + 5-Table High-Res Prob-Space APM33 + Shelwien 2-Stage SSE
//                + Adaptive 3-Way Convex End-Blender
//
// Zero duplication: ONE `B12V5Engine` drives BOTH batch AND streaming enc/dec
// so batch<->streaming bit-exact parity is guaranteed by construction!
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

// Cleanly compiled inside layer4_engine.cpp's anonymous namespace (zero -Wsubobject-linkage warnings!)
namespace b12v5 {

// ---------------------------------------------------------------------------
// 160-Wide AVX2 Vector Kernels (5 x 32 floats = exact deterministic order!)
// ---------------------------------------------------------------------------
static inline float dot160(const float* __restrict a, const float* __restrict b) {
#if defined(__AVX2__)
    __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(a + 0),   _mm256_loadu_ps(b + 0));
    __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(a + 8),   _mm256_loadu_ps(b + 8));
    __m256 s2 = _mm256_mul_ps(_mm256_loadu_ps(a + 16),  _mm256_loadu_ps(b + 16));
    __m256 s3 = _mm256_mul_ps(_mm256_loadu_ps(a + 24),  _mm256_loadu_ps(b + 24));
    for (int i = 32; i < 160; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0),  _mm256_loadu_ps(b + i + 0),  s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    return _mm_cvtss_f32(r);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = 0; i < 160; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    return (s0 + s1) + (s2 + s3);
#endif
}

static inline void axpy160_clamp(float* __restrict w, const float* __restrict x, float step, float lim) {
#if defined(__AVX2__)
    __m256 vstep = _mm256_set1_ps(step);
    __m256 vhi = _mm256_set1_ps(lim);
    __m256 vlo = _mm256_set1_ps(-lim);
    for (int i = 0; i < 160; i += 8) {
        __m256 vw = _mm256_loadu_ps(w + i);
        __m256 vx = _mm256_loadu_ps(x + i);
        vw = _mm256_fmadd_ps(vstep, vx, vw);
        vw = _mm256_min_ps(_mm256_max_ps(vw, vlo), vhi);
        _mm256_storeu_ps(w + i, vw);
    }
#else
    for (int i = 0; i < 160; ++i) {
        w[i] = clampf(w[i] + step * x[i], -lim, lim);
    }
#endif
}

// ---------------------------------------------------------------------------
// Full-256 Reachable PAQ8/fxcmv1 STA1 Non-Stationary Bit-History Automaton
// Fixes the old tot=16 fixed-point trap (all 256 states strictly reachable!)
// Also precomputes analytical count-ratio prior logit (`prior_l[s]`).
// ---------------------------------------------------------------------------
struct StateAutomatonV5 {
    uint8_t next[256][2];
    uint8_t n0_tab[256];
    uint8_t n1_tab[256];
    float init_p[256];
    float prior_l[256];

    void init(const MathLUT& lut) {
        static constexpr int B = 5;
        static constexpr int N = 64;
        static constexpr int b[6] = {28, 28, 31, 29, 23, 4};
        static constexpr int mdc = 17;

        auto num_states = [&](int x, int y) -> int {
            if (x < y) std::swap(x, y);
            if (x < 0 || y < 0 || x >= N || y >= N || y >= B || x >= b[y]) return 0;
            return 1 + ((y > 0 && x + y < b[5]) ? 1 : 0);
        };

        int t[N][N][2];
        std::memset(t, 0, sizeof(t));
        int st = 0;
        for (int i = 0; i < 256 && st < 256; ++i) {
            for (int y = 0; y <= i && st < 256; ++y) {
                int x = i - y;
                int n = num_states(x, y);
                if (n > 0) {
                    t[x][y][0] = st;
                    t[x][y][1] = n;
                    st += n;
                }
            }
        }

        auto disc = [&](int& v) {
            if (v > 2) {
                int out = 0;
                for (int k = 1; k < mdc; ++k) out += (v >= k);
                v = out;
            }
        };

        auto step_xy = [&](int& x, int& y, int bit) {
            bool swapped = (x < y);
            if (swapped) { std::swap(x, y); bit ^= 1; }
            if (bit) { ++y; disc(x); }
            else     { ++x; disc(y); }
            while (x >= N || y >= N || t[x][y][1] == 0) {
                if (y < 2) { --x; }
                else { x = (x * (y - 1) + (y / 2)) / y; --y; }
            }
            if (swapped) std::swap(x, y);
        };

        std::memset(next, 0, sizeof(next));
        std::memset(n0_tab, 0, sizeof(n0_tab));
        std::memset(n1_tab, 0, sizeof(n1_tab));
        int s = 0;
        for (int i = 0; i < N && s < 256; ++i) {
            for (int y = 0; y <= i && s < 256; ++y) {
                int x = i - y;
                for (int k = 0; k < t[x][y][1] && s < 256; ++k) {
                    int x0 = x, y0 = y, x1 = x, y1 = y;
                    step_xy(x0, y0, 0);
                    step_xy(x1, y1, 1);
                    next[s][0] = (uint8_t)t[x0][y0][0];
                    next[s][1] = (uint8_t)(t[x1][y1][0] + (t[x1][y1][1] > 1 ? 1 : 0));
                    n0_tab[s] = (uint8_t)x;
                    n1_tab[s] = (uint8_t)y;
                    ++s;
                }
            }
        }

        for (int i = 0; i < 256; ++i) {
            float p = ((float)n1_tab[i] * 3.0f + 1.0f) / ((float)(n0_tab[i] + n1_tab[i]) * 3.0f + 2.0f);
            init_p[i] = clampf(p, 0.002f, 0.998f);
            prior_l[i] = (i == 0) ? 0.0f : lut.stretch(init_p[i]);
        }
    }
};

// ---------------------------------------------------------------------------
// Per-Nibble StateMap Bank with STRICT Zero-State Masking (`s==0 -> 0.0f`!)
// Exact fxcmv1/cmix-obias fix: unseen contexts NEVER emit bias noise or
// pollute StateMap[0], AND skips ~35% of sm.update calls!
// ---------------------------------------------------------------------------
template <int N_MODELS>
struct StateMapBankNibV5 {
    struct Entry { float p; float l; };
    Entry tab[N_MODELS][2][256];
    uint16_t cnt[N_MODELS][2][256];
    float rate_lut[513];

    void init(const StateAutomatonV5& sa, const MathLUT& lut) {
        for (int c = 0; c <= 512; ++c) {
            rate_lut[c] = (c < 16) ? (1.0f / (float)(c + 2)) : ((c < 64) ? 0.038f : 0.013f);
        }
        for (int m = 0; m < N_MODELS; ++m) {
            for (int nb = 0; nb < 2; ++nb) {
                tab[m][nb][0].p = 0.5f;
                tab[m][nb][0].l = 0.0f;
                cnt[m][nb][0] = 0;
                for (int s = 1; s < 256; ++s) {
                    tab[m][nb][s].p = sa.init_p[s];
                    tab[m][nb][s].l = lut.stretch(sa.init_p[s]);
                    cnt[m][nb][s] = 4;
                }
            }
        }
    }

    inline float predict_logit(int m, int nb, uint8_t s) const {
        return tab[m][nb][s].l;  // tab[m][nb][0].l is permanently 0.0f!
    }

    inline void update(int m, int nb, uint8_t s, int bit, const MathLUT& lut) {
        if (s == 0) return;  // Strict zero-state masking!
        uint16_t c = cnt[m][nb][s];
        cnt[m][nb][s] = (uint16_t)(c + (c < 512));
        Entry& e = tab[m][nb][s];
        float p = clampf(e.p + ((float)bit - e.p) * rate_lut[c], 1e-4f, 1.0f - 1e-4f);
        e.p = p;
        e.l = lut.stretch(p);
    }
};

// ---------------------------------------------------------------------------
// Zero-Quantization Dense StationaryMap (fxcmv1 style: continuous prob + count!)
// Stores 22-bit probability + 10-bit count per (ctx, node) with ZERO 256-state
// discretization loss, emitting BOTH logit AND linear (p - 0.5)!
// ---------------------------------------------------------------------------
struct StationaryMapV5 {
    std::vector<uint32_t> data;  // high 22 bits = prob in [0..4194303], low 10 bits = count in [0..1023]
    int dt[1024];                // 16384 / (2*n + 3)

    void init(size_t n_entries) {
        for (int i = 0; i < 1024; ++i) {
            dt[i] = 16384 / (i + i + 3);
        }
        data.assign(n_entries, (0x7FFu << 20));  // p = 0.5, count = 0
    }

    inline float predict_p(size_t idx) const {
        uint32_t pr12 = data[idx] >> 20;  // 0..4095
        return clampf(((float)pr12 + 0.5f) * (1.0f / 4096.0f), 1e-4f, 1.0f - 1e-4f);
    }

    inline void update(size_t idx, int bit) {
        uint32_t p0 = data[idx];
        int n = (int)(p0 & 1023u);
        int pr = (int)(p0 >> 13);  // 19-bit prob
        p0 += (uint32_t)(n < 1023);
        int64_t delta = (int64_t)((bit << 19) - pr) * (int64_t)dt[n];
        p0 += (uint32_t)(delta & 0xFFFFFC00LL);
        data[idx] = p0;
    }
};

// ---------------------------------------------------------------------------
// High-Resolution 33-Bin Probability-Space APM (fxcmv1 style + Lazy-Ramp Zero-Init!)
// - 33 logit-spaced knots in [-8, +8] (2x faster convergence than 65-bin)
// - Lazy ramp delta storage: all-zero vector == exact seeded ramp (0 ms init,
//   0 MB RSS on tiny side streams, 100% bit-identical to eager init!)
// - Constant non-freezing exponential shift rate (NEVER freezes at 1/1024!)
// - Zero signed-negative shift UB, 100% symmetric round-to-nearest update!
// ---------------------------------------------------------------------------
// Demand-zero RAII buffer (calloc -> mmap zero pages on Linux: 0 ms init, zero RSS on untouched contexts!)
template <typename T>
struct ZeroBuf {
    T* ptr = nullptr;
    size_t sz = 0;
    ZeroBuf() = default;
    ~ZeroBuf() { reset(); }
    ZeroBuf(const ZeroBuf&) = delete;
    ZeroBuf& operator=(const ZeroBuf&) = delete;
    void reset() { if (ptr) { std::free(ptr); ptr = nullptr; sz = 0; } }
    void alloc_zero(size_t n) {
        reset();
        if (n > 0) {
            ptr = (T*)std::calloc(n, sizeof(T));
            sz = n;
        }
    }
    inline T& operator[](size_t i) { return ptr[i]; }
    inline const T& operator[](size_t i) const { return ptr[i]; }
};

struct APM33V5 {
    static constexpr int BINS = 33;
    int n_ctx = 0;
    uint16_t ramp[BINS];
    ZeroBuf<uint16_t> t;

    void init(int contexts, const MathLUT& lut) {
        n_ctx = contexts;
        for (int b = 0; b < BINS; ++b) {
            float lg = -8.0f + 0.5f * (float)b;
            int v = (int)std::lround(clampf(lut.squash(lg), 1e-4f, 1.0f - 1e-4f) * 65535.0f);
            if (v < 1) v = 1;
            if (v > 65534) v = 65534;
            ramp[b] = (uint16_t)v;
        }
        t.alloc_zero((size_t)n_ctx * BINS);
    }

    inline float predict(int ctx, float logit_in, int& out_b0) const {
        const size_t base = (size_t)ctx * BINS;
        float f = clampf((logit_in + 8.0f) * 2.0f, 0.0f, 31.9999f);
        int b0 = (int)f;
        if (b0 > 31) b0 = 31;
        int w = (int)((f - (float)b0) * 128.0f);
        uint32_t v0 = (uint16_t)(t[base + (size_t)b0]     + ramp[b0]);
        uint32_t v1 = (uint16_t)(t[base + (size_t)b0 + 1] + ramp[b0 + 1]);
        uint32_t p16 = (v0 * (128u - (uint32_t)w) + v1 * (uint32_t)w + 64u) >> 7;
        out_b0 = b0;
        return clampf(((float)p16 + 0.5f) * (1.0f / 65536.0f), 1e-6f, 1.0f - 1e-6f);
    }

    inline void update(int ctx, int b0, int bit, int rate) {
        const size_t i0 = (size_t)ctx * BINS + (size_t)b0;
        const size_t i1 = i0 + 1;
        const int v0 = (int)(uint16_t)(t[i0] + ramp[b0]);
        const int v1 = (int)(uint16_t)(t[i1] + ramp[b0 + 1]);
        const int radd = 1 << (rate - 1);
        int nv0 = bit ? (v0 + (((65535 - v0) + radd) >> rate)) : (v0 - ((v0 + radd) >> rate));
        int nv1 = bit ? (v1 + (((65535 - v1) + radd) >> rate)) : (v1 - ((v1 + radd) >> rate));
        if (nv0 < 1) nv0 = 1; else if (nv0 > 65534) nv0 = 65534;
        if (nv1 < 1) nv1 = 1; else if (nv1 > 65534) nv1 = 65534;
        t[i0] = (uint16_t)((uint16_t)nv0 - ramp[b0]);
        t[i1] = (uint16_t)((uint16_t)nv1 - ramp[b0 + 1]);
    }
};

// ---------------------------------------------------------------------------
// Eugene Shelwien 2-Stage Probability-Space SSE (`s6 -> x1 -> s7 -> x2`)
// Exact cmix-neif-2.0 / zmix 4-bit ffl configuration with zmix lazy-ramp
// zero-init (0 ms startup, demand-zero RSS, 100% bit-identical to eager!).
// ---------------------------------------------------------------------------
struct ShelwienLUT {
    static constexpr int SCALElog = 15;
    static constexpr int SCALE = 1 << SCALElog;
    static constexpr int hSCALE = SCALE / 2;
    static constexpr int mSCALE = SCALE - 1;
    uint16_t t_st[SCALE];
    uint16_t t_sq[SCALE];

    ShelwienLUT() {
        const double inv_ln2 = 1.44269504088896340736;
        auto lg2 = [&](double a) -> double { return inv_ln2 * std::log(a); };
        auto st_fn = [&](double p) -> double { return lg2((1.0 - p) / p); };
        auto sq_fn = [&](double x) -> double { return 1.0 / (1.0 + std::exp(x / inv_ln2)); };
        const double st_coef = (double)(hSCALE - 1) / lg2((double)(SCALE - 1));
        const double sq_coef = 1.0 / st_coef;

        t_sq[0] = (uint16_t)mSCALE;
        for (int i = 1; i < SCALE; ++i) {
            int q = (int)(sq_fn((double)(i - hSCALE) * sq_coef) * (double)SCALE);
            if (q < 1) q = 1;
            if (q > mSCALE) q = mSCALE;
            t_sq[i] = (uint16_t)q;
        }
        int x = 0;
        t_st[0] = 0;
        for (int i = 1; i < SCALE; ++i) {
            int s = (int)(st_fn((double)i / (double)SCALE) * st_coef + (double)hSCALE);
            if (s < 0) s = 0;
            if (s > mSCALE) s = mSCALE;
            t_st[i] = (uint16_t)s;
            if (s != (int)t_st[x]) {
                int y = i - 1;
                t_sq[t_st[x]] = (uint16_t)((x + y + 1) / 2);
                x = i;
            }
        }
    }
};

struct ShelwienSSEV5 {
    static constexpr int SCALElog = ShelwienLUT::SCALElog;
    static constexpr int SCALE = ShelwienLUT::SCALE;
    static constexpr int hSCALE = ShelwienLUT::hSCALE;
    static constexpr int mSCALE = ShelwienLUT::mSCALE;
    static constexpr int Q = 7;

    static constexpr int M_f0C    = 10240;
    static constexpr int M_f1C    = 7935;
    static constexpr int M_f2C    = 9592;
    static constexpr int M_sm6wrB = 106;
    static constexpr int M_sm6mw  = 0;
    static constexpr int M_sm6C1  = 8092;
    static constexpr int M_x1W0   = 7649;
    static constexpr int M_x1wr   = 6202;
    static constexpr int M_f3C    = 8200;
    static constexpr int M_f4C    = 7677;
    static constexpr int M_sm7wrB = 127;
    static constexpr int M_sm7mw  = 8192;
    static constexpr int M_sm7C1  = 8202;
    static constexpr int M_x2W0   = 2561;
    static constexpr int M_x2wr   = 8320;

    static constexpr int M_mix1_Vol = 4 * 256 * 8 * 79;
    static constexpr int M_mix2_Vol = 3 * 2 * 256 * 256;
    static constexpr int M_sm6x_Vol = 3 * 16 * 256 * 256;
    static constexpr int M_sm7x_Vol = 3 * 16 * 256 * 255;

    const ShelwienLUT* slut = nullptr;
    uint16_t ramp6[Q];
    uint16_t ramp7[Q];
    ZeroBuf<uint16_t> s6;   // [M_sm6x_Vol * 7] lazy delta (demand-zero calloc!)
    ZeroBuf<int32_t>  x1;   // [M_mix1_Vol] lazy delta around M_x1W0 + hSCALE
    ZeroBuf<uint16_t> s7;   // [M_sm7x_Vol * 7] lazy delta (demand-zero calloc!)
    ZeroBuf<int32_t>  x2;   // [M_mix2_Vol] lazy delta around M_x2W0 + hSCALE

    uint32_t M_j = 1, M_pc = 0, M_ffl = 0;
    int sm6x = 0, mix1 = 0, sm7x = 0, mix2 = 0;
    int su6_P = 1, su6_sw = 0, su6_f = 0;
    int su7_P = 1, su7_sw = 0, su7_f = 0;
    int mix1_s0 = 1, mix1_s1 = 1, mix1_p = 1;
    int mix2_s0 = 1, mix2_s1 = 1, mix2_p = 1;

    static inline int extrap(int p1, int C) {
        p1 = (((p1 - hSCALE) * C) >> 13) + hSCALE;
        if (p1 < 1) p1 = 1;
        if (p1 > mSCALE) p1 = mSCALE;
        return p1;
    }

    static inline int rdiv64(int64_t x, int64_t a, int d) {
        return (x >= 0) ? (int)((x + a) >> d) : -(int)(((-x) + a) >> d);
    }

    static inline int mixup(int w, int s1, int s0) {
        int x = s1 + rdiv64((int64_t)(w - hSCALE) * (int64_t)(s0 - s1), 1LL << (SCALElog - 1), SCALElog);
        if (x < 1) x = 1;
        if (x >= SCALE) x = mSCALE;
        return x;
    }

    static inline void mix_upd(int32_t& dw, int y, int p0, int p1, int wq, int pm) {
        int py = SCALE - (y << SCALElog);
        int e = py - pm;
        int d = rdiv64((int64_t)e * (int64_t)(p0 - p1), 1LL << (SCALElog - 1), SCALElog);
        d = rdiv64((int64_t)d * (int64_t)wq, 1LL << (SCALElog - 1), SCALElog);
        dw += d;
    }

    void init(const ShelwienLUT* lut_ptr) {
        slut = lut_ptr;
        auto fill_ramp = [](uint16_t* r, int Wi) {
            int SCw = (SCALE - Wi) / (Q - 1);
            int INC = Wi / 2 + 8192;
            for (int i = 0; i < Q; ++i) r[i] = (uint16_t)(INC + i * SCw);
        };
        fill_ramp(ramp6, M_sm6mw);
        fill_ramp(ramp7, M_sm7mw);
        s6.alloc_zero((size_t)M_sm6x_Vol * Q);
        x1.alloc_zero((size_t)M_mix1_Vol);
        s7.alloc_zero((size_t)M_sm7x_Vol * Q);
        x2.alloc_zero((size_t)M_mix2_Vol);
        M_j = 1; M_pc = 0; M_ffl = 0;
    }

    inline int sse_pred_row(const uint16_t* row, const uint16_t* ramp, int iP, int& out_P, int& out_sw, int& out_f) const {
        int f = ((Q - 1) * iP) >> SCALElog;
        if (f > Q - 2) f = Q - 2;
        int sw = ((Q - 1) * iP) & mSCALE;
        int c0 = (int)(uint16_t)(row[f]     + ramp[f]);
        int c1 = (int)(uint16_t)(row[f + 1] + ramp[f + 1]);
        int pr = (((SCALE - sw) * c0 + sw * c1) >> SCALElog) - 8192;
        if (pr <= 0) pr = 1;
        if (pr >= SCALE) pr = mSCALE;
        out_P = pr;
        out_sw = sw;
        out_f = f;
        return pr;
    }

    inline void sse_upd_row(uint16_t* row, const uint16_t* ramp, int bit, int wr0, int P, int sw, int f) {
        int nP = (P * (SCALE - wr0)) >> SCALElog;
        if (bit == 0) nP += wr0;
        int c0 = (int)(uint16_t)(row[f]     + ramp[f]);
        int c1 = (int)(uint16_t)(row[f + 1] + ramp[f + 1]);
        int dC = c0 - c1;
        int sw_dC = (sw * dC + mSCALE) >> SCALElog;
        int t0 = nP + sw_dC + 8192;
        int t1 = nP - (dC - sw_dC) + 8192;
        if (t0 < 0) t0 = 0; else if (t0 > 65535) t0 = 65535;
        if (t1 < 0) t1 = 0; else if (t1 > 65535) t1 = 65535;
        row[f]     = (uint16_t)((uint16_t)t0 - ramp[f]);
        row[f + 1] = (uint16_t)((uint16_t)t1 - ramp[f + 1]);
    }

    inline float predict(float p_in) {
        static const uint8_t kMx1Mask0[256] = {
            0,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,
            31,31,32,32,33,33,34,34,35,35,36,36,37,37,38,38,39,39,40,40,41,41,42,42,43,43,44,44,45,45,46,46,
            47,47,47,47,48,48,48,48,49,49,49,49,50,50,50,50,51,51,51,51,52,52,52,52,53,53,53,53,54,54,54,54,
            55,55,55,55,56,56,56,56,57,57,57,57,58,58,58,58,59,59,59,59,60,60,60,60,61,61,61,61,62,62,62,62,
            63,63,63,63,63,63,63,63,64,64,64,64,64,64,64,64,65,65,65,65,65,65,65,65,66,66,66,66,66,66,66,66,
            67,67,67,67,67,67,67,67,68,68,68,68,68,68,68,68,69,69,69,69,69,69,69,69,70,70,70,70,70,70,70,70,
            71,71,71,71,71,71,71,71,72,72,72,72,72,72,72,72,73,73,73,73,73,73,73,73,74,74,74,74,74,74,74,74,
            75,75,75,75,75,75,75,75,76,76,76,76,76,76,76,76,77,77,77,77,77,77,77,77,78,78,78,78,78,78,78,78
        };
        int p0 = (int)(1.0f + (1.0f - clampf(p_in, 1e-6f, 1.0f - 1e-6f)) * 32766.0f);
        if (p0 < 1) p0 = 1;
        if (p0 > mSCALE) p0 = mSCALE;

        const uint32_t j = M_j, pc = M_pc, ffl = M_ffl;
        const uint32_t prq = (uint32_t)p0 >> 11;
        const int band3 = (int)(prq > 0u) + (int)(prq > 14u);
        const int band4 = (int)(prq > 0u) + (int)(prq > 7u) + (int)(prq > 14u);

        sm6x = (((band3 << 4) + (int)(ffl & 15u)) << 8) + (int)(pc & 255u);
        sm6x = sm6x * 256 + (int)j;
        sm7x = (((band3 << 4) + (int)(ffl & 15u)) << 8) + (int)(pc & 255u);
        sm7x = sm7x * 255 + (int)(j - (j != 0u));
        mix1 = ((((band4 << 8) + (int)(ffl & 255u)) << 3) + (int)((pc >> 5) & 7u)) * 79 + (int)kMx1Mask0[j];
        mix2 = ((((band3 << 1) + (int)(ffl & 1u)) << 8) + (int)(pc & 255u)) * 256 + (int)j;

        const int st_p0 = (int)slut->t_st[p0];
        const int p1 = sse_pred_row(&s6[(size_t)sm6x * Q], ramp6, (int)slut->t_sq[extrap(st_p0, M_f0C)], su6_P, su6_sw, su6_f);
        const int s0 = extrap(st_p0, M_f1C);
        const int s1 = extrap((int)slut->t_st[p1], M_f2C);
        mix1_s0 = s0; mix1_s1 = s1;
        const int s2 = extrap(mixup(M_x1W0 + hSCALE + x1[mix1], mix1_s0, mix1_s1), M_sm6C1);
        mix1_p = (int)slut->t_sq[s2];

        const int p2 = sse_pred_row(&s7[(size_t)sm7x * Q], ramp7, (int)slut->t_sq[extrap(st_p0, M_f3C)], su7_P, su7_sw, su7_f);
        const int s4 = extrap((int)slut->t_st[p2], M_f4C);
        mix2_s0 = s2; mix2_s1 = s4;
        const int s5 = extrap(mixup(M_x2W0 + hSCALE + x2[mix2], mix2_s0, mix2_s1), M_sm7C1);
        mix2_p = (int)slut->t_sq[s5];

        return clampf(1.0f - (float)(mix2_p - 1) * (1.0f / 32766.0f), 1e-6f, 1.0f - 1e-6f);
    }

    inline void advance_context_only(int bit) {
        M_j = (M_j << 1) | (uint32_t)bit;
        if (M_j >= 256u) {
            M_ffl = (uint8_t)((M_ffl << 1) | (uint32_t)(M_pc >= 0x40u));
            M_pc = (uint8_t)M_j;
            M_j = 1u;
        }
    }

    inline void update(int bit) {
        sse_upd_row(&s6[(size_t)sm6x * Q], ramp6, bit, M_sm6wrB, su6_P, su6_sw, su6_f);
        mix_upd(x1[mix1], bit, mix1_s0, mix1_s1, M_x1wr, mix1_p);
        sse_upd_row(&s7[(size_t)sm7x * Q], ramp7, bit, M_sm7wrB, su7_P, su7_sw, su7_f);
        mix_upd(x2[mix2], bit, mix2_s0, mix2_s1, M_x2wr, mix2_p);
        advance_context_only(bit);
    }
};

// ---------------------------------------------------------------------------
// Per-Instance Word-Prefix & Dict-Word Recency Distance Tracker (1 MB RAM)
// Adapts cmix-neif-2.0 `word_recency.h` for BOTH ASCII prefixes AND V21 dict words!
// ---------------------------------------------------------------------------
struct WordRecencyV5 {
    static constexpr int REC_BITS = 18;
    static constexpr uint32_t REC_SIZE = 1u << REC_BITS;
    std::vector<uint32_t> rec_last;
    uint32_t rec_bucket = 0;  // 0=none, 1=never seen, 2..7=log-distance buckets!

    void init() {
        rec_last.assign(REC_SIZE, 0);
        rec_bucket = 0;
    }

    inline void observe(uint64_t whash, uint32_t bpos) {
        uint32_t h32 = (uint32_t)(whash ^ (whash >> 32));
        if (h32 == 0u) { rec_bucket = 0u; return; }
        uint32_t k = (h32 * 2654435761u) >> (32 - REC_BITS);
        uint32_t last = rec_last[k];
        uint32_t now = bpos + 1u;
        if (last == 0u) {
            rec_bucket = 1u;
        } else {
            uint32_t d = now - last;
            rec_bucket = (d <= 256u)    ? 2u
                       : (d <= 1024u)   ? 3u
                       : (d <= 4096u)   ? 4u
                       : (d <= 16384u)  ? 5u
                       : (d <= 262144u) ? 6u : 7u;
        }
        rec_last[k] = now;
    }
};

// ---------------------------------------------------------------------------
// 8-Way SIMD Set-Associative Nibble Bucket (128B EXACT = tag[8] + st[8][15]!)
// Checks ALL 8 tags in ONE SSE2 _mm_cmpeq_epi8 instruction, returns pointer
// directly to 15-byte state array (indexed by sub_node - 1 in 0..14)!
// ---------------------------------------------------------------------------
static inline uint8_t* lookup_assoc8_nc15(uint8_t* __restrict b128, uint8_t tag) {
#if defined(__SSE2__)
    __m128i v = _mm_loadl_epi64((const __m128i*)b128);
    __m128i t = _mm_set1_epi8((char)tag);
    unsigned m = (unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(v, t)) & 0xFFu;
    if (m) {
        return b128 + 8 + __builtin_ctz(m) * 15;
    }
    unsigned z = (unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) & 0xFFu;
    int bi;
    if (z) {
        bi = __builtin_ctz(z);
    } else {
        bi = 0;
        int best_pri = (int)b128[8];
        for (int s = 1; s < 8; ++s) {
            int pri = (int)b128[8 + s * 15];
            if (pri < best_pri) { best_pri = pri; bi = s; }
        }
    }
#else
    for (int s = 0; s < 8; ++s) {
        if (b128[s] == tag) return b128 + 8 + s * 15;
    }
    int bi = 0;
    int best_pri = 1000;
    for (int s = 0; s < 8; ++s) {
        if (b128[s] == 0) { bi = s; break; }
        int pri = (int)b128[8 + s * 15];
        if (pri < best_pri) { best_pri = pri; bi = s; }
    }
#endif
    b128[bi] = tag;
    uint8_t* slot = b128 + 8 + bi * 15;
    std::memset(slot, 0, 15);
    return slot;
}

// ---------------------------------------------------------------------------
// Selective 160-Lane Column RMS Preconditioning (lanes 6..159)
// Active-only mode updates v[i] ONLY when x[i] != 0 so sparse zero-masked
// models are NEVER amplified by 1/sqrt(p_active) into SGD instability!
// ---------------------------------------------------------------------------
struct ColPrecond160 {
    alignas(32) float v[160];
    alignas(32) float r[160];
    uint64_t n = 0;

    ColPrecond160() {
        for (int i = 0; i < 160; ++i) { v[i] = 1.0f; r[i] = 1.0f; }
    }

    inline void apply(const float* __restrict x, float* __restrict xt) {
        constexpr float omb = 1.0f / 4096.0f;
        constexpr float beta = 1.0f - omb;
#if defined(__AVX2__)
        __m256 vb = _mm256_set1_ps(beta);
        __m256 vo = _mm256_set1_ps(omb);
        __m256 vz = _mm256_setzero_ps();
        for (int i = 0; i < 160; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vv = _mm256_loadu_ps(v + i);
            __m256 vnew = _mm256_fmadd_ps(vb, vv, _mm256_mul_ps(vo, _mm256_mul_ps(vx, vx)));
            __m256 active = _mm256_cmp_ps(vx, vz, _CMP_NEQ_OQ);
            vv = _mm256_blendv_ps(vv, vnew, active);
            _mm256_storeu_ps(v + i, vv);
            _mm256_storeu_ps(xt + i, _mm256_mul_ps(vx, _mm256_loadu_ps(r + i)));
        }
#else
        for (int i = 0; i < 160; ++i) {
            float xi = x[i];
            if (xi != 0.0f) v[i] = beta * v[i] + omb * (xi * xi);
            xt[i] = xi * r[i];
        }
#endif
        if ((n & 63u) == 0u) {
            float sum = 0.0f;
            for (int i = 6; i < 160; ++i) sum += v[i];
            float ref = std::sqrt(sum * (1.0f / 154.0f) + 1e-8f);
            for (int i = 0; i < 6; ++i) r[i] = 1.0f;
            for (int i = 6; i < 160; ++i) {
                r[i] = clampf(ref / std::sqrt(v[i] + 1e-8f), 0.50f, 1.50f);
            }
        }
        ++n;
    }
};

// ---------------------------------------------------------------------------
// 4-Way Associative Run-ICM Model (16B bucket = 4 x {tag, b0, b1, cnt}!)
// 4x fewer collisions than direct-mapped ICM in ONE cache line!
// ---------------------------------------------------------------------------
struct RunICM4Model {
    struct Entry {
        uint8_t tag;
        uint8_t b0;
        uint8_t b1;
        uint8_t cnt;  // PAQ8-style run counter!
    };
    std::vector<Entry> tab;
    uint32_t bmask = 0;
    float p_tab[512];
    float l_tab[512];
    uint16_t u_cnt[512];

    Entry* cur_bkt = nullptr;
    Entry* cur_e = nullptr;
    uint8_t cur_tag = 1;
    bool hit_tag = false;
    uint8_t cur_b0 = 0, cur_b1 = 0, cur_cbin = 0;
    bool b0_alive = false, b1_alive = false;
    int last_sidx = -1;

    void init(int bits, const MathLUT& lut) {
        int bbits = std::max(12, bits - 2);  // Same total RAM as 1-way, 4-way associative!
        bmask = (1u << bbits) - 1u;
        tab.assign((size_t)(bmask + 1u) * 4u, {0, 0, 0, 0});
        for (int s = 0; s < 512; ++s) {
            int pred_bit = (s >> 1) & 1;
            int is_b1 = (s >> 8) & 1;
            int cbin = (s >> 5) & 7;
            float conf = is_b1 ? (0.54f + 0.025f * (float)cbin) : (0.58f + 0.045f * (float)cbin);
            if (conf > 0.95f) conf = 0.95f;
            float p = pred_bit ? conf : (1.0f - conf);
            p_tab[s] = p;
            l_tab[s] = lut.stretch(p);
            u_cnt[s] = 4;
        }
    }

    inline void prefetch(uint64_t h) {
        uint32_t idx = (uint32_t)(h & (uint64_t)bmask);
        cur_bkt = &tab[(size_t)idx * 4u];
        uint8_t tg = (uint8_t)((h >> 32) & 0xFFu);
        cur_tag = (tg == 0) ? 1 : tg;
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(cur_bkt, 1, 1);
#endif
    }

    inline void begin_byte() {
        cur_e = nullptr;
        hit_tag = false;
        for (int s = 0; s < 4; ++s) {
            if (cur_bkt[s].tag == cur_tag) {
                cur_e = &cur_bkt[s];
                hit_tag = true;
                break;
            }
        }
        if (hit_tag) {
            cur_b0 = cur_e->b0;
            cur_b1 = cur_e->b1;
            uint8_t c = cur_e->cnt;
            cur_cbin = (c < 2) ? 0 : ((c < 4) ? 1 : ((c < 8) ? 2 : ((c < 16) ? 3 :
                       ((c < 32) ? 4 : ((c < 64) ? 5 : ((c < 128) ? 6 : 7))))));
            b0_alive = true;
            b1_alive = (cur_b1 != cur_b0);
        } else {
            // Select eviction victim (empty slot first, else lowest run_cnt!)
            int bi = 0;
            int best_c = 1000;
            for (int s = 0; s < 4; ++s) {
                if (cur_bkt[s].tag == 0) { bi = s; break; }
                if ((int)cur_bkt[s].cnt < best_c) { best_c = (int)cur_bkt[s].cnt; bi = s; }
            }
            cur_e = &cur_bkt[bi];
            b0_alive = false;
            b1_alive = false;
        }
        last_sidx = -1;
    }

    inline float predict_bit(int k) {
        if (b0_alive) {
            int bit0 = (cur_b0 >> (7 - k)) & 1;
            int agree_b1 = (b1_alive && (((cur_b1 >> (7 - k)) & 1) == bit0)) ? 1 : 0;
            last_sidx = ((int)cur_cbin << 5) | ((k & 7) << 2) | (bit0 << 1) | agree_b1;
            return l_tab[last_sidx];
        }
        if (b1_alive) {
            int bit1 = (cur_b1 >> (7 - k)) & 1;
            last_sidx = 256 | ((int)cur_cbin << 5) | ((k & 7) << 2) | (bit1 << 1);
            return l_tab[last_sidx];
        }
        last_sidx = -1;
        return 0.0f;
    }

    inline void update_bit(int k, int bit, const MathLUT& lut) {
        if (last_sidx >= 0) {
            uint16_t uc = u_cnt[last_sidx];
            if (uc < 512) u_cnt[last_sidx] = (uint16_t)(uc + 1);
            float lr = (uc < 16) ? (1.0f / (float)(uc + 2)) : ((uc < 64) ? 0.035f : 0.012f);
            float p = clampf(p_tab[last_sidx] + ((float)bit - p_tab[last_sidx]) * lr, 1e-4f, 1.0f - 1e-4f);
            p_tab[last_sidx] = p;
            l_tab[last_sidx] = lut.stretch(p);
        }
        if (b0_alive && (((cur_b0 >> (7 - k)) & 1) != bit)) b0_alive = false;
        if (b1_alive && (((cur_b1 >> (7 - k)) & 1) != bit)) b1_alive = false;
    }

    inline void end_byte(uint8_t true_b) {
        if (!hit_tag) {
            cur_e->tag = cur_tag;
            cur_e->b0 = true_b;
            cur_e->b1 = true_b;
            cur_e->cnt = 2;
        } else if (cur_e->b0 == true_b) {
            cur_e->cnt = (cur_e->cnt < 253) ? (uint8_t)(cur_e->cnt + 2) : 255;
        } else {
            cur_e->b1 = cur_e->b0;
            cur_e->b0 = true_b;
            cur_e->cnt = 1;
        }
    }
};

// ---------------------------------------------------------------------------
// True Indirect Byte-History Model (PAQ8/cmix `IndirectContext`!)
// Maps context C -> 3-byte circular response history `h24` (stored in a 4-way
// associative 16B bucket), then predicts via a shared bit-history map keyed on
// `hash(h24, node)`. Generalizes across ALL rare contexts sharing response stats!
// ---------------------------------------------------------------------------
struct Indirect4Model {
    struct HSlot { uint32_t tag_h24; };  // top 8 bits = tag (1..255), low 24 bits = last 3 bytes!
    std::vector<HSlot> htab;
    uint32_t hmask = 0;
    std::vector<uint8_t> smap;  // [smap_mask+1] x 16B nibble blocks!
    uint32_t smask = 0;

    float sm_p[2][256];
    float sm_l[2][256];
    uint16_t sm_c[2][256];

    HSlot* cur_hbkt = nullptr;
    HSlot* cur_hs = nullptr;
    uint8_t cur_tag = 1;
    uint32_t cur_h24 = 0;
    uint64_t cur_sh = 0;
    uint8_t* cur_blk = nullptr;
    uint8_t cur_s = 0;

    void init(int hbits, int sbits, const StateAutomatonV5& sa, const MathLUT& lut) {
        int hb_eff = std::max(12, hbits - 2);
        hmask = (1u << hb_eff) - 1u;
        htab.assign((size_t)(hmask + 1u) * 4u, {0});
        smask = (1u << std::max(12, sbits - 4)) - 1u;
        smap.assign((size_t)(smask + 1u) << 4, 0);
        for (int nb = 0; nb < 2; ++nb) {
            sm_p[nb][0] = 0.5f; sm_l[nb][0] = 0.0f; sm_c[nb][0] = 0;
            for (int s = 1; s < 256; ++s) {
                sm_p[nb][s] = sa.init_p[s];
                sm_l[nb][s] = lut.stretch(sa.init_p[s]);
                sm_c[nb][s] = 4;
            }
        }
    }

    inline void prefetch(uint64_t ctx_h) {
        cur_hbkt = &htab[(size_t)(ctx_h & (uint64_t)hmask) * 4u];
        uint8_t tg = (uint8_t)((ctx_h >> 32) & 0xFFu);
        cur_tag = (tg == 0) ? 1 : tg;
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(cur_hbkt, 1, 1);
#endif
    }

    inline void begin_byte(uint8_t prev1) {
        cur_hs = nullptr;
        cur_h24 = 0;
        for (int s = 0; s < 4; ++s) {
            if ((cur_hbkt[s].tag_h24 >> 24) == cur_tag) {
                cur_hs = &cur_hbkt[s];
                cur_h24 = cur_hs->tag_h24 & 0xFFFFFFu;
                break;
            }
        }
        if (!cur_hs) {
            int bi = -1;
            for (int s = 0; s < 4; ++s) {
                if (cur_hbkt[s].tag_h24 == 0) { bi = s; break; }
            }
            if (bi < 0) {
                cur_hbkt[3] = cur_hbkt[2];
                cur_hbkt[2] = cur_hbkt[1];
                cur_hbkt[1] = cur_hbkt[0];
                bi = 0;
            }
            cur_hs = &cur_hbkt[bi];
            cur_hs->tag_h24 = ((uint32_t)cur_tag << 24);
            cur_h24 = 0;
        }
        cur_sh = splitmix64(((uint64_t)cur_h24 << 8) | (uint64_t)prev1 | 0x494E4400000000ULL);
        uint8_t stg = (uint8_t)((cur_sh >> 32) & 0xFFu);
        if (stg == 0) stg = 1;
        uint8_t* ptr = smap.data() + ((size_t)(cur_sh & (uint64_t)smask) << 4);
        if (__builtin_expect(ptr[0] != stg, 0)) reset_nc_block16(ptr, stg);
        cur_blk = ptr + 1;
    }

    inline void switch_low_nibble(int node) {
        uint64_t hl = hash_mix(cur_sh, (uint64_t)(node & 15) + 0x5A5A5A5AULL);
        uint8_t stg = (uint8_t)((hl >> 32) & 0xFFu);
        if (stg == 0) stg = 1;
        uint8_t* ptr = smap.data() + ((size_t)(hl & (uint64_t)smask) << 4);
        if (__builtin_expect(ptr[0] != stg, 0)) reset_nc_block16(ptr, stg);
        cur_blk = ptr + 1;
    }

    inline float predict_bit(int nb, int sub_node) {
        cur_s = cur_blk[sub_node - 1];
        return sm_l[nb][cur_s];
    }

    inline void update_bit(int nb, int sub_node, int bit, const StateAutomatonV5& sa, const MathLUT& lut) {
        if (cur_s != 0) {
            uint16_t c = sm_c[nb][cur_s];
            if (c < 512) sm_c[nb][cur_s] = (uint16_t)(c + 1);
            float lr = (c < 16) ? (1.0f / (float)(c + 2)) : ((c < 64) ? 0.038f : 0.013f);
            float p = clampf(sm_p[nb][cur_s] + ((float)bit - sm_p[nb][cur_s]) * lr, 1e-4f, 1.0f - 1e-4f);
            sm_p[nb][cur_s] = p;
            sm_l[nb][cur_s] = lut.stretch(p);
        }
        cur_blk[sub_node - 1] = sa.next[cur_s][bit];
    }

    inline void end_byte(uint8_t true_b) {
        uint32_t nh = ((cur_h24 << 8) | (uint32_t)true_b) & 0xFFFFFFu;
        cur_hs->tag_h24 = ((uint32_t)cur_tag << 24) | nh;
    }
};

// ---------------------------------------------------------------------------
// 4-Way Associative Match Slot v5 with Indel Recovery & Learned StateMap
// ---------------------------------------------------------------------------
struct MatchSlotV5 {
    std::vector<int32_t> tab;
    uint32_t mask = 0;
    int min_order = 4;
    int32_t ptr = -1;
    int len = 0;
    int32_t sub_ptr = -1;
    int sub_len = 0;
    bool bit_alive = false;
    uint8_t pred_byte = 0;
    int cur_lbin = 0;

    float p_hit[16][8];
    float l_hit[16][8];
    uint16_t cnt_hit[16][8];

    void init(int bits, int order, const MathLUT& lut) {
        int b_eff = std::max(10, bits - 2);
        mask = (1u << b_eff) - 1u;
        min_order = order;
        tab.assign((size_t)(mask + 1u) * 4u, -1);
        ptr = -1; len = 0; sub_ptr = -1; sub_len = 0;
        for (int lb = 0; lb < 16; ++lb) {
            float base_p = clampf(0.58f + 0.045f * (float)(lb + 1), 0.58f, 0.994f);
            for (int k = 0; k < 8; ++k) {
                float pk = clampf(base_p + 0.008f * (float)k, 0.58f, 0.996f);
                p_hit[lb][k] = pk;
                l_hit[lb][k] = lut.stretch(pk);
                cnt_hit[lb][k] = 6;
            }
        }
    }

    inline void begin_byte(const uint8_t* data, int64_t i) {
        if (len >= min_order && ptr >= 0 && ptr < i) {
            bit_alive = true;
            pred_byte = data[ptr];
            int dl = len - min_order;
            cur_lbin = (dl < 4) ? dl : ((dl < 12) ? (4 + ((dl - 4) >> 1)) : ((dl < 28) ? (8 + ((dl - 12) >> 2)) :
                       ((dl < 60) ? (12 + ((dl - 28) >> 4)) : 15)));
            if (cur_lbin > 15) cur_lbin = 15;
        } else {
            bit_alive = false;
            pred_byte = 0;
            cur_lbin = 0;
        }
    }

    inline float bit_logit(int k) const {
        if (!bit_alive) return 0.0f;
        int mbit = (pred_byte >> (7 - k)) & 1;
        float lg = l_hit[cur_lbin][k];
        return mbit ? lg : -lg;
    }

    inline void bit_update(int k, int bit, const MathLUT& lut) {
        if (!bit_alive) return;
        int mbit = (pred_byte >> (7 - k)) & 1;
        int hit = (mbit == bit) ? 1 : 0;
        uint16_t c = cnt_hit[cur_lbin][k];
        if (c < 512) cnt_hit[cur_lbin][k] = (uint16_t)(c + 1);
        float lr = (c < 16) ? (1.0f / (float)(c + 2)) : ((c < 64) ? 0.03f : 0.01f);
        float p = clampf(p_hit[cur_lbin][k] + ((float)hit - p_hit[cur_lbin][k]) * lr, 0.505f, 0.997f);
        p_hit[cur_lbin][k] = p;
        l_hit[cur_lbin][k] = lut.stretch(p);
        if (!hit) bit_alive = false;
    }

    inline void byte_update(const uint8_t* data, int64_t i, uint8_t true_b, uint64_t ctx_hash) {
        if (ptr >= 0 && ptr < i && data[ptr] == true_b) {
            ptr++;
            if (len < 255) len++;
            sub_ptr = -1;
            sub_len = 0;
        } else if (len >= 8 && ptr >= 0 && (ptr + 1) < i && data[ptr + 1] == true_b) {
            ptr += 2;
            len = std::max(min_order, len - 2);
            sub_ptr = -1;
            sub_len = 0;
        } else if (sub_ptr >= 0 && sub_ptr < i && data[sub_ptr] == true_b) {
            ptr = sub_ptr + 1;
            len = std::max(min_order, sub_len - 2);
            sub_ptr = -1;
            sub_len = 0;
        } else {
            if (len >= 10 && ptr >= 0 && (ptr + 1) < i) {
                sub_ptr = ptr + 1;
                sub_len = len;
            } else {
                sub_ptr = -1;
                sub_len = 0;
            }
            ptr = -1;
            len = 0;
        }

        size_t bidx = (size_t)(ctx_hash & (uint64_t)mask) * 4u;
        int32_t p0 = tab[bidx + 0];
        int32_t p1 = tab[bidx + 1];
        int32_t p2 = tab[bidx + 2];
        int32_t p3 = tab[bidx + 3];

        if (len == 0 && i >= 4) {
            int32_t cands[4] = {p0, p1, p2, p3};
            for (int c = 0; c < 4; ++c) {
                int32_t pc = cands[c];
                if (pc >= min_order && pc < i && data[pc] == true_b &&
                    data[pc - 1] == data[i - 1] && data[pc - 2] == data[i - 2] && data[pc - 3] == data[i - 3]) {
                    ptr = pc + 1;
                    int ml = 4;
                    int lim = std::min<int>((int)std::min<int64_t>(pc, i), 24);
                    while (ml < lim && data[pc - ml] == data[i - ml]) ml++;
                    len = std::max(ml, min_order);
                    break;
                }
            }
        }
        tab[bidx + 3] = p2;
        tab[bidx + 2] = p1;
        tab[bidx + 1] = p0;
        tab[bidx + 0] = (int32_t)i;
    }
};

// ---------------------------------------------------------------------------
// Fixed Multi-Byte Dict Word Tracker
// ---------------------------------------------------------------------------
struct WordTrackerV5 {
    uint64_t wh[5];
    uint64_t wh_lo[2];
    uint64_t w_sent0 = 0x5555555555555555ULL;
    bool next_is_sent0 = true;
    uint16_t w0_first2 = 0, w1_first2 = 0, w1_last2 = 0, w0_last2 = 0;
    int cur_wlen = 0, dist_sp = 0;

    int mb_rem = 0;
    int mb_kind = 0;
    uint32_t mb_acc = 0;
    uint8_t p2_start = 0xD0;  // V20/V21.2: 0xD0..0xEF (8,128 2B); V21.3 compact_split: 0xC0..0xFD (15,748 2B)!
    uint8_t p3_start = 0xF0;  // V20/V21.2: 0xF0..0xFE;             V21.3 compact_split: 0xFE!
    bool just_dict_word = false;

    WordTrackerV5() { reset(); }

    void reset() {
        wh[0] = 0xCBF29CE484222325ULL; wh[1] = 0x1111111111111111ULL;
        wh[2] = 0x2222222222222222ULL; wh[3] = 0x3333333333333333ULL;
        wh[4] = 0x4444444444444444ULL;
        wh_lo[0] = 0xCBF29CE484222325ULL; wh_lo[1] = 0x1111111111111111ULL;
        w_sent0 = 0x5555555555555555ULL;
        next_is_sent0 = true;
        w0_first2 = 0; w1_first2 = 0; w1_last2 = 0; w0_last2 = 0;
        cur_wlen = 0; dist_sp = 0;
        mb_rem = 0; mb_kind = 0; mb_acc = 0;
        just_dict_word = false;
    }

    inline bool in_multibyte_payload() const { return mb_rem > 0; }

    inline void push_word_hash(uint64_t h_raw, uint64_t h_lo, uint16_t f2, uint16_t l2) {
        wh[4] = wh[3]; wh[3] = wh[2]; wh[2] = wh[1]; wh[1] = h_raw;
        wh_lo[1] = h_lo;
        if (next_is_sent0) { w_sent0 = h_raw; next_is_sent0 = false; }
        w1_first2 = f2;
        w1_last2 = l2;
        wh[0] = 0xCBF29CE484222325ULL;
        wh_lo[0] = 0xCBF29CE484222325ULL;
        w0_first2 = 0;
        w0_last2 = 0;
        cur_wlen = 0;
    }

    inline void flush_open_word() {
        if (cur_wlen > 0) {
            push_word_hash(wh[0], wh_lo[0], w0_first2, w0_last2);
        }
    }

    inline void update(uint8_t b) {
        just_dict_word = false;
        if (mb_rem > 0) {
            mb_acc = (mb_acc << 8) | (uint32_t)b;
            mb_rem--;
            if (mb_rem == 0) {
                if (mb_kind == 1 || mb_kind == 2) {
                    uint64_t th = splitmix64(0xD0000000ULL | (uint64_t)mb_acc);
                    uint16_t low16 = (uint16_t)(mb_acc & 0xFFFFu);
                    push_word_hash(th, th, low16, low16);
                    dist_sp = 0;
                    just_dict_word = true;
                } else if (mb_kind == 3) {
                    wh[0] = hash_mix(wh[0], (uint64_t)b);
                    wh_lo[0] = hash_mix(wh_lo[0], (uint64_t)b);
                    if (cur_wlen < 64) cur_wlen++;
                    if (dist_sp < 64) dist_sp++;
                } else {
                    flush_open_word();
                    if (dist_sp < 64) dist_sp++;
                }
                mb_kind = 0;
            }
            return;
        }

        if (b >= 0x80 && b < p2_start) {
            flush_open_word();
            uint64_t th = splitmix64(0x80000000ULL | (uint64_t)b);
            push_word_hash(th, th, (uint16_t)b, (uint16_t)b);
            dist_sp = 0;
            just_dict_word = true;
            return;
        }
        if (b >= p2_start && b < p3_start) {
            flush_open_word();
            mb_kind = 1; mb_rem = 1; mb_acc = (uint32_t)b;
            dist_sp = 0;
            return;
        }
        if (b >= p3_start && b < 0xFF) {
            flush_open_word();
            mb_kind = 2; mb_rem = 2; mb_acc = (uint32_t)b;
            dist_sp = 0;
            return;
        }
        if (b == 0xFF) {
            mb_kind = 3; mb_rem = 1; mb_acc = 0xFFu;
            return;
        }
        if (b == 0x10 || b == 0x1A || b == 0x1B) {
            flush_open_word();
            mb_kind = 4; mb_rem = 1; mb_acc = (uint32_t)b;
            return;
        }

        bool is_sep = (b == 32 || b == 10 || b == 9 || b == 0 ||
                       b == 0x11 || b == 0x12 || b == 0x0B || b == 0x0C ||
                       b == '<' || b == '>' || b == '[' || b == ']' ||
                       b == '|' || b == '/' || b == '(' || b == ')' ||
                       b == ',' || b == '.' || b == ':' || b == ';');
        if (is_sep) {
            flush_open_word();
            if (b == 32) dist_sp = 0;
            else if (dist_sp < 64) dist_sp++;
            if (b == '.' || b == '\n' || b == 0 || b == 0x11 || b == 0x12) {
                next_is_sent0 = true;
            }
        } else {
            uint8_t lo_b = (b >= 'A' && b <= 'Z') ? (uint8_t)(b + 32) : b;
            wh[0] = hash_mix(wh[0], (uint64_t)b);
            wh_lo[0] = hash_mix(wh_lo[0], (uint64_t)lo_b);
            if (cur_wlen == 0) w0_first2 = (uint16_t)lo_b;
            else if (cur_wlen == 1) w0_first2 = (uint16_t)((w0_first2 << 8) | lo_b);
            w0_last2 = (uint16_t)((w0_last2 << 8) | lo_b);
            if (cur_wlen < 64) cur_wlen++;
            if (dist_sp < 64) dist_sp++;
        }
    }
};

// ---------------------------------------------------------------------------
// Fixed Bracket Tracker v5
// ---------------------------------------------------------------------------
struct BracketTrackerV5 {
    static constexpr int MAX_D = 16;
    uint8_t stack[MAX_D];
    int depth = 0, dist = 0;

    inline void update(uint8_t c, bool in_mb) {
        if (dist < 255) dist++;
        if (in_mb) return;
        uint8_t open_t = 0, close_t = 0;
        if (c == '[' || c == 0x0B) open_t = 1;
        else if (c == '{') open_t = 2;
        else if (c == '(') open_t = 3;
        else if (c == '<') open_t = 4;
        else if (c == ']' || c == 0x0C) close_t = 1;
        else if (c == '}') close_t = 2;
        else if (c == ')') close_t = 3;
        else if (c == '>') close_t = 4;

        if (open_t) {
            if (depth < MAX_D) stack[depth++] = open_t;
            dist = 0;
        } else if (close_t && depth > 0) {
            if (stack[depth - 1] == close_t) { depth--; dist = 0; }
            else if (depth >= 2 && stack[depth - 2] == close_t) { depth -= 2; dist = 0; }
        } else if (c == 0x00 || c == 0x11) {
            depth = 0;
            dist = 0;
        } else if (c == '\n' && depth > 4) {
            depth = 4;
        }
    }

    inline uint32_t top_type() const { return depth > 0 ? (uint32_t)stack[depth - 1] : 0u; }
    inline uint32_t depth_bin() const { return (uint32_t)(depth > 3 ? 3 : depth); }
    inline uint32_t dist_bin() const { return (dist < 4) ? 0u : ((dist < 16) ? 1u : ((dist < 64) ? 2u : 3u)); }
};

// ---------------------------------------------------------------------------
// Grammar + V21 Real Article Title Tracker (`\x11<title>\x12` + piped links!)
// ---------------------------------------------------------------------------
struct GrammarTitleV5 {
    static constexpr int MAX_BUF = 96;
    uint8_t tgt[MAX_BUF];
    int tgt_len = 0, lbl_pos = 0, br_state = 0;

    uint8_t title[MAX_BUF];
    int title_len = 0, echo_pos = 0;
    bool in_title = false;
    uint64_t title_hash = 0x7777777777777777ULL;
    uint32_t recent4 = 0;

    bool active = false;
    uint8_t expected = 0;
    int gstate = 0;
    float conf[64];
    uint16_t cnt[64];

    GrammarTitleV5() {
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

    inline void byte_update(uint8_t c, bool in_mb) {
        recent4 = (recent4 << 8) | (uint32_t)c;
        if (!in_mb && (c == 0x0B || (recent4 & 0xFFFFu) == 0x5B5Bu)) {
            br_state = 1; tgt_len = 0; lbl_pos = 0;
        } else if (br_state == 1) {
            if (!in_mb && c == '|') { br_state = (tgt_len > 0) ? 2 : 0; lbl_pos = 0; }
            else if (!in_mb && (c == 0x0C || c == ']' || c == '\n' || c == 0x00)) br_state = 0;
            else if (tgt_len < MAX_BUF) tgt[tgt_len++] = c;
            else br_state = 0;
        } else if (br_state == 2) {
            if (!in_mb && (c == 0x0C || c == ']' || c == '\n' || c == '|' || c == 0x00)) br_state = 0;
            else if (lbl_pos < tgt_len && c == tgt[lbl_pos]) {
                lbl_pos++;
                if (lbl_pos >= tgt_len) br_state = 0;
            } else br_state = 0;
        }

        if (!in_mb && c == 0x11) {
            in_title = true;
            title_len = 0;
            echo_pos = 0;
            title_hash = 0xCBF29CE484222325ULL;
        } else if (in_title) {
            if ((!in_mb && (c == 0x12 || c == 0x00 || c == '\n')) || title_len >= MAX_BUF) {
                in_title = false;
            } else {
                title[title_len++] = c;
                title_hash = hash_mix(title_hash, (uint64_t)c);
            }
        } else if (title_len >= 3) {
            if (echo_pos < title_len && c == title[echo_pos]) {
                echo_pos++;
                if (echo_pos >= title_len) echo_pos = 0;
            } else if (c == title[0]) {
                echo_pos = 1;
            } else {
                echo_pos = 0;
            }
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
// Record / Repeating Table Stride Tracker
// ---------------------------------------------------------------------------
struct RecordTrackerV5 {
    int64_t last_pos[256];
    int prev_dist[256];
    int rlen = 1;
    int rconf = 0;

    RecordTrackerV5() {
        for (int i = 0; i < 256; ++i) { last_pos[i] = -1000000; prev_dist[i] = 0; }
    }

    inline void update(int64_t pos, uint8_t b) {
        int64_t d64 = pos - last_pos[b];
        if (d64 >= 4 && d64 <= 512) {
            int d = (int)d64;
            if (d == prev_dist[b]) {
                if (d == rlen) {
                    if (rconf < 32) rconf++;
                } else if (b == '\n' || b == '|' || b == 0x00 || rconf < 4) {
                    rlen = d;
                    rconf = 4;
                }
            } else if (rconf > 0 && d != rlen && (b == '\n' || b == 0x00)) {
                rconf--;
            }
            prev_dist[b] = d;
        } else {
            prev_dist[b] = 0;
        }
        last_pos[b] = pos;
    }
};

// ---------------------------------------------------------------------------
// 32-Wide AdaGrad Update for L1 Base Weights
// ---------------------------------------------------------------------------
static inline void update_w1_base_adagrad32(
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
    for (int j = 0; j < 32; j += 8) {
        __m256 vz = _mm256_loadu_ps(z1_in + j);
        __m256 vgj = _mm256_mul_ps(veb, vz);
        __m256 vg = _mm256_fmadd_ps(vgj, vgj, _mm256_loadu_ps(G1_base + j));
        _mm256_storeu_ps(G1_base + j, vg);
        __m256 vw = _mm256_sub_ps(_mm256_loadu_ps(W1_base + j),
                                  _mm256_div_ps(_mm256_mul_ps(vlr1, vgj), _mm256_add_ps(_mm256_sqrt_ps(vg), vone)));
        vw = _mm256_min_ps(_mm256_max_ps(vw, vlo3), vhi3);
        _mm256_storeu_ps(W1_base + j, vw);
    }
#else
    for (int j = 0; j < 32; ++j) {
        float gj = e_bay * z1_in[j];
        G1_base[j] += gj * gj;
        W1_base[j] = clampf(W1_base[j] - lr1_ada * gj / (std::sqrt(G1_base[j]) + 1.0f), -3.0f, 3.0f);
    }
#endif
}

// ============================================================================
// Unified B12v5.4 Engine Core (100% shared by BOTH Batch and Streaming!)
// ============================================================================
struct B12V5Engine {
    static constexpr int N_LANES = 160;
    static constexpr int N_NC = 109;   // 109 Nibble-Coalesced tables (top 32 use 8-way SIMD AssocNC8!)
    static constexpr int N_ICM = 16;   // 16 4-Way Associative RunICM4 channels (lanes 64..79)
    static constexpr int N_IND = 8;    // 8 True Indirect4 Byte-History models (lanes 134..141)
    static constexpr int N_MAT = 6;    // O4, O6, O8, O11, O15, Word-Bigram
    static constexpr int M0 = 24;      // 24 Flat 160-wide AVX2 L0 Mixers
    static constexpr int N_L1_CTX = 5; // 5 Orthogonal Contextual L1 Residual Mixers!
    static constexpr uint32_t M_LASTB = (1u << 18) - 1u;

    const MathLUT* lut = nullptr;
    const StateAutomatonV5* sa5 = nullptr;

    bool is_decode = false;
    bool has_lm_mode = false;
    bool has_ppmd = false;
    bool has_ppmd_loc = false;
    float adaptive_tau = 7.0f;
    int table_bits = 22;
    int64_t expected_n = 0;
    int64_t i = 0;

    BinRangeEncoder range_enc;
    BinRangeDecoderMem range_dec;
    std::vector<uint8_t> dec_payload;
    std::vector<uint8_t> history;

#ifdef ENABLE_STREAM_PPMD
    std::unique_ptr<PPMD::PPMD> ppmd_live;
    std::unique_ptr<PPMD::PPMD> ppmd_local;  // Fast local 16 MB PPMd O5 (clean MRM_RESTART!)
    unsigned int ppmd_byte_ctx = 0;
    unsigned int ppmd_loc_ctx = 0;
    std::vector<bool> ppmd_vocab;
#endif

    StateMapBankNibV5<N_NC> sm;
    StationaryMapV5 stat_o1;       // 256 x 256 (256 KB) exact zero-quantization O1!
    StationaryMapV5 stat_o2;       // 65536 x 256 (64 MB) exact zero-collision O2!
    StationaryMapV5 stat_o1_cls;   // 2048 x 256 (2 MB) exact (prev_cls2, prev1, node)!
    StationaryMapV5 stat_o0_zone;  // 32 x 256 (32 KB) exact (v15_zone, prev_cls1, node)!

    std::vector<uint8_t> nc_tab[N_NC];
    uint32_t nc_blk_mask[N_NC];
    bool nc_is_assoc8[N_NC];       // Top 32 models use 8-way SIMD 128B AssocNC8!
    RunICM4Model icm[N_ICM];
    Indirect4Model ind[N_IND];

    std::vector<uint8_t> last_byte_after;
    std::vector<uint8_t> last_byte_after2;
    MatchSlotV5 mat[N_MAT];
    WordTrackerV5 wt;
    WordRecencyV5 wrec;
    BracketTrackerV5 br;
    GrammarTitleV5 gram;
    RecordTrackerV5 rec;
    ColPrecond160 precond;
    AdaptiveDepthGate16 adepth;
    Bayes4 bayes;

    int row_off[M0];
    std::vector<float> W0;         // [total_l0_rows * 160]
    std::vector<uint16_t> W0_cnt;  // Per-row adaptive visit counter
    float row_lr_lut[2049];        // 1.65 / sqrt(1 + c / 48)

    alignas(32) float W1_base[32];
    alignas(32) float G1_base[32];
    std::vector<float> W1_ctx[N_L1_CTX];  // 5 contextual L1 residual banks!

    // High-Res 33-Bin Probability-Space APM Network (17.1 MiB virtual, lazy-ramp zero-init!)
    APM33V5 apm0, apm1, apm2, apm3, apm4;
    // Eugene Shelwien 2-Stage Probability-Space SSE (87.8 MiB virtual, lazy-ramp zero-init!)
    ShelwienSSEV5 sh_sse;
    // Strictly-convex 3-way online end-blender ([z_bay, z_apm, z_sh] per bit k!)
    float w_end[8][3];

    int col_pos = 0, run_len = 0, dist_nl = 0;
    uint8_t prev_nl_byte = 0, prev_nl_byte2 = 0;
    uint8_t prev_line[256];
    uint8_t cur_line[256];
    uint8_t last_hi_byte = 0, last_dig_byte = 0;
    uint16_t vowel_mask16 = 0;
    uint8_t cap_mask8 = 0;
    int prev_cls1 = 0, prev_cls2 = 0, prev_cls3 = 0, prev_cls4 = 0, prev_cls5 = 0, prev_cls6 = 0;

    float lm_p[256], ppmd_p[256], ppmd_loc_p[256], fw_p[256];
    float lm_tree[512], ppmd_tree[512], ppmd_loc_tree[512], fw_tree[512];
    float live_ppmd_pmax = 1.0f / 256.0f;
    int live_ppmd_top1 = 0;

    double lm_bits = 0.0, l0_bits = 0.0, l1_bits = 0.0, sse1_bits = 0.0, sh_bits = 0.0, sse2_bits = 0.0;
    int64_t match_hits = 0, total_bits_cnt = 0, skipped_bits_cnt = 0, gram_active_cnt = 0, lm_gated_bytes = 0;
    float prev_bit_f = 0.5f, prev_err = 0.0f, prev_surprise = 0.5f, surp_ema = 3.0f;
    uint64_t active_steps = 0;

    bool init(
        bool decode_mode,
        int64_t exp_n,
        bool lm_mode,
        int stream_ppmd_order,
        int stream_ppmd_mem_mb,
        int stream_ppmd_use_disk,
        float tau,
        int tbits,
        bool alloc_history = true
    ) {
        static const MathLUT s_lut;
        static const ShelwienLUT s_sh_lut;
        static const StateAutomatonV5 s_sa5 = []() {
            StateAutomatonV5 a;
            a.init(s_lut);
            return a;
        }();
        lut = &s_lut;
        sa5 = &s_sa5;

        is_decode = decode_mode;
        expected_n = exp_n;
        has_lm_mode = lm_mode;
        adaptive_tau = tau;
        table_bits = std::max(16, std::min(tbits, 25));
        has_ppmd = (stream_ppmd_order > 0 && stream_ppmd_mem_mb > 0);
        has_ppmd_loc = (has_ppmd && stream_ppmd_order >= 12 && stream_ppmd_mem_mb >= 64);
        if (alloc_history && exp_n > 0) history.reserve((size_t)exp_n);

#ifdef ENABLE_STREAM_PPMD
        if (has_ppmd) {
            PPMD::mmap_to_disk = (stream_ppmd_use_disk != 0);
            ppmd_vocab.assign(256, true);
            ppmd_live.reset(new PPMD::PPMD(stream_ppmd_order, stream_ppmd_mem_mb, ppmd_byte_ctx, ppmd_vocab));
            if (has_ppmd_loc) {
                bool prev_disk = PPMD::mmap_to_disk;
                PPMD::mmap_to_disk = false;  // Fast local 16 MB PPMd O5 stays 100% in RAM, clean MRM_RESTART!
                ppmd_local.reset(new PPMD::PPMD(5, 16, ppmd_loc_ctx, ppmd_vocab, /*cut_off=*/0));
                PPMD::mmap_to_disk = prev_disk;
            }
        }
#else
        (void)stream_ppmd_use_disk;
#endif

        sm.init(*sa5, *lut);
        stat_o1.init(256u * 256u);
        stat_o2.init(65536u * 256u);
        stat_o1_cls.init(2048u * 256u);
        stat_o0_zone.init(32u * 256u);

        // 8-way SIMD associative (128B buckets = tag[8] + 8x15B) for the 32 highest-value models!
        const uint32_t BLK_A8  = (1u << (table_bits - 7)) - 1u;  // Same RAM as direct 1<<tb, 8-way SIMD!
        const size_t   SZ_A8   = (size_t)(BLK_A8 + 1u) << 7;
        const uint32_t BLK_MED = (1u << (table_bits - 5)) - 1u;
        const uint32_t BLK_SML = (1u << (table_bits - 6)) - 1u;
        const size_t   SZ_MED  = (size_t)(BLK_MED + 1u) << 4;
        const size_t   SZ_SML  = (size_t)(BLK_SML + 1u) << 4;

        for (int j = 0; j < N_NC; ++j) {
            bool use_a8 = (j <= 7 || (j >= 9 && j <= 24) || j == 30 || j == 31 || j == 32 ||
                           (j >= 52 && j <= 55) || j == 66 || j == 68 || j == 71);
            nc_is_assoc8[j] = use_a8;
            if (use_a8) {
                nc_blk_mask[j] = BLK_A8;
                nc_tab[j].assign(SZ_A8, 0);
            } else if (j < 66) {
                nc_blk_mask[j] = BLK_MED;
                nc_tab[j].assign(SZ_MED, 0);
            } else {
                nc_blk_mask[j] = BLK_SML;
                nc_tab[j].assign(SZ_SML, 0);
            }
        }

        int icm_bits = std::max(14, table_bits - 3);
        for (int c = 0; c < N_ICM; ++c) {
            icm[c].init(icm_bits, *lut);
        }

        int ind_hbits = std::max(14, table_bits - 3);
        int ind_sbits = std::max(16, table_bits - 2);
        for (int c = 0; c < N_IND; ++c) {
            ind[c].init(ind_hbits, ind_sbits, *sa5, *lut);
        }

        last_byte_after.assign(M_LASTB + 1, 0);
        last_byte_after2.assign(M_LASTB + 1, 0);

        int mbits = std::min(table_bits, 24);
        mat[0].init(mbits, 4, *lut);
        mat[1].init(mbits, 6, *lut);
        mat[2].init(mbits, 8, *lut);
        mat[3].init(mbits, 11, *lut);
        mat[4].init(mbits, 15, *lut);
        mat[5].init(mbits - 1, 4, *lut);

        adepth.init(has_lm_mode, has_ppmd);

        static const int kRows[M0] = {
            256, 2048, 512, 256, 512, 512, 512, 1024,
            256, 256,  256, 256, 2048, 256, 256, 8,
            512, 256,  512, 256, 256,  256, 1024, 256
        };
        int total_l0_rows = 0;
        for (int m = 0; m < M0; ++m) { row_off[m] = total_l0_rows; total_l0_rows += kRows[m]; }
        W0.assign((size_t)total_l0_rows * N_LANES, 0.0f);
        W0_cnt.assign((size_t)total_l0_rows, 0);
        for (int c = 0; c <= 2048; ++c) {
            row_lr_lut[c] = 1.65f / std::sqrt(1.0f + (float)c * (1.0f / 48.0f));
        }

        for (int r = 0; r < total_l0_rows; ++r) {
            float* wr = &W0[(size_t)r * N_LANES];
            if (has_lm_mode) {
                wr[0] = 0.72f; wr[1] = has_ppmd ? 0.16f : 0.0f; wr[10] = 0.08f; wr[21] = 0.04f; wr[128] = 0.04f;
                if (has_ppmd_loc) wr[127] = 0.04f;
            } else if (has_ppmd) {
                wr[1] = 0.58f; wr[10] = 0.11f; wr[21] = 0.05f; wr[128] = 0.07f; wr[23] = 0.04f; wr[64] = 0.04f;
                if (has_ppmd_loc) wr[127] = 0.12f;
            } else {
                wr[4] = 0.12f; wr[10] = 0.20f; wr[21] = 0.12f; wr[128] = 0.16f; wr[23] = 0.10f;
                wr[64] = 0.08f; wr[66] = 0.08f; wr[12] = 0.10f;
            }
        }

        std::memset(W1_base, 0, sizeof(W1_base));
        for (int j = 0; j < 32; ++j) G1_base[j] = 1.0f;
        for (int m = 0; m < M0; ++m) W1_base[m] = 1.0f / (float)M0;

        static const int kL1Rows[N_L1_CTX] = {128, 512, 256, 256, 128};
        for (int k = 0; k < N_L1_CTX; ++k) {
            W1_ctx[k].assign((size_t)kL1Rows[k] * 32, 0.0f);
        }

        // High-Res 33-Bin Probability-Space APM Network + Shelwien 2-Stage SSE!
        apm0.init(32768, *lut);  // (rec_bucket[3b] | surp_bin[2b] | v15_zone[2b] | node[8b])
        apm1.init(65536, *lut);  // exact (prev1[8b] | node[8b])
        apm2.init(65536, *lut);  // exact (prev2[8b] | node[8b])
        apm3.init(65536, *lut);  // O2 hash (prev1, prev2) | node[8b]
        apm4.init(32768, *lut);  // (mb_now[2b] | pp_cbin[2b] | prev_cls1[3b] | node[8b])
        sh_sse.init(&s_sh_lut);
        for (int k = 0; k < 8; ++k) {
            w_end[k][0] = 0.05f;
            w_end[k][1] = 0.45f;
            w_end[k][2] = 0.50f;
        }

        wt.reset();
        if (const char* ev = std::getenv("B12V5_DICT_SPLIT")) {
            if (std::atoi(ev) == 1) {
                wt.p2_start = 0xC0;
                wt.p3_start = 0xFE;
            }
        }
        wrec.init();
        std::memset(prev_line, 0, sizeof(prev_line));
        std::memset(cur_line, 0, sizeof(cur_line));

        for (int j = 0; j < 256; ++j) {
            ppmd_p[j] = 1.0f / 256.0f;
            ppmd_loc_p[j] = 1.0f / 256.0f;
        }
        build_bit_tree(ppmd_p, ppmd_tree);
        build_bit_tree(ppmd_loc_p, ppmd_loc_tree);
        live_ppmd_pmax = 1.0f / 256.0f;
        live_ppmd_top1 = 0;
        return true;
    }

    int draft_k(int k, uint8_t* out_bytes, float* out_conf) const {
        if (k <= 0 || !out_bytes) return 0;
#ifdef ENABLE_STREAM_PPMD
        if (ppmd_live) return ppmd_live->PeekDraftK(k, out_bytes, out_conf);
#endif
        out_bytes[0] = (uint8_t)live_ppmd_top1;
        if (out_conf) out_conf[0] = live_ppmd_pmax;
        return 1;
    }

    uint8_t step_byte(
        const uint8_t* data,
        uint8_t enc_byte,
        const uint16_t* lm_row_u16,
        const uint8_t* ppmd_logp_row,
        const uint16_t* fw_row_u16,
        float* out_trace_feats = nullptr,
        uint8_t* out_trace_targets = nullptr,
        uint8_t* out_trace_skipped = nullptr,
        float* out_byte_bits = nullptr
    ) {
        static const float kLr0[M0] = {
            0.0044f, 0.0038f, 0.0044f, 0.0046f, 0.0040f, 0.0040f, 0.0040f, 0.0035f,
            0.0046f, 0.0044f, 0.0046f, 0.0046f, 0.0038f, 0.0044f, 0.0046f, 0.0018f,
            0.0042f, 0.0044f, 0.0042f, 0.0044f, 0.0044f, 0.0042f, 0.0038f, 0.0044f
        };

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
                float lv = (float)lm_row_u16[j] + 0.02f;
                lm_p[j] = lv; lsum += lv;
                if (lv > lmax) { lmax = lv; lm_top1 = j; }
            }
            float inv_ls = 1.0f / lsum;
            lmax *= inv_ls;
            for (int j = 0; j < 256; ++j) {
                float pj = lm_p[j] * inv_ls;
                lm_p[j] = pj;
                if (pj > 1e-7f) lent += pj * lut->neg_log2(pj);
            }
            build_bit_tree(lm_p, lm_tree);
        }
        float pmax = 0.0f;
        if (ppmd_logp_row != nullptr) {
            float psum = 0.0f;
            for (int j = 0; j < 256; ++j) {
                float pv = lut->exp_u8[ppmd_logp_row[j]];
                ppmd_p[j] = pv; psum += pv;
                if (pv > pmax) { pmax = pv; live_ppmd_top1 = j; }
            }
            float inv_ps = 1.0f / psum;
            pmax *= inv_ps;
            for (int j = 0; j < 256; ++j) ppmd_p[j] *= inv_ps;
            build_bit_tree(ppmd_p, ppmd_tree);
        } else if (has_ppmd) {
            pmax = live_ppmd_pmax;
        }
        if (step_has_fw) {
            float fsum = 0.0f;
            for (int j = 0; j < 256; ++j) {
                float fv = (float)fw_row_u16[j] + 0.02f;
                fw_p[j] = fv; fsum += fv;
            }
            float inv_fs = 1.0f / fsum;
            for (int j = 0; j < 256; ++j) fw_p[j] *= inv_fs;
            build_bit_tree(fw_p, fw_tree);
        }

        int longest_m = 0;
        uint8_t longest_m_byte = 0;
        for (int m = 0; m < N_MAT; ++m) {
            mat[m].begin_byte(data, i);
            if (mat[m].bit_alive && mat[m].len > longest_m) {
                longest_m = mat[m].len;
                longest_m_byte = mat[m].pred_byte;
            }
        }
        if (longest_m >= 4) match_hits++;
        if (gram.active) gram_active_cnt++;

        // Hoist base context hashes ONCE per byte
        const uint64_t h_o1   = splitmix64((uint64_t)prev1 | 0x010000ULL);
        const uint64_t h_o2   = splitmix64(((uint64_t)prev1 << 8) | prev2);
        const uint64_t h_o3   = hash_mix(h_o2, prev3);
        const uint64_t h_o4   = hash_mix(h_o3, prev4);
        const uint64_t h_o5   = hash_mix(h_o4, prev5);
        const uint64_t h_o6   = hash_mix(h_o5, prev6);
        const uint64_t h_o7   = hash_mix(h_o6, prev7);
        const uint64_t h_o8   = hash_mix(h_o7, prev8);
        const uint64_t h_o9   = hash_mix(h_o8, prev9);
        const uint64_t h_o10  = hash_mix(h_o9, prev10);
        const uint64_t h_o11  = hash_mix(h_o10, prev11);
        const uint64_t h_o12  = hash_mix(h_o11, prev12);
        uint64_t h_o14 = h_o12;
        if (i >= 14) h_o14 = hash_mix(h_o12, ((uint64_t)data[i - 13] << 8) | data[i - 14]);
        uint64_t h_o16 = h_o14;
        if (i >= 16) h_o16 = hash_mix(h_o14, ((uint64_t)data[i - 15] << 8) | data[i - 16]);
        uint64_t h_o18 = h_o16;
        if (i >= 18) h_o18 = hash_mix(h_o16, ((uint64_t)data[i - 17] << 8) | data[i - 18]);
        uint64_t h_o20 = h_o18;
        if (i >= 20) h_o20 = hash_mix(h_o18, ((uint64_t)data[i - 19] << 8) | data[i - 20]);
        uint64_t h_o24 = h_o20;
        if (i >= 24) {
            uint64_t w4 = ((uint64_t)data[i - 21] << 24) | ((uint64_t)data[i - 22] << 16) |
                          ((uint64_t)data[i - 23] << 8) | data[i - 24];
            h_o24 = hash_mix(h_o20, w4);
        }

        const uint64_t h_sp13 = splitmix64(((uint64_t)prev1 << 8) | prev3 | 0x130000ULL);
        const uint64_t h_sp24 = splitmix64(((uint64_t)prev2 << 8) | prev4 | 0x240000ULL);
        const uint64_t h_sp14 = splitmix64(((uint64_t)prev1 << 8) | prev4 | 0x140000ULL);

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
        const uint32_t wlen_bin = (wt.cur_wlen < 2) ? 0u : ((wt.cur_wlen < 5) ? 1u : ((wt.cur_wlen < 9) ? 2u : 3u));
        const uint32_t dsp_bin = (wt.dist_sp < 2) ? 0u : ((wt.dist_sp < 5) ? 1u : ((wt.dist_sp < 10) ? 2u : 3u));
        const uint32_t dnl_bin = (dist_nl < 4) ? 0u : ((dist_nl < 16) ? 1u : ((dist_nl < 48) ? 2u : 3u));
        const int v15_zone = (prev1 < 0x20) ? 0 : ((prev1 < 0x80) ? 1 : ((prev1 < wt.p2_start) ? 2 : 3));
        const int m_bin = (longest_m >= 12) ? 3 : ((longest_m >= 7) ? 2 : ((longest_m >= 4) ? 1 : 0));
        const int rec_b = (int)(wrec.rec_bucket & 7u);
        const int surp_bin = (surp_ema < 1.5f) ? 0 : ((surp_ema < 3.0f) ? 1 : ((surp_ema < 5.0f) ? 2 : 3));

        const uint8_t pl0 = prev_line[col_pos & 255];
        const uint8_t plm = prev_line[(col_pos > 0 ? col_pos - 1 : 0) & 255];
        const uint8_t plp = prev_line[(col_pos + 1) & 255];
        const uint8_t pl2 = prev_line[(col_pos + 2) & 255];

        const int rlen_eff = (rec.rconf >= 3 && rec.rlen >= 4) ? rec.rlen : 1;
        const uint8_t rec_b1 = (rlen_eff > 1 && i >= rlen_eff) ? data[i - rlen_eff] : 0;
        const uint8_t rec_bm = (rlen_eff > 1 && i >= rlen_eff + 1) ? data[i - rlen_eff - 1] : 0;
        const uint8_t rec_b2 = (rlen_eff > 1 && i >= 2 * rlen_eff) ? data[i - 2 * rlen_eff] : 0;
        const uint32_t rec_col = (rlen_eff > 1) ? (uint32_t)(i % rlen_eff) : 0u;

        auto to_lo = [](uint8_t c) -> uint8_t { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; };
        const uint64_t h_o3_lo = splitmix64(((uint64_t)to_lo(prev1) << 16) | ((uint64_t)to_lo(prev2) << 8) | to_lo(prev3) | 0x71000000ULL);
        const uint64_t h_o5_lo = hash_mix(h_o3_lo, ((uint64_t)to_lo(prev4) << 8) | to_lo(prev5));

        const uint64_t h_w0w1 = hash_mix(wt.wh[0], wt.wh[1]);
        const uint64_t h_w1w2 = hash_mix(wt.wh[1], wt.wh[2]);
        const uint64_t h_th = gram.title_hash;

        const uint64_t h_icm[N_ICM] = {
            h_o1, h_o2, h_o3, h_o4, h_o5, h_o6,
            h_sp13, h_sp24, h_sp14,
            wt.wh[0], wt.wh[1], h_w0w1, h_w1w2,
            hash_mix(h_th, (uint64_t)prev1),
            splitmix64(((uint64_t)rec_b1 << 16) | ((uint64_t)rec_bm << 8) | prev1 | 0x91000000ULL),
            splitmix64(((uint64_t)pl0 << 16) | ((uint64_t)(col_pos & 255) << 8) | prev1 | 0x92000000ULL)
        };
        for (int c = 0; c < N_ICM; ++c) icm[c].prefetch(h_icm[c]);

        const uint64_t h_ind[N_IND] = {
            h_o2, h_o3, h_o4, h_o5,
            wt.wh[0], wt.wh[1], h_w0w1, hash_mix(h_th, (uint64_t)prev1)
        };
        for (int c = 0; c < N_IND; ++c) ind[c].prefetch(h_ind[c]);

        uint64_t h_nc[N_NC];
        h_nc[0]  = wt.wh[0];
        h_nc[1]  = h_w0w1;
        h_nc[2]  = wt.wh[1];
        h_nc[3]  = h_w1w2;
        h_nc[4]  = hash_mix(wt.wh[1], wt.wh[3]);
        h_nc[5]  = hash_mix(wt.wh[2], wt.wh[3]);
        h_nc[6]  = hash_mix(h_w1w2, wt.wh[3]);
        h_nc[7]  = hash_mix(h_w1w2, wt.wh[4]);
        h_nc[8]  = splitmix64(((uint64_t)wlen_bin << 12) | ((uint64_t)prev_cls1 << 8) | prev1);
        h_nc[9]  = h_o2;  h_nc[10] = h_o3;  h_nc[11] = h_o4;
        h_nc[12] = h_sp13; h_nc[13] = h_sp24; h_nc[14] = h_dind;
        h_nc[15] = h_br;  h_nc[16] = h_col; h_nc[17] = h_run;
        h_nc[18] = h_o6;  h_nc[19] = h_o5;  h_nc[20] = h_o8;
        h_nc[21] = h_o7;  h_nc[22] = h_o10; h_nc[23] = h_o12;
        h_nc[24] = h_sp14;
        h_nc[25] = splitmix64(((uint64_t)prev1 << 8) | prev5 | 0x150000ULL);
        h_nc[26] = splitmix64(((uint64_t)prev2 << 8) | prev3 | 0x230000ULL);
        h_nc[27] = splitmix64(((uint64_t)prev3 << 8) | prev4 | 0x340000ULL);
        h_nc[28] = splitmix64(((uint64_t)prev1 << 16) | ((uint64_t)prev2 << 8) | prev4 | 0x124000000ULL);
        h_nc[29] = splitmix64(((uint64_t)prev1 << 16) | ((uint64_t)prev3 << 8) | prev5 | 0x135000000ULL);
        h_nc[30] = wt.wh_lo[0];
        h_nc[31] = hash_mix(wt.wh_lo[0], wt.wh_lo[1]);
        h_nc[32] = hash_mix(wt.wh[0], prev1);
        h_nc[33] = hash_mix(wt.wh[1], prev1);
        h_nc[34] = hash_mix(wt.wh[0], (uint64_t)wt.cur_wlen);
        h_nc[35] = hash_mix(wt.wh[1], (uint64_t)wt.w0_first2);
        h_nc[36] = hash_mix(wt.wh[0], (uint64_t)wt.w1_last2);
        h_nc[37] = hash_mix(wt.wh[0], wt.wh[2]);
        h_nc[38] = hash_mix(wt.wh[0], wt.wh[3]);
        h_nc[39] = hash_mix(wt.w_sent0, wt.wh[0]);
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
        h_nc[50] = hash_mix(wt.wh[0], ((uint64_t)br.top_type() << 8) | br.depth_bin());
        h_nc[51] = splitmix64(((uint64_t)prev1 << 8) | ((uint64_t)prev_cls2 << 3) | (uint64_t)prev_cls3 | 0xF5000000ULL);

        h_nc[52] = h_o9;  h_nc[53] = h_o11; h_nc[54] = h_o14; h_nc[55] = h_o16; h_nc[56] = h_o20;
        h_nc[57] = splitmix64(((uint64_t)prev1 << 16) | ((uint64_t)prev2 << 8) | prev5 | 0x125000000ULL);
        h_nc[58] = splitmix64(((uint64_t)prev1 << 16) | ((uint64_t)prev3 << 8) | prev4 | 0x134000000ULL);
        h_nc[59] = splitmix64(((uint64_t)prev2 << 16) | ((uint64_t)prev3 << 8) | prev5 | 0x235000000ULL);
        h_nc[60] = hash_mix(h_o3, prev5);
        h_nc[61] = hash_mix(h_nc[28], prev6);
        h_nc[62] = splitmix64(((uint64_t)prev2 << 16) | ((uint64_t)prev4 << 8) | prev6 | 0x246000000ULL);
        h_nc[63] = splitmix64(((uint64_t)prev1 << 8) | prev6 | 0x160000ULL);
        h_nc[64] = splitmix64(((uint64_t)prev1 << 8) | prev7 | 0x170000ULL);
        h_nc[65] = splitmix64(((uint64_t)prev1 << 8) | prev8 | 0x180000ULL);
        h_nc[66] = hash_mix(h_th, (uint64_t)prev1);
        h_nc[67] = hash_mix(h_th, h_o2);
        h_nc[68] = hash_mix(h_th, wt.wh[0]);
        h_nc[69] = hash_mix(h_th, wt.wh[1]);
        h_nc[70] = hash_mix(h_th, ((uint64_t)prev_cls1 << 8) | (uint64_t)prev1);
        h_nc[71] = splitmix64(((uint64_t)rec_b1 << 16) | ((uint64_t)prev1 << 8) | (uint64_t)(rlen_eff & 255) | 0xB1000000ULL);
        h_nc[72] = splitmix64(((uint64_t)rec_b1 << 16) | ((uint64_t)rec_bm << 8) | prev1 | 0xB2000000ULL);
        h_nc[73] = splitmix64(((uint64_t)rec_b1 << 16) | ((uint64_t)rec_b2 << 8) | prev1 | 0xB3000000ULL);
        h_nc[74] = splitmix64(((uint64_t)(rec_col & 255) << 16) | ((uint64_t)rec_b1 << 8) | prev1 | 0xB4000000ULL);
        h_nc[75] = splitmix64(((uint64_t)plp << 16) | ((uint64_t)pl0 << 8) | prev1 | 0xB5000000ULL);
        h_nc[76] = hash_mix(h_w0w1, wt.wh[2]);
        h_nc[77] = hash_mix(h_nc[6], wt.wh[4]);
        h_nc[78] = hash_mix(wt.wh[1], wt.wh[4]);
        h_nc[79] = hash_mix(wt.wh[2], wt.wh[4]);
        h_nc[80] = splitmix64(((uint64_t)wt.w0_first2 << 16) | (uint64_t)wt.w1_first2 | 0xE100000000ULL);
        h_nc[81] = splitmix64(((uint64_t)wt.w0_last2 << 16) | (uint64_t)wt.w1_last2 | 0xE200000000ULL);
        h_nc[82] = hash_mix(wt.w_sent0, wt.wh[1]);
        h_nc[83] = hash_mix(wt.w_sent0, (uint64_t)prev1);
        h_nc[84] = hash_mix(wt.wh[0], (uint64_t)dsp_bin);
        h_nc[85] = hash_mix(wt.wh[1], (uint64_t)wt.cur_wlen);
        h_nc[86] = hash_mix(wt.wh[0], ((uint64_t)prev_cls1 << 4) | (uint64_t)prev_cls2);
        h_nc[87] = hash_mix(wt.wh_lo[0], wt.wh[2]);
        h_nc[88] = splitmix64(((uint64_t)br.top_type() << 20) | ((uint64_t)br.depth_bin() << 16) | ((uint64_t)prev1 << 8) | prev2);
        h_nc[89] = hash_mix(wt.wh[1], ((uint64_t)br.top_type() << 4) | br.depth_bin());
        h_nc[90] = splitmix64(((uint64_t)br.top_type() << 16) | ((uint64_t)prev_nl_byte << 8) | prev1 | 0xC1000000ULL);
        h_nc[91] = splitmix64(((uint64_t)run_bin << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xC2000000ULL);
        h_nc[92] = splitmix64(((uint64_t)v15_zone << 24) | ((uint64_t)prev1 << 16) | ((uint64_t)prev2 << 8) | prev3);
        h_nc[93] = splitmix64(((uint64_t)dnl_bin << 16) | ((uint64_t)prev_nl_byte << 8) | prev1 | 0xC3000000ULL);
        h_nc[94] = splitmix64(((uint64_t)last_hi_byte << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xC5000000ULL);
        h_nc[95] = splitmix64(((uint64_t)last_dig_byte << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xC6000000ULL);
        h_nc[96] = splitmix64(((uint64_t)m_bin << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xC7000000ULL);
        h_nc[97] = splitmix64(((uint64_t)longest_m_byte << 16) | ((uint64_t)prev1 << 8) | (uint64_t)m_bin | 0xC8000000ULL);
        h_nc[98] = hash_mix(h_o3_lo, (uint64_t)prev1);

        // 10 Brand-New Orthogonal Wikipedia/V21 Contexts (nc_tab[99..108] -> lanes 150..159!)
        h_nc[99]  = h_o18;
        h_nc[100] = h_o24;
        h_nc[101] = hash_mix(h_th, h_o3);
        h_nc[102] = hash_mix(wt.wh[0], wt.wh[1] ^ wt.wh[2] ^ wt.wh[3]);
        h_nc[103] = splitmix64(((uint64_t)vowel_mask16 << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xD100000000ULL);
        h_nc[104] = splitmix64(((uint64_t)cap_mask8 << 16) | ((uint64_t)prev1 << 8) | prev2 | 0xD200000000ULL);
        h_nc[105] = hash_mix(wt.wh_lo[1], (uint64_t)prev1);
        h_nc[106] = splitmix64(((uint64_t)longest_m_byte << 16) | ((uint64_t)prev2 << 8) | prev1 | 0xD300000000ULL);
        h_nc[107] = splitmix64(((uint64_t)pl0 << 24) | ((uint64_t)plp << 16) | ((uint64_t)pl2 << 8) | prev1 | 0xD400000000ULL);
        h_nc[108] = hash_mix(h_o5_lo, (uint64_t)prev1);

        // Prefetch high-nibble blocks (8-way SIMD 128B on top 32 models!)
        uint8_t* blk_ptr[N_NC];
        uint8_t tag_nc[N_NC];
        uint8_t s_nc[N_NC];
        for (int j = 0; j < N_NC; ++j) {
            uint8_t tag = (uint8_t)((h_nc[j] >> 32) & 0xFFu);
            tag_nc[j] = (tag == 0) ? 1 : tag;
            if (nc_is_assoc8[j]) {
                uint32_t b0 = (uint32_t)(h_nc[j] & (uint64_t)nc_blk_mask[j]) << 7;
                blk_ptr[j] = nc_tab[j].data() + b0;
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(blk_ptr[j], 1, 1);
                __builtin_prefetch(blk_ptr[j] + 64, 1, 1);
#endif
            } else {
                uint32_t b0 = (uint32_t)(h_nc[j] & (uint64_t)nc_blk_mask[j]) << 4;
                blk_ptr[j] = nc_tab[j].data() + b0;
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(blk_ptr[j], 1, 1);
#endif
            }
        }
        // Also prefetch dense StationaryMap O2 row!
        const size_t o2_base = (((size_t)prev2 << 8) | (size_t)prev1) << 8;
        const size_t o1_base = (size_t)prev1 << 8;
        const size_t o1c_base = (((size_t)prev_cls2 << 8) | (size_t)prev1) << 8;
        const size_t o0z_base = (((size_t)v15_zone << 3) | (size_t)prev_cls1) << 8;
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&stat_o2.data[o2_base], 1, 1);
#endif

        for (int c = 0; c < N_ICM; ++c) icm[c].begin_byte();
        for (int c = 0; c < N_IND; ++c) ind[c].begin_byte(prev1);
        for (int j = 0; j < N_NC; ++j) {
            if (nc_is_assoc8[j]) {
                blk_ptr[j] = lookup_assoc8_nc15(blk_ptr[j], tag_nc[j]);
            } else {
                uint8_t* ptr = blk_ptr[j];
                if (__builtin_expect(ptr[0] != tag_nc[j], 0)) reset_nc_block16(ptr, tag_nc[j]);
                blk_ptr[j] = ptr + 1;  // Unified: points directly to st[0..14]!
            }
        }

        const int p1_c4 = prev_cls1 >> 1;
        const int lm_cbin = (lmax > 0.90f) ? 3 : ((lmax > 0.65f) ? 2 : ((lmax > 0.30f) ? 1 : 0));
        const int pp_cbin = (pmax > 0.85f) ? 3 : ((pmax > 0.55f) ? 2 : ((pmax > 0.25f) ? 1 : 0));
        const int lent_bin = (lent < 1.2f) ? 0 : ((lent < 2.8f) ? 1 : ((lent < 4.5f) ? 2 : 3));
        const int lm_t1_c = byte_class8((uint8_t)lm_top1) >> 1;
        const int pnl_c = byte_class8(prev_nl_byte) >> 1;
        const int th_bin = (int)(h_th & 63ULL);
        const int rec_act = (rlen_eff > 1) ? 1 : 0;

        int node = 1;
        int sub_node = 1;
        uint8_t decoded_b = 0;
        float byte_sse_bits = 0.0f;

        for (int k = 0; k < 8; ++k) {
            const int nb = (k >= 4) ? 1 : 0;
            if (k == 4) {
                uint64_t hi_nib = (uint64_t)(node & 15) + 0xA5A5A5A5ULL;
                for (int j = 0; j < N_NC; ++j) {
                    uint64_t hl = hash_mix(h_nc[j], hi_nib);
                    uint8_t tag = (uint8_t)((hl >> 32) & 0xFFu);
                    tag_nc[j] = (tag == 0) ? 1 : tag;
                    if (nc_is_assoc8[j]) {
                        uint32_t b0 = (uint32_t)(hl & (uint64_t)nc_blk_mask[j]) << 7;
                        blk_ptr[j] = nc_tab[j].data() + b0;
#if defined(__GNUC__) || defined(__clang__)
                        __builtin_prefetch(blk_ptr[j], 1, 1);
                        __builtin_prefetch(blk_ptr[j] + 64, 1, 1);
#endif
                    } else {
                        uint32_t b0 = (uint32_t)(hl & (uint64_t)nc_blk_mask[j]) << 4;
                        blk_ptr[j] = nc_tab[j].data() + b0;
#if defined(__GNUC__) || defined(__clang__)
                        __builtin_prefetch(blk_ptr[j], 1, 1);
#endif
                    }
                }
                for (int c = 0; c < N_IND; ++c) ind[c].switch_low_nibble(node);
                for (int j = 0; j < N_NC; ++j) {
                    if (nc_is_assoc8[j]) {
                        blk_ptr[j] = lookup_assoc8_nc15(blk_ptr[j], tag_nc[j]);
                    } else {
                        uint8_t* ptr = blk_ptr[j];
                        if (__builtin_expect(ptr[0] != tag_nc[j], 0)) reset_nc_block16(ptr, tag_nc[j]);
                        blk_ptr[j] = ptr + 1;
                    }
                }
                sub_node = 1;
            }

            total_bits_cnt++;
            alignas(32) float x[N_LANES];
            const int sn0 = sub_node - 1;
            for (int j = 0; j < N_NC; ++j) s_nc[j] = blk_ptr[j][sn0];

            const size_t i_o1  = o1_base  | (size_t)node;
            const size_t i_o2  = o2_base  | (size_t)node;
            const size_t i_o1c = o1c_base | (size_t)node;
            const size_t i_o0z = o0z_base | (size_t)node;
            const float p_so1  = stat_o1.predict_p(i_o1);
            const float p_so2  = stat_o2.predict_p(i_o2);
            const float p_so1c = stat_o1_cls.predict_p(i_o1c);
            const float p_so0z = stat_o0_zone.predict_p(i_o0z);

            float p_lm = 0.5f;
            if (step_has_lm) {
                p_lm = clampf(lm_tree[2 * node + 1] / std::max(lm_tree[node], 1e-12f), 3e-8f, 1.0f - 3e-8f);
                x[0] = lut->stretch(p_lm);
            } else {
                x[0] = 0.0f;
            }
            float p_pp = 0.5f;
            if (has_ppmd || ppmd_logp_row != nullptr) {
                p_pp = clampf(ppmd_tree[2 * node + 1] / std::max(ppmd_tree[node], 1e-12f), 1e-6f, 1.0f - 1e-6f);
                x[1] = lut->stretch(p_pp);
            } else {
                x[1] = 0.0f;
            }
            x[2] = x[0] - x[1];
            x[3] = step_has_lm ? (x[0] * lmax) : (4.0f * (p_so2 - 0.5f));
            if (step_has_fw) {
                float p_fw = clampf(fw_tree[2 * node + 1] / std::max(fw_tree[node], 1e-12f), 1e-6f, 1.0f - 1e-6f);
                x[4] = lut->stretch(p_fw);
            } else {
                x[4] = sm.predict_logit(18, nb, s_nc[18]);
            }
            x[5] = 1.0f;

            float best_mlog = 0.0f, second_mlog = 0.0f, short_mlog = 0.0f, long_mlog = 0.0f;
            int best_mlen_bit = 0, second_mlen = 0, short_mlen = 0, long_mlen = 0;
            for (int m = 0; m < 5; ++m) {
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
            float wm_log = mat[5].bit_logit(k);
            if (mat[5].bit_alive && mat[5].len > best_mlen_bit) {
                second_mlen = best_mlen_bit; second_mlog = best_mlog;
                best_mlen_bit = mat[5].len; best_mlog = wm_log;
            } else if (mat[5].bit_alive && mat[5].len > second_mlen) {
                second_mlen = mat[5].len; second_mlog = wm_log;
            }

            x[10] = best_mlog;
            x[11] = sm.predict_logit(0, nb, s_nc[0]);
            x[12] = sm.predict_logit(1, nb, s_nc[1]);
            x[13] = sm.predict_logit(2, nb, s_nc[2]);
            x[14] = sm.predict_logit(3, nb, s_nc[3]);
            x[21] = lut->stretch(p_so1);
            x[22] = sm.predict_logit(9,  nb, s_nc[9]);
            x[23] = sm.predict_logit(10, nb, s_nc[10]);
            x[24] = sm.predict_logit(11, nb, s_nc[11]);
            x[27] = sm.predict_logit(14, nb, s_nc[14]);
            x[29] = gram.predict_bit_logit(k, *lut);

            float icm_logits[N_ICM];
            for (int c = 0; c < N_ICM; ++c) icm_logits[c] = icm[c].predict_bit(k);
            float ind_logits[N_IND];
            for (int c = 0; c < N_IND; ++c) ind_logits[c] = ind[c].predict_bit(nb, sub_node);

            const bool skip_bit = adepth.evaluate(x, adaptive_tau, *lut);
            float p_l0_eval = adepth.p;
            float p_l1_eval = adepth.p;
            float p_s1_eval = adepth.p;
            float p_sh_eval = adepth.p;
            float p_final   = adepth.p;

            alignas(32) float xt[N_LANES];
            alignas(32) float z1_in[32];
            int c0[M0];
            int l1_r[N_L1_CTX] = {0, 0, 0, 0, 0};
            float z1_base = 0.0f;
            float z1_res[N_L1_CTX] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float z_end[3] = {0.0f, 0.0f, 0.0f};
            int a0_ctx = 0, a1_ctx = 0, a2_ctx = 0, a3_ctx = 0, a4_ctx = 0;
            int b0_a0 = 0, b0_a1 = 0, b0_a2 = 0, b0_a3 = 0, b0_a4 = 0;

            if (skip_bit) {
                skipped_bits_cnt++;
                if (out_trace_feats) {
                    float* tf = out_trace_feats + k * 32;
                    for (int m = 0; m < 20; ++m) tf[m] = adepth.z;
                    tf[20] = x[0]; tf[21] = x[1]; tf[22] = x[10]; tf[23] = x[29];
                    tf[24] = sm.predict_logit(15, nb, s_nc[15]);
                    tf[25] = (float)k * (1.0f / 7.0f); tf[26] = prev_bit_f;
                    tf[27] = prev_surprise; tf[28] = lmax; tf[29] = lent * 0.125f;
                    tf[30] = (float)best_mlen_bit * (1.0f / 16.0f);
                    tf[31] = (prev1 >= 0x80) ? 1.0f : 0.0f;
                    if (out_trace_skipped) out_trace_skipped[k] = 1;
                }
            } else {
                x[6]  = sm.predict_logit(19, nb, s_nc[19]);
                x[7]  = short_mlog;
                x[8]  = long_mlog;
                x[9]  = sm.predict_logit(20, nb, s_nc[20]);
                for (int j = 4; j < 8; ++j) x[11 + j] = sm.predict_logit(j, nb, s_nc[j]);
                x[19] = wm_log;
                x[20] = sm.predict_logit(8,  nb, s_nc[8]);
                x[25] = sm.predict_logit(12, nb, s_nc[12]);
                x[26] = sm.predict_logit(13, nb, s_nc[13]);
                x[28] = sm.predict_logit(15, nb, s_nc[15]);
                x[30] = sm.predict_logit(16, nb, s_nc[16]);
                x[31] = sm.predict_logit(17, nb, s_nc[17]);
                for (int j = 21; j < 52; ++j) x[11 + j] = sm.predict_logit(j, nb, s_nc[j]);
                x[63] = second_mlog;
                for (int c = 0; c < N_ICM; ++c) x[64 + c] = icm_logits[c];
                for (int j = 52; j < 99; ++j) x[28 + j] = sm.predict_logit(j, nb, s_nc[j]);
                // Lane 127: Fast-Adapting Local 16 MB PPMd O5 Expert!
                if (has_ppmd_loc) {
                    float p_loc = clampf(ppmd_loc_tree[2 * node + 1] / std::max(ppmd_loc_tree[node], 1e-12f), 1e-6f, 1.0f - 1e-6f);
                    x[127] = lut->stretch(p_loc);
                } else {
                    x[127] = x[1];
                }
                // Lanes 128..133: Exact Zero-Quantization StationaryMaps (logit + linear prob)!
                x[128] = lut->stretch(p_so2);
                x[129] = 4.0f * (p_so2 - 0.5f);
                x[130] = 4.0f * (p_so1 - 0.5f);
                x[131] = lut->stretch(p_so1c);
                x[132] = 4.0f * (p_so1c - 0.5f);
                x[133] = lut->stretch(p_so0z);
                // Lanes 134..159: Indirect4 + Analytical Count Priors + 10 New Contexts!
                for (int c = 0; c < N_IND; ++c) x[134 + c] = ind_logits[c];
                x[142] = sa5->prior_l[s_nc[10]];
                x[143] = sa5->prior_l[s_nc[11]];
                x[144] = sa5->prior_l[s_nc[19]];
                x[145] = sa5->prior_l[s_nc[18]];
                x[146] = sa5->prior_l[s_nc[0]];
                x[147] = sa5->prior_l[s_nc[2]];
                x[148] = sa5->prior_l[s_nc[1]];
                x[149] = sa5->prior_l[s_nc[3]];
                for (int j = 99; j < N_NC; ++j) x[51 + j] = sm.predict_logit(j, nb, s_nc[j]);

                precond.apply(x, xt);

                const int agree = ((x[0] >= 0.0f) == (x[1] >= 0.0f)) ? 1 : 0;
                const int icm_agree = ((x[65] >= 0.0f) == (x[1] >= 0.0f)) ? 1 : 0;
                const int dis_bin = (std::fabs(x[2]) > 3.0f) ? 3 : ((std::fabs(x[2]) > 1.5f) ? 2 : ((std::fabs(x[2]) > 0.5f) ? 1 : 0));
                const int ntop4 = (node < 16) ? node : (node >> (k - 3));
                const int mb_now = (best_mlen_bit >= 12) ? 3 : ((best_mlen_bit >= 7) ? 2 : ((best_mlen_bit >= 4) ? 1 : 0));

                c0[0]  = (k << 5) | (lm_cbin << 3) | prev_cls1;
                c0[1]  = ((int)prev1 << 3) | k;
                c0[2]  = ((ntop4 & 15) << 5) | (p1_c4 << 3) | (pp_cbin << 1) | agree;
                c0[3]  = (mb_now << 6) | (k << 3) | (agree << 2) | p1_c4;
                c0[4]  = (((int)br.top_type() << 6) | ((int)br.depth_bin() << 4) | (k << 1) | (best_mlen_bit > 0 ? 1 : 0)) & 511;
                c0[5]  = (((int)wlen_bin << 7) | (prev_cls1 << 4) | (k << 1) | agree) & 511;
                c0[6]  = ((int)col_bin << 7) | (pnl_c << 5) | (k << 2) | p1_c4;
                c0[7]  = (prev_cls1 << 7) | ((prev_cls2 & 3) << 5) | ((prev_cls3 & 3) << 3) | k;
                c0[8]  = (lm_t1_c << 6) | (lent_bin << 4) | (k << 1) | agree;
                c0[9]  = (pp_cbin << 6) | ((best_mlen_bit > 0 ? 1 : 0) << 5) | (k << 2) | p1_c4;
                c0[10] = (v15_zone << 6) | (k << 3) | prev_cls1;
                c0[11] = ((gram.active ? 1 : 0) << 7) | ((int)(br.top_type() & 3) << 5) | (k << 2) | p1_c4;
                c0[12] = ((int)prev2 << 3) | k;
                c0[13] = ((int)run_bin << 6) | (p1_c4 << 4) | (k << 1) | agree;
                c0[14] = (dis_bin << 6) | (mb_now << 4) | (k << 1) | (lm_cbin >> 1);
                c0[15] = k;
                c0[16] = (th_bin << 3) | k;
                c0[17] = (rec_act << 7) | (col_bin << 5) | (p1_c4 << 3) | k;
                c0[18] = ((int)(prev3 & 63) << 3) | k;
                c0[19] = (icm_agree << 7) | (pp_cbin << 5) | (mb_now << 3) | k;
                c0[20] = (rec_b << 5) | (v15_zone << 3) | k;  // WordRecency x Zone x bit!
                c0[21] = (wt.in_multibyte_payload() ? 128 : 0) | ((prev1 & 15) << 3) | k;
                c0[22] = ((ntop4 & 15) << 6) | (prev_cls1 << 3) | k;
                c0[23] = (lm_cbin << 6) | (pp_cbin << 4) | (mb_now << 2) | (k >> 1);

                std::memset(z1_in, 0, sizeof(z1_in));
                float l0_sum = 0.0f, best_l0_abs = -1.0f, best_l0_z = 0.0f;
                for (int m = 0; m < M0; ++m) {
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(&W0[(size_t)(row_off[m] + c0[m]) * N_LANES], 0, 1);
#endif
                }
                for (int m = 0; m < M0; ++m) {
                    const float* wm = &W0[(size_t)(row_off[m] + c0[m]) * N_LANES];
                    float zm = clampf(dot160(wm, xt), -12.0f, 12.0f);
                    z1_in[m] = zm;
                    l0_sum += zm;
                    if (std::fabs(zm) > best_l0_abs) { best_l0_abs = std::fabs(zm); best_l0_z = zm; }
                }
                p_l0_eval = lut->squash(l0_sum * (1.0f / (float)M0));

                z1_in[24] = x[0];
                z1_in[25] = x[1];
                z1_in[26] = x[10];
                z1_in[27] = 1.0f;
                z1_in[28] = x[127];  // Local PPMd O5
                z1_in[29] = x[128];  // StationaryMap O2
                z1_in[30] = step_has_fw ? x[4] : x[21];  // Direct Lane-4 neural skip (B15/B11) into L1!
                z1_in[31] = prev_err;

                // 6-Bank Strictly-Convex Multi-Context L1 Mixer!
                l1_r[0] = (lm_cbin << 5) | (v15_zone << 3) | ((mb_now > 0 ? 1 : 0) << 2) | (k >> 1);  // 128
                l1_r[1] = ((int)prev1 << 1) | nb;                                                     // 512
                l1_r[2] = ((ntop4 & 15) << 4) | (pp_cbin << 2) | (k >> 1);                            // 256
                l1_r[3] = (prev_cls1 << 5) | (prev_cls2 << 2) | (k >> 1);                             // 256
                l1_r[4] = (rec_b << 4) | (mb_now << 2) | (k >> 1);                                    // 128 (WordRecency!)

                z1_base = dot32(W1_base, z1_in);
                float z_l1 = z1_base;
                for (int c = 0; c < N_L1_CTX; ++c) {
                    z1_res[c] = dot32(&W1_ctx[c][(size_t)l1_r[c] * 32], z1_in);
                    z_l1 += 0.25f * z1_res[c];
                }

                const float s4[4] = {step_has_lm ? x[0] : x[127], x[1], x[10], best_l0_z};
                float s_bay = bayes.predict(s4, *lut);
                float z_bay = clampf(z_l1 + bayes.w_bay * s_bay, -15.5f, 15.5f);
                p_l1_eval = lut->squash(z_bay);

                // Branch A: High-Res 33-Bin Probability-Space APM Network (exact prev/node contexts!)
                a0_ctx = (rec_b << 12) | (surp_bin << 10) | (v15_zone << 8) | node;
                float p_a0 = apm0.predict(a0_ctx, z_bay, b0_a0);
                float p_u  = 0.22f * p_a0 + 0.78f * p_l1_eval;
                float z_u  = lut->stretch(clampf(p_u, 1e-6f, 1.0f - 1e-6f));

                a1_ctx = ((int)prev1 << 8) | node;
                float p_a1 = apm1.predict(a1_ctx, z_u, b0_a1);

                a2_ctx = ((int)prev2 << 8) | node;
                float p_a2 = apm2.predict(a2_ctx, z_bay, b0_a2);

                a3_ctx = ((((int)prev1 ^ ((int)prev2 * 13)) & 255) << 8) | node;
                float p_a3 = apm3.predict(a3_ctx, z_u, b0_a3);

                a4_ctx = (mb_now << 13) | (pp_cbin << 11) | (prev_cls1 << 8) | node;
                float p_a4 = apm4.predict(a4_ctx, z_bay, b0_a4);

                p_s1_eval = clampf(0.32f * p_u + 0.28f * p_a1 + 0.12f * p_a2 + 0.16f * p_a3 + 0.12f * p_a4, 1e-6f, 1.0f - 1e-6f);
                float z_apm = lut->stretch(p_s1_eval);

                // Branch B: Eugene Shelwien 2-Stage Probability-Space SSE cascaded ON TOP OF APM33!
                p_sh_eval = sh_sse.predict(p_s1_eval);
                float z_sh = lut->stretch(p_sh_eval);

                // Adaptive 3-Way Strictly-Convex End-Blender ([z_bay, z_apm, z_sh] per bit k!)
                z_end[0] = z_bay;
                z_end[1] = z_apm;
                z_end[2] = z_sh;
                float z_blend = clampf(w_end[k][0] * z_bay + w_end[k][1] * z_apm + w_end[k][2] * z_sh, -15.5f, 15.5f);
                p_final = lut->squash(z_blend);

                if (out_trace_feats) {
                    float* tf = out_trace_feats + k * 32;
                    for (int m = 0; m < 16; ++m) tf[m] = z1_in[m];
                    tf[16] = z_l1; tf[17] = z_bay; tf[18] = z_apm; tf[19] = z_blend;
                    tf[20] = x[0]; tf[21] = x[1]; tf[22] = x[10]; tf[23] = x[29]; tf[24] = x[127];
                    tf[25] = (float)k * (1.0f / 7.0f); tf[26] = prev_bit_f;
                    tf[27] = prev_surprise; tf[28] = lmax; tf[29] = lent * 0.125f;
                    tf[30] = (float)best_mlen_bit * (1.0f / 16.0f);
                    tf[31] = (prev1 >= 0x80) ? 1.0f : 0.0f;
                    if (out_trace_skipped) out_trace_skipped[k] = 0;
                }
            }

            int bit;
            if (is_decode) {
                bit = range_dec.decode_bit(p_final);
            } else {
                bit = (enc_byte >> (7 - k)) & 1;
                if (range_enc.active) range_enc.encode_bit(p_final, bit);
            }
            decoded_b = (uint8_t)((decoded_b << 1) | bit);
            if (out_trace_targets) out_trace_targets[k] = (uint8_t)bit;

            if (skip_bit) {
                // Keep Shelwien SSE's (M_j, M_pc, M_ffl) 100% in sync across skipped bits!
                sh_sse.advance_context_only(bit);
            } else {
                active_steps++;
                float decay = (active_steps < 6000000ULL) ? 1.0f :
                              ((active_steps < 30000000ULL) ? 0.65f :
                              ((active_steps < 120000000ULL) ? 0.35f : 0.22f));
                const float e_bay = p_l1_eval - (float)bit;
                const float lr1 = 0.0024f * decay;
                bayes.update(bit, e_bay, lr1);
                if (std::fabs(e_bay) > 0.004f) {
                    const float lr1_ada = 0.024f * decay;
                    update_w1_base_adagrad32(W1_base, G1_base, z1_in, e_bay, lr1_ada);
                    const float step_c = -lr1 * 0.25f * e_bay;
                    for (int c = 0; c < N_L1_CTX; ++c) {
                        axpy32_clamp(&W1_ctx[c][(size_t)l1_r[c] * 32], z1_in, step_c, 0.55f);
                    }
                }
                for (int m = 0; m < M0; ++m) {
                    int r_idx = row_off[m] + c0[m];
                    uint16_t rc = W0_cnt[r_idx];
                    if (rc < 2048) W0_cnt[r_idx] = (uint16_t)(rc + 1);
                    float e_local = lut->squash(z1_in[m]) - (float)bit;
                    float w_eff = clampf(W1_base[m], 0.04f, 1.5f);
                    float e_e2e = 0.45f * e_local + 0.55f * e_bay * (w_eff * (float)M0 * 0.45f);
                    float step = -kLr0[m] * row_lr_lut[rc] * e_e2e;
                    if (std::fabs(step) > 5e-5f) {
                        axpy160_clamp(&W0[(size_t)r_idx * N_LANES], xt, step, 4.0f);
                    }
                }
                // Update strictly-convex simplex end-blender (sum(w)==1.0 prevents logit over-sharpening!)
                const float e_fin = p_final - (float)bit;
                const float lr_end = 0.0012f * decay;
                float w_sum = 0.0f;
                for (int q = 0; q < 3; ++q) {
                    float zq = clampf(z_end[q], -4.0f, 4.0f);
                    w_end[k][q] = clampf(w_end[k][q] - lr_end * e_fin * zq, 0.0f, 1.0f);
                    w_sum += w_end[k][q];
                }
                if (w_sum > 1e-6f) {
                    float inv_s = 1.0f / w_sum;
                    w_end[k][0] *= inv_s; w_end[k][1] *= inv_s; w_end[k][2] *= inv_s;
                } else {
                    w_end[k][0] = 0.05f; w_end[k][1] = 0.45f; w_end[k][2] = 0.50f;
                }
                apm0.update(a0_ctx, b0_a0, bit, 5);
                apm1.update(a1_ctx, b0_a1, bit, 7);
                apm2.update(a2_ctx, b0_a2, bit, 7);
                apm3.update(a3_ctx, b0_a3, bit, 7);
                apm4.update(a4_ctx, b0_a4, bit, 7);
                sh_sse.update(bit);
            }

            float pt_lm = bit ? p_lm : (1.0f - p_lm);
            float pt_l0 = bit ? p_l0_eval : (1.0f - p_l0_eval);
            float pt_l1 = bit ? p_l1_eval : (1.0f - p_l1_eval);
            float pt_s1 = bit ? p_s1_eval : (1.0f - p_s1_eval);
            float pt_sh = bit ? p_sh_eval : (1.0f - p_sh_eval);
            float pt_fn = bit ? p_final   : (1.0f - p_final);
            lm_bits   += (double)lut->neg_log2(pt_lm);
            l0_bits   += (double)lut->neg_log2(pt_l0);
            l1_bits   += (double)lut->neg_log2(pt_l1);
            sse1_bits += (double)lut->neg_log2(pt_s1);
            sh_bits   += (double)lut->neg_log2(pt_sh);
            float b_fin = lut->neg_log2(pt_fn);
            sse2_bits += (double)b_fin;
            byte_sse_bits += b_fin;

            adepth.update(bit);
            for (int m = 0; m < N_MAT; ++m) mat[m].bit_update(k, bit, *lut);
            gram.perceive_bit(k, bit);
            for (int c = 0; c < N_ICM; ++c) icm[c].update_bit(k, bit, *lut);
            for (int c = 0; c < N_IND; ++c) ind[c].update_bit(nb, sub_node, bit, *sa5, *lut);

            stat_o1.update(i_o1, bit);
            stat_o2.update(i_o2, bit);
            stat_o1_cls.update(i_o1c, bit);
            stat_o0_zone.update(i_o0z, bit);

            for (int j = 0; j < N_NC; ++j) {
                uint8_t sj = s_nc[j];
                if (sj != 0) {
                    uint16_t c = sm.cnt[j][nb][sj];
                    sm.cnt[j][nb][sj] = (uint16_t)(c + (c < 512));
                    auto& e = sm.tab[j][nb][sj];
                    e.p = clampf(e.p + ((float)bit - e.p) * sm.rate_lut[c], 1e-4f, 1.0f - 1e-4f);
                    e.l = lut->stretch(e.p);
                }
                blk_ptr[j][sn0] = sa5->next[sj][bit];
            }

            node = (node << 1) | bit;
            sub_node = (sub_node << 1) | bit;
            prev_bit_f = (float)bit;
            prev_err = p_final - (float)bit;
            prev_surprise = clampf(b_fin * 0.125f, 0.0f, 1.5f);
        }

        surp_ema = 0.875f * surp_ema + 0.125f * byte_sse_bits;
        if (out_byte_bits) *out_byte_bits = byte_sse_bits;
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
        if (ppmd_local) {
            ppmd_loc_ctx = true_b;
            ppmd_local->Perceive(true_b);
            ppmd_local->ByteUpdate();
            const auto& prl = ppmd_local->BytePredict();
            for (int j = 0; j < 256; ++j) ppmd_loc_tree[256 + j] = prl[j];
            for (int j = 255; j >= 1; --j) ppmd_loc_tree[j] = ppmd_loc_tree[2 * j] + ppmd_loc_tree[2 * j + 1];
        }
#endif
        for (int c = 0; c < N_ICM; ++c) icm[c].end_byte(true_b);
        for (int c = 0; c < N_IND; ++c) ind[c].end_byte(true_b);
        last_byte_after[lb_idx] = true_b;
        last_byte_after2[lb2_idx] = true_b;

        mat[0].byte_update(data, i, true_b, h_o4);
        if (i >= 6) {
            mat[1].byte_update(data, i, true_b, h_o6);
            if (i >= 8) {
                mat[2].byte_update(data, i, true_b, h_o8);
                if (i >= 11) {
                    mat[3].byte_update(data, i, true_b, h_o11);
                    if (i >= 15) {
                        uint64_t h15 = hash_mix(h_o14, data[i - 15]);
                        mat[4].byte_update(data, i, true_b, h15);
                    }
                }
            }
        }
        mat[5].byte_update(data, i, true_b, h_w1w2);

        const bool in_mb = wt.in_multibyte_payload();
        br.update(true_b, in_mb);
        gram.byte_update(true_b, in_mb);
        wt.update(true_b);
        if (wt.cur_wlen > 0) {
            wrec.observe(wt.wh[0], (uint32_t)i);
        } else if (wt.just_dict_word) {
            wrec.observe(wt.wh[1], (uint32_t)i);
        } else {
            wrec.rec_bucket = 0u;
        }
        rec.update(i, true_b);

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
        if (true_b >= 0x80) last_hi_byte = true_b;
        if (true_b >= '0' && true_b <= '9') last_dig_byte = true_b;

        uint8_t lo_c = (true_b >= 'A' && true_b <= 'Z') ? (uint8_t)(true_b + 32) : true_b;
        int v_bit = (lo_c == 'a' || lo_c == 'e' || lo_c == 'i' || lo_c == 'o' || lo_c == 'u' || lo_c == 'y') ? 1 : 0;
        vowel_mask16 = (uint16_t)((vowel_mask16 << 1) | v_bit);
        int cap_bit = ((true_b >= 'A' && true_b <= 'Z') || true_b == 0x1E || true_b == 0x1F) ? 1 : 0;
        cap_mask8 = (uint8_t)((cap_mask8 << 1) | cap_bit);

        int cur_cls = byte_class8(true_b);
        if (cur_cls == prev_cls1) { if (run_len < 64) run_len++; }
        else { run_len = 1; }
        prev_cls6 = prev_cls5; prev_cls5 = prev_cls4; prev_cls4 = prev_cls3;
        prev_cls3 = prev_cls2; prev_cls2 = prev_cls1; prev_cls1 = cur_cls;

        i++;
        return true_b;
    }
};

}  // namespace b12v5
