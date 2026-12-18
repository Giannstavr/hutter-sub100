// ============================================================================
// SOLOMON-HYBRID v9.1 <-> B12v5.4 Zero-Overhead C++ Chunked Session Bridge
// ============================================================================
// Eliminates Python-per-byte ctypes overhead when streaming `v9.1` byte-native
// V=256 probabilities into `src/cpp/layer4/layer4_engine.cpp`'s B12v5.4
// (160-lane AVX2 + Dual PPMd O25/O5 + 5-Table APM33 + Shelwien 2-Stage SSE +
// Exact 64-bit Arithmetic Range Coder), while keeping RAM O(chunk_size)!
//
// Compile & link alongside `liblayer4_b12_b14_v5_ppmd.so`:
//   g++ -O3 -shared -fPIC -std=c++17 b12v5_v91_bridge.cpp -o libb12v5_v91_bridge.so
// ============================================================================

#include <cstdint>

extern "C" {

typedef int (*encode_byte_fn_t)(void*, uint8_t, const uint16_t*, const uint16_t*);
typedef int (*decode_byte_fn_t)(void*, const uint16_t*, const uint16_t*);

// Encode `n` contiguous bytes in C++ with zero Python loop overhead.
// `lm_u16` has shape `[n, 256]` (or nullptr for B12v5.4-only baseline).
// `fw_u16` has shape `[n, 256]` (optional fast-weight lane, or nullptr).
// `skip_first_lm`: if > 0, passes nullptr for index 0 (cold byte 0 with no prior LM input).
int64_t b12v5_encode_chunk_c(
    void* session_handle,
    encode_byte_fn_t encode_fn,
    const uint8_t* bytes,
    const uint16_t* lm_u16,
    const uint16_t* fw_u16,
    int64_t n,
    int skip_first_lm
) {
    if (!session_handle || !encode_fn || !bytes || n <= 0) return 0;
    for (int64_t i = 0; i < n; ++i) {
        const uint16_t* lrow = (lm_u16 && !(skip_first_lm && i == 0)) ? (lm_u16 + i * 256LL) : nullptr;
        const uint16_t* frow = fw_u16 ? (fw_u16 + i * 256LL) : nullptr;
        encode_fn(session_handle, bytes[i], lrow, frow);
    }
    return n;
}

// Decode `n` contiguous bytes in C++ using exact supplied `[n, 256]` LM probabilities
// (strictly causal: row `i` was produced from bytes `0..i-1` BEFORE decoding byte `i`).
int64_t b12v5_decode_chunk_c(
    void* session_handle,
    decode_byte_fn_t decode_fn,
    const uint16_t* lm_u16,
    const uint16_t* fw_u16,
    uint8_t* out_bytes,
    int64_t n,
    int skip_first_lm
) {
    if (!session_handle || !decode_fn || !out_bytes || n <= 0) return 0;
    for (int64_t i = 0; i < n; ++i) {
        const uint16_t* lrow = (lm_u16 && !(skip_first_lm && i == 0)) ? (lm_u16 + i * 256LL) : nullptr;
        const uint16_t* frow = fw_u16 ? (fw_u16 + i * 256LL) : nullptr;
        int b = decode_fn(session_handle, lrow, frow);
        if (b < 0) return -1;
        out_bytes[i] = static_cast<uint8_t>(b & 0xFF);
    }
    return n;
}

}  // extern "C"
