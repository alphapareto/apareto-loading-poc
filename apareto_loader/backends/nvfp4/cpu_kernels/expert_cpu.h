// NVFP4 arithmetic of the CPU-served experts (host side), included by vllm027/cpu_experts_src/cpu_experts.cpp.
//
// The expert kernel (quant_q8, values32, hsum8, row_dot) is derived from Strata (github.com/Niko1221/Strata,
// src/kernels/cpu/nvfp4_avx2.cpp, MIT License), itself after ggml's Q8_0 dot product (MIT License). It reads the layer
// store's records in place: w13 = [up; gate] packed E2M1 with adjacent elements in one byte, block scales swizzled into
// 128x4 tiles, per-tensor global scales divided out.
//
// Interface (every backend's expert_cpu.h provides it; Offsets.f[] follows the backend's CPU_OFFSET_FIELDS):
//   ROW_BLOCK                      rows per work item of gate_up / down
//   XH, XM                         an activation quantized for HIDDEN (gate/up input) and MIDDLE (down input) values
//   init()                         tables, once
//   quant_hidden(x, XH&), quant_middle(f, XM&)
//   gate_up(R, off, row0, n, ntok, q, g, u)   gate and up rows [row0, row0 + n) of record R for ntok activations;
//                                             g, u: [ntok][ROW_BLOCK] floats
//   down(R, off, row0, n, ntok, q, v)         down rows [row0, row0 + n) for ntok activations; v: [ntok][ROW_BLOCK]
#pragma once
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

namespace cpux_arith {

using cpux::HIDDEN;
using cpux::MIDDLE;
using cpux::Offsets;

// Offsets.f[]: w13, s13, w2, s2, global13, global2 (backends/nvfp4 CPU_OFFSET_FIELDS)
enum { W13 = 0, S13, W2, S2, G13, G2 };
constexpr int ROW_BLOCK = 1;

static const int8_t kvalues_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static float UE4M3[256];
struct block_q8_0 { uint16_t d; int8_t qs[32]; };
static inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
static inline uint16_t f2h(float f) { return (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0); }
static inline size_t sw_off(int r, int c, int C) {
    return ((size_t) ((r / 128) * (C / 4) + c / 4) * 32 + r % 32) * 16 + ((r % 128) / 32) * 4 + c % 4;
}
static void init() {
    for (int x = 0; x < 256; ++x) {
        if (x == 0 || (x & 0x7F) == 0x7F) { UE4M3[x] = 0; continue; }
        int e = (x >> 3) & 0xF, m = x & 7;
        float v = 0.5f * (e == 0 ? m * std::ldexp(1.f, -9) : (1.f + m / 8.f) * std::ldexp(1.f, e - 7));
        UE4M3[x] = (x & 0x80) ? -v : v;
    }
}
static void quant_q8(const float* x, int n, block_q8_0* y, float* dy) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0; for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        float d = amax / 127.f, id = d ? 1.f / d : 0.f; y[b].d = f2h(d);
        for (int i = 0; i < 32; ++i) y[b].qs[i] = (int8_t) std::lrintf(x[b * 32 + i] * id);
        dy[b] = h2f(y[b].d);
    }
}
static inline __m256i values32(const uint8_t* qs, const __m128i kv) {
    const __m128i q = _mm_loadu_si128((const __m128i*) qs), m4 = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_shuffle_epi8(kv, _mm_and_si128(q, m4));
    const __m128i hi = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
    return _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
}
static inline float hsum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r)); r = _mm_add_ss(r, _mm_movehdup_ps(r)); return _mm_cvtss_f32(r);
}
// One weight row (C = row length / 16 scale columns, nb = row length / 64) against one Q8_0 activation vector.
static inline float row_dot(const uint8_t* row, const uint8_t* scales, int r, int C, int nb, const block_q8_0* y, const float* dy) {
    const __m128i kv = _mm_loadu_si128((const __m128i*) kvalues_fp4); const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* qs = row + 32 * ib; const uint8_t* d = scales + sw_off(r, 4 * ib, C);
        const __m256i v01 = values32(qs, kv), v23 = values32(qs + 16, kv);
        const __m256i a01 = _mm256_sign_epi8(v01, v01), a23 = _mm256_sign_epi8(v23, v23);
        const __m256 u01 = _mm256_set_m128(_mm_set1_ps(UE4M3[d[1]]), _mm_set1_ps(UE4M3[d[0]]));
        const __m256 u23 = _mm256_set_m128(_mm_set1_ps(UE4M3[d[3]]), _mm_set1_ps(UE4M3[d[2]]));
        const __m256i q01 = _mm256_loadu_si256((const __m256i*) y[2 * ib].qs), q23 = _mm256_loadu_si256((const __m256i*) y[2 * ib + 1].qs);
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a01, _mm256_sign_epi8(q01, v01)), ones);
        const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(a23, _mm256_sign_epi8(q23, v23)), ones);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(u01, _mm256_set1_ps(dy[2 * ib])), _mm256_cvtepi32_ps(p1), acc);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(u23, _mm256_set1_ps(dy[2 * ib + 1])), _mm256_cvtepi32_ps(p2), acc);
    }
    return hsum8(acc);
}

struct XH { block_q8_0 q[HIDDEN / 32]; float d[HIDDEN / 32]; };
struct XM { block_q8_0 q[MIDDLE / 32]; float d[MIDDLE / 32]; };
static inline void quant_hidden(const float* x, XH& o) { quant_q8(x, HIDDEN, o.q, o.d); }
static inline void quant_middle(const float* f, XM& o) { quant_q8(f, MIDDLE, o.q, o.d); }

static inline void gate_up(const uint8_t* R, const Offsets& off, int row0, int n, int ntok, const XH* const* q,
                           float* g, float* u) {
    float g13; memcpy(&g13, R + off.f[G13], 4);
    for (int i = 0; i < n; ++i) {
        const int row = row0 + i;
        for (int j = 0; j < ntok; ++j) {
            g[j * ROW_BLOCK + i] = row_dot(R + off.f[W13] + (size_t) (MIDDLE + row) * (HIDDEN / 2), R + off.f[S13], MIDDLE + row,
                                           HIDDEN / 16, HIDDEN / 64, q[j]->q, q[j]->d) / g13;
            u[j * ROW_BLOCK + i] = row_dot(R + off.f[W13] + (size_t) row * (HIDDEN / 2), R + off.f[S13], row, HIDDEN / 16,
                                           HIDDEN / 64, q[j]->q, q[j]->d) / g13;
        }
    }
}

static inline void down(const uint8_t* R, const Offsets& off, int row0, int n, int ntok, const XM* const* q, float* v) {
    float g2; memcpy(&g2, R + off.f[G2], 4);
    for (int i = 0; i < n; ++i) {
        const int row = row0 + i;
        for (int j = 0; j < ntok; ++j)
            v[j * ROW_BLOCK + i] = row_dot(R + off.f[W2] + (size_t) row * (MIDDLE / 2), R + off.f[S2], row,
                                           MIDDLE / 16, MIDDLE / 64, q[j]->q, q[j]->d) / g2;
    }
}

}  // namespace cpux_arith
