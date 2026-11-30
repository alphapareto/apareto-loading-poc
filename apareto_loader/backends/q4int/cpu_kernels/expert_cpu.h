// q4int arithmetic of the CPU-served experts (host side), included by vllm027/cpu_experts_src/cpu_experts.cpp.
// Interface: apareto_loader/vllm027/cpu_experts_src/expert_backend.h. Records: int4_kr_v2 (backends/q4int/layout.py).
//
// Integer dot as ggml's / Strata's Q8_0 x 4-bit kernels (MIT License), adapted to this format: the activation is
// quantized to int8 per group of 128 inputs (one float scale d_g per group); a weight row's raw nibbles (0..15,
// unsigned) multiply the int8 activations with maddubs. Per row and group:
//     s * (sum_k q_k x_k - z * sum_k x_k)  ~  s * d_g * sum_k q_k a_k  -  s * z * (d_g * sum_k a_k)
// with a the int8 activation, so the zero point stays exact. Inside a row's 64 bytes of a group, byte j of each
// 16-byte block holds value j (low nibble) and value j + 16 (high nibble); the activation is stored permuted per
// 64-value chunk as [0..15, 32..47, 16..31, 48..63], so a 32-byte load's low nibbles pair with the first 32
// activation bytes and its high nibbles with the next 32.
// A work item is a block of 64 rows with the groups in the outer loop: one contiguous 64 x 64-byte run per group.
#pragma once
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace cpux_arith {

using cpux::HIDDEN;
using cpux::MIDDLE;
using cpux::Offsets;
using cpux::TMAX;

// Offsets.f[]: w13, s13, z13, w2, s2, z2 (backends/q4int CPU_OFFSET_FIELDS)
enum { W13 = 0, S13, Z13, W2, S2, Z2 };
constexpr int ROW_BLOCK = 64;
constexpr int GROUP = 128;

template <int K> struct XQ {
    alignas(32) int8_t q[K];
    float d[K / GROUP], xs[K / GROUP];        // per group: scale, and d * sum of the int8 values
};
using XH = XQ<HIDDEN>;
using XM = XQ<MIDDLE>;

static inline void init() {}

static inline float bf16_to_f(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; memcpy(&f, &u, 4); return f; }
static inline float hsum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r)); r = _mm_add_ss(r, _mm_movehdup_ps(r)); return _mm_cvtss_f32(r);
}

template <int K> static inline void quant(const float* x, XQ<K>& o) {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int g = 0; g < K / GROUP; ++g) {
        const float* xg = x + g * GROUP;
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < GROUP; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(xg + i), absm));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4)); m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4), d = amax / 127.f, id = d ? 1.f / d : 0.f;
        int8_t tmp[GROUP]; int sum = 0;
        for (int i = 0; i < GROUP; ++i) { const int v = (int) std::lrintf(xg[i] * id); tmp[i] = (int8_t) v; sum += v; }
        int8_t* q = o.q + g * GROUP;
        for (int c = 0; c < 2; ++c) {                             // two 64-value chunks per group
            const int8_t* t = tmp + c * 64; int8_t* qq = q + c * 64;
            memcpy(qq, t, 16); memcpy(qq + 16, t + 32, 16); memcpy(qq + 32, t + 16, 16); memcpy(qq + 48, t + 48, 16);
        }
        o.d[g] = d; o.xs[g] = d * (float) sum;
    }
}
static inline void quant_hidden(const float* x, XH& o) { quant<HIDDEN>(x, o); }
static inline void quant_middle(const float* f, XM& o) { quant<MIDDLE>(f, o); }

// Rows [r0, r0 + ROW_BLOCK) of a matrix stored group-major: W [G, N, 64] bytes, S [G, N] bf16, Z [G, N / 2] bytes.
// out[j * ROW_BLOCK + r]: the row's dot with token j's activation.
//
// Eight rows at a time: each row's integer dot over the group (maddubs, then madd: 8 int32 lanes) is reduced with the
// other seven rows' into one vector of 8 row sums, so the scale, the zero point and the conversion to float are
// applied once per 8 rows, vectorized. The integers are exact and the same as row by row: per 16-bit lane maddubs
// adds two products of a nibble (0..15) and an int8 activation (-127..127, quant() rounds |x| / d to at most 127),
// at most 2 * 15 * 127 = 3,810 in magnitude, so it never saturates; four of them stay within +-15,240 < 32,767;
// madd and the row reduction sum at most 128 products, |sum| <= 128 * 15 * 127 = 243,840, far inside int32.
// Only the float summation order differs from a row-by-row loop.
static_assert(ROW_BLOCK % 8 == 0, "rows are reduced eight at a time");
// Every call covers whole blocks: both matrices' row counts are multiples of ROW_BLOCK.
static_assert(MIDDLE % ROW_BLOCK == 0 && HIDDEN % ROW_BLOCK == 0, "a matrix is a whole number of row blocks");
static inline __m256i row_sums8(const __m256i* s) {      // s[8]: 8 int32 lanes per row -> the 8 rows' sums
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
    const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(s[4], s[5]), _mm256_hadd_epi32(s[6], s[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}
template <int K>
static inline void block(const uint8_t* W, const uint16_t* S, const uint8_t* Z, int N, int r0, int ntok,
                         const XQ<K>* const* x, float* out) {
    constexpr int G = K / GROUP, OCT = ROW_BLOCK / 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    const __m128i m4s = _mm_set1_epi8(0x0F);
    __m256 acc[TMAX][OCT], accz[TMAX][OCT];
    for (int j = 0; j < ntok; ++j)
        for (int o = 0; o < OCT; ++o) { acc[j][o] = _mm256_setzero_ps(); accz[j][o] = _mm256_setzero_ps(); }
    for (int g = 0; g < G; ++g) {
        const uint8_t* wg = W + ((size_t) g * N + r0) * 64;
        const uint16_t* sg = S + (size_t) g * N + r0;
        const uint8_t* zg = Z + ((size_t) g * N + r0) / 2;    // r0 and N are even: row r0 is a low nibble
        // The next group's run of these rows lies N * 64 bytes on, in another page, where the hardware prefetcher
        // stops: it is fetched line by line while this group computes. One group ahead was measured on an i5-6400
        // with DDR4-2133 only; another machine may want a different distance.
        const uint8_t* next = g + 1 < G ? wg + (size_t) N * 64 : wg;
        __m256i q[TMAX][4];
        __m256 dg[TMAX], xsg[TMAX];
        for (int j = 0; j < ntok; ++j) {
            const int8_t* xq = x[j]->q + g * GROUP;
            for (int c = 0; c < 4; ++c) q[j][c] = _mm256_load_si256((const __m256i*) (xq + 32 * c));
            dg[j] = _mm256_set1_ps(x[j]->d[g]); xsg[j] = _mm256_set1_ps(x[j]->xs[g]);
        }
        for (int o = 0; o < OCT; ++o) {
            // the 8 rows' scales (bf16 -> f32) and zero points (two rows per byte, the even row in the low nibble)
            const __m256 sv = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (sg + o * 8))), 16));
            int32_t zb; memcpy(&zb, zg + o * 4, 4);
            const __m128i zz = _mm_cvtsi32_si128(zb);
            const __m256 zv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                _mm_unpacklo_epi8(_mm_and_si128(zz, m4s), _mm_and_si128(_mm_srli_epi16(zz, 4), m4s))));
            __m256i s[TMAX][8];
            for (int k = 0; k < 8; ++k) {
                const size_t row = (size_t) (o * 8 + k) * 64;
                _mm_prefetch((const char*) (next + row), _MM_HINT_T0);
                const __m256i v0 = _mm256_loadu_si256((const __m256i*) (wg + row));
                const __m256i v1 = _mm256_loadu_si256((const __m256i*) (wg + row + 32));
                const __m256i lo0 = _mm256_and_si256(v0, m4), hi0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), m4);
                const __m256i lo1 = _mm256_and_si256(v1, m4), hi1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), m4);
                for (int j = 0; j < ntok; ++j) {
                    __m256i s16 = _mm256_add_epi16(_mm256_maddubs_epi16(lo0, q[j][0]), _mm256_maddubs_epi16(hi0, q[j][1]));
                    s16 = _mm256_add_epi16(s16, _mm256_add_epi16(_mm256_maddubs_epi16(lo1, q[j][2]),
                                                                 _mm256_maddubs_epi16(hi1, q[j][3])));
                    s[j][k] = _mm256_madd_epi16(s16, ones);
                }
            }
            const __m256 sz = _mm256_mul_ps(sv, zv);
            for (int j = 0; j < ntok; ++j) {
                acc[j][o] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(row_sums8(s[j])), _mm256_mul_ps(sv, dg[j]), acc[j][o]);
                accz[j][o] = _mm256_fmadd_ps(sz, xsg[j], accz[j][o]);
            }
        }
    }
    for (int j = 0; j < ntok; ++j)
        for (int o = 0; o < OCT; ++o) _mm256_storeu_ps(out + j * ROW_BLOCK + o * 8, _mm256_sub_ps(acc[j][o], accz[j][o]));
}

// w13 = [gate rows 0..M-1; up rows M..2M-1]
static inline void gate_up(const uint8_t* R, const Offsets& off, int row0, int n, int ntok, const XH* const* q,
                           float* g, float* u) {
    const uint8_t* W = R + off.f[W13];
    const uint16_t* S = (const uint16_t*) (R + off.f[S13]);
    const uint8_t* Z = R + off.f[Z13];
    block<HIDDEN>(W, S, Z, 2 * MIDDLE, row0, ntok, q, g);
    block<HIDDEN>(W, S, Z, 2 * MIDDLE, MIDDLE + row0, ntok, q, u);
}

static inline void down(const uint8_t* R, const Offsets& off, int row0, int n, int ntok, const XM* const* q, float* v) {
    block<MIDDLE>(R + off.f[W2], (const uint16_t*) (R + off.f[S2]), R + off.f[Z2], HIDDEN, row0, ntok, q, v);
}

}  // namespace cpux_arith
