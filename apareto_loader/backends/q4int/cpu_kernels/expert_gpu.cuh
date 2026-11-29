// q4int arithmetic of the CPU path's GPU fallback (timed-out pairs computed zero-copy from their host records),
// included by vllm027/cpu_experts_src/cpu_experts_kernels.cu. Interface:
// apareto_loader/vllm027/cpu_experts_src/expert_backend.h.
// Records: int4_kr_v2 (backends/q4int/layout.py); weights (q - z) * s in fp32, activations fp32.
#pragma once
#include <cstdint>

namespace cpux_arith {

using cpux::HIDDEN;
using cpux::MIDDLE;
using cpux::Offsets;

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

// Rows of a matrix stored group-major (W [G, N, 64] bytes, S [G, N] bf16, Z [G, N / 2] bytes): lane-strided over the
// row's G x 64 bytes; byte b of a group holds inputs (b / 16) * 32 + b % 16 (low nibble) and that + 16 (high nibble).
template <class X>
__device__ __forceinline__ float row_part(const uint8_t* W, const uint16_t* S, const uint8_t* Z, int G, int N, int r,
                                          X x, int lane) {
    float a = 0.f;
    for (int idx = lane; idx < G * 64; idx += 32) {
        const int g = idx >> 6, b = idx & 63;
        const uint8_t v = W[((size_t) g * N + r) * 64 + b];
        const float z = (float) ((Z[((size_t) g * N + r) / 2] >> ((r & 1) * 4)) & 0xF);
        const float s = bf16f(S[(size_t) g * N + r]);
        const int k = g * 128 + (b >> 4) * 32 + (b & 15);
        a += s * (((float) (v & 15) - z) * x[k] + ((float) (v >> 4) - z) * x[k + 16]);
    }
    return a;
}

// Offsets.f[]: w13, s13, z13, w2, s2, z2; w13 = [gate; up]
__device__ __forceinline__ float fb_gate_up(const uint8_t* R, const Offsets& off, int which, int row,
                                            const volatile float* x, int lane) {
    return row_part(R + off.f[0], (const uint16_t*) (R + off.f[1]), R + off.f[2], HIDDEN / 128, 2 * MIDDLE,
                    which == 0 ? row : MIDDLE + row, x, lane);
}
__device__ __forceinline__ float fb_gate_up_finish(const uint8_t*, const Offsets&, float a) { return a; }
__device__ __forceinline__ float fb_down(const uint8_t* R, const Offsets& off, int row, const float* f, int lane) {
    return row_part(R + off.f[3], (const uint16_t*) (R + off.f[4]), R + off.f[5], MIDDLE / 128, HIDDEN, row, f, lane);
}
__device__ __forceinline__ float fb_down_finish(const uint8_t*, const Offsets&, float a) { return a; }

}  // namespace cpux_arith
