// NVFP4 arithmetic of the CPU path's GPU fallback (timed-out pairs computed zero-copy from their host records),
// included by vllm027/cpu_experts_src/cpu_experts_kernels.cu.
//
// Interface (every backend's expert_gpu.cuh provides it; one warp per output row, `lane` 0..31):
//   fb_gate_up(R, off, which, row, x, lane)   this lane's share of row `row` of gate (which 0) or up (which 1) . x
//   fb_gate_up_finish(R, off, a)              the warp's sum a -> the row's value
//   fb_down(R, off, row, f, lane)             this lane's share of down row `row` . f
//   fb_down_finish(R, off, a)                 the warp's sum a (already times the routing weight) -> the value added
#pragma once
#include <cuda_fp8.h>
#include <cstdint>

namespace cpux_arith {

using cpux::HIDDEN;
using cpux::MIDDLE;
using cpux::Offsets;

__constant__ float c_e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float e4m3(uint8_t x) {
    __nv_fp8_e4m3 v; v.__x = x; return (x & 0x7F) == 0x7F ? 0.f : float(v);
}
// FlashInfer CUTLASS block-scale swizzle (128x4 tiles), as in the layer store.
__device__ __forceinline__ size_t sw_off(int r, int c, int C) {
    return ((size_t) ((r / 128) * (C / 4) + c / 4) * 32 + r % 32) * 16 + ((r % 128) / 32) * 4 + c % 4;
}

// Offsets.f[]: w13, s13, w2, s2, global13, global2
__device__ __forceinline__ float fb_gate_up(const uint8_t* R, const Offsets& off, int which, int row,
                                            const volatile float* x, int lane) {
    const int wr = which == 0 ? MIDDLE + row : row;              // w13 = [up; gate]
    const uint8_t* q = R + off.f[0] + (size_t) wr * (HIDDEN / 2);
    const uint8_t* s = R + off.f[1];
    float a = 0.f;
    for (int c = lane; c < HIDDEN / 2; c += 32) {                // byte c holds elements 2c (low) and 2c+1 (high)
        const uint8_t v = q[c];
        const float sc = e4m3(s[sw_off(wr, (2 * c) / 16, HIDDEN / 16)]);
        a += sc * (c_e2m1[v & 15] * x[2 * c] + c_e2m1[v >> 4] * x[2 * c + 1]);
    }
    return a;
}
__device__ __forceinline__ float fb_gate_up_finish(const uint8_t* R, const Offsets& off, float a) {
    return a / *(const float*) (R + off.f[4]);
}
__device__ __forceinline__ float fb_down(const uint8_t* R, const Offsets& off, int row, const float* f, int lane) {
    const uint8_t* q = R + off.f[2] + (size_t) row * (MIDDLE / 2);
    const uint8_t* s = R + off.f[3];
    float a = 0.f;
    for (int c = lane; c < MIDDLE / 2; c += 32) {
        const uint8_t v = q[c];
        const float sc = e4m3(s[sw_off(row, (2 * c) / 16, MIDDLE / 16)]);
        a += sc * (c_e2m1[v & 15] * f[2 * c] + c_e2m1[v >> 4] * f[2 * c + 1]);
    }
    return a;
}
__device__ __forceinline__ float fb_down_finish(const uint8_t* R, const Offsets& off, float a) {
    return a / *(const float*) (R + off.f[5]);
}

}  // namespace cpux_arith
