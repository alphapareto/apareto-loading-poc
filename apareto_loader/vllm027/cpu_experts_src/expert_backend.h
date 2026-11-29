// What an expert backend provides for the CPU-served experts: two headers in
// apareto_loader/backends/<name>/cpu_kernels, which the build puts on the include path.
//
// Both read an expert's layer-store record in place, at host address R, through the record field offsets in
// cpux::Offsets (off.f[i] is the offset of the backend's CPU_OFFSET_FIELDS[i]; f[0] is always w13). HIDDEN and
// MIDDLE are the expert's input width and its inner width (cpu_experts.h).
//
// expert_cpu.h (host side, included by cpu_experts.cpp), in namespace cpux_arith:
//   ROW_BLOCK                      rows per work item of gate_up / down; divides MIDDLE and HIDDEN
//   XH, XM                         an activation prepared for HIDDEN (gate/up input) and MIDDLE (down input) values
//   init()                         tables, once
//   quant_hidden(x, XH&), quant_middle(f, XM&)
//   gate_up(R, off, row0, n, ntok, q, g, u)   gate and up rows [row0, row0 + n) of record R for ntok activations;
//                                             g, u: [ntok][ROW_BLOCK] floats
//   down(R, off, row0, n, ntok, q, v)         down rows [row0, row0 + n) for ntok activations; v: [ntok][ROW_BLOCK]
//
// expert_gpu.cuh (device side, included by cpu_experts_kernels.cu): the GPU fallback for pairs the CPU did not
// finish in time, computed from the same host records. One warp per output row, `lane` 0..31:
//   fb_gate_up(R, off, which, row, x, lane)   this lane's share of row `row` of gate (which 0) or up (which 1) . x
//   fb_gate_up_finish(R, off, a)              the warp's sum a -> the row's value
//   fb_down(R, off, row, f, lane)             this lane's share of down row `row` . f
//   fb_down_finish(R, off, a)                 the warp's sum a (already times the routing weight) -> the value added
#pragma once
#include "cpu_experts.h"

// Included after the backend's expert_cpu.h: the server's loops step through MIDDLE and HIDDEN rows in whole blocks
// and keep TMAX * ROW_BLOCK floats per block on the stack.
#define CPUX_CHECK_EXPERT_BACKEND() \
    static_assert(cpux_arith::ROW_BLOCK >= 1 && cpux_arith::ROW_BLOCK <= 256, "ROW_BLOCK: 1 to 256 rows"); \
    static_assert(cpux::MIDDLE % cpux_arith::ROW_BLOCK == 0, "ROW_BLOCK must divide MIDDLE"); \
    static_assert(cpux::HIDDEN % cpux_arith::ROW_BLOCK == 0, "ROW_BLOCK must divide HIDDEN"); \
    static_assert(sizeof(cpux_arith::XH) > 0 && sizeof(cpux_arith::XM) > 0, "XH and XM must be complete types")
