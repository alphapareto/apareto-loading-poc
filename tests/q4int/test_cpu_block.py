#!/usr/bin/env python3
"""Gate: the q4int CPU kernel's row block (backends/q4int/cpu_kernels/expert_cpu.h: block) against a row-by-row
reference of the same arithmetic.

    python3 tests/q4int/test_cpu_block.py [--stores DIR] [--experts 3]      (CPU only, about a minute)

block() reduces eight rows' integer dots into one vector before scaling them; the reference below is the row-by-row
loop it replaced, scaling each row on its own. The integers are the same, so the two differ only in the order of float
additions. On real records of all 40 layers (--experts per layer, at random), both matrices (w13: 1,024 rows over
2,048 inputs; w2: 2,048 rows over 512 inputs), every row block, 1, 2, 3 and 8 token rows of random activations
quantized as the server quantizes them. Pass: max |block - reference| <= 1e-4 x max |reference| per matrix and token
count. The fp64 check of the whole expert (tests/q4int/test_cpu_experts.py) allows 3e-2, wide enough for a defect
of a few percent to pass; this check is not.
Prints PASS/FAIL per check, exit 1 on any failure.
"""
import argparse
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.utils.cpp_extension import load_inline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from apareto_loader import paths
from apareto_loader.backends import q4int
from apareto_loader.layer_store import LayerStore

TOL = 1e-4
FAILED = []

REFERENCE = r'''
#include <torch/extension.h>
#include "cpu_experts.h"
#include "expert_cpu.h"
namespace cpux_arith {
// The row-by-row block as it was before the eight-row reduction (the reference).
template <int K>
static inline void block_rows(const uint8_t* W, const uint16_t* S, const uint8_t* Z, int N, int r0, int ntok,
                         const XQ<K>* const* x, float* out) {
    constexpr int G = K / GROUP;
    const __m256i m4 = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    alignas(32) static thread_local __m256 acc[TMAX][ROW_BLOCK];
    static thread_local float accz[TMAX][ROW_BLOCK];
    for (int j = 0; j < ntok; ++j)
        for (int r = 0; r < ROW_BLOCK; ++r) { acc[j][r] = _mm256_setzero_ps(); accz[j][r] = 0.f; }
    for (int g = 0; g < G; ++g) {
        const uint8_t* wg = W + ((size_t) g * N + r0) * 64;
        const uint16_t* sg = S + (size_t) g * N + r0;
        const uint8_t* zg = Z + ((size_t) g * N + r0) / 2;
        _mm_prefetch((const char*) (wg + (size_t) N * 64), _MM_HINT_T0);
        __m256i q[TMAX][4];
        float dg[TMAX], xsg[TMAX];
        for (int j = 0; j < ntok; ++j) {
            const int8_t* xq = x[j]->q + g * GROUP;
            for (int c = 0; c < 4; ++c) q[j][c] = _mm256_load_si256((const __m256i*) (xq + 32 * c));
            dg[j] = x[j]->d[g]; xsg[j] = x[j]->xs[g];
        }
        for (int r = 0; r < ROW_BLOCK; ++r) {
            const uint8_t* wr = wg + (size_t) r * 64;
            const __m256i v0 = _mm256_loadu_si256((const __m256i*) wr), v1 = _mm256_loadu_si256((const __m256i*) (wr + 32));
            const __m256i lo0 = _mm256_and_si256(v0, m4), hi0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), m4);
            const __m256i lo1 = _mm256_and_si256(v1, m4), hi1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), m4);
            const float sc = bf16_to_f(sg[r]);
            const float zn = (float) ((zg[r / 2] >> ((r % 2) * 4)) & 0xF);
            for (int j = 0; j < ntok; ++j) {
                __m256i s16 = _mm256_add_epi16(_mm256_maddubs_epi16(lo0, q[j][0]), _mm256_maddubs_epi16(hi0, q[j][1]));
                s16 = _mm256_add_epi16(s16, _mm256_add_epi16(_mm256_maddubs_epi16(lo1, q[j][2]), _mm256_maddubs_epi16(hi1, q[j][3])));
                acc[j][r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(s16, ones)), _mm256_set1_ps(sc * dg[j]), acc[j][r]);
                accz[j][r] += sc * zn * xsg[j];
            }
        }
    }
    for (int j = 0; j < ntok; ++j)
        for (int r = 0; r < ROW_BLOCK; ++r) out[j * ROW_BLOCK + r] = hsum8(acc[j][r]) - accz[j][r];
}

}
using namespace cpux_arith;
// One matrix of one record, every row block, ntok token rows: (new, reference) outputs [rows, ntok].
template <int K>
static std::vector<torch::Tensor> both(const uint8_t* W, const uint16_t* S, const uint8_t* Z, int N, torch::Tensor x, int ntok) {
    static XQ<K> q[cpux::TMAX];
    const XQ<K>* qp[cpux::TMAX];
    for (int j = 0; j < ntok; ++j) { quant<K>(x[j].data_ptr<float>(), q[j]); qp[j] = &q[j]; }
    auto a = torch::empty({N, ntok}), b = torch::empty({N, ntok});
    static float oa[cpux::TMAX * ROW_BLOCK], ob[cpux::TMAX * ROW_BLOCK];
    for (int r0 = 0; r0 < N; r0 += ROW_BLOCK) {
        block<K>(W, S, Z, N, r0, ntok, qp, oa);
        block_rows<K>(W, S, Z, N, r0, ntok, qp, ob);
        for (int j = 0; j < ntok; ++j)
            for (int r = 0; r < ROW_BLOCK; ++r) {
                a[r0 + r][j] = oa[j * ROW_BLOCK + r]; b[r0 + r][j] = ob[j * ROW_BLOCK + r];
            }
    }
    return {a, b};
}
std::vector<torch::Tensor> compare(torch::Tensor record, std::vector<int64_t> off, torch::Tensor x13, torch::Tensor x2, int64_t ntok) {
    const uint8_t* R = record.data_ptr<uint8_t>();
    auto up = both<cpux::HIDDEN>(R + off[0], (const uint16_t*) (R + off[1]), R + off[2], 2 * cpux::MIDDLE, x13, (int) ntok);
    auto down = both<cpux::MIDDLE>(R + off[3], (const uint16_t*) (R + off[4]), R + off[5], cpux::HIDDEN, x2, (int) ntok);
    return {up[0], up[1], down[0], down[1]};
}
'''


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail else ''}", flush=True)
    if not ok:
        FAILED.append(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stores', type=Path, default=paths.stores())
    parser.add_argument('--experts', type=int, default=3, help='records per layer')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    src = ROOT / 'apareto_loader'
    if shutil.which('ninja') is None:   # the venv's ninja, when the venv is not on PATH
        os.environ['PATH'] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
    m = load_inline('q4int_cpu_block_check', cpp_sources=[REFERENCE], functions=['compare'],
                    extra_include_paths=[str(src / 'vllm027' / 'cpu_experts_src'), str(src / 'backends' / 'q4int' / 'cpu_kernels')],
                    extra_cflags=['-O3', '-mavx2', '-mfma', '-mf16c'], verbose=False)
    store = LayerStore(args.stores / 'layer_store' / 'experts.apkl', transform=q4int.TRANSFORM)
    layout, stride = store.layout, store.stride
    offsets = [layout[n]['offset'] for n in q4int.CPU_OFFSET_FIELDS]
    H, M = layout['w2']['shape'][1], layout['w2']['shape'][0] * 128
    worst = {}
    raw = np.empty(256 * stride, dtype=np.uint8)
    for layer in range(40):
        store.read_into(layer, 0, 256, raw)
        for e in rng.choice(256, args.experts, replace=False):
            record = torch.from_numpy(raw[e * stride:(e + 1) * stride].copy())
            for T in (1, 2, 3, 8):
                x13 = torch.randn(T, H) * 0.6
                x2 = torch.randn(T, M) * torch.rand(T, 1) * 3       # middle activations of varied scale
                new13, ref13, new2, ref2 = m.compare(record, offsets, x13, x2, T)
                for name, a, b in (('w13', new13, ref13), ('w2', new2, ref2)):
                    err = float((a - b).abs().max() / b.abs().max())
                    worst[(name, T)] = max(worst.get((name, T), 0.0), err)
    store.close()
    for (name, T), err in sorted(worst.items()):
        check(f'{name}, {T} token rows, 40 layers x {args.experts} records', err <= TOL,
              f'max |block - reference| {err:.1e} of max |reference|')
    print('PASS' if not FAILED else f'FAIL: {FAILED}')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
