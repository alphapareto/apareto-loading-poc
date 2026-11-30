#!/usr/bin/env python3
"""Gate: the q4int backend's CPU-served experts (vllm027/cpu_experts.py with backends/q4int/cpu_kernels).

    python3 tests/q4int/test_cpu_experts.py [--stores DIR] [--cores 0-3]

On real records from the built layer store, copied into pinned host memory as the host tier holds them:
  expert     the CPU kernel (int8 activations per group of 128) for one token row, against float64
  served     ring -> CPU server -> finish for T = 1, 3, 8 token rows, every pick absent from the bank (all on the CPU)
  fallback   the same with a zero timeout: the GPU computes the pairs zero-copy from their host records
  absent_gpu the ring's count of absent picks handed to the GPU's expert kernel: 0 with absent=cpu, every pick with
             absent=gpu (the count BankEngine.gpu_resident_only relies on)
The reference: the record's weights (layout.dequant_fields, bit-equal to compressed-tensors' decompression,
tests/q4int/test_store.py), silu(gate x) * up x, down, the routing-weighted sum, in float64. Pass: max |error| <=
TOL x max |reference| per case (the CPU path's int8 activations: 3e-2; the fallback's fp32 activations: 1e-2).
Timings (served, per layer call) are printed for information, for 1 to 8 CPU experts and each core count.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from apareto_loader import paths
from apareto_loader.backends import q4int
from apareto_loader.backends.q4int import layout as L
from apareto_loader.layer_store import LayerStore
from apareto_loader.vllm027 import cpu_experts as cx

FAILED = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail else ''}", flush=True)
    if not ok:
        FAILED.append(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stores', type=Path, default=paths.stores())
    parser.add_argument('--layers', default='3,21,38')
    parser.add_argument('--cores', default='0-3')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device('cuda')
    store = LayerStore(args.stores / 'layer_store' / 'experts.apkl', transform=q4int.TRANSFORM)
    layout, stride = store.layout, store.stride
    layers = [int(x) for x in args.layers.split(',')]
    host = torch.empty(len(layers) * 256 * stride, dtype=torch.uint8).pin_memory()
    for i, layer in enumerate(layers):
        store.read_into(layer, 0, 256, host.numpy()[i * 256 * stride:(i + 1) * 256 * stride])
    store.close()
    base = host.data_ptr()
    offsets = [layout[n]['offset'] for n in q4int.CPU_OFFSET_FIELDS]
    m = cx.module(q4int)
    H = layout['w2']['shape'][1]
    cache = {}

    def weights(li, e):
        key = (li, e)
        if key not in cache:
            rec = host.numpy()[(li * 256 + e) * stride:(li * 256 + e + 1) * stride].tobytes()
            cache[key] = tuple(a.astype(np.float64) for a in L.dequant_fields(rec, layout))
        return cache[key]

    def ref_expert(li, e, x):
        g, u, d = weights(li, e)
        gv, uv = g @ x, u @ x
        return d @ (gv / (1 + np.exp(-gv)) * uv)

    def rel(got, ref):
        return float(np.abs(got - ref).max() / (np.abs(ref).max() or 1.0))

    print('expert (CPU kernel, one token row)')
    worst, cos_min = 0.0, 1.0
    for li in range(len(layers)):
        for e in rng.choice(256, 4, replace=False):
            x = (torch.randn(H) * 0.6).bfloat16().float()
            got = m.expert(base + (li * 256 + int(e)) * stride, x, offsets, 1).double().numpy()
            ref = ref_expert(li, int(e), x.double().numpy())
            worst = max(worst, rel(got, ref))
            cos_min = min(cos_min, float(got @ ref / (np.linalg.norm(got) * np.linalg.norm(ref))))
    check('expert vs float64, 12 experts in 3 layers', worst <= 3e-2, f'max error {worst:.2e} of max |ref|, cosine >= {cos_min:.6f}')

    def served(T, timeout_us, cores, li=0, n_cpu=8, reps=1, absent_cpu=True):
        m.start(1, offsets, cores, timeout_us, 0.0, 0, absent_cpu, 0.0, [0])
        try:
            keep = torch.ones(256, dtype=torch.bool, device=dev)
            table = torch.full((256,), -1, dtype=torch.int32, device=dev)
            host_w13 = (base + (li * 256 + torch.arange(256, dtype=torch.int64)) * stride + layout['w13']['offset']).to(dev)
            routed = torch.full((T * 8,), -1, dtype=torch.int32, device=dev)
            outs = [torch.empty(T, 8, dtype=torch.int32, device=dev), torch.empty(T, 8, device=dev),
                    torch.empty(T, 8, dtype=torch.int32, device=dev), torch.empty(T, 8, device=dev)]
            gain = torch.ones(256, device=dev)
            row_slot = torch.zeros(T, dtype=torch.int32, device=dev)
            ids = torch.tensor(np.stack([rng.choice(256, 8, replace=False) for _ in range(T)]), dtype=torch.int32)
            ids[:, n_cpu:] = -1
            ids = ids.to(dev)
            w = torch.rand(T, 8, device=dev)
            h = (torch.randn(T, H) * 0.6).bfloat16().to(dev)
            fused = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)
            times = []
            for _ in range(reps):
                fused.zero_()
                torch.cuda.synchronize(); t0 = time.perf_counter()
                m.ring(0, ids, w, keep, table, host_w13, h, routed, *outs, host_w13, row_slot, gain)
                m.finish(0, fused)
                torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
            stats = m.stats()
            return fused, ids, w, h, times, stats
        finally:
            m.stop()

    def ref_served(li, ids, w, h):
        ids, w, h = ids.cpu().numpy(), w.double().cpu().numpy(), h.double().cpu().numpy()
        out = np.zeros_like(h)
        for t in range(h.shape[0]):
            for k in range(8):
                if ids[t, k] >= 0:
                    out[t] += w[t, k] * ref_expert(li, int(ids[t, k]), h[t])
        return out

    cores = cx.parse_cores(args.cores)
    print('served (ring -> CPU server -> finish)')
    for T in (1, 3, 8):
        fused, ids, w, h, _, stats = served(T, 5e6, cores)
        err = rel(fused.double().cpu().numpy(), ref_served(0, ids, w, h))
        check(f'served T={T}, all picks on the CPU', err <= 3e-2 and stats[2] == 0,
              f'max error {err:.2e} of max |ref|, timeouts {stats[2]}')
    print('fallback (zero timeout: GPU from the host records)')
    for T in (1, 3):
        fused, ids, w, h, _, stats = served(T, 0.0, cores)
        err = rel(fused.double().cpu().numpy(), ref_served(0, ids, w, h))
        check(f'fallback T={T}', err <= 1e-2 and stats[2] >= 1, f'max error {err:.2e} of max |ref|, timeouts {stats[2]}')

    print('absent_gpu (absent picks handed to the GPU expert kernel)')
    absent_gpu = cx.COUNTERS.index('absent_gpu')
    for T in (1, 8):
        *_, stats = served(T, 5e6, cores, n_cpu=5)
        check(f'absent=cpu, T={T}: none handed to the GPU', stats[absent_gpu] == 0, f'absent_gpu {stats[absent_gpu]}')
        *_, stats = served(T, 5e6, cores, n_cpu=5, absent_cpu=False)
        check(f'absent=gpu, T={T}: every pick handed to the GPU', stats[absent_gpu] == T * 5 and stats[1] == 0,
              f'absent_gpu {stats[absent_gpu]} of {T * 5}, CPU pairs {stats[1]}')

    print('timing (served, one token row, per layer call; median of 30)')
    for ncores in sorted({max(1, len(cores) - 1), len(cores)}):
        line = []
        for n_cpu in (1, 2, 4, 8):
            _, _, _, _, times, stats = served(1, 5e6, cores[-ncores:], n_cpu=n_cpu, reps=31)
            line.append(f'{n_cpu} experts {np.median(times[1:]) * 1e6:7.0f} us')
        print(f'  {ncores} cores: ' + ' | '.join(line), flush=True)
    print('PASS' if not FAILED else f'FAIL: {FAILED}')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
