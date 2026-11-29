#!/usr/bin/env python3
"""Gate: the q4int backend's GPU expert compute (backends/q4int: Compute.run) against a float64 reference.

    python3 tests/q4int/test_kernels.py [--stores DIR] [--layer N]

On one layer's real records from the built layer store, in a bank whose slots are a random permutation:
  decode    T = 1, 2, 3, 8 token rows; router ids with dropped picks (-1); experts in the bank, experts read from
            pinned host records through the host table (paged decode), experts nowhere (contribute nothing)
  prefill   T = 17, 37, 512, 1024, every expert in the bank, uneven expert loads
  graph     decode captured in a CUDA graph and replayed on new inputs equals the eager result
The reference: the record's weights (layout.dequant_fields, bit-equal to compressed-tensors' decompression,
tests/q4int/test_store.py), silu(gate x) * up x rounded to bf16 as the kernels round it, down, the routing-weighted
sum, all in float64. Pass: max |error| <= 1e-2 x max |reference| per case, and exact zeros where nothing is computed.
Timings are printed for information.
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

FAILED = []
TOL = 1e-2


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail else ''}", flush=True)
    if not ok:
        FAILED.append(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stores', type=Path, default=paths.stores())
    parser.add_argument('--layer', type=int, default=17)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device('cuda')
    store = LayerStore(args.stores / 'layer_store' / 'experts.apkl', transform=q4int.TRANSFORM)
    layout, stride = store.layout, store.stride
    raw = np.empty(256 * stride, dtype=np.uint8)
    store.read_into(args.layer, 0, 256, raw)
    store.close()
    records = raw.reshape(256, stride)
    H, M = layout['w2']['shape'][1], layout['w2']['shape'][0] * 128
    print(f'layer {args.layer}: 256 records of {layout["w13"]["shape"]}..., H {H}, M {M}')

    # weights of every expert, float64 (bf16 values)
    gate, up, down = [], [], []
    for e in range(256):
        g, u, d = L.dequant_fields(records[e].tobytes(), layout)
        gate.append(g); up.append(u); down.append(d)
    gate, up, down = (np.stack(a).astype(np.float64) for a in (gate, up, down))

    # bank: slot of expert e = perm[e]; capacity 300 (the rest placeholders)
    capacity = 300
    perm = rng.permutation(capacity)[:256]
    compute = q4int.Compute(layout, None, 40, 256, 1024, dev)
    fields = {}
    dt = {'uint8': torch.uint8, 'bfloat16': torch.bfloat16}
    for name, f in layout.items():
        t = torch.empty((capacity, *f['shape']), dtype=dt[f['dtype']], device=dev)
        compute.fill_placeholder(name, t)
        src = torch.from_numpy(np.ascontiguousarray(records[:, f['offset']:f['offset'] + f['nbytes']]))
        t.view(capacity, -1).view(torch.uint8)[torch.from_numpy(perm).long()] = src.to(dev)
        fields[name] = t
    # pinned host copy of every record (UVA), for the host-table cases
    host_buf = torch.from_numpy(records.copy()).pin_memory()
    base = host_buf.data_ptr()

    def reference(x, ids, w, served):
        x = x.double().cpu().numpy(); ids = ids.cpu().numpy(); w = w.double().cpu().numpy()
        out = np.zeros((x.shape[0], H))
        for t in range(x.shape[0]):
            for k in range(8):
                e = int(ids[t, k])
                if e < 0 or not served[e]:
                    continue
                g, u = gate[e] @ x[t], up[e] @ x[t]
                a = g / (1 + np.exp(-g)) * u
                a = torch.tensor(a, dtype=torch.float32).bfloat16().double().numpy()
                out[t] += w[t, k] * (down[e] @ a)
        return out

    def compare(name, got, ref, zero_rows=()):
        got = got.double().cpu().numpy()
        scale = float(np.abs(ref).max()) or 1.0
        err = float(np.abs(got - ref).max()) / scale
        zeros_ok = all(not got[t].any() for t in zero_rows)
        check(name, err <= TOL and zeros_ok, f'max error {err:.2e} of max |ref| {scale:.3g}'
              + ('' if zeros_ok else '; rows that should be exactly 0 are not'))

    def table_for(in_bank):
        tab = torch.full((40, 256), -1, dtype=torch.int32)
        tab[args.layer, in_bank] = torch.from_numpy(perm[in_bank].astype(np.int32))
        return tab.to(dev)

    print('decode')
    in_bank = rng.random(256) < 0.7
    on_host = ~in_bank & (rng.random(256) < 0.6)
    tab = table_for(np.flatnonzero(in_bank))
    host = torch.zeros((40, 6, 256), dtype=torch.int64)
    for e in np.flatnonzero(on_host):
        for fi, name in enumerate(q4int.HOST_FIELDS):
            host[args.layer, fi, e] = base + e * stride + layout[name]['offset']
    host = host.to(dev)
    served = in_bank | on_host
    for T in (1, 2, 3, 8):
        x = (torch.randn(T, H) * 0.7).bfloat16().to(dev)
        ids = torch.stack([torch.from_numpy(rng.choice(256, 8, replace=False)) for _ in range(T)]).int()
        ids[torch.rand(T, 8) < 0.25] = -1
        w = torch.rand(T, 8).float()
        ids, w = ids.to(dev), w.to(dev)
        got = compute.run(fields, args.layer, x, ids, w, None, tab, host)
        compare(f'decode T={T} (bank + host records + absent + dropped)', got, reference(x, ids, w, served))
        got_nohost = compute.run(fields, args.layer, x, ids, w, None, tab, None)
        compare(f'decode T={T} without host table (bank only)', got_nohost, reference(x, ids, w, in_bank))
    x = (torch.randn(2, H)).bfloat16().to(dev)
    ids = torch.full((2, 8), -1, dtype=torch.int32, device=dev)
    ids[0, :3] = torch.tensor(np.flatnonzero(in_bank)[:3], dtype=torch.int32)
    w = torch.rand(2, 8, device=dev)
    got = compute.run(fields, args.layer, x, ids, w, None, tab, host)
    compare('decode: a token with every pick dropped is exactly 0', got, reference(x, ids, w, served), zero_rows=(1,))

    print('graph')
    T = 1
    xs = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)
    idss = torch.zeros(T, 8, dtype=torch.int32, device=dev)
    ws = torch.zeros(T, 8, device=dev)
    outs = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)
    compute.run(fields, args.layer, xs, idss, ws, outs, tab, host)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compute.run(fields, args.layer, xs, idss, ws, outs, tab, host)
    ok = True
    for _ in range(3):
        x = (torch.randn(T, H) * 0.7).bfloat16().to(dev)
        ids = torch.from_numpy(rng.choice(256, (T, 8), replace=False)).int().to(dev)
        w = torch.rand(T, 8, device=dev)
        xs.copy_(x); idss.copy_(ids); ws.copy_(w)
        graph.replay(); torch.cuda.synchronize()
        eager = compute.run(fields, args.layer, x, ids, w, None, tab, host)
        ok &= torch.equal(outs, eager)
    check('decode replayed from a CUDA graph equals eager (3 new inputs)', ok)
    reps = 200
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(reps):
        graph.replay()
    torch.cuda.synchronize()
    print(f'  timing: one decode token, one layer, from the graph: {(time.perf_counter() - t0) / reps * 1e6:.1f} us '
          f'(8 picks, {int(in_bank.sum())}/256 experts in the bank; host-served picks cross PCIe)')
    tab_all = table_for(np.arange(256))
    ids = torch.from_numpy(np.stack([rng.choice(256, 8, replace=False) for _ in range(T)])).int().to(dev)
    xs.copy_((torch.randn(T, H) * 0.7).bfloat16()); idss.copy_(ids); ws.copy_(torch.rand(T, 8))
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        compute.run(fields, args.layer, xs, idss, ws, outs, tab_all, None)
    g2.replay(); torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(reps):
        g2.replay()
    torch.cuda.synchronize()
    print(f'  timing: one decode token, one layer, all 8 picks in the bank: {(time.perf_counter() - t0) / reps * 1e6:.1f} us')

    print('prefill')
    for T in (17, 37, 512, 1024):
        x = (torch.randn(T, H) * 0.7).bfloat16().to(dev)
        popular = rng.choice(256, 24, replace=False)          # uneven loads: a third of picks from 24 experts
        rows = []
        for _ in range(T):
            pick = list(rng.choice(popular, 3, replace=False))
            rest = [e for e in rng.permutation(256) if e not in pick][:5]
            rows.append(pick + rest)
        ids = torch.tensor(rows, dtype=torch.int32, device=dev)
        w = torch.rand(T, 8, device=dev)
        got = compute.run(fields, args.layer, x, ids, w, None, tab_all, None)
        sample = slice(0, min(T, 64))
        compare(f'prefill T={T} (first {min(T, 64)} rows checked)', got[sample],
                reference(x[sample], ids[sample], w[sample], np.ones(256, bool)))
        if T == 1024:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(5):
                compute.run(fields, args.layer, x, ids, w, None, tab_all, None)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / 5 * 1e3
            print(f'  timing: prefill 1024 tokens, one layer: {ms:.2f} ms ({1024 / ms * 1e3 / 40:.0f} tokens/s over 40 layers, '
                  f'experts only)')
    print('PASS' if not FAILED else f'FAIL: {FAILED}')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
