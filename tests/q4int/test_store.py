#!/usr/bin/env python3
"""Gate: the q4int backend's kernel-ready expert record, against the checkpoint and compressed-tensors.

    python3 tests/q4int/test_store.py [--model DIR] [--layer-store experts.apkl --header expert_store_header.json]

Checks (CPU only; each prints PASS/FAIL, exit 1 on any failure):
  round_trip   checkpoint -> kernel-ready record -> checkpoint, every tensor byte-exact, on experts of layers 0, 20, 39
  library      the record's dequantized weights equal compressed-tensors' own decompression of the checkpoint
               tensors (unpack_from_int32 + dequantize), bit for bit, by two paths: through the checkpoint tensors
               (layout.dequant_record) and from the record's fields alone (layout.dequant_fields, the kernels' view)
  positions    single (row, input) values read from the record bytes by the documented layout formula equal the
               checkpoint's nibbles, zero points and scales (a transform and inverse wrong in the same way fail here)
  formats      the NVFP4 suffix sets still resolve to NVFP4; an q4int record whose weight_shape disagrees is refused
  layer_store  (with --layer-store) records read back from the built store (checksums verified on read) invert to the
               checkpoint's bytes, 3 experts in every one of the 40 layers, and the store's transform is q4int's
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from apareto_loader import backends, paths
from apareto_loader.backends.q4int import layout as q4int
from apareto_loader.layer_store import LayerStore, check_source_header, inverse_record, record_layout, transform_for
from apareto_loader.store import Checkpoint, Ranking, expert_format

FAILED = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail else ''}", flush=True)
    if not ok:
        FAILED.append(name)


def record_of(checkpoint, layer, expert):
    raw = checkpoint.read_record(layer, expert)
    return {suffix: bytes(raw[f['offset']:f['offset'] + f['nbytes']]) for suffix, f in checkpoint.schema.items()}


def kernel_record(fields, layout, size):
    out = bytearray(size)
    for name, f in layout.items():
        out[f['offset']:f['offset'] + f['nbytes']] = fields[name][0].tobytes()
    return bytes(out)


def library_weight(tensors, projection, names, schema, scheme):
    """compressed-tensors' decompression of one projection: the reference."""
    import torch
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    def tensor(role, dtype):
        f = schema[f'{projection}.{names[role]}']
        return torch.from_numpy(np.frombuffer(tensors[f'{projection}.{names[role]}'], dtype=dtype).reshape(f['shape']).copy())
    state = {'weight_packed': tensor('packed', '<i4'), 'weight_scale': tensor('block_scale', '<u2').view(torch.bfloat16),
             'weight_zero_point': tensor('zero_point', '<i4'), 'weight_shape': tensor('shape', '<i8')}
    weight = PackedQuantizationCompressor.decompress(state, scheme)['weight']
    return weight.to(torch.bfloat16).float().numpy()


def nibble(word_array, flat_index):
    """Value of nibble i of a little-endian int32 array (8 per word)."""
    return (int(word_array.reshape(-1)[flat_index // 8]) >> (4 * (flat_index % 8))) & 15


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, default=paths.model())
    parser.add_argument('--layer-store', type=Path)
    parser.add_argument('--header', type=Path, help='expert_store_header.json the layer store was built from')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    ranking = Ranking.expert_order()
    config = json.loads((args.model / 'config.json').read_text())
    with Checkpoint(args.model, ranking) as checkpoint:
        schema = checkpoint.schema
        fmt, names = expert_format(schema)
        print(f'checkpoint {args.model}: expert format {fmt}, {checkpoint.seat_bytes} bytes per expert')
        if backends.for_schema(schema).NAME != 'q4int':
            check('checkpoint has q4int experts', False, fmt)
            return 1
        layout, record_bytes = record_layout(schema)
        hidden, middle = q4int.geometry(schema, names)
        samples = [(layer, int(e)) for layer in (0, 20, 39)
                   for e in sorted({0, ranking.experts - 1, *rng.choice(ranking.experts, 4, replace=False).tolist()})]

        print('round_trip')
        bad = []
        records = {}
        for layer, expert in samples:
            tensors = record_of(checkpoint, layer, expert)
            fields = q4int.kernel_ready([tensors], schema)
            record = records[(layer, expert)] = kernel_record(fields, layout, record_bytes)
            back = q4int.checkpoint_fields(record, layout, schema)
            bad += [(layer, expert, k) for k in tensors if back.get(k) != tensors[k]]
            if set(back) != set(tensors):
                bad.append((layer, expert, 'tensor set'))
        check('round_trip', not bad, f'{len(samples)} experts, {len(schema)} tensors each' if not bad else bad[:5])
        check('record_bytes', record_bytes == checkpoint.seat_bytes - 3 * 16,
              f'{record_bytes} = checkpoint {checkpoint.seat_bytes} minus three 16-byte weight_shape tensors')

        print('library')
        from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
        group = config['quantization_config']['config_groups']['group_0']
        scheme = QuantizationScheme(targets=group['targets'], weights=QuantizationArgs(**group['weights']))
        worst = 0.0
        mismatches = []
        for layer, expert in samples[::2]:
            tensors = record_of(checkpoint, layer, expert)
            gate_up, down = q4int.dequant_record(records[(layer, expert)], layout, schema)
            gate_f, up_f, down_f = q4int.dequant_fields(records[(layer, expert)], layout)
            ref = {p: library_weight(tensors, p, names, schema, scheme) for p in ('gate_proj', 'up_proj', 'down_proj')}
            for name, mine, theirs in (('gate', gate_up[:middle], ref['gate_proj']), ('up', gate_up[middle:], ref['up_proj']),
                                       ('down', down, ref['down_proj']), ('gate fields', gate_f, ref['gate_proj']),
                                       ('up fields', up_f, ref['up_proj']), ('down fields', down_f, ref['down_proj'])):
                if mine.shape != theirs.shape:
                    mismatches.append((layer, expert, name, 'shape', mine.shape, theirs.shape))
                    continue
                diff = float(np.abs(mine - theirs).max())
                worst = max(worst, diff)
                if not np.array_equal(mine.view(np.uint32), theirs.view(np.uint32)):
                    mismatches.append((layer, expert, name, int((mine != theirs).sum())))
        check('library', not mismatches, f'{len(samples[::2])} experts, both paths bit-equal to compressed-tensors decompress'
              if not mismatches else f'{mismatches[:4]}, max abs diff {worst}')

        print('positions')
        bad = []
        u8 = np.frombuffer
        for (layer, expert), record in list(records.items())[:6]:
            tensors = record_of(checkpoint, layer, expert)
            for _ in range(400):
                projection = rng.choice(['gate_proj', 'up_proj', 'down_proj'])
                n_rows, k_cols = (hidden, middle) if projection == 'down_proj' else (middle, hidden)
                n, k = int(rng.integers(n_rows)), int(rng.integers(k_cols))
                packed = u8(tensors[f'{projection}.{names["packed"]}'], dtype='<i4')
                zero = u8(tensors[f'{projection}.{names["zero_point"]}'], dtype='<i4').reshape(n_rows // 8, k_cols // 128)
                scale = u8(tensors[f'{projection}.{names["block_scale"]}'], dtype='<u2').reshape(n_rows, k_cols // 128)
                g, kk = divmod(k, 128)
                block, v = divmod(kk, 32)
                row = n + (middle if projection == 'up_proj' else 0)
                rows = 2 * middle if projection != 'down_proj' else hidden
                wf, sf, zf = ('w2', 's2', 'z2') if projection == 'down_proj' else ('w13', 's13', 'z13')
                wbyte = record[layout[wf]['offset'] + (g * rows + row) * 64 + block * 16 + v % 16]
                got_q = (wbyte >> 4) if v >= 16 else (wbyte & 15)
                zrows = rows // 2
                zbyte = record[layout[zf]['offset'] + g * zrows + row // 2]
                got_z = (zbyte >> 4) if row % 2 else (zbyte & 15)
                got_s = int.from_bytes(record[layout[sf]['offset'] + 2 * (g * rows + row):][:2], 'little')
                want_q = nibble(packed, n * k_cols + k)
                want_z = (int(zero[n // 8, g]) >> (4 * (n % 8))) & 15
                want_s = int(scale[n, g])
                if (got_q, got_z, got_s) != (want_q, want_z, want_s):
                    bad.append((layer, expert, projection, n, k, (got_q, got_z, got_s), (want_q, want_z, want_s)))
        check('positions', not bad, '2,400 (row, input) values: nibble, zero point, scale' if not bad else bad[:3])

        print('formats')
        nvfp4_ct = {f'{p}.{s}': {} for p in ('gate_proj', 'up_proj', 'down_proj')
                    for s in ('weight_packed', 'weight_scale', 'weight_global_scale', 'input_global_scale')}
        nvfp4_mo = {f'{p}.{s}': {} for p in ('gate_proj', 'up_proj', 'down_proj')
                    for s in ('weight', 'weight_scale', 'weight_scale_2', 'input_scale')}
        check('nvfp4 compressed-tensors', expert_format(nvfp4_ct)[0] == 'compressed-tensors' and backends.describe(nvfp4_ct)[0].NAME == 'nvfp4')
        check('nvfp4 modelopt', expert_format(nvfp4_mo)[0] == 'modelopt' and backends.describe(nvfp4_mo)[0].NAME == 'nvfp4')
        check('q4int transform', transform_for(schema) == q4int.TRANSFORM)
        tensors = record_of(checkpoint, 0, 0)
        tensors[f'down_proj.{names["shape"]}'] = np.array([hidden, middle + 1], dtype='<i8').tobytes()
        try:
            q4int.kernel_ready([tensors], schema)
            check('wrong weight_shape refused', False, 'accepted')
        except ValueError as error:
            check('wrong weight_shape refused', True, str(error)[:80])

        if args.layer_store:
            print('layer_store')
            source = check_source_header(args.header, ranking, checkpoint) if args.header else None
            store = LayerStore(args.layer_store, ranking, source['header_sha256'] if source else None,
                               transform=transform_for(schema))
            try:
                check('store transform', store.transform == q4int.TRANSFORM, store.transform)
                check('store layout', store.layout == layout and store.header['record_bytes'] == record_bytes)
                bad = []
                buffer = np.empty(store.stride, dtype=np.uint8)
                for layer in range(ranking.layers):
                    for expert in sorted({0, ranking.experts - 1, int(rng.integers(ranking.experts))}):
                        store.read_into(layer, int(store.positions[layer, expert]), 1, buffer)
                        back = inverse_record(buffer.tobytes()[:record_bytes], store.layout, schema)
                        want = record_of(checkpoint, layer, expert)
                        if back != want:
                            bad.append((layer, expert, [k for k in want if back.get(k) != want[k]][:3]))
                check('layer_store', not bad, '3 experts x 40 layers invert to the checkpoint bytes' if not bad else bad[:3])
            finally:
                store.close()
    print('PASS' if not FAILED else f'FAIL: {FAILED}')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
