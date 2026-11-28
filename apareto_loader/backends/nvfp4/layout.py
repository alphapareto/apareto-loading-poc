"""NVFP4 experts: the kernel-ready record as the FlashInfer CUTLASS pool consumes it.

w13 as [up, gate] (FlashInfer's order; the checkpoint stores gate then up), E2M1 values two per byte; block scales
FP8 E4M3, one per 16 values, swizzled into 128x4 tiles; the per-tensor global scales kept verbatim (the gate's for
w13; compressed-tensors' weight_global_scale divides, modelopt's weight_scale_2 multiplies: prefill_weights.py).
"""
import numpy as np

from apareto_loader.store import expert_format

TRANSFORM = "flashinfer_cutlass_nvfp4_v1: w13 [up,gate]; block scales swizzle 128x4; global13 = gate global"
# Kernel-ready fields in record order: name, dtype, element bytes.
FIELDS = (("w13", "uint8", 1), ("w2", "uint8", 1), ("s13", "float8_e4m3fn", 1),
          ("s2", "float8_e4m3fn", 1), ("global13", "float32", 4), ("global2", "float32", 4))


def field_shapes(schema):
    packed = expert_format(schema)[1]["packed"]
    middle, packed_hidden = schema[f"gate_proj.{packed}"]["shape"]
    hidden = packed_hidden * 2
    pad = lambda value, to: (value + to - 1) // to * to
    return {"w13": [2 * middle, hidden // 2], "w2": [hidden, middle // 2],
            "s13": [pad(2 * middle, 128), pad(hidden // 16, 4)], "s2": [pad(hidden, 128), pad(middle // 16, 4)],
            "global13": [], "global2": []}


def kernel_ready(records, schema):
    """Checkpoint records -> {field: uint8 [experts, field bytes]} (FlashInfer's native preparation, prefill_weights.py)."""
    import torch
    from .prefill_weights import HostWeights
    host = HostWeights.from_records(records, schema)
    return {name: getattr(host, name).contiguous().view(torch.uint8).reshape(len(records), -1).numpy()
            for name, _, _ in FIELDS}


def checkpoint_fields(record, layout, schema):
    """Checkpoint-layout fields from one kernel-ready record (round-trip check)."""
    fields = expert_format(schema)[1]
    packed, block, glob = fields["packed"], fields["block_scale"], fields["global_scale"]
    middle, packed_hidden = schema[f"gate_proj.{packed}"]["shape"]
    hidden = packed_hidden * 2
    def field(name):
        f = layout[name]
        return np.frombuffer(record, dtype=np.uint8, count=f["nbytes"], offset=f["offset"])
    def unswizzle(raw, rows, columns, padded_rows, padded_columns):
        tiles = raw.reshape(padded_rows // 128, padded_columns // 4, 32, 4, 4)
        return tiles.transpose(0, 3, 2, 1, 4).reshape(padded_rows, padded_columns)[:rows, :columns]
    w13 = field("w13").reshape(2 * middle, hidden // 2)
    s13 = unswizzle(field("s13"), 2 * middle, hidden // 16, *layout["s13"]["shape"])
    s2 = unswizzle(field("s2"), hidden, middle // 16, *layout["s2"]["shape"])
    return {f"gate_proj.{packed}": w13[middle:].tobytes(), f"up_proj.{packed}": w13[:middle].tobytes(),
            f"down_proj.{packed}": field("w2").tobytes(),
            f"gate_proj.{block}": s13[middle:].tobytes(), f"up_proj.{block}": s13[:middle].tobytes(),
            f"down_proj.{block}": s2.tobytes(),
            f"gate_proj.{glob}": field("global13").tobytes(),
            f"down_proj.{glob}": field("global2").tobytes()}


_E2M1 = None


def dequant_record(address, layout):
    """fp64 (w13 [2F, H] as [up; gate], w2 [H, F]) of the record at a host address, from the stored bytes: the
    unswizzle of checkpoint_fields, independent of the kernels' scale-offset arithmetic."""
    import ctypes
    global _E2M1
    if _E2M1 is None:
        _E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])

    def raw(name):
        f = layout[name]
        return np.frombuffer(ctypes.string_at(address + f['offset'], f['nbytes']), dtype=np.uint8)

    def e4m3(x):
        x = x.astype(np.int64)
        e, m = (x >> 3) & 0xF, x & 7
        return np.where((x & 0x7F) == 0x7F, 0.0, np.where(e == 0, m * 2.0 ** -9, (1 + m / 8) * 2.0 ** (e - 7)))

    def matrix(packed, scales, rows, cols):
        q = raw(packed).reshape(rows, cols // 2)
        w = np.empty((rows, cols))
        w[:, 0::2], w[:, 1::2] = _E2M1[q & 15], _E2M1[q >> 4]
        pr, pc = layout[scales]['shape']
        s = raw(scales).reshape(pr // 128, pc // 4, 32, 4, 4).transpose(0, 3, 2, 1, 4).reshape(pr, pc)[:rows, :cols // 16]
        return w * np.repeat(e4m3(s), 16, axis=1)

    rows13, cols13 = layout['w13']['shape'][0], layout['w13']['shape'][1] * 2
    rows2, cols2 = layout['w2']['shape'][0], layout['w2']['shape'][1] * 2
    g13 = raw('global13').view(np.float32)[0]
    g2 = raw('global2').view(np.float32)[0]
    return matrix('w13', 's13', rows13, cols13) / g13, matrix('w2', 's2', rows2, cols2) / g2


def dequant_host_record(address, layout):
    """fp64 (gate [F, H], up [F, H], down [H, F]) of the record at a host address."""
    w13, w2 = dequant_record(address, layout)
    middle = w13.shape[0] // 2
    return w13[middle:], w13[:middle], w2
