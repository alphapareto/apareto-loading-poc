"""q4int experts (compressed-tensors "pack-quantized", asymmetric, groups of 128): the kernel-ready record.

Checkpoint layout, per projection with N output rows and K inputs (gate/up: N 512, K 2048; down: N 2048, K 512):
  weight_packed      int32 [N, K/8]     value k of row n is nibble k % 8 of word k / 8 (low nibble first)
  weight_scale       bf16  [N, K/128]
  weight_zero_point  int32 [N/8, K/128] zero point of row n is nibble n % 8 of word n / 8
  weight_shape       int64 [2]          (N, K)
  w(n, k) = (q(n, k) - z(n, k / 128)) * s(n, k / 128), the subtraction exact and the product rounded to bf16, as
  compressed-tensors dequantizes.

Kernel-ready record (transform int4_kr_v2), one expert, fields in this order, each 256-byte aligned:
  w13  uint8 [G13, 2M, 64]   gate rows 0..M-1, then up rows M..2M-1 (M = 512, G13 = 2048 / 128)
  w2   uint8 [G2, H, 64]     down (H = 2048, G2 = 512 / 128)
  s13  bf16  [G13, 2M]       s2 bf16 [G2, H]
  z13  uint8 [G13, M]        z2 uint8 [G2, H / 2]   zero points of rows 2i (low nibble) and 2i + 1 (high nibble)
Group-major: all rows of one group of 128 inputs are contiguous, so a GEMV reads each group's activations once
and the weights as one stream. Inside a row's 64 bytes of a group, four blocks of 16 bytes each hold 32 values,
byte j of a block holding value j (low nibble) and value j + 16 (high nibble); one mask or one shift then yields 16
consecutive values (the CPU's integer dot needs no shuffle). Same bytes as the checkpoint, reordered; the
weight_shape tensors are checked at build time and not stored.
"""
import numpy as np

from apareto_loader.store import expert_format

TRANSFORM = "int4_kr_v2: group-major [G,N,64]; w13 [gate,up]; nibbles j|j+16 per 16-byte block; zero points 2 rows/byte"
GROUP = 128
# name, dtype, element bytes
FIELDS = (("w13", "uint8", 1), ("w2", "uint8", 1), ("s13", "bfloat16", 2), ("s2", "bfloat16", 2),
          ("z13", "uint8", 1), ("z2", "uint8", 1))


def geometry(schema, names):
    """(hidden H, middle M) from the checkpoint schema; checks every projection's tensors agree with it."""
    middle, words = schema[f"gate_proj.{names['packed']}"]["shape"]
    hidden = words * 8
    want = {"gate_proj": (middle, hidden), "up_proj": (middle, hidden), "down_proj": (hidden, middle)}
    for projection, (n, k) in want.items():
        got = {role: schema[f"{projection}.{names[role]}"]["shape"] for role in ("packed", "block_scale", "zero_point")}
        if (got["packed"] != [n, k // 8] or got["block_scale"] != [n, k // GROUP]
                or got["zero_point"] != [n // 8, k // GROUP] or k % GROUP or n % 8):
            raise ValueError(f"q4int {projection} tensors {got} do not fit ({n}, {k}) with groups of {GROUP}")
    return hidden, middle


def field_shapes(schema):
    return shapes_for(*geometry(schema, expert_format(schema)[1]))


def shapes_for(hidden, middle):
    g13, g2 = hidden // GROUP, middle // GROUP
    return {"w13": [g13, 2 * middle, 64], "w2": [g2, hidden, 64], "s13": [g13, 2 * middle], "s2": [g2, hidden],
            "z13": [g13, middle], "z2": [g2, hidden // 2]}


# -- checkpoint <-> kernel-ready, one projection at a time (leading expert axis) --------------------------------

def _values(packed):
    """int32 [E, N, K/8] -> uint8 values [E, N, K]."""
    b = np.ascontiguousarray(packed).view(np.uint8)                  # little-endian: byte i holds values 2i, 2i + 1
    return np.stack((b & 15, b >> 4), axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 8)


def _pack_words(values):
    """inverse of _values."""
    v = values.reshape(*values.shape[:-1], values.shape[-1] // 2, 2)
    return np.ascontiguousarray(v[..., 0] | (v[..., 1] << 4)).view(np.int32)


def weights_to_kr(packed):
    """int32 [E, N, K/8] -> uint8 [E, G, N, 64]."""
    e, n, k = packed.shape[0], packed.shape[1], packed.shape[2] * 8
    v = _values(packed).reshape(e, n, k // GROUP, 4, 2, 16)           # [E, N, G, block, half, j]: value 32b + 16h + j
    kr = v[..., 0, :] | (v[..., 1, :] << 4)                           # [E, N, G, block, 16]
    return np.ascontiguousarray(kr.transpose(0, 2, 1, 3, 4)).reshape(e, k // GROUP, n, 64)


def weights_from_kr(kr):
    e, g, n, _ = kr.shape
    b = kr.reshape(e, g, n, 4, 16)
    v = np.stack((b & 15, b >> 4), axis=-2)                           # [E, G, N, block, half, j]
    return _pack_words(np.ascontiguousarray(v.transpose(0, 2, 1, 3, 4, 5)).reshape(e, n, g * GROUP))


def zeros_to_kr(zero_point):
    """int32 [E, N/8, G] -> uint8 [E, G, N/2] (rows 2i low nibble, 2i + 1 high nibble)."""
    e, n8, g = zero_point.shape
    b = np.ascontiguousarray(zero_point).view(np.uint8).reshape(e, n8, g, 4)   # byte c of word: rows 8w + 2c, 8w + 2c + 1
    return np.ascontiguousarray(b.transpose(0, 2, 1, 3)).reshape(e, g, n8 * 4)


def zeros_from_kr(kr):
    e, g, n2 = kr.shape
    return np.ascontiguousarray(kr.reshape(e, g, n2 // 4, 4).transpose(0, 2, 1, 3)).view(np.int32).reshape(e, n2 // 4, g)


def zero_nibbles(zero_point):
    """int32 [E, N/8, G] -> uint8 [E, N, G], the checkpoint's zero point per (row, group)."""
    e, n8, g = zero_point.shape
    w = np.ascontiguousarray(zero_point.transpose(0, 2, 1))           # [E, G, N/8]
    shifts = np.arange(8, dtype=np.int32) * 4
    return ((w[..., None] >> shifts) & 15).astype(np.uint8).reshape(e, g, n8 * 8).transpose(0, 2, 1)


# -- records ----------------------------------------------------------------------------------------------------

def kernel_ready(records, schema):
    """Checkpoint records (per expert: {suffix: bytes}) -> {field: uint8 [E, field bytes]} in FIELDS order."""
    names = expert_format(schema)[1]
    hidden, middle = geometry(schema, names)
    count = len(records)
    def stack(projection, role, dtype):
        field = schema[f"{projection}.{names[role]}"]
        return np.stack([np.frombuffer(r[f"{projection}.{names[role]}"], dtype=dtype).reshape(field["shape"])
                         for r in records])
    for projection, nk in (("gate_proj", (middle, hidden)), ("up_proj", (middle, hidden)), ("down_proj", (hidden, middle))):
        shapes = stack(projection, "shape", "<i8")
        if not (shapes == np.array(nk)).all():
            raise ValueError(f"{projection}.weight_shape differs from ({nk[0]}, {nk[1]}) in some record")
    out = {}
    w = {p: stack(p, "packed", "<i4") for p in ("gate_proj", "up_proj", "down_proj")}
    s = {p: stack(p, "block_scale", "<u2") for p in ("gate_proj", "up_proj", "down_proj")}   # bf16 bits
    z = {p: stack(p, "zero_point", "<i4") for p in ("gate_proj", "up_proj", "down_proj")}
    out["w13"] = np.concatenate((weights_to_kr(w["gate_proj"]), weights_to_kr(w["up_proj"])), axis=2)
    out["w2"] = weights_to_kr(w["down_proj"])
    out["s13"] = np.ascontiguousarray(np.concatenate((s["gate_proj"], s["up_proj"]), axis=1).transpose(0, 2, 1))
    out["s2"] = np.ascontiguousarray(s["down_proj"].transpose(0, 2, 1))
    out["z13"] = np.concatenate((zeros_to_kr(z["gate_proj"]), zeros_to_kr(z["up_proj"])), axis=2)
    out["z2"] = zeros_to_kr(z["down_proj"])
    shapes = shapes_for(hidden, middle)
    for name, _, _ in FIELDS:
        if list(out[name].shape[1:]) != shapes[name]:
            raise AssertionError(f"{name}: {out[name].shape[1:]} != {shapes[name]}")
    return {name: np.ascontiguousarray(out[name]).view(np.uint8).reshape(count, -1) for name, _, _ in FIELDS}


def checkpoint_fields(record, layout, schema):
    """One kernel-ready record -> checkpoint tensors {suffix: bytes} (round-trip check; weight_shape included)."""
    names = expert_format(schema)[1]
    hidden, middle = geometry(schema, names)
    shapes = shapes_for(hidden, middle)
    dtypes = {"uint8": np.uint8, "bfloat16": np.uint16}
    def field(name):
        f = layout[name]
        return np.frombuffer(record, dtype=dtypes[f["dtype"]], count=f["nbytes"] // np.dtype(dtypes[f["dtype"]]).itemsize,
                             offset=f["offset"]).reshape(1, *shapes[name])
    w13, w2, s13, s2, z13, z2 = (field(n) for n in ("w13", "w2", "s13", "s2", "z13", "z2"))
    m = middle
    parts = {"gate_proj": (w13[:, :, :m], s13[:, :, :m], z13[:, :, :m // 2], (m, hidden)),
             "up_proj": (w13[:, :, m:], s13[:, :, m:], z13[:, :, m // 2:], (m, hidden)),
             "down_proj": (w2, s2, z2, (hidden, m))}
    out = {}
    for projection, (w, s, z, nk) in parts.items():
        out[f"{projection}.{names['packed']}"] = weights_from_kr(np.ascontiguousarray(w))[0].tobytes()
        out[f"{projection}.{names['block_scale']}"] = np.ascontiguousarray(s[0].T).tobytes()
        out[f"{projection}.{names['zero_point']}"] = zeros_from_kr(np.ascontiguousarray(z))[0].tobytes()
        out[f"{projection}.{names['shape']}"] = np.array(nk, dtype="<i8").tobytes()
    return out


# -- reference arithmetic (tests and the numerics probe) ---------------------------------------------------------

def bf16_to_f32(bits):
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    """Round to nearest even, as torch's float -> bfloat16 conversion (finite inputs)."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def dequant_checkpoint(packed, scale_bits, zero_point):
    """One projection from checkpoint tensors (no expert axis) -> float32 [N, K] holding bf16 values, rounded as
    compressed-tensors does: (q - z) exact, times the bf16 scale, rounded to bf16."""
    q = _values(packed[None])[0].astype(np.float32)                    # [N, K]
    z = zero_nibbles(zero_point[None])[0].astype(np.float32)           # [N, G]
    s = bf16_to_f32(scale_bits)                                        # [N, G]
    n, k = q.shape
    w = (q.reshape(n, k // GROUP, GROUP) - z[..., None]) * s[..., None]
    return bf16_to_f32(f32_to_bf16(w.reshape(n, k)))


def dequant_record(record, layout, schema):
    """One kernel-ready record -> float32 (gate_up [2M, H], down [H, M]) holding the bf16 weights, through the
    checkpoint tensors (checkpoint_fields)."""
    names = expert_format(schema)[1]
    t = checkpoint_fields(record, layout, schema)
    def proj(p):
        hdr = schema[f"{p}.{names['packed']}"]["shape"]
        packed = np.frombuffer(t[f"{p}.{names['packed']}"], dtype="<i4").reshape(hdr)
        scale = np.frombuffer(t[f"{p}.{names['block_scale']}"], dtype="<u2").reshape(schema[f"{p}.{names['block_scale']}"]["shape"])
        zp = np.frombuffer(t[f"{p}.{names['zero_point']}"], dtype="<i4").reshape(schema[f"{p}.{names['zero_point']}"]["shape"])
        return dequant_checkpoint(packed, scale, zp)
    return np.concatenate((proj("gate_proj"), proj("up_proj"))), proj("down_proj")


def dequant_fields(record, layout):
    """One kernel-ready record -> float32 (gate [M, H], up [M, H], down [H, M]) holding the bf16 weights, read from
    the record's own fields (the layout formula above, without the checkpoint tensors)."""
    def field(name, dtype):
        f = layout[name]
        return np.frombuffer(record, dtype=dtype, count=f["nbytes"] // np.dtype(dtype).itemsize,
                             offset=f["offset"]).reshape(f["shape"])
    def matrix(w, s, z):
        g, n, _ = w.shape
        blocks = w.reshape(g, n, 4, 16)
        q = np.concatenate((blocks & 15, blocks >> 4), axis=-1).reshape(g, n, GROUP).astype(np.float32)   # value 32b + j
        zn = np.stack((z & 15, z >> 4), axis=-1).reshape(g, n).astype(np.float32)
        v = (q - zn[..., None]) * bf16_to_f32(s)[..., None]                                              # [G, N, 128]
        return bf16_to_f32(f32_to_bf16(v.transpose(1, 0, 2).reshape(n, g * GROUP)))
    gu = matrix(field("w13", np.uint8), field("s13", "<u2"), field("z13", np.uint8))
    middle = gu.shape[0] // 2
    return gu[:middle], gu[middle:], matrix(field("w2", np.uint8), field("s2", "<u2"), field("z2", np.uint8))


def dequant_host_record(address, layout):
    """fp64 (gate [M, H], up [M, H], down [H, M]) of the record at a host address."""
    import ctypes
    size = max(f["offset"] + f["nbytes"] for f in layout.values())
    gate, up, down = dequant_fields(ctypes.string_at(address, size), layout)
    return gate.astype(np.float64), up.astype(np.float64), down.astype(np.float64)
