"""Q4INT descriptor: the checkpoint representation this backend reads and the check that a schema is it.
Standard library only (apareto_loader/backends/base.py)."""
from .. import base

NAME = "q4int"
TRANSFORM = "int4_kr_v2: group-major [G,N,64]; w13 [gate,up]; nibbles j|j+16 per 16-byte block; zero points 2 rows/byte"
# compressed-tensors "pack-quantized", asymmetric, groups of 128 along the input: eight 4-bit values per int32 word,
# a bf16 scale and a 4-bit zero point per (row, group). No activation scale.
FORMATS = {
    "compressed-tensors-int4": {"packed": "weight_packed", "block_scale": "weight_scale",
                                 "zero_point": "weight_zero_point", "shape": "weight_shape"},
}
# What the arithmetic reads the bytes as. A scale stored as FP16 or FP32, or values packed in another word size,
# would be read as different numbers without any error, so nothing else is accepted.
DTYPES = {"packed": "I32", "block_scale": "BF16", "zero_point": "I32", "shape": "I64"}
GROUP = 128


def names(schema):
    found = base.match_format(FORMATS, schema)
    if not found:
        raise ValueError("Not a Q4INT expert schema")
    return found


def geometry(schema, roles):
    """(hidden H, middle M) from the gate projection's packed tensor."""
    middle, words = schema[f"gate_proj.{roles['packed']}"]["shape"]
    return words * 8, middle


def validate(schema, roles):
    try:
        hidden, middle = geometry(schema, roles)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Expert backend {NAME}: gate_proj.{roles['packed']} must be a [rows, inputs / 8] tensor") from error
    expected = {}
    for projection, (n, k) in (("gate_proj", (middle, hidden)), ("up_proj", (middle, hidden)),
                               ("down_proj", (hidden, middle))):
        if k % GROUP or n % 8:
            raise ValueError(f"Expert backend {NAME}: {projection} is ({n}, {k}); it needs inputs in groups of "
                             f"{GROUP} and rows in multiples of 8")
        expected[projection, "packed"] = (DTYPES["packed"], [n, k // 8])
        expected[projection, "block_scale"] = (DTYPES["block_scale"], [n, k // GROUP])
        expected[projection, "zero_point"] = (DTYPES["zero_point"], [n // 8, k // GROUP])
        expected[projection, "shape"] = (DTYPES["shape"], [2])
    base.validate_tensors(NAME, schema, roles, expected)
