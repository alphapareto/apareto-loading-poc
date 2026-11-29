"""NVFP4 descriptor: the checkpoint representations this backend reads and the check that a schema is one of them.
Standard library only (apareto_loader/backends/base.py)."""
from .. import base

NAME = "nvfp4"
TRANSFORM = "flashinfer_cutlass_nvfp4_v1: w13 [up,gate]; block scales swizzle 128x4; global13 = gate global"
# The two NVFP4 builds of this model carry byte-identical expert payloads under different suffixes. Detection is on
# the suffix set the checkpoint actually has, never on config.json's quant_method, so a store header alone is enough
# to name its own fields.
FORMATS = {
    "compressed-tensors": {"packed": "weight_packed", "block_scale": "weight_scale",
                           "global_scale": "weight_global_scale", "input_scale": "input_global_scale"},
    "modelopt": {"packed": "weight", "block_scale": "weight_scale",
                 "global_scale": "weight_scale_2", "input_scale": "input_scale"},
}
# How the per-tensor global scale enters dequantization: modelopt's weight_scale_2 MULTIPLIES where
# compressed-tensors' weight_global_scale DIVIDES, and the two are near-reciprocals. Getting this backwards does not
# crash -- it produces weights 9 orders of magnitude too large that still correlate 0.9998 with the truth, so it
# must never be inferred.
SCALE_CONVENTION = {"compressed-tensors": "divide", "modelopt": "multiply"}
# What the arithmetic reads the bytes as: E2M1 values two per byte, one FP8 E4M3 scale per 16 values, FP32 scalars.
DTYPES = {"packed": "U8", "block_scale": "F8_E4M3", "global_scale": "F32", "input_scale": "F32"}
BLOCK = 16


def names(schema):
    found = base.match_format(FORMATS, schema)
    if not found:
        raise ValueError("Not an NVFP4 expert schema")
    return found


def geometry(schema, roles):
    """(hidden H, middle M) from the gate projection's packed tensor."""
    middle, packed_hidden = schema[f"gate_proj.{roles['packed']}"]["shape"]
    return packed_hidden * 2, middle


def validate(schema, roles):
    try:
        hidden, middle = geometry(schema, roles)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Expert backend {NAME}: gate_proj.{roles['packed']} must be a [rows, inputs / 2] tensor") from error
    expected = {}
    for projection, (n, k) in (("gate_proj", (middle, hidden)), ("up_proj", (middle, hidden)),
                               ("down_proj", (hidden, middle))):
        if k % BLOCK:
            raise ValueError(f"Expert backend {NAME}: {projection} has {k} inputs, not a multiple of {BLOCK}")
        expected[projection, "packed"] = (DTYPES["packed"], [n, k // 2])
        expected[projection, "block_scale"] = (DTYPES["block_scale"], [n, k // BLOCK])
        expected[projection, "global_scale"] = (DTYPES["global_scale"], [1])
        expected[projection, "input_scale"] = (DTYPES["input_scale"], [1])
    base.validate_tensors(NAME, schema, roles, expected)
