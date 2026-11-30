"""NVFP4 experts on SM120 (RTX 50-series): FlashInfer CUTLASS fused MoE with FP4 activations (W4A4) on the GPU, an
AVX2 kernel with int8 activations for CPU-served experts. Interface: apareto_loader/backends/base.py."""
import numpy as np

from . import format
from .format import NAME, TRANSFORM
from .layout import FIELDS, checkpoint_fields, dequant_host_record, field_shapes, kernel_ready

GPU = "SM120 (compute capability 12.0): the MoE kernel is FlashInfer's SM120 CUTLASS module"
VLLM_MOE_BACKEND = "flashinfer_cutlass"
HOST_FIELDS = ("w13", "s13", "w2", "s2")
CPU_OFFSET_FIELDS = ("w13", "s13", "w2", "s2", "global13", "global2")
# The slot kernel costs the same with or without a host table, and without one it does not check for a missing
# slot: the table stays in every call.
BANK_ONLY_DECODE = False


def supports(capability):
    return tuple(capability) == (12, 0)


def prebuild():
    """The patched FlashInfer MoE module (moe_slots.py), a JIT build of several minutes."""
    from . import moe_slots
    moe_slots.load()


def layer_constants(checkpoint, ranking):
    """[layers, 2]: per layer the smallest input-global scale of gate/up and of down (the FP4 activation scales)."""
    input_suffix = format.names(checkpoint.schema)[1]['input_scale']
    constants = []
    for layer in range(ranking.layers):
        scales = {projection: np.array([np.frombuffer(checkpoint.read_tensor(layer, expert,
            projection + '.' + input_suffix), dtype='<f4')[0] for expert in range(ranking.experts)])
                  for projection in ('gate_proj', 'up_proj', 'down_proj')}
        constants.append([float(min(scales['gate_proj'].min(), scales['up_proj'].min())),
                          float(scales['down_proj'].min())])
    return constants


def __getattr__(name):
    # The Compute and its dependencies load when the server binds the backend, not when its layout is read.
    if name == "Compute":
        from .engine import Compute
        return Compute
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
