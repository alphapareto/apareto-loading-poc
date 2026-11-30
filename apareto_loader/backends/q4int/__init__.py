"""q4int experts (compressed-tensors pack-quantized: asymmetric, bf16 scale and 4-bit zero point per 128 inputs) on
sm_80 and newer: Triton kernels with bf16 activations (W4A16) on the GPU, an AVX2 kernel with int8 activations for
CPU-served experts. Interface: apareto_loader/backends/base.py."""
from .format import NAME, TRANSFORM
from .layout import FIELDS, checkpoint_fields, dequant_host_record, field_shapes, kernel_ready

GPU = "compute capability 8.0 or newer (Ampere and later): Triton kernels"
# vLLM builds its own q4int MoE kernel for the placeholder layer; Marlin is what it selects on sm_80+ by itself.
VLLM_MOE_BACKEND = "marlin"
HOST_FIELDS = ("w13", "s13", "z13", "w2", "s2", "z2")
CPU_OFFSET_FIELDS = ("w13", "s13", "z13", "w2", "s2", "z2")
# Without a host table the decode kernels compile their bank-only variant (HAS_HOST False): wide loads, about 2.5 times
# faster per layer; an expert without a bank slot gives zero.
BANK_ONLY_DECODE = True


def supports(capability):
    return tuple(capability) >= (8, 0)


def prebuild():
    """Nothing ahead of time: the Triton kernels compile at the first boot, before CUDA-graph capture."""


def layer_constants(checkpoint, ranking):
    """No per-layer constants: activations stay bf16, and every scale lives in the record."""
    return None


def __getattr__(name):
    # The Compute and its dependencies load when the server binds the backend, not when its layout is read.
    if name == "Compute":
        from .engine import Compute
        return Compute
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
