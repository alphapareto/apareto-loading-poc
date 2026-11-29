"""Expert backends: the code that depends on the experts' weight format and the GPU that computes them.

Everything else in apareto_loader (stores, bank bookkeeping, selection, paging, the rescue rule, the vLLM plugin) is
shared and reaches the format only through the interface in base.py. A backend is named for the weight format it
serves and declares the GPUs it runs on (GPU, supports()); it is chosen from the checkpoint's expert tensors, never
from the checkpoint's name or producer, and bound once at boot.

    nvfp4   NVFP4 experts (E2M1 values, FP8 scale per 16 values, FP32 global scale); FlashInfer CUTLASS on SM120
    q4int    q4int experts (asymmetric, bf16 scale and 4-bit zero point per 128 values); Triton kernels, sm_80 and newer
"""
from importlib import import_module

from apareto_loader.store import expert_format

# store.EXPERT_FORMATS name -> backend package
BY_FORMAT = {"compressed-tensors": "nvfp4", "modelopt": "nvfp4", "compressed-tensors-int4": "q4int"}
NAMES = ("nvfp4", "q4int")


def by_name(name):
    if name not in NAMES:
        raise ValueError(f"Unknown expert backend {name!r}; known: {', '.join(NAMES)}")
    from .base import check
    return check(import_module(f"{__name__}.{name}"))


def for_schema(schema):
    """The backend for a checkpoint's (or store header's) expert tensor schema."""
    return by_name(BY_FORMAT[expert_format(schema)[0]])


def for_transform(transform):
    """The backend whose layer-store records carry this transform."""
    for name in NAMES:
        backend = by_name(name)
        if backend.TRANSFORM == transform:
            return backend
    raise ValueError(f"No backend writes layer-store transform {transform!r}")


def check_device(backend, device=None):
    """Refuse a GPU the backend's kernels do not run on."""
    import torch
    capability = torch.cuda.get_device_capability(device)
    if not backend.supports(capability):
        raise RuntimeError(f"Expert backend {backend.NAME} does not run on compute capability "
                           f"{capability[0]}.{capability[1]} ({backend.GPU})")
    return capability
