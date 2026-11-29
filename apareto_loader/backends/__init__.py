"""Expert backends: the code that depends on the experts' weight format and the GPU that computes them.

Everything else in apareto_loader (stores, bank bookkeeping, selection, paging, the rescue rule, the vLLM plugin) is
shared and reaches the format only through the interface in base.py. A backend is named for the weight format it
serves and declares the GPUs it runs on (GPU, supports()); it is chosen from the checkpoint's expert tensors, never
from the checkpoint's name or producer, and bound once at boot.

    nvfp4   NVFP4 experts (E2M1 values, FP8 scale per 16 values, FP32 global scale); FlashInfer CUTLASS on SM120
    q4int   Q4INT experts (asymmetric, bf16 scale and 4-bit zero point per 128 values); Triton kernels, sm_80 and newer

Which backend reads a checkpoint, and which wrote a layer store, is decided from the backends' descriptors
(backends/<name>/format.py: tensor suffixes, dtypes and shapes, the transform name). Only the chosen backend's
package is imported, and its Compute (the kernels and their dependencies) only when the server binds it.
"""
from importlib import import_module

from . import base

NAMES = ("nvfp4", "q4int")


def descriptor(name):
    """The backend's format descriptor; does not import the backend's record transform or kernels."""
    if name not in NAMES:
        raise ValueError(f"Unknown expert backend {name!r}; known: {', '.join(NAMES)}")
    return base.check_descriptor(import_module(f"{__name__}.{name}.format"), name)


def describe(schema):
    """(descriptor, format name, {role: tensor suffix}) for a checkpoint's (or store header's) expert tensor schema."""
    matched = []
    for name in NAMES:
        found = base.match_format(descriptor(name).FORMATS, schema)
        if found:
            matched.append((descriptor(name), *found))
    if len(matched) != 1:
        suffixes = sorted({name.split(".", 1)[1] for name in schema if "." in name})
        raise ValueError(f"Expert tensor layout matched {[m[1] for m in matched] or 'nothing'}: {suffixes}")
    return matched[0]


def expert_format(schema):
    """(format name, {role: tensor suffix}) of this checkpoint or store header."""
    return describe(schema)[1:]


def validate(schema):
    """Refuse a schema its backend's arithmetic does not read exactly (tensor names, dtypes, shapes)."""
    found, _, names = describe(schema)
    found.validate(schema, names)
    return found


def by_name(name):
    descriptor(name)
    return base.check(import_module(f"{__name__}.{name}"))


def for_schema(schema):
    """The backend for a checkpoint's (or store header's) expert tensor schema, after validating the schema."""
    return by_name(validate(schema).NAME)


def for_transform(transform):
    """The backend whose layer-store records carry this transform."""
    for name in NAMES:
        if descriptor(name).TRANSFORM == transform:
            return by_name(name)
    raise ValueError(f"No backend writes layer-store transform {transform!r}")


def check_device(backend, device=None):
    """Refuse a GPU the backend's kernels do not run on."""
    import torch
    capability = torch.cuda.get_device_capability(device)
    if not backend.supports(capability):
        raise RuntimeError(f"Expert backend {backend.NAME} does not run on compute capability "
                           f"{capability[0]}.{capability[1]} ({backend.GPU})")
    return capability
