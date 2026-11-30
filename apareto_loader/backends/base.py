"""The interface every expert backend package provides (backends/<name>/__init__.py exports these names).

A backend has two parts. backends/<name>/format.py is its descriptor: plain data and a schema check, importable
without the backend's compute dependencies, so that naming a checkpoint's or a layer store's backend never loads
another backend's kernels. The package itself adds the record transform and, loaded on first use, the Compute.

Descriptor (backends/<name>/format.py; standard library only)
  NAME, TRANSFORM        as below
  FORMATS                {format name: {role: tensor suffix}}: the checkpoint representations the backend reads,
                         recognised by their suffix set
  validate(schema, names)
                         refuse a checkpoint schema whose tensors are not exactly what the backend's arithmetic
                         reads: every projection's tensor names, safetensors dtypes and shapes. A representation
                         the backend does not read is refused, never converted or reinterpreted.

The backend is resolved once, at boot, from the checkpoint (backends.for_schema); the bank engine then owns one
Compute and calls its bound methods. Shared code never branches on the format, and nothing re-resolves per call:
the decode CUDA graphs capture the backend's kernels directly.

Identity
  NAME                   package name, e.g. "nvfp4"
  GPU                    one line: which GPUs the kernels run on
  supports(capability)   True if the kernels run on this (major, minor) compute capability

Layer-store record (built once by setup/build_stores.sh; read verbatim by the GPU bank, the host tier and the CPU)
  TRANSFORM              the transform name a layer-store header carries
  FIELDS                 ((name, dtype, element bytes), ...) in record order; dtypes are torch dtype names
  field_shapes(schema)   {name: shape} for this checkpoint's expert schema
  kernel_ready(records, schema)
                         checkpoint records (per expert {suffix: bytes}) -> {name: uint8 [experts, field bytes]}
  checkpoint_fields(record, layout, schema)
                         one record -> the checkpoint's tensors {suffix: bytes} (the round-trip check)
  dequant_host_record(address, layout)
                         fp64 (gate [M, H], up [M, H], down [H, M]) of the record at a host address (references)

Setup
  prebuild()             build the kernels that would otherwise compile at the first boot (setup/install.sh)

Serving
  VLLM_MOE_BACKEND       vLLM's --moe-backend for the checkpoint's native MoE layers, which hold a one-expert
                         placeholder only (the bank computes every routed expert)
  HOST_FIELDS            record fields whose host addresses the paged-decode host table carries, "w13" first
  CPU_OFFSET_FIELDS      record fields whose offsets the CPU-expert server is given, in its order
  BANK_ONLY_DECODE       True if Compute.run's decode is faster with host=None, and then computes an expert without
                         a bank slot as zero; paged decode then drops the host table where no such expert can reach it
                         (BankEngine.decide_gpu_host). False keeps the table in every call
  layer_constants(checkpoint, ranking)
                         per-layer values read from the checkpoint at boot (None when the format needs none)
  cpu_kernels/           expert_cpu.h and expert_gpu.cuh: the arithmetic of the CPU-served experts and of their GPU
                         fallback (interface: apareto_loader/vllm027/cpu_experts_src/expert_backend.h)
  Compute(layout, constants, layers, experts, max_tokens, device)
                         a torch.nn.Module the bank engine owns, holding the backend's GPU state (the package
                         loads it on first use, so that reading layouts does not need the kernels' dependencies):
      fill_placeholder(name, tensor)   initial contents of a bank field (unreachable slots stay finite)
      load_kernels()                   build / load the kernels (once, at boot, before CUDA-graph capture)
      kernel_name()                    names the kernels for the load report
      run(fields, layer, hidden, ids, weights, output, table, host)
                                       the layer's routed experts: ids [tokens, 8] router ids (-1 skipped), weights
                                       their routing weights; table [layers, 256] expert -> bank slot (-1 absent);
                                       host [layers, len(HOST_FIELDS), 256] host addresses of absent experts' fields,
                                       or None. Returns output [tokens, hidden] bf16 (allocated when None)
      published(fields, layer, local, slots)
                                       on the loader stream, after records were copied into `slots`: per-expert
                                       state the kernel needs (NVFP4: alphas from the global scales)
      publish_host(host_array, layout, base, layer_of, local, keep)
                                       paged decode: the same for the decode set's host-served records (byte offsets
                                       `base` into the host tier's array)
"""
from pathlib import Path

REQUIRED = ("NAME", "GPU", "supports", "prebuild", "TRANSFORM", "FIELDS", "field_shapes", "kernel_ready", "checkpoint_fields",
            "dequant_host_record", "VLLM_MOE_BACKEND", "HOST_FIELDS", "CPU_OFFSET_FIELDS", "BANK_ONLY_DECODE",
            "layer_constants")
CALLABLE = ("supports", "prebuild", "field_shapes", "kernel_ready", "checkpoint_fields", "dequant_host_record",
            "layer_constants")
COMPUTE_METHODS = ("fill_placeholder", "load_kernels", "kernel_name", "run", "published", "publish_host")
DESCRIPTOR = ("NAME", "TRANSFORM", "FORMATS", "validate")
CPU_KERNELS = ("expert_cpu.h", "expert_gpu.cuh")
# Record field dtypes (torch dtype names) and their element bytes: what a bank tensor can be allocated as.
FIELD_DTYPES = {"uint8": 1, "int8": 1, "float8_e4m3fn": 1, "int16": 2, "float16": 2, "bfloat16": 2,
                "int32": 4, "float32": 4, "int64": 8}
# cpux::MAX_FIELDS in vllm027/cpu_experts_src/cpu_experts.h: the record offsets the CPU-expert server takes.
CPU_MAX_FIELDS = 8


def match_format(formats, schema):
    """(format name, {role: suffix}) of the one entry of `formats` whose suffixes the schema carries, else None."""
    suffixes = {name.split(".", 1)[1] for name in schema if "." in name}
    matched = [name for name, fields in formats.items() if set(fields.values()) <= suffixes]
    if len(matched) > 1:
        raise ValueError(f"Expert tensor layout matched {matched}: {sorted(suffixes)}")
    return (matched[0], dict(formats[matched[0]])) if matched else None


def validate_tensors(backend, schema, names, expected):
    """expected: {(projection, role): (safetensors dtype, shape)}. The schema must carry exactly these tensors."""
    want = {f"{projection}.{names[role]}": spec for (projection, role), spec in expected.items()}
    problems = [f"missing {name}" for name in sorted(want.keys() - schema.keys())]
    problems += [f"unexpected {name}" for name in sorted(schema.keys() - want.keys())]
    for name, (dtype, shape) in sorted(want.items()):
        if name not in schema:
            continue
        got = schema[name]
        if got.get("dtype") != dtype:
            problems.append(f"{name}: dtype {got.get('dtype')}, the backend reads {dtype}")
        if list(got.get("shape", ())) != list(shape):
            problems.append(f"{name}: shape {got.get('shape')}, expected {list(shape)}")
    if problems:
        raise ValueError(f"Expert backend {backend} does not read this checkpoint's expert tensors: "
                         + "; ".join(problems))


def check_descriptor(descriptor, name):
    missing = [attribute for attribute in DESCRIPTOR if not hasattr(descriptor, attribute)]
    if missing:
        raise TypeError(f"Expert backend descriptor {name} lacks {missing}")
    if descriptor.NAME != name or not callable(descriptor.validate) or not descriptor.FORMATS:
        raise TypeError(f"Expert backend descriptor {name}: NAME, FORMATS or validate is wrong")
    return descriptor


def torch_dtype(name):
    """The torch dtype of a record field dtype name."""
    import torch
    if name not in FIELD_DTYPES:
        raise TypeError(f"Unsupported record field dtype {name!r}; known: {', '.join(FIELD_DTYPES)}")
    dtype = getattr(torch, name)
    if dtype.itemsize != FIELD_DTYPES[name]:
        raise TypeError(f"Record field dtype {name}: torch stores {dtype.itemsize} bytes, expected {FIELD_DTYPES[name]}")
    return dtype


def check(backend):
    """Everything about a backend that can be checked without loading its Compute."""
    label = getattr(backend, "NAME", backend)
    missing = [name for name in REQUIRED if not hasattr(backend, name)]
    if missing:
        raise TypeError(f"Expert backend {label} lacks {missing}")
    problems = [f"{name} is not callable" for name in CALLABLE if not callable(getattr(backend, name))]
    for name in ("NAME", "GPU", "TRANSFORM", "VLLM_MOE_BACKEND"):
        if not isinstance(getattr(backend, name), str) or not getattr(backend, name):
            problems.append(f"{name} must be a non-empty string")
    fields = []
    for entry in backend.FIELDS:
        if len(entry) != 3:
            problems.append(f"FIELDS entry {entry!r} is not (name, dtype, element bytes)")
            continue
        name, dtype, size = entry
        fields.append(name)
        if FIELD_DTYPES.get(dtype) != size:
            problems.append(f"field {name}: dtype {dtype!r} with {size} element bytes (known: {FIELD_DTYPES})")
    if not fields or len(set(fields)) != len(fields):
        problems.append(f"FIELDS names must be unique and non-empty: {fields}")
    for attribute in ("HOST_FIELDS", "CPU_OFFSET_FIELDS"):
        listed = tuple(getattr(backend, attribute))
        if not listed or len(set(listed)) != len(listed) or not set(listed) <= set(fields):
            problems.append(f"{attribute} {listed} must name distinct fields of FIELDS")
        elif listed[0] != "w13":
            # The CPU-expert ring is given w13's host address and finds the record from it; the server's offsets
            # start with w13 for the same reason.
            problems.append(f"{attribute} must start with w13")
    if len(tuple(backend.CPU_OFFSET_FIELDS)) > CPU_MAX_FIELDS:
        problems.append(f"CPU_OFFSET_FIELDS has more than {CPU_MAX_FIELDS} fields (cpux::MAX_FIELDS)")
    kernels = Path(backend.__file__).resolve().parent / "cpu_kernels"
    problems += [f"cpu_kernels/{name} is missing" for name in CPU_KERNELS if not (kernels / name).is_file()]
    if problems:
        raise TypeError(f"Expert backend {label}: " + "; ".join(problems))
    return backend


def compute_class(backend):
    """The backend's Compute (loads the kernels' dependencies), checked against the interface."""
    compute = backend.Compute
    missing = [name for name in COMPUTE_METHODS if not callable(getattr(compute, name, None))]
    if missing:
        raise TypeError(f"Expert backend {backend.NAME}: Compute lacks {missing}")
    return compute


def check_layout(backend, layout):
    """A layer store's record layout against the backend's FIELDS: the same set of fields, each field's bytes equal
    to its shape times its element size, and the fields laid out in FIELDS order by offset without overlap. The
    order of the dictionary's keys means nothing (a store header is written with sorted keys)."""
    names = [name for name, _, _ in backend.FIELDS]
    if set(layout) != set(names):
        raise ValueError(f"Record layout fields {sorted(layout)} are not the {backend.NAME} backend's {sorted(names)}")
    end = 0
    for name, dtype, size in backend.FIELDS:
        field = layout[name]
        count = 1
        for extent in field["shape"]:
            count *= int(extent)
        if field["dtype"] != dtype or field["nbytes"] != count * size:
            raise ValueError(f"Record field {name}: {field['dtype']} x {field['shape']} in {field['nbytes']} bytes "
                             f"does not fit the {backend.NAME} backend's {dtype} ({size} bytes each)")
        if field["offset"] < end:
            raise ValueError(f"Record field {name} at offset {field['offset']} is not after the field before it "
                             f"(which ends at {end}); fields follow the backend's FIELDS order")
        end = field["offset"] + field["nbytes"]
    return layout
