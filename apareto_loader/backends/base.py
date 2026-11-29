"""The interface every expert backend package provides (backends/<name>/__init__.py exports these names).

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
  layer_constants(checkpoint, ranking)
                         per-layer values read from the checkpoint at boot (None when the format needs none)
  Compute(layout, constants, layers, experts, max_tokens, device)
                         a torch.nn.Module the bank engine owns, holding the backend's GPU state:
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
REQUIRED = ("NAME", "GPU", "supports", "prebuild", "TRANSFORM", "FIELDS", "field_shapes", "kernel_ready", "checkpoint_fields",
            "dequant_host_record", "VLLM_MOE_BACKEND", "HOST_FIELDS", "CPU_OFFSET_FIELDS", "layer_constants", "Compute")


COMPUTE_METHODS = ("fill_placeholder", "load_kernels", "kernel_name", "run", "published", "publish_host")


def check(backend):
    missing = [name for name in REQUIRED if not hasattr(backend, name)]
    if hasattr(backend, "Compute"):
        missing += [f"Compute.{name}" for name in COMPUTE_METHODS if not hasattr(backend.Compute, name)]
    if missing:
        raise TypeError(f"Expert backend {getattr(backend, 'NAME', backend)} lacks {missing}")
    if backend.HOST_FIELDS[0] != "w13":
        raise TypeError("HOST_FIELDS must start with w13 (the CPU-expert ring reads the record address from it)")
    return backend
