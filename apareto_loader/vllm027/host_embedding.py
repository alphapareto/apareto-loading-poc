"""The token-embedding table in pinned host RAM, read by the GPU (opt-in: ExpertConfig.embed_on_host).

The table (248,320 x 2,048 bf16 for this model, 0.95 GiB) is read one row per token. Kept in pinned host memory, the
GPU reads those rows across PCIe through unified virtual addressing: the parameter stays a CUDA tensor of the same
shape and dtype, only its storage is the pinned host copy, so vLLM's compiled forward and its CUDA graphs run
F.embedding unchanged and get the same bytes. The GPU memory freed goes to the expert bank, which is sized after
this move. Measured on an RTX 3070 Ti (PCIe 3.0 x4), inside torch.compile and a CUDA graph: one token's lookup
2.8 -> 6.0 us, a 1,024-token prefill chunk 34 us -> 1.31 ms; the rows are bitwise equal.

The host tensor is referenced from the module for the life of the server: the GPU addresses it directly, and freeing
it would leave the captured graphs reading released memory.
"""
import torch

# torch dtype -> a __cuda_array_interface__ typestr of the same width, and the view back to the dtype
_TYPESTR = {torch.bfloat16: '<i2', torch.float16: '<f2', torch.float32: '<f4'}


class _CudaArrayInterface:
    def __init__(self, tensor, typestr):
        self.__cuda_array_interface__ = {'shape': tuple(tensor.shape), 'typestr': typestr,
                                         'data': (tensor.data_ptr(), False), 'version': 3, 'strides': None}


def host_backed(parameter):
    """Move a CUDA parameter's storage to pinned host RAM in place; returns the pinned host tensor (keep it alive).
    The parameter stays a CUDA tensor of the same shape, dtype and contents."""
    if not parameter.is_cuda or not parameter.is_contiguous():
        raise ValueError('host_backed needs a contiguous CUDA parameter')
    if parameter.dtype not in _TYPESTR:
        raise ValueError(f'host_backed: unsupported dtype {parameter.dtype}')
    host = torch.empty(parameter.shape, dtype=parameter.dtype).pin_memory()
    host.copy_(parameter.data)
    with torch.cuda.device(parameter.device):
        view = torch.as_tensor(_CudaArrayInterface(host, _TYPESTR[parameter.dtype]), device=parameter.device)
    view = view.view(parameter.dtype)
    if view.data_ptr() != host.data_ptr():
        raise RuntimeError('host_backed: the CUDA view does not alias the pinned host copy')
    parameter.data = view
    return host


def move_to_host(model):
    """Every input-embedding table of the model (vLLM's VocabParallelEmbedding, not the output head) to pinned host
    RAM. Refuses a table that shares its storage with another parameter (tied input and output embeddings: the head
    is read in full every token and stays on the GPU). Returns a record for the load report."""
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    tables = [(name, module) for name, module in model.named_modules()
              if isinstance(module, VocabParallelEmbedding) and not isinstance(module, ParallelLMHead)]
    if len(tables) != 1:
        raise ValueError(f'embed_on_host expects one input-embedding table, found {[n for n, _ in tables]}')
    name, module = tables[0]
    weight = module.weight
    shared = [other for other, p in model.named_parameters() if p is not weight and p.data_ptr() == weight.data_ptr()]
    if shared:
        raise ValueError(f'embed_on_host: {name}.weight shares its storage with {shared} (tied embeddings)')
    free_before = torch.cuda.mem_get_info(weight.device)[0]
    module.apareto_host_weight = host_backed(weight)
    torch.cuda.synchronize(weight.device)
    torch.cuda.empty_cache()
    free_after = torch.cuda.mem_get_info(weight.device)[0]
    return {'module': name, 'shape': list(weight.shape), 'dtype': str(weight.dtype).replace('torch.', ''),
            'bytes': weight.numel() * weight.element_size(), 'gpu_freed_bytes': free_after - free_before}
