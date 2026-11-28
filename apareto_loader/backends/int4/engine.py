"""int4 expert compute on sm_80+: Triton kernels over the bank (int4_kr_v2 records)."""
import torch


class Compute(torch.nn.Module):
    def __init__(self, layout, constants, layers, experts, max_tokens, device):
        super().__init__()
        raise NotImplementedError('int4: the GPU expert kernels are not part of this build yet')
