"""NVFP4 expert compute on SM120: the patched FlashInfer CUTLASS fused MoE (moe_slots.py) over the bank.

GPU state besides the bank fields: per-layer input quant / dequant scales (FP4 activations), per-expert alphas (the
weight global scale times the input dequant scale, published when a record lands), and the CUTLASS workspace.
"""
import numpy as np
import torch


class Compute(torch.nn.Module):
    def __init__(self, layout, constants, layers, experts, max_tokens, device):
        super().__init__()
        self.layers, self.experts = layers, experts
        scales = torch.as_tensor(constants, dtype=torch.float32, device=device)
        if scales.shape != (layers, 2) or not bool((torch.isfinite(scales) & (scales > 0)).all()):
            raise ValueError('Expected per-layer positive finite input-global scales [layers, 2]')
        # Same reciprocal order as the native preparation.
        self.register_buffer('layer_dequant', 1.0 / scales)
        self.register_buffer('layer_quant', 1.0 / self.layer_dequant)
        self.register_buffer('alpha13', torch.ones((layers, experts), dtype=torch.float32, device=device))
        self.register_buffer('alpha2', torch.ones((layers, experts), dtype=torch.float32, device=device))
        self.register_buffer('a13', self.layer_quant[:, 0:1].expand(layers, experts).contiguous())
        self.register_buffer('a2', self.layer_quant[:, 1:2].expand(layers, experts).contiguous())
        from flashinfer.fused_moe.core import cutlass_fused_moe_workspace_size
        hidden = layout['w2']['shape'][0]
        middle = layout['w2']['shape'][1] * 2
        size = cutlass_fused_moe_workspace_size(max_tokens, hidden, middle, experts, 8, x_dtype=torch.uint8,
                                                weight_dtype=torch.int64, output_dtype=torch.bfloat16,
                                                device=torch.device(device))   # int64: packed FP4 view
        self.register_buffer('workspace', torch.empty(size, dtype=torch.uint8, device=device))
        self.device = device
        self.moe = None          # patched FlashInfer module, bound by load_kernels
        self.enable_pdl = False

    @staticmethod
    def fill_placeholder(name, tensor):
        if name.startswith('s'):
            tensor.view(torch.uint8).fill_(0x38)   # FP8 1.0: unreachable slots stay finite for profiling
        if name.startswith('global'):
            tensor.fill_(1.0)

    def load_kernels(self):
        from flashinfer.utils import device_support_pdl
        from . import moe_slots
        self.moe = moe_slots.load()
        self.enable_pdl = device_support_pdl(torch.device(self.device))

    @staticmethod
    def kernel_name():
        from . import moe_slots
        return moe_slots.build_spec().name

    def run(self, fields, layer, hidden, ids, weights, output, table, host):
        """host: optional [layers, 4, 256] int64 host addresses (fc1 w, fc1 sf, fc2 w, fc2 sf) for experts whose slot
        is -1; the kernel then reads them from pinned host memory (moe_slots.py)."""
        from vllm import _custom_ops as ops
        packed, input_sf = ops.scaled_fp4_quant(hidden, self.layer_quant[layer, 0:1])
        if output is None:
            output = torch.empty_like(hidden)
        f = fields
        quant = [self.a13[layer], f['s13'].view(torch.int32), self.alpha13[layer],
                 self.a2[layer], f['s2'].view(torch.int32), self.alpha2[layer],
                 table[layer]]
        if host is not None:
            quant.append(host[layer])
        from flashinfer.fused_moe.core import ActivationType
        self.moe.cutlass_fused_moe(output, packed, ids, weights, f['w13'].view(torch.int64), None,
            f['w2'].view(torch.int64), None, torch.bfloat16, quant, input_sf, None, None, None, True,
            1, 0, 1, 0, 1, 0, use_packed_weights=False, enable_alltoall=False, use_deepseek_fp8_block_scale=False,
            use_w4_group_scaling=False, use_mxfp8_act_scaling=False, min_latency_mode=False,
            tune_max_num_tokens=8192, enable_pdl=self.enable_pdl, activation_type=ActivationType.Swiglu,
            use_fused_finalize=True, profile_ids=None, workspace_buffer=self.workspace)
        return output

    def published(self, fields, layer, local, slots):
        """On the loader stream, after the records reached `slots`. Reciprocal, then multiply: the same order as the
        native preparation."""
        self.alpha13[layer].index_copy_(0, local, (1.0 / fields['global13'][slots]) * self.layer_dequant[layer, 0])
        self.alpha2[layer].index_copy_(0, local, (1.0 / fields['global2'][slots]) * self.layer_dequant[layer, 1])

    def publish_host(self, host_array, layout, base, layer_of, local, keep):
        """Paged decode: alphas of the decode set's records (byte offsets `base` into the host tier). Written on the
        compute stream, so a step still queued from the previous phase reads the old values first. Same
        reciprocal-then-multiply as published()."""
        globals_ = np.ones((2, self.layers, self.experts), dtype=np.float32)
        for k, name in enumerate(('global13', 'global2')):
            words = host_array.view(np.float32)
            globals_[k, layer_of, local] = words[(base + layout[name]['offset']) // 4]
        device_keep = torch.from_numpy(keep).to(self.device)
        g = torch.from_numpy(globals_).to(self.device)
        self.alpha13.copy_(torch.where(device_keep, (1.0 / g[0]) * self.layer_dequant[:, 0:1], self.alpha13))
        self.alpha2.copy_(torch.where(device_keep, (1.0 / g[1]) * self.layer_dequant[:, 1:2], self.alpha2))
