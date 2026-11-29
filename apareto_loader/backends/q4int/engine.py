"""q4int expert compute on sm_80+: the Triton kernels of kernels.py over the bank (int4_kr_v2 records).

No GPU state besides the bank fields: every scale and zero point lives in the record, activations stay bf16.
run() picks the decode kernels (GEMVs, CUDA-graph safe) for a few token rows and the grouped GEMMs for prefill;
the choice depends only on the token count, fixed per captured shape.
"""
import torch
import triton

from . import kernels

# Token rows up to which a call is a decode step (GEMV per pick); above, prefill (GEMM per slot block).
DECODE_MAX = 16
# Kernel configs (block of rows, pipeline stages, warps), measured on an RTX 3070 Ti in CUDA graphs: one token
# row 26.7 us gate/up + 13.0 us down per layer (8 picks); three rows 49.8 + 27.8 us.
GATEUP_DECODE = {1: (16, 1, 1), 2: (16, 1, 1)}
GATEUP_DECODE_MANY = (32, 1, 1)
DOWN_DECODE = (32, 1, 1)
GEMM_BM, GATEUP_GEMM_BN, DOWN_GEMM_BN, GEMM_WARPS = 64, 64, 64, 4


class Compute(torch.nn.Module):
    def __init__(self, layout, constants, layers, experts, max_tokens, device):
        super().__init__()
        if constants is not None:
            raise ValueError('q4int experts take no per-layer constants')
        if experts != 256:
            raise ValueError('the q4int kernels index a 256-entry slot table per layer')
        g13, rows13, _ = layout['w13']['shape']
        g2, hidden, _ = layout['w2']['shape']
        self.hidden, self.middle = hidden, g2 * kernels.GROUP
        if (g13 * kernels.GROUP, rows13) != (hidden, 2 * self.middle):
            raise ValueError(f'q4int record shapes disagree: w13 {layout["w13"]["shape"]}, w2 {layout["w2"]["shape"]}')
        # per-slot strides in elements of each field's kernel view
        self.w13_words, self.w2_words = g13 * rows13 * 16, g2 * hidden * 16
        self.s13, self.s2 = g13 * rows13, g2 * hidden
        self.z13, self.z2 = g13 * self.middle, g2 * hidden // 2
        self.device = device

    @staticmethod
    def fill_placeholder(name, tensor):
        """Unreachable slots: every nibble 8 with zero point 8 (weights 0), scales 1."""
        if name.startswith('s'):
            tensor.fill_(1.0)
        else:
            tensor.fill_(0x88)

    def load_kernels(self):
        """Triton compiles on first use; vLLM's profiling run (prefill shapes) and the warm-up before each graph capture
        (decode shapes) run every kernel eagerly before any capture."""

    @staticmethod
    def kernel_name():
        return 'q4int Triton: decode GEMV (gate/up+SiLU, down+sum), prefill grouped GEMM'

    def published(self, fields, layer, local, slots):
        """Nothing to publish: a record carries all its scales."""

    def publish_host(self, host_array, layout, base, layer_of, local, keep):
        """Nothing to publish: a record carries all its scales."""

    def run(self, fields, layer, hidden, ids, weights, output, table, host):
        tokens = hidden.shape[0]
        if output is None:
            output = torch.empty_like(hidden)
        if tokens == 0:
            return output
        hidden = hidden.contiguous()
        ids = ids.contiguous()
        weights = weights.contiguous()
        tab = table[layer]
        if tokens <= DECODE_MAX:
            self._decode(fields, hidden, ids, weights, output, tab, None if host is None else host[layer])
        else:
            self._prefill(fields, hidden, ids, weights, output, tab)
        return output

    def _decode(self, f, x, ids, weights, out, tab, host):
        tokens, M, H = x.shape[0], self.middle, self.hidden
        act = torch.empty((tokens * 8, M), dtype=torch.bfloat16, device=x.device)
        has_host = host is not None
        hst = host if has_host else tab
        bn, st, nw = GATEUP_DECODE.get(tokens, GATEUP_DECODE_MANY)
        kernels.gateup_decode[(tokens * 8, M // bn)](
            x, ids, tab, hst, f['w13'].view(torch.int32), f['s13'], f['z13'], act,
            W_SLOT=self.w13_words, S_SLOT=self.s13, Z_SLOT=self.z13, HAS_HOST=has_host,
            M=M, K=H, BN=bn, STAGES=st, num_warps=nw)
        bn, st, nw = DOWN_DECODE
        per_pick = torch.empty((tokens * 8, H), dtype=torch.float32, device=x.device)
        kernels.down_decode[(tokens * 8, H // bn)](
            act, ids, weights, tab, hst, f['w2'].view(torch.int32), f['s2'], f['z2'], per_pick,
            W_SLOT=self.w2_words, S_SLOT=self.s2, Z_SLOT=self.z2, HAS_HOST=has_host,
            H=H, M=M, BN=bn, STAGES=st, num_warps=nw)
        kernels.sum_picks[(tokens, H // 256)](per_pick, out, H=H, BN=256)

    def _prefill(self, f, x, ids, weights, out, tab):
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
        tokens, M, H = x.shape[0], self.middle, self.hidden
        pairs = tokens * 8
        # Pairs sorted by router id; the GEMMs look up each block's bank slot in the table (prefill holds the whole
        # layer; an absent expert's pairs would contribute nothing).
        sorted_ids, expert_ids, npad = moe_align_block_size(ids, GEMM_BM, 256)
        blocks = triton.cdiv(sorted_ids.numel(), GEMM_BM)
        act = torch.empty((pairs, M), dtype=torch.bfloat16, device=x.device)
        kernels.gateup_gemm[(blocks, M // GATEUP_GEMM_BN)](
            x, sorted_ids, expert_ids, npad, tab, f['w13'], f['s13'], f['z13'], act, pairs,
            W_SLOT=self.w13_words * 4, S_SLOT=self.s13, Z_SLOT=self.z13,
            M=M, K=H, BM=GEMM_BM, BN=GATEUP_GEMM_BN, num_warps=GEMM_WARPS)
        per_pair = torch.zeros((pairs, H), dtype=torch.bfloat16, device=x.device)
        kernels.down_gemm[(blocks, H // DOWN_GEMM_BN)](
            act, sorted_ids, expert_ids, npad, tab, weights, f['w2'], f['s2'], f['z2'], per_pair, pairs,
            W_SLOT=self.w2_words * 4, S_SLOT=self.s2, Z_SLOT=self.z2,
            H=H, M=M, BM=GEMM_BM, BN=DOWN_GEMM_BN, num_warps=GEMM_WARPS)
        kernels.sum_picks[(tokens, H // 256)](per_pair, out, H=H, BN=256)
