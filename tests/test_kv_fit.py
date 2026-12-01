#!/usr/bin/env python3
"""Gate: the KV pool check (vllm027/kv_fit.py), on vLLM's own spec classes with this model's KV layout.

    python3 tests/test_kv_fit.py      (CPU only, seconds)

Three GDN groups (one state block per request each) and one attention group, as vLLM lays out Qwen3.6-35B-A3B:
  bf16 KV, 544 tokens per block: 125 blocks hold one 65,737-token request (3 + 121 + the null block), 124 do not
  FP8 KV, 1,072 tokens per block: 66 blocks hold it (3 + 62 + 1), 65 do not (the pool of the crash this check
    prevents: vLLM's own check passed it)
  33,737 tokens in bf16: 67 blocks needed, 66 refused
Prints PASS/FAIL per check, exit 1 on any failure.
"""
from pathlib import Path
import sys

import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor, MambaSpec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apareto_loader.vllm027.kv_fit import blocks_for_one_request, check_one_request_fits

FAILED = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail else ''}", flush=True)
    if not ok:
        FAILED.append(name)


def config(num_blocks, block_size, max_len, dtype):
    gdn = MambaSpec(block_size=max_len, shapes=((16, 128, 128),), dtypes=(torch.float32,), mamba_type='gated_delta_net')
    attention = FullAttentionSpec(block_size=block_size, num_kv_heads=2, head_size=256, dtype=dtype)
    groups = [KVCacheGroupSpec([f'layers.{i}.linear_attn'], gdn) for i in range(3)]
    groups.append(KVCacheGroupSpec(['layers.3.self_attn.attn'], attention))
    tensors = [KVCacheTensor(size=num_blocks * 1_097_728, shared_by=[f'layers.{i}']) for i in range(10)]
    return KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=tensors, kv_cache_groups=groups)


def main():
    for label, blocks, size, length, dtype, need in (
            ('bf16, 65,737 tokens', 125, 544, 65737, torch.bfloat16, 125),
            ('FP8, 65,737 tokens', 66, 1072, 65737, torch.float8_e4m3fn, 66),
            ('bf16, 33,737 tokens', 67, 544, 33737, torch.bfloat16, 67)):
        check(f'{label}: blocks for one request', blocks_for_one_request(config(blocks, size, length, dtype), length) == need,
              need)
        try:
            check_one_request_fits(config(blocks, size, length, dtype), length)
            check(f'{label}: {blocks} blocks accepted', True)
        except ValueError as error:
            check(f'{label}: {blocks} blocks accepted', False, str(error)[:160])
        try:
            check_one_request_fits(config(blocks - 1, size, length, dtype), length)
            check(f'{label}: {blocks - 1} blocks refused', False, 'accepted')
        except ValueError as error:
            check(f'{label}: {blocks - 1} blocks refused', 'needs' in str(error), str(error)[:110])
    print('PASS' if not FAILED else f'FAIL: {FAILED}')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
