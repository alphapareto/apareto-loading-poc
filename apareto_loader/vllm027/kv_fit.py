"""Whether one request at the longest allowed length fits the KV block pool.

vLLM checks max_model_len against the pool without the block its block pool keeps back as the null block
(vllm/v1/core/block_pool.py), so a pool can pass that check and still be one block short: a request at max_model_len
then cannot get its last block even with the pool to itself. vLLM preempts it; with concurrent decode the pause
(concurrent_pause.py) moves it to the host arena, which holds max_num_seqs - 1 paused requests, and a second pause
does not fit. The worker refuses such a pool at boot.
"""
from vllm.v1.kv_cache_interface import MambaSpec


def cdiv(a, b):
    return -(-int(a) // int(b))


def blocks_for_one_request(kv_cache_config, tokens):
    """Blocks of the shared pool one request of `tokens` tokens holds, plus the null block: one state block (and its
    speculative ones) per GDN group, one block per block_size tokens per attention group."""
    need = 1
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, MambaSpec):
            need += 1 + int(getattr(spec, 'num_speculative_blocks', 0) or 0)
        else:
            need += cdiv(tokens, spec.block_size)
    return need


def check_one_request_fits(kv_cache_config, max_model_len):
    """Raise ValueError when one request at max_model_len does not fit; returns (blocks needed, blocks in the pool)."""
    need, have = blocks_for_one_request(kv_cache_config, max_model_len), int(kv_cache_config.num_blocks)
    if need > have:
        per_block = sum(int(t.size) for t in kv_cache_config.kv_cache_tensors) / have
        raise ValueError(f'The KV cache has {have} blocks, one of them vLLM\'s null block; one request at max_model_len '
                         f'{max_model_len} needs {need}. Raise kv_cache_memory_bytes by at least '
                         f'{(need - have) * per_block:,.0f} bytes ({need - have} block(s)) or lower max_model_len.')
    return need, have
