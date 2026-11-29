#!/usr/bin/env python3
"""Gate: the token-embedding table in pinned host RAM (vllm027/host_embedding.py, ExpertConfig.embed_on_host).

    $APARETO_HOME/venv/bin/python tests/test_host_embedding.py      (one GPU, a few seconds)

Checks:
  1 host_backed: the parameter stays a CUDA tensor of the same shape and dtype whose storage is the pinned host copy;
    F.embedding gives the same bytes as from GPU memory, eager, under torch.compile and replayed from a CUDA graph
    (1 and 1,024 ids); the GPU memory of the table is released
  2 move_to_host on a model built from vLLM's own embedding classes: moves the input table, leaves the output head on
    the GPU, records the bytes; refuses a model whose input and output tables share their storage, and one with no
    or two input tables
Prints PASS/FAIL per check, exit 1 on any failure.
"""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apareto_loader.vllm027.host_embedding import host_backed, move_to_host

FAILED = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail else ''}", flush=True)
    if not ok:
        FAILED.append(name)


def graph_lookup(fn, ids, weight):
    out = torch.empty(ids.numel(), weight.shape[1], dtype=weight.dtype, device='cuda')
    for _ in range(2):
        out.copy_(fn(ids, weight))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(fn(ids, weight))
    graph.replay()
    torch.cuda.synchronize()
    return out.clone()


def bare(cls, weight):
    """An instance of a vLLM embedding class holding `weight`, without its tensor-parallel constructor."""
    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    module.weight = weight
    return module


def main():
    torch.manual_seed(0)
    vocab, hidden = 65536, 2048
    print('host_backed')
    table = torch.nn.Parameter(torch.randn(vocab, hidden, device='cuda').bfloat16(), requires_grad=False)
    reference = table.data.clone()
    ids = {n: torch.randint(0, vocab, (n,), device='cuda') for n in (1, 1024)}
    expected = {n: reference[i.long()] for n, i in ids.items()}
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    free_before = torch.cuda.mem_get_info()[0]
    host = host_backed(table)
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    freed = torch.cuda.mem_get_info()[0] - free_before
    check('still a CUDA tensor, same shape and dtype', table.is_cuda and tuple(table.shape) == (vocab, hidden)
          and table.dtype == torch.bfloat16)
    check('storage is the pinned host copy', host.is_pinned() and table.data_ptr() == host.data_ptr())
    check('contents unchanged', torch.equal(host, reference.cpu()))
    del reference
    torch.cuda.empty_cache()
    freed = torch.cuda.mem_get_info()[0] - free_before
    check('GPU memory released', freed >= 0.9 * vocab * hidden * 2, f'{freed / 2**20:.0f} MiB of {vocab * hidden * 2 / 2**20:.0f}')
    compiled = torch.compile(lambda i, w: F.embedding(i, w), dynamic=False)
    for n, i in ids.items():
        check(f'eager lookup, {n} ids, bitwise', torch.equal(F.embedding(i, table), expected[n]))
        check(f'torch.compile + CUDA graph, {n} ids, bitwise', torch.equal(graph_lookup(compiled, i, table), expected[n]))

    print('move_to_host')
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    embed = torch.nn.Parameter(torch.randn(4096, 256, device='cuda').bfloat16(), requires_grad=False)
    head = torch.nn.Parameter(torch.randn(4096, 256, device='cuda').bfloat16(), requires_grad=False)
    model = torch.nn.Module()
    model.embed_tokens = bare(VocabParallelEmbedding, embed)
    model.lm_head = bare(ParallelLMHead, head)
    record = move_to_host(model)
    check('input table moved, head left on the GPU',
          model.embed_tokens.weight.data_ptr() == model.embed_tokens.apareto_host_weight.data_ptr()
          and not hasattr(model.lm_head, 'apareto_host_weight') and head.is_cuda, record)
    check('record', record['module'] == 'embed_tokens' and record['bytes'] == 4096 * 256 * 2
          and record['dtype'] == 'bfloat16')
    tied = torch.nn.Module()
    weight = torch.nn.Parameter(torch.randn(1024, 64, device='cuda').bfloat16(), requires_grad=False)
    tied.embed_tokens = bare(VocabParallelEmbedding, weight)
    tied.lm_head = bare(ParallelLMHead, torch.nn.Parameter(weight.data, requires_grad=False))
    for label, bad in (('tied input and output tables', tied), ('no input table', torch.nn.Module())):
        try:
            move_to_host(bad)
            check(f'refused: {label}', False, 'accepted')
        except ValueError as error:
            check(f'refused: {label}', True, str(error)[:90])
    two = torch.nn.Module()
    two.a = bare(VocabParallelEmbedding, torch.nn.Parameter(torch.zeros(8, 8, device='cuda').bfloat16(), requires_grad=False))
    two.b = bare(VocabParallelEmbedding, torch.nn.Parameter(torch.zeros(8, 8, device='cuda').bfloat16(), requires_grad=False))
    try:
        move_to_host(two)
        check('refused: two input tables', False, 'accepted')
    except ValueError as error:
        check('refused: two input tables', True, str(error)[:90])
    print('PASS' if not FAILED else f'FAIL: {FAILED}')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
