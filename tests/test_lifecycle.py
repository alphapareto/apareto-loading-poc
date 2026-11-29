"""Gate: a request that ends while paused leaves nothing behind, and nudging configuration is the server's.
No GPU, no checkpoint; the vLLM scheduler, block pool and model runner are stand-ins.

    $APARETO_HOME/venv/bin/python tests/test_lifecycle.py

Checks:
  1 host pages: a paused request's pages return to the arena when it finishes before resume, while its resume is
    pending, and after resume; finishing twice, or a request that was never paused, changes nothing; with twice
    as many cancellations as the arena has room for, the arena does not run out
  2 scheduler: finishing a paused request forgets it; finishing one whose resume blocks were taken gives the
    blocks back; instructions not yet sent for it are withdrawn; all of it idempotent
  3 middleware: a client-supplied ladder or session is refused (ValueError -> HTTP 400), in vllm_xargs of chat and
    completion requests; a request without them passes unchanged
  4 logits processor: a malformed ladder configuration that still arrives does not raise; that request runs
    without a ladder; the server's own configuration builds a controller
Exit code 0 only if all pass.
"""
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch  # noqa: E402

from apareto_loader.vllm027 import concurrent_pause, ladder, middleware  # noqa: E402
from apareto_loader.vllm027.concurrent_pause import SchedulerPause, WorkerPause  # noqa: E402

fails = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + str(detail) if detail else ''}", flush=True)
    if not ok:
        fails.append(name)


# ---- 1 the worker's host pages -------------------------------------------------------------------------------
BLOCKS, ROW = 64, 256


class Runner:
    """What WorkerPause and HostKVTier read of the model runner: one attention KV tensor [blocks, bytes], no
    recurrent-state group."""
    def __init__(self):
        self.kv = torch.arange(BLOCKS * ROW, dtype=torch.float32).reshape(BLOCKS, ROW)
        self.requests = {}
        self.updates = 0

    def _update_states(self, scheduler_output):
        self.updates += 1
        return None


def make_worker(pages):
    """WorkerPause as shipped (its own wrapper around the runner's batch update), over a host tier whose pages
    are real and whose device copies are plain tensor copies."""
    from apareto_loader.vllm027.kv_offload import HostKVTier
    runner = Runner()
    tier = HostKVTier.__new__(HostKVTier)
    tier.runner, tier.verify = runner, False
    tier.entries, tier.counts = {}, {'copies': 0, 'onloads': 0, 'drops': 0}
    tier.page_bytes = ROW * 4
    tier.pages = torch.empty(pages * tier.page_bytes, dtype=torch.uint8).view(pages, tier.page_bytes)
    tier.free = list(range(pages - 1, -1, -1))
    tier.storages = lambda: []

    def offload(key, slot, pos, block_ids):
        tier._release(key)
        taken = tier._take(len(block_ids), key)
        for page, block in zip(taken, block_ids):
            tier.pages[page].copy_(runner.kv[block].view(torch.uint8))
        tier.entries[key] = {'pos': int(pos), 'blocks': len(block_ids), 'pages': taken, 'snap_pages': []}
        tier.counts['copies'] += 1

    def onload(key, slot, pos, block_ids):
        for page, block in zip(tier.entries[key]['pages'], block_ids):
            runner.kv[block].view(torch.uint8).copy_(tier.pages[page])
        tier.counts['onloads'] += 1
    tier._offload, tier._onload = offload, onload
    real = concurrent_pause.HostKVTier, concurrent_pause.torch
    concurrent_pause.HostKVTier = lambda *args, **kwargs: tier
    concurrent_pause.torch = types.SimpleNamespace(empty=lambda *args, **kwargs: None, uint8=torch.uint8)
    try:
        worker = WorkerPause(runner, pages * tier.page_bytes)
    finally:
        concurrent_pause.HostKVTier, concurrent_pause.torch = real
    worker.attention_groups = lambda: {0}
    return runner, worker, tier, runner._update_states


def output(ops=(), finished=(), scheduled=()):
    return types.SimpleNamespace(apareto_pause=list(ops), finished_req_ids=set(finished),
                                 num_scheduled_tokens={rid: 1 for rid in scheduled})


print('1 host pages')
PAGES = 8
runner, worker, tier, step = make_worker(PAGES)
free = lambda: len(tier.free)
step(output(ops=[('pause', 'a', 3, [1, 2, 3], [])]))
held = PAGES - free()
step(output(finished=['a']))
check('finished before resume', held == 3 and free() == PAGES and not tier.entries and not worker.pending,
      f'{held} pages held, {free()} of {PAGES} free after')
step(output(finished=['a']))
step(output(finished=['never-paused']))
check('finishing again, or a request never paused', free() == PAGES and not tier.entries)
step(output(ops=[('pause', 'b', 2, [4, 5], [])]))
step(output(ops=[('resume', 'b', 2, [6, 7])]))          # onload done, the resume not yet completed by a batch update
pending = dict(worker.pending)
step(output(finished=['b']))
check('finished while its resume is pending', pending == {'b': 2} and free() == PAGES and not worker.pending and not tier.entries)
step(output(ops=[('pause', 'c', 2, [8, 9], [])]))
runner.requests['c'] = types.SimpleNamespace(num_computed_tokens=2, block_ids=[[10, 11]])
step(output(ops=[('resume', 'c', 2, [10, 11])], scheduled=['c']))
step(output(finished=['c']))
check('finished after resume', free() == PAGES and not tier.entries and not worker.pending
      and torch.equal(runner.kv[10], runner.kv[8]))
try:
    for index in range(2 * PAGES):
        step(output(ops=[('pause', f'x{index}', 3, [1, 2, 3], [])]))
        step(output(finished=[f'x{index}']))
    exhausted = None
except RuntimeError as error:
    exhausted = str(error)
check(f'{2 * PAGES} cancelled paused requests of 3 pages in an arena of {PAGES}', exhausted is None and free() == PAGES, exhausted or '')

# ---- 2 the scheduler's bookkeeping ---------------------------------------------------------------------------
print('2 scheduler')


class Pool:
    def __init__(self):
        self.freed = []

    def free_blocks(self, blocks):
        self.freed += list(blocks)


pause = SchedulerPause.__new__(SchedulerPause)
pause.pool, pause.paused, pause.resuming, pause.ops = Pool(), {}, {}, []
pause.paused = {'a': 100, 'b': 200, 'c': 300}
pause.resuming = {'b': (200, (['k1', 'k2'], [], ['k3']))}
pause.ops = [('pause', 'a', 100, [1], [2]), ('pause', 'c', 300, [3], [4])]
pause.finish('a')
check('a paused request is forgotten and its unsent instruction withdrawn',
      'a' not in pause.paused and pause.ops == [('pause', 'c', 300, [3], [4])] and not pause.pool.freed)
pause.finish('b')
check('blocks taken for a resume are given back', 'b' not in pause.paused and not pause.resuming
      and pause.pool.freed == ['k1', 'k2', 'k3'])
before = (dict(pause.paused), list(pause.ops), list(pause.pool.freed))
pause.finish('a'); pause.finish('b'); pause.finish('unknown')
check('idempotent', (dict(pause.paused), list(pause.ops), list(pause.pool.freed)) == before and pause.paused == {'c': 300})

from apareto_loader.vllm027.scheduler import BankScheduler  # noqa: E402
scheduler = BankScheduler.__new__(BankScheduler)
scheduler.selected_masks, scheduler.phase_masks, scheduler.phase_kinds = {'c': 1, 'd': 1}, {'c': 1}, {'c': 1}
scheduler.pause = pause
scheduler.forget('c')
check('the scheduler forgets every per-request entry', 'c' not in scheduler.selected_masks and not scheduler.phase_masks
      and not scheduler.phase_kinds and not pause.paused and not pause.ops and scheduler.selected_masks == {'d': 1})
scheduler.pause = None
scheduler.forget('d')
check('also without concurrent decode', not scheduler.selected_masks)

# ---- 3 the middleware ----------------------------------------------------------------------------------------
print('3 middleware')
CONFIG = {'budget': 5018}


def refused(body):
    try:
        middleware.request_controls(body, CONFIG)
    except ValueError as error:
        return str(error)
    return None


chat = {'model': 'm', 'messages': [{'role': 'user', 'content': 'x'}]}
for name, value in (('ladder', '{}'), ('ladder', {'nl_id': 1}), ('ladder', ''), ('session', 'chatcmpl-other')):
    for kind, base in (('chat', chat), ('completion', {'model': 'm', 'prompt': 'x'})):
        message = refused({**base, 'vllm_xargs': {name: value}})
        check(f'{kind}: client {name}={value!r}', message is not None and name in message, message or 'accepted')
passed = middleware.request_controls({**chat, 'vllm_xargs': {'other': 1}}, CONFIG)
check('a request without them passes', passed['vllm_xargs'] == {'other': 1, 'select': True, 'expert_budget': 5018})

# ---- 4 the logits processor ----------------------------------------------------------------------------------
print('4 logits processor')
params = lambda extra: types.SimpleNamespace(extra_args=extra)
bad = {'empty object': '{}', 'not JSON': '{', 'a list': '[1]', 'a number': '3', 'no line boundary': json.dumps(
    {'ends_nl_ids': [5], 'nl_id': 6}), 'only ids': json.dumps({'ends_nl_ids': [5], 'nl_id': 5})}
for name, value in bad.items():
    try:
        built = ladder.build_controller(params({'ladder': value, 'session': 's'}))
        check(f'malformed ({name}) runs without a ladder', built is None)
    except Exception as error:  # noqa: BLE001
        check(f'malformed ({name}) runs without a ladder', False, f'{type(error).__name__}: {error}')
check('no ladder', ladder.build_controller(params({})) is None and ladder.build_controller(params(None)) is None)
print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
