"""Smoke: boot a profile (default: code) with given overrides, serve one thinking request, check the records, stop.

    python3 tests/smoke_server.py --device 1 --port 8101 -- --budget 4800 --max-num-seqs 1

The request is a short LiveCodeBench-style problem with thinking on and max_tokens 2,500, so a midrun refresh
(every 1,056 thinking tokens by default) falls inside it unless the model closes `</think>` first. Checks:
  1 the server boots and answers (a non-empty completion)
  2 the boot record holds the requested settings: the profile's budget, max_num_seqs, rescue, midrun interval and
    ladder, each replaced by the override given after `--`, compared value by value
  3 every think selection and every refresh kept exactly the reference's per-layer quota at the budget
  4 refreshes happened when midrun is on and thinking ran past the interval, and none when it is off
  5 thinking-off, select=false, another budget, a client-supplied ladder and a raw prompt without the thinking-on
    generation prompt are each refused with HTTP 400, and a valid request after them is served
  6 when the boot record says the GPU expert kernel runs without host addresses (gpu_resident_only), the CPU path
    handed it no expert without a bank slot once requests were served (absent_gpu_since_boot minus
    absent_gpu_at_first_request is 0 in every decode record); the count in boot forwards is printed
Prints PASS/FAIL per check and exits nonzero on any failure. Uses one GPU for a few minutes.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from apareto_loader import paths  # noqa: E402

PROBLEM = ('You will be given a question (problem specification) and will generate a correct Python program that '
           'matches the specification and passes all tests.\n\nQuestion: Given an array of integers nums and an integer '
           'k, return the number of contiguous subarrays whose sum is divisible by k. Explain your reasoning carefully '
           'before answering.\n\nYou will use the following starter code to write the solution to the problem and '
           'enclose your code within delimiters.\n```python\nclass Solution:\n    def subarraysDivByK(self, nums: '
           'List[int], k: int) -> int:\n        \n```\n\n')


def requested(profile, overrides):
    """The settings the server was asked for: the profile's, each replaced by its override after `--`."""
    server = json.loads((ROOT / 'config' / 'profiles.json').read_text())[profile]['server']
    want = {'budget': server['budget'], 'max_num_seqs': server['max_num_seqs'], 'cpu_rescue': server.get('cpu_rescue'),
            'midrun_every': server.get('midrun_every'), 'ladder': server.get('ladder')}
    for name in want:
        flag = '--' + name.replace('_', '-')
        if flag in overrides:
            want[name] = overrides[overrides.index(flag) + 1]
    for name in ('budget', 'max_num_seqs', 'midrun_every'):
        want[name] = None if want[name] is None else int(want[name])
    if want['midrun_every'] == 0:
        want['midrun_every'] = None
    if want['cpu_rescue'] == 'off':
        want['cpu_rescue'] = None
    want['ladder'] = want['ladder'] not in (None, 'off')
    return want


def main():
    argv = sys.argv[1:]
    extra = []
    if '--' in argv:
        i = argv.index('--')
        argv, extra = argv[:i], argv[i + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', default='code', help='config/profiles.json entry to boot (default: code)')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--port', type=int, default=8100)
    parser.add_argument('--max-tokens', type=int, default=2500)
    args = parser.parse_args(argv)
    tag = 'smoke_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    prefix = paths.results() / f'{tag}_server'
    log = open(paths.results() / f'{tag}_stdout.log', 'x')
    server = subprocess.Popen([sys.executable, str(ROOT / 'scripts/serve.py'), '--profile', args.profile, '--device',
                               str(args.device), '--port', str(args.port), '--tag', f'{tag}_server', '--', *extra],
                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    fails = []

    def check(name, ok, detail=''):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}", flush=True)
        if not ok:
            fails.append(name)

    try:
        ready = Path(f'{prefix}_ready.json')
        deadline = time.monotonic() + 2400
        while not ready.exists():
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f'server did not become ready; see {log.name}')
            time.sleep(5)
        body = {'model': 'qwen3.6-35b', 'max_tokens': args.max_tokens, 'temperature': 1.0, 'top_p': 0.95,
                'top_k': 20, 'seed': 42, 'messages': [{'role': 'user', 'content': PROBLEM}]}
        request = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',
                                         data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=3600) as response:
            reply = json.loads(response.read())
        message = reply['choices'][0]['message']
        # Requests the server does not serve: refused with a clear error, and the server keeps serving (the flush below).
        refusals = {}
        for name, path, refused in (
                ('thinking off', 'chat/completions', {**body, 'max_tokens': 4, 'chat_template_kwargs': {'enable_thinking': False}}),
                ('select=false', 'chat/completions', {**body, 'max_tokens': 4, 'vllm_xargs': {'select': False}}),
                ('another budget', 'chat/completions', {**body, 'max_tokens': 4, 'vllm_xargs': {'expert_budget': 4000}}),
                ('a client-supplied ladder', 'chat/completions', {**body, 'max_tokens': 4, 'vllm_xargs': {'ladder': '{}'}}),
                ('raw prompt without the thinking-on generation prompt', 'completions',
                 {'model': body['model'], 'max_tokens': 4, 'prompt': 'Write a Python function that adds two numbers.'})):
            attempt = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/{path}', data=json.dumps(refused).encode(),
                                             headers={'Content-Type': 'application/json'})
            try:
                with urllib.request.urlopen(attempt, timeout=600) as response:
                    refusals[name] = response.status      # served: not a refusal
            except urllib.error.HTTPError as error:
                refusals[name] = error.code
        # A refusal is the client's error: 400. A 500 means a handler failed, which is not a refusal.
        check('refusals', all(code == 400 for code in refusals.values()), json.dumps(refusals))
        # A single-request server writes a request's decode record when the next request arrives: send one.
        flush = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions', headers={'Content-Type': 'application/json'},
                                       data=json.dumps({**body, 'max_tokens': 1}).encode())
        with urllib.request.urlopen(flush, timeout=600) as response:
            after = json.loads(response.read())
        check('served after the refusals', after['choices'][0].get('finish_reason') in ('stop', 'length'),
              f"finish_reason {after['choices'][0].get('finish_reason')}")
        usage = reply.get('usage', {})
        check('served', bool(message.get('content') or message.get('reasoning')), f"usage {usage}")
        startup = json.loads((Path(f'{prefix}_selection') / 'startup.json').read_text())
        expert = json.loads(next(Path(f'{prefix}_selection').glob('startup.json')).read_text())['load_report']
        rows = [json.loads(line) for line in open(Path(f'{prefix}_selection') / 'selections.jsonl')]
        think = [r for r in rows if r.get('mode') == 'think']
        refreshes = [r for r in rows if r.get('kind') == 'midrun_swap' and 'keep_sha256' in r]
        config = json.loads(ready.read_text())
        want = requested(args.profile, extra)
        got = {'budget': (startup.get('think') or {}).get('budget'), 'max_num_seqs': startup.get('max_num_seqs'),
               'cpu_rescue': expert.get('cpu_rescue'), 'midrun_every': (startup.get('midrun') or {}).get('every'),
               'ladder': startup.get('ladder') is not None}
        differ = {name: {'requested': want[name], 'served': got[name]} for name in want if want[name] != got[name]}
        check('boot record', not differ, json.dumps(differ or got))
        from rstar_emit import Selector
        bundle = (startup.get('think') or {}).get('think_bundle')
        budget = config['budget']
        quota = Selector(bundle).quota(budget).tolist()
        kept = [r.get('think_keep_per_layer') for r in think] + [r.get('keep_per_layer') for r in refreshes]
        wrong = [k for k in kept if k != quota]
        check('per-layer quota', bool(think) and all(r.get('budget') == budget for r in think) and not wrong
              and sum(quota) == budget,
              f'{len(think)} think selections and {len(refreshes)} refreshes at {budget}, {len(wrong)} off the quota '
              f'{quota[:6]}...')
        thought = max((r['phases']['think']['tokens'] for r in rows if r.get('kind') == 'decode_phases'
                       and 'think' in r.get('phases', {}) and r['phases']['think']['tokens'] > 1), default=0)
        every = (startup.get('midrun') or {}).get('every')
        if every is None:
            check('no refreshes with midrun off', not refreshes, f'{len(refreshes)} refreshes')
        elif thought > every + 64:
            check('refreshes', len(refreshes) >= 1, f'{len(refreshes)} refreshes over {thought} think tokens')
        else:
            check('refreshes', True, f'not reached: {thought} think tokens < {every}')
        kernel = startup.get('gpu_expert_kernel') or {}
        if kernel.get('gpu_resident_only'):
            paged = [r for r in rows if r.get('kind') in ('paged_decode', 'paged_decode_epoch')
                     and r.get('absent_gpu_since_boot') is not None]
            served = [r['absent_gpu_since_boot'] - r['absent_gpu_at_first_request'] for r in paged]
            boot = paged[0]['absent_gpu_at_first_request'] if paged else None
            check('GPU expert kernel gets only resident experts', bool(paged) and all(s == 0 for s in served),
                  f'absent picks handed to the GPU while serving: {served} ({len(paged)} decode records); '
                  f'in boot forwards, which serve no request: {boot}')
        else:
            check('GPU expert kernel gets only resident experts', True,
                  f"not applicable: host table kept ({kernel.get('host_table_kept', 'no record')})")
    except Exception as error:
        check('smoke', False, f'{type(error).__name__}: {error}')
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=180)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
    print('PASS' if not fails else f'FAIL: {fails}')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
