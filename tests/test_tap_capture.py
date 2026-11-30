#!/usr/bin/env python3
"""Gate: the tap capture under torch.compile (vllm027/tap_capture.py).

    $APARETO_HOME/venv/bin/python tests/test_tap_capture.py      (one GPU, under a minute)

Two taps captured in one compiled graph, as layer 27 does (hl27 and kvl27). Inductor runs an op that mutates a
view on a copy and writes it back; with auto-functionalization V1, which vLLM uses, a mutated slice of an
intermediate is cloned wrongly (PyTorch issue 202822): the second op on views of one buffer got an uninitialised
region, copied back into the flags. Checks, for one and for two taps per graph:
  1 indices all -1: the flags preset to all False and to all True come back unchanged, the features untouched
  2 the last 8 rows read: both taps' features equal the source rows bit for bit, seen all set, srcbad clear
  3 TapCapture.check_compiled passes on the compiled forward
Prints PASS/FAIL per check, exit 1 on any failure.
"""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apareto_loader.taps import DIMS, TAPS
from apareto_loader.vllm027.tap_capture import TapCapture

FAILED = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail else ''}", flush=True)
    if not ok:
        FAILED.append(name)


class Layer(torch.nn.Module):
    """A residual tap and a projection-slice tap in one graph, like a decoder layer's hl and kvl taps."""

    def __init__(self, taps, names):
        super().__init__()
        self.taps, self.names = taps, names
        self.proj = torch.nn.Linear(2048, 9216, bias=False, dtype=torch.bfloat16, device='cuda')

    def forward(self, x):
        residual = x * 1.5 + 0.25
        self.taps.capture(self.names[0], residual)
        if len(self.names) > 1:
            qkv = self.proj(residual)
            self.taps.capture(self.names[1], qkv[:, -1024:])
            return residual, qkv[:, -1024:]
        return (residual,)


def run(names, label):
    taps = TapCapture('cuda')
    model = Layer(taps, names)
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    torch.manual_seed(0)
    x = torch.randn(64, 2048, dtype=torch.bfloat16, device='cuda')
    with torch.inference_mode():
        compiled(x)                                  # compile
        for pattern in (False, True):
            taps.disable()
            taps.seen.fill_(pattern); taps.srcbad.fill_(pattern); taps.features.fill_(7.0)
            compiled(x); torch.cuda.synchronize()
            changed = [TAPS[i] for i in range(len(TAPS))
                       if not bool((taps.seen[i] == pattern).all()) or not bool((taps.srcbad[i] == pattern).all())]
            check(f'{label}: indices -1, flags preset {pattern} unchanged', not changed, changed or '')
            check(f'{label}: indices -1, features untouched', bool((taps.features == 7.0).all()))
        taps.begin('r', 64)
        taps.prepare_step(0, 64)
        outputs = compiled(x); torch.cuda.synchronize()
        expected = {name: output[-8:] for name, output in zip(names, outputs)}
        for name, rows in expected.items():
            i = TAPS.index(name)
            start = 8 * sum(DIMS[:i])
            got = taps.features[start:start + 8 * DIMS[i]].view(8, DIMS[i])
            check(f'{label}: {name} rows read', bool(taps.seen[i].all()) and not bool(taps.srcbad[i].any())
                  and torch.equal(got, rows.to(got.dtype)))
        others = [TAPS[i] for i in range(len(TAPS)) if TAPS[i] not in expected and bool(taps.seen[i].any())]
        check(f'{label}: no other tap marked', not others, others or '')
        taps.release()
        try:
            taps.check_compiled(lambda: compiled(x))
            check(f'{label}: check_compiled', True)
        except (RuntimeError, AttributeError) as error:
            check(f'{label}: check_compiled', False, str(error)[:200])


def main():
    # vLLM compiles with auto-functionalization V1 (vllm/config/compilation.py); the defect is in V1 only.
    import torch._inductor.config as inductor_config
    inductor_config.enable_auto_functionalized_v2 = False
    run(('hl20',), 'one tap per graph')
    run(('hl27', 'kvl27'), 'two taps per graph')
    print('PASS' if not FAILED else f'FAIL: {FAILED}')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
