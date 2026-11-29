"""Gate: the expert backends' descriptors, schema validation, isolation and interface. No GPU, no checkpoint.

    python3 tests/test_backends.py

Checks, for every backend in apareto_loader.backends:
  1 a schema with exactly the backend's tensors (names, dtypes, shapes) is accepted and names that backend
  2 a schema with another dtype, a missing or an extra tensor, or another shape is refused, with the tensor named
  3 naming a schema's or a layer store's backend, and reading its record layout, imports no other backend's code,
    no kernel dependency and no torch (each backend alone, in a fresh interpreter with the other's modules blocked)
  4 the interface check accepts the backend and refuses backends that break a serving assumption
  5 the record layout the layer store builds passes the layout check, also after a store header's serialization
    (sorted keys) and in any key order; a resized, retyped, overlapping, swapped or incomplete one fails
  6 the Python and C++ sides agree on the number of CPU record offsets; every record dtype resolves in torch
Exit code 0 only if all pass.
"""
import copy
import json
import os
import re
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from apareto_loader import backends
from apareto_loader.backends import base
from apareto_loader.layer_store import record_layout

fails = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + str(detail) if detail else ''}", flush=True)
    if not ok:
        fails.append(name)


def refused(call, *needles):
    """True if `call` raises ValueError or TypeError whose message contains every needle."""
    try:
        call()
    except (ValueError, TypeError) as error:
        return all(needle in str(error) for needle in needles)
    return False


def schema_of(tensors):
    """{suffix: (dtype, shape)} -> a checkpoint schema with offsets and sizes."""
    sizes = {'U8': 1, 'F8_E4M3': 1, 'BF16': 2, 'F16': 2, 'I32': 4, 'F32': 4, 'I64': 8}
    schema, offset = {}, 0
    for name in sorted(tensors):
        dtype, shape = tensors[name]
        nbytes = sizes[dtype]
        for extent in shape:
            nbytes *= extent
        schema[name] = {'dtype': dtype, 'shape': list(shape), 'offset': offset, 'nbytes': nbytes}
        offset += nbytes
    return schema


H, M = 2048, 512
SHAPES = (('gate_proj', M, H), ('up_proj', M, H), ('down_proj', H, M))


def nvfp4_tensors(names):
    out = {}
    for projection, n, k in SHAPES:
        out[f'{projection}.{names["packed"]}'] = ('U8', (n, k // 2))
        out[f'{projection}.{names["block_scale"]}'] = ('F8_E4M3', (n, k // 16))
        out[f'{projection}.{names["global_scale"]}'] = ('F32', (1,))
        out[f'{projection}.{names["input_scale"]}'] = ('F32', (1,))
    return out


def q4int_tensors(names):
    out = {}
    for projection, n, k in SHAPES:
        out[f'{projection}.{names["packed"]}'] = ('I32', (n, k // 8))
        out[f'{projection}.{names["block_scale"]}'] = ('BF16', (n, k // 128))
        out[f'{projection}.{names["zero_point"]}'] = ('I32', (n // 8, k // 128))
        out[f'{projection}.{names["shape"]}'] = ('I64', (2,))
    return out


CASES = []        # (label, backend name, format name, tensors)
for fmt, names in backends.descriptor('nvfp4').FORMATS.items():
    CASES.append((f'nvfp4 {fmt}', 'nvfp4', fmt, nvfp4_tensors(names)))
for fmt, names in backends.descriptor('q4int').FORMATS.items():
    CASES.append((f'q4int {fmt}', 'q4int', fmt, q4int_tensors(names)))

print('1 accepted schemas')
check('every backend has a case', {case[1] for case in CASES} == set(backends.NAMES))
for label, name, fmt, tensors in CASES:
    schema = schema_of(tensors)
    found, got_fmt, _ = backends.describe(schema)
    check(label, found.NAME == name and got_fmt == fmt and backends.validate(schema).NAME == name
          and backends.for_schema(schema).NAME == name)

print('2 refused schemas')
OTHER = {'U8': 'I32', 'F8_E4M3': 'U8', 'F32': 'F16', 'BF16': 'F16', 'I32': 'U8', 'I64': 'I32'}
for label, name, fmt, tensors in CASES:
    bad = []
    for target in sorted(tensors):
        dtype, shape = tensors[target]
        changed = dict(tensors)
        changed[target] = (OTHER[dtype], shape)
        if not refused(lambda: backends.for_schema(schema_of(changed)), target, 'dtype', dtype):
            bad.append(('dtype', target))
        changed = dict(tensors)
        changed[target] = (dtype, (*shape[:-1], shape[-1] * 2))
        if not refused(lambda: backends.for_schema(schema_of(changed)), 'shape'):
            bad.append(('shape', target))
    check(f'{label}: another dtype or shape on any of its {len(tensors)} tensors', not bad, bad[:3])
    target = sorted(tensors)[0]
    extra = dict(tensors)
    extra['gate_proj.something_else'] = ('F32', (1,))
    check(f'{label}: an extra tensor', refused(lambda: backends.for_schema(schema_of(extra)), 'unexpected', 'something_else'))
    for target in (t for t in sorted(tensors) if t.startswith('up_proj.')):
        missing = dict(tensors)
        del missing[target]
        suffix = target.split('.', 1)[1]
        # The suffix is still present on the other projections, so the format is recognised and the gap is named.
        ok = refused(lambda: backends.for_schema(schema_of(missing)), 'missing', target)
        check(f'{label}: missing {target}', ok)
scale = dict(CASES[-1][3])
scale['gate_proj.weight_scale'] = ('F16', scale['gate_proj.weight_scale'][1])
check('q4int: an FP16 scale is refused before any byte is read',
      refused(lambda: backends.descriptor('q4int').validate(schema_of(scale), backends.descriptor('q4int').FORMATS['compressed-tensors-int4']),
              'gate_proj.weight_scale', 'F16', 'BF16')
      and refused(lambda: record_layout(schema_of(scale))))
check('a schema of no known format', refused(lambda: backends.for_schema(schema_of({'gate_proj.weight': ('F32', (M, H))})), 'nothing'))

print('3 isolation')
ISOLATED = r'''
import importlib.abc, json, sys
sys.path.insert(0, {here!r})
blocked = {blocked!r}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in blocked or any(name.startswith(b + '.') for b in blocked):
            raise ImportError('blocked for the isolation check: ' + name)
sys.meta_path.insert(0, Block())
from apareto_loader import backends
from apareto_loader.layer_store import record_layout, transform_for
schema = json.loads({schema!r})
backend = backends.for_schema(schema)
assert backend.NAME == {name!r}, backend.NAME
assert backends.for_transform(backends.descriptor({name!r}).TRANSFORM) is backend
assert transform_for(schema) == backend.TRANSFORM
layout, size = record_layout(schema)
assert list(layout) == [f[0] for f in backend.FIELDS] and size > 0
loaded = [m for m in sys.modules if m in blocked or any(m.startswith(b + '.') for b in blocked)]
assert not loaded, loaded
print('ok')
'''
KERNEL_DEPENDENCIES = ['torch', 'triton', 'flashinfer', 'vllm']
for label, name, fmt, tensors in CASES:
    others = [other for other in backends.NAMES if other != name]
    # The other backend may be named (its descriptor), but none of its code beyond that may load; neither may the
    # chosen backend's own Compute.
    blocked = KERNEL_DEPENDENCIES + [f'apareto_loader.backends.{name}.engine']
    for other in others:
        package = os.path.join(HERE, 'apareto_loader', 'backends', other)
        blocked += [f'apareto_loader.backends.{other}.{f[:-3]}' for f in sorted(os.listdir(package))
                    if f.endswith('.py') and f not in ('__init__.py', 'format.py', 'layout.py')]
    script = ISOLATED.format(here=HERE, blocked=blocked, schema=json.dumps(schema_of(tensors)), name=name)
    run = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True)
    check(f'{label}: resolved and laid out with {len(blocked)} modules blocked', run.returncode == 0 and run.stdout.strip() == 'ok',
          run.stderr.strip().splitlines()[-1:] if run.returncode else '')

print('4 interface')
for name in backends.NAMES:
    backend = backends.by_name(name)
    check(f'{name}: passes', base.check(backend) is backend and backends.descriptor(name).TRANSFORM == backend.TRANSFORM)

    def broken(**changes):
        fake = types.ModuleType(backend.__name__)
        fake.__dict__.update({key: getattr(backend, key) for key in base.REQUIRED})
        fake.__file__ = backend.__file__
        fake.__dict__.update(changes)
        for key, value in changes.items():
            if value is None:
                delattr(fake, key)
        return fake

    first = backend.FIELDS[0]
    rejects = {
        'a missing name': broken(layer_constants=None),
        'a non-callable': broken(kernel_ready='kernel_ready'),
        'an unknown field dtype': broken(FIELDS=((first[0], 'complex64', 8), *backend.FIELDS[1:])),
        'wrong element bytes': broken(FIELDS=((first[0], first[1], first[2] + 1), *backend.FIELDS[1:])),
        'a duplicate field': broken(FIELDS=(*backend.FIELDS, backend.FIELDS[-1])),
        'HOST_FIELDS not starting with w13': broken(HOST_FIELDS=tuple(reversed(backend.HOST_FIELDS))),
        'HOST_FIELDS naming no field': broken(HOST_FIELDS=(*backend.HOST_FIELDS, 'nothing')),
        'CPU_OFFSET_FIELDS not starting with w13': broken(CPU_OFFSET_FIELDS=tuple(reversed(backend.CPU_OFFSET_FIELDS))),
        'CPU_OFFSET_FIELDS naming no field': broken(CPU_OFFSET_FIELDS=(*backend.CPU_OFFSET_FIELDS, 'nothing')),
        'more CPU offsets than the server takes': broken(
            FIELDS=tuple((f'w13' if i == 0 else f'f{i}', 'uint8', 1) for i in range(base.CPU_MAX_FIELDS + 1)),
            HOST_FIELDS=('w13',), CPU_OFFSET_FIELDS=('w13', *(f'f{i}' for i in range(1, base.CPU_MAX_FIELDS + 1)))),
        'no CPU kernel headers': broken(__file__=os.path.join(HERE, 'tests', '__init__.py')),
    }
    bad = [label for label, fake in rejects.items() if not refused(lambda: base.check(fake))]
    check(f'{name}: {len(rejects)} broken variants refused', not bad, bad)
    check(f'{name}: a Compute without run is refused',
          refused(lambda: base.compute_class(types.SimpleNamespace(NAME=name, Compute=type('Compute', (), {})))))

print('5 record layout')
for label, name, fmt, tensors in CASES:
    backend = backends.by_name(name)
    layout, size = record_layout(schema_of(tensors))
    ok = base.check_layout(backend, layout) is layout
    names = list(layout)
    # A store header is JSON with sorted keys: the layout read back has its fields in alphabetical order.
    stored = json.loads(json.dumps(layout, sort_keys=True, separators=(',', ':')))
    ok = ok and list(stored) != names and stored == layout and base.check_layout(backend, stored) is stored
    ok = ok and base.check_layout(backend, {key: layout[key] for key in reversed(names)}) is not None
    swapped = copy.deepcopy(layout)       # two fields trade places in the record: not the backend's order
    swapped[names[0]]['offset'], swapped[names[-1]]['offset'] = layout[names[-1]]['offset'], layout[names[0]]['offset']
    resized = copy.deepcopy(layout)
    resized[names[0]]['nbytes'] += 1
    retyped = copy.deepcopy(layout)
    retyped[names[0]]['dtype'] = 'int64'
    overlapping = copy.deepcopy(layout)
    overlapping[names[1]]['offset'] = layout[names[0]]['offset']
    bad = [what for what, changed in (('swapped', swapped), ('resized', resized), ('retyped', retyped),
                                      ('overlapping', overlapping), ('a field short', {k: layout[k] for k in names[:-1]}))
           if not refused(lambda: base.check_layout(backend, changed))]
    check(f'{label}: layout of {size:,} bytes passes, also as stored and in any key order; 5 damaged ones refused', ok and not bad, bad)

print('6 shared constants')
header = open(os.path.join(HERE, 'apareto_loader', 'vllm027', 'cpu_experts_src', 'cpu_experts.h')).read()
check('CPU record offsets', int(re.search(r'MAX_FIELDS = (\d+);', header).group(1)) == base.CPU_MAX_FIELDS)
try:
    import torch  # noqa: F401
    resolved = {name: base.torch_dtype(name).itemsize for name in base.FIELD_DTYPES}
    check('record dtypes resolve in torch', resolved == base.FIELD_DTYPES and refused(lambda: base.torch_dtype('complex64')))
except ImportError:
    print('  [SKIP] record dtypes resolve in torch  (torch is not installed in this interpreter)')

print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
