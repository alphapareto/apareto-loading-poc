"""Graph-visible copies of final prompt rows, before attention mutates K/V."""
import numpy as np
import torch
import triton
import triton.language as tl

from apareto_loader.selector import SelectionRejected
from apareto_loader.taps import DIMS, FEATURES, PromptWindow, TAPS


@triton.jit
def _copy_rows(source, features, seen, indices, srcbad, tap, feature_offset, stride_row: tl.constexpr,
               stride_col: tl.constexpr, source_rows, width: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, column = offset // width, offset % width
    local = tl.load(indices + row, row < 8, other=-1)
    valid = (row < 8) & (local >= 0) & (local < source_rows)
    value = tl.load(source + local * stride_row + column * stride_col, valid, other=0)
    tl.store(features + feature_offset + offset, value, valid)
    tl.store(seen + tap * 8 + row, 1, valid & (column == 0))
    # A NaN fails its own equality test. Flags rows whose SOURCE was already non-finite, which is
    # what distinguishes a broken forward from a bad copy; costs one comparison per element.
    tl.store(srcbad + tap * 8 + row, 1, valid & (value != value))


# The op mutates whole buffers, never views of them, and is told where its tap lives (tap, feature_offset).
# Inductor runs a custom op that mutates a view on a copy and writes the copy back; with two such ops on
# views of one buffer in one compiled piece (layer 27 holds hl27 and kvl27) it handed the second op an
# uninitialised region and copied that back into the flags. With whole buffers there is nothing to copy.
# TapCapture.check_compiled tests the compiled forward for this at boot.
@torch.library.custom_op("apareto::capture_tap_rows", mutates_args=("features", "seen", "srcbad"))
def capture_rows(source: torch.Tensor, features: torch.Tensor, seen: torch.Tensor, indices: torch.Tensor,
                 srcbad: torch.Tensor, tap: int, feature_offset: int, width: int) -> None:
    _copy_rows[(triton.cdiv(8 * width, 256),)](
        source, features, seen, indices, srcbad, tap, feature_offset, source.stride(0), source.stride(1),
        source.shape[0], width, 256)


@capture_rows.register_fake
def _capture_rows_fake(source, features, seen, indices, srcbad, tap, feature_offset, width):
    return None


class TapCapture(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.register_buffer("features", torch.full((FEATURES,), float('nan'), dtype=torch.float16, device=device))
        self.register_buffer("indices", torch.full((8,), -1, dtype=torch.int64, device=device))
        self.register_buffer("seen", torch.zeros((len(TAPS), 8), dtype=torch.bool, device=device))
        self.register_buffer("srcbad", torch.zeros((len(TAPS), 8), dtype=torch.bool, device=device))
        self.offsets, offset = [], 0
        for width in DIMS:
            self.offsets.append(offset)
            offset += 8 * width
        self.window = None
        self.hooks = []

    def capture(self, tap, source):
        index = TAPS.index(tap)
        capture_rows(source, self.features, self.seen, self.indices, self.srcbad, index, self.offsets[index],
                     DIMS[index])

    def attach(self, model):
        from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer
        layers = {module.layer_idx: module for module in model.modules() if isinstance(module, Qwen3_5DecoderLayer)}
        if len(layers) != 40:
            raise ValueError("Tap capture requires the 40 native decoder layers")
        for tap, width in zip(TAPS, DIMS):
            if tap.startswith('hl'):
                layer = layers[int(tap[2:])]
                def residual_hook(module, args, output, name=tap):
                    # Fused add+norm returns the summed, unnormalized residual as output[1].
                    # Copy it now before later fused operations reuse its storage.
                    residual = output[1] if isinstance(output, tuple) else args[0]
                    self.capture(name, residual)
                self.hooks.append(layer.input_layernorm.register_forward_hook(residual_hook))
            else:
                layer = layers[int(tap[3:])]
                if layer.layer_type != 'full_attention' or 2 * layer.self_attn.kv_size != width:
                    raise ValueError(f"Wrong native QKV tap geometry at {tap}")
                def kv_hook(module, args, output, name=tap, columns=width):
                    self.capture(name, output[0][:, -columns:])
                self.hooks.append(layer.self_attn.qkv_proj.register_forward_hook(kv_hook))

    def begin(self, request_id, prompt_tokens, first=0):
        """Read the last 8 of positions [0, prompt_tokens), fed in chunks from position `first` on (0 for a
        prompt; the probe's first position for the post-think answer probe)."""
        if self.window is not None:
            raise ValueError("Previous prompt capture has not been released")
        self.window = PromptWindow(request_id, prompt_tokens, first)
        self.features.fill_(float('nan'))
        self.seen.zero_(); self.srcbad.zero_()
        self.indices.fill_(-1)

    def prepare_step(self, start, count):
        if self.window is None:
            raise ValueError("No active prompt capture")
        indices = self.window.indices(start, count)
        self.indices.copy_(torch.from_numpy(indices))

    def disable(self):
        self.indices.fill_(-1)

    def collect(self):
        if self.window is None or not self.window.complete or not bool(self.seen.all().item()):
            raise ValueError("Missing prompt rows or taps")
        result = self.features.cpu().numpy().copy()
        if not np.isfinite(result).all():
            raise SelectionRejected("Captured prompt contains nonfinite features")
        return result

    def release(self):
        self.disable()
        self.window = None

    def check_compiled(self, run_forward):
        """Boot check of the compiled forward: with every index at -1 no tap may write, so flags preset to all
        False and then to all True must come back unchanged. A compiled graph that writes the flags from a
        copy (see capture_rows) fails one of the two patterns whatever the copy held. run_forward runs one
        forward through the same compiled model as a prefill step."""
        if self.window is not None:
            raise ValueError("Tap check during a prompt capture")
        self.disable()
        failed = []
        for pattern in (False, True):
            self.seen.fill_(pattern); self.srcbad.fill_(pattern)
            run_forward()
            torch.cuda.synchronize()
            for name, flags in (('seen', self.seen), ('srcbad', self.srcbad)):
                wrong = [TAPS[i] for i in range(len(TAPS)) if not bool((flags[i] == pattern).all())]
                if wrong:
                    failed.append(f'{name} preset {pattern}: changed for {wrong}')
        self.seen.zero_(); self.srcbad.zero_()
        if failed:
            raise RuntimeError('Tap capture writes its flags outside its rows in the compiled forward: '
                               + '; '.join(failed))
