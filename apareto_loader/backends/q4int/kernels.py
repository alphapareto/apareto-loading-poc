"""Triton kernels for q4int experts (int4_kr_v2 records, layout.py) over the bank: A16 (bf16 activations, fp32 sums).

Every kernel reads an expert through the layer's slot table (router id -> bank slot, -1 absent). An absent expert
is read from its record in pinned host memory when the host table gives its address (paged decode), else it
contributes nothing. Weights are formed as compressed-tensors forms them, w = (q - z) * s.

Decode (a few token rows):
  gateup_decode   one program per (pick, block of rows): silu(gate) * up of one pick, bf16 [T * 8, M]
  down_decode     one program per (pick, block of output rows): weight * down of one pick, fp32 [T * 8, H];
                  sum_picks then adds each token's 8 rows (fp32) and writes bf16 once; no atomics
  Both GEMVs use the factored form per group of 128 inputs: s * (sum_k q_k x_k - z * sum_k x_k).
Prefill (many token rows; the layer's experts are all in the bank):
  pairs sorted by router id (vLLM's moe_align_block_size over the 256 ids), then per block of pairs the slot table
  gives the bank slot and a GEMM runs over the expert's dequantized tiles with tl.dot:
  gateup_gemm     silu(gate) * up per pair, bf16 [T * 8, M]
  down_gemm       routing weight * down per pair, bf16 [T * 8, H]; the 8 picks of a token are summed after.
  Inside a 16-byte block of a row's group, byte j holds value j (low nibble) and value j + 16 (high nibble): the
  GEMM multiplies low nibbles with activation columns 32b + j and high nibbles with columns 32b + 16 + j.
"""
import triton
import triton.language as tl

GROUP = 128


@triton.jit
def _xoff(c16, j):
    """Input index of nibble j (0..7) of word c16 (0..15) in a group's 64 bytes: byte b = 4 c + j // 2 sits in block
    b // 16 at position b % 16, its high nibble 16 values later."""
    byte = c16 * 4 + j // 2
    return (byte // 16) * 32 + (byte % 16) + 16 * (j % 2)


@triton.jit
def gateup_decode(x_ptr, ids_ptr, table_ptr, host_ptr, w_ptr, s_ptr, z_ptr, act_ptr,
                  W_SLOT: tl.constexpr, S_SLOT: tl.constexpr, Z_SLOT: tl.constexpr, HAS_HOST: tl.constexpr,
                  M: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr):
    """act[p, r] = silu(gate r) * up r for pick p = t * 8 + k; w [slots, G, 2M, 16] int32 words, s [slots, G, 2M] bf16,
    z [slots, G, M] uint8 (rows 2i, 2i + 1 per byte). Gate rows 0..M-1, up rows M..2M-1."""
    p = tl.program_id(0)
    r = tl.program_id(1) * BN + tl.arange(0, BN)
    t = p // 8
    e = tl.load(ids_ptr + p)
    if e < 0:
        tl.store(act_ptr + p * M + r, tl.zeros((BN,), dtype=tl.bfloat16))
        return
    slot = tl.load(table_ptr + e)
    if HAS_HOST:
        if slot >= 0:
            wp = w_ptr + slot.to(tl.int64) * W_SLOT
            sp = s_ptr + slot.to(tl.int64) * S_SLOT
            zp = z_ptr + slot.to(tl.int64) * Z_SLOT
        else:
            wa = tl.load(host_ptr + 0 * 256 + e)
            if wa == 0:
                tl.store(act_ptr + p * M + r, tl.zeros((BN,), dtype=tl.bfloat16))
                return
            wp = wa.to(tl.pointer_type(tl.int32))
            sp = tl.load(host_ptr + 1 * 256 + e).to(tl.pointer_type(tl.bfloat16))
            zp = tl.load(host_ptr + 2 * 256 + e).to(tl.pointer_type(tl.uint8))
    else:
        if slot < 0:
            tl.store(act_ptr + p * M + r, tl.zeros((BN,), dtype=tl.bfloat16))
            return
        wp = w_ptr + slot.to(tl.int64) * W_SLOT
        sp = s_ptr + slot.to(tl.int64) * S_SLOT
        zp = z_ptr + slot.to(tl.int64) * Z_SLOT
    G: tl.constexpr = K // 128
    N: tl.constexpr = 2 * M
    ur = r + M
    c16 = tl.arange(0, 16)
    ga = tl.zeros((BN,), dtype=tl.float32)
    ua = tl.zeros((BN,), dtype=tl.float32)
    for g in tl.range(0, G, num_stages=STAGES):
        wg = tl.load(wp + (g * N + r[:, None]) * 16 + c16[None, :])
        wu = tl.load(wp + (g * N + ur[:, None]) * 16 + c16[None, :])
        xg = x_ptr + t * K + g * 128
        dg = tl.zeros((BN,), dtype=tl.float32)
        du = tl.zeros((BN,), dtype=tl.float32)
        xs = 0.0
        for j in tl.static_range(8):
            xj = tl.load(xg + _xoff(c16, j)).to(tl.float32)
            dg += tl.sum(((wg >> (4 * j)) & 0xF).to(tl.float32) * xj[None, :], axis=1)
            du += tl.sum(((wu >> (4 * j)) & 0xF).to(tl.float32) * xj[None, :], axis=1)
            xs += tl.sum(xj, axis=0)
        zg = ((tl.load(zp + g * M + r // 2).to(tl.int32) >> ((r % 2) * 4)) & 0xF).to(tl.float32)
        zu = ((tl.load(zp + g * M + ur // 2).to(tl.int32) >> ((ur % 2) * 4)) & 0xF).to(tl.float32)
        ga += tl.load(sp + g * N + r).to(tl.float32) * (dg - zg * xs)
        ua += tl.load(sp + g * N + ur).to(tl.float32) * (du - zu * xs)
    act = ga / (1.0 + tl.exp(-ga)) * ua
    tl.store(act_ptr + p * M + r, act.to(tl.bfloat16))


@triton.jit
def down_decode(act_ptr, ids_ptr, wt_ptr, table_ptr, host_ptr, w_ptr, s_ptr, z_ptr, pairs_ptr,
                     W_SLOT: tl.constexpr, S_SLOT: tl.constexpr, Z_SLOT: tl.constexpr, HAS_HOST: tl.constexpr,
                     H: tl.constexpr, M: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr):
    """pairs[p, n] = weight[p] * (down_e act[p])[n] in fp32, one program per (pick, block of rows); 0 for a pick
    computed nowhere. sum_picks adds a token's 8 rows."""
    p = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    e = tl.load(ids_ptr + p)
    if e < 0:
        tl.store(pairs_ptr + p * H + n, tl.zeros((BN,), dtype=tl.float32))
        return
    slot = tl.load(table_ptr + e)
    if HAS_HOST:
        if slot >= 0:
            wp = w_ptr + slot.to(tl.int64) * W_SLOT
            sp = s_ptr + slot.to(tl.int64) * S_SLOT
            zp = z_ptr + slot.to(tl.int64) * Z_SLOT
        else:
            wa = tl.load(host_ptr + 3 * 256 + e)
            if wa == 0:
                tl.store(pairs_ptr + p * H + n, tl.zeros((BN,), dtype=tl.float32))
                return
            wp = wa.to(tl.pointer_type(tl.int32))
            sp = tl.load(host_ptr + 4 * 256 + e).to(tl.pointer_type(tl.bfloat16))
            zp = tl.load(host_ptr + 5 * 256 + e).to(tl.pointer_type(tl.uint8))
    else:
        if slot < 0:
            tl.store(pairs_ptr + p * H + n, tl.zeros((BN,), dtype=tl.float32))
            return
        wp = w_ptr + slot.to(tl.int64) * W_SLOT
        sp = s_ptr + slot.to(tl.int64) * S_SLOT
        zp = z_ptr + slot.to(tl.int64) * Z_SLOT
    G: tl.constexpr = M // 128
    c16 = tl.arange(0, 16)
    zsh = ((n % 2) * 4).to(tl.int32)
    y = tl.zeros((BN,), dtype=tl.float32)
    for g in tl.range(0, G, num_stages=STAGES):
        w = tl.load(wp + (g * H + n[:, None]) * 16 + c16[None, :])
        ag = act_ptr + p * M + g * 128
        dot = tl.zeros((BN,), dtype=tl.float32)
        xs = 0.0
        for j in tl.static_range(8):
            aj = tl.load(ag + _xoff(c16, j)).to(tl.float32)
            dot += tl.sum(((w >> (4 * j)) & 0xF).to(tl.float32) * aj[None, :], axis=1)
            xs += tl.sum(aj, axis=0)
        zz = ((tl.load(zp + g * (H // 2) + n // 2).to(tl.int32) >> zsh) & 0xF).to(tl.float32)
        y += tl.load(sp + g * H + n).to(tl.float32) * (dot - zz * xs)
    tl.store(pairs_ptr + p * H + n, tl.load(wt_ptr + p).to(tl.float32) * y)


@triton.jit
def _tile(wp, sp, zp, rows, g, N: tl.constexpr, ZROW: tl.constexpr, b64):
    """Dequantized bf16 tiles of one group for `rows`: (low nibbles, high nibbles), each [64 bytes, BN] transposed for
    tl.dot, as compressed-tensors forms them: ((q - z) * s) rounded to bf16."""
    raw = tl.load(wp + (g * N + rows[None, :]) * 64 + b64[:, None]).to(tl.int32)             # [64, BN] bytes
    z = ((tl.load(zp + g * ZROW + rows // 2).to(tl.int32) >> ((rows % 2) * 4)) & 0xF)
    s = tl.load(sp + g * N + rows).to(tl.float32)
    lo = (((raw & 0xF) - z[None, :]).to(tl.float32) * s[None, :]).to(tl.bfloat16)
    hi = (((raw >> 4) - z[None, :]).to(tl.float32) * s[None, :]).to(tl.bfloat16)
    return lo, hi


@triton.jit
def gateup_gemm(x_ptr, sorted_ptr, eids_ptr, npad_ptr, table_ptr, w_ptr, s_ptr, z_ptr, act_ptr, pairs,
                W_SLOT: tl.constexpr, S_SLOT: tl.constexpr, Z_SLOT: tl.constexpr,
                M: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """act[pair, r] = silu(gate r) * up r for the pairs of one slot block; w as uint8 [slots, G, 2M, 64]."""
    pid_m = tl.program_id(0)
    if pid_m * BM >= tl.load(npad_ptr):
        return
    e = tl.load(eids_ptr + pid_m)
    if e < 0:
        return
    slot = tl.load(table_ptr + e)
    rows_n = tl.program_id(1) * BN + tl.arange(0, BN)
    offs = pid_m * BM + tl.arange(0, BM)
    pair = tl.load(sorted_ptr + offs)
    valid = pair < pairs
    tok = pair // 8
    if slot < 0:
        return
    wp = w_ptr + slot.to(tl.int64) * W_SLOT
    sp = s_ptr + slot.to(tl.int64) * S_SLOT
    zp = z_ptr + slot.to(tl.int64) * Z_SLOT
    G: tl.constexpr = K // 128
    N: tl.constexpr = 2 * M
    b64 = tl.arange(0, 64)
    col = (b64 // 16) * 32 + (b64 % 16)                                                       # input of byte b's low nibble
    ga = tl.zeros((BM, BN), dtype=tl.float32)
    ua = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, G):
        xb = x_ptr + tok[:, None].to(tl.int64) * K + g * 128
        alo = tl.load(xb + col[None, :], mask=valid[:, None], other=0.0)
        ahi = tl.load(xb + col[None, :] + 16, mask=valid[:, None], other=0.0)
        lo, hi = _tile(wp, sp, zp, rows_n, g, N, M, b64)
        ga = tl.dot(alo, lo, acc=ga)
        ga = tl.dot(ahi, hi, acc=ga)
        lo, hi = _tile(wp, sp, zp, rows_n + M, g, N, M, b64)
        ua = tl.dot(alo, lo, acc=ua)
        ua = tl.dot(ahi, hi, acc=ua)
    act = ga / (1.0 + tl.exp(-ga)) * ua
    tl.store(act_ptr + pair[:, None].to(tl.int64) * M + rows_n[None, :], act.to(tl.bfloat16), mask=valid[:, None])


@triton.jit
def down_gemm(act_ptr, sorted_ptr, eids_ptr, npad_ptr, table_ptr, wt_ptr, w_ptr, s_ptr, z_ptr, out_ptr, pairs,
              W_SLOT: tl.constexpr, S_SLOT: tl.constexpr, Z_SLOT: tl.constexpr,
              H: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """out[pair, n] = weight[pair] * (down act[pair])[n], bf16; w as uint8 [slots, G, H, 64]."""
    pid_m = tl.program_id(0)
    if pid_m * BM >= tl.load(npad_ptr):
        return
    e = tl.load(eids_ptr + pid_m)
    if e < 0:
        return
    slot = tl.load(table_ptr + e)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    offs = pid_m * BM + tl.arange(0, BM)
    pair = tl.load(sorted_ptr + offs)
    valid = pair < pairs
    if slot < 0:
        return
    wp = w_ptr + slot.to(tl.int64) * W_SLOT
    sp = s_ptr + slot.to(tl.int64) * S_SLOT
    zp = z_ptr + slot.to(tl.int64) * Z_SLOT
    G: tl.constexpr = M // 128
    b64 = tl.arange(0, 64)
    col = (b64 // 16) * 32 + (b64 % 16)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, G):
        ab = act_ptr + pair[:, None].to(tl.int64) * M + g * 128
        alo = tl.load(ab + col[None, :], mask=valid[:, None], other=0.0)
        ahi = tl.load(ab + col[None, :] + 16, mask=valid[:, None], other=0.0)
        lo, hi = _tile(wp, sp, zp, n, g, H, H // 2, b64)
        acc = tl.dot(alo, lo, acc=acc)
        acc = tl.dot(ahi, hi, acc=acc)
    wt = tl.load(wt_ptr + pair, mask=valid, other=0.0).to(tl.float32)
    acc = acc * wt[:, None]
    tl.store(out_ptr + pair[:, None].to(tl.int64) * H + n[None, :], acc.to(tl.bfloat16), mask=valid[:, None])


@triton.jit
def sum_picks(pairs_ptr, out_ptr, H: tl.constexpr, BN: tl.constexpr):
    """out[t, n] = sum over the token's 8 pick rows of pairs[t * 8 + k, n], in fp32, written once as bf16."""
    t = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k in tl.static_range(8):
        acc += tl.load(pairs_ptr + (t * 8 + k).to(tl.int64) * H + n).to(tl.float32)
    tl.store(out_ptr + t.to(tl.int64) * H + n, acc.to(tl.bfloat16))
