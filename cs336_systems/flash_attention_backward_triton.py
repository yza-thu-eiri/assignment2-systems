"""CS336 A2 P29 / Algorithm 2: optional tiled Triton backward.

Implement D, dK/dV and dQ in separate kernels. The compiled backward baseline remains unchanged.
All tensors passed to the kernels are contiguous; matrix tiles are loaded
with explicit padding masks. No Nq x Nk allocation is allowed.
"""
import math

import torch
import triton
import triton.language as tl

from cs336_systems.flash_attention_triton import FlashAttentionTriton


@triton.jit
def _load_tile(X, batch, rows, cols, N, d):
    # X is contiguous (B, N, d); padded rows/features read as zero.
    offsets = batch * N * d + rows[:, None] * d + cols[None, :]
    valid = (rows[:, None] < N) & (cols[None, :] < d)
    return tl.load(X + offsets, mask=valid, other=0)


@triton.jit
def _store_tile(X, batch, rows, cols, N, d, values):
    offsets = batch * N * d + rows[:, None] * d + cols[None, :]
    valid = (rows[:, None] < N) & (cols[None, :] < d)
    tl.store(X + offsets, values, mask=valid)


@triton.jit
def _load_vector(X, batch, rows, N):
    return tl.load(X + batch * N + rows, mask=rows < N, other=0)


@triton.jit
def flash_backward_d_kernel(O, DO, D, Nq, d,
                            BLOCK_N: tl.constexpr, Bd: tl.constexpr):
    batch = tl.program_id(1)
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, Bd)
    o = _load_tile(O, batch, rows, cols, Nq, d)
    do = _load_tile(DO, batch, rows, cols, Nq, d)

    # D = rowsum(O * dO), using FP32 multiplication and reduction.
    row_d = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)

    tl.store(D + batch * Nq + rows, row_d, mask=rows < Nq)


@triton.jit
def flash_backward_dkv_kernel(Q, K, V, DO, L, D, DK, DV, Nq, Nk, d, scale,
                              Bq: tl.constexpr, Bk: tl.constexpr, Bd: tl.constexpr,
                              is_causal: tl.constexpr):
    # One CTA owns exactly one K/V tile and its complete gradients.
    batch = tl.program_id(1)
    k_start = tl.program_id(0) * Bk
    k_rows = k_start + tl.arange(0, Bk)
    cols = tl.arange(0, Bd)
    k = _load_tile(K, batch, k_rows, cols, Nk, d)
    v = _load_tile(V, batch, k_rows, cols, Nk, d)
    dk_acc = tl.full((Bk, Bd), 0.0, tl.float32)
    dv_acc = tl.full((Bk, Bd), 0.0, tl.float32)

    # Align down to the first Q tile that can attend to this K tile.
    q_begin = 0
    if is_causal:
        q_begin = (k_start // Bq) * Bq

    for q_start in range(q_begin, Nq, Bq):
        q_rows = q_start + tl.arange(0, Bq)
        q = _load_tile(Q, batch, q_rows, cols, Nq, d)
        do = _load_tile(DO, batch, q_rows, cols, Nq, d)
        l = _load_vector(L, batch, q_rows, Nq)
        row_d = _load_vector(D, batch, q_rows, Nq)

        # Recompute the score and probability tile without storing it in HBM.
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        valid = (q_rows[:, None] < Nq) & (k_rows[None, :] < Nk)
        if is_causal:
            # The top-right corner is the hardest causal condition to satisfy.
            if q_start < k_start + Bk - 1:
                valid = valid & (q_rows[:, None] >= k_rows[None, :])
        s = tl.where(valid, s, float("-inf"))
        p = tl.exp(s - l[:, None])

        # dV = P^T dO; then dP = dO V^T, dS = P * (dP - D).
        dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do,
                         input_precision="ieee")
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - row_d[:, None])

        # dK = dS^T Q * scale. Accumulate in FP32.
        dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q,
                         input_precision="ieee") * scale

    _store_tile(DK, batch, k_rows, cols, Nk, d, dk_acc)
    _store_tile(DV, batch, k_rows, cols, Nk, d, dv_acc)


@triton.jit
def flash_backward_dq_kernel(Q, K, V, DO, L, D, DQ, Nq, Nk, d, scale,
                             Bq: tl.constexpr, Bk: tl.constexpr, Bd: tl.constexpr,
                             is_causal: tl.constexpr):
    # One CTA owns exactly one Q tile and its complete gradient.
    batch = tl.program_id(1)
    q_start = tl.program_id(0) * Bq
    q_rows = q_start + tl.arange(0, Bq)
    cols = tl.arange(0, Bd)
    q = _load_tile(Q, batch, q_rows, cols, Nq, d)
    do = _load_tile(DO, batch, q_rows, cols, Nq, d)
    l = _load_vector(L, batch, q_rows, Nq)
    row_d = _load_vector(D, batch, q_rows, Nq)
    dq_acc = tl.full((Bq, Bd), 0.0, tl.float32)

    # Skip K tiles wholly to the right of the last valid query.
    k_end = Nk
    if is_causal:
        k_end = tl.minimum(Nk, tl.minimum(q_start + Bq, Nq))

    for k_start in range(0, k_end, Bk):
        k_rows = k_start + tl.arange(0, Bk)
        k = _load_tile(K, batch, k_rows, cols, Nk, d)
        v = _load_tile(V, batch, k_rows, cols, Nk, d)

        # Recompute the score and probability tile without storing it in HBM.
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        valid = (q_rows[:, None] < Nq) & (k_rows[None, :] < Nk)
        if is_causal:
            # The top-right corner is the hardest causal condition to satisfy.
            if q_start < k_start + Bk - 1:
                valid = valid & (q_rows[:, None] >= k_rows[None, :])
        s = tl.where(valid, s, float("-inf"))
        p = tl.exp(s - l[:, None])

        # Same reconstruction, but accumulate the complete query gradient.
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - row_d[:, None])
        dq_acc += tl.dot(ds.to(k.dtype), k,
                         input_precision="ieee") * scale

    _store_tile(DQ, batch, q_rows, cols, Nq, d, dq_acc)


# Host-side scaffolding: initial configurations, not tuned values.
def compute_d(O, dO, *, block_n=32, num_warps=4):
    B, Nq, d = O.shape
    D = torch.empty((B, Nq), device=O.device, dtype=torch.float32)
    flash_backward_d_kernel[(triton.cdiv(Nq, block_n), B)](
        O.contiguous(), dO.contiguous(), D, Nq, d,
        BLOCK_N=block_n, Bd=triton.next_power_of_2(d), num_warps=num_warps,
    )
    return D


def compute_dkv(Q, K, V, dO, L, D, is_causal=False, *,
                bq=16, bk=32, num_warps=4):
    B, Nq, d = Q.shape
    Nk = K.shape[1]
    dK = torch.empty(K.shape, device=K.device, dtype=K.dtype)
    dV = torch.empty(V.shape, device=V.device, dtype=V.dtype)
    flash_backward_dkv_kernel[(triton.cdiv(Nk, bk), B)](
        Q.contiguous(), K.contiguous(), V.contiguous(), dO.contiguous(),
        L.contiguous(), D.contiguous(), dK, dV, Nq, Nk, d, 1.0 / math.sqrt(d),
        Bq=bq, Bk=bk, Bd=max(16, triton.next_power_of_2(d)),
        is_causal=is_causal, num_warps=num_warps,
    )
    return dK, dV


def compute_dq(Q, K, V, dO, L, D, is_causal=False, *,
               bq=16, bk=32, num_warps=4):
    B, Nq, d = Q.shape
    Nk = K.shape[1]
    dQ = torch.empty(Q.shape, device=Q.device, dtype=Q.dtype)
    flash_backward_dq_kernel[(triton.cdiv(Nq, bq), B)](
        Q.contiguous(), K.contiguous(), V.contiguous(), dO.contiguous(),
        L.contiguous(), D.contiguous(), dQ, Nq, Nk, d, 1.0 / math.sqrt(d),
        Bq=bq, Bk=bk, Bd=max(16, triton.next_power_of_2(d)),
        is_causal=is_causal, num_warps=num_warps,
    )
    return dQ


def flash_attention_backward_triton(Q, K, V, O, dO, L, is_causal=False):
    D = compute_d(O, dO)
    dK, dV = compute_dkv(Q, K, V, dO, L, D, is_causal)
    dQ = compute_dq(Q, K, V, dO, L, D, is_causal)
    return dQ, dK, dV


class FlashAttentionFullTriton(torch.autograd.Function):
    """Reuse the established forward; use only the new kernels for backward."""
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        return FlashAttentionTriton.forward(ctx, Q, K, V, is_causal)

    @staticmethod
    def backward(ctx, grad_out):
        L, Q, K, V, O = ctx.saved_tensors
        dQ, dK, dV = flash_attention_backward_triton(
            Q, K, V, O, grad_out, L, ctx.is_causal,
        )
        return (dQ, dK, dV, None)[:len(ctx.needs_input_grad)]
