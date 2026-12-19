"""CS336 A2 P29 / Algorithm 2: optional tiled Triton backward.

Learner TODOs: D, dK/dV, dQ. Keep the compiled backward baseline unchanged.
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

    # TODO 1: compute D = rowsum(O * dO), with FP32 arithmetic.
    tl.static_assert(False, "TODO: implement D reduction")
    row_d = tl.full((BLOCK_N,), 0.0, tl.float32)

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

    # TODO 2a: for causal attention, skip wholly invalid early Q tiles.
    # q_begin must remain a multiple of Bq.
    q_begin = 0

    for q_start in range(q_begin, Nq, Bq):
        q_rows = q_start + tl.arange(0, Bq)
        q = _load_tile(Q, batch, q_rows, cols, Nq, d)
        do = _load_tile(DO, batch, q_rows, cols, Nq, d)
        l = _load_vector(L, batch, q_rows, Nq)
        row_d = _load_vector(D, batch, q_rows, Nq)

        # TODO 2b: S (Bq,Bk), P, dV accumulation, dP, dS, dK accumulation.
        # Always mask padded query AND key rows. For causal attention,
        # apply elementwise q_rows >= k_rows only on boundary tiles.
        # S, P and dS must be local to this iteration, not stored globally.
        # tl.dot operands must have compatible dtypes; use FP32 accumulation.
        # For FP32 dots, match forward's input_precision="ieee".
        tl.static_assert(False, "TODO: implement dK/dV tile arithmetic")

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

    # TODO 3a: for causal attention, skip wholly invalid future K tiles.
    k_end = Nk

    for k_start in range(0, k_end, Bk):
        k_rows = k_start + tl.arange(0, Bk)
        k = _load_tile(K, batch, k_rows, cols, Nk, d)
        v = _load_tile(V, batch, k_rows, cols, Nk, d)

        # TODO 3b: S, P, dP, dS, dQ accumulation.
        # Always mask padded query AND key rows; causal mask on boundary tiles.
        # Same precision policy as dK/dV.
        tl.static_assert(False, "TODO: implement dQ tile arithmetic")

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
