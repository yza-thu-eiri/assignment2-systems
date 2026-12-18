"""FlashAttention-2 forward practice: explicit-pointer baseline.

Adapted from msa-lab, learn/phase3:
runs/p3_c02_dense_fa2_learner/dense_fa2_forward_experiment.py
The TODOs mark the memory-access code to convert to block pointers.
Do not change the online softmax recurrence during that exercise.
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def flash_forward_kernel(
    Q, K, V, O, L,
    Nq, Nk, d,
    stride_qb, stride_qr, stride_qd,
    stride_kb, stride_kr, stride_kd,
    stride_vb, stride_vr, stride_vd,
    stride_ob, stride_or, stride_od,
    stride_lb, stride_lr,
    scale,
    Bq: tl.constexpr, Bk: tl.constexpr, Bd: tl.constexpr,
):
    # One program owns Bq query rows in a single batch element.
    q_tile = tl.program_id(0)
    batch = tl.program_id(1)

    Q_base = Q + batch * stride_qb
    K_base = K + batch * stride_kb
    V_base = V + batch * stride_vb
    O_base = O + batch * stride_ob
    L_base = L + batch * stride_lb

    m = tl.full((Bq,), float("-inf"), tl.float32)
    l = tl.full((Bq,), 0.0, tl.float32)
    acc = tl.full((Bq, Bd), 0.0, tl.float32)

    q_rows = q_tile * Bq + tl.arange(0, Bq)
    cols = tl.arange(0, Bd)
    q_mask = q_rows < Nq
    d_mask = cols < d

    # TODO 1: Replace the explicit Q address tensor with a block pointer.
    q_offsets = q_rows[:, None] * stride_qr + cols[None, :] * stride_qd
    q = tl.load(Q_base + q_offsets,
                mask=q_mask[:, None] & d_mask[None, :], other=0.0)

    # TODO 2: Create K/V block pointers outside the loop.
    # Use tl.advance to visit the next tile instead of rebuilding addresses.
    for k_start in range(0, Nk, Bk):
        k_rows = k_start + tl.arange(0, Bk)
        k_mask = k_rows < Nk

        # K is loaded in a transposed logical layout: (Bd, Bk).
        kt_offsets = cols[:, None] * stride_kd + k_rows[None, :] * stride_kr
        kt = tl.load(K_base + kt_offsets,
                     mask=d_mask[:, None] & k_mask[None, :], other=0.0)

        # V is loaded in its original layout: (Bk, Bd).
        v_offsets = k_rows[:, None] * stride_vr + cols[None, :] * stride_vd
        v = tl.load(V_base + v_offsets,
                    mask=k_mask[:, None] & d_mask[None, :], other=0.0)

        # Keep this computation unchanged. Invalid key columns must NOT
        # participate in the softmax even if their K/V loads are zero padded.
        s = tl.dot(q, kt, input_precision="ieee") * scale
        s = tl.where(k_mask[None, :], s, float("-inf"))

        m_new = tl.maximum(m, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)
        l = alpha * l + tl.sum(p, axis=1)
        acc = alpha[:, None] * acc + tl.dot(
            p.to(v.dtype), v, input_precision="ieee"
        )
        m = m_new

    out = acc / l[:, None]
    lse = m + tl.log(l)

    # TODO 3: Use block pointers for the O and L outputs.
    o_offsets = q_rows[:, None] * stride_or + cols[None, :] * stride_od
    tl.store(O_base + o_offsets, out.to(O.dtype.element_ty),
             mask=q_mask[:, None] & d_mask[None, :])
    tl.store(L_base + q_rows * stride_lr, lse, mask=q_mask)


class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        # Part (b) only. Causal masking is the next exercise, part (c).
        if is_causal:
            raise NotImplementedError("Causal attention is part (c).")

        B, Nq, d = Q.shape
        Nk = K.shape[1]
        if Nk == 0 or Nq == 0 or d == 0:
            raise ValueError("Expected nonempty attention dimensions.")

        O = torch.empty_like(Q)
        L = torch.empty((B, Nq), device=Q.device, dtype=torch.float32)

        Bq, Bk = 16, 32
        Bd = max(16, triton.next_power_of_2(d))
        grid = (triton.cdiv(Nq, Bq), B)

        flash_forward_kernel[grid](
            Q, K, V, O, L,
            Nq, Nk, d,
            *Q.stride(), *K.stride(), *V.stride(),
            *O.stride(), *L.stride(),
            1.0 / math.sqrt(d),
            Bq=Bq, Bk=Bk, Bd=Bd,
            num_warps=4,
        )

        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, grad_out):
        raise NotImplementedError("Backward is a later exercise.")
