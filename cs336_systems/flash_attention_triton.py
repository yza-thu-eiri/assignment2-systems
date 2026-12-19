"""FlashAttention-2 forward: block pointers, with causal attention exercise.

Adapted from msa-lab, learn/phase3:
runs/p3_c02_dense_fa2_learner/dense_fa2_forward_experiment.py
Part (b) block-pointer forward passed the learner GPU tests.
Part (c): implement causal masking, then skip fully masked K/V tiles.
"""

import math

import torch
import triton
import triton.language as tl

from cs336_systems.flash_attention_backward import backward_from_ctx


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
    is_causal: tl.constexpr,
):
    # One program owns Bq query rows in a single batch element.
    q_tile = tl.program_id(0)
    batch = tl.program_id(1)

    Q_base = Q + batch * stride_qb
    K_base = K + batch * stride_kb
    V_base = V + batch * stride_vb

    m = tl.full((Bq,), float("-inf"), tl.float32)
    l = tl.full((Bq,), 0.0, tl.float32)
    acc = tl.full((Bq, Bd), 0.0, tl.float32)

    q_rows = q_tile * Bq + tl.arange(0, Bq)

    # One Q tile is fixed for the lifetime of the program.
    q_block_ptr = tl.make_block_ptr(
        base=Q_base,
        shape=(Nq, d),
        strides=(stride_qr, stride_qd),
        offsets=(q_tile * Bq, 0),
        block_shape=(Bq, Bd),
        order=(1, 0)
    )

    q = tl.load(
        q_block_ptr,
        boundary_check=(0, 1),
        padding_option="zero"
    )

    kt_block_ptr = tl.make_block_ptr(
        base=K_base,
        shape=(d, Nk),
        strides=(stride_kd, stride_kr),
        offsets=(0, 0),
        block_shape=(Bd, Bk),
        order=(0, 1)
    )

    v_block_ptr = tl.make_block_ptr(
        base=V_base,
        shape=(Nk, d),
        strides=(stride_vr, stride_vd),
        offsets=(0, 0),
        block_shape=(Bk, Bd),
        order=(1, 0)
    )

    # Part (c), TODO 2 (optional optimization): choose the loop limit so
    # wholly future K/V tiles are never loaded or computed in causal mode.
    # Keep the non-causal loop covering all Nk rows.
    k_end = Nk
    if is_causal:
        q_end = tl.minimum(
            (q_tile + 1) * Bq, Nq
        )

        k_end = tl.minimum(
            q_end, Nk
        )

    for k_start in range(0, k_end, Bk):
        
        # K is loaded in a transposed logical layout: (Bd, Bk).
        kt = tl.load(
            kt_block_ptr,
            boundary_check=(0, 1),
            padding_option="zero"
        )
    
        k_rows = k_start + tl.arange(0, Bk)
        k_mask = k_rows < Nk
    
        # Keep this computation unchanged. Invalid key columns must NOT
        # participate in the softmax even if their K/V loads are zero padded.
        s = tl.dot(q, kt, input_precision="ieee") * scale
        if is_causal:
            # Part (c), TODO 1: form a (Bq, Bk) mask from q_rows and k_rows.
            # Apply the causal mask here, before the padding mask and softmax.
            s = tl.where(
                q_rows[:, None] >= k_rows[None, :],
                s,
                -1e6
            )
        s = tl.where(k_mask[None, :], s, float("-inf"))
    
        m_new = tl.maximum(m, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)
        l = alpha * l + tl.sum(p, axis=1)
    
        # V is loaded in its original layout: (Bk, Bd).
        v = tl.load(
            v_block_ptr,
            boundary_check=(0, 1),
            padding_option="zero"
        )
    
        acc = alpha[:, None] * acc + tl.dot(
            p.to(v.dtype), v, input_precision="ieee"
        )
        m = m_new
    
        kt_block_ptr = tl.advance(
            kt_block_ptr, (0, Bk)
        )
    
        v_block_ptr = tl.advance(
            v_block_ptr, (Bk, 0)
        )

    out = acc / l[:, None]
    lse = m + tl.log(l)

    # Store this program's O and L tiles.
    O_base = O + batch * stride_ob
    L_base = L + batch * stride_lb

    o_block_ptr = tl.make_block_ptr(
        base=O_base,
        shape=(Nq, d),
        strides=(stride_or, stride_od),
        offsets=(q_tile * Bq, 0),
        block_shape=(Bq, Bd),
        order=(1, 0)
    )

    l_block_ptr = tl.make_block_ptr(
        base=L_base,
        shape=(Nq,),
        strides=(stride_lr,),
        offsets=(q_tile * Bq,),
        block_shape=(Bq,),
        order=(0, )
    )

    tl.store(
        o_block_ptr, 
        out.to(O.dtype.element_ty),
        boundary_check=(0, 1)
    )

    tl.store(
        l_block_ptr, 
        lse, 
        boundary_check=(0, )
    )


class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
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
            is_causal=is_causal,
            num_warps=4,
        )

        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, grad_out):
        return backward_from_ctx(ctx, grad_out)
