"""CS336 A2 flash_backward: shared PyTorch recomputation backward."""

import math

import torch


def flash_attention_backward(Q, K, V, O, dO, L, is_causal=False):
    """Return dQ, dK, dV using equations (13)-(19).

    Q, O, dO: (B, Nq, d)
    K, V:     (B, Nk, d)
    L:        (B, Nq), logsumexp saved by forward
    is_causal: same flag as forward

    Use FP32 intermediates for numerical stability (especially for BF16).
    Do not call softmax or autograd.grad; reconstruct probabilities from L.
    """
    B, Nq, d = Q.shape
    Nk = K.shape[1]
    scale = 1.0 / math.sqrt(d)

    # TODO (learner): implement the backward equations:
    Q = Q.float()
    K = K.float()
    V = V.float()
    O = O.float()
    dO = dO.float()
    L = L.float()

    # 2. Recompute S; apply the same causal mask as forward if needed.
    S = Q @ K.transpose(-2, -1) * scale
    if is_causal:
        q_rows = torch.arange(0, Nq, device=Q.device)
        k_cols = torch.arange(0, Nk, device=K.device)
        mask = q_rows[:, None] >= k_cols[None, :]
        S = torch.where(
            mask,
            S,
            -1e6
        )

    # 3. Reconstruct P from S and L.
    P = torch.exp(S - L[:, :, None])

    # 4. Compute dV and dP.
    dV = P.transpose(-2, -1) @ dO
    dP = dO @ V.transpose(-2, -1)

    # 1. Compute D from O and dO.
    D = torch.sum(
        O * dO,
        dim=-1,
        keepdim=True
    )

    # 5. Compute dS using D.
    dS = P * (dP - D)

    # 6. Compute dQ and dK.
    dQ = scale * dS @ K
    dK = scale * dS.transpose(-2, -1) @ Q

    # 7. Return dQ, dK, dV (the wrapper restores input dtypes).


    return dQ, dK, dV


# Compile once at module scope; compilation is lazy on the first invocation.
compiled_flash_attention_backward = torch.compile(flash_attention_backward)


def backward_from_ctx(ctx, grad_out):
    """Bridge both custom autograd.Function classes to the shared backward."""
    L, Q, K, V, O = ctx.saved_tensors
    dQ, dK, dV = compiled_flash_attention_backward(
        Q, K, V, O, grad_out, L, ctx.is_causal
    )
    # Gradients follow original forward inputs, not the helper's arguments.
    grads = (dQ.to(Q.dtype), dK.to(K.dtype), dV.to(V.dtype), None)
    # The optional is_causal argument may have been omitted at apply().
    return grads[:len(ctx.needs_input_grad)]
