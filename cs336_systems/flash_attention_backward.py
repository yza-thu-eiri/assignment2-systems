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
    # 1. Compute D from O and dO.
    # 2. Recompute S; apply the same causal mask as forward if needed.
    # 3. Reconstruct P from S and L.
    # 4. Compute dV and dP.
    # 5. Compute dS using D.
    # 6. Compute dQ and dK.
    # 7. Return dQ, dK, dV (the wrapper restores input dtypes).
    raise NotImplementedError("Implement flash_attention_backward.")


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
