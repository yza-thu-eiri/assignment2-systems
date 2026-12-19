"""CS336 A2 §4.2.2(a): tiled PyTorch FlashAttention-2 forward reference."""

import math

import torch

from cs336_systems.flash_attention_backward import backward_from_ctx


class FlashAttentionPyTorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        # Part (a) is non-causal; part (c) adds causal support to the Triton class.
        if is_causal:
            raise NotImplementedError("The PyTorch forward reference is non-causal.")
        B, Nq, d = Q.shape
        Nk = K.shape[1]
        Bq, Bk = 16, 16
        scale = 1 / math.sqrt(d)

        O = torch.empty_like(Q)
        L = torch.empty((B, Nq), device=Q.device, dtype=torch.float32)

        for i in range(0, Nq, Bq):
            Q_tile = Q[:, i:i+Bq, :].float()
            rows = Q_tile.shape[1]
            m = torch.full((B, rows, 1), float("-inf"),
                           device=Q.device, dtype=torch.float32)
            l = torch.zeros_like(m)
            O_acc = torch.zeros((B, rows, d), device=Q.device,
                                dtype=torch.float32)

            for j in range(0, Nk, Bk):
                K_tile = K[:, j:j+Bk, :].float()
                V_tile = V[:, j:j+Bk, :].float()

                S = (Q_tile @ K_tile.transpose(-2, -1)) * scale
                m_cur = S.amax(dim=-1, keepdim=True)
                m_new = torch.maximum(m, m_cur)

                # New tile is already expressed in the updated basis.
                P = torch.exp(S - m_new)
                alpha = torch.exp(m - m_new)
                l = alpha * l + P.sum(dim=-1, keepdim=True)
                O_acc = alpha * O_acc + P @ V_tile
                m = m_new

            O[:, i:i+Bq, :] = O_acc / l
            L[:, i:i+Bq] = (m + torch.log(l)).squeeze(-1)

        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, grad_out):
        return backward_from_ctx(ctx, grad_out)
