"""Small GPU correctness cases for the block-pointer and causal refactors."""

import pytest
import torch

from cs336_systems.flash_attention_triton import FlashAttentionTriton


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("nq,nk", [(1, 1), (16, 32), (17, 33), (32, 70), (33, 65), (65, 33)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_pointer_refactor_shapes(nq, nk, dtype, is_causal):
    torch.manual_seed(0)
    q = torch.randn(2, nq, 64, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(2, nk, 64, device="cuda", dtype=dtype)
    v = torch.randn(2, nk, 64, device="cuda", dtype=dtype)
    out = FlashAttentionTriton.apply(q, k, v, is_causal)
    lse = out.grad_fn.saved_tensors[0]
    s = (q.float() @ k.float().transpose(-2, -1)) / 8
    if is_causal:
        q_rows = torch.arange(nq, device=q.device)
        k_rows = torch.arange(nk, device=q.device)
        s = torch.where(q_rows[:, None] >= k_rows[None, :], s, -1e6)
    expected = torch.softmax(s, dim=-1) @ v.float()
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, torch.logsumexp(s, dim=-1), rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pointer_refactor_late_max():
    q = torch.zeros(1, 16, 64, device="cuda", dtype=torch.float16)
    k = torch.zeros(1, 70, 64, device="cuda", dtype=torch.float16)
    v = torch.empty_like(k)
    q[..., 0] = 100
    k[:, :32, 0] = -80
    k[:, 64:, 0] = 80
    v[:, :32] = -1
    v[:, 32:64] = 2
    v[:, 64:] = 3
    q.requires_grad_()
    out = FlashAttentionTriton.apply(q, k, v, False)
    lse = out.grad_fn.saved_tensors[0]
    s = (q.float() @ k.float().transpose(-2, -1)) / 8
    torch.testing.assert_close(out, torch.full_like(out, 3))
    torch.testing.assert_close(lse, torch.logsumexp(s, dim=-1), rtol=1e-5, atol=1e-5)
