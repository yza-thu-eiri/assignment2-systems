"""Independent learner checks for optional Algorithm 2, without changing staff adapters."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _inputs(nq, nk, d, causal, dtype=torch.float32):
    torch.manual_seed(336)
    q = torch.randn(2, nq, d, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(2, nk, d, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    do = torch.randn_like(q)
    # FP32 reference, independent of the learner kernels.
    scores = q.float() @ k.float().transpose(-2, -1) / d**0.5
    if causal:
        mask = torch.arange(nq, device="cuda")[:, None] >= torch.arange(nk, device="cuda")[None, :]
        scores = scores.masked_fill(~mask, float("-inf"))
    l = scores.logsumexp(-1)
    out = scores.softmax(-1) @ v.float()
    expected = torch.autograd.grad(out, (q, k, v), do.float())
    return q.detach(), k.detach(), v.detach(), do, out.detach(), l.detach(), expected


@pytest.mark.parametrize("n,d", [(128, 64), (37, 19)])
def test_tiled_backward_d(n, d):
    from cs336_systems.flash_attention_backward_triton import compute_d
    q, k, v, do, out, l, _ = _inputs(n, n, d, False)
    expected = (out.float() * do.float()).sum(-1)
    torch.testing.assert_close(compute_d(out, do), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("nq,nk,d", [(128, 128, 64), (37, 85, 32)])
def test_tiled_backward_dkv(causal, nq, nk, d):
    from cs336_systems.flash_attention_backward_triton import compute_dkv
    q, k, v, do, out, l, expected = _inputs(nq, nk, d, causal)
    D = (out * do).sum(-1)
    dk, dv = compute_dkv(q, k, v, do, l, D, causal)
    torch.testing.assert_close(dk, expected[1], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dv, expected[2], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("nq,nk,d", [(128, 128, 64), (37, 85, 32)])
def test_tiled_backward_dq(causal, nq, nk, d):
    from cs336_systems.flash_attention_backward_triton import compute_dq
    q, k, v, do, out, l, expected = _inputs(nq, nk, d, causal)
    D = (out * do).sum(-1)
    dq = compute_dq(q, k, v, do, l, D, causal)
    torch.testing.assert_close(dq, expected[0], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("causal", [False, True])
def test_tiled_backward_full(causal):
    from cs336_systems.flash_attention_backward_triton import FlashAttentionFullTriton
    q, k, v, do, out, l, expected = _inputs(128, 128, 64, causal)
    q, k, v = (x.requires_grad_(True) for x in (q, k, v))
    actual = torch.autograd.grad(FlashAttentionFullTriton.apply(q, k, v, causal), (q, k, v), do)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("nq,nk,d,bq,bk", [(85, 37, 19, 32, 16), (37, 85, 19, 16, 32)])
@pytest.mark.parametrize("causal", [False, True])
def test_tiled_backward_asymmetric_tiles(dtype, nq, nk, d, bq, bk, causal):
    from cs336_systems.flash_attention_backward_triton import compute_d, compute_dkv, compute_dq

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 required")

    q, k, v, do, out, l, expected = _inputs(nq, nk, d, causal, dtype)
    D = compute_d(out, do)
    torch.testing.assert_close(D, (out.float() * do.float()).sum(-1), rtol=1e-4, atol=1e-4)
    dk, dv = compute_dkv(q, k, v, do, l, D, causal, bq=bq, bk=bk)
    dq = compute_dq(q, k, v, do, l, D, causal, bq=bq, bk=bk)
    # BF16 dot operands round P and dS before FP32 accumulation.
    tol = 3e-2 if dtype == torch.bfloat16 else 1e-2
    for actual, reference in zip((dq, dk, dv), expected):
        torch.testing.assert_close(actual, reference, rtol=tol, atol=tol)
