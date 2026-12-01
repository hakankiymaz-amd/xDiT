"""Packed varlen attention with a learnable sink, on every installed backend that declares sinks=True."""

import pytest
import torch

from xfuser.core.attention import AttentionBackendType, registry
from xfuser.core.attention.numerics.sink import apply_sink_


def reference_sink_attention(q, k, v, cu, sink):
    """fp32 reference. q/k/v: (S, H, D); sink: (T, H) logits or None."""
    out = torch.empty_like(q, dtype=torch.float32)
    scale = q.shape[-1] ** -0.5
    for i in range(len(cu) - 1):
        a, b = int(cu[i]), int(cu[i + 1])
        scores = torch.einsum("qhd,khd->hqk", q[a:b].float(), k[a:b].float()) * scale
        if sink is not None:
            scores = torch.cat([scores, sink.float().t().unsqueeze(1).expand(-1, b - a, -1)], dim=-1)
        probs = scores.softmax(dim=-1)[..., : b - a]
        out[a:b] = torch.einsum("hqk,khd->qhd", probs, v[a:b].float())
    return out


def _sink_backends():
    if not torch.cuda.is_available():
        return []
    return sorted(
        (b for b in registry.types_where(sinks=True) if registry.available(b) is None),
        key=lambda b: b.name,
    )


def _sink_near_lse(q, k, cu, tokens):
    """Sink logits within a few nats of each head's LSE, so that dropping the sink changes the output."""
    a, b = int(cu[0]), int(cu[1])
    scores = torch.einsum("qhd,khd->hqk", q[a:b].float(), k[a:b].float()) * q.shape[-1] ** -0.5
    lse = torch.logsumexp(scores, dim=-1).mean(-1)
    offsets = torch.linspace(-2.0, 2.0, lse.numel(), device=q.device)
    return (lse + offsets).expand(tokens, -1).contiguous()


@pytest.mark.skipif(not _sink_backends(), reason="needs a GPU with a sink-capable attention backend")
@pytest.mark.parametrize("backend", _sink_backends(), ids=lambda b: b.name)
@pytest.mark.parametrize("sink_tokens", [0, 1, 2], ids=["nosink", "sink", "2sinks"])
@pytest.mark.parametrize("lens", [[640], [301, 128, 517]], ids=["dense", "varlen"])
def test_backend_matches_reference(backend, sink_tokens, lens):
    from xfuser.model_executor.models.magi2.attention import sink_attention

    if backend == AttentionBackendType.FLASH_4 and sink_tokens > 1:
        pytest.skip("FlashAttention-4 takes one sink token per head")
    torch.manual_seed(0)
    h, d = 24, 128
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    q, k, v = (torch.randn(sum(lens), h, d, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    sink = _sink_near_lse(q, k, cu, sink_tokens) if sink_tokens else None

    got = sink_attention(
        q,
        k,
        v,
        cu_seqlens_q=cu if len(lens) > 1 else None,
        cu_seqlens_k=cu if len(lens) > 1 else None,
        max_seqlen_q=max(lens),
        max_seqlen_k=max(lens),
        sink=sink,
        backend=backend,
    )
    ref = reference_sink_attention(q, k, v, cu.cpu(), sink)
    assert got.shape == q.shape and got.dtype == torch.bfloat16
    torch.testing.assert_close(got.float(), ref, atol=2e-2, rtol=2e-2)
    if sink is not None:
        unsunk = reference_sink_attention(q, k, v, cu.cpu(), None)
        assert (unsunk - ref).abs().max() > 0.1, "the sink is too weak for this test to detect a dropped sink"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("shape", [(1, 777, 3, 128), (2, 300, 5, 64)])
def test_triton_sink_kernel_matches_torch(shape):
    torch.manual_seed(0)
    b, s, h, d = shape
    out = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
    lse = torch.randn(b, h, s, device="cuda") * 3
    sink = torch.randn(h, device="cuda") * 3
    expected = (out.float() * torch.sigmoid(lse - sink.view(1, -1, 1)).transpose(1, 2).unsqueeze(-1)).bfloat16()
    got = apply_sink_(out.clone(), lse, sink)
    torch.testing.assert_close(got, expected, atol=1e-2, rtol=1e-2)
    flat = apply_sink_(out[0].clone(), lse[0], sink)
    torch.testing.assert_close(flat, expected[0], atol=1e-2, rtol=1e-2)
