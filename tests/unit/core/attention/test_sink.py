"""Learnable attention sinks and packed sequences (numerics/sink.py), on CPU."""

import torch

from xfuser.core.attention import AttentionBackendType, registry
from xfuser.core.attention.numerics.sink import PackedSequences, apply_sink_, learnable_sink


def _reference(q, k, v, sink):
    """fp32 softmax over [scores, sink tokens], dropping the sink columns. q/k/v (S, H, D); sink (T, H)."""
    scores = torch.einsum("qhd,khd->hqk", q, k) * q.shape[-1] ** -0.5
    scores = torch.cat([scores, sink.t().unsqueeze(1).expand(-1, q.shape[0], -1)], dim=-1)
    probs = scores.softmax(-1)[..., : k.shape[0]]
    return torch.einsum("hqk,khd->qhd", probs, v)


def _plain(q, k, v):
    scores = torch.einsum("qhd,khd->hqk", q, k) * q.shape[-1] ** -0.5
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v), torch.logsumexp(scores, -1)


def test_sink_correction_matches_reference():
    torch.manual_seed(0)
    q, k, v = (torch.randn(37, 4, 16) for _ in range(3))
    sink = torch.randn(1, 4)
    out, lse = _plain(q, k, v)
    got = apply_sink_(out, lse, learnable_sink({"learnable_sink": sink}))
    torch.testing.assert_close(got, _reference(q, k, v, sink), atol=1e-5, rtol=1e-5)


def test_several_sink_tokens_add_up():
    torch.manual_seed(1)
    q, k, v = (torch.randn(21, 3, 8) for _ in range(3))
    sink = torch.randn(2, 3)
    out, lse = _plain(q, k, v)
    got = apply_sink_(out, lse, learnable_sink({"learnable_sink": sink}))
    torch.testing.assert_close(got, _reference(q, k, v, sink), atol=1e-5, rtol=1e-5)


def test_batched_layout():
    torch.manual_seed(2)
    q, k, v = (torch.randn(13, 2, 8) for _ in range(3))
    sink = torch.randn(1, 2)
    out, lse = _plain(q, k, v)
    got = apply_sink_(out.unsqueeze(0), lse.unsqueeze(0), learnable_sink({"learnable_sink": sink}))
    torch.testing.assert_close(got[0], _reference(q, k, v, sink), atol=1e-5, rtol=1e-5)


def test_packed_sequences_default_keys_to_queries():
    cu = torch.tensor([0, 3, 7], dtype=torch.int32)
    packed = PackedSequences.from_kwargs({"packed_cu_seqlens_q": cu, "packed_max_seqlen_q": 4})
    assert packed.cu_seqlens_k is cu and packed.max_seqlen_k == 4
    assert PackedSequences.from_kwargs({}) is None
    assert learnable_sink({}) is None


def test_sink_capable_backends():
    sinks = registry.types_where(sinks=True)
    assert {AttentionBackendType.AITER, AttentionBackendType.FLASH_3, AttentionBackendType.FLASH_4} <= sinks
    assert AttentionBackendType.SDPA_FLASH not in sinks
    assert AttentionBackendType.AITER_BF16 not in sinks
