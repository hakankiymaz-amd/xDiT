"""MAGI-2 attention routed through xDiT's attention backend registry.

The upstream MAGI-2 preview model calls Hopper-only FlashAttention-3 kernels
directly. This module replaces that call with xDiT's backend registry, so the
backend is chosen like for every other xDiT model (``--attention_backend``,
auto-selection) and runs on Blackwell via FlashAttention-4 and on AMD Instinct
via AITER.

MAGI-2 attention has two features beyond plain flash attention:

* packed varlen sequences (cond and uncond CFG samples share one packed
  sequence, delimited by ``cu_seqlens``);
* a learned per-head attention sink (a virtual key with logit ``sink`` and a
  zero value).

Both are passed through ``attention_kwargs`` using the contract documented in
``xfuser.core.attention.numerics.sink`` and honoured by the backends whose spec
declares ``sinks=True``.
"""

import os
from typing import Optional

import torch

from xfuser import envs
from xfuser.core.attention import AttentionBackendType, AttnCall, registry
from xfuser.core.distributed.runtime_state import (
    get_runtime_state,
    runtime_state_is_initialized,
)
from xfuser.envs import PACKAGES_CHECKER

ENV_ATTENTION_BACKEND = "MAGI2_ATTENTION_BACKEND"


def sink_capable_backends() -> frozenset:
    return registry.types_where(sinks=True)


def default_sink_backend() -> AttentionBackendType:
    """The fastest installed sink-capable backend on this platform."""
    info = PACKAGES_CHECKER.get_packages_info()
    if envs._is_hip():
        if info.get("has_aiter"):
            return AttentionBackendType.AITER
    elif info.get("has_flash_attn_4"):
        return AttentionBackendType.FLASH_4
    elif info.get("has_flash_attn_3"):
        return AttentionBackendType.FLASH_3
    raise RuntimeError(
        "MAGI-2 needs an attention backend with attention-sink support: AITER (AMD Instinct), "
        "FlashAttention-4 (Blackwell) or FlashAttention-3 (Hopper). None is installed."
    )


def check_sink_capable(backend: AttentionBackendType) -> None:
    if backend not in sink_capable_backends():
        supported = ", ".join(sorted(b.name.lower() for b in sink_capable_backends()))
        raise NotImplementedError(
            f"Attention backend {backend.name} cannot run MAGI-2 (needs packed varlen "
            f"sequences with attention sinks). Use one of: {supported}."
        )


def resolve_attention_backend() -> AttentionBackendType:
    """Pick the backend for the current call.

    Order: the runtime state (set by ``--attention_backend`` or the auto
    selection), then the ``MAGI2_ATTENTION_BACKEND`` environment variable, then
    the fastest installed sink-capable backend.
    """
    if runtime_state_is_initialized():
        backend = get_runtime_state().attention_backend
    elif os.environ.get(ENV_ATTENTION_BACKEND):
        name = os.environ[ENV_ATTENTION_BACKEND].upper()
        try:
            backend = AttentionBackendType[name]
        except KeyError as exc:
            raise ValueError(f"{ENV_ATTENTION_BACKEND}={name!r} is not an attention backend.") from exc
    else:
        backend = default_sink_backend()
    check_sink_capable(backend)
    return backend


def sink_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    max_seqlen_q: int,
    max_seqlen_k: int,
    sink: Optional[torch.Tensor],
    softcap: float = -1.0,
    backend: Optional[AttentionBackendType] = None,
) -> torch.Tensor:
    """Attention over packed tokens with an optional per-head sink.

    Args:
        q, k, v: ``(S, H, D)`` bf16 tensors, sequences packed along ``S``.
        cu_seqlens_q / cu_seqlens_k: int32 cumulative lengths, or ``None`` to
            treat the whole of ``S`` as one sequence.
        sink: ``(sink_tokens, H)`` or ``(H,)`` logits, or ``None``.
        softcap: MAGI-2 disables softcapping (``<= 0``); anything else is rejected.

    Returns:
        ``(S, H, D)`` attention output in the dtype of ``q``.
    """
    if softcap is not None and softcap > 0:
        raise NotImplementedError("MAGI-2 attention softcap is not supported through xDiT backends.")
    backend = backend or resolve_attention_backend()
    spec = registry.get(backend)

    attention_kwargs = {}
    if cu_seqlens_q is not None:
        attention_kwargs.update(
            packed_cu_seqlens_q=cu_seqlens_q.to(torch.int32).contiguous(),
            packed_cu_seqlens_k=cu_seqlens_k.to(torch.int32).contiguous(),
            packed_max_seqlen_q=int(max_seqlen_q),
            packed_max_seqlen_k=int(max_seqlen_k),
        )
    if sink is not None:
        attention_kwargs["learnable_sink"] = sink

    # Backends take (B, H, S, D); transposing a contiguous (1, S, H, D) view
    # avoids a copy because the backends permute back to BSHD.
    out, _ = spec.run(
        q.unsqueeze(0).transpose(1, 2),
        k.unsqueeze(0).transpose(1, 2),
        v.unsqueeze(0).transpose(1, 2),
        AttnCall(attention_kwargs=attention_kwargs),
    )
    return out.transpose(1, 2).squeeze(0)
