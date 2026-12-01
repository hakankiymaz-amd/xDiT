"""Packed varlen sequences and learnable attention sinks, for backends with ``sinks=True``.

A model that packs several sequences along S (MAGI-2 packs its cond and uncond
CFG samples this way) passes these ``attention_kwargs``, with q/k/v shaped
(1, H, S_total, D):

    packed_cu_seqlens_q / packed_cu_seqlens_k : int32 (num_seqs + 1,)
    packed_max_seqlen_q / packed_max_seqlen_k : int
    learnable_sink                            : (H,) or (sink_tokens, H) logits

Unlike ``indices_k`` packing, which filters keys of a padded batch, here the
queries are packed too, so the kernel sees one flat token axis.

A sink is a virtual extra key with logit ``sink`` and a zero value. It only
adds exp(sink) to the softmax denominator, so a kernel that returns its
log-sum-exp can apply it afterwards: out' = out * sigmoid(lse - sink).
"""

from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl
from torch.library import custom_op


@dataclass(frozen=True)
class PackedSequences:
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int

    @classmethod
    def from_kwargs(cls, attention_kwargs: Optional[dict]) -> Optional["PackedSequences"]:
        kwargs = attention_kwargs or {}
        cu_q = kwargs.get("packed_cu_seqlens_q")
        if cu_q is None:
            return None
        cu_k = kwargs.get("packed_cu_seqlens_k")
        max_q = kwargs["packed_max_seqlen_q"]
        max_k = kwargs.get("packed_max_seqlen_k")
        return cls(
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_q if cu_k is None else cu_k,
            max_seqlen_q=int(max_q),
            max_seqlen_k=int(max_q if max_k is None else max_k),
        )


def packed_sequences(attention_kwargs: Optional[dict], query_bshd: torch.Tensor) -> Optional[PackedSequences]:
    packed = PackedSequences.from_kwargs(attention_kwargs)
    if packed is not None and query_bshd.shape[0] != 1:
        raise ValueError(f"Packed varlen attention requires batch size 1, got {query_bshd.shape[0]}.")
    return packed


def learnable_sink(attention_kwargs: Optional[dict]) -> Optional[torch.Tensor]:
    """The per-head sink logits as fp32 (H,), with several sink tokens folded into one."""
    sink = (attention_kwargs or {}).get("learnable_sink")
    if sink is None:
        return None
    sink = sink.detach().float()
    if sink.dim() == 2:
        # Several sink tokens add up in the softmax denominator.
        sink = sink[0] if sink.shape[0] == 1 else torch.logsumexp(sink, dim=0)
    return sink.contiguous()


@triton.jit
def _apply_sink_kernel(
    out_ptr,
    lse_ptr,
    sink_ptr,
    seq_len,
    stride_ob,
    stride_os,
    stride_oh,
    stride_lb,
    stride_lh,
    stride_ls,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_s = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    mask_s = offs_s < seq_len
    lse = tl.load(lse_ptr + batch * stride_lb + head * stride_lh + offs_s * stride_ls, mask=mask_s, other=0.0)
    scale = tl.sigmoid(lse - tl.load(sink_ptr + head))
    ptrs = out_ptr + batch * stride_ob + head * stride_oh + offs_s[:, None] * stride_os + offs_d[None, :]
    mask = mask_s[:, None] & (offs_d[None, :] < HEAD_DIM)
    out = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
    tl.store(ptrs, (out * scale[:, None]).to(out_ptr.dtype.element_ty), mask=mask)


@custom_op("xfuser::apply_attention_sink", mutates_args=("out",))
def _apply_sink_(out: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor) -> None:
    batch, seq_len, heads, head_dim = out.shape
    block_s = 64
    _apply_sink_kernel[(triton.cdiv(seq_len, block_s), heads, batch)](
        out,
        lse,
        sink,
        seq_len,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        HEAD_DIM=head_dim,
        BLOCK_S=block_s,
        BLOCK_D=triton.next_power_of_2(head_dim),
    )


def apply_sink_(out: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """Fold a per-head sink into an attention output, in place.

    ``out``: (B, S, H, D) or flat (S, H, D); ``lse``: (B, H, S) or (H, S), the
    natural-log LSE of the scaled scores; ``sink``: fp32 (H,).
    """
    flat = out.dim() == 3
    out4 = out.unsqueeze(0) if flat else out
    lse3 = (lse.unsqueeze(0) if flat else lse).float()
    if out4.is_cuda and out4.stride(-1) == 1:
        _apply_sink_(out4, lse3, sink.to(out4.device))
    else:
        scale = torch.sigmoid(lse3 - sink.view(1, -1, 1)).transpose(1, 2).unsqueeze(-1)
        out4.copy_((out4.float() * scale).to(out4.dtype))
    return out
