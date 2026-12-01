"""Dao-AILab FlashAttention, v2 through v4, plus the fp8/fp4 recipes.

Three independent upstream packages, grouped here because they share the
dense/varlen shape and move together in practice. A machine may have any
subset -- FAv2 on ROCm without v3, say -- so none can be a plain import:
that would make selecting FLASH require FAv3 and FAv4 as well. Each is
resolved once, here, at the import that backend selection triggers. Whichever
is None, `requires` has already refused the specs that need it.
"""

import functools
import os

import torch

from xfuser.core.attention.numerics.layout import from_bshd, pack_kv, to_bshd
from xfuser.core.attention.numerics.sink import apply_sink_, learnable_sink, packed_sequences
from xfuser.core.attention.requirements import resolve
from xfuser.core.attention.spec import AttnCall

from .spec import (
    _FA2,
    _FA2_VARLEN,
    _FA3,
    _FA3_VARLEN,
    _FA4,
    _FA4_VARLEN,
    _FP4_QUANT,
)

FA2 = resolve(_FA2)
FA2_VARLEN = resolve(_FA2_VARLEN)
FA3 = resolve(_FA3)
FA3_VARLEN = resolve(_FA3_VARLEN)
FA4 = resolve(_FA4)
FA4_VARLEN = resolve(_FA4_VARLEN)
QUANTIZE_QK_TO_FP4 = resolve(_FP4_QUANT)


@functools.lru_cache(maxsize=None)
def _dtype_max(dtype):
    try:
        return torch.finfo(dtype).max
    except TypeError:
        return torch.iinfo(dtype).max


def per_tensor_quant(x, quant_dtype=torch.float8_e4m3fn):
    """Per-tensor fp8 quantisation returning the descale broadcast per batch
    and head, which is the layout FAv3 expects."""
    x = x.to(torch.float32)
    scale = torch.abs(x).max() / _dtype_max(quant_dtype)
    return (x / scale).to(quant_dtype), scale.expand(*x.shape[:2]).to(torch.float32)


def flash_2(query, key, value, call: AttnCall):
    # Deliberately not contiguous: FAv2 accepts the permuted view, so this
    # path never forces a copy.
    q, k, v = to_bshd(query, key, value)

    if call.varlen is None:
        out, softmax_lse, _ = FA2(
            q,
            k,
            v,
            dropout_p=call.dropout_p,
            causal=call.is_causal,
            return_attn_probs=True,
        )
    else:
        p = pack_kv(q, k, v, call.varlen)
        out = FA2_VARLEN(
            p.q,
            p.k,
            p.v,
            p.cu_seqlens_q,
            p.cu_seqlens_k,
            max_seqlen_q=p.max_seqlen_q,
            max_seqlen_k=p.max_seqlen_k,
            dropout_p=call.dropout_p,
            softmax_scale=p.head_dim**-0.5,
            causal=call.is_causal,
        )
        out, softmax_lse = p.unflatten(out), None

    return from_bshd(out), softmax_lse


def flash_3(query, key, value, call: AttnCall):
    q, k, v = to_bshd(query, key, value, contiguous=True)
    sink = learnable_sink(call.attention_kwargs)
    packed = packed_sequences(call.attention_kwargs, q)

    if packed is not None:
        out, softmax_lse = FA3_VARLEN(
            q.reshape(-1, *q.shape[2:]),
            k.reshape(-1, *k.shape[2:]),
            v.reshape(-1, *v.shape[2:]),
            packed.cu_seqlens_q,
            packed.cu_seqlens_k,
            max_seqlen_q=packed.max_seqlen_q,
            max_seqlen_k=packed.max_seqlen_k,
            causal=call.is_causal,
            return_attn_probs=True,
        )
        if sink is not None:
            apply_sink_(out, softmax_lse, sink)
        return from_bshd(out.view(*q.shape[:3], -1)), softmax_lse.unsqueeze(0)

    if call.varlen is None:
        out, softmax_lse = FA3(q, k, v, causal=call.is_causal, return_attn_probs=True)
        if sink is not None:
            apply_sink_(out, softmax_lse, sink)
    else:
        p = pack_kv(q, k, v, call.varlen)
        out, softmax_lse = FA3_VARLEN(
            p.q,
            p.k,
            p.v,
            p.cu_seqlens_q,
            p.cu_seqlens_k,
            max_seqlen_q=p.max_seqlen_q,
            max_seqlen_k=p.max_seqlen_k,
            causal=call.is_causal,
            return_attn_probs=True,
        )
        if sink is not None:
            apply_sink_(out, softmax_lse, sink)
        out = p.unflatten(out)

    return from_bshd(out), softmax_lse


def flash_3_fp8(query, key, value, call: AttnCall):
    query, q_descale = per_tensor_quant(query)
    key, k_descale = per_tensor_quant(key)
    value, v_descale = per_tensor_quant(value)

    q, k, v = to_bshd(query, key, value, contiguous=True)
    out, softmax_lse = FA3(
        q,
        k,
        v,
        causal=call.is_causal,
        return_attn_probs=True,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    return from_bshd(out), softmax_lse


def _sink_for_fa4(attention_kwargs, num_heads):
    """FAv4 takes the sink natively, as bf16 (H,); it cannot hold several sink tokens."""
    sink = (attention_kwargs or {}).get("learnable_sink")
    if sink is None:
        return {}
    if sink.dim() == 2:
        if sink.shape[0] != 1:
            raise NotImplementedError(
                f"FlashAttention-4 supports one sink token per head; got sink of shape {tuple(sink.shape)}."
            )
        sink = sink[0]
    if sink.shape != (num_heads,):
        raise ValueError(f"learnable_sink must have shape ({num_heads},), got {tuple(sink.shape)}.")
    return {"learnable_sink": sink.detach().to(torch.bfloat16).contiguous()}


@torch.compiler.disable  # FAv4 is not traceable
def flash_4(query, key, value, call: AttnCall):
    q, k, v = to_bshd(query, key, value, contiguous=True)
    sink_kwargs = _sink_for_fa4(call.attention_kwargs, q.shape[2])
    packed = packed_sequences(call.attention_kwargs, q)

    if packed is not None:
        out, softmax_lse = FA4_VARLEN(
            q.reshape(-1, *q.shape[2:]),
            k.reshape(-1, *k.shape[2:]),
            v.reshape(-1, *v.shape[2:]),
            cu_seqlens_q=packed.cu_seqlens_q,
            cu_seqlens_k=packed.cu_seqlens_k,
            max_seqlen_q=packed.max_seqlen_q,
            max_seqlen_k=packed.max_seqlen_k,
            causal=call.is_causal,
            **sink_kwargs,
        )
        return from_bshd(out.view(*q.shape[:3], -1)), softmax_lse

    if call.varlen is None:
        out, softmax_lse = FA4(q, k, v, causal=call.is_causal, **sink_kwargs)
    else:
        p = pack_kv(q, k, v, call.varlen)
        out, softmax_lse = FA4_VARLEN(
            p.q,
            p.k,
            p.v,
            cu_seqlens_q=p.cu_seqlens_q,
            cu_seqlens_k=p.cu_seqlens_k,
            max_seqlen_q=p.max_seqlen_q,
            max_seqlen_k=p.max_seqlen_k,
            causal=call.is_causal,
            **sink_kwargs,
        )
        out = p.unflatten(out)

    return from_bshd(out), softmax_lse


@torch.compiler.disable
def flash_4_fp4(query, key, value, call: AttnCall):
    """Q and K quantised to NVFP4; V stays bf16."""
    # cutlass-dsl accepts the CuTe tensors of the quantized Q and K only through
    # TVM-FFI. Set the variable here, so that only a run of this backend gets it.
    # cutlass-dsl reads it when it compiles a kernel, not when it is imported.
    os.environ.setdefault("CUTE_DSL_ENABLE_TVM_FFI", "1")
    q, k, v = to_bshd(query, key, value, contiguous=True)
    q_fp4, q_scale = QUANTIZE_QK_TO_FP4(q)
    k_fp4, k_scale = QUANTIZE_QK_TO_FP4(k)

    out, softmax_lse = FA4(q_fp4, k_fp4, v, causal=call.is_causal, mSFQ=q_scale, mSFK=k_scale)
    return from_bshd(out), softmax_lse
