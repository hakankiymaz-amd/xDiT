"""Weightless smoke test: vendored MAGI-2 transformer with xDiT attention backends.

Builds a reduced MAGI-2 preview transformer (same layer structure, fewer layers
and experts) with random weights, runs one forward pass of a packed CFG batch
(cond + uncond samples, video + audio + text tokens) through

  1. the xDiT attention registry (AITER on AMD Instinct, FlashAttention-4 on Blackwell), and
  2. a pure-torch fp32 sink-attention reference,

and compares the two outputs. Run with one GPU, or with ``torchrun`` for the
Ulysses context-parallel and expert-parallel paths::

    python tests/magi2_attention_smoke.py
    torchrun --nproc_per_node=2 tests/magi2_attention_smoke.py --cp 2 --ep 2

``--skip-load`` instead uses MAGI-2's own ``SKIP_LOAD_MODEL`` initialization
(zero weights) and only checks that the forward pass runs and is finite.
"""

import argparse
import os

import torch
import torch.distributed as dist


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cp", type=int, default=1)
    p.add_argument("--ep", type=int, default=1)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--experts", type=int, default=32)
    p.add_argument("--video-grid", type=int, nargs=3, default=[4, 12, 12])
    p.add_argument("--audio-tokens", type=int, default=24)
    p.add_argument("--text-tokens", type=int, default=40)
    p.add_argument("--skip-load", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def build_config(args):
    from xfuser.model_executor.models.magi2.common.magi2_config import ModelConfig, MoEConfig

    n = args.layers
    return ModelConfig(
        num_layers=n,
        num_heads_q=24,
        num_heads_kv=24,
        mm_layers=[0, 1, n - 2, n - 1],
        moe_config=MoEConfig(num_experts=args.experts, moe_layers=list(range(2, n - 2))),
    )


def random_init(model, seed):
    from xfuser.model_executor.models.magi2.model import magi2_preview as mp

    g = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, mp.MultiModalityRMSNorm):
                mod.weight.zero_()
        for name, p in model.named_parameters():
            if "expert_bias" in name or name.endswith(".weight") and p.ndim == 1:
                p.zero_()
                continue
            if "sinks" in name:
                # sink logits comparable to the log of the key count so the sink really matters
                p.copy_((6.0 + torch.randn(p.shape, generator=g, device=p.device)).to(p.dtype))
                continue
            p.copy_((torch.randn(p.shape, generator=g, device=p.device) * 0.02).to(p.dtype))


def build_inputs(args, device):
    from xfuser.model_executor.models.magi2.model import magi2_preview as mp

    t, h, w = args.video_grid
    nv, na, nt = t * h * w, args.audio_tokens, args.text_tokens
    per_sample = nv + na + nt
    channels = 5120  # text feature width, the widest input
    x = torch.randn(2 * per_sample, channels, device=device, dtype=torch.float32)

    coords, modality = [], []
    for _ in range(2):  # cond, uncond
        coords.append(mp.get_coords((t, h, w), (t, h, w), device=device))
        coords.append(mp.get_coords((na, 1, 1), (na, 1, 1), device=device))
        coords.append(mp.get_coords((nt, 1, 1), (nt, 1, 1), device=device))
        modality += [mp.Modality.VIDEO] * nv + [mp.Modality.AUDIO] * na + [mp.Modality.TEXT] * nt
    coords = torch.cat(coords, 0)
    modality = torch.tensor([int(m) for m in modality], device=device, dtype=torch.long)
    cu = torch.tensor([0, per_sample, 2 * per_sample], device=device, dtype=torch.int32)
    handler = mp.VarlenHandler(cu, cu, per_sample, per_sample)
    return x, coords, modality, handler


def reference_sink_attention(q, k, v, *, cu_seqlens_q, cu_seqlens_k, sink, **_):
    """fp32 per-sequence attention with a sink; same signature as the xDiT adapter."""
    out = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    scale = q.shape[-1] ** -0.5
    if cu_seqlens_q is None:
        cu_seqlens_q = cu_seqlens_k = torch.tensor([0, q.shape[0]])
    cu_q, cu_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for i in range(len(cu_q) - 1):
        qs, qe, ks, ke = cu_q[i], cu_q[i + 1], cu_k[i], cu_k[i + 1]
        scores = torch.einsum("qhd,khd->hqk", q[qs:qe].float(), k[ks:ke].float()) * scale
        if sink is not None:
            s = sink.float().t().unsqueeze(1).expand(-1, qe - qs, -1)
            scores = torch.cat([scores, s], dim=-1)
        probs = scores.softmax(-1)[..., : ke - ks]
        out[qs:qe] = torch.einsum("hqk,khd->qhd", probs, v[ks:ke].float())
    return out.to(q.dtype)


def main():
    args = parse_args()
    if args.skip_load:
        os.environ["SKIP_LOAD_MODEL"] = "1"
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29533")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))

    from xfuser.model_executor.models.magi2.infra.distributed import (
        initialize_expert_parallel,
        initialize_model_parallel,
    )

    initialize_model_parallel(cp_size=args.cp)
    initialize_expert_parallel(args.ep)

    from xfuser.model_executor.models.magi2.model import magi2_preview as mp

    torch.manual_seed(args.seed)
    cfg = build_config(args)
    model = mp.Transformer(cfg, ep_size=args.ep).cuda()
    if not args.skip_load:
        random_init(model, args.seed)
    model.eval()
    inputs = build_inputs(args, "cuda")

    def run(label):
        with torch.inference_mode():
            out = model(inputs[0], inputs[1], inputs[2], inputs[3])
        torch.cuda.synchronize()
        if rank == 0:
            print(
                f"[{label}] out {tuple(out.shape)} finite={bool(torch.isfinite(out).all())} "
                f"absmean={out.abs().mean().item():.4e}",
                flush=True,
            )
        return out

    out_xdit = run("xdit-attention")
    if args.skip_load:
        assert torch.isfinite(out_xdit).all()
        if rank == 0:
            print("SKIP_LOAD_MODEL smoke test OK")
        dist.destroy_process_group()
        return

    original = mp.sink_attention
    per_call = []

    def checked_sink_attention(q, k, v, **kw):
        """Run the xDiT path and the reference on identical inputs, record the gap."""
        out = original(q, k, v, **kw)
        ref = reference_sink_attention(q, k, v, **kw)
        nosink = reference_sink_attention(q, k, v, **{**kw, "sink": None})
        per_call.append(
            (
                ((out.float() - ref.float()).norm() / ref.float().norm()).item(),
                ((nosink.float() - ref.float()).norm() / ref.float().norm()).item(),
            )
        )
        return out

    mp.sink_attention = checked_sink_attention
    try:
        run("xdit-attention-per-call-check")
    finally:
        mp.sink_attention = original
    worst = max(e for e, _ in per_call)
    weakest_control = min(c for _, c in per_call)
    if rank == 0:
        print(
            f"per-call attention check over {len(per_call)} calls: worst relative L2 error "
            f"{worst:.3e}; dropping the sink would change each call by at least {weakest_control:.3e}",
            flush=True,
        )
    assert worst < 1e-2, f"xDiT attention backend deviates from reference: {worst:.3e}"
    assert worst * 10 < weakest_control, "per-call check is not sensitive to the attention sink"
    mp.sink_attention = reference_sink_attention
    try:
        out_ref = run("torch-reference")
    finally:
        mp.sink_attention = original

    # Sensitivity control: the same reference without the sink must differ far more
    # than the xDiT path does, otherwise this test could not detect a lost sink.
    mp.sink_attention = lambda *a, sink=None, **kw: reference_sink_attention(*a, sink=None, **kw)
    try:
        out_nosink = run("torch-reference-without-sink")
    finally:
        mp.sink_attention = original
    nosink_rel = ((out_nosink - out_ref).norm() / out_ref.norm()).item()

    diff = (out_xdit - out_ref).abs()
    rel = diff.norm() / out_ref.norm()
    if rank == 0:
        print(
            f"relative L2 error {rel.item():.3e}   max abs diff {diff.max().item():.3e}   "
            f"mean abs diff {diff.mean().item():.3e}",
            flush=True,
        )
        print(f"end-to-end control: dropping the sink changes the output by {nosink_rel:.3e} (relative L2)")
    assert torch.isfinite(out_xdit).all()
    assert rel.item() < 5e-2, f"xDiT attention output deviates from reference: {rel.item():.3e}"
    if rank == 0:
        print("MAGI-2 attention swap: OK")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
