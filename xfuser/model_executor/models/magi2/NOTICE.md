# MAGI-2 vendored code: provenance and local changes

Source: [SandAI-org/MAGI-2-preview](https://github.com/SandAI-org/MAGI-2-preview) (`inference/`), Apache-2.0,
Copyright (c) 2025-2026 SandAI. The license text is in `LICENSE.magi2`.

Vendored subset: model definition, config, process-group helpers, Ulysses context
parallel and all-to-all primitives, checkpoint loading, the multi-head MoE
Triton kernels, the inference pipeline (`pipeline/`: engine, evaluator, pipeline
facade), the text/VAE/audio wrappers (`model/`: refiner, Qwen 3.5 text encoder,
SA audio VAE, Turbo VAED, VAE 2.2), the prompt enhancer (`prompt_enhancement/`)
and the preview/refiner JSON configs (`configs/`).

## Changes against upstream

| File | Change |
| --- | --- |
| all | Imports rewritten from `inference.*` to `xfuser.model_executor.models.magi2.*`. |
| `pipeline/`, `prompt_enhancement/`, `model/` (wrappers) | Vendored unchanged apart from the import rewrite. The prompt enhancer is a no-op unless `API_KEY` is set. |
| `configs/` | Copied from upstream; `${MAGI2_CKPT_ROOT}` placeholders are expanded at config construction. |
| `model/magi2_preview.py` | FlashAttention-3 / `magi_attn_extensions` imports and the FA3 varlen/dense call removed. Attention now goes through `attention.sink_attention`, which uses xDiT's attention backend registry (AITER on AMD Instinct, FA4 on Blackwell, FA3 on Hopper). The custom op is renamed `infra::magi2_attention_with_sink_cp`. The attention path is inference-only (raises if autograd is enabled). |
| `model/magi2_preview.py` | `magi_compile` / `magi_register_custom_op` come from `_compiler.py`, which falls back to no-ops when MagiCompiler is not installed. |
| `flash_mh_moe/triton/mh_moe_fwd.py` | Blackwell block config changed from `BLOCK_DE=32` to `16`: the d_head=256 kernel needed 576 tensor-memory columns on sm_100 (limit 512). Verified against a torch reference on B200. |
| `flash_mh_moe/triton/mh_moe_fwd.py` | ROCm block config `(BLOCK_T, BLOCK_DH, BLOCK_DE, stages, warps) = (128, 64, 32, 2, 4)` with `matrix_instr_nonkdim=32`: ROCm reports gfx950 as capability (9, 5), which selected the Hopper config (8 warps); the tuned config is 1.5x faster on MI355X and matches a torch reference. |
| `attention.py`, `_compiler.py` | New files (xDiT). |

xDiT-side changes needed by this package: `xfuser/core/attention/numerics/sink.py`
(packed varlen and attention-sink contract, fused sink correction) and the AITER,
FLASH_3 and FLASH_4 backends, whose specs declare `sinks=True`.
