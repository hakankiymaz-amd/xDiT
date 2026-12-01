"""MAGI-2 preview (text/image-to-video with synchronized audio) in the xDiT runner.

MAGI-2 is not a diffusers pipeline. Its code lives in the vendored package
``xfuser.model_executor.models.magi2`` and keeps its own process groups:

* context parallelism (Ulysses-style head/sequence all-to-all) is driven by
  ``--ulysses_degree``;
* expert parallelism spans the whole world, because MAGI-2's MoE requires
  ``ep_size == world_size`` in multi-GPU runs.

The denoiser attention runs through xDiT's attention backend registry, so
``--attention_backend`` selects AITER (AMD Instinct), FlashAttention-4
(Blackwell) or FlashAttention-3 (Hopper). Those are the backends with
attention-sink support (their specs declare ``sinks=True``).

Weights are not downloaded by this runner. Point ``MAGI2_CKPT_ROOT`` at a
directory containing ``preview/``, ``text_encoder/``, ``vae/``, ``turbo_vae/``,
``stable-audio-open-1.0/`` (the layout of ``sand-ai/MAGI-2-preview``).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.distributed as dist

from xfuser.config import xFuserArgs
from xfuser.core.distributed import (
    get_runtime_state,
    get_world_group,
    init_distributed_environment,
    initialize_runtime_state,
)
from xfuser.core.attention import registry as attention_registry
from xfuser.core.distributed.parallel_state import initialize_model_parallel as xdit_initialize_model_parallel
from xfuser.core.utils.runner_utils import log
from xfuser.model_executor.models.runner_models.base_model import (
    DefaultInputValues,
    DiffusionOutput,
    ModelCapabilities,
    ModelSettings,
    _parse_attention_backend,
    register_model,
    xFuserModel,
)
from xfuser.model_executor.models.runner_models.loading.contracts import (
    LoadRoute,
    LoadSupport,
)

MAGI2_CKPT_ENV = "MAGI2_CKPT_ROOT"
# The only duration MAGI-2 produces: 10 s at 12.5 fps.
MAGI2_CLIP_SECONDS = 10.0
MAGI2_FPS = 12.5
MAGI2_FRAMES = 125
# Largest preview the 272p/540p checkpoints are configured for. 1080p needs
# the refiner, which this runner does not drive yet.
MAGI2_MAX_AREA = 896 * 512
# Spatial latent grid is 16 pixels per token (vae_stride 16), so sizes must
# be multiples of 16.
MAGI2_RESOLUTION_DIVISOR = 16
# MAGI-2 splits its 256 experts across the world, so world_size must divide 256.
MAGI2_NUM_EXPERTS = 256
# Offload modes that keep every component on the GPU. Only applied on cards
# with enough memory; smaller cards keep the upstream defaults.
_GPU_RESIDENT_MIN_MEMORY_GB = 150


def _magi2_config_dir() -> Path:
    from xfuser.model_executor.models import magi2

    return Path(magi2.__file__).resolve().parent / "configs"


def _ckpt_root() -> str:
    root = os.environ.get(MAGI2_CKPT_ENV)
    if not root:
        raise ValueError(
            f"MAGI-2 weights are not configured. Download sand-ai/MAGI-2-preview "
            f"(about 307 GB) and set {MAGI2_CKPT_ENV} to the directory that contains "
            f"preview/, text_encoder/, vae/, turbo_vae/ and stable-audio-open-1.0/."
        )
    if not os.path.isdir(os.path.join(root, "preview")):
        raise ValueError(f"{MAGI2_CKPT_ENV}={root} has no preview/ directory.")
    return root


def _set_default_offload_modes() -> None:
    """Keep every MAGI-2 component resident on cards that can hold them.

    The upstream defaults round-trip the denoiser between CPU and GPU, which
    is what 80 GB cards need. On 183 GB B200s or 288 GB MI355Xs the round trip
    is pure cost.
    Explicit MAGI2_*_OFFLOAD_MODE settings always win.
    """
    if not torch.cuda.is_available():
        return
    total_gb = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1e9
    if total_gb < _GPU_RESIDENT_MIN_MEMORY_GB:
        return
    for component in ("MAGI2_PREVIEW", "MAGI2_TEXT_ENC", "MAGI2_VAE"):
        os.environ.setdefault(f"{component}_OFFLOAD_MODE", "gpu")


def _default_attention_backend() -> str:
    from xfuser.model_executor.models.magi2.attention import default_sink_backend

    return default_sink_backend().name.lower()


class Magi2Output(DiffusionOutput):
    """DiffusionOutput that also carries the decoded audio track per video."""

    def __init__(self, videos, audio_tracks, pipe_args) -> None:
        super().__init__(videos=videos, pipe_args=pipe_args)
        # One (waveform, sample_rate) pair per video, or None when there is no audio.
        self.audio_tracks = audio_tracks


@register_model("sand-ai/MAGI-2-preview")
@register_model("MAGI-2-preview")
class xFuserMagi2PreviewModel(xFuserModel):
    model_output_type = "video"
    # MAGI-2 writes frames at 12.5 fps (see evaluation_config.fps in its config).
    fps = MAGI2_FPS
    # hidden_size 3072 / head_dim 128 (magi2_preview.json). Ulysses splits these heads,
    # so the degree must divide 24; the shared check in base_model enforces that.
    attention_heads = 24

    # MAGI-2 loads its own checkpoint layout (see infra/checkpoint); xDiT's shared
    # loader does not apply.
    load_support = LoadSupport(
        meta_transformers=(),
        meta_text_encoders=(),
        replicated_meta=False,
        routes=LoadRoute.NONE,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=False,
        use_cfg_parallel=False,
        data_parallel_degree=False,
        use_parallel_vae=False,
        use_parallel_vae_encoder=False,
        fully_shard_degree=False,
        enable_slicing=False,
        enable_tiling=False,
        use_vae_channels_last_format=False,
        use_int8_gemms=False,
        use_fp8_gemms=False,
        use_fp8_text_encoder=False,
        use_fp4_gemms=False,
        use_fp6_gemms=False,
        supports_step_caching=False,
        use_fp8_comms=False,
        use_hybrid_attn_schedule=False,
        use_hybrid_gemm_schedule=False,
        cross_attention_backend=False,
        supports_sparse_attention_backends=False,
        supports_sparge_attention_backends=False,
        supports_distilled_weights=False,
    )
    default_input_values = DefaultInputValues(
        height=256,
        width=448,
        num_frames=MAGI2_FRAMES,
        num_inference_steps=100,
    )
    settings = ModelSettings(
        model_name="sand-ai/MAGI-2-preview",
        output_name="magi2_preview",
        model_output_type="video",
        resolution_divisor=MAGI2_RESOLUTION_DIVISOR,
        # Unused: save_output writes at the model's exact 12.5 fps, not an int rate.
        fps=12,
    )

    # --- configuration -----------------------------------------------------

    def _apply_default_attention_backend(self, config: xFuserArgs) -> None:
        if config.attention_backend is None:
            config.attention_backend = _default_attention_backend()
            log(f"--attention_backend not set, using MAGI-2 default: {config.attention_backend}")

    def _validate_config(self, config: xFuserArgs) -> None:
        super()._validate_config(config)
        if config.use_torch_compile:
            raise ValueError("MAGI-2 compiles its transformer itself (MagiCompiler). Remove --use_torch_compile.")
        if config.attention_backend is not None:
            backend = _parse_attention_backend(config.attention_backend, "attention backend")
            sink_backends = attention_registry.types_where(sinks=True)
            if backend not in sink_backends:
                supported = ", ".join(sorted(b.name.lower() for b in sink_backends))
                raise ValueError(
                    f"MAGI-2 needs an attention backend with attention-sink support; "
                    f"{backend.name.lower()} has none. Use one of: {supported}."
                )
        if config.input_images and len(config.input_images) > 1:
            raise ValueError("MAGI-2 takes at most one --input_images entry (first-frame image).")

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        frames = input_args.get("num_frames")
        if frames is not None and frames != MAGI2_FRAMES:
            raise ValueError(
                f"MAGI-2 produces {MAGI2_CLIP_SECONDS:.0f} s clips ({MAGI2_FRAMES} frames at "
                f"{MAGI2_FPS} fps); got --num_frames {frames}."
            )
        height, width = input_args["height"], input_args["width"]
        if height * width > MAGI2_MAX_AREA:
            raise ValueError(
                f"{width}x{height} needs the MAGI-2 refiner (1080p), which this runner does not "
                f"drive yet. Use up to 896x512 (for example 448x256 or 896x512)."
            )
        for flag, label in (("negative_prompt", "--negative_prompt"), ("guidance_scale", "--guidance_scale")):
            if input_args.get(flag) not in (None, ""):
                log(f"{label} is ignored: MAGI-2 uses its built-in negative prompt and CFG scales.")

    # --- loading -----------------------------------------------------------

    def _magi2_config(self, cp_size: int, ep_size: int, seed: int):
        from xfuser.model_executor.models.magi2.common.magi2_config import load_config

        _ckpt_root()  # validates the environment before the JSON is expanded
        cfg = load_config(str(_magi2_config_dir() / "magi2_preview.json"))
        cfg.engine_config.cp_size = cp_size
        cfg.engine_config.ep_size = ep_size
        cfg.engine_config.cp_strategy = "cp_ulysses" if cp_size > 1 else "none"
        cfg.engine_config.seed = seed
        return cfg

    def initialize(self, input_args: dict) -> None:
        """Set up distributed state, MAGI-2's process groups, the pipeline and xDiT's runtime state."""
        from xfuser.model_executor.models.magi2.infra.distributed import (
            initialize_expert_parallel as magi_initialize_expert_parallel,
            initialize_model_parallel as magi_initialize_model_parallel,
        )

        if not torch.distributed.is_initialized():
            init_distributed_environment()
        world_size = get_world_group().world_size
        cp_size = self.config.ulysses_degree or 1
        if world_size % cp_size != 0:
            raise ValueError(f"world size {world_size} is not divisible by --ulysses_degree {cp_size}.")
        if MAGI2_NUM_EXPERTS % world_size != 0:
            raise ValueError(
                f"MAGI-2 splits {MAGI2_NUM_EXPERTS} experts across the world, so world size "
                f"{world_size} must divide {MAGI2_NUM_EXPERTS} (use 1, 2, 4, 8, ... GPUs)."
            )
        seed = input_args.get("seed", 42)

        torch.cuda.set_device(get_world_group().local_rank)
        _set_default_offload_modes()

        magi_config = self._magi2_config(cp_size=cp_size, ep_size=world_size, seed=seed)
        magi_initialize_model_parallel(
            cp_size=cp_size,
            distributed_timeout_minutes=magi_config.engine_config.distributed_timeout_minutes,
        )
        magi_initialize_expert_parallel(world_size)

        self.pipe = self._load_model(magi_config)

        # xDiT's runtime state carries the attention backend that MAGI-2's attention
        # reads (magi2/attention.py). MAGI-2 owns its parallel layout, so no pipeline
        # is passed: the state is built from the engine config alone.
        self.engine_config, _ = self.config.create_config()
        # ExternalRuntimeState skips xDiT's model-parallel setup, but the runner's
        # timing code needs xDiT's replica group. Build it from the same config
        # RuntimeState would use.
        pc = self.engine_config.parallel_config
        xdit_initialize_model_parallel(
            data_parallel_degree=pc.dp_degree,
            classifier_free_guidance_degree=pc.cfg_degree,
            sequence_parallel_degree=pc.sp_degree,
            ulysses_degree=pc.ulysses_degree,
            ring_degree=pc.ring_degree,
            tensor_parallel_degree=pc.tp_degree,
            pipeline_parallel_degree=pc.pp_degree,
            fully_shard_degree=pc.fs_degree,
            vae_parallel_size=pc.vae_parallel_size,
            use_parallel_vae=pc.use_parallel_vae,
        )
        initialize_runtime_state(None, self.engine_config)
        log(f"MAGI-2 ready: cp={cp_size} ep={world_size} attention={get_runtime_state().attention_backend.name}")

    def _load_model(self, magi_config=None):
        """Build MAGI-2's pipeline (text encoder, VAEs, audio, denoiser) on this rank.

        Called from initialize() after MAGI-2's process groups exist, because the
        checkpoint loader shards by those groups.
        """
        from xfuser.model_executor.models.magi2.pipeline.pipeline import Magi2Pipeline

        if magi_config is None:
            raise ValueError("MAGI-2 must be loaded through initialize(), which builds its config.")
        log("Loading MAGI-2 preview pipeline...")
        return Magi2Pipeline(magi_config)

    # --- no diffusers pipeline behind this model ----------------------------

    def _decoding_vaes(self):
        return []

    def prepare_run(self, input_args: dict) -> None:
        pass

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        pass

    def _enable_options(self) -> None:
        pass

    def _apply_step_cache(self) -> None:
        raise NotImplementedError("MAGI-2 does not support step caching.")

    def _compile_model(self, input_args: dict) -> None:
        raise NotImplementedError("MAGI-2 compiles itself; --use_torch_compile is not used.")

    def _get_compiled_pipe_components(self):
        return []

    # --- generation --------------------------------------------------------

    @staticmethod
    def _single_prompt(prompt) -> str:
        if isinstance(prompt, (list, tuple)):
            if len(prompt) != 1:
                raise ValueError("MAGI-2 generates one video per run; pass a single --prompt.")
            prompt = prompt[0]
        return str(prompt)

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        from xfuser.model_executor.models.magi2.prompt_enhancement import enhance_prompt

        prompt = self._single_prompt(input_args["prompt"])
        image = (input_args.get("input_images") or [None])[0]
        seed = input_args["seed"]
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            # Without an API key in the enhancer this returns the prompt unchanged.
            prompt = enhance_prompt(prompt, image)
        if dist.is_initialized() and dist.get_world_size() > 1:
            prompt_box = [prompt]
            dist.broadcast_object_list(prompt_box, src=0)
            prompt = prompt_box[0]

        engine = self.pipe.evaluator.inference_engine
        video_np, audio_np = engine.evaluate(
            prompt=prompt,
            image=image,
            seconds=MAGI2_CLIP_SECONDS,
            preview_width=input_args["width"],
            preview_height=input_args["height"],
            br_num_inference_steps=input_args["num_inference_steps"],
        )
        # The video only exists on context-parallel group leaders (rank 0 is always one),
        # and runner.save() writes from the last rank. So rank 0 broadcasts the result.
        sample_rate = engine.audio_vae.sample_rate if audio_np is not None and engine.audio_vae is not None else None
        payload = [(video_np, audio_np, sample_rate) if rank == 0 else None]
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.broadcast_object_list(payload, src=0)
        video_np, audio_np, sample_rate = payload[0]

        audio_tracks = [(audio_np, sample_rate)] if audio_np is not None else [None]
        return Magi2Output(videos=[video_np], audio_tracks=audio_tracks, pipe_args=input_args)

    # --- output ------------------------------------------------------------

    def save_output(self, output: DiffusionOutput) -> None:
        from xfuser.model_executor.models.magi2.pipeline.pipeline import Magi2Evaluator

        if not output.videos:
            raise NotImplementedError("No video to save.")
        tracks = getattr(output, "audio_tracks", None) or [None] * len(output.videos)
        for index, (video, pipe_args) in enumerate(output.get_outputs()):
            name = self.get_output_name(pipe_args)
            prefix = os.path.join(self.config.output_directory, f"{name}_{index}")
            Magi2Evaluator._save_video(video, prefix, MAGI2_CLIP_SECONDS, output_fps=MAGI2_FPS)
            track = tracks[index]
            if track is not None:
                audio_np, sample_rate = track
                Magi2Evaluator._mux_audio(prefix, audio_np, sample_rate)
            log(f"Output video saved to {prefix}.mp4")
