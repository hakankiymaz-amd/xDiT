"""MAGI-2 runner adapter: registration, config validation and argument rules (CPU only).

The end-to-end path (weights, multi-GPU generation, mp4 with audio) is covered by
running ``python -m xfuser.runner --model sand-ai/MAGI-2-preview`` under torchrun;
these tests cover the rules that must hold before any GPU work starts.
"""

import pytest
import torch

from xfuser.config import xFuserArgs
from xfuser.core.attention import AttentionBackendType
from xfuser.model_executor.models.magi2 import attention
from xfuser.model_executor.models.runner_models import magi2 as runner
from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY


def _model_instance():
    """A runner instance without running __init__ (no distributed setup, no weights)."""
    return object.__new__(runner.xFuserMagi2PreviewModel)


def _config(**overrides):
    config = xFuserArgs(model="sand-ai/MAGI-2-preview")
    config.attention_backend = overrides.pop("attention_backend", "flash_4")
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def test_registered_under_hub_and_short_names():
    assert MODEL_REGISTRY["sand-ai/MAGI-2-preview"] is runner.xFuserMagi2PreviewModel
    assert MODEL_REGISTRY["MAGI-2-preview"] is runner.xFuserMagi2PreviewModel


def test_capabilities_expose_only_supported_parallelism():
    caps = runner.xFuserMagi2PreviewModel.capabilities
    assert caps.ulysses_degree is True
    assert caps.ring_degree is False
    assert caps.use_cfg_parallel is False
    assert caps.data_parallel_degree is False
    assert caps.use_fp8_gemms is False and caps.use_fp4_gemms is False


def test_sink_backends_are_the_only_allowed_attention_backends():
    model = _model_instance()
    for name in ("flash_4", "flash_3", "aiter"):
        model._validate_config(_config(attention_backend=name))
    for name in ("sdpa", "cudnn", "aiter_bf16"):
        with pytest.raises(ValueError, match="attention-sink"):
            model._validate_config(_config(attention_backend=name))


def test_torch_compile_is_rejected():
    with pytest.raises(ValueError, match="MagiCompiler"):
        _model_instance()._validate_config(_config(use_torch_compile=True))


def test_ring_and_cfg_parallel_are_rejected():
    model = _model_instance()
    with pytest.raises(ValueError, match="ring_degree"):
        model._validate_config(_config(ring_degree=2))
    with pytest.raises(ValueError, match="use_cfg_parallel"):
        model._validate_config(_config(use_cfg_parallel=True))


def test_more_than_one_input_image_is_rejected():
    with pytest.raises(ValueError, match="at most one"):
        _model_instance()._validate_config(_config(input_images=["a.png", "b.png"]))


def test_clip_length_must_be_ten_seconds_of_frames():
    model = _model_instance()
    model._validate_args({"prompt": "x", "dataset_path": None, "height": 256, "width": 448, "num_frames": 125})
    with pytest.raises(ValueError, match="125 frames"):
        model._validate_args({"prompt": "x", "dataset_path": None, "height": 256, "width": 448, "num_frames": 49})


def test_resolution_must_be_multiple_of_16():
    with pytest.raises(ValueError, match="divisible by 16"):
        _model_instance()._validate_args(
            {"prompt": "x", "dataset_path": None, "height": 250, "width": 448, "num_frames": 125}
        )


def test_1080p_needs_the_refiner_and_is_refused():
    with pytest.raises(ValueError, match="refiner"):
        _model_instance()._validate_args(
            {"prompt": "x", "dataset_path": None, "height": 1088, "width": 1920, "num_frames": 125}
        )


def test_single_prompt_only():
    assert runner.xFuserMagi2PreviewModel._single_prompt(["a fox"]) == "a fox"
    assert runner.xFuserMagi2PreviewModel._single_prompt("a fox") == "a fox"
    with pytest.raises(ValueError, match="single --prompt"):
        runner.xFuserMagi2PreviewModel._single_prompt(["a", "b"])


def test_missing_checkpoint_root_gives_actionable_error(monkeypatch, tmp_path):
    monkeypatch.delenv(runner.MAGI2_CKPT_ENV, raising=False)
    with pytest.raises(ValueError, match="MAGI2_CKPT_ROOT"):
        runner._ckpt_root()
    monkeypatch.setenv(runner.MAGI2_CKPT_ENV, str(tmp_path))
    with pytest.raises(ValueError, match="no preview/"):
        runner._ckpt_root()
    (tmp_path / "preview").mkdir()
    assert runner._ckpt_root() == str(tmp_path)


def _packages(monkeypatch, info, hip=False):
    monkeypatch.setattr(
        attention, "PACKAGES_CHECKER", type("C", (), {"get_packages_info": staticmethod(lambda: info)})()
    )
    monkeypatch.setattr(attention.envs, "_is_hip", lambda: hip)


def test_default_attention_backend_prefers_flash4_on_cuda(monkeypatch):
    _packages(monkeypatch, {"has_flash_attn_4": True, "has_flash_attn_3": True})
    assert runner._default_attention_backend() == "flash_4"
    _packages(monkeypatch, {"has_flash_attn_3": True})
    assert runner._default_attention_backend() == "flash_3"
    _packages(monkeypatch, {})
    with pytest.raises(RuntimeError, match="FlashAttention"):
        runner._default_attention_backend()


def test_default_attention_backend_is_aiter_on_rocm(monkeypatch):
    _packages(monkeypatch, {"has_aiter": True, "has_flash_attn_3": True}, hip=True)
    assert runner._default_attention_backend() == "aiter"
    _packages(monkeypatch, {}, hip=True)
    with pytest.raises(RuntimeError, match="AITER"):
        runner._default_attention_backend()


def test_magi2_config_files_are_vendored():
    assert (runner._magi2_config_dir() / "magi2_preview.json").is_file()


def test_offload_defaults_skip_small_cards(monkeypatch):
    monkeypatch.delenv("MAGI2_PREVIEW_OFFLOAD_MODE", raising=False)

    class _Props:
        total_memory = 80e9

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: _Props())
    runner._set_default_offload_modes()
    import os

    assert "MAGI2_PREVIEW_OFFLOAD_MODE" not in os.environ


def test_attention_refuses_non_sink_backend(monkeypatch):
    monkeypatch.setenv(attention.ENV_ATTENTION_BACKEND, "sdpa")
    monkeypatch.setattr(attention, "runtime_state_is_initialized", lambda: False)
    with pytest.raises(NotImplementedError, match="sink"):
        attention.resolve_attention_backend()


def test_attention_env_selects_backend(monkeypatch):
    monkeypatch.setattr(attention, "runtime_state_is_initialized", lambda: False)
    for name, backend in (("flash_3", AttentionBackendType.FLASH_3), ("aiter", AttentionBackendType.AITER)):
        monkeypatch.setenv(attention.ENV_ATTENTION_BACKEND, name)
        assert attention.resolve_attention_backend() is backend
