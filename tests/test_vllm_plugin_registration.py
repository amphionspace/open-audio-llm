import os

import pytest

from open_audio_llm.integrations.vllm.plugin import register, target_sot_startup


def test_rollout_registration_conflict_restores_settings(monkeypatch):
    monkeypatch.setenv("OPEN_AUDIO_LLM_ENABLE_QWEN3_ASR_EMBEDS", "1")
    monkeypatch.setenv("OPEN_AUDIO_LLM_ENABLE_MTP_DRAFT", "1")
    monkeypatch.setenv("OPEN_AUDIO_LLM_TARGET_SOT_VLLM", "0")
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
    with pytest.raises(ValueError, match="enable one"), target_sot_startup(in_process=True):
        pytest.fail("engine initialization should not start")
    assert os.environ["OPEN_AUDIO_LLM_TARGET_SOT_VLLM"] == "0"
    assert "VLLM_ENABLE_V1_MULTIPROCESSING" not in os.environ


@pytest.mark.parametrize("in_process", [False, True])
def test_target_sot_keeps_settings_only_after_success(monkeypatch, in_process):
    monkeypatch.setattr("open_audio_llm.integrations.vllm.plugin.register", lambda: None)
    monkeypatch.delenv("OPEN_AUDIO_LLM_TARGET_SOT_VLLM", raising=False)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    with pytest.raises(RuntimeError, match="startup"), target_sot_startup(in_process=in_process):
        assert os.environ["OPEN_AUDIO_LLM_TARGET_SOT_VLLM"] == "1"
        assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == ("0" if in_process else "1")
        raise RuntimeError("startup")
    assert "OPEN_AUDIO_LLM_TARGET_SOT_VLLM" not in os.environ
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"
    monkeypatch.setenv("OPEN_AUDIO_LLM_TARGET_SOT_VLLM", "0")
    with target_sot_startup(in_process=in_process):
        pass
    assert os.environ["OPEN_AUDIO_LLM_TARGET_SOT_VLLM"] == "1"
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == ("0" if in_process else "1")


def test_plugin_refuses_two_qwen3_asr_classes_for_one_architecture(monkeypatch):
    monkeypatch.setenv('OPEN_AUDIO_LLM_ENABLE_QWEN3_ASR_EMBEDS', '1')
    monkeypatch.setenv('AMPHION_TSASR_INSERT_SEP', '1')
    with pytest.raises(ValueError, match='enable one'):
        register()


def test_plugin_refuses_embeds_class_with_mtp_draft(monkeypatch):
    monkeypatch.setenv('OPEN_AUDIO_LLM_ENABLE_QWEN3_ASR_EMBEDS', '1')
    monkeypatch.setenv('OPEN_AUDIO_LLM_ENABLE_MTP_DRAFT', '1')
    monkeypatch.delenv('AMPHION_TSASR_INSERT_SEP', raising=False)
    with pytest.raises(ValueError, match='enable one'):
        register()


def test_enabled_plugin_checks_runtime_before_loading_registry(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0.18.0"))
    monkeypatch.setenv("OPEN_AUDIO_LLM_ENABLE_FUNASR_VLLM", "1")
    with pytest.raises(ValueError, match="Expected vLLM 0.32.0, found 0.18.0"):
        register()


def test_only_tsasr_allows_a_per_request_split_point(monkeypatch):
    pytest.importorskip("vllm")
    from vllm import ModelRegistry
    from vllm.entrypoints.generate.base.protocol import validate_request_mm_kwargs
    from vllm.exceptions import VLLMValidationError
    from vllm.renderers import online_renderer

    monkeypatch.setattr(ModelRegistry, "register_model", lambda *args: None)
    monkeypatch.setattr(online_renderer, "validate_request_mm_kwargs", validate_request_mm_kwargs)
    monkeypatch.delenv("OPEN_AUDIO_LLM_ENABLE_QWEN3_ASR_EMBEDS", raising=False)
    monkeypatch.setenv("OPEN_AUDIO_LLM_ENABLE_MTP_DRAFT", "1")
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "0")
    register()
    assert online_renderer.validate_request_mm_kwargs is validate_request_mm_kwargs

    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "1")
    register()

    def validate(options, media=None):
        online_renderer.validate_request_mm_kwargs(
            mm_processor_kwargs=options, media_io_kwargs=media, trust_request_mm_kwargs=False,
        )

    validate(None)
    for seconds in (0.01, 2.35, 30):
        options = {"enroll_seconds": seconds}
        validate(options)
        assert options == {"enroll_seconds": seconds}
    for invalid in (None, [], True, "3", 0, -2, 0.001, 2.351, 30.01, float("nan"), float("inf")):
        with pytest.raises(VLLMValidationError, match="enroll_seconds"):
            validate({"enroll_seconds": invalid})
    split = {"enroll_seconds": 2.35}
    with pytest.raises(VLLMValidationError, match="mm_processor_kwargs"):
        validate({**split, "max_length": 480000})
    with pytest.raises(VLLMValidationError, match="media_io_kwargs"):
        validate(split, {"audio": {"sample_rate": 16000}})

    monkeypatch.delenv("AMPHION_TSASR_INSERT_SEP")
    register()
    with pytest.raises(VLLMValidationError, match="mm_processor_kwargs"):
        validate(split)
