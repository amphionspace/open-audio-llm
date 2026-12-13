import pytest

from open_audio_llm.integrations.vllm.plugin import register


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
