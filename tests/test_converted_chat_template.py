import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from open_audio_llm.integrations.hf import (
    convert_amphion_to_hf,
    convert_legacy_checkpoint,
)


@pytest.fixture(params=[convert_legacy_checkpoint, convert_amphion_to_hf])
def chat_template(request):
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return environment.from_string(request.param.CHAT_TEMPLATE_JINJA)


def test_structured_audio_chat_keeps_text_and_slot_order(chat_template):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "Transcribe"}]},
        {"role": "user", "content": [
            {"type": "text", "text": "Reference "},
            {"type": "input_audio", "input_audio": {"data": "sample", "format": "wav"}},
            {"type": "text", "text": " Mixture "},
            {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,sample"}},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
        {"role": "user", "content": [{"type": "audio"}]},
    ]
    slot = "<start_speech><speech><end_speech>"
    assert chat_template.render(messages=messages, add_generation_prompt=True) == (
        "<|im_start|>system\nTranscribe<|im_end|>\n"
        f"<|im_start|>user\nReference {slot} Mixture {slot}<|im_end|>\n"
        "<|im_start|>assistant\nHello<|im_end|>\n"
        f"<|im_start|>user\n{slot}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_string_chat_keeps_text_and_audio_markers(chat_template):
    messages = [{"role": "user", "content": "Transcribe <audio>"}]
    assert chat_template.render(messages=messages, add_generation_prompt=False) == (
        "<|im_start|>user\nTranscribe <start_speech><speech><end_speech><|im_end|>\n"
    )
