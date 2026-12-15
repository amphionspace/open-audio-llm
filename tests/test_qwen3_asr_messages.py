from dataclasses import replace

import pytest
from audio_data_contract import AudioRecord, AudioRef, AudioSlot

from open_audio_llm.data.qwen3_asr import native_messages

pytest.importorskip("qwen_asr")


def record(language="en", target="Hello Alice."):
    return AudioRecord(
        id="test", task="asr_hotwords", language=language, target=target,
        audio_slots=(AudioSlot("primary", AudioRef("test", "1", "train", "1")),),
        hotwords=("Alice",),
    )


def test_native_context_and_labels():
    messages = native_messages(record(), "Alice,Bob")
    assert messages == [
        {"role": "system", "content": "Hotwords: Alice,Bob"},
        {"role": "user", "content": "<audio>"},
        {"role": "assistant", "content": "language English<asr_text>Hello Alice."},
    ]
    assert native_messages(record("zh", "你好。"), "N/A")[-1]["content"] == "language Chinese<asr_text>你好。"
    assert native_messages(record(), "N/A")[0]["content"] == ""
    assert native_messages(replace(record(), task="asr"), "Alice")[0]["content"] == ""


def test_ts_context_takes_the_hotword_list_after_the_fixed_prompt():
    from open_audio_llm.tsasr.ts_prompt import TS_SYSTEM

    ts = replace(record("zh", "打开e警保。"), task="ts_asr",
                 audio_slots=(AudioSlot("enrollment", AudioRef("t", "1", "zh", "e")),
                              AudioSlot("mixture", AudioRef("t", "1", "zh", "m"))))
    assert native_messages(ts, "N/A")[0]["content"] == TS_SYSTEM
    assert native_messages(ts, "e警保,义警")[0]["content"] == TS_SYSTEM + "\nHotwords: e警保,义警"
    assert native_messages(ts, "e警保")[-1]["content"] == "language Chinese<asr_text>打开e警保。"


def test_all_speaker_prompt_keeps_one_mixture_and_complete_speaker_labels():
    from open_audio_llm.data.qwen3_asr import SOT_SYSTEM

    sot = replace(record('zh', '[S1] 你好\n[S2] 再见\n[S3] 谢谢'), task='speaker_attributed_asr',
                  audio_slots=(AudioSlot('mixture', AudioRef('sot', '1', 'train', 'audio')),))
    messages = native_messages(sot, 'ignored')
    assert messages[0]['content'] == SOT_SYSTEM
    assert messages[1]['content'] == '<audio>'
    assert messages[2]['content'] == 'language Chinese<asr_text>' + sot.target
    with pytest.raises(ValueError, match='one mixture'):
        native_messages(replace(sot, audio_slots=record().audio_slots), 'N/A')


@pytest.mark.parametrize('primary,header', [('zh', 'Chinese'), ('en', 'English')])
def test_bilingual_sot_preserves_both_languages_and_uses_native_primary_header(primary, header):
    sot = replace(record('zh-en', '[S1] 你好\n[S2] Good morning'), task='speaker_attributed_asr',
                  audio_slots=(AudioSlot('mixture', AudioRef('sot', '2', 'train', 'audio')),),
                  metadata={'primary_language': primary})
    messages = native_messages(sot, 'N/A')
    assert messages[-1]['content'] == f'language {header}<asr_text>' + sot.target
    assert 'Do not translate' in messages[0]['content']
    with pytest.raises(ValueError, match='primary_language'):
        native_messages(replace(sot, metadata={}), 'N/A')


@pytest.mark.parametrize("language", ["Mandarin", "Southwestern"])
def test_native_kespeech_catalog_language(language):
    messages = native_messages(record(language, "你好世界"), "N/A")
    assert messages[-1]["content"] == "language Chinese<asr_text>你好世界"


def test_silence_and_unsupported_task():
    assert native_messages(record(target=""), "N/A")[-1]["content"] == "language None<asr_text>"
    with pytest.raises(ValueError, match="single-audio"):
        native_messages(replace(record(), task="ser"), "N/A")


def test_ts_prompt_and_negative_keep_native_task_boundary():
    from open_audio_llm.data.qwen3_asr import TS_SYSTEM

    ts = replace(record("zh", "你好"), task="ts_asr", audio_slots=tuple(
        AudioSlot(name, AudioRef("test", "1", "train", name))
        for name in ("enrollment", "mixture")
    ))
    messages = native_messages(ts, "N/A")
    assert messages[0]["content"] == TS_SYSTEM
    assert messages[1]["content"] == "<audio>"
    assert messages[2]["content"] == "language Chinese<asr_text>你好"
    assert native_messages(replace(ts, target=""), "N/A")[-1]["content"] == "language None<asr_text>"
    with pytest.raises(ValueError, match="enrollment then mixture"):
        native_messages(replace(ts, audio_slots=ts.audio_slots[::-1]), "N/A")


@pytest.mark.parametrize("enroll_seconds", [1, 4])
def test_ts_clips_keep_enrollment_length_and_mixture_separate(enroll_seconds):
    from io import BytesIO

    import numpy as np
    import soundfile as sf

    from open_audio_llm.data.qwen3_asr import prepare_ts_clips

    audios = []
    for seconds, value in [(enroll_seconds, 0.25), (2, 0.5)]:
        buffer = BytesIO()
        sf.write(buffer, np.full(16000 * seconds, value), 16000, format="WAV", subtype="FLOAT")
        audios.append(buffer.getvalue())
    enroll, mix = prepare_ts_clips(audios, 16000)
    enroll_wav, enroll_rate = sf.read(BytesIO(enroll))
    mix_wav, mix_rate = sf.read(BytesIO(mix))
    assert enroll_rate == mix_rate == 16000
    assert len(enroll_wav) == enroll_seconds * 16000 and len(mix_wav) == 2 * 16000
    assert np.all(enroll_wav == 0.25)
    assert np.all(mix_wav == 0.5)


def test_ts_clips_keep_arrays_without_rewriting_wav():
    import numpy as np

    from open_audio_llm.data.qwen3_asr import prepare_ts_clips

    enrollment = np.full(16000, 0.25, dtype=np.float32)
    mixture = np.full(32000, 0.5, dtype=np.float32)
    enroll, mix = prepare_ts_clips([enrollment, mixture], 16000)
    assert isinstance(enroll, np.ndarray) and isinstance(mix, np.ndarray)
    assert len(enroll) == 16000 and len(mix) == 32000
    np.testing.assert_array_equal(enroll, enrollment)
    np.testing.assert_array_equal(mix, mixture)


def test_ts_stereo_arrays_match_wav_downmix_before_hop_padding():
    from io import BytesIO

    import numpy as np
    import soundfile as sf

    from open_audio_llm.data.qwen3_asr import prepare_ts_clips

    stereo = np.tile([0.25, 0.75], (161, 1))
    buffer = BytesIO()
    sf.write(buffer, stereo, 16000, format="WAV", subtype="FLOAT")
    reference, _ = prepare_ts_clips([buffer.getvalue()] * 2, 16000)
    expected, _ = sf.read(BytesIO(reference), dtype="float32")
    assert expected.shape == (320,)
    for clip in prepare_ts_clips([stereo, stereo.T], 16000):
        np.testing.assert_array_equal(clip, expected)


def test_ts_clips_pad_each_clip_to_whole_mel_hops():
    import numpy as np

    from open_audio_llm.data.qwen3_asr import prepare_ts_clips

    enrollment = np.full(16001, 0.25, dtype=np.float32)
    mixture = np.full(32159, 0.5, dtype=np.float32)
    enroll, mix = prepare_ts_clips([enrollment, mixture], 16000)
    assert len(enroll) == 16160 and len(mix) == 32160
    assert np.all(enroll[16001:] == 0) and np.all(mix[32159:] == 0)
