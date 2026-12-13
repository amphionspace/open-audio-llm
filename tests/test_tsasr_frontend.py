import base64
import io
import runpy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import WhisperFeatureExtractor

from open_audio_llm.tsasr.concat_audio import concat_enroll_mix, pack_ts_transport_b64
from open_audio_llm.tsasr.sep_token import install_independent_mel_fe


@pytest.mark.parametrize("options, split", [({}, 48000), ({"enroll_seconds": 5}, 80000), ({"enroll_seconds": 2.35}, 37600)])
@pytest.mark.parametrize("enrollment_samples", [16000, 96000])
def test_transport_downmixes_before_trimming_or_padding_enrollment(enrollment_samples, options, split):
    def encode(samples, channels):
        buffer = io.BytesIO()
        sf.write(buffer, np.tile(channels, (samples, 1)), 16000, format="WAV")
        return base64.b64encode(buffer.getvalue()).decode()

    enrollment = encode(enrollment_samples, [0.25, 0.75])
    mixture = encode(32000, [-0.25, 0.0])
    packed = pack_ts_transport_b64(enrollment, mixture, **options)
    audio, rate = sf.read(io.BytesIO(base64.b64decode(packed)))
    assert rate == 16000 and audio.shape == (split + 32000,)
    boundary = min(enrollment_samples, split)
    np.testing.assert_array_equal(audio[:boundary], 0.5)
    np.testing.assert_array_equal(audio[boundary:split], 0.0)
    np.testing.assert_array_equal(audio[split:], -0.125)


@pytest.mark.parametrize("seconds", [True, 1e-9, 2.351, 30.01, float("nan")])
def test_transport_rejects_invalid_splits_before_decoding(seconds):
    with pytest.raises(ValueError, match="enroll_seconds"):
        pack_ts_transport_b64("", "", enroll_seconds=seconds)


@pytest.mark.parametrize("lengths", [(0, 160), (160, 0)])
def test_transport_rejects_empty_audio_before_padding(lengths):
    clips = []
    for samples in lengths:
        buffer = io.BytesIO()
        sf.write(buffer, np.zeros(samples), 16000, format="WAV")
        clips.append(base64.b64encode(buffer.getvalue()).decode())
    with pytest.raises(ValueError, match="non-empty enrollment and mixture"):
        pack_ts_transport_b64(*clips)


def test_file_transport_preserves_both_clips(tmp_path, monkeypatch):
    monkeypatch.setenv("AMPHION_TSASR_ENROLL_NOPAD", "0")
    enrollment = tmp_path / "enroll.wav"
    mixture = tmp_path / "mix.wav"
    sf.write(enrollment, np.zeros(0), 16000)
    sf.write(mixture, np.full(320, 0.5), 16000)
    with pytest.raises(ValueError, match="empty enrollment"):
        concat_enroll_mix(enrollment, mixture, enroll_sec=0.02)
    with pytest.raises(ValueError, match="empty mixture"):
        concat_enroll_mix(mixture, enrollment, enroll_sec=0.02)

    sf.write(enrollment, np.zeros(160), 16000)
    for cap in (320, 480):
        with pytest.raises(ValueError, match="max_samples"):
            concat_enroll_mix(enrollment, mixture, enroll_sec=0.02, silence_sec=0.01, max_samples=cap)
    with pytest.warns(UserWarning, match="truncated"):
        packed = concat_enroll_mix(enrollment, mixture, enroll_sec=0.02, silence_sec=0.01, max_samples=481)
    np.testing.assert_array_equal(packed[:-1], np.zeros(480))
    assert packed[-1] == 0.5

    monkeypatch.setenv("AMPHION_TSASR_ENROLL_NOPAD", "1")
    with pytest.raises(ValueError, match="enrollment length"):
        concat_enroll_mix(enrollment, mixture, enroll_sec=0.02)
    packed = concat_enroll_mix(enrollment, mixture, enroll_sec=0.01)
    np.testing.assert_array_equal(packed[160:], np.full(320, 0.5))


def test_triton_bypass_example_uses_the_served_ts_prompt():
    from open_audio_llm.tsasr.ts_prompt import TS_SYSTEM

    example = Path(__file__).resolve().parents[1] / "examples/serve/vllm/validate_triton_bypass.py"
    build_messages = runpy.run_path(str(example))["_build_qwen3_asr_messages"]
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(1600), 16000, format="WAV")
    clip = base64.b64encode(buffer.getvalue()).decode()
    messages = build_messages(audio_b64=clip, enrollment_b64=clip, hotwords=["甲", "乙"])
    assert messages[0]["content"] == f"{TS_SYSTEM}\nHotwords: 甲,乙"
    assert messages[1]["content"][0]["input_audio"]["data"] == pack_ts_transport_b64(clip, clip)
    plain = build_messages(audio_b64=clip, enrollment_b64=None, hotwords=["甲", "乙"])
    assert plain[0]["content"] == "Hotwords: 甲,乙"
    assert plain[1]["content"][0]["input_audio"]["data"] == clip


def test_triton_bypass_leaves_cache_identity_to_the_projected_frames(monkeypatch):
    from types import SimpleNamespace

    from open_audio_llm.integrations.vllm import triton_audio_embed

    monkeypatch.setattr(triton_audio_embed, "tensor_to_vllm_audio_embeds_block",
                        lambda frames, **kwargs: {"audio_embeds": frames.tolist(), **kwargs})
    example = Path(__file__).resolve().parents[1] / "examples/serve/vllm/validate_triton_bypass.py"
    convert = runpy.run_path(str(example))["_messages_with_triton_embeds"]
    messages = [{"content": [{"type": "input_audio", "input_audio": {"data": "same-waveform"}}]}]
    frames = np.zeros((2, 8), dtype=np.float32)
    embedding = triton_audio_embed.TritonAudioEmbedding(frames, 1, [])
    client = SimpleNamespace(infer_base64_wav=lambda data, top_k: embedding)
    for value in (0, 1):
        frames[0] = value
        converted, _ = convert(messages, client=client, top_k=0)
        assert converted[0]["content"] == [{"audio_embeds": [[value] * 8]}]


@pytest.fixture
def ts_extractor(monkeypatch, request):
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "1")
    monkeypatch.setenv("AMPHION_TSASR_ENROLL_SEC", "3")
    # Restore the class method after exercising the process-wide inference patch.
    monkeypatch.setattr(
        WhisperFeatureExtractor, "__call__", WhisperFeatureExtractor.__call__
    )
    install_independent_mel_fe()
    return WhisperFeatureExtractor(feature_size=128, hop_length=getattr(request, "param", 160))


def extract(extractor, audio):
    return extractor(
        audio,
        sampling_rate=16000,
        return_attention_mask=True,
        return_tensors="pt",
        padding=True,
        truncation=False,
    )


@pytest.mark.parametrize("mix_samples", [1, 160, 1281, 16000, 16001, 431999])
def test_native_and_vllm_prepadding_produce_identical_mel(ts_extractor, mix_samples):
    wav = np.random.default_rng(7).normal(0, 0.1, 48000 + mix_samples).astype(np.float32)
    # vLLM 0.18's Qwen3-Omni processor pads the entire concat waveform first.
    padded = np.pad(wav, (0, -wav.size % ts_extractor.hop_length))
    native = extract(ts_extractor, [wav])
    served = extract(ts_extractor, [padded])
    torch.testing.assert_close(
        native["input_features"], served["input_features"], rtol=0, atol=0
    )
    assert torch.equal(native["attention_mask"], served["attention_mask"])
    frames = int(native["attention_mask"].sum())
    assert frames == 300 + (mix_samples + 159) // 160


@pytest.mark.parametrize("mix_samples", [1, 161, 3201])
def test_mixture_normalization_excludes_hop_padding(ts_extractor, monkeypatch, mix_samples):
    enroll = np.ones(48000, dtype=np.float32)
    mix = np.linspace(-0.1, 0.4, mix_samples, dtype=np.float32)
    options = {"sampling_rate": 16000, "return_tensors": "pt", "return_attention_mask": True, "do_normalize": True}
    served = ts_extractor([np.concatenate([enroll, mix])], padding=True, **options)
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "0")
    frames = (mix_samples + 159) // 160
    reference = ts_extractor([mix], padding="max_length", max_length=max(400, frames * 160), **options)
    assert served["attention_mask"].sum().item() == 300 + frames
    torch.testing.assert_close(served["input_features"][..., 300:], reference["input_features"][..., :frames])


@pytest.mark.parametrize("limit", [161, 1281])
def test_truncate_each_clip_before_hop_padding(ts_extractor, limit):
    wav = np.zeros(48000 + 1601, dtype=np.float32)
    wav[limit:48000] = 1
    wav[48000 + limit:] = 1
    result = ts_extractor([wav], sampling_rate=16000, return_tensors="pt", return_attention_mask=True,
                          padding=True, truncation=True, max_length=limit)
    reference = extract(ts_extractor, [np.zeros_like(wav)])
    frames = 2 * ((limit + 159) // 160)
    assert result["attention_mask"].sum().item() == frames
    torch.testing.assert_close(result["input_features"], reference["input_features"][..., :frames])


def test_batch_companions_do_not_change_each_clips_features(ts_extractor):
    rng = np.random.default_rng(9)
    wavs = [rng.normal(0, 0.1, 48000 + n).astype(np.float32) for n in (1281, 16001)]
    batch = extract(ts_extractor, wavs)
    for i, wav in enumerate(wavs):
        single = extract(ts_extractor, [wav])
        frames = int(single["attention_mask"].sum())
        torch.testing.assert_close(
            batch["input_features"][i, :, :frames],
            single["input_features"][0],
            rtol=0,
            atol=0,
        )
        assert int(batch["attention_mask"][i].sum()) == frames
        assert not torch.any(batch["attention_mask"][i, frames:])


def test_dense_batch_preserves_clip_boundaries(ts_extractor):
    wavs = np.random.default_rng(21).normal(0, 0.1, (2, 51200)).astype(np.float32)
    expected = extract(ts_extractor, list(wavs))
    for batch in (wavs, torch.from_numpy(wavs)):
        actual = extract(ts_extractor, batch)
        assert actual["attention_mask"].sum(-1).tolist() == [320, 320]
        torch.testing.assert_close(actual["input_features"], expected["input_features"], rtol=0, atol=0)


def test_waveform_lists_keep_scalar_samples_and_sample_rate_pairs():
    from open_audio_llm.tsasr.sep_token import _iter_raw_wavs

    samples = [0.25, -0.25]
    for audio in (samples, [samples], (samples, 16000), [(np.asarray(samples), 16000)]):
        waveform, = _iter_raw_wavs(audio)
        np.testing.assert_array_equal(waveform, samples)


def test_native_checks_the_rate_of_each_audio_pair(ts_extractor):
    wav = np.random.default_rng(26).standard_normal(64000, dtype=np.float32)
    expected = extract(ts_extractor, [wav])
    actual = extract(ts_extractor, (wav, 16000))
    torch.testing.assert_close(actual["input_features"], expected["input_features"])
    for audio in ((wav, 8000), [(wav, 16000), (wav, 8000)]):
        with pytest.raises(ValueError, match="audio rate 8000 != 16000"):
            extract(ts_extractor, audio)


def test_stereo_clips_preserve_the_enrollment_boundary(ts_extractor, monkeypatch):
    from open_audio_llm.tsasr.concat_audio import split_enroll_mix_wav
    from open_audio_llm.tsasr.sep_token import extract_enroll_mix_mel

    stereo = np.random.default_rng(13).standard_normal((2, 48161), dtype=np.float32)
    mono = stereo.mean(axis=0)
    expected = extract(ts_extractor, [mono])
    for clip in (stereo, stereo.T, torch.from_numpy(stereo), (stereo.T, 16000), stereo.tolist()):
        actual = extract(ts_extractor, [clip])
        assert actual["attention_mask"].sum().item() == 302
        torch.testing.assert_close(actual["input_features"], expected["input_features"])
    enroll, mix = split_enroll_mix_wav(stereo.T, enroll_sec=3)
    np.testing.assert_array_equal(enroll, mono[:48000])
    np.testing.assert_array_equal(mix, mono[48000:])
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "0")
    features, mask, boundary = extract_enroll_mix_mel(ts_extractor, stereo[:, :48000], stereo[:, 48000:].T)
    assert boundary == 300 and mask.sum().item() == 302
    torch.testing.assert_close(features, expected["input_features"])


def test_extraction_can_omit_masks_and_return_numpy(ts_extractor):
    from open_audio_llm.tsasr.sep_token import REQUEST_ENROLL_SEC

    wav = np.random.default_rng(23).normal(0, 0.1, 51200).astype(np.float32)
    expected = extract(ts_extractor, [wav])
    token = REQUEST_ENROLL_SEC.set(3.0)
    try:
        native = ts_extractor(wav, sampling_rate=16000, padding=True)
        arrays = ts_extractor(wav, False, None, "np", False, True, sampling_rate=16000)
    finally:
        REQUEST_ENROLL_SEC.reset(token)
    for result in (native, arrays):
        assert "attention_mask" not in result
        assert isinstance(result["enroll_feature_lengths"], np.ndarray)
        assert result["enroll_feature_lengths"].tolist() == [300]
        np.testing.assert_array_equal(result["input_features"], expected["input_features"].numpy())


def test_plain_asr_feature_extraction_is_unchanged(monkeypatch):
    wav = np.random.default_rng(11).normal(0, 0.1, 16001).astype(np.float32)
    extractor = WhisperFeatureExtractor(feature_size=128)
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "0")
    expected = extract(extractor, [wav])
    monkeypatch.setattr(
        WhisperFeatureExtractor, "__call__", WhisperFeatureExtractor.__call__
    )
    install_independent_mel_fe()
    actual = extract(extractor, [wav])
    for key in ("input_features", "attention_mask"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def test_request_enrollment_length_moves_the_split(ts_extractor, monkeypatch):
    from open_audio_llm.tsasr.sep_token import REQUEST_ENROLL_SEC

    rng = np.random.default_rng(13)
    enroll = rng.normal(0, 0.1, 116800).astype(np.float32)  # 7.3 s
    mix = rng.normal(0, 0.1, 160000).astype(np.float32)
    token = REQUEST_ENROLL_SEC.set(7.3)
    try:
        served = extract(ts_extractor, [np.concatenate([enroll, mix])])
    finally:
        REQUEST_ENROLL_SEC.reset(token)
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "0")  # plain extraction of each clip
    parts = [extract(ts_extractor, [clip]) for clip in (enroll, mix)]
    expected = torch.cat([p["input_features"] for p in parts], dim=-1)
    assert served["enroll_feature_lengths"].tolist() == [730]
    torch.testing.assert_close(served["input_features"], expected, rtol=0, atol=0)


def test_default_split_keeps_the_native_outputs(ts_extractor):
    wav = np.random.default_rng(17).normal(0, 0.1, 64000).astype(np.float32)
    assert "enroll_feature_lengths" not in extract(ts_extractor, [wav])


@pytest.mark.parametrize("seconds, split", [(0.01, 160), (3, 48000)])
def test_native_requires_mixture_samples_before_padding(ts_extractor, monkeypatch, seconds, split):
    monkeypatch.setenv("AMPHION_TSASR_ENROLL_SEC", str(seconds))
    silence = np.zeros(split + 1, dtype=np.float32)
    for samples in (0, split - 1, split):
        with pytest.raises(ValueError, match="needs mixture audio"):
            extract(ts_extractor, [silence[:samples]])
    assert extract(ts_extractor, [silence])["attention_mask"].sum().item() == split // 160 + 1


def test_native_rejects_fractional_hop_enrollment(ts_extractor, monkeypatch):
    monkeypatch.setenv("AMPHION_TSASR_ENROLL_SEC", "2.351")
    with pytest.raises(ValueError, match="enroll_seconds"):
        extract(ts_extractor, [np.zeros(48000, dtype=np.float32)])


def test_training_rejects_empty_clips_but_keeps_silence(ts_extractor, monkeypatch):
    from open_audio_llm.tsasr.sep_token import extract_enroll_mix_mel

    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "0")
    silence = np.zeros(160, dtype=np.float32)
    for clips in [(silence[:0], silence), (silence, silence[:0])]:
        with pytest.raises(ValueError, match="empty audio"):
            extract_enroll_mix_mel(ts_extractor, *clips)
    features, mask, boundary = extract_enroll_mix_mel(ts_extractor, silence, silence)
    assert boundary == 1
    assert features.shape[-1] == mask.sum().item() == 2


@pytest.mark.parametrize("ts_extractor, mix_samples", [(160, 1), (160, 160), (160, 1281), (480, 1)],
                         indirect=["ts_extractor"])
def test_training_preserves_short_and_partial_mixture_frames(ts_extractor, monkeypatch, mix_samples):
    from open_audio_llm.tsasr.sep_token import extract_enroll_mix_mel

    hop = ts_extractor.hop_length
    generator = np.random.default_rng(91)
    enroll = generator.standard_normal(48000, dtype=np.float32)
    mix = generator.standard_normal(mix_samples, dtype=np.float32)
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "0")
    features, mask, boundary = extract_enroll_mix_mel(ts_extractor, enroll, mix)
    assert boundary == len(enroll) // hop
    assert features.shape[-1] == mask.sum().item() == boundary + (mix_samples + hop - 1) // hop
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "1")
    served = extract(ts_extractor, [np.concatenate([enroll, mix])])
    torch.testing.assert_close(features, served["input_features"], rtol=0, atol=0)
    assert torch.equal(mask, served["attention_mask"])


@pytest.mark.parametrize("enroll_samples, mix_samples", [(68301, 160001), (116800, 32159)])
def test_served_split_matches_training_clips(ts_extractor, monkeypatch, enroll_samples, mix_samples):
    """Training pads each clip to whole hops and extracts it alone; the service must agree."""
    from open_audio_llm.tsasr.sep_token import REQUEST_ENROLL_SEC

    rng = np.random.default_rng(enroll_samples)
    enroll = rng.normal(0, 0.1, enroll_samples).astype(np.float32)
    mix = rng.normal(0, 0.1, mix_samples).astype(np.float32)
    padded_enroll = np.pad(enroll, (0, -enroll.size % 160))  # client side
    token = REQUEST_ENROLL_SEC.set(padded_enroll.size / 16000)
    try:
        served = extract(ts_extractor, [np.concatenate([padded_enroll, mix])])
    finally:
        REQUEST_ENROLL_SEC.reset(token)
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "0")
    clips = [np.pad(clip, (0, -clip.size % 160)) for clip in (enroll, mix)]  # prepare_ts_clips
    parts = [extract(ts_extractor, [clip]) for clip in clips]
    torch.testing.assert_close(
        served["input_features"], torch.cat([p["input_features"] for p in parts], dim=-1), rtol=0, atol=0
    )
    assert served["enroll_feature_lengths"].tolist() == [int(parts[0]["attention_mask"].sum())]
    assert int(served["attention_mask"].sum()) == sum(int(p["attention_mask"].sum()) for p in parts)
