from types import SimpleNamespace

import numpy as np
import pytest
import torch

from open_audio_llm.integrations.ms_swift import template as generic


@pytest.fixture(params=["generic", "qwen3"])
def audio_template(request, monkeypatch):
    if generic.Template is object:
        pytest.skip("ms-swift is unavailable")
    if request.param == "qwen3":
        from open_audio_llm.integrations.ms_swift import register_qwen3_asr as module

        cls = module.Qwen3ASRTemplate
    else:
        module, cls = generic, generic.AudioLLMTemplate
    template = object.__new__(cls)
    template.config = None
    template.model_info = SimpleNamespace(torch_dtype=torch.float32)
    template.sampling_rate = 16000
    template._hop_length = 160
    template._feature_device = 'cpu'
    monkeypatch.setattr(module.Template, "_data_collator", lambda *a, **kw: {})
    monkeypatch.setattr(module.Template, "_encode", lambda *a, **kw: {})
    return module, template


@pytest.fixture
def qwen_tokenizer():
    from tokenizers import Tokenizer, decoders, models
    from transformers import Qwen2TokenizerFast, __version__

    vocab = {token: index for index, token in enumerate('012345')}
    if __version__.startswith('5.'):
        return Qwen2TokenizerFast(vocab=vocab, merges=[], clean_up_tokenization_spaces=False)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.decoder = decoders.ByteLevel()
    return Qwen2TokenizerFast(tokenizer_object=backend, clean_up_tokenization_spaces=False)


@pytest.mark.parametrize("audio_template", ["qwen3"], indirect=True)
def test_grpo_batched_stop_preserves_string_suffix_and_finished_rows(audio_template, monkeypatch, qwen_tokenizer):
    module, template = audio_template
    template._grpo_kv_cache = True
    model = SimpleNamespace(thinker=SimpleNamespace(lm_head=torch.nn.Linear(8, 16)))
    original = module.StopWordsCriteria(qwen_tokenizer, ["12", "34"])
    custom = module.StopWordsCriteria(qwen_tokenizer, [[3, 4]])

    def generate(self, model, stopping_criteria, **kwargs):
        rule, other = stopping_criteria
        assert isinstance(rule, module._BatchStopWords) and other is custom
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ids = torch.tensor([[1, 2, 1, 2, 5], [1, 2, 9, 3, 4]], device=device)
        for width, expected in ((3, [False, False]), (4, [True, False]), (5, [True, True])):
            done = rule(ids[:, :width], None)
            assert done.device == ids.device and done.tolist() == expected
            assert torch.equal(done, original(ids[:, :width], None))
        extended = torch.nn.functional.pad(ids, (0, 21))
        assert rule(extended, None).tolist() == [True, True]
        assert module._batch_stop_words(original) is original

    monkeypatch.setattr(module.Template, "generate", generate)
    template.generate(model, stopping_criteria=[original, custom])


@pytest.mark.parametrize("audio_template", ["qwen3"], indirect=True)
def test_grpo_cache_shares_only_deterministic_text_within_batch(audio_template, monkeypatch, qwen_tokenizer):
    from open_audio_llm.integrations.ms_swift.grpo_vllm_rollout import _RolloutAudioCache

    module, template = audio_template
    monkeypatch.setattr(module, 'NATIVE_ASR', False)
    template.processor = qwen_tokenizer
    calls = []

    def tokenize(self, context, **kwargs):
        calls.append(context)
        return [1, 2]

    monkeypatch.setattr(module.Template, '_tokenize', tokenize)
    template._grpo_audio_cache = _RolloutAudioCache(None)
    template._tokenize('12').clear()
    assert template._tokenize('12') == [1, 2]
    assert calls == ['12']
    template._tokenize('12', padding=True)
    template._grpo_audio_cache = _RolloutAudioCache(None)
    template._tokenize('12')
    qwen_tokenizer.backend_tokenizer.model.dropout = 0.2
    template._tokenize('12')
    assert calls == ['12'] * 4


@pytest.mark.parametrize("audio_template", ["qwen3"], indirect=True)
@pytest.mark.parametrize("failure", [False, True])
def test_grpo_cache_only_projects_last_token_during_rollout(audio_template, monkeypatch, failure):
    module, template = audio_template
    head = torch.nn.Linear(8, 16)
    model = SimpleNamespace(thinker=SimpleNamespace(lm_head=head), dtype=torch.bfloat16)
    hidden = torch.randn(2, 6, 8)
    expected = head(hidden)

    def generate(self, model, **kwargs):
        assert kwargs["use_cache"] is template._grpo_kv_cache
        assert kwargs["input_features"].dtype == model.dtype
        if failure and template._grpo_kv_cache:
            raise RuntimeError("generation failed")
        return model.thinker.lm_head(hidden)

    monkeypatch.setattr(module.Template, "generate", generate)
    options = dict(input_features=torch.ones(2, 128, 12), use_cache=False)
    torch.testing.assert_close(template.generate(model, **options), expected)
    template._grpo_kv_cache = True
    if failure:
        with pytest.raises(RuntimeError, match="generation failed"):
            template.generate(model, **options)
    else:
        torch.testing.assert_close(template.generate(model, **options), expected[:, -1:])
    torch.testing.assert_close(head(hidden), expected)


@pytest.mark.parametrize("audio_template", ["generic"], indirect=True)
def test_rollout_template_encodes_without_training_dependencies(audio_template, monkeypatch, tmp_path):
    import runpy
    import sys

    import soundfile as sf
    from transformers import WhisperFeatureExtractor

    module, _ = audio_template
    monkeypatch.setitem(sys.modules, "open_audio_llm.data.augment", None)
    template_class = runpy.run_path(module.__file__)["AudioLLMTemplate"]
    template = object.__new__(template_class)
    template.sampling_rate = 16000
    template._feature_extractor = WhisperFeatureExtractor(feature_size=128, chunk_length=1)
    audio = tmp_path / "audio.wav"
    sf.write(audio, np.zeros(3200, dtype=np.float32), 16000)
    inputs = SimpleNamespace(audios=[str(audio)])
    encoded = template._encode(inputs)
    assert encoded["input_features"].shape == (1, 20, 128)


@pytest.mark.parametrize("audio_template", ["generic"], indirect=True)
def test_generic_collator_counts_text_only_rows_as_zero_slots(audio_template):
    _, template = audio_template
    text = {"input_ids": [1, 2]}
    audio = {
        "input_ids": [1, 9, 2],
        "input_features": torch.zeros(1, 3, 2),
        "feature_lens": torch.tensor([3]),
    }
    assert "input_features" not in template._data_collator([text])
    with pytest.raises(ValueError, match=r"Mixed audio-slot counts.*\[0, 1\]"):
        template._data_collator([audio, text])


@pytest.mark.parametrize("slots", [1, 2])
def test_variable_length_batch_preserves_frames_lengths_and_slots(
    audio_template, slots
):
    module, template = audio_template
    is_generic = module is generic
    batch = []
    for frames in (3, 5):
        features = torch.arange(slots * frames * 2).reshape(slots, frames, 2).float()
        if is_generic:
            batch.append(
                {
                    "input_features": features,
                    "feature_lens": torch.full((slots,), frames),
                }
            )
        else:
            batch.append(
                {
                    "input_features": features.transpose(1, 2),
                    "feature_attention_mask": torch.ones(
                        slots, frames, dtype=torch.long
                    ),
                }
            )
    result = template._data_collator(batch)
    if is_generic:
        outputs = result["input_features"] if slots > 1 else [result["input_features"]]
        lengths = result["feature_lens"] if slots > 1 else [result["feature_lens"]]
        for slot, (output, lens) in enumerate(zip(outputs, lengths)):
            assert output.shape == (2, 5, 2)
            torch.testing.assert_close(output[0, :3], batch[0]["input_features"][slot])
            assert torch.count_nonzero(output[0, 3:]) == 0
            assert lens.tolist() == [3, 5]
    else:
        output = result["input_features"]
        assert output.shape == (slots * 2, 2, 100 if module.NATIVE_ASR else 5)
        torch.testing.assert_close(output[:slots, :, :3], batch[0]["input_features"])
        assert torch.count_nonzero(output[:slots, :, 3:]) == 0
        mask_key = "input_features_mask" if module.NATIVE_ASR else "feature_attention_mask"
        assert result[mask_key].sum(-1).tolist() == [3] * slots + [5] * slots
    assert batch[0]["input_features"].shape == (
        (slots, 3, 2) if is_generic else (slots, 2, 3)
    )


def test_encode_rejects_empty_audio_alongside_valid_audio(audio_template, monkeypatch):
    from transformers import WhisperFeatureExtractor

    module, template = audio_template
    template._feature_extractor = WhisperFeatureExtractor(feature_size=128, chunk_length=1)
    audio = [np.zeros(samples, dtype=np.float32) for samples in (3200, 0)]
    monkeypatch.setattr(module, "load_batch", lambda *args, **kwargs: audio)
    inputs = SimpleNamespace(audios=["valid.wav", "empty.wav"])
    with pytest.raises(ValueError, match="zero-length audio"):
        template._encode(inputs)


@pytest.mark.parametrize("audio_template", ["qwen3"], indirect=True)
def test_qwen3_downmixes_single_array_clips_for_plain_and_target_speech(audio_template):
    _, template = audio_template
    stereo = np.tile([0.25, 0.75], (161, 1))
    expected = np.full(161, 0.5, dtype=np.float32)
    for clip in (stereo, stereo.T):
        np.testing.assert_array_equal(template._plain_audio(clip), expected)
        np.testing.assert_array_equal(template._waveform(clip, enroll=True), expected)
        np.testing.assert_array_equal(template._waveform(clip, enroll=False), expected)
    with pytest.raises(ValueError, match="one audio clip"):
        template._plain_audio(stereo[None])


@pytest.mark.parametrize("audio_template", ["qwen3"], indirect=True)
def test_native_qwen3_short_clips_reserve_padded_audio_tokens(audio_template, monkeypatch):
    native = pytest.importorskip("transformers.models.qwen3_asr")
    module, template = audio_template
    template._feature_extractor = native.Qwen3ASRFeatureExtractor()
    monkeypatch.setattr(module.Template, "_encode", lambda self, inputs: {"tags": self.replace_tag("audio", 0, inputs)})
    for samples in (161, 1281, 8001):
        inputs = SimpleNamespace(audios=[np.ones(samples, dtype=np.float32)])
        encoded = template._encode(inputs)
        frames = int(encoded["feature_attention_mask"].sum())
        assert encoded["tags"].count("<|audio_pad|>") == module._get_feat_extract_output_lengths(frames)
    with pytest.raises(ValueError, match="zero-length audio"):
        template._encode(SimpleNamespace(audios=[np.zeros(0, dtype=np.float32)]))


@pytest.mark.parametrize("audio_template", ["qwen3"], indirect=True)
@pytest.mark.parametrize("window", [48, 52])
def test_qwen3_template_respects_audio_window(audio_template, monkeypatch, window):
    from transformers import WhisperFeatureExtractor

    module, template = audio_template
    template._feature_extractor = WhisperFeatureExtractor(feature_size=128)
    monkeypatch.setattr(module.Template, "_encode", lambda self, inputs: {"tags": self.replace_tag("audio", 0, inputs)})
    config = {
        "n_window": window, "n_window_infer": 4 * window, "d_model": 32, "encoder_layers": 1,
        "encoder_attention_heads": 4, "encoder_ffn_dim": 64, "downsample_hidden_size": 8, "output_dim": 16,
    }
    waveform = np.linspace(-1, 1, 216 * 160, dtype=np.float32)
    if module.NATIVE_ASR:
        from transformers.models.qwen3_asr.modeling_qwen3_asr import Qwen3ASREncoder

        tower = Qwen3ASREncoder(Qwen3ASREncoder.config_class(**config)).eval()
        policy = SimpleNamespace(model=SimpleNamespace(audio_tower=tower))
        monkeypatch.setattr(module.ModelLoader, "get_model", lambda *args, **kwargs: policy)
        loader = object.__new__(module.Qwen3ASRLoader)
        loader.get_model("local")
        template.config = SimpleNamespace(audio_config=tower.config)
        encoded = [template._encode(SimpleNamespace(audios=[waveform[:size * 160]])) for size in (216, 101)]
        batch = template._data_collator(encoded)
        assert batch["input_features"].shape[-1] == 6 * window
        assert [item["tags"].count("<|audio_pad|>") for item in encoded] == [27, 13]
        with torch.no_grad():
            hidden = tower(**batch).last_hidden_state
            assert hidden.shape == (40, 32)
            isolated = tower(**template._data_collator(encoded[1:])).last_hidden_state
            torch.testing.assert_close(hidden[27:], isolated)
    else:
        pytest.importorskip("qwen_asr")
        from qwen_asr.core.transformers_backend.configuration_qwen3_asr import (
            Qwen3ASRAudioEncoderConfig,
        )
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
            Qwen3ASRAudioEncoder,
        )

        from open_audio_llm.tsasr.sep_token import (
            AudioSepToken,
            _patch_hf_encoder_forward,
        )

        tower = Qwen3ASRAudioEncoder(Qwen3ASRAudioEncoderConfig(**config)).eval()
        tower.sep_token = AudioSepToken(32)
        _patch_hf_encoder_forward(tower)
        template.config = SimpleNamespace(thinker_config=SimpleNamespace(audio_config=tower.config))
        for split, expected in [(0, 27), (101, 29)]:
            inputs = SimpleNamespace(audios=[waveform], extra_kwargs={})
            if split:
                inputs.audios = [waveform[:split * 160]]
                inputs.extra_kwargs = {"mix_wav": waveform[split * 160:]}
            encoded = template._encode(inputs)
            with torch.no_grad():
                hidden = tower(encoded["input_features"][0], encoded["feature_attention_mask"].sum(-1),
                               enroll_n_frames=encoded.get("enroll_n_frames", 0)).last_hidden_state
            assert len(hidden) == expected
            assert encoded["tags"].count("<|audio_pad|>") == expected


def test_unaligned_whisper_window_retains_the_last_partial_frame(audio_template, monkeypatch):
    from transformers import WhisperFeatureExtractor

    module, template = audio_template
    extractor = WhisperFeatureExtractor(feature_size=80, sampling_rate=22050, chunk_length=1)
    template._feature_extractor = extractor
    template.sampling_rate = extractor.sampling_rate
    audio = np.random.default_rng(42).standard_normal(22050, dtype=np.float32)
    waveform = np.concatenate([audio, np.ones(100, dtype=np.float32)]) if module is generic else audio
    monkeypatch.setattr(module, "load_batch", lambda *args, **kwargs: [waveform])
    encoded = template._encode(SimpleNamespace(audios=[waveform]))
    reference = extractor([audio], sampling_rate=22050, max_length=22080, return_tensors="pt")
    if module is generic:
        assert encoded["feature_lens"].tolist() == [138]
        actual = encoded["input_features"].transpose(1, 2)
    else:
        assert encoded["feature_attention_mask"].sum().item() == 138
        actual = encoded["input_features"]
    torch.testing.assert_close(actual, reference.input_features)


@pytest.mark.parametrize("n_samples, chunk_length, computed_frames", [
    (160, 1, 100), (3200, 1, 100), (1281, 1, 100), (15999, 1, 100),
    (16001, 1, None), (16000 * 31 + 1, 1, None),
    (160, 30, 384), (1281, 30, 384), (3200, 30, 384),
    (79001, 30, 768), (142001, 30, 1536),
])
def test_encode_preserves_extractor_values_and_decodes_once(
    audio_template, monkeypatch, n_samples, chunk_length, computed_frames
):
    from transformers import WhisperFeatureExtractor

    module, template = audio_template

    class MeasuredExtractor(WhisperFeatureExtractor):
        def __call__(self, *args, **kwargs):
            output = super().__call__(*args, **kwargs)
            self.computed_frames = output["input_features"].shape[-1]
            return output

    extractor = MeasuredExtractor(feature_size=128, chunk_length=chunk_length)
    template._feature_extractor = extractor
    wav = np.random.default_rng(42).normal(size=n_samples).astype(np.float32)
    decoded = []

    def load(path, **kwargs):
        decoded.append(path)
        return wav

    monkeypatch.setattr(module, "load_audio", load)
    monkeypatch.setattr(
        module, "load_batch", lambda paths, load_func: [load_func(p) for p in paths]
    )

    def encode(self, inputs):
        tags = self.replace_tag("audio", 0, inputs)
        return {"tags": tags}

    monkeypatch.setattr(module.Template, "_encode", encode)
    inputs = SimpleNamespace(audios=["sample.wav"])
    result = template._encode(inputs)
    if computed_frames is not None:
        assert extractor.computed_frames == computed_frames
    extraction = {}
    if module is not generic:
        extraction = dict(truncation=False, padding='max_length',
                          max_length=max(extractor.n_samples, ((n_samples + 159) // 160) * 160))
    reference = extractor(
        [wav], sampling_rate=16000, return_attention_mask=True, return_tensors="pt",
        **extraction,
    )
    frames = int(reference["attention_mask"].sum())
    expected = reference["input_features"][..., :frames]
    if module is generic:
        assert result["tags"] == ["<start_speech><speech><end_speech>"]
        expected = expected.transpose(1, 2)
        assert result["feature_lens"].tolist() == [frames]
    else:
        assert frames == (n_samples + 159) // 160
        assert result["tags"].count(
            "<|audio_pad|>"
        ) == module._get_feat_extract_output_lengths(frames)
        assert result["feature_attention_mask"].sum().item() == frames
    torch.testing.assert_close(result["input_features"], expected, rtol=0, atol=0)
    assert decoded == ["sample.wav"]
    assert not hasattr(inputs, "_audio_llm_waveforms")


def test_ts_encode_uses_independent_mel_and_sep_pad_count(monkeypatch):
    from io import BytesIO

    import soundfile as sf
    from transformers import WhisperFeatureExtractor

    from open_audio_llm.integrations.ms_swift import register_qwen3_asr as module
    from open_audio_llm.tsasr.sep_token import audio_token_count, extract_wav_mel

    if module.Template is object:
        pytest.skip("ms-swift is unavailable")
    template = object.__new__(module.Qwen3ASRTemplate)
    template.sampling_rate = 16000
    template._hop_length = 160
    template._feature_device = 'cpu'
    template._feature_extractor = WhisperFeatureExtractor(
        feature_size=128, sampling_rate=16000)
    captured = {}

    def encode(self, inputs):
        captured["tags"] = self.replace_tag("audio", 0, inputs)
        return {}

    monkeypatch.setattr(module.Template, "_encode", encode)

    def wav_bytes(seconds, value):
        buffer = BytesIO()
        sf.write(
            buffer, np.full(16000 * seconds, value, dtype=np.float32),
            16000, format="WAV", subtype="FLOAT")
        return buffer.getvalue()

    enroll = np.full(16000 * 3, 0.1, dtype=np.float32)
    mix = np.full(16000 * 2, 0.2, dtype=np.float32)
    inputs = SimpleNamespace(
        audios=[wav_bytes(3, 0.1)],
        extra_kwargs={"mix_wav": wav_bytes(2, 0.2)},
    )
    result = template._encode(inputs)
    _, _, enroll_n = extract_wav_mel(template.feature_extractor, enroll, 16000)
    _, _, mix_n = extract_wav_mel(template.feature_extractor, mix, 16000)
    assert result["enroll_n_frames"] == enroll_n
    assert result["input_features"].shape[-1] == enroll_n + mix_n
    assert captured["tags"].count("<|audio_pad|>") == audio_token_count(
        enroll_n + mix_n, True, enroll_n)
    assert "mix_wav" not in inputs.extra_kwargs
    assert not hasattr(inputs, "_ts_mix_wav")


@pytest.mark.parametrize("audio_template", ["qwen3"], indirect=True)
def test_ts_auxiliary_inputs_extract_each_clip_once(audio_template, monkeypatch):
    from transformers import WhisperFeatureExtractor

    from open_audio_llm.data.augment import augment_features
    from open_audio_llm.tsasr import sep_token

    module, template = audio_template
    extractor = WhisperFeatureExtractor(feature_size=128)
    template._feature_extractor = extractor
    monkeypatch.setattr(module.Template, "_encode", lambda self, inputs: self.replace_tag("audio", 0, inputs) and {})
    generator = np.random.default_rng(92)
    clips = [generator.standard_normal(size, dtype=np.float32) for size in (3200, 4800, 3200, 4800)]
    enroll, mixture, twin, clean = clips
    policy = {"seed": 11, "config": {"spec_aug_prob": 1.0}}
    inputs = SimpleNamespace(audios=[enroll], extra_kwargs={
        "mix_wav": mixture, "twin_enroll_wav": twin, "clean_mix_wav": clean, "audio_augmentation": policy,
    })
    extract = sep_token.extract_wav_mel
    expected = [extract(extractor, clip)[0] for clip in clips]
    augmented = [augment_features(mel, [mel.shape[-1]], policy) for mel in expected[:3]]
    calls = []

    def record(extractor, waveform, *args, **kwargs):
        calls.append(waveform)
        return extract(extractor, waveform, *args, **kwargs)

    monkeypatch.setattr(sep_token, "extract_wav_mel", record)
    result = template._encode(inputs)
    torch.testing.assert_close(result["input_features"], torch.cat(augmented[:2], dim=-1))
    torch.testing.assert_close(result["twin_enroll_features"], augmented[2])
    torch.testing.assert_close(result["clean_input_features"], torch.cat([expected[0], expected[3]], dim=-1))
    assert len(calls) == len(clips)


@pytest.mark.parametrize("audio_template", ["qwen3"], indirect=True)
@pytest.mark.parametrize("after_audio", [False, True])
def test_failed_ts_encode_does_not_reuse_features_on_retry(audio_template, monkeypatch, after_audio):
    from transformers import WhisperFeatureExtractor

    module, template = audio_template
    template._feature_extractor = WhisperFeatureExtractor(feature_size=128)
    inputs = SimpleNamespace(audios=[np.ones(3200, dtype=np.float32)], extra_kwargs={
        "mix_wav": np.ones(4800, dtype=np.float32),
    })

    def fail_encoding(self, inputs):
        if after_audio:
            self.replace_tag("audio", 0, inputs)
        raise ValueError("text encoding failed")

    monkeypatch.setattr(module.Template, "_encode", fail_encoding)
    with pytest.raises(ValueError, match="text encoding failed"):
        template._encode(inputs)
    assert not hasattr(inputs, "_ts_sep_mel")
    monkeypatch.setattr(module.Template, "_encode", lambda self, inputs: self.replace_tag("audio", 0, inputs) and {})
    inputs.extra_kwargs["mix_wav"] = np.zeros(8000, dtype=np.float32)
    result = template._encode(inputs)
    assert result["input_features"].shape[-1] == 20 + 50
    assert not hasattr(inputs, "_ts_sep_mel")


def test_ts_encode_aligns_activity_to_mixture_mel_frames_and_collates_with_padding(monkeypatch):
    from transformers import WhisperFeatureExtractor

    from open_audio_llm.integrations.ms_swift import register_qwen3_asr as module
    from open_audio_llm.tsasr.sep_token import extract_wav_mel

    if module.Template is object:
        pytest.skip("ms-swift is unavailable")
    template = object.__new__(module.Qwen3ASRTemplate)
    template.sampling_rate = 16000
    template._hop_length = 160
    template._feature_device = 'cpu'
    template._feature_extractor = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000)
    monkeypatch.setattr(module.Template, "_encode", lambda self, inputs: self.replace_tag("audio", 0, inputs) and {})
    enroll, mix = np.full(16000, 0.1, dtype=np.float32), np.full(8000, 0.2, dtype=np.float32)
    _, _, mix_n = extract_wav_mel(template.feature_extractor, mix, 16000)
    codes = np.array([1] * 20 + [3] * 10 + [2] * 20, dtype=np.int8)  # 50 frames, shorter than the mixture
    inputs = SimpleNamespace(audios=[enroll], extra_kwargs={"mix_wav": mix, "ts_activity": codes})
    result = template._encode(inputs)
    assert result["ts_activity"].tolist() == codes.tolist() + [-1] * (mix_n - 50)
    assert "ts_activity" not in inputs.extra_kwargs  # never reaches model.forward through the template

    monkeypatch.setattr(module.Template, "_data_collator", lambda *a, **kw: {})
    rows = [{"ts_activity": torch.tensor([1, 2, 3])}, {}, {"ts_activity": torch.tensor([0])}]
    assert template._data_collator(rows)["ts_activity"].tolist() == [[1, 2, 3], [-1, -1, -1], [0, -1, -1]]
    assert "ts_activity" not in template._data_collator([{}, {}])


def test_encode_releases_waveform_on_failure(audio_template, monkeypatch):
    module, template = audio_template
    if module is generic:
        pytest.skip("generic template does not retain waveforms on inputs")
    monkeypatch.setattr(module, "load_batch", lambda *a, **kw: [np.zeros(3200)])

    def fail(*args):
        raise ValueError("invalid prompt")

    monkeypatch.setattr(module.Template, "_encode", fail)
    inputs = SimpleNamespace(audios=["sample.wav"])
    with pytest.raises(ValueError, match="invalid prompt"):
        template._encode(inputs)
    assert not hasattr(inputs, "_audio_llm_waveforms")
