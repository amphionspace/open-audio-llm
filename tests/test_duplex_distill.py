import json

import numpy as np
import pytest
import torch

from open_audio_llm.audio.streaming_aut import MEL_PER_FRAME, StreamingAuTTower
from open_audio_llm.configuration_audio_llm import AudioTowerConfig
from open_audio_llm.duplex.distill import (
    EncoderDistiller,
    ReleasedAuTTeacher,
    WaveDataset,
    collate_waves,
    frame_loss,
    merged_state,
    prepare_student,
    released_to_grid,
)

sf = pytest.importorskip("soundfile")
pytest.importorskip("peft")


def tower(attention: str, layers: int = 4) -> StreamingAuTTower:
    torch.manual_seed(0)
    return StreamingAuTTower(AudioTowerConfig(
        type="streaming_aut", d_model=32, encoder_layers=layers, encoder_attention_heads=4,
        encoder_ffn_dim=64, downsample_hidden_size=8, num_mel_bins=128,
        attention=attention, window_frames=24,
    ))


def test_student_trains_attention_and_ffn_lora_from_the_chosen_layer():
    student = prepare_student(tower("causal"), train_from_layer=3, ffn_lora_rank=2)
    trainable = [name for name, p in student.named_parameters() if p.requires_grad]
    assert trainable and all(name.startswith(("layers.2.", "layers.3.")) for name in trainable)
    assert any("q_proj" in name for name in trainable) and any("lora_A" in name for name in trainable)
    assert not any("layer_norm" in name or name.startswith("conv") for name in trainable)


def test_distillation_moves_the_causal_student_towards_the_teacher():
    student = prepare_student(tower("causal"), ffn_lora_rank=4)
    model = EncoderDistiller(tower("block"), student, layers=(2,))
    assert not any(p.requires_grad for p in model.teacher.parameters())
    torch.manual_seed(1)
    features = torch.randn(2, 30 * MEL_PER_FRAME, 128)
    batch = {"teacher_features": features, "student_features": features,
             "feature_lens": torch.tensor([30 * MEL_PER_FRAME, 20 * MEL_PER_FRAME])}
    optimizer = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=3e-3)
    model.train()
    assert not model.teacher.training
    first = None
    for _ in range(40):
        loss = model(**batch)["loss"]
        if first is None:
            first, first_cosine = float(loss.detach()), model.last_metrics["cosine"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert float(loss.detach()) < first
    assert model.last_metrics["cosine"] > first_cosine
    assert set(model.last_metrics) == {"cosine", "chunk", "norm_ratio", "cosine_layer2"}


def test_dynamic_chunks_draw_a_size_per_training_step_and_evaluate_at_the_students_own():
    student = prepare_student(tower("causal"), ffn_lora_rank=2)  # causal_chunk_frames 1
    with pytest.raises(ValueError):  # the student's own size must be one of the choices
        EncoderDistiller(tower("block"), student, chunk_choices=(2, 3))
    model = EncoderDistiller(tower("block"), student, chunk_choices=(1, 2, 3, 4))
    features = torch.randn(1, 20 * MEL_PER_FRAME, 128)
    batch = {"teacher_features": features, "student_features": features,
             "feature_lens": torch.tensor([20 * MEL_PER_FRAME])}
    drawn = set()
    model.train()
    with torch.no_grad():
        for _ in range(40):
            model(**batch)
            drawn.add(model.last_metrics["chunk"])
        assert drawn == {1, 2, 3, 4}
        assert student.causal_chunk_frames == 1  # outside forward the student keeps its own size
        model.update = 7  # the trainer's step: every micro-batch of it, and a resumed run, draw alike
        again = {model.draw_chunk() for _ in range(5)}
        assert len(again) == 1
        resumed = EncoderDistiller(tower("block"), prepare_student(tower("causal"), ffn_lora_rank=2),
                                   chunk_choices=(1, 2, 3, 4))
        resumed.update = 7
        assert {resumed.draw_chunk()} == again
        model.eval()
        model(**batch)
    assert model.last_metrics["chunk"] == student.causal_chunk_frames == 1


def test_frame_loss_is_d2s_l1_plus_cosine_term():
    output, target = torch.randn(5, 8), torch.randn(5, 8)
    loss, cosine = frame_loss(output, target)
    cos = torch.nn.functional.cosine_similarity(output, target, dim=-1)
    expected = (output - target).abs().mean() - torch.log(torch.sigmoid(cos)).mean()
    assert torch.allclose(loss, expected) and torch.allclose(cosine, cos.mean())


def test_merged_state_loads_into_a_plain_tower():
    student = prepare_student(tower("causal"), train_from_layer=2, ffn_lora_rank=2)
    with torch.no_grad():
        for name, parameter in student.named_parameters():
            if "lora_B" in name:
                parameter.normal_()
    plain = tower("causal")
    plain.load_state_dict(merged_state(student), strict=True)
    features = torch.randn(1, 20 * MEL_PER_FRAME, 128)
    lengths = torch.tensor([20 * MEL_PER_FRAME])
    with torch.no_grad():
        expected, _ = student.eval()(features, lengths)
        actual, _ = plain.eval()(features, lengths)
    assert torch.allclose(actual, expected, atol=1e-5)
    assert not torch.allclose(actual, tower("causal").eval()(features, lengths)[0], atol=1e-3)


def test_wave_dataset_reads_regions_channels_and_resamples(tmp_path):
    rng = np.random.default_rng(0)
    mono = tmp_path / "mono.wav"
    sf.write(mono, (0.1 * rng.standard_normal(int(5.03 * 16000))).astype("float32"), 16000)
    stereo = tmp_path / "stereo48k.wav"
    two = np.stack([np.zeros(48000 * 4), 0.1 * rng.standard_normal(48000 * 4)], axis=1).astype("float32")
    sf.write(stereo, two, 48000)
    short = tmp_path / "short.wav"
    sf.write(short, (0.1 * rng.standard_normal(6400)).astype("float32"), 16000)
    manifest = tmp_path / "audio.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in (
        {"audio": str(mono)},
        {"audio": str(stereo), "start": 1.0, "duration": 2.0, "channel": 1},
        {"audio": str(stereo), "channel": 0},
        {"audio": str(short)},
    )))
    data = WaveDataset([str(manifest)], seconds=2.0)
    assert data[0]["teacher_features"].shape == (200, 128)  # 2 s = 25 frames of 8 mel frames
    region = data[1]["teacher_features"]
    assert region.shape == (200, 128) and region.std() > 0.05
    assert data[2]["teacher_features"].std() < 1e-3  # the silent channel
    assert data[3]["student_features"].shape[0] % MEL_PER_FRAME == 0
    batch = collate_waves([data[0], data[3]])
    assert batch["teacher_features"].shape[:2] == (2, 200)
    assert batch["feature_lens"].tolist() == [200, data[3]["teacher_features"].shape[0]]
    # a long recording gives a new crop each time in training and the same one in validation
    torch.manual_seed(0)
    assert not torch.equal(data[0]["teacher_features"], data[0]["teacher_features"])
    fixed = WaveDataset([str(manifest)], seconds=2.0, fixed_crops=True)
    assert torch.equal(fixed[0]["teacher_features"], fixed[0]["teacher_features"])


def test_wave_dataset_keeps_the_last_frame_of_float_durations(tmp_path):
    # 16.24 s is exactly 203 frames of 80 ms, but 16.24 * 16000 is just below 259840.
    path = tmp_path / "long.wav"
    sf.write(path, (0.1 * np.random.default_rng(0).standard_normal(40 * 16000)).astype("float32"), 16000)
    manifest = tmp_path / "audio.jsonl"
    manifest.write_text(json.dumps({"audio": str(path), "start": 0.07, "duration": 16.24}))
    item = WaveDataset([str(manifest)], seconds=30.0, fixed_crops=True)[0]
    assert item["teacher_features"].shape[0] == 203 * MEL_PER_FRAME


def test_released_frames_land_on_the_80_ms_grid():
    # 27 released frames: two full 100-mel chunks (13 each) and the first frame of a third.
    released = torch.arange(27, dtype=torch.float32)[:, None].repeat(1, 3)
    grid = released_to_grid(released, 26)[:, 0]
    # mel 0..96 are released frames 0..12; mel 104..192 fall halfway between two released
    # frames (centres 100 + 8j); mel 200 is the third chunk's first frame.
    expected = [float(n) for n in range(13)] + [n + 0.5 for n in range(13, 25)] + [26.0]
    assert grid.tolist() == expected
    assert released_to_grid(released[:1], 3).shape == (3, 3)


class _StubEncoder(torch.nn.Module):
    """Stands in for transformers' AuT: only what `ReleasedAuTTeacher` touches."""

    def __init__(self):
        super().__init__()
        self.conv2d1 = torch.nn.Conv2d(1, 1, 3)
        self.ln_post = torch.nn.LayerNorm(32)


class _StubReleased(ReleasedAuTTeacher):
    """Released frames from a fixed random projection of the mel frame at each centre."""

    def __init__(self):
        super().__init__(_StubEncoder())
        torch.manual_seed(5)
        self.register_buffer("mix", torch.randn(128, 32))
        self.seen_lengths = None

    def released_frames(self, features, lengths):
        self.seen_lengths = lengths.tolist()
        out = []
        for b, length in enumerate(lengths.tolist()):
            count = length // 100 * 13 + -(-(length % 100) // 8)
            index = torch.arange(count)
            centres = (100 * (index // 13) + 8 * (index % 13)).clamp(max=length - 1)
            out.append(features[b, centres] @ self.mix)
        return out


def test_distillation_against_the_released_teacher_uses_the_true_clip_length():
    student = prepare_student(tower("causal"), ffn_lora_rank=4)
    teacher = _StubReleased()
    with pytest.raises(ValueError):
        EncoderDistiller(teacher, student, layers=(2,))
    model = EncoderDistiller(teacher, student)
    torch.manual_seed(1)
    features = torch.randn(2, 30 * MEL_PER_FRAME + 5, 128)
    batch = {"teacher_features": features, "student_features": features[:, : 30 * MEL_PER_FRAME],
             "feature_lens": torch.tensor([30 * MEL_PER_FRAME, 20 * MEL_PER_FRAME]),
             "teacher_lens": torch.tensor([30 * MEL_PER_FRAME + 5, 20 * MEL_PER_FRAME + 3])}
    optimizer = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=3e-3)
    model.train()
    assert not model.teacher.encoder.training
    first = None
    for _ in range(40):
        loss = model(**batch)["loss"]
        first = float(loss.detach()) if first is None else first
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert teacher.seen_lengths == [245, 163]
    assert float(loss.detach()) < first


def test_wave_dataset_gives_the_teacher_the_whole_clip_and_pads_nothing(tmp_path):
    path = tmp_path / "short.wav"
    sf.write(path, (0.1 * np.random.default_rng(0).standard_normal(7200)).astype("float32"), 16000)
    manifest = tmp_path / "audio.jsonl"
    manifest.write_text(json.dumps({"audio": str(path)}))
    item = WaveDataset([str(manifest)], seconds=30.0)[0]
    assert item["teacher_features"].shape[0] == 45  # 0.45 s: no padding to 1 s
    assert item["student_features"].shape[0] == 40  # five whole 80 ms frames
    batch = collate_waves([item])
    assert batch["feature_lens"].tolist() == [40] and batch["teacher_lens"].tolist() == [45]
    tiny = tmp_path / "tiny.wav"
    sf.write(tiny, np.zeros(1000, dtype="float32"), 16000)
    manifest.write_text(json.dumps({"audio": str(tiny)}))
    with pytest.raises(ValueError):
        WaveDataset([str(manifest)], seconds=30.0)[0]


def test_a_distilled_tower_loads_only_with_the_settings_it_was_trained_with(tmp_path):
    from safetensors.torch import save_file

    train = pytest.importorskip("open_audio_llm.duplex.train")
    student = tower("causal")
    path = tmp_path / "audio_tower.safetensors"
    save_file(merged_state(prepare_student(student, ffn_lora_rank=2)), str(path))
    with pytest.raises(ValueError):  # no settings file
        train.load_tower(tower("causal"), str(path))
    path.with_suffix(".json").write_text(json.dumps(train.tower_settings(student)))
    train.load_tower(tower("causal"), str(path))
    other = StreamingAuTTower(AudioTowerConfig(
        type="streaming_aut", d_model=32, encoder_layers=4, encoder_attention_heads=4,
        encoder_ffn_dim=64, downsample_hidden_size=8, num_mel_bins=128,
        attention="causal", window_frames=24, chunk_frames=13,
    ))
    with pytest.raises(ValueError):
        train.load_tower(other, str(path))


def test_a_tower_trained_for_several_chunk_sizes_loads_with_each_of_them(tmp_path):
    from safetensors.torch import save_file

    train = pytest.importorskip("open_audio_llm.duplex.train")
    student = tower("causal")
    path = tmp_path / "audio_tower.safetensors"
    save_file(merged_state(prepare_student(student, ffn_lora_rank=2)), str(path))
    path.with_suffix(".json").write_text(json.dumps(
        {**train.tower_settings(student), "causal_chunk_choices": [1, 2, 3]}))
    for chunk in (1, 2, 3, 4):
        other = tower("causal")
        other.causal_chunk_frames = chunk
        if chunk == 4:
            with pytest.raises(ValueError):
                train.load_tower(other, str(path))
        else:
            train.load_tower(other, str(path))
    # a default outside the recorded choices is a broken settings file
    path.with_suffix(".json").write_text(json.dumps(
        {**train.tower_settings(student), "causal_chunk_choices": [2, 3]}))
    with pytest.raises(ValueError):
        train.load_tower(tower("causal"), str(path))


def test_example_configs_agree_on_the_tower_settings():
    import yaml
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "examples" / "configs" / "train"
    keys = ("--audio_tower_config", "--audio_tower_window", "--audio_tower_chunk_frames")
    settings = [{key: yaml.safe_load((root / name).read_text())["task"]["arguments"].get(key) for key in keys}
                for name in ("duplex-distill.yaml", "duplex.yaml")]
    assert settings[0] == settings[1]
    assert json.loads(settings[0]["--audio_tower_config"])["chunk_frames"] == 13


def test_the_duration_cap_keeps_the_teachers_tail(tmp_path):
    path = tmp_path / "one.wav"
    sf.write(path, (0.1 * np.random.default_rng(0).standard_normal(16000)).astype("float32"), 16000)
    manifest = tmp_path / "audio.jsonl"
    manifest.write_text(json.dumps({"audio": str(path)}))
    item = WaveDataset([str(manifest)], seconds=1.0, fixed_crops=True)[0]
    assert item["teacher_features"].shape[0] == 100 and item["student_features"].shape[0] == 96


def _segment_attention(module, query, key, value, attention_mask, scaling=None, cu_seq_lens_q=None, **kwargs):
    """Attention inside each `cu_seqlens` segment, as flash-attention does, for CPU tests."""
    segment = torch.zeros(query.shape[2], dtype=torch.long)
    for number, (start, end) in enumerate(zip(cu_seq_lens_q[:-1].tolist(), cu_seq_lens_q[1:].tolist())):
        segment[start:end] = number
    mask = segment[:, None] == segment[None, :]
    out = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def test_released_teacher_batches_like_clips_run_alone():
    modeling = pytest.importorskip("transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe")
    configuration = pytest.importorskip("transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe")
    from transformers import AttentionInterface

    AttentionInterface.register("segment_test", _segment_attention)
    torch.manual_seed(0)
    config = configuration.Qwen3OmniMoeAudioEncoderConfig(
        d_model=32, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=64,
        downsample_hidden_size=8, num_mel_bins=128, n_window=50, n_window_infer=800, output_dim=16)
    config._attn_implementation = "segment_test"
    teacher = ReleasedAuTTeacher(modeling.Qwen3OmniMoeAudioEncoder(config).eval())
    lengths = torch.tensor([8, 45, 99, 100, 104, 800, 801])
    features = torch.randn(len(lengths), 801, 128)
    with torch.no_grad():
        alone = [teacher.released_frames(features[i: i + 1], lengths[i: i + 1])[0] for i in range(len(lengths))]
        together = teacher.released_frames(features, lengths)
        backwards = teacher.released_frames(features.flip(0), lengths.flip(0))[::-1]
    for i, length in enumerate(lengths.tolist()):
        assert alone[i].shape == (length // 100 * 13 + -(-(length % 100) // 8), 32)
        assert torch.allclose(together[i], alone[i], atol=1e-5)
        assert torch.allclose(backwards[i], alone[i], atol=1e-5)
    assert teacher._out == []
    frames = lengths // MEL_PER_FRAME
    target = teacher.forward_frames(features, lengths, frames)
    assert target.shape == (7, 100, 32)
    assert torch.allclose(target[5, :100], released_to_grid(alone[5], 100))
    assert not target[0, 1:].any()
