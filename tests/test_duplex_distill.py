import json

import numpy as np
import pytest
import torch

from open_audio_llm.audio.streaming_aut import MEL_PER_FRAME, StreamingAuTTower
from open_audio_llm.configuration_audio_llm import AudioTowerConfig
from open_audio_llm.duplex.distill import (
    EncoderDistiller,
    WaveDataset,
    collate_waves,
    frame_loss,
    merged_state,
    prepare_student,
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
    assert set(model.last_metrics) == {"cosine", "norm_ratio", "cosine_layer2"}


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
