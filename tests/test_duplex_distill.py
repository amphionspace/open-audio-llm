import json

import numpy as np
import pytest
import torch

from open_audio_llm.audio.streaming_aut import MEL_PER_FRAME, StreamingAuTTower
from open_audio_llm.configuration_audio_llm import AudioTowerConfig
from open_audio_llm.duplex.distill import EncoderDistiller, WaveDataset, collate_waves

sf = pytest.importorskip("soundfile")


def tower(attention: str) -> StreamingAuTTower:
    torch.manual_seed(0)
    return StreamingAuTTower(AudioTowerConfig(
        type="streaming_aut", d_model=32, encoder_layers=2, encoder_attention_heads=4,
        encoder_ffn_dim=64, downsample_hidden_size=8, num_mel_bins=128,
        attention=attention, window_frames=24,
    ))


def test_distillation_moves_the_causal_student_towards_the_teacher():
    model = EncoderDistiller(tower("block"), tower("causal"))
    assert not any(p.requires_grad for p in model.teacher.parameters())
    torch.manual_seed(1)
    features = torch.randn(2, 30 * MEL_PER_FRAME, 128)
    batch = {"teacher_features": features, "student_features": features,
             "feature_lens": torch.tensor([30 * MEL_PER_FRAME, 20 * MEL_PER_FRAME])}
    optimizer = torch.optim.Adam(model.student.parameters(), lr=1e-3)
    model.train()
    assert not model.teacher.training
    first = None
    for _ in range(30):
        loss = model(**batch)["loss"]
        first = first if first is not None else float(loss.detach())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert float(loss.detach()) < 0.5 * first
    assert set(model.last_metrics) == {"cosine", "relative_mse"}


def test_wave_dataset_crops_files_to_whole_frames(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for name, seconds in (("long", 5.03), ("short", 0.4)):
        path = tmp_path / f"{name}.wav"
        sf.write(path, (0.1 * rng.standard_normal(int(seconds * 16000))).astype("float32"), 16000)
        paths.append(str(path))
    manifest = tmp_path / "audio.jsonl"
    manifest.write_text("\n".join(json.dumps({"audio": p}) for p in paths))
    data = WaveDataset(manifests=[str(manifest)], seconds=2.0)
    long, short = data[0], data[1]
    assert long["teacher_features"].shape == (200, 128)  # 2 s = 25 frames of 8 mel frames
    assert short["student_features"].shape[0] % MEL_PER_FRAME == 0
    batch = collate_waves([long, short])
    assert batch["teacher_features"].shape[:2] == (2, 200)
    assert batch["feature_lens"].tolist() == [200, short["teacher_features"].shape[0]]
