import io

import numpy as np
import pytest
import torch

from open_audio_llm.duplex.data import (
    EmiliaDuplexCompact,
    FrameBudgetSampler,
    build_index,
    collate,
)
from open_audio_llm.duplex.features import MEL_PER_FRAME, log_mel, mel_filters
from open_audio_llm.duplex.sequence import IGNORE

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")
sf = pytest.importorskip("soundfile")

PAD, START, END = 0, 1, 2
FRAME = 1280


def _row(session: str, frames: int, *, status: str = "training_aligned", weight: float = 1.0):
    rng = np.random.default_rng(frames)
    wave = (0.1 * rng.standard_normal(frames * FRAME - 300)).astype("float32")
    buffer = io.BytesIO()
    sf.write(buffer, wave, 16000, format="FLAC")
    slots = [{"kind": "prompt", "frame": -1, "token_id": 9, "text_supervised": False, "yield_label": -1.0}]
    for frame in range(frames):
        token = START if frame == 2 else (7 if frame == 3 else PAD)
        slots.append({"kind": "frame", "frame": frame, "token_id": token, "text_supervised": True,
                      "yield_label": 1.0 if frame == 4 else 0.0})
        if frame == 2:
            slots.append({"kind": "out", "frame": frame, "token_id": 6, "text_supervised": True,
                          "yield_label": -1.0})
    return {
        "session_id": session,
        "user_audio": {"bytes": buffer.getvalue(), "path": f"{session}.flac"},
        "user_num_samples": len(wave),
        "sample_rate_hz": 16000,
        "model_frame_samples": FRAME,
        "training_clock_frames": frames,
        "timing_status": status,
        "sampling_weight": weight,
        "turns": [{"reply_decision_frame": 2, "assistant_text": "hi", "assistant_end_sample": 6 * FRAME,
                   "assistant_patch_end_sample": 6 * FRAME, "yield_decision_frame": 4}],
        "timeline_slots": slots,
    }


@pytest.fixture
def shards(tmp_path):
    rows = [_row("a", 6), _row("b", 9), _row("skip", 7, status="misaligned"), _row("c", 12),
            _row("zero", 8, weight=0.0)]
    path = tmp_path / "packed-00000.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
    return str(tmp_path / "*.parquet")


def dataset(pattern, **kwargs):
    return EmiliaDuplexCompact([pattern], pad_id=PAD, turn_start_id=START, turn_end_id=END, **kwargs)


def test_index_keeps_aligned_rows_and_is_cached(shards, tmp_path):
    cache = str(tmp_path / "cache" / "index.json")
    index = build_index([shards], cache)
    assert index["frames"].tolist() == [6, 9, 12]
    assert index["group"].tolist() == [0, 0, 1] and index["row"].tolist() == [0, 1, 1]
    again = build_index([shards], cache)
    assert again["frames"].tolist() == [6, 9, 12]


def test_item_puts_audio_and_slots_on_one_clock(shards):
    item = dataset(shards)[1]
    assert item["session_id"] == "b"
    assert item["frame_slots"].shape == (9,)
    assert item["input_features"].shape == (9 * MEL_PER_FRAME, 128)
    # frame 2 opens the reply, the out slot writes its first word, frame 3 reads it
    slot = int(item["frame_slots"][3])
    assert item["input_ids"][slot].item() == 6 and not item["closed"][slot]
    assert item["labels"][0].item() == IGNORE
    # the yield loss covers the reply: frames 2..4, positive on the frame that yields
    assert item["yield_targets"].tolist() == [-1, -1, 0, 0, 1, -1, -1, -1, -1]
    assert item["after_yield"][int(item["frame_slots"][5])]


def test_user_frame_lag_delays_the_audio_by_whole_frames(shards):
    data = dataset(shards, user_frame_lag=1)
    row = data.read_row(0)
    wave = data.user_wave(row)
    samples, _ = sf.read(io.BytesIO(row["user_audio"]["bytes"]), dtype="float32")
    assert wave.shape == (6 * FRAME,)
    assert torch.all(wave[:FRAME] == 0)
    assert torch.allclose(wave[FRAME:], torch.from_numpy(samples)[: 5 * FRAME])
    undelayed = dataset(shards, user_frame_lag=0).user_wave(row)
    assert torch.allclose(undelayed[: len(samples)], torch.from_numpy(samples))
    assert torch.all(undelayed[len(samples):] == 0)


def test_max_frames_drops_long_sessions(shards):
    assert dataset(shards, max_frames=9).frames.tolist() == [6, 9]


def test_collate_pads_slots_and_frames_separately(shards):
    data = dataset(shards)
    batch = collate([data[0], data[2]], PAD)
    slots = 1 + 12 + 1
    assert batch["input_ids"].shape == (2, slots) and batch["frame_slots"].shape == (2, 12)
    assert batch["attention_mask"][0].sum().item() == 1 + 6 + 1
    assert batch["frame_mask"][0].tolist() == [True] * 6 + [False] * 6
    assert batch["labels"][0, 8:].eq(IGNORE).all()
    assert batch["input_features"].shape == (2, 12 * MEL_PER_FRAME, 128)
    assert batch["feature_lens"].tolist() == [6 * MEL_PER_FRAME, 12 * MEL_PER_FRAME]


def test_causal_features_ignore_later_audio():
    torch.manual_seed(0)
    filters = mel_filters()
    wave = 0.01 * torch.randn(16000)
    louder = wave.clone()
    louder[8000:] *= 50
    quiet, loud = log_mel(wave, filters), log_mel(louder, filters)
    # an STFT frame centred at 160 * m reads 200 samples either side
    safe = (8000 - 200) // 160
    assert torch.equal(quiet[:safe], loud[:safe])
    assert not torch.equal(log_mel(wave, filters, causal=False)[:safe],
                           log_mel(louder, filters, causal=False)[:safe])


def test_frame_budget_sampler_groups_similar_lengths_and_splits_ranks():
    frames = np.array([100, 110, 900, 950, 105, 920, 115, 930])
    batches = FrameBudgetSampler(frames, max_frames=2000, chunk=8).batches()
    assert sorted(i for batch in batches for i in batch) == list(range(8))
    for batch in batches:
        assert len(batch) * frames[batch].max() <= 2000
    assert any(len(batch) == 4 for batch in batches) and any(len(batch) == 2 for batch in batches)
    halves = [FrameBudgetSampler(frames, 2000, chunk=8, rank=r, world_size=2).batches() for r in (0, 1)]
    assert len(halves[0]) == len(halves[1])
    assert not {tuple(b) for b in halves[0]} & {tuple(b) for b in halves[1]}
