import pytest
import torch

from open_audio_llm.audio.streaming_aut import MEL_PER_FRAME, StreamingAuTTower
from open_audio_llm.configuration_audio_llm import AudioTowerConfig

N_MELS = 16


def tower(attention: str, window: int = 96, seed: int = 0, chunk: int = 1) -> StreamingAuTTower:
    torch.manual_seed(seed)
    config = AudioTowerConfig(
        type="streaming_aut", d_model=32, encoder_layers=2, encoder_attention_heads=4,
        encoder_ffn_dim=64, downsample_hidden_size=8, num_mel_bins=N_MELS,
        attention=attention, window_frames=window, causal_chunk_frames=chunk,
    )
    return StreamingAuTTower(config).eval()


def test_one_frame_per_80_ms():
    model = tower("causal")
    features = torch.randn(2, 29 * MEL_PER_FRAME, N_MELS)
    hidden, lengths = model(features, torch.tensor([29 * MEL_PER_FRAME, 20 * MEL_PER_FRAME]))
    assert hidden.shape == (2, 29, 32)
    assert lengths.tolist() == [29, 20]


def test_block_attention_matches_the_released_encoder():
    """Same weights, same chunking: the batched tower equals transformers' AuT encoder."""
    modeling = pytest.importorskip("transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe")
    configuration = pytest.importorskip(
        "transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe"
    )
    torch.manual_seed(0)
    reference = modeling.Qwen3OmniMoeAudioEncoder(configuration.Qwen3OmniMoeAudioEncoderConfig(
        d_model=32, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=64,
        downsample_hidden_size=8, num_mel_bins=N_MELS, n_window=48, n_window_infer=4800,
        output_dim=32,
    )).eval()
    state = {k: v for k, v in reference.state_dict().items() if not k.startswith(("proj1.", "proj2."))}
    for name in ("proj1", "act", "proj2"):
        setattr(reference, name, torch.nn.Identity())
    model = tower("block", window=4800)
    model.load_state_dict(state, strict=True)
    mels = (2 * 12 + 5) * MEL_PER_FRAME  # two full chunks and a partial one
    features = torch.randn(mels, N_MELS)
    with torch.no_grad():
        expected = reference(
            input_features=features.T.contiguous(), feature_lens=torch.tensor([mels])
        ).last_hidden_state
        hidden, _ = model(features[None], torch.tensor([mels]))
    assert hidden.shape[1] == expected.shape[0] == 29
    assert torch.allclose(hidden[0], expected, atol=1e-4)


def test_causal_frames_do_not_read_later_audio():
    model = tower("causal", window=10)
    frames = 30
    features = torch.randn(1, frames * MEL_PER_FRAME, N_MELS)
    changed = features.clone()
    changed[:, 17 * MEL_PER_FRAME:] = torch.randn(1, 13 * MEL_PER_FRAME, N_MELS)
    lengths = torch.tensor([frames * MEL_PER_FRAME])
    with torch.no_grad():
        first, _ = model(features, lengths)
        second, _ = model(changed, lengths)
    assert torch.allclose(first[:, :17], second[:, :17], atol=1e-6)
    assert not torch.allclose(first[:, 17], second[:, 17], atol=1e-6)


def test_chunked_causal_frames_ignore_batch_padding():
    model = tower("causal", chunk=2)
    features = torch.randn(1, 3 * MEL_PER_FRAME, N_MELS)
    padded = torch.cat([features, torch.randn(1, MEL_PER_FRAME, N_MELS)], dim=1)
    lengths = torch.tensor([3 * MEL_PER_FRAME])
    with torch.no_grad():
        alone, _ = model(features, lengths)
        batched, _ = model(padded, lengths)
    # the third frame shares its chunk with the padding frame
    assert torch.allclose(alone, batched[:, :3], atol=1e-6)


def test_block_attention_does_read_later_audio():
    model = tower("block", window=12)
    features = torch.randn(1, 24 * MEL_PER_FRAME, N_MELS)
    changed = features.clone()
    changed[:, 8 * MEL_PER_FRAME:] = torch.randn(1, 16 * MEL_PER_FRAME, N_MELS)
    lengths = torch.tensor([24 * MEL_PER_FRAME])
    with torch.no_grad():
        first, _ = model(features, lengths)
        second, _ = model(changed, lengths)
    assert not torch.allclose(first[:, :8], second[:, :8], atol=1e-6)


def test_stream_matches_the_parallel_causal_pass():
    model = tower("causal", window=7)
    frames = 31  # crosses two chunk boundaries and outgrows the attention window
    features = torch.randn(2, frames * MEL_PER_FRAME, N_MELS)
    with torch.no_grad():
        expected, _ = model(features, torch.full((2,), frames * MEL_PER_FRAME))
    state = model.new_stream()
    for frame in range(frames):
        block = features[:, frame * MEL_PER_FRAME : (frame + 1) * MEL_PER_FRAME]
        assert torch.allclose(model.step(block, state), expected[:, frame], atol=1e-5), frame


def test_padding_does_not_leak_into_shorter_clips():
    for attention in ("causal", "block"):
        model = tower(attention, window=12)
        short = torch.randn(1, 15 * MEL_PER_FRAME, N_MELS)
        batch = torch.zeros(2, 40 * MEL_PER_FRAME, N_MELS)
        batch[0, : 15 * MEL_PER_FRAME] = short[0]
        batch[1] = torch.randn(40 * MEL_PER_FRAME, N_MELS)
        with torch.no_grad():
            alone, _ = model(short, torch.tensor([15 * MEL_PER_FRAME]))
            together, _ = model(batch, torch.tensor([15 * MEL_PER_FRAME, 40 * MEL_PER_FRAME]))
        assert torch.isfinite(together).all()
        assert torch.allclose(together[0, :15], alone[0], atol=1e-5), attention


def test_chunked_causal_attention_sees_its_own_chunk_and_nothing_later():
    torch.manual_seed(0)
    config = AudioTowerConfig(
        type="streaming_aut", d_model=32, encoder_layers=2, encoder_attention_heads=4,
        encoder_ffn_dim=64, downsample_hidden_size=8, num_mel_bins=N_MELS,
        attention="causal", window_frames=10, causal_chunk_frames=2,
    )
    model = StreamingAuTTower(config).eval()
    frames = 20
    features = torch.randn(1, frames * MEL_PER_FRAME, N_MELS)
    lengths = torch.tensor([frames * MEL_PER_FRAME])

    def changed_from(frame):
        other = features.clone()
        other[:, frame * MEL_PER_FRAME:] = torch.randn(1, (frames - frame) * MEL_PER_FRAME, N_MELS)
        with torch.no_grad():
            return model(other, lengths)[0]

    with torch.no_grad():
        base, _ = model(features, lengths)
    # frame 9 is the second frame of its chunk (8, 9): frame 8 hears it, frame 7 does not
    later = changed_from(9)
    assert torch.allclose(base[:, :8], later[:, :8], atol=1e-6)
    assert not torch.allclose(base[:, 8], later[:, 8], atol=1e-6)
    # a change in the next chunk reaches neither frame of this one
    assert torch.allclose(base[:, :10], changed_from(10)[:, :10], atol=1e-6)
    with pytest.raises(ValueError):
        model.step(features[:, :MEL_PER_FRAME], model.new_stream())


@pytest.mark.parametrize("chunk, window", [(2, 7), (3, 7), (5, 7), (5, 3)])
def test_chunked_stream_matches_the_parallel_pass(chunk, window):
    model = tower("causal", window=window, chunk=chunk)
    frames = 31  # crosses mel-chunk boundaries, outgrows the window, ends on a partial chunk
    features = torch.randn(2, frames * MEL_PER_FRAME, N_MELS)
    with torch.no_grad():
        expected, _ = model(features, torch.full((2,), frames * MEL_PER_FRAME))
    state = model.new_stream()
    released = []
    buffer = torch.empty(2, MEL_PER_FRAME, N_MELS)  # refilled every 80 ms, as a capture loop would
    for frame in range(frames):
        out = model.push(buffer.copy_(features[:, frame * MEL_PER_FRAME : (frame + 1) * MEL_PER_FRAME]), state)
        # a chunk's frames come out together, when its last frame arrives
        assert out.shape == (2, chunk if (frame + 1) % chunk == 0 else 0, 32), frame
        released.append(out)
    released.append(model.flush(state))
    assert torch.allclose(torch.cat(released, dim=1), expected, atol=1e-5)
