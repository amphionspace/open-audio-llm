"""Qwen3-ASR and Qwen3-Omni convolution lengths and packed attention boundaries."""

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def qwen3_audio_window(config):
    """Read the encoder window from a thinker checkpoint or native Transformers config."""
    thinker = getattr(config, "thinker_config", config)
    return getattr(getattr(thinker, "audio_config", None), "n_window", 50)


def qwen3_output_lengths(input_lengths, n_window=50):
    chunk = 2 * n_window
    return (input_lengths // chunk) * ((chunk + 7) // 8) + (input_lengths % chunk + 7) // 8


def encode_legacy_qwen3_clip(encoder, features, length):
    """Use the configured CNN and attention windows for a single unpadded clip."""
    if encoder.n_window == 50:
        return encoder(features, feature_lens=length).last_hidden_state

    chunk = 2 * encoder.n_window
    frames = features.shape[1]
    padded = F.pad(features, (0, -frames % chunk))
    chunks = padded.unfold(1, chunk, chunk).transpose(0, 1).unsqueeze(1)
    outputs = []
    for block in chunks.split(encoder.conv_chunksize):
        for conv in (encoder.conv2d1, encoder.conv2d2, encoder.conv2d3):
            block = F.gelu(conv(block))
        outputs.append(encoder.conv_out(block.permute(0, 3, 1, 2).flatten(2)))
    hidden = torch.cat(outputs)
    positions = encoder.positional_embedding.positional_embedding[:hidden.shape[1]]
    hidden = (hidden + positions.to(hidden.dtype)).flatten(0, 1)[:qwen3_output_lengths(frames, encoder.n_window)]

    window = (encoder.n_window_infer // chunk) * ((chunk + 7) // 8)
    windows = []
    for segment in hidden.split(window):
        boundaries = torch.tensor([0, len(segment)], dtype=torch.int32, device=hidden.device)
        for layer in encoder.layers:
            segment = layer(segment, boundaries)[0]
        windows.append(segment)
    return encoder.ln_post(torch.cat(windows))


def qwen3_cu_seqlens(encoder, sizes, device):
    chunk = 2 * encoder.n_window
    window = (encoder.n_window_infer // chunk) * ((chunk + 7) // 8)
    segments = [min(window, size - start) for size in sizes for start in range(0, size, window)]
    return torch.tensor([0, *segments], device=device).cumsum(0, dtype=torch.int32)


def encode_native_qwen3(encoder, features, lengths):
    width = features.shape[1]
    lengths = lengths.clamp(max=width)
    chunk = 2 * encoder.n_window
    padding = -width % chunk
    valid = torch.arange(width + padding, device=features.device) < lengths[:, None]
    padded = F.pad(features.transpose(1, 2), (0, padding))
    output_lengths = qwen3_output_lengths(lengths, encoder.n_window)
    sizes = output_lengths.tolist()
    kwargs = {}
    if encoder.n_window != 50:
        kwargs["cu_seqlens"] = qwen3_cu_seqlens(encoder, sizes, features.device)
    encoded = encoder(
        input_features=padded.masked_fill(~valid[:, None, :], 0), input_features_mask=valid, **kwargs,
    ).last_hidden_state
    return pad_sequence(encoded.split(sizes), batch_first=True), output_lengths
