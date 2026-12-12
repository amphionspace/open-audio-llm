"""Whisper log-mel features with a normalisation that does not read the future.

Whisper clamps each clip to 8 units below the clip's loudest bin, so a frame's value
depends on audio that arrives later. A live model cannot have that, so here the floor
follows the loudest bin *seen so far*.

The framing is Whisper's: mel frame m is a 400-sample window centred on sample 160 * m.
The last mel frame of an 80 ms block therefore reads 40 samples (2.5 ms) of the next
block, and a live front end has to hold a block that long before it can be encoded.
"""

from __future__ import annotations

import torch

N_FFT = 400
HOP = 160
N_MELS = 128
# Frames of mel features per 80 ms model frame at 16 kHz.
MEL_PER_FRAME = 8


def mel_filters(n_mels: int = N_MELS) -> torch.Tensor:
    """The (n_mels, 201) Slaney filterbank Whisper uses."""
    from transformers import WhisperFeatureExtractor

    filters = WhisperFeatureExtractor(feature_size=n_mels).mel_filters
    return torch.from_numpy(filters).float().T.contiguous()


def log_mel(
    wave: torch.Tensor,
    filters: torch.Tensor,
    *,
    causal: bool = True,
    initial_max: float = 0.0,
) -> torch.Tensor:
    """16 kHz waveform (N,) -> (N // 160, n_mels) features.

    With `causal=False` this equals `WhisperFeatureExtractor` on an unpadded clip.
    `initial_max` is the loudest value assumed before any audio arrives; it keeps
    leading silence from setting an arbitrarily low floor.
    """
    window = torch.hann_window(N_FFT, device=wave.device)
    stft = torch.stft(wave, N_FFT, HOP, window=window, return_complex=True)
    power = stft[..., :-1].abs() ** 2
    spec = torch.clamp(filters.to(wave.device) @ power, min=1e-10).log10()
    if causal:
        peak = spec.max(dim=0).values.cummax(dim=0).values.clamp_min(initial_max)
        spec = torch.maximum(spec, peak[None, :] - 8.0)
    else:
        spec = torch.maximum(spec, spec.max() - 8.0)
    return ((spec + 4.0) / 4.0).T.contiguous()
