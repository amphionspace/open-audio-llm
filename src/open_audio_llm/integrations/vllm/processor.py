"""vLLM processor helpers."""

from __future__ import annotations

import numpy as np


def prepare_qwen3_waveforms(info, hf_data, hf_kwargs):
    """Keep partial Mel hops and mask the extra padding needed by short STFT inputs."""
    audios = hf_data.get("audio")
    if not audios:
        return hf_data, hf_kwargs
    shortest = min(map(len, audios))
    if not shortest:
        raise ValueError("Cannot extract features from empty audio")
    extractor = info.get_feature_extractor()
    hop = extractor.hop_length
    if any(len(clip) % hop for clip in audios):
        aligned = [np.pad(clip, (0, -len(clip) % hop)) if len(clip) % hop else clip for clip in audios]
        hf_data = dict(hf_data, audio=aligned)
    if shortest <= extractor.n_fft // 2:
        minimum = (extractor.n_fft // 2 // hop + 1) * hop
        options = dict(hf_kwargs.get("audio_kwargs", {}), padding="max_length", max_length=minimum)
        hf_kwargs = dict(hf_kwargs, audio_kwargs=options)
    return hf_data, hf_kwargs


def estimate_audio_tokens(audio_tower, feature_lengths, connector_downsample: int = 1):
    tower_lengths = audio_tower.get_output_lengths(feature_lengths)
    return tower_lengths // max(int(connector_downsample), 1)
