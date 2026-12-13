"""vLLM processor helpers."""

from __future__ import annotations

import numpy as np


def process_qwen3_waveforms(processor, hf_data, hf_kwargs, process):
    """Keep short STFT padding local to each clip, including on partial cache hits."""
    audios = hf_data.get("audio")
    if not audios:
        return process(hf_data, hf_kwargs)
    if not all(map(len, audios)):
        raise ValueError("Cannot extract features from empty audio")
    extractor = processor.info.get_feature_extractor()
    hop = extractor.hop_length
    aligned = [np.pad(clip, (0, -len(clip) % hop)) if len(clip) % hop else clip for clip in audios]
    shortest = max(min(map(len, aligned)), getattr(extractor, "min_length", 0))
    if shortest > extractor.n_fft // 2:
        return process(dict(hf_data, audio=aligned), hf_kwargs)

    minimum = (extractor.n_fft // 2 // hop + 1) * hop
    options = dict(hf_kwargs.get("audio_kwargs", {}), padding="max_length", max_length=minimum)
    short_kwargs = dict(hf_kwargs, audio_kwargs=options)
    if len(aligned) == 1:
        return process(dict(hf_data, audio=aligned), short_kwargs)

    from transformers.feature_extraction_utils import BatchFeature

    text = processor._get_hf_mm_text({"audio": 1})
    outputs = {"input_features": [], "input_features_mask": []}
    for clip in aligned:
        kwargs = short_kwargs if len(clip) <= extractor.n_fft // 2 else hf_kwargs
        batch = process(dict(hf_data, audio=[clip], text=text), kwargs)
        for name, values in outputs.items():
            values.append(batch[name][0])
    return BatchFeature(outputs)


def estimate_audio_tokens(audio_tower, feature_lengths, connector_downsample: int = 1):
    tower_lengths = audio_tower.get_output_lengths(feature_lengths)
    return tower_lengths // max(int(connector_downsample), 1)
