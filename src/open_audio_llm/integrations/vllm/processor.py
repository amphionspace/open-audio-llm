"""vLLM processor helpers."""

from __future__ import annotations


def process_qwen3_waveforms(processor, hf_data, hf_kwargs, process):
    """Keep short STFT padding local to each clip, including on partial cache hits."""
    audios = hf_data.get("audio")
    if not audios:
        return process(hf_data, hf_kwargs)
    if not all(map(len, audios)):
        raise ValueError("Cannot extract features from empty audio")
    extractor = processor.info.get_feature_extractor()
    hop = extractor.hop_length
    minimum = (extractor.n_fft // 2 // hop + 1) * hop
    min_length = getattr(extractor, "min_length", 0)
    options = hf_kwargs.get("audio_kwargs", {})
    padding = options.get("padding", True)
    frame_limit = None
    if options.get("truncation"):
        limit = options.get("max_length") or extractor.n_samples
        audios = [clip[:limit] if len(clip) > limit else clip for clip in audios]
        aligned_limit = limit + (-limit % hop)
        if aligned_limit < minimum <= min_length:
            frame_limit = aligned_limit // hop
            aligned_limit = minimum
        if aligned_limit != limit:
            hf_kwargs = dict(hf_kwargs, audio_kwargs=dict(options, max_length=aligned_limit))

    def clip_kwargs(clip):
        """Let the extractor mask hop and STFT padding before waveform normalization."""
        aligned = len(clip) + (-len(clip) % hop)
        if max(aligned, min_length) <= extractor.n_fft // 2:
            width = minimum
        elif aligned < min_length and min_length % hop and padding in (True, "longest"):
            audio_kwargs = {"pad_to_multiple_of": hop, **hf_kwargs.get("audio_kwargs", {})}
            return dict(hf_kwargs, audio_kwargs=audio_kwargs)
        elif padding in (True, "longest") and min_length <= aligned < extractor.n_samples:
            tail = extractor.n_fft + (-extractor.n_fft % hop)
            width = min(aligned + tail, extractor.n_samples)
        elif aligned != len(clip) and aligned >= min_length:
            width = aligned
            if padding == "max_length":
                width = max(width, options.get("max_length") or extractor.n_samples)
        else:
            return hf_kwargs
        return dict(hf_kwargs, audio_kwargs=dict(options, padding="max_length", max_length=width))

    if len(audios) == 1 or frame_limit is not None:
        batch = process(dict(hf_data, audio=audios), clip_kwargs(audios[0]))
        if frame_limit is not None:
            for mask in batch["input_features_mask"]:
                mask[frame_limit:] = 0
        return batch

    from transformers.feature_extraction_utils import BatchFeature

    text = processor._get_hf_mm_text({"audio": 1})
    outputs = {"input_features": [], "input_features_mask": []}
    for clip in audios:
        batch = process(dict(hf_data, audio=[clip], text=text), clip_kwargs(clip))
        for name, values in outputs.items():
            values.append(batch[name][0])
    return BatchFeature(outputs)


def estimate_audio_tokens(audio_tower, feature_lengths, connector_downsample: int = 1):
    tower_lengths = audio_tower.get_output_lengths(feature_lengths)
    return tower_lengths // max(int(connector_downsample), 1)
