"""TS-ASR waveforms: enroll 3s and mix are independent until the transformer.

Mel and conv run on each clip separately. A learned [SEP] is concatenated
only when packing tokens into the audio transformer.
`max_samples=0` means do not truncate. Qwen3-ASR still passes 480000 (30s).
"""
from __future__ import annotations

import base64
import io
import os
import warnings
from typing import Optional

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
ENROLL_SEC = 3.0
# v3: no waveform silence; keep the name so old call sites still import.
SILENCE_SEC = 0.0
# Whisper feature extractor on Qwen3-ASR-0.6B: n_samples = 480000 (30s).
MAX_SAMPLES = 480000
MAX_ENROLL_SECONDS = MAX_SAMPLES / SAMPLE_RATE
_ENV_ENROLL_SEC = "AMPHION_TSASR_ENROLL_SEC"
_ENV_NOPAD = "AMPHION_TSASR_ENROLL_NOPAD"


def configured_enroll_sec() -> float:
    """Eval-only override. Unset → 3s, same as training."""
    raw = os.environ.get(_ENV_ENROLL_SEC, "").strip()
    if not raw:
        return ENROLL_SEC
    return float(raw)


def enroll_nopad_enabled() -> bool:
    return os.environ.get(_ENV_NOPAD, "").strip().lower() in {"1", "true", "yes", "on"}


def mono_waveform(audio: np.ndarray) -> np.ndarray:
    """Downmix a single clip using the smaller axis for channels, as in vLLM."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        if not audio.size:
            return audio.reshape(-1)
        audio = audio.mean(axis=0 if audio.shape[0] <= audio.shape[1] else 1)
    if audio.ndim != 1:
        raise ValueError(f"Expected one audio clip, got shape {audio.shape}")
    return np.ascontiguousarray(audio)


def _read_mono(
    path: str,
    *,
    sr: int = SAMPLE_RATE,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> np.ndarray:
    info = sf.info(path)
    start = max(0, int(round(start_sec * info.samplerate)))
    stop = None
    if duration_sec is not None:
        stop = start + int(round(duration_sec * info.samplerate))
        stop = min(stop, info.frames)
    wav, file_sr = sf.read(path, start=start, stop=stop, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if file_sr != sr:
        import librosa

        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr).astype(np.float32)
    return wav


def _crop_or_pad(wav: np.ndarray, n: int) -> np.ndarray:
    if wav.shape[0] >= n:
        return wav[:n]
    return np.pad(wav, (0, n - wav.shape[0]))


def enroll_offset_sec(enroll_path: str, enroll_sec: float, rng: Optional[np.random.Generator]) -> float:
    if rng is None:
        return 0.0
    try:
        dur = float(sf.info(enroll_path).duration)
    except Exception:
        return 0.0
    slack = dur - enroll_sec
    if slack <= 0:
        return 0.0
    return float(rng.uniform(0.0, slack))


def enroll_n_samples(enroll_sec: float = ENROLL_SEC, sr: int = SAMPLE_RATE) -> int:
    return int(round(enroll_sec * sr))


def transport_split_samples(enroll_seconds: float, *, sr: int = SAMPLE_RATE, hop_length: int = 160) -> int:
    """Validate the TS-ASR request split before packing or extracting either clip."""
    if (isinstance(enroll_seconds, bool) or not isinstance(enroll_seconds, (int, float))
            or not 0 < enroll_seconds <= MAX_ENROLL_SECONDS):
        raise ValueError(f"enroll_seconds must be a number in (0, {MAX_ENROLL_SECONDS}]")
    hop_seconds = hop_length / sr
    hops = enroll_seconds / hop_seconds
    if round(hops) == 0 or abs(hops - round(hops)) > 1e-6:
        raise ValueError(f"enroll_seconds must be a positive multiple of {hop_seconds} s. Zero-pad to whole hops.")
    return round(hops) * hop_length


def enroll_mel_frames(
    hop_length: int = 160,
    *,
    enroll_sec: float = ENROLL_SEC,
    sr: int = SAMPLE_RATE,
    max_length: int = 3000,
) -> int:
    n_frames = enroll_n_samples(enroll_sec, sr) // int(hop_length)
    return min(n_frames, int(max_length))


def load_enroll_wav(
    enroll_path: str,
    *,
    enroll_sec: Optional[float] = None,
    sr: int = SAMPLE_RATE,
    enroll_start_sec: float = 0.0,
    full: bool = False,
) -> np.ndarray:
    """Read an enrollment file.

    ``full`` keeps every sample from ``enroll_start_sec`` onward. The 3s crop
    and zero pad remain for concat transport, which still splits at a fixed prefix.
    """
    if full:
        return _read_mono(enroll_path, sr=sr, start_sec=enroll_start_sec)
    if enroll_sec is None:
        enroll_sec = configured_enroll_sec()
    wav = _read_mono(
        enroll_path,
        sr=sr,
        start_sec=enroll_start_sec,
        duration_sec=enroll_sec,
    )
    if not len(wav):
        raise ValueError("TS-ASR cannot pad an empty enrollment")
    if enroll_nopad_enabled():
        return wav
    n_enroll = int(round(enroll_sec * sr))
    return _crop_or_pad(wav, n_enroll)


def load_mix_wav(
    mix_path: str,
    *,
    sr: int = SAMPLE_RATE,
    max_samples: int = MAX_SAMPLES,
) -> np.ndarray:
    mix = _read_mono(mix_path, sr=sr)
    if max_samples and mix.shape[0] > max_samples:
        warnings.warn(
            f"load_mix_wav truncated {mix.shape[0]} -> {max_samples} samples "
            f"({max_samples / sr:.1f}s cap)",
            stacklevel=2,
        )
        mix = mix[:max_samples]
    return mix


def split_enroll_mix_wav(
    wav: np.ndarray,
    *,
    enroll_sec: Optional[float] = None,
    sr: int = SAMPLE_RATE,
    hop_length: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a concat wav (enroll prefix + mix) back into two clips."""
    if enroll_sec is None:
        enroll_sec = configured_enroll_sec()
    n_enroll = transport_split_samples(enroll_sec, sr=sr, hop_length=hop_length)
    wav = mono_waveform(wav)
    if wav.shape[0] <= n_enroll:
        raise ValueError(f"TS-ASR needs mixture audio after {enroll_sec:g} seconds of enrollment")
    return wav[:n_enroll], wav[n_enroll:]


def concat_enroll_mix(
    enroll_path: str,
    mix_path: str,
    *,
    enroll_sec: Optional[float] = None,
    silence_sec: float = SILENCE_SEC,
    sr: int = SAMPLE_RATE,
    max_samples: int = 0,
    enroll_start_sec: float = 0.0,
) -> np.ndarray:
    """Eval/HTTP transport only. Training extracts Mel from each clip separately."""
    if enroll_sec is None:
        enroll_sec = configured_enroll_sec()
    split = transport_split_samples(enroll_sec, sr=sr)
    n_sil = max(0, int(round(silence_sec * sr)))
    if max_samples and max_samples <= split + n_sil:
        raise ValueError("max_samples must leave room for mixture audio after enrollment and silence")
    enroll = load_enroll_wav(
        enroll_path,
        enroll_sec=enroll_sec,
        sr=sr,
        enroll_start_sec=enroll_start_sec,
    )
    if len(enroll) != split:
        raise ValueError("TS-ASR enrollment length does not match enroll_sec with padding disabled")
    mix = load_mix_wav(mix_path, sr=sr, max_samples=0)
    if not len(mix):
        raise ValueError("TS-ASR cannot pack an empty mixture")
    parts = [enroll]
    if n_sil > 0:
        parts.append(np.zeros(n_sil, dtype=np.float32))
    parts.append(mix)
    wav = np.concatenate(parts, axis=0)
    if max_samples and wav.shape[0] > max_samples:
        warnings.warn(
            f"concat_enroll_mix truncated {wav.shape[0]} -> {max_samples} samples "
            f"({max_samples / sr:.1f}s cap)",
            stacklevel=2,
        )
        wav = wav[:max_samples]
    return wav


def random_enroll_enabled() -> bool:
    return os.environ.get("COT_TSASR_ENROLL_RANDOM", "0").strip() not in ("", "0", "false", "False")


def pack_ts_transport_b64(enroll_b64: str, mix_b64: str, *, enroll_seconds: float = ENROLL_SEC) -> str:
    """Pack the enrollment immediately before the mixture at the requested split.

    The TS-ASR vLLM service accepts one audio per request, so callers send this
    waveform together with ``ts_prompt.TS_SYSTEM`` and the same ``mm_processor_kwargs.enroll_seconds``.
    """
    split = transport_split_samples(enroll_seconds)
    enroll, enroll_sr = sf.read(io.BytesIO(base64.b64decode(enroll_b64)), dtype="float32", always_2d=True)
    mix, mix_sr = sf.read(io.BytesIO(base64.b64decode(mix_b64)), dtype="float32", always_2d=True)
    if int(enroll_sr) != SAMPLE_RATE or int(mix_sr) != SAMPLE_RATE:
        raise ValueError("TS-ASR request audio must already be 16 kHz")
    if not len(enroll) or not len(mix):
        raise ValueError("TS-ASR requires non-empty enrollment and mixture audio")
    enroll = _crop_or_pad(enroll.mean(axis=1), split)
    mix = mix.mean(axis=1)
    buf = io.BytesIO()
    sf.write(buf, np.concatenate([enroll, mix]), SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("utf-8")
