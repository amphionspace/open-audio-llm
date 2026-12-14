"""Catalog-backed training samples: load and augment audio only when sampled."""

from __future__ import annotations

import logging
import random
import re
import time
import hashlib
from bisect import bisect_right
from dataclasses import asdict, replace
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import numpy as np
import yaml
from audio_data_contract import (
    AudioRecord,
    AudioRef,
    AudioSlot,
    load_records,
    record_source_keys,
    resolve_split,
    source_key_specs,
)

from .augment import (
    AugmentConfig, augment_waveform, direct_to_reverberant_db, for_slot, limit_peak, speed_ratio,
)
from .catalog_resolver import LhotseCatalogAudioResolver
from .holdouts import config_holdouts, require_holdouts
from .interference_pool import PoolClip, pool_clips
from .lance_source import SAMPLES_ROLE, lance_records, open_lance_release, read_lance_audio
from .lookalike import LookalikeTable, item_key, lookalike_loader
from .meeting_online import (
    OnlineMeetingConfig,
    group_rooms,
    load_material,
    meeting_target,
    plan_meeting,
    read_material_rows,
    render_meeting,
)
from .online_dataset import TASK_TEMPLATES, OnlineAudioDataset
from .m4a_backend import install_m4a_backend
from .records import ResolvedAudioRecord
from .sot import TIMESTAMP_FORMAT, scale_timestamps, with_sot_timestamps
from .sot_alignment import AlignmentIndex
from .target_sot import EnrollmentConfig, TARGET_FORMAT, eligible_candidates
from .think import ThinkConfig, ThinkTable
from .ts_online import (
    ACTIVITY_FRAME_SECONDS,
    OnlineMixConfig,
    activity_codes,
    build_mixture,
    build_scene,
    contaminate_enrollment,
    crop_enrollment,
    degrade_enrollment,
    degrade_mixture,
    nonspeech_window,
    point_at_speaker,
    set_level,
    slot_level,
)


def in_ts_partition(record, selection):
    """Keep all targets and 2/3-speaker derivatives of a seed utterance together."""
    if record.task != "ts_asr":
        raise ValueError("TS holdout applies only to ts_asr records")
    source_id = record.metadata["source_record_id"]
    mixture_id = source_id.split("|")[-2]
    dataset_id = record.audio_slots[-1].ref.dataset_id
    if dataset_id == "aishellmix":
        family = "_".join(mixture_id.split("_")[:2])
    elif dataset_id == "librimix":
        family = mixture_id.split("_")[0]
    else:
        raise ValueError(f"Unknown TS mixture family format: {dataset_id}")
    modulus = selection["modulus"]
    part = selection["part"]
    if type(modulus) is not int or modulus < 2 or part not in {"train", "dev"}:
        raise ValueError("TS holdout requires modulus >= 2 and part train/dev")
    key = f"{selection['seed']}:{dataset_id}:{family}".encode()
    held_out = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % modulus == 0
    return held_out if part == "dev" else not held_out


def read_data_config(path):
    path = Path(path).expanduser().resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("data config must be a YAML mapping")
    for field in ("catalog", "roots", "metadata_cache"):
        value = config.get(field)
        if not value:
            if field == "metadata_cache":
                continue
            raise ValueError(f"Set {field!r} in {path}")
        selected = Path(value).expanduser()
        config[field] = str(
            selected if selected.is_absolute() else path.parent / selected
        )
    holdouts = config.get("holdouts")
    if holdouts is not None:
        if not isinstance(holdouts, dict) or not holdouts or set(holdouts) - {"catalog", "roots"}:
            raise ValueError("holdouts takes a catalog and/or roots path")
        for key, value in holdouts.items():
            selected = Path(value).expanduser()
            holdouts[key] = str(selected if selected.is_absolute() else path.parent / selected)
    think = config.get("think")
    if think is not None:
        if not isinstance(think, dict) or not isinstance(think.get("files"), list):
            raise ValueError("think takes files (a list of think.jsonl.gz paths) and probabilities")
        for index, value in enumerate(think["files"]):
            selected = Path(value).expanduser()
            think["files"][index] = str(selected if selected.is_absolute() else path.parent / selected)
    for source in config.get("train", []) + config.get("validation", []) + config.get('evaluation', []):
        for key in ("sot_alignment_index", "exclude_records", "include_records"):
            if source.get(key):
                selected = Path(source[key]).expanduser()
                source[key] = str(selected if selected.is_absolute() else path.parent / selected)
    for source in (config.get("noise_sources", []) + config.get("rir_sources", [])
                   + config.get("interference_sources", [])):
        for key in ("exclude_media", "lookalike_table"):
            if source.get(key):
                selected = Path(source[key]).expanduser()
                source[key] = str(selected if selected.is_absolute() else path.parent / selected)
    if not config.get("train"):
        raise ValueError("data config requires at least one train source")
    return config


def to_mono(audio, source_rate, sampling_rate):
    """Downmix channels-first audio and resample it to the training rate."""
    from scipy.signal import resample_poly

    audio = np.asarray(audio, dtype=np.float32).mean(axis=0)
    if source_rate != sampling_rate:
        ratio = Fraction(sampling_rate, source_rate)
        audio = resample_poly(audio, ratio.numerator, ratio.denominator)
    return np.asarray(audio, dtype=np.float32)


# 并发解码大 m4a 时 ffmpeg 偶发读超时（ACP 003 在 717 步因此退出）；同一文件重读即可成功。
AUDIO_LOAD_ATTEMPTS = 3
AUDIO_LOAD_RETRY_WAIT_S = 2.0


def transcoded_flac(cut, sampling_rate):
    """Read the 16 kHz mono FLAC transcoded next to a cut's m4a, or None to decode the m4a.

    emilia2-flac16k-v1 (amphiondata ``emilia2-extracted-flac16k-20261012``) writes
    ``<stem>.flac`` beside dialogue and long m4a: the whole file decoded, soxr-resampled
    to 16 kHz and downmixed, in time with the m4a path. It needs no ffmpeg process. About
    1% of files were scaled down to fit PCM16 (gain >= 0.64). Audio indexes round
    durations to 10 ms, so a cut may end a few frames past the decoded audio; a shortfall
    within lhotse's duration mismatch tolerance is reflect-padded, as lhotse pads the m4a
    (most dialogue and long m4a are deleted). Missing or half-written files, larger
    shortfalls, channel views and transformed recordings keep the m4a.
    """
    recording = getattr(cut, "recording", None)
    if recording is None or recording.transforms or len(recording.sources) != 1:
        return None
    source = recording.sources[0]
    if source.type != "file" or not str(source.source).endswith(".m4a"):
        return None
    channels = cut.channel if isinstance(cut.channel, list) else [cut.channel]
    if sorted(channels) != sorted(recording.channel_ids):
        return None
    import math

    import soundfile as sf
    from lhotse.audio.utils import get_audio_duration_mismatch_tolerance

    start = round(cut.start * sampling_rate)
    frames = round(cut.duration * sampling_rate)
    allowed = math.ceil(get_audio_duration_mismatch_tolerance() * sampling_rate)
    try:
        with sf.SoundFile(str(source.source)[:-4] + ".flac") as flac:
            available = flac.frames - start
            if flac.samplerate != sampling_rate or flac.channels != 1 or available <= 0 or frames - available > allowed:
                return None
            flac.seek(start)
            audio = flac.read(frames, dtype="float32")
    except (OSError, RuntimeError):
        return None
    if len(audio) != min(frames, available):
        return None
    return np.pad(audio, (0, frames - len(audio)), mode="reflect")


def load_mono(cut, sampling_rate):
    from lhotse.audio.utils import AudioLoadingError

    audio = transcoded_flac(cut, sampling_rate)
    if audio is not None:
        return audio
    for attempt in range(1, AUDIO_LOAD_ATTEMPTS + 1):
        try:
            audio = cut.load_audio()
            break
        except AudioLoadingError:
            if attempt == AUDIO_LOAD_ATTEMPTS:
                raise
            time.sleep(AUDIO_LOAD_RETRY_WAIT_S * attempt)
    if audio is None or audio.size == 0:
        raise ValueError(f"cut {cut.id!r} contains no audio")
    return to_mono(audio, cut.sampling_rate, sampling_rate)


def _audio_seconds(value, sampling_rate):
    if isinstance(value, np.ndarray):
        return float(value.reshape(-1).shape[0]) / sampling_rate
    import soundfile as sf

    return float(sf.info(BytesIO(value)).duration)


class _IndexedRecords:
    """View of a catalog index restricted to a stable subset of rows."""

    def __init__(self, records, indices):
        self.records = records
        self.indices = np.asarray(indices, dtype=np.int64)
        durations = (
            np.asarray(records.durations, dtype=np.float64)
            if hasattr(records, "durations")
            else np.asarray([row.duration for row in records], dtype=np.float64)
        )
        self.durations = durations[self.indices]
        if hasattr(records, "slots"):
            self.slots = np.asarray(records.slots)[self.indices]
        if hasattr(records, "hotword_pool"):
            self.hotword_pool = records.hotword_pool
        if hasattr(records, "hotword_pools"):
            self.hotword_pools = records.hotword_pools

    def __len__(self):
        return int(self.indices.shape[0])

    def __getitem__(self, index):
        return self.records[int(self.indices[index])]


def _subset_counts(lengths, limit):
    total = sum(lengths)
    if limit >= total:
        return list(lengths)
    raw = [limit * length / total for length in lengths]
    counts = [int(value) for value in raw]
    leftover = limit - sum(counts)
    order = sorted(
        range(len(lengths)),
        key=lambda i: (raw[i] - counts[i], lengths[i]),
        reverse=True,
    )
    for index in order:
        if leftover <= 0:
            break
        room = lengths[index] - counts[index]
        take = min(room, leftover)
        counts[index] += take
        leftover -= take
    if leftover:
        raise RuntimeError("validation subset could not be allocated")
    return counts


def limit_validation_records(records, ranges, config):
    """Keep each validation source's share, and drop clips that cannot fit max_length.

    The full catalog eval is several times larger than a training step can score
    in a few minutes. ``validation_samples`` draws a fixed, seeded subset in
    index order inside each source so later epochs see the same rows.
    """
    limit = config.get("validation_samples")
    if limit is None:
        return records, ranges
    if type(limit) is not int or limit <= 0:
        raise ValueError("validation_samples must be a positive integer")
    max_duration = config.get("validation_max_duration", 150)
    if not isinstance(max_duration, (int, float)) or max_duration <= 0:
        raise ValueError("validation_max_duration must be a positive number")
    durations = (
        np.asarray(records.durations, dtype=np.float64)
        if hasattr(records, "durations")
        else np.asarray([row.duration for row in records], dtype=np.float64)
    )
    eligible = []
    for span in ranges:
        chosen = [
            index for index in span
            if durations[index] <= max_duration
        ]
        eligible.append(np.asarray(chosen, dtype=np.int64))
    lengths = [int(group.shape[0]) for group in eligible]
    if sum(lengths) == 0:
        raise ValueError("validation_max_duration removes every validation sample")
    counts = _subset_counts(lengths, limit)
    rng = np.random.default_rng(int(config.get("seed", 42)))
    parts = []
    new_ranges = []
    cursor = 0
    for group, count in zip(eligible, counts):
        if count <= 0:
            new_ranges.append(range(cursor, cursor))
            continue
        if count < group.shape[0]:
            group = np.sort(rng.choice(group, size=count, replace=False))
        parts.append(group)
        new_ranges.append(range(cursor, cursor + int(group.shape[0])))
        cursor += int(group.shape[0])
    if cursor == 0:
        raise ValueError("validation_samples produced an empty validation set")
    return _IndexedRecords(records, np.concatenate(parts)), new_ranges


def load_rir_item(item, sampling_rate):
    """Load one reverberation response, keeping the first channel only."""
    if isinstance(item, (str, Path)):
        import soundfile as sf

        audio, source_rate = sf.read(str(item), always_2d=True, dtype="float32")
        if audio.size == 0:
            raise ValueError(f"RIR {item} contains no audio")
        return to_mono(np.ascontiguousarray(audio[:, :1].T), source_rate, sampling_rate)
    audio = np.asarray(item.load_audio(), dtype=np.float32)
    if audio.size == 0:
        raise ValueError(f"RIR {getattr(item, 'id', item)!r} contains no audio")
    if audio.ndim == 1:
        audio = audio[None, :]
    return to_mono(audio[:1], item.sampling_rate, sampling_rate)


def source_weights(sources):
    """Positive source weights, or None when every source is equally likely."""
    import math

    if not sources or not any("weight" in source for source in sources):
        return None
    if not all("weight" in source for source in sources):
        raise ValueError("Specify weight for every augmentation source")
    weights = []
    for source in sources:
        weight = source["weight"]
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("augmentation source weight must be positive and finite")
        weights.append(float(weight))
    return weights


def choose_from_groups(rng, groups, weights=None):
    """Pick a source by weight, then a clip uniformly inside that source."""
    if not weights:
        index = rng.randrange(len(groups))
    else:
        mark = rng.random() * sum(weights)
        index = len(groups) - 1
        for candidate, weight in enumerate(weights):
            mark -= weight
            if mark <= 0:
                index = candidate
                break
    group = groups[index]
    return group[rng.randrange(len(group))]


def load_rir(cut, rng, sampling_rate, channel=None):
    """One microphone of a (possibly array) RIR; a channel mean is no real microphone."""
    audio = cut.load_audio()
    if audio is None or audio.size == 0:
        raise ValueError(f"cut {cut.id!r} contains no audio")
    if channel is None:
        channel = rng.randrange(audio.shape[0])
    return to_mono(audio[channel : channel + 1], cut.sampling_rate, sampling_rate)


class CatalogSwiftDataset(OnlineAudioDataset):
    """Read facts from memory or a shared index; decode audio on each __getitem__."""

    def __init__(self, config, *, training=True, encode=None, grpo=False, message_format="generic", collect_metrics=False, resources=True):
        self.collect_metrics = collect_metrics
        self.metadata_cache = config.get("metadata_cache")
        # "lance": read sources with a registered record index from it; others keep the JSONL cache.
        self.record_index = config.get("record_index", "jsonl")
        if self.record_index not in {"jsonl", "lance"}:
            raise ValueError("record_index must be jsonl or lance")
        self.resolver = LhotseCatalogAudioResolver(
            config["catalog"],
            config["roots"],
            index_cache=self.metadata_cache,
        )
        self.sampling_rate = int(config.get("sampling_rate", 16000))
        self.augmentation = AugmentConfig(**config.get("augmentation", {}))
        self.encode = encode
        self.grpo = grpo
        self.training = training
        self.message_format = message_format
        self._audio_cuts = {}
        self._sot_alignments = {}
        self._holdouts = None
        self.config = config
        # Online mixtures, and recorded windows with an annotation, carry frame-level speaker activity
        # for the auxiliary loss.
        self.activity_labels = bool(config.get("objective", {}).get("ts_activity_weight"))
        if self.activity_labels and self.augmentation.speed_prob:
            raise ValueError("objective.ts_activity_weight needs speed_prob 0: time warping moves the speakers")
        self._activity = None
        self._mix_info = {}
        # The clean target of target-present online mixtures, for the clean-teacher KL and feature loss
        # (integrations.ms_swift.retention).
        objective = config.get("objective", {})
        self.clean_teacher = bool(training and not grpo and (
            objective.get("clean_teacher_kl_weight") or objective.get("clean_teacher_feature_weight")))
        self._clean = None
        # The enrolled speech of the enrollment slot being built, followed through its augmentation (point_at_speaker).
        self._enrolled = None
        # Twin enrollments for the paired look-alike loss (integrations.ms_swift.paired_lookalike).
        self.paired_lookalike = config.get("objective", {}).get("paired_lookalike") if training and not grpo else None
        if self.paired_lookalike is not None:
            prob, top = self.paired_lookalike.get("prob"), self.paired_lookalike.get("top", 4)
            if not isinstance(prob, (int, float)) or not 0 < prob <= 1 or not isinstance(top, int) or top < 1:
                raise ValueError("objective.paired_lookalike needs prob in (0, 1] and top >= 1")
        self._twin = None
        # TTS clones of training targets' voices (often in the other language) used as enrollments with
        # tts_enrollments.prob: the model never sees an enrollment in another language than the mixture otherwise
        # (docs/experiments/2026-11-09-crosslingual-enrollment).
        self.tts_enrollments = self._load_tts_enrollments(config.get("tts_enrollments")) if training and not grpo else None
        self.source_ranges = []
        records = []
        sources = config["train" if training else "validation"]
        self.sources = sources
        explicit = any("weight" in s for s in sources)
        if explicit and any("samples" in s or "reps" in s for s in sources):
            raise ValueError("weight is mutually exclusive with samples/reps")
        if explicit and not all("weight" in s for s in sources):
            raise ValueError("Specify weight for every source")
        if not training and any(s.get("online_meeting") is not None for s in sources):
            raise ValueError("online_meeting windows are synthesized for training only")
        for source in sources:
            if source.get("online_meeting") is not None:
                if source.get("online_mix") is not None or source.get("enrollment") is not None \
                        or source.get("sot_timestamps"):
                    raise ValueError("online_meeting cannot be combined with online_mix, enrollment or sot_timestamps")
                if message_format != "qwen3_asr" or grpo:
                    raise ValueError("online_meeting needs Qwen3-ASR SFT (timestamped SOT)")
                OnlineMeetingConfig(**source["online_meeting"])
            if source.get("online_mix") is not None:
                if source.get("enrollment") is not None:
                    raise ValueError("online_mix and enrollment cannot be combined")
                OnlineMixConfig(**source["online_mix"])
            if source.get("enrollment") is not None:
                EnrollmentConfig(**source["enrollment"])
                if message_format != "qwen3_asr" or grpo:
                    raise ValueError("Conditional SOT requires Qwen3-ASR SFT")
            if type(source.get("sot_timestamps", False)) is not bool:
                raise ValueError("sot_timestamps must be a boolean")
            if source.get("sot_timestamps"):
                if message_format != "qwen3_asr":
                    raise ValueError("Timestamped SOT requires message_format=qwen3_asr")
                path = source.get("sot_alignment_index")
                if not path or not Path(path).is_file():
                    raise ValueError("sot_timestamps requires an existing sot_alignment_index")
                if path not in self._sot_alignments:
                    self._sot_alignments[path] = AlignmentIndex(path, source.get("sot_alignment_sha256"))
                if source.get("sot_alignment_sha256") and self._sot_alignments[path].sha256 != source["sot_alignment_sha256"]:
                    raise ValueError("Conflicting checksums for sot_alignment_index")
            excluded = source.get("exclude_speakers", [])
            if not isinstance(excluded, list) or not all(isinstance(item, str) for item in excluded):
                raise ValueError("exclude_speakers must be a list of speaker IDs")
            if type(source.get("require_clean_pass", False)) is not bool:
                raise ValueError("require_clean_pass must be a boolean")
            for key in ("exclude_records", "include_records"):
                if source.get(key) is not None and not Path(source[key]).is_file():
                    raise ValueError(f"{key} must name an existing file of record IDs")
            for key in ("samples", "reps", "max_samples"):
                value = source.get(key)
                if value is not None and (type(value) is not int or value <= 0):
                    raise ValueError(f"{key} must be a positive integer")
            if "samples" in source and "max_samples" in source:
                raise ValueError("Use samples instead of max_samples, not both")
            if source.get("shard_rotation") and "samples" not in source:
                raise ValueError("shard_rotation requires samples")
            if "weight" in source:
                import math

                if not math.isfinite(source["weight"]) or source["weight"] <= 0:
                    raise ValueError("weight must be positive and finite")
            if not self.metadata_cache:
                start = len(records)
                records.extend(self._source_records(source))
                if len(records) == start:
                    raise ValueError(f"Empty source: {source}")
                self.source_ranges.append(range(start, len(records)))
        if self.metadata_cache:
            from .catalog_cache import CatalogRecordIndex

            records = CatalogRecordIndex(self, self.metadata_cache)
            self.source_ranges = [range(start, end) for start, end in zip([0, *records.ends[:-1]], records.ends)]
        if not records:
            raise ValueError(
                "Catalog selection contains no training/validation samples"
            )
        if not training:
            records, self.source_ranges = limit_validation_records(
                records, self.source_ranges, config
            )
        self._source_starts = [r.start for r in self.source_ranges]
        # Spelling-explanation think text, SFT only: validation and GRPO keep the plain answer.
        self.think = None
        if training and config.get("think") is not None:
            if message_format != "qwen3_asr" or grpo:
                raise ValueError("think needs Qwen3-ASR SFT")
            self._source_keys = [self.resolver.catalog.get(s["dataset_id"], s["version"]).key for s in sources]
            self.think = ThinkTable(ThinkConfig(**{**config["think"], "files": tuple(config["think"]["files"])}),
                                    set(self._source_keys))
        # Building the index needs no augmentation files; scanning them for each of the
        # ~80 sources took most of a preflight, so index preparation passes resources=False.
        augmenting = training and resources
        noise_sources = config.get("noise_sources", [])
        self.noise_groups = self._resource_groups(noise_sources) if augmenting else []
        self.noise_weights = source_weights(noise_sources) if augmenting else None
        self.rir_groups = (
            self._resource_groups(config.get("rir_sources", [])) if augmenting else []
        )
        # Speech-free noise and music for empty-transcript windows and noise floors. Unlike
        # noise_sources it must never contain talkers; without it the noise sources are used.
        nonspeech_sources = config.get("nonspeech_sources", [])
        self.nonspeech_groups = self._resource_groups(nonspeech_sources) if augmenting and nonspeech_sources else []
        self.nonspeech_weights = source_weights(nonspeech_sources) if self.nonspeech_groups else None
        # Recorded noise floors are quiet and may hold distant talkers (WHAM), which an
        # empty-output window must not; without floor_sources they use the nonspeech sources.
        floor_sources = config.get("floor_sources", [])
        self.floor_groups = self._resource_groups(floor_sources) if augmenting and floor_sources else []
        self.floor_weights = source_weights(floor_sources) if self.floor_groups else None
        # Other speakers for online target-speaker mixing, grouped by language.
        self.interference = {}
        self.lookalike = {}
        if augmenting:
            for language in sorted({s["language"] for s in config.get("interference_sources", [])}):
                sources = [s for s in config["interference_sources"] if s["language"] == language]
                groups = self._resource_groups(sources, clips=True)
                self.interference[language] = (groups, source_weights(sources))
                # Look-alike tables are keyed by enrollment clip and name clips of their own source.
                self.lookalike[language] = [
                    (LookalikeTable(source["lookalike_table"]), {item_key(item): item for item in group})
                    for source, group in zip(sources, groups) if source.get("lookalike_table")]
        self.far_rir_groups = []
        online_far = any(
            OnlineMixConfig(**s["online_mix"]).speaker_rir_prob * OnlineMixConfig(**s["online_mix"]).speaker_far_rir_prob
            for s in self._online_mix_sources(config)
        )
        if augmenting and (self.augmentation.far_rir_prob or online_far):
            from .far_rir import far_recordings

            self.far_rir_groups = [
                far_recordings(source["dataset_id"], group)
                for source, group in zip(config.get("rir_sources", []), self.rir_groups)
            ]
        if augmenting and self.augmentation.noise_prob and not self.noise_groups:
            raise ValueError("noise_prob requires non-empty noise_sources")
        if augmenting and self.augmentation.rir_prob and not self.rir_groups:
            raise ValueError("rir_prob requires non-empty rir_sources")
        if augmenting and self.augmentation.far_rir_prob and not self.far_rir_groups:
            raise ValueError("far_rir_prob requires non-empty rir_sources")
        # (recording, channel) pairs; None draws a channel per use.
        rir_pairs = [[(item, None) for item in group] for group in self.rir_groups]
        if self.augmentation.rir_drr_db is not None and self.rir_groups:
            low, high = self.augmentation.rir_drr_db
            rir_pairs = [
                [
                    (item, channel)
                    for item in group
                    for channel, impulse in enumerate(np.atleast_2d(item.load_audio()))
                    if low <= direct_to_reverberant_db(impulse, item.sampling_rate) <= high
                ]
                for group in self.rir_groups
            ]
            rir_pairs = [group for group in rir_pairs if group]
            if not rir_pairs:
                raise ValueError(f"No RIR microphone has a DRR within {low}..{high} dB")
        self.rir_pair_groups = rir_pairs
        self.rir_choices = [choice for group in rir_pairs for choice in group]
        # Material, rooms and room noise of online meetings, loaded before the workers fork.
        self._meetings = {}
        if augmenting:
            for source in config.get("train", []):
                if source.get("online_meeting") is not None:
                    self._meeting_resources(OnlineMeetingConfig(**source["online_meeting"]))
        if grpo and self.augmentation.spec_aug_prob:
            raise ValueError(
                "GRPO supports waveform augmentation; SpecAugment is SFT-only"
            )
        super().__init__(
            records=records,
            training=training,
            message_format=message_format,
            seed=int(config.get("seed", 42)),
            **config.get("hotwords", {}),
        )

    @staticmethod
    def _online_mix_sources(config):
        return [s for s in config.get("train", []) if s.get("online_mix") is not None]

    def _resource_groups(self, sources, clips=False):
        from .far_rir import media_path

        groups = []
        for source in sources:
            spec = self.resolver.catalog.get(source["dataset_id"], source["version"])
            artifacts = spec.splits[source["split"]].artifacts
            if clips and "records" in artifacts and "recordings" not in artifacts:
                # Clips are spans of source files; whole-file recordings would lose the offsets.
                items = list(pool_clips(self.resolver, spec, source["split"]))
            else:
                items = list(self.resolver.iter_recordings(
                    source["dataset_id"], source["version"], source["split"]
                ))
            # Evaluation sets reuse some augmentation files. Match by audio path:
            # SLR28 simulated RIR IDs repeat across room sizes.
            if source.get("exclude_media"):
                listed = Path(source["exclude_media"])
                if not listed.is_file():
                    raise ValueError("exclude_media must name an existing file of audio paths")
                excluded = set(listed.read_text().split())
                items = [item for item in items if media_path(item) not in excluded]
            if not items:
                raise ValueError(f"empty augmentation source: {source['dataset_id']}")
            groups.append(items)
        return groups

    def _lance_release(self, dataset_id, version, split_name):
        """The pinned release (opened once per process); None for non-Lance splits."""
        spec = self.resolver.catalog.get(dataset_id, version)
        names = spec.splits[split_name].artifacts.get(SAMPLES_ROLE)
        if not names:
            return None
        return open_lance_release(
            self.resolver.catalog, self.resolver.roots, spec.dataset_id, spec.version, names[0]
        )

    def holdouts(self):
        """Source keys evaluation holds out (see ``holdouts``), loaded once."""
        if self._holdouts is None:
            self._holdouts = config_holdouts(self.config, self.resolver)
        return self._holdouts

    def _source_records(self, source):
        spec = self.resolver.catalog.get(source["dataset_id"], source["version"])
        split_name = source["split"]
        key_specs = source_key_specs(spec, split_name)
        held_out = (
            require_holdouts(self.holdouts(), self.config, f"{spec.key}:{split_name}").keys
            if key_specs else None
        )
        record_paths = resolve_split(
            self.resolver.catalog, spec.dataset_id, spec.version, split_name,
            "records", self.resolver.roots,
        )
        single_speaker = source.get("single_speaker_format", False)
        if type(single_speaker) is not bool:
            raise ValueError("single_speaker_format must be a boolean")
        lance = SAMPLES_ROLE in spec.splits[split_name].artifacts
        predicate = source.get("lance_filter")
        if predicate is not None and (not lance or not isinstance(predicate, str) or not predicate.strip()):
            raise ValueError("lance_filter must be a non-empty SQL string on a Lance source")
        if record_paths or lance:
            if single_speaker:
                raise ValueError(
                    "single_speaker_format requires Lhotse supervision speaker IDs "
                    "or preconverted speaker-attributed records"
                )
            if source.get("exclude_speakers"):
                raise ValueError("exclude_speakers requires Lhotse supervision speaker IDs")
            rows = (
                lance_records(self._lance_release(spec.dataset_id, spec.version, split_name), spec, split_name, predicate)
                if lance
                else (
                    ResolvedAudioRecord(record)
                    for path in record_paths
                    for record in load_records(path)
                )
            )
            if source.get("require_clean_pass"):
                # Portable records must attest the entire example, including
                # every audio slot; a dataset name or file-integrity check is insufficient.
                rows = (row for row in rows
                        if (row.record.metadata.get("clean") or {}).get("pass") is True)
        else:
            cuts = self.resolver.iter_cuts(spec.dataset_id, spec.version, split_name)
            rows = self._cut_records(cuts, source, spec)
        excluded_ids = set()
        if source.get("exclude_records"):
            excluded_ids = set(Path(source["exclude_records"]).read_text().split())
        # Only the listed records, e.g. a second source that samples a few records of a version more often.
        included_ids = set(Path(source["include_records"]).read_text().split()) if source.get("include_records") else None
        count = left_out = 0
        for row in rows:
            if row.record.id in excluded_ids or (included_ids is not None and row.record.id not in included_ids):
                continue
            if held_out is not None and record_source_keys(row.record, key_specs) & held_out:
                left_out += 1
                continue
            if source.get("ts_holdout") and not in_ts_partition(row.record, source["ts_holdout"]):
                continue
            # Portable TS records omit durations: read indexed metadata, not audio.
            if row.duration is None:
                slots = tuple(
                    replace(slot, ref=replace(
                        slot.ref, duration=self.resolver.get_duration(slot.ref),
                    )) if slot.ref.duration is None else slot
                    for slot in row.record.audio_slots
                )
                row = ResolvedAudioRecord(replace(row.record, audio_slots=slots))
            duration = row.duration
            if duration < source.get("min_duration", 0) or duration > source.get(
                "max_duration", float("inf")
            ):
                continue
            if row.record.task not in TASK_TEMPLATES:
                raise ValueError(f"Unsupported task template: {row.record.task}")
            if source.get("sot_timestamps"):
                row = replace(row, record=with_sot_timestamps(
                    row.record, self._sot_alignments[source["sot_alignment_index"]]))
            if source.get("nonspeech") is not None:
                if row.record.target.strip():
                    raise ValueError(f"{row.record.id}: nonspeech needs an empty-transcript record")
                row = replace(row, record=replace(row.record, metadata={
                    **row.record.metadata, "nonspeech": source["nonspeech"],
                }))
            if source.get("hotword_negative") is not None:
                if source["hotword_negative"] is not True:
                    raise ValueError("hotword_negative must be true when set")
                # A hotword prompt over audio without speech: render the empty-transcript plain-ASR record as
                # asr_hotwords, so its list holds distractors only and the answer stays "language None". Otherwise
                # every hotword-prompted example has speech (runs/ts-overlap-20261119 tasks/34 README, 12-04).
                if row.record.task != "asr" or row.record.target.strip():
                    raise ValueError(f"{row.record.id}: hotword_negative needs an empty-transcript ASR record")
                row = replace(row, record=replace(row.record, task="asr_hotwords"))
            if source.get("online_meeting") is not None:
                if row.record.task != "speaker_attributed_asr" or "meeting_template" not in row.record.metadata:
                    raise ValueError(f"{row.record.id}: online_meeting needs a speaker-attributed template window")
                row = replace(row, record=replace(row.record, metadata={
                    **row.record.metadata, "online_meeting": source["online_meeting"],
                    "sot_output_format": TIMESTAMP_FORMAT,
                }))
            if source.get("online_mix") is not None:
                # A scene may have no target speaker (similar voices only), so its transcript can be empty.
                if row.record.task != "ts_asr" or not (row.record.target.strip() or row.record.metadata.get("scene")):
                    raise ValueError(f"{row.record.id}: online_mix needs a present-target TS-ASR record")
                row = replace(row, record=replace(row.record, metadata={
                    **row.record.metadata, "online_mix": source["online_mix"],
                }))
            if source.get("enrollment") is not None:
                eligible_candidates(row.record, EnrollmentConfig(**source["enrollment"]))
                row = replace(row, record=replace(row.record, metadata={
                    **row.record.metadata, "enrollment_config": source["enrollment"],
                }))
            yield row
            count += 1
            limit = source.get("max_samples")
            if not source.get("shard_rotation"):
                limit = source.get("samples", limit)
            if limit is not None and count >= limit:
                break
        if left_out:
            logging.getLogger(__name__).warning(
                "%s:%s: left out %d records built from held-out evaluation recordings (%s)",
                spec.key, split_name, left_out, ", ".join(self.holdouts().sources),
            )

    def _cut_records(self, cuts, source, spec):
        excluded = set(source.get("exclude_speakers", []))
        single_speaker = source.get("single_speaker_format", False)
        if type(single_speaker) is not bool:
            raise ValueError("single_speaker_format must be a boolean")
        source_task = source.get("task", "asr")
        if single_speaker and source_task not in {"asr", "asr_hotwords"}:
            raise ValueError(
                "single_speaker_format is only valid for ordinary ASR sources"
            )
        if excluded:
            def exclude_heldout(cut):
                return cut.filter_supervisions(lambda supervision: supervision.speaker not in excluded)
            cuts = cuts.map(exclude_heldout)
        if source.get("require_clean_pass"):
            def clean_supervisions(cut):
                def eligible(supervision):
                    custom = {**(cut.custom or {}), **(supervision.custom or {})}
                    clean = custom.get("clean") or {}
                    return (clean.get("pass") is True and supervision.duration > 0
                            and supervision.start >= 0 and supervision.end <= cut.duration)
                return cut.filter_supervisions(eligible)

            # A cleaned WenetSpeech W label can extend past its recording. Filter
            # before trimming: Lhotse otherwise drops the label and asserts on an empty cut.
            cuts = cuts.map(clean_supervisions)
        for cut in cuts.trim_to_supervisions(keep_overlapping=False):
            supervision = cut.supervisions[0]
            custom = {**(cut.custom or {}), **(supervision.custom or {})}
            task = source_task if "task" in source else custom.get("task", "asr")
            target = supervision.text or ""
            metadata = {}
            if single_speaker:
                # Only sources with explicit speaker supervision may be promoted
                # to the unified diarization target format.
                if not supervision.speaker:
                    raise ValueError(
                        f"single_speaker_format requires speaker supervision: {supervision.id}"
                    )
                task = "speaker_attributed_asr"
                target = f"[S1] {target}" if target.strip() else ""
                metadata = {
                    "source_task": source_task,
                    "single_speaker_verified": True,
                    "source_speaker": str(supervision.speaker),
                }
            name = "mixture" if task in {"ts_asr", "speaker_attributed_asr"} else "primary"
            ref = AudioRef(
                spec.dataset_id,
                spec.version,
                source["split"],
                supervision.id,
                duration=cut.duration,
                purpose=name,
            )
            if not self.metadata_cache:
                self._audio_cuts[(ref.dataset_id, ref.version, ref.split, ref.cut_id)] = cut
            slots = []
            if custom.get("enrollment_cut_id"):
                slots.append(
                    AudioSlot(
                        "enrollment",
                        AudioRef(
                            custom.get("enrollment_dataset_id", spec.dataset_id),
                            custom.get("enrollment_dataset_version", spec.version),
                            custom.get("enrollment_split", source["split"]),
                            custom["enrollment_cut_id"],
                            purpose="enrollment",
                        ),
                    )
                )
            slots.append(AudioSlot(name, ref))
            if task == "ts_asr" and len(slots) != 2:
                raise ValueError(f"{supervision.id}: TS-ASR requires enrollment_cut_id")
            yield ResolvedAudioRecord(
                AudioRecord(
                    id=f"{spec.key}:{source['split']}:{supervision.id}",
                    task=task,
                    audio_slots=tuple(slots),
                    target=target,
                    language=supervision.language
                    or custom.get("language")
                    or spec.languages[0],
                    hotwords=tuple(custom.get("hotwords", [])),
                    labels=custom.get(
                        "labels",
                        {k: v for k, v in custom.items() if k.endswith("_label")},
                    ),
                    metadata=metadata,
                ),
                cuts={name: cut} if self.metadata_cache else None,
            )

    def _prepare_record(self, resolved, seed):
        """Draw the speed of a timestamped SOT sample and retime its target to match."""
        record = resolved.record
        # A synthesized meeting is rendered without waveform augmentation (its voices, room, levels and noise are
        # drawn anew each epoch), so a speed draw would retime its target against unstretched audio.
        if (not self.training or not self.augmentation.speed_prob
                or record.metadata.get("sot_output_format") != TIMESTAMP_FORMAT
                or record.metadata.get("online_mix") is not None
                or record.metadata.get("online_meeting") is not None):
            return resolved
        # Own stream: the waveform transforms keep the draws they had before.
        rng = random.Random(f"{seed}:speed")
        if rng.random() >= self.augmentation.speed_prob:
            return resolved
        factor = rng.choice(self.augmentation.speed_factors)
        if factor == 1:
            return resolved
        return replace(resolved, record=replace(
            record, target=scale_timestamps(record.target, float(speed_ratio(factor))),
            metadata={**record.metadata, "speed_factor": factor}))

    def record_augmentation(self, augmentation, record, dataset_id, slot_name):
        """The waveform augmentation one slot of a record gets (also reported by the data preflight)."""
        factor = record.metadata.get("speed_factor")
        if factor is not None:
            # _prepare_record drew this speed and retimed the target for it.
            augmentation = replace(augmentation, speed_prob=1.0, speed_factors=(factor,))
        elif record.metadata.get("sot_output_format") in {TIMESTAMP_FORMAT, TARGET_FORMAT}:
            # Without a retimed target, time warping would invalidate the aligned times; RIRs
            # start at the direct path, so reverberation keeps them.
            augmentation = replace(augmentation, speed_prob=0.0)
        augmentation = for_slot(augmentation, slot_name)
        if record.metadata.get("online_mix") or record.metadata.get("nonspeech"):
            # These slots draw their own level after augmentation.
            augmentation = replace(augmentation, level_prob=0.0)
        if dataset_id in augmentation.noise_exclude_datasets:
            augmentation = replace(augmentation, noise_prob=0.0)
        elif record.task != "ts_asr" and not record.metadata.get("online_mix") and not (record.target or "").strip():
            # tasks/43 (open-audio-llm #379): an empty plain-ASR answer must stay empty; added noise may hold
            # intelligible talkers (docs/guides/empty-audio.md). A target-speaker answer stays empty whoever talks.
            augmentation = replace(augmentation, noise_prob=0.0)
        return augmentation

    def _think(self, record_idx, record, seed):
        if self.think is None:
            return None
        source = bisect_right(self._source_starts, record_idx) - 1
        return self.think.choose(self._source_keys[source], record, seed)

    def _resolve_audio(self, resolved, rng):
        import soundfile as sf

        result = {}
        plan = resolved.record.metadata.get("meeting_plan") if self.training else None
        for slot in resolved.record.audio_slots:
            ref = slot.ref
            if plan is not None:
                # A synthesized meeting has no stored audio; it brings its own room, levels and noise.
                started = time.perf_counter()
                audio = self._render_meeting(resolved.record, plan, rng)
                if self.collect_metrics:
                    self._sample_metrics["wave_augment_s"] += time.perf_counter() - started
                    self._sample_metrics["audio_seconds"] += len(audio) / self.sampling_rate
                buffer = BytesIO()
                sf.write(buffer, audio, self.sampling_rate, format="WAV", subtype="FLOAT")
                result[slot.name] = buffer.getvalue()
                continue
            release = self._lance_release(ref.dataset_id, ref.version, ref.split)
            if release is None:
                cut = (resolved.cuts or {}).get(slot.name) or self._audio_cuts.get(
                    (ref.dataset_id, ref.version, ref.split, ref.cut_id)
                )
                if cut is None:
                    cut = self.resolver.get_cut(ref)
                elif ref.start is not None or ref.duration is not None:
                    cut = cut.truncate(offset=ref.start or 0.0, duration=ref.duration)
                if ref.channel is not None:
                    # A channel-view record reads one original microphone instead of the mean.
                    cut = cut.with_channels(list(ref.channel) if isinstance(ref.channel, tuple) else ref.channel)
            started = time.perf_counter()
            if release is None:
                audio = load_mono(cut, self.sampling_rate)
            else:
                audio = to_mono(*read_lance_audio(release, ref.cut_id), self.sampling_rate)
            if self.collect_metrics:
                self._sample_metrics["decode_s"] += time.perf_counter() - started
            started = time.perf_counter()
            online = self.training and resolved.record.metadata.get("online_mix")
            if online:
                audio, augmentation = self._online_slot(resolved.record, slot.name, audio, rng)
            if self.training:
                augmentation = self.record_augmentation(
                    augmentation if online else self.augmentation, resolved.record, resolved.dataset_id, slot.name)
                metadata = resolved.record.metadata
                if (not online and slot.name == "mixture" and self.activity_labels
                        and "window_utts" in metadata and "target_speaker" in metadata):
                    # Noise and direct-path reverberation keep the window's timeline.
                    self._window_activity(resolved.record, len(audio), 0)
                augmented = augment_waveform(
                    audio,
                    self.sampling_rate,
                    rng,
                    augmentation,
                    noise_loader=lambda r, sr: load_mono(
                        choose_from_groups(r, self.noise_groups, self.noise_weights), sr
                    ),
                    rir_loader=self._rir_loader(),
                    # An online enrollment's speech was followed through its mixing; any other is its own speech.
                    reference=(self._enrolled if online else audio) if slot.name == "enrollment" else None,
                )
                if slot.name == "enrollment":
                    # Noise and reverberation of the slot are judged with the rest of what was added.
                    audio = point_at_speaker(*augmented, self.sampling_rate)
                    self._enrolled = None
                else:
                    audio = augmented
            if online:
                unleveled = audio
                audio = set_level(rng, audio, slot_level(
                    OnlineMixConfig(**online), resolved.record.metadata.get("online_nonspeech"), slot.name))
                if slot.name == "enrollment" and self.paired_lookalike is not None:
                    self._twin = self._twin_enrollment(resolved.record, audio, augmentation, rng)
                if slot.name != "enrollment" and self._activity is not None:
                    # Only noise and level changes follow the mix, so the labels must still fit.
                    hop = round(ACTIVITY_FRAME_SECONDS * self.sampling_rate)
                    if len(self._activity) != -(-len(audio) // hop):
                        raise ValueError(f"{resolved.record.id}: activity labels do not match the mixture")
            elif resolved.record.metadata.get("nonspeech"):
                audio = set_level(rng, audio, tuple(resolved.record.metadata["nonspeech"]["level_dbfs"]))
            if self.collect_metrics:
                self._sample_metrics["wave_augment_s"] += time.perf_counter() - started
                self._sample_metrics["audio_seconds"] += len(audio) / self.sampling_rate
            # Training still hands ms-swift FLOAT WAV bytes. Validation keeps
            # the waveform: the template reads it directly, so eval does not
            # encode a WAV and decode it again inside the dataloader worker.
            if self.training:
                # FLOAT WAV would keep samples past full scale, which PCM16 input never has.
                audio = limit_peak(audio)
                if online and slot.name != "enrollment" and self._clean is not None:
                    self._clean = self._level_like_mixture(resolved.record, self._clean, unleveled, audio)
                buffer = BytesIO()
                sf.write(buffer, audio, self.sampling_rate, format="WAV", subtype="FLOAT")
                result[slot.name] = buffer.getvalue()
            else:
                result[slot.name] = np.ascontiguousarray(audio, dtype=np.float32)
        return result

    def _meeting_resources(self, config):
        """(material, rooms, noise loader) of an online-meeting config, loaded once per process."""
        import json

        key = json.dumps([config.material, list(config.rir_sources), list(config.noise_sources),
                          config.corpus_weights, config.max_overlap, config.teacher_material,
                          config.min_room_positions], sort_keys=True)
        if key in self._meetings:
            return self._meetings[key]
        material = config.material
        args = (self.resolver.catalog, material["dataset_id"], material["version"], material["split"])
        tracks = {}
        for path in resolve_split(*args, "audio_index", self.resolver.roots):
            for row in read_material_rows([path]):
                tracks[row["cut_id"]] = str(Path(self.resolver.roots[row["root_alias"]]) / row["relative_path"])
        voices = load_material(read_material_rows(resolve_split(*args, "meeting_material", self.resolver.roots)),
                               config, lambda row: tracks[f"{row['corpus']}/{row['meeting']}/{row['speaker']}"])
        rooms = []
        if config.dry_prob < 1:
            items = [item for group in self._resource_groups(list(config.rir_sources)) for item in group]
            rooms = group_rooms(items, lambda item: item.id, config.min_room_positions)
        groups, weights = self._resource_groups(list(config.noise_sources)), source_weights(list(config.noise_sources))
        noise = lambda r: load_mono(choose_from_groups(r, groups, weights), self.sampling_rate)  # noqa: E731
        self._meetings[key] = (voices, rooms, noise)
        return self._meetings[key]

    def _plan_meeting(self, record, rng):
        """Voice the record's template window: the transcript and the utterances to place."""
        config = OnlineMeetingConfig(**record.metadata["online_meeting"])
        material = self._meeting_resources(config)[0]
        length = record.slot("mixture").ref.duration
        corpus, placed = plan_meeting(rng, record.metadata["meeting_template"]["turns"], length, material, config)
        target, mapping = meeting_target(placed)
        plan = {"corpus": corpus, "utterances": [
            {"start": start, "duration": duration, "speaker": speaker, "track": voice.track,
             "offset": float(voice.offsets[index])}
            for start, duration, speaker, voice, index in placed]}
        return replace(record, target=target, metadata={
            **record.metadata, "meeting_plan": plan, "timestamp_speaker_map": mapping})

    def _render_meeting(self, record, plan, rng):
        import soundfile as sf

        config = OnlineMeetingConfig(**record.metadata["online_meeting"])
        _, rooms, noise = self._meeting_resources(config)
        rate = self.sampling_rate
        length = round(record.slot("mixture").ref.duration * rate)
        speakers = {}
        for utterance in plan["utterances"]:
            speakers.setdefault(utterance["speaker"], []).append(utterance)
        tracks, spans = [], []
        for utterances in speakers.values():
            track, own = np.zeros(length, dtype=np.float32), []
            pieces = sorted((round(u["offset"] * rate), round(u["duration"] * rate), round(u["start"] * rate))
                           for u in utterances)
            with sf.SoundFile(utterances[0]["track"]) as stream:
                if stream.samplerate != rate:
                    raise ValueError(f"meeting material must be {rate} Hz: {utterances[0]['track']}")
                # Consecutive utterances lie together in the track: read each run of them at once, never the
                # stretches between runs (a fallback pick can sit anywhere in a 30-minute speaker track).
                runs, clips = [], {}
                for offset, frames, begin in pieces:
                    if runs and offset - runs[-1][1] <= rate:
                        runs[-1][1] = max(runs[-1][1], offset + frames)
                    else:
                        runs.append([offset, offset + frames])
                for first, last in runs:
                    stream.seek(first)
                    clips[first] = stream.read(last - first, dtype="float32", always_2d=True)[:, 0]
            for offset, frames, begin in pieces:
                first = max(f for f in clips if f <= offset)
                clip = clips[first][offset - first:][:frames][: length - begin]
                track[begin : begin + len(clip)] = clip
                own.append((begin, begin + len(clip)))
            tracks.append(track)
            spans.append(own)
        return render_meeting(rng, tracks, spans, length, config, rooms=rooms,
                              load_rir=lambda item: load_rir_item(item, rate), noise_loader=noise,
                              sampling_rate=rate)

    def _speech_loader(self, language, enroll_id=None, lookalike_prob=0.0, trace=None):
        """Interferer loader; ``trace`` (a list) receives ``{"clip", "lookalike"}`` for every clip drawn."""
        if language not in self.interference:
            raise ValueError(f"online_mix needs interference_sources for language {language!r}")
        groups, weights = self.interference[language]

        def base(r, sr):
            item = choose_from_groups(r, groups, weights)
            if trace is not None:
                trace.append({"clip": item_key(item), "lookalike": False})
            return load_mono(item, sr)

        if not lookalike_prob:
            return base
        tables = self.lookalike.get(language)
        if not tables:
            raise ValueError(f"lookalike_prob needs a lookalike_table on a {language!r} interference source")
        for table, items in tables:
            loader = lookalike_loader(base, table, items, enroll_id, lookalike_prob, load_mono, trace)
            if loader is not base:
                return loader
        return base

    def _rir_loader(self):
        if not self.rir_groups:
            return None

        def load(r, sr, mode):
            if mode == "far" and self.far_rir_groups:
                return load_rir_item(choose_from_groups(r, self.far_rir_groups), sr)
            item, channel = choose_from_groups(r, self.rir_pair_groups)
            return load_rir(item, r, sr, channel)

        return load

    def _nonspeech_loader(self, floor=False):
        if floor and self.floor_groups:
            groups, weights = self.floor_groups, self.floor_weights
        else:
            groups, weights = ((self.nonspeech_groups, self.nonspeech_weights) if self.nonspeech_groups
                               else (self.noise_groups, self.noise_weights))

        def load(r, sr):
            if not groups:
                raise ValueError("online_mix nonspeech windows and noise floors need nonspeech_sources or noise_sources")
            return load_mono(choose_from_groups(r, groups, weights), sr)

        return load

    def _scene_mixture(self, record, scene, config, rng, info=None):
        """Place the utterances a scene record names; every one is a span of the scene pool's audio."""
        ref = record.slot("mixture").ref
        base = (ref.dataset_id, ref.version, ref.split)

        def clip(item):
            return load_mono(PoolClip(self.resolver, base, item["cut_id"], item.get("start"), item.get("duration")),
                             self.sampling_rate)

        gaps = {"target": scene["target_gap"], "others": [other["gap"] for other in scene["interferers"]]
                } if scene["mode"] == "full" else None
        return build_scene(
            rng, scene["mode"], [clip(t) for t in scene["targets"]],
            [[clip(u) for u in other["utts"]] for other in scene["interferers"]], config,
            rir_loader=self._rir_loader(), sampling_rate=self.sampling_rate, info=info, gaps=gaps)

    def _window_activity(self, record, length, lead, other_spans=()):
        """Labels of a recorded window from its annotation (``window_utts``), ``lead`` samples into the mix."""
        rate = self.sampling_rate
        spans = [(u["speaker"] == record.metadata["target_speaker"], lead + round(u["start"] * rate),
                  lead + round((u["start"] + u["duration"]) * rate)) for u in record.metadata["window_utts"]]
        self._set_activity(record, length, [(b, e) for own, b, e in spans if own],
                           list(other_spans) + [(b, e) for own, b, e in spans if not own])

    def _set_activity(self, record, length, target_spans, other_spans):
        if not self.activity_labels:
            return
        if not record.target.strip() and target_spans:
            raise ValueError(f"{record.id}: a target-absent mixture cannot have target speech")
        self._activity = activity_codes(length, target_spans, other_spans, self.sampling_rate)

    def _twin_enrollment(self, record, enrollment, augmentation, rng):
        """The enrollment of the nearest look-alike speaker, cut to ``enrollment``'s length and processed like it.

        Only target-present online mixtures get one, with ``objective.paired_lookalike.prob``. It draws from a
        copy of ``rng``, so the sample itself is the same with or without the twin.
        """
        meta = record.metadata
        if meta.get("online_absent") or meta.get("online_nonspeech") or meta.get("scene"):
            return None
        twin_rng = random.Random()
        twin_rng.setstate(rng.getstate())
        if twin_rng.random() >= self.paired_lookalike["prob"]:
            return None
        top = self.paired_lookalike.get("top", 4)
        enroll_id = record.slot("enrollment").ref.cut_id
        length, rate = len(enrollment), self.sampling_rate
        for table, items in self.lookalike.get(record.language, []):
            found = [items[p] for p in table.pool_ids[table.candidates(enroll_id)][:top] if p in items]
            twin_rng.shuffle(found)
            for item in found:
                audio = load_mono(item, rate)
                if len(audio) < length:
                    continue  # a shorter clip would need padding the real enrollment does not have
                start = twin_rng.randrange(len(audio) - length + 1)
                audio = audio[start:start + length]
                config = OnlineMixConfig(**meta["online_mix"])
                audio, speech = degrade_enrollment(twin_rng, audio, config, self._nonspeech_loader(floor=True), rate,
                                                   speech=audio)
                audio, speech = augment_waveform(
                    audio, rate, twin_rng, augmentation,
                    noise_loader=lambda r, sr: load_mono(choose_from_groups(r, self.noise_groups, self.noise_weights), sr),
                    rir_loader=self._rir_loader(), reference=speech)
                before = float(np.sqrt(np.mean(audio**2)))
                audio = set_level(twin_rng, audio, slot_level(config, None, "enrollment"))
                speech = speech * (float(np.sqrt(np.mean(audio**2))) / before) if before > 0 else speech
                # Cut both to the enrollment's length (speed perturbation) before judging what is left of the twin.
                audio, speech = (np.pad(x[:length], (0, max(0, length - len(x)))) for x in (audio, speech))
                if not np.any(speech):
                    continue  # nothing of the look-alike speaker would be left
                audio = point_at_speaker(audio, speech, rate)
                return np.ascontiguousarray(limit_peak(audio), dtype=np.float32)
        return None

    @staticmethod
    def _load_tts_enrollments(spec):
        """{speaker key ``<dataset_id>:<speaker>``: [clip path]} from a tts_training_enrollments.py list."""
        if not spec:
            return None
        import gzip
        import json

        prob = spec.get("prob")
        if not isinstance(prob, (int, float)) or not 0 < prob <= 1:
            raise ValueError("tts_enrollments needs prob in (0, 1]")
        path = Path(spec["list"])
        clips = {}
        with gzip.open(path, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                clips.setdefault(row["speaker"], []).append(str(path.parent / row["path"]))
        if not clips:
            raise ValueError(f"tts_enrollments list {path} is empty")
        return {"prob": float(prob), "clips": clips}

    def _tts_enrollment(self, record, audio, rng):
        """With tts_enrollments.prob, the enrollment becomes a TTS clone of the same speaker (any language).

        Target-present and target-absent records alike, so a synthetic enrollment says nothing about presence.
        Draws from a copy of ``rng``: the rest of the sample is the same with or without the swap.
        """
        source = record.metadata.get("source_record_id")
        if self.tts_enrollments is None or not source:
            return audio
        speaker = f"{record.slot('enrollment').ref.dataset_id}:{re.split(r'[_-]', source, maxsplit=1)[0]}"
        clips = self.tts_enrollments["clips"].get(speaker)
        if not clips:
            return audio
        own = random.Random()
        own.setstate(rng.getstate())
        if own.random() >= self.tts_enrollments["prob"]:
            return audio
        import soundfile as sf

        clip, rate = sf.read(clips[own.randrange(len(clips))], dtype="float32", always_2d=False)
        clip = clip.mean(axis=-1) if clip.ndim > 1 else clip
        if rate != self.sampling_rate:
            from math import gcd

            from scipy.signal import resample_poly

            g = gcd(self.sampling_rate, rate)
            clip = resample_poly(clip, self.sampling_rate // g, rate // g).astype(np.float32)
        return np.ascontiguousarray(clip, dtype=np.float32)

    @staticmethod
    def _level_like_mixture(record, clean, unleveled, mixture):
        """The clean target with the gain set_level and limit_peak gave the mixture (both only scale the clip)."""
        if len(clean) != len(mixture):
            raise ValueError(f"{record.id}: the clean target ({len(clean)} samples) does not match the mixture "
                             f"({len(mixture)})")
        power = float(np.dot(unleveled, unleveled))
        gain = float(np.dot(mixture, unleveled)) / power if power > 0 else 1.0
        return np.ascontiguousarray(limit_peak((clean * gain).astype(np.float32)), dtype=np.float32)

    def _online_slot(self, record, name, audio, rng):
        """Rebuild one slot of an online-mixed sample; return audio and the slot's augmentation."""
        config = OnlineMixConfig(**record.metadata["online_mix"])
        trace = []
        speech = self._speech_loader(record.language, trace=trace)
        noise, floor = self._nonspeech_loader(), self._nonspeech_loader(floor=True)
        rate = self.sampling_rate
        if name == "enrollment":
            audio = self._tts_enrollment(record, audio, rng)
            audio = crop_enrollment(rng, audio, config, self.sampling_rate)
            enrolled = audio  # the enrolled speech alone: whatever is added below must stay under it
            audio = contaminate_enrollment(rng, audio, config, speech, self.sampling_rate)
            audio, self._enrolled = degrade_enrollment(rng, audio, config, floor, self.sampling_rate, speech=enrolled)
            self._mix_info["enrollment"] = {"seconds": round(len(audio) / rate, 3),
                                            "contamination": [t["clip"] for t in trace]}
            return audio, self.augmentation
        absent = bool(record.metadata.get("online_absent"))
        if config.lookalike_prob:
            speech = self._speech_loader(record.language, record.slot("enrollment").ref.cut_id, config.lookalike_prob,
                                         trace=trace)
        # Speakers were reverberated one by one; only noise is left to add.
        augmentation = replace(self.augmentation, speed_prob=0.0, rir_prob=0.0, far_rir_prob=0.0)
        if record.metadata.get("online_nonspeech"):
            # Nobody talks and the transcript is empty: noise or music of its own length.
            audio = nonspeech_window(rng, config, noise, self.sampling_rate)
            self._set_activity(record, len(audio), [], [])
            self._mix_info["mixture"] = {"kind": "nonspeech", "seconds": round(len(audio) / rate, 3)}
            return audio, replace(augmentation, noise_prob=0.0)
        info = {}
        scene = record.metadata.get("scene")
        if scene:
            audio = self._scene_mixture(record, scene, config, rng, info)
            self._set_activity(record, len(audio), info["target_spans"], info["other_spans"])
            if self.clean_teacher:
                # Scene targets are pool utterances: the target track alone is clean speech.
                self._clean = info["clean"]
            self._mix_info["mixture"] = {"kind": f"scene-{scene['mode']}", "seconds": round(len(audio) / rate, 3),
                                         "overlap": round(info.get("overlap", 0.0), 3)}
            return degrade_mixture(rng, audio, config, floor, self.sampling_rate), augmentation
        audio, count = build_mixture(
            rng, audio, config, absent=absent, speech_loader=speech,
            rir_loader=self._rir_loader(), sampling_rate=self.sampling_rate, info=info,
        )
        self._mix_info["mixture"] = {
            "kind": "absent" if absent else "present", "seconds": round(len(audio) / rate, 3),
            "lead_s": round(info["lead"], 3), "trail_s": round(info["trail"], 3), "interferers": trace,
            "other_speech_s": round(sum(e - b for b, e in info["other_spans"]) / rate, 3)}
        if absent and count == 0:
            # Nobody talks: the window is the noise itself (digital silence never
            # occurs in use). SNR is undefined here; set_level picks the level.
            audio = nonspeech_window(rng, config, noise, self.sampling_rate, length=len(audio))
            augmentation = replace(augmentation, noise_prob=0.0)
            self._set_activity(record, len(audio), [], [])
        else:
            utterances = record.metadata.get("window_utts")
            if absent or "target_speaker" not in record.metadata:
                # One clean target utterance (the online_mix contract), or only the drawn interferers.
                self._set_activity(record, len(audio), info["target_spans"], info["other_spans"])
                if self.clean_teacher:
                    self._clean = info["clean"]
            elif utterances is not None:
                # A recorded window stands in for the target: only its annotation says who speaks when.
                self._window_activity(record, len(audio), round(info["lead"] * self.sampling_rate), info["other_spans"])
            # A recorded window without per-utterance times gets no labels.
            audio = degrade_mixture(rng, audio, config, floor, self.sampling_rate)
        return audio, augmentation

    def __getitem__(self, idx):
        started = time.perf_counter()
        cpu_started = time.process_time()
        # Per process: forkserver eval workers do not inherit the parent's lhotse backend.
        install_m4a_backend()
        if self.collect_metrics:
            self._sample_metrics = dict(decode_s=0.0, wave_augment_s=0.0, audio_seconds=0.0)
        self._activity = None
        # Filled by _online_slot for analysis (GRPO rollout logs); never reaches the model.
        self._mix_info = {}
        self._twin = None
        self._clean = None
        self._enrolled = None
        sample = super().__getitem__(idx)
        if self._twin is not None:
            from .qwen3_asr import MEL_HOP_SECONDS

            # Hop-padded like the enrollment (prepare_ts_clips), so both give the same Mel frames.
            hop = int(self.sampling_rate * MEL_HOP_SECONDS)
            sample["twin_enroll_wav"] = np.pad(self._twin, (0, -len(self._twin) % hop))
        if self._clean is not None:
            from .qwen3_asr import MEL_HOP_SECONDS

            # Hop-padded like the mixture (prepare_ts_clips), so both give the same Mel frames.
            hop = int(self.sampling_rate * MEL_HOP_SECONDS)
            sample["clean_mix_wav"] = np.pad(self._clean, (0, -len(self._clean) % hop))
        if self._activity is not None:
            # Read by the template, which turns it into per-Mel-frame labels of the mixture.
            sample["ts_activity"] = self._activity
        if sample.get("mix_wav") is not None:
            sample["duration"] = (
                _audio_seconds(sample["audios"][0], self.sampling_rate)
                + _audio_seconds(sample["mix_wav"], self.sampling_rate)
            )
        else:
            sample["duration"] = _audio_seconds(sample["audios"][-1], self.sampling_rate)
        if self.collect_metrics and self.message_format == "qwen3_asr" and sample["task"] == "ts_asr":
            self._sample_metrics["audio_seconds"] = sample["duration"]
        if self.grpo:
            sample["messages"] = [
                m for m in sample["messages"] if m["role"] != "assistant"
            ]
            sample["online_mix_info"] = dict(self._mix_info)
        elif self.training and self.augmentation.spec_aug_prob:
            sample["audio_augmentation"] = {
                "seed": f"{self.seed}:{idx if isinstance(idx, tuple) else (self.epoch, idx)}:features",
                "config": asdict(self.augmentation),
            }
        encode_started = time.perf_counter()
        result = self.encode(sample) if self.encode is not None else sample
        if self.config.get("objective", {}).get("sample_mean"):
            # Metadata is consumed by the training loss, never model.forward.
            if sample["task"] == "asr":
                # replay_kl: false keeps a source's plain ASR on CE only (task 5), e.g. languages the
                # student already does better than the frozen base, so the teacher does not pull them back.
                record_idx = idx[1] if isinstance(idx, tuple) else idx
                source = self.sources[bisect_right(self._source_starts, record_idx) - 1]
                result["catalog_task"] = 0 if source.get("replay_kl", True) else 5
            elif sample["task"] == "ts_asr":
                target = sample["solution"].split("<asr_text>", 1)[1]
                result["catalog_task"] = 1 if target.strip() else 2
            elif sample["task"] == "speaker_attributed_asr":
                result["catalog_task"] = 3
            elif sample["task"] == "asr_hotwords":
                # CE only: the base teacher never saw this hotword prompt, so its KL target would be off-task.
                result["catalog_task"] = 4
            else:
                raise ValueError("Replay objective supports ordinary (with or without hotwords), "
                                 "target-speaker and speaker-attributed ASR")
        if self.collect_metrics:
            enrollment = sample.get("enrollment_view", {}).get("enrollments", [])
            result["_performance"] = {
                **self._sample_metrics,
                "encode_s": time.perf_counter() - encode_started,
                "prepare_s": time.perf_counter() - started,
                "prepare_cpu_s": time.process_time() - cpu_started,
                "dataset_id": sample["dataset_id"],
                **({"enrollment_count": len(enrollment),
                    "enrollment_examples": 1,
                    f"enrollment_k{len(enrollment)}": 1,
                    f"enrollment_mode_{sample['enrollment_view']['mode']}": 1,
                    "enrollment_seconds": sum(e["ref"]["duration"] for e in enrollment),
                    "enrollment_absent": sum(not e["present"] for e in enrollment),
                    **{f"enrollment_{lo}_{lo + 1}s": sum(
                        lo <= e["ref"]["duration"] < lo + 1 or
                        (lo == 4 and e["ref"]["duration"] == 5) for e in enrollment)
                       for lo in range(1, 5)}} if enrollment else {}),
            }
        return result
