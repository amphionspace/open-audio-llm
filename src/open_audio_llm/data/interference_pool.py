"""Interferers named by record: a source file plus an optional start and duration.

A pool registered as ``records`` + ``audio_index`` points each clip at a span of its
source file, so long recordings are read by offset and no copy of the audio is needed.
A record whose ref names a Lance release (``tts-lance-release``) instead of the pool
itself is read from that release by sample ID.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter

from audio_data_contract import AudioRef, resolve_artifact, resolve_split

from .lance_source import SAMPLES_ROLE, open_lance_release, read_lance_audio


class PoolClip:
    """One interferer. Audio is resolved on demand, like any other slot."""

    __slots__ = ("resolver", "base", "cut_id", "start", "duration", "sampling_rate")

    def __init__(self, resolver, base, cut_id, start, duration):
        self.resolver, self.base, self.cut_id = resolver, base, cut_id
        self.start, self.duration, self.sampling_rate = start, duration, None

    @property
    def id(self):
        return self.cut_id

    def load_audio(self):
        dataset_id, version, split = self.base
        cut = self.resolver.get_cut(AudioRef(
            dataset_id, version, split, self.cut_id, start=self.start, duration=self.duration))
        self.sampling_rate = cut.sampling_rate
        return cut.load_audio()


class LanceClip:
    """One interferer stored whole in a Lance release, read by sample ID."""

    __slots__ = ("resolver", "release", "cut_id", "sampling_rate")

    def __init__(self, resolver, release, cut_id):
        self.resolver, self.release, self.cut_id, self.sampling_rate = resolver, release, cut_id, None

    @property
    def id(self):
        return self.cut_id

    def load_audio(self):
        release = open_lance_release(self.resolver.catalog, self.resolver.roots, *self.release)
        audio, self.sampling_rate = read_lance_audio(release, self.cut_id)
        return audio


def _lance_release_key(resolver, dataset_id, version, split_name):
    spec = resolver.catalog.get(dataset_id, version)
    names = spec.splits[split_name].artifacts.get(SAMPLES_ROLE)
    if not names:
        raise ValueError(f"pool clip names {dataset_id}@{version}:{split_name}, which is neither the pool nor a Lance release")
    return spec.dataset_id, spec.version, names[0]


def pool_clips(resolver, spec, split_name):
    """Yield a PoolClip or LanceClip per record of the split's ``records`` artifacts."""
    base = (spec.dataset_id, spec.version, split_name)
    releases = {}
    for path in resolve_split(resolver.catalog, spec.dataset_id, spec.version, split_name,
                              "records", resolver.roots):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    ref = json.loads(line)["audio_slots"][0]["ref"]
                    owner = (ref["dataset_id"], ref["version"], ref["split"])
                    if owner == base:
                        yield PoolClip(resolver, base, ref["cut_id"], ref.get("start"), ref.get("duration"))
                        continue
                    if ref.get("start") is not None or ref.get("duration") is not None:
                        raise ValueError("a Lance pool clip is a whole sample; it takes no start or duration")
                    if owner not in releases:
                        releases[owner] = _lance_release_key(resolver, *owner)
                    yield LanceClip(resolver, releases[owner], ref["cut_id"])


def _pool_audio(resolver, spec, split, keyed):
    """Count the first-slot spans the trainer can draw, independent of record IDs."""
    from .lookalike import item_key

    roles = spec.splits[split].artifacts
    if not roles.get("records") or "recordings" in roles:
        raise ValueError(f"{spec.key}:{split} is not a record-based interference pool")
    index = {}
    if roles.get("audio_index"):
        path = resolve_artifact(resolver.catalog, spec.dataset_id, spec.version, roles["audio_index"][0], resolver.roots)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    index[row["cut_id"]] = (row["root_alias"], row["relative_path"], row["channels"],
                                            row["sample_rate"], row["num_frames"], row["duration"])
    counts, items = Counter(), {}
    for clip in pool_clips(resolver, spec, split):
        if isinstance(clip, LanceClip):
            audio = (clip.release, clip.id)
        else:
            audio = (index[clip.id], clip.start, clip.duration)
        name = item_key(clip) if keyed else None
        if keyed and items.setdefault(name, audio) != audio:
            raise ValueError(f"{spec.key}:{split} has ambiguous lookalike key {name}")
        counts[name, audio] += 1
    if not counts:
        raise ValueError(f"empty interference pool {spec.key}:{split}")
    return counts, items


def pool_subset(resolver, old, new):
    """Check both the registered parent split and the audio actually left at each step."""
    from .lookalike import LookalikeTable

    if new.get("exclude_media"):
        return False
    before, after = (resolver.catalog.get(source["dataset_id"], source["version"]) for source in (old, new))
    split = old["split"]
    sources = after.splits[new["split"]].provenance.get("sources", after.provenance.get("sources"))
    if not isinstance(sources, list):
        return False
    direct = f"{before.key}:{split}" in sources
    parents = [spec for spec in resolver.catalog if spec.dataset_id == before.dataset_id
               and spec.derived_from == before.key and f"{spec.key}:{split}" in sources]
    if not direct and not parents:
        return False
    table_path = old.get("lookalike_table")
    original, items = _pool_audio(resolver, before, split, bool(table_path))
    if table_path:
        table = LookalikeTable(table_path)
        if any(name not in items for names in (table.enroll_ids, table.pool_ids) for name in names):
            return False
    remaining, _ = _pool_audio(resolver, after, new["split"], bool(table_path))
    if direct:
        return remaining <= original
    for parent in parents:
        intermediate, _ = _pool_audio(resolver, parent, split, bool(table_path))
        if remaining <= intermediate <= original:
            return True
    return False
