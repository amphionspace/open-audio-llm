"""Finite source mux with duration/slot batching and a trained-batch cursor."""

from __future__ import annotations

import hashlib
import json
import math
import random
from bisect import bisect_right
from itertools import islice

from torch.utils.data import Sampler

from .catalog_inputs import replay_quotas


class CatalogBatchSampler(Sampler):
    def __init__(self, dataset, *, batch_size=1, rank=0, world_size=1, shuffle=True):
        self.dataset = dataset
        self.rank, self.world_size = rank, world_size
        self.shuffle = shuffle
        self.options = dataset.config.get("batching", {})
        unknown = set(self.options) - {
            "max_duration",
            "max_samples",
            "num_buckets",
            "buffer_size",
            "drop_last",
            "batch_merge",
            "merge_window",
            "packing",
            "accumulation",
            "rank_balance",
        }
        if unknown:
            raise ValueError(f"Unknown batching options: {sorted(unknown)}")
        self.batch_merge = self.options.get("batch_merge", 1)
        self.merge_window = self.options.get("merge_window", self.batch_merge)
        self._replay_pools = {}
        self.max_duration = self.options.get("max_duration")
        self.max_samples = self.options.get(
            "max_samples", None if self.max_duration else batch_size
        )
        self.num_buckets = self.options.get("num_buckets", 30)
        # "buckets": fixed-width duration bins. "sorted": sort each window by duration, cut
        # batches whose padded size (n x longest) fits max_duration, and give the ranks of
        # one optimizer update batches of equal cost so none waits for a longer one.
        self.packing = self.options.get("packing", "buckets")
        if self.packing not in {"buckets", "sorted"}:
            raise ValueError("batching.packing must be 'buckets' or 'sorted'")
        # Batches per rank in one optimizer update (gradient accumulation steps).
        self.accumulation = self.options.get("accumulation", 1)
        self.buffer_size = self.options.get("buffer_size", 10000)
        for name, value in (
            ("batch_merge", self.batch_merge),
            ("merge_window", self.merge_window),
            ("max_samples", self.max_samples),
            ("num_buckets", self.num_buckets),
            ("buffer_size", self.buffer_size),
            ("accumulation", self.accumulation),
        ):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"batching.{name} must be a positive integer")
        if self.merge_window % self.batch_merge:
            raise ValueError("batching.merge_window must be divisible by batch_merge")
        self.rank_balance = self.options.get("rank_balance")
        if self.rank_balance is not None:
            if self.packing != "sorted" or self.merge_window != 1 or self.accumulation < 2:
                raise ValueError("batching.rank_balance requires sorted packing, no merging and accumulation >= 2")
            if not isinstance(self.rank_balance, dict) or set(self.rank_balance) != {"audio_tokens_per_second", "text_tokens"}:
                raise ValueError("batching.rank_balance requires audio_tokens_per_second and text_tokens")
            rate = self.rank_balance["audio_tokens_per_second"]
            text = self.rank_balance["text_tokens"]
            if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
                raise ValueError("rank_balance.audio_tokens_per_second must be positive and finite")
            if not isinstance(text, dict) or not text or any(
                type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in text.values()
            ):
                raise ValueError("rank_balance.text_tokens must map dataset IDs to nonnegative token counts")
            if set(text) - {source["dataset_id"] for source in dataset.sources}:
                raise ValueError("Unknown dataset ID in rank_balance.text_tokens")
            self._source_ends = [indices.stop for indices in dataset.source_ranges]
            self._text_seconds = [text.get(source["dataset_id"], 0) / rate for source in dataset.sources]
        if self.max_duration is not None and (
            not math.isfinite(self.max_duration) or self.max_duration <= 0
        ):
            raise ValueError("batching.max_duration must be positive and finite")
        self.drop_last = self.options.get("drop_last", False)
        self.replay = dataset.config.get("replay")
        self.full_coverage = False
        if self.replay is not None:
            self.replay = dict(self.replay)
            self.quotas = replay_quotas(self.replay, dataset.sources, drop_last=self.drop_last)
            self.full_coverage = self.replay["epoch_samples"] == "full_coverage"
            window = self.replay["window_samples"]
            if self.full_coverage:
                # Cover the slowest source; smaller sources cycle without replacement.
                windows = max((len(indices) + quota - 1) // quota
                              for indices, quota in zip(dataset.source_ranges, self.quotas))
                self.replay["epoch_samples"] = windows * window
            # Each bucketing window must retain the configured source quotas.
            self.buffer_size = window
        indexed = hasattr(dataset.records, "signature")
        if indexed:
            self.durations = dataset.records.durations
            self.slots = dataset.records.slots
            self._max_duration = float(self.durations.max())
        else:
            from .catalog_cache import sampling_cost

            self.durations, self.slots = [], []
            for row in dataset.records:
                total, slots = sampling_cost(row, dataset)
                if total <= 0 or not math.isfinite(total):
                    raise ValueError(f"Invalid sampling duration: {row.record.id}")
                self.durations.append(total)
                self.slots.append(slots)
            self._max_duration = max(self.durations)
        if self.max_duration and self._max_duration > self.max_duration:
            raise ValueError("augmented duration exceeds batching.max_duration")
        self._batch_size = batch_size
        self.signature = self._signature(dataset.config, world_size)
        self.epoch, self.consumed = 0, 0
        self._start = 0
        self._plan = None
        self._resume_epoch = None
        self._epoch_offset = 0

    def _signature(self, data_config, world_size):
        config = {k: v for k, v in data_config.items() if k != "metadata_cache"}
        if "batching" in config:
            config["batching"] = {k: v for k, v in config["batching"].items() if k not in {"batch_merge", "merge_window"}}
        identity = {
            "config": config,
            "batch_size": self._batch_size,
            "shuffle": self.shuffle,
            "world_size": world_size,
        }
        if self.shuffle and data_config.get("replay") is None:
            # Earlier non-replay plans kept buckets in order; reject their cursors.
            identity["bucket_order"] = "shuffled"
        if hasattr(self.dataset.records, "signature"):
            return self.dataset.records.signature(identity)
        identity["records"] = [
            (r.record.id, d, s)
            for r, d, s in zip(self.dataset.records, self.durations, self.slots)
        ]
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def migrate_state_dict(self, state, *, world_size, previous_paths):
        """Carry a cursor across a world-size or data-path change of the same recipe.

        In bucket mode a cursor of c batches on each of W ranks covers the
        first c * W planned batches. Sorted mode groups and shuffles batches
        by world size, so the same prefix need not contain the same records. The
        saved signature must match the current records and recipe once current
        paths are mapped back to the paths recorded with the checkpoint.
        """
        previous = _replace_paths(self.dataset.config, previous_paths)
        if self._signature(previous, world_size) != state["signature"]:
            raise ValueError(
                "Cannot migrate Catalog sampler: records or recipe differ beyond the mapped paths and world size"
            )
        if self.packing == "sorted" and world_size != self.world_size and state["consumed"]:
            raise ValueError(
                "Cannot migrate a nonzero sorted packing cursor across world sizes; "
                "resume with the original world size or start a new sampling plan"
            )
        planned = state["consumed"] * world_size
        if planned % self.world_size:
            raise ValueError(
                f"Cursor of {planned} global batches does not split over world size {self.world_size}"
            )
        return {
            "signature": self.signature,
            "epoch": state["epoch"],
            "consumed": planned // self.world_size,
        }

    def set_epoch(self, epoch):
        # HF infers loop epochs from the initial loader length. Restore the
        # actual data epoch even when duration batching changes that length.
        if self._resume_epoch is not None:
            self._epoch_offset = self._resume_epoch - epoch
            self._resume_epoch = None
        actual = epoch + self._epoch_offset
        if actual != self.epoch:
            self.epoch, self.consumed, self._plan = actual, 0, None
            self._start = 0
        self.dataset.set_epoch(actual)

    def _mux(self, rng):
        if self.replay is not None:
            yield from self._replay_mux(rng)
            return
        pools, weights = [], []
        for source, indexes in zip(self.dataset.sources, self.dataset.source_ranges):
            indexes = list(indexes)
            cap = min(source.get("samples", len(indexes)), len(indexes))
            if source.get("shard_rotation", False):
                if "samples" not in source:
                    raise ValueError("shard_rotation requires samples")
                # Logical shards avoid offline manifests; wrap the last shard
                # to preserve the epoch quota while covering the full source.
                start = (self.epoch % math.ceil(len(indexes) / cap)) * cap
                indexes = [indexes[(start + i) % len(indexes)] for i in range(cap)]
            else:
                indexes = indexes[:cap]
            indexes = indexes * source.get("reps", 1)
            if self.shuffle:
                rng.shuffle(indexes)
            pools.append(indexes)
            weights.append(source.get("weight", len(indexes)))
        active = list(range(len(pools)))
        occurrence = 0
        while active:
            source = rng.choices(active, weights=[weights[i] for i in active], k=1)[0]
            idx = pools[source].pop()
            # Explicit epoch survives worker prefetch; repetitions get distinct
            # augmentation seeds, reproducible after restoring the cursor.
            yield (self.epoch, idx, occurrence)
            occurrence += 1
            if not pools[source]:
                active.remove(source)

    def _replay_mux(self, rng):
        windows = self.replay["epoch_samples"] // self.replay["window_samples"]
        positions = [self.epoch * windows * quota for quota in self.quotas]
        if self.full_coverage:
            # Start each data epoch at a fresh permutation. A tail of one shuffle
            # plus a prefix of another need not cover all records, even at N draws.
            positions = [self.epoch * ((windows * quota + len(indices) - 1) // len(indices))
                         * len(indices)
                         for indices, quota in zip(self.dataset.source_ranges, self.quotas)]
        occurrence = 0
        for _ in range(windows):
            window = []
            for i, (indexes, quota) in enumerate(zip(self.dataset.source_ranges, self.quotas)):
                for _ in range(quota):
                    cycle, offset = divmod(positions[i], len(indexes))
                    cached_cycle, pool = self._replay_pools.get(i, (None, None))
                    if cached_cycle != cycle:
                        pool = self._replay_pool(i, cycle, indexes)
                        self._replay_pools[i] = (cycle, pool)
                    window.append((self.epoch, int(pool[offset]), occurrence))
                    positions[i] += 1
                    occurrence += 1
            if self.shuffle:
                rng.shuffle(window)
            yield from window

    def _replay_pool(self, source, cycle, indexes):
        def build():
            pool = list(indexes)
            if self.shuffle:
                random.Random(f"{self.dataset.seed}:replay:{source}:{cycle}").shuffle(pool)
            return pool

        root = getattr(self.dataset.records, "root", None)
        if root is None:
            return build()
        import os
        import socket

        import numpy as np

        from .catalog_cache import exclusive_lock

        key = hashlib.sha256(json.dumps([
            self.dataset.seed, source, cycle, self.shuffle, indexes.start, indexes.stop,
        ]).encode()).hexdigest()
        path = root / f"permutation-{key}.npy"
        # Caches published by another user (ACP runs as root) have read-only lock files.
        if not path.exists():
            with exclusive_lock(path.with_suffix(".lock")):
                if not path.exists():
                    # flock does not exclude ranks on other hosts on quarkfs. The
                    # permutation is deterministic, so each writer uses its own temporary
                    # file and any atomic replace leaves identical content.
                    temporary = path.with_name(
                        f"{path.stem}.{socket.gethostname()}.{os.getpid()}.tmp"
                    )
                    with temporary.open("wb") as stream:
                        np.save(stream, np.asarray(build(), dtype=np.int64))
                    os.replace(temporary, path)
        return np.load(path, mmap_mode="r")

    def _sorted_batches(self, keys):
        """Cut batches from a duration-sorted window; the same audio slot count per batch."""
        by_slots = {}
        for key in keys:
            by_slots.setdefault(self.slots[key[1]], []).append(key)
        batches = []
        for group in by_slots.values():
            group.sort(key=lambda key: self.durations[key[1]])
            batch = []
            for key in group:
                # Ascending order: the new sample is the longest, so it sets the padded length.
                cost = self.durations[key[1]]
                if batch and (
                    (self.max_samples and len(batch) >= self.max_samples)
                    or (self.max_duration and cost * (len(batch) + 1) > self.max_duration)
                ):
                    batches.append(batch)
                    batch = []
                batch.append(key)
            if batch:
                batches.append(batch)
        return batches

    def _balanced_updates(self, batches, rng):
        """Order batches so the world_size x accumulation batches of one update cost alike.

        Rank r takes every world_size-th batch, so a group is laid out micro-batch by
        micro-batch; odd micro-batches run backwards (heavy next to light) and each
        rank's total over the update stays close to the others'.
        """
        padded = lambda batch: len(batch) * max(self.durations[key[1]] for key in batch)
        batches = sorted(batches, key=padded)
        size = self.world_size * self.accumulation
        groups = []
        for start in range(0, len(batches), size):
            group = batches[start : start + size]
            if len(group) == size:
                rows = [group[i : i + self.world_size] for i in range(0, size, self.world_size)]
                group = [batch for i, row in enumerate(rows) for batch in (row[::-1] if i % 2 else row)]
            groups.append(group)
        if self.shuffle:
            # Updates are cost-homogeneous; shuffle them so durations do not come in blocks.
            rng.shuffle(groups)
        return [batch for group in groups for batch in group]

    def _balance_ranks(self, batches):
        """Redistribute intact microbatches within each actual optimizer update."""
        width = self.world_size
        size = width * self.accumulation
        for start in range(0, len(batches), size):
            update = batches[start:start + size]
            if len(update) <= width:
                break
            costs = [sum(self.durations[index] + self._text_seconds[bisect_right(self._source_ends, index)]
                         for _, index, _ in batch) for batch in update]
            previous = max(sum(costs[rank::width]) for rank in range(width))
            loads = costs[:width]
            candidate = update.copy()
            for offset in range(width, len(update), width):
                ranks = sorted(range(width), key=loads.__getitem__)
                order = sorted(range(offset, offset + width), key=costs.__getitem__, reverse=True)
                for rank, index in zip(ranks, order):
                    candidate[offset + rank] = update[index]
                    loads[rank] += costs[index]
            if max(loads) < previous:
                batches[start:start + len(update)] = candidate

    def _batches(self):
        if self._plan is None:
            self._plan = self.global_batches()[self.rank :: self.world_size]
        return self._plan

    def global_batches(self):
        """Build one epoch in distributed order, before rank slicing and local merges."""
        rng = random.Random(f"{self.dataset.seed}:{self.epoch}:mux")
        stream = iter(self._mux(rng))
        result = []
        scale = self._max_duration / self.num_buckets
        while buffer := list(islice(stream, self.buffer_size)):
            buckets = {}
            for key in buffer:
                idx = key[1]
                bucket = (
                    self.slots[idx],
                    min(self.num_buckets - 1, int(self.durations[idx] / scale)),
                )
                buckets.setdefault(bucket, []).append(key)
            chunk = []
            if self.packing == "sorted":
                chunk = self._sorted_batches(buffer)
                buckets = {}
            for keys in buckets.values():
                batch, duration = [], 0.0
                for key in keys:
                    cost = self.durations[key[1]]
                    if batch and (
                        (self.max_samples and len(batch) >= self.max_samples)
                        or (self.max_duration and duration + cost > self.max_duration)
                    ):
                        chunk.append(batch)
                        batch, duration = [], 0.0
                    batch.append(key)
                    duration += cost
                if batch:
                    chunk.append(batch)
            if self.packing == "sorted":
                chunk = self._balanced_updates(chunk, rng)
            elif self.shuffle:
                # Bucketing otherwise turns short ASR and long TS into task blocks.
                rng.shuffle(chunk)
            result.extend(chunk)
        remainder = len(result) % self.world_size
        if remainder:
            if self.drop_last:
                result = result[:-remainder]
            else:
                result.extend(
                    [
                        result[i % len(result)]
                        for i in range(self.world_size - remainder)
                    ]
                )
        if not result:
            raise ValueError(
                "No complete distributed batch; disable batching.drop_last or select more samples"
            )
        if self.rank_balance is not None and self.world_size > 1:
            self._balance_ranks(result)
        return result

    def __iter__(self):
        batches = self._batches()
        for start in range(self.consumed, len(batches), self.merge_window):
            window = batches[start:start + self.merge_window]
            if self.merge_window > self.batch_merge:
                # Pair similar durations within an optimizer update, preserving
                # its complete sample set and the original checkpoint cursor.
                window = sorted(
                    window,
                    key=lambda batch: max(self.durations[key[1]] for key in batch),
                )
            for offset in range(0, len(window), self.batch_merge):
                yield [key for batch in window[offset:offset + self.batch_merge] for key in batch]

    def __len__(self):
        return math.ceil((len(self._batches()) - self._start) / self.batch_merge)

    def mark_consumed(self):
        size = len(self._batches())
        if self.consumed >= size:
            raise RuntimeError("Consumed more batches than the epoch plan")
        # Persist the original microbatch cursor, independent of batch merging.
        self.consumed = min(size, self.consumed + self.batch_merge)

    def state_dict(self):
        if (
            self.merge_window > self.batch_merge
            and self.consumed != len(self._batches())
            and (self.consumed - self._start) % self.merge_window
        ):
            raise ValueError("Save merged sampling state at an optimizer-update boundary")
        return {
            "signature": self.signature,
            "epoch": self.epoch,
            "consumed": self.consumed,
        }

    def load_state_dict(self, state):
        if state["signature"] != self.signature:
            raise ValueError(
                "Cannot resume Catalog sampler: recipe, records, batching or world size changed"
            )
        self.epoch, self.consumed = state["epoch"], state["consumed"]
        self._plan = None
        if not 0 <= self.consumed <= len(self._batches()):
            raise ValueError("Invalid Catalog sampler checkpoint cursor")
        if self.consumed == len(self._batches()):
            self.epoch, self.consumed, self._plan = self.epoch + 1, 0, None
        self._resume_epoch = self.epoch
        self._start = self.consumed
        self.dataset.set_epoch(self.epoch)


def _replace_paths(value, paths):
    if isinstance(value, dict):
        return {k: _replace_paths(v, paths) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_paths(v, paths) for v in value]
    if isinstance(value, str):
        for current, previous in paths.items():
            if value == current or value.startswith(current.rstrip("/") + "/"):
                return previous.rstrip("/") + value[len(current.rstrip("/")):]
    return value
