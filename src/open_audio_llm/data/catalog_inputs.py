"""Catalog cache inputs shared by the ACP submitter and training workers."""

import math

from audio_data_contract import resolve_split


READ_ROLES = ("cuts", "recordings", "supervisions", "records", "audio_index", "samples")


def manifest_paths(catalog, roots, source):
    """Yield only indexed roles, in cache-key order, skipping optional alternatives."""
    for role in READ_ROLES:
        yield from resolve_split(catalog, source["dataset_id"], source["version"], source["split"], role, roots)


def replay_quotas(replay, sources, *, drop_last):
    if set(replay) != {"epoch_samples", "window_samples"}:
        raise ValueError("replay requires epoch_samples and window_samples")
    full_coverage = replay["epoch_samples"] == "full_coverage"
    if full_coverage and drop_last:
        raise ValueError("full_coverage requires batching.drop_last=false")
    for name, value in replay.items():
        if name == "epoch_samples" and full_coverage:
            continue
        if type(value) is not int or value <= 0:
            raise ValueError(f"replay.{name} must be a positive integer"
                             " (epoch_samples also accepts full_coverage)")
    window = replay["window_samples"]
    if not full_coverage and replay["epoch_samples"] % window:
        raise ValueError("replay.epoch_samples must be divisible by window_samples")
    weights = []
    for source in sources:
        if any(key in source for key in ("samples", "reps", "shard_rotation")):
            raise ValueError("replay uses weight, not samples/reps/shard_rotation")
        if full_coverage and "max_samples" in source:
            raise ValueError("full_coverage cannot use source max_samples")
        weight = source.get("weight", 0)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("replay requires positive weight for every source")
        weights.append(weight)
    total = sum(weights)
    exact = [window * weight / total for weight in weights]
    quotas = [math.floor(share) for share in exact]
    order = sorted(range(len(exact)), key=lambda index: exact[index] - quotas[index], reverse=True)
    for index in order[:window - sum(quotas)]:
        quotas[index] += 1
    if min(quotas) == 0:
        raise ValueError("Increase replay.window_samples to include every source")
    return quotas
