from collections import Counter
from types import SimpleNamespace

import pytest

from open_audio_llm.data.augment import AugmentConfig
from open_audio_llm.data.catalog_sampler import CatalogBatchSampler


def dataset(sources, sizes, durations=None, slots=None, batching=None):
    total = sum(sizes)
    durations = durations or [1.0] * total
    slots = slots or [1] * total
    rows = [
        SimpleNamespace(
            record=SimpleNamespace(
                id=str(i),
                metadata={},
                audio_slots=[
                    SimpleNamespace(ref=SimpleNamespace(duration=durations[i]))
                ]
                * slots[i],
            )
        )
        for i in range(total)
    ]
    ranges, start = [], 0
    for size in sizes:
        ranges.append(range(start, start + size))
        start += size
    ds = SimpleNamespace(
        config={"train": sources, "batching": batching or {}},
        sources=sources,
        source_ranges=ranges,
        records=rows,
        seed=42,
        sampling_rate=16000,
        augmentation=AugmentConfig(),
        epoch=0,
    )
    ds.set_epoch = lambda epoch: setattr(ds, "epoch", epoch)
    return ds


def indexes(sampler):
    return [key[1] for batch in sampler for key in batch]


def test_samples_reps_and_rotation_cover_source():
    ds = dataset(
        [{"samples": 3, "reps": 2, "shard_rotation": True}, {"samples": 2}], [8, 4]
    )
    sampler = CatalogBatchSampler(ds)
    seen = set()
    for epoch in range(3):
        sampler.set_epoch(epoch)
        ids = indexes(sampler)
        assert len(ids) == 8
        assert sum(i < 8 for i in ids) == 6
        assert all(n == 2 for i, n in Counter(ids).items() if i < 8)
        seen.update(i for i in ids if i < 8)
    assert seen == set(range(8))


def test_weight_controls_prefix_but_mux_exhausts_all_sources():
    ds = dataset(
        [{"weight": 1000}, {"weight": 1}], [100, 100],
        # Batches are shuffled inside a buffer, so the prefix holds per buffer.
        batching={"num_buckets": 1, "buffer_size": 10},
    )
    ids = indexes(CatalogBatchSampler(ds))
    assert sum(i < 100 for i in ids[:50]) >= 48
    assert sorted(ids) == list(range(200))


def test_duration_slots_and_distributed_partition():
    ds = dataset(
        [{}],
        [24],
        durations=[0.2, 0.8, 1.8] * 8,
        slots=[1, 2] * 12,
        batching={"max_duration": 4.1, "num_buckets": 2},
    )
    samplers = [CatalogBatchSampler(ds, rank=r, world_size=2) for r in range(2)]
    assert len(samplers[0]) == len(samplers[1])
    all_batches = [batch for sampler in samplers for batch in sampler]
    assert len({len(batch) for batch in all_batches}) > 1
    for batch in all_batches:
        assert len({samplers[0].slots[k[1]] for k in batch}) == 1
        assert sum(samplers[0].durations[k[1]] for k in batch) <= 4.1
    assert set(indexes(samplers[0]) + indexes(samplers[1])) == set(range(24))


def test_resume_ignores_prefetch_and_maps_actual_epoch():
    ds = dataset([{"samples": 4, "shard_rotation": True}], [12])
    sampler = CatalogBatchSampler(ds)
    sampler.set_epoch(2)
    plan = list(sampler)  # Simulates workers prefetching the entire epoch.
    sampler.mark_consumed()
    state = sampler.state_dict()
    restored = CatalogBatchSampler(ds)
    restored.load_state_dict(state)
    restored.set_epoch(9)  # HF's inferred epoch need not match the data epoch.
    assert restored.epoch == 2
    assert list(restored) == plan[1:]
    assert len(restored) == 3
    restored.set_epoch(10)
    sampler.set_epoch(3)
    assert list(restored) == list(sampler)
    changed = CatalogBatchSampler(ds, world_size=2)
    with pytest.raises(ValueError, match="world size changed"):
        changed.load_state_dict(state)


def test_resume_at_epoch_boundary():
    ds = dataset([{}], [3])
    sampler = CatalogBatchSampler(ds)
    for _ in list(sampler):
        sampler.mark_consumed()
    restored = CatalogBatchSampler(ds)
    restored.load_state_dict(sampler.state_dict())
    restored.set_epoch(1)
    assert restored.epoch == 1
    assert len(restored) == 3


def test_duration_budget_accounts_for_speed_and_all_slots():
    ds = dataset([{}], [1], slots=[2], batching={"max_duration": 2.1})
    ds.augmentation = AugmentConfig(speed_prob=1, speed_factors=[0.5])
    with pytest.raises(ValueError, match="exceeds"):
        CatalogBatchSampler(ds)


def test_replay_keeps_window_quotas_after_small_source_exhausts():
    # Vastly different corpus sizes must not change the 50/20/30 mix.
    ds = dataset([{"weight": 50}, {"weight": 20}, {"weight": 30}], [3, 80, 120],
                 batching={"num_buckets": 4, "max_samples": 3},
                 durations=[1.0] * 3 + [2.0] * 80 + [8.0] * 120)
    ds.config["replay"] = {"epoch_samples": 200, "window_samples": 20}
    ids = indexes(CatalogBatchSampler(ds))
    assert len(ids) == 200
    for start in range(0, len(ids), 20):
        groups = Counter(0 if i < 3 else 1 if i < 83 else 2 for i in ids[start:start + 20])
        assert groups == {0: 10, 1: 4, 2: 6}


def test_replay_covers_source_before_repeating_across_epochs_and_resumes():
    ds = dataset([{"weight": 1}], [10])
    ds.config["replay"] = {"epoch_samples": 4, "window_samples": 2}
    sampler = CatalogBatchSampler(ds)
    seen = []
    for epoch in range(3):
        sampler.set_epoch(epoch)
        seen.extend(indexes(sampler))
    assert set(seen[:8]) < set(range(10))
    assert len(set(seen[:10])) == 10
    assert seen[:4] != list(range(4))  # Random full-source selection, not a prefix.
    plan = list(sampler)
    sampler.mark_consumed()
    restored = CatalogBatchSampler(ds)
    restored.load_state_dict(sampler.state_dict())
    restored.set_epoch(0)
    assert list(restored) == plan[1:]
    assert len({key for batch in plan for key in batch}) == 4


def test_replay_ddp_reconstructs_global_plan():
    ds = dataset([{"weight": 1}, {"weight": 1}], [2, 18])
    ds.config["replay"] = {"epoch_samples": 20, "window_samples": 4}
    ranks = [list(CatalogBatchSampler(ds, rank=r, world_size=2)) for r in range(2)]
    assert [batch for pair in zip(*ranks) for batch in pair] == list(CatalogBatchSampler(ds))


def test_full_coverage_keeps_mix_and_covers_every_record_in_every_epoch():
    ds = dataset([{"weight": 2}, {"weight": 4}, {"weight": 4}], [3, 18, 51],
                 batching={"max_samples": 2, "num_buckets": 3},
                 durations=[1.0] * 3 + [5.0] * 18 + [10.0] * 51)
    ds.config["replay"] = {"epoch_samples": "full_coverage", "window_samples": 10}
    sampler = CatalogBatchSampler(ds)
    assert ds.config["replay"]["epoch_samples"] == "full_coverage"
    assert sampler.replay["epoch_samples"] == 130
    previous = None
    for epoch in range(3):
        sampler.set_epoch(epoch)
        ids = indexes(sampler)
        assert set(ids) == set(range(72))
        for start in range(0, len(ids), 10):
            counts = Counter(0 if i < 3 else 1 if i < 21 else 2 for i in ids[start:start + 10])
            assert counts == {0: 2, 1: 4, 2: 4}
        assert ids != previous
        previous = ids
    plan = list(sampler)
    sampler.mark_consumed()
    resumed = CatalogBatchSampler(ds)
    resumed.load_state_dict(sampler.state_dict())
    resumed.set_epoch(0)
    assert resumed.epoch == 2
    assert list(resumed) == plan[1:]


def test_full_coverage_ddp_preserves_all_records_and_only_pads_last_batch():
    ds = dataset([{"weight": 1}, {"weight": 1}], [2, 19],
                 batching={"max_samples": 3, "num_buckets": 1})
    ds.config["replay"] = {"epoch_samples": "full_coverage", "window_samples": 4}
    single = list(CatalogBatchSampler(ds))
    ranks = [list(CatalogBatchSampler(ds, rank=r, world_size=3)) for r in range(3)]
    combined = [batch for triplet in zip(*ranks) for batch in triplet]
    assert combined[:len(single)] == single
    assert len(combined) - len(single) < 3
    assert set(key[1] for batch in combined for key in batch) == set(range(21))


@pytest.mark.parametrize("source,batching,match", [
    ({"weight": 1, "max_samples": 1}, {}, "max_samples"),
    ({"weight": 1}, {"drop_last": True}, "drop_last"),
])
def test_full_coverage_rejects_record_dropping(source, batching, match):
    ds = dataset([source], [3], batching=batching)
    ds.config["replay"] = {"epoch_samples": "full_coverage", "window_samples": 2}
    with pytest.raises(ValueError, match=match):
        CatalogBatchSampler(ds)


def test_full_coverage_shuffles_duration_batches_without_losing_records():
    ds = dataset([{"weight": 1}], [80], durations=[1.0] * 40 + [10.0] * 40,
                 batching={"max_samples": 2, "num_buckets": 2})
    ds.config["replay"] = {"epoch_samples": "full_coverage", "window_samples": 80}
    sampler = CatalogBatchSampler(ds)
    batches = list(sampler)
    assert sorted(key[1] for batch in batches for key in batch) == list(range(80))
    kinds = [sampler.durations[batch[0][1]] for batch in batches]
    assert sum(a != b for a, b in zip(kinds, kinds[1:])) > 1
    assert batches == list(CatalogBatchSampler(ds))


@pytest.mark.parametrize("replay,weights,match", [
    ({"epoch_samples": 5, "window_samples": 2}, [1, 1], "divisible"),
    ({"epoch_samples": 10, "window_samples": 2}, [1000, 1], "every source"),
    ({"epoch_samples": 10, "window_samples": 2}, [0, 1], "positive weight"),
])
def test_replay_rejects_unrepresentable_quotas(replay, weights, match):
    ds = dataset([{"weight": w} for w in weights], [2, 2])
    ds.config["replay"] = replay
    with pytest.raises(ValueError, match=match):
        CatalogBatchSampler(ds)


def test_merge_preserves_legacy_cursor_and_replay_order():
    ds = dataset([{'weight': 1}], [80], batching={'max_samples': 2, 'num_buckets': 1})
    ds.config['replay'] = {'epoch_samples': 20, 'window_samples': 10}
    old = CatalogBatchSampler(ds)
    batches = list(old)
    for _ in range(3):
        old.mark_consumed()
    state = old.state_dict()
    ds.config['batching']['batch_merge'] = 2
    merged = CatalogBatchSampler(ds)
    assert merged.signature == old.signature
    merged.load_state_dict(state)
    assert [k for b in merged for k in b] == [k for b in batches[3:] for k in b]
    merged.mark_consumed()
    assert merged.state_dict()['consumed'] == 5
    pool = merged._replay_pools[0][1]
    merged.set_epoch(1)
    list(merged)
    assert merged._replay_pools[0][1] is pool


def test_duration_pairing_preserves_update_samples_and_checkpoint_cursor():
    ds = dataset([{}], [32], durations=[1.0]*8+[10.0]*8+[2.0]*8+[9.0]*8,
                 batching={'max_samples': 8, 'num_buckets': 1, 'batch_merge': 2, 'merge_window': 4})
    sampler = CatalogBatchSampler(ds, shuffle=False)
    # Explicit native batches isolate the merge scheduling from source shuffling.
    sampler._plan = [[(0, i, i) for i in range(start, start+8)] for start in [0,8,16,24]]
    batches = list(sampler)
    assert {k[1] for k in batches[0]} == set(range(8)) | set(range(16,24))
    assert {k[1] for k in batches[1]} == set(range(8,16)) | set(range(24,32))
    assert sorted(k[1] for b in batches for k in b) == list(range(32))
    sampler.mark_consumed()
    with pytest.raises(ValueError, match='optimizer-update boundary'):
        sampler.state_dict()
    sampler.mark_consumed()
    assert sampler.state_dict()['consumed'] == 4


def test_migration_continues_global_plan_on_new_world_size_and_paths():
    def make(root, **kwargs):
        ds = dataset([{"weight": 1, "index": f"{root}/a.sqlite"}, {"weight": 3}], [6, 30])
        ds.config.update(catalog=f"{root}/catalog.jsonl",
                         replay={"epoch_samples": "full_coverage", "window_samples": 8})
        return ds

    old = [CatalogBatchSampler(make("/old"), rank=r, world_size=2) for r in range(2)]
    for sampler in old:
        list(sampler)
        for _ in range(6):
            sampler.mark_consumed()
    state = old[0].state_dict()
    global_plan = list(CatalogBatchSampler(make("/old")))
    new = [CatalogBatchSampler(make("/new"), rank=r, world_size=4) for r in range(4)]
    with pytest.raises(ValueError, match="world size changed"):
        new[0].load_state_dict(state)
    for sampler in new:
        sampler.load_state_dict(sampler.migrate_state_dict(
            state, world_size=2, previous_paths={"/new": "/old"}))
        assert sampler.consumed == 3
    resumed = [batch for group in zip(*map(list, new)) for batch in group]
    assert resumed == global_plan[12:12 + len(resumed)]


@pytest.mark.parametrize("previous_paths,world_size,match", [
    ({}, 2, "beyond the mapped paths"),
    ({"/new": "/old"}, 3, "beyond the mapped paths"),
])
def test_migration_rejects_unproven_identity(previous_paths, world_size, match):
    def make(root, weight=1):
        ds = dataset([{"weight": weight}, {"weight": 3}], [6, 30])
        ds.config["catalog"] = f"{root}/catalog.jsonl"
        return ds

    old = CatalogBatchSampler(make("/old"), world_size=2)
    old.mark_consumed()
    with pytest.raises(ValueError, match=match):
        CatalogBatchSampler(make("/new"), world_size=4).migrate_state_dict(
            old.state_dict(), world_size=world_size, previous_paths=previous_paths)
    with pytest.raises(ValueError, match="beyond the mapped paths"):
        CatalogBatchSampler(make("/new", weight=2), world_size=4).migrate_state_dict(
            old.state_dict(), world_size=2, previous_paths={"/new": "/old"})


def test_sorted_migration_rejects_world_size_change_after_consumption():
    data = dataset([{}], [64], durations=list(range(1, 65)),
                   batching={"packing": "sorted", "max_samples": 1, "accumulation": 2})
    old = CatalogBatchSampler(data, world_size=2)
    new = CatalogBatchSampler(data, world_size=4)
    initial = new.migrate_state_dict(old.state_dict(), world_size=2, previous_paths={})
    assert initial["consumed"] == 0
    for _ in range(8):
        old.mark_consumed()
    state = old.state_dict()
    with pytest.raises(ValueError, match="sorted packing cursor"):
        new.migrate_state_dict(state, world_size=2, previous_paths={})
    assert old.migrate_state_dict(state, world_size=2, previous_paths={}) == state


def test_migration_rejects_cursor_that_does_not_split():
    ds = dataset([{}], [12])
    old = CatalogBatchSampler(ds, world_size=2)
    old.mark_consumed()
    with pytest.raises(ValueError, match="does not split"):
        CatalogBatchSampler(ds, world_size=4).migrate_state_dict(
            old.state_dict(), world_size=2, previous_paths={})


def test_bucketed_batches_interleave_without_replay():
    ds = dataset([{}, {}], [200, 200], durations=[1.0] * 200 + [10.0] * 200,
                 batching={"max_samples": 4, "num_buckets": 2, "buffer_size": 400})
    long = [all(key[1] >= 200 for key in batch) for batch in CatalogBatchSampler(ds)]
    assert len(long) == 100
    # Bucket order would emit one long run per bucket inside the buffer.
    assert sum(a != b for a, b in zip(long, long[1:])) > 20


def _padding(batches, durations):
    padded = sum(len(b) * max(durations[key[1]] for key in b) for b in batches)
    return 1 - sum(durations[key[1]] for b in batches for key in b) / padded


def test_sorted_packing_cuts_padding_and_keeps_every_sample():
    import random

    rng = random.Random(0)
    durations = [rng.uniform(1.0, 30.0) for _ in range(1200)]
    common = {"max_samples": 12, "max_duration": 120, "buffer_size": 1200, "num_buckets": 4}
    buckets = list(CatalogBatchSampler(dataset([{}], [1200], durations=durations, batching=common)))
    packed = list(CatalogBatchSampler(
        dataset([{}], [1200], durations=durations, batching={**common, "packing": "sorted"})))
    assert sorted(indexes(packed)) == sorted(indexes(buckets)) == list(range(1200))
    assert _padding(packed, durations) < _padding(buckets, durations) / 2
    assert all(len(b) * max(durations[k[1]] for k in b) <= 120 or len(b) == 1 for b in packed)


def test_sorted_packing_gives_ranks_of_one_update_equal_cost():
    import random

    rng = random.Random(1)
    durations = [rng.uniform(1.0, 30.0) for _ in range(1600)]
    world, accumulation = 4, 2
    batching = {"max_samples": 8, "buffer_size": 1600, "packing": "sorted", "accumulation": accumulation}
    ds = dataset([{}], [1600], durations=durations, batching=batching)
    per_rank = [list(CatalogBatchSampler(ds, world_size=world, rank=r)) for r in range(world)]
    cost = lambda batch: len(batch) * max(durations[key[1]] for key in batch)
    updates = len(per_rank[0]) // accumulation
    imbalance = []
    for u in range(updates):
        totals = [sum(cost(b) for b in rank[u * accumulation:(u + 1) * accumulation]) for rank in per_rank]
        imbalance.append(max(totals) / (sum(totals) / world))
    assert sum(imbalance) / len(imbalance) < 1.15


@pytest.mark.parametrize("accumulation", [2, 3])
def test_rank_balance_preserves_each_update_and_resume(accumulation):
    sources = [{"dataset_id": "short"}, {"dataset_id": "prompt"}]
    batching = {"max_samples": 2, "buffer_size": 21, "packing": "sorted", "accumulation": accumulation}
    baseline = dataset(sources, [92, 92], batching=batching)
    balance = {"audio_tokens_per_second": 10, "text_tokens": {"prompt": 160}}
    balanced = dataset(sources, [92, 92], batching={**batching, "rank_balance": balance})
    world = 4

    def plans(data):
        return [list(CatalogBatchSampler(data, world_size=world, rank=rank)) for rank in range(world)]

    def peak(update):
        return max(sum(10 + 160 * (index >= 92) for batch in rank for _, index, _ in batch) for rank in update)

    original, actual = plans(baseline), plans(balanced)
    assert [len(rank) for rank in actual] == [len(rank) for rank in original]
    improved = 0
    for start in range(0, len(actual[0]), accumulation):
        before = [rank[start:start + accumulation] for rank in original]
        after = [rank[start:start + accumulation] for rank in actual]
        for current, previous in zip(zip(*after), zip(*before)):
            assert sorted(current) == sorted(previous)
        assert peak(after) <= peak(before)
        improved += peak(after) < peak(before)
    assert improved > 0
    for rank, expected in enumerate(actual):
        sampler = CatalogBatchSampler(balanced, world_size=world, rank=rank)
        for _ in range(accumulation):
            sampler.mark_consumed()
        resumed = CatalogBatchSampler(balanced, world_size=world, rank=rank)
        resumed.load_state_dict(sampler.state_dict())
        assert list(resumed) == expected[accumulation:]
        with pytest.raises(ValueError, match="Cannot resume"):
            sampler.load_state_dict(CatalogBatchSampler(baseline, world_size=world, rank=rank).state_dict())


@pytest.mark.parametrize("override", [
    {"packing": "buckets"}, {"accumulation": 1}, {"batch_merge": 2},
    {"rank_balance": {"audio_tokens_per_second": 0, "text_tokens": {"asr": 10}}},
    {"rank_balance": {"audio_tokens_per_second": 10, "text_tokens": {"missing": 10}}},
    {"rank_balance": {"audio_tokens_per_second": 10, "text_tokens": {"asr": -1}}},
])
def test_rank_balance_rejects_invalid_recipe(override):
    balance = {"audio_tokens_per_second": 10, "text_tokens": {"asr": 10}}
    batching = {"packing": "sorted", "accumulation": 2, "rank_balance": balance, **override}
    with pytest.raises(ValueError, match="rank_balance"):
        CatalogBatchSampler(dataset([{"dataset_id": "asr"}], [8], batching=batching))


def test_sorted_packing_rejects_unknown_mode():
    with pytest.raises(ValueError, match="packing"):
        CatalogBatchSampler(dataset([{}], [4], batching={"packing": "random"}))
