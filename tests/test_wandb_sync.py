import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from open_audio_llm.scripts.sync_wandb import (
    TrainingLogTail, aggregate_metrics, collect_events, evaluation_metrics, read_jsonl,
    run_config, upload_events,
)


def metric(units=10, errors=2, scored=4, correct=3):
    return {"reference_units": units, "errors": errors, "utterances": 2,
            "metric": "cpWER", "language": "en", "speaker_count_accuracy": .5,
            "format_valid_rate": 1, "empty_output_rate": 0,
            "speaker_attribution": {"method": "unique_reference_units_v1",
                                    "scored_units": scored, "correct_units": correct}}


def test_partial_log_record_is_read_only_after_writer_finishes(tmp_path):
    path = tmp_path / "logging.jsonl"
    path.write_bytes(b'{"loss":1}\n{"loss":')
    assert read_jsonl(path) == [{"loss": 1}]
    with path.open("ab") as stream:
        stream.write(b'2}\n')
    assert read_jsonl(path) == [{"loss": 1}, {"loss": 2}]


@pytest.mark.parametrize("rotation", ["truncate", "replace"])
def test_training_tail_follows_complete_lines_and_reloads_rotated_logs(tmp_path, rotation):
    training = tmp_path / "training"
    training.mkdir()
    log = training / "logging.jsonl"
    tail = TrainingLogTail()
    log.write_bytes(b'{"global_step/max_steps":"10/100","loss":2}\n{"global_step/max_steps":')
    assert set(collect_events(tmp_path, tail=tail)) == {"train:10"}
    assert collect_events(tmp_path, tail=tail) == {}
    with log.open("ab") as stream:
        stream.write(b'"20/100","loss":1}\n')
    assert set(collect_events(tmp_path, tail=tail)) == {"train:20"}
    assert set(collect_events(tmp_path)) == {"train:10", "train:20"}
    if rotation == "replace":
        log.rename(log.with_suffix(".old"))
    row = '{"global_step/max_steps":"30/100","loss":0.5}\n'
    log.write_text(row * (2 if rotation == "replace" else 1))
    assert set(collect_events(tmp_path, tail=tail)) == {"train:30"}


def test_training_tail_matches_out_of_order_ranks_and_releases_complete_windows(tmp_path):
    training = tmp_path / "training"
    training.mkdir()
    tail = TrainingLogTail()
    first = dict(step=10, updates=10, session="current", world_size=2, rank=0,
                 audio_seconds=30, samples=3, interval_wall_s=2, batch_fetch_fraction=0.1)
    leader = training / "performance-rank0.jsonl"
    other = training / "performance-rank1.jsonl"
    leader.write_text(json.dumps(first) + "\n")
    other.write_text(json.dumps(dict(first, rank=1, session="previous")) + "\n" +
                     json.dumps(dict(first, rank=1, step=20)) + "\n")
    history = collect_events(tmp_path, tail=tail)
    assert set(history) == {"performance:10"}
    with leader.open("a") as stream:
        stream.write(json.dumps(dict(first, step=20)) + "\n")
    new = collect_events(tmp_path, tail=tail)
    assert set(new) == {"performance:20", "global-performance:20"}
    history.update(new)
    with other.open("a") as stream:
        stream.write(json.dumps(dict(first, rank=1)) + "\n")
    new = collect_events(tmp_path, tail=tail)
    assert set(new) == {"global-performance:10"}
    history.update(new)
    assert history == collect_events(tmp_path)
    assert not tail.pending
    assert collect_events(tmp_path, tail=tail) == {}


@pytest.mark.parametrize("events", [{}, {"performance:0": {"global_step": 0}}])
def test_sync_can_start_before_the_first_training_loss(tmp_path, monkeypatch, events):
    from open_audio_llm.scripts import sync_wandb

    run = SimpleNamespace(entity="team", project="test", id="run", url="local",
                          summary={}, define_metric=lambda *a, **k: None,
                          log=lambda row: None)
    client = MagicMock()
    client.init.return_value.__enter__.return_value = run
    client.Api.return_value.run.return_value.scan_history.return_value = []
    monkeypatch.setitem(sys.modules, "wandb", client)
    monkeypatch.setattr(sync_wandb, "run_config", lambda root: {})
    monkeypatch.setattr(sync_wandb, "collect_events", lambda root: events)
    monkeypatch.setattr(sys, "argv", ["sync_wandb", "--run-dir", str(tmp_path),
                                     "--entity", "team"])
    sync_wandb.main()
    assert run.summary["latest_training_step"] == 0
    assert run.summary["latest_evaluated_step"] == 0
    assert run.summary["sync_event_count"] == len(events)


def test_aggregation_uses_reference_and_scorable_unit_counts():
    result = aggregate_metrics([metric(), metric(90, 9, 36, 36)])
    assert result["cpWER"] == 11
    assert result["attribution_accuracy"] == 97.5
    assert result["attribution_coverage"] == 40
    assert "attribution_accuracy" not in aggregate_metrics([metric(scored=0, correct=0)])


def test_asr_dialects_are_aggregated_without_overwriting_each_other():
    summary = {"metrics": {"kespeech@v1:dev/asr/Mandarin": metric(10, 2),
                           "kespeech@v1:dev/asr/Jiang-Huai": metric(90, 9)}}
    for row in summary["metrics"].values():
        row["metric"] = "CER"
    assert evaluation_metrics(summary, "asr")["eval/asr/kespeech/CER"] == 11


def test_sot_preserves_speaker_count_overlap_and_language_conditions():
    summary = {"metrics": {"sot@v1:dev_en_3spk_dense/speaker_attributed_asr/en": metric()}}
    result = evaluation_metrics(summary, "sot")
    assert result["eval/sot/en/3spk/dense/cpWER"] == 20
    assert result["eval/sot/en/attribution_accuracy"] == 75


def test_late_evaluation_uses_custom_step_and_existing_events_are_not_resent():
    events = {"train:110": {"global_step": 110, "train/loss": .2}}
    rows = []
    run = SimpleNamespace(log=lambda row: rows.append(row))
    seen = set()
    assert upload_events(run, events, seen) == 1
    events["evaluation:100"] = {"global_step": 100, "eval/sot/en/cpWER": 20}
    assert upload_events(run, events, seen) == 1
    assert [row["global_step"] for row in rows] == [110, 100]
    assert upload_events(run, events, seen) == 0


def test_training_rows_carry_the_speaker_activity_metrics(tmp_path):
    (tmp_path / "training").mkdir()
    row = {"loss": 0.23, "ts_activity_loss": 1.38, "ts_activity_acc": 0.39, "ts_activity_frames": 19770.4,
           "global_step/max_steps": "20/35000"}
    (tmp_path / "training/logging.jsonl").write_text(json.dumps(row) + "\n")
    assert collect_events(tmp_path)["train:20"] == {
        "global_step": 20, "train/loss": 0.23, "train/ts_activity_loss": 1.38,
        "train/ts_activity_acc": 0.39, "train/ts_activity_frames": 19770.4,
    }


def test_global_performance_needs_matching_ranks_session_and_window(tmp_path):
    training = tmp_path / "training"
    training.mkdir()
    first = dict(step=20, updates=10, session="current", world_size=2, rank=0,
                 audio_seconds=30, samples=3, interval_wall_s=2, batch_fetch_fraction=0.1,
                 audio_frames=9, audio_frames_capacity=10)
    second = dict(first, rank=1, audio_seconds=10, samples=2, interval_wall_s=4,
                  audio_frames=6, audio_frames_capacity=20)
    (training / "performance-rank0.jsonl").write_text(json.dumps(first) + "\n")
    path = training / "performance-rank1.jsonl"
    path.write_text(json.dumps(dict(second, session="previous")) + "\n" +
                    json.dumps(dict(second, updates=5)) + "\n" + json.dumps(second))
    assert set(collect_events(tmp_path)) == {"performance:20"}
    with path.open("a") as stream:
        stream.write("\n")
    event = collect_events(tmp_path)["global-performance:20"]
    assert event["perf/global/audio_seconds_per_s"] == 10
    assert event["perf/global/audio_hours_per_gpu_hour"] == 5
    assert event["perf/global/audio_frames_padding_fraction"] == 0.5
    assert event["perf/global/samples_per_s"] == 1.25
    assert event["perf/global/slowest_rank"] == 1


def test_guard_rates_weight_slots_across_ranks(tmp_path):
    training = tmp_path / "training"
    training.mkdir()
    for rank, slots in enumerate((1, 3)):
        row = dict(rank=rank, step=10, updates=10, session="new", world_size=2, samples=slots,
                   audio_seconds=10, interval_wall_s=1, batch_fetch_fraction=0, enrollment_slots=slots,
                   enrollment_guard=rank, enrollment_snr_clean=slots,
                   **{"enrollment_source/meeting/slots": slots, "enrollment_source/meeting/guard": rank})
        (training / f"performance-rank{rank}.jsonl").write_text(json.dumps(row) + "\n")
    event = collect_events(tmp_path)["global-performance:10"]
    assert event["perf/global/enrollment_guard_rate"] == event["perf/global/enrollment_source/meeting/guard_rate"] == 0.25
    assert event["perf/global/enrollment_snr_clean"] == 4
    assert "perf/global/enrollment_sir_clamp_rate" not in event


def test_custom_jsonl_indices_survive_live_polls_and_full_pass(tmp_path):
    from open_audio_llm.run_tracking import collect_metrics

    path = tmp_path / "metrics.jsonl"
    config = {"task": {"kind": "train"}, "tracking": {"metrics": [
        {"file": str(path), "format": "jsonl", "prefix": name} for name in ("first", "second")]}}
    tail = TrainingLogTail()
    path.write_text('{"value":1}\n{"value":')
    events = collect_metrics(config, tail=tail)
    assert set(events) == {"first:0", "second:0"} and not collect_metrics(config, tail=tail)
    with path.open("a") as stream:
        stream.write("2}\n")
    added = collect_metrics(config, tail=tail)
    assert set(added) == {"first:1", "second:1"}
    assert events | added == collect_metrics(config)
    path.write_text('{"value":3}\n')
    assert collect_metrics(config, tail=tail) == collect_metrics(config)


def test_parallel_trainers_keep_independent_histories_at_the_same_step(tmp_path):
    from open_audio_llm.run_tracking import collect_metrics

    training = tmp_path / "training"
    task = {"kind": "train", "executable": "env", "arguments": {"--output_dir": str(training)}}
    config = {"task": task, "tracking": {}}
    for name, loss in (("seed0", 1.2), ("seed1", 0.8), ("backup", 2.0)):
        checkpoint = training / name / "checkpoint-50"
        checkpoint.mkdir(parents=True)
        if name != "backup":
            (checkpoint.parent / "train.log").touch()
        rows = [{"step": 50, "loss": loss}, {"step": 50, "eval_loss": loss}]
        (checkpoint / "trainer_state.json").write_text(json.dumps({"log_history": rows}))
    (training / "seed1/checkpoint-100").mkdir()
    (training / "seed1/checkpoint-100/trainer_state.json").write_text('{"log_history":')
    assert collect_metrics(config) == {
        "train:seed0:50": {"global_step": 50, "train/seed0/loss": 1.2},
        "train:seed1:50": {"global_step": 50, "train/seed1/loss": 0.8},
        "validation:seed0:50": {"global_step": 50, "validation/seed0/loss": 1.2},
        "validation:seed1:50": {"global_step": 50, "validation/seed1/loss": 0.8},
    }
    tail = TrainingLogTail()
    assert collect_metrics(config, tail=tail) == collect_metrics(config)
    assert collect_metrics(config, tail=tail) == {}
    (training / "seed1/checkpoint-100/trainer_state.json").write_text('{"log_history":[{"step":100,"loss":0.7}]}')
    assert set(collect_metrics(config, tail=tail)) == {"train:seed1:100"}
    (training / "logging.jsonl").write_text('{"global_step/max_steps":"50/100","loss":0.5}\n')
    assert collect_metrics(config) == {"train:50": {"global_step": 50, "train/loss": 0.5}}


def test_plain_trainer_recovers_only_this_attempt_from_the_latest_complete_state(tmp_path):
    from open_audio_llm.run_tracking import collect_metrics

    training = tmp_path / "training"
    arguments = {"--output_dir": str(training), "--resume_from_checkpoint": str(tmp_path / "old/checkpoint-8")}
    config = {"task": {"kind": "train", "arguments": arguments}, "tracking": {}}
    rows = [{"step": 8, "loss": 1.2}, {"step": 9, "loss": 0.8, "cosine": 0.7, "norm_ratio": 0.9}]
    for step in (9, 10):
        checkpoint = training / f"checkpoint-{step}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "trainer_state.json").write_text(json.dumps({"log_history": rows}) if step == 9 else '{"log_history":')
    assert collect_metrics(config) == {
        "train:9": {"global_step": 9, "train/loss": 0.8, "train/cosine": 0.7, "train/norm_ratio": 0.9},
    }
    (training / "checkpoint-10/trainer_state.json").write_text('{"global_step": 10}')
    assert set(collect_metrics(config)) == {"train:9"}
    rows.append({"step": 10, "loss": 0.6})
    (training / "checkpoint-10/trainer_state.json").write_text(json.dumps({"log_history": rows}))
    assert set(collect_metrics(config)) == {"train:9", "train:10"}
    arguments["--resume_from_checkpoint"] = str(training / "checkpoint-9")
    assert set(collect_metrics(config)) == {"train:8", "train:9", "train:10"}
    (training / "logging.jsonl").write_text('{"global_step/max_steps":"10/10","loss":0.5}\n')
    assert collect_metrics(config) == {"train:10": {"global_step": 10, "train/loss": 0.5}}


def test_incomplete_or_failed_evaluations_are_not_uploaded(tmp_path):
    folder = tmp_path / "training/retention-evaluations/checkpoint-100"
    for task in ("sot", "asr"):
        (folder / task).mkdir(parents=True)
        (folder / task / "summary.json").write_text(json.dumps({"metrics": {"test": metric()}}))
    assert collect_events(tmp_path) == {}
    (folder / "runner-exit.json").write_text('{"returncode":1}')
    assert collect_events(tmp_path) == {}
    (folder / "runner-exit.json").write_text('{"returncode":0}')
    assert "evaluation:100" in collect_events(tmp_path)


def test_fixed_meeting_evaluation_uploads_only_after_completion(tmp_path):
    folder = tmp_path / 'training/retention-evaluations/checkpoint-500'
    folder.mkdir(parents=True)
    metrics = {'eval/aishell4/cpCER': 0.2, 'eval/asr/aishell/error_rate': 0.01}
    (folder / 'metrics.json').write_text(json.dumps(metrics))
    assert collect_events(tmp_path) == {}
    (folder / 'runner-exit.json').write_text('{"returncode":0}')
    assert collect_events(tmp_path)['evaluation:500'] == {'global_step': 500, **metrics}


def write_config(tmp_path):
    (tmp_path / "training").mkdir()
    (tmp_path / "training/args.json").write_text(json.dumps({
        "learning_rate": 1e-5, "api_key": "secret-sentinel", "model": "/private/model"}))
    (tmp_path / "training/audit-startup-rank0.json").write_text(json.dumps({
        "world_size": 2, "global_step": 100, "optimizer_steps": []}))
    (tmp_path / "train-data.yaml").write_text(json.dumps({
        "train": [{"dataset_id": "sot", "version": "v1", "split": "train",
                   "weight": 60, "exclude_speakers": ["private-person"]}],
        "objective": {"replay_kl_weight": 2}, "replay": {}, "batching": {}}))


def test_config_excludes_secrets_and_private_sample_metadata(tmp_path):
    write_config(tmp_path)
    config = run_config(tmp_path)
    assert config["learning_rate"] == 1e-5
    assert config["resume_step"] == 100 and config["optimizer_reinitialized"]
    for private in ("secret-sentinel", "/private/model", "private-person"):
        assert private not in json.dumps(config)


@pytest.mark.parametrize("provenance", [
    {"source_origin": "/frozen/source", "files": {"source/train.py": "file-digest"}},
    {"base_git_commit": "base-revision", "files": {"source/train.py": "file-digest"}},
    {"git_commit": "exact-revision", "files_sha256": {"source/train.py": "file-digest"},
     "run_files_sha256": {"track.py": "tracker-digest"}},
])
def test_frozen_provenance_does_not_require_or_invent_a_commit(tmp_path, provenance):
    import hashlib

    write_config(tmp_path)
    path = tmp_path / "source-provenance.json"
    path.write_text(json.dumps(provenance))
    config = run_config(tmp_path)
    assert config["source_git_commit"] == provenance.get("git_commit")
    assert config["source_base_git_commit"] == provenance.get("base_git_commit")
    assert config["source_file_hashes"]["source/train.py"] == "file-digest"
    assert config["source_snapshot_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    if "source_origin" in provenance:
        assert config["source_origin"] == provenance["source_origin"]


def test_restart_reads_remote_acknowledgements_before_backfill(tmp_path, monkeypatch):
    from open_audio_llm.scripts import sync_wandb

    rows = []
    run = SimpleNamespace(entity="team", project="test", id="run", url="local",
                          summary={}, define_metric=lambda *a, **k: None, log=rows.append)
    client = MagicMock()
    client.init.return_value.__enter__.return_value = run
    client.Api.return_value.run.return_value.scan_history.return_value = [{"sync_event": "train:5"}]
    monkeypatch.setitem(sys.modules, "wandb", client)
    monkeypatch.setattr(sync_wandb, "run_config", lambda root: {})
    monkeypatch.setattr(sync_wandb, "collect_events", lambda root: {
        "train:5": {"global_step": 5, "train/loss": .4},
        "train:10": {"global_step": 10, "train/loss": .3}})
    monkeypatch.setattr(sys, "argv", ["sync_wandb", "--run-dir", str(tmp_path), "--entity", "team"])
    sync_wandb.main()
    assert rows == [{"sync_event": "train:10", "global_step": 10, "train/loss": .3}]
    assert run.summary["sync_event_count"] == 2


@pytest.mark.parametrize('local_snapshot', [False, True])
def test_recovery_prefers_its_actual_snapshot_over_parent(tmp_path, local_snapshot):
    import hashlib

    write_config(tmp_path)
    parent = tmp_path / 'parent'
    parent.mkdir()
    inherited = parent / 'source-provenance.json'
    inherited.write_text(json.dumps({'git_commit': 'parent-revision',
                                    'files': {'source/train.py': 'parent-digest'}}))
    (tmp_path / 'recovery.json').write_text(json.dumps({
        'source_run': str(parent), 'source_checkpoint': str(parent / 'checkpoint-500')}))
    expected = inherited
    if local_snapshot:
        expected = tmp_path / 'source-provenance.json'
        expected.write_text(json.dumps({'base_git_commit': 'parent-revision',
                                       'files': {'source/train.py': 'local-digest'}}))
    config = run_config(tmp_path)
    assert config['parent_checkpoint'] == 'checkpoint-500'
    assert config['source_git_commit'] == (None if local_snapshot else 'parent-revision')
    assert config['source_file_hashes']['source/train.py'] == ('local-digest' if local_snapshot else 'parent-digest')
    assert config['source_snapshot_sha256'] == hashlib.sha256(expected.read_bytes()).hexdigest()
    assert config['source_origin'] == str(expected.parent / 'source')


def test_attribution_methods_must_match():
    first, second = metric(), metric()
    second["speaker_attribution"]["method"] = "different_method"
    with pytest.raises(ValueError, match="different"):
        aggregate_metrics([first, second])


def test_timestamp_aggregation_uses_segment_counts_and_keeps_seconds():
    first, second = metric(), metric()
    first['timestamps'] = dict(method='text_assignment_utterance_boundaries_v1', collar_seconds=.5,
        reference_segments=2, predicted_segments=1, matched_segments=1, within_collar_segments=1,
        boundary_absolute_error_seconds=.4)
    second['timestamps'] = dict(method='text_assignment_utterance_boundaries_v1', collar_seconds=.5,
        reference_segments=8, predicted_segments=9, matched_segments=8, within_collar_segments=5,
        boundary_absolute_error_seconds=5.)
    result = aggregate_metrics([first, second])
    assert result['timestamp_precision'] == result['timestamp_recall'] == result['timestamp_f1'] == 60
    assert result['timestamp_matched_reference_fraction'] == 90
    assert result['timestamp_boundary_mae_seconds'] == pytest.approx(.3)
    second['timestamps']['collar_seconds'] = .25
    with pytest.raises(ValueError, match='different timestamp'):
        aggregate_metrics([first, second])


def test_timestamp_reference_coverage_uses_record_counts():
    first, second = metric(), metric()
    second['utterances'] = 8
    first['timestamp_reference_coverage'] = dict(available_utterances=1, total_utterances=2, fraction=.5)
    second['timestamp_reference_coverage'] = dict(available_utterances=8, total_utterances=8, fraction=1.)
    result = aggregate_metrics([first, second])
    assert result['timestamp_reference_records'] == 9
    assert result['timestamp_total_records'] == 10
    assert result['timestamp_reference_coverage'] == 90
