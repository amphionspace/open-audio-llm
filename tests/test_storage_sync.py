import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from open_audio_llm.cli import main
from open_audio_llm.integrations.ms_swift.checkpoint_handoff import CheckpointHandoffCallback
from open_audio_llm.integrations.ms_swift.checkpoint_upload import CheckpointUploadCallback
from open_audio_llm.run_config import command, load_config
from open_audio_llm.storage import StorageError, push


def test_storage_inspect_counts_unique_local_files_and_checks_shards(tmp_path, capsys):
    checkpoint = tmp_path / "artifacts/training/checkpoint-2000"
    checkpoint.mkdir(parents=True)
    index = {"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps(index))
    (checkpoint / "a.safetensors").write_bytes(b"data")
    cache = tmp_path / "metadata_cache"
    cache.mkdir()
    (cache / "file").write_bytes(b"data")
    (cache / "link").hardlink_to(cache / "file")
    (cache / "other").write_bytes(b"same")
    (tmp_path / "alias").symlink_to(checkpoint, target_is_directory=True)
    args = ["storage", "inspect", "--path", str(tmp_path)]
    assert main(args) == 0
    report, = json.loads(capsys.readouterr().out)
    assert report["bytes"] == {"caches": 8, "checkpoints": len(json.dumps(index)) + 4, "other": 0}
    assert report["checkpoints"][0]["state"] == "incomplete"
    assert "duplicates" not in report
    (checkpoint / "b.safetensors").write_bytes(b"weights")
    assert main([*args, "--duplicates"]) == 0
    report, = json.loads(capsys.readouterr().out)
    assert report["checkpoints"][0]["state"] == "weights_only"
    assert [entry["extra_bytes"] for entry in report["duplicates"]] == [4]


def test_checkpoint_inspection_distinguishes_training_state_from_weights(tmp_path):
    from open_audio_llm.run_inspection import checkpoint_info

    for name in ("trained.safetensors", "optimizer.pt", "scheduler.pt", "rng_state_0.pth"):
        (tmp_path / name).write_bytes(b"binary")
    state = tmp_path / "trainer_state.json"
    state.write_text('{"global_step": 2000}')
    assert checkpoint_info(tmp_path)["state"] == "resume_candidate"
    state.write_text('{"global_step":')
    assert checkpoint_info(tmp_path)["missing"] == ["trainer_state.json"]
    (tmp_path / "global_step2000").mkdir()
    assert checkpoint_info(tmp_path)["state"] == "distributed_unverified"

# Minimal stand-in for `ab --json` (AmphionBucket 0.5) on a local directory acting
# as the bucket; FAKE_AB_FAIL selects a failure mode.
FAKE_AB = r'''
import filecmp, json, os, shutil, sys
from pathlib import Path
bucket = Path(__file__).parent / "bucket"
mode = os.environ.get("FAKE_AB_FAIL")
args = sys.argv[1:]
if mode == "no-json" and "--json" in args:
    print("ab: error: unrecognized arguments: --json")
    raise SystemExit(2)
args = [arg for arg in args if arg != "--json"]
if args[0] == "--version":
    print("AmphionBucket " + ("0.4.0" if mode == "old-ab" else "0.5.0"))
    raise SystemExit(0)
def target(spec):
    return bucket / spec.split(":", 1)[1]
def result(status, source, destination, error=None):
    row = {"op": args[0], "status": status, "source": str(source), "target": destination, "bytes": 1}
    if error:
        row["error"] = error
    print(json.dumps(row, ensure_ascii=False))
def summary(error=None, **counts):
    row = {"summary": {key: counts.get(key, 0) for key in ("done", "skipped", "preview", "conflict", "failed")}}
    if error:
        row["error"] = error
    print(json.dumps(row, ensure_ascii=False))
    raise SystemExit(1 if error or counts.get("conflict") or counts.get("failed") else 0)
if args[0] == "remotes":
    print(json.dumps({"bucket": "whai", "provider": "sensecore"}))
    raise SystemExit(0)
if args[0] == "credentials":
    source = "missing" if mode == "no-credentials" else "file"
    print(json.dumps({"bucket": "whai", "profile": "sensecore", "source": source}))
    raise SystemExit(0)
if any(":" in arg and not arg.startswith("whai:") for arg in args):
    summary("远端路径应为真实桶名:path；使用 remotes 查看存储桶")
if mode == "symlinked-state" and args[0] == "push":
    print("进度 not json")
    result("failed", args[1], args[2], "不跟随符号链接: /home/u/.cache")
    summary(failed=1)
if mode in {"unreachable", "no-credentials"}:
    summary("Could not connect to the endpoint URL")
if args[0] == "ls":
    path = target(args[1])
    print("\n".join(p.name for p in path.iterdir()) if path.is_dir() else "", end="")
    raise SystemExit(0)
if args[0] == "pull":
    if not target(args[1]).is_dir():
        summary("远端文件或目录不存在（或该前缀下没有对象）")
    shutil.copytree(target(args[1]), args[2])
    summary()
source, destination, overwrite = Path(args[1]), args[2], "--overwrite" in args
if source.is_dir():
    pairs = [(p, target(destination) / p.relative_to(source)) for p in source.rglob("*")
             if p.is_file() and not p.is_symlink()]
else:
    pairs = [(source, target(destination) / source.name if destination.endswith("/") else target(destination))]
counts = {"done": 0, "skipped": 0, "conflict": 0}
for local, remote in pairs:
    spec = "whai:" + str(remote.relative_to(bucket))
    print(f"进度 {spec}")
    if remote.exists() and filecmp.cmp(local, remote, shallow=False):
        counts["skipped"] += 1
        result("skipped", local, spec)
    elif remote.exists() and not overwrite:
        counts["conflict"] += 1
        result("conflict", local, spec, "目标已存在，内容不同或无法确认一致；覆盖需 --overwrite")
    else:
        remote.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, remote)
        counts["done"] += 1
        result("done", local, spec)
summary(**counts)
'''


def fake_storage(tmp_path):
    script = tmp_path / "ab.py"
    script.write_text(FAKE_AB)
    executable = tmp_path / "ab"
    executable.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    executable.chmod(0o755)
    storage = {"executable": str(executable), "remote": "whai:open-audio-llm", "local_root": str(tmp_path)}
    return storage, tmp_path / "bucket/open-audio-llm"


def save(output, step):
    checkpoint = output / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_model.safetensors").write_text(f"weights {step}")
    (checkpoint / "optimizer.pt").write_text(f"optimizer {step}")
    (checkpoint / f"global_step{step}").mkdir()
    (checkpoint / f"global_step{step}" / "optim_states.pt").write_text("zero")
    return checkpoint


def test_checkpoints_move_to_storage_and_handoff_points_at_remote(tmp_path):
    storage, bucket = fake_storage(tmp_path)
    output = tmp_path / "runs/exp/attempt/artifacts/training"
    uploads = CheckpointUploadCallback(storage)
    handoff = CheckpointHandoffCallback(tmp_path / "handoff.json", base_model="base",
                                        tuner_type="lora", uploads=uploads)
    args = SimpleNamespace(output_dir=str(output))
    state = SimpleNamespace(is_world_process_zero=True, best_model_checkpoint=None)
    for step in (1, 2):
        save(output, step)
        state.global_step = step
        uploads.on_save(args, state, None)
        handoff.on_save(args, state, None)
    for callback in (uploads, handoff):
        callback.on_train_end(args, state, None)

    remote = bucket / "runs/exp/attempt/artifacts/training"
    assert (remote / "checkpoint-1/adapter_model.safetensors").read_text() == "weights 1"
    assert not (remote / "checkpoint-1/optimizer.pt").exists()
    assert not (remote / "checkpoint-1/global_step1").exists()
    assert (remote / "checkpoint-2/optimizer.pt").read_text() == "optimizer 2"
    assert (remote / "checkpoint-2/global_step2/optim_states.pt").exists()
    assert not list(output.glob("checkpoint-*"))
    saved = json.loads((tmp_path / "handoff.json").read_text())
    assert saved["schema_version"] == 2
    assert saved["checkpoint_remote"] == "whai:open-audio-llm/runs/exp/attempt/artifacts/training/checkpoint-2"
    records = json.loads((output / "storage-uploads.json").read_text())
    assert [r["resume_state"] for r in records] == [False, False, True]


@pytest.mark.parametrize("interrupted_file", ["status.json", "README.md"])
def test_cpu_finalization_keeps_local_state_until_verified(tmp_path, monkeypatch, interrupted_file):
    from open_audio_llm import cli

    storage, bucket = fake_storage(tmp_path)
    path = recipe(tmp_path, storage)
    attempt = tmp_path / "runs/prepare/attempts/001"
    training = attempt / "artifacts/training"
    checkpoint = save(training, 2)
    handoff = attempt / "artifacts/delivery.json"
    (attempt / "logs").mkdir()
    config = load_config(path, attempt)
    config["storage"]["defer_final"] = True
    config["task"]["arguments"] = {"--checkpoint_handoff": str(handoff)}
    callback = CheckpointUploadCallback(config["storage"])
    delivery = CheckpointHandoffCallback(handoff, base_model="base", tuner_type="lora", uploads=callback)
    args = SimpleNamespace(output_dir=str(training))
    state = SimpleNamespace(is_world_process_zero=True, best_model_checkpoint=None, global_step=2, max_steps=2)
    monkeypatch.setattr(cli, "now", lambda: "this-run")
    monkeypatch.setenv("OPEN_AUDIO_LLM_TRAINING_SESSION", "this-run")
    for handler in (callback, delivery):
        handler.on_save(args, state, None)
        handler.on_train_end(args, state, None)
    assert cli.execute(config, attempt) == 0
    assert not bucket.exists() and json.loads(handoff.read_text())["checkpoint_remote"] is None
    assert cli.read_status(attempt)["storage"]["pending_checkpoint"] == "checkpoint-2"
    finalize = ["storage", "finalize", "--config", str(path)]
    optimizer = checkpoint / "optimizer.pt"
    optimizer.rename(checkpoint / "moved")
    assert main(finalize) == 2 and not bucket.exists()
    (checkpoint / "moved").rename(optimizer)
    monkeypatch.setenv("FAKE_AB_FAIL", "unreachable")
    assert main(finalize) == 1 and optimizer.is_file()
    assert cli.read_status(attempt)["storage"]["pending_checkpoint"] == "checkpoint-2"
    monkeypatch.delenv("FAKE_AB_FAIL")

    def interrupt_upload(source, *args, **kwargs):
        if source.name == interrupted_file:
            raise SystemExit("interrupted")
        return push(source, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cli, "push", interrupt_upload)
        with pytest.raises(SystemExit, match="interrupted"):
            main(finalize)
    assert optimizer.is_file()
    assert cli.read_status(attempt)["storage"]["pending_checkpoint"] == "checkpoint-2"
    assert main(finalize) == 0 and not checkpoint.exists()
    assert (bucket / optimizer.relative_to(tmp_path)).read_text() == "optimizer 2"
    assert json.loads(handoff.read_text())["checkpoint_remote"].endswith("/checkpoint-2")
    assert "pending_checkpoint" not in cli.read_status(attempt)["storage"]
    remote = bucket / attempt.relative_to(tmp_path)
    for name in ("status.json", "README.md", "artifacts/delivery.json"):
        assert (remote / name).read_bytes() == (attempt / name).read_bytes()
    assert main(finalize) == 0


def test_deferred_final_does_not_archive_best_optimizer(tmp_path):
    storage, bucket = fake_storage(tmp_path)
    output = tmp_path / "training"
    callback = CheckpointUploadCallback({**storage, "defer_final": True})
    args = SimpleNamespace(output_dir=str(output))
    best = save(output, 1)
    state = SimpleNamespace(is_world_process_zero=True, best_model_checkpoint=str(best), global_step=1, max_steps=2)
    callback.on_save(args, state, None)
    final = save(output, 2)
    state.global_step = 2
    callback.on_save(args, state, None)
    callback.on_train_end(args, state, None)
    assert not best.exists() and (bucket / "training/checkpoint-1/adapter_model.safetensors").is_file()
    assert not (bucket / "training/checkpoint-1/optimizer.pt").exists()
    assert (final / "optimizer.pt").is_file() and not (bucket / "training/checkpoint-2").exists()


def test_failed_upload_keeps_local_checkpoint(tmp_path, monkeypatch):
    storage, _ = fake_storage(tmp_path)
    monkeypatch.setenv("FAKE_AB_FAIL", "unreachable")
    output = tmp_path / "training"
    uploads = CheckpointUploadCallback(storage)
    handoff = CheckpointHandoffCallback(tmp_path / "handoff.json", base_model="base",
                                        tuner_type="full", uploads=uploads)
    args = SimpleNamespace(output_dir=str(output))
    state = SimpleNamespace(is_world_process_zero=True, best_model_checkpoint=None, global_step=1)
    save(output, 1)
    uploads.on_save(args, state, None)
    handoff.on_save(args, state, None)
    for callback in (uploads, handoff):
        callback.on_train_end(args, state, None)
    assert (output / "checkpoint-1/optimizer.pt").exists()
    assert json.loads((tmp_path / "handoff.json").read_text())["checkpoint_remote"] is None
    problem = json.loads((output / "storage-uploads.json").read_text())[0]["problem"]
    assert problem["cause"] == "bucket-unreachable"
    assert "Could not connect" in problem["evidence"]


@pytest.mark.parametrize("automatic", [True, False])
def test_checkpoint_cleanup_preserves_native_training_events(tmp_path, automatic):
    from open_audio_llm.run_tracking import collect_metrics

    storage, _ = fake_storage(tmp_path)
    attempt = tmp_path / "runs/prepare/attempts/001"
    output = attempt / "artifacts/training"
    config = {"task": {"kind": "train", "arguments": {
        "--output_dir": str(output), "--resume_from_checkpoint": str(tmp_path / "old/checkpoint-8"),
    }}, "tracking": {}}
    uploads = CheckpointUploadCallback(storage)
    args = SimpleNamespace(output_dir=str(output))
    state = SimpleNamespace(is_world_process_zero=True, best_model_checkpoint=None)
    rows = [{"step": 8, "loss": 2.0}]
    for step in (9, 10):
        checkpoint = save(output, step)
        rows.append({"step": step, "loss": 1.0, "cosine": 0.7})
        (checkpoint / "trainer_state.json").write_text(json.dumps({"log_history": rows}))
        if automatic:
            state.global_step = step
            uploads.on_save(args, state, None)
    expected = collect_metrics(config)
    assert set(expected) == {"train:9", "train:10"}
    if automatic:
        uploads.on_train_end(args, state, None)
    else:
        (attempt / "status.json").write_text(json.dumps({"execution": "completed"}))
        path = recipe(tmp_path, storage)
        assert main(["storage", "sync", "--config", str(path), "--attempt", str(attempt)]) == 0
    assert not list(output.glob("checkpoint-*"))
    assert collect_metrics(config) == expected
    older = save(output, 9)
    (older / "trainer_state.json").write_text(json.dumps({"log_history": rows[:-1]}))
    assert collect_metrics(config) == expected
    newer = save(output, 11)
    rows.append({"step": 11, "loss": 0.5})
    (newer / "trainer_state.json").write_text(json.dumps({"log_history": rows}))
    assert set(collect_metrics(config)) == {*expected, "train:11"}


@pytest.mark.parametrize("case, cause", [
    ("missing-ab", "ab-missing"),
    ("other-bucket", "bucket-not-configured"),
    ("conflict", "remote-conflict"),
    ("unreachable", "bucket-unreachable"),
    ("symlinked-state", "transfer-failed"),
    ("no-credentials", "credentials-missing"),
    ("no-json", "ab-no-json"),
])
def test_push_failures_report_their_cause(tmp_path, monkeypatch, case, cause):
    storage, bucket = fake_storage(tmp_path)
    source = tmp_path / "result.json"
    source.write_text("new")
    destination = "whai:open-audio-llm/runs/"
    if case == "missing-ab":
        storage["executable"] = str(tmp_path / "absent-ab")
    elif case == "other-bucket":
        destination = "elsewhere:runs/"
    elif case == "conflict":
        (bucket / "runs").mkdir(parents=True)
        (bucket / "runs/result.json").write_text("old")
    else:
        monkeypatch.setenv("FAKE_AB_FAIL", case)
    with pytest.raises(StorageError) as error:
        push(source, destination, storage)
    assert error.value.problem["cause"] == cause
    if case == "symlinked-state":
        assert error.value.problem["detail"].endswith("不跟随符号链接: /home/u/.cache")
    if case == "conflict":
        assert "whai:open-audio-llm/runs/result.json" in error.value.problem["evidence"]


def test_restore_reports_missing_remote_and_failed_sync_is_recorded(tmp_path, monkeypatch, capsys):
    storage, _ = fake_storage(tmp_path)
    path = recipe(tmp_path, storage, restore=[{"path": "runs/train/checkpoint-5"}])
    assert main(["prepare", "--config", str(path)]) == 1
    status = json.loads((tmp_path / "runs/prepare/attempts/001/status.json").read_text())
    assert "remote-missing" in status["error"]
    monkeypatch.setenv("FAKE_AB_FAIL", "unreachable")
    assert main(["prepare", "--config", str(path)]) == 1
    status = json.loads((tmp_path / "runs/prepare/attempts/002/status.json").read_text())
    assert status["storage"]["problem"]["cause"] == "bucket-unreachable"
    assert "bucket-unreachable" in (tmp_path / "runs/prepare/attempts/002/README.md").read_text()
    assert "对象存储：同步有问题" in capsys.readouterr().err


def recipe(tmp_path, storage, **extra):
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import sys\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(str(Path(sys.argv[2]).exists()))\n"
    )
    config = {
        "version": 1,
        "runtime": {"python": sys.executable, "cwd": {"path": "."}, "gpus": []},
        "task": {"kind": "prepare", "script": {"path": "worker.py"},
                 "positional": [{"path": "{attempt}/artifacts/seen.txt"}, {"path": "runs/train/checkpoint-5"}]},
        "storage": {**storage, **extra},
        "recording": {"attempts_dir": {"path": "runs/prepare/attempts"}},
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_execution_restores_inputs_and_mirrors_the_record(tmp_path):
    storage, bucket = fake_storage(tmp_path)
    (bucket / "runs/train/checkpoint-5").mkdir(parents=True)
    (bucket / "runs/train/checkpoint-5/model.safetensors").write_text("w")
    path = recipe(tmp_path, storage, restore=[{"path": "runs/train/checkpoint-5"}])
    assert main(["prepare", "--config", str(path)]) == 0
    attempt = tmp_path / "runs/prepare/attempts/001"
    assert (attempt / "artifacts/seen.txt").read_text() == "True"
    assert not (tmp_path / "runs/train/checkpoint-5").exists()
    status = json.loads((attempt / "status.json").read_text())
    assert status["storage"]["remote"] == "whai:open-audio-llm/runs/prepare/attempts/001"
    remote = bucket / "runs/prepare/attempts/001"
    assert (remote / "artifacts/seen.txt").read_text() == "True"
    assert json.loads((remote / "status.json").read_text())["storage"] == status["storage"]


def test_restore_failure_does_not_remove_a_concurrent_local_copy(tmp_path, monkeypatch):
    from open_audio_llm import storage

    settings, _ = fake_storage(tmp_path)
    target = tmp_path / "runs/train/checkpoint-5"
    path = recipe(tmp_path, settings, restore=[{"path": str(target)}])
    transfer = storage.transfer

    def fail_download(command):
        if "pull" not in command:
            return transfer(command)
        destination = Path(command[-1])
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "partial").touch()
        target.mkdir(parents=True, exist_ok=True)
        (target / "local").write_text("keep")
        raise OSError("download interrupted")

    monkeypatch.setattr(storage, "transfer", fail_download)
    assert main(["prepare", "--config", str(path)]) == 1
    assert (target / "local").read_text() == "keep"
    assert not (target / "partial").exists()
    assert not (target.parent / ".checkpoint-5.restore.active").exists()


def test_overlapping_restores_keep_the_copy_without_cross_host_flock(tmp_path, monkeypatch):
    import fcntl
    from contextlib import ExitStack
    from open_audio_llm import storage

    monkeypatch.setattr(fcntl, "flock", lambda *args: None)
    settings, bucket = fake_storage(tmp_path)
    target = tmp_path / "runs/train/checkpoint-5"
    save(bucket / "runs/train", 5)
    with ExitStack() as first, ExitStack() as second:
        assert first.enter_context(storage.restored_input(target, settings))
        monkeypatch.setattr(storage, "pull", lambda *args: pytest.fail("duplicate download"))
        assert second.enter_context(storage.restored_input(target, settings))
        first.close()
        assert (target / "optimizer.pt").read_text() == "optimizer 5"
    assert not target.exists()
    save(tmp_path / "runs/train", 5)
    with storage.restored_input(target, settings) as managed:
        assert not managed
    assert (target / "optimizer.pt").is_file()


def test_restore_readers_wait_for_publication_without_cross_host_flock(tmp_path, monkeypatch):
    import fcntl
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from open_audio_llm import storage

    settings, _ = fake_storage(tmp_path)
    target = tmp_path / "runs/train/checkpoint-5"
    downloading, waiting, published, joined = Event(), Event(), Event(), Event()

    def download(source, staging, config):
        staging.mkdir()
        downloading.set()
        assert waiting.wait(5)
        (staging / "weights").touch()

    def first_reader():
        with storage.restored_input(target, settings):
            published.set()
            assert joined.wait(5)

    def wait_for_publication(seconds):
        assert not target.exists()
        waiting.set()
        assert published.wait(5)

    monkeypatch.setattr(fcntl, "flock", lambda *args: None)
    monkeypatch.setattr(storage, "pull", download)
    monkeypatch.setattr(storage, "time", SimpleNamespace(monotonic=lambda: 0, sleep=wait_for_publication))
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(first_reader)
        assert downloading.wait(5)
        with storage.restored_input(target, settings):
            joined.set()
            first.result(timeout=5)
            assert (target / "weights").exists()
    assert not target.exists()


def test_restore_cleanup_leaves_a_replaced_directory_alone(tmp_path):
    from open_audio_llm.storage import restored_input

    settings, bucket = fake_storage(tmp_path)
    target = tmp_path / "runs/train/checkpoint-5"
    save(bucket / "runs/train", 5)
    with restored_input(target, settings):
        target.rename(target.with_name("previous"))
        target.mkdir()
        (target / "local").touch()
    assert (target / "local").exists()


@pytest.mark.parametrize("with_checkpoint", [False, True])
def test_storage_sync_rejects_empty_config_before_overwriting_backup(tmp_path, capsys, with_checkpoint):
    storage, bucket = fake_storage(tmp_path)
    path = recipe(tmp_path, storage)
    attempt = tmp_path / "runs/prepare/attempts/001"
    attempt.mkdir(parents=True)
    (attempt / "status.json").write_text('{"execution": "failed"}')
    (attempt / "effective.yaml").touch()
    backup = bucket / attempt.relative_to(tmp_path) / "effective.yaml"
    backup.parent.mkdir(parents=True)
    backup.write_text(path.read_text())
    if with_checkpoint:
        save(attempt / "artifacts/training", 7)

    code = main(["storage", "sync", "--config", str(path), "--attempt", str(attempt)])
    assert backup.read_text() == path.read_text()
    assert code == 2 and "effective.yaml" in capsys.readouterr().err
    assert not (backup.parent / "status.json").exists()
    if with_checkpoint:
        assert (attempt / "artifacts/training/checkpoint-7/optimizer.pt").is_file()


def test_storage_sync_preserves_historical_parameters_only_record(tmp_path):
    storage, bucket = fake_storage(tmp_path)
    path = recipe(tmp_path, storage)
    attempt = tmp_path / "runs/prepare/attempts/001"
    attempt.mkdir(parents=True)
    (attempt / "status.json").write_text('{"execution": "completed"}')
    saved = "version: 1\nparameters:\n  seed: 7\n"
    (attempt / "effective.yaml").write_text(saved)
    assert main(["storage", "sync", "--config", str(path), "--attempt", str(attempt)]) == 0
    assert (bucket / attempt.relative_to(tmp_path) / "effective.yaml").read_text() == saved


def test_storage_sync_leaves_a_replacement_after_upload(tmp_path, monkeypatch):
    from open_audio_llm import cli

    storage, bucket = fake_storage(tmp_path)
    path = recipe(tmp_path, storage)
    attempt = tmp_path / "runs/prepare/attempts/001"
    target = save(attempt / "artifacts/training", 5)
    (attempt / "status.json").write_text('{"execution": "completed"}')

    def replace_after_push(source, *args, **kwargs):
        result = push(source, *args, **kwargs)
        if source == attempt:
            target.rename(tmp_path / "previous")
            target.mkdir()
            (target / "new").touch()
        return result

    monkeypatch.setattr(cli, "push", replace_after_push)
    assert main(["storage", "sync", "--config", str(path), "--attempt", str(attempt)]) == 0
    assert (bucket / target.relative_to(tmp_path) / "optimizer.pt").is_file()
    assert (target / "new").exists()


def test_storage_sync_leaves_active_restored_checkpoint_to_its_readers(tmp_path, capsys):
    from open_audio_llm.storage import restored_input

    storage, bucket = fake_storage(tmp_path)
    path = recipe(tmp_path, storage)
    attempt = tmp_path / "runs/prepare/attempts/001"
    attempt.mkdir(parents=True)
    (attempt / "status.json").write_text('{"execution": "completed"}')
    remote = bucket / attempt.relative_to(tmp_path)
    save(remote / "artifacts/training", 5)
    target = attempt / "artifacts/training/checkpoint-5"
    with restored_input(target, storage):
        assert main(["storage", "sync", "--config", str(path), "--attempt", str(attempt)]) == 2
        assert "checkpoint-5" in capsys.readouterr().err
        assert (target / "optimizer.pt").is_file()
        assert not (remote / "status.json").exists()
    assert not target.exists()


@pytest.mark.parametrize("denied", ["adapter_model.safetensors", "global_step5"])
def test_storage_sync_rejects_unreadable_checkpoint_before_upload(tmp_path, capsys, denied):
    import os

    storage, bucket = fake_storage(tmp_path)
    path = recipe(tmp_path, storage)
    attempt = tmp_path / "runs/prepare/attempts/001"
    target = save(attempt / "artifacts/training", 5)
    (attempt / "status.json").write_text('{"execution": "failed"}')
    blocked = target / denied
    mode = blocked.stat().st_mode
    blocked.chmod(0)
    try:
        if os.access(blocked, os.R_OK):
            pytest.skip("user can read files with mode 000")
        assert main(["storage", "sync", "--config", str(path), "--attempt", str(attempt)]) == 2
        assert denied in capsys.readouterr().err
        assert not bucket.exists()
        assert (target / "optimizer.pt").is_file()
    finally:
        blocked.chmod(mode)


@pytest.mark.parametrize("restricted", ["training", "training/checkpoint-5/global_step5"])
def test_storage_sync_requires_cleanup_access_before_pruning_any_checkpoint(tmp_path, capsys, restricted):
    import os

    storage, bucket = fake_storage(tmp_path)
    path = recipe(tmp_path, storage)
    attempt = tmp_path / "runs/prepare/attempts/001"
    artifacts = attempt / "artifacts"
    first = save(artifacts / "training", 4)
    last = save(artifacts / "training", 5)
    (attempt / "status.json").write_text('{"execution": "completed"}')
    directory = artifacts / restricted
    mode = directory.stat().st_mode
    directory.chmod(0o555)
    try:
        if os.access(directory, os.W_OK):
            pytest.skip("user can write to read-only directories")
        assert main(["storage", "sync", "--config", str(path), "--attempt", str(attempt)]) == 2
        assert str(directory) in capsys.readouterr().err
        assert not bucket.exists()
        assert (first / "optimizer.pt").is_file()
        assert (last / "adapter_model.safetensors").is_file()
    finally:
        directory.chmod(mode)


@pytest.mark.parametrize("kind", ["prepare", "train"])
def test_storage_sync_uploads_attempt_then_drops_local_checkpoints(tmp_path, kind):
    storage, bucket = fake_storage(tmp_path)
    path = recipe(tmp_path, storage)
    attempt = tmp_path / "runs/prepare/attempts/001"
    if kind == "train":
        config = yaml.safe_load(path.read_text())
        config.update(task={"kind": "train", "module": "trainer"}, tracking={"enabled": True})
        path.write_text(yaml.safe_dump(config))
        with pytest.raises(ValueError, match="Evidence gate"):
            load_config(path, attempt)
    attempt.mkdir(parents=True)
    (attempt / "status.json").write_text(json.dumps({"execution": "failed"}))
    save(attempt / "artifacts/training", 7)
    assert main(["storage", "sync", "--config", str(path), "--attempt", str(attempt)]) == 0
    remote = bucket / "runs/prepare/attempts/001/artifacts/training/checkpoint-7"
    assert (remote / "optimizer.pt").read_text() == "optimizer 7"
    assert not (attempt / "artifacts/training/checkpoint-7").exists()


@pytest.mark.parametrize("failed_file, recorded", [
    (None, False), (None, True), ("delivery.json", True), ("status.json", True), ("README.md", True),
])
def test_storage_retry_publishes_handoff_before_cleanup(tmp_path, monkeypatch, failed_file, recorded):
    from open_audio_llm import cli

    storage, bucket = fake_storage(tmp_path)
    path = recipe(tmp_path, storage)
    attempt = tmp_path / "runs/prepare/attempts/001"
    output = attempt / "artifacts/training"
    save(output, 7)
    checkpoint = output / "checkpoint-7"
    handoff = attempt / "artifacts/delivery.json"
    delivery = {"checkpoint": str(checkpoint), "checkpoint_remote": None,
                "selection": "final", "global_step": 7}
    cli.write_json(handoff, {**delivery, "schema_version": 2, "base_model": "base"})
    status = {"execution": "completed"}
    if recorded:
        status["checkpoint_handoff"] = delivery
    cli.write_json(attempt / "status.json", status)
    effective = load_config(path, attempt)
    effective["task"]["arguments"] = {"--checkpoint_handoff": str(handoff)}
    (attempt / "effective.yaml").write_text(yaml.safe_dump(effective))
    error = {"cause": "bucket-unreachable", "detail": "offline"}
    cli.write_json(output / "storage-uploads.json", [{"checkpoint": str(checkpoint), "problem": error}])

    def fail_record(source, *args, **kwargs):
        if source.name == failed_file:
            raise StorageError(error)
        return push(source, *args, **kwargs)

    command_args = ["storage", "sync", "--config", str(path), "--attempt", str(attempt)]
    if failed_file:
        with monkeypatch.context() as patch:
            patch.setattr(cli, "push", fail_record)
            assert main(command_args) == 1
        assert (checkpoint / "optimizer.pt").is_file()
        failed = json.loads((attempt / "status.json").read_text())
        assert failed["storage"]["problem"] == error and "synced" not in failed["storage"]
    assert main(command_args) == 0
    assert not checkpoint.exists()
    if failed_file is None:
        assert main(command_args) == 0
    remote = bucket / attempt.relative_to(tmp_path)
    assert (remote / checkpoint.relative_to(attempt) / "optimizer.pt").is_file()
    location = "whai:open-audio-llm/runs/prepare/attempts/001/artifacts/training/checkpoint-7"
    for root in (attempt, remote):
        payload = json.loads((root / "artifacts/delivery.json").read_text())
        assert payload["checkpoint_remote"] == location and payload["base_model"] == "base"
        status = json.loads((root / "status.json").read_text())
        assert status["checkpoint_handoff"]["checkpoint_remote"] == location
        assert "checkpoint_problems" not in status["storage"]
        assert location in (root / "README.md").read_text()


def test_storage_sync_waits_for_acp_before_deleting_a_queued_checkpoint(tmp_path, monkeypatch, capsys):
    from open_audio_llm import cluster

    storage, bucket = fake_storage(tmp_path)
    path = recipe(tmp_path, storage)
    attempt = tmp_path / "runs/prepare/attempts/001"
    checkpoint = save(attempt / "artifacts/training", 7)
    record = attempt / "status.json"
    status = {"execution": "submitted", "cluster": {"kind": "acp", "job": "pt-queued"}}
    record.write_text(json.dumps(status))
    job = {"job": "pt-queued", "acp_state": "STARTING"}
    monkeypatch.setattr(cluster, "job_status", lambda config, prior: job)
    args = ["storage", "sync", "--config", str(path), "--attempt", str(attempt)]
    assert main(args) == 2
    assert "pt-queued" in capsys.readouterr().err
    assert json.loads(record.read_text()) == status
    assert checkpoint.exists() and not bucket.exists()
    job["acp_state"] = "SUSPENDED"
    assert main(args) == 0
    assert not checkpoint.exists()
    assert (bucket / checkpoint.relative_to(tmp_path) / "optimizer.pt").is_file()


def test_sync_reports_only_unresolved_checkpoint_uploads(tmp_path):
    from open_audio_llm import cli

    storage, _ = fake_storage(tmp_path)
    attempt = tmp_path / "attempt"
    output = attempt / "artifacts/training"
    output.mkdir(parents=True)
    first, last = str(output / "checkpoint-1"), str(output / "checkpoint-2")
    error = {"cause": "bucket-unreachable", "detail": "offline"}
    cli.write_json(output / "storage-uploads.json", [
        {"checkpoint": first, "problem": error},
        {"checkpoint": last, "problem": error},
        {"checkpoint": last, "resume_state": True, "transfers": []},
    ])
    status = {"execution": "completed"}
    assert not cli.sync_attempt(attempt, storage, status)
    assert status["storage"]["checkpoint_problems"] == [{"checkpoint": first, "problem": error}]


def test_training_command_receives_storage_from_yaml(tmp_path):
    storage, _ = fake_storage(tmp_path)
    config = {
        "version": 1,
        "runtime": {"python": "python", "cwd": {"path": "."}, "distributed": {"processes": 1, "port": 1}},
        "task": {"kind": "train", "module": "trainer"},
        "storage": storage,
        "tracking": {"enabled": True},
        "evidence": {"waiver": "unit test of the trainer arguments only"},
    }
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config))
    cmd = command(load_config(path))
    assert json.loads(cmd[cmd.index("--storage_sync") + 1]) == storage
    config["storage"]["defer_final"] = True
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="defer_final"):
        load_config(path)
    config["task"].update(module="open_audio_llm.integrations.ms_swift.train",
                          arguments={"--output_dir": {"path": "{attempt}/artifacts/training"}})
    path.write_text(yaml.safe_dump(config))
    cmd = command(load_config(path, tmp_path / "001"))
    assert json.loads(cmd[cmd.index("--storage_sync") + 1])["defer_final"] is True


def test_readme_shows_the_delivered_checkpoint_location(tmp_path):
    storage, _ = fake_storage(tmp_path)
    handoff = tmp_path / "handoff.json"
    handoff.write_text(json.dumps({
        "checkpoint": "/local/checkpoint-30", "selection": "final", "global_step": 30,
        "checkpoint_remote": "whai:open-audio-llm/runs/train/checkpoint-30",
    }))
    path = recipe(tmp_path, storage)
    config = yaml.safe_load(path.read_text())
    config["task"]["arguments"] = {"--checkpoint_handoff": {"path": str(handoff)}}
    path.write_text(yaml.safe_dump(config))
    (tmp_path / "runs/train/checkpoint-5").mkdir(parents=True)
    assert main(["prepare", "--config", str(path)]) == 0
    attempt = tmp_path / "runs/prepare/attempts/001"
    status = json.loads((attempt / "status.json").read_text())
    assert status["checkpoint_handoff"]["checkpoint_remote"] == "whai:open-audio-llm/runs/train/checkpoint-30"
    assert "交付 checkpoint（final，step 30）：`whai:open-audio-llm/runs/train/checkpoint-30`" in (attempt / "README.md").read_text()


@pytest.mark.parametrize("mode, message", [
    ("old-ab", "AmphionBucket >= 0.5.0 is required"),
    ("no-credentials", "ab has no bucket whai with credentials"),
])
def test_task_refuses_to_start_without_usable_storage(tmp_path, monkeypatch, mode, message):
    storage, _ = fake_storage(tmp_path)
    monkeypatch.setenv("FAKE_AB_FAIL", mode)
    path = recipe(tmp_path, storage)
    assert main(["prepare", "--config", str(path)]) == 1
    attempt = tmp_path / "runs/prepare/attempts/001"
    status = json.loads((attempt / "status.json").read_text())
    assert message in status["error"]
    assert not (attempt / "artifacts/seen.txt").exists()
