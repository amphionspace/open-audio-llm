import subprocess

import pytest

from open_audio_llm import cluster


def make_home(tmp_path, version):
    (tmp_path / ".data").mkdir()
    (tmp_path / ".data/product.yaml").write_text(f'registry_version: "{version}"\n')
    return {"sco_home": str(tmp_path)}


def fake_registry(monkeypatch, versions="versions:\n- version: \"20260930\"\n"):
    def fetch(url, timeout=60):
        if url.endswith("versions.yaml"):
            if versions is None:
                raise OSError("offline")
            return versions
        return "echo installer"
    monkeypatch.setattr(cluster, "fetch_text", fetch)


def record_runs(monkeypatch, returncode=0):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, returncode, stdout="", stderr="boom")
    monkeypatch.setattr(cluster.subprocess, "run", run)
    return calls


def test_stale_release_is_reinstalled_into_the_same_home(tmp_path, monkeypatch):
    config = make_home(tmp_path, "20260830")
    fake_registry(monkeypatch)
    calls = record_runs(monkeypatch)
    assert cluster.refresh_sco(config) is True
    command, kwargs = calls[0]
    assert command == ["sh", "-s"] and kwargs["input"] == "echo installer"
    assert kwargs["env"]["SCO_HOME"] == str(tmp_path)
    assert kwargs["env"]["SCO_DATA_HOME"] == f"{tmp_path}/.data"


def test_current_release_is_left_alone(tmp_path, monkeypatch):
    config = make_home(tmp_path, "20260930")
    fake_registry(monkeypatch)
    calls = record_runs(monkeypatch)
    assert cluster.refresh_sco(config) is False and not calls


def test_unreachable_registry_does_not_block_submission(tmp_path, monkeypatch):
    config = make_home(tmp_path, "20260830")
    fake_registry(monkeypatch, versions=None)
    calls = record_runs(monkeypatch)
    assert cluster.refresh_sco(config) is False and not calls


def test_failed_reinstall_is_reported(tmp_path, monkeypatch):
    config = make_home(tmp_path, "20260830")
    fake_registry(monkeypatch)
    record_runs(monkeypatch, returncode=1)
    with pytest.raises(RuntimeError, match="20260830 -> 20260930"):
        cluster.refresh_sco(config)


def test_refresh_waits_for_an_install_already_in_progress(tmp_path, monkeypatch):
    config = make_home(tmp_path, "20260830")
    fake_registry(monkeypatch)
    calls = record_runs(monkeypatch)
    lock = tmp_path / ".install.lock"
    lock.mkdir()

    def finish_install(seconds):
        (tmp_path / ".data/product.yaml").write_text('registry_version: "20260930"\n')
        lock.rmdir()

    monkeypatch.setattr(cluster.time, "sleep", finish_install)
    assert cluster.refresh_sco(config) is False
    assert not calls and not lock.exists()


@pytest.mark.parametrize("succeeded", [True, False])
def test_concurrent_installer_must_publish_the_requested_release(tmp_path, monkeypatch, succeeded):
    config = make_home(tmp_path, "20260830")
    fake_registry(monkeypatch)
    lock = tmp_path / ".install.lock"

    def lose_race(command, **kwargs):
        lock.mkdir()
        error = f"Error: Another SCO installation is already in progress (lock: {lock})"
        return subprocess.CompletedProcess(command, 1, stdout="", stderr=error)

    def finish_install(seconds):
        if succeeded:
            (tmp_path / ".data/product.yaml").write_text('registry_version: "20260930"\n')
        lock.rmdir()

    monkeypatch.setattr(cluster.subprocess, "run", lose_race)
    monkeypatch.setattr(cluster.time, "sleep", finish_install)
    if succeeded:
        assert cluster.refresh_sco(config) is False
    else:
        with pytest.raises(RuntimeError, match="20260830 -> 20260930"):
            cluster.refresh_sco(config)
    assert not lock.exists()


def test_refresh_leaves_a_stuck_installer_lock_intact(tmp_path, monkeypatch):
    config = make_home(tmp_path, "20260830")
    fake_registry(monkeypatch)
    calls = record_runs(monkeypatch)
    lock = tmp_path / ".install.lock"
    lock.mkdir()
    clock = iter([0, 601])
    monkeypatch.setattr(cluster.time, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError, match=r"\.install\.lock"):
        cluster.refresh_sco(config)
    assert not calls and lock.is_dir()


def test_missing_installation_is_not_created(tmp_path, monkeypatch):
    fake_registry(monkeypatch)
    calls = record_runs(monkeypatch)
    assert cluster.refresh_sco({"sco_home": str(tmp_path)}) is False and not calls


def test_job_names_start_with_the_project_prefix(tmp_path):
    config = {"tracking": {"name": "zh-demo-20261016"}}
    assert cluster.job_name(config, tmp_path / "001") == "AmphionASR-zh-demo-20261016-001"
    assert cluster.job_name({"tracking": {"name": "AmphionASR-x"}}, tmp_path / "002") == "AmphionASR-x-002"


def test_holder_counts_project_nodes_of_either_prefix_and_reads_idle_gpus():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("acp_holder", Path(__file__).parents[1] / "scripts/acp_holder.py")
    holder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(holder)
    table = (
        "| pt-a | uid | ASR-zh-demo-001 | u | 8XA800 | cluster-whai |    1 | RUNNING | P | t | NORMAL |\n"
        "|      |     | wrapped-name    |   |        |              |      |         |   |   |        |\n"
        "| pt-b | uid | supervised-tts  | u | 8XA800 | cluster-whai |    2 | RUNNING | P | t | NORMAL |\n"
        "| pt-c | uid | ASR-holder-1    | u | 8XA800 | cluster-whai |    1 | RUNNING | P | t | NORMAL |\n"
        "| pt-d | uid | AmphionASR-ts-1 | u | 8XA800 | cluster-whai |    1 | RUNNING | P | t | NORMAL |\n")
    assert holder.asr_nodes(table) == 3
    usage = "|   GPU_NUMBER    |       40       |      32       |       8       |  0 |\n"
    assert holder.idle_gpus(usage) == 8


def test_holder_names_end_in_free_and_holding_is_capped_at_three_nodes(monkeypatch):
    import importlib.util
    import sys
    from datetime import datetime, timezone
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("acp_holder", Path(__file__).parents[1] / "scripts/acp_holder.py")
    holder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(holder)
    now = datetime(2026, 11, 16, 7, 45, tzinfo=timezone.utc)
    assert holder.holder_name("ts-robust-1node", now) == "AmphionASR-ts-robust-1node-h0745-free"
    monkeypatch.setattr(sys, "argv", ["acp_holder.py", "--config", "unused.yaml", "--nodes", "4"])
    with pytest.raises(SystemExit):
        holder.main()


def test_legacy_prefix_in_tracking_name_is_rejected(tmp_path):
    keys = dict.fromkeys(cluster.REQUIRED, "x")
    config = {"cluster": {**keys, "kind": "acp", "mounts": [f"vol:{tmp_path}"]},
              "task": {"kind": "train"}, "runtime": {"distributed": True},
              "tracking": {"name": "ASR-zh-demo"}}
    with pytest.raises(ValueError, match="legacy"):
        cluster.check(config)
    config["tracking"]["name"] = "AmphionASR-zh-demo"
    cluster.check(config)


@pytest.mark.parametrize("listing", [(1, "Error: 404 page not found"), (0, ""), (0, "Error: token expired\n"),
                                     (0, "No jobs found\n")])
def test_holder_skips_the_round_when_the_job_listing_is_unusable(tmp_path, monkeypatch, listing):
    # 2026-11-04: a failed listing read as 0 nodes and submitted a third node; 9/9 agent fixes missed the exit-0 cases.
    import importlib.util
    import sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("acp_holder", Path(__file__).parents[1] / "scripts/acp_holder.py")
    holder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(holder)
    calls = []

    def run_sco(cluster, *args):
        assert cluster["sco_home"] == str(tmp_path / "sco")
        assert cluster["credentials"] == str(tmp_path / "keys.env")
        calls.append(args)
        return listing if "list" in args else (0, "|   GPU_NUMBER    |  40  |  32  |  8  |  0 |\n")

    def stop(_):
        raise StopIteration

    config = tmp_path / "train.yaml"
    config.write_text('cluster: {workspace: w, aec2: a, sco_home: {path: sco}, credentials: {path: keys.env}}\n'
                      'runtime: {python: p}\n')
    monkeypatch.setattr(holder, "run_sco", run_sco)
    monkeypatch.setattr(holder, "refresh_sco", lambda cluster: False)
    monkeypatch.setattr(holder.time, "sleep", stop)
    monkeypatch.setattr(sys, "argv", ["acp_holder.py", "--config", str(config)])
    with pytest.raises(StopIteration):
        holder.main()
    sys.argv.append("--once")
    assert holder.main() == 1
    assert len(calls) == 2 and all("list" in args for args in calls)
