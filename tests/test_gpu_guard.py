import json
import os
import socket
import subprocess
import sys
import time

import pytest
import yaml

from open_audio_llm import gpu_guard
from open_audio_llm.cli import main


@pytest.fixture
def budget(tmp_path, monkeypatch):
    policy = tmp_path / "policy.yaml"
    policy.write_text(yaml.safe_dump({"hosts": [
        {"match": socket.gethostname(), "gpus": [0, 1], "cap_mib": 3000, "stop_mib": 2000}]}))
    monkeypatch.setenv("OPEN_AUDIO_LLM_GPU_POLICY", str(policy))
    monkeypatch.setattr(gpu_guard, "LEDGER", tmp_path / "ledger")
    return gpu_guard.policy()


def fake_cards(monkeypatch, held_by_tree_of=None, mib=0, used=0):
    """Cards 0 and 1 of 80 GB; every process under held_by_tree_of holds mib on card 0."""
    def cards():
        apps = {}
        if held_by_tree_of is not None:
            apps = {pid: mib for pid in gpu_guard.descendants(held_by_tree_of)}
        return {0: {"used": used, "total": 81920, "apps": apps}, 1: {"used": 0, "total": 81920, "apps": {}}}
    monkeypatch.setattr(gpu_guard, "cards", cards)


def test_unlisted_host_and_cards_are_not_checked(budget):
    assert gpu_guard.preflight([2, 3], None, budget) == []
    assert gpu_guard.policy("cluster-node-0") is None
    assert gpu_guard.guarded_gpus([0], None) == []


def test_capped_card_needs_a_declared_measured_peak(budget, monkeypatch):
    fake_cards(monkeypatch)
    assert "declare the job's measured" in gpu_guard.preflight([0], None, budget)[0]
    assert gpu_guard.preflight([0], 1500, budget) == []


def test_guarded_jobs_on_one_card_share_the_budget(budget, monkeypatch):
    fake_cards(monkeypatch)
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        gpu_guard.register(sleeper.pid, [0], 1500, budget)
        assert "already declare 1500 MiB" in gpu_guard.preflight([0], 1000, budget)[0]
        assert gpu_guard.preflight([1], 1000, budget) == []
    finally:
        sleeper.kill()
        sleeper.wait()
    assert gpu_guard.preflight([0], 1000, budget) == []  # a dead job's claim is dropped


def test_a_full_card_is_refused(budget, monkeypatch):
    fake_cards(monkeypatch, used=79000)
    assert "no room" in gpu_guard.preflight([0], 1500, budget)[0]


def test_breach_stops_the_whole_tree_including_setsid_children(budget, monkeypatch):
    job = subprocess.Popen(["bash", "-c", "setsid sleep 60 & sleep 60"], start_new_session=True)
    time.sleep(0.5)
    tree = gpu_guard.descendants(job.pid)
    assert len(tree) >= 3
    fake_cards(monkeypatch, held_by_tree_of=job.pid, mib=1500)  # 3 processes x 1500 MiB on card 0
    dog = gpu_guard.Watchdog(job.pid, [0, 1], budget)
    message = dog.check()
    assert message and "GPU 0" in message and dog.peak[0] >= 4500
    dog.terminate(grace=5)
    job.wait(timeout=10)
    time.sleep(0.2)
    assert not [p for p, s in tree.items() if gpu_guard._alive(p, s) and gpu_guard._stat(p)]


def test_cli_run_refuses_without_peak_and_returns_breach_code(budget, monkeypatch, capsys):
    fake_cards(monkeypatch)
    assert main(["gpu-guard", "run", "--gpus", "0", "--", "true"]) == 2
    fake_cards(monkeypatch, held_by_tree_of=os.getpid(), mib=2500)
    code = main(["gpu-guard", "run", "--gpus", "0", "--need-mib", "1000", "--", "sleep", "30"])
    assert code == gpu_guard.EXIT_BREACH
    assert "stopped: GPU 0" in capsys.readouterr().out
    assert not list((gpu_guard.LEDGER / "0").glob("*.json"))


def test_launcher_refuses_and_stops_capped_runs(budget, monkeypatch, tmp_path):
    script = tmp_path / "worker.py"
    script.write_text("import time\ntime.sleep(30)\n")
    config = {
        "version": 1,
        "runtime": {"python": sys.executable, "cwd": {"path": "."}, "gpus": [0]},
        "task": {"kind": "prepare", "script": {"path": "worker.py"}},
        "recording": {"attempts_dir": {"path": "tasks/prepare/attempts"}},
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(config))
    fake_cards(monkeypatch)
    assert main(["prepare", "--config", str(path)]) == 1
    status = json.loads((tmp_path / "tasks/prepare/attempts/001/status.json").read_text())
    assert "GPU memory budget" in status["error"]
    config["runtime"]["gpu_memory_mib"] = 1000
    path.write_text(yaml.safe_dump(config))
    fake_cards(monkeypatch, held_by_tree_of=os.getpid(), mib=2500)
    assert main(["prepare", "--config", str(path)]) == gpu_guard.EXIT_BREACH
    status = json.loads((tmp_path / "tasks/prepare/attempts/002/status.json").read_text())
    assert status["execution"] == "failed" and status["gpu_guard"].startswith("stopped: GPU 0")
