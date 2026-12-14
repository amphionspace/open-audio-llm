import importlib.util
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


def test_same_name_waits_for_the_previous_script_and_clears_its_exit_code(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("acp_dev_runner", Path(__file__).parents[1] / "scripts/acp_dev_runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    inbox = tmp_path / "inbox/job.sh"
    inbox.parent.mkdir()
    inbox.write_text("first")
    running = tmp_path / "running/job.sh"
    log = tmp_path / "logs/job.log"
    done = tmp_path / "done/job.exit"
    first = Mock(returncode=3)
    first.poll.side_effect = [None, None, 3]
    second = Mock(returncode=0)
    second.poll.side_effect = [None, 0]
    start = Mock(side_effect=[first, second])

    def checks():
        inbox.write_text("second")
        log.write_text("still running")
        yield
        assert start.call_count == 1
        assert inbox.read_text() == "second"
        assert running.read_text() == "first"
        assert log.read_text() == "still running"
        yield
        assert done.read_text() == "3\n"
        yield
        assert start.call_count == 2
        assert running.read_text() == "second"
        assert not done.exists()
        yield
        assert done.read_text() == "0\n"
        raise SystemExit(0)

    rounds = checks()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["acp_dev_runner.py", "."])
    monkeypatch.setattr(runner.subprocess, "Popen", start)
    monkeypatch.setattr(runner, "time", Mock(sleep=lambda seconds: next(rounds)))
    with pytest.raises(SystemExit) as stopped:
        runner.main()
    assert stopped.value.code == 0
    assert start.call_args.args[0] == ["bash", str(running)]
