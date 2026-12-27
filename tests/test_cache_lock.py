import fcntl
import multiprocessing
import subprocess
import sys
import time

import pytest

from open_audio_llm import file_lock
from open_audio_llm.data import catalog_cache
from open_audio_llm.file_lock import lock_exclusive


def test_lock_waits_through_eagain_from_fuse(tmp_path, monkeypatch):
    # quarkfs reports a contended blocking flock as EAGAIN instead of waiting.
    calls = []
    real_flock = fcntl.flock

    def flock(handle, operation):
        calls.append(operation)
        if len(calls) < 3:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        return real_flock(handle, operation)

    monkeypatch.setattr(file_lock.fcntl, "flock", flock)
    monkeypatch.setattr(file_lock, "LOCK_RETRY_SECONDS", 0)
    with (tmp_path / "build.lock").open("a") as lock:
        lock_exclusive(lock)
    assert calls == [fcntl.LOCK_EX | fcntl.LOCK_NB] * 3


def test_submitter_keeps_lock_after_helper_exits_and_timeout_skips_submission(tmp_path):
    path = tmp_path / "capacity.lock"
    with path.open("a") as first, path.open("a") as second:
        subprocess.run([sys.executable, file_lock.__file__, str(first.fileno()), "--timeout", "1"],
                       pass_fds=(first.fileno(),), check=True)
        with pytest.raises(BlockingIOError):
            fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
        submit = 'set -e\n"$1" "$2" "$3" --timeout 0\necho submitted'
        command = ["bash", "-c", submit, "submit", sys.executable, file_lock.__file__, str(second.fileno())]
        blocked = subprocess.run(command, pass_fds=(second.fileno(),), capture_output=True, text=True, check=False)
        assert blocked.returncode and not blocked.stdout and "Timed out" in blocked.stderr
        fcntl.flock(first, fcntl.LOCK_UN)
        allowed = subprocess.run(command, pass_fds=(second.fileno(),), capture_output=True, text=True, check=True)
        assert allowed.stdout == "submitted\n"


def hold(path, ready, seconds):
    with open(path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready.set()
        time.sleep(seconds)


def test_lock_is_exclusive_until_holder_releases(tmp_path):
    path = tmp_path / "build.lock"
    ready = multiprocessing.Event()
    holder = multiprocessing.Process(target=hold, args=(path, ready, 1.0))
    holder.start()
    assert ready.wait(10)
    started = time.monotonic()
    with path.open("a") as lock:
        lock_exclusive(lock, timeout=10)
        waited = time.monotonic() - started
    holder.join()
    assert waited > 0.5


def test_lock_open_retries_eexist_from_concurrent_creation(tmp_path, monkeypatch):
    # quarkfs can fail a plain O_CREAT open with EEXIST when two hosts create it at once.
    attempts = []

    def flaky_open(path, mode):
        attempts.append(path)
        if len(attempts) < 3:
            raise FileExistsError(17, "File exists", str(path))
        return open(path, mode)

    monkeypatch.setattr(catalog_cache, "open", flaky_open, raising=False)
    monkeypatch.setattr(catalog_cache, "LOCK_RETRY_SECONDS", 0)
    with catalog_cache.exclusive_lock(tmp_path / "build.lock"):
        assert (tmp_path / "build.lock").exists()
    assert len(attempts) == 3


def test_source_index_publish_keeps_first_complete_build(tmp_path):
    index = catalog_cache.SourceRecordIndex.__new__(catalog_cache.SourceRecordIndex)
    index.path = tmp_path / "key"
    for name in ("a.tmp", "b.tmp"):
        staging = tmp_path / name
        staging.mkdir()
        (staging / "complete.json").write_text(name)
        index._publish(staging)
        assert not staging.exists()
    assert (index.path / "complete.json").read_text() == "a.tmp"


def test_source_index_publish_rejects_incomplete_directory(tmp_path):
    index = catalog_cache.SourceRecordIndex.__new__(catalog_cache.SourceRecordIndex)
    index.path = tmp_path / "key"
    (index.path / "partial").mkdir(parents=True)
    staging = tmp_path / "a.tmp"
    staging.mkdir()
    (staging / "complete.json").write_text("{}")
    with pytest.raises(RuntimeError, match="Incomplete index directory"):
        index._publish(staging)
    assert not staging.exists() and (index.path / "partial").exists()
