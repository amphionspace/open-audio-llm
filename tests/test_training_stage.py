import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from open_audio_llm.training_stage import staged_model


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/stage_training_env.sh"


def test_model_staging_is_opt_in_and_bound_to_source(tmp_path, monkeypatch):
    monkeypatch.delenv("OAL_STAGE_DIR", raising=False)
    assert staged_model("remote/model") == "remote/model"
    monkeypatch.setenv("OAL_STAGE_DIR", str(tmp_path))
    monkeypatch.setenv("OAL_STAGE_SOURCE", str(tmp_path / "source"))
    with pytest.raises(ValueError, match="does not match"):
        staged_model(tmp_path / "other")
    (tmp_path / "failed").touch()
    with pytest.raises(RuntimeError, match="verify"):
        staged_model(tmp_path / "source")


def test_stage_environment_and_model(tmp_path):
    if not shutil.which("zstd") or sys.platform != "linux":
        pytest.skip("requires Linux and zstd")
    version = "python%d.%d" % sys.version_info[:2]
    prefix = tmp_path / "source env"
    (prefix / "bin").mkdir(parents=True)
    for name in ("python", "python3", version):
        (prefix / "bin" / name).symlink_to(sys.executable)
    packages = prefix / "lib" / version / "site-packages"
    for name in ["torch"] + [str(index) for index in range(12)]:
        (packages / name).mkdir(parents=True)
    archive = tmp_path / "archive"
    model = tmp_path / "source model"
    model.mkdir()
    weights = model / "weights"
    weights.write_text("verified")
    checksums = tmp_path / "checksums"
    command = ["bash", str(SCRIPT)]
    (prefix / "bin" / version).unlink()
    assert subprocess.run([*command, "pack", prefix, archive]).returncode != 0
    assert not archive.exists() and not list(tmp_path.glob("archive.tmp.*"))
    (prefix / "bin" / version).symlink_to(sys.executable)
    subprocess.run([*command, "pack", prefix, archive], check=True)
    checksums.write_bytes(subprocess.check_output([*command, "manifest", model]))
    launch = [*command, "run", archive, model, checksums, "-c", """
import os
from pathlib import Path
from open_audio_llm.training_stage import staged_model
local = Path(staged_model(os.environ['OAL_STAGE_SOURCE']))
assert local.parent == Path(os.environ['OAL_STAGE_DIR'])
assert (local / 'weights').read_text() == 'verified'
"""]
    env = dict(os.environ, PYTHONPATH=str(SCRIPT.parents[1] / "src"), TMPDIR=str(tmp_path))
    subprocess.run(launch, env=env, check=True, timeout=30)
    failed = subprocess.run([*launch[:-1], "raise SystemExit(37)"], env=env, timeout=30)
    assert failed.returncode == 37
    weights.write_text("changed")
    assert subprocess.run(launch, env=env, timeout=30).returncode != 0
    assert not list(tmp_path.glob("oal-train.*"))
    destination = tmp_path / "partial"
    (archive / "1.tar.zst").write_bytes(b"broken")
    assert subprocess.run([*command, "stage", archive, destination]).returncode != 0
    assert not destination.exists()
    table = archive / "SHA256SUMS"
    entries = table.read_text().splitlines()
    for invalid in (entries[1:], entries + [entries[0]], []):
        table.write_text("\n".join(invalid) + "\n")
        assert subprocess.run([*command, "stage", archive, destination]).returncode != 0
        assert not destination.exists()
