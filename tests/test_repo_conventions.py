"""Repository rules that used to live only in AGENTS.md."""
import subprocess
from pathlib import Path

import yaml
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).parents[1]
# docs/guides/experiments.md: an experiment root holds only these entries.
EXPERIMENT_ROOT_ENTRIES = {"README.md", "experiment.yaml", "configs", "scripts", "tasks", "shared", "tracking"}
WANDB = {"entity": "1016097967-amphion", "project": "open-audio-llm"}
# Configs whose W&B destination was chosen explicitly (the user chose them).
WANDB_EXCEPTIONS = {
    # The published AmphionASR v4 recipe (ab43c4c) logs to its own entity.
    "examples/configs/train/amphionasr-v4-acp.yaml",
}


def tracked(*paths):
    return subprocess.run(["git", "ls-files", *paths], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.split()


def test_constraints_hold_only_canonical_pins():
    # Extras belong in the install command or optional dependencies, not in constraints.
    for path in (ROOT / "constraints").glob("*.txt"):
        for line in path.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                requirement = Requirement(line)
                assert not requirement.extras, f"{path.name}: {line}"
                assert requirement.name == requirement.name.lower(), f"{path.name}: {line}"


def test_catalog_installations_use_the_contract_revision_tested_in_ci():
    def contract(requirements):
        return next(Requirement(line) for line in requirements if line.startswith("audio-data-contract"))

    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    tested = contract((ROOT / "requirements-ci.txt").read_text().splitlines())
    assert tested.url
    assert contract((ROOT / "requirements.txt").read_text().splitlines()).url == tested.url
    assert contract(extras["data"]).url == tested.url
    assert contract(extras["lance"]) == tested


def test_catalog_examples_do_not_shadow_the_installed_contract():
    from open_audio_llm.run_config import resolve_values

    sibling = ROOT.parent / "audio-data-contract/src"
    for name in tracked("examples/configs/train/*.yaml", "examples/configs/prepare/*.yaml"):
        path = ROOT / name
        runtime = yaml.safe_load(path.read_text())["runtime"]
        paths = resolve_values(runtime.get("pythonpath", []), path.parent)
        assert str(sibling) not in paths, name


def test_experiment_roots_hold_only_the_standard_entries():
    files = [Path(f) for f in tracked("runs")]
    roots = {f.parent for f in files if len(f.parts) == 3 and f.name == "experiment.yaml"}
    for root in roots:
        entries = {f.parts[2] for f in files if len(f.parts) > 2 and f.parts[1] == root.name}
        assert entries <= EXPERIMENT_ROOT_ENTRIES, f"{root}: {sorted(entries - EXPERIMENT_ROOT_ENTRIES)}"


def test_no_build_artifacts_are_tracked():
    # Run snapshots are force-added, which bypasses .gitignore; tracked bytecode then shows as modified in every
    # checkout that runs the code. Cleaned in 76de649 (2026-10-19) and force-added again on 10-28 and 10-30.
    artifacts = [f for f in tracked() if "__pycache__/" in f or f.endswith((".pyc", ".pyo")) or ".egg-info/" in f]
    assert not artifacts, f"untrack with git rm --cached: {artifacts[:5]} ({len(artifacts)} files)"


def test_wandb_runs_go_to_the_project_entity():
    for name in tracked("runs", "examples"):
        if not name.endswith((".yaml", ".yml")) or name in WANDB_EXCEPTIONS:
            continue
        config = yaml.safe_load((ROOT / name).read_text())
        tracking = config.get("tracking") if isinstance(config, dict) else None
        for key, value in WANDB.items():
            if isinstance(tracking, dict) and key in tracking:
                assert tracking[key] == value, f"{name}: tracking.{key}"
