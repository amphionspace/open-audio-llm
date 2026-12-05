import json
import subprocess

import pytest
import yaml

from open_audio_llm import recipe as module
from open_audio_llm.recipe import Builder, data_refs, declaration_index, with_sources

ENTRIES = [
    {"dataset_id": "src_a", "version": "v1", "provenance": {}},
    {"dataset_id": "pool", "version": "base", "provenance": {"sources": ["src_a:v1", "free text source"]}},
    {"dataset_id": "pool", "version": "base-punc", "provenance": {"sources": ["pool@base"]}},
]


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def adc(tmp_path):
    root = tmp_path / "adc"
    (root / "catalog").mkdir(parents=True)
    (root / "catalog" / "pool.yaml").write_text(yaml.safe_dump(ENTRIES))
    git(root, "init", "-q")
    git(root, "-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "catalog")
    return root


def test_data_refs_and_upstream_closure(adc):
    config = {"train": [{"dataset_id": "pool", "version": "base-punc", "online_mix": {"x": 1}}],
              "interference_sources": [{"dataset_id": "src_a", "version": "v1"}]}
    refs = data_refs(config)
    assert refs == {("pool", "base-punc"), ("src_a", "v1")}
    index = declaration_index(adc / "catalog")
    assert with_sources(refs, index) == {("pool", "base-punc"), ("pool", "base"), ("src_a", "v1")}


def write_spec(tmp_path, adc):
    work = tmp_path / "exp"
    work.mkdir()
    (work / "run.yaml").write_text("steps: 10\n")
    (work / "data.yaml").write_text(yaml.safe_dump({"train": [{"dataset_id": "pool", "version": "base-punc"}]}))
    (work / "freeze.txt").write_text("torch==2.5\n")
    (work / "ts-data.md").write_text("# TS 数据\n")
    attempt = work / "attempt"
    attempt.mkdir()
    (attempt / "status.json").write_text(json.dumps({"execution": "completed", "exit_code": 0}))
    spec = {
        "recipe_id": "fixture-r1", "title": "合成", "summary": "一个阶段", "framework": "open-audio-llm",
        "output_dir": "build/fixture-r1",
        "adc": {"repo": "https://example.invalid/adc.git", "checkout": str(adc)},
        "methods": {"ts-data": "ts-data.md"},
        "stages": [{
            "id": "stage1", "title": "阶段 1", "goal": "训练", "methods": ["ts-data"],
            "init": {"pretrained": "Org/Model", "revision": "abc"},
            "code": [{"repo": "https://example.invalid/oal.git", "commit": "a" * 40, "checkout": "."}],
            "environment": {"python": "3.12", "freeze_file": "freeze.txt"},
            "entry": {"command": "open-audio-llm train --config stage1/run.yaml", "files": {"stage1/run.yaml": "run.yaml"}},
            "data": {"configs": {"stage1/data.yaml": "data.yaml"}, "summary": [{"label": "池", "detail": "1 个"}]},
            "params": {"steps": 10}, "evidence": {"doc": "README.md"}, "attempt_dir": "attempt",
        }],
    }
    path = work / "recipe.yaml"
    path.write_text(yaml.safe_dump(spec, allow_unicode=True))
    return path


def test_build_collects_files_snapshot_and_checks(tmp_path, adc, monkeypatch):
    path = write_spec(tmp_path, adc)
    monkeypatch.setattr(Builder, "check_code", lambda self, raws: self.check("code-on-remote", [], "fixture"))
    seen = {}

    def fake_report(adc_dir, refs):
        seen["refs"] = refs
        return {"unresolved": [], "gaps": ["pool@base-punc: derived from provenance.sources but has no provenance.build"]}

    monkeypatch.setattr(module, "adc_report", fake_report)
    recipe, failed = Builder(path).build()
    out = path.parent / "build" / "fixture-r1"
    names = {f["name"]: f["role"] for f in recipe["files"]}
    assert names == {"stage1/requirements.txt": "environment", "stage1/run.yaml": "run-config",
                     "stage1/data.yaml": "data-config", "methods/ts-data.md": "method",
                     "data-declarations.json": "data-declarations"}
    snapshot = json.loads((out / "files" / "data-declarations.json").read_text())
    assert snapshot["referenced"] == ["pool@base-punc"]
    assert len(snapshot["entries"]) == 3 and len(snapshot["adc"]["commit"]) == 40
    checks = {c["name"]: c for c in recipe["verification"]["checks"]}
    assert set(checks) == {"code-on-remote", "files-sha256", "data-resolves", "data-build-recorded",
                           "weights-on-cos", "evidence-exists"}
    # The derived pool has no provenance.build yet, so registration must stay blocked.
    assert seen["refs"] == {("pool", "base-punc")}
    assert failed == ["data-build-recorded"] and "provenance.build" in checks["data-build-recorded"]["detail"]
    assert json.loads((out / "recipe.json").read_text())["stages"][0]["environment"]["file"] == "stage1/requirements.txt"
    with pytest.raises(ValueError, match="already exists"):
        Builder(path).build()


def test_local_files_read_by_data_configs_must_be_collected(tmp_path, adc, monkeypatch):
    path = write_spec(tmp_path, adc)
    exclude = tmp_path / "exclude.txt"
    exclude.write_text("rec-1\n")
    data = path.parent / "data.yaml"
    data.write_text(yaml.safe_dump({"catalog": str(path), "train": [
        {"dataset_id": "pool", "version": "base-punc", "exclude_records": str(exclude)}]}))
    monkeypatch.setattr(Builder, "check_code", lambda self, raws: self.check("code-on-remote", [], "fixture"))
    monkeypatch.setattr(module, "adc_report", lambda adc_dir, refs: {"unresolved": [], "gaps": []})
    recipe, failed = Builder(path).build()
    assert failed == ["data-resolves"]
    assert str(exclude) in {c["name"]: c for c in recipe["verification"]["checks"]}["data-resolves"]["detail"]

    spec = yaml.safe_load(path.read_text())
    spec["output_dir"] = "build/second"
    spec["stages"][0]["extra_files"] = {"stage1/exclude.txt": {"path": str(exclude), "role": "exclude-list"}}
    path.write_text(yaml.safe_dump(spec, allow_unicode=True))
    assert Builder(path).build()[1] == []

    # collect_local_files picks the same file up automatically, named after its absolute path.
    spec["output_dir"] = "build/third"
    del spec["stages"][0]["extra_files"]
    spec["stages"][0]["collect_local_files"] = True
    path.write_text(yaml.safe_dump(spec, allow_unicode=True))
    recipe, failed = Builder(path).build()
    assert failed == []
    local = [f for f in recipe["files"] if f["name"].startswith("local/")]
    assert len(local) == 1 and local[0]["role"] == "exclude-list" and local[0]["name"].endswith("exclude.txt")


def test_large_files_get_a_cos_copy_in_the_upload_plan(tmp_path, adc, monkeypatch):
    path = write_spec(tmp_path, adc)
    big = path.parent / "big-list.txt"
    big.write_bytes(b"x" * (module.MAX_STORED_BYTES + 1))
    spec = yaml.safe_load(path.read_text())
    spec["stages"][0]["extra_files"] = {"stage1/lists": {"path": str(path.parent / "attempt"), "role": "other"},
                                        "stage1/big-list.txt": {"path": str(big), "role": "other"}}
    path.write_text(yaml.safe_dump(spec, allow_unicode=True))
    with pytest.raises(ValueError, match="cos_prefix"):
        Builder(path).build()
    spec["output_dir"], spec["cos_prefix"] = "build/again", "cos://bucket/recipes/fixture-r1/"
    path.write_text(yaml.safe_dump(spec, allow_unicode=True))
    monkeypatch.setattr(Builder, "check_code", lambda self, raws: self.check("code-on-remote", [], "fixture"))
    monkeypatch.setattr(module, "adc_report", lambda adc_dir, refs: {"unresolved": [], "gaps": []})
    pulled = []
    monkeypatch.setattr(Builder, "cos_sha256", lambda self, uri, directory: pulled.append(uri))
    recipe, failed = Builder(path).build()
    names = {f["name"]: f for f in recipe["files"]}
    assert "stage1/lists/status.json" in names
    assert names["stage1/big-list.txt"]["uri"] == "cos://bucket/recipes/fixture-r1/files/stage1/big-list.txt"
    plan = json.loads((path.parent / "build" / "again" / "upload-plan.json").read_text())
    assert plan == [{"source": str(big), "uri": names["stage1/big-list.txt"]["uri"]}]
    assert failed == ["files-sha256"] and pulled == [plan[0]["uri"]]
    assert module._ab_path("cos://bucket/a/b.txt") == "bucket:a/b.txt"


def test_large_declarations_snapshot_stays_in_flow(tmp_path, adc):
    path = write_spec(tmp_path, adc)
    big = path.parent / "big.json"
    big.write_bytes(b"x" * (module.MAX_STORED_BYTES + 1))
    builder = Builder(path)
    builder.add_file("data-declarations.json", big, "data-declarations")
    entry = builder.files["data-declarations.json"]
    assert "uri" not in entry and (builder.out / "files" / "data-declarations.json").is_file()


def test_dirty_catalog_is_refused(tmp_path, adc):
    path = write_spec(tmp_path, adc)
    (adc / "catalog" / "pool.yaml").write_text("[]\n")
    with pytest.raises(ValueError, match="uncommitted"):
        Builder(path).build()


def test_dry_run_only_lists(tmp_path, adc, capsys):
    path = write_spec(tmp_path, adc)
    assert module.main(path, dry_run=True) == 0
    assert json.loads(capsys.readouterr().out)["stages"][0]["files"] == ["stage1/data.yaml", "stage1/run.yaml"]
    assert not (path.parent / "build").exists()
