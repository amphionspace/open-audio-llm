import json
import sys

import pytest
import yaml

from open_audio_llm import data_streams as ds
from open_audio_llm.cli import main


def generator(tmp_path, n=30):
    path = tmp_path / "gen.py"
    path.write_text(
        "import numpy as np\n"
        "def samples(n, seed):\n"
        "    for i in range(n):\n"
        "        segs = [{'speaker': 'a', 'start': 0.0, 'text': '你好'}, {'speaker': 'b', 'start': 1.0, 'text': '再见'}]\n"
        "        yield {'id': f's{i:02d}', 'audio': np.zeros(1600, np.float32), 'answer': 'language Chinese<asr_text>你好再见',\n"
        "               'segments': segs, 'mode': 'asr_all'}\n")
    return path


def audit(tmp_path, gen, bad=0):
    out = tmp_path / "audit"
    ds.render_audit(f"{gen}:samples", [gen], 30, 0, out)
    items = [i["id"] for i in json.loads((out / "review-spec.json").read_text())["items"]]
    answers = {i: {"choice": ds.AUDIT_CHOICES[1 if k < bad else 0]} for k, i in enumerate(items)}
    (tmp_path / "answers.json").write_text(json.dumps({"answers": answers}))
    return out, ds.check_audit(out, [tmp_path / "answers.json"])


def stream(gen, **kw):
    return {"name": "dialog_ce", "online": True, "construction": "concatenated", "text_source": "human_final",
            "answer": "asr_all", "generator": {"files": [str(gen)], "sha256": ds.digest([gen])}, **kw}


def test_a_stream_must_be_declared_completely():
    assert any("construction is required" in p for p in ds.stream_problems({"name": "x", "online": False,
                                                                            "text_source": "human", "answer": "asr_all"}))
    assert ds.stream_problems({"name": "x", "online": False, "construction": "real_recording", "text_source": "human",
                               "answer": "asr_all"}) == []


def test_online_synthetic_stream_needs_audit_and_real_evidence(tmp_path):
    gen = generator(tmp_path)
    problems = ds.stream_problems(stream(gen))
    assert any("listening audit" in p for p in problems) and any("gain on real data" in p for p in problems)
    out, result = audit(tmp_path, gen)
    assert result["pass"]
    effect = tmp_path / "effect.json"
    effect.write_text(json.dumps({"kind": "effect", "differences": {"x": {"verdict": "supported"}},
                                  "synthetic_sources": ["police_scene_bench@v1-20261028"]}))
    s = stream(gen, audit={"path": str(out / "audit.json")}, real_benefit={"path": str(effect)})
    assert any("on synthetic sets" in p for p in ds.stream_problems(s))
    effect.write_text(json.dumps({"kind": "effect", "differences": {"x": {"verdict": "supported"}}, "synthetic_sources": []}))
    assert ds.stream_problems(s) == []
    gen.write_text(gen.read_text() + "# changed\n")
    assert any("changed since declared" in p for p in ds.stream_problems(s))


def test_failed_listening_audit_blocks(tmp_path):
    gen = generator(tmp_path)
    out, result = audit(tmp_path, gen, bad=2)  # 2 of 30 wrong > 5%
    assert not result["pass"]
    assert any("audit failed" in p for p in ds.stream_problems(stream(gen, audit={"path": str(out / "audit.json")})))


def test_training_uses_audited_streams_from_the_execution_record(tmp_path, capsys, monkeypatch):
    gen = generator(tmp_path)
    audit(tmp_path, gen)
    effect = tmp_path / "effect.json"
    effect.write_text(json.dumps({"kind": "effect", "differences": {"x": {"verdict": "supported"}}, "synthetic_sources": []}))
    worker = tmp_path / "worker.py"
    worker.write_text(f"import os, pathlib\npathlib.Path('source').write_text(os.environ[{ds.ENV!r}])\n")
    path = tmp_path / "recipe.yaml"
    config = {
        "version": 1,
        "runtime": {"python": sys.executable, "cwd": {"path": "."}, "gpus": []},
        "task": {"kind": "train", "script": {"path": worker.name}},
        "recording": {"attempts_dir": {"path": "attempts"}},
        "tracking": {"enabled": True, "python": str(tmp_path / "missing-tracker")},
        "evidence": {"waiver": "unit test of training stream declarations"},
        "data_streams": [stream(gen, audit={"path": "audit/audit.json"}, real_benefit={"path": effect.name})],
    }
    path.write_text(yaml.safe_dump(config))
    args = ["train", "--config", str(path)]
    effective = tmp_path / "attempts/001/effective.yaml"
    assert main([*args, "--dry-run"]) == 0
    assert yaml.safe_load(capsys.readouterr().out)["runtime_settings"][ds.ENV] == str(effective)
    assert main(args) == 0
    assert (tmp_path / "source").read_text() == str(effective)
    path.write_text("data_streams: []\n")
    monkeypatch.setenv(ds.ENV, str(effective))
    ds.approve("dialog_ce", [gen])


def test_trainer_refuses_undeclared_or_changed_online_streams(tmp_path, monkeypatch):
    gen = generator(tmp_path)
    monkeypatch.delenv(ds.ENV, raising=False)
    with pytest.raises(RuntimeError, match="no declared data_streams"):
        ds.approve("dialog_ce", [gen])
    config = tmp_path / "recipe.yaml"
    config.write_text(yaml.safe_dump({"data_streams": [stream(gen)]}))
    monkeypatch.setenv(ds.ENV, str(config))
    ds.approve("dialog_ce", [gen])
    with pytest.raises(RuntimeError, match="not declared"):
        ds.approve("other", [gen])
    gen.write_text(gen.read_text() + "# changed\n")
    with pytest.raises(RuntimeError, match="differ"):
        ds.approve("dialog_ce", [gen])


def test_generated_answers_are_rebuilt_from_their_segments():
    segs = [{"speaker": "a", "start": 0.0, "text": "我叫张三"}, {"speaker": "b", "start": 2.0, "text": "我是角色二"},
            {"speaker": "a", "start": 4.0, "text": "住在天府", "intelligible": False}]
    assert ds.expected_answer(segs, "asr_all") == "我叫张三我是角色二"
    assert ds.expected_answer(segs, "ts_target", "a") == "我叫张三"
    assert ds.expected_answer(segs, "ts_target", "c") is None
    ds.check_answer(segs, "ts_target", "language Chinese<asr_text>我叫张三", "a")
    with pytest.raises(ValueError, match="differs"):
        ds.check_answer(segs, "ts_target", "language Chinese<asr_text>我叫张三我是角色二", "a")


def test_data_risks_need_a_reason(monkeypatch, tmp_path):
    data = tmp_path / "data.yaml"
    data.write_text("catalog: c\ntrain: []\n")
    monkeypatch.setattr(ds, "catalog_risks", lambda path: {"machine_text": ["emilia2@ar-train-v1-20261128"]})
    config = {"task": {"kind": "train"}, "data": {"config": str(data)}}
    assert ds.launch_problems(config) == []  # loading a recipe does not read catalogs
    assert "machine_text" in ds.data_risk_problems(config)[0]
    config["data_risks_accepted"] = {"machine_text": "阿语 Emilia2 机器转写，双引擎清洗后使用"}
    assert ds.data_risk_problems(config) == []


def test_manifest_configs_carry_every_undeclared_risk(tmp_path):
    data = tmp_path / "distill.yaml"
    data.write_text(yaml.safe_dump({"train": {"manifests": ["a/speech.jsonl", "b/noise.jsonl"], "seconds": 30},
                                    "validation": {"manifests": ["a/valid.jsonl"]}}))
    config = {"task": {"kind": "train"}, "data": {"config": str(data)}}
    problems = ds.data_risk_problems(config)
    assert len(problems) == len(ds.UNDECLARED_RISKS)
    assert all("2 sources" in problem for problem in problems)
    config["data_risks_accepted"] = {risk: "编码器蒸馏的真实录音清单，来源和许可已由用户确认" for risk in ds.UNDECLARED_RISKS}
    config["data_risks_accepted"]["unknown_text"] = "短"
    assert [p for p in ds.data_risk_problems(config)] and "unknown_text" in ds.data_risk_problems(config)[0]
    config["data_risks_accepted"]["unknown_text"] = "蒸馏只读音频，但清单来源未登记文字来源，照常记风险"
    assert ds.data_risk_problems(config) == []


def test_manifest_paths_resolve_against_the_data_config(tmp_path):
    from open_audio_llm.run_config import resolve_data_paths

    config = {"train": {"manifests": ["lists/speech.jsonl", "/abs/noise.jsonl"]}, "validation": {"manifests": ["v.jsonl"]}}
    resolve_data_paths(config, tmp_path)
    assert config["train"]["manifests"] == [str(tmp_path / "lists/speech.jsonl"), "/abs/noise.jsonl"]
    assert config["validation"]["manifests"] == [str(tmp_path / "v.jsonl")]
