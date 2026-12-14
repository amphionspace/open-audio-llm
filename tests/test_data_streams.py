import json
import sys

import pytest
import yaml

from open_audio_llm import data_streams as ds
from open_audio_llm.cli import main


def generator(tmp_path, n=60):
    path = tmp_path / "gen.py"
    path.write_text(
        "import numpy as np\n"
        "def samples(n, seed):\n"
        "    for i in range(n):\n"
        "        segs = [{'speaker': 'a', 'start': 0.0, 'text': '你好'}, {'speaker': 'b', 'start': 1.0, 'text': '再见'}]\n"
        "        yield {'id': f's{i:02d}', 'audio': np.zeros(1600, np.float32), 'answer': 'language Chinese<asr_text>你好再见',\n"
        "               'segments': segs, 'mode': 'asr_all'}\n")
    return path


def audit(tmp_path, gen, bad=0, wrong="答案少了该转的内容"):
    out = tmp_path / "audit"
    ds.render_audit(f"{gen}:samples", [gen], 60, 0, out)  # 0 of 60 bounds the error rate below 5%
    items = [i["id"] for i in json.loads((out / "review-spec.json").read_text())["items"]]
    answers = {i: {"choice": wrong if k < bad else ds.AUDIT_MATCH} for k, i in enumerate(items)}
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
                                  "sources": ["police_scene_bench@v1-20261028"], "synthetic_sources": ["police_scene_bench@v1-20261028"]}))
    s = stream(gen, audit={"path": str(out / "audit.json")}, real_benefit={"path": str(effect)})
    assert any("on synthetic sets" in p for p in ds.stream_problems(s))
    effect.write_text(json.dumps({"kind": "effect", "differences": {"x": {"verdict": "supported"}}, "sources": ["real_dialog@v1"], "synthetic_sources": []}))
    assert ds.stream_problems(s) == []
    gen.write_text(gen.read_text() + "# changed\n")
    assert any("changed since declared" in p for p in ds.stream_problems(s))


def test_failed_listening_audit_blocks(tmp_path):
    gen = generator(tmp_path)
    out, result = audit(tmp_path, gen, bad=2)  # 2 of 60 wrong: upper bound above 5%
    assert not result["pass"]
    assert any("audit failed" in p for p in ds.stream_problems(stream(gen, audit={"path": str(out / "audit.json")})))


def test_answers_are_bound_to_one_render(tmp_path):
    gen = generator(tmp_path)
    first, result = audit(tmp_path, gen)
    answers = json.loads((tmp_path / "answers.json").read_text())
    answers["page"] = result["page"]
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps(answers))
    assert ds.check_audit(first, [saved])["pass"]
    second = tmp_path / "second"
    ds.render_audit(f"{gen}:samples", [gen], 60, 1, second)
    with pytest.raises(ValueError, match="another audit page"):
        ds.check_audit(second, [saved])
    saved.write_text(json.dumps(answers["answers"]))
    with pytest.raises(ValueError, match="unknown sample IDs"):
        ds.check_audit(second, [saved])
    del result["page"]
    (first / "audit.json").write_text(json.dumps(result))
    assert any("no render identity" in problem for problem in ds.stream_problems(stream(gen, audit=first / "audit.json")))


def test_duplicate_samples_cannot_inflate_audit_size(tmp_path):
    gen = generator(tmp_path)
    out, _ = audit(tmp_path, gen)
    review = out / "review-spec.json"
    spec = json.loads(review.read_text())
    spec["items"] = [spec["items"][0]] * 60
    review.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Duplicate"):
        ds.check_audit(out, [tmp_path / "answers.json"])
    gen.write_text(gen.read_text().replace("f's{i:02d}'", "'repeated'"))
    with pytest.raises(ValueError, match="Duplicate"):
        ds.render_audit(f"{gen}:samples", [gen], 60, 1, tmp_path / "repeated")


def test_training_uses_audited_streams_from_the_execution_record(tmp_path, capsys, monkeypatch):
    gen = generator(tmp_path)
    audit(tmp_path, gen)
    effect = tmp_path / "effect.json"
    effect.write_text(json.dumps({"kind": "effect", "differences": {"x": {"verdict": "supported"}}, "sources": ["real_dialog@v1"], "synthetic_sources": []}))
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
    monkeypatch.setattr(ds, "catalog_risks", lambda path, **kwargs: {"machine_text": ["emilia2@ar-train-v1-20261128"]})
    config = {"task": {"kind": "train"}, "data": {"config": str(data)}}
    assert ds.launch_problems(config) == []  # loading a recipe does not read catalogs
    assert "machine_text" in ds.data_risk_problems(config)[0]
    config["data_risks_accepted"] = {"machine_text": "阿语 Emilia2 机器转写，双引擎清洗后使用"}
    assert ds.data_risk_problems(config) == []


def test_manifest_inputs_need_every_undeclared_risk_for_each_stream(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "audio_data_contract", None)
    data = tmp_path / "distill.yaml"
    data.write_text("train: {manifests: [speech.jsonl, noise.jsonl], seconds: 30}\nvalidation: {manifests: [dev.jsonl]}\n")
    for name in ("speech.jsonl", "noise.jsonl", "dev.jsonl"):
        (tmp_path / name).touch()
    risks = {"undeclared", "unknown_audio", "unknown_text", "unknown_speaker", "not_for_training"}
    assert ds.catalog_risks(data) == {risk: ["speech.jsonl", "noise.jsonl"] for risk in risks}
    config = {"task": {"kind": "train"}, "data": {"config": str(data)}}
    reasons = {risk: "Reviewed the sources for this training task" for risk in risks}
    config["data_risks_accepted"] = {**reasons, "unknown_text": "short"}
    problems = ds.data_risk_problems(config, before_submission=True)
    assert len(problems) == 1 and "unknown_text" in problems[0] and "2 sources" in problems[0]
    config["data_risks_accepted"] = reasons
    config["data_streams"] = [{"name": "extra", "data_config": str(data)}]
    assert len(ds.data_risk_problems(config)) == len(risks)
    config["data_streams"][0]["risks_accepted"] = reasons
    assert ds.data_risk_problems(config) == []
    config["preflight"] = [{"module": "open_audio_llm.data.catalog_cache"}]
    assert "catalog_cache" in ds.data_risk_problems(config, before_submission=True)[0]
    (tmp_path / "dev.jsonl").unlink()
    assert "dev.jsonl" in ds.data_risk_problems(config)[0]


@pytest.mark.parametrize("manifests", [[], "not-a-list.jsonl", [None]])
def test_invalid_manifest_lists_are_rejected(tmp_path, manifests):
    data = tmp_path / "distill.yaml"
    data.write_text(yaml.safe_dump({"train": {"manifests": manifests}}))
    with pytest.raises(ValueError, match="train.manifests"):
        ds.catalog_risks(data)


def test_training_risks_include_augmentation_and_meeting_sources(tmp_path, monkeypatch):
    import audio_data_contract as adc

    source = {"dataset_id": "speech", "version": "1", "split": "train"}
    roles = ["noise_sources", "rir_sources", "nonspeech_sources", "floor_sources", "interference_sources"]
    meeting = {"material": source, "noise_sources": [source], "rir_sources": [source]}
    config = {role: [source] for role in roles}
    config.update(catalog="catalog", train=[{**source, "online_meeting": meeting}], validation=[source])
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(adc, "load_catalog", lambda path: None)
    monkeypatch.setattr(adc, "provenance_of", lambda *args, **kwargs: adc.Provenance(
        key="speech@1", split="train", declared=True, audio_construction=("real_recording",),
        text_source=("human",), speaker_source=("human",), listening={}, allowed_uses=()))
    risks = ds.catalog_risks(path)["not_for_training"]
    assert risks.count("speech@1") == 1
    assert set(risks[1:]) == {f"{role}: speech@1" for role in [
        *roles, "online_meeting.material", "online_meeting.noise_sources", "online_meeting.rir_sources"]}


@pytest.mark.parametrize("field", ["arguments", "repeated_arguments", "positional"])
def test_trainer_data_config_cannot_bypass_declaration(tmp_path, field):
    data = tmp_path / "aux.yaml"
    data.write_text("train: {manifests: [speech.jsonl]}\n")
    values = [str(data)]
    task = {"kind": "train", field: values if field == "positional" else {"--aux": values}}
    assert "no data_streams entry declares" in ds.launch_problems({"task": task})[0]


def test_carry_requires_exact_prior_input_and_matching_generator(tmp_path):
    gen = generator(tmp_path)
    data = tmp_path / "data.yaml"
    data.write_text("train: []\n")
    prior = tmp_path / "effective.yaml"
    (tmp_path / "status.json").write_text(json.dumps({"execution": "completed"}))
    current = stream(gen, data_config=str(data), carried_from=str(prior))
    prior.write_text(yaml.safe_dump({"parameters": {"config": f"{data}.bak"}}))
    assert ds._carried({**current, "online": False, "generator": None}) is not True
    old = stream(gen, data_config=str(data))
    prior.write_text(yaml.safe_dump({"task": {"kind": "train"}, "data_streams": [old]}))
    assert ds._carried(current) is True
    old["generator"]["sha256"] = "different"
    prior.write_text(yaml.safe_dump({"task": {"kind": "train"}, "data_streams": [old]}))
    assert ds._carried(current) is not True


def test_trainer_data_configs_must_be_declared_and_carried_streams_skip_only_the_gain_proof(tmp_path):
    data = tmp_path / "ce.yaml"
    data.write_text("catalog: c\ntrain:\n- {dataset_id: d, version: v}\n")
    config = {"task": {"kind": "train"}, "parameters": {"ce_data": str(data)}}
    assert "no data_streams entry declares" in ds.launch_problems(config)[0]
    previous = tmp_path / "attempts/001"
    previous.mkdir(parents=True)
    (previous / "effective.yaml").write_text(f"parameters:\n  ce_data: {data}\n")
    (previous / "status.json").write_text(json.dumps({"execution": "completed"}))
    stream = {"name": "ce", "online": False, "construction": ["real_recording", "simulated_mix"],
              "text_source": "human_final", "answer": "other", "data_config": str(data),
              "carried_from": {"path": str(previous / "effective.yaml")}}
    config["data_streams"] = [stream]
    problems = ds.launch_problems(config)
    assert problems and all("listening audit" in p for p in problems)  # audit still needed, no real-gain proof
    stream["carried_from"] = str(previous / "effective.yaml")  # as run_config resolves {path: ...}
    assert all("listening audit" in p for p in ds.launch_problems(config))
    del stream["carried_from"]
    assert any("gain on real data" in p for p in ds.launch_problems(config))


def test_isolated_word_slips_are_counted_but_do_not_gate(tmp_path):
    gen = generator(tmp_path)
    _, result = audit(tmp_path, gen, bad=5, wrong=ds.AUDIT_MINOR)
    assert result["pass"] and result["bad"] == 0 and result["minor"] == 5
    for k, wrong in enumerate(["整句对不上 / 翻译或改写", "听不清 / 不该进训练", "文字有错"]):  # last: older wording
        (tmp_path / f"w{k}").mkdir()
        _, result = audit(tmp_path / f"w{k}", gen, bad=1, wrong=wrong)
        assert not result["pass"] and result["bad"] == 1


def test_a_later_answer_cannot_downgrade_an_error(tmp_path):
    gen = generator(tmp_path)
    out, _ = audit(tmp_path, gen)
    item = json.loads((out / "review-spec.json").read_text())["items"][0]["id"]
    for k, choice in enumerate(["答案多了不该转的内容", ds.AUDIT_MINOR, ds.AUDIT_MATCH, "文字有错"]):
        (tmp_path / f"a{k}.json").write_text(json.dumps({"answers": {item: {"choice": choice}}}))
    for order in (["answers.json", "a0.json", "a1.json"], ["answers.json", "a1.json", "a0.json"],
                  ["answers.json", "a3.json", "a2.json"]):
        result = ds.check_audit(out, [tmp_path / f for f in order])
        assert result["bad"] == 1 and not result["pass"], order
    result = ds.check_audit(out, [tmp_path / "answers.json", tmp_path / "a2.json", tmp_path / "a1.json"])
    assert result["bad"] == 0 and result["minor"] == 1 and result["pass"]


def test_audit_needs_an_upper_bound_below_five_percent():
    assert ds.upper_bound(0, 59) <= 0.05 < ds.upper_bound(0, 58)
    assert ds.upper_bound(1, 93) <= 0.05 < ds.upper_bound(1, 92)
    assert ds.upper_bound(8, 300) <= 0.05 < ds.upper_bound(9, 300)


def test_derived_data_config_may_only_take_noise_away(tmp_path):
    old = tmp_path / "ce-r7.yaml"
    old.write_text(yaml.safe_dump({"catalog": "c", "train": [{"dataset_id": "d", "version": "v"}],
                                   "noise_sources": [{"dataset_id": "wham"}, {"dataset_id": "farfield_speech_noise_1spk"}],
                                   "augmentation": {"noise_prob": 0.5}}))
    previous = tmp_path / "attempts/001"
    previous.mkdir(parents=True)
    (previous / "effective.yaml").write_text(f"parameters:\n  ce_data: {old}\n")
    (previous / "status.json").write_text(json.dumps({"execution": "completed"}))
    new = tmp_path / "ce-t43.yaml"
    stream = {"name": "ce", "online": False, "construction": "simulated_mix", "text_source": "human", "answer": "other",
              "data_config": str(new), "derived_from": str(old), "carried_from": str(previous / "effective.yaml")}
    new.write_text(yaml.safe_dump({"catalog": "c", "train": [{"dataset_id": "d", "version": "v"}],
                                   "noise_sources": [{"dataset_id": "wham"}],
                                   "augmentation": {"noise_prob": 0.5, "noise_exclude_datasets": ["pool"]}}))
    assert ds._carried(stream) is True
    new.write_text(yaml.safe_dump({"catalog": "c", "train": [{"dataset_id": "d", "version": "v2"}],
                                   "noise_sources": [{"dataset_id": "wham"}], "augmentation": {"noise_prob": 0.5}}))
    assert "beyond removing noise" in ds._carried(stream)
