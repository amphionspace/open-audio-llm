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
    effect.write_text(json.dumps({"kind": "effect", "metric": "error_rate", "differences": {"x": {"verdict": "supported", "difference": -0.03}},
                                  "sources": ["police_scene_bench@v1-20261028"], "synthetic_sources": ["police_scene_bench@v1-20261028"],
                                  "provenance_check": ds.PROVENANCE_CHECK}))
    s = stream(gen, audit={"path": str(out / "audit.json")}, real_benefit={"path": str(effect)})
    assert any("on synthetic sets" in p for p in ds.stream_problems(s))
    real = {"kind": "effect", "metric": "error_rate", "sources": ["real_dialog@v1"], "synthetic_sources": [],
            "provenance_check": ds.PROVENANCE_CHECK}
    effect.write_text(json.dumps({**real, "differences": {"x": {"verdict": "supported", "difference": 0.03}}}))
    assert any("not a supported gain" in p for p in ds.stream_problems(s))  # a confirmed regression is not a gain
    effect.write_text(json.dumps({**real, "metric": "nonempty", "differences": {"x": {"verdict": "supported", "difference": -0.03}}}))
    assert any("better direction" in p for p in ds.stream_problems(s))
    old = {k: v for k, v in real.items() if k != "provenance_check"}  # written before #401 judged every row
    effect.write_text(json.dumps({**old, "differences": {"x": {"verdict": "supported", "difference": -0.03}}}))
    assert any("predates the per-row provenance check" in p for p in ds.stream_problems(s))
    effect.write_text(json.dumps({**real, "differences": {"x": {"verdict": "supported", "difference": -0.03}}}))
    assert ds.stream_problems(s) == []
    gen.write_text(gen.read_text() + "# changed\n")
    assert any("changed since declared" in p for p in ds.stream_problems(s))


def test_failed_listening_audit_blocks(tmp_path):
    gen = generator(tmp_path)
    out, result = audit(tmp_path, gen, bad=2)  # 2 of 60 wrong: upper bound above 5%
    assert not result["pass"]
    assert any("audit failed" in p for p in ds.stream_problems(stream(gen, audit={"path": str(out / "audit.json")})))


def test_a_stated_waiver_replaces_the_listening_audit(tmp_path):
    gen = generator(tmp_path)
    offline = {"name": "ce", "online": False, "construction": "real_recording",
               "text_source": "machine", "answer": "other"}
    assert any("listening audit" in p for p in ds.stream_problems(offline))
    reason = "founder decided: listening before launch is diagnostic only"
    assert ds.stream_problems({**offline, "audit": {"waiver": reason}}) == []
    assert any("audit.waiver" in p for p in ds.stream_problems({**offline, "audit": {"waiver": "short"}}))
    out, _ = audit(tmp_path, gen, bad=2)
    mixed = {"path": str(out / "audit.json"), "waiver": reason}  # a failed audit cannot hide behind a waiver
    assert any("audit.waiver" in p for p in ds.stream_problems({**offline, "audit": mixed}))
    online = ds.stream_problems(stream(gen, audit={"waiver": reason}))
    assert not any("listening audit" in p for p in online) and any("gain on real data" in p for p in online)


def test_control_only_waives_one_gain_proof_and_nothing_else(tmp_path):
    gen = generator(tmp_path)
    reason = "Measure the effect of balancing this stream before adopting it"
    ce = stream(gen, audit={"waiver": "approved listening exception"}, real_benefit={"waiver": reason})
    config = {"task": {"kind": "train"}, "data_streams": [ce], "evidence": {"waiver": reason}}
    assert "training_scope" in ds.launch_problems(config)[0]
    config["training_scope"] = "control_only"
    assert ds.launch_problems(config) == []
    assert ds.scope_status(config) == {"training_scope": "control_only", "real_benefit_waivers": {"dialog_ce": reason}}
    assert "training_scope" in ds.launch_problems({**config, "training_scope": "control"})[0]
    config["data_streams"].append(stream(gen, name="second", audit=ce["audit"]))
    problem, = ds.launch_problems(config)
    assert "second" in problem and "gain on real data" in problem
    config["data_streams"].pop()
    del ce["audit"]
    gen.write_text("changed")
    problems = ds.launch_problems(config)
    assert any("listening audit" in problem for problem in problems)
    assert any("generator files changed" in problem for problem in problems)


@pytest.mark.parametrize("changes", [
    {"real_benefit": {"waiver": "  too short  "}}, {"real_benefit": {"waiver": 12345678901}},
    {"real_benefit": {"waiver": "mixing keys is invalid", "path": "effect.json"}},
    {"real_benefit": {"waiver": "mixing keys is invalid", "other": True}},
    {"construction": "real_recording"}, {"derived_from": "old.yaml"}, {"carried_from": "missing.yaml"},
])
def test_control_only_rejects_invalid_gain_waivers(tmp_path, changes):
    ce = stream(generator(tmp_path), audit={"waiver": "approved listening exception"},
                real_benefit={"waiver": "for this control experiment only"})
    problems = ds.stream_problems({**ce, **changes}, control_only=True)
    assert any("real_benefit.waiver" in problem for problem in problems)


@pytest.mark.parametrize("mark", ["status", "effective", "stream", "summary"])
def test_control_only_records_cannot_be_carried_or_derived(tmp_path, mark):
    data = str(tmp_path / "ce.yaml")
    previous = {"parameters": {"ce_data": data}, "evidence": {"waiver": "ordinary experiment exception"}}
    status = {"execution": "completed"}
    stream_config = {"name": "ce", "online": False, "construction": "simulated_mix", "answer": "other",
                     "text_source": "machine", "audit": {"waiver": "approved listening exception"}, "data_config": data}
    if mark == "stream":
        previous["data_streams"] = [{**stream_config, "real_benefit": {"waiver": "control only experiment"}}]
    elif mark == "summary":
        status["real_benefit_waivers"] = {"ce": "control only experiment"}
    else:
        (previous if mark == "effective" else status)["training_scope"] = "control_only"
    prior = tmp_path / "effective.yaml"
    prior.write_text(yaml.safe_dump(previous))
    (tmp_path / "status.json").write_text(json.dumps(status))
    for extra in ({}, {"derived_from": data}):
        problems = ds.stream_problems({**stream_config, "carried_from": str(prior), **extra})
        assert any("control_only" in problem for problem in problems)
        assert any("gain on real data" in problem for problem in problems)


def test_carry_cannot_hide_control_only_behind_an_intermediate_record(tmp_path):
    original, intermediate = tmp_path / "first", tmp_path / "second"
    for attempt in (original, intermediate):
        attempt.mkdir()
        (attempt / "status.json").write_text(json.dumps({"execution": "completed"}))
    ce = stream(generator(tmp_path))
    previous = {"task": {"kind": "train"}, "data_streams": [ce]}
    (original / "effective.yaml").write_text(yaml.safe_dump({**previous, "training_scope": "control_only"}))
    ce["carried_from"] = str(original / "effective.yaml")
    (intermediate / "effective.yaml").write_text(yaml.safe_dump(previous))
    current = {**ce, "carried_from": str(intermediate / "effective.yaml")}
    assert "control_only" in ds._carried(current)
    (original / "effective.yaml").write_text(yaml.safe_dump(previous))
    assert "circular" in ds._carried(current)
    del ce["carried_from"]
    (original / "effective.yaml").write_text(yaml.safe_dump(previous))
    assert ds._carried(current) is True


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
    effect.write_text(json.dumps({"kind": "effect", "metric": "error_rate", "differences": {"x": {"verdict": "supported", "difference": -0.03}},
                                  "sources": ["real_dialog@v1"], "synthetic_sources": [],
                                  "provenance_check": ds.PROVENANCE_CHECK}))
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
    new.write_text(yaml.safe_dump({"catalog": "c", "train": [{"dataset_id": "d", "version": "v", "weight": 2}],
                                   "noise_sources": [{"dataset_id": "wham"}], "augmentation": {"noise_prob": 0.5}}))
    assert "beyond removing noise" in ds._carried(stream)


def _derived(tmp_path, old, new):
    (tmp_path / "old.yaml").write_text(yaml.safe_dump(old))
    (tmp_path / "new.yaml").write_text(yaml.safe_dump(new))
    return ds._derived_problem(tmp_path / "old.yaml", tmp_path / "new.yaml")


def test_derived_data_config_may_drop_noise_entries_but_not_repeat_or_empty_them(tmp_path):
    base = {"catalog": "c", "train": [{"dataset_id": "d", "version": "v", "split": "train"}],
            "noise_sources": [{"dataset_id": "wham"}, {"dataset_id": "babble"}],
            "nonspeech_sources": [{"dataset_id": "musan"}, {"dataset_id": "babble"}]}
    assert _derived(tmp_path, base, base | {"noise_sources": [{"dataset_id": "wham"}],
                                            "nonspeech_sources": [{"dataset_id": "musan"}]}) is None
    repeated = base | {"noise_sources": [{"dataset_id": "wham"}, {"dataset_id": "wham"}]}
    assert "adds noise_sources" in _derived(tmp_path, base, repeated)
    replaced = base | {"nonspeech_sources": [{"dataset_id": "musan"}, {"dataset_id": "babble", "version": "v2"}]}
    assert "adds nonspeech_sources" in _derived(tmp_path, base, replaced)
    assert "drops every nonspeech source" in _derived(tmp_path, base, base | {"nonspeech_sources": []})


@pytest.fixture
def interference_pool(tmp_path):
    import gzip

    from audio_data_contract.types import ArtifactRef, DatasetSpec, Split

    specs = []

    def register(dataset, version, split, clips, sources=None, parent=None, audio="a.wav"):
        records = f"{version}.jsonl.gz"
        index = f"{version}.index"
        source = {"dataset_id": dataset, "version": version, "split": split}
        with gzip.open(tmp_path / records, "wt") as stream:
            for number, clip in enumerate(clips):
                record = {"id": f"{version}-{number}", "audio_slots": [{"ref": source | clip}]}
                stream.write(json.dumps(record) + "\n")
        row = {"root_alias": "data", "channels": 1, "sample_rate": 16000, "num_frames": 48000, "duration": 3}
        (tmp_path / index).write_text("".join(json.dumps(row | {"cut_id": name, "relative_path": path}) + "\n"
                                             for name, path in (("a", audio), ("b", "b.wav"), ("c", "c.wav"))))
        specs.append(DatasetSpec(dataset, version, ("es",), ("asr",),
                                 (ArtifactRef("records", "audio-records", "data", records),
                                  ArtifactRef("audio", "audio-index", "data", index)),
                                 {split: Split({"records": ("records",), "audio_index": ("audio",)})},
                                 provenance={"sources": sources} if sources else {}, derived_from=parent))
        return source | {"language": "es", "weight": 1}

    span = {"cut_id": "a", "start": 1, "duration": 2}
    second = {"cut_id": "b"}
    old = register("pool", "old", "es", [span, second])
    for release in ("first", "second"):
        specs.append(DatasetSpec("tts", release, ("es",), ("asr",),
                                 (ArtifactRef("samples", "tts-lance-release", "data", f"{release}.json",
                                              sha256="0" * 64, metadata={"lance_version": 1, "rows": 1}),),
                                 {"es": Split({"samples": ("samples",)})}))
    sample = {"dataset_id": "tts", "version": "first", "split": "es", "cut_id": "sample"}
    register("pool", "lance", "es", [sample])
    register("isolated", "same-release", "speech", [sample], ["pool@lance:es"])
    register("isolated", "other-release", "speech", [sample | {"version": "second"}], ["pool@lance:es"])
    register("pool", "trim", "es", [span], parent="pool@old")
    register("pool", "extra", "es", [span, {"cut_id": "c"}], parent="pool@old")
    direct = ["pool@old:es"]
    reduced = register("isolated", "kept", "speech", [span], direct)
    register("isolated", "chain", "speech", [span], ["pool@trim:es"])
    register("isolated", "restored", "speech", [second], ["pool@trim:es"])
    register("isolated", "bad-parent", "speech", [span], ["pool@extra:es"])
    register("isolated", "undeclared", "speech", [span])
    register("isolated", "wrong-split", "speech", [span], ["pool@old:en", "pool@old"])
    register("isolated", "unused-index-row", "speech", [{"cut_id": "c"}], direct)
    register("isolated", "repeated", "speech", [span, span], direct)
    register("isolated", "offset", "speech", [span | {"start": 0}], direct)
    register("isolated", "duration", "speech", [span | {"duration": 1}], direct)
    register("isolated", "remap", "speech", [span], direct, audio="different.wav")
    (tmp_path / "catalog.jsonl").write_text("\n".join(json.dumps(spec.to_dict()) for spec in specs))
    (tmp_path / "roots.json").write_text(json.dumps({"data": str(tmp_path)}))

    def config(*sources):
        return {"catalog": "catalog.jsonl", "roots": "roots.json", "interference_sources": list(sources)}

    return config, old, reduced


def test_derived_interference_matches_declared_splits_and_first_slot_audio(tmp_path, interference_pool):
    config, old, reduced = interference_pool
    assert _derived(tmp_path, config(old), config(reduced)) is None
    assert _derived(tmp_path, config(old), config(reduced | {"version": "chain"})) is None
    for version in ("restored", "bad-parent", "undeclared", "wrong-split", "unused-index-row", "repeated",
                    "offset", "duration", "remap"):
        assert "interference_sources" in _derived(tmp_path, config(old), config(reduced | {"version": version})), version


def test_derived_interference_preserves_read_settings_and_source_multiplicity(tmp_path, interference_pool):
    config, old, reduced = interference_pool
    for settings in ({"language": "en"}, {"weight": 2}, {"lookalike_table": "new.npz"}):
        assert "interference_sources" in _derived(tmp_path, config(old), config(reduced | settings))
    assert "interference_sources" in _derived(tmp_path, config(old), config(old, reduced))
    assert "interference_sources" in _derived(tmp_path, config(old, old | {"weight": 2}), config(old, reduced))
    assert _derived(tmp_path, config(old, old | {"weight": 2}), config(old | {"weight": 2}, reduced)) is None
    assert _derived(tmp_path, config(old, old), config(old, reduced)) is None
    assert "beyond removing" in _derived(tmp_path, config(old), config(reduced) | {"seed": 3})
    unchanged = {"interference_sources": [old]}
    assert _derived(tmp_path, unchanged, unchanged) is None


def test_derived_interference_cannot_drop_a_whole_language_or_lookalike_source(tmp_path, interference_pool):
    config, old, _ = interference_pool
    for other in (old | {"language": "ar"}, old | {"lookalike_table": "table.npz"}):
        assert "interference_sources" in _derived(tmp_path, config(old, other), config(old))
    assert "interference_sources" in _derived(tmp_path, config(old), config())
    missing = config(old)
    del missing["interference_sources"]
    assert "interference_sources" in _derived(tmp_path, config(old), missing)


def test_derived_interference_keeps_lookalike_priority_within_each_language(tmp_path, interference_pool):
    config, old, _ = interference_pool
    first = old | {"lookalike_table": "first.npz"}
    second = old | {"lookalike_table": "second.npz"}
    other = old | {"lookalike_table": "third.npz", "language": "zh"}
    original = config(first, other, second)
    assert "interference_sources" in _derived(tmp_path, original, config(second, other, first))
    assert _derived(tmp_path, original, config(other, first, second)) is None


def test_derived_interference_identifies_lance_samples_by_release(tmp_path, interference_pool):
    config, old, reduced = interference_pool
    original = config(old | {"version": "lance"})
    assert _derived(tmp_path, original, config(reduced | {"version": "same-release"})) is None
    assert "interference_sources" in _derived(tmp_path, original, config(reduced | {"version": "other-release"}))


def test_derived_interference_checks_lookalike_keys_against_original_pool(tmp_path, interference_pool):
    import numpy as np

    config, old, reduced = interference_pool
    settings = {"lookalike_table": "table.npz"}

    def compare(enroll, candidate):
        np.savez(tmp_path / "table.npz", enroll_ids=[enroll], pool_ids=[candidate], neighbors=[[0]],
                 cosines=[[0.2]], meta="{}")
        return _derived(tmp_path, config(old | settings), config(reduced | settings))

    assert compare("b", "a@1+2") is None
    assert "interference_sources" in compare("c", "a@1+2")
    assert "interference_sources" in compare("b", "a@0+2")


def test_derived_data_config_may_exclude_more_files_of_a_noise_entry(tmp_path):
    (tmp_path / "m1").write_text("a.wav\nb.wav\n")
    (tmp_path / "m2").write_text("a.wav\nb.wav\nc.wav\n")
    music = {"dataset_id": "musan", "split": "music", "weight": 15}
    base = {"catalog": "c", "train": [{"dataset_id": "d", "version": "v", "split": "train"}],
            "noise_sources": [{"dataset_id": "wham"}, music | {"exclude_media": str(tmp_path / "m1")}],
            "nonspeech_sources": [music]}
    longer = base | {"noise_sources": [{"dataset_id": "wham"}, music | {"exclude_media": str(tmp_path / "m2")}],
                     "nonspeech_sources": [music | {"exclude_media": str(tmp_path / "m2")}]}
    assert _derived(tmp_path, base, longer) is None
    assert "adds noise_sources" in _derived(tmp_path, longer, base)
    reweighted = base | {"noise_sources": [{"dataset_id": "wham"}, music | {"weight": 30, "exclude_media": str(tmp_path / "m2")}]}
    assert "adds noise_sources" in _derived(tmp_path, base, reweighted)
    twice = base | {"nonspeech_sources": [music | {"exclude_media": str(tmp_path / "m2")}] * 2}
    assert "adds nonspeech_sources" in _derived(tmp_path, base, twice)
    missing = base | {"nonspeech_sources": [music | {"exclude_media": str(tmp_path / "none")}]}
    assert "cannot compare" in _derived(tmp_path, base, missing)
    (tmp_path / "a").write_text("a.wav\n")
    (tmp_path / "b").write_text("b.wav\n")
    (tmp_path / "ab").write_text("a.wav b.wav\n")
    (tmp_path / "ac").write_text("a.wav c.wav\n")
    two = lambda *lists: base | {"noise_sources": [music | {"exclude_media": str(tmp_path / n)} for n in lists]}
    # Each new entry needs an old one of its own, whatever the order.
    assert _derived(tmp_path, two("a", "b"), two("ab", "ac")) is None
    assert _derived(tmp_path, two("a", "b"), two("ac", "ab")) is None
    assert "adds noise_sources" in _derived(tmp_path, two("a", "b"), two("ac", "ac"))


def test_derived_data_config_may_sample_fewer_records_of_the_same_version(tmp_path):
    (tmp_path / "ex1").write_text("a\nb\n")
    (tmp_path / "ex2").write_text("a\nb\nc\n")
    (tmp_path / "in1").write_text("x\ny\n")
    (tmp_path / "in2").write_text("x\n")
    source = {"dataset_id": "d", "version": "v", "split": "train", "weight": 3}
    old = {"catalog": "c", "train": [source | {"exclude_records": "ex1", "include_records": "in1"}]}
    fewer = {"catalog": "c", "train": [source | {"exclude_records": str(tmp_path / "ex2"), "include_records": "in2"}]}
    assert _derived(tmp_path, old, fewer) is None
    assert "excluded" in _derived(tmp_path, fewer, old)
    assert "excluded" in _derived(tmp_path, old, {"catalog": "c", "train": [source | {"exclude_records": "ex2"}]})
    assert "beyond removing noise" in _derived(tmp_path, old, {"catalog": "c", "train": [source | {"weight": 4}]})
    assert "beyond removing noise" in _derived(tmp_path, old, {"catalog": "c", "train": [source, source]})
    assert "beyond removing noise" in _derived(tmp_path, {"catalog": "c", "train": [source]},
                                              {"catalog": "c", "train": [source | {"replay_kl": None}]})
    assert _derived(tmp_path, {"catalog": "c", "train": [source | {"version": 1}]},  # not the same version
                    {"catalog": "c", "train": [source | {"version": 1.0}]}) is not None
    # Truncated sources take the first records left, so excluding one lets another in.
    capped = {"catalog": "c", "train": [source | {"max_samples": 1, "exclude_records": "ex1"}]}
    assert "truncates" in _derived(tmp_path, capped, {"catalog": "c", "train": [source | {"max_samples": 1, "exclude_records": "ex2"}]})
    assert "cannot compare" in _derived(tmp_path, old, {"catalog": "c", "train": [source | {"exclude_records": "missing"}]})
    # The same relative name in another directory is another list.
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "in1").write_text("z\n")
    (tmp_path / "other" / "ex1").write_text("a\nb\n")
    old |= {"catalog": str(tmp_path / "c")}  # the catalog itself must be the same file
    (tmp_path / "other" / "new.yaml").write_text(yaml.safe_dump(old))
    (tmp_path / "old.yaml").write_text(yaml.safe_dump(old))
    assert "excluded" in ds._derived_problem(tmp_path / "old.yaml", tmp_path / "other" / "new.yaml")
    (tmp_path / "link.yaml").symlink_to(tmp_path / "other" / "new.yaml")  # read relative to the real file, as the trainer does
    assert "excluded" in ds._derived_problem(tmp_path / "old.yaml", tmp_path / "link.yaml")


def test_derived_data_config_may_switch_to_a_registered_subset_version(tmp_path):
    import gzip

    from audio_data_contract.types import ArtifactRef, DatasetSpec, Split

    def version(name, rows, derived_from=None, change=None, plain=False, languages=("ar",)):
        sups = [{"id": r, "recording_id": r, "start": 0.0, "duration": 1.0, "channel": 0, "text": r,
                 "custom": {"clean": {"pass": True}, "hotwords": [r]} | ({"verbatim": True} if derived_from else {})}
                for r in rows]
        for s in sups:
            (change or (lambda s: None))(s)
        sups += [dict(s, text="X") for s in sups if s["id"] == "dup"]  # listed twice: a later line would win
        recs = [{"id": r, "sources": [{"type": "file", "channels": [0], "source": f"/a/{r}.wav"}],
                 "sampling_rate": 16000, "num_samples": 16000, "duration": 1.0} for r in rows]
        files = {}
        for kind, items in (("supervisions", sups), ("recordings", recs)):
            files[kind] = f"{name}-{kind}.jsonl" + ("" if plain else ".gz")
            with (open if plain else gzip.open)(tmp_path / files[kind], "wt") as f:
                f.write("".join(json.dumps(i) + "\n" for i in items))
        return DatasetSpec(dataset_id="d", version=name, languages=languages, tasks=("asr",), derived_from=derived_from,
                           artifacts=(ArtifactRef("r", "lhotse-recordings", "data", files["recordings"]),
                                      ArtifactRef("s", "lhotse-supervisions", "data", files["supervisions"])),
                           splits={"train": Split({"recordings": ("r",), "supervisions": ("s",)})})

    def retext(s):
        if s["id"] == "b":
            s["text"] = "B"

    def relabel(s):
        s["custom"]["task"] = "ts_asr"

    def unclean(s):
        if s["id"] == "c":
            s["custom"]["clean"]["pass"] = False

    specs = [version("v1", ["a", "b", "c"], change=unclean), version("v2", ["a", "b"], "d@v1"),
             version("v3", ["a", "b"], "d@v1", retext), version("v4", ["a"]), version("v5", ["a"], "d@v1", relabel),
             version("v6", ["a", "c"], "d@v1", plain=True), version("v7", ["a"], "d@v2"),
             version("v8", ["a", "dup"], "d@v1"), version("v9", ["a"], "d@v1", languages=("ar", "en"))]
    (tmp_path / "catalog.jsonl").write_text("\n".join(json.dumps(s.to_dict()) for s in specs))
    (tmp_path / "roots.json").write_text(json.dumps({"data": str(tmp_path)}))
    (tmp_path / "ex-old").write_text("d@v1:train:b\n")
    (tmp_path / "ex-new").write_text("d@v2:train:b\n")
    (tmp_path / "ex-v3").write_text("d@v3:train:b\n")
    config = lambda v, ex=None: {"catalog": "catalog.jsonl", "roots": "roots.json", "train": [
        {"dataset_id": "d", "version": v, "split": "train", "require_clean_pass": True} | ({"exclude_records": ex} if ex else {})]}
    assert _derived(tmp_path, config("v1"), config("v2")) is None  # a derivation verdict (verbatim) may be added
    assert "samples b" in _derived(tmp_path, config("v1", "ex-old"), config("v2"))  # b was excluded before
    assert _derived(tmp_path, config("v1", "ex-old"), config("v2", "ex-new")) is None
    assert "changes record b" in _derived(tmp_path, config("v1"), config("v3"))
    assert _derived(tmp_path, config("v1"), config("v3", "ex-v3")) is None  # the changed record is excluded
    assert "not registered as derived" in _derived(tmp_path, config("v1"), config("v4"))
    assert "changes record a" in _derived(tmp_path, config("v1"), config("v5"))  # a new label the trainer reads
    assert "samples c" in _derived(tmp_path, config("v1"), config("v6"))  # c failed cleaning before; plain JSONL is read
    assert _derived(tmp_path, config("v2"), config("v7")) is None  # an annotation both versions carry is compared as is
    assert "listed twice" in _derived(tmp_path, config("v1"), config("v8"))
    assert "changes the languages" in _derived(tmp_path, config("v1"), config("v9"))
    assert "think table" in _derived(tmp_path, config("v1") | {"think": {"files": ["t"]}}, config("v2") | {"think": {"files": ["t"]}})
