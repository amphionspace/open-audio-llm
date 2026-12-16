import json

import yaml

from open_audio_llm import evidence
from open_audio_llm.cli import main


def write_run(directory, samples, predictions, reference_kind="human"):
    directory.mkdir(parents=True)
    with (directory / "samples.jsonl").open("w") as f:
        for sid, recording, reference in samples:
            f.write(json.dumps({"id": sid, "source": "set/ts_asr/zh", "reference": reference, "record": {
                "labels": {"reference_kind": reference_kind}, "metadata": {"recording": recording},
                "audio_slots": [{"name": "mixture", "ref": {"dataset_id": "d", "version": "v", "split": "s", "cut_id": sid}}],
            }}, ensure_ascii=False) + "\n")
    with (directory / "predictions.jsonl").open("w") as f:
        for sid, text in predictions.items():
            f.write(json.dumps({"id": sid, "prediction": text}, ensure_ascii=False) + "\n")
    return directory


def recordings(n):
    return [(f"r{i}", f"rec{i}", f"目标说的第{i}句话") for i in range(n)]


def leak(samples, every):
    return {sid: ref + ("别人插进来的话" if i % every == 0 else "") for i, (sid, _, ref) in enumerate(samples)}


def clean(samples):
    return {sid: ref for sid, _, ref in samples}


def test_unlabelled_reference_is_not_taken_as_human(tmp_path):
    samples = recordings(3)
    run = write_run(tmp_path / "run", samples, clean(samples))
    rows = [json.loads(x) for x in (run / "samples.jsonl").read_text().splitlines()]
    for row in rows:
        row["record"]["labels"] = {}
    (run / "samples.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    loaded = evidence.load_run(run)
    assert {r["reference_kind"] for r in loaded.values()} == {"unknown"}
    assert evidence.profile(loaded, loaded)["needs_listening"]


def test_profile_counts_one_recording_once_and_asks_for_listening(tmp_path):
    # 17 variants of one recording: different audio cuts, one reference, model-made reference.
    variants = [(f"owner:v{i}", f"cut{i}", "我叫张三我住在天府花园") for i in range(17)]
    base = write_run(tmp_path / "base", variants, clean(variants), "delivered_model_output")
    cand = write_run(tmp_path / "cand", variants, leak(variants, 1), "delivered_model_output")
    prof = evidence.profile(evidence.load_run(base), evidence.load_run(cand))
    assert prof["samples"] == 17 and prof["clusters"] == 17 and prof["n_eff"] == 1
    assert len(prof["needs_listening"]) == 2
    assert prof["cases"][0]["inserted_by_cand"] == ["别人插进来的话"]
    assert main(["evidence", "profile", "--base", f"a={base}", "--cand", f"b={cand}", "--out", str(tmp_path / "p")]) == 0
    assert "需要人或音频模型听" in (tmp_path / "p/profile.md").read_text()


def test_calibration_passes_only_when_every_known_contrast_reproduces(tmp_path):
    samples = recordings(60)
    base = evidence.load_run(write_run(tmp_path / "base", samples, clean(samples)))
    worse = evidence.load_run(write_run(tmp_path / "worse", samples, leak(samples, 2)))
    same = evidence.load_run(write_run(tmp_path / "same", samples, clean(samples)))
    ok = evidence.calibrate([("12.05 vs 11.17", base, worse, "increase")], "inserted")
    assert ok["pass"] and ok["contrasts"]["12.05 vs 11.17"]["n_eff"] == 60
    # A proxy that sees the version difference but not the component that causes it is not valid.
    bad = evidence.calibrate([("12.05 vs 11.17", base, worse, "increase"), ("L new vs old", same, same, "increase")], "inserted")
    assert not bad["pass"] and not bad["contrasts"]["L new vs old"]["reproduced"]


def test_effects_on_few_recordings_are_descriptive_only(tmp_path):
    few = recordings(5)
    runs = {"a": evidence.load_run(write_run(tmp_path / "a", few, clean(few))),
            "b": evidence.load_run(write_run(tmp_path / "b", few, leak(few, 1)))}
    assert evidence.effect(runs, "inserted", "a")["differences"]["b"]["verdict"] == "descriptive_only"
    assert evidence.effect(runs, "inserted", "a")["provenance_check"] == evidence.PROVENANCE_CHECK
    many = recordings(60)
    runs = {"a": evidence.load_run(write_run(tmp_path / "c", many, clean(many))),
            "b": evidence.load_run(write_run(tmp_path / "d", many, leak(many, 2))),
            "c": evidence.load_run(write_run(tmp_path / "e", many, clean(many)))}
    differences = evidence.effect(runs, "inserted", "a")["differences"]
    assert differences["b"]["verdict"] == "supported" and differences["c"]["verdict"] == "inconclusive"


def test_training_launch_needs_a_passing_record_or_a_stated_waiver(tmp_path):
    config = {"task": {"kind": "train"}}
    assert "training needs evidence" in evidence.launch_problems(config)[0]
    assert evidence.launch_problems({**config, "evidence": {"waiver": "short"}})
    assert evidence.launch_problems({**config, "evidence": {"waiver": "reproduce a published recipe as is"}}) == []
    samples = recordings(60)
    base = evidence.load_run(write_run(tmp_path / "base", samples, clean(samples), "delivered_model_output"))
    worse = evidence.load_run(write_run(tmp_path / "worse", samples, leak(samples, 2), "delivered_model_output"))
    (tmp_path / "profile.json").write_text(json.dumps(evidence.profile(base, worse)))
    (tmp_path / "calibration.json").write_text(json.dumps(evidence.calibrate([("x", base, worse, "increase")], "inserted")))
    record = tmp_path / "evidence.yaml"
    record.write_text(yaml.safe_dump({"hypothesis": "h", "profile": "profile.json", "calibrations": ["calibration.json"]}))
    problems = evidence.launch_problems({**config, "evidence": {"record": str(record)}})
    assert len(problems) == 1 and "needs listening" in problems[0]
    (tmp_path / "listening-spec.json").write_text(json.dumps({"items": [{"id": "r0"}, {"id": "r2"}]}))
    (tmp_path / "answers.json").write_text(json.dumps({"answers": {"r0": {"choice": "别人当面说的"}}}))
    record.write_text(yaml.safe_dump({"hypothesis": "h", "profile": "profile.json", "calibrations": ["calibration.json"],
                                      "listening": ["answers.json"]}))
    assert "1 of 2 listening items have no answer" in evidence.check_record(record)[0]
    (tmp_path / "answers.json").write_text(json.dumps({"answers": {"r0": {"choice": "别人当面说的"},
                                                                   "r2": {"choice": "录音里没有"}}}))
    record.write_text(yaml.safe_dump({"hypothesis": "h", "profile": "profile.json", "calibrations": ["calibration.json"],
                                      "listening": ["answers.json"]}))
    assert evidence.check_record(record) == []
    assert main(["evidence", "check", str(record)]) == 0


def test_per_item_scores_go_through_the_same_effect(tmp_path):
    for name, shift in (("a", 0.0), ("b", 1.0)):
        with (tmp_path / f"{name}.jsonl").open("w") as f:
            for i in range(60):
                f.write(json.dumps({"id": f"d{i}", "value": shift + (i % 7) * 0.1}) + "\n")
    runs = {n: evidence.load_scores(tmp_path / f"{n}.jsonl") for n in ("a", "b")}
    d = evidence.effect(runs, "value", "a")["differences"]["b"]
    assert d["verdict"] == "supported" and abs(d["difference"] - 1.0) < 1e-9 and d["n_eff"] == 60


def test_synthetic_sources_judges_each_split(monkeypatch):
    import types

    import audio_data_contract as adc

    # bench@v1 mixes splits: the version reads real + simulated, its splits read one each; "tts" is not in the catalog
    splits = {"real": ("real_recording",), "sim": ("simulated_mix",), None: ("real_recording", "simulated_mix")}

    def provenance_of(catalog, dataset_id, version, split=None):
        if (dataset_id, version) != ("bench", "v1") or split not in splits:
            raise ValueError(f"unknown {dataset_id}@{version}:{split}")
        return types.SimpleNamespace(audio_construction=splits[split])

    monkeypatch.setattr(adc, "load_catalog", lambda path: object())
    monkeypatch.setattr(adc, "provenance_of", provenance_of)
    keys, bad = evidence.synthetic_sources({"bench@v1:real/asr/zh", "bench@v1:real", "bench@v1:sim/asr/zh",
                                            "bench@v1:tts", "bench@v1", "other@v2:x", "set/asr/zh", None})
    assert keys == ["(no source)", "bench@v1", "bench@v1:real", "bench@v1:sim", "bench@v1:tts", "other@v2:x", "set"]
    assert bad == ["(no source)", "bench@v1", "bench@v1:sim", "bench@v1:tts", "other@v2:x", "set"]
    assert evidence.synthetic_sources({"bench@v1:real"}) == (["bench@v1:real"], [])
    # rows without a readable provenance are not dropped: they keep the set from reading as real
    assert evidence.synthetic_sources({"bench@v1:real/asr/zh", "set/asr/zh"}) == (["bench@v1:real", "set"], ["set"])
    assert evidence.synthetic_sources({"bench@v1:real/asr/zh", ""}) == (["(no source)", "bench@v1:real"], ["(no source)"])
    from open_audio_llm import data_streams
    assert evidence.PROVENANCE_CHECK == data_streams.PROVENANCE_CHECK


def test_select_keeps_rows_without_a_source(tmp_path):
    samples = recordings(3)
    run = write_run(tmp_path / "run", samples, clean(samples))
    rows = [json.loads(x) for x in (run / "samples.jsonl").read_text().splitlines()]
    rows[0]["source"] = None
    (run / "samples.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    assert set(evidence.load_run(run, select=rows[0]["id"])) == {rows[0]["id"]}
    assert set(evidence.load_run(run, select="ts_asr")) == {r["id"] for r in rows[1:]}
