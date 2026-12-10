"""configs/delivery-v3: the delivery-v2 gate templates moved to the eval sets of the 12-10 benchmark audit (amphion-eval
84a4540; zh v20, en v4, es/pt/ar v4, crosslingual v2, first-other v4, first-other-pair v2, TS hotwords v2, tdtech/badcase
v4; en v4, hotwords v2 and first-other v4 are the 12-10 follow-up audit releases, adc #443/#444, amphion-eval !199). Every old TS set is a label
subset of its replacement, so suites that would now point at the same set are merged (v12 + v17 -> zh; es v1 + v2 -> es;
ar v1 + v2 -> tsar). The t31-gate lanes that repeated a d27 suite with the same config (core v12/tsen/custts, es esasr/tses,
scene, asrfull) are dropped: their runs were identical to the d27 ones. New: lsm (public LibriSpeechMix 2mix/3mix, observation).
usage: python3 scripts/make_delivery_v3.py"""
import re, shutil
from pathlib import Path
E = Path(__file__).resolve().parents[1]
V2, V3 = E / "configs/delivery-v2", E / "configs/delivery-v3"
NEW = {
    "open-audio-llm/ts-asr-benchmark@v12-20261022": "asr/ts-asr-benchmark@v20-20261210",
    "open-audio-llm/ts-asr-benchmark-en@v1-20261031": "asr/ts-asr-benchmark-en@v4-20261210",
    "open-audio-llm/ts-asr-benchmark-es@v2-20261111": "asr/ts-asr-benchmark-es@v4-20261210",
    "asr/ts-asr-benchmark-ar@v2-20261127": "asr/ts-asr-benchmark-ar@v4-20261210",
    "asr/ts-asr-benchmark-pt@v2-20261117": "asr/ts-asr-benchmark-pt@v4-20261210",
    "open-audio-llm/ts-asr-crosslingual@v1-20261109": "asr/ts-asr-crosslingual@v2-20261210",
    "open-audio-llm/ts-asr-crosslingual-en@v1-20261109": "asr/ts-asr-crosslingual-en@v2-20261210",
    "open-audio-llm/ts-asr-crosslingual-es@v1-20261111": "asr/ts-asr-crosslingual-es@v2-20261210",
    "asr/ts-asr-crosslingual-ar@v1-20261127": "asr/ts-asr-crosslingual-ar@v2-20261210",
    "asr/ts-asr-crosslingual-pt@v1-20261117": "asr/ts-asr-crosslingual-pt@v2-20261210",
    "open-audio-llm/ts-asr-first-other-pair@v1-20261207": "asr/ts-asr-first-other-pair@v2-20261210",
    "tdtech/badcase@v3-20261104": "tdtech/badcase@v4-20261210",
    "open-audio-llm/ts-asr-first-other@v3-20261105": "asr/ts-asr-first-other@v4-20261210",
    "open-audio-llm/ts-asr-hotwords@v1-20261102": "asr/ts-asr-hotwords@v2-20261210",
    "open-audio-llm/ts-asr-hotwords-es@v1-20261111": "asr/ts-asr-hotwords-es@v2-20261210",
    "asr/ts-asr-hotwords-pt@v1-20261117": "asr/ts-asr-hotwords-pt@v2-20261210",
    "asr/ts-asr-hotwords-ar@v1-20261127": "asr/ts-asr-hotwords-ar@v2-20261210",
}
# (v3 dir, v3 name) <- (v2 dir, v2 name); None = dropped
PLAN = {"d27": {"v12": "zh", "ts-en": "en", "ts-es-v1": None, "ts-es-v2": "es"},
        "ar": {"tsarv1": None, "tsarv2": "tsar"}, "pt": {"tsptv2": "tspt"}, "pair": {}, "meeting": {},
        "ctx": {"context-correction-v2-think": None}}
SRC = {"ctx": "eval-k0grpo-avg3"}
if V3.exists():
    shutil.rmtree(V3)
for d, ren in PLAN.items():
    (V3 / d).mkdir(parents=True)
    for f in sorted((V2 / SRC.get(d, d)).glob("after-training-*.yaml")):
        old = f.name[len("after-training-"):-5]
        new = ren.get(old, old)
        if new is None:
            continue
        text = f.read_text()
        m = re.search(r"^eval_set: (\S+)", text, re.M)
        if m and m.group(1) in NEW:
            text = text.replace(m.group(0), "eval_set: " + NEW[m.group(1)])
            if NEW[m.group(1)].startswith("tdtech/badcase@v4"):  # the owner column goes through the TS server
                text = re.sub(r"^(served_model: .*)$", r"\1\ntsasr_server_url: http://127.0.0.1:1\ntsasr_served_model: placeholder", text, flags=re.M)
        text = f"# delivery-v3（scripts/make_delivery_v3.py）：由 delivery-v2/{SRC.get(d, d)}/{f.name} 换评测集版本。\n" + text
        (V3 / d / f"after-training-{new}.yaml").write_text(text)
LSM = Path("/workspace/workspace/mingdong/repo/amphion-eval/runs/open-tsasr-benchmarks-20261209/diag")
(V3 / "lsm").mkdir()
shutil.copy(LSM / "public-ts-lsm23.yaml", V3 / "lsm/eval-set-lsm23.yaml")
at = (LSM / "at-v18aes-5s.yaml").read_text()
at = at.replace("data_config: ./eval-set-lsm23.yaml", f"data_config: {V3 / 'lsm/eval-set-lsm23.yaml'}")
(V3 / "lsm/after-training-lsm.yaml").write_text(
    "# delivery-v3：公开 LibriSpeechMix 2mix/3mix 观察项（amphion-eval-1d 的 diag/at-v18aes-5s.yaml；数据目录见 job_delivery_v3.sh）。\n" + at)
for d in sorted(V3.iterdir()):
    print(d.name, sorted(p.name[15:-5] for p in d.glob("after-training-*.yaml")))
