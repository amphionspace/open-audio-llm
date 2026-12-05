"""tasks/32 (12-05): eval templates for the delivery package with its optional confidence gate turned on.
Writes configs/gate-templates/: g/ holds asr-benchmark split into 4 parts of ~65k rows each (by label, so one GPU per part
finishes in a quarter of the time; per-source metrics are unchanged) and hotword-bench limited to 1,500 samples per
source (seed 42; compared with the full gate-off run on the same sample ids); d27/ and ar/ link to the usual templates.
usage: make_pkg_gate_templates.py
"""
import os
import re

import yaml

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(E, "configs", "gate-templates")
D27 = os.path.join(E, "configs", "d27-templates", "d27")
PARTS = [
    ["police_v6_8h", "gigaspeech", "mls", "librispeech_test_other", "librispeech_test_clean", "thchs30"],
    ["wenetspeech_test_net", "aishell3", "common_voice_zh", "police_v6_acceptance_205", "police_v6_expanded"],
    ["magicdata", "common_voice_en", "talcs", "wenetspeech_test_meeting", "wenetspeech_chuan_test_hard"],
]  # part 4 = every other label
HOTWORD_SAMPLES = 1500

os.makedirs(os.path.join(T, "g"), exist_ok=True)
for name, target in (("d27", "../d27-templates/d27"), ("ar", "../ar-templates/ar")):
    link = os.path.join(T, name)
    if not os.path.islink(link):
        os.symlink(target, link)
src = open(os.path.join(D27, "after-training-asr-benchmark.yaml"), encoding="utf-8").read()
data_path = re.search(r"^data_config: (.*)$", src, re.M).group(1).strip()
data = yaml.safe_load(open(data_path, encoding="utf-8"))
labels = [s["label"] for s in data["evaluation"]]
used = {x for p in PARTS for x in p}
assert used <= set(labels), used - set(labels)
parts = PARTS + [[x for x in labels if x not in used]]
for i, keep in enumerate(parts, 1):
    part = dict(data)
    part["evaluation"] = [s for s in data["evaluation"] if s["label"] in keep]
    part["groups"] = [{**g, "labels": [x for x in g["labels"] if x in keep]} for g in data["groups"]]
    part["groups"] = [g for g in part["groups"] if g["labels"]]
    out = os.path.join(T, "g", f"asr-benchmark-data-p{i}.yaml")
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# {os.path.basename(data_path)} restricted to part {i} of 4 (make_pkg_gate_templates.py)\n")
        yaml.safe_dump(part, f, allow_unicode=True, sort_keys=False)
    with open(os.path.join(T, "g", f"after-training-asrb-p{i}.yaml"), "w", encoding="utf-8") as f:
        f.write(re.sub(r"^data_config: .*$", f"data_config: {out}", src, count=1, flags=re.M))
hw = open(os.path.join(D27, "after-training-hotword-bench.yaml"), encoding="utf-8").read()
hw, n = re.subn(r"^(\s+)samples_per_source: 0$", rf"\g<1>samples_per_source: {HOTWORD_SAMPLES}", hw, flags=re.M)
assert n == 1
open(os.path.join(T, "g", f"after-training-hwb-s{HOTWORD_SAMPLES}.yaml"), "w", encoding="utf-8").write(hw)
print({i + 1: len(p) for i, p in enumerate(parts)}, sum(len(p) for p in parts), "labels of", len(labels))
