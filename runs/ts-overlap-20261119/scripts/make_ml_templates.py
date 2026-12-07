"""New-language (ru/ja/ko/id/th) eval templates and lanes for job_ml_baseline.sh.

The 34 sets (amphion-eval c9a16e1, MR feat/ml-eval-sets, @v1/v2-20261204) are the Arabic suites' counterparts, so each
template is the Arabic one (configs/ar-templates, task 30) with only `eval_set` changed; Korean has no cross-lingual set.
Lanes: the 34 suites go longest-first onto 4 lanes by request count (/workspace/data/ts-overlap-20261119/ml-baseline/
set-sizes.json, from the registry's record counts), so the node's 4 GPU pairs finish together.
usage: make_ml_templates.py   (writes configs/ml-templates/ml/, prints the 4 lane strings)"""
import json
from pathlib import Path

E = Path(__file__).resolve().parent.parent
AR = E / "configs/ar-templates/ar"
OUT = E / "configs/ml-templates/ml"
SIZES = Path("/workspace/data/ts-overlap-20261119/ml-baseline/set-sizes.json")
LANGS = ("ru", "ja", "ko", "id", "th")
LANES = 4  # one node: 8 GPUs, an ASR + a TS server per lane
# Arabic template name -> (new name pattern, eval set pattern)
KINDS = {"arasr": ("{l}asr", "{l}-asr-test@v1-20261204"),
         "arbab": ("{l}bab", "asr-babble-bench-{l}@v1-20261204"),
         "arhw": ("{l}hw", "hotword-bench-{l}@v1-20261204"),
         "tsarhot": ("ts{l}hot", "ts-asr-hotwords-{l}@v1-20261204"),
         "tsarv1": ("ts{l}v1", "ts-asr-benchmark-{l}@v1-20261204"),
         "tsarv2": ("ts{l}v2", "ts-asr-benchmark-{l}@v2-20261204"),
         "xlar": ("xl{l}", "ts-asr-crosslingual-{l}@v1-20261204")}
# th-asr-test v1 had one GigaSpeechBench supervision 0.046 s past its recording's end, which ae refuses (12-06 10:29Z);
# v2 (gigaspeech_bench@th-eval-v1.1-20261206, adc #405) trims that one duration and is otherwise identical.
REPLACED = {"th-asr-test@v1-20261204": "th-asr-test@v2-20261206"}


def main():
    sizes = json.loads(SIZES.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    suites = []
    for ar_name, (pattern, eval_set) in KINDS.items():
        lines = (AR / f"after-training-{ar_name}.yaml").read_text().splitlines()
        assert sum(line.startswith("eval_set:") for line in lines) == 1, ar_name
        for lang in LANGS:
            name, es = pattern.format(l=lang), eval_set.format(l=lang)
            if es not in sizes:  # ts-asr-crosslingual-ko: not built (too few bilingual Korean speakers)
                continue
            body = [f"eval_set: asr/{REPLACED.get(es, es)}" if line.startswith("eval_set:") else line for line in lines]
            if body[0].startswith("#"):
                body[0] = f"# 新语种评测模板（make_ml_templates.py 由阿语模板 {ar_name} 生成，只改 eval_set）；eval_lanes.sh 填入模型名、端口与服务名。"
            (OUT / f"after-training-{name}.yaml").write_text("\n".join(body) + "\n")
            suites.append((sizes[es], f"ml/{name}"))
    assert len(suites) == 34, len(suites)
    lanes = [[0, []] for _ in range(LANES)]
    for n, suite in sorted(suites, reverse=True):
        lane = min(lanes, key=lambda x: x[0]); lane[0] += n; lane[1].append(suite)
    for total, names in lanes:
        print(total, " ".join(names))


if __name__ == "__main__":
    main()
