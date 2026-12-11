"""tasks/39 (README "配方"): round 9's n3k arm (configs/t37-ce-data-n3k.yaml, t35-replay-data-pt.yaml, train-t37-n3k.yaml;
same start = 12.05 weights, teacher, LR, code-v7) with only the hotword data changed, so n3k is the control:
1. Arabic and Portuguese asr_hotwords rows -> their <parent>-hwconf-v1-20261207 versions (adc #417): same record ids,
   text and hotwords, plus metadata.confusable_hotwords (sound-alike + retrieval-neighbour words nobody says); weights
   stay. Row filters are carried over as one id list: the new records have no custom.clean and full ids embed the
   version, so each row gets include_records = (parent include list ∩ parent clean pass − parent exclude list) re-keyed
   to the new records' raw ids, and drops require_clean_pass / exclude_records. Same rows as n3k (checked against the records).
2. Optional (--zh DATASET@VERSION [--zh-include FILE]): a Chinese spontaneous-speech asr_hotwords row with confusables,
   weight ZH_WEIGHT (= the largest Portuguese hotword row), added to the CE stream; the epoch grows by it.
3. Arm ptzh (--zh DS@VER --zh-split --no-ar, 12-10 after arptzh's gate): the Arabic replay rows stay on n3k (arpt's
   Arabic hotword recall dropped), and the zh confusable row takes half of the same dataset's plain asr row weight
   instead of adding ZH_WEIGHT, so the dataset's share of the mix stays at n3k's (arptzh tripled wenetspeech and
   output more on babble / empty audio).
4. Arms num30 / num50 (--numbers DS@VER [--max-hotwords 50], 12-10, Dingqiao number readout): n3k exactly (no pt / ar
   swaps) + one Chinese phone / ID readout asr_hotwords row, weight NUM_WEIGHT (half its 22k records), whose
   metadata.confusable_hotwords are 5-50 police words nobody says; num50 also raises max_hotwords 30 -> 50 (online
   lists are <= 50; at 30 the confusable list is cut to 30). n3k is the control for both.
5. Arm n3kseed (--reseed SEED, 12-11 after num30 / num50 / ptzh / arptzh all output more on blank audio than n3k):
   n3k exactly, only the CE stream's data seed (n3k: 20261106) changes -> another source interleave, per-source order and
   hotword draws. Measures how far a reshuffled n3k moves on its own (n3k was picked as round 9's best arm).
usage: oal-train python -I make_t39_configs.py [--zh DS@VER [--zh-include FILE] [--zh-split] [--no-ar]]
       oal-train python -I make_t39_configs.py --numbers DS@VER [--max-hotwords 50]
       oal-train python -I make_t39_configs.py --reseed SEED
writes configs/t39-ce-data-<arm>.yaml, t39-replay-data.yaml, train-t39-<arm>.yaml (arm = arpt, arptzh with --zh, ptzh
with --zh --zh-split --no-ar)"""
import argparse
import gzip
import json
from pathlib import Path

import yaml

E = Path(__file__).resolve().parents[1]
C = E / "configs"
RANKS = 16
HWCONF = "-hwconf-v1-20261207"
ZH_WEIGHT = 13060
NUM_WEIGHT = 11000
T37_CE, T35_REPLAY, T37_TRAIN = C / "t37-ce-data-n3k.yaml", C / "t35-replay-data-pt.yaml", C / "train-t37-n3k.yaml"
EVENTS = ("ts_nonspeech_pool", "events-fsd50k-20261205")
NAME = "AmphionASR-ts-overlap-t39-{arm}-from-1205r7-t37n3k-hotword-confusables"
CATALOG = Path("/workspace/data/registry/catalog")
DATA = Path("/workspace/data/datasets")
RECORDS = Path("/workspace/data/ts-overlap-20261119/task39-hotword-confusables/records")


def registered(ds, ver):
    return any(f"dataset_id: {ds}\n  version: {ver}\n" in p.read_text() for p in CATALOG.glob("*.yaml"))


def ids(path):
    return {line.strip().split(":", 2)[2] for line in open(path) if line.strip()}


def carry_filters(r, old):
    ds, split = r["dataset_id"], r["split"]
    (sup,) = [f for f in (DATA / ds / "versions" / old).glob(f"*supervisions_{split}.jsonl.gz")]
    keep = set()
    for line in gzip.open(sup, "rt"):
        x = json.loads(line)
        if not r.get("require_clean_pass") or ((x.get("custom") or {}).get("clean") or {}).get("pass") is True:
            keep.add(x["id"])
    if r.get("include_records"):
        keep &= ids(r["include_records"])
    if r.get("exclude_records"):
        keep -= ids(r["exclude_records"])
    new = {json.loads(line)["id"] for line in gzip.open(DATA / ds / "versions" / r["version"] / "records" / f"{split}.jsonl.gz", "rt")}
    assert keep and keep <= new, (ds, len(keep), len(keep - new))
    RECORDS.mkdir(parents=True, exist_ok=True)
    out = RECORDS / f"include-{ds}@{r['version']}-{split}.txt"
    # record-format versions (records/<split>.jsonl.gz) match include ids against the raw record id, no prefix
    out.write_text("".join(f"{i}\n" for i in sorted(keep)))
    for k in ("require_clean_pass", "exclude_records"):
        r.pop(k, None)
    r["include_records"] = str(out)
    print(f"  {ds}@{old}: {len(keep)} rows")


def swap(rows, lang_prefixes):
    n = 0
    for r in rows:
        if r.get("task") == "asr_hotwords" and r["version"].startswith(lang_prefixes) and HWCONF not in r["version"]:
            old = r["version"]
            r["version"] += HWCONF
            assert registered(r["dataset_id"], r["version"]), (r["dataset_id"], r["version"])
            carry_filters(r, old)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zh")
    ap.add_argument("--zh-include")
    ap.add_argument("--zh-split", action="store_true")
    ap.add_argument("--no-ar", action="store_true")
    ap.add_argument("--numbers")
    ap.add_argument("--max-hotwords", type=int, default=30)
    ap.add_argument("--reseed", type=int)
    a = ap.parse_args()
    assert not (a.reseed and (a.zh or a.numbers or a.max_hotwords != 30)), "n3kseed = --reseed only"
    assert a.zh_split == a.no_ar and (a.zh or not a.zh_split), "ptzh = --zh --zh-split --no-ar"
    assert not (a.numbers and a.zh) and (a.numbers or a.max_hotwords == 30), "num arms = --numbers [--max-hotwords]"
    arm = "n3kseed" if a.reseed else f"num{a.max_hotwords}" if a.numbers else "ptzh" if a.zh_split else "arptzh" if a.zh else "arpt"

    replay = yaml.safe_load(T35_REPLAY.read_text())
    n3k_streams = a.numbers or a.reseed
    if not n3k_streams:
        n = swap(replay["train"], ("ar-",))
        assert n == 3, n
    if not (a.no_ar or n3k_streams):
        (C / "t39-replay-data.yaml").write_text(
            "# tasks/39 replay stream = configs/t35-replay-data-pt.yaml with the 3 Arabic asr_hotwords rows on their\n"
            f"# {HWCONF[1:]} versions (same ids/weights). Written by scripts/make_t39_configs.py.\n"
            + yaml.safe_dump(replay, allow_unicode=True, sort_keys=False, width=160))

    ce = yaml.safe_load(T37_CE.read_text())
    if a.numbers:
        ds, ver = a.numbers.split("@")
        assert registered(ds, ver), a.numbers
        row = {"dataset_id": ds, "version": ver, "split": "train", "task": "asr_hotwords", "weight": NUM_WEIGHT}
        ce["train"].append(row)
        assert ce["hotwords"]["max_hotwords"] == 30
        ce["hotwords"]["max_hotwords"] = a.max_hotwords
    elif a.reseed:
        assert ce["seed"] == 20261106 != a.reseed, (ce["seed"], a.reseed)
        ce["seed"] = a.reseed
    else:
        n = swap(ce["train"], ("pt-",))
        assert n == 9, n
    if a.zh:
        ds, ver = a.zh.split("@")
        assert registered(ds, ver), a.zh
        weight = ZH_WEIGHT
        if a.zh_split:
            (plain,) = [s for s in ce["train"] if s["dataset_id"] == ds and s.get("task") == "asr" and ver.startswith(s["version"])]
            weight = plain["weight"] // 2
            plain["weight"] -= weight
        row = {"dataset_id": ds, "version": ver, "split": "train", "task": "asr_hotwords", "weight": weight}
        if a.zh_include:
            row["include_records"] = str(Path(a.zh_include).resolve())
        ce["train"].append(row)
    (ev,) = [s for s in ce["train"] if (s["dataset_id"], s["version"]) == EVENTS and not s.get("hotword_negative")]
    ev["weight"] += (-sum(s["weight"] for s in ce["train"])) % RANKS
    epoch = sum(s["weight"] for s in ce["train"])
    ce["replay"] = {"epoch_samples": epoch, "window_samples": epoch}
    steps = epoch // RANKS
    (C / f"t39-ce-data-{arm}.yaml").write_text(
        (f"# tasks/39 arm {arm}, CE stream = configs/{T37_CE.name} + {a.numbers} (weight {NUM_WEIGHT}), max_hotwords "
         f"{a.max_hotwords}" if a.numbers else
         f"# tasks/39 arm {arm}, CE stream = configs/{T37_CE.name} with data seed {a.reseed} (n3k: 20261106)" if a.reseed else
         f"# tasks/39 arm {arm}, CE stream = configs/{T37_CE.name} with the 9 Portuguese asr_hotwords rows on their\n"
         f"# {HWCONF[1:]} versions") + (f" + zh {a.zh} (weight {row['weight']}" + (", taken from its plain asr row" if a.zh_split else "") + ")" if a.zh else "")
        + f". Epoch = window = {epoch} = {RANKS} x {steps} steps. Written by scripts/make_t39_configs.py.\n"
        + yaml.safe_dump(ce, allow_unicode=True, sort_keys=False, width=160))

    head, body = T37_TRAIN.read_text().split("version: 1\n", 1)
    old = "AmphionASR-ts-overlap-t37-n3k-from-1205r7-t35pt-arbabble4796-zhenests3k-ce-20776steps-codev7"
    name = f"{NAME.format(arm=arm)}-{steps}steps-codev7"
    assert len(name) <= 123
    here = str(C)
    reps = [("/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119/configs/t37-ce-data-n3k.yaml",
             f"{here}/t39-ce-data-{arm}.yaml", 2),
            ("/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119/configs/t35-replay-data-pt.yaml",
             f"{here}/t39-replay-data.yaml" if not (a.no_ar or n3k_streams) else
             "/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119/configs/t35-replay-data-pt.yaml", 2),
            ("task37-round9/n3k/checkpoints", f"task39-hotword-confusables/{arm}/checkpoints", 1),
            ("../tasks/37-round9-pt-tsce/attempts-n3k}", f"../tasks/39-hotword-confusables/attempts-{arm}}}", 1),
            ("  steps: 20776\n", f"  steps: {steps}\n", 1),
            (f"  name: {old}\n", f"  name: {name}\n", 1)]
    for x, y, k in reps:
        assert body.count(x) == k, (x, body.count(x))
        body = body.replace(x, y)
    (C / f"train-t39-{arm}.yaml").write_text(
        f"# tasks/39 arm {arm}: {T37_TRAIN.name} with CE t39-ce-data-{arm}.yaml and replay t39-replay-data.yaml, steps {steps};\n"
        "# same start (12.05), teacher, LR, code-v7; own checkpoint_root, attempts dir and W&B name.\n"
        "# Written by scripts/make_t39_configs.py.\nversion: 1\n" + body)
    print(arm, "CE", epoch, "steps", steps, "events row", ev["weight"])


if __name__ == "__main__":
    main()
