"""tasks/37 (README "配方"): round 9, round 8's pt arm (configs/t35-ce-data-pt.yaml, same start = 12.05 weights, teacher,
replay stream t35-replay-data-pt.yaml, LR, code-v7) with two changes for the gates it failed:
1. Arabic babble retention (asr-babble-bench-ar +1.34 vs 12.05): the pt arm kept Arabic speech-in-babble at 823 CE rows
   (mirroring Spanish), round 7 had 4,796; back to round 7's 4,796.
2. RAMC meeting false alarms (8.24 vs gate 7.42) and the Spanish TS rows of the 27 delivery suites: in the pt arm's CE
   the only TS rows are Portuguese and Arabic, zh / en / es presence is held by the replay KL alone. tasks/34 round 2's
   change 3 (make_t34r2_configs, written 12-03, never run): the replay's zh / en / es single-speaker mixes enter the CE
   stream as present-only and absent-only rows, online_mix copied verbatim, present : absent at the replay's ratio,
   NEG rows per language. Two arms by dose, no direct evidence for either: n6k (6,000 per language, tasks/34's value)
   and n3k (3,000).
The epoch grows by the added rows (one CE epoch is the run, as before).
usage: oal-train python -I make_t37_configs.py   (writes configs/t37-ce-data-<arm>.yaml, train-t37-<arm>.yaml)"""
import copy
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_t34r2_configs as r2  # noqa: E402  (SINGLE, integer_weights; its argv defaults are unused here)

E = Path(__file__).resolve().parents[1]
C = E / "configs"
RANKS = 16
T37 = Path("/workspace/data/ts-overlap-20261119/task37-round9")
T35_CE, T35_REPLAY, T35_TRAIN = C / "t35-ce-data-pt.yaml", C / "t35-replay-data-pt.yaml", C / "train-t35-pt.yaml"
AR_BABBLE_R7 = 4796
ARMS = {"n6k": 6000, "n3k": 3000}
NAME = "AmphionASR-ts-overlap-t37-{arm}-from-1205r7-t35pt-arbabble4796-zhenests{neg}k-ce"
EVENTS = ("ts_nonspeech_pool", "events-fsd50k-20261205")


def ts_rows(replay, neg):
    out = []
    for lang, (ds, split, prefix) in r2.SINGLE.items():
        pair = {}
        for r in replay["train"]:
            if r["dataset_id"] == ds and r.get("split") == split and str(r["version"]).startswith(prefix):
                p = r["online_mix"]["absent_prob"]
                if p in (0.0, 1.0):
                    assert p not in pair, (lang, p)
                    pair[p] = r
        assert set(pair) == {0.0, 1.0}, (lang, pair.keys())
        w = r2.integer_weights([pair[0.0]["weight"], pair[1.0]["weight"]], neg)
        for p, wi in zip((0.0, 1.0), w):
            row = {k: copy.deepcopy(v) for k, v in pair[p].items() if k != "replay_kl"}
            row["weight"] = wi
            out.append(row)
        print(f"  {lang}: {ds}/{split} present {w[0]} + absent {w[1]} (replay {pair[0.0]['weight']} : {pair[1.0]['weight']})")
    return out


def ce_config(arm, neg, replay):
    ce = yaml.safe_load(T35_CE.read_text())
    assert not any(r["dataset_id"] == "ts_scene_pool" and r.get("split") in ("zh", "en", "es") for r in ce["train"])
    assert not any(r["dataset_id"] in ("aishellmix", "librimix") for r in ce["train"])
    (bab,) = [r for r in ce["train"] if r["dataset_id"] == "asr_babble_speech_pool" and r.get("split") == "ar"]
    assert bab["weight"] == 823, bab
    bab["weight"] = AR_BABBLE_R7
    ce["train"] += ts_rows(replay, neg)
    (ev,) = [s for s in ce["train"] if (s["dataset_id"], s["version"]) == EVENTS and not s.get("hotword_negative")]
    ev["weight"] += (-sum(s["weight"] for s in ce["train"])) % RANKS
    epoch = sum(s["weight"] for s in ce["train"])
    assert epoch % RANKS == 0
    ce["replay"] = {"epoch_samples": epoch, "window_samples": epoch}
    steps = epoch // RANKS
    print(f"{arm}: CE {epoch} = {RANKS} x {steps} steps (events plain row {ev['weight']})")
    (C / f"t37-ce-data-{arm}.yaml").write_text(
        f"# tasks/37 arm {arm}, CE stream of scripts/ctx_kl_train.py; written by scripts/make_t37_configs.py (see its docstring).\n"
        f"# = configs/{T35_CE.name} with asr_babble_speech_pool@ar 823 -> {AR_BABBLE_R7} and zh / en / es single-speaker TS\n"
        f"# present-only + absent-only rows from the replay ({neg} per language). Epoch = window = {epoch} = {RANKS} x {steps} steps.\n"
        + yaml.safe_dump(ce, allow_unicode=True, sort_keys=False, width=160))
    return steps


def train_config(arm, neg, steps):
    head, body = T35_TRAIN.read_text().split("version: 1\n", 1)
    old_name = "AmphionASR-ts-overlap-t35-pt-from-1205r7-ptv3ce-arretain-fsd50kevents-musannoise-19965steps-codev7"
    name = f"{NAME.format(arm=arm, neg=neg // 1000)}-{steps}steps-codev7"
    assert len(name) <= 123, "W&B names are <= 128 chars incl. -NNN"
    reps = [("configs/t35-ce-data-pt.yaml", f"configs/t37-ce-data-{arm}.yaml", 2),
            ("task35-round8/pt/checkpoints", f"task37-round9/{arm}/checkpoints", 1),
            ("../tasks/35-round8-pt-events/attempts-pt}", f"../tasks/37-round9-pt-tsce/attempts-{arm}}}", 1),
            ("  steps: 19965\n", f"  steps: {steps}\n", 1),
            (f"  name: {old_name}\n", f"  name: {name}\n", 1)]
    for a, b, n in reps:
        assert body.count(a) == n, (arm, a, body.count(a))
        body = body.replace(a, b)
    (C / f"train-t37-{arm}.yaml").write_text(
        f"# tasks/37 arm {arm}: {T35_TRAIN.name} with CE t37-ce-data-{arm}.yaml, steps {steps} (one CE epoch); same start\n"
        "# (12.05 = round 7 checkpoint-19332), teacher and replay stream; own checkpoint_root, attempts dir and W&B name.\n"
        "# Written by scripts/make_t37_configs.py.\nversion: 1\n" + body)


def main():
    T37.mkdir(parents=True, exist_ok=True)
    replay = yaml.safe_load(T35_REPLAY.read_text())
    for arm, neg in ARMS.items():
        steps = ce_config(arm, neg, replay)
        train_config(arm, neg, steps)
        print("wrote", f"t37-ce-data-{arm}.yaml", f"train-t37-{arm}.yaml", "steps", steps)


if __name__ == "__main__":
    main()
