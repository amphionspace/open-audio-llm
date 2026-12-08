"""tasks/39 (README "配方"): round 10 = round 9's n6k arm (configs/t37-ce-data-n6k.yaml; same start = 12.05, teacher,
replay stream t35-replay-data-pt.yaml, LR, code-v7) with the fixes from tasks/37 README "原因定位（12-08）":
1. events-fsd50k empty rows: exclude the 54 clips the original Qwen3-ASR transcribes as real sentences
   (task39-round10/events-speech-exclude.txt), on both the plain and the hotword_negative row.
2. Portuguese share ~70% -> ~55%: every Portuguese row that is not a nonspeech (empty-target) row is scaled by PT_SCALE.
3. English and Spanish plain ASR to ~8% each: GigaSpeech train (podcast / YouTube, natural background music; the rows
   that went empty were speech over music) x EN_GS, common_voice_en / librispeech x EN_OTHER; common_voice_es /
   mls_es x ES. Babble-speech rows are not scaled.
Arms differ only in asr_babble_speech_pool@ar: b4796 (round 9) and b823 (round 8 pt arm), to test whether it drives the
round-9 hotword-bench GigaSpeech empties.
usage: oal-train python -I make_t39_configs.py   (writes configs/t39-ce-data-<arm>.yaml, train-t39-<arm>.yaml)"""
import collections
from pathlib import Path

import yaml

E = Path(__file__).resolve().parents[1]
C = E / "configs"
RANKS = 16
T39 = Path("/workspace/data/ts-overlap-20261119/task39-round10")
BASE_CE, BASE_TRAIN = C / "t37-ce-data-n6k.yaml", C / "train-t37-n6k.yaml"
EVENTS = ("ts_nonspeech_pool", "events-fsd50k-20261205")
EVENTS_EXCLUDE = T39 / "events-speech-exclude.txt"
PT_SCALE, EN_GS, EN_OTHER, ES = 0.75, 3.0, 1.8, 4.3
ARMS = {"b4796": 4796, "b823": 823}
NAME = "AmphionASR-ts-overlap-t39-{arm}-from-1205r7-t37n6k-evclean-pt075-enes8pct-ce"


def lang(r):
    v = f"{r['dataset_id']} {r.get('version', '')} {r.get('split', '')}"
    if "pt-" in v or "_pt" in v or r.get("split") == "pt":
        return "pt"
    if r["dataset_id"] in ("gigaspeech", "common_voice_en", "librispeech"):
        return "en"
    if r["dataset_id"] in ("common_voice_es", "mls_es"):
        return "es"
    return "other"


def ce_config(arm, babble):
    ce = yaml.safe_load(BASE_CE.read_text())
    ev = [r for r in ce["train"] if (r["dataset_id"], r["version"]) == EVENTS]
    assert len(ev) == 2 and not any("exclude_records" in r for r in ev)
    for r in ev:
        r["exclude_records"] = str(EVENTS_EXCLUDE)
    (bab,) = [r for r in ce["train"] if r["dataset_id"] == "asr_babble_speech_pool" and r.get("split") == "ar"]
    assert bab["weight"] == 4796, bab
    bab["weight"] = babble
    n = collections.Counter()
    for r in ce["train"]:
        g = lang(r)
        if g == "pt" and "nonspeech" not in r:
            r["weight"] = max(1, round(r["weight"] * PT_SCALE)); n["pt"] += 1
        elif g == "en" and r.get("task") == "asr" and "nonspeech" not in r:
            r["weight"] = round(r["weight"] * (EN_GS if r["dataset_id"] == "gigaspeech" else EN_OTHER)); n["en"] += 1
        elif g == "es" and r.get("task") == "asr" and "nonspeech" not in r:
            r["weight"] = round(r["weight"] * ES); n["es"] += 1
    assert n["en"] == 3 and n["es"] == 3, n
    (evp,) = [r for r in ev if not r.get("hotword_negative")]
    evp["weight"] += (-sum(s["weight"] for s in ce["train"])) % RANKS
    epoch = sum(s["weight"] for s in ce["train"])
    assert epoch % RANKS == 0
    ce["replay"] = {"epoch_samples": epoch, "window_samples": epoch}
    share = collections.Counter()
    for r in ce["train"]:
        g = lang(r)
        share[g + (" asr" if r.get("task") == "asr" and "nonspeech" not in r and g in ("en", "es") else "")] += r["weight"]
    steps = epoch // RANKS
    print(f"{arm}: CE {epoch} = {RANKS} x {steps} steps; rows scaled {dict(n)}; share "
          + ", ".join(f"{k} {100 * v / epoch:.1f}%" for k, v in sorted(share.items())))
    (C / f"t39-ce-data-{arm}.yaml").write_text(
        f"# tasks/39 arm {arm}, CE stream of scripts/ctx_kl_train.py; written by scripts/make_t39_configs.py (see its docstring).\n"
        f"# = configs/{BASE_CE.name} with events-fsd50k minus 54 speech clips, Portuguese x{PT_SCALE}, English / Spanish plain ASR up,\n"
        f"# asr_babble_speech_pool@ar {babble}. Epoch = window = {epoch} = {RANKS} x {steps} steps.\n"
        + yaml.safe_dump(ce, allow_unicode=True, sort_keys=False, width=160))
    return steps


def train_config(arm, steps):
    head, body = BASE_TRAIN.read_text().split("version: 1\n", 1)
    old_name = "AmphionASR-ts-overlap-t37-n6k-from-1205r7-t35pt-arbabble4796-zhenests6k-ce-21339steps-codev7"
    name = f"{NAME.format(arm=arm)}-{steps}steps-codev7"
    assert len(name) <= 123, "W&B names are <= 128 chars incl. -NNN"
    reps = [("configs/t37-ce-data-n6k.yaml", f"configs/t39-ce-data-{arm}.yaml", 2),
            ("task37-round9/n6k/checkpoints", f"task39-round10/{arm}/checkpoints", 1),
            ("../tasks/37-round9-pt-tsce/attempts-n6k}", f"../tasks/39-round10/attempts-{arm}}}", 1),
            ("  steps: 21339\n", f"  steps: {steps}\n", 1),
            (f"  name: {old_name}\n", f"  name: {name}\n", 1)]
    for a, b, k in reps:
        assert body.count(a) == k, (arm, a, body.count(a))
        body = body.replace(a, b)
    (C / f"train-t39-{arm}.yaml").write_text(
        f"# tasks/39 arm {arm}: {BASE_TRAIN.name} with CE t39-ce-data-{arm}.yaml, steps {steps} (one CE epoch); same start\n"
        "# (12.05 = round 7 checkpoint-19332), teacher and replay stream; own checkpoint_root, attempts dir and W&B name.\n"
        "# Written by scripts/make_t39_configs.py.\nversion: 1\n" + body)


def main():
    assert len(EVENTS_EXCLUDE.read_text().split()) == 54
    for arm, babble in ARMS.items():
        train_config(arm, ce_config(arm, babble))
        print("wrote", f"t39-ce-data-{arm}.yaml", f"train-t39-{arm}.yaml")


if __name__ == "__main__":
    main()
