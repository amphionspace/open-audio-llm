"""tasks/41 (README "配方"): round 11 = one more stage-2 epoch from 12.05 on its own round-7 recipe (CE
t32-ce-data-noctx-r7.yaml, replay t32-replay-data-r7.yaml; start, teacher = 12.05, LR, code-v7 as rounds 8-10), with the
fix for the turn-taking leak (README "原因"): after the target stops, 12.05 goes on transcribing the next speaker
(handover, tdtech owner mode, LSM 3mix). Every stage-1 encoder has it; in stage 2 the zh/en handover and alt-twins pools
sit only in the replay, whose KL pulls toward the leaking teacher, and the CE has no zh/en turn-taking TS at all.
Both arms:
- drop the 12 zh/en handover / alt-twins rows from the replay (no KL toward the teacher on these shapes);
- add LEAK_N samples per epoch of turn-taking TS to the CE.
Arms differ only in that CE data:
- real: ts_scene_pool@realoverlap-pair-v1-20261209 (real two-track conversations, every present speaker one row, about
  13% absent-speaker negatives), zh minus its eval-isolation list + en, at their record counts;
- syn:  the same 12 synthetic rows the replay had (online_mix, exclude lists as there), as CE, weights in the replay's
  proportions scaled to LEAK_N.
usage: oal-train python -I make_t41_configs.py   (writes configs/t41-ce-data-<arm>.yaml, t41-replay-data.yaml,
train-t41-<arm>.yaml)"""
import copy
from pathlib import Path

import yaml

E = Path(__file__).resolve().parents[1]
C = E / "configs"
RANKS = 16
BASE_CE, BASE_REPLAY, BASE_TRAIN = C / "t32-ce-data-noctx-r7.yaml", C / "t32-replay-data-r7.yaml", C / "train-t39-b823.yaml"
REAL = "realoverlap-pair-v1-20261209"
REAL_ROWS = [{"dataset_id": "ts_scene_pool", "version": REAL, "split": "zh", "weight": 16120,
              "exclude_records": f"/workspace/data/datasets/ts_scene_pool/versions/{REAL}/exclude-records-eval-isolation.txt"},
             {"dataset_id": "ts_scene_pool", "version": REAL, "split": "en", "weight": 4718}]
LEAK_N = sum(r["weight"] for r in REAL_ROWS)  # 20,838
NAME = "AmphionASR-ts-overlap-t41-{arm}-from-1205r7-turntaking-ce-noreplay"


def leak_row(r):
    return r["dataset_id"] == "ts_scene_pool" and r.get("split") in ("zh", "en") and (
        "handover" in r["version"] or "alt-twins" in r["version"])


def replay_config():
    rp = yaml.safe_load(BASE_REPLAY.read_text())
    moved = [r for r in rp["train"] if leak_row(r)]
    assert len(moved) == 12, len(moved)
    rp["train"] = [r for r in rp["train"] if not leak_row(r)]
    (C / "t41-replay-data.yaml").write_text(
        f"# tasks/41 replay (both arms) = configs/{BASE_REPLAY.name} minus the 12 zh/en handover / alt-twins rows, which go to the\n"
        "# CE in arm syn; written by scripts/make_t41_configs.py.\n" + yaml.safe_dump(rp, allow_unicode=True, sort_keys=False, width=160))
    return moved


def ce_config(arm, moved):
    ce = yaml.safe_load(BASE_CE.read_text())
    assert not any(leak_row(r) or r["version"] == REAL for r in ce["train"])
    if arm == "real":
        add = copy.deepcopy(REAL_ROWS)
    else:
        add, total = [], sum(r["weight"] for r in moved)
        for r in moved:
            r = copy.deepcopy(r); r.pop("replay_kl", None)
            r["weight"] = round(r["weight"] * LEAK_N / total); add.append(r)
        add[0]["weight"] += LEAK_N - sum(r["weight"] for r in add)
    add[0]["weight"] += (-(sum(r["weight"] for r in ce["train"]) + LEAK_N)) % RANKS
    ce["train"] += add
    epoch = sum(r["weight"] for r in ce["train"])
    assert epoch % RANKS == 0
    ce["replay"] = {"epoch_samples": epoch, "window_samples": epoch}
    steps = epoch // RANKS
    print(f"{arm}: CE {epoch} = {RANKS} x {steps} steps; added {sum(r['weight'] for r in add)} "
          f"({100 * sum(r['weight'] for r in add) / epoch:.1f}%): " + ", ".join(f"{r['version'][:24]}:{r['split']} {r['weight']}" for r in add))
    (C / f"t41-ce-data-{arm}.yaml").write_text(
        f"# tasks/41 arm {arm}, CE stream of scripts/ctx_kl_train.py; written by scripts/make_t41_configs.py (see its docstring).\n"
        f"# = configs/{BASE_CE.name} + {'realoverlap-pair-v1 zh/en' if arm == 'real' else 'the 12 zh/en handover / alt-twins replay rows'}"
        f" ({sum(r['weight'] for r in add)} per epoch). Epoch = window = {epoch} = {RANKS} x {steps} steps.\n"
        + yaml.safe_dump(ce, allow_unicode=True, sort_keys=False, width=160))
    return steps


def train_config(arm, steps):
    head, body = BASE_TRAIN.read_text().split("version: 1\n", 1)
    old_name = "AmphionASR-ts-overlap-t39-b823-from-1205r7-t37n6k-evclean-pt075-enes8pct-ce-19464steps-codev7"
    name = f"{NAME.format(arm=arm)}-{steps}steps-codev7"
    assert len(name) <= 123, "W&B names are <= 128 chars incl. -NNN"
    reps = [("configs/t39-ce-data-b823.yaml", f"configs/t41-ce-data-{arm}.yaml", 2),
            ("configs/t35-replay-data-pt.yaml", "configs/t41-replay-data.yaml", 2),
            ("task39-round10/b823/checkpoints", f"task41-round11/{arm}/checkpoints", 1),
            ("../tasks/39-round10/attempts-b823}", f"../tasks/41-round11/attempts-{arm}}}", 1),
            ("  steps: 19464\n", f"  steps: {steps}\n", 1),
            (f"  name: {old_name}\n", f"  name: {name}\n", 1)]
    for a, b, k in reps:
        assert body.count(a) == k, (arm, a, body.count(a))
        body = body.replace(a, b)
    (C / f"train-t41-{arm}.yaml").write_text(
        f"# tasks/41 arm {arm}: {BASE_TRAIN.name} (start, teacher = 12.05) with CE t41-ce-data-{arm}.yaml (12.05's round-7 CE + turn-taking TS),\n"
        "# replay t41-replay-data.yaml (round 7's minus zh/en handover / alt-twins), steps one CE epoch; own checkpoint_root,\n"
        "# attempts dir and W&B name. Written by scripts/make_t41_configs.py.\nversion: 1\n" + body)


def main():
    moved = replay_config()
    for arm in ("real", "syn"):
        train_config(arm, ce_config(arm, copy.deepcopy(moved)))
        print("wrote", f"t41-ce-data-{arm}.yaml", f"train-t41-{arm}.yaml")


if __name__ == "__main__":
    main()
