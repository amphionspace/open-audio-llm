"""tasks/32 seventh round, the Arabic delivery round (README "第七轮"): the sixth round's no-ctx configs with the training
data brought to docs/guides/empty-audio.md. Nothing else changes (start, teacher, learning rate, streams, quotas).
1. Arabic plain-ASR and hotword rows drop their too-short rows (no engine reading recorded), laughter-only and
   event-only rows; the Arabic TS scene pools drop records whose target is such a row (t32_ar_empty_audio_exclude.py).
   Why: from round 5 (Arabic rows doubled) the blank GigaSpeech segments with output doubled, 533 -> 1,033, +364 of
   them Arabic interjections ("الله." 77 in round 6, the word mgb2's too-short rows are 92 times).
2. The three Chinese plain-ASR sources (CE and replay) drop their laughter-only rows (exclude-laugh-1204,
   t34_zh_laugh_exclude.py; already merged with each version's eval-isolation list): +136 Chinese outputs, "哈哈哈".
3. Music with intelligible lyrics leaves the empty targets: the MUSAN music clips of ts_nonspeech_pool v1 both engines
   read (t32_musan_lyrics_exclude.py) are excluded from its CE row, their files from musan music in nonspeech_sources.
4. Hotword-prompted negatives: every empty-target CE row (nonspeech option) gets a twin with hotword_negative: true,
   weight x H/P (H = hotword-prompted CE samples, P = plain-ASR CE samples), so the hotword-prompted CE has the same
   empty share as plain ASR and the same source mix ("来源构成与普通识别的空目标来源相同"). Round 6 had none: every
   hotword-prompted sample had speech, and output under hotwords on blank segments rose to 40.4% (11.17 30.6%).
Code snapshot code-v7 (= code-v5 + hotword_negative + W&B never stops the run). Epoch = window = the new total (one CE epoch is the run).
usage: oal-train python -I make_t32_r7_configs.py MUSAN_LISTS_DIR   (writes configs/t32-ce-data-noctx-r7.yaml,
configs/t32-replay-data-r7.yaml, configs/train-t32-stage2-noctx-r7.yaml, configs/smoke-train-t32-stage2-r7.yaml;
prints the steps)"""
import copy
import sys
from pathlib import Path

import yaml

E = Path(__file__).resolve().parents[1]
C = E / "configs"
RANKS = 16  # CE samples per optimizer step (8 GPUs x grad_accum 2)
AR_LISTS = Path("/workspace/data/ts-overlap-20261119/task32-stage2/exclude-r7-ar-empty-audio")
LAUGH_LISTS = Path("/workspace/data/ts-overlap-20261119/task34-stage3-pt/exclude-laugh-1204")
LAUGH = {("wenetspeech_clean", "train-punc-v1-20261102-final-v6-20261201"),
         ("aishell2", "train-punc-v1-20261102-final-v4-20261127"),
         ("magicdata_ramc", "train-punc-v1-20261102-final-v4-20261127")}
MUSIC_POOL = ("ts_nonspeech_pool", "v1-20261016-final-v1-20261120")
SMOKE_GPU = 7  # the dev GPU with free memory when this round was prepared (12-04 06:4xZ; round 6 smoked there too)
NAME = "AmphionASR-ts-overlap-t32-noctx-from-t31s30k-r7-ardelivery-emptyaudio-hwneg-arshort-zhlaugh-lyricmusic"


def ids(path):
    return {x.strip() for x in open(path) if x.strip()}


def zh_laugh(rows, where):
    n = 0
    for s in rows:
        if (s["dataset_id"], s["version"]) in LAUGH and s.get("task") == "asr" and s.get("split") == "train":
            new = LAUGH_LISTS / f"{s['dataset_id']}-exclude.txt"
            if s.get("exclude_records"):
                assert ids(s["exclude_records"]) <= ids(new), f"{where} {s['dataset_id']}: laughter list must contain the old list"
            s["exclude_records"] = str(new)
            n += 1
    assert n == len(LAUGH), (where, n)


def main():
    music = Path(sys.argv[1])
    ce = yaml.safe_load((C / "t32-ce-data-noctx-r6.yaml").read_text())
    replay = yaml.safe_load((C / "t32-replay-data-r5.yaml").read_text())
    rows = ce["train"]
    # 1. Arabic
    ar = 0
    for s in rows:
        ds, ver = s["dataset_id"], str(s["version"])
        if ver.startswith("ar-train"):
            new = AR_LISTS / f"{ds}-exclude.txt"
        elif ds == "ts_scene_pool" and ver.startswith("ar-"):
            new = AR_LISTS / f"ts_scene_pool-{ver}-exclude.txt"
        else:
            continue
        if s.get("exclude_records"):
            assert ids(s["exclude_records"]) <= ids(new), f"{ds}@{ver}: new list must contain the old one"
        if new.stat().st_size:
            s["exclude_records"] = str(new)
        ar += 1
    assert ar == 21, ar  # 7 plain + 6 hotword + 8 TS rows
    # 2. Chinese laughter, CE and replay
    zh_laugh(rows, "ce")
    zh_laugh(replay["train"], "replay")
    # 3. lyric music
    (pool_row,) = [s for s in rows if (s["dataset_id"], s["version"]) == MUSIC_POOL]
    assert not pool_row.get("exclude_records")
    pool_row["exclude_records"] = str(music / "ts_nonspeech_pool-musan-music-exclude.txt")
    media = str(music / "musan-music-exclude-media.txt")
    (ns_music,) = [s for s in ce["nonspeech_sources"] if (s["dataset_id"], s["split"]) == ("musan", "music")]
    assert "exclude_media" not in ns_music
    ns_music["exclude_media"] = media
    # 4. hotword negatives
    plain = sum(s["weight"] for s in rows if s.get("task") == "asr")
    hot = sum(s["weight"] for s in rows if s.get("task") == "asr_hotwords")
    empty = [s for s in rows if s.get("nonspeech") is not None]
    assert all(s.get("task") == "asr" for s in empty) and len(empty) == 6, [(s["dataset_id"], s["version"]) for s in empty]
    twins = []
    for s in empty:
        t = copy.deepcopy(s)
        t["hotword_negative"] = True
        t["weight"] = round(s["weight"] * hot / plain)
        twins.append(t)
    base = sum(s["weight"] for s in rows)
    total = base + sum(t["weight"] for t in twins)
    max(twins, key=lambda t: t["weight"])["weight"] -= total % RANKS
    total -= total % RANKS
    for t in twins:
        rows.insert(rows.index(next(s for s in rows if s is not t and s["dataset_id"] == t["dataset_id"]
                                     and s["version"] == t["version"] and s.get("split") == t.get("split"))) + 1, t)
    assert sum(s["weight"] for s in rows) == total
    ce["replay"] = {"epoch_samples": total, "window_samples": total}
    steps = total // RANKS
    neg = sum(t["weight"] for t in twins)
    (C / "t32-ce-data-noctx-r7.yaml").write_text(
        "# tasks/32 seventh round (Arabic delivery), CE stream (noctx); written by scripts/make_t32_r7_configs.py.\n"
        "# = configs/t32-ce-data-noctx-r6.yaml with the empty-audio definition applied (docs/guides/empty-audio.md):\n"
        f"# Arabic short / laughter / event rows and TS records on them excluded, Chinese laughter rows excluded, lyric\n"
        f"# MUSAN music out of the empty targets, {len(twins)} hotword-negative twins (+{neg} samples, x {hot}/{plain}).\n"
        f"# - replay.epoch_samples = window_samples = {total} = {RANKS} x {steps} steps: one CE epoch is the run.\n"
        + yaml.safe_dump(ce, allow_unicode=True, sort_keys=False, width=120))
    (C / "t32-replay-data-r7.yaml").write_text(
        "# tasks/32 seventh round replay stream; written by scripts/make_t32_r7_configs.py.\n"
        "# = configs/t32-replay-data-r5.yaml with the laughter-only rows of the three Chinese plain-ASR sources excluded.\n"
        + yaml.safe_dump(replay, allow_unicode=True, sort_keys=False, width=120))
    text = (C / "train-t32-stage2-noctx-r6.yaml").read_text()
    head, body = text.split("version: 1\n", 1)
    for old, new, count in (("configs/t32-ce-data-noctx-r6.yaml", "configs/t32-ce-data-noctx-r7.yaml", 2),
                            ("configs/t32-replay-data-r5.yaml", "configs/t32-replay-data-r7.yaml", 2),
                            ("task32-stage2/checkpoints-noctx-r6", "task32-stage2/checkpoints-noctx-r7", 1),
                            ("shared/code-v5/", "shared/code-v7/", 3),
                            # the dev machine's IP since its 12-03 restart (the W&B forwarder runs there; task 34 uses it)
                            ("http://10.119.18.89:17922", "http://10.119.18.112:17922", 2),
                            ("  steps: 18947\n", f"  steps: {steps}\n", 1)):
        assert body.count(old) == count, (old, body.count(old))
        body = body.replace(old, new)
    lines = body.splitlines(keepends=True)
    (i,) = [k for k, line in enumerate(lines) if line.startswith("  name: AmphionASR-")]
    lines[i] = f"  name: {NAME}-{steps}steps-codev7\n"
    assert len(lines[i].split(": ", 1)[1].strip()) <= 123, "W&B names are <= 128 chars incl. -NNN"
    new_head = ("# tasks/32 seventh round, the Arabic delivery round (README \"第七轮\"): train-t32-stage2-noctx-r6.yaml with the CE\n"
                f"# stream t32-ce-data-noctx-r7.yaml, replay t32-replay-data-r7.yaml (empty-audio definition), code-v7, steps {steps}\n"
                "# (one CE epoch), its own checkpoint_root and W&B name. Written by scripts/make_t32_r7_configs.py.\n")
    (C / "train-t32-stage2-noctx-r7.yaml").write_text(new_head + "version: 1\n" + "".join(lines))
    smoke = (C / "smoke-train-t32-stage2-r6.yaml").read_text()
    head, body = smoke.split("version: 1\n", 1)
    for old, new, count in (("configs/t32-ce-data-noctx-r6.yaml", "configs/t32-ce-data-noctx-r7.yaml", 2),
                            ("configs/t32-replay-data-r5.yaml", "configs/t32-replay-data-r7.yaml", 2),
                            ("task32-stage2/smoke-r6/", "task32-stage2/smoke-r7/", 1),
                            ("attempts-smoke-r6", "attempts-smoke-r7", 1),
                            ("shared/code-v5/", "shared/code-v7/", 3),
                            ("  gpus:\n  - 7\n", f"  gpus:\n  - {SMOKE_GPU}\n", 1),
                            ("noctx-r6-en2x-kltextrules-smoke30", "noctx-r7-emptyaudio-hwneg-smoke30", 1),
                            ("-codev5\n", "-codev7\n", 1)):
        assert body.count(old) == count, (old, body.count(old))
        body = body.replace(old, new)
    (C / "smoke-train-t32-stage2-r7.yaml").write_text(
        f"# tasks/32 seventh round smoke (README \"第七轮\"): smoke-train-t32-stage2-r6.yaml with the round-7 CE / replay streams and\n"
        f"# code-v7; dev GPU {SMOKE_GPU}, 30 steps x grad_accum 2. Written by scripts/make_t32_r7_configs.py.\n"
        + "version: 1\n" + body)
    print(f"CE total {total} (round 6 {base}), hotword negatives {neg} in {len(twins)} rows (H {hot}, P {plain}), steps {steps}")


if __name__ == "__main__":
    main()
