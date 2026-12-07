"""tasks/32 fifth round (README "第五轮"): the fourth round's configs with three changes.
1. Arabic transcription rows (plain ASR and hotwords of the seven ar-train corpora; not the Arabic babble / nonspeech pools,
   which teach "main speaker only") get ADD more samples, split over each arm's rows by its own weights, ADD = the
   S2-noctx arm's current sum of them (about 2x). Why: the Arabic CE loss and WER were still falling at the end of every
   round at the same Arabic quota (README 12-01 "阿语与原版的差距在哪"); the user wants Arabic as close to the original
   as possible. Both arms add the same count, so they keep the same total and steps (paired).
2. wenetspeech_clean final v4 -> v6 in CE and replay (v4 is superseded), exclude_records = v6's eval-isolation list;
   S2's ctx description list (include_records, v4-prefixed ids) rewritten to v6 ids under configs/records/.
3. the training configs get parameters.dialog_ce (ctx_kl_train.py: built turn-taking dialogues under CE), the stage-1
   dialogue stream that held scene-asr in task 31, missing in stage 2.
The sampler epoch = window = the new total (one CE epoch per run), steps = total / 16.
usage: oal-train python -I make_t32_r5_configs.py   (writes configs/t32-ce-data{,-noctx}-r5.yaml, t32-replay-data-r5.yaml,
configs/train-t32-stage2{,-noctx}-r5.yaml and the v6 include list; prints the steps)"""
from pathlib import Path

import yaml

E = Path(__file__).resolve().parents[1]
C = E / "configs"
RANKS = 16  # CE samples per optimizer step (8 GPUs x grad_accum 2)
WS = "wenetspeech_clean"
V4, V6 = "train-punc-v1-20261102-final-v4-20261127", "train-punc-v1-20261102-final-v6-20261201"
WS_EXCLUDE = f"/workspace/data/datasets/{WS}/versions/{V6}/exclude-records-eval-isolation.txt"
DIALOG = {"tse_runtime": "/workspace/data/ts-overlap-20261119/task31-stage1/runtime", "pools": "train_final4",
          "every": 2, "weight": 1.0, "seed": 20261201, "workers": 2}
ARMS = [("t32-ce-data-asrce.yaml", "t32-ce-data-r5.yaml", "train-t32-stage2-asrce.yaml", "train-t32-stage2-r5.yaml",
         "checkpoints-asrce", "checkpoints-r5", "ctxkl", "AmphionASR-ts-overlap-t32-stage2-ctxkl-from-t31s30k-r5-dialogce-ar2x-wsv6"),
        ("t32-ce-data-noctx-asrce.yaml", "t32-ce-data-noctx-r5.yaml", "train-t32-stage2-noctx-asrce.yaml",
         "train-t32-stage2-noctx-r5.yaml", "checkpoints-noctx-asrce", "checkpoints-noctx-r5", "noctx",
         "AmphionASR-ts-overlap-t32-stage2-noctx-from-t31s30k-r5-dialogce-ar2x-wsv6")]


def arabic_text(s):
    return s["version"].startswith("ar-train") and s.get("task") in ("asr", "asr_hotwords")


def quotas(weights, total):
    s = sum(weights)
    exact = [total * w / s for w in weights]
    out = [int(x) for x in exact]
    for i in sorted(range(len(exact)), key=lambda i: exact[i] - out[i], reverse=True)[: total - sum(out)]:
        out[i] += 1
    return out


def to_v6(s):
    if s["dataset_id"] != WS:
        return s
    assert s["version"] == V4, s
    s = {**s, "version": V6, "exclude_records": WS_EXCLUDE}
    if "include_records" in s:
        src = Path(s["include_records"])
        ids = [line.strip().replace(f"{WS}@{V4}:", f"{WS}@{V6}:") for line in src.read_text().splitlines() if line.strip()]
        assert all(i.startswith(f"{WS}@{V6}:") for i in ids), src
        dst = C / "records" / src.name.replace(V4, V6)
        dst.write_text("\n".join(ids) + "\n")
        s["include_records"] = str(dst)
    return s


def main():
    replay = yaml.safe_load((C / "t32-replay-data.yaml").read_text())
    replay["train"] = [to_v6(s) for s in replay["train"]]
    (C / "t32-replay-data-r5.yaml").write_text(
        "# tasks/32 fifth round replay stream; written by scripts/make_t32_r5_configs.py.\n"
        f"# = configs/t32-replay-data.yaml with {WS} {V4} -> {V6} (+ its eval-isolation exclude_records).\n"
        + yaml.safe_dump(replay, allow_unicode=True, sort_keys=False, width=120))
    noctx = yaml.safe_load((C / ARMS[1][0]).read_text())
    add = sum(s["weight"] for s in noctx["train"] if arabic_text(s))
    for src, dst, tsrc, tdst, ck_old, ck_new, arm, name in ARMS:
        ce = yaml.safe_load((C / src).read_text())
        base = ce["replay"]["epoch_samples"]
        assert base == ce["replay"]["window_samples"] == sum(s["weight"] for s in ce["train"]) == 226384, src
        rows = [s for s in ce["train"] if arabic_text(s)]
        assert len(rows) == 13, [s["dataset_id"] for s in rows]
        extra = add + (-(base + add) % RANKS)
        for s, q in zip(rows, quotas([s["weight"] for s in rows], extra)):
            s["weight"] += q
        ce["train"] = [to_v6(s) for s in ce["train"]]
        total = base + extra
        assert total % RANKS == 0 and sum(s["weight"] for s in ce["train"]) == total
        ce["replay"] = {"epoch_samples": total, "window_samples": total}
        steps = total // RANKS
        (C / dst).write_text(
            f"# tasks/32 fifth round, CE stream ({arm}); written by scripts/make_t32_r5_configs.py.\n"
            f"# = configs/{src} + {extra} Arabic transcription samples over its {len(rows)} ar-train plain-ASR / hotword rows\n"
            f"#   (by weight; Arabic babble / nonspeech pools unchanged), {WS} -> {V6} with exclude_records.\n"
            f"# - replay.epoch_samples = window_samples = {total} = {RANKS} x {steps} steps: one CE epoch is the run.\n"
            + yaml.safe_dump(ce, allow_unicode=True, sort_keys=False, width=120))
        text = (C / tsrc).read_text()
        head, body = text.split("version: 1\n", 1)
        body = (body.replace(f"configs/{src}", f"configs/{dst}")
                .replace("configs/t32-replay-data.yaml", "configs/t32-replay-data-r5.yaml")
                .replace(f"task32-stage2/{ck_old}", f"task32-stage2/{ck_new}"))
        old_steps = "  steps: 14149\n"
        assert body.count(old_steps) == 1
        dialog = "  dialog_ce:\n" + "".join(f"    {k}: {v}\n" for k, v in DIALOG.items())
        body = body.replace(old_steps, f"  steps: {steps}\n" + dialog)
        lines = body.splitlines(keepends=True)
        (i,) = [k for k, line in enumerate(lines) if line.startswith("  name: AmphionASR-")]
        lines[i] = f"  name: {name}-{steps}steps-8gpux2acc-codev5\n"
        assert len(lines[i].split(": ", 1)[1].strip()) <= 123, "W&B names are <= 128 chars incl. -NNN"
        new_head = (f"# tasks/32 fifth round (README \"第五轮\"): {tsrc} with the CE stream {dst} (Arabic transcription\n"
                    f"# samples +{extra}, {WS} final v6), the replay stream t32-replay-data-r5.yaml ({WS} final v6),\n"
                    f"# parameters.dialog_ce (built turn-taking dialogues under CE, every {DIALOG['every']} steps per rank), steps\n"
                    f"# {steps} (one CE epoch), its own checkpoint_root and W&B name. Written by scripts/make_t32_r5_configs.py.\n")
        (C / tdst).write_text(new_head + "version: 1\n" + "".join(lines))
        print("wrote", dst, tdst, "added", extra, "total", total, "steps", steps)


if __name__ == "__main__":
    main()
