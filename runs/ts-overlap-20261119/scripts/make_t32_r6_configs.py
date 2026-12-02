"""tasks/32 sixth round (README "第六轮"): the fifth round's configs with two changes.
1. English plain-ASR CE rows doubled (each row's weight x2; 6,432 -> 12,864 per arm). Why: round 5 doubled the Arabic
   rows, the Arabic / English CE ratio went 10.9 -> 21.9 and short English utterances started getting the Arabic tag
   (README 12-02 "第五轮终版守门": GigaSpeech Arabic-tag rows 108/138 -> 307/392, < 1.5 s 9-11%); doubling English
   returns the ratio to about round 4's. The rows are those of report-r5/en-decompose: gigaspeech, common_voice_en,
   librispeech, fleurs_en, asr_babble_speech_pool en, asr_distant_talk_pool text_en.
2. parameters.kl_teacher_text_rules: true (ctx_kl_train.py): the replay KL's teacher distribution is corrected to the
   training-text spec (rule 7 spacing, rule 5 joined capitals, rule 9 digits) before the KL. Why: stage 1 spaces
   Chinese from English in 20% of its mixed outputs and writes Chinese numerals the spec writes in digits in 6.3% of
   its Chinese outputs, the CE targets follow the spec (0 / 340 rendered mixed samples spaced), and round 5 still had
   7.5% / 5.0% (report-r6/zh-norms-asrfull.txt).
The replay stream is round 5's unchanged. Epoch = window = the new total (one CE epoch per run), steps = total / 16.
usage: oal-train python -I make_t32_r6_configs.py   (writes configs/t32-ce-data{,-noctx}-r6.yaml and
configs/train-t32-stage2{,-noctx}-r6.yaml; prints the steps)"""
from pathlib import Path

import yaml

E = Path(__file__).resolve().parents[1]
C = E / "configs"
RANKS = 16  # CE samples per optimizer step (8 GPUs x grad_accum 2)
EN_ROWS = {("gigaspeech", "train"), ("common_voice_en", "train"), ("librispeech", "train"), ("fleurs_en", "train"),
           ("asr_babble_speech_pool", "en"), ("asr_distant_talk_pool", "text_en")}
EN_SUM_R5 = 6432
ARMS = [("t32-ce-data-r5.yaml", "t32-ce-data-r6.yaml", "train-t32-stage2-r5.yaml", "train-t32-stage2-r6.yaml",
         "checkpoints-r5", "checkpoints-r6", "ctxkl",
         "AmphionASR-ts-overlap-t32-stage2-ctxkl-from-t31s30k-r6-en2x-kltextrules-dialogce-ar2x-wsv6"),
        ("t32-ce-data-noctx-r5.yaml", "t32-ce-data-noctx-r6.yaml", "train-t32-stage2-noctx-r5.yaml",
         "train-t32-stage2-noctx-r6.yaml", "checkpoints-noctx-r5", "checkpoints-noctx-r6", "noctx",
         "AmphionASR-ts-overlap-t32-stage2-noctx-from-t31s30k-r6-en2x-kltextrules-dialogce-ar2x-wsv6")]


def english(s):
    return (s["dataset_id"], s.get("split")) in EN_ROWS and s.get("nonspeech") is None and s.get("task") == "asr"


def main():
    for src, dst, tsrc, tdst, ck_old, ck_new, arm, name in ARMS:
        ce = yaml.safe_load((C / src).read_text())
        base = ce["replay"]["epoch_samples"]
        assert base == ce["replay"]["window_samples"] == sum(s["weight"] for s in ce["train"]) == 296720, src
        rows = [s for s in ce["train"] if english(s)]
        assert len(rows) == len(EN_ROWS) and sum(s["weight"] for s in rows) == EN_SUM_R5, [(s["dataset_id"], s["weight"]) for s in rows]
        for s in rows:
            s["weight"] *= 2
        total = base + EN_SUM_R5
        assert total % RANKS == 0 and sum(s["weight"] for s in ce["train"]) == total
        ce["replay"] = {"epoch_samples": total, "window_samples": total}
        steps = total // RANKS
        (C / dst).write_text(
            f"# tasks/32 sixth round, CE stream ({arm}); written by scripts/make_t32_r6_configs.py.\n"
            f"# = configs/{src} with its {len(rows)} English plain-ASR rows doubled (+{EN_SUM_R5} samples).\n"
            f"# - replay.epoch_samples = window_samples = {total} = {RANKS} x {steps} steps: one CE epoch is the run.\n"
            + yaml.safe_dump(ce, allow_unicode=True, sort_keys=False, width=120))
        text = (C / tsrc).read_text()
        head, body = text.split("version: 1\n", 1)
        assert body.count(f"configs/{src}") == 2 and body.count(f"task32-stage2/{ck_old}") == 1
        body = body.replace(f"configs/{src}", f"configs/{dst}").replace(f"task32-stage2/{ck_old}", f"task32-stage2/{ck_new}")
        old_steps = "  steps: 18545\n"
        assert body.count(old_steps) == 1 and "kl_teacher_text_rules" not in body
        body = body.replace(old_steps, f"  steps: {steps}\n  kl_teacher_text_rules: true\n")
        lines = body.splitlines(keepends=True)
        (i,) = [k for k, line in enumerate(lines) if line.startswith("  name: AmphionASR-")]
        lines[i] = f"  name: {name}-{steps}steps-8gpux2acc-codev5\n"
        assert len(lines[i].split(": ", 1)[1].strip()) <= 123, "W&B names are <= 128 chars incl. -NNN"
        new_head = (f"# tasks/32 sixth round (README \"第六轮\"): {tsrc} with the CE stream {dst} (English plain-ASR rows x2),\n"
                    f"# parameters.kl_teacher_text_rules (replay KL teacher corrected to the spec's spacing / digit rules), steps {steps}\n"
                    f"# (one CE epoch), its own checkpoint_root and W&B name. Written by scripts/make_t32_r6_configs.py.\n")
        (C / tdst).write_text(new_head + "version: 1\n" + "".join(lines))
        print("wrote", dst, tdst, "total", total, "steps", steps)


if __name__ == "__main__":
    main()
