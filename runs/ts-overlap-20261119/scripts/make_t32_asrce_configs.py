"""tasks/32 fourth round: the third round's CE streams (configs/t32-ce-data{,-noctx}-allspk.yaml) plus 11.17's plain-ASR block
(the replay's task-asr sources: Chinese / English / Spanish corpora, empty-target and background-voice pools, distant talk;
the three allspk-asr sources are already in the CE stream) under CE, 20% of the new CE total.
Why (tasks/32 README, 12-01 round-3 final): plain ASR is anchored only by the replay KL, where it is 22.9% of the mix and
each behaviour 1-3%; Chinese / English / Spanish plain ASR and multi-speaker ASR drifted in every stage-2 run. TS and
hotword rows stay KL-only (CE on them lost 11.17's GRPO TS gains: task 04, ctx line 11-23).
Share: es116 trained Spanish as 13.75% of its batch and kept 11.17's mix (plain ASR 22.9% of it) under CE, so plain ASR was
0.8625 x 22.9% = 19.7% of its CE samples -> 20% here. Quotas split by the replay weights (largest remainder); the sampler
epoch = window = the new total, one CE epoch per run, steps = total / 16.
usage: oal-train python -I make_t32_asrce_configs.py   (writes configs/t32-ce-data{,-noctx}-asrce.yaml, prints the steps)"""
from pathlib import Path

import yaml

E = Path(__file__).resolve().parents[1]
RANKS = 16  # CE samples per optimizer step (8 GPUs x grad_accum 2)
SHARE = 0.20  # es116's plain-ASR share of CE samples, rounded (see docstring)
PAIRS = [("t32-ce-data-allspk.yaml", "t32-ce-data-asrce.yaml"), ("t32-ce-data-noctx-allspk.yaml", "t32-ce-data-noctx-asrce.yaml")]


def quotas(weights, total):
    s = sum(weights)
    exact = [total * w / s for w in weights]
    out = [int(x) for x in exact]
    for i in sorted(range(len(exact)), key=lambda i: exact[i] - out[i], reverse=True)[: total - sum(out)]:
        out[i] += 1
    return out


def main():
    replay = yaml.safe_load((E / "configs/t32-replay-data.yaml").read_text())
    for src, dst in PAIRS:
        ce = yaml.safe_load((E / "configs" / src).read_text())
        base = ce["replay"]["epoch_samples"]
        assert base == ce["replay"]["window_samples"] == sum(s["weight"] for s in ce["train"]) == 181104, src
        # skip only sources already in the CE stream as the same entry (the three allspk-asr); S2's ctx list of
        # wenetspeech_clean (include_records = description recordings) is a different source and stays
        def plain(s):
            return {k: v for k, v in s.items() if k not in ("replay_kl", "weight")}
        have = [plain(s) for s in ce["train"]]
        block = [s for s in replay["train"] if s.get("task") == "asr" and not s.get("online_mix") and plain(s) not in have]
        total = base + round(base * SHARE / (1 - SHARE))
        total += -total % RANKS
        add = total - base
        for s, q in zip(block, quotas([s["weight"] for s in block], add)):
            row = {k: v for k, v in s.items() if k not in ("replay_kl", "weight")}
            row["weight"] = q
            ce["train"].append(row)
        ce["replay"] = {"epoch_samples": total, "window_samples": total}
        head = (f"# tasks/32 fourth round, CE stream; written by scripts/make_t32_asrce_configs.py.\n"
                f"# = configs/{src} + 11.17's plain-ASR block ({len(block)} task-asr sources of configs/t32-replay-data.yaml,\n"
                f"#   the allspk-asr ones already here) under CE: {add} samples = {add / total:.1%} of {total}, split by replay weight.\n"
                f"# - replay.epoch_samples = window_samples = {total} = {RANKS} x {total // RANKS} steps: one CE epoch is the run.\n"
                f"# - why / share: README 12-01 round-3 final; es116's plain-ASR share of CE samples was 19.7%.\n")
        (E / "configs" / dst).write_text(head + yaml.safe_dump(ce, allow_unicode=True, sort_keys=False, width=120))
        print("wrote", dst, "sources added", len(block), "samples", add, "total", total, "steps", total // RANKS)


if __name__ == "__main__":
    main()
