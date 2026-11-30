"""tasks/32 third round: the second round's CE streams (configs/t32-ce-data{,-noctx}-lid.yaml) plus the three real-meeting
all-speaker plain-ASR sources of the replay stream (allspk-asr, final v4) under CE, 10% of the second round's CE samples.
Why (tasks/32 README, 11-30 S2 round-2 gate): in every stage-2 model, plain ASR on multi-speaker dialogues without
enrollment keeps the first speaker and drops the others (scene-asr other-speaker drops 166 -> 240-289); the CE stream is
half Arabic TS (one target speaker) plus background-voice ASR (main speaker only) and has no all-speaker ASR, which the
replay only holds under KL to stage 1. Everything else is unchanged: the replay stream, the second round's quotas, seed.
The new quotas split ALLSPK_SAMPLES by record count (largest remainder), about one pass over each source; the sampler's
epoch = window = the new total, still one CE epoch per run, so steps = total / 16 CE samples per step.
usage: python3 make_t32_allspk_configs.py   (writes configs/t32-ce-data{,-noctx}-allspk.yaml, prints the steps)"""
from pathlib import Path

import yaml

E = Path(__file__).resolve().parents[1]
RANKS = 16  # CE samples per optimizer step (2 nodes x 8, or 8 GPUs x grad_accum 2)
VERSION = "allspk-asr-v1-20261103-final-v4-20261127"
RECORDS = {"magicdata_ramc": 9902, "aishell4": 4267, "alimeeting_sdm": 2527}  # train_records in each version's state.json
PAIRS = [("t32-ce-data-lid.yaml", "t32-ce-data-allspk.yaml"), ("t32-ce-data-noctx-lid.yaml", "t32-ce-data-noctx-allspk.yaml")]


def quotas(total):
    n = sum(RECORDS.values())
    exact = {k: total * v / n for k, v in RECORDS.items()}
    out = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - out[k], reverse=True)[: total - sum(out.values())]:
        out[k] += 1
    return out


def main():
    replay = yaml.safe_load((E / "configs/t32-replay-data.yaml").read_text())
    entries = {s["dataset_id"]: s for s in replay["train"] if s.get("version") == VERSION}
    assert set(entries) == set(RECORDS), entries.keys()
    for src, dst in PAIRS:
        ce = yaml.safe_load((E / "configs" / src).read_text())
        base = ce["replay"]["epoch_samples"]
        assert base == ce["replay"]["window_samples"] == sum(s["weight"] for s in ce["train"]) == 164640, src
        add = base // 10
        q = quotas(add)
        for d in RECORDS:
            assert not any(s["dataset_id"] == d and s.get("version") == VERSION for s in ce["train"])
            # the replay entry minus replay_kl (not read by ctx_kl_train.py); eval holdouts apply in the loader as there
            ce["train"].append({"dataset_id": d, "version": VERSION, "split": entries[d]["split"], "task": "asr", "weight": q[d]})
        total = base + add
        assert total % RANKS == 0
        ce["replay"] = {"epoch_samples": total, "window_samples": total}
        head = (f"# tasks/32 third round, CE stream; written by scripts/make_t32_allspk_configs.py.\n"
                f"# = configs/{src} + allspk-asr ({VERSION}) of magicdata_ramc / aishell4 / alimeeting_sdm under CE:\n"
                f"#   {q['magicdata_ramc']} / {q['aishell4']} / {q['alimeeting_sdm']} samples = 10% of the second round's {base},"
                f" split by record count (~1 pass).\n"
                f"# - replay.epoch_samples = window_samples = {total} = {RANKS} x {total // RANKS} steps: one CE epoch is the run.\n"
                f"# - why: README 11-30 S2 round-2 gate, scene-asr other-speaker drops (CE had no all-speaker plain ASR).\n")
        (E / "configs" / dst).write_text(head + yaml.safe_dump(ce, allow_unicode=True, sort_keys=False, width=120))
        print("wrote", dst, "added", q, "total", total, "steps", total // RANKS)


if __name__ == "__main__":
    main()
