"""tasks/43 round 7 (task README rule of 2026-12-15): before anyone listens, draw a fixed random subset of the real-recording
TS items of a rendered audit; the user's blind verdict on these replaces GPT's either way.
usage: select_user_subset.py AUDIT_DIR [--n 10] [--seed 7]  (writes AUDIT_DIR/user-subset.json)"""
import argparse
import json
import random
import re
from pathlib import Path

REAL = {"ts_real_train", "aishell4", "alimeeting_sdm", "magicdata_ramc", "ami_sdm", "chime6", "emilia2_dialog"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audit_dir")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    audit = Path(a.audit_dir)
    out = audit / "user-subset.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the subset is drawn once")
    items = json.loads((audit / "review-spec.json").read_text())["items"]
    stratum = []
    for i in items:
        m = re.search(r"模式：(\S+) \| (\S+) \|", i["context"])
        if m and m.group(1) == "ts_asr" and m.group(2) in REAL:
            stratum.append(i["id"])
    chosen = sorted(random.Random(a.seed).sample(sorted(stratum), min(a.n, len(stratum))))
    out.write_text(json.dumps({"seed": a.seed, "stratum": len(stratum), "ids": chosen}, ensure_ascii=False, indent=1))
    titles = {i["id"]: i["title"] for i in items}
    print(f"{audit.name}: user subset {len(chosen)} of {len(stratum)} real-recording TS items: "
          + " ".join(titles[i] for i in chosen))


if __name__ == "__main__":
    main()
