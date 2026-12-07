"""Map gate runs of one model to the same gate runs of another (tasks/35 final report: round 7 = 12.05 -> a round-8 arm).

A gate run is named by eval_lanes.sh as <TAG>-<part>-<lane>-<asr|tsasr>-<port>; two runs match when the part/lane/server
kind (port dropped) and the eval set (or the data config's last two path parts) agree. Among several matching new runs
the newest one with a summary.json wins (as g3_compare.py picks runs). Like maprun.py of round 7, but keyed by the lane
name instead of time order, so the d27 hotword-bench run and the t31gates asr-benchmark run cannot be swapped.
usage: map_gate_runs.py OLD_NAME OLD_TAG NEW_NAME NEW_TAG RUN_ID...   (prints "OLD_ID NEW_ID" per line, MISSING if none)"""
import glob
import json
import os
import sys


def key(config, tag):
    served = config.get("served_model") or config.get("tsasr_served_model") or ""
    if not served.startswith(tag + "-"):
        return None
    lane = served[len(tag) + 1:].rsplit("-", 1)[0]
    data = config.get("eval_set") or "/".join((config.get("data_config") or "").split("/")[-2:])
    return lane, data, config.get("evaluator")


def runs(name):
    for path in sorted(glob.glob(f"/workspace/data/ae-runs/{name}/runs/*/run.json")):
        yield path.split("/")[-2], json.load(open(path))["config"], os.path.exists(path[:-8] + "summary.json")


def main():
    old_name, old_tag, new_name, new_tag, *ids = sys.argv[1:]
    old = {rid: key(c, old_tag) for rid, c, _ in runs(old_name) if rid in ids}
    new = {}
    for rid, c, done in runs(new_name):  # sorted oldest first: the newest complete run overwrites
        k = key(c, new_tag)
        if k and done:
            new[k] = rid
    for rid in ids:
        print(rid, new.get(old.get(rid), "MISSING"))


if __name__ == "__main__":
    main()
