"""tasks/31 (stage 1): the two replay data configs of task 29 with every version moved along its catalog superseded_by
chain to the end, now including final v4 (Chinese numbers as Arabic digits, adc #318/#319). Task 29 stopped before v4
because the evaluators did not convert numbers yet; stage 1 is scored with amphion-eval v6, which converts numbers
on both sides. Nothing else changes: same sources, weights, options and record lists (the lists of the moved sources
carry no version prefix, checked 2026-11-28). TALCS has no final and stays on its clean version.
usage: python make_t31_configs.py   (prints every version it moved)"""
from pathlib import Path

import yaml

E = Path(__file__).resolve().parent.parent
CATALOG = Path("/workspace/data/registry/catalog")
NAMES = {"train-data-encreplay-t29.yaml": "train-data-encreplay-t31.yaml",
         "train-data-asrreplay-t29.yaml": "train-data-asrreplay-t31.yaml"}


def successors():
    nxt = {}
    for path in CATALOG.glob("*.yaml"):
        for d in yaml.safe_load(path.read_text()) or []:
            if not isinstance(d, dict):
                continue
            target = (d.get("provenance") or {}).get("superseded_by")
            if target and target != f"{d['dataset_id']}@{d['version']}":
                nxt[(d["dataset_id"], d["version"])] = target.split("@", 1)[1]
    return nxt


def newest(nxt, dataset_id, version):
    seen = {version}
    while (dataset_id, version) in nxt:
        version = nxt[(dataset_id, version)]
        if version in seen:
            raise ValueError(f"superseded_by cycle at {dataset_id}@{version}")
        seen.add(version)
    return version


def main():
    nxt = successors()
    for src, dst in NAMES.items():
        text = (E / "configs" / src).read_text()
        cfg = yaml.safe_load(text); moved = 0
        for s in cfg["train"]:
            v = newest(nxt, s["dataset_id"], s["version"])
            if v != s["version"]:
                print(f"{dst}: {s['dataset_id']}:{s['split']} {s['version']} -> {v}")
                s["version"] = v; moved += 1
        header = f"# tasks/31 stage 1: configs/{src} with versions moved to the end of their superseded_by chain (final v4 included);\n" \
                 "# written by scripts/make_t31_configs.py.\n"
        (E / "configs" / dst).write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=160))
        print(dst, len(cfg["train"]), "sources,", moved, "moved")


main()
