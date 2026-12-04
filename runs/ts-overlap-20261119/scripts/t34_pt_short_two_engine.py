"""docs/guides/empty-audio.md applied to pt-train-v3-20261204: a row passes as speech only when two engines read it.
The clean pass keeps a too-short row (reason too_short) on one engine's exact reading; for Portuguese that engine is
mostly whisper-large-v3, whose lone readings are the words it writes over silence (yodas: beleza, obrigado, tchau,
amém; amphiondata-db, pt-train-20261129/README section 7). Such rows leave training: too_short rows of a clean pass with
fewer than two engines at CER 0. common_voice_pt is exempt (CV's own listener votes check its rows, as in
t34_pt_text_audit.py). Each list is merged with the version's registered train_exclude_records, so it replaces it, and
with amphiondata-db's 14 rows whose v3 text lost a spoken word to the event-word rule ("slogan, música, poema", the city
"Palmas"; pt-train-20261129/v3-1204/exclude-revised-spoken-event-words.txt).

usage: oal-train python -I t34_pt_short_two_engine.py OUT_DIR
"""
import gzip
import json
import os
import sys
from pathlib import Path

import yaml

V3 = "pt-train-v3-20261204"
SOURCES = ["emilia2", "coraa", "coraa_mupe", "coraa_nurc_sp", "mtedx", "yodas_granary_es_pt"]
DATA_ROOT = Path("/workspace/data")
CATALOG = DATA_ROOT / "registry/catalog"
REVISED = Path("/workspace/workspace/mingdong/data/amphiondata/pt-train-20261129/v3-1204/exclude-revised-spoken-event-words.txt")

entries = {}
for path in CATALOG.glob("*.yaml"):
    for d in yaml.safe_load(path.read_text()) or []:
        if isinstance(d, dict) and d.get("version") == V3:
            entries[d["dataset_id"]] = d
revised = [x.strip() for x in REVISED.read_text().splitlines() if x.strip()]
assert {x.split(":")[0].split("@")[0] for x in revised} <= set(SOURCES), revised
out = Path(sys.argv[1])
os.makedirs(out, exist_ok=True)
for ds in SOURCES:
    d = entries[ds]
    arts = {a["name"]: a for a in d["artifacts"]}
    old = []
    if "train_exclude_records" in arts:
        old = [x.strip() for x in open(DATA_ROOT / arts["train_exclude_records"]["relative_path"]) if x.strip()]
    new = []
    with gzip.open(DATA_ROOT / arts["train_supervisions"]["relative_path"], "rt") as fh:
        for line in fh:
            r = json.loads(line)
            clean = (r.get("custom") or {}).get("clean") or {}
            if clean.get("pass") is True and clean.get("reason") == "too_short":
                if sum(1 for cer in (clean.get("per_engine_cer") or {}).values() if cer == 0) < 2:
                    new.append(f"{ds}@{V3}:train:{r['id']}")
    extra = [x for x in revised if x.startswith(f"{ds}@{V3}:")]
    merged = sorted(set(old) | set(new) | set(extra))
    (out / f"{ds}-exclude.txt").write_text("\n".join(merged) + "\n")
    print(f"{ds}: one-engine short rows {len(new)}, registered excludes {len(old)}, revised-word rows {len(extra)},"
          f" written {len(merged)}")
