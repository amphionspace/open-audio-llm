"""tasks/34 (stage 3, Portuguese): data and train configs, built from tasks/32's sixth-round no-ctx arm, the Arabic
delivery candidate (user 12-03: AliMeeting gate -> "not worse than 11.17", so attempts-noctx/006 passes every gate).

- init_model = export_base = teacher = that arm's checkpoint-18947 (a full model dir with the mtp link).
- CE stream (configs/t34-ce-data-pt.yaml) = configs/t32-ce-data-noctx-r6.yaml with
  1. its Arabic block replaced role by role by Portuguese at the same block sizes (plain ASR, hotword ASR, the five TS
     scene pools, the three single-speaker mixes, empty-target babble, background-voice speech), so Portuguese gets
     what Arabic got and the Portuguese / English CE ratio stays round 6's (~10.9; round 5's 21.9 leaked English to
     Arabic). Plain ASR in 11.17's source tiers (large sources 1 u, CV / MLS / CETUC 0.25 u, FLEURS 0.125 u); hotword
     ASR on the clean rows with custom.hotwords of every source but emilia2 (pseudo labels; same rule as Arabic);
  2. an Arabic CE retention block mirroring round 6's Spanish CE rows (Spanish held its gates through rounds 4-6 with
     them): common_voice_ar / mgb2 / masc plain ASR, Arabic empty-target babble and background-voice speech;
  3. the other rows (zh / en / es plain ASR, meetings, nonspeech) unchanged.
- Replay stream (configs/t34-replay-data-pt.yaml) = configs/t32-replay-data-r5.yaml + Arabic mirrored from the
  Spanish rows of the same stream (KL to the teacher, which is now good at Arabic): plain and hotword ASR on the
  human-transcribed sources only (common_voice_ar 8 : mgb2 6 : masc 6, the retention plan of
  data/amphiondata/pt-train-20261129/README.md section 4), TS scene pools and single-speaker mixes, empty-target
  babble, background-voice speech; ts_interference_pool@ar added.
- Exclude lists: each version's train_exclude_records. For coraa it is the 60 TEDx talks kept in mTEDx (1,827 rows),
  for mtedx the English speech with Portuguese subtitles (335) plus the event-only rows (718), i.e. exactly d9's lists
  in data/amphiondata/pt-train-20261129 (checked 12-03).
usage: oal-train python -I make_t34_pt_configs.py   (writes the configs and hotword include lists, prints the steps)"""
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path

import yaml

E = Path(__file__).resolve().parents[1]
C = E / "configs"
RECORDS = C / "records"
CATALOG = Path("/workspace/data/registry/catalog")
DATA_ROOT = Path("/workspace/data")
STAGE2 = Path("/workspace/data/ts-overlap-20261119/task32-stage2")
BASE = STAGE2 / "checkpoints-noctx-r6/checkpoint-18947"
CE_SRC, REPLAY_SRC, TRAIN_SRC = C / "t32-ce-data-noctx-r6.yaml", C / "t32-replay-data-r5.yaml", C / "train-t32-stage2-noctx-r6.yaml"
CE_OUT, REPLAY_OUT, TRAIN_OUT = C / "t34-ce-data-pt.yaml", C / "t34-replay-data-pt.yaml", C / "train-t34-stage3-pt.yaml"
RANKS = 16  # CE samples per optimizer step (8 GPUs x grad_accum 2)
NAME = "AmphionASR-ts-overlap-t34-stage3-pt-from-t32noctxr6-ptce-arretain-en2x-kltextrules"

PT2, PT1 = "pt-train-v2-20261129", "pt-train-v1-20261117"
PLAIN = [("emilia2", PT2, 1.0), ("coraa", PT2, 1.0), ("coraa_mupe", PT2, 1.0), ("coraa_nurc_sp", PT2, 1.0),
         ("mtedx", PT2, 1.0), ("yodas_granary_es_pt", PT2, 1.0), ("common_voice_pt", PT1, 0.25),
         ("mls_pt", PT1, 0.25), ("cetuc", PT2, 0.25), ("fleurs_pt", PT2, 0.125)]
HOTWORDS = [p for p in PLAIN if p[0] != "emilia2"]
# mtedx has 49 talks segments > 60 s (max 281 s; 14 > 120 s) and the CE batch cap is 240 s with augmentation; cap at
# 120 s as round 6 does for wenetspeech_clean / magicdata_ramc. Every other source is <= 40 s.
MAX_DURATION = {("mtedx", PT2): 120}
PT_SCENE = {"near": "pt-near-v2-20261129-punchw-20261129", "alt-twins": "pt-alt-twins-v2-20261129-punchw-20261129",
            "hard": "pt-hard-v2-20261129-punchw-20261129", "handover": "pt-handover-v2-20261129-punchw-20261129",
            "solo": "pt-solo-v2-20261129-punchw-20261129"}
PT_ONESPK, PT_NONSPEECH, PT_BABBLE = "pt-1spk-v2-20261129", "pt-babble-v2-20261129", "pt-v2-20261129"
PT_INTERFERENCE = {"dataset_id": "ts_interference_pool", "language": "pt", "split": "pt", "version": "pt-v2-20261129",
                   "weight": 1}
# Arabic, as tasks/32 used it
AR, LID = "ar-train-v1-20261128", "ar-train-lid-20261130"
AR_SCENE = {"near": "ar-near-20261129-punchw-20261129", "alt-twins": "ar-alt-twins-20261129-punchw-20261129",
            "hard": "ar-hard-20261129-punchw-20261129", "handover": "ar-handover-20261129-punchw-20261129",
            "solo": "ar-solo-20261129-punchw-20261129"}
AR_ONESPK, AR_NONSPEECH, AR_BABBLE = "ar-1spk-v1-20261129", "ar-babble-20261129", "ar-v1-20261129"
AR_INTERFERENCE = {"dataset_id": "ts_interference_pool", "language": "ar", "split": "ar", "version": "ar-v1-20261129",
                   "weight": 1}
AR_RETAIN = [("common_voice_ar", AR, 8), ("mgb2", AR, 6), ("masc", LID, 6)]  # human-transcribed, plan section 4
# round 6's Spanish CE rows -> Arabic CE retention rows (same weights)
ES_TO_AR_CE = {("common_voice_es", "es-train-v1-20261108-final-v1-20261120"): ("common_voice_ar", AR),
               ("mls_es", "es-train-v1-20261108-final-v1-20261120"): ("mgb2", AR),
               ("common_voice_es", "cv27-train-v1-20261111-final-v1-20261120"): ("masc", LID)}


def catalog():
    entries = {}
    for path in CATALOG.glob("*.yaml"):
        for d in yaml.safe_load(path.read_text()) or []:
            if isinstance(d, dict) and "dataset_id" in d:
                entries[(d["dataset_id"], d["version"])] = d
    return entries


def current(entries, ds, v):
    d = entries.get((ds, v))
    if d is None:
        raise SystemExit(f"not registered: {ds}@{v}")
    p = d.get("provenance") or {}
    if (s := p.get("superseded_by") or (p.get("retired") or {}).get("superseded_by")):
        raise SystemExit(f"{ds}@{v} is superseded by {s}")
    return d


def exclude_list(d):
    art = next((a for a in d.get("artifacts", []) if a["name"] == "train_exclude_records"), None)
    if art is None:
        return None
    path = DATA_ROOT / art["relative_path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != art["sha256"]:
        raise SystemExit(f"sha256 mismatch: {path}")
    return path


def exclude_for(entries, ds, v):
    x = exclude_list(current(entries, ds, v))
    return str(x) if x else None


def hotword_include(d):
    """Ids of the clean rows that carry custom.hotwords (as make_t32_configs.hotword_include)."""
    art = next(a for a in d["artifacts"] if a["name"] == "train_supervisions")
    key = f"{d['dataset_id']}@{d['version']}"
    out = RECORDS / f"include-hotwords-{key}-train.txt"
    ids = []
    with gzip.open(DATA_ROOT / art["relative_path"], "rt") as fh:
        for line in fh:
            row = json.loads(line)
            custom = row.get("custom") or {}
            if custom.get("hotwords") and (custom.get("clean") or {}).get("pass") is True:
                ids.append(f"{key}:train:{row['id']}")
    expected = d["splits"]["train"]["statistics"]["rows_with_hotwords"]
    if len(ids) != expected:
        raise SystemExit(f"{key}: {len(ids)} clean hotword rows, catalog says {expected}")
    out.write_text("\n".join(ids) + "\n")
    return str(out), len(ids)


def integer_weights(values, total):
    exact = [v * total / sum(values) for v in values]
    out = [math.floor(x) for x in exact]
    for i in sorted(range(len(exact)), key=lambda i: exact[i] - out[i], reverse=True)[:total - sum(out)]:
        out[i] += 1
    return out


def ar_role(s):
    """Role of a round-6 CE row in the Arabic block, or None for the other rows."""
    ds, v = s["dataset_id"], s["version"]
    if not (v.startswith("ar-") or v in (AR, LID)):
        return None
    if ds == "ts_scene_pool":
        return "1spk" if v == AR_ONESPK else "scene:" + next(k for k, x in AR_SCENE.items() if x == v)
    if ds == "ts_nonspeech_pool":
        return "nonspeech"
    if ds == "asr_babble_speech_pool":
        return "babble_speech"
    return "hotwords" if s.get("task") == "asr_hotwords" else "plain"


def es_role(s):
    """Spanish block of a replay row (make_t32_configs.es_block), or None."""
    v, ds, split = s["version"], s["dataset_id"], s["split"]
    if ds in ("common_voice_es", "mls_es"):
        return "hotwords" if s.get("task") == "asr_hotwords" else "plain"
    if ds == "ts_scene_pool" and split == "es":
        return "1spk" if v.startswith("es-1spk") else "scene:" + v.split("-2026")[0][len("es-"):]
    if ds == "ts_nonspeech_pool" and v.startswith("es-"):
        return "nonspeech"
    if ds == "asr_babble_speech_pool" and split == "es":
        return "babble_speech"
    return None


def tiered(entries, items, total, task, lists=None):
    """Rows of one plain / hotword block, weights by tier (unrounded)."""
    units = sum(u for *_, u in items)
    out = []
    for ds, v, u in items:
        current(entries, ds, v)
        src = {"dataset_id": ds, "version": v, "split": "train", "task": task, "require_clean_pass": True}
        if (ds, v) in MAX_DURATION:
            src["max_duration"] = MAX_DURATION[(ds, v)]
        if lists:
            src["include_records"] = lists[(ds, v)]
        if (x := exclude_for(entries, ds, v)):
            src["exclude_records"] = x
        src["weight"] = total * u / units
        out.append(src)
    return out


def ts_row(entries, version, split, like):
    d = current(entries, "ts_scene_pool", version)
    src = {"dataset_id": "ts_scene_pool", "version": version, "split": split, "online_mix": copy.deepcopy(like["online_mix"])}
    if (x := exclude_list(d)):
        src["exclude_records"] = str(x)
    src["weight"] = like["weight"]
    return src


def main():
    entries = catalog()
    RECORDS.mkdir(parents=True, exist_ok=True)
    ce = yaml.safe_load(CE_SRC.read_text())
    epoch6 = ce["replay"]["epoch_samples"]
    assert epoch6 == sum(s["weight"] for s in ce["train"]) == 303152, CE_SRC
    blocks, keep = {}, []
    for s in ce["train"]:
        current(entries, s["dataset_id"], s["version"])
        (blocks.setdefault(r, []) if (r := ar_role(s)) else keep).append(s)
    size = {r: sum(s["weight"] for s in v) for r, v in blocks.items()}
    ar_total = sum(size.values())
    print(f"round 6 no-ctx CE: {epoch6}; Arabic block {ar_total} {size}; other rows {epoch6 - ar_total}")

    # ---- Portuguese block, role by role at Arabic's sizes
    lists = {}
    for ds, v, _ in HOTWORDS:
        lists[(ds, v)], n = hotword_include(current(entries, ds, v))
        print(f"  hotword rows {ds}@{v}: {n}")
    pt = tiered(entries, PLAIN, size["plain"], "asr") + tiered(entries, HOTWORDS, size["hotwords"], "asr_hotwords", lists)
    for r in sorted(blocks):
        if r.startswith("scene:") or r == "1spk":
            version = PT_SCENE[r[len("scene:"):]] if r.startswith("scene:") else PT_ONESPK
            pt += [ts_row(entries, version, "pt", s) for s in blocks[r]]
    (ns,) = blocks["nonspeech"]
    current(entries, "ts_nonspeech_pool", PT_NONSPEECH)
    pt.append({"dataset_id": "ts_nonspeech_pool", "version": PT_NONSPEECH, "split": "all", "task": "asr",
               "nonspeech": copy.deepcopy(ns["nonspeech"]), "weight": ns["weight"]})
    (bs,) = blocks["babble_speech"]
    d = current(entries, "asr_babble_speech_pool", PT_BABBLE)
    src = {"dataset_id": "asr_babble_speech_pool", "version": PT_BABBLE, "split": "pt", "task": "asr"}
    if (x := exclude_list(d)):
        src["exclude_records"] = str(x)
    src["weight"] = bs["weight"]
    pt.append(src)
    for k in ("babble_noise_train",):  # the pt TS pools' babble comes from babble_noise_train@pt (catalog check only)
        current(entries, k, "pt-v2-20261129")
    current(entries, PT_INTERFERENCE["dataset_id"], PT_INTERFERENCE["version"])

    # ---- Arabic CE retention = round 6's Spanish CE rows, Arabic sources, same weights
    ar_keep = []
    for s in keep:
        key = (s["dataset_id"], s["version"])
        if key in ES_TO_AR_CE:
            ds, v = ES_TO_AR_CE[key]
            row = {"dataset_id": ds, "version": v, "split": "train", "task": "asr", "require_clean_pass": True}
            if (x := exclude_for(entries, ds, v)):
                row["exclude_records"] = x
            row["weight"] = s["weight"]
            ar_keep.append(row)
        elif s["dataset_id"] == "ts_nonspeech_pool" and s["version"].startswith("es-"):
            ar_keep.append({"dataset_id": "ts_nonspeech_pool", "version": AR_NONSPEECH, "split": "all", "task": "asr",
                            "nonspeech": copy.deepcopy(s["nonspeech"]), "weight": s["weight"]})
        elif s["dataset_id"] == "asr_babble_speech_pool" and s.get("split") == "es":
            d = current(entries, "asr_babble_speech_pool", AR_BABBLE)
            ar_keep.append({"dataset_id": "asr_babble_speech_pool", "version": AR_BABBLE, "split": "ar", "task": "asr",
                            "exclude_records": str(exclude_list(d)), "weight": s["weight"]})
    assert len(ar_keep) == 5, ar_keep
    ar_ce = sum(s["weight"] for s in ar_keep)

    # ---- totals: Portuguese gets Arabic's block size, rounded up so that the epoch is a whole number of steps
    rest = epoch6 - ar_total + ar_ce
    pt_total = ar_total + (-(ar_total + rest)) % RANKS
    for s, w in zip(pt, integer_weights([s["weight"] for s in pt], pt_total)):
        s["weight"] = w
    epoch = pt_total + rest
    steps = epoch // RANKS
    assert epoch % RANKS == 0
    out = copy.deepcopy(ce)
    out["interference_sources"].append(dict(PT_INTERFERENCE))
    out["train"] = pt + ar_keep + keep
    out["replay"] = {"epoch_samples": epoch, "window_samples": epoch}
    assert sum(s["weight"] for s in out["train"]) == epoch
    en = sum(s["weight"] for s in keep if s["dataset_id"] in ("gigaspeech", "common_voice_en", "librispeech", "fleurs_en")
             or (s["dataset_id"] == "asr_babble_speech_pool" and s.get("split") == "en")
             or (s["dataset_id"] == "asr_distant_talk_pool" and s.get("split") == "text_en"))
    pt_asr = sum(s["weight"] for s in pt if s.get("task") in ("asr", "asr_hotwords") and s["dataset_id"] != "ts_nonspeech_pool")
    print(f"CE: Portuguese {pt_total} ({100 * pt_total / epoch:.1f}%), Arabic retention {ar_ce}, other {epoch6 - ar_total};"
          f" epoch {epoch} = {RANKS} x {steps} steps; Portuguese ASR / English plain ASR = {pt_asr} / {en} = {pt_asr / en:.1f}")
    CE_OUT.write_text(
        f"# tasks/34 stage 3 (Portuguese), CE stream of scripts/ctx_kl_train.py; written by scripts/make_t34_pt_configs.py.\n"
        f"# = configs/{CE_SRC.name} with its Arabic block ({ar_total}) replaced role by role by Portuguese ({pt_total}),\n"
        f"# an Arabic CE retention block mirroring its Spanish CE rows ({ar_ce}), the other rows unchanged.\n"
        f"# replay.epoch_samples = window_samples = {epoch} = {RANKS} x {steps} steps: one CE epoch is the run.\n"
        + yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=160))

    # ---- replay stream: + Arabic mirrored from its Spanish rows
    rp = yaml.safe_load(REPLAY_SRC.read_text())
    es = {}
    for s in rp["train"]:
        if (r := es_role(s)):
            es.setdefault(r, []).append(s)
    w_es = {r: sum(s["weight"] for s in v) for r, v in es.items()}
    add = []
    for role, task in (("plain", "asr"), ("hotwords", "asr_hotwords")):
        units = sum(u for *_, u in AR_RETAIN)
        for ds, v, u in AR_RETAIN:
            row = {"dataset_id": ds, "version": v, "split": "train", "task": task, "require_clean_pass": True}
            if task == "asr_hotwords":
                row["include_records"] = str(RECORDS / f"include-hotwords-{ds}@{v}-train.txt")
                assert Path(row["include_records"]).exists(), row
            if (x := exclude_for(entries, ds, v)):
                row["exclude_records"] = x
            row["weight"] = round(w_es[role] * u / units, 4)
            add.append(row)
    for r, items in sorted(es.items()):
        if r.startswith("scene:") or r == "1spk":
            version = AR_SCENE[r[len("scene:"):]] if r.startswith("scene:") else AR_ONESPK
            add += [ts_row(entries, version, "ar", s) for s in items]
    (ns,) = es["nonspeech"]
    add.append({"dataset_id": "ts_nonspeech_pool", "version": AR_NONSPEECH, "split": "all", "task": "asr",
                "nonspeech": copy.deepcopy(ns["nonspeech"]), "weight": ns["weight"]})
    (bs,) = es["babble_speech"]
    add.append({"dataset_id": "asr_babble_speech_pool", "version": AR_BABBLE, "split": "ar", "task": "asr",
                "exclude_records": str(exclude_list(current(entries, "asr_babble_speech_pool", AR_BABBLE))),
                "weight": bs["weight"]})
    t0 = sum(s["weight"] for s in rp["train"])
    rp["train"] += add
    rp["interference_sources"].append(dict(AR_INTERFERENCE))
    window = rp["replay"]["window_samples"]
    if min(integer_weights([s["weight"] for s in rp["train"]], window)) < 1:
        raise SystemExit("replay window gives a zero quota")
    ar_w = sum(s["weight"] for s in add)
    print(f"replay: + Arabic {ar_w:.3f} ({100 * ar_w / (t0 + ar_w):.1f}%; Spanish {sum(w_es.values()):.3f}) {len(add)} rows,"
          f" window {window}")
    REPLAY_OUT.write_text(
        f"# tasks/34 stage 3 (Portuguese), replay stream of scripts/ctx_kl_train.py (token KL(teacher || student), teacher =\n"
        f"# the tasks/32 round-6 no-ctx checkpoint); written by scripts/make_t34_pt_configs.py.\n"
        f"# = configs/{REPLAY_SRC.name} + Arabic mirrored from its Spanish rows ({len(add)} rows, weight {ar_w:.3f}): plain and\n"
        f"# hotword ASR on common_voice_ar / mgb2 / masc (8 : 6 : 6), TS scene pools and single-speaker mixes with the\n"
        f"# Spanish online_mix, empty-target babble, background-voice speech; + ts_interference_pool@ar-v1-20261129.\n"
        + yaml.safe_dump(rp, allow_unicode=True, sort_keys=False, width=160))

    # ---- train config
    text = TRAIN_SRC.read_text()
    head, body = text.split("version: 1\n", 1)
    old_base = str(STAGE2 / "base-t31-dialog-s30000")
    reps = [("task32-stage2/checkpoints-noctx-r6", "task34-stage3-pt/checkpoints", 1),  # before BASE, which contains it
            (old_base, str(BASE), 2), (f"configs/{CE_SRC.name}", f"configs/{CE_OUT.name}", 2),
            (f"configs/{REPLAY_SRC.name}", f"configs/{REPLAY_OUT.name}", 2),
            ("../tasks/32-stage2-llm-arabic/attempts-noctx", "../tasks/34-stage3-llm-portuguese/attempts", 1),
            ("  steps: 18947\n", f"  steps: {steps}\n", 1),
            # the dev container restarted 12-03 07:47Z and came back as 10.119.18.112 (W&B forwarder host)
            ("http://10.119.18.89:17922", "http://10.119.18.112:17922", 2)]
    for a, b, n in reps:
        assert body.count(a) == n, (a, body.count(a))
        body = body.replace(a, b)
    lines = body.splitlines(keepends=True)
    (i,) = [k for k, line in enumerate(lines) if line.startswith("  name: AmphionASR-")]
    lines[i] = f"  name: {NAME}-{steps}steps-8gpux2acc-codev5\n"
    assert len(lines[i].split(": ", 1)[1].strip()) <= 123, "W&B names are <= 128 chars incl. -NNN"
    (j,) = [k for k, line in enumerate(lines) if line.startswith("  # stage 1 step 30k")]
    lines[j] = "  # tasks/32 round-6 no-ctx checkpoint-18947 (the Arabic delivery candidate), a full model dir; the teacher is a second frozen load.\n"
    TRAIN_OUT.write_text(
        "# tasks/34 stage 3 (Portuguese, README \"方法\"): train-t32-stage2-noctx-r6.yaml started from its own checkpoint-18947\n"
        f"# (init_model = export_base = teacher), CE stream {CE_OUT.name}, replay stream {REPLAY_OUT.name}, steps {steps} (one CE\n"
        "# epoch), its own checkpoint_root, attempts dir and W&B name. Written by scripts/make_t34_pt_configs.py.\n"
        + "version: 1\n" + "".join(lines))
    print("wrote", CE_OUT.name, REPLAY_OUT.name, TRAIN_OUT.name, "steps", steps)


if __name__ == "__main__":
    main()
