"""tasks/35 (README "配方"): two arms on round 7's configs (the 12.05 delivery), both with the same two data fixes.

Data fixes, both arms (docs/guides/empty-audio.md: events and babble are empty, intelligible words are text):
1. Human non-speech events as empty targets: ts_nonspeech_pool@events-fsd50k-20261205 (t35_event_pool.py: FSD50K dev
   laughter / applause / cough / crowd ..., CC0 / CC-BY, intelligible clips out by the two-engine rule) gets the CE rows
   of round 7's general empty pool (v1-final, MUSAN noise + music): a plain row and its hotword_negative twin at the
   same weights. The recipe had no such empty targets (env-20261101 dropped these labels), and the blank-stratum
   outputs over 11.17 were mostly laughter, fillers, crowd and songs (tasks/34 cause-1204).
2. MUSAN noise clips with intelligible speech (13, both engines agree; t32_musan_lyrics_exclude.py noise) leave the
   empty targets like round 7's lyric music: merged into the v1-final rows' exclude list, their files into musan noise
   of nonspeech_sources.
Arm "fix": round 7 retrained with only these two changes (same start = stage 1 step 30k, teacher, LR, streams); the
   12.05 recipe plus the blank-stratum fix, and the control of arm "pt".
Arm "pt": Portuguese on the 12.05 weights, tasks/34 round 1's construction on round 7's streams:
   init_model = export_base = teacher = round 7's checkpoint-19332; CE = round 7's CE with its Arabic block replaced role
   by role by Portuguese (make_t34_pt_configs), Portuguese data per the empty-audio definition (make_t34r2_configs
   change 3: pt-train-v3, one-engine short rows, dropped TS targets), an Arabic CE retention block mirroring round 7's
   Spanish CE rows (with round 7's Arabic empty-audio lists), the hotword_negative twins kept for both babble pools;
   replay = round 7's replay + Arabic mirrored from its Spanish rows. Round 1's final passed Arabic retention with this
   block (+0.16) and every Portuguese gate; it failed on chime4 / English blank output (Portuguese fillers, now removed
   upstream) / RAMC, which the data fixes address and the gates check.
usage: oal-train python -I make_t35_configs.py   (writes configs/t35-*.yaml, train-t35-*.yaml, smoke-acp-train-t35-*.yaml)"""
import copy
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_t34_pt_configs as pt  # noqa: E402
import make_t34r2_configs as r2  # noqa: E402  (apply_definition; its argv defaults are unused here)

E = Path(__file__).resolve().parents[1]
C = E / "configs"
RANKS = 16
STAGE2 = Path("/workspace/data/ts-overlap-20261119/task32-stage2")
T35 = Path("/workspace/data/ts-overlap-20261119/task35-round8")
R7_CE, R7_REPLAY, R7_TRAIN = C / "t32-ce-data-noctx-r7.yaml", C / "t32-replay-data-r7.yaml", C / "train-t32-stage2-noctx-r7.yaml"
R7_CKPT = STAGE2 / "checkpoints-noctx-r7/checkpoint-19332"
STAGE1 = STAGE2 / "base-t31-dialog-s30000"
AR_LISTS = STAGE2 / "exclude-r7-ar-empty-audio"
GENERAL = ("ts_nonspeech_pool", "v1-20261016-final-v1-20261120")
EVENTS = ("ts_nonspeech_pool", "events-fsd50k-20261205")
MUSIC_X = STAGE2 / "exclude-r7-musan-lyrics/ts_nonspeech_pool-musan-music-exclude.txt"
NOISE_X = T35 / "exclude-musan-noise/ts_nonspeech_pool-musan-noise-exclude.txt"
NOISE_MEDIA = T35 / "exclude-musan-noise/musan-noise-exclude-media.txt"
MUSAN_X = T35 / "exclude-musan-noise/ts_nonspeech_pool-musan-music-noise-exclude.txt"
NAME = {"fix": "AmphionASR-ts-overlap-t35-fix-from-t31s30k-r7recipe-fsd50kevents-musannoise",
        "pt": "AmphionASR-ts-overlap-t35-pt-from-1205r7-ptv3ce-arretain-fsd50kevents-musannoise"}


def ids(path):
    return [x.strip() for x in open(path) if x.strip()]


def data_fixes(cfg):
    """Fixes 1 and 2 on a CE config, in place; returns the event weight added."""
    general = [s for s in cfg["train"] if (s["dataset_id"], s["version"]) == GENERAL]
    assert len(general) == 2 and sum(bool(s.get("hotword_negative")) for s in general) == 1, general
    added = 0
    for s in general:
        assert s["exclude_records"] == str(MUSIC_X), s
        s["exclude_records"] = str(MUSAN_X)
        ev = {k: copy.deepcopy(v) for k, v in s.items() if k != "exclude_records"}
        ev["version"] = EVENTS[1]
        cfg["train"].append(ev)
        added += ev["weight"]
    (noise,) = [s for s in cfg["nonspeech_sources"] if (s["dataset_id"], s["split"]) == ("musan", "noise")]
    assert "exclude_media" not in noise, noise
    noise["exclude_media"] = str(NOISE_MEDIA)
    return added


def whole_steps(cfg):
    """Round the event plain row up so the epoch is whole steps; set replay epoch/window; return steps."""
    total = sum(s["weight"] for s in cfg["train"])
    (ev,) = [s for s in cfg["train"] if (s["dataset_id"], s["version"]) == EVENTS and not s.get("hotword_negative")]
    ev["weight"] += (-total) % RANKS
    epoch = sum(s["weight"] for s in cfg["train"])
    assert epoch % RANKS == 0
    cfg["replay"] = {"epoch_samples": epoch, "window_samples": epoch}
    return epoch // RANKS


def pt_arm(entries):
    ce = yaml.safe_load(R7_CE.read_text())
    blocks, keep = {}, []
    for s in ce["train"]:
        (blocks.setdefault(r, []) if (r := pt.ar_role(s)) else keep).append(s)
    size = {r: sum(s["weight"] for s in v) for r, v in blocks.items()}
    ar_total = sum(size.values())
    # Portuguese block, role by role at round 7's Arabic sizes (make_t34_pt_configs.main)
    # the sources db's v3 covers start on v3 (v2 is superseded); apply_definition below sets their lists
    plain = [(ds, r2.PT3 if ds in r2.TO_V3 else v, u) for ds, v, u in pt.PLAIN]
    hotwords = [p for p in plain if p[0] != "emilia2"]
    pt.MAX_DURATION[("mtedx", r2.PT3)] = pt.MAX_DURATION[("mtedx", pt.PT2)]
    lists = {}
    for ds, v, _ in hotwords:
        lists[(ds, v)], _n = pt.hotword_include(pt.current(entries, ds, v))
    rows = pt.tiered(entries, plain, size["plain"], "asr") + pt.tiered(entries, hotwords, size["hotwords"], "asr_hotwords", lists)
    for r in sorted(blocks):
        if r.startswith("scene:") or r == "1spk":
            version = pt.PT_SCENE[r[len("scene:"):]] if r.startswith("scene:") else pt.PT_ONESPK
            rows += [pt.ts_row(entries, version, "pt", s) for s in blocks[r]]
    assert len(blocks["nonspeech"]) == 2, blocks["nonspeech"]  # plain + hotword_negative twin (round 7 change 4)
    for ns in blocks["nonspeech"]:
        row = {"dataset_id": "ts_nonspeech_pool", "version": pt.PT_NONSPEECH, "split": "all", "task": "asr",
               "nonspeech": copy.deepcopy(ns["nonspeech"]), "weight": ns["weight"]}
        if ns.get("hotword_negative"):
            row["hotword_negative"] = True
        rows.append(row)
    (bs,) = blocks["babble_speech"]
    d = pt.current(entries, "asr_babble_speech_pool", pt.PT_BABBLE)
    src = {"dataset_id": "asr_babble_speech_pool", "version": pt.PT_BABBLE, "split": "pt", "task": "asr"}
    if (x := pt.exclude_list(d)):
        src["exclude_records"] = str(x)
    src["weight"] = bs["weight"]
    rows.append(src)
    for s, w in zip(rows, pt.integer_weights([s["weight"] for s in rows], ar_total)):
        s["weight"] = w  # the tiered rows are unrounded; Portuguese gets exactly the Arabic block's size
    pt.current(entries, pt.PT_INTERFERENCE["dataset_id"], pt.PT_INTERFERENCE["version"])
    # Arabic CE retention = round 7's Spanish CE rows, Arabic sources, same weights, round 7's Arabic lists
    ar_keep = []
    for s in keep:
        key = (s["dataset_id"], s["version"])
        if key in pt.ES_TO_AR_CE:
            ds, v = pt.ES_TO_AR_CE[key]
            pt.current(entries, ds, v)
            ar_keep.append({"dataset_id": ds, "version": v, "split": "train", "task": "asr", "require_clean_pass": True,
                            "exclude_records": str(AR_LISTS / f"{ds}-exclude.txt"), "weight": s["weight"]})
        elif s["dataset_id"] == "ts_nonspeech_pool" and s["version"].startswith("es-"):
            row = {"dataset_id": "ts_nonspeech_pool", "version": pt.AR_NONSPEECH, "split": "all", "task": "asr",
                   "nonspeech": copy.deepcopy(s["nonspeech"]), "weight": s["weight"]}
            if s.get("hotword_negative"):
                row["hotword_negative"] = True
            ar_keep.append(row)
        elif s["dataset_id"] == "asr_babble_speech_pool" and s.get("split") == "es":
            d = pt.current(entries, "asr_babble_speech_pool", pt.AR_BABBLE)
            ar_keep.append({"dataset_id": "asr_babble_speech_pool", "version": pt.AR_BABBLE, "split": "ar", "task": "asr",
                            "exclude_records": str(pt.exclude_list(d)), "weight": s["weight"]})
    assert len(ar_keep) == 6, ar_keep
    for r in ar_keep:
        assert Path(r.get("exclude_records", "/")).exists() or "exclude_records" not in r, r
    out = copy.deepcopy(ce)
    out["interference_sources"].append(dict(pt.PT_INTERFERENCE))
    out["train"] = rows + ar_keep + keep
    r2.apply_definition(out["train"])
    events = data_fixes(out)
    steps = whole_steps(out)
    epoch = steps * RANKS
    pt_w = sum(s["weight"] for s in rows)
    en = sum(s["weight"] for s in keep if s["dataset_id"] in ("gigaspeech", "common_voice_en", "librispeech", "fleurs_en")
             or (s["dataset_id"] == "asr_babble_speech_pool" and s.get("split") == "en")
             or (s["dataset_id"] == "asr_distant_talk_pool" and s.get("split") == "text_en"))
    pt_asr = sum(s["weight"] for s in rows if s.get("task") in ("asr", "asr_hotwords") and s["dataset_id"] != "ts_nonspeech_pool")
    print(f"pt arm CE: round 7 Arabic block {ar_total} -> Portuguese {pt_w}; Arabic retention {sum(s['weight'] for s in ar_keep)};"
          f" events {events}; epoch {epoch} = {RANKS} x {steps}; Portuguese ASR / English plain ASR = {pt_asr / en:.1f}")
    (C / "t35-ce-data-pt.yaml").write_text(
        "# tasks/35 arm pt, CE stream of scripts/ctx_kl_train.py; written by scripts/make_t35_configs.py (see its docstring).\n"
        f"# = configs/{R7_CE.name}: Arabic block -> Portuguese (pt-train-v3 per empty-audio), Arabic retention (6 rows),\n"
        f"# + events-fsd50k empty rows, MUSAN noise speech out. Epoch = window = {epoch} = {RANKS} x {steps} steps.\n"
        + yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=160))
    # replay: round 7's + Arabic mirrored from its Spanish rows (make_t34_pt_configs.main)
    rp = yaml.safe_load(R7_REPLAY.read_text())
    es = {}
    for s in rp["train"]:
        if (r := pt.es_role(s)):
            es.setdefault(r, []).append(s)
    w_es = {r: sum(s["weight"] for s in v) for r, v in es.items()}
    add = []
    units = sum(u for *_, u in pt.AR_RETAIN)
    for role, task in (("plain", "asr"), ("hotwords", "asr_hotwords")):
        for ds, v, u in pt.AR_RETAIN:
            row = {"dataset_id": ds, "version": v, "split": "train", "task": task, "require_clean_pass": True}
            if task == "asr_hotwords":
                row["include_records"] = str(pt.RECORDS / f"include-hotwords-{ds}@{v}-train.txt")
                assert Path(row["include_records"]).exists(), row
            row["exclude_records"] = str(AR_LISTS / f"{ds}-exclude.txt")
            row["weight"] = round(w_es[role] * u / units, 4)
            add.append(row)
    for r, items in sorted(es.items()):
        if r.startswith("scene:") or r == "1spk":
            version = pt.AR_SCENE[r[len("scene:"):]] if r.startswith("scene:") else pt.AR_ONESPK
            for s in items:
                row = pt.ts_row(entries, version, "ar", s)
                row["exclude_records"] = str(AR_LISTS / f"ts_scene_pool-{version}-exclude.txt")
                add.append(row)
    (ns,) = es["nonspeech"]
    add.append({"dataset_id": "ts_nonspeech_pool", "version": pt.AR_NONSPEECH, "split": "all", "task": "asr",
                "nonspeech": copy.deepcopy(ns["nonspeech"]), "weight": ns["weight"]})
    (bs,) = es["babble_speech"]
    add.append({"dataset_id": "asr_babble_speech_pool", "version": pt.AR_BABBLE, "split": "ar", "task": "asr",
                "exclude_records": str(pt.exclude_list(pt.current(entries, "asr_babble_speech_pool", pt.AR_BABBLE))),
                "weight": bs["weight"]})
    for r in add:
        assert "exclude_records" not in r or Path(r["exclude_records"]).exists(), r
    t0 = sum(s["weight"] for s in rp["train"])
    rp["train"] += add
    rp["interference_sources"].append(dict(pt.AR_INTERFERENCE))
    if min(pt.integer_weights([s["weight"] for s in rp["train"]], rp["replay"]["window_samples"])) < 1:
        raise SystemExit("replay window gives a zero quota")
    ar_w = sum(s["weight"] for s in add)
    print(f"pt arm replay: + Arabic {ar_w:.3f} ({100 * ar_w / (t0 + ar_w):.1f}%) {len(add)} rows")
    (C / "t35-replay-data-pt.yaml").write_text(
        "# tasks/35 arm pt, replay stream (token KL to the teacher = round 7's checkpoint-19332); written by\n"
        f"# scripts/make_t35_configs.py. = configs/{R7_REPLAY.name} + Arabic mirrored from its Spanish rows ({len(add)} rows,\n"
        "# weight %.3f; common_voice_ar / mgb2 / masc 8 : 6 : 6 with round 7's Arabic empty-audio lists) + ts_interference_pool@ar.\n" % ar_w
        + yaml.safe_dump(rp, allow_unicode=True, sort_keys=False, width=160))
    return steps


def fix_arm():
    ce = yaml.safe_load(R7_CE.read_text())
    epoch7 = sum(s["weight"] for s in ce["train"])
    events = data_fixes(ce)
    steps = whole_steps(ce)
    print(f"fix arm CE: round 7 {epoch7} + events {events} -> {steps * RANKS} = {RANKS} x {steps}")
    (C / "t35-ce-data-fix.yaml").write_text(
        "# tasks/35 arm fix, CE stream; written by scripts/make_t35_configs.py (see its docstring).\n"
        f"# = configs/{R7_CE.name} + events-fsd50k empty rows (plain + hotword_negative twin, the v1-final rows' weights),\n"
        f"# MUSAN noise speech out. Epoch = window = {steps * RANKS} = {RANKS} x {steps} steps.\n"
        + yaml.safe_dump(ce, allow_unicode=True, sort_keys=False, width=160))
    return steps


def train_config(arm, steps, smoke=False):
    body = R7_TRAIN.read_text().split("version: 1\n", 1)[1]
    ce_name = f"t35-ce-data-{arm}.yaml"
    replay_name = "t35-replay-data-pt.yaml" if arm == "pt" else R7_REPLAY.name
    ck = T35 / ("smoke-acp-" + arm if smoke else arm) / "checkpoints"
    attempts = f"../tasks/35-round8-pt-events/attempts-{'smoke-acp-' if smoke else ''}{arm}"
    reps = [(str(STAGE2 / "checkpoints-noctx-r7"), str(ck), 1), (f"configs/{R7_CE.name}", f"configs/{ce_name}", 2),
            (f"configs/{R7_REPLAY.name}", f"configs/{replay_name}", 2),
            ("../tasks/32-stage2-llm-arabic/attempts-noctx", attempts, 1),
            ("  steps: 19332\n", f"  steps: {40 if smoke else steps}\n", 1)]
    if arm == "pt":
        reps.append((str(STAGE1), str(R7_CKPT), 2))
    if smoke:
        reps.append(("  save_fractions: [0.25, 0.5, 1.0]\n", "  save_fractions: [1.0]\n", 1))
    for a, b, n in reps:
        assert body.count(a) == n, (arm, a, body.count(a))
        body = body.replace(a, b)
    lines = body.splitlines(keepends=True)
    (i,) = [k for k, line in enumerate(lines) if line.startswith("  name: AmphionASR-")]
    lines[i] = f"  name: {NAME[arm]}-{'smokeacp40' if smoke else str(steps) + 'steps'}-codev7\n"
    assert len(lines[i].split(": ", 1)[1].strip()) <= 123, "W&B names are <= 128 chars incl. -NNN"
    if arm == "pt":
        (j,) = [k for k, line in enumerate(lines) if line.startswith("  # stage 1 step 30k")]
        lines[j] = "  # round 7's checkpoint-19332 (the 12.05 delivery weights), a full model dir; the teacher is a second frozen load.\n"
    head = (f"# tasks/35 arm {arm}{' smoke on ACP (40 steps, one export)' if smoke else ''}: {R7_TRAIN.name} with CE {ce_name},"
            f" replay {replay_name}, steps {40 if smoke else steps}\n# {'init_model = export_base = teacher = round 7 checkpoint-19332, ' if arm == 'pt' else 'same start as round 7, '}"
            "own checkpoint_root, attempts dir and W&B name. Written by scripts/make_t35_configs.py.\n")
    out = C / f"{'smoke-acp-' if smoke else ''}train-t35-{arm}.yaml"
    out.write_text(head + "version: 1\n" + "".join(lines))
    return out.name


def main():
    T35.mkdir(parents=True, exist_ok=True)
    MUSAN_X.write_text("".join(f"{x}\n" for x in sorted(set(ids(MUSIC_X)) | set(ids(NOISE_X)))))
    entries = pt.catalog()
    if EVENTS not in entries:
        raise SystemExit(f"not registered yet: {EVENTS[0]}@{EVENTS[1]}")
    steps = {"fix": fix_arm(), "pt": pt_arm(entries)}
    for arm, n in steps.items():
        print("wrote", train_config(arm, n), train_config(arm, n, smoke=True), "steps", n)


if __name__ == "__main__":
    main()
