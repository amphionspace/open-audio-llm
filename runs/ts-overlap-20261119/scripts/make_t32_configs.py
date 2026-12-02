"""tasks/32 (stage 2, LLM round): the stage-2 data configs, built from the stage-1 replay config
configs/train-data-encreplay-t31.yaml (11.17's mix, 125 sources on final v4) plus Arabic and the context-correction
increments. Also writes the Arabic hotword include lists to configs/records/.

Current design (tasks/32-stage2-llm-arabic/README.md, "方法"; trainer scripts/ctx_kl_train.py):
- configs/t32-ce-data.yaml, the CE stream: Arabic (the Spanish blocks of 11.17's mix mirrored block by block, see
  arabic()) + the 5 context-correction description lists of the ctx stage-2 spec (oal-ctx-grpo 1299ff9,
  runs/zh-ctx-mainline-pair-20261127/README.md "并入阶段 2 的规格"). Weights are sample counts over the whole run and
  replay.epoch_samples = window_samples = their total = 16 ranks x steps, so one CE epoch is the run: each ctx record
  is drawn CTX_VIEWS times and Arabic gets the Spanish samples of es116.
- configs/t32-replay-data.yaml, the replay stream (KL to stage 1 on every row, no CE): what stage 1 replays, i.e.
  configs/train-data-encreplay-t31.yaml plus the one source of configs/train-data-asrreplay-t31.yaml it lacks (TALCS).
Superseded (formal open-audio-llm trainer, kept for the record): configs/train-data-t32-stage2.yaml, the same Arabic
blocks and ctx lists merged into the 11.17 mix with replay_kl flags (README "已弃用的正式训练器方案").
Versions follow the catalog superseded_by chain (provenance.superseded_by or provenance.retired.superseded_by);
a source whose version moved fails here instead of being silently renamed.
usage: python make_t32_configs.py   (oal-train python; prints the derivation)"""
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path

import yaml

E = Path(__file__).resolve().parent.parent
CATALOG = Path("/workspace/data/registry/catalog")
DATA_ROOT = Path("/workspace/data")  # roots.json aidc_data
SRC = E / "configs/train-data-encreplay-t31.yaml"
ASR_REPLAY = E / "configs/train-data-asrreplay-t31.yaml"
# Second round (11-30): yodas_ar and masc re-filtered by language. The first round's t32-ce-data.yaml / -noctx.yaml
# (yodas_ar v1.1, masc v1, both retired) stay as attempts 001 read them; this script now writes the -lid files.
CE_OUT = E / "configs/t32-ce-data-lid.yaml"
CE_NOCTX_OUT = E / "configs/t32-ce-data-noctx-lid.yaml"  # S2-noctx (ctx spec section 3)
REPLAY_OUT = E / "configs/t32-replay-data.yaml"
FORMAL_OUT = E / "configs/train-data-t32-stage2.yaml"  # superseded
RECORDS = E / "configs/records"

# es116 = ts-robust attempt 116 (train-1node-v96-v94audfrozen.yaml): 6000 updates of <= 8 ranks x 3 x 8 samples.
ES116_SAMPLES = 6000 * 8 * 3 * 8  # 1,152,000, an upper bound (a micro-batch also stops at 320 s)
CTX_VIEWS = 3  # ctx spec: each description recording seen about 3 times (11.06 clean pair, K0, klreal)
RANKS = 16     # 2 ACP nodes x 8 GPUs; ctx_kl_train draws one CE sample per rank per step (CE batching max_samples 1)
# CE-stream batching of the ctx run (oal-ctx-grpo runs/zh-ctx-kl-anchor-20261126/configs/ce-data-real.yaml).
CE_BATCHING = {"max_duration": 240, "max_samples": 1, "num_buckets": 30, "buffer_size": 2000, "drop_last": False,
               "packing": "sorted"}
CE_KEYS = ("augmentation", "catalog", "floor_sources", "hotwords", "interference_sources", "metadata_cache",
           "noise_sources", "nonspeech_sources", "record_index", "rir_sources", "roots", "sampling_rate", "seed")
# Formal-trainer variant (superseded): 16 x 2 x 6 samples / 240 s = es116's 8 x 3 x 8 / 320 s per update.
FORMAL_BATCHING = {"accumulation": 2, "max_duration": 240, "max_samples": 6}

# Source tiers of 11.17's own plain-ASR weights (unit u = gigaspeech / kespeech / vitw / aishell2 = 1.9091):
# Common Voice zh (29,560 records) 0.25 u, FLEURS zh / en (3,246 / 2,602) 0.125 u, emilia2_short en (pseudo labels,
# non-primary language) 1 u. Arabic: CV ar (32,353) and FLEURS ar (2,088) take the CV / FLEURS tiers, every large
# source 1 u; emilia2 (8,333.71 h of Qwen3-ASR-like pseudo labels) is one source at 1 u, not weighted by its hours.
AR = "ar-train-v1-20261128"
# yodas_ar v1 was retired for 377 truncated wav files, v1.1 (45.7% English speech with Arabic translated subtitles,
# tasks/32 README) and masc v1 for non-Arabic speech; ar-train-lid-20261130 keeps the rows an unforced language check
# calls Arabic (audio-data-contract PR #350).
LID = "ar-train-lid-20261130"
PLAIN = [("common_voice_ar", AR, 0.25), ("fleurs_ar", AR, 0.125), ("mgb2", AR, 1.0),
         ("yodas_ar", LID, 1.0),
         ("masc", LID, 1.0), ("opendatalab_multilingual", AR, 1.0), ("emilia2", AR, 1.0)]
# Hotword rows (custom.hotwords) of the human-transcribed sources, same tiers. emilia2 is left out: pseudo labels, and
# its 1.94 M hotword rows would be a ~200 MB include list read by every rank; the six sources hold 447,935 rows,
# several times the hotword samples this run draws.
HOTWORDS = [p for p in PLAIN if p[0] != "emilia2"]
SCENE = {"near": "ar-near-20261129-punchw-20261129", "alt-twins": "ar-alt-twins-20261129-punchw-20261129",
         "hard": "ar-hard-20261129-punchw-20261129", "handover": "ar-handover-20261129-punchw-20261129",
         "solo": "ar-solo-20261129-punchw-20261129"}
ONESPK = "ar-1spk-v1-20261129"
NONSPEECH = "ar-babble-20261129"
BABBLE_SPEECH = "ar-v1-20261129"
INTERFERENCE = {"dataset_id": "ts_interference_pool", "language": "ar", "split": "ar", "version": "ar-v1-20261129",
                "weight": 1}

CTX_DIR = "/workspace/data/datasets/context_correction_clean_zh/versions/think-v2-20261113-final-v1-20261120"
CTX = [  # (dataset, version, split, include list, records, extra options) -- ctx spec section 1 table
    ("wenetspeech_clean", "train-punc-v1-20261102-final-v4-20261127", "train",
     "/workspace/workspace/mingdong/repo/oal-ctx-grpo/runs/zh-ctx-mainline-pair-20261127/configs/records/"
     "include-wenetspeech_clean_train-punc-v1-20261102-final-v4-20261127-train.txt", 923,
     {"task": "asr", "require_clean_pass": True, "max_duration": 120}),
    ("emilia2_mix", "mix-20261013-utts-final-v4-20261127", "train_2spk",
     f"{CTX_DIR}/emilia2_mix_utts/include-emilia2_mix_mix-20261013-utts-final-v1-20261120-train_2spk.txt", 326, {}),
    ("emilia2_mix", "mix-20261013-utts-final-v4-20261127", "train_3spk",
     f"{CTX_DIR}/emilia2_mix_utts/include-emilia2_mix_mix-20261013-utts-final-v1-20261120-train_3spk.txt", 316, {}),
    ("emilia2_short", "short-lance-20261023-final-v4-20261127", "train_zh",
     f"{CTX_DIR}/emilia2_short/include-emilia2_short_short-lance-20261023-final-v1-20261120-train_zh.txt", 281, {}),
    ("emilia2_dialog", "dialog-turn-taking-20261013-enroll-final-v4-20261127", "train_2spk",
     f"{CTX_DIR}/emilia2_dialog/include-emilia2_dialog_dialog-turn-taking-20261013-enroll-final-v1-20261120-train_2spk.txt",
     229, {}),
]
CTX_RECORDS = sum(c[4] for c in CTX)


def catalog():
    entries = {}
    for path in CATALOG.glob("*.yaml"):
        for d in yaml.safe_load(path.read_text()) or []:
            if isinstance(d, dict) and "dataset_id" in d:
                entries[(d["dataset_id"], d["version"])] = d
    return entries


def successor(d):
    p = d.get("provenance") or {}
    return p.get("superseded_by") or (p.get("retired") or {}).get("superseded_by")


def current(entries, dataset_id, version):
    """The registered entry; fails if it is unregistered or superseded (pin the end of the chain instead)."""
    d = entries.get((dataset_id, version))
    if d is None:
        raise SystemExit(f"not registered: {dataset_id}@{version}")
    if successor(d):
        raise SystemExit(f"{dataset_id}@{version} is superseded by {successor(d)}")
    return d


def exclude_list(d):
    """Absolute path of the version's train_exclude_records artifact, checked against its sha256."""
    art = next((a for a in d.get("artifacts", []) if a["name"] == "train_exclude_records"), None)
    if art is None:
        return None
    path = DATA_ROOT / art["relative_path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != art["sha256"]:
        raise SystemExit(f"sha256 mismatch: {path}")
    return str(path)


def hotword_include(d):
    """Write the ids (<dataset>@<version>:train:<supervision id>) of the clean rows that carry custom.hotwords."""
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
        raise SystemExit(f"{key}: {len(ids)} hotword rows, catalog says {expected}")
    RECORDS.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(ids) + "\n")
    return str(out), len(ids)


def es_block(s):
    """Which Spanish block of 11.17's mix a source belongs to, or None."""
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


def arabic(entries, es, w_es, scale, lists):
    """Arabic sources, CE only: each Spanish block of 11.17's mix x scale (unrounded weights); online_mix and
    nonspeech options copied from the Spanish entry; every exclude list is the version's train_exclude_records."""
    out = []
    units = sum(u for *_, u in PLAIN)
    for ds, v, u in PLAIN:  # plain ASR
        d = current(entries, ds, v)
        src = {"dataset_id": ds, "version": v, "split": "train", "task": "asr", "require_clean_pass": True,
               "replay_kl": False, "weight": w_es["plain"] * scale * u / units}
        if (x := exclude_list(d)):
            src["exclude_records"] = x
        out.append(src)
    units = sum(u for *_, u in HOTWORDS)
    for ds, v, u in HOTWORDS:  # hotword ASR on the rows with custom.hotwords (es hwconf versions hold exactly such rows)
        d = current(entries, ds, v)
        src = {"dataset_id": ds, "version": v, "split": "train", "task": "asr_hotwords", "require_clean_pass": True,
               "include_records": lists[(ds, v)], "replay_kl": False, "weight": w_es["hotwords"] * scale * u / units}
        if (x := exclude_list(d)):
            src["exclude_records"] = x
        out.append(src)
    for b, items in sorted(es.items()):  # TS scene pools and single-speaker online mixes
        if b.startswith("scene:") or b == "1spk":
            version = SCENE[b[len("scene:"):]] if b.startswith("scene:") else ONESPK
            d = current(entries, "ts_scene_pool", version)
            for s in items:
                src = {"dataset_id": "ts_scene_pool", "version": version, "split": "ar",
                       "online_mix": copy.deepcopy(s["online_mix"]), "replay_kl": False, "weight": s["weight"] * scale}
                if (x := exclude_list(d)):
                    src["exclude_records"] = x
                out.append(src)
    (ns,) = es["nonspeech"]  # empty-target background voices, wired like the mix's ts_nonspeech_pool entries
    current(entries, "ts_nonspeech_pool", NONSPEECH)
    out.append({"dataset_id": "ts_nonspeech_pool", "version": NONSPEECH, "split": "all", "task": "asr",
                "nonspeech": copy.deepcopy(ns["nonspeech"]), "replay_kl": False, "weight": ns["weight"] * scale})
    (bs,) = es["babble_speech"]  # speech under background voices, wired like the zh / en asr_babble_speech_pool
    d = current(entries, "asr_babble_speech_pool", BABBLE_SPEECH)
    out.append({"dataset_id": "asr_babble_speech_pool", "version": BABBLE_SPEECH, "split": "ar", "task": "asr",
                "exclude_records": exclude_list(d), "replay_kl": False, "weight": bs["weight"] * scale})
    current(entries, INTERFERENCE["dataset_id"], INTERFERENCE["version"])
    return out


def ctx_sources(entries, weight_of):
    out = []
    for ds, v, split, path, n, extra in CTX:
        current(entries, ds, v)
        got = len(Path(path).read_text().split())
        if got != n:
            raise SystemExit(f"{path}: {got} ids, spec says {n}")
        out.append({"dataset_id": ds, "version": v, "split": split, "include_records": path, **extra,
                    "replay_kl": False, "weight": weight_of(n)})
    return out


def integer_weights(values, total):
    """Largest-remainder integers with the given total (the CE window is the whole run, so weight = quota)."""
    exact = [v * total / sum(values) for v in values]
    out = [math.floor(x) for x in exact]
    for i in sorted(range(len(exact)), key=lambda i: exact[i] - out[i], reverse=True)[:total - sum(out)]:
        out[i] += 1
    return out


def min_quota(weights, window):
    """The smallest per-window quota CatalogBatchSampler would give (floor, then largest remainders)."""
    return min(integer_weights(weights, window))


def main():
    entries = catalog()
    base_cfg = yaml.safe_load(SRC.read_text())
    base = base_cfg["train"]
    t0 = sum(s["weight"] for s in base)
    for s in base:
        current(entries, s["dataset_id"], s["version"])
    es = {}
    for s in base:
        if (b := es_block(s)):
            es.setdefault(b, []).append(s)
    w_es = {b: sum(s["weight"] for s in v) for b, v in es.items()}
    es_total = sum(w_es.values())
    share = es_total / t0
    print(f"11.17 mix: {len(base)} sources, total weight {t0:.4f}; Spanish {es_total:.4f} = {100 * share:.4f}%")
    print("  Spanish blocks:", {b: round(w, 4) for b, w in sorted(w_es.items())})
    lists = {}
    for ds, v, _ in HOTWORDS:
        lists[(ds, v)], n = hotword_include(current(entries, ds, v))
        print(f"  hotword rows {ds}@{v}: {n}")

    # ---- CE stream (current design)
    ar_target = share * ES116_SAMPLES          # Spanish samples es116 drew
    ctx_samples = CTX_VIEWS * CTX_RECORDS
    steps = round((ar_target + ctx_samples) / RANKS)
    epoch = RANKS * steps
    ar_samples = epoch - ctx_samples
    print(f"steps: Arabic {share:.6f} x {ES116_SAMPLES} = {ar_target:.0f} + ctx {CTX_VIEWS} x {CTX_RECORDS} = "
          f"{ctx_samples} -> / {RANKS} = {(ar_target + ctx_samples) / RANKS:.2f} -> {steps} steps, "
          f"{epoch} CE samples (Arabic {ar_samples}, {100 * ar_samples / epoch:.2f}%)")
    ar_ce = arabic(entries, es, w_es, 1.0, lists)
    for s, w in zip(ar_ce, integer_weights([s["weight"] for s in ar_ce], ar_samples)):
        s["weight"] = w
        s.pop("replay_kl")  # the CE stream is CE by construction
    ctx_ce = ctx_sources(entries, lambda n: CTX_VIEWS * n)
    for s in ctx_ce:
        s.pop("replay_kl")
    ce = {k: copy.deepcopy(base_cfg[k]) for k in CE_KEYS}
    ce["interference_sources"].append(dict(INTERFERENCE))
    ce["replay"] = {"epoch_samples": epoch, "window_samples": epoch}
    ce["batching"] = dict(CE_BATCHING)
    ce["train"] = ar_ce + ctx_ce
    assert sum(s["weight"] for s in ce["train"]) == epoch
    CE_OUT.write_text(f"""\
# tasks/32 stage 2, CE stream of scripts/ctx_kl_train.py; written by scripts/make_t32_configs.py.
# Arabic + the 5 context-correction description lists (ctx stage-2 spec, oal-ctx-grpo 1299ff9), CE only.
# - Weights are sample counts over the run; replay.epoch_samples = window_samples = their total = {RANKS} ranks x {steps}
#   steps (one CE sample per rank per step), so one CE epoch is the whole run and each weight is its exact quota.
# - ctx: {CTX_VIEWS} x records per list ({ctx_samples} samples, {100 * ctx_samples / epoch:.2f}%). Arabic: the rest
#   ({ar_samples} = es116's Spanish samples, {share:.4%} x {ES116_SAMPLES}), split like the Spanish blocks of 11.17's mix
#   (plain ASR in 11.17's source tiers, hotword ASR on the rows with custom.hotwords, TS scene pools and single-speaker
#   mixes with the Spanish online_mix, empty-target babble, background-voice speech). Exclude lists = each version's
#   train_exclude_records (eval isolation).
# - Non-train sections from configs/train-data-encreplay-t31.yaml, plus ts_interference_pool@ar-v1-20261129;
#   batching of the ctx run's CE stream (configs/ce-data-real.yaml).
""" + yaml.safe_dump(ce, sort_keys=False, allow_unicode=True, width=160))
    print("wrote", CE_OUT, len(ce["train"]), "sources")

    # ---- CE stream of S2-noctx (ctx spec section 3: same config without the 5 ctx sources, same seed and steps):
    # the same epoch, all of it Arabic, from the same unrounded block weights.
    ar_n = arabic(entries, es, w_es, 1.0, lists)
    for s, w in zip(ar_n, integer_weights([s["weight"] for s in ar_n], epoch)):
        s["weight"] = w
        s.pop("replay_kl")
    noctx = copy.deepcopy(ce)
    noctx["train"] = ar_n
    assert sum(s["weight"] for s in noctx["train"]) == epoch
    CE_NOCTX_OUT.write_text(f"""\
# tasks/32 S2-noctx (ctx stage-2 spec section 3, oal-ctx-grpo 1299ff9), CE stream of scripts/ctx_kl_train.py; written by
# scripts/make_t32_configs.py. = configs/{CE_OUT.name} without the 5 context-correction lists: the same {epoch} CE
# samples ({RANKS} x {steps} steps), all Arabic, split by the same unrounded Spanish-block weights (largest remainder),
# so each Arabic quota is that of {CE_OUT.name} x {epoch}/{ar_samples}. Every other section as {CE_OUT.name}.
""" + yaml.safe_dump(noctx, sort_keys=False, allow_unicode=True, width=160))
    print("wrote", CE_NOCTX_OUT, len(noctx["train"]), "sources")

    # ---- replay stream (current design)
    asr = yaml.safe_load(ASR_REPLAY.read_text())
    keys = {(s["dataset_id"], s["version"], s["split"]) for s in base}
    extra = [s for s in asr["train"] if (s["dataset_id"], s["version"], s["split"]) not in keys]
    assert [s["dataset_id"] for s in extra] == ["talcs"], extra
    same = [s for s in asr["train"] if (s["dataset_id"], s["version"], s["split"]) in keys]
    assert len(same) + 1 == len(asr["train"])
    for s in extra:
        current(entries, s["dataset_id"], s["version"])
    rp = copy.deepcopy(base_cfg)
    rp["train"] = base + copy.deepcopy(extra)
    window = rp["replay"]["window_samples"]
    if min_quota([s["weight"] for s in rp["train"]], window) < 1:
        raise SystemExit("replay window gives a zero quota")
    REPLAY_OUT.write_text(f"""\
# tasks/32 stage 2, replay stream of scripts/ctx_kl_train.py (token KL(stage 1 || student) on every row, no CE; the
# replay_kl flags are not read by that trainer); written by scripts/make_t32_configs.py.
# = configs/train-data-encreplay-t31.yaml (11.17's mix on final v4, the stage-1 main replay; 125 sources) + the one
# source of configs/train-data-asrreplay-t31.yaml it lacks, talcs@clean-dual-qwen-moss-v1-20261009 (weight as there).
# The other {len(same)} asrreplay sources are already here with the same versions and weights; adding them again would
# double the plain-ASR share of the klreal replay mix. Batching as the ctx run's replay stream (320 s / 8 samples).
""" + yaml.safe_dump(rp, sort_keys=False, allow_unicode=True, width=160))
    print(f"wrote {REPLAY_OUT} {len(rp['train'])} sources, total weight {sum(s['weight'] for s in rp['train']):.4f},"
          f" window {window}")

    # The superseded formal-trainer variant below stays as first written (yodas_ar v1.1, masc v1); not rewritten.
    return
    # ---- formal-trainer variant (superseded, reproduced unchanged)
    formal = copy.deepcopy(base_cfg)
    ctx_frac = CTX_VIEWS * CTX_RECORDS / ES116_SAMPLES
    total = t0 / (1 - share - ctx_frac)
    k = share * total / es_total
    for s in formal["train"]:
        s["replay_kl"] = True
    ar_f = arabic(entries, es, w_es, k, lists)
    for s in ar_f:
        s["weight"] = round(s["weight"], 4)
    ctx_f = ctx_sources(entries, lambda n: round(ctx_frac * total * n / CTX_RECORDS, 4))
    formal["interference_sources"].append(dict(INTERFERENCE))
    formal["train"] += ar_f + ctx_f
    new_total = sum(s["weight"] for s in formal["train"])
    formal["batching"].update(FORMAL_BATCHING)
    window, epoch_f = formal["replay"]["window_samples"], formal["replay"]["epoch_samples"]
    formal["replay"]["window_samples"] = next(d for d in range(math.ceil(window * new_total / t0), epoch_f + 1)
                                              if epoch_f % d == 0)
    FORMAL_OUT.write_text(f"""\
# SUPERSEDED (tasks/32 README "已弃用的正式训练器方案"): the formal open-audio-llm trainer reads replay_kl only on
# plain-ASR rows; stage 2 uses scripts/ctx_kl_train.py with configs/t32-ce-data.yaml + configs/t32-replay-data.yaml.
# tasks/32 stage 2 (LLM round), written by scripts/make_t32_configs.py from configs/train-data-encreplay-t31.yaml
# (11.17's mix = es116 / ts-robust v96 data, 125 sources on final v4, the stage-1 replay config).
# Changes:
# - replay_kl: true written on all 125 existing zh / en / TS / es / hotword sources (was false on 120, implicit on 5).
#   Teacher = stage 1 (train config --retention_teacher). In code-v5 the flag is read only for plain-ASR rows
#   (catalog_dataset.py:1371, catalog_task 0 -> CE + replay_kl_weight x KL); TS, SOT and hotword rows are CE only
#   whatever the flag says (catalog_dataset.py:1372-1379). See the task README, "待定".
# - Arabic, CE only (replay_kl: false): each Spanish block of the mix mirrored and scaled by K = {k:.4f}, so that
#   Arabic's share equals Spanish's share in es116 ({100 * share:.2f}%): plain ASR (7 sources, 11.17's source tiers),
#   hotword ASR on the rows with custom.hotwords (include lists in configs/records/), TS scene pools and single-speaker
#   mixes with the Spanish online_mix, ts_interference_pool@ar, empty-target babble, background-voice speech.
#   Every exclude list is the version's train_exclude_records artifact (eval isolation).
# - Context correction (ctx stage-2 spec, oal-ctx-grpo 1299ff9): the 5 description-recording include lists, CE only
#   (replay_kl: false), weight by record count, total = {CTX_VIEWS} views per record over {ES116_SAMPLES} samples.
# - batching: 2 nodes x 8 GPUs at es116's global batch (16 x 2 x 6 samples / 240 s = 8 x 3 x 8 / 320 s);
#   replay.window_samples {window} -> {formal['replay']['window_samples']} with the total weight {t0:.2f} -> {new_total:.2f}.
""" + yaml.safe_dump(formal, sort_keys=False, allow_unicode=True, width=160))
    print(f"wrote {FORMAL_OUT} (superseded) {len(formal['train'])} sources, K {k:.4f}")


main()
