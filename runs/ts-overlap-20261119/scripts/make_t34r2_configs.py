"""tasks/34 round 2 (README "第二轮"): CE stream and train configs, built from round 1's (configs/t34-ce-data-pt.yaml,
train-t34-stage3-pt.yaml; same start point, teacher and replay stream) with two changes, for the two final-gate families
round 1's checkpoint-4848 already failed:
1. Arabic forgetting (CV+FLEURS+MGB-2 +0.95, babble +2.51 vs the start): round 1 kept Arabic with 7,131 CE rows (2.3%)
   mirroring Spanish's retention. Here round 1's five Arabic retention rows are replaced by round 6's whole Arabic CE
   block (configs/t32-ce-data-noctx-r6.yaml, every role) scaled by S_AR, and the Portuguese block is scaled by S_PT so
   that the new-language / English plain ASR ratio stays <= round 6's (README "风险": round 5's 21.9 leaked English).
2. TS false alarms (English 643 -> 765 vs the final gate 670, misses down): zh / en / es TS is only held by the replay
   KL, whose token mean gives the presence decision little weight. Their single-speaker mixes are added to the CE stream
   as present-only and target-absent-only rows, the online_mix copied verbatim from the replay rows
   (aishellmix / librimix train_1spk, ts_scene_pool es-1spk), present : absent at the replay's ratio, NEG_PER_LANG rows
   per language, so CE trains both sides of the decision (absent only would make their TS CE all "silent").
3. Data per docs/guides/empty-audio.md (user 12-04): Portuguese moves to amphiondata-db's pt-train-v3-20261204 (event
   tags and unverifiable short rows removed upstream) for the seven sources it covers, minus the too-short rows only one
   engine read (lists of scripts/t34_pt_short_two_engine.py), with hotword include lists rebuilt on v3; the Chinese
   sources lose their lone-laughter rows (lists of scripts/t34_zh_laugh_exclude.py); the Portuguese TS scene pools lose
   the records whose target sentence is a row v3 dropped (0.10-0.16% per pool, e.g. "Muito.", "Chivatergeza.";
   amphiondata-db's pt-train-20261129/v3-1204/ts-pool-overlap.json). Every list already merges its version's
   registered excludes, so it replaces the old exclude_records.
The replay stream is round 1's file unchanged. Other CE rows unchanged.
usage: oal-train python -I make_t34r2_configs.py [S_PT S_AR NEG_PER_LANG]   (writes t34r2-ce-data-pt.yaml and
train-t34r2-stage3-pt.yaml, prints the sizes and steps; does not touch round 1's files)"""
import copy
import json
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_t34_pt_configs as pt_configs  # noqa: E402  (catalog lookups and hotword include lists)

E = Path(__file__).resolve().parents[1]
C = E / "configs"
CE_T34, CE_R6, REPLAY = C / "t34-ce-data-pt.yaml", C / "t32-ce-data-noctx-r6.yaml", C / "t34-replay-data-pt.yaml"
TRAIN_T34 = C / "train-t34-stage3-pt.yaml"
CE_OUT, TRAIN_OUT = C / "t34r2-ce-data-pt.yaml", C / "train-t34r2-stage3-pt.yaml"
RANKS = 16  # CE samples per optimizer step (8 GPUs x grad_accum 2)
S_PT, S_AR, NEG_PER_LANG = (float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0.6, 0.33, 6000)
RATIO_MAX = 10.9  # round 6's Portuguese(then Arabic) / English plain ASR CE ratio
EN = ("gigaspeech", "common_voice_en", "librispeech", "fleurs_en")
# (dataset_id, split, version prefix) of the replay's single-speaker mixes per language
SINGLE = {"zh": ("aishellmix", "train_1spk", "pack3-"), "en": ("librimix", "train_1spk", "960-"),
          "es": ("ts_scene_pool", "es", "es-1spk-")}
PT3 = "pt-train-v3-20261204"
TO_V3 = ("emilia2", "coraa", "coraa_mupe", "coraa_nurc_sp", "mtedx", "yodas_granary_es_pt", "common_voice_pt")
LISTS = Path("/workspace/data/ts-overlap-20261119/task34-stage3-pt")
TS_OVERLAP = Path("/workspace/workspace/mingdong/data/amphiondata/pt-train-20261129/v3-1204/ts-pool-overlap.json")
LAUGH = (("wenetspeech_clean", "train-punc-v1-20261102-final-v6-20261201"),
         ("aishell2", "train-punc-v1-20261102-final-v4-20261127"),
         ("magicdata_ramc", "train-punc-v1-20261102-final-v4-20261127"))


def integer_weights(values, total):
    exact = [v * total / sum(values) for v in values]
    out = [math.floor(x) for x in exact]
    for i in sorted(range(len(exact)), key=lambda i: exact[i] - out[i], reverse=True)[:total - sum(out)]:
        out[i] += 1
    return out


def scale(rows, factor, total=None):
    rows = copy.deepcopy(rows)
    total = total if total is not None else round(sum(r["weight"] for r in rows) * factor)
    for r, w in zip(rows, integer_weights([r["weight"] for r in rows], total)):
        r["weight"] = w
    return rows


def asr_rows(rows):
    return sum(r["weight"] for r in rows if r.get("task") in ("asr", "asr_hotwords") and r["dataset_id"] != "ts_nonspeech_pool")


def apply_definition(rows):
    """Change 3 of the docstring, in place."""
    entries = pt_configs.catalog()
    includes, laugh, ts = {}, 0, 0
    overlap = json.loads(TS_OVERLAP.read_text())
    for r in rows:
        ds = r["dataset_id"]
        if ds in TO_V3 and str(r["version"]).startswith("pt-train-"):
            r["version"] = PT3
            d = pt_configs.current(entries, ds, PT3)
            short = LISTS / "exclude-v3-short-1engine" / f"{ds}-exclude.txt"
            if short.exists():
                r["exclude_records"] = str(short)
            elif (x := pt_configs.exclude_list(d)):
                r["exclude_records"] = str(x)
            else:
                r.pop("exclude_records", None)
            if "include_records" in r:
                if ds not in includes:
                    includes[ds] = pt_configs.hotword_include(d)[0]
                r["include_records"] = includes[ds]
        elif ds == "ts_scene_pool" and overlap.get(r["version"], {}).get("list"):
            assert "exclude_records" not in r, r
            x = LISTS / "exclude-v3-ts-pool" / f"{r['version']}.txt"
            x.parent.mkdir(exist_ok=True)
            x.write_text("\n".join(sorted(e["record_id"] for e in overlap[r["version"]]["list"])) + "\n")
            r["exclude_records"] = str(x)
            ts += 1
        elif (ds, r["version"]) in LAUGH:
            assert r.get("task") == "asr", r
            r["exclude_records"] = str(LISTS / "exclude-laugh-1204" / f"{ds}-exclude.txt")
            laugh += 1
    assert laugh == len(LAUGH), laugh
    moved = sum(1 for r in rows if r["version"] == PT3)
    left = sorted({(r["dataset_id"], r["version"]) for r in rows if str(r["version"]).startswith("pt-train-") and r["version"] != PT3})
    print(f"  empty-audio: {moved} Portuguese rows on {PT3}, hotword lists rebuilt for {sorted(includes)}; still on older"
          f" versions {left}; laughter lists on {laugh} Chinese rows; dropped-target lists on {ts} TS scene rows")
    return rows


def main():
    ce = yaml.safe_load(CE_T34.read_text())
    pt = [r for r in ce["train"] if str(r["version"]).startswith("pt-")]
    ar_keep = [r for r in ce["train"] if str(r["version"]).startswith("ar-")]
    keep = [r for r in ce["train"] if r not in pt and r not in ar_keep]
    assert len(ar_keep) == 5 and sum(r["weight"] for r in ar_keep) == 7131, ar_keep
    assert sum(r["weight"] for r in keep) == 68176, sum(r["weight"] for r in keep)
    r6 = yaml.safe_load(CE_R6.read_text())
    ar6 = [r for r in r6["train"] if str(r["version"]).startswith("ar-")]
    assert sum(r["weight"] for r in ar6) == 234976, sum(r["weight"] for r in ar6)
    assert not any(r["dataset_id"] == "ts_scene_pool" and r.get("split") in ("zh", "en", "es") for r in ce["train"])

    # zh / en / es single-speaker TS rows, present-only and absent-only, from the replay file
    rp = yaml.safe_load(REPLAY.read_text())
    neg = []
    for lang, (ds, split, prefix) in SINGLE.items():
        pair = {}
        for r in rp["train"]:
            if r["dataset_id"] == ds and r.get("split") == split and str(r["version"]).startswith(prefix):
                p = r["online_mix"]["absent_prob"]
                if p in (0.0, 1.0):
                    assert p not in pair, (lang, p)
                    pair[p] = r
        assert set(pair) == {0.0, 1.0}, (lang, pair.keys())
        w = integer_weights([pair[0.0]["weight"], pair[1.0]["weight"]], NEG_PER_LANG)
        for p, wi in zip((0.0, 1.0), w):
            row = {k: copy.deepcopy(v) for k, v in pair[p].items() if k != "replay_kl"}
            row["weight"] = wi
            neg.append(row)
        print(f"  {lang}: {ds}/{split} present {w[0]} + absent {w[1]} (replay {pair[0.0]['weight']} : {pair[1.0]['weight']})")

    en = sum(r["weight"] for r in keep if r["dataset_id"] in EN
             or (r["dataset_id"] == "asr_babble_speech_pool" and r.get("split") == "en")
             or (r["dataset_id"] == "asr_distant_talk_pool" and r.get("split") == "text_en"))
    ar_new = scale(ar6, S_AR)
    rest = sum(r["weight"] for r in keep) + sum(r["weight"] for r in ar_new) + sum(r["weight"] for r in neg)
    pt_total = round(sum(r["weight"] for r in pt) * S_PT)
    pt_total += (-(pt_total + rest)) % RANKS
    pt_new = scale(pt, S_PT, pt_total)
    epoch = pt_total + rest
    assert epoch % RANKS == 0
    steps = epoch // RANKS
    ratio = (asr_rows(pt_new) + asr_rows(ar_new)) / en
    print(f"CE: Portuguese {pt_total} ({100 * pt_total / epoch:.1f}%), Arabic {sum(r['weight'] for r in ar_new)} "
          f"({100 * sum(r['weight'] for r in ar_new) / epoch:.1f}%), zh/en/es TS single-speaker {sum(r['weight'] for r in neg)}"
          f", other {sum(r['weight'] for r in keep)}; epoch {epoch} = {RANKS} x {steps} steps;"
          f" (pt + ar ASR) / English plain ASR = {ratio:.2f} (round 1 {asr_rows(pt) / en:.2f})")
    if ratio > RATIO_MAX:
        raise SystemExit(f"new-language / English ratio {ratio:.2f} > {RATIO_MAX}")
    out = copy.deepcopy(ce)
    out["train"] = apply_definition(pt_new + ar_new + neg + keep)
    out["replay"] = {"epoch_samples": epoch, "window_samples": epoch}
    CE_OUT.write_text(
        f"# tasks/34 round 2, CE stream of scripts/ctx_kl_train.py; written by scripts/make_t34r2_configs.py"
        f" (S_PT {S_PT}, S_AR {S_AR}, NEG_PER_LANG {NEG_PER_LANG}).\n"
        f"# = configs/{CE_T34.name} with Portuguese x {S_PT} ({pt_total}), its Arabic retention rows replaced by round 6's"
        f" Arabic block x {S_AR},\n# zh / en / es single-speaker TS present-only + absent-only rows from the replay"
        f" ({sum(r['weight'] for r in neg)}), the other rows unchanged;\n# Portuguese on {PT3} and the empty-audio"
        f" exclude lists (docs/guides/empty-audio.md).\n"
        f"# replay.epoch_samples = window_samples = {epoch} = {RANKS} x {steps} steps: one CE epoch is the run.\n"
        + yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=160))

    text = TRAIN_T34.read_text()
    head, body = text.split("version: 1\n", 1)
    reps = [(f"configs/{CE_T34.name}", f"configs/{CE_OUT.name}", 2),
            ("task34-stage3-pt/checkpoints\n", "task34-stage3-pt/checkpoints-r2\n", 1),
            ("../tasks/34-stage3-llm-portuguese/attempts}", "../tasks/34-stage3-llm-portuguese/attempts-r2}", 1),
            ("  steps: 19393\n", f"  steps: {steps}\n", 1),
            ("  name: AmphionASR-ts-overlap-t34-stage3-pt-from-t32noctxr6-ptce-arretain-en2x-kltextrules-19393steps-8gpux2acc-codev5\n",
             f"  name: AmphionASR-ts-overlap-t34r2-pt-from-t32noctxr6-ar{round(100 * S_AR)}-pt{round(100 * S_PT)}-zhenesabsce"
             f"-kltextrules-{steps}steps-8gpux2acc-codev5\n", 1)]
    for a, b, n in reps:
        assert body.count(a) == n, (a, body.count(a))
        body = body.replace(a, b)
    TRAIN_OUT.write_text(
        "# tasks/34 round 2 (README \"第二轮\"): train-t34-stage3-pt.yaml with CE stream t34r2-ce-data-pt.yaml, steps"
        f" {steps} (one CE epoch),\n# checkpoint_root checkpoints-r2, attempts dir attempts-r2 and its W&B name."
        " Written by scripts/make_t34r2_configs.py.\n" + "version: 1\n" + body)
    print("wrote", CE_OUT.name, TRAIN_OUT.name, "steps", steps)


if __name__ == "__main__":
    main()
