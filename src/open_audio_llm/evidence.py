"""Evidence gates for iterating on a regression: what a training round may be launched on.

From the 2026-12 delivery-line retrospective (runs/ts-overlap-20261119 tasks 41-42): three rounds of experiments were
driven by data that could not see the customer problem -- a proxy set with a different cause, a "trend" read from one
recording (17 variants, one sample), and a probe built to the assumed structure before anyone looked at what leaked.
Each could have been caught cheaply. These gates make the cheap checks a precondition instead of a habit:

- ``profile``: compare a baseline and a regressed run of the failing set sample by sample -- what was inserted, where,
  from how many independent recordings (n_eff), against what kind of reference -- and write a listening spec for the
  cases a person or an audio model has to hear (machine references, unexplained inserted content).
- ``calibrate``: a proxy set may stand in for the problem only if it reproduces the problem's known contrasts (e.g.
  the regressed model vs the baseline, and the component swap that isolates the cause) in the same direction with a
  paired, recording-clustered confidence interval that excludes zero.
- ``effect``: per-run values and differences with recording-clustered intervals; below ``MIN_CLUSTERS`` independent
  recordings a difference is "descriptive_only", an interval through zero is "inconclusive".
- ``check``: a training task names an evidence record (``evidence: {record: ...}``) whose profile, listening answers,
  calibrations and effects pass, or states a waiver (``evidence: {waiver: reason}``) that is recorded with the run.

Inputs are AmphionEval run directories (``samples.jsonl`` + ``predictions.jsonl``). Token errors use the CJK-character
/ word split of the reference and the prediction (lowercase, punctuation dropped), which is enough for the gates; the
official scores stay with AmphionEval.
"""

from __future__ import annotations

import difflib
import gzip
import json
import random
import re
import unicodedata
from pathlib import Path

import yaml

MIN_CLUSTERS = 30
CATALOG = "/workspace/data/registry/catalog"
RESAMPLES = 2000
# Only a person's transcript of the audio counts as ground truth; anything else (model output, machine text read by a
# person, TTS scripts, unknown) has to be heard before a regression on it is attributed.
HUMAN_REFERENCES = {"human"}
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")


def tokens(text):
    out, word = [], ""
    for ch in unicodedata.normalize("NFKC", text or "").lower():
        if _CJK.match(ch):
            if word:
                out.append(word)
                word = ""
            out.append(ch)
        elif ch.isalnum() or ch == "'":
            word += ch
        elif word:
            out.append(word)
            word = ""
    return out + ([word] if word else [])


def align(ref, hyp):
    """(edit count, inserted token spans of hyp) for token lists."""
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    errors, spans = 0, []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        errors += max(i2 - i1, j2 - j1)
        if j2 - j1 > i2 - i1:
            spans.append(hyp[j1:j2])
    return errors, spans


def _get(record, dotted):
    value = record
    for key in dotted.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    return value


def cluster_of(sample, key=None):
    record = sample.get("record") or {}
    if key:
        value = _get(record, key)
        return str(value) if value is not None else None
    for name in ("source_recording", "recording", "recording_id", "session"):
        for part in ("metadata", "labels"):
            value = (record.get(part) or {}).get(name)
            if value:
                return str(value)
    for slot in record.get("audio_slots") or []:
        if slot.get("name") == "mixture" or slot.get("purpose") == "mixture":
            return "{dataset_id}/{split}/{cut_id}".format(**{k: slot["ref"].get(k, "") for k in ("dataset_id", "split", "cut_id")})
    return sample.get("id")


def load_run(run_dir, select=None, cluster_key=None):
    """{sample id: row} of an AmphionEval run; select keeps samples whose source or id contains the substring."""
    run = Path(run_dir)
    preds = {}
    for line in (run / "predictions.jsonl").open():
        p = json.loads(line)
        preds[p["id"]] = p.get("prediction") or ""
    rows = {}
    for line in (run / "samples.jsonl").open():
        s = json.loads(line)
        if s["id"] not in preds or (select and select not in s["id"] and select not in (s.get("source") or "")):
            continue
        labels = (s.get("record") or {}).get("labels") or {}
        ref, hyp = tokens(s.get("reference")), tokens(preds[s["id"]])
        errors, spans = align(ref, hyp)
        rows[s["id"]] = {
            "id": s["id"], "source": s.get("source"), "cluster": cluster_of(s, cluster_key),
            "reference": s.get("reference") or "", "prediction": preds[s["id"]],
            "reference_kind": labels.get("reference_kind", "unknown"),
            "errors": errors, "units": len(ref), "inserted": sum(map(len, spans)),
            "inserted_text": ["".join(x) if all(_CJK.match(t) for t in x) else " ".join(x) for x in spans],
            "nonempty": int(bool(hyp)), "audio": _audio_refs(s),
        }
    return rows


def _audio_refs(sample):
    return {slot.get("name"): slot.get("ref") for slot in (sample.get("record") or {}).get("audio_slots") or []}


def n_eff(rows):
    """Independent recordings: distinct clusters, but no more than distinct non-empty references (variants of one
    recording share its reference even when their audio cuts differ)."""
    clusters = {r["cluster"] for r in rows}
    refs = {r["reference"].strip() for r in rows if r["reference"].strip()}
    return min(len(clusters), len(refs)) if refs else len(clusters)


def unit_key(rows):
    """Resampling unit: the recording cluster, or the reference text when that is coarser (variants of one
    recording under different audio cuts share their reference)."""
    clusters = {r["cluster"] for r in rows}
    refs = {r["reference"].strip() for r in rows if r["reference"].strip()}
    return "reference" if refs and len(refs) < len(clusters) else "cluster"


def _clustered(diffs, units=None, seed=0):
    """Point estimate and 95% interval of sum(diff)/sum(units) (or mean diff per sample), resampling clusters."""
    groups = {}
    for cluster, d, u in diffs:
        g = groups.setdefault(cluster, [0.0, 0.0])
        g[0] += d
        g[1] += u
    keys = sorted(groups)
    if not keys:
        return 0.0, (0.0, 0.0)
    value = lambda sample: sum(groups[k][0] for k in sample) / max(sum(groups[k][1] for k in sample), 1e-9)
    rng = random.Random(seed)
    stats = sorted(value([keys[rng.randrange(len(keys))] for _ in keys]) for _ in range(RESAMPLES))
    return value(keys), (stats[int(0.025 * RESAMPLES)], stats[int(0.975 * RESAMPLES) - 1])


METRICS = {
    # metric: (per-sample numerator, per-sample denominator)
    "error_rate": (lambda r: r["errors"], lambda r: r["units"]),
    "inserted_rate": (lambda r: r["inserted"], lambda r: r["units"]),
    "inserted": (lambda r: r["inserted"], lambda r: 1),
    "nonempty": (lambda r: r["nonempty"], lambda r: 1),
    "value": (lambda r: r["value"], lambda r: 1),  # per-item scores (load_scores)
}


def load_scores(path):
    """{id: row} from per-item scores of an analysis (JSONL {"id", "value"[, "cluster", "source"]}), so white-box or
    custom measurements go through the same paired, cluster-resampled effect and calibration as eval runs (metric
    "value"). Items without a cluster are independent."""
    rows = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        cluster = str(r.get("cluster", r["id"]))
        rows[r["id"]] = {"id": r["id"], "cluster": cluster, "reference": cluster, "value": float(r["value"]),
                         "source": r.get("source", ""), "reference_kind": "human"}
    return rows


def compare(base, cand, metric):
    """Paired, recording-clustered difference cand - base over the samples both runs scored."""
    num, den = METRICS[metric]
    ids = sorted(set(base) & set(cand))
    key = unit_key([base[i] for i in ids])
    diffs = [(base[i][key], num(cand[i]) - num(base[i]), den(base[i])) for i in ids]
    value, interval = _clustered(diffs)
    return {"samples": len(ids), "n_eff": n_eff([base[i] for i in ids]), "difference": value, "interval": list(interval)}


def profile(base, cand, top=20):
    ids = sorted(set(base) & set(cand))
    rows = [base[i] for i in ids]
    kinds = sorted({r["reference_kind"] for r in rows})
    cases = sorted(
        ({"id": i, "cluster": base[i]["cluster"], "reference": base[i]["reference"],
          "base": base[i]["prediction"], "cand": cand[i]["prediction"],
          "delta_errors": cand[i]["errors"] - base[i]["errors"],
          "inserted_by_cand": [t for t in cand[i]["inserted_text"] if t not in base[i]["inserted_text"]],
          "audio": cand[i]["audio"]} for i in ids),
        key=lambda c: -c["delta_errors"],
    )
    worse = [c for c in cases if c["delta_errors"] > 0]
    reasons = []
    if any(k not in HUMAN_REFERENCES for k in kinds):
        reasons.append(f"reference is not a person's transcript ({', '.join(kinds)}): a person or an audio model must "
                       "confirm what was said")
    if any(c["inserted_by_cand"] for c in worse):
        reasons.append("the regressed run inserts content the reference does not have: listen to where it comes from")
    return {
        "kind": "profile", "samples": len(ids), "clusters": len({r["cluster"] for r in rows}),
        "distinct_references": len({r["reference"].strip() for r in rows}), "n_eff": n_eff(rows),
        "reference_kinds": kinds, "worse": len(worse), "better": sum(c["delta_errors"] < 0 for c in cases),
        "needs_listening": reasons, "cases": worse[:top],
    }


def _resolve_audio(ref, roots):
    """Local file of an audio-data-contract audio ref through the dataset's audio index and roots.json."""
    if not ref:
        return None
    dataset = str(ref.get("dataset_id"))
    candidates = [Path(r) for r in roots.values() if Path(r).name == dataset]
    candidates += [Path(r) / "datasets" / dataset for r in roots.values()]
    for base in candidates:
        index = base / "versions" / str(ref.get("version")) / "audio-index.jsonl.gz"
        if not index.is_file():
            continue
        with gzip.open(index, "rt") as f:
            for line in f:
                item = json.loads(line)
                if item.get("cut_id") == ref.get("cut_id"):
                    return str(Path(roots.get(item.get("root_alias"), base)) / item["relative_path"])
    return None


def listening_spec(prof, roots_file=None, title="Regression listening"):
    """amphion-data review spec for the profiled cases (the person or audio model answers what the audio holds)."""
    roots = {}
    if roots_file and Path(roots_file).is_file():
        roots = {k: v if isinstance(v, str) else v.get("path", "") for k, v in json.loads(Path(roots_file).read_text()).items()}
    items, unresolved = [], []
    for c in prof["cases"]:
        players = []
        for name, ref in (c["audio"] or {}).items():
            path = _resolve_audio(ref, roots)
            if path:
                players.append({"label": name, "audio": {"path": path}})
            else:
                unresolved.append(f"{c['id']}:{name}")
        if not players:
            continue
        context = f"参考：{c['reference']}\n基线：{c['base']}\n回退：{c['cand']}\n回退多出：{' / '.join(c['inserted_by_cand']) or '无'}"
        items.append({"id": re.sub(r"[^\w.-]+", "-", c["id"]), "title": c["id"], "context": context, "players": players,
                      "question": "回退输出里多出来的内容，录音里是谁说的、是什么声音？"})
    spec = {"id": re.sub(r"[^\w-]+", "-", title.lower()), "title": title,
            "intro": prof["needs_listening"] or ["回退样本听审"],
            "choices": ["目标说的", "别人当面说的", "外放/合成/剪入的声音", "录音里没有", "听不出"],
            "note_hint": "多出的内容来自哪里、声音特点", "items": items}
    return spec, unresolved


def effect(runs, metric, base_name):
    """Per-run values and differences vs base_name, each with a recording-clustered interval and a verdict."""
    num, den = METRICS[metric]
    out = {"kind": "effect", "metric": metric, "base": base_name, "runs": {}, "differences": {},
           "provenance_check": PROVENANCE_CHECK}
    out["sources"], out["synthetic_sources"] = synthetic_sources({r["source"] for rows in runs.values() for r in rows.values()})
    for name, rows in runs.items():
        key = unit_key(list(rows.values()))
        value, interval = _clustered([(r[key], num(r), den(r)) for r in rows.values()])
        out["runs"][name] = {"value": value, "interval": list(interval), "n_eff": n_eff(list(rows.values()))}
    for name, rows in runs.items():
        if name == base_name:
            continue
        d = compare(runs[base_name], rows, metric)
        low, high = d["interval"]
        d["verdict"] = ("descriptive_only" if d["n_eff"] < MIN_CLUSTERS
                        else "inconclusive" if low <= 0 <= high else "supported")
        out["differences"][name] = d
    return out


NO_SOURCE = "(no source)"
# Written into effect outputs since every row's source is judged (#401); earlier files dropped rows without a readable
# source from the check, so the launch check asks for this version (data_streams.PROVENANCE_CHECK).
PROVENANCE_CHECK = 2


def synthetic_sources(sources):
    """(dataset@version:split list, the synthetic ones) of AmphionEval sources 'dataset@version:split/task/lang'; the
    second is None when audio-data-contract cannot tell (no provenance_of, or no catalog).

    Each split is judged by its own provenance (split-level fields override the version's), so the real split of a
    version that also has simulated or TTS splits is not refused, and a simulated split is not cleared by real ones.
    A split the catalog does not know reads as not real. A source without a split is judged by its version. A row
    without a source, or a source without dataset@version, has no provenance to read and reads as not real too: dropping
    it would let its samples count toward a gain on "real" data."""
    keys = sorted({str(s).split("/", 1)[0] if s else NO_SOURCE for s in sources})
    try:
        import audio_data_contract as adc

        catalog = adc.load_catalog(Path(CATALOG))

        def real(key):
            dataset_version, _, split = key.partition(":")
            if "@" not in dataset_version:
                return False
            try:
                provenance = adc.provenance_of(catalog, *dataset_version.split("@", 1), split=split or None)
            except ValueError:  # unknown version or split
                return False
            return not set(provenance.audio_construction) - {"real_recording", "real_conversation"}

        bad = [k for k in keys if not real(k)]
    except (ImportError, AttributeError, OSError, KeyError, ValueError):
        return keys, None
    return keys, bad


def calibrate(contrasts, metric):
    """contrasts: [(name, base rows, cand rows, "increase"|"decrease")]; passes only if every contrast reproduces."""
    out = {"kind": "calibration", "metric": metric, "contrasts": {}, "pass": True}
    for name, base, cand, expect in contrasts:
        d = compare(base, cand, metric)
        low, high = d["interval"]
        ok = d["n_eff"] >= MIN_CLUSTERS and (low > 0 if expect == "increase" else high < 0)
        d.update(expect=expect, reproduced=ok)
        out["contrasts"][name] = d
        out["pass"] = out["pass"] and ok
    return out


def _listening_problems(prof, profile_path, answers, base):
    """Every item of the profile's listening spec (listening-spec.json next to profile.json) needs an answer (an
    amphion-data review answers.json, or {item id: {"choice": ...}} from an audio model) with a choice."""
    need = "the profile needs listening (" + "; ".join(prof["needs_listening"]) + ")"
    spec_path = profile_path.parent / "listening-spec.json"
    if not spec_path.is_file():
        return [need + ": no listening spec with audio was written (profile --roots); listening cannot be checked"]
    items = {i["id"] for i in json.loads(spec_path.read_text()).get("items", [])}
    answered = {}
    for item in answers:
        p = Path(item) if Path(item).is_absolute() else base / item
        if not p.is_file():
            return [f"{need}: listening answers {p} do not exist"]
        data = json.loads(p.read_text())
        data = data.get("answers", data) if isinstance(data, dict) else {}
        answered.update({k: v for k, v in data.items() if isinstance(v, dict) and str(v.get("choice") or "").strip()})
    missing = sorted(items - set(answered))
    if not items or missing:
        return [f"{need}: {len(missing)} of {len(items)} listening items have no answer"
                + (f" (e.g. {', '.join(missing[:3])})" if missing else "")]
    return []


def check_record(path):
    """Problems of an evidence record (YAML) that block a training launch; empty when it passes.

    hypothesis: what the round tests;  profile: profile.json of the failing set;
    listening: [answers files] -- required when the profile says it needs listening;
    calibrations: [calibration.json] (the proxies the round is judged on);  effects: [effect.json] (the claim).
    """
    path = Path(path)
    if not path.is_file():
        return [f"evidence record {path} does not exist"]
    record = yaml.safe_load(path.read_text()) or {}
    base = path.parent
    problems = []
    if not str(record.get("hypothesis") or "").strip():
        problems.append("hypothesis is empty")

    def load(item, kind):
        p = Path(item) if Path(item).is_absolute() else base / item
        if not p.is_file():
            problems.append(f"{kind} {p} does not exist")
            return None
        data = json.loads(p.read_text())
        if data.get("kind") != kind:
            problems.append(f"{p} is not a {kind} output of open-audio-llm evidence")
            return None
        return data

    prof = load(record["profile"], "profile") if record.get("profile") else None
    if prof is None and not record.get("profile"):
        problems.append("profile is missing: profile the failing set against its baseline first")
    if prof and prof.get("needs_listening"):
        problems += _listening_problems(prof, Path(record["profile"]) if Path(record["profile"]).is_absolute()
                                        else base / record["profile"], record.get("listening") or [], base)
    calibrations = [load(x, "calibration") for x in record.get("calibrations") or []]
    effects = [load(x, "effect") for x in record.get("effects") or []]
    if not calibrations and not effects:
        problems.append("no calibration or effect output: the round would be judged on unchecked data")
    for c in filter(None, calibrations):
        if not c.get("pass"):
            failed = [k for k, v in c["contrasts"].items() if not v.get("reproduced")]
            problems.append(f"proxy calibration failed ({', '.join(failed)}): the set does not reproduce the problem")
    for e in filter(None, effects):
        if not any(d.get("verdict") == "supported" for d in e.get("differences", {}).values()):
            verdicts = {k: d.get("verdict") for k, d in e.get("differences", {}).items()}
            problems.append(f"effect claim not supported: {verdicts}")
    return problems


def launch_problems(config):
    """Problems of a training task's ``evidence`` setting (run_config.load_config); empty when it may launch."""
    if config["task"].get("kind") != "train":
        return []
    evidence = config.get("evidence")
    if not isinstance(evidence, dict) or not (evidence.get("record") or evidence.get("waiver")):
        return [("training needs evidence: {record: <evidence.yaml>} (open-audio-llm evidence check) or "
                 "{waiver: <why this round needs none>} -- see docs/guides/experiments.md")]
    if evidence.get("record"):
        return check_record(evidence["record"])
    if len(str(evidence["waiver"]).strip()) < 10:
        return ["evidence.waiver must say why the round needs no evidence"]
    return []
