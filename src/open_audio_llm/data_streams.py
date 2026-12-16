"""Training data streams: what produces a loss is declared, its target is checked, and nothing undeclared trains.

From the 2026-12 delivery retrospective (runs/ts-overlap-20261119 task 42): a stage-2 "dialogue CE" stream generated
online inside the trainer spliced unrelated read sentences into "dialogues" labelled as full transcripts, to fix a
benchmark built the same way. It never went through the data preflight (only the CE / replay YAMLs did), nobody heard
its samples, its "gain" did not exist on real conversations, and it taught the model to transcribe other speakers in
target-speaker mode. These checks make that impossible to repeat silently:

- ``data_streams`` in a training config declares every loss-producing stream besides ``data.config``: whether it is
  generated online, how its audio is built and where its text comes from (audio-data-contract's provenance words),
  what its answer is, the generator files (hash-checked) and the audits below. ``launch_problems`` refuses a launch
  when a declaration is incomplete, a generator changed since its audit, a synthetic or machine-text stream has no
  passing listening audit, or a synthetic stream has no evidence of a gain on real data. Like ``evidence``, a stream
  may instead state a waiver (``audit: {waiver: reason}``): it launches without a passing audit, and the reason is
  recorded with the run (effective.yaml). Without one nothing changes.
- ``data_risk_problems`` (run by the launcher right before the trainer starts):
  ``data_risks_accepted`` (for ``data.config``) and a stream's ``risks_accepted`` (for a stream's ``data_config``, e.g.
  a trainer's own CE / replay configs) name, with a reason, every provenance risk of their train sources
  (audio_data_contract ``provenance_of(...).training_risks()``: undeclared, synthetic audio, machine text, ...).
- ``approve`` is called by a trainer when it enables an online stream: it refuses streams the launched config does not
  declare, or whose generator files differ from the declared ones.
- ``expected_answer`` / ``check_answer`` rebuild the answer a generated sample must have from its segments (plain ASR:
  every intelligible kept segment; target-speaker: only the target's, None when absent); a generator raises on a
  mismatch instead of training on it.
- ``render_audit`` / ``check_audit``: a fixed-seed sample of a generator's rendered audio becomes an amphion-data
  review (training answer beside the audio); the answers of a person or an audio model decide the audit.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path
from zipfile import BadZipFile

import yaml

CONSTRUCTIONS = {"real_recording", "real_conversation", "concatenated", "tts", "simulated_mix", "unknown"}
TEXT_SOURCES = {"human", "human_final", "machine", "model_output", "tts_script", "none", "unknown"}
ANSWERS = {"asr_all", "ts_target", "asr_hotwords", "other"}
SYNTHETIC = {"concatenated", "tts", "simulated_mix", "unknown"}
TRUSTED_TEXT = {"human", "human_final", "none"}
# evidence.PROVENANCE_CHECK: real_benefit files from before every row's source was judged (#401) are not trusted.
# Kept here, not imported: the node runs this file as a script.
PROVENANCE_CHECK = 2
# evidence effect metrics whose gain is a drop on any set; "nonempty" (fewer outputs on silence, more on speech) and
# "value" (custom scores) have no fixed direction, so they cannot show a gain.
GAIN_IS_DROP = {"error_rate", "inserted_rate", "inserted"}
UNDECLARED_RISKS = ("undeclared", "unknown_audio", "unknown_text", "unknown_speaker", "not_for_training")
ENV = "OPEN_AUDIO_LLM_DATA_STREAMS"
MIN_HEARD = 59  # 0 of 59 is the smallest audit whose 95% upper bound is below 5%
MAX_BAD = 0.05
# Listening-audit verdicts. The gate counts what teaches a wrong behaviour (other people's words in a target-speaker
# answer, intelligible speech left out or labelled empty, a sentence that is not what was said) and anything nobody
# could decide; isolated word slips in an otherwise verbatim answer (a homophone, a misspelling, one word more or
# less) are natural transcription noise, counted and reported but not gating (user, 2026-12-14). Older answers with
# other wording ("文字有错") count as gating.
AUDIT_MATCH, AUDIT_MINOR = "答案与音频一致", "只有零散字词错"
AUDIT_CHOICES = [AUDIT_MATCH, AUDIT_MINOR, "答案多了不该转的内容", "答案少了该转的内容", "整句对不上 / 翻译或改写",
                 "听不清 / 不该进训练"]
AUDIT_INTRO = [
    "每条是训练时真正喂给模型的样本和答案。请听音频，判断答案对不对。",
    "只有零散字词错：其余逐字正确，只有个别字词不对（同音字、错别字、拼写、多或少一个词）。",
    "答案多了不该转的内容：例如 TS 答案里有别人的话（哪怕一个词）、写了音频里没有的一段。",
    "答案少了该转的内容：漏了一段听得清的话（另一个人的话、目标的整句），或有人说话却标成空（TS 只有别人说话时为空是对的）。",
    "整句对不上 / 翻译或改写：答案和说的不是同一句，或翻译、改写成了别的说法。",
    "听不清 / 不该进训练：判断不了，或音频不适合训练。判断不了的不算通过。",
]


def _audit_rank(choice):
    """0 matching, 1 isolated word slips, 2 anything else (gating, including unknown or older wording)."""
    return {AUDIT_MATCH: 0, AUDIT_MINOR: 1}.get(choice, 2)


def digest(files):
    h = hashlib.sha256()
    for f in sorted(str(x) for x in files):
        h.update(f.encode() + b"\0" + Path(f).read_bytes())
    return h.hexdigest()


def _as_set(value):
    return set(value) if isinstance(value, (list, tuple)) else {value}


def _load(path, kind):
    if isinstance(path, dict):
        path = path.get("path")
    if not path:
        return None, f"no {kind} declared"
    p = Path(path)
    if not p.is_file():
        return None, f"{kind} {p} does not exist"
    data = json.loads(p.read_text())
    if data.get("kind") != kind:
        return None, f"{p} is not a {kind} output"
    return data, None


def _benefit_waivers(config):
    return {stream.get("name"): benefit["waiver"] for stream in config.get("data_streams") or []
            if isinstance(benefit := stream.get("real_benefit"), dict) and "waiver" in benefit}


def is_control_only(record):
    return ("training_scope" in record or bool(record.get("real_benefit_waivers"))
            or bool(_benefit_waivers(record)) or "control_export" in (record.get("recording") or {}))


def scope_status(config):
    if config.get("training_scope") == "control_only":
        return {"training_scope": "control_only", "real_benefit_waivers": _benefit_waivers(config)}
    return {}


def verify_scope(config, status):
    expected = scope_status(config)
    if is_control_only(config) or is_control_only(status):
        if not expected or any(status.get(key) != value for key, value in expected.items()):
            raise ValueError("control_only training scope or real_benefit waivers differ between effective.yaml and status.json")


def stream_problems(stream, *, control_only=False):
    name = stream.get("name") or "<unnamed>"
    problems = []
    for key in ("name", "online", "construction", "text_source", "answer"):
        if key not in stream:
            problems.append(f"data stream {name}: {key} is required")
    if problems:
        return problems
    construction, text = _as_set(stream["construction"]), stream["text_source"]
    if not construction <= CONSTRUCTIONS:
        problems.append(f"data stream {name}: construction must be in {sorted(CONSTRUCTIONS)}")
    if text not in TEXT_SOURCES:
        problems.append(f"data stream {name}: text_source must be in {sorted(TEXT_SOURCES)}")
    if stream["answer"] not in ANSWERS:
        problems.append(f"data stream {name}: answer must be in {sorted(ANSWERS)}")
    sha = None
    if stream["online"]:
        files = (stream.get("generator") or {}).get("files") or []
        if not files or not all(Path(f).is_file() for f in files):
            problems.append(f"data stream {name}: an online stream names its generator files")
        else:
            sha = digest(files)
            if (stream.get("generator") or {}).get("sha256") != sha:
                problems.append(f"data stream {name}: generator files changed since declared (sha256 {sha[:12]})")
    waiver = stream["audit"].get("waiver") if isinstance(stream.get("audit"), dict) else None
    if waiver is not None:
        if set(stream["audit"]) != {"waiver"} or len(str(waiver).strip()) < 10:
            problems.append(f"data stream {name}: audit.waiver must say, on its own, why the stream launches without "
                            "a passing listening audit")
    elif stream["online"] or construction & SYNTHETIC or text not in TRUSTED_TEXT:
        audit, problem = _load(stream.get("audit"), "stream-audit")
        if problem:
            problems.append(f"data stream {name}: needs a listening audit of its rendered samples ({problem})")
        elif not audit.get("pass"):
            problems.append(f"data stream {name}: listening audit failed ({audit.get('summary')})")
        elif not audit.get("page"):
            problems.append(f"data stream {name}: listening audit has no render identity; render and check a new batch")
        elif sha and audit.get("generator_sha256") != sha:
            problems.append(f"data stream {name}: the audit heard another version of the generator")
    carried = _carried(stream)
    if isinstance(carried, str):
        problems.append(f"data stream {name}: {carried}")
    synthetic = construction & {"concatenated", "tts", "simulated_mix"}
    benefit = stream.get("real_benefit")
    if isinstance(benefit, dict) and "waiver" in benefit:
        reason = benefit["waiver"]
        if not control_only:
            problems.append(f"data stream {name}: real_benefit.waiver requires training_scope: control_only")
        if not synthetic or "carried_from" in stream or "derived_from" in stream:
            problems.append(f"data stream {name}: real_benefit.waiver is only for new synthetic streams")
        if set(benefit) != {"waiver"} or not isinstance(reason, str) or len(reason.strip()) < 10:
            problems.append(f"data stream {name}: real_benefit.waiver must be the only key and give at least 10 characters of reason")
    elif synthetic and carried is not True:
        effect, problem = _load(benefit, "effect")
        if problem:
            problems.append(f"data stream {name}: a synthetic stream needs evidence of a gain on real data "
                            f"(open-audio-llm evidence effect on a non-synthetic set; {problem})")
        elif effect.get("metric") not in GAIN_IS_DROP:
            problems.append(f"data stream {name}: the real-data evidence must use a metric whose better direction is "
                            f"fixed ({', '.join(sorted(GAIN_IS_DROP))}), not {effect.get('metric')}")
        elif not any(d.get("verdict") == "supported" and d.get("difference", 0) < 0
                     for d in effect.get("differences", {}).values()):
            # "supported" only says the interval excludes zero; a supported regression is not a gain
            problems.append(f"data stream {name}: its real-data effect is not a supported gain")
        elif not effect.get("sources"):
            problems.append(f"data stream {name}: the real-data evidence names no evaluation sets")
        elif effect.get("synthetic_sources") is None:
            problems.append(f"data stream {name}: the real-data evidence has no provenance check of its sets")
        elif effect.get("provenance_check") != PROVENANCE_CHECK:
            # its synthetic_sources may miss rows without a readable source (#401): regenerate, do not trust it
            problems.append(f"data stream {name}: the real-data evidence predates the per-row provenance check; "
                            f"regenerate it with open-audio-llm evidence effect")
        elif effect["synthetic_sources"]:
            problems.append(f"data stream {name}: the real-data evidence is on synthetic sets "
                            f"({', '.join(effect['synthetic_sources'][:3])})")
    return problems


def _risk_problems(data_config, accepted, what, *, cache_steps=()):
    try:
        risks = catalog_risks(data_config, cache_steps=cache_steps)
    except (ImportError, RuntimeError, OSError, KeyError, ValueError) as exc:
        return [f"{what}: cannot load data inputs ({exc})"]
    accepted = accepted or {}
    return [f"{what}: data risk {risk} ({len(src)} sources, e.g. {', '.join(src[:3])}) is not accepted with a reason"
            for risk, src in sorted(risks.items()) if len(str(accepted.get(risk) or "").strip()) < 10]


def manifest_files(section, sources):
    files = sources.get("manifests") if isinstance(sources, dict) else None
    if not isinstance(files, list) or not files or not all(isinstance(name, str) and name.strip() for name in files):
        raise ValueError(f"{section}.manifests must be a non-empty list of paths")
    return files


def _training_sources(config):
    for source in config.get("train", []):
        yield "train", source
        meeting = source.get("online_meeting")
        if meeting:
            yield "online_meeting.material", meeting["material"]
            for noise in meeting.get("noise_sources", []):
                yield "online_meeting.noise_sources", noise
            if meeting.get("dry_prob", 0) < 1:
                for room in meeting.get("rir_sources", []):
                    yield "online_meeting.rir_sources", room
    for role in ("noise_sources", "rir_sources", "nonspeech_sources", "floor_sources", "interference_sources"):
        for source in config.get(role, []):
            yield role, source


def catalog_risks(data_config, *, cache_steps=()):
    """Training risks by source, treating raw manifests as having no declared provenance."""
    path = Path(data_config).resolve()
    try:
        config = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Expected a data configuration mapping in {path}")
    if isinstance(config.get("train"), dict):
        if "catalog" in config or cache_steps:
            raise ValueError("Catalog and catalog_cache require a list of catalog training sources")
        for section in ("train", "validation"):
            if section in config:
                for name in manifest_files(section, config[section]):
                    manifest = path.parent / Path(name).expanduser()
                    if not manifest.is_file():
                        raise ValueError(f"Missing {section} manifest: {manifest}")
        return {risk: config["train"]["manifests"] for risk in UNDECLARED_RISKS}

    import audio_data_contract as adc

    if not hasattr(adc, "provenance_of"):
        raise RuntimeError("audio-data-contract has no provenance_of (needs amphionspace/audio-data-contract#462)")
    roots = adc.load_roots(path.parent / config["roots"]) if config.get("roots") else None
    catalog = adc.load_catalog(path.parent / config["catalog"])
    if cache_steps:
        from .data.catalog_inputs import manifest_paths, replay_quotas

        if roots is None or not config.get("metadata_cache"):
            raise ValueError(f"Set roots and metadata_cache in {path}")
        if config.get("replay") is not None and any(step.get("arguments", {}).get("--preflight-report") for step in cache_steps):
            replay_quotas(config["replay"], config["train"], drop_last=config.get("batching", {}).get("drop_last", False))
        for source in config["train"] + config.get("validation", []):
            for manifest in manifest_paths(catalog, roots, source):
                manifest.stat()
    risks = {}
    for role, item in _training_sources(config):
        key = f"{item['dataset_id']}@{item['version']}"
        if role != "train":
            key = f"{role}: {key}"
        for risk in adc.provenance_of(catalog, item["dataset_id"], item["version"], split=item.get("split")).training_risks():
            risks.setdefault(risk, []).append(key)
    return risks


def _carried(stream, *, ancestors=frozenset()):
    """Match a completed training's stream, or an exact offline input in a pre-declaration record."""
    source = stream.get("carried_from")
    source = source.get("path") if isinstance(source, dict) else source  # {path: ...} is resolved to a string
    if not source:
        return None
    p = Path(source)
    if p.resolve() in ancestors:
        return f"carried_from {p} creates a circular reference"
    if not p.is_file():
        return f"carried_from {p} does not exist"
    status_file = p.parent / "status.json"
    status = json.loads(status_file.read_text()) if status_file.is_file() else {}
    if status.get("execution") != "completed":
        return f"carried_from {p} is not a completed execution record"
    from .run_config import load_effective_config

    try:
        previous = load_effective_config(p.parent, allow_parameters_only=True)
    except (OSError, ValueError) as exc:
        return f"carried_from {p}: {exc}"
    if p.name != "effective.yaml" or previous.get("task", {}).get("kind", "train") != "train":
        return f"carried_from {p} is not a training configuration"
    if is_control_only(previous) or is_control_only(status):
        return f"carried_from {p} cannot use a control_only training record"
    base = stream.get("derived_from")  # an earlier data config this one changes only by taking noise away
    data = base or stream.get("data_config")
    generator = (stream.get("generator") or {}).get("sha256")
    if previous.get("data_streams"):
        matches = next((old for old in previous["data_streams"] if
            all(old.get(key) == stream.get(key) for key in ("name", "online", "answer", "text_source"))
            and _as_set(old.get("construction")) == _as_set(stream.get("construction"))
            and old.get("data_config") == data
            and (old.get("generator") or {}).get("sha256") == generator
        ), None)
        if matches and matches.get("carried_from"):
            upstream = _carried(matches, ancestors=ancestors | {p.resolve()})
            if isinstance(upstream, str):
                return upstream
    else:
        matches = not stream.get("online") and data and (
            data == (previous.get("data") or {}).get("config") or data in _trainer_data_paths(previous)
        )
    if not matches or not (data or generator):
        return f"carried_from {p} does not match this stream's data config and generator"
    if base and not ancestors:
        return _derived_problem(base, stream.get("data_config")) or True
    return True


def _derived_problem(old_path, new_path):
    """A derived data config may only take things away: trim interference pools, drop noise or non-speech sources or exclude more of their files,
    exclude more datasets from noise, or let a training source sample fewer of the records it sampled before (a longer exclude list, a shorter
    include list, or a registered derivative version whose kept records are the old ones unchanged). Anything else
    (other data, weights, other augmentation, added or replaced noise, new labels) makes it a new stream."""
    try:
        return _removal_problem(Path(old_path), Path(new_path))
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, EOFError, ImportError, zlib.error,
            BadZipFile, yaml.YAMLError) as exc:
        return f"cannot compare {new_path} with {old_path} ({type(exc).__name__}: {exc})"


def _one_to_one(fits):
    """Whether each new entry can take its own old entry (fits[j]: the old entries new entry j may replace)."""
    owner = {}

    def take(j, seen):
        for i in fits[j]:
            if i not in seen:
                seen.add(i)
                if i not in owner or take(owner[i], seen):
                    owner[i] = j
                    return True
        return False

    return all(take(j, set()) for j in range(len(fits)))


def _fewer_media(a, b, key):
    """Source entry b is a excluding more of its files: equal apart from a longer exclude_media list."""
    rest = lambda e: key({k: v for k, v in e.items() if k != "exclude_media"})
    if rest(a) != rest(b) or not b.get("exclude_media"):
        return False
    # Read as the trainer reads them (paths already resolved where read_data_config resolves them).
    listed = lambda e: set(Path(e["exclude_media"]).read_text().split()) if e.get("exclude_media") else set()
    return listed(a) <= listed(b)


def _fewer_interferers(old, new, config, key):
    from types import SimpleNamespace

    import audio_data_contract as adc

    from .data.interference_pool import pool_subset

    if not isinstance(old, list) or not isinstance(new, list) or len(new) != len(old):
        return False
    resolver = None

    def ranked(sources):
        """The trainer uses the first matching lookalike table for each language."""
        ranks = {}
        for source in sources:
            rank = None
            if source.get("lookalike_table"):
                language = source["language"]
                rank = ranks[language] = ranks.get(language, 0) + 1
            yield rank, source

    def fits(before, after):
        nonlocal resolver
        if key(before) == key(after):
            return True
        settings = lambda source: key({field: value for field, value in source.items()
                                       if field not in ("dataset_id", "version", "split")})
        if settings(before) != settings(after):
            return False
        if resolver is None:
            resolver = SimpleNamespace(catalog=adc.load_catalog(config["catalog"]), roots=adc.load_roots(config["roots"]))
        return pool_subset(resolver, before, after)

    original = list(ranked(old))
    return _one_to_one([[index for index, (rank, before) in enumerate(original)
                         if rank == position and fits(before, after)] for position, after in ranked(new)])


# Derivation verdicts a subset version may add to its records; the trainer does not read them.
DERIVATION_ANNOTATIONS = {"verbatim"}
_FEWER = ("version", "exclude_records", "include_records")


def _removal_problem(old_path, new_path):
    from .run_config import resolve_data_paths

    old, new = (yaml.safe_load(p.read_text()) for p in (old_path, new_path))
    for config, path in ((old, old_path), (new, new_path)):
        if not isinstance(config, dict):
            raise ValueError(f"{path} is not a data configuration mapping")
        # As the trainer reads it (read_data_config): relative to the real file; equal strings below are the same files.
        resolve_data_paths(config, path.expanduser().resolve().parent)
    key = lambda x: json.dumps(x, sort_keys=True)
    for role in ("noise_sources", "nonspeech_sources"):
        # Matched one to one, not as sets: a repeated entry weighs that source more.
        before, after = list(old.get(role) or []), list(new.get(role) or [])
        fits = [[i for i, e in enumerate(before) if key(e) == key(entry) or _fewer_media(e, entry, key)] for entry in after]
        if not _one_to_one(fits):
            return f"{new_path} adds {role} to {old_path}"
        if role == "nonspeech_sources" and old.get(role) and not after:
            # Without non-speech sources the trainer draws empty-target audio from the noise sources instead.
            return f"{new_path} drops every nonspeech source of {old_path}"
    old_aug, new_aug = dict(old.get("augmentation") or {}), dict(new.get("augmentation") or {})
    excluded_old = set(old_aug.pop("noise_exclude_datasets", []) or [])
    if not excluded_old <= set(new_aug.pop("noise_exclude_datasets", []) or []):
        return f"{new_path} un-excludes datasets from noise"
    differs = f"{new_path} differs from {old_path} beyond removing noise or records"
    checked = ("noise_sources", "nonspeech_sources", "interference_sources", "augmentation", "train")
    rest = lambda c, a: {k: v for k, v in c.items() if k not in checked} | {"aug": a}
    if key(rest(old, old_aug)) != key(rest(new, new_aug)):
        return differs
    before, after = old.get("interference_sources", []), new.get("interference_sources", [])
    if key(before) != key(after) and not _fewer_interferers(before, after, new, key):
        return f"{new_path} adds or changes interference_sources beyond a registered subset of {old_path}"
    old_train, new_train = old.get("train"), new.get("train")
    if not isinstance(old_train, list) or not isinstance(new_train, list):
        return None if key(old_train) == key(new_train) else differs
    if len(old_train) != len(new_train):
        return differs
    manifests = {}
    for a, b in zip(old_train, new_train):
        if key(a) == key(b) and not (a.get("exclude_records") or a.get("include_records")):
            continue
        if key({k: v for k, v in a.items() if k not in _FEWER}) != key({k: v for k, v in b.items() if k not in _FEWER}):
            return differs
        problem = _fewer_records(a, b, old_path, new_path, new, manifests)
        if problem:
            return problem
    return None


def _record_ids(source, field):
    value = source.get(field)
    return None if value is None else set(Path(value).read_text().split())


def _fewer_records(old, new, old_path, new_path, config, manifests):
    """None when every record the new training source can sample was sampled, unchanged, by the old one."""
    name = f"{new['dataset_id']}@{new['version']}:{new['split']}"
    excluded_old, excluded = (_record_ids(s, "exclude_records") or set() for s in (old, new))
    included_old, included = (_record_ids(s, "include_records") for s in (old, new))
    if json.dumps(old["version"]) == json.dumps(new["version"]):
        if excluded_old <= excluded and (included_old is None or (included is not None and included <= included_old)):
            if excluded_old == excluded and included_old == included:
                return None
            if new.get("max_samples") is not None or new.get("samples") is not None:
                # Truncated sources take the first records left: dropping one lets a later one in.
                return f"{new_path}: {name} truncates to a sample count, so fewer records cannot be shown"
            return None
        return f"{new_path}: {name} samples records that {old_path} excluded"
    if new.get("max_samples") is not None or new.get("samples") is not None:
        return f"{new_path}: {name} truncates to a sample count, so fewer records cannot be shown"
    import audio_data_contract as adc

    catalog = adc.load_catalog(config["catalog"])
    roots = adc.load_roots(config["roots"]) if config.get("roots") else None
    old_spec, new_spec = (catalog.get(s["dataset_id"], s["version"]) for s in (old, new))
    if new_spec.derived_from != old_spec.key:
        return f"{new_path}: {name} is not registered as derived from {old_spec.key}"
    split = new["split"]
    if tuple(old_spec.languages) != tuple(new_spec.languages):  # default language, hotword distractor pools
        return f"{new_path}: {name} changes the languages of {old_spec.key}"
    if adc.source_key_specs(old_spec, split) or adc.source_key_specs(new_spec, split) or config.get("think"):
        # Holdout keys and the think table look records up by ID, which a new version changes.
        return f"{new_path}: {name} cannot switch versions under holdout source keys or a think table"
    kept_old, kept = (_kept_records(catalog, roots, spec, s, ex, inc, manifests)
                      for spec, s, ex, inc in ((old_spec, old, excluded_old, included_old), (new_spec, new, excluded, included)))
    for supervision_id, (custom, recording, supervision) in kept.items():
        before = kept_old.get(supervision_id)
        if before is None:
            return f"{new_path}: {name} samples {supervision_id}, which {old_path} did not"
        old_custom, old_recording, old_supervision = before
        if any(k.startswith("enrollment_") for k in custom):
            # Enrollment references default to the record's own version.
            return f"{new_path}: {name} has enrollment audio ({supervision_id}), which cannot switch versions"
        if (recording != old_recording or supervision != old_supervision
                or {k: v for k, v in custom.items() if k in old_custom or k not in DERIVATION_ANNOTATIONS} != old_custom):
            return f"{new_path}: {name} changes record {supervision_id} of {old_spec.key}"
    return None


def _kept_records(catalog, roots, spec, source, excluded, included, manifests):
    """{supervision id: (custom digests without the clean verdict, recording digest, supervision digest)} of a
    recordings + supervisions source after its record filters."""
    import gzip

    import audio_data_contract as adc

    split = source["split"]
    digest_of = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).digest()
    if (spec.key, split) not in manifests:
        roles = spec.splits[split].artifacts
        if set(roles) - {"recordings", "supervisions", "preparation_state"} or not roles.get("supervisions"):
            # Any other artifact (cuts, records, Lance samples or index) is what the trainer would read instead.
            raise ValueError(f"{spec.key}:{split} is not a recordings + supervisions source")
        lines = lambda path: (gzip.open(path, "rt") if str(path).endswith(".gz") else open(path))
        recordings = {}
        for path in adc.resolve_split(catalog, spec.dataset_id, spec.version, split, "recordings", roots):
            with lines(path) as rows:
                for line in rows:
                    recording = json.loads(line)
                    if recording["id"] in recordings:
                        raise ValueError(f"{spec.key}: recording {recording['id']} is listed twice")
                    recordings[recording["id"]] = digest_of(recording)
        kept = {}
        for path in adc.resolve_split(catalog, spec.dataset_id, spec.version, split, "supervisions", roots):
            with lines(path) as rows:
                for line in rows:
                    supervision = json.loads(line)
                    if supervision["id"] in kept:
                        raise ValueError(f"{spec.key}: supervision {supervision['id']} is listed twice")
                    custom = dict(supervision.pop("custom", None) or {})
                    clean = custom.pop("clean", None) or {}
                    kept[supervision["id"]] = (clean.get("pass") is True, {k: digest_of(v) for k, v in custom.items()},
                                               recordings[supervision["recording_id"]], digest_of(supervision))
        manifests[(spec.key, split)] = kept
    prefix = f"{spec.key}:{split}:"
    return {sid: row[1:] for sid, row in manifests[(spec.key, split)].items()
            if prefix + sid not in excluded and (included is None or prefix + sid in included)
            and (row[0] or not source.get("require_clean_pass"))}


def _data_config_paths(value):
    """String values that are YAML data configs (a mapping with a "train" list): what a trainer will read."""
    if isinstance(value, dict):
        for v in value.values():
            yield from _data_config_paths(v)
    elif isinstance(value, list):
        for v in value:
            yield from _data_config_paths(v)
    elif isinstance(value, str) and value.endswith((".yaml", ".yml")) and Path(value).is_file():
        try:
            data = yaml.safe_load(Path(value).read_text())
        except yaml.YAMLError:
            return
        if isinstance(data, dict) and isinstance(data.get("train"), (list, dict)):  # catalog or manifest config
            yield value


def _trainer_data_paths(config):
    task = config.get("task", {})
    return _data_config_paths([config.get("parameters"), task.get("arguments"),
                               task.get("repeated_arguments"), task.get("positional")])


def launch_problems(config):
    """Problems of a training task's data streams and data risks (run_config.load_config); empty when it may launch."""
    if config["task"].get("kind") != "train":
        return []
    problems = []
    control_only = config.get("training_scope") == "control_only"
    if "training_scope" in config and not control_only:
        problems.append("training_scope must be control_only or omitted")
    names = set()
    for stream in config.get("data_streams") or []:
        problems += stream_problems(stream, control_only=control_only)
        if stream.get("name") in names:
            problems.append(f"data stream {stream['name']} is declared twice")
        names.add(stream.get("name"))
    # A trainer's own data configs (passed as task parameters or arguments) are loss-producing streams too.
    declared = {str(Path(s["data_config"]).resolve()) for s in config.get("data_streams") or [] if s.get("data_config")}
    own = {str(Path(p).resolve()) for p in _trainer_data_paths(config)}
    own.discard(str(Path((config.get("data") or {}).get("config") or "/nonexistent").resolve()))
    for path in sorted(own - declared):
        problems.append(f"the trainer reads data config {path}, which no data_streams entry declares")
    return problems


def data_risk_problems(config, *, before_submission=False):
    """Accepted provenance risks of data.config and of every stream's data_config. The launcher runs this right before
    the trainer starts (on the frozen data config, where the catalog is readable), not when a recipe is only loaded."""
    if config["task"].get("kind") != "train":
        return []
    data = (config.get("data") or {}).get("config")
    cache_steps = [step for step in config.get("preflight", [])
                   if step.get("module") == "open_audio_llm.data.catalog_cache"] if before_submission else []
    problems = _risk_problems(data, config.get("data_risks_accepted"), "data.config", cache_steps=cache_steps) if data else []
    for stream in config.get("data_streams") or []:
        if stream.get("data_config"):
            problems += _risk_problems(stream["data_config"], stream.get("risks_accepted"), f"data stream {stream.get('name')}")
    return problems


def approve(name, files):
    """Called by a trainer before it trains on an online stream; raises unless the launched config declares it."""
    source = os.environ.get(ENV)
    if not source or not Path(source).is_file():
        raise RuntimeError(f"online data stream {name}: no declared data_streams ({ENV} unset); launch through "
                           "open-audio-llm with the stream declared and audited")
    declared = {s.get("name"): s for s in yaml.safe_load(Path(source).read_text()).get("data_streams") or []}
    stream = declared.get(name)
    if not stream or not stream.get("online"):
        raise RuntimeError(f"online data stream {name} is not declared in {source}")
    if (stream.get("generator") or {}).get("sha256") != digest(files):
        raise RuntimeError(f"online data stream {name}: generator files differ from the declared, audited ones")


def expected_answer(segments, answer, target=None):
    """The text a generated sample must have: segments are {speaker, start, text[, kept, intelligible]}."""
    keep = [s for s in sorted(segments, key=lambda s: s["start"]) if s.get("kept", True) and s.get("intelligible", True)]
    if answer == "asr_all":
        return "".join(s["text"] for s in keep)
    if answer == "ts_target":
        text = "".join(s["text"] for s in keep if s["speaker"] == target)
        return text or None
    raise ValueError(f"no expected-answer rule for {answer}")


def check_answer(segments, answer, produced, target=None):
    """Raise ValueError when a generated sample's answer text (without the language prefix) is not the expected one."""
    want = expected_answer(segments, answer, target)
    got = produced.split("<asr_text>", 1)[-1] if produced is not None else None
    if (want or None) != (got or None):
        raise ValueError(f"generated answer differs from its segments: expected {want!r}, got {got!r}")


def _generator(spec):
    path, function = spec.rsplit(":", 1)
    module_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, function)


def render_audit(spec, files, n, seed, out):
    """Render n samples of generator `spec` (FILE:FUNCTION yielding {id, audio, sample_rate, answer, segments, mode})
    into an amphion-data review spec under `out` (listen, then check_audit)."""
    import soundfile as sf

    out = Path(out)
    (out / "audio").mkdir(parents=True, exist_ok=False)
    items = []
    seen = set()
    generator_sha = digest(files)
    batch = hashlib.sha256(json.dumps([spec, generator_sha, seed]).encode())
    for number, sample in enumerate(_generator(spec)(n=n, seed=seed), 1):
        sample_id = str(sample["id"])
        if sample_id in seen:
            raise ValueError(f"Duplicate audit sample ID: {sample_id}")
        seen.add(sample_id)
        wav = out / "audio" / f"sample-{number}.wav"
        sf.write(wav, sample["audio"], sample.get("sample_rate", 16000))
        lines = [f"训练答案：{sample['answer']}", f"模式：{sample.get('mode', '')}"]
        lines += [f"  {s['start']:.1f}s {s['speaker']}：{s['text']}" for s in sample.get("segments", [])]
        players = [{"label": "训练样本", "audio": {"path": str(wav)}}]
        if sample.get("enrollment") is not None:
            enroll = out / "audio" / f"sample-{number}-enroll.wav"
            sf.write(enroll, sample["enrollment"], sample.get("sample_rate", 16000))
            players.insert(0, {"label": "注册音", "audio": {"path": str(enroll)}})
        batch.update(digest(player["audio"]["path"] for player in players).encode())
        items.append({"id": sample_id, "title": sample_id, "context": "\n".join(lines), "players": players,
                      "question": "训练答案和你听到的一致吗？（各选项的意思见页首说明）", "choices": AUDIT_CHOICES})
    batch.update(json.dumps(items, sort_keys=True).encode())
    page = f"stream-audit-{batch.hexdigest()[:24]}"
    for item in items:
        item["id"] = f"{page}-{item['id']}"
    meta = {"generator": spec, "files": [str(f) for f in files], "generator_sha256": generator_sha, "n": len(items), "page": page,
            "seed": seed, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "audit-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    spec_json = {"id": page, "title": "训练流抽样听审：答案和音频是否一致",
                 "intro": AUDIT_INTRO,
                 "choices": AUDIT_CHOICES, "note_hint": "错在哪", "items": items}
    (out / "review-spec.json").write_text(json.dumps(spec_json, ensure_ascii=False, indent=1))
    return out / "review-spec.json"


def upper_bound(bad, n, confidence=0.95):
    """One-sided Clopper-Pearson upper bound of an error rate from `bad` errors in `n` samples."""
    if n == 0:
        return 1.0
    if bad >= n:
        return 1.0
    low, high = bad / n, 1.0
    for _ in range(60):  # P(X <= bad | n, p) decreases in p: find where it reaches 1 - confidence
        mid = (low + high) / 2
        cdf = sum(math.comb(n, k) * mid ** k * (1 - mid) ** (n - k) for k in range(bad + 1))
        low, high = (mid, high) if cdf > 1 - confidence else (low, mid)
    return high


def check_audit(out, answers, max_bad=MAX_BAD, min_heard=MIN_HEARD):
    """stream-audit result from the answers (amphion-data review answers.json, or {id: {"choice"}}) of the render."""
    out = Path(out)
    meta = json.loads((out / "audit-meta.json").read_text())
    review = json.loads((out / "review-spec.json").read_text())
    page = meta.get("page")
    items = {item["id"] for item in review["items"]}
    if not page or review.get("id") != page or not all(item.startswith(f"{page}-") for item in items):
        raise ValueError("Audit metadata and review must belong to the same render; re-render legacy batches")
    if len(items) != len(review["items"]) or len(items) != meta["n"]:
        raise ValueError("Duplicate or missing audit sample IDs")
    heard = {}
    for path in answers:
        data = json.loads(Path(path).read_text())
        if data.get("page", page) != page:
            raise ValueError(f"{path}: answers belong to another audit page")
        data = data.get("answers", data)
        if not items.issuperset(data):
            raise ValueError(f"{path}: unknown sample IDs for this audit page")
        for k, v in data.items():
            # Several listeners on one item: the most severe verdict counts, so a later file can never downgrade an
            # error; to overrule a false alarm, settle it into one answers file and pass only that.
            if isinstance(v, dict) and v.get("choice") and _audit_rank(v["choice"]) >= _audit_rank(heard.get(k, AUDIT_MATCH)):
                heard[k] = v["choice"]
    judged = [heard[i] for i in items if i in heard]
    minor = sum(_audit_rank(c) == 1 for c in judged)
    bad = sum(_audit_rank(c) == 2 for c in judged)
    # The error rate must be shown below max_bad, not merely observed below it: the one-sided 95% upper bound
    # (Clopper-Pearson) of bad / heard has to be <= max_bad (0 of 59, 1 of 93, 2 of 124, ... 8 of ~300).
    upper = upper_bound(bad, len(judged))
    passed = len(items) >= min_heard and len(judged) == len(items) and upper <= max_bad
    result = {"kind": "stream-audit", "pass": passed, "page": page, "generator_sha256": meta["generator_sha256"],
              "n_items": len(items), "n_heard": len(judged), "bad": bad, "minor": minor,
              "upper_bound_95": round(upper, 4),
              "summary": f"{len(judged)}/{len(items)} heard, {bad} gating errors, {minor} isolated word slips, "
                         f"95% upper bound {upper:.1%} (needs <= {max_bad:.0%})"}
    (out / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return result


if __name__ == "__main__":
    problems = data_risk_problems(yaml.safe_load(Path(sys.argv[1]).read_text()))
    if problems:
        raise SystemExit("; ".join(problems))
