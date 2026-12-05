"""Build a training-recipe/1 record (Flow「训练配方」) from finished experiment attempts.

    open-audio-llm recipe --config recipes/<id>.yaml [--dry-run]

The YAML lists each stage's start model, code commits, environment, entry
command and the frozen files (run config, data configs) to collect; paths are
relative to the YAML. The command copies those files into ``output_dir``,
snapshots every referenced audio-data-contract declaration, runs the
pre-registration checks of docs/training-recipe.md (algo-pipeline) and writes
``recipe.json``. Uploading and registering go through Flow; this command never
writes to Flow, COS or git.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

SCHEMA = "training-recipe/1"
SOURCE_REF = re.compile(r"([a-z0-9_]+)[@:]([A-Za-z0-9._-]+)")
COS_TOOL = Path.home() / ".local" / "bin" / "ab"
# Files up to this size are uploaded to Flow; larger ones are read from their COS copy.
MAX_STORED_BYTES = 512 * 1024
# The data-declarations snapshot is always stored in Flow (training-recipe/1 caps it at 4 MB).
MAX_DECLARATIONS_BYTES = 4 * 1024 * 1024


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _run(*args, cwd=None):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)


def _ab_path(uri):
    """cos://bucket/key -> bucket:key, the form the AmphionBucket CLI takes."""
    bucket, _, key = uri.removeprefix("cos://").partition("/")
    return f"{bucket}:{key}"


def _resolve(base, value):
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def data_refs(value, found=None):
    """Every (dataset_id, version) a data config names, at any depth."""
    found = set() if found is None else found
    if isinstance(value, dict):
        if isinstance(value.get("dataset_id"), str) and value.get("version") is not None:
            found.add((value["dataset_id"], str(value["version"])))
        for item in value.values():
            data_refs(item, found)
    elif isinstance(value, list):
        for item in value:
            data_refs(item, found)
    return found


# Top-level data-config keys that point at this machine's catalog checkout, roots map or caches,
# not at training inputs; the recipe pins the catalog by commit instead.
MACHINE_KEYS = {"catalog", "roots", "metadata_cache", "record_index"}


def local_files(value, top=True):
    """Absolute paths of existing files a data config reads (exclusion lists, look-alike tables, ...)."""
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if not (top and key in MACHINE_KEYS):
                found |= local_files(item, False)
    elif isinstance(value, list):
        for item in value:
            found |= local_files(item, False)
    elif isinstance(value, str) and value.startswith("/") and Path(value).is_file():
        found.add(str(Path(value).resolve()))
    return found


def declaration_index(catalog_dir):
    index = {}
    for path in sorted(Path(catalog_dir).glob("*.yaml")):
        for entry in yaml.safe_load(path.read_text()) or []:
            if isinstance(entry, dict) and "dataset_id" in entry:
                index[(entry["dataset_id"], str(entry["version"]))] = entry
    return index


def with_sources(refs, index):
    """refs plus every registered upstream named in provenance.sources, transitively."""
    pending, seen = list(refs), set()
    while pending:
        ref = pending.pop()
        if ref in seen or ref not in index:
            continue
        seen.add(ref)
        for source in (index[ref].get("provenance") or {}).get("sources") or []:
            match = SOURCE_REF.fullmatch(source) if isinstance(source, str) else None
            if match and (match.group(1), match.group(2)) in index:
                pending.append((match.group(1), match.group(2)))
    return seen


# Runs with the snapshotted checkout's own code, so the build rules match the declarations being recorded.
ADC_CHECK = """
import json, sys
from audio_data_contract.build import build_gaps, build_problems
from audio_data_contract.catalog import load_catalog
catalog = load_catalog(sys.argv[1])
out = {"unresolved": [], "gaps": []}
for dataset_id, version in json.load(sys.stdin):
    try:
        spec = catalog.get(dataset_id, version)
    except Exception:
        out["unresolved"].append(dataset_id + "@" + version)
        continue
    out["gaps"] += build_gaps(spec) + build_problems(spec)
print(json.dumps(out, ensure_ascii=False))
"""


def adc_report(adc, refs):
    result = subprocess.run([sys.executable, "-c", ADC_CHECK, str(adc / "catalog")], input=json.dumps(sorted(refs)),
                            env={**os.environ, "PYTHONPATH": str(adc / "src")}, capture_output=True, text=True,
                            check=False)
    if result.returncode:
        raise ValueError(f"audio-data-contract check failed in {adc}: {result.stderr.strip()[-500:]}")
    return json.loads(result.stdout)


class Builder:
    def __init__(self, config_path):
        self.path = Path(config_path).absolute()
        self.base = self.path.parent
        self.spec = yaml.safe_load(self.path.read_text())
        self.out = _resolve(self.base, self.spec["output_dir"])
        self.files = {}  # name -> entry
        self.local = {}  # name -> local copy, for checks
        self.by_source = {}  # resolved local path -> name, so a file read by two stages is collected once
        self.checks = {}
        self.cos_prefix = self.spec.get("cos_prefix", "").rstrip("/")

    # ---- files -------------------------------------------------------------
    def add_file(self, name, source, role, uri=None, note=None):
        if name in self.files:
            raise ValueError(f"file {name} listed twice")
        source = Path(source)
        size = source.stat().st_size
        entry = {"name": name, "role": role, "sha256": _sha256(source), "size_bytes": size}
        if role == "data-declarations":
            if size > MAX_DECLARATIONS_BYTES:
                raise ValueError(f"{name} is over 4 MB; the data-declarations snapshot must fit in Flow")
        elif not uri and size > MAX_STORED_BYTES:
            if not self.cos_prefix:
                raise ValueError(f"{name} is over 512 KB; give it a uri or set cos_prefix")
            uri = f"{self.cos_prefix}/files/{name}"
        if uri:
            entry["uri"] = uri
        if note:
            entry["note"] = note
        self.files[name] = entry
        self.local[name] = source
        self.by_source[str(source.resolve())] = name
        if size <= MAX_STORED_BYTES or role == "data-declarations":
            target = self.out / "files" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        return name

    def add_named(self, mapping, role):
        return [self.add_file(name, _resolve(self.base, path), role) for name, path in (mapping or {}).items()]

    def environment(self, stage, env):
        out = {k: env[k] for k in ("python", "image", "note") if k in env}
        if env.get("freeze_file") or env.get("interpreter"):
            name = f"{stage['id']}/requirements.txt"
            if env.get("freeze_file"):
                source = _resolve(self.base, env["freeze_file"])
            else:
                frozen = _run(str(_resolve(self.base, env["interpreter"])), "-m", "pip", "list", "--format=freeze")
                if frozen.returncode:
                    raise ValueError(f"pip list failed for {stage['id']}: {frozen.stderr.strip()[:300]}")
                source = self.out / "work" / name
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text(frozen.stdout)
            out["file"] = self.add_file(name, source, "environment")
        return out

    # ---- stages ------------------------------------------------------------
    def stage(self, raw):
        stage = {k: raw[k] for k in ("id", "title", "goal", "init", "params", "evidence") if k in raw}
        for key in ("methods", "teachers", "output"):
            if raw.get(key):
                stage[key] = raw[key]
        stage["code"] = [{k: c[k] for k in ("repo", "commit", "ref", "role") if k in c} for c in raw["code"]]
        stage["environment"] = self.environment(raw, raw["environment"])
        entry = raw["entry"]
        stage["entry"] = {"command": entry["command"], "files": self.add_named(entry.get("files"), "run-config")}
        if entry.get("note"):
            stage["entry"]["note"] = entry["note"]
        configs = self.add_named(raw["data"]["configs"], "data-config")
        stage["data"] = {"configs": configs, "summary": raw["data"]["summary"]}
        for name, item in (raw.get("extra_files") or {}).items():
            source = _resolve(self.base, item["path"])
            if source.is_dir():  # every file below it, named <name>/<relative path>
                for path in sorted(p for p in source.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
                    self.add_file(f"{name}/{path.relative_to(source)}", path, item["role"], note=item.get("note"))
            else:
                self.add_file(name, source, item["role"], item.get("uri"), item.get("note"))
        if raw.get("collect_local_files"):
            # Files the data configs read by absolute path (exclusion lists, look-alike tables, ...), named after
            # that path so a reproducer can put them back where the configs expect them.
            for name in configs:
                for path in sorted(local_files(yaml.safe_load(self.local[name].read_text()))):
                    if path not in self.by_source:
                        role = "exclude-list" if "exclu" in Path(path).name else "other"
                        self.add_file("local/" + path.removeprefix("/workspace/").lstrip("/"), Path(path), role,
                                      note=f"数据配置按 {path} 读取")
        return stage

    # ---- checks ------------------------------------------------------------
    def check(self, name, problems, detail):
        self.checks[name] = {"name": name, "ok": not problems,
                             "detail": "；".join(problems[:20]) if problems else detail}

    def check_code(self, raws):
        problems, count = [], 0
        for raw in raws:
            for code in raw["code"]:
                count += 1
                checkout = _resolve(self.base, code["checkout"])
                found = _run("git", "branch", "-r", "--contains", code["commit"], cwd=checkout)
                if found.returncode or not found.stdout.strip():
                    problems.append(f"{raw['id']}: {code['commit'][:12]} 不在 {checkout} 已知的任何远端分支上")
        self.check("code-on-remote", problems, f"{count} 个提交都在远端分支上（按本地远端引用判断，生成前已 fetch）")

    def cos_sha256(self, uri, directory):
        """sha256 of a COS file, or of a directory's SHA256SUMS."""
        target = uri + "SHA256SUMS" if directory else uri
        with tempfile.TemporaryDirectory() as tmp:
            result = _run(str(COS_TOOL), "pull", _ab_path(target), tmp)
            files = [p for p in Path(tmp).rglob("*") if p.is_file()]
            if result.returncode or len(files) != 1:
                return None
            return _sha256(files[0])

    def check_files(self):
        problems = []
        for name, entry in self.files.items():
            if _sha256(self.local[name]) != entry["sha256"]:
                problems.append(f"{name} 在收集期间被改动")
            if entry.get("uri") and self.cos_sha256(entry["uri"], False) != entry["sha256"]:
                problems.append(f"{name} 的 COS 副本 {entry['uri']} 缺失或哈希不同")
        self.check("files-sha256", problems, f"{len(self.files)} 个文件哈希一致，带 uri 的 COS 副本也一致")

    def check_weights(self, stages):
        refs = []
        for stage in stages:
            for ref in [stage.get("init"), stage.get("output"), *(stage.get("teachers") or [])]:
                if isinstance(ref, dict) and "uri" in ref:
                    refs.append(ref)
        problems = [f"{r['uri']} 缺失或哈希不是 {r['sha256'][:12]}…" for r in refs
                    if self.cos_sha256(r["uri"], r["uri"].endswith("/")) != r["sha256"]]
        self.check("weights-on-cos", problems, f"{len(refs)} 个 COS 权重引用都存在且哈希一致；model_release 引用由 Flow 登记时核对")

    def check_evidence(self, stages, raws):
        problems, runs = [], 0
        for stage, raw in zip(stages, raws):
            status = raw.get("attempt_dir")
            if status:
                data = json.loads((_resolve(self.base, status) / "status.json").read_text())
                if data.get("execution") != "completed" or data.get("exit_code") != 0:
                    problems.append(f"{stage['id']}: 执行记录状态 {data.get('execution')} / 退出码 {data.get('exit_code')}")
            urls = (stage.get("evidence") or {}).get("wandb") or []
            if urls:
                try:
                    import wandb
                    api = wandb.Api(timeout=60)
                except Exception as exc:  # noqa: BLE001 - report any import/login failure as a failed check
                    problems.append(f"W&B 不可用：{exc}")
                    continue
                for url in urls:
                    path = re.sub(r"^https://wandb\.ai/", "", url).replace("/runs/", "/")
                    try:
                        api.run(path)
                        runs += 1
                    except Exception as exc:  # noqa: BLE001
                        problems.append(f"{url} 读不到：{exc}")
        self.check("evidence-exists", problems, f"{runs} 个 W&B run 存在，执行记录状态为完成")

    def check_data(self, adc, refs, index, local_refs):
        report = adc_report(adc, refs)
        unresolved = report["unresolved"] + [f"{d}@{v} 不在 catalog/*.yaml 里" for d, v in sorted(refs)
                                             if (d, v) not in index]
        unresolved += [f"数据配置读取的本地文件 {p} 没有收进档案（extra_files 或 collect_local_files）"
                       for p in sorted(local_refs - set(self.by_source))]
        gaps = report["gaps"]
        self.check("data-resolves", unresolved,
                   f"{len(refs)} 个数据版本都能解析且都在数据声明快照里；数据配置读取的 {len(local_refs)} 个本地文件都已收进档案")
        self.check("data-build-recorded", gaps, "被引用的派生版本都写了 provenance.build")

    # ---- whole recipe --------------------------------------------------------
    def build(self):
        spec = self.spec
        if self.out.exists():
            raise ValueError(f"{self.out} already exists; choose a new output_dir")
        self.out.mkdir(parents=True)
        raws = spec["stages"]
        stages = [self.stage(raw) for raw in raws]
        for name, path in (spec.get("methods") or {}).items():
            self.add_file(f"methods/{name}.md", _resolve(self.base, path), "method")

        adc = _resolve(self.base, spec["adc"]["checkout"])
        dirty = _run("git", "status", "--porcelain", "--", "catalog", cwd=adc).stdout.strip()
        if dirty:
            raise ValueError(f"{adc}/catalog has uncommitted changes; the snapshot must match a commit")
        commit = _run("git", "rev-parse", "HEAD", cwd=adc).stdout.strip()
        index = declaration_index(adc / "catalog")
        refs, local_refs = set(), set()
        for name, entry in self.files.items():
            if entry["role"] == "data-config":
                config = yaml.safe_load(self.local[name].read_text())
                refs |= data_refs(config)
                local_refs |= local_files(config)
        closure = with_sources(refs, index)
        snapshot = self.out / "work" / "data-declarations.json"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(json.dumps({"adc": {"repo": spec["adc"]["repo"], "commit": commit},
                                        "referenced": sorted(f"{d}@{v}" for d, v in refs),
                                        "entries": [index[r] for r in sorted(closure)]},
                                       ensure_ascii=False, indent=1, default=str))
        self.add_file("data-declarations.json", snapshot, "data-declarations",
                      note=f"被引用 {len(refs)} 个版本，连同上游共 {len(closure)} 份声明")

        plan = [{"source": str(self.local[n]), "uri": e["uri"]} for n, e in self.files.items() if e.get("uri")]
        (self.out / "upload-plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1))
        self.check_code(raws)
        self.check_files()
        self.check_data(adc, refs, index, local_refs)
        self.check_weights(stages)
        self.check_evidence(stages, raws)
        recipe = {"schema": SCHEMA, **{k: spec[k] for k in ("recipe_id", "title", "summary", "framework")}}
        if spec.get("produces"):
            recipe["produces"] = spec["produces"]
        tool_commit = _run("git", "rev-parse", "HEAD", cwd=Path(__file__).parent).stdout.strip()
        recipe.update({
            "stages": stages,
            "files": list(self.files.values()),
            "verification": {"checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                             "tool": f"open-audio-llm recipe（提交 {tool_commit[:12]}）",
                             "checks": list(self.checks.values()), "reproduced_by": []},
        })
        (self.out / "recipe.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=1))
        failed = [c["name"] for c in self.checks.values() if not c["ok"]]
        return recipe, failed


def preview(config_path):
    builder = Builder(config_path)
    spec = builder.spec
    return {"recipe_id": spec["recipe_id"], "output_dir": str(builder.out),
            "stages": [{"id": s["id"], "files": sorted({**(s["entry"].get("files") or {}), **s["data"]["configs"],
                                                         **(s.get("extra_files") or {})})} for s in spec["stages"]],
            "methods": sorted(spec.get("methods") or {})}


def main(config_path, dry_run=False):
    if dry_run:
        print(json.dumps(preview(config_path), ensure_ascii=False, indent=1))
        return 0
    recipe, failed = Builder(config_path).build()
    for check in recipe["verification"]["checks"]:
        print(f"{'通过' if check['ok'] else '未通过'} {check['name']}：{check['detail']}", file=sys.stderr)
    print(json.dumps({"recipe_id": recipe["recipe_id"], "files": len(recipe["files"]), "failed_checks": failed},
                     ensure_ascii=False))
    return 1 if failed else 0
