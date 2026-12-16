"""Read the current training session without importing the training runtime."""

import csv
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from statistics import mean, median
from typing import NamedTuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

from .cluster import _submission, rank_world_size, training_progress
from .scripts.sync_wandb import TrainingLogTail


class _RankWindow(NamedTuple):
    wall: float
    audio: float
    fetch: float
    tokens: int | None
    tokens_capacity: int | None
    audio_frames: int | None
    audio_frames_capacity: int | None


def _timestamp(value, zone=None):
    if not isinstance(value, str):
        raise ValueError("invalid timestamp")
    stamp = datetime.fromisoformat(value.replace("/", "-").replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        if zone is None:
            raise ValueError("unknown timezone")
        stamp = stamp.replace(tzinfo=zone)
        if stamp.utcoffset() != stamp.replace(fold=1).utcoffset():
            raise ValueError("ambiguous local timestamp")
    return stamp.timestamp()


def _gpu_layout(attempt, status, gpu_timezone, world_sizes):
    effective = attempt / "effective.yaml"
    config = (yaml.safe_load(effective.read_text()) or {}) if effective.is_file() else {}
    runtime, cluster = config.get("runtime", {}), config.get("cluster", {})
    layout = runtime.get("distributed", {})
    command = status.get("command") or []
    previous = (status.get("history") or [{}])[-1]
    submitted = previous.get("execution") in {"submitted", "submitting", "submission_unknown"}
    distributed = "cluster" in config or _submission(status) is not None or "node_rank" in layout or submitted
    options = {"--nnodes": "nodes", "--nproc_per_node": "processes", "--node_rank": "node_rank"}
    for position, arg in enumerate(command):
        option, separator, supplied = arg.partition("=")
        field = options.get(option.replace("-rank", "_rank").replace("-per-node", "_per_node"))
        if field:
            distributed |= field != "processes"
            if not separator and position + 1 < len(command):
                supplied = command[position + 1]
            if str(layout.get(field)) != supplied:
                raise ValueError("launch command disagrees with recorded layout")
    nodes = layout.get("nodes", None if distributed else 1)
    visible = runtime.get("gpus", [])
    devices = layout.get("processes", None if distributed else len(visible))
    zone_name = gpu_timezone or runtime.get("environment", {}).get("TZ") or cluster.get("environment", {}).get("TZ")
    report = {"state": "unknown", "timezone": zone_name, "visible_per_node": len(visible) or None,
              "processes_per_node": layout.get("processes"), "nodes": nodes,
              "requested": {"worker_spec": cluster.get("worker_spec"), "nodes": cluster.get("nodes")}}
    if (type(nodes) is not int or nodes <= 0 or type(devices) is not int or devices <= 0
            or (distributed and cluster.get("nodes") != nodes) or layout.get("node_rank", 0) != 0
            or not isinstance(visible, list)
            or (visible and not len(visible) == len(set(map(str, visible))) == devices)
            or any(world != nodes * devices for world in world_sizes)):
        report["reason"] = "unknown_or_conflicting_device_layout"
        return report, {}, set()
    files = {f"gpu-rank{node * devices}.csv" if node else "gpu.csv": devices for node in range(nodes)}
    return report, files, set(map(str, visible))


def _gpu_samples(attempt, status, gpu_timezone, world_sizes):
    """Keep the all-sample statistic and independently check the last 60 closed minutes."""
    try:
        report, files, visible = _gpu_layout(attempt, status, gpu_timezone, world_sizes)
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError):
        report = {"state": "unknown", "reason": "invalid_effective_config"}
    try:
        start = _timestamp(status.get("started") or "")
        end = time.time() if status.get("execution") == "running" else _timestamp(status.get("ended") or "")
        if start >= end:
            raise ValueError("invalid session range")
        zone = ZoneInfo(report["timezone"]) if report.get("timezone") else None
    except (ValueError, TypeError, ZoneInfoNotFoundError):
        start = end = 0
        report["reason"] = "unknown_session_or_timezone"
    boundary = int(end // 60) * 60
    window = boundary - 3600
    total = count = session_total = session_count = 0
    samples, slots = {}, defaultdict(dict)
    for path in (attempt / "artifacts/training").glob("gpu*.csv"):
        previous = None
        node = slots[path.name]
        with path.open() as stream:
            for line in stream:
                row = next(csv.reader([line], skipinitialspace=True)) if '"' in line else line.split(",", 4)
                if len(row) < 4 or not row[3].strip().isdigit():
                    continue
                value = int(row[3])
                count += 1
                total += value
                if "reason" in report or not line.endswith("\n"):
                    continue
                if row[0] != previous:
                    try:
                        instant = _timestamp(row[0], zone)
                    except ValueError:
                        report["reason"] = "unknown_sample_time_or_timezone"
                        continue
                    previous = row[0]
                if not start <= instant < end or value > 100:
                    continue
                index, device = row[1].strip(), row[2].strip()
                if not index.isdecimal() or device in ("", "N/A", "[N/A]"):
                    continue
                session_count += 1
                session_total += value
                if window <= instant < boundary:
                    if ((visible and index not in visible and device not in visible)
                            or node.setdefault(index, device) != device):
                        report["reason"] = "unexpected_device"
                        continue
                    if device not in samples:
                        samples[device] = bytearray([255]) * 3600
                    second = int(instant) - window
                    if samples[device][second] != 255:
                        report["reason"] = "duplicate_device_second"
                    samples[device][second] = value
    history = {"samples": count, "mean_utilization_pct": total / count} if count else None
    if "reason" in report:
        return history, report
    expected = sum(files.values())
    matches = {name: len(devices) for name, devices in slots.items() if devices} == files
    report.update(samples=session_count, mean_utilization_pct=session_total / session_count if session_count else None,
                  window_end_utc=datetime.fromtimestamp(boundary, timezone.utc).isoformat(),
                  sampled_devices=len(samples), expected_devices=expected)
    minutes = []
    for offset in range(0, 3600, 60):
        readings = [part for series in samples.values() for part in series[offset:offset + 60] if part != 255]
        complete = matches and len(samples) == expected and len(readings) == expected * 60
        minutes.append(sum(readings) / len(readings) if complete else None)
    report.update(minute_means_pct=minutes, complete_minutes=60 - minutes.count(None))
    if start > window:
        report["reason"] = "short_session"
    elif None in minutes:
        report["reason"] = "missing_device_or_samples"
    else:
        report["state"] = "low" if max(minutes) < 30 else "not_low"
    return history, report


def diagnose(attempt, after_step=0, gpu_timezone=None):
    status = json.loads((attempt / "status.json").read_text())
    training = attempt / "artifacts/training"
    args_path = training / "args.json"
    args = json.loads(args_path.read_text()) if args_path.exists() else {}
    legacy_world = args.get("global_world_size") if not any(
        entry.get("started") for entry in status.get("history", [])) else None
    world_sizes = {legacy_world} if legacy_world else set()
    groups = defaultdict(dict)
    for path in training.glob("performance-rank*.jsonl"):
        for row in TrainingLogTail().rows(path):
            if row.get("session") and row["session"] != status.get("started"):
                continue
            world = row.get("world_size") if row.get("session") else legacy_world
            if row.get("session"):
                world_sizes.add(rank_world_size(row, path))
            if not world or row["step"] - row["updates"] < after_step:
                continue
            groups[row.get("session"), world, row["step"], row["updates"]][row["rank"]] = _RankWindow(
                row.get("interval_wall_s"), row.get("audio_seconds"), row.get("batch_fetch_fraction"),
                row.get("tokens"), row.get("tokens_capacity"), row.get("audio_frames"), row.get("audio_frames_capacity"))

    progress = training_progress(attempt, world_sizes=world_sizes)
    findings = []
    history, session = _gpu_samples(attempt, status, gpu_timezone, world_sizes)
    report = {"session": status.get("started"), "progress": progress, "findings": findings,
              "gpu_csv_all_samples": history, "gpu_session": session}
    if session["state"] == "low":
        findings.append("gpu_below_30_pct_for_60_minutes")
    if status.get("execution") == "running" and progress:
        if progress["missing_ranks"]:
            findings.append("missing_heartbeats")
        if any(item["phase"] != "finished" and item["age_s"] > 180 for item in progress["ranks"].values()):
            findings.append("stale_heartbeat_check_save_or_validation")

    checkpoints = {int(path.name.split("-")[1]) for path in training.glob("checkpoint-*")
                   if re.fullmatch(r"checkpoint-\d+", path.name) and path.is_dir()}
    uploads = training / "storage-uploads.json"
    if uploads.is_file():
        for record in json.loads(uploads.read_text()):
            match = re.search(r"/checkpoint-(\d+)$", record["checkpoint"])
            if match:
                checkpoints.add(int(match[1]))

    slowest = Counter()
    totals = Counter()
    saved, regular = [], []
    fetch, imbalance = [], []
    for (_, world, step, updates), group in groups.items():
        if group.keys() != set(range(world)) or updates <= 0:
            continue
        rows = group.values()
        last = max(group, key=lambda rank: group[rank].wall)
        wall = group[last].wall
        if wall <= 0:
            continue
        slowest[last] += 1
        totals.update(wall=wall, updates=updates, audio=sum(row.audio for row in rows))
        fetch.append(max(row.fetch for row in rows))
        counts = [row.tokens for row in rows]
        if all(row.tokens_capacity for row in rows):
            totals["tokens"] += sum(counts)
            totals["tokens_capacity"] += sum(row.tokens_capacity for row in rows)
        if all(row.audio_frames_capacity for row in rows):
            totals["audio_frames"] += sum(row.audio_frames for row in rows)
            totals["audio_frames_capacity"] += sum(row.audio_frames_capacity for row in rows)
        if all(counts):
            imbalance.append(max(counts) / mean(counts))
        (saved if any(step - updates <= point < step for point in checkpoints) else regular).append(wall / updates)

    report.update(complete_windows=len(fetch), skipped_windows=len(groups) - len(fetch))
    if not fetch:
        findings.append("no_complete_rank_window")
        return report
    report.update(audio_seconds_per_s=totals["audio"] / totals["wall"],
                  seconds_per_update=totals["wall"] / totals["updates"],
                  slowest_rank_windows=dict(slowest), median_max_fetch_fraction=median(fetch))
    if median(fetch) >= 0.2:
        findings.append("high_batch_fetch_time")
    if imbalance:
        report["median_max_to_mean_tokens"] = median(imbalance)
        if median(imbalance) >= 1.15:
            findings.append("uneven_rank_tokens")
    for field in ("tokens", "audio_frames"):
        if totals[field + "_capacity"]:
            fraction = 1 - totals[field] / totals[field + "_capacity"]
            report[field + "_padding_fraction"] = fraction
            if fraction >= 0.2:
                findings.append("high_" + field + "_padding")
    if saved and regular:
        report["post_checkpoint_time_ratio"] = median(saved) / median(regular)
        if report["post_checkpoint_time_ratio"] >= 1.5:
            findings.append("slow_windows_after_checkpoint")
    gpu = report["gpu_csv_all_samples"]
    if gpu and gpu["mean_utilization_pct"] < 70:
        findings.append("low_device_utilization_check_cuda_trace")
    return report
