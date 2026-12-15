"""Read the current training session without importing the training runtime."""

import csv
import json
import re
from collections import Counter, defaultdict
from statistics import mean, median

from .cluster import training_progress
from .scripts.sync_wandb import TrainingLogTail


def _gpu_samples(training):
    samples = []
    for path in training.glob("gpu*.csv"):
        with path.open() as stream:
            for row in csv.reader(stream, skipinitialspace=True):
                if len(row) >= 4 and row[3].isdigit():
                    samples.append(int(row[3]))
    if samples:
        return {"samples": len(samples), "mean_utilization_pct": mean(samples)}


def diagnose(attempt, after_step=0):
    status = json.loads((attempt / "status.json").read_text())
    training = attempt / "artifacts/training"
    args_path = training / "args.json"
    args = json.loads(args_path.read_text()) if args_path.exists() else {}
    legacy_world = args.get("global_world_size") if not any(
        entry.get("started") for entry in status.get("history", [])) else None
    groups = defaultdict(dict)
    for path in training.glob("performance-rank*.jsonl"):
        for row in TrainingLogTail().rows(path):
            if row.get("session") and row["session"] != status.get("started"):
                continue
            world = row.get("world_size") if row.get("session") else legacy_world
            if not world or row["step"] - row["updates"] < after_step:
                continue
            groups[row.get("session"), world, row["step"], row["updates"]][row["rank"]] = row

    progress = training_progress(attempt)
    findings = []
    report = {"session": status.get("started"), "progress": progress, "findings": findings,
              "gpu_csv_all_samples": _gpu_samples(training)}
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
        rows = list(group.values())
        last = max(rows, key=lambda row: row["interval_wall_s"])
        wall = last["interval_wall_s"]
        if wall <= 0:
            continue
        slowest[last["rank"]] += 1
        totals.update(wall=wall, updates=updates, audio=sum(row["audio_seconds"] for row in rows))
        fetch.append(max(row["batch_fetch_fraction"] for row in rows))
        for field in ("tokens", "audio_frames"):
            if all(row.get(field + "_capacity") for row in rows):
                totals[field] += sum(row[field] for row in rows)
                totals[field + "_capacity"] += sum(row[field + "_capacity"] for row in rows)
        if all(row.get("tokens") for row in rows):
            counts = [row["tokens"] for row in rows]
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
