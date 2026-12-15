"""CPU-only W&B recorder; readiness means remotely acknowledged metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

from .cli import TRACKER_FORBIDDEN, TRACKING_DENIED, TRACKING_PENDING, attempt_lock, read_status, write_json
from .run_config import load_effective_config, tracking_run_id


def numeric_tree(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            result.update(numeric_tree(item, f"{prefix}/{key}" if prefix else key))
    elif isinstance(value, (int, float)):
        import math

        if math.isfinite(value):
            result[prefix] = value
    return result


def collect_metrics(config, *, tail=None):
    events = {}
    task = config["task"]
    arguments = task.get("arguments", {})
    output = arguments.get("--output_dir")
    if task["kind"] == "train" and output:
        from .scripts.sync_wandb import collect_events, training_events

        training = Path(output)
        if training.name != "training":
            raise ValueError("Tracked training output must end in /training")
        resume = arguments.get("--resume_from_checkpoint")
        events.update(collect_events(training.parent, resume_from_checkpoint=resume, tail=tail))
        if (task.get("executable") and not (training / "logging.jsonl").exists()
                and not (training / "trainer-history.json").exists() and not any(training.glob("checkpoint-*"))):
            for log in sorted(training.glob("*/train.log")):
                if log.is_file() and not log.parent.is_symlink():
                    events.update(training_events(log.parent, resume, name=log.parent.name, tail=tail))
    for source in config["tracking"].get("metrics", []):
        path = Path(source["file"])
        if not path.exists():
            continue
        if source.get("format") == "jsonl":
            from .scripts.sync_wandb import TrainingLogTail

            reader = TrainingLogTail() if tail is None else tail.custom.setdefault(source.get("prefix"), TrainingLogTail())
            rows = reader.numbered_rows(path)
        else:
            try:
                rows = [(0, json.loads(path.read_text()))]
            except json.JSONDecodeError:
                continue
        for i, row in rows:
            values = numeric_tree(row, source.get("prefix", "result"))
            key = source.get("prefix", "result") + ":" + str(i)
            events[key] = values
    return events


def forbidden(error):
    response = getattr(getattr(error, "exc", None), "response", None)
    return getattr(response, "status_code", None) == 403 or bool(
        re.search(r"\b(?:returned error|HTTP(?: Error)?|status code)[: ]+403\b|\b403 Forbidden\b", str(error), re.I)
    )


def verify(wandb, run, expected, timeout, terminal=None):
    deadline = time.monotonic() + timeout
    while True:
        try:
            remote = wandb.Api().run(f"{run.entity}/{run.project}/{run.id}")
        except wandb.errors.CommError as error:
            # A busy W&B service is transient; keep polling until the deadline.
            if forbidden(error) or time.monotonic() >= deadline:
                raise
            time.sleep(1)
            continue
        actual = dict(remote.summary)
        # W&B's JSON round trip can change the final bits of a float.
        matched = all(
            actual.get(k) == v
            or (
                isinstance(v, float)
                and isinstance(actual.get(k), (int, float))
                and math.isclose(actual[k], v, rel_tol=1e-14, abs_tol=0)
            )
            for k, v in expected.items()
        )
        if matched and (
            terminal is None or remote.state == terminal
        ):
            return {
                "url": remote.url,
                "state": remote.state,
                "verified_metrics": expected,
                "verified_unix": time.time(),
            }
        if time.monotonic() >= deadline:
            raise RuntimeError("W&B remote metrics or terminal state did not match")
        time.sleep(1)


# Resuming needs the logged events; retry transient API timeouts within ~5 minutes.
HISTORY_READ_ATTEMPTS = 5
HISTORY_READ_RETRY_SECONDS = 60


def backfill_eligible(attempt, status):
    return (attempt / "tracking-stop.json").is_file() and str(status.get("tracking")).startswith(
        (TRACKING_PENDING, TRACKING_DENIED)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--backfill", action="store_true", help="Update a finished attempt after remote verification")
    parser.add_argument("--dry-run", action="store_true", help="Preview local events without contacting W&B or writing files")
    options = parser.parse_args()
    attempt = options.attempt
    if options.dry_run:
        status = read_status(attempt)
        try:
            config = load_effective_config(attempt)
        except ValueError as exc:
            parser.error(str(exc))
        events = collect_metrics(config)
        steps = [values["global_step"] for key, values in events.items()
                 if key.startswith("train:") and "global_step" in values]
        print(json.dumps({
            "execution": status.get("execution"),
            "backfill_eligible": backfill_eligible(attempt, status),
            "metric_events": len(events),
            "training_events": len(steps),
            "first_train_step": min(steps, default=None),
            "last_train_step": max(steps, default=None),
        }))
        return
    if not options.backfill:
        import wandb

        try:
            record(attempt)
        except wandb.errors.CommError as error:
            if not forbidden(error):
                raise
            print("W&B returned HTTP 403. Check credentials and project access before backfill.", file=sys.stderr)
            raise SystemExit(TRACKER_FORBIDDEN) from None
        return
    with attempt_lock(attempt):
        status = read_status(attempt)
        if not backfill_eligible(attempt, status):
            parser.error("Backfill requires a stopped attempt with unverified W&B tracking")
        status["tracking"] = record(attempt)
        status.pop("tracking_error", None)
        write_json(attempt / "status.json", status)


def record(attempt):
    from .scripts.sync_wandb import TrainingLogTail

    config = load_effective_config(attempt)
    tracking = config["tracking"]
    import wandb

    run = wandb.init(
        entity=tracking["entity"],
        project=tracking["project"],
        id=tracking_run_id(tracking, attempt),
        name=f"{tracking['name']}-{attempt.name}",
        resume="allow",
        mode="online",
        config=config,
        dir=str(attempt),
        settings=wandb.Settings(
            console="off",
            disable_git=True,
            disable_code=True,
            save_code=False,
            x_disable_stats=True,
            x_disable_meta=True,
        ),
    )
    expected = {"launcher/started": 1, "launcher/attempt": str(attempt)}
    run.log(expected)
    run.summary.update(expected)
    write_json(
        attempt / "wandb-start-verification.json",
        verify(wandb, run, expected, tracking.get("startup_timeout", 180)),
    )
    run.define_metric("global_step")
    for prefix in ("train/*", "validation/*", "eval/*", "perf/*"):
        run.define_metric(prefix, step_metric="global_step")
    remote = wandb.Api().run(f"{run.entity}/{run.project}/{run.id}")
    # A busy W&B service once timed out here and aborted a running evaluation.
    for attempt_number in range(HISTORY_READ_ATTEMPTS):
        try:
            seen = {
                row["sync_event"]
                for row in remote.scan_history(keys=["sync_event"])
                if "sync_event" in row
            }
            break
        except wandb.errors.CommError as error:
            if forbidden(error) or attempt_number + 1 == HISTORY_READ_ATTEMPTS:
                raise
            time.sleep(HISTORY_READ_RETRY_SECONDS)
    tail = TrainingLogTail()
    latest_steps = {}
    stop = attempt / "tracking-stop.json"
    try:
        while True:
            final_pass = stop.exists()
            events = collect_metrics(config, tail=None if final_pass else tail)
            previous_count = len(seen)
            for key, values in sorted(
                events.items(),
                key=lambda pair: pair[1].get("global_step", 0),
            ):
                signature = (
                    key
                    + ":"
                    + hashlib.sha256(
                        json.dumps(values, sort_keys=True).encode()
                    ).hexdigest()
                )
                if signature not in seen:
                    run.log({"sync_event": signature, **values})
                    seen.add(signature)
                step = values.get("global_step", 0)
                for metric, value in values.items():
                    if final_pass or step >= latest_steps.get(metric, 0):
                        expected[metric] = value
                        latest_steps[metric] = step
            if final_pass:
                code = json.loads(stop.read_text())["exit_code"]
                break
            if len(seen) != previous_count:
                run.summary.update(expected)
            if not stop.exists():
                time.sleep(tracking.get("interval", 5))
        expected.update(
            {"launcher/exit_code": code, "launcher/metric_events": len(seen)}
        )
        run.summary.update(expected)
        run.finish(exit_code=code)
        terminal = "finished" if code == 0 else "failed"
        verification = verify(wandb, run, expected, tracking.get("finish_timeout", 90), terminal)
        write_json(attempt / "wandb-verification.json", verification)
        return verification
    except BaseException:
        run.finish(exit_code=1)
        raise


if __name__ == "__main__":
    main()
