"""Hold ACP capacity for this project: keep NODES nodes busy with AmphionASR- jobs (docs/guides/acp.md "本项目的占用规则").

Polls the pool; when this project's jobs hold fewer than --nodes nodes and a whole node is idle, submits one
GPU-burning holder job (scripts/gpu_hold.py) (display name AmphionASR-<--name-stem>-h<HHMM>-free: the suffix marks it as idle
capacity at a glance in `sco acp jobs list`) and exits. Real or debug jobs are queued first and the holder
is stopped afterwards (`sco acp jobs stop`). Cluster settings (image, spec, mounts) come from the `cluster:` section
of any train config. Usage: acp_holder.py --config <train.yaml> [--nodes 1] [--interval 120] [--once]
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import yaml

from open_audio_llm.cluster import JOB_PREFIX, LEGACY_JOB_PREFIX, refresh_sco, sco_environment
from open_audio_llm.run_config import resolve_values

GPUS_PER_NODE = 8
# User, 2026-11-16: holder jobs end in -free so they read as idle capacity at a glance; AmphionASR as a whole
# takes at most three nodes (raised from two the same day).
FREE_SUFFIX = "-free"
MAX_NODES = 3


def run_sco(cluster, *args):
    process = subprocess.run([f"{cluster['sco_home']}/bin/sco", *args], env=sco_environment(cluster),
                             capture_output=True, text=True, timeout=120, check=False)
    return process.returncode, process.stdout + process.stderr


def asr_nodes(table):
    """Nodes held by this project's jobs (either prefix) in `sco acp jobs list` output (a long display name wraps onto following rows)."""
    total = 0
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 8 and cells[0].startswith("pt-") and cells[2].startswith((JOB_PREFIX, LEGACY_JOB_PREFIX)):
            total += int(cells[6])
    return total


def idle_gpus(usage):
    for line in usage.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == "GPU_NUMBER":
            return int(cells[3])
    raise ValueError("GPU_NUMBER row not found in cluster usage")


def holder_command(cluster, python):
    # A fixed copy under /workspace: the job must not depend on which branch the working tree has checked out.
    target = Path(cluster["sco_home"]).parent / "asr-holder/gpu_hold.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).with_name("gpu_hold.py"), target)
    return f"{python} {target}"


def holder_name(stem, now):
    return f"{JOB_PREFIX}{stem}-h{now:%H%M}{FREE_SUFFIX}"


def submit_holder(cluster, python, stem):
    name = holder_name(stem, datetime.now(timezone.utc))
    code, output = run_sco(
        cluster, "acp", "jobs", "create", f"--workspace-name={cluster['workspace']}",
        f"--aec2-name={cluster['aec2']}", f"--job-name={name}",
        f"--container-image-url={cluster['image']}", "--training-framework=pytorch",
        f"--worker-spec={cluster['worker_spec']}", "--worker-nodes=1", "--priority=NORMAL",
        f"--quota-type={cluster.get('quota_type', 'reserved')}",
        f"--storage-mount={','.join(cluster['mounts'])}", f"--command={holder_command(cluster, python)}")
    if code:
        raise RuntimeError(f"holder submission failed: {output[-500:]}")
    return name, output.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--interval", type=int, default=120)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--name-stem", default="ts-robust-v7set-continue-from016-ckpt15000-1node")
    args = parser.parse_args()
    if not 1 <= args.nodes <= MAX_NODES:
        parser.error(f"--nodes must be between 1 and {MAX_NODES}")
    path = Path(args.config).absolute()
    config = yaml.safe_load(path.read_text())
    cluster = resolve_values(config["cluster"], path.parent)
    python = resolve_values(config["runtime"]["python"], path.parent)
    while True:
        refresh_sco(cluster)
        base = ["acp", "jobs", "list", f"--workspace-name={cluster['workspace']}", f"--aec2-name={cluster['aec2']}", "--state=RUNNING"]
        code, table = run_sco(cluster, *base)
        if code or "DISPLAY NAME" not in table:
            # A failed or empty listing reads as 0 nodes and would submit a holder next to running jobs
            # (2026-11-04 18:16Z: an extra third node).
            print(f"{datetime.now(timezone.utc):%F %T}Z jobs list failed (exit {code}): {table[-200:]!r}", flush=True)
            if args.once:
                return 1
            time.sleep(args.interval)
            continue
        held = asr_nodes(table)
        idle = idle_gpus(run_sco(cluster, "aec2", "clusters", "usage", f"--name={cluster['aec2']}")[1])
        print(f"{datetime.now(timezone.utc):%F %T}Z ASR nodes {held}/{args.nodes}, idle GPUs {idle}", flush=True)
        if held < args.nodes and idle >= GPUS_PER_NODE:
            print(*submit_holder(cluster, python, args.name_stem), flush=True)
            return 0
        if args.once:
            return 1
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
