"""Per-card GPU memory budget on a shared machine, enforced by the launcher rather than by a model server's settings.

A server's own memory setting is a planning budget, not a limit: vLLM's ``--gpu-memory-utilization`` sizes its KV
cache from a profile run with dummy inputs, and CUDA context, allocator caching and activations of real inputs (long
audio) come on top. On the shared dev machine that put a "0.24 x 80 GB" server at 22 GB and a "0.20" one at 21 GB
against a 20 GB budget (2026-12-12); a third breach came from the next server of the same job starting before the
previous one had released its memory. So the budget is checked against what the cards actually hold:

- before start: the job declares its measured per-card peak; together with the declared peaks of the other guarded
  jobs alive on the card (a ledger under ``LEDGER``) it must stay under the host's stop level, and the card must
  physically have the room;
- while running: the memory held by the job's process tree (every process seen under it, including children that
  left its process group with ``setsid`` and exited-but-unreaped ones the driver still lists) is sampled; above the
  stop level the whole tree is terminated;
- ``wait-free`` inside a guarded job waits until the job's earlier processes have released the cards before the next
  server starts;
- no reading (nvidia-smi missing or failing) on a protected host refuses to start or stops the job.

Hosts without a policy (cluster nodes owned by one job) are not checked. ``OPEN_AUDIO_LLM_GPU_POLICY`` points to a
YAML file replacing the built-in policy (tests, other machines).
"""

from __future__ import annotations

import fnmatch
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import yaml

# Budget of guarded jobs on the shared dev machine (user rule: <= 20 GB per card = 19,073 MiB). Jobs are stopped
# below it so the sampling interval and teardown cannot carry them over.
POLICY = {
    "hosts": [
        {
            "match": "app-380839243d51422da9589098a266554a-*",
            "gpus": [0, 1, 2, 3, 4, 5, 6, 7],
            "cap_mib": 19073,
            "stop_mib": 18000,
        }
    ]
}
LEDGER = Path(os.environ.get("OPEN_AUDIO_LLM_GPU_LEDGER", "/tmp/open-audio-llm-gpu-guard"))
ROOT_ENV = "OPEN_AUDIO_LLM_GPU_GUARD_ROOT"
SAMPLE_SECONDS = 0.25
PHYSICAL_MARGIN_MIB = 2048
EXIT_BREACH = 97


def policy(hostname=None):
    """The rule for this host: {"gpus", "cap_mib", "stop_mib"}, or None for an unprotected host."""
    source = os.environ.get("OPEN_AUDIO_LLM_GPU_POLICY")
    rules = yaml.safe_load(Path(source).read_text()) if source else POLICY
    name = hostname or socket.gethostname()
    for rule in rules.get("hosts", []):
        if fnmatch.fnmatch(name, rule["match"]):
            return {k: rule[k] for k in ("gpus", "cap_mib", "stop_mib")}
    return None


def guarded_gpus(gpus, rule):
    return sorted({int(g) for g in gpus} & set(rule["gpus"])) if rule else []


def _query(kind, fields):
    out = subprocess.run(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30, check=True,
    ).stdout
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def cards():
    """{index: {"used": MiB, "total": MiB, "apps": {pid: MiB}}} of every card."""
    result, by_uuid = {}, {}
    for index, uuid, used, total in _query("gpu", "index,uuid,memory.used,memory.total"):
        result[int(index)] = {"used": int(used), "total": int(total), "apps": {}}
        by_uuid[uuid] = int(index)
    for uuid, pid, mib in _query("compute-apps", "gpu_uuid,pid,used_memory"):
        if uuid in by_uuid and mib.isdigit():
            result[by_uuid[uuid]]["apps"][int(pid)] = int(mib)
    return result


def _stat(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[1]), fields[19]  # parent, start time
    except (OSError, IndexError, ValueError):
        return None


def descendants(root):
    """{pid: start time} of root and every descendant by parent links (setsid children and zombies included)."""
    children = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            st = _stat(entry.name)
            if st:
                children.setdefault(st[0], []).append(int(entry.name))
    found, stack = {}, [int(root)]
    while stack:
        pid = stack.pop()
        st = _stat(pid)
        if st and pid not in found:
            found[pid] = st[1]
            stack.extend(children.get(pid, []))
    return found


def _alive(pid, start):
    """Same process (not a reused PID) and not yet exited (zombies only wait to be reaped)."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return False
    return fields[19] == start and fields[0] != "Z"


def _claims(card, exclude=None):
    """Declared peaks (MiB) of the other live guarded jobs on a card."""
    total = 0
    for f in (LEDGER / str(card)).glob("*.json"):
        try:
            claim = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if claim.get("root") != exclude and _alive(claim["root"], claim["start"]):
            total += int(claim["need_mib"])
        elif not _alive(claim["root"], claim["start"]):
            f.unlink(missing_ok=True)
    return total


def preflight(gpus, need_mib, rule=None, root=None):
    """Problems that forbid starting a job on these cards; empty when it may start."""
    rule = rule if rule is not None else policy()
    guarded = guarded_gpus(gpus, rule)
    if not guarded:
        return []
    if not need_mib:
        return [(
            f"GPUs {guarded} on this host have a {rule['cap_mib']} MiB budget per card: declare the job's measured "
            "per-card peak (runtime.gpu_memory_mib, or --need-mib); a server memory setting is not a peak"
        )]
    try:
        state = cards()
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return [f"cannot read GPU memory on a budgeted host ({exc}); not starting"]
    problems = []
    for g in guarded:
        claimed = _claims(g, exclude=root)
        if claimed + need_mib > rule["stop_mib"]:
            problems.append(
                f"GPU {g}: guarded jobs already declare {claimed} MiB; + {need_mib} MiB would pass the stop level "
                f"{rule['stop_mib']} MiB (budget {rule['cap_mib']} MiB per card)"
            )
        if state[g]["used"] + need_mib > state[g]["total"] - PHYSICAL_MARGIN_MIB:
            problems.append(f"GPU {g}: {state[g]['used']} of {state[g]['total']} MiB in use, no room for {need_mib} MiB")
    return problems


def register(root, gpus, need_mib, rule=None):
    """Enter the job's declared peak in the ledger of each guarded card (removed by ``unregister``)."""
    rule = rule if rule is not None else policy()
    start = descendants(root).get(int(root))
    for g in guarded_gpus(gpus, rule):
        (LEDGER / str(g)).mkdir(parents=True, exist_ok=True)
        (LEDGER / str(g) / f"{root}.json").write_text(json.dumps({"root": int(root), "start": start, "need_mib": need_mib}))


def unregister(root, gpus):
    for g in gpus:
        (LEDGER / str(g) / f"{root}.json").unlink(missing_ok=True)


class Watchdog:
    """Samples what a running job's process tree holds on its guarded cards; ``check`` returns a breach message."""

    def __init__(self, root_pid, gpus, rule=None):
        self.rule = rule if rule is not None else policy()
        self.cards = guarded_gpus(gpus, self.rule)
        self.root = int(root_pid)
        self.seen = {}
        self.peak = {g: 0 for g in self.cards}
        self.next = 0.0

    @property
    def active(self):
        return bool(self.cards)

    def held(self):
        """{card: {pid: MiB}} of the job's processes (same process as seen: a reused PID is not the job's)."""
        self.seen.update(descendants(self.root))
        state = cards()
        mine = lambda pid: pid in self.seen and (_stat(pid) or (0, None))[1] in (self.seen[pid], None)
        return {g: {pid: m for pid, m in state[g]["apps"].items() if mine(pid)} for g in self.cards}

    def check(self):
        if not self.cards or time.monotonic() < self.next:
            return None
        self.next = time.monotonic() + SAMPLE_SECONDS
        try:
            held = self.held()
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
            return f"cannot read GPU memory on a budgeted host ({exc})"
        for g in self.cards:
            total = sum(held[g].values())
            self.peak[g] = max(self.peak[g], total)
            if total > self.rule["stop_mib"]:
                return (
                    f"GPU {g}: the job's processes hold {total} MiB {held[g]}, above the stop level "
                    f"{self.rule['stop_mib']} MiB (budget {self.rule['cap_mib']} MiB per card)"
                )
        return None

    def terminate(self, grace=10.0):
        """SIGTERM, then SIGKILL, the job's process tree (every process seen under the root, not reused PIDs)."""
        self.seen.update(descendants(self.root))
        alive = lambda: [p for p, s in self.seen.items() if _alive(p, s) and p != os.getpid()]
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for pid in alive():
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass
            deadline = time.monotonic() + grace
            while alive() and time.monotonic() < deadline:
                time.sleep(0.2)
            if not alive():
                return


def wait_free(gpus, root=None, below_mib=512, timeout=300.0):
    """Inside a guarded job (root from ``ROOT_ENV``): wait until the job's other processes hold at most below_mib on
    each card, i.e. earlier servers have released their memory. Returns {} or what is still held."""
    root = root or os.environ.get(ROOT_ENV)
    if not root:
        raise ValueError(f"wait-free runs inside a guarded job ({ROOT_ENV} is not set)")
    me = set()
    pid = os.getpid()
    while pid > 1:  # this process and its ancestors are not "earlier" processes
        me.add(pid)
        st = _stat(pid)
        if not st:
            break
        pid = st[0]
    deadline = time.monotonic() + timeout
    while True:
        tree = set(descendants(int(root))) - me
        state = cards()
        busy = {g: sum(m for p, m in state[g]["apps"].items() if p in tree) for g in gpus}
        busy = {g: m for g, m in busy.items() if m > below_mib}
        if not busy or time.monotonic() > deadline:
            return busy
        time.sleep(2)


def run(command, gpus, need_mib, log=None):
    """Run a command under the budget (CLI ``gpu-guard run``): refuse, or start it and stop it on a breach."""
    rule = policy()
    problems = preflight(gpus, need_mib, rule)
    if problems:
        raise ValueError("; ".join(problems))
    child = subprocess.Popen(command, start_new_session=True,
                             env=dict(os.environ, **{ROOT_ENV: str(os.getpid())}))
    register(os.getpid(), gpus, need_mib, rule)
    dog = Watchdog(os.getpid(), gpus, rule)
    breach = None

    def forward(signum, frame):
        dog.terminate()

    original = {s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        while child.poll() is None:
            breach = dog.check()
            if breach:
                dog.terminate()
                break
            time.sleep(0.1)
        code = EXIT_BREACH if breach else child.wait()
    finally:
        for sig, handler in original.items():
            signal.signal(sig, handler)
        unregister(os.getpid(), guarded_gpus(gpus, rule))
    line = f"gpu-guard peak MiB {dog.peak}" + (f"; stopped: {breach}" if breach else "")
    print(line, flush=True)
    if log:
        with open(log, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {line}\n")
    return code
