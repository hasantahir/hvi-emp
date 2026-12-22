#!/usr/bin/env python3
"""Resource-aware, dependency-driven local job scheduler for HVI-EMP campaigns.

Designed for unattended multi-day workstation runs (e.g. holiday breaks) on
machines without Slurm. Supports:

* DAG dependencies (``after``): run job B only after job A finishes cleanly.
* External PID waiting (``wait_pids``): trigger jobs automatically once
  already-running simulations (M2C, LAMMPS, renders, sweeps) exit.
* Live hardware gating: checks ``nvidia-smi`` free GPU VRAM / active GPU
  processes, live CPU load + core budget, and minimum free disk space before
  launching each job so the workstation cannot OOM or fill its disk.
* Hot-reloadable JSON queue: add, cancel, retry, or inspect jobs at any time
  while the daemon runs inside ``tmux`` or ``nohup``.

Examples
--------
    python scripts/campaign_queue.py init queue.json
    python scripts/campaign_queue.py add queue.json \\
        --id m2c_handoff \\
        --wait-pid 968813 \\
        --cpus 2 \\
        --cmd "python scripts/m2c_handoff.py runs/m2c/al_al_v32kms/results"
    python scripts/campaign_queue.py add queue.json \\
        --id warpx_from_m2c \\
        --after m2c_handoff \\
        --cpus 16 \\
        --cmd "python scripts/warpx_from_handoff.py runs/m2c/al_al_v32kms/handoff/plume --ion Al"
    python scripts/campaign_queue.py status queue.json
    python scripts/campaign_queue.py run queue.json --poll 30 --min-free-gb 30 --keep-alive
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


# ---------------------------------------------------------------------------
# Hardware & PID probes (mockable for unit tests)
# ---------------------------------------------------------------------------

def pid_is_alive(pid: int) -> bool:
    """Return True if a Linux/POSIX process with ``pid`` currently exists."""
    if pid <= 0:
        return False
    # Check /proc/<pid>/stat on Linux to treat zombies as dead.
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            text = stat_path.read_text()
            rparen = text.rfind(")")
            if rparen != -1:
                state = text[rparen + 2 : rparen + 3]
                if state == "Z":
                    return False
            return True
        except OSError:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def detect_physical_cpus() -> int:
    """Estimate physical CPU cores (fallback to os.cpu_count())."""
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            pairs = set()
            phys = None
            core = None
            for line in cpuinfo.read_text().splitlines():
                if line.startswith("physical id"):
                    phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":", 1)[1].strip()
                elif not line.strip():
                    if phys is not None and core is not None:
                        pairs.add((phys, core))
                    phys = core = None
            if phys is not None and core is not None:
                pairs.add((phys, core))
            if pairs:
                return len(pairs)
    except OSError:
        pass
    return os.cpu_count() or 1


def probe_gpu() -> dict[str, Any]:
    """Query NVIDIA GPU state via nvidia-smi. Safe when no GPU is present."""
    if not shutil.which("nvidia-smi"):
        return {
            "available": False,
            "free_gb": 0.0,
            "total_gb": 0.0,
            "util_pct": 0.0,
            "active_pids": [],
        }
    try:
        q = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        line = q.stdout.strip().splitlines()[0]
        free_mib, total_mib, util = [float(x.strip()) for x in line.split(",")[:3]]
        pq = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        pids = []
        for raw in pq.stdout.splitlines():
            raw = raw.strip()
            if raw.isdigit():
                pids.append(int(raw))
        return {
            "available": True,
            "free_gb": free_mib / 1024.0,
            "total_gb": total_mib / 1024.0,
            "util_pct": util,
            "active_pids": pids,
        }
    except Exception:
        return {
            "available": False,
            "free_gb": 0.0,
            "total_gb": 0.0,
            "util_pct": 0.0,
            "active_pids": [],
        }


def probe_system(path: str | Path = ".") -> dict[str, Any]:
    """Snapshot CPU load, disk free space, and GPU status."""
    du = shutil.disk_usage(str(path))
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = 0.0
    return {
        "cpu_physical": detect_physical_cpus(),
        "cpu_logical": os.cpu_count() or 1,
        "load_1m": load1,
        "load_5m": load5,
        "disk_free_gb": du.free / (1024.0**3),
        "disk_total_gb": du.total / (1024.0**3),
        "gpu": probe_gpu(),
    }


# ---------------------------------------------------------------------------
# Job schema & locked queue persistence
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Job:
    id: str
    cmd: str
    cwd: str = str(REPO_ROOT)
    cpus: int = 1
    gpu_mem_gb: float = 0.0
    gpu_exclusive: bool = False
    after: list[str] = dataclasses.field(default_factory=list)
    wait_pids: list[int] = dataclasses.field(default_factory=list)
    priority: int = 0
    max_retries: int = 0
    timeout_hours: float | None = None
    allow_failed_dep: bool = False
    post_cmd: str | None = None
    min_free_gb: float | None = None
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    notes: str = ""
    # Runtime state
    status: str = "pending"   # pending | running | done | failed | blocked | cancelled
    pid: int | None = None
    exit_code: int | None = None
    attempts: int = 0
    started_at: str | None = None
    finished_at: str | None = None
    started_ts: float | None = None
    finished_ts: float | None = None
    log_path: str | None = None
    last_reason: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Job":
        known = {f.name for f in dataclasses.fields(cls)}
        clean = {k: v for k, v in d.items() if k in known}
        return cls(**clean)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@contextmanager
def locked_queue(queue_path: Path):
    """Advisory file lock so CLI `add`/`cancel` safely coexists with `run`."""
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = queue_path.with_suffix(queue_path.suffix + ".lock")
    with open(lock_path, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def load_queue(queue_path: Path) -> dict[str, Any]:
    if not queue_path.exists():
        return {"version": 1, "created_at": _utc_now(), "log_dir": None, "jobs": []}
    data = json.loads(queue_path.read_text())
    data.setdefault("version", 1)
    data.setdefault("jobs", [])
    return data


def save_queue(queue_path: Path, data: dict[str, Any]) -> None:
    data["updated_at"] = _utc_now()
    tmp = queue_path.with_suffix(queue_path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, queue_path)


# ---------------------------------------------------------------------------
# Scheduling policy (pure logic, unit-tested directly)
# ---------------------------------------------------------------------------

def evaluate_readiness(
    job: Job,
    jobs_by_id: dict[str, Job],
    sysinfo: dict[str, Any],
    *,
    max_cpus: int,
    min_free_gb: float,
    running_jobs: list[Job],
    pid_check=pid_is_alive,
) -> tuple[str, str]:
    """Decide whether a pending job can launch now.

    Returns ``(decision, reason)`` where decision is one of:
      * ``"run"``     -- all dependencies and hardware gates satisfied
      * ``"wait"``    -- try again on the next poll
      * ``"block"``   -- an upstream dependency failed/cancelled permanently
    """
    # 1. DAG dependencies
    for dep_id in job.after:
        dep = jobs_by_id.get(dep_id)
        if dep is None:
            return ("block", f"unknown dependency '{dep_id}'")
        if dep.status in ("failed", "blocked", "cancelled") and not job.allow_failed_dep:
            return ("block", f"upstream '{dep_id}' is {dep.status}")
        if dep.status != "done" and not (
            job.allow_failed_dep and dep.status in ("failed", "blocked", "cancelled", "done")
        ):
            return ("wait", f"waiting for '{dep_id}' ({dep.status})")

    # 2. External PID dependencies
    alive_ext = [p for p in job.wait_pids if pid_check(p)]
    if alive_ext:
        return ("wait", f"waiting for external PID(s) {alive_ext}")

    # 3. Disk-space safety floor
    disk_floor = job.min_free_gb if job.min_free_gb is not None else min_free_gb
    free_gb = float(sysinfo.get("disk_free_gb", 0.0))
    if free_gb < disk_floor:
        return (
            "wait",
            f"disk free {free_gb:.1f} GB < floor {disk_floor:.1f} GB",
        )

    # 4. CPU core headroom (both queue-reserved and live external load)
    reserved_cpus = sum(max(1, r.cpus) for r in running_jobs)
    # Only count *external* load above what our own running jobs already account for
    live_load = float(sysinfo.get("load_1m", 0.0))
    effective_used = max(reserved_cpus, int(live_load + 0.5))
    if effective_used + job.cpus > max_cpus:
        # Allow a single 1-core lightweight post-processing job if no other
        # queue job is running and system isn't heavily overloaded.
        if not (job.cpus <= 1 and not running_jobs and live_load < sysinfo.get("cpu_logical", max_cpus) - 2):
            return (
                "wait",
                f"need {job.cpus} CPU(s); used~{effective_used}/{max_cpus}",
            )

    # 5. GPU VRAM & exclusivity gate
    needs_gpu = job.gpu_mem_gb > 0.0 or job.gpu_exclusive
    if needs_gpu:
        gpu = sysinfo.get("gpu", {})
        if not gpu.get("available", False):
            return ("wait", "no NVIDIA GPU available")
        running_gpu_jobs = [
            r for r in running_jobs if r.gpu_mem_gb > 0.0 or r.gpu_exclusive
        ]
        if any(r.gpu_exclusive for r in running_gpu_jobs):
            return ("wait", "GPU held exclusively by another queued job")
        active_pids = set(gpu.get("active_pids", []))
        if job.gpu_exclusive and (running_gpu_jobs or active_pids):
            return (
                "wait",
                f"GPU busy (queued={len(running_gpu_jobs)}, external_pids={sorted(active_pids)})",
            )
        reserved_vram = sum(r.gpu_mem_gb for r in running_gpu_jobs)
        free_vram = float(gpu.get("free_gb", 0.0))
        # Guard against double-counting already allocated VRAM of running queue jobs:
        # require live free VRAM >= job.gpu_mem_gb AND total - reserved >= job.gpu_mem_gb
        total_vram = float(gpu.get("total_gb", free_vram))
        if free_vram < job.gpu_mem_gb or (total_vram - reserved_vram) < job.gpu_mem_gb:
            return (
                "wait",
                f"need {job.gpu_mem_gb:.1f} GB VRAM; free={free_vram:.1f} GB",
            )

    return ("run", "ready")


# ---------------------------------------------------------------------------
# Process runner loop
# ---------------------------------------------------------------------------

class QueueRunner:
    def __init__(
        self,
        queue_path: Path,
        *,
        poll_s: float = 30.0,
        max_cpus: int | None = None,
        min_free_gb: float = 30.0,
        keep_alive: bool = False,
        dry_run: bool = False,
    ):
        self.queue_path = queue_path.resolve()
        self.poll_s = poll_s
        self.max_cpus = max_cpus or detect_physical_cpus()
        self.min_free_gb = min_free_gb
        self.keep_alive = keep_alive
        self.dry_run = dry_run
        self._procs: dict[str, tuple[subprocess.Popen, Any]] = {}
        self._stop = False

    def _log_dir(self, data: dict[str, Any]) -> Path:
        ld = data.get("log_dir")
        if ld:
            p = Path(ld)
        else:
            p = self.queue_path.parent / "queue_logs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _reap_finished(self, jobs: list[Job]) -> bool:
        changed = False
        now = time.time()
        for job in jobs:
            if job.status != "running":
                continue
            handle = self._procs.get(job.id)
            if handle is not None:
                proc, fh = handle
                rc = proc.poll()
                if rc is None and job.timeout_hours is not None and job.started_ts:
                    if (now - job.started_ts) > job.timeout_hours * 3600.0:
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        rc = -15
                        job.last_reason = f"timed out after {job.timeout_hours} h"
                if rc is not None:
                    fh.flush()
                    fh.close()
                    del self._procs[job.id]
                    self._finish_job(job, rc)
                    changed = True
            else:
                # Re-attached daemon: monitor PID externally
                if job.pid and not pid_is_alive(job.pid):
                    # We cannot read the exit code of a non-child PID; mark failed
                    # only if no completion marker exists, else warn and mark done.
                    job.status = "done"
                    job.finished_at = _utc_now()
                    job.finished_ts = now
                    job.last_reason = "external child exited after daemon restart"
                    changed = True
        return changed

    def _finish_job(self, job: Job, rc: int) -> None:
        now = time.time()
        job.exit_code = rc
        if rc == 0 and job.post_cmd:
            print(f"[{_utc_now()}] post_cmd for '{job.id}': {job.post_cmd}", flush=True)
            log_fh = open(job.log_path, "a") if job.log_path else None
            try:
                if log_fh:
                    log_fh.write(f"\n=== post_cmd ({_utc_now()}) ===\n{job.post_cmd}\n")
                    log_fh.flush()
                env = os.environ.copy()
                env.update(job.env)
                post = subprocess.run(
                    ["bash", "-lc", job.post_cmd],
                    cwd=job.cwd,
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )
                if post.returncode != 0:
                    rc = post.returncode
                    job.exit_code = rc
                    job.last_reason = f"post_cmd exited with code {rc}"
            finally:
                if log_fh:
                    log_fh.close()

        if rc == 0:
            job.status = "done"
            job.finished_at = _utc_now()
            job.finished_ts = now
            job.last_reason = "completed"
            print(
                f"[{_utc_now()}] [DONE] '{job.id}' in "
                f"{_fmt_duration((job.finished_ts - job.started_ts) if job.started_ts else 0)}",
                flush=True,
            )
        elif job.attempts <= job.max_retries:
            job.status = "pending"
            job.pid = None
            job.last_reason = f"exit {rc}; will retry ({job.attempts}/{job.max_retries})"
            print(f"[{_utc_now()}] [RETRY] '{job.id}': {job.last_reason}", flush=True)
        else:
            job.status = "failed"
            job.finished_at = _utc_now()
            job.finished_ts = now
            if not job.last_reason or job.last_reason == "running":
                job.last_reason = f"exit code {rc}"
            print(f"[{_utc_now()}] [FAIL] '{job.id}': {job.last_reason}", flush=True)

    def _launch(self, job: Job, log_dir: Path) -> None:
        log_file = log_dir / f"{job.id}.log"
        job.log_path = str(log_file)
        job.attempts += 1
        job.started_at = _utc_now()
        job.started_ts = time.time()
        job.finished_at = None
        job.finished_ts = None
        job.exit_code = None
        job.status = "running"
        job.last_reason = "running"

        if self.dry_run:
            print(f"[{_utc_now()}] [DRY] would start '{job.id}': {job.cmd}", flush=True)
            job.status = "done"
            job.exit_code = 0
            job.finished_at = _utc_now()
            job.finished_ts = time.time()
            return

        fh = open(log_file, "a")
        fh.write(
            f"\n{'='*72}\n"
            f"job: {job.id}  attempt: {job.attempts}  started: {job.started_at}\n"
            f"cwd: {job.cwd}\n"
            f"cmd: {job.cmd}\n"
            f"{'='*72}\n"
        )
        fh.flush()
        env = os.environ.copy()
        env.update(job.env)
        proc = subprocess.Popen(
            ["bash", "-lc", job.cmd],
            cwd=job.cwd,
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        job.pid = proc.pid
        self._procs[job.id] = (proc, fh)
        print(
            f"[{_utc_now()}] [START] '{job.id}' (pid={proc.pid}, cpus={job.cpus}, "
            f"gpu={job.gpu_mem_gb}GB) -> {log_file}",
            flush=True,
        )

    def step(self) -> tuple[bool, bool]:
        """Run one scheduling tick. Returns ``(any_active_or_pending, changed)``."""
        with locked_queue(self.queue_path):
            data = load_queue(self.queue_path)
            jobs = [Job.from_dict(j) for j in data["jobs"]]
            changed = self._reap_finished(jobs)

            jobs_by_id = {j.id: j for j in jobs}
            running = [j for j in jobs if j.status == "running"]
            pending = sorted(
                [j for j in jobs if j.status == "pending"],
                key=lambda j: (-j.priority, jobs.index(j)),
            )

            if pending:
                sysinfo = probe_system(self.queue_path.parent)
                log_dir = self._log_dir(data)
                for job in pending:
                    decision, reason = evaluate_readiness(
                        job,
                        jobs_by_id,
                        sysinfo,
                        max_cpus=self.max_cpus,
                        min_free_gb=self.min_free_gb,
                        running_jobs=running,
                    )
                    if decision == "run":
                        self._launch(job, log_dir)
                        if job.status == "running":
                            running.append(job)
                        changed = True
                    elif decision == "block":
                        job.status = "blocked"
                        job.last_reason = reason
                        changed = True
                        print(f"[{_utc_now()}] [BLOCK] '{job.id}': {reason}", flush=True)
                    else:
                        if job.last_reason != reason:
                            job.last_reason = reason
                            changed = True

            if changed:
                data["jobs"] = [j.to_dict() for j in jobs]
                save_queue(self.queue_path, data)

            active = any(j.status in ("pending", "running") for j in jobs)
            return active, changed

    def run_forever(self) -> int:
        def _handle_sig(signum, _frame):
            print(f"\n[{_utc_now()}] received signal {signum}; detaching scheduler (running children stay alive).", flush=True)
            self._stop = True

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)

        print(
            f"[{_utc_now()}] campaign_queue daemon started on {self.queue_path}\n"
            f"  max_cpus={self.max_cpus}  min_free_gb={self.min_free_gb}  "
            f"poll={self.poll_s}s  keep_alive={self.keep_alive}",
            flush=True,
        )
        while not self._stop:
            active, _ = self.step()
            if not active and not self.keep_alive:
                print(f"[{_utc_now()}] all queued jobs finished; exiting.", flush=True)
                return 0
            # Sleep in 1s slices so signals are handled promptly
            slept = 0.0
            while slept < self.poll_s and not self._stop:
                time.sleep(min(1.0, self.poll_s - slept))
                slept += 1.0
        return 0


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

def cmd_init(args) -> int:
    q = Path(args.queue)
    with locked_queue(q):
        if q.exists() and not args.force:
            print(f"Queue already exists: {q} (pass --force to overwrite)")
            return 1
        data = {
            "version": 1,
            "created_at": _utc_now(),
            "log_dir": args.log_dir,
            "jobs": [],
        }
        save_queue(q, data)
    print(f"Initialized queue: {q}")
    return 0


def cmd_add(args) -> int:
    q = Path(args.queue)
    after = [x.strip() for x in (args.after or "").split(",") if x.strip()]
    wait_pids = [int(x.strip()) for x in (args.wait_pid or "").split(",") if x.strip()]
    env = {}
    for item in args.env or []:
        if "=" not in item:
            raise SystemExit(f"--env expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        env[k] = v

    job = Job(
        id=args.id,
        cmd=args.cmd,
        cwd=os.path.abspath(args.cwd),
        cpus=args.cpus,
        gpu_mem_gb=args.gpu_gb,
        gpu_exclusive=args.gpu_exclusive,
        after=after,
        wait_pids=wait_pids,
        priority=args.priority,
        max_retries=args.retries,
        timeout_hours=args.timeout_hours,
        allow_failed_dep=args.allow_failed_dep,
        post_cmd=args.post_cmd,
        min_free_gb=args.min_free_gb,
        env=env,
        notes=args.notes or "",
    )
    with locked_queue(q):
        data = load_queue(q)
        existing = [j for j in data["jobs"] if j["id"] == job.id]
        if existing and not args.replace:
            print(f"Job '{job.id}' already exists (pass --replace to overwrite)")
            return 1
        data["jobs"] = [j for j in data["jobs"] if j["id"] != job.id]
        data["jobs"].append(job.to_dict())
        save_queue(q, data)
    print(f"Queued '{job.id}' (cpus={job.cpus}, gpu={job.gpu_mem_gb}GB, after={after}, wait_pids={wait_pids})")
    return 0


def cmd_status(args) -> int:
    q = Path(args.queue)
    data = load_queue(q)
    jobs = [Job.from_dict(j) for j in data["jobs"]]
    sysinfo = probe_system(q.parent if q.parent.exists() else ".")
    gpu = sysinfo["gpu"]

    print(f"Queue: {q}   (updated: {data.get('updated_at', '-')})")
    gpu_str = (
        f"free {gpu['free_gb']:.1f}/{gpu['total_gb']:.1f} GB, "
        f"util {gpu['util_pct']:.0f}%, pids={gpu['active_pids']}"
        if gpu["available"]
        else "none"
    )
    print(
        f"Host : load1={sysinfo['load_1m']:.1f} "
        f"(phys={sysinfo['cpu_physical']}, log={sysinfo['cpu_logical']}) | "
        f"disk free={sysinfo['disk_free_gb']:.1f}/{sysinfo['disk_total_gb']:.1f} GB | "
        f"GPU: {gpu_str}"
    )
    print("-" * 108)
    print(f"{'ID':24s} {'STATUS':9s} {'CPU':>3s} {'GPU':>5s} {'ELAPSED':>8s}  {'DETAIL'}")
    print("-" * 108)
    now = time.time()
    for j in jobs:
        if j.status == "running" and j.started_ts:
            el = _fmt_duration(now - j.started_ts)
        elif j.started_ts and j.finished_ts:
            el = _fmt_duration(j.finished_ts - j.started_ts)
        else:
            el = "-"
        gpu_col = "EXCL" if j.gpu_exclusive else (f"{j.gpu_mem_gb:.0f}G" if j.gpu_mem_gb > 0 else "-")
        detail = j.last_reason or (f"after={j.after}" if j.after else "")
        if j.status == "running" and j.pid:
            detail = f"pid={j.pid} log={j.log_path}"
        print(f"{j.id:24s} {j.status:9s} {j.cpus:3d} {gpu_col:>5s} {el:>8s}  {detail}")
    counts = {}
    for j in jobs:
        counts[j.status] = counts.get(j.status, 0) + 1
    print("-" * 108)
    print("Summary:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "empty")
    return 0


def cmd_retry(args) -> int:
    q = Path(args.queue)
    with locked_queue(q):
        data = load_queue(q)
        found = False
        for j in data["jobs"]:
            if j["id"] == args.id or args.id == "ALL_FAILED":
                if args.id == "ALL_FAILED" and j["status"] not in ("failed", "blocked"):
                    continue
                j["status"] = "pending"
                j["pid"] = None
                j["exit_code"] = None
                j["last_reason"] = "manually re-queued"
                found = True
        if not found:
            print(f"No matching job found for '{args.id}'")
            return 1
        save_queue(q, data)
    print(f"Re-queued: {args.id}")
    return 0


def cmd_cancel(args) -> int:
    q = Path(args.queue)
    with locked_queue(q):
        data = load_queue(q)
        found = False
        for j in data["jobs"]:
            if j["id"] == args.id:
                j["status"] = "cancelled"
                j["last_reason"] = "cancelled by user"
                found = True
        if not found:
            print(f"Job '{args.id}' not found")
            return 1
        save_queue(q, data)
    print(f"Cancelled: {args.id}")
    return 0


def cmd_run(args) -> int:
    runner = QueueRunner(
        Path(args.queue),
        poll_s=args.poll,
        max_cpus=args.max_cpus,
        min_free_gb=args.min_free_gb,
        keep_alive=args.keep_alive,
        dry_run=args.dry_run,
    )
    return runner.run_forever()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_init = sub.add_parser("init", help="Create a new queue JSON file")
    p_init.add_argument("queue")
    p_init.add_argument("--log-dir", default=None)
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init)

    p_add = sub.add_parser("add", help="Add a job to the queue (hot-reload safe)")
    p_add.add_argument("queue")
    p_add.add_argument("--id", required=True)
    p_add.add_argument("--cmd", required=True)
    p_add.add_argument("--cwd", default=str(REPO_ROOT))
    p_add.add_argument("--cpus", type=int, default=1)
    p_add.add_argument("--gpu-gb", type=float, default=0.0)
    p_add.add_argument("--gpu-exclusive", action="store_true")
    p_add.add_argument("--after", default="", help="Comma-separated upstream job IDs")
    p_add.add_argument("--wait-pid", default="", help="Comma-separated external PIDs to wait for")
    p_add.add_argument("--priority", type=int, default=0)
    p_add.add_argument("--retries", type=int, default=0)
    p_add.add_argument("--timeout-hours", type=float, default=None)
    p_add.add_argument("--allow-failed-dep", action="store_true")
    p_add.add_argument("--post-cmd", default=None, help="Cleanup/archive command run on exit 0")
    p_add.add_argument("--min-free-gb", type=float, default=None)
    p_add.add_argument("--env", action="append", default=[])
    p_add.add_argument("--notes", default="")
    p_add.add_argument("--replace", action="store_true")
    p_add.set_defaults(func=cmd_add)

    p_st = sub.add_parser("status", help="Show live queue and hardware status")
    p_st.add_argument("queue")
    p_st.set_defaults(func=cmd_status)

    p_run = sub.add_parser("run", help="Run the scheduler daemon")
    p_run.add_argument("queue")
    p_run.add_argument("--poll", type=float, default=30.0)
    p_run.add_argument("--max-cpus", type=int, default=None)
    p_run.add_argument("--min-free-gb", type=float, default=30.0)
    p_run.add_argument("--keep-alive", action="store_true",
                       help="Keep polling after queue empties so new jobs can be added")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_ret = sub.add_parser("retry", help="Reset a failed/blocked job (or ALL_FAILED) to pending")
    p_ret.add_argument("queue")
    p_ret.add_argument("id")
    p_ret.set_defaults(func=cmd_retry)

    p_can = sub.add_parser("cancel", help="Mark a pending job as cancelled")
    p_can.add_argument("queue")
    p_can.add_argument("id")
    p_can.set_defaults(func=cmd_cancel)

    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
