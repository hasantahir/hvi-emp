"""Tests for scripts/campaign_queue.py resource-aware DAG scheduler."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "campaign_queue.py"
_SPEC = importlib.util.spec_from_file_location("campaign_queue", _SCRIPT)
cq = importlib.util.module_from_spec(_SPEC)
sys.modules["campaign_queue"] = cq
_SPEC.loader.exec_module(cq)


def _sysinfo(*, load_1m=0.0, disk_free_gb=200.0, gpu_free_gb=30.0,
             gpu_total_gb=32.0, gpu_pids=None, gpu_avail=True):
    return {
        "cpu_physical": 24,
        "cpu_logical": 48,
        "load_1m": load_1m,
        "load_5m": load_1m,
        "disk_free_gb": disk_free_gb,
        "disk_total_gb": 500.0,
        "gpu": {
            "available": gpu_avail,
            "free_gb": gpu_free_gb,
            "total_gb": gpu_total_gb,
            "util_pct": 0.0 if not gpu_pids else 90.0,
            "active_pids": list(gpu_pids or []),
        },
    }


def test_dag_dependency_waits_and_blocks_on_failure():
    a = cq.Job(id="a", cmd="true", status="running")
    b = cq.Job(id="b", cmd="true", after=["a"])
    by_id = {"a": a, "b": b}

    dec, reason = cq.evaluate_readiness(
        b, by_id, _sysinfo(), max_cpus=24, min_free_gb=20.0, running_jobs=[a]
    )
    assert dec == "wait" and "'a'" in reason

    a.status = "failed"
    dec, reason = cq.evaluate_readiness(
        b, by_id, _sysinfo(), max_cpus=24, min_free_gb=20.0, running_jobs=[]
    )
    assert dec == "block" and "failed" in reason

    c = cq.Job(id="c", cmd="true", after=["b"], allow_failed_dep=True)
    b.status = "blocked"
    dec, _ = cq.evaluate_readiness(
        c, {"a": a, "b": b, "c": c}, _sysinfo(),
        max_cpus=24, min_free_gb=20.0, running_jobs=[]
    )
    assert dec == "run"

    a.status = "done"
    b.status = "pending"
    dec, _ = cq.evaluate_readiness(
        b, by_id, _sysinfo(), max_cpus=24, min_free_gb=20.0, running_jobs=[]
    )
    assert dec == "run"


def test_external_wait_pids_gate():
    j = cq.Job(id="handoff", cmd="true", wait_pids=[12345, 67890])
    dec, reason = cq.evaluate_readiness(
        j, {"handoff": j}, _sysinfo(), max_cpus=24, min_free_gb=20.0,
        running_jobs=[], pid_check=lambda p: p == 12345
    )
    assert dec == "wait" and "12345" in reason

    dec, _ = cq.evaluate_readiness(
        j, {"handoff": j}, _sysinfo(), max_cpus=24, min_free_gb=20.0,
        running_jobs=[], pid_check=lambda _p: False
    )
    assert dec == "run"


def test_disk_floor_and_gpu_exclusivity_gates():
    j = cq.Job(id="pic", cmd="true", cpus=2, gpu_mem_gb=20.0, gpu_exclusive=True)

    # Low disk pauses launch
    dec, reason = cq.evaluate_readiness(
        j, {"pic": j}, _sysinfo(disk_free_gb=5.0),
        max_cpus=24, min_free_gb=30.0, running_jobs=[]
    )
    assert dec == "wait" and "disk free" in reason

    # External GPU process blocks exclusive GPU job
    dec, reason = cq.evaluate_readiness(
        j, {"pic": j}, _sysinfo(gpu_pids=[99999]),
        max_cpus=24, min_free_gb=30.0, running_jobs=[]
    )
    assert dec == "wait" and "GPU busy" in reason

    # Free GPU & disk allows launch
    dec, _ = cq.evaluate_readiness(
        j, {"pic": j}, _sysinfo(gpu_free_gb=28.0, gpu_pids=[]),
        max_cpus=24, min_free_gb=30.0, running_jobs=[]
    )
    assert dec == "run"


def test_cpu_headroom_respects_external_load():
    j = cq.Job(id="m2c_2", cmd="true", cpus=24)
    dec, reason = cq.evaluate_readiness(
        j, {"m2c_2": j}, _sysinfo(load_1m=24.0),
        max_cpus=24, min_free_gb=20.0, running_jobs=[]
    )
    assert dec == "wait" and "CPU" in reason

    dec, _ = cq.evaluate_readiness(
        j, {"m2c_2": j}, _sysinfo(load_1m=0.2),
        max_cpus=24, min_free_gb=20.0, running_jobs=[]
    )
    assert dec == "run"


def test_end_to_end_dag_execution_and_post_cmd(tmp_path, monkeypatch):
    q = tmp_path / "queue.json"
    marker = tmp_path / "order.txt"
    post_marker = tmp_path / "post.txt"

    # Keep the test independent of host CPU load / disk space on CI runners.
    monkeypatch.setattr(cq, "probe_system", lambda *_a, **_kw: _sysinfo(load_1m=0.0))

    assert cq.main(["init", str(q)]) == 0
    assert cq.main([
        "add", str(q), "--id", "step1", "--cwd", str(tmp_path),
        "--cpus", "1",
        "--cmd", f"echo step1 >> {marker}",
        "--post-cmd", f"echo post1 >> {post_marker}",
    ]) == 0
    assert cq.main([
        "add", str(q), "--id", "step2", "--cwd", str(tmp_path),
        "--cpus", "1", "--after", "step1",
        "--cmd", f"echo step2 >> {marker}",
    ]) == 0

    runner = cq.QueueRunner(q, poll_s=0.1, max_cpus=8, min_free_gb=0.0)
    deadline = time.time() + 15.0
    while time.time() < deadline:
        active, _ = runner.step()
        if not active:
            break
        time.sleep(0.1)

    data = cq.load_queue(q)
    statuses = {j["id"]: j["status"] for j in data["jobs"]}
    assert statuses == {"step1": "done", "step2": "done"}
    assert marker.read_text().splitlines() == ["step1", "step2"]
    assert post_marker.read_text().splitlines() == ["post1"]


def test_picongpu_probes_only_flag():
    from hvi_emp.solvers.picongpu_stage3 import PIConGPUConfig, write_file_output_param

    cfg = PIConGPUConfig(n_e0=1e16, T_eV=2.0, probes_only=True)
    out = write_file_output_param(cfg)
    assert "using FileOutputParticles = MakeSeq_t<Probes>;" in out
    assert "PIC_Electrons" not in out
