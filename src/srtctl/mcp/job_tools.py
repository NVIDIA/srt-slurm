# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Job lifecycle tools for the srtctl MCP server: submit, watch, read logs, cancel.

Unlike the schema tools in :mod:`srtctl.mcp.spec_tools`, these run where Slurm
is: the MCP server has to be started on a login node of the target cluster, in
a checkout with its ``srtslurm.yaml``. Each tool is a thin layer over the same
commands an operator would type (``srtctl apply --json``, ``sacct``, ``squeue``,
``scancel``) plus the job's output directory, so what an agent sees is what the
CLI and the log directory say.

Output directories follow ``srtctl apply``: an explicit ``output_dir`` argument,
else ``output_dir`` from ``srtslurm.yaml``, else ``<srtctl_root>/outputs``.

When ``target`` or ``default_target`` in ``srtslurm.yaml`` names an SSH machine, ``submit_job`` starts the job
there and returns its ``ssh-<id>``. Slurm does not know that job and its files are not here, so the
other tools answer with the ``srtctl remote`` command to run instead.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from srtctl.core.config import get_srtslurm_setting, selected_target
from srtctl.runtime_scripts.ssh_job import is_job_id as is_ssh_job_id

SLURM_TIMEOUT_SECONDS = 30
SUBMIT_TIMEOUT_SECONDS = 600
SACCT_FIELDS = ("JobID", "JobName", "State", "Elapsed", "ExitCode", "NodeList", "Start", "End")
SQUEUE_FORMAT = "%i|%j|%T|%M|%N|%r"


def _srtctl_command() -> list[str]:
    """The srtctl CLI of this interpreter's environment (not whatever is first on PATH)."""
    sibling = Path(sys.executable).with_name("srtctl")
    if sibling.exists():
        return [str(sibling)]
    found = shutil.which("srtctl")
    if found:
        return [found]
    return [sys.executable, "-m", "srtctl.cli.submit"]


def _run(command: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)


def outputs_dir(output_dir: str | None = None) -> Path:
    """Where ``srtctl apply`` writes ``<job_id>/`` directories, resolved the way the CLI does."""
    if output_dir:
        return Path(os.path.expandvars(output_dir)).expanduser().resolve()
    configured = get_srtslurm_setting("output_dir")
    if configured:
        return Path(os.path.expandvars(str(configured))).expanduser().resolve()
    root = get_srtslurm_setting("srtctl_root")
    base = Path(str(root)) if root else Path(__file__).resolve().parents[3]
    return (base / "outputs").resolve()


def _use_srtctl_remote(action: str, job_id: str = "") -> dict[str, Any]:
    """The answer for a job on an SSH target: the ``srtctl remote`` command that does what was asked."""
    command = ["srtctl", "remote", action, *([job_id] if job_id else [])]
    subject = f"{job_id} is a job" if job_id else "the default target is an SSH machine, so jobs run"
    return {
        "ok": False,
        "error": f"{subject} on the SSH target, not in Slurm; run `{' '.join(command)}`, with the `--target` it was "
        "submitted with, if any",
        "command": command,
    }


def _job_dir(job_id: str, output_dir: str | None) -> Path:
    if not str(job_id).isdigit():
        raise ValueError(f"job_id must be a Slurm job id, got {job_id!r}")
    return outputs_dir(output_dir) / str(job_id)


def _apply_records(stdout: str) -> list[dict[str, Any]]:
    """The JSON records among the lines ``srtctl apply --json`` printed."""
    records = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _accepted_ids(records: list[dict[str, Any]]) -> list[str]:
    """IDs of the accepted jobs: Slurm's, or ``ssh-<id>`` for one started on an SSH target."""
    return [r.get("slurm_job_id") or r["ssh_job_id"] for r in records if r.get("status") == "accepted"]


def submit_job(
    config_path: str,
    *,
    set_overrides: list[str] | None = None,
    unset: list[str] | None = None,
    tags: list[str] | None = None,
    serve_only: bool = False,
    output_dir: str | None = None,
    target: str | None = None,
) -> dict[str, Any]:
    """Submit a recipe with ``srtctl apply -y --json`` and return the submitted records.

    ``set_overrides`` are ``KEY=VALUE`` entries (the CLI's ``--set``), ``unset``
    the keys to drop (``--unset``). The record carries ``slurm_job_id``,
    ``output_dir``, ``metadata_path``, and ``applied_overrides``. ``target`` is the CLI's
    ``--target``. On an SSH target the record carries ``ssh_job_id``, ``ssh_host``, ``output_dir``
    and ``log_file`` (paths on that machine) instead, and the result has a ``next`` hint.
    """
    path = Path(config_path).expanduser()
    if not path.exists():
        return {"ok": False, "error": f"recipe not found: {path}"}
    command = [*_srtctl_command(), "apply", "-f", str(path), "-y", "--json"]
    for item in set_overrides or []:
        command += ["--set", item]
    for key in unset or []:
        command += ["--unset", key]
    if tags:
        command += ["--tags", ",".join(tags)]
    if serve_only:
        command.append("--serve-only")
    if target:
        command += ["--target", target]
    if output_dir:
        command += ["-o", output_dir]
    try:
        result = _run(command, timeout=SUBMIT_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        # On POSIX the output captured before the timeout arrives as bytes even with text=True.
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout or ""
        records = _apply_records(stdout)
        return {
            "ok": False,
            "error": (
                f"srtctl apply did not return within {SUBMIT_TIMEOUT_SECONDS}s and was stopped; "
                "`accepted` lists the job IDs it printed, and a job accepted after the last one may be missing"
            ),
            "errors": [r for r in records if r.get("status") == "error"],
            "accepted": _accepted_ids(records),
            "command": command,
        }
    records = _apply_records(result.stdout)
    if result.returncode != 0 or not records:
        return {
            "ok": False,
            "error": "srtctl apply failed" if result.returncode != 0 else "srtctl apply printed no submission record",
            "exit_code": result.returncode,
            "errors": [r for r in records if r.get("status") == "error"],
            "accepted": _accepted_ids(records),
            "stdout": result.stdout[-4000:],
            "stderr": result.stderr[-4000:],
            "command": command,
        }
    over_ssh = [r for r in records if r.get("status") == "accepted" and "ssh_job_id" in r]
    if over_ssh:
        name = over_ssh[0].get("target") or target
        option = f" --target {shlex.quote(name)}" if name else ""
        return {
            "ok": True,
            "submissions": over_ssh,
            "next": "These jobs run on the SSH target; follow them with "
            f"`srtctl remote status|logs|stop|pull <ssh_job_id>{option}`",
            "command": command,
        }
    return {
        "ok": True,
        "submissions": [r for r in records if r.get("status") == "submitted"],
        "command": command,
    }


def dry_run(
    config_path: str,
    *,
    set_overrides: list[str] | None = None,
    unset: list[str] | None = None,
    target: str | None = None,
) -> dict[str, Any]:
    """Render a recipe with ``srtctl dry-run`` (sbatch script, services, mounts, env) without submitting.

    ``target`` is the CLI's ``--target``, as for ``submit_job``; nothing connects to it.
    """
    path = Path(config_path).expanduser()
    if not path.exists():
        return {"ok": False, "error": f"recipe not found: {path}"}
    command = [*_srtctl_command(), "dry-run", "-f", str(path)]
    for item in set_overrides or []:
        command += ["--set", item]
    for key in unset or []:
        command += ["--unset", key]
    if target:
        command += ["--target", target]
    try:
        result = _run(command, timeout=SUBMIT_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"srtctl dry-run did not return within {SUBMIT_TIMEOUT_SECONDS}s"}
    return {
        "ok": result.returncode == 0,
        "exit_code": result.returncode,
        "output": result.stdout[-20000:],
        "stderr": result.stderr[-4000:],
        "command": command,
    }


def _sacct(job_id: str) -> dict[str, Any] | None:
    if shutil.which("sacct") is None:
        return None
    result = _run(
        ["sacct", "-j", job_id, "-X", "-n", "-P", f"--format={','.join(SACCT_FIELDS)}"],
        timeout=SLURM_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        return {"error": result.stderr.strip() or f"sacct exited {result.returncode}"}
    rows: list[dict[str, Any]] = [
        dict(zip((f.lower() for f in SACCT_FIELDS), parts[: len(SACCT_FIELDS)], strict=True))
        for parts in (line.split("|") for line in result.stdout.splitlines())
        if len(parts) >= len(SACCT_FIELDS) and parts[0] == job_id
    ]
    # A job shrunk by release_nodes_before_postprocess keeps one RESIZING record per resize, listed
    # before its current record (sacct prints every RESIZING duplicate, oldest first).
    current = [row for row in rows if not row["state"].startswith("RESIZING")]
    return (current or rows)[-1] if rows else None


def _tail(path: Path, lines: int) -> list[str]:
    try:
        content = path.read_text(errors="replace").splitlines()
    except OSError:
        return []
    return content[-lines:] if lines > 0 else content


def job_status(job_id: str, *, output_dir: str | None = None, tail: int = 20) -> dict[str, Any]:
    """Slurm accounting for a job plus what its output directory says: metadata, current stage, log tail.

    ``stage`` is the last ``[INFO]`` line of the sweep log, which names the phase
    the orchestrator is in (infra services, workers, frontend, benchmark, cleanup).
    """
    job_id = str(job_id)
    if is_ssh_job_id(job_id):
        return _use_srtctl_remote("status", job_id)
    job_dir = _job_dir(job_id, output_dir)
    status: dict[str, Any] = {"job_id": job_id, "output_dir": str(job_dir), "slurm": _sacct(job_id)}
    metadata_path = job_dir / f"{job_id}.json"
    if metadata_path.exists():
        try:
            status["metadata"] = json.loads(metadata_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            status["metadata_error"] = str(exc)
    sweep_log = job_dir / "logs" / f"sweep_{job_id}.log"
    if sweep_log.exists():
        lines = _tail(sweep_log, 0)
        status["sweep_log"] = str(sweep_log)
        status["sweep_log_tail"] = lines[-tail:]
        info = [line for line in lines if "[INFO]" in line]
        status["stage"] = info[-1] if info else None
        status["errors"] = [line for line in lines if "[ERROR]" in line][-10:]
    rollup = job_dir / "logs" / "benchmark-rollup.json"
    if rollup.exists():
        try:
            status["benchmark_rollup"] = json.loads(rollup.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            status["benchmark_rollup_error"] = str(exc)
    return status


def job_logs(job_id: str, *, name: str | None = None, tail: int = 200, output_dir: str | None = None) -> dict[str, Any]:
    """List a job's log files, or return the tail of one of them.

    Names are relative to ``<output_dir>/<job_id>/logs``: ``sweep_<id>.log`` (the
    orchestrator), ``<node>_<mode>_w<i>.out`` (workers), ``<node>_frontend_<i>.out``,
    ``service_<name>.out`` (etcd, nats, exporters, declared services),
    ``tachometer.out``, ``benchmark.out``.
    """
    job_id = str(job_id)
    if is_ssh_job_id(job_id):
        return _use_srtctl_remote("logs", job_id)
    logs_dir = _job_dir(job_id, output_dir) / "logs"
    if not logs_dir.is_dir():
        return {"ok": False, "error": f"no log directory at {logs_dir}"}
    if name is None:
        files = sorted(p for p in logs_dir.iterdir() if p.is_file())
        return {
            "ok": True,
            "logs_dir": str(logs_dir),
            "files": [{"name": p.name, "bytes": p.stat().st_size} for p in files],
        }
    target = (logs_dir / name).resolve()
    if logs_dir.resolve() not in target.parents:
        return {"ok": False, "error": f"{name!r} is outside the job's log directory"}
    if not target.is_file():
        return {"ok": False, "error": f"no such log: {target}"}
    return {"ok": True, "path": str(target), "tail": _tail(target, tail)}


def cancel_job(job_id: str) -> dict[str, Any]:
    """``scancel`` a job; srtctl's orchestrator handles the SIGTERM and stops every step it launched."""
    job_id = str(job_id)
    if is_ssh_job_id(job_id):
        return _use_srtctl_remote("stop", job_id)
    if not job_id.isdigit():
        return {"ok": False, "error": f"job_id must be a Slurm job id, got {job_id!r}"}
    if shutil.which("scancel") is None:
        return {"ok": False, "error": "scancel is not on PATH; run the MCP server on a Slurm login node"}
    result = _run(["scancel", job_id], timeout=SLURM_TIMEOUT_SECONDS)
    return {"ok": result.returncode == 0, "job_id": job_id, "stderr": result.stderr.strip()}


def list_jobs(user: str | None = None) -> dict[str, Any]:
    """Pending and running Slurm jobs of ``user`` (default: the current user) with state, elapsed, nodes."""
    if selected_target().ssh is not None:
        return _use_srtctl_remote("list")
    if shutil.which("squeue") is None:
        return {"ok": False, "error": "squeue is not on PATH; run the MCP server on a Slurm login node"}
    command = ["squeue", "-h", "-o", SQUEUE_FORMAT]
    command += ["-u", user] if user else ["--me"]
    result = _run(command, timeout=SLURM_TIMEOUT_SECONDS)
    if result.returncode != 0:
        return {"ok": False, "error": result.stderr.strip() or f"squeue exited {result.returncode}"}
    jobs = []
    for line in result.stdout.splitlines():
        parts = line.split("|")
        if len(parts) >= 6:
            jobs.append(
                {
                    "job_id": parts[0],
                    "name": parts[1],
                    "state": parts[2],
                    "elapsed": parts[3],
                    "nodes": parts[4],
                    "reason": parts[5],
                }
            )
    return {"ok": True, "jobs": jobs}
