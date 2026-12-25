# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``srtctl host``: the ``launcher: host`` jobs on this machine, and what killed ones left running."""

from __future__ import annotations

import argparse
import json
import math
import socket
from collections.abc import Sequence

from srtctl.core.host_lease import HostJob, clean_up_job, host_jobs, host_lease_holder
from srtctl.core.host_processes import ProcessState, ProcessStatus, check_processes

DEFAULT_GRACE_SECONDS = 10.0


def _seconds(text: str) -> float:
    seconds = float(text)
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("must be a number of seconds, 0 or more")
    return seconds


def add_commands(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="host_command", required=True)
    status = commands.add_parser("status", help="Show who holds this machine and the process groups of its host jobs")
    status.add_argument("--json", action="store_true", dest="json_output", help="Print a JSON object")
    cleanup = commands.add_parser(
        "cleanup", help="Stop the processes killed host jobs left; a running job and unverifiable processes are kept"
    )
    cleanup.add_argument("--job-id", metavar="ID", help="Clean up after this job only (default: every killed job)")
    cleanup.add_argument(
        "--force-timeout",
        type=_seconds,
        default=DEFAULT_GRACE_SECONDS,
        metavar="SECONDS",
        help=f"Seconds between SIGTERM and SIGKILL (default: {DEFAULT_GRACE_SECONDS:g})",
    )
    cleanup.add_argument("--dry-run", action="store_true", help="Print what would be stopped and signal nothing")


def _label(job: HostJob) -> str:
    return job.job_id or "(no ID)"


def _state(job: HostJob) -> str:
    return "running" if job.active else "killed"


def _print_json(holder: dict | None, jobs: Sequence[tuple[HostJob, Sequence[ProcessStatus]]]) -> None:
    rows = [
        {
            **job.metadata,
            "state": _state(job),
            "record": str(job.path),
            "processes": [
                {**status.record.to_json(), "state": status.state.value, "detail": status.detail} for status in statuses
            ],
        }
        for job, statuses in jobs
    ]
    lease = "active" if holder is not None else "idle"
    print(json.dumps({"hostname": socket.gethostname(), "lease": lease, "holder": holder, "jobs": rows}, indent=2))


def _status(json_output: bool) -> int:
    holder = host_lease_holder()
    jobs = [(job, check_processes(job.processes)) for job in host_jobs()]
    if json_output:
        _print_json(holder, jobs)
        return 0
    held = f"active, held by job {holder.get('job_id')} (pid {holder.get('pid')})" if holder is not None else "idle"
    print(f"Lease on {socket.gethostname()}: {held}")
    if not jobs:
        print("No host job is running, and no killed one left a record")
        return 0
    for job, statuses in jobs:
        started = job.metadata.get("started_at", "")
        print(f"\nJob {_label(job)}: {_state(job)} (pid {job.metadata.get('pid')}, started {started})")
        if not statuses:
            print("  no process groups")
            continue
        print(f"  {'STEP':<24}  {'PGID':>8}  {'STATUS':<12}  UNIT")
        for status in statuses:
            record = status.record
            unit = record.systemd_unit or "-"
            print(f"  {record.step_name:<24}  {record.pgid:>8}  {status.state.value:<12}  {unit}")
            if status.state is ProcessState.UNVERIFIABLE:
                print(f"    {status.detail}")
    if any(status.state is ProcessState.ALIVE for job, statuses in jobs if not job.active for status in statuses):
        print("\n`srtctl host cleanup` stops what killed jobs left running")
    return 0


def _print_skipped(job: HostJob, statuses: Sequence[ProcessStatus]) -> None:
    unverifiable = [status for status in statuses if status.state is ProcessState.UNVERIFIABLE]
    for status in unverifiable:
        print(f"Skipped {status.record.describe()} of job {_label(job)}, not verifiable as its own: {status.detail}")
    if unverifiable:
        print(
            "  Look at it with `ps -A -o pid,pgid,lstart,command`. If it is the job's, stop it yourself; if not, "
            f"delete {job.path}"
        )


def _cleanup(*, job_id: str | None, grace: float, dry_run: bool) -> int:
    jobs = [job for job in host_jobs() if job_id is None or job.job_id == job_id]
    killed = [job for job in jobs if not job.active]
    for job in jobs:
        if job.active:
            print(f"Kept job {_label(job)}: it is running (pid {job.metadata.get('pid')})")
    if not killed:
        print("Nothing to clean up" + (f" for job {job_id}" if job_id is not None else ""))
        # A running job named with --job-id was not cleaned up, which is what was asked for.
        return 1 if jobs and job_id is not None else 0
    complete = True
    for job in killed:
        before = check_processes(job.processes)
        after = before if dry_run else clean_up_job(job, grace=grace)
        for was, now in zip(before, after, strict=True):
            if was.state is not ProcessState.ALIVE:
                continue
            what = f"{was.record.describe()} of job {_label(job)}"
            if dry_run:
                print(f"Would stop {what}")
            elif now.state is ProcessState.DEAD:
                print(f"Stopped {what}")
            elif now.state is ProcessState.ALIVE:
                print(f"Could not stop {what}: {now.detail}")
        _print_skipped(job, after)
        if all(status.state is ProcessState.DEAD for status in after):
            print(f"{'Would remove' if dry_run else 'Removed'} the record of job {_label(job)}: nothing of it is left")
        elif not dry_run:
            complete = False
    return 0 if complete else 1


def run(args: argparse.Namespace) -> int:
    match args.host_command:
        case "status":
            return _status(args.json_output)
        case _:
            return _cleanup(job_id=args.job_id, grace=args.force_timeout, dry_run=args.dry_run)
