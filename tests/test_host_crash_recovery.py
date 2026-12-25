# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a SIGKILLed ``launcher: host`` job leaves running is found, and only that is stopped.

The jobs are real: a child process takes the lease, launches process groups and is killed.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from srtctl.cli import submit
from srtctl.contract.failures import FailureCode, SrtFailure
from srtctl.core import host_processes
from srtctl.core.host import HostLauncher, scope_options
from srtctl.core.host_lease import acquire_host_lease, clean_up_job, host_jobs, host_lease_holder, lease_path
from srtctl.core.host_processes import (
    ProcessRecord,
    ProcessState,
    check_processes,
    process_start_time,
    stop_processes,
)
from srtctl.core.launcher import JobClaim, LaunchSpec

ORCHESTRATOR = """
import json, sys, time
from pathlib import Path
from srtctl.core import host
from srtctl.core.launcher import JobClaim, LaunchSpec

options = json.loads(sys.argv[1])
logs = Path(options["logs"])
if not options["scoped"]:
    host.scope_options = lambda: None
launcher = host.HostLauncher()
launcher.begin_job(JobClaim(recipe_name="r", log_dir=logs, host_exclusive=options["exclusive"]))
pids = {}
for step, script in options["steps"].items():
    spec = LaunchSpec(command=["bash", "-c", script], step_name=step, output=str(logs / f"{step}.out"))
    pids[step] = launcher.launch(spec).pid
print(json.dumps(pids), flush=True)
time.sleep(300)
"""

SERVE = "sleep 300 & wait"


def _alive(pgid: int) -> bool:
    """Whether a group has a process that is not a zombie: nothing may reap an orphan in a container."""
    listing = subprocess.check_output(["ps", "-A", "-o", "pgid=", "-o", "stat="], text=True)
    return any(int(group) == pgid and not stat.startswith("Z") for group, stat in map(str.split, listing.splitlines()))


def _wait_for(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 15
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.05)


@dataclass
class Job:
    process: subprocess.Popen
    pids: dict[str, int]

    def crash(self) -> None:
        self.process.send_signal(signal.SIGKILL)
        self.process.wait(timeout=10)


@pytest.fixture
def start_job(tmp_path) -> Iterator[Callable[..., Job]]:
    """Starts an orchestrator in a process of its own; whatever a test leaves is killed after it."""
    jobs: list[Job] = []

    def start(job_id: str, *, exclusive: bool = True, scoped: bool = False, **steps: str) -> Job:
        logs = tmp_path / job_id
        logs.mkdir()
        options = {
            "logs": str(logs),
            "exclusive": exclusive,
            "scoped": scoped,
            "steps": steps or {"worker_0": SERVE},
        }
        process = subprocess.Popen(
            [sys.executable, "-c", ORCHESTRATOR, json.dumps(options)],
            env={**os.environ, "SRTCTL_JOB_ID": job_id},
            stdout=subprocess.PIPE,
            text=True,
        )
        assert process.stdout is not None
        jobs.append(Job(process, {}))
        jobs[-1].pids = json.loads(process.stdout.readline())
        return jobs[-1]

    yield start
    for job in jobs:
        with suppress(ProcessLookupError):
            job.crash()
        for pid in job.pids.values():
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)


@pytest.fixture
def srtctl(monkeypatch, capsys):
    def run(*args: str) -> tuple[int, str]:
        monkeypatch.setattr("sys.argv", ["srtctl", "host", *args])
        capsys.readouterr()
        with pytest.raises(SystemExit) as excinfo:
            submit.main()
        return int(excinfo.value.code or 0), capsys.readouterr().out

    return run


@pytest.fixture
def group() -> Iterator[Callable[..., subprocess.Popen]]:
    """Starts a process group that is this test's own child."""
    started: list[subprocess.Popen] = []

    def start(script: str = "sleep 300") -> subprocess.Popen:
        started.append(subprocess.Popen(["bash", "-c", script], start_new_session=True))
        return started[-1]

    yield start
    for process in started:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def _record(pid: int, **changes: object) -> ProcessRecord:
    record = ProcessRecord.from_process(pid, job_id="host-1", step_name="worker_0", systemd_unit=None)
    return replace(record, **changes)


def _job_file(job_id: str) -> Path:
    (job,) = (job for job in host_jobs() if job.job_id == job_id)
    return job.path


def _edit_records(path: Path, **changes: object) -> None:
    header, *records = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(line) + "\n" for line in [header, *({**r, **changes} for r in records)]))


class TestTracking:
    @pytest.fixture
    def host(self, monkeypatch, tmp_path) -> Iterator[HostLauncher]:
        monkeypatch.setattr("srtctl.core.host.scope_options", lambda: None)
        monkeypatch.setenv("SRTCTL_JOB_ID", "host-1")
        launcher = HostLauncher()
        launcher.begin_job(JobClaim(recipe_name="r", log_dir=tmp_path))
        yield launcher
        launcher._at_exit()

    def test_a_running_step_is_recorded_with_its_start_time(self, host, tmp_path):
        before = datetime.now(timezone.utc)
        proc = host.launch(LaunchSpec(command=["sleep", "60"], step_name="worker_0", output=str(tmp_path / "o")))
        (job,) = host_jobs()
        assert job.active and job.job_id == "host-1"
        (record,) = job.processes
        assert (record.job_id, record.step_name, record.pgid, record.pid) == ("host-1", "worker_0", proc.pid, proc.pid)
        assert record.systemd_unit is None and record.created_at.endswith("Z")
        assert record.started is not None and abs(record.started - before) < timedelta(seconds=5)

    def test_a_step_that_ended_is_no_longer_tracked(self, host, tmp_path):
        """Its ID can be another process's by the time the job crashes."""
        proc = host.launch(LaunchSpec(command=["true"], step_name="probe", output=str(tmp_path / "o")))
        proc.wait(timeout=10)
        assert host_jobs()[0].processes == ()

    def test_a_step_that_ended_before_it_was_recorded_is_not_tracked(self, host, tmp_path, monkeypatch):
        launched = host._start
        monkeypatch.setattr(host, "_start", lambda *args, **kwargs: _waited(launched(*args, **kwargs)))
        host.launch(LaunchSpec(command=["true"], step_name="probe", output=str(tmp_path / "o")))
        assert host_jobs()[0].processes == ()

    def test_a_clean_exit_leaves_no_record(self, host, tmp_path, srtctl):
        proc = host.launch(LaunchSpec(command=["sleep", "60"], step_name="worker_0", output=str(tmp_path / "o")))
        host.stop_leftovers()
        host.end_job()
        assert proc.returncode == -signal.SIGTERM
        assert host_jobs() == [] and lease_path().read_text() == ""
        assert list(lease_path().with_suffix(".jobs").iterdir()) == []
        code, out = srtctl("status")
        assert code == 0 and ": idle" in out and "No host job is running" in out


def _waited(process: subprocess.Popen) -> subprocess.Popen:
    process.wait(timeout=10)
    return process


class TestCrashedJob:
    def test_it_blocks_the_next_job_until_it_is_cleaned_up(self, start_job, srtctl, tmp_path):
        job = start_job("host-crashed", worker_0=SERVE, frontend=SERVE)
        with pytest.raises(SrtFailure) as busy:
            acquire_host_lease(job_id="host-2", recipe_name="r", gpus=())
        assert busy.value.subcode == "HOST_BUSY"
        job.crash()
        worker, frontend = job.pids["worker_0"], job.pids["frontend"]
        assert host_lease_holder() is None  # the kernel released the lock, and nothing stopped the servers
        assert _alive(worker) and _alive(frontend)

        # Refused when it is submitted, before anything is staged, and when it starts.
        for refused in (
            lambda: HostLauncher().submit(tmp_path / "job.sh"),
            lambda: acquire_host_lease(job_id="host-2", recipe_name="r", gpus=()),
        ):
            with pytest.raises(SrtFailure) as orphans:
                refused()
            assert (orphans.value.code, orphans.value.subcode) == (FailureCode.PREFLIGHT_FAILED, "HOST_ORPHANS")
            message = orphans.value.message
            assert "job host-crashed was killed" in message
            assert f"worker_0 (pgid {worker})" in message and f"frontend (pgid {frontend})" in message
            assert "`srtctl host cleanup --job-id host-crashed`" in message
            assert "`srtctl host cleanup --dry-run`" in message

        code, out = srtctl("status")
        assert code == 0 and ": idle" in out and "Job host-crashed: killed" in out
        assert [line.split()[:3] for line in out.splitlines() if str(worker) in line] == [
            ["worker_0", str(worker), "alive"]
        ]
        status = json.loads(srtctl("status", "--json")[1])
        assert (status["lease"], status["holder"]) == ("idle", None)
        (reported,) = status["jobs"]
        assert (reported["job_id"], reported["state"]) == ("host-crashed", "killed")
        assert [(p["step_name"], p["pgid"], p["systemd_unit"], p["state"]) for p in reported["processes"]] == [
            ("worker_0", worker, None, "alive"),
            ("frontend", frontend, None, "alive"),
        ]

        code, out = srtctl("cleanup", "--dry-run")
        assert code == 0 and f"Would stop worker_0 (pgid {worker}) of job host-crashed" in out
        assert _alive(worker) and _alive(frontend) and len(host_jobs()) == 1

        code, out = srtctl("cleanup", "--job-id", "host-crashed")
        assert code == 0 and f"Stopped worker_0 (pgid {worker}) of job host-crashed" in out
        assert not _alive(worker) and not _alive(frontend) and host_jobs() == []
        acquire_host_lease(job_id="host-2", recipe_name="r", gpus=()).release()

        # Asking again is not an error.
        assert srtctl("cleanup", "--job-id", "host-crashed") == (0, "Nothing to clean up for job host-crashed\n")

    def test_one_that_ignores_sigterm_is_killed_after_the_timeout(self, start_job, srtctl):
        job = start_job("host-crashed", worker_0="trap '' TERM; while :; do sleep 0.1; done")
        job.crash()
        started = time.monotonic()
        code, out = srtctl("cleanup", "--force-timeout", "0.5")
        assert code == 0 and "Stopped worker_0" in out and not _alive(job.pids["worker_0"])
        assert 0.5 <= time.monotonic() - started < 9

    def test_children_that_outlive_the_leader_during_cleanup_are_still_stopped(self, start_job, srtctl):
        """The leader obeys SIGTERM and its child does not: the group stays the job's, whose it was a moment ago."""
        job = start_job("host-crashed", worker_0="(trap '' TERM; while :; do sleep 0.1; done) & wait")
        job.crash()
        time.sleep(0.3)  # until the child ignores SIGTERM
        code, out = srtctl("cleanup", "--force-timeout", "1")
        assert code == 0 and "Stopped worker_0" in out and not _alive(job.pids["worker_0"])

    def test_one_whose_processes_are_gone_is_forgotten(self, start_job, srtctl):
        job = start_job("host-crashed")
        job.crash()
        os.killpg(job.pids["worker_0"], signal.SIGKILL)
        _wait_for(lambda: not _alive(job.pids["worker_0"]))
        assert json.loads(srtctl("status", "--json")[1])["jobs"][0]["processes"][0]["state"] == "dead"
        code, out = srtctl("cleanup", "--dry-run")
        assert code == 0 and "Would remove the record of job host-crashed" in out and len(host_jobs()) == 1
        code, out = srtctl("cleanup")
        assert code == 0 and "Removed the record of job host-crashed" in out and host_jobs() == []
        assert srtctl("cleanup") == (0, "Nothing to clean up\n")

    def test_the_next_job_drops_a_record_of_nothing(self, start_job):
        job = start_job("host-crashed")
        job.crash()
        os.killpg(job.pids["worker_0"], signal.SIGKILL)
        _wait_for(lambda: not _alive(job.pids["worker_0"]))
        lease = acquire_host_lease(job_id="host-2", recipe_name="r", gpus=())
        assert [job.job_id for job in host_jobs()] == ["host-2"]
        lease.release()

    def test_a_shared_job_starts_anyway_and_says_so(self, start_job, caplog):
        start_job("host-crashed").crash()
        acquire_host_lease(job_id="host-2", recipe_name="r", gpus=(), exclusive=False).release()
        assert "job host-crashed was killed and left worker_0" in caplog.text

    @pytest.mark.skipif(scope_options() is None, reason="no systemd user manager")
    def test_a_scope_is_recognized_and_stopped_whole(self, start_job, srtctl, tmp_path):
        """A daemon left the process group, which is all ``killpg`` reaches, but not the scope."""
        daemon = tmp_path / "daemon.pid"
        job = start_job("host-crashed", scoped=True, worker_0=f"setsid sleep 300 & echo $! > {daemon}; exec sleep 300")
        _wait_for(lambda: daemon.exists() and daemon.read_text().strip() != "")
        job.crash()
        (process,) = json.loads(srtctl("status", "--json")[1])["jobs"][0]["processes"]
        unit = process["systemd_unit"]
        assert unit.startswith("srtctl-host-crashed-worker_0-") and process["state"] == "alive"
        # Its leader is gone, which proves nothing about a group, but the scope's name is unique.
        os.killpg(job.pids["worker_0"], signal.SIGKILL)
        _wait_for(lambda: not _alive(job.pids["worker_0"]))
        with pytest.raises(SrtFailure, match=unit):
            acquire_host_lease(job_id="host-2", recipe_name="r", gpus=())
        assert srtctl("cleanup")[0] == 0
        assert not _alive(int(daemon.read_text())) and host_jobs() == []


class TestOwnership:
    """A process that is not provably the job's is never signalled."""

    def test_a_reused_process_id_is_skipped(self, start_job, srtctl, caplog):
        job = start_job("host-crashed")
        job.crash()
        worker, path = job.pids["worker_0"], _job_file("host-crashed")
        _edit_records(path, start_time_utc="2020-01-01T00:00:00Z")
        for args in (("cleanup", "--dry-run"), ("cleanup", "--job-id", "host-crashed", "--force-timeout", "0")):
            code, out = srtctl(*args)
            assert code == (0 if "--dry-run" in args else 1)
            assert f"Skipped worker_0 (pgid {worker})" in out and "the process ID was reused" in out
            assert "stop worker_0" not in out.lower() and str(path) in out
            assert _alive(worker) and path.exists()
        (process,) = json.loads(srtctl("status", "--json")[1])["jobs"][0]["processes"]
        assert process["state"] == "unverifiable" and "2020-01-01T00:00:00Z" in process["detail"]
        # It may be anybody's, so it does not keep the next job from starting either.
        acquire_host_lease(job_id="host-2", recipe_name="r", gpus=()).release()
        assert f"worker_0 (pgid {worker}) may still be running" in caplog.text and path.exists()

    def test_a_group_whose_leader_has_exited_is_skipped(self, start_job, srtctl):
        job = start_job("host-crashed")
        job.crash()
        worker = job.pids["worker_0"]
        os.kill(worker, signal.SIGKILL)
        _wait_for(lambda: check_processes(host_jobs()[0].processes)[0].state is not ProcessState.ALIVE)
        code, out = srtctl("cleanup", "--force-timeout", "0")
        assert code == 1 and f"Skipped worker_0 (pgid {worker})" in out and "its leader has exited" in out
        assert _alive(worker) and len(host_jobs()) == 1

    def test_a_group_without_a_recorded_start_time_is_skipped(self, group):
        process = group()
        (status,) = stop_processes([_record(process.pid, start_time_utc=None)], grace=0)
        assert status.state is ProcessState.UNVERIFIABLE and process.poll() is None

    @pytest.mark.parametrize(("seconds", "state"), [(4, ProcessState.ALIVE), (60, ProcessState.UNVERIFIABLE)])
    def test_start_times_match_within_a_few_seconds(self, group, seconds, state):
        record = _record(group().pid)
        assert record.started is not None
        shifted = (record.started + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
        assert check_processes([replace(record, start_time_utc=shifted)])[0].state is state

    def test_nothing_is_signalled_when_ps_does_not_answer(self, group, monkeypatch):
        process = group()
        record = _record(process.pid)
        monkeypatch.setattr(host_processes, "_ps", lambda *_: None)
        (status,) = stop_processes([record], grace=0)
        assert status.state is ProcessState.UNVERIFIABLE and process.poll() is None

    @pytest.mark.parametrize("pgid", [-1, 0, 1, True, "77", None, 4.5])
    def test_a_damaged_record_never_names_a_group(self, pgid):
        """``killpg(1)`` reaches every process of the user, and ``killpg(0)`` this one's own group."""
        assert ProcessRecord.from_json({"job_id": "j", "step_name": "s", "pgid": pgid, "pid": pgid}) is None

    def test_a_group_that_changed_hands_while_it_was_stopped_is_left_alone(self, group, monkeypatch):
        """All members at one look are new at the next, so the ID may have been reused in between."""
        process = group("trap '' TERM; while :; do sleep 0.1; done")
        looks = iter([host_processes._process_groups()])
        other = host_processes._Member(pid=999_999_999, started=datetime.now(timezone.utc), zombie=False)
        monkeypatch.setattr(host_processes, "_process_groups", lambda: next(looks, {process.pid: [other]}))
        (status,) = stop_processes([_record(process.pid)], grace=0)
        assert status.state is ProcessState.UNVERIFIABLE and process.poll() is None

    def test_a_group_of_zombies_is_dead(self, group):
        """macOS answers EPERM for one, and in a container without an init nothing reaps it."""
        process = group("exit 0")
        record = _record(process.pid)
        _wait_for(lambda: not _alive(process.pid))  # exited, and this test has not waited for it
        assert check_processes([record])[0].state is ProcessState.DEAD

    def test_permission_denied_is_not_an_error(self, group, monkeypatch):
        """What macOS answers when the last process of the group became a zombie after the look."""
        process = group()

        def killpg(pgid: int, sig: int) -> None:
            process.kill()
            raise PermissionError(1, "Operation not permitted")

        monkeypatch.setattr(host_processes.os, "killpg", killpg)
        (status,) = stop_processes([_record(process.pid)], grace=5)
        monkeypatch.undo()
        assert status.state is ProcessState.DEAD

    def test_a_reused_id_of_an_ended_scope_is_not_the_jobs(self, group, monkeypatch):
        """The scope is authoritative: once it has ended, its processes have too."""
        monkeypatch.setattr(host_processes.shutil, "which", lambda name: f"/usr/bin/{name}")
        record = _record(group().pid, systemd_unit="srtctl-x.scope", start_time_utc="2020-01-01T00:00:00Z")
        monkeypatch.setattr(host_processes, "scope_is_active", lambda unit: False)
        assert check_processes([record])[0].state is ProcessState.DEAD
        monkeypatch.setattr(host_processes, "scope_is_active", lambda unit: None)  # systemd does not answer
        assert check_processes([record])[0].state is ProcessState.UNVERIFIABLE

    def test_start_times_do_not_depend_on_locale_or_timezone(self, monkeypatch):
        expected = process_start_time(os.getpid())
        monkeypatch.setenv("TZ", "Asia/Tokyo")
        monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
        assert expected is not None and process_start_time(os.getpid()) is not None
        record = _record(os.getpid(), start_time_utc=expected)
        assert _record(os.getpid()).started is not None and record.started is not None
        assert abs(_record(os.getpid()).started - record.started) <= timedelta(seconds=1)


class TestSharedHost:
    def test_cleaning_up_one_job_leaves_a_running_one_alone(self, start_job, srtctl):
        crashed = start_job("host-crashed", exclusive=False)
        running = start_job("host-running", exclusive=False)
        crashed.crash()
        states = {job["job_id"]: job["state"] for job in json.loads(srtctl("status", "--json")[1])["jobs"]}
        assert states == {"host-crashed": "killed", "host-running": "running"}
        code, out = srtctl("cleanup")
        assert code == 0 and "Kept job host-running: it is running" in out and "Stopped worker_0" in out
        assert not _alive(crashed.pids["worker_0"]) and _alive(running.pids["worker_0"])
        assert [job.job_id for job in host_jobs()] == ["host-running"]
        assert (host_lease_holder() or {})["job_id"] == "host-running"

    @pytest.mark.parametrize("exclusive", [True, False])
    def test_a_running_job_is_not_cleaned_up_by_name(self, start_job, srtctl, exclusive):
        running = start_job("host-running", exclusive=exclusive)
        code, out = srtctl("cleanup", "--job-id", "host-running")
        assert code == 1 and "Kept job host-running: it is running" in out
        (job,) = host_jobs()
        with pytest.raises(ValueError, match="host-running is running"):
            clean_up_job(job, grace=0)
        assert _alive(running.pids["worker_0"]) and job.path.exists()

    def test_a_job_id_selects_one_of_several_crashed_jobs(self, start_job, srtctl):
        first, second = (start_job(name, exclusive=False) for name in ("host-a", "host-b"))
        first.crash()
        second.crash()
        with pytest.raises(SrtFailure, match="--job-id host-a` and `srtctl host cleanup --job-id host-b`"):
            acquire_host_lease(job_id="host-2", recipe_name="r", gpus=())
        assert srtctl("cleanup", "--job-id", "host-a")[0] == 0
        assert not _alive(first.pids["worker_0"]) and _alive(second.pids["worker_0"])
        assert [job.job_id for job in host_jobs()] == ["host-b"]


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "soon"])
def test_a_timeout_is_a_number_of_seconds(monkeypatch, value):
    monkeypatch.setattr("sys.argv", ["srtctl", "host", "cleanup", "--force-timeout", value])
    with pytest.raises(SystemExit) as excinfo:
        submit.main()
    assert excinfo.value.code == 2


def test_a_damaged_job_file_is_read_as_far_as_it_goes():
    directory = lease_path().with_suffix(".jobs")
    directory.mkdir(parents=True)
    good = {"job_id": "host-1", "step_name": "w", "pgid": 4_000_001, "pid": 4_000_001}
    lines = [json.dumps({"job_id": "host-1"}), json.dumps(good), '{"ended": [1]}', "[]", '{"pgid": 77, "pi']
    (directory / "x.jsonl").write_text("\n".join(lines))
    (job,) = host_jobs()
    assert (job.active, job.job_id, [record.pgid for record in job.processes]) == (False, "host-1", [4_000_001])
