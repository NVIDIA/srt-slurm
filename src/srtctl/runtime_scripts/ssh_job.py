# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free SSH job transport and detached supervisor (Python 3.9+, which macOS ships).

The client sends this source to the remote Python over OpenSSH and a request on
stdin. Stage unpacks an uploaded srtctl; submit stages a job's files; stop writes a
request marker. The supervisor outlives the SSH connection and signals only the
Popen it owns and that process's live descendants; stop requests never signal a PID
read from a stale file.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path, PurePosixPath
from typing import Any, TypedDict, cast

POLL_SECONDS = 0.2
HEARTBEAT_SECONDS = 2
STALE_SECONDS = 10
# The orchestrator ignores SIGINT until it installs its handler (the job script starts it in the
# background, where bash ignores SIGINT), so one signal can be lost; later ones are harmless.
SIGINT_INTERVAL_SECONDS = 2
# After the stop timeout: how long engines get to exit on SIGTERM, then the orchestrator without them.
FORCE_GRACE_SECONDS = 10
FINAL_WRITE_ATTEMPTS = 15
TERMINAL_STATES = ("succeeded", "failed", "stopped")
JOB_ID_PATTERN = re.compile(r"ssh-[0-9a-f]{32}")
# Where jobs are recorded when ssh.workdir is not set. Not in the cache: these are results.
DEFAULT_WORKDIR = "~/.local/share/srtctl"
# One directory per uploaded srtctl, named by the hash of its files. Each is complete once COMPLETE exists.
RUNTIME_ROOT = "~/.cache/srtctl/runtime"
COMPLETE = ".complete"
# In an srt-slurm checkout whose launchers can run a job that arrived over SSH.
CHECKOUT_MARKER = "src/srtctl/runtime_scripts/ssh_job.py"
# Where uv's own installer, and Homebrew on Apple silicon, put it.
UV_DIRECTORIES = ("~/.local/bin", "/opt/homebrew/bin")
# Set for every process of an SSH job, so that what the job leaves behind can be found by it.
SSH_JOB_ENV = "SRTCTL_SSH_JOB_ID"
# The uv executable that ssh.uv resolved to, for the job script to run: its name need not be `uv`.
UV_BIN_ENV = "SRTCTL_UV_BIN"
# Where the target's `srtctl apply` records the output directory of each run (`record_run`): the only word taken for
# what `remote pull` may read outside the job's directory. Only apply gets it, not the job script or what that starts.
SSH_RUNS_ENV = "SRTCTL_SSH_RUNS_FILE"
RUNS_FILE = "runs.json"
# This job's own plumbing, which `remote pull` leaves behind.
_NOT_RESULTS = ("supervisor.py", "request.json", "status.json.tmp", "stop.requested", RUNS_FILE, f"{RUNS_FILE}.tmp")
CLEANUP_SECONDS = 60
# This helper's exit code when the target is not set up to run jobs, and so nothing was started.
SETUP_EXIT_CODE = 3
# EX_CONFIG: the target's srtctl did not load the staged srtslurm.yaml with the submitted launcher.
CONFIG_REJECTED_EXIT_CODE = 78

# Runs in the target's srtctl environment, in the process that becomes `srtctl apply`. An srtctl that
# rejects the staged srtslurm.yaml may ignore it and use its default launcher, so ask it first.
APPLY_BOOTSTRAP = f"""\
import runpy, sys
from srtctl.core.config import get_srtslurm_setting
from srtctl.core.launcher import launchers
expected = sys.argv.pop(1)
loaded = get_srtslurm_setting("launcher")
if loaded != expected:
    print(f"SSH job: the staged srtslurm.yaml loaded as launcher: {{loaded}}, not {{expected}}", file=sys.stderr)
    sys.exit({CONFIG_REJECTED_EXIT_CODE})
if not launchers()[loaded].supports_ssh:
    print(f"SSH job: launcher: {{loaded}} cannot run a job that arrived over SSH", file=sys.stderr)
    sys.exit({CONFIG_REJECTED_EXIT_CODE})
runpy.run_module("srtctl.cli.submit", run_name="__main__", alter_sys=True)
"""


class SetupError(RuntimeError):
    """The target cannot run any job as configured; nothing was started."""


class Request(TypedDict):
    action: str
    # ssh.workdir, or None when it is not set.
    workdir: str | None
    bootstrap: str
    # Hash of the client's srtctl; empty with bootstrap: checkout.
    runtime: str
    # For `stage`: that srtctl as a base64 tar.gz.
    bundle: str
    # What to run once the job's processes are gone (Launcher.ssh_cleanup_command).
    cleanup: list[str] | None
    job_id: str
    uv: str
    stop_timeout_seconds: float
    recipe: str
    recipe_name: str
    selector: str | None
    cluster_config: dict[str, Any]
    args: list[str]
    follow: bool
    source: str


class JobState(TypedDict):
    job_id: str
    recipe: str
    state: str
    pid: int | None
    runtime: str
    output_dir: str
    log_file: str
    started_at: float
    updated_at: float
    exit_code: int | None
    stop_requested: bool
    error: str | None


def _path(value: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(value))).resolve()


def is_job_id(value: str) -> bool:
    """Whether ``value`` is an SSH submission's ID, as opposed to a Slurm job's."""
    return JOB_ID_PATTERN.fullmatch(value) is not None


def jobs_directory(workdir: str | None) -> Path:
    return _path(workdir or DEFAULT_WORKDIR) / "outputs" / "ssh"


def job_directory(workdir: str | None, job_id: str) -> Path:
    """One private directory per remote submission, independent of the recipe's output setting."""
    if not is_job_id(job_id):
        raise ValueError("job ID must be the ssh-<32 hex digits> printed by apply")
    return jobs_directory(workdir) / job_id


def _is_checkout(directory: Path) -> bool:
    return (directory / CHECKOUT_MARKER).is_file()


def runtime_directory(digest: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", digest):
        raise ValueError(f"not a runtime hash: {digest!r}")
    return _path(RUNTIME_ROOT) / digest


def find_runtime(request: Request) -> Path | None:
    """The srtctl source a job of this request runs from; None when it has to be staged first."""
    workdir = request["workdir"]
    if workdir is not None and _is_checkout(_path(workdir)):
        return _path(workdir)
    if request["bootstrap"] == "checkout":
        raise SetupError(
            f"ssh.workdir must contain an srt-slurm checkout with SSH job support: {_path(workdir or '')}; "
            "update it, or set ssh.bootstrap: auto to run this machine's srtctl there"
        )
    runtime = runtime_directory(request["runtime"])
    return runtime if (runtime / COMPLETE).is_file() else None


def _require_runtime(request: Request) -> Path:
    runtime = find_runtime(request)
    if runtime is None:
        raise SetupError(f"no srtctl runtime at {runtime_directory(request['runtime'])}; run srtctl apply again")
    return runtime


def tree_digest(files: Iterable[tuple[str, bytes, bool]]) -> str:
    """Hash of ``(posix path, content, executable)``, in any order; it names an uploaded srtctl."""
    digest = hashlib.sha256()
    for name, content, executable in sorted(files):
        digest.update(f"{name}\0{int(executable)}\0{len(content)}\0".encode())
        digest.update(content)
    return digest.hexdigest()[:32]


def is_safe_member(member: tarfile.TarInfo) -> bool:
    """Whether unpacking ``member`` can only create one regular file below the destination."""
    path = PurePosixPath(member.name)
    return (
        member.isreg()
        and bool(path.parts)
        and not path.is_absolute()
        and ".." not in path.parts
        and not any(c in member.name for c in ("\0", "\\"))
    )


def stage(request: Request) -> Path:
    """Unpack an uploaded srtctl beside the others; it appears under its hash only once it is whole.

    Any number of submissions may do this at once, also to replace a directory without its marker.
    """
    runtime = runtime_directory(request["runtime"])
    if (runtime / COMPLETE).is_file():
        return runtime
    runtime.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f".{runtime.name}-", dir=runtime.parent))
    temporary = scratch / "new"
    temporary.mkdir(mode=0o700)
    try:
        files = []
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(request["bundle"])), mode="r:gz") as bundle:
            for member in bundle:
                source = bundle.extractfile(member) if is_safe_member(member) else None
                if source is None:
                    raise RuntimeError(f"unexpected entry in the uploaded srtctl: {member.name!r}")
                content, executable = source.read(), bool(member.mode & 0o100)
                path = temporary / member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                path.chmod(0o755 if executable else 0o644)
                files.append((member.name, content, executable))
        if tree_digest(files) != runtime.name:
            raise RuntimeError("the uploaded srtctl does not match its hash")
        (temporary / COMPLETE).touch()
        # The lock file stays: removing it would let two submissions hold locks on different files.
        with (runtime.parent / f"{runtime.name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (runtime / COMPLETE).is_file():  # else another submission staged the same files meanwhile
                if runtime.exists():
                    runtime.rename(scratch / "old")  # only ever this helper's: someone removed its marker
                temporary.rename(runtime)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return runtime


def record_run(output_dir: Path) -> None:
    """Record the output directory of a run for ``remote pull``; nothing outside an SSH job's own ``srtctl apply``."""
    manifest = os.environ.get(SSH_RUNS_ENV)
    if not manifest:
        return
    path = Path(manifest)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps([*_recorded_runs(path), str(output_dir.resolve())]), encoding="utf-8")
    temporary.replace(path)


def _recorded_runs(manifest: Path) -> list[str]:
    try:
        return cast("list[str]", json.loads(manifest.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return []


def _write_state(directory: Path, state: JobState) -> None:
    state["updated_at"] = time.time()
    temporary = directory / "status.json.tmp"
    temporary.write_text(json.dumps(state) + "\n", encoding="utf-8")
    temporary.replace(directory / "status.json")


def read_state(directory: Path) -> JobState:
    """Report a stale supervisor as unknown, rather than claiming its engine is still running."""
    state = cast(JobState, json.loads((directory / "status.json").read_text(encoding="utf-8")))
    if state["state"] not in TERMINAL_STATES and time.time() - state["updated_at"] > STALE_SECONDS:
        state["state"] = "unknown"
        state["error"] = "Supervisor heartbeat is stale; inspect apply.log and the remote machine"
    return state


def _environment(request: Request, directory: Path, runtime: Path) -> dict[str, str]:
    # This is the REMOTE login environment, never the submitting laptop's environment.
    env = {key: value for key, value in os.environ.items() if not key.startswith("SLURM_")}
    for key in ("SRTCTL_JOB_ID", "SRTCTL_HOST_PATH", "SRTCTL_HOST_VIRTUAL_ENV", "SRTCTL_TARGET", SSH_JOB_ENV):
        env.pop(key, None)
    env["SRTSLURM_CONFIG"] = str(directory / "srtslurm.yaml")
    env["UV_PROJECT_ENVIRONMENT"] = str(runtime / ".venv")
    if request["job_id"]:
        env[SSH_JOB_ENV] = request["job_id"]
    env[SSH_RUNS_ENV] = str(directory / RUNS_FILE)
    # The job script runs the uv that runs apply. A recipe's own commands find uv by name, when it has that name.
    env[UV_BIN_ENV] = _find_uv(request, env, runtime)
    uv_home = str(Path(env[UV_BIN_ENV]).parent)
    path = env.get("PATH", os.defpath)
    if uv_home not in path.split(os.pathsep):
        env["PATH"] = path + os.pathsep + uv_home
    return env


def _find_uv(request: Request, env: dict[str, str], runtime: Path) -> str:
    """``ssh.uv`` on PATH, else in ``runtime``'s bin/ or one of ``UV_DIRECTORIES``.

    A non-interactive SSH session reads no login profile, so its PATH is often only the system
    directories.
    """
    uv = os.path.expanduser(os.path.expandvars(request["uv"]))
    homes = [str(runtime / "bin"), *map(os.path.expanduser, UV_DIRECTORIES)]
    for path in (env.get("PATH"), *homes):
        found = shutil.which(uv, path=path)
        if found is not None:
            return os.path.abspath(found)
    raise SetupError(
        f"ssh.uv executable is unavailable on the remote machine: {uv} (looked on PATH and in {', '.join(homes)}); "
        "install uv there (https://docs.astral.sh/uv/) or set ssh.uv to its path"
    )


def _command(request: Request, directory: Path, env: dict[str, str], runtime: Path, command: list[str]) -> list[str]:
    """``srtctl <command>`` on the staged recipe, from ``runtime``, whatever the working directory is."""
    recipe = str(directory / "recipe.yaml")
    if request["selector"]:
        recipe += ":" + request["selector"]
    return [
        env[UV_BIN_ENV],
        "run",
        "--project",
        str(runtime),
        "--python",
        "3.12",
        "--no-dev",
        "python",
        "-c",
        APPLY_BOOTSTRAP,
        request["cluster_config"]["launcher"],
        *command,
        "--file",
        recipe,
        *request["args"],
    ]


def _apply_command(request: Request, directory: Path, env: dict[str, str], runtime: Path) -> list[str]:
    output = (
        []
        if "--output" in request["args"] or request["cluster_config"].get("output_dir")
        else ["--output", str(directory / "runs")]
    )
    return _command(request, directory, env, runtime, ["apply", "--yes", "--json", *output])


def _write_inputs(request: Request, directory: Path, runtime: Path) -> None:
    (directory / "recipe.yaml").write_text(request["recipe"], encoding="utf-8")
    # JSON is valid YAML. Resolve only remote-owned paths here, on the target.
    cluster = {**request["cluster_config"], "srtctl_root": str(runtime)}
    (directory / "srtslurm.yaml").write_text(json.dumps(cluster), encoding="utf-8")


def preflight(request: Request) -> int:
    """Run ``srtctl preflight`` on the recipe here, in the foreground; nothing of it stays."""
    runtime = _require_runtime(request)
    with tempfile.TemporaryDirectory(prefix="srtctl-preflight-") as temporary:
        directory = Path(temporary)
        env = _environment(request, directory, runtime)
        _write_inputs(request, directory, runtime)
        command = _command(request, directory, env, runtime, ["preflight"])
        # Relative paths in the recipe mean what they do for the job, which runs in the workdir.
        workdir = _path(request["workdir"] or DEFAULT_WORKDIR)
        cwd = workdir if workdir.is_dir() else runtime
        return subprocess.run(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, check=False).returncode


def submit(request: Request) -> JobState:
    """Stage the recipe and cluster config, then hand the complete apply to a detached supervisor."""
    directory = job_directory(request["workdir"], request["job_id"])
    runtime = _require_runtime(request)
    _environment(request, directory, runtime)  # raises without uv, before anything is staged
    directory.mkdir(parents=True, mode=0o700)
    directory.chmod(0o700)
    _write_inputs(request, directory, runtime)
    (directory / "request.json").write_text(json.dumps(request), encoding="utf-8")
    helper = directory / "supervisor.py"
    helper.write_text(request["source"], encoding="utf-8")
    now = time.time()
    state: JobState = {
        "job_id": request["job_id"],
        "recipe": request["recipe_name"],
        "state": "starting",
        "pid": None,
        "runtime": str(runtime),
        "output_dir": str(directory),
        "log_file": str(directory / "apply.log"),
        "started_at": now,
        "updated_at": now,
        "exit_code": None,
        "stop_requested": False,
        "error": None,
    }
    _write_state(directory, state)
    with (directory / "apply.log").open("a", encoding="utf-8") as log:
        supervisor = subprocess.Popen(
            [sys.executable, str(helper), "--supervise", str(directory)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    # A bounded startup acknowledgement catches an unlaunchable helper before apply reports success.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = read_state(directory)
        if state["state"] != "starting":
            return state
        if supervisor.poll() is not None:
            raise RuntimeError(f"Remote supervisor failed to start; inspect {directory / 'apply.log'}")
        time.sleep(POLL_SECONDS)
    raise RuntimeError(f"Remote job startup unconfirmed; inspect {directory} before retrying")


def _processes() -> dict[int, tuple[int, int]]:
    """``{pid: (parent pid, process group)}`` of every live process, from ``/proc`` or, on macOS, ``ps``."""
    table: dict[int, tuple[int, int]] = {}
    if Path("/proc/self/stat").exists():
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                with contextlib.suppress(OSError):
                    # `pid (command) state ppid pgrp ...`; the command may contain spaces and parentheses.
                    fields = Path("/proc", entry, "stat").read_text(errors="replace").rpartition(")")[2].split()
                    if fields[0] != "Z":
                        table[int(entry)] = (int(fields[1]), int(fields[2]))
        return table
    listing = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,pgid=,stat="], capture_output=True, text=True, check=True)
    for line in listing.stdout.splitlines():
        pid, parent, group, status = line.split()
        if not status.startswith("Z"):
            table[int(pid)] = (int(parent), int(group))
    return table


def _descendant_groups(root: int) -> set[int]:
    """The process groups ``root``'s descendants run in, besides its own.

    The host launcher starts every engine, service and benchmark in a session of its own, so
    signalling ``root``'s group does not reach them. Only while their ancestors live can they be
    traced: an orphan is reparented to init.
    """
    table = _processes()
    children: dict[int, list[int]] = {}
    for pid, (parent, _group) in table.items():
        children.setdefault(parent, []).append(pid)
    groups: set[int] = set()
    pending = [root]
    while pending:
        for pid in children.get(pending.pop(), ()):
            groups.add(table[pid][1])
            pending.append(pid)
    return groups - {root, os.getpgrp()}


def _alive(groups: set[int]) -> set[int]:
    return groups & {group for _parent, group in _processes().values()}


def _signal_groups(groups: Iterable[int], sig: signal.Signals) -> None:
    for group in groups:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(group, sig)


class Supervisor:
    """Keeps job state and a stop channel alive after the submitting SSH connection closes."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.request = cast(Request, json.loads((directory / "request.json").read_text(encoding="utf-8")))
        self.state = read_state(directory)
        self.state["pid"] = os.getpid()
        self.signalled = False
        self.next_heartbeat = 0.0
        self.write_failing = False

    def log(self, message: str) -> None:
        with contextlib.suppress(OSError):
            print(f"SSH supervisor: {message}", file=sys.stderr, flush=True)

    def save(self) -> bool:
        """Write the state; a failure (a full or briefly unreachable filesystem) must not end a healthy job."""
        self.next_heartbeat = time.monotonic() + HEARTBEAT_SECONDS
        try:
            _write_state(self.directory, self.state)
        except OSError as exc:
            if not self.write_failing:
                self.log(f"could not write status.json, retrying: {exc}")
            self.write_failing = True
            return False
        self.write_failing = False
        return True

    def add_error(self, message: str) -> None:
        """Add to the job's error, keeping what an earlier step of its shutdown reported."""
        self.state["error"] = "; ".join(filter(None, (self.state["error"], message)))

    def heartbeat(self) -> None:
        if time.monotonic() >= self.next_heartbeat:
            self.save()

    def stop_requested(self) -> bool:
        with contextlib.suppress(OSError):
            return self.signalled or (self.directory / "stop.requested").exists()
        return False

    def wait(self, done: Callable[[], bool], seconds: float) -> bool:
        """Poll ``done`` for up to ``seconds``, with the heartbeat running."""
        deadline = time.monotonic() + seconds
        while not done():
            if time.monotonic() >= deadline:
                return False
            self.heartbeat()
            time.sleep(POLL_SECONDS)
        return True

    def stop(self, child: subprocess.Popen) -> None:
        """Ctrl+C the apply until it exits, or force it after ``stop_timeout_seconds``.

        SIGINT reuses Ctrl+C handling: apply keeps streaming while the orchestrator cleans up its
        engine groups. SIGTERM would kill apply before that wait.
        """
        deadline = time.monotonic() + self.request["stop_timeout_seconds"]
        while (remaining := deadline - time.monotonic()) > 0:
            _signal_groups([child.pid], signal.SIGINT)
            if self.wait(lambda: child.poll() is not None, min(SIGINT_INTERVAL_SECONDS, remaining)):
                return
        self.force_stop(child)

    def force_stop(self, child: subprocess.Popen) -> None:
        """End the engines and services first: once the orchestrator is gone nothing can find them."""
        timeout = f"stop_timeout_seconds ({self.request['stop_timeout_seconds']:g})"
        self.log(f"apply is still running after {timeout}; terminating what it started")
        groups = _descendant_groups(child.pid)
        _signal_groups(groups, signal.SIGTERM)
        self.wait(lambda: not _alive(groups), FORCE_GRACE_SECONDS)
        _signal_groups(_alive(groups), signal.SIGKILL)
        # With its processes gone the orchestrator may finish its own cleanup, host teardown included.
        exited = self.wait(lambda: child.poll() is not None, FORCE_GRACE_SECONDS)
        if not exited:
            groups |= _descendant_groups(child.pid)
            _signal_groups([child.pid], signal.SIGKILL)
            child.wait()
        _signal_groups(_alive(groups), signal.SIGKILL)
        self.wait(lambda: not _alive(groups), FORCE_GRACE_SECONDS)
        survivors = ", ".join(map(str, sorted(_alive(groups))))
        self.add_error(
            f"Apply exceeded {timeout}; its processes were terminated"
            + ("" if exited else " and the orchestrator killed, so host_setup.teardown may not have run")
            + (f". Process groups still running: {survivors}" if survivors else "")
        )

    def clean_up(self) -> None:
        """Run the launcher's ``ssh_cleanup_command``: containers, which outlive the processes that started them.

        A failure is added to the job's error: containers it left hold the GPUs and ports.
        """
        failure = self._cleanup_failure()
        if failure is not None:
            self.log(f"cleanup failed: {failure}")
            self.add_error(f"Cleanup failed, so containers of this job may still be running: {failure}")

    def _cleanup_failure(self) -> str | None:
        """Run the cleanup command; None when it succeeded or there is none."""
        command = self.request.get("cleanup")
        if not command:
            return None
        try:
            with tempfile.TemporaryFile() as output:
                process = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=output, stderr=output, start_new_session=True
                )
                finished = self.wait(lambda: process.poll() is not None, CLEANUP_SECONDS)
                if not finished:
                    _signal_groups([process.pid], signal.SIGKILL)
                process.wait()
                output.seek(0)
                text = output.read().decode(errors="replace").strip()
        except OSError as exc:
            return str(exc)
        if not finished:
            return f"no answer after {CLEANUP_SECONDS:g} s" + (f": {text[-500:]}" if text else "")
        if process.returncode:
            return f"exit code {process.returncode}" + (f": {text[-500:]}" if text else "")
        return None

    def run(self) -> None:
        def on_stop(_signum: int, _frame: Any) -> None:
            self.signalled = True

        # Handlers rather than SIG_IGN: exec resets a handler to the default, but the apply and
        # every engine under it would inherit an ignored SIGHUP.
        signal.signal(signal.SIGHUP, lambda _signum, _frame: None)
        signal.signal(signal.SIGTERM, on_stop)
        signal.signal(signal.SIGINT, on_stop)
        child: subprocess.Popen | None = None
        try:
            runtime = _require_runtime(self.request)
            env = _environment(self.request, self.directory, runtime)
            child = subprocess.Popen(
                _apply_command(self.request, self.directory, env, runtime),
                # Relative output paths are relative to it, and an uploaded srtctl is no place for results.
                cwd=_path(self.request["workdir"] or DEFAULT_WORKDIR),
                env=env,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            self.state["state"] = "running"
            self.save()
            while child.poll() is None and not self.stop_requested():
                self.heartbeat()
                time.sleep(POLL_SECONDS)
            if child.poll() is None:
                self.state["state"] = "stopping"
                self.state["stop_requested"] = True
                self.save()
                self.stop(child)
            exit_code = child.wait()
            self.state["exit_code"] = exit_code
            if exit_code == CONFIG_REJECTED_EXIT_CODE:
                self.add_error(
                    f"The srtctl in {runtime} did not load the submitted srtslurm.yaml, so no job was started; "
                    "see apply.log, then update that checkout or remove the settings it does not know"
                )
            self.clean_up()
            if self.state["error"]:
                self.state["state"] = "failed"
            elif self.state["stop_requested"]:
                self.state["state"] = "stopped"
            else:
                self.state["state"] = "succeeded" if exit_code == 0 else "failed"
        except Exception as exc:  # noqa: BLE001 - whatever failed, the job must end with a recorded state
            self.state["state"] = "failed"
            self.add_error(str(exc))
            self.state["exit_code"] = 1
            self.log(f"job failed: {exc}")
        finally:
            # A supervisor failure must also stop its apply, rather than abandon a live engine.
            if child is not None and child.poll() is None:
                self.stop(child)
                self.clean_up()
            for _attempt in range(FINAL_WRITE_ATTEMPTS):
                if self.save():
                    break
                time.sleep(HEARTBEAT_SECONDS)


def logs(directory: Path, follow: bool) -> None:
    """Stream saved output without coupling job lifetime to this reader."""
    ended = not follow
    with (directory / "apply.log").open(encoding="utf-8", errors="replace") as log:
        while True:
            chunk = log.read(65536)
            if chunk:
                sys.stdout.write(chunk)
                sys.stdout.flush()
                continue
            if ended:
                return
            state = read_state(directory)
            if state["state"] == "unknown":
                print(f"SSH job: stopped following {directory.name}: {state['error']}", file=sys.stderr)
            # The job may have written its last lines after the read above: read once more, then return.
            ended = state["state"] in (*TERMINAL_STATES, "unknown")
            if not ended:
                time.sleep(POLL_SECONDS)


def _run_directories(directory: Path) -> Iterator[Path]:
    """Output directories of the job's runs that ``--output`` or ``output_dir`` put outside ``directory``.

    Only those that apply itself recorded: ``apply.log`` holds what engines print, too.
    """
    for output in map(Path, dict.fromkeys(_recorded_runs(directory / RUNS_FILE))):
        if directory.resolve() in output.parents:
            continue
        if output.is_dir():
            yield output
        else:
            print(f"SSH job: left out {output}: the directory is gone", file=sys.stderr)


def _files_below(root: Path, prefix: str) -> Iterator[tuple[Path, str]]:
    """Regular files under ``root`` with their archive names; a link counts when its target is under ``root`` too."""
    base = root.resolve()
    for current, directories, names in os.walk(root):
        directories.sort()
        for name in sorted(names):
            path = Path(current, name)
            if path.is_symlink() and base not in path.resolve().parents:
                print(f"SSH job: left out {path}: a link to outside the job's files", file=sys.stderr)
            elif path.is_file():
                yield path, prefix + path.relative_to(root).as_posix()


def pull(directory: Path) -> None:
    """Write the job's files to stdout as a tar.gz stream; a running job's logs as far as they are."""
    members = [item for item in _files_below(directory, "") if item[1] not in _NOT_RESULTS]
    for run in _run_directories(directory):
        members += _files_below(run, f"runs/{run.name}/")
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        for path, name in members:
            try:
                source = path.open("rb")
            except (FileNotFoundError, PermissionError) as exc:
                print(f"SSH job: left out {path}: {exc.strerror}", file=sys.stderr)
                continue
            with source:
                # The size at open: a log that grows meanwhile is cut there.
                status = os.fstat(source.fileno())
                member = tarfile.TarInfo(name)
                member.size, member.mtime, member.mode = status.st_size, int(status.st_mtime), 0o644
                archive.addfile(member, source)


def handle(request: Request) -> JobState | list[JobState] | dict[str, Any] | None:
    if request["action"] == "runtime":
        runtime = find_runtime(request)
        return {"runtime": None if runtime is None else str(runtime)}
    if request["action"] == "stage":
        return {"runtime": str(stage(request))}
    if request["action"] == "submit":
        return submit(request)
    if request["action"] == "list":
        root = jobs_directory(request["workdir"])
        return [read_state(path) for path in sorted(root.glob("ssh-*/")) if (path / "status.json").is_file()]
    directory = job_directory(request["workdir"], request["job_id"])
    if not (directory / "status.json").is_file():
        raise ValueError(f"no SSH job {request['job_id']} under {directory.parent}")
    state = read_state(directory)
    if request["action"] == "status":
        return state
    if request["action"] == "stop":
        if state["state"] not in TERMINAL_STATES:
            (directory / "stop.requested").touch()
            state["stop_requested"] = True
        if state["state"] == "unknown":
            state["error"] = (
                "Supervisor heartbeat is stale, so this stop is unconfirmed: a supervisor that is still running "
                "will act on it; otherwise inspect the remote machine for surviving processes"
            )
        return state
    if request["action"] == "logs":
        logs(directory, request["follow"])
        return None
    if request["action"] == "pull":
        pull(directory)
        return None
    raise ValueError(f"Unknown SSH job action: {request['action']}")


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--supervise":
        Supervisor(Path(sys.argv[2])).run()
        return 0
    try:
        request = cast(Request, json.load(sys.stdin))
        if request["action"] == "preflight":
            return preflight(request)
        result = handle(request)
        if result is not None:
            print(json.dumps(result), flush=True)
        return 0
    except (OSError, ValueError, RuntimeError, tarfile.TarError) as exc:
        print(f"SSH job: {exc}", file=sys.stderr)
        return SETUP_EXIT_CODE if isinstance(exc, SetupError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
