# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Submit and manage complete single-machine jobs through passwordless OpenSSH."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tarfile
import tempfile
import uuid
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from rich.console import Console

from srtctl.cli.remote_pull import UnsafeArchiveError, receive_job
from srtctl.cli.remote_runtime import RuntimeBundle, build_runtime_bundle
from srtctl.contract.failures import Cause, FailureCode, InvocationError, SrtFailure
from srtctl.core.config import load_cluster_config, read_cluster_config, selected_target
from srtctl.core.launcher import launchers
from srtctl.core.schema import SSHConfig
from srtctl.runtime_scripts import ssh_job
from srtctl.runtime_scripts.ssh_job import JobState, Request

REQUEST_TIMEOUT_SECONDS = 30
# Uploading srtctl (about 1.5 MB) over a slow link.
UPLOAD_TIMEOUT_SECONDS = 600
# Actions whose output is passed through, for as long as it takes.
_STREAMING_ACTIONS = ("logs", "preflight")
# Exit codes of `ssh` that mean no job was started: the helper's own, and the remote shell's for an
# ssh.python it cannot execute (126) or find (127).
_SETUP_EXIT_CODES = (ssh_job.SETUP_EXIT_CODE, 126, 127)
# Where Homebrew (Apple silicon, then Intel) and python.org put python3 on macOS. A non-interactive SSH session there
# has neither directory on its PATH, and /usr/bin/python3 is a stub that fails until Xcode's tools are set up.
_PYTHON_PATHS = ("/opt/homebrew/bin/python3", "/usr/local/bin/python3")


def add_target_argument(parser: argparse.ArgumentParser) -> None:
    """``--target``; ``target_name`` because other commands have a ``--target`` of their own."""
    parser.add_argument(
        "--target",
        dest="target_name",
        metavar="NAME",
        help="Where to run: `localhost`, a name in `targets`, or an SSH destination such as an alias in ~/.ssh/config "
        "(default: `default_target` in srtslurm.yaml)",
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The job ID stays explicit so a command cannot accidentally address a local Slurm job."""
    commands = parser.add_subparsers(dest="remote_action", required=True)
    actions = {
        "list": "List SSH submissions on the target, with their recipe and state",
        "status": "Read an SSH job's state and output directory",
        "logs": "Read the saved apply log on the SSH target",
        "stop": "Request graceful shutdown through the remote job supervisor",
        "pull": "Copy an SSH job's logs, lockfile and results to this machine",
    }
    parsers = {action: commands.add_parser(action, help=text) for action, text in actions.items()}
    for action, command in parsers.items():
        if action != "list":
            command.add_argument("job_id", help="ssh-<id> printed by apply")
        add_target_argument(command)
    parsers["logs"].add_argument(
        "--follow", action="store_true", help="Follow output until the job ends; Ctrl+C leaves it running"
    )
    parsers["pull"].add_argument(
        "-o",
        "--output",
        dest="output_dir",
        type=Path,
        default=Path("outputs/ssh"),
        metavar="DIR",
        help="Local directory to put the job's directory, <ssh-id>/, in",
    )


@dataclass(frozen=True)
class SSHClient:
    """One SSH destination, with no local shell, environment forwarding, or password prompts."""

    config: SSHConfig
    # The target's name, which every follow-up command takes as ``--target``.
    target: str | None = None

    @cached_property
    def bundle(self) -> RuntimeBundle | None:
        """The srtctl to run there when the target has no checkout; None when it must have one."""
        return None if self.config.bootstrap == "checkout" else build_runtime_bundle()

    def remote_command(self, action: str, job_id: str = "") -> str:
        """The ``srtctl remote`` command line that does ``action`` on this target."""
        words = ["srtctl", "remote", action, *([job_id] if job_id else [])]
        return shlex.join([*words, *(["--target", self.target] if self.target else [])])

    def command(self, helper: ModuleType = ssh_job) -> list[str]:
        assert helper.__file__ is not None
        source = Path(helper.__file__).read_text(encoding="utf-8")
        remote_command = "exec " + shlex.join([*self._python_command(), "-u", "-c", source])
        return [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=2",
            "--",
            self.config.host,
            remote_command,
        ]

    def _python_command(self) -> list[str]:
        """The words that run ``ssh.python`` on the target; its default is looked up there first."""
        if self.config.python != SSHConfig.python:
            return [self.config.python]
        # Through sh, because the login shell that reads the command line may not be a POSIX one.
        lookup = f'for python in {shlex.join(_PYTHON_PATHS)}; do [ -x "$python" ] && exec "$python" "$@"; done; '
        return ["/bin/sh", "-c", f'{lookup}exec {SSHConfig.python} "$@"', "sh"]

    def request(self, action: str, job_id: str = "", *, follow: bool = False) -> Request:
        return {
            "action": action,
            "workdir": self.config.workdir,
            "bootstrap": self.config.bootstrap,
            "runtime": "",
            "bundle": "",
            "cleanup": None,
            "job_id": job_id,
            "uv": self.config.uv,
            "stop_timeout_seconds": self.config.stop_timeout_seconds,
            "recipe": "",
            "recipe_name": "",
            "selector": None,
            "cluster_config": {},
            "args": [],
            "follow": follow,
            "source": Path(ssh_job.__file__).read_text(encoding="utf-8") if action == "submit" else "",
        }

    def run(self, request: Request) -> JobState | list[JobState] | None:
        """Run one action on the target; any failure is an ``SrtFailure`` naming the job it is about."""
        action = request["action"]
        output = self.exchange(
            f"SSH {action}{' of ' + request['job_id'] if request['job_id'] else ''} on {self.config.host}",
            json.dumps(request, default=str),
            streaming=action in _STREAMING_ACTIONS,
            timeout=UPLOAD_TIMEOUT_SECONDS if action == "stage" else REQUEST_TIMEOUT_SECONDS,
            # A submission that got no answer may have started its job.
            unconfirmed=(
                f"; the job may be running: check `{self.remote_command('status', request['job_id'])}` before retrying"
                if action == "submit"
                else ""
            ),
        )
        return cast(JobState | list[JobState] | None, output)

    def exchange(
        self,
        action: str,
        request: str,
        *,
        helper: ModuleType = ssh_job,
        streaming: bool = False,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        unconfirmed: str = "",
    ) -> Any:
        """Send ``request`` to ``helper`` on the target; its JSON answer, or None when its output is streamed."""
        try:
            result = subprocess.run(
                self.command(helper),
                input=request,
                text=True,
                capture_output=not streaming,
                timeout=None if streaming else timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SrtFailure(
                FailureCode.SUBMISSION_FAILED, f"{action} timed out{unconfirmed}", cause=Cause(producer="ssh")
            ) from exc
        except OSError as exc:
            raise SrtFailure(
                FailureCode.SUBMISSION_FAILED,
                f"{action} failed: could not run ssh: {exc}",
                cause=Cause(producer="ssh", message=str(exc)),
            ) from exc
        if result.returncode:
            raise self._failure(action, result.returncode, result.stderr or "", unconfirmed)
        if streaming:
            return None
        try:
            return json.loads(result.stdout)
        except ValueError as exc:
            raise SrtFailure(
                FailureCode.SUBMISSION_FAILED,
                f"{action} returned no valid response; check what the remote shell prints at startup{unconfirmed}",
                cause=Cause(producer="ssh", return_code=0, message=result.stdout[-500:]),
            ) from exc

    @staticmethod
    def _failure(action: str, return_code: int, stderr: str, unconfirmed: str = "") -> SrtFailure:
        detail = stderr.strip() or f"ssh exited {return_code}"
        not_set_up = return_code in _SETUP_EXIT_CODES
        return SrtFailure(
            FailureCode.SETUP_INCOMPLETE if not_set_up else FailureCode.SUBMISSION_FAILED,
            f"{action} failed: {detail}{'' if not_set_up else unconfirmed}",
            cause=Cause(producer="ssh", return_code=return_code, message=detail),
        )

    def prepare_runtime(self) -> str:
        """Make sure the target has an srtctl to run; return the hash of the one it may have to use.

        It uploads this machine's srtctl only when the target has neither a checkout nor that upload already.
        """
        if self.bundle is None:
            return ""
        request = self.request("runtime")
        request["runtime"] = self.bundle.digest
        found = cast(dict[str, Any], self.run(request))
        if found["runtime"] is None:
            request["action"], request["bundle"] = "stage", self.bundle.archive()
            self.run(request)
        return self.bundle.digest

    def pull(self, job_id: str, destination: Path) -> list[Path]:
        """Copy the job's files into ``destination``; nothing is written unless all of them arrive."""
        action = f"SSH pull of {job_id} on {self.config.host}"
        with tempfile.TemporaryFile() as errors:
            try:
                process = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors)
            except OSError as exc:
                raise self._failure(action, -1, f"could not run ssh: {exc}") from exc
            assert process.stdin is not None and process.stdout is not None

            def confirm() -> None:
                if process.wait():
                    errors.seek(0)
                    raise self._failure(action, process.returncode, errors.read().decode(errors="replace"))

            try:
                with process.stdout, process.stdin as stdin:
                    try:
                        stdin.write(json.dumps(self.request("pull", job_id)).encode())
                        stdin.close()
                        files = receive_job(process.stdout, destination, confirm)
                    except (BrokenPipeError, tarfile.TarError, EOFError) as exc:
                        # An empty or cut stream: ssh or the helper said why, if either failed.
                        process.stdout.read()
                        confirm()
                        raise self._failure(action, 0, f"the target sent no valid archive: {exc}") from exc
                    except (UnsafeArchiveError, OSError) as exc:
                        raise self._failure(action, 0, str(exc)) from exc
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
            errors.seek(0)
            if notes := errors.read().decode(errors="replace").strip():
                print(notes, file=sys.stderr)
        return files


@dataclass(frozen=True)
class Submission:
    """One recipe file to run on an SSH target, with the ``srtctl apply`` arguments it runs with there."""

    client: SSHClient
    recipe: Path
    selector: str | None = None
    arguments: tuple[str, ...] = ()
    # Chosen here, so a submission whose answer is lost can still be looked up.
    job_id: str = field(default_factory=lambda: "ssh-" + uuid.uuid4().hex)

    @property
    def label(self) -> str:
        """The recipe as the user named it with ``-f``, without its directory."""
        return self.recipe.name + (f":{self.selector}" if self.selector else "")

    def send(self, request: Request) -> JobState:
        """Start a detached job on the target from ``prepare("submit")``; the caller has validated the recipe."""
        state = cast(JobState, self.client.run(request))
        if state["state"] == "failed":
            raise SrtFailure(
                FailureCode.SUBMISSION_FAILED,
                f"SSH job {self.job_id} failed to start on {self.client.config.host}: "
                f"{state['error'] or 'see its log'}; `{self.client.remote_command('logs', self.job_id)}` prints the log",
                cause=Cause(producer="srtctl", return_code=state["exit_code"], message=state["error"]),
            )
        return state

    def preflight(self) -> None:
        """Check the recipe's paths on the target, printing what it finds; raise when a check fails there."""
        try:
            self.client.run(self.prepare("preflight"))
        except SrtFailure as failure:
            if failure.cause is None or failure.cause.return_code != 1:
                raise
            raise SrtFailure(
                FailureCode.PREFLIGHT_FAILED, f"preflight failed on {self.client.config.host}; its output is above"
            ) from failure

    def prepare(self, action: str) -> Request:
        """The request that does ``action`` with this recipe, with an srtctl on the target to run it.

        This connects, and can upload srtctl, but starts nothing.
        """
        cluster_config = _target_cluster_config()
        launcher = launchers()[cluster_config["launcher"]]
        runtime = self.client.prepare_runtime()
        request = self.client.request(action, self.job_id)
        request["runtime"] = runtime
        request["cleanup"] = launcher.ssh_cleanup_command(self.job_id)
        request["recipe"] = self.recipe.read_text(encoding="utf-8")
        request["recipe_name"] = self.label
        request["selector"] = self.selector
        request["cluster_config"] = cluster_config
        request["args"] = list(self.arguments)
        return request


def _target_cluster_config() -> dict[str, Any]:
    """The srtslurm.yaml settings the target runs with: only the keys the user wrote.

    A target whose srtctl is older rejects keys it does not know, even null ones, so the
    defaults of this version's schema stay here. ``resolve_target`` leaves out ``targets`` and
    ``default_target``, so the job sent there runs there and is not sent on.
    """
    return read_cluster_config() or {}


def ssh_client() -> SSHClient | None:
    """The SSH machine of the selected target; None when jobs run from this one."""
    load_cluster_config()  # an invalid srtslurm.yaml is refused before anything connects
    target = selected_target()
    return None if target.ssh is None else SSHClient(target.ssh, target.name)


def submission_from_args(args: argparse.Namespace, config_path: Path, selector: str | None) -> Submission | None:
    """The submission an ``apply`` or ``dry-run`` command line describes; None when jobs run from this machine.

    Arguments are forwarded as words; paths and override values are interpreted only remotely.
    """
    client = ssh_client()
    if client is None:
        return None
    if args.command not in ("apply", "dry-run", "preflight"):
        raise InvocationError(
            f"SSH targets support apply, dry-run and preflight, not {args.command}; set SRTCTL_TARGET to "
            "a target without ssh, such as localhost, to run it on this machine, or use srtctl remote for job control"
        )
    if getattr(args, "mock_mode", False):
        raise InvocationError("SSH submission does not support --mock; add --target localhost to run a local mock")
    if config_path.exists() and not config_path.is_file() or str(config_path) == "-":
        raise InvocationError("SSH apply expects one recipe file (override selectors and --sweep are supported)")
    forwarded: list[str] = []
    # dry-run has fewer options than apply, and preflight fewer still.
    for flag, value in (
        ("--output", getattr(args, "output_dir", None)),
        ("--tags", getattr(args, "tags", None)),
        ("--setup-script", getattr(args, "setup_script", None)),
    ):
        if value is not None:
            forwarded += [flag, str(value)]
    for flag, enabled in (
        ("--sweep", getattr(args, "sweep", False)),
        ("--serve-only", getattr(args, "serve_only", False)),
        ("--no-preflight", getattr(args, "no_preflight", False)),
    ):
        if enabled:
            forwarded.append(flag)
    for value in args.set_overrides:
        forwarded += ["--set", value]
    for value in args.unset_overrides:
        forwarded += ["--unset", value]
    return Submission(client, config_path, selector, tuple(forwarded))


def _runtime_plan(client: SSHClient) -> str:
    workdir, bundle = client.config.workdir, client.bundle
    if bundle is None:
        return f"the checkout in {workdir}"
    upload = f"this machine's srtctl, in {ssh_job.RUNTIME_ROOT}/{bundle.digest} (uploaded if it is not there)"
    return upload if workdir is None else f"the checkout in {workdir}; without one there, {upload}"


def print_plan(submission: Submission, console: Console) -> None:
    """What ``apply`` would send where; the dry-run of the recipe itself follows it."""
    client = submission.client
    cluster_config = _target_cluster_config()
    console.print("SSH job plan (no connection or remote files created)", markup=False)
    for label, value in (
        (
            "Target",
            client.config.host
            if client.target in (None, client.config.host)
            else f"{client.target} ({client.config.host})",
        ),
        ("Launcher on the target", cluster_config["launcher"]),
        ("srtctl on the target", _runtime_plan(client)),
        ("Job records", f"{client.config.workdir or ssh_job.DEFAULT_WORKDIR}/outputs/ssh/<ssh-id>/"),
        ("Remote uv", client.config.uv),
        ("Stop timeout", f"{client.config.stop_timeout_seconds:g} s"),
        ("Recipe to transfer", str(submission.recipe)),
        ("Selector", submission.selector or "all"),
        ("Remote apply arguments", shlex.join(submission.arguments) or "none"),
        ("Cluster settings sent", ", ".join(cluster_config)),
    ):
        console.print(f"  {label}: {value}", markup=False, highlight=False, soft_wrap=True)
    console.print(
        "Below, the recipe is validated and rendered on this machine: the target renders the script again with its "
        "own srtctl, output and home paths, and checks there that the model, binaries and uv exist.",
        markup=False,
        soft_wrap=True,
    )


def print_submitted(client: SSHClient, state: JobState, console: Console) -> None:
    job_id = state["job_id"]
    for line in (
        f"SSH job {job_id} on {client.config.host}: {state['state']}",
        f"  Remote output: {state['output_dir']}",
        f"  Remote srtctl: {state['runtime']}",
        f"  Status: {client.remote_command('status', job_id)}",
        f"  Logs:   {client.remote_command('logs', job_id)} --follow",
        f"  Stop:   {client.remote_command('stop', job_id)}",
        f"  Copy:   {client.remote_command('pull', job_id)}",
    ):
        console.print(line, markup=False, highlight=False, soft_wrap=True)


def run_remote_command(args: argparse.Namespace) -> int:
    client = ssh_client()
    if client is None:
        name = selected_target().name
        where = f"target {name} is not an SSH machine" if name else "srtslurm.yaml sets no default_target"
        raise InvocationError(f"{where}; name the one the job runs on with --target")
    job_id = getattr(args, "job_id", "")
    if job_id and not ssh_job.is_job_id(job_id):
        raise InvocationError(f"{job_id!r} is not an SSH job ID; use the ssh-<32 hex digits> printed by apply")
    if args.remote_action == "pull":
        destination = args.output_dir / job_id
        files = client.pull(job_id, destination)
        print(json.dumps({"job_id": job_id, "destination": str(destination), "files": len(files)}, indent=2))
        return 0
    result = client.run(client.request(args.remote_action, job_id, follow=getattr(args, "follow", False)))
    if result is not None:
        print(json.dumps(result, indent=2), flush=True)
    return 0
