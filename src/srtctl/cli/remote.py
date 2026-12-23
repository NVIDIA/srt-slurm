# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Submit and manage complete host-mode jobs through passwordless OpenSSH."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from rich.console import Console

from srtctl.contract.failures import Cause, FailureCode, InvocationError, SrtFailure
from srtctl.core.config import load_cluster_config, read_cluster_config
from srtctl.core.schema import SSHConfig
from srtctl.runtime_scripts import ssh_job
from srtctl.runtime_scripts.ssh_job import JobState, Request

REQUEST_TIMEOUT_SECONDS = 30
# Exit codes of `ssh` that mean no job was started: the helper's own, and the remote shell's for an
# ssh.python it cannot execute (126) or find (127).
_SETUP_EXIT_CODES = (ssh_job.SETUP_EXIT_CODE, 126, 127)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The job ID and target stay explicit so a command cannot accidentally address a local Slurm job."""
    commands = parser.add_subparsers(dest="remote_action", required=True)
    commands.add_parser("list", help="List SSH submissions on the configured target, with their recipe and state")
    status = commands.add_parser("status", help="Read an SSH job's state and output directory")
    status.add_argument("job_id", help="ssh-<id> printed by apply")
    logs = commands.add_parser("logs", help="Read the saved apply log on the SSH target")
    logs.add_argument("job_id", help="ssh-<id> printed by apply")
    logs.add_argument(
        "--follow", action="store_true", help="Follow output until the job ends; Ctrl+C leaves it running"
    )
    stop = commands.add_parser("stop", help="Request graceful shutdown through the remote job supervisor")
    stop.add_argument("job_id", help="ssh-<id> printed by apply")


@dataclass(frozen=True)
class SSHClient:
    """One SSH destination, with no local shell, environment forwarding, or password prompts."""

    config: SSHConfig

    def command(self) -> list[str]:
        source = Path(ssh_job.__file__).read_text(encoding="utf-8")
        remote_command = "exec " + shlex.join([self.config.python, "-u", "-c", source])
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

    def request(self, action: str, job_id: str = "", *, follow: bool = False) -> Request:
        return {
            "action": action,
            "workdir": self.config.workdir,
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
        action = (
            f"SSH {request['action']}{' of ' + request['job_id'] if request['job_id'] else ''} on {self.config.host}"
        )
        # A submission that got no answer may have started its job.
        unconfirmed = (
            f"; the job may be running: check `srtctl remote status {request['job_id']}` before retrying"
            if request["action"] == "submit"
            else ""
        )
        streaming = request["action"] == "logs"
        try:
            result = subprocess.run(
                self.command(),
                input=json.dumps(request, default=str),
                text=True,
                capture_output=not streaming,
                timeout=None if streaming else REQUEST_TIMEOUT_SECONDS,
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
            detail = (result.stderr or "").strip() or f"ssh exited {result.returncode}"
            not_set_up = result.returncode in _SETUP_EXIT_CODES
            raise SrtFailure(
                FailureCode.SETUP_INCOMPLETE if not_set_up else FailureCode.SUBMISSION_FAILED,
                f"{action} failed: {detail}{'' if not_set_up else unconfirmed}",
                cause=Cause(producer="ssh", return_code=result.returncode, message=detail),
            )
        if streaming:
            return None
        try:
            return cast(JobState | list[JobState], json.loads(result.stdout))
        except ValueError as exc:
            raise SrtFailure(
                FailureCode.SUBMISSION_FAILED,
                f"{action} returned no valid response; check what the remote shell prints at startup{unconfirmed}",
                cause=Cause(producer="ssh", return_code=0, message=result.stdout[-500:]),
            ) from exc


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

    def send(self) -> JobState:
        """Start a detached job on the target; the caller has validated the recipe."""
        request = self.client.request("submit", self.job_id)
        request["recipe"] = self.recipe.read_text(encoding="utf-8")
        request["recipe_name"] = self.label
        request["selector"] = self.selector
        request["cluster_config"] = _target_cluster_config()
        request["args"] = list(self.arguments)
        state = cast(JobState, self.client.run(request))
        if state["state"] == "failed":
            raise SrtFailure(
                FailureCode.SUBMISSION_FAILED,
                f"SSH job {self.job_id} failed to start on {self.client.config.host}: "
                f"{state['error'] or 'see its log'}; `srtctl remote logs {self.job_id}` prints the log",
                cause=Cause(producer="srtctl", return_code=state["exit_code"], message=state["error"]),
            )
        return state


def _target_cluster_config() -> dict[str, Any]:
    """The srtslurm.yaml settings the target runs with: only the keys the user wrote.

    A target whose srtctl is older rejects keys it does not know, even null ones, so the
    defaults of this version's schema stay here; so does ``ssh``, which is about reaching it.
    """
    return {key: value for key, value in (read_cluster_config() or {}).items() if key != "ssh"}


def ssh_client() -> SSHClient | None:
    """The target of ``ssh`` in srtslurm.yaml; None when jobs run from this machine."""
    settings = (load_cluster_config() or {}).get("ssh")
    return SSHClient(cast(SSHConfig, SSHConfig.Schema().load(settings))) if settings is not None else None


def submission_from_args(args: argparse.Namespace, config_path: Path, selector: str | None) -> Submission | None:
    """The submission an ``apply`` or ``dry-run`` command line describes; None when jobs run from this machine.

    Arguments are forwarded as words; paths and override values are interpreted only remotely.
    """
    client = ssh_client()
    if client is None:
        return None
    if args.command not in ("apply", "dry-run"):
        raise InvocationError(
            f"SSH host jobs support apply and dry-run, not {args.command}; use srtctl remote for job control"
        )
    if getattr(args, "mock_mode", False):
        raise InvocationError("SSH submission does not support --mock; omit ssh to run a local mock")
    if config_path.exists() and not config_path.is_file() or str(config_path) == "-":
        raise InvocationError("SSH apply expects one recipe file (override selectors and --sweep are supported)")
    forwarded: list[str] = []
    # dry-run has fewer options than apply.
    for flag, value in (
        ("--output", getattr(args, "output_dir", None)),
        ("--tags", getattr(args, "tags", None)),
        ("--setup-script", getattr(args, "setup_script", None)),
    ):
        if value is not None:
            forwarded += [flag, str(value)]
    for flag, enabled in (
        ("--sweep", args.sweep),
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


def print_plan(submission: Submission, console: Console) -> None:
    """What ``apply`` would send where; the dry-run of the recipe itself follows it."""
    client = submission.client
    console.print("SSH host job plan (no connection or remote files created)", markup=False)
    for label, value in (
        ("Target", client.config.host),
        ("Remote checkout", client.config.workdir),
        ("Execution", "existing host launcher using the remote environment"),
        ("Remote uv", client.config.uv),
        ("Stop timeout", f"{client.config.stop_timeout_seconds:g} s"),
        ("Recipe to transfer", str(submission.recipe)),
        ("Selector", submission.selector or "all"),
        ("Remote apply arguments", shlex.join(submission.arguments) or "none"),
        ("Cluster settings sent", ", ".join(_target_cluster_config())),
    ):
        console.print(f"  {label}: {value}", markup=False, highlight=False, soft_wrap=True)
    console.print(
        "Below, the recipe is validated and rendered on this machine: the target renders the script again with its "
        "own checkout, output and home paths, and checks there that the model, binaries and uv exist.",
        markup=False,
        soft_wrap=True,
    )


def print_submitted(client: SSHClient, state: JobState, console: Console) -> None:
    job_id = state["job_id"]
    for line in (
        f"SSH job {job_id} on {client.config.host}: {state['state']}",
        f"  Remote output: {state['output_dir']}",
        f"  Status: srtctl remote status {job_id}",
        f"  Logs:   srtctl remote logs {job_id} --follow",
        f"  Stop:   srtctl remote stop {job_id}",
    ):
        console.print(line, markup=False, highlight=False, soft_wrap=True)


def run_remote_command(args: argparse.Namespace) -> int:
    client = ssh_client()
    if client is None:
        raise InvocationError("srtctl remote needs launcher: host and ssh in srtslurm.yaml")
    request = client.request(args.remote_action, getattr(args, "job_id", ""), follow=getattr(args, "follow", False))
    result = client.run(request)
    if result is not None:
        print(json.dumps(result, indent=2), flush=True)
    return 0
