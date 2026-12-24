# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``launcher: host``: one job on the current machine, every process straight on the host.

For a machine with no container runtime and no Slurm (a Mac, a workstation, a VM
without the NVIDIA Container Toolkit): each launch runs the same bash-wrapped command
an ``srun`` step or ``docker run`` container would, as a process group on this host,
with the binaries on this machine's ``PATH``. Container images are not used, so a recipe may leave
out ``model.container``, and neither preflight nor the job requires image files it names to exist.

The orchestrator still describes every launch with the container mounts it would
hand ``srun`` or ``docker run`` (the run's logs at ``/logs``, the model at ``/model``,
the repo's ``configs/`` at ``/configs``, ...). With no container to mount them in,
``ContainerPaths`` rewrites those container paths in the command, the exported
environment and the working directory to the host directories behind them. A host
directory whose path a shell would split (a space, a quote) is reached through a
shell-safe symlink instead, since the rewritten path lands inside ``bash -c`` scripts.

The software comes from the recipe's ``runtime:`` block (``core/provision.py``), and under
``host_isolation: strict``, the default, a process sees that and the system's own directories,
not the shell ``srtctl apply`` ran in (``core/isolation.py``). ``host_isolation: inherit``
hands every process that shell's environment and ``PATH`` instead (``host_environment``).

A container also ends with everything started in it and keeps whatever a step installs
(``pip install`` in a benchmark script, the Dynamo install, a setup script) out of the
machine. Here each process runs in a systemd scope of its own where there is a user manager
(``_ScopedProcessGroup``), and in a process group otherwise. ``pip`` cannot install into a
Python that is not a virtualenv, and ``HostLauncher.validate`` turns away the steps that need
the container: those that install into it, and bundled benchmark scripts that write to
``/logs`` themselves.

Nothing reserves the machine either, so ``HostLauncher.begin_job`` takes a lease on it and
refuses to start while something else listens on the job's ports (``core/host_lease.py``).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from srtctl.core.host_lease import (
    HostLease,
    acquire_host_lease,
    host_busy,
    host_lease_holder,
    ports_in_use,
    require_free_ports,
)
from srtctl.core.isolation import (
    LOGIN_PATH_ENV,
    SYSTEM_CONFIG_FILES,
    is_allowed,
    isolated_environment,
    make_private_home,
    system_path,
)
from srtctl.core.launcher import JobClaim, LaunchSpec
from srtctl.core.local import LocalLauncher, _ProcessGroup
from srtctl.core.provision import (
    RUNTIMES_DIR,
    InstalledRuntime,
    library_path_variable,
    provision,
    remove_tree,
    runtime_failed,
    write_job_runtime,
)

if TYPE_CHECKING:
    from srtctl.core.runtime import RuntimeContext
    from srtctl.core.schema import RuntimeConfig, SrtConfig

logger = logging.getLogger(__name__)

# pip refuses to install into a Python that is not a virtualenv (``--user`` and
# ``--break-system-packages`` included), so no step can change this machine's system or
# Homebrew Python. uv already refuses without ``--system``. A value set in the user's own
# environment wins.
PIP_GUARD = ("PIP_REQUIRE_VIRTUALENV", "1")
# The PATH of the shell that ran `srtctl apply`, handed to the job script before it (and
# `uv run`) put their own directories first, and that shell's VIRTUAL_ENV (empty when none
# was active), which `uv run` replaced with srtctl's.
HOST_PATH_ENV = "SRTCTL_HOST_PATH"
HOST_VIRTUAL_ENV_ENV = "SRTCTL_HOST_VIRTUAL_ENV"
# Variables ``uv run`` sets for srtctl's own interpreter.
_OWN_VENV_VARS = ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
# Characters a shell takes literally in an unquoted word (shlex.quote leaves such a string alone).
_SHELL_UNSAFE = re.compile(r"[^\w@%+=:,./-]", re.ASCII)
_UNIT_UNSAFE = re.compile(r"[^\w.-]", re.ASCII)


# A Unix socket path holds about 104 bytes, and engines put sockets named by a UUID in TMPDIR (vLLM's ZMQ IPC).
_MAX_TMPDIR_LENGTH = 60
# How long a port may stay held after the job's processes are gone before it counts as a survivor's.
_PORT_RELEASE_SECONDS = 5.0


def _real(path: str) -> str:
    return os.path.realpath(os.path.expanduser(path))


def host_environment(base: Mapping[str, str], own_venv: str | None) -> dict[str, str]:
    """The environment every ``launcher: host`` process starts from.

    ``base`` is the orchestrator's environment. The job script put the checkout's
    ``bin/`` and ``~/.local/bin`` first on its ``PATH``, and ``uv run`` put srtctl's own
    virtualenv (``own_venv``) before them and named it in ``VIRTUAL_ENV`` and
    ``UV_PROJECT_ENVIRONMENT``. Left that way, ``python3 -m dynamo.frontend`` would run
    srtctl's interpreter (or a ``python3`` in ``~/.local/bin``), which has no engine, and
    a step's ``uv sync`` or ``uv pip install`` would install into srtctl's environment.

    So ``PATH`` starts again from ``HOST_PATH_ENV``, the one ``srtctl apply`` ran with;
    what the job script and ``uv run`` added follows it (srtctl's own tools, such as
    ``tachometer-scraper``, are still found), srtctl's ``bin`` last. The variables naming
    srtctl's virtualenv are dropped, and ``VIRTUAL_ENV`` names the user's virtualenv, so
    ``uv pip install`` targets the environment ``pip`` and ``python3`` come from: the one
    ``srtctl apply`` saw (``HOST_VIRTUAL_ENV_ENV``), or, when that was srtctl's own
    (``uv run srtctl apply`` replaces it), the virtualenv of the first ``python3`` on ``PATH``.
    """
    env = dict(base)
    path = env.get("PATH")
    entries = path.split(os.pathsep) if path else []
    host_path = env.pop(HOST_PATH_ENV, None)
    if host_path is not None:
        user = host_path.split(os.pathsep) if host_path else []
        entries = [*user, *(entry for entry in entries if entry not in user)]
    host_venv = env.pop(HOST_VIRTUAL_ENV_ENV, None)
    if own_venv:
        for name in _OWN_VENV_VARS:
            if name in env and _real(env[name]) == _real(own_venv):
                del env[name]
        own_bin = os.path.join(own_venv, "bin")
        own_real = _real(own_bin)
        rest = [entry for entry in entries if not (entry and _real(entry) == own_real)]
        if len(rest) != len(entries):
            entries = [*rest, own_bin]
    if host_venv and not (own_venv and _real(host_venv) == _real(own_venv)):
        env["VIRTUAL_ENV"] = host_venv
    elif "VIRTUAL_ENV" not in env:
        venv = _first_python_venv(entries)
        if venv is not None and not (own_venv and _real(venv) == _real(own_venv)):
            env["VIRTUAL_ENV"] = venv
    if entries or path is not None:
        env["PATH"] = os.pathsep.join(entries)
    env.setdefault(*PIP_GUARD)
    return env


def _first_python_venv(entries: list[str]) -> str | None:
    """The virtualenv the first ``python3`` on ``entries`` belongs to; None when it is not a virtualenv's."""
    for entry in entries:
        if entry and os.path.isfile(os.path.join(entry, "python3")):
            venv = os.path.dirname(os.path.abspath(entry))
            return venv if os.path.isfile(os.path.join(venv, "pyvenv.cfg")) else None
    return None


def _own_venv() -> str | None:
    """srtctl's own virtualenv, when the orchestrator runs from one (``uv run`` in the job script)."""
    return sys.prefix if sys.prefix != sys.base_prefix else None


# How to reach the user's systemd manager. The scope's process does not get them unless its own environment has them.
_BUS_VARIABLES = ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
_SYSTEMCTL_TIMEOUT_SECONDS = 15


# systemd-run before version 254 leaves `$x` in a command alone and does not know the option.
_SCOPE_OPTIONS = (("--expand-environment=no",), ())
# Succeeds only if the script reached the shell unexpanded, as every `bash -c` wrapper has to.
_SCOPE_PROBE = ["sh", "-c", 'x=1; [ "${x}" = 1 ]']


@cache
def scope_options() -> tuple[str, ...] | None:
    """The ``systemd-run`` options that run a process in a transient user scope; None where that fails. Asked once.

    It fails in most containers and CI runners, over some ssh logins, and there is no systemd on macOS.
    """
    if not sys.platform.startswith("linux") or not (shutil.which("systemd-run") and shutil.which("systemctl")):
        return None
    for extra in _SCOPE_OPTIONS:
        options = ("--user", "--scope", "--quiet", "--collect", *extra)
        try:
            probe = subprocess.run(
                ["systemd-run", *options, "--", *_SCOPE_PROBE],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if probe.returncode == 0:
            return options
    return None


def scope_command(
    options: tuple[str, ...], unit: str, cmd: list[str], env: Mapping[str, str], entered: int
) -> list[str]:
    """``cmd`` in the transient scope ``unit``; ``env`` is the environment ``cmd`` is meant to have.

    ``systemd-run --scope`` creates the scope, moves itself into it and becomes ``cmd``, so the
    process keeps its pid, process group, output and working directory. A byte on the descriptor
    ``entered`` says that it got that far: when the scope cannot be created, nothing of this runs.
    """
    hidden = [option for name in _BUS_VARIABLES if name not in env for option in ("-u", name)]
    wrapped = ["/usr/bin/env", *hidden, *cmd] if hidden else cmd
    announce = ["bash", "-c", f'printf . >&{entered}; exec {entered}>&-; exec -- "$@"', "bash"]
    return [shutil.which("systemd-run") or "systemd-run", *options, f"--unit={unit}", "--", *announce, *wrapped]


def _systemctl(*args: str) -> subprocess.CompletedProcess[str] | None:
    """``systemctl --user``; None, with a warning, when it cannot be asked."""
    try:
        return subprocess.run(
            ["systemctl", "--user", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_SYSTEMCTL_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("systemctl --user %s failed: %s", " ".join(args), exc)
        return None


def _scope_is_gone(unit: str) -> bool:
    """Whether ``unit`` has ended; systemd reports one it already collected as inactive too."""
    shown = _systemctl("show", "--property=ActiveState", "--value", unit)
    return shown is not None and shown.returncode == 0 and shown.stdout.strip() in ("inactive", "failed")


def stop_scope(unit: str) -> None:
    """End every process of ``unit``, sessions of their own included. One that is already gone is not an error."""
    # SIGKILL first: `stop` alone would send SIGTERM and wait up to 90 s. The step's own process had its SIGTERM.
    for action in (["kill", "--signal=KILL"], ["stop"]):
        result = _systemctl(*action, unit)
        if result is None or result.returncode == 0:
            continue
        if _scope_is_gone(unit):
            return
        logger.warning(
            "systemctl --user %s %s exited %d, so processes of that step may still be running: %s",
            action[0],
            unit,
            result.returncode,
            result.stderr.strip(),
        )


class _ScopedProcessGroup(_ProcessGroup):
    """A ``_ProcessGroup`` inside a systemd scope, which a descendant cannot leave with ``setsid``.

    The scope is only stopped if this process got into it: a unit of that name that systemd refused to
    create is somebody else's.
    """

    def __init__(
        self, cmd: list[str], *, scope: tuple[str, ...], unit: str, env: Mapping[str, str], **options: Any
    ) -> None:
        self._unit = unit
        bus = {name: os.environ[name] for name in _BUS_VARIABLES if name in os.environ}
        self._entered, entered = os.pipe()
        try:
            super().__init__(
                scope_command(scope, unit, cmd, env, entered), env={**bus, **env}, pass_fds=(entered,), **options
            )
        except BaseException:
            os.close(self._entered)
            raise
        finally:
            os.close(entered)

    def _entered_scope(self) -> bool:
        """Whether the process ran in its scope. Asked once, after it exited."""
        os.set_blocking(self._entered, False)
        try:
            return bool(os.read(self._entered, 1))
        except BlockingIOError:
            return False
        finally:
            os.close(self._entered)

    def _kill_group(self) -> None:
        super()._kill_group()
        if self._entered_scope():
            stop_scope(self._unit)
        else:
            logger.warning("systemd did not create the scope %s, so its step did not run", self._unit)


_SHELLS = frozenset({"bash", "sh", "dash", "zsh"})


def _login_script(command: Sequence[str]) -> int | None:
    """The index of the script in ``bash -lc <script>`` and its spellings; None for any other command."""
    if not command or os.path.basename(command[0]) not in _SHELLS:
        return None
    login = runs_string = False
    words = enumerate(command[1:], start=1)
    for index, word in words:
        if word.startswith("--"):
            login = login or word == "--login"
        elif word.startswith("-") and len(word) > 1:
            login, runs_string = login or "l" in word, runs_string or "c" in word
            if "o" in word:
                next(words, None)  # -o takes a value
        else:
            return index if login and runs_string else None
    return None


def after_login(command: list[str], line: str) -> list[str]:
    """``command`` with ``line`` run before its script, if it is a login shell that runs one.

    A login shell reads the machine's and the user's profiles first, and those may replace ``PATH``.
    """
    index = _login_script(command)
    if index is None:
        return command
    return [*command[:index], f"{line}\n{command[index]}", *command[index + 1 :]]


# A container path starts a value or follows one of these: whitespace, a quote, or shell/flag
# punctuation (`--model=/model`, `PATH=/configs:$PATH`, `$(cat /logs/x)`, `curl -d @/logs/x`).
_NOT_PATH_START = r"""[^\s"'`=:,;(\[{<>|&@]"""


class ContainerPaths:
    """Rewrites the container paths of a launch's mounts to the host directories behind them.

    A container path is rewritten wherever it appears as a whole path, on its own or
    as the start of a longer one (``/logs`` and ``/logs/x``), inside any argument,
    including a ``bash -c`` script. It is left alone inside a longer path segment
    (``/models``, ``/data/logs``) or a URL (``http://host:8000/model``). The longest mounted
    path wins, so a directory mounted at its own path stays itself below another mount's
    container path. Mount options (``/data:ro``) belong to the bind mount and are no part of
    the path; nothing enforces them here. A mount at ``/`` is not rewritten.
    """

    def __init__(self, mounts: Mapping[Path, Path] | None) -> None:
        self._host: dict[str, str] = {}
        for host, container in (mounts or {}).items():
            container_path = Path(str(container).partition(":")[0]).as_posix()
            if container_path == "/" or not container_path.startswith("/"):
                continue
            self._host[container_path] = Path(host).as_posix()
        self._pattern: re.Pattern[str] | None = None
        if self._host:
            alternatives = "|".join(re.escape(c) for c in sorted(self._host, key=len, reverse=True))
            self._pattern = re.compile(rf"(?<!{_NOT_PATH_START})({alternatives})(?![\w.-])")

    def to_host(self, text: str) -> str:
        """``text`` with every mounted container path replaced by its host directory."""
        if self._pattern is None:
            return text
        return self._pattern.sub(lambda match: self._host[match.group(1)], text)


class HostLauncher(LocalLauncher):
    """One job on the current machine: every process runs on the host under ``bash``, without containers.

    An application step (``LaunchSpec.uses_runtime``) gets what the recipe's ``runtime:`` installs;
    ``host_isolation`` decides what else it sees. srtctl's own host commands (``host_setup``,
    a service's git clone) do not, only the isolation. Each worker's
    ``CUDA_VISIBLE_DEVICES`` (set by the bash wrapper) still selects its GPUs.
    """

    name = "host"
    uses_container_images = False
    claims_machine = True

    def __init__(self) -> None:
        super().__init__()
        self._ignored_images: set[str] = set()
        self._aliases: dict[str, Path] = {}
        self._missing_workdirs: set[str] = set()
        self._scratch_dir: Path | None = None
        self._extra_tmp: Path | None = None
        self._claim: JobClaim | None = None
        # Ports to find free again once the job has stopped its processes.
        self._ports_to_release: Mapping[int, str] = {}
        self._lease: HostLease | None = None
        # Installed runtimes by spec; a spec is a frozen dataclass of lists, so not hashable.
        self._envs: list[tuple[RuntimeConfig, InstalledRuntime]] = []
        self._scope_count = 0
        # In every scope's name: two orchestrators can have the same job ID (a job directory run by hand).
        self._scope_nonce = secrets.token_hex(4)
        # What the running job was started with; None outside one (`srtctl dry-run`, `apply`).
        self._job_isolation: str | None = None

    # -- the job -------------------------------------------------------------

    @property
    def isolated(self) -> bool:
        """Whether processes are kept from the environment ``srtctl apply`` ran in (``host_isolation``)."""
        from srtctl.core.config import cluster_host_isolation

        return (self._job_isolation or cluster_host_isolation()) == "strict"

    def describe(self) -> list[str]:
        from srtctl.core.config import cluster_host_exclusive

        isolation = (
            f"host_isolation: strict (allowlisted variables, private HOME and TMPDIR, PATH of runtime: and "
            f"{os.pathsep.join(system_path())})"
            if self.isolated
            else "host_isolation: inherit (environment and PATH of this shell)"
        )
        exclusive = "one host job at a time" if cluster_host_exclusive() else "shared with other host jobs"
        return [isolation, f"This machine: {exclusive}"]

    def submit(self, script_path: Path) -> str:
        """Refuse before anything is staged when a job is running here; the job itself takes the lease."""
        from srtctl.core.config import cluster_host_exclusive

        if cluster_host_exclusive() and (holder := host_lease_holder()) is not None:
            raise host_busy(holder)
        return super().submit(script_path)

    def begin_job(self, claim: JobClaim) -> None:
        """Take the machine, check the job's ports, and build the environments its processes run from."""
        self._hook_exit()
        self._job_isolation = claim.host_isolation
        self._lease = acquire_host_lease(
            job_id=self.job_id() or "",
            recipe_name=claim.recipe_name,
            gpus=claim.gpus,
            exclusive=claim.host_exclusive,
        )
        require_free_ports(claim.required_ports)
        taken = ports_in_use(claim.optional_ports)
        for port, owner in taken.items():
            logger.warning("Port %d, allocated for %s, is already in use on this machine", port, owner)
        free = {port: owner for port, owner in claim.optional_ports.items() if port not in taken}
        self._claim, self._ports_to_release = claim, {**free, **claim.required_ports}
        if self.isolated:
            self._warn_isolation(claim)
        manifests = {}
        server = self._installed(claim.runtime, expected=claim.executables)
        if server is not None:
            manifests["server"] = server
            if claim.runtime is not None and not claim.runtime.binaries:
                self._check_executables(claim.executables, server)
        if (client := self._installed(claim.benchmark_runtime)) is not None:
            manifests["benchmark"] = client
        if manifests:
            write_job_runtime(
                claim.log_dir, {role: {"prefix": str(env.prefix), **env.manifest} for role, env in manifests.items()}
            )

    def _check_executables(self, executables: Sequence[str], installed: InstalledRuntime) -> None:
        """Fail now, not when a worker starts, if an engine's command is neither installed nor on the system."""
        path = self._system_path() if self.isolated else host_environment(os.environ, _own_venv()).get("PATH", "")
        for name in executables:
            if shutil.which(name, path=f"{installed.bin}{os.pathsep}{path}") is None:
                provided = ", ".join(installed.manifest["binaries"])
                raise runtime_failed(
                    f"runtime: the engine needs {name}, which is neither in the bin/ of what runtime: installed (it "
                    f"has: {provided}) nor on PATH. If the job finds it elsewhere, list what runtime: does provide in "
                    "runtime.binaries, which replaces this check"
                )

    @staticmethod
    def _system_path() -> str:
        return os.pathsep.join(system_path())

    def _warn_isolation(self, claim: JobClaim) -> None:
        for path in SYSTEM_CONFIG_FILES:
            if path.exists():
                logger.warning(
                    "%s exists: the engine reads it whatever its environment and command line say, and "
                    "host_isolation: strict cannot hide it. Move it away for a reproducible run",
                    path,
                )
        dropped = sorted(name for name in os.environ if not is_allowed(name))
        logger.info("host_isolation: strict keeps these variables of your shell from the job: %s", ", ".join(dropped))
        if claim.runtime is None or not claim.runtime.installs:
            logger.warning(
                "The recipe has no runtime: that installs anything, so processes find only what is in %s. An engine "
                "in a virtualenv or elsewhere on your PATH needs runtime:, or host_isolation: inherit in srtslurm.yaml",
                self._system_path(),
            )

    def end_job(self) -> None:
        with self._lock:
            envs, self._envs = self._envs, []
            lease, self._lease = self._lease, None
        for _, env in envs:
            env.release()
        if self._scratch_dir is not None:
            # Those with cache: false.
            remove_tree(self._scratch_dir / RUNTIMES_DIR)
        if lease is not None:
            lease.release()

    def stop_leftovers(self, grace: float = 10.0) -> None:
        super().stop_leftovers(grace)
        ports, self._ports_to_release = self._ports_to_release, {}
        deadline = time.monotonic() + _PORT_RELEASE_SECONDS
        while held := ports_in_use(ports):
            if time.monotonic() >= deadline:
                break
            time.sleep(0.2)
        for port, owner in held.items():
            logger.warning(
                "Port %d (%s) is still in use after the job stopped its processes: one survived, and can keep "
                "the next job from starting. Find it with `lsof -nP -iTCP:%d -sTCP:LISTEN`",
                port,
                owner,
                port,
            )

    def _installed(self, spec: RuntimeConfig | None, *, expected: Sequence[str] = ()) -> InstalledRuntime | None:
        """What ``spec`` installs, once per job; None when it installs nothing (no block, or only an image)."""
        if spec is None or not spec.installs:
            return None
        with self._lock:
            for known, env in self._envs:
                if known == spec:
                    return env
            self._hook_exit()
            log_dir = self._claim.log_dir if self._claim else None
            env = provision(spec, scratch=self.scratch_dir(), log_dir=log_dir, expected=expected)
            self._envs.append((spec, env))
            return env

    # -- one launch ----------------------------------------------------------

    def _start_group(self, cmd: list[str], spec: LaunchSpec, **options: Any) -> subprocess.Popen:
        scope = scope_options()
        if scope is None:
            return super()._start_group(cmd, spec, **options)
        with self._lock:
            self._scope_count += 1
            count = self._scope_count
        # The count keeps a relaunched step's unit apart from the one before it, the nonce another orchestrator's.
        name = f"srtctl-{self.job_id() or 'host'}-{spec.step_name or 'step'}"
        unit = f"{_UNIT_UNSAFE.sub('_', name)[:200]}-{self._scope_nonce}-{count}.scope"
        return _ScopedProcessGroup(cmd, scope=scope, unit=unit, **options)

    def _at_exit(self) -> None:
        super()._at_exit()
        self.end_job()
        if self._extra_tmp is not None:
            remove_tree(self._extra_tmp)
        if self._scratch_dir is not None:
            # After the processes that use it are gone; removes the aliases, never what they point at.
            remove_tree(self._scratch_dir)

    def scratch_dir(self) -> Path:
        """A directory of the job's own: private (``mkdtemp``), shell-safe, removed when the orchestrator exits.

        It holds the path aliases (``shell_safe_path``) and is where a launch that would
        have run in a container starts: outside the srt-slurm checkout the orchestrator
        runs in, where a step's ``uv`` would find srtctl's own ``.venv``.
        """
        with self._lock:
            if self._scratch_dir is None:
                base = Path(tempfile.gettempdir())
                if _SHELL_UNSAFE.search(base.as_posix()):
                    base = Path("/tmp")
                prefix = _SHELL_UNSAFE.sub("_", f"srtctl-{self.job_id() or 'host'}-")
                path = Path(tempfile.mkdtemp(prefix=prefix, dir=base))
                if _SHELL_UNSAFE.search(path.as_posix()):
                    shutil.rmtree(path, ignore_errors=True)
                    raise ValueError(f"launcher: host found no shell-safe temporary directory (tried {path})")
                self._scratch_dir = path
                self._hook_exit()
            return self._scratch_dir

    def shell_safe_path(self, host: Path) -> Path:
        """``host`` itself, or a symlink to it whose path a shell takes as one word.

        The rewritten container path lands in ``bash -c`` scripts, unquoted or inside
        quotes, where a space or a quote in it would split or end the word; the symlink
        (``<scratch_dir>/<hash>``) has neither. One per host path, for the job. A missing
        directory is created first, as ``docker run -v`` does, so the alias never dangles.
        """
        text = host.as_posix()
        if not _SHELL_UNSAFE.search(text):
            return host
        with self._lock:
            alias = self._aliases.get(text)
            if alias is None:
                target = os.path.abspath(text)
                if not os.path.lexists(target):
                    os.makedirs(target, exist_ok=True)
                alias = self.scratch_dir() / hashlib.sha256(os.fsencode(text)).hexdigest()[:16]
                os.symlink(target, alias)
                self._aliases[text] = alias
                logger.info("launcher: host reaches %s through %s, a path a shell takes as one word", text, alias)
        return alias

    def host_command(self, spec: LaunchSpec) -> tuple[list[str], dict[str, str], str | None]:
        """The command, environment and working directory ``spec`` runs with on this host."""
        mounts = {
            self.shell_safe_path(Path(host)): container for host, container in (spec.container_mounts or {}).items()
        }
        paths = ContainerPaths(mounts)
        provisioned = None
        if spec.uses_runtime:
            job = self._claim.runtime if self._claim else None
            provisioned = self._installed(spec.runtime) or self._installed(job)
        libraries: dict[str, str] = {}
        if provisioned is not None and provisioned.lib is not None:
            name = library_path_variable()
            recipe = {**(spec.srun_export_env or {}), **(spec.env_to_set or {})}.get(name)
            other = paths.to_host(recipe) if recipe else None if self.isolated else os.environ.get(name)
            libraries = {name: os.pathsep.join(filter(None, (str(provisioned.lib), other)))}
            # Exported by the bash the command starts from too: macOS drops DYLD_* from what /bin/bash inherits.
            spec = replace(spec, env_to_set={**(spec.env_to_set or {}), **libraries})
        if provisioned is not None:
            restored = [f"export {name}={shlex.quote(value)}" for name, value in libraries.items()]
            if not self.isolated:
                # Under `strict` the private home's profile puts PATH back. Here the profiles are the user's.
                recipe_path = (spec.env_to_set or {}).get("PATH")
                path = shlex.quote(recipe_path) if recipe_path else f'{shlex.quote(str(provisioned.bin))}:"$PATH"'
                restored.append(f"export PATH={path}")
            if restored:
                spec = replace(spec, command=after_login(spec.command, "; ".join(restored)))
        if self.isolated:
            # A login shell gets the PATH its wrapper ends up with, additions of default_bash_preamble included.
            keep = f'export {LOGIN_PATH_ENV}="$PATH"'
            spec = replace(spec, bash_preamble=f"{spec.bash_preamble} && {keep}" if spec.bash_preamble else keep)
        cmd = [paths.to_host(part) for part in self.build_task_command(spec)]
        if not spec.use_bash_wrapper:
            # A missing binary then fails the process (exit 127, "not found" in its log), as in a
            # container or an srun step, instead of raising from Popen inside the orchestrator.
            exports = "".join(f"export {name}={shlex.quote(value)}; " for name, value in libraries.items())
            cmd = ["bash", "-c", f'{exports}exec -- "$@"', "bash", *cmd]
        env = self._isolated_environment(spec, provisioned) if self.isolated else self._host_environment(provisioned)
        env.update({key: paths.to_host(value) for key, value in (spec.srun_export_env or {}).items()})
        env.update(libraries)
        return cmd, env, self._working_directory(spec, paths)

    @staticmethod
    def _host_environment(provisioned: InstalledRuntime | None) -> dict[str, str]:
        """``host_isolation: inherit``: the environment of the shell, with ``provisioned`` in front."""
        env = host_environment(os.environ, _own_venv())
        if provisioned is not None:
            env["PATH"] = os.pathsep.join(filter(None, (str(provisioned.bin), env.get("PATH"))))
            env.pop("VIRTUAL_ENV", None)
            if provisioned.is_virtualenv:
                env["VIRTUAL_ENV"] = str(provisioned.prefix)
        return env

    def _isolated_environment(self, spec: LaunchSpec, provisioned: InstalledRuntime | None) -> dict[str, str]:
        """``host_isolation: strict``: the allowlist, a private home, and ``provisioned`` before the system's PATH."""
        path = [str(provisioned.bin)] if provisioned is not None else []
        path += system_path()
        if not spec.uses_runtime:
            # srtctl's own probes run `python3`; its interpreter serves where the machine has none.
            path += [str(Path(venv) / "bin") for venv in (_own_venv(),) if venv]
        home, tmp = self._private_directories()
        env = isolated_environment(os.environ, home=home, tmp=tmp, path=path, keep=spec.env_to_pass_through or ())
        if provisioned is not None and provisioned.is_virtualenv:
            env["VIRTUAL_ENV"] = str(provisioned.prefix)
        return env

    def _private_directories(self) -> tuple[Path, Path]:
        """The job's own HOME and TMPDIR, in its scratch directory; the latter elsewhere if its path is too long."""
        with self._lock:
            home = self.scratch_dir() / "home"
            if not home.exists():
                make_private_home(home)
            tmp = self.scratch_dir() / "tmp"
            if len(str(tmp)) > _MAX_TMPDIR_LENGTH:
                if self._extra_tmp is None:
                    self._extra_tmp = Path(tempfile.mkdtemp(prefix="srtctl-", dir="/tmp"))
                return home, self._extra_tmp
            tmp.mkdir(exist_ok=True)
            return home, tmp

    def _working_directory(self, spec: LaunchSpec, paths: ContainerPaths) -> str | None:
        """The recipe's ``container-workdir`` on this host, or where ``spec`` starts without one.

        Without one, an application step (``LaunchSpec.uses_runtime``) starts in the job's scratch
        directory, and srtctl's own host commands (None) where an srun step on the bare node
        would. A ``container-workdir`` that names a directory only the image has
        (``/workspace``) falls back to the same place: like the image itself it does not
        exist here, and ``Popen`` would raise on it inside the orchestrator.
        """
        workdir = self._container_workdir(spec)
        if workdir:
            host_workdir = paths.to_host(workdir)
            if os.path.isdir(host_workdir) and os.access(host_workdir, os.X_OK):
                return host_workdir
        default = str(self.scratch_dir()) if spec.uses_runtime else None
        if workdir:
            with self._lock:
                first = workdir not in self._missing_workdirs
                self._missing_workdirs.add(workdir)
            if first:
                logger.warning(
                    "launcher: host has no directory %s for srun_options container-workdir: %s; starting in %s. "
                    "Mount a host directory there (extra_mount) or remove the option",
                    host_workdir,
                    workdir,
                    f"{default}, which is removed when the job ends" if default else "the orchestrator's directory",
                )
        return default

    def launch(self, spec: LaunchSpec) -> subprocess.Popen:
        self._check_single_host(spec)
        if spec.container_image:
            image = str(spec.container_image)
            with self._lock:
                first = image not in self._ignored_images
                self._ignored_images.add(image)
            if first:
                logger.info("launcher: host ignores container image %s; commands run on this machine", image)
        cmd, env, cwd = self.host_command(spec)
        return self._start(cmd, spec, env=env, cwd=cwd)

    def _job_environment(self) -> dict[str, str]:
        # The job script and `uv run` put their own directories in front of PATH and replace
        # VIRTUAL_ENV; host_environment gives every process these back.
        return {HOST_PATH_ENV: os.environ.get("PATH", ""), HOST_VIRTUAL_ENV_ENV: os.environ.get("VIRTUAL_ENV", "")}

    def shell_command(
        self, runtime: RuntimeContext, node: str, *, image: str | None = None, container_name: str | None = None
    ) -> str:
        return f"cd {shlex.quote(str(runtime.log_dir))} && bash"

    def status_hint(self, job_id: str) -> str:
        # The orchestrator's command line names the job's output directory, which ends in the job id;
        # every other process of the job is its descendant.
        return f"ps -A -o pid,ppid,etime,command | grep -F -- {shlex.quote(job_id)} | grep -v grep"

    def validate(self, config: SrtConfig, *, serve_only: bool = False) -> list[str]:
        """The single-machine checks, plus the steps that need a container.

        Those would install into this machine, or write to a container path inside a script.
        """
        from srtctl.benchmarks import get_runner_class
        from srtctl.core.config import get_srtslurm_setting
        from srtctl.core.schema import installs_dynamo

        errors = super().validate(config, serve_only=serve_only)
        runner = None if serve_only else get_runner_class(config.benchmark.type)
        if runner is not None and not runner.runs_without_container:
            errors.append(
                f"benchmark.type: {config.benchmark.type} runs a script written for a container: it uses fixed paths "
                "such as /logs, which launcher: host cannot mount, and may install its own tools. Use benchmark.type: "
                "custom with a command that takes its output directory as an argument (see examples/host/), or manual"
            )
        if installs_dynamo(config):
            errors.append(
                "frontend.type: dynamo installs ai-dynamo into the worker's Python before it starts "
                "(dynamo.install: true) and marks it done there; launcher: host has no container to "
                "throw away, so that would change your own environment and a later job would skip its "
                "install. Add ai-dynamo to runtime.packages (or install it where your engine runs) and set "
                "dynamo.install: false"
            )
        reporting = get_srtslurm_setting("reporting") or {}
        ai_analysis = reporting.get("ai_analysis") if isinstance(reporting, dict) else None
        if isinstance(ai_analysis, dict) and ai_analysis.get("enabled"):
            errors.append(
                "reporting.ai_analysis installs Claude Code and the GitHub CLI into your home directory "
                "with curl, which launcher: host does not do; set reporting.ai_analysis.enabled: false"
            )
        if isinstance(reporting, dict) and reporting.get("s3"):
            errors.append(
                "reporting.s3 runs `pip install awscli` after the benchmark, which under launcher: host changes the "
                "virtualenv your engine runs from, or fails without one; remove reporting.s3 from srtslurm.yaml and "
                "upload outputs/<job_id>/logs yourself"
            )
        return errors

    def setup_problems(self, srtctl_source: Path, config: SrtConfig | None) -> list[str]:
        """uv to run the orchestrator, and the checkout files the recipe's services run.

        Those are etcd and NATS for the discovery plane and the OTel collector for a Dynamo
        frontend, unless the recipe points at external ones or switches them off; a missing
        one fails the job even when the service is not critical (the collector checks for
        its binary before launch). Not the rest of what ``make setup`` installs: those are
        Linux binaries, and without the Tachometer scraper or the exporters, which list no
        checkout files, only their telemetry is lost.
        """
        from srtctl.services.implicit import effective_services
        from srtctl.services.registry import get_service_kind

        problems = []
        # The job script looks uv up on PATH after putting the checkout's bin/ and ~/.local/bin
        # (where the standalone installer puts it) first.
        uv_homes = (srtctl_source / "bin" / "uv", Path.home() / ".local" / "bin" / "uv")
        if shutil.which("uv") is None and not any(path.exists() for path in uv_homes):
            problems.append("uv, which runs the orchestrator: not on PATH, bin/ or ~/.local/bin")
        for entry in effective_services(config) if config is not None else ():
            service = entry.service
            if service.external:
                continue
            problems.extend(
                f"{path}, which services[{service.name}] runs, built for this machine"
                for path in get_service_kind(service.type).checkout_files(service)
                if not (srtctl_source / path).exists()
            )
        return problems

    def setup_hint(self, srtctl_source: Path) -> list[str]:
        return [
            "Install them on this machine (uv from Homebrew or https://docs.astral.sh/uv/).",
            "See docs/cluster-config.md#launcher-host.",
        ]
