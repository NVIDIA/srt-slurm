# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``launcher: docker``: one job on the current machine, with containers under ``docker run``."""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from srtctl.core.launcher import Launcher, LaunchSpec

if TYPE_CHECKING:
    from srtctl.core.runtime import Nodes, RuntimeContext
    from srtctl.core.schema import SrtConfig

logger = logging.getLogger(__name__)

# Docker container names: [a-zA-Z0-9][a-zA-Z0-9_.-]*
_CONTAINER_NAME_UNSAFE = re.compile(r"[^a-zA-Z0-9_.-]")
JOB_ID_ENV = "SRTCTL_JOB_ID"
JOB_LABEL = "srtctl.job"
STEP_LABEL = "srtctl.step"
# Host env forwarded into every container: pyxis hands a Slurm container the whole
# submit environment, docker hands it nothing.
_PASSTHROUGH_ENV = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "NGC_API_KEY")


@dataclass
class _DockerStep:
    popen: subprocess.Popen
    container: str | None  # docker container name; None for a host process


def _gpus_flag_value(value: str) -> str:
    """Quote a ``--gpus`` value for Docker's CSV parser.

    ``--gpus device=2,3,4,5`` is split on commas into ``device=2`` plus bare
    fields that Docker reads as a GPU count ("cannot set both Count and
    DeviceIDs on device request"); the whole value must arrive wrapped in
    literal double quotes, as ``docker run --gpus '"device=2,3"'`` does.
    """
    value = str(value)
    if "," in value and not (value.startswith('"') and value.endswith('"')):
        return f'"{value}"'
    return value


class DockerLauncher(Launcher):
    """One job on the current machine: containers under ``docker run``, host commands under ``bash``.

    Every container shares the host network and IPC namespace and sees the GPUs
    ``docker_gpus`` names (every GPU by default);
    each worker's ``CUDA_VISIBLE_DEVICES`` (set inside the container by the bash
    wrapper) selects its GPUs, exactly as it does inside a Slurm step. Only
    single-node jobs whose launches are one task each are supported.
    """

    name = "docker"
    execution_mode = "container"
    runs_on_submit_host = True

    def __init__(self) -> None:
        self._steps: dict[str, _DockerStep] = {}
        self._lock = threading.Lock()
        self._counter = 0
        self._warned_srun_options: set[str] = set()

    # -- launching -----------------------------------------------------------

    def _job_label(self) -> str:
        return self.job_id() or "docker"

    def _container_name(self, step_name: str | None) -> str:
        # A relaunched step (restart, a second benchmark) gets a fresh name: the
        # previous ``--rm`` container may not be removed yet.
        with self._lock:
            self._counter += 1
            suffix = (
                step_name if step_name and step_name not in self._steps else f"{step_name or 'proc'}{self._counter}"
            )
        return _CONTAINER_NAME_UNSAFE.sub("_", f"srtctl_{self._job_label()}_{suffix}")

    @staticmethod
    def docker_image(image: str) -> str:
        """An enroot/pyxis image URI as docker expects it (``nvcr.io#nvidia/x`` -> ``nvcr.io/nvidia/x``)."""
        for prefix in ("docker://", "dockerd://"):
            image = image.removeprefix(prefix)
        return image.replace("#", "/", 1)

    def docker_command(self, spec: LaunchSpec, container_name: str) -> list[str]:
        from srtctl.core.config import get_srtslurm_setting

        assert spec.container_image
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            "--label",
            f"{JOB_LABEL}={self._job_label()}",
            "--gpus",
            _gpus_flag_value(get_srtslurm_setting("docker_gpus") or "all"),
            "--network",
            "host",
            "--ipc",
            "host",
            "--ulimit",
            "memlock=-1",
            "--ulimit",
            "stack=67108864",
            # Performance counters for nsys CPU sampling: a Slurm cluster allows them host-wide,
            # a stock Ubuntu host (perf_event_paranoid=4) refuses them to anyone without this.
            "--cap-add",
            "PERFMON",
            # NUMA affinity: SGLang/vLLM pin each rank's host memory and threads to its GPU's NUMA
            # node (set_mempolicy/sched_setaffinity); without this they log "User lacks permission
            # to set NUMA affinity" and run unpinned, which an srun step on a host without the
            # restriction does not.
            "--cap-add",
            "SYS_NICE",
            "--entrypoint",
            "",
        ]
        if spec.step_name:
            cmd.extend(["--label", f"{STEP_LABEL}={spec.step_name}"])
        mounts, pre_commands = self._mounts(spec)
        for host, container in mounts:
            cmd.extend(["-v", f"{host}:{container}"])
        cmd.extend(self._srun_option_flags(spec))
        for name in (*_PASSTHROUGH_ENV, *(spec.env_to_pass_through or ())):
            if name in os.environ:
                cmd.extend(["-e", name])
        for key, value in (spec.srun_export_env or {}).items():
            cmd.extend(["-e", f"{key}={value}"])
        cmd.extend(get_srtslurm_setting("docker_args") or [])
        cmd.append(self.docker_image(str(spec.container_image)))
        cmd.extend(self._with_pre_commands(self.build_task_command(spec), pre_commands))
        return cmd

    # srun/pyxis options a recipe may carry that have no docker meaning (or are the launcher's own job).
    _IGNORED_SRUN_OPTIONS = frozenset(
        {
            "mem",
            "container-name",
            "container-remap-root",
            "no-container-remap-root",
            "container-mount-home",
            "no-container-mount-home",
            "container-writable",
            "container-readonly",
            "distribution",
            "exclusive",
        }
    )

    def _srun_option_flags(self, spec: LaunchSpec) -> list[str]:
        """The ``docker run`` flags for the recipe's ``srun_options``: ``container-workdir`` becomes ``-w``.

        Other pyxis options either have no docker counterpart or are handled by the
        launcher itself; unknown ones are reported once so a recipe that depends on
        them is not silently changed.
        """
        flags: list[str] = []
        unknown: list[str] = []
        for key, value in (spec.srun_options or {}).items():
            if key == "container-workdir" and value:
                flags.extend(["-w", str(value)])
            elif key not in self._IGNORED_SRUN_OPTIONS:
                unknown.append(key)
        if unknown:
            with self._lock:
                new = [k for k in unknown if k not in self._warned_srun_options]
                self._warned_srun_options.update(new)
            if new:
                logger.warning("launcher: docker ignores srun_options %s", ", ".join(sorted(new)))
        return flags

    # How many directory entries to inspect for symlinks that leave a mount (HF snapshot dirs hold tens).
    _MOUNT_SCAN_LIMIT = 20_000

    def _mounts(self, spec: LaunchSpec) -> tuple[list[tuple[str, str]], list[str]]:
        """``(host, container)`` bind mounts plus the shell commands that complete them inside the container.

        A bind mount does not follow symlinks that point outside the mounted directory,
        and a HuggingFace snapshot directory (``models--org--name/snapshots/<rev>``) is
        exactly that: every weight file is a relative symlink into the hub's blob store.
        Mounted at ``/model`` on its own, the files resolve to nothing. For such a
        directory the launcher mounts the common root of the directory and its link
        targets at its own host path and creates the recipe's container path as a
        symlink to the directory, so the relative links resolve exactly as on the host.

        A container path may carry mount options (``/model:ro``). They belong to the
        bind mount, not to the path: the symlink is created at the path alone, and the
        root is mounted read-only when every mount that needs it asked for that.
        """
        mounts: list[tuple[str, str]] = []
        pre_commands: list[str] = []
        roots: dict[str, int] = {}  # root -> its index in mounts
        writable_roots: set[str] = set()
        for host, container in (spec.container_mounts or {}).items():
            root = self._escape_root(Path(host))
            if root is None:
                mounts.append((str(host), str(container)))
                continue
            target, _, options = str(container).partition(":")
            if root not in roots:
                roots[root] = len(mounts)
                mounts.append((root, root))
            if "ro" not in options.split(","):
                writable_roots.add(root)
            parent = os.path.dirname(target)
            if parent not in ("", "/"):
                pre_commands.append(f"mkdir -p {shlex.quote(parent)}")
            pre_commands.append(f"ln -sfnT {shlex.quote(os.path.realpath(host))} {shlex.quote(target)}")
            logger.info(
                "Mount %s -> %s holds symlinks into %s; mounting that root and linking %s inside the container",
                host,
                container,
                root,
                target,
            )
        for root, index in roots.items():
            if root not in writable_roots:
                mounts[index] = (root, f"{root}:ro")
        return mounts, pre_commands

    # Trees every image brings itself. A root in one of them is never mounted at its own
    # path: the host's files would replace the container's (its Python, its libraries).
    _SYSTEM_TREES: tuple[str, ...] = ("/usr", "/lib", "/lib32", "/lib64", "/libx32", "/bin", "/sbin", "/etc")

    def _escape_root(self, host: Path) -> str | None:
        """The directory that holds ``host`` and every target its symlinks escape to; None when nothing escapes."""
        if not host.is_dir():
            return None
        base = os.path.realpath(host)
        targets: set[str] = set()
        seen = 0
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            for name in (*dirnames, *filenames):
                seen += 1
                if seen > self._MOUNT_SCAN_LIMIT:
                    return self._common_root(base, targets)
                path = os.path.join(dirpath, name)
                if os.path.islink(path):
                    target = os.path.realpath(path)
                    if os.path.commonpath([base, target]) != base:
                        targets.add(target)
        return self._common_root(base, targets)

    @classmethod
    def _common_root(cls, base: str, targets: set[str]) -> str | None:
        if not targets:
            return None
        root = os.path.commonpath([base, *targets])
        if root == "/":
            logger.warning("Symlinks under %s point all over the filesystem; mounting it as is", base)
            return None
        if any(root == tree or root.startswith(tree + "/") for tree in cls._SYSTEM_TREES):
            logger.warning(
                "Symlinks under %s lead into %s, which the image provides itself; mounting it as is", base, root
            )
            return None
        return root

    @staticmethod
    def _with_pre_commands(task: list[str], pre_commands: list[str]) -> list[str]:
        """``task`` with ``pre_commands`` run first inside the same ``bash -c``."""
        if not pre_commands:
            return task
        setup = " && ".join(pre_commands)
        if len(task) == 3 and task[:2] == ["bash", "-c"]:
            return ["bash", "-c", f"{setup} && {task[2]}"]
        return ["bash", "-c", f"{setup} && exec {shlex.join(task)}"]

    def _check_single_host(self, spec: LaunchSpec) -> None:
        if spec.nodes > 1 or spec.ntasks > 1:
            raise ValueError(
                f"launcher: docker runs one task per launch; got nodes={spec.nodes} ntasks={spec.ntasks} "
                f"for {spec.step_name or shlex.join(spec.command[:3])}"
            )
        this_host = {socket.gethostname(), "localhost"}
        foreign = [n for n in spec.nodelist or () if n not in this_host]
        if foreign:
            raise ValueError(f"launcher: docker cannot place a process on {', '.join(foreign)}")

    def launch(self, spec: LaunchSpec) -> subprocess.Popen:
        self._check_single_host(spec)
        container: str | None = None
        env: dict[str, str] | None = None
        if spec.container_image:
            container = self._container_name(spec.step_name)
            cmd = self.docker_command(spec, container)
        else:
            cmd = self.build_task_command(spec)
            if spec.srun_export_env:
                env = {**os.environ, **spec.srun_export_env}
        logger.info("docker launcher command: %s", shlex.join(cmd))

        if spec.output:
            Path(spec.output).parent.mkdir(parents=True, exist_ok=True)
            with open(spec.output, "w") as out:
                # start_new_session: a host process gets its own process group so the
                # whole tree can be signalled; docker run forwards signals itself.
                popen = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        else:
            popen = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, start_new_session=True
            )
        if spec.step_name:
            with self._lock:
                self._steps[spec.step_name] = _DockerStep(popen=popen, container=container)
        return popen

    # -- signalling ----------------------------------------------------------

    def list_step_ids(
        self, job_id: str | None = None, *, unique_names: set[str] | None = None
    ) -> dict[str, str] | None:
        # Step names are the registry keys, so they are unique by construction.
        with self._lock:
            return {
                name: step.container or str(step.popen.pid)
                for name, step in self._steps.items()
                if step.popen.poll() is None
            }

    def signal_step(
        self, step_name: str, sig: str = "TERM", *, step_ids: dict[str, str] | None = None, full: bool = True
    ) -> bool:
        """``docker kill --signal`` for a container, ``killpg`` for a host process.

        ``docker run`` forwards signals too, but ``docker kill`` reaches the
        container even if its client is gone.
        """
        with self._lock:
            step = self._steps.get(step_name)
        if step is None or step.popen.poll() is not None:
            return False
        if step.container is not None:
            if shutil.which("docker") is None:
                return False
            result = subprocess.run(
                ["docker", "kill", f"--signal={sig}", step.container],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if result.returncode != 0:
                logger.warning("docker kill --signal=%s %s failed: %s", sig, step.container, result.stderr.strip())
                return False
        else:
            try:
                os.killpg(step.popen.pid, signal.Signals[f"SIG{sig}"])
            except (ProcessLookupError, PermissionError, KeyError) as exc:
                logger.warning("killpg SIG%s %s failed: %s", sig, step_name, exc)
                return False
        logger.info("Sent SIG%s to %s", sig, step_name)
        return True

    # -- placement -----------------------------------------------------------

    def nodes(
        self,
        *,
        frontend_dedicated_node: bool = False,
        client_dedicated_node: bool = False,
        etcd_nats_dedicated_node: bool = False,
        colocate_dedicated_nodes: bool = True,
        engine_nodes: int | None = None,
        pools: Sequence[tuple[str, int]] = (),
    ) -> Nodes:
        from srtctl.core.runtime import Nodes

        return Nodes.from_nodelist(
            [socket.gethostname()],
            frontend_dedicated_node=frontend_dedicated_node,
            client_dedicated_node=client_dedicated_node,
            etcd_nats_dedicated_node=etcd_nats_dedicated_node,
            colocate_dedicated_nodes=colocate_dedicated_nodes,
            engine_nodes=engine_nodes,
            pools=pools,
        )

    def node_ip(self, hostname: str, network_interface: str | None = None) -> str:
        # Every container runs with --network host on this one machine.
        return "127.0.0.1"

    def job_id(self) -> str | None:
        return os.environ.get(JOB_ID_ENV)

    # -- submission ----------------------------------------------------------

    def submit(self, script_path: Path) -> str:
        now = time.time()
        return f"docker-{time.strftime('%Y%m%d-%H%M%S', time.localtime(now))}-{int(now * 1000) % 1000:03d}"

    def start(self, job_id: str, job_output_dir: Path) -> int:
        """Run the staged job script in the foreground, teeing it to ``logs/sweep_<job_id>.log``.

        Runs in the foreground so a sweep's jobs take the machine's GPUs one at a time.
        """
        script = job_output_dir / "sbatch_script.sh"
        log_path = job_output_dir / "logs" / f"sweep_{job_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
        env[JOB_ID_ENV] = job_id
        with open(log_path, "a") as log:
            proc = subprocess.Popen(
                ["bash", str(script)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True
            )
            assert proc.stdout is not None
            while True:
                try:
                    for line in proc.stdout:
                        log.write(line)
                        log.flush()
                        sys.stderr.write(line)
                    break
                except KeyboardInterrupt:
                    # Ctrl+C also reached the orchestrator (same process group); keep
                    # streaming while it cleans up.
                    continue
            return proc.wait()

    def shell_command(
        self, runtime: RuntimeContext, node: str, *, image: str | None = None, container_name: str | None = None
    ) -> str:
        return f"docker exec -it $(docker ps -q --filter label={JOB_LABEL}={runtime.job_id} | head -1) bash"

    def status_hint(self, job_id: str) -> str:
        return f"docker ps --filter label={JOB_LABEL}={job_id}"

    # -- validation ----------------------------------------------------------

    def validate(self, config: SrtConfig) -> list[str]:
        from srtctl.core.config import get_srtslurm_setting

        errors = []
        topology = config.topology
        if config.total_nodes > 1:
            errors.append(f"needs {config.total_nodes} nodes; launcher: docker runs on one machine")
        if topology.het_components(
            infra_dedicated=config.infra_dedicated_node,
            cluster_default=get_srtslurm_setting("use_het_jobs", False),
        ):
            errors.append("resources.het_jobs is a Slurm heterogeneous job; set it false")
        if config.frontend.placement.dedicated:
            errors.append("frontend.placement.dedicated needs a second node")
        if config.benchmark.placement.dedicated:
            errors.append("benchmark.placement.dedicated needs a second node")
        if config.infra_dedicated_node:
            errors.append("a dedicated infra node (etcd/NATS) needs a second node")
        if config.pool_services:
            errors.append("services[].nodes (pools) need nodes of their own")
        if config.backend.get_srun_config().launch_per_endpoint:
            errors.append(
                f"engine {config.backend_type} launches each endpoint as one multi-task MPI step, "
                "which launcher: docker does not support"
            )
        images = {"model.container": str(config.model.container)}
        images.update({f"roles.{role}.container": image for role, image in config.role_containers.items()})
        for key, image in images.items():
            if os.path.expandvars(image).startswith(("/", "./")):
                errors.append(f"{key} is an enroot image file ({image}); launcher: docker needs a docker image name")
        return errors
