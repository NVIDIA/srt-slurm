#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Unified job submission interface for srtctl.

This is the main entrypoint for submitting benchmarks via YAML configs.

Usage:
    srtctl apply -f config.yaml                     # Submit job
    srtctl apply -f config.yaml -o /path/to/logs   # Submit with custom output dir
    srtctl dry-run -f sweep.yaml --sweep            # Dry run sweep
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

from srtctl.cli.arguments import BAKE_DEFAULT_TIME_LIMIT, add_status_server_arguments

if TYPE_CHECKING:
    from rich.console import Console

    from srtctl.cli.apply_report import ApplyReport
    from srtctl.core.git_state import GitSnapshotSource
    from srtctl.core.launcher import Launcher
    from srtctl.core.power_default import PowerDefaultDecision
    from srtctl.core.schema import SrtConfig
    from srtctl.core.validation import PreflightResult

logger = logging.getLogger(__name__)
console: Console
_report: ApplyReport | None = None


def __getattr__(name: str) -> Any:
    if name == "console":
        return _get_console()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_console() -> Console:
    global console
    if "console" not in globals():
        from rich.console import Console

        console = Console()
    return console


def _get_report() -> ApplyReport:
    global _report
    if _report is None:
        from srtctl.cli.apply_report import ApplyReport

        _report = ApplyReport()
    return _report


def _recipe_errors() -> tuple[type[Exception], ...]:
    from marshmallow import ValidationError
    from ruamel.yaml.error import YAMLError as RuamelYAMLError
    from yaml import YAMLError

    return ValueError, YAMLError, RuamelYAMLError, ValidationError


# Keep the submission hooks replaceable for mock submissions and library callers.
def get_srtslurm_setting(key: str, default: Any = None) -> Any:
    from srtctl.core.config import get_srtslurm_setting as setting

    return setting(key, default)


def load_config(path: Path | str) -> SrtConfig:
    from srtctl.core.config import load_config as load

    return load(path)


def load_cluster_config() -> dict[str, Any] | None:
    from srtctl.core.config import load_cluster_config as load

    return load()


def cluster_port_bases() -> dict[str, int]:
    from srtctl.core.config import cluster_port_bases as bases

    return bases()


def generate_override_configs(
    raw_config: dict[str, Any], selector: str | None = None
) -> list[tuple[str, dict[str, Any]]]:
    from srtctl.core.config import generate_override_configs as generate

    return generate(raw_config, selector=selector)


def resolve_config_with_defaults(user_config: dict[str, Any], cluster_config: dict[str, Any] | None) -> dict[str, Any]:
    from srtctl.core.config import resolve_config_with_defaults as resolve

    return resolve(user_config, cluster_config)


def write_git_state_snapshot(output_path: Path, sources: Iterable[GitSnapshotSource]) -> bool:
    from srtctl.core.git_state import write_git_state_snapshot as write

    return write(output_path, sources)


def capture_fingerprint(extra_probes: dict[str, Any] | None = None) -> dict[str, Any]:
    from srtctl.core.fingerprint import capture_fingerprint as capture

    return capture(extra_probes)


def load_lockfile_fingerprints(path: Path) -> dict[str, Any] | None:
    from srtctl.core.lockfile import load_lockfile_fingerprints as load

    return load(path)


def get_launcher() -> Launcher:
    from srtctl.core.launcher import get_launcher as launcher

    return launcher()


def preflight_config_variants(raw_config: dict[str, Any], **kwargs: Any) -> list[PreflightResult]:
    from srtctl.core.validation import preflight_config_variants as preflight

    return preflight(raw_config, **kwargs)


def create_job_record(*args: Any, **kwargs: Any) -> bool:
    from srtctl.core.status import create_job_record as create

    return create(*args, **kwargs)


def write_launch_plan(*args: Any, **kwargs: Any) -> Path:
    from srtctl.launch_plan import write_launch_plan as write

    return write(*args, **kwargs)


def default_configs_dir() -> Path:
    from srtctl.core.image_bake import default_configs_dir as configs_dir

    return configs_dir()


def bake_image(*args: Any, **kwargs: Any) -> int:
    from srtctl.core.image_bake import bake_image as bake

    return bake(*args, **kwargs)


def serve_status_server(**kwargs: Any) -> None:
    from srtctl.status_server.server import serve

    serve(**kwargs)


# Rendered --set/--unset overrides for the current invocation; echoed into every
# submission record so a caller can see exactly what was applied.
_active_overrides: list[str] = []
# "dynamo.source: refs/pull/14000/head -> <sha>" notes from pinning source revs at
# submit time; echoed the same way so a caller can see exactly what will build.
_pinned_sources: list[str] = []


def _record_submission(data: dict) -> None:
    if _active_overrides:
        data["applied_overrides"] = list(_active_overrides)
    if _pinned_sources:
        data["pinned_sources"] = list(_pinned_sources)
    _get_report().submitted(data)


def _format_preflight_error(label: str, results: list[Any]) -> str:
    lines = [f"Preflight failed for {label}:"]
    for result in results:
        for issue in result.errors:
            lines.append(f"- {issue.field}: {issue.message}")
    return "\n".join(lines)


def _assert_preflight_passed(raw_config: dict[str, Any], *, label: str, decided: SrtConfig | None = None) -> None:
    from srtctl.contract.failures import FailureCode, SrtFailure

    results = preflight_config_variants(
        raw_config,
        cluster_config=load_cluster_config(),
        decided=decided,
    )
    failed = [result for result in results if not result.ok]
    if failed:
        raise SrtFailure(
            FailureCode.PREFLIGHT_FAILED,
            _format_preflight_error(label, failed),
            issues=[
                {"code": issue.code, "field": issue.field, "message": issue.message}
                for result in failed
                for issue in result.errors
            ],
        )


def _install_mock_submit_patches() -> list:
    """Stub the subset of `submit_with_orchestrator` that reaches real infra.

    - `subprocess.run(["sbatch", ...])` is replaced with a fake that returns a
      synthetic job id so the rest of the submit flow continues through the
      real config write + metadata + _record_submission path.
    - `validate_setup` and `create_job_record` are stubbed so mock runs do not
      probe the cluster install or POST to a real status endpoint.
    """
    from unittest.mock import patch

    original_run = subprocess.run

    def _fake_subprocess_run(cmd, *args, **kwargs):
        is_sbatch = (
            isinstance(cmd, list | tuple)
            and len(cmd) > 0
            and (cmd[0] == "sbatch" or (isinstance(cmd[0], str) and cmd[0].endswith("sbatch")))
        )
        if not is_sbatch:
            return original_run(cmd, *args, **kwargs)
        import time as _time

        job_id = str(400_000 + int(_time.time() * 100) % 100_000)
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=f"Submitted batch job {job_id}\n",
            stderr="",
        )

    patchers = [
        patch("subprocess.run", _fake_subprocess_run),
        patch("srtctl.cli.submit.validate_setup"),
        patch("srtctl.cli.submit.create_job_record"),
    ]
    for p in patchers:
        p.start()
    return patchers


def _spawn_mock_worker(submission: dict, tick_s: float) -> None:
    """Detach a `srtctl.cli.mock_worker` subprocess to drive the full orchestrator.

    Writes worker stdout+stderr to <output_dir>/mock_worker.log so the parent
    process can exit cleanly while the child keeps ticking.
    """
    output_dir = Path(submission["output_dir"])
    config_path = submission["runtime_config_path"]
    job_id = submission["slurm_job_id"]
    log_path = output_dir / "mock_worker.log"
    log_fh = log_path.open("w")
    subprocess.Popen(
        [
            sys.executable,
            "-m",
            "srtctl.cli.mock_worker",
            "--config",
            str(config_path),
            "--output-dir",
            str(output_dir),
            "--job-id",
            str(job_id),
            "--tick-s",
            str(tick_s),
        ],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )


def get_job_name(config: SrtConfig) -> str:
    """Get job name, using RUNNER_NAME if available, otherwise config name.

    This allows multi-runner setups to have unique job names for cleanup.

    Args:
        config: SrtConfig with the base job name

    Returns:
        Job name: RUNNER_NAME if set, otherwise config.name
    """
    runner_name = os.environ.get("RUNNER_NAME")
    if runner_name:
        return runner_name
    return config.name


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _host_setup_source(config: SrtConfig) -> str:
    """Where the effective host_setup came from: the recipe or srtslurm.yaml.

    resolve_config_with_defaults only injects default_host_setup when the recipe
    omits the block entirely, so an exact match against the cluster default
    identifies it. Worth showing: an unexpected `sudo` in the dry-run output is
    much easier to chase when you know which file to open.
    """
    default = get_srtslurm_setting("default_host_setup")
    if isinstance(default, dict):
        commands = list(default.get("commands") or [])
        teardown = list(default.get("teardown") or [])
        if commands == config.host_setup.commands and teardown == config.host_setup.teardown:
            return "srtslurm.yaml (default_host_setup)"
    return "recipe"


def _engine_bool(value: object) -> str:
    """Render an engine-yaml boolean the way the YAML file will spell it."""
    return "unset" if value is None else str(value).lower()


def _metrics_suffix(service) -> str:
    """`` metrics=[name]:<port><path>[@first]`` per endpoint tachometer will scrape (the recipe's or the kind's)."""
    from srtctl.services import get_service_kind

    endpoints = get_service_kind(service.type).metrics(service)
    if not endpoints:
        return ""
    parts = [
        f"{endpoint.name or ''}:{endpoint.port}{endpoint.path}" + ("@first" if endpoint.nodes == "first" else "")
        for endpoint in endpoints
    ]
    return " metrics=" + ",".join(parts)


def show_config_details(config: SrtConfig, power_default: PowerDefaultDecision | None = None) -> None:
    """Display container mounts and environment variables for dry-run verification.

    Shows all mounts (from built-in defaults, srtslurm.yaml, and recipe) and all
    environment variables (global and backend per-mode) so users can verify their
    config is correct before submitting, and the power telemetry default decision.
    """
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    from srtctl.backends import SGLangBackend, TileRTBackend, VLLMBackend, VLLMMooncakeKVStoreConfig
    from srtctl.backends.base import WorkerMode
    from srtctl.core.log_spool import SYNC_INTERVAL_SECONDS as SPOOL_SYNC_INTERVAL_SECONDS
    from srtctl.core.runtime import resolve_local_model_mount, resolve_model_path
    from srtctl.core.schema import installs_dynamo, power_telemetry_runs
    from srtctl.core.yaml_io import yaml_dump
    from srtctl.frontends.dynamo import router_policy_config_path
    from srtctl.ports import MOONCAKE_MASTER_PORT

    console = _get_console()

    console.print(f"Launcher: {get_launcher().name}")
    if config.output.spool_dir is None:
        console.print("Step logs: written into the log directory directly", crop=False)
    else:
        console.print(
            f"Step logs: written to {config.output.spool_dir}/<job_id>.<restart count>/ on the orchestrator's node "
            f"(output.spool_dir), copied into the log directory every {SPOOL_SYNC_INTERVAL_SECONDS:.0f} s "
            "and at teardown",
            crop=False,
        )
    if config.frontend.client_side_load_balancing:
        console.print("frontend.load_balancer: client (SRT_FRONTEND_URLS is resolved at job startup)", crop=False)
    docker_args = get_srtslurm_setting("docker_args")
    if docker_args:
        console.print(f"Extra docker run args: {' '.join(docker_args)}", crop=False)
    visible_devices_env = get_srtslurm_setting("visible_devices_env", "CUDA_VISIBLE_DEVICES")
    console.print(f"GPU subset visibility variable: {visible_devices_env}")
    for role, spec in config.roles.items():
        layout = spec.gpu_layout
        if layout:
            slots = " | ".join(",".join(str(i) for i in sorted(slot)) for slot in layout)
            console.print(
                f"{role}: gpu_indices={slots} ({visible_devices_env} per worker; {len(layout)} worker(s) per node)",
                crop=False,
            )
        policy = spec.restart
        if policy.enabled:
            console.print(
                f"{role}: restart={policy.policy}, max_restarts={policy.max_restarts}, "
                f"backoff_seconds={policy.backoff_seconds:g}, max_backoff_seconds={policy.max_backoff_seconds:g}",
                crop=False,
            )
    if config.role_backends or config.role_containers:
        for role, backend in config.active_role_backends():
            console.print(f"{role}: engine={backend.type}, container={config.worker_container_for_role(role)}")

    if config.frontend.type == "dynamo" and not config.dynamo.sidecar:
        from srtctl.backends.trtllm import TRTLLMBackend

        if isinstance(config.backend, TRTLLMBackend):
            descriptions = {
                "--publish-metrics": "metrics only",
                "--publish-events-and-metrics": "metrics and KV events",
            }
            publication = [f"{flag} ({descriptions[flag]})" for flag in config.backend.dynamo_metrics_flags]
            console.print(
                Panel(
                    "\n".join(publication) or "No publication flag (backend.publish_metrics: false)",
                    title="Dynamo TRT-LLM Metrics",
                    border_style="cyan",
                )
            )

    from srtctl.backends.trtllm import TRTLLMBackend

    trtllm_statistics = []
    for role, backend in config.active_role_backends():
        if not isinstance(backend, TRTLLMBackend):
            continue
        mode = cast(WorkerMode, role)
        if backend.numa_cpu_bind:
            description = "GPU-local CPU affinity (numactl --cpunodebind=<node>)"
            if policy := backend.numa_wrapper_policy:
                description += f" and {policy.description} ({policy.flag})"
            console.print(f"TRT-LLM NUMA ({mode}): {description}")
            environment = {**backend.get_environment_for_mode(mode), **config.environment}
            affinity = environment["TLLM_NUMA_AWARE_WORKER_AFFINITY"]
            console.print(f"{mode}: TLLM_NUMA_AWARE_WORKER_AFFINITY={affinity} (effective)")
        # Engine-yaml statistics keys srtctl defaults at config load
        # (expand_trtllm_engine_defaults, expand_trtllm_serve_defaults,
        # expand_observability). Shown for both frontends so a run that expects
        # the iteration-level trtllm_* gauges can see before submitting that
        # enable_iter_perf_stats is off.
        section = backend.get_config_for_mode(mode)
        trtllm_statistics.append(
            f"{mode}: enable_iter_perf_stats={_engine_bool(section.get('enable_iter_perf_stats'))}, "
            f"return_perf_metrics={_engine_bool(section.get('return_perf_metrics'))}"
        )
    if trtllm_statistics:
        trtllm_statistics.append("(engine yaml; the iteration-level trtllm_* gauges need enable_iter_perf_stats: true)")
        console.print(Panel("\n".join(trtllm_statistics), title="TRT-LLM Engine Statistics", border_style="cyan"))

    if config.frontend.type == "vllm":
        from srtctl.backends.vllm import find_vllm_orchestration_recipe_flags

        if isinstance(config.backend, VLLMBackend):
            orchestration_flags = find_vllm_orchestration_recipe_flags(config.backend)
            if orchestration_flags:
                for role, flag_name in orchestration_flags:
                    console.print(
                        "[yellow]WARNING:[/] "
                        f"roles.{role}.args.{flag_name} is set in the recipe but srtslurm "
                        "derives this from the job topology at runtime; remove it from the recipe "
                        "to avoid confusion (the configured value is ignored)."
                    )

    # --- Container Mounts ---
    mounts_table = Table(title="Container Mounts", show_lines=False, pad_edge=False)
    mounts_table.add_column("Source", style="dim", width=14)
    mounts_table.add_column("Host Path", style="green")
    mounts_table.add_column("Container Path", style="cyan")

    # Built-in mounts
    if config.model.hf_snapshot_path:
        console.print(f"Pinned HF model snapshot (engine and benchmark): {config.model.hf_snapshot_path}")
    try:
        model_path, is_hf_model = resolve_model_path(config.model.path)
    except (FileNotFoundError, ValueError):
        model_path = Path(os.path.expandvars(config.model.path))
        is_hf_model = config.model.path.startswith("hf:")
    if not is_hf_model:
        model_mount, model_mount_target, _ = resolve_local_model_mount(model_path)
        mounts_table.add_row("built-in", str(model_mount), str(model_mount_target))
    mounts_table.add_row("built-in", "<log_dir>", "/logs")

    # Cluster-level mounts from srtslurm.yaml
    cluster_mounts = get_srtslurm_setting("default_mounts")
    if cluster_mounts:
        for host_path, container_path in cluster_mounts.items():
            expanded = os.path.expandvars(host_path)
            mounts_table.add_row("srtslurm.yaml", expanded, container_path)

    # Recipe extra_mount (simple string mounts)
    if config.extra_mount:
        for mount_spec in config.extra_mount:
            parts = mount_spec.split(":", 1)
            if len(parts) == 2:
                expanded_host = os.path.expanduser(os.path.expandvars(parts[0]))
                mounts_table.add_row("recipe", expanded_host, parts[1])
            else:
                expanded_host = os.path.expanduser(os.path.expandvars(mount_spec))
                mounts_table.add_row("recipe", expanded_host, mount_spec)

    # Recipe container_mounts (FormattablePath mounts)
    if config.container_mounts:
        for host_template, container_template in config.container_mounts.items():
            mounts_table.add_row("recipe", str(host_template), str(container_template))

    # InferenceX workspace, mounted by RuntimeContext.from_config when
    # INFMAX_WORKSPACE is set in the submitting environment (core/runtime.py).
    #
    # It comes from the environment rather than the recipe, which is exactly why it has
    # to be shown: nothing in the config file mentions it, so a reader comparing recipe
    # to dry-run sees a complete picture and is wrong. Recipes whose benchmark command
    # lives under /infmax-workspace (the agentic suites) fail with exit 127 twelve
    # minutes in when it is missing, and the dry-run gave no hint either way -- the
    # table listed every other mount, which made its absence read as "no such mount
    # exists" rather than "not set".
    infmax_ws = os.environ.get("INFMAX_WORKSPACE")
    if infmax_ws:
        mounts_table.add_row("INFMAX_WORKSPACE", infmax_ws, "/infmax-workspace")
    elif "/infmax-workspace" in str(config.benchmark.command or ""):
        mounts_table.add_row(
            "[red]MISSING[/]",
            "[red]INFMAX_WORKSPACE is not set in this environment[/]",
            "[red]/infmax-workspace[/]",
        )

    console.print(Panel(mounts_table, border_style="green"))

    if not infmax_ws and "/infmax-workspace" in str(config.benchmark.command or ""):
        console.print(
            "[red bold]ERROR:[/] this recipe runs its benchmark from /infmax-workspace, "
            "but INFMAX_WORKSPACE is not set, so that mount will be absent and the "
            "benchmark command will fail with exit 127 after the workers have loaded. "
            "Export INFMAX_WORKSPACE=<path to the InferenceX checkout> before submitting."
        )

    # --- SLURM heterogeneous job structure ---
    het_components = config.topology.het_components(
        infra_dedicated=config.infra_dedicated_node,
        cluster_default=get_srtslurm_setting("use_het_jobs", False),
    )
    if het_components is not None:
        het_table = Table(title="SLURM Heterogeneous Job", show_lines=False, pad_edge=False)
        het_table.add_column("Group", style="dim", width=5)
        het_table.add_column("Side", style="cyan", width=8)
        het_table.add_column("Nodes", style="white", justify="right", width=6)
        het_table.add_column("Segment", style="white", justify="right", width=8)
        het_table.add_column("GPUs/node", style="white", justify="right", width=10)
        het_table.add_column("Infra", style="dim")
        for c in het_components:
            infra_note = "first node" if c.name == "prefill" and config.infra_dedicated_node else ""
            het_table.add_row(
                str(c.group),
                c.name,
                str(c.nodes),
                str(c.segment),
                str(c.gpus_per_node),
                infra_note,
            )
        console.print(Panel(het_table, border_style="magenta"))

    # --- Environment Variables ---
    dynamo_environment = config.dynamo.get_wheel_environment()
    has_env = bool(config.environment or dynamo_environment)
    backend = config.backend
    mode_envs: list[tuple[str, dict[str, str]]] = []
    for role, role_backend in config.active_role_backends():
        env = config.roles[role].env
        if isinstance(role_backend, TileRTBackend):
            env = role_backend.get_environment_for_mode(cast(WorkerMode, role))
        if env:
            has_env = True
            mode_envs.append(("aggregated" if role == "agg" else role, dict(env)))
    if config.benchmark.env:
        has_env = True
        mode_envs.append(("benchmark", dict(config.benchmark.env)))

    mooncake_cfg = backend.mooncake_kv_store
    if mooncake_cfg is not None and mooncake_cfg.env:
        has_env = True
        mode_envs.append(("mooncake", dict(mooncake_cfg.env)))

    if has_env:
        env_table = Table(title="Environment Variables", show_lines=False, pad_edge=False)
        env_table.add_column("Scope", style="dim", width=14)
        env_table.add_column("Variable", style="yellow")
        env_table.add_column("Value", style="white")

        for var, val in sorted(dynamo_environment.items()):
            env_table.add_row("dynamo", var, val)

        for var, val in sorted(config.environment.items()):
            env_table.add_row("global", var, val)

        for mode_name, env in mode_envs:
            for var, val in sorted(env.items()):
                env_table.add_row(mode_name, var, val)

        console.print(Panel(env_table, border_style="yellow"))
    else:
        console.print("[dim]No custom environment variables configured.[/]")

    # --- Shadow engine recovery (engine.failover, vLLM + Dynamo GPU Memory Service) ---
    failover = config.backend.failover
    if failover is not None:
        from srtctl.backends.vllm import FAILOVER_LOCK_FILENAME, failover_root

        root = failover_root(failover.shared_dir, "<job_id>")
        restart_roles = [
            role
            for role in ("prefill", "decode", "agg")
            if getattr(getattr(config.resources, f"{role}_restart", None), "enabled", False)
        ]
        relaunch = (
            f"roles.{{{','.join(restart_roles)}}}.restart relaunches an exited engine in place as the new shadow"
            if restart_roles
            else "none: an exited engine's step ends and roles.<role>.critical decides (add roles.<role>.restart)"
        )
        lines = [
            f"engines per worker: {failover.engines_per_worker} (engine 0 + {failover.shadow_engines} shadow)",
            (
                f"shared dir: {root}/<role>_<index>/  (gms_*.sock, {FAILOVER_LOCK_FILENAME}; node-local, every "
                "container on the node)"
            ),
            (
                "per worker and node: the gms service (one instance per worker, listed under Services) then steps "
                "<role>_<index>_<node> and <role>_<index>_<node>_e<k>"
            ),
            "engine flags: --load-format gms --gms-shadow-mode (no --device-ids; CUDA_VISIBLE_DEVICES is pinned)",
            (
                "engine env: ENGINE_ID, GMS_SOCKET_DIR, FAILOVER_LOCK_PATH, DYN_VLLM_GMS_SHADOW_MODE=true, "
                "DYN_SYSTEM_STARTING_HEALTH_STATUS=notready"
            ),
            f"engine relaunch: {relaunch}",
        ]
        console.print(Panel("\n".join(lines), title="Shadow Engine Recovery (engine.failover)", border_style="magenta"))
        console.print(
            "[yellow]NOTE:[/] two engines share each GPU: size gpu-memory-utilization so the active engine's KV "
            "cache leaves room for the shadow's CUDA context, graphs and communicator buffers. To test a failover "
            "kill the engine process, not its step (see docs/shadow-engine-recovery.md)."
        )

    # --- Host setup (runs on the bare node, outside the container) ---
    if config.host_setup.enabled:
        host_table = Table(title="Host Setup (outside container)", show_lines=False, pad_edge=False)
        host_table.add_column("Phase", style="dim", width=10)
        host_table.add_column("Command", style="white")
        for command in config.host_setup.commands:
            host_table.add_row("setup", command)
        for command in config.host_setup.teardown:
            host_table.add_row("teardown", command)
        console.print(Panel(host_table, border_style="red"))

        setup = config.host_setup
        source = _host_setup_source(config)
        console.print(
            f"[dim]host_setup:[/] nodes={setup.nodes} "
            f"ignore_failure={str(setup.ignore_failure).lower()} "
            f"timeout_seconds={setup.timeout_seconds} [dim]source: {source}[/]"
        )
        if any("sudo" in command for command in [*setup.commands, *setup.teardown]):
            console.print(
                "[yellow]NOTE:[/] host_setup runs as you, not root. Confirm passwordless sudo on a "
                "compute node first (`srun --jobid <job> --overlap -w <node> sudo -n true`); "
                "a sudo that prompts will hang until timeout_seconds and fail the job."
            )
        if setup.commands and not setup.teardown:
            console.print(
                "[yellow]NOTE:[/] no host_setup.teardown configured — any node state set here "
                "outlives this allocation and is inherited by the next job on these nodes."
            )

    # --- Chaos fault injection (runs concurrently alongside the benchmark) ---
    if config.chaos.enabled:
        chaos_table = Table(title="Chaos Fault Injection", show_lines=False, pad_edge=False)
        chaos_table.add_column("#", style="dim", width=5, justify="right")
        chaos_table.add_column("After", style="cyan", width=10, justify="right")
        chaos_table.add_column("Type", style="yellow", width=16)
        chaos_table.add_column("Role", style="white", width=8)
        chaos_table.add_column("Target / Options", style="white")
        for idx, ev in enumerate(config.chaos.events):
            if ev.type == "rolling_restart":
                detail = (
                    f"max_unavailable={ev.max_unavailable} "
                    f"{'graceful' if ev.graceful else 'force'} timeout={ev.timeout_seconds:g}s"
                )
            else:
                parts = [f"workers={ev.workers}"]
                proc = ev.effective_process
                if proc is not None:
                    parts.append(f"process={proc} rank={ev.rank}")
                if ev.type == "kill":
                    parts.append(f"SIG{ev.normalized_signal}")
                    if ev.respawn:
                        parts.append("respawn")
                    if ev.wait_ready:
                        parts.append("wait_ready")
                elif ev.type == "freeze":
                    parts.append(
                        f"duration={ev.duration_seconds:g}s" if ev.duration_seconds is not None else "hold-until-end"
                    )
                detail = " ".join(parts)
            label = f" [{ev.name}]" if ev.name else ""
            chaos_table.add_row(str(idx), f"+{ev.after_seconds:g}s", ev.type, ev.role, detail + label)
        if config.chaos.schedule is not None:
            sched = config.chaos.schedule
            sched_parts = [
                f"mean={sched.mean_interval_seconds:g}s",
                f"min={sched.min_interval_seconds:g}s",
                f"workers={sched.workers}",
            ]
            if sched.max_events is not None:
                sched_parts.append(f"max={sched.max_events}")
            if sched.respawn and sched.type == "kill":
                sched_parts.append("respawn")
            if sched.wait_ready and sched.type == "kill":
                sched_parts.append("wait_ready")
            chaos_table.add_row(
                "soak",
                f"+{sched.initial_delay_seconds:g}s",
                sched.type,
                sched.role,
                " ".join(sched_parts),
            )
        console.print(Panel(chaos_table, border_style="yellow" if config.chaos.leashed else "red"))
        meta_parts = [f"hot_metric={config.chaos.hot_metric}"]
        if config.chaos.leashed:
            meta_parts.append("leashed=true (observe only; no signals sent)")
        if config.chaos.min_healthy > 0:
            meta_parts.append(f"min_healthy={config.chaos.min_healthy}")
        if config.chaos.seed is not None:
            meta_parts.append(f"seed={config.chaos.seed}")
        console.print(f"[dim]chaos:[/] -> chaos_events.json ({' '.join(meta_parts)})")

    # --- Port bases (srtslurm.yaml) ---
    port_bases = cluster_port_bases()
    if port_bases:
        moved = ", ".join(f"{kind} ports start at {base}" for kind, base in port_bases.items())
        console.print(f"[bold cyan]Port bases:[/] {moved} [dim]source: srtslurm.yaml port_bases[/]")

    # --- Node release before post-processing (srtslurm.yaml) ---
    if get_srtslurm_setting("release_nodes_before_postprocess", False):
        console.print(
            "[bold cyan]Node release:[/] after workers stop, the job shrinks to its batch host "
            "(scontrol update NodeList=<batch host>); the S3 upload and AI analysis run there "
            "[dim]source: srtslurm.yaml release_nodes_before_postprocess[/]"
        )

    # --- post_eval (RUN_EVAL / EVAL_ONLY dispatch) ---
    if config.post_eval.passthrough_env or config.post_eval.command or config.post_eval.container_image:
        console.print("[bold cyan]Post-eval dispatch:[/]")
        if config.post_eval.command:
            console.print(f"    [yellow]command:[/] {shlex.join(config.post_eval.command)}", crop=False)
        if config.post_eval.passthrough_env:
            console.print(f"    [yellow]passthrough_env:[/] {', '.join(config.post_eval.passthrough_env)}", crop=False)
        if config.post_eval.container_image:
            console.print(f"    [yellow]container_image:[/] {config.post_eval.container_image}", crop=False)

    # --- services (see docs/services.md) ---
    # Plain lines, not a Table: repo URLs and long argv overflow a narrow console and a
    # Table would wrap or truncate them. crop=False keeps each value intact on one line.
    from srtctl.services.implicit import effective_services
    from srtctl.services.registry import get_service_kind

    effective = effective_services(config)
    if effective:
        console.print("[bold cyan]Services:[/]")
        for entry in effective:
            service = entry.service
            console.print(
                f"  [cyan]{service.name}[/] [dim]type={service.type} placement={service.effective_placement}"
                f"{' per=worker' if service.effective_per == 'worker' else ''} "
                f"start={service.effective_start} critical={str(service.effective_critical).lower()}"
                f"{f' nodes={service.nodes}' if service.nodes is not None else ''}"
                f"{' terminal' if service.terminal else ''}"
                f"{_metrics_suffix(service)}[/]"
            )
            if entry.implicit:
                console.print(
                    f"    [yellow]implied by:[/] {entry.reason} (declare a service named {service.name} to change it)"
                )
            if service.external:
                console.print(f"    [yellow]external:[/] {service.external} (not launched)", crop=False)
                continue
            console.print(f"    [yellow]command:[/] {shlex.join(service.preview_command())}", crop=False)
            container = service.container or get_service_kind(service.type).container_fallback(config)
            launch_kind = get_service_kind(service.type)
            container_label = "<host-native>" if launch_kind.host_native(service) else container or "<job container>"
            console.print(f"    [yellow]container:[/] {container_label}")
            if service.source is not None:
                console.print(f"    [yellow]source:[/] {service.source.git} @ {service.source.rev}", crop=False)
                if service.source.path:
                    console.print(f"    [yellow]source.path:[/] {service.source.path}")
            if service.build_command:
                console.print(f"    [yellow]build_command:[/] {shlex.join(service.build_command)}", crop=False)
            if service.readiness is not None:
                console.print(f"    [yellow]readiness:[/] {service.readiness.describe()}")
            elif get_service_kind(service.type).default_readiness_ports:
                ports = ", ".join(f"tcp/{p}" for p in get_service_kind(service.type).default_readiness_ports)
                console.print(f"    [yellow]readiness:[/] {ports} (kind default)")
            if service.options:
                console.print(f"    [yellow]options:[/] {service.options}", crop=False)
            if service.preamble:
                console.print(f"    [yellow]preamble:[/] {service.preamble.strip()}", crop=False)
            if service.type not in ("etcd", "nats"):  # the discovery plane never gets its own address
                console.print(f"    [yellow]inherit_discovery_env:[/] {str(service.inherit_discovery_env).lower()}")
            for var, val in sorted(service.env.items()):
                console.print(f"    [yellow]env.{var}:[/] {val}", crop=False)

    # --- srun options ---
    if config.reuse_container:
        console.print(
            "[dim]reuse_container: true[/] --container-name=srtctl_<image hash>_<job id>:no_exec "
            "[dim](shared per image and root-remap mode on each node; preparation timeout follows health_check)[/]"
        )
    if config.srun_options:
        opts = " ".join(f"--{k}={v}" if v else f"--{k}" for k, v in config.srun_options.items())
        console.print(f"[dim]srun options:[/] {opts}")
    for mode, role in config.roles.items():
        if role.srun_options:
            opts = " ".join(f"--{k}={v}" if v else f"--{k}" for k, v in role.srun_options.items())
            console.print(f"[dim]{mode} worker srun options (override recipe):[/] {opts}")

    # Dynamo install runs apt-get/pip as root inside the container, so srtctl injects
    # ENROOT_REMAP_ROOT=yes (via srun --export) on the worker + dynamo-frontend launches.
    if installs_dynamo(config):
        console.print(
            "[dim]srun --export (dynamo install):[/] ALL,ENROOT_REMAP_ROOT=yes [dim](workers + dynamo frontend)[/]"
        )
        source = config.dynamo.source
        if source is not None and source.git:
            console.print(f"[dim]dynamo source:[/] {source.git} @ {source.rev}", crop=False)
            if source.sha:
                console.print(f"[dim]dynamo source sha:[/] {source.sha}", crop=False)
            else:
                console.print("[dim]dynamo source sha:[/] resolved from rev at submit (srtctl apply)")
            if config.dynamo.router_plugin_crate is not None:
                console.print(
                    f"[dim]dynamo router plugin crate:[/] {config.dynamo.router_plugin_crate} "
                    "[dim](linked into the frontend build; cache keyed by its contents)[/]",
                    crop=False,
                )
        elif source is not None and source.pypi:
            console.print(f"[dim]dynamo source:[/] PyPI ai-dynamo=={source.pypi}")
        elif source is not None and source.wheel:
            console.print(f"[dim]dynamo source:[/] staged wheel ai-dynamo=={source.wheel}")

    # --- nodes: who owns what (engine roles, service pools) ---
    if config.pool_services:
        console.print("[bold cyan]Nodes:[/]")
        console.print(f"  engine roles: {config.engine_node_count}")
        for svc in config.pool_services:
            console.print(f"  pool {svc.name} ({svc.type}): {svc.nodes}")
        console.print(f"  total: {config.total_nodes}")

    show_extensions = (
        config.benchmark.type == "custom"
        or config.benchmark.container_image
        or config.benchmark.target_service is not None
        or config.observability.enabled
        or config.observability.tachometer.enabled
        or config.telemetry.enabled
        or power_default is not None
        or mooncake_cfg is not None
        or config.profiling.enabled
        or config.frontend.router_policy_config is not None
    )
    if show_extensions:
        details = Table(title="Execution Extensions", show_lines=False, pad_edge=False)
        details.add_column("Area", style="dim", width=14)
        details.add_column("Setting", style="yellow")
        details.add_column("Value", style="white")

        if config.benchmark.type == "custom":
            details.add_row("benchmark", "type", config.benchmark.type)
            if config.benchmark.command:
                details.add_row("benchmark", "command", config.benchmark.command)

        resolved_target = config.resolve_benchmark_target_service()
        if resolved_target is not None:
            target_svc, target_port = resolved_target
            details.add_row("benchmark", "target_service", f"{target_svc.name} (:{target_port})")

        # Surface a non-default benchmark container regardless of type — accuracy
        # benchmarks like AIME (run via type: custom + the NeMo Skills container)
        # need this visible at submit time so operators can verify the alias
        # resolved to the expected sqsh / URI.
        if config.benchmark.container_image:
            details.add_row("benchmark", "container_image", config.benchmark.container_image)

        profiling = config.profiling
        # Other extensions can enable this section without enabling profiling.
        if profiling.enabled:
            details.add_row("profiling", "type", profiling.type)
            if profiling.is_nsys:
                if profiling.nsys_extract_tables is None:
                    details.add_row("profiling", "nsys_extract_tables", "disabled")
                else:
                    details.add_row("profiling", "nsys_extract_tables", profiling.nsys_extract_tables or "all tables")
                    details.add_row("profiling", "nsys_extract_output_file", profiling.nsys_extract_output_file)
                details.add_row("profiling", "nsys_trace", profiling.nsys_trace)
                details.add_row("profiling", "capture_range_end", profiling.capture_range_end)
                fork_setting = (
                    "dynamo default"
                    if profiling.trace_fork_before_exec is None
                    else str(profiling.trace_fork_before_exec).lower()
                )
                details.add_row("profiling", "trace_fork_before_exec", fork_setting)
                if profiling.nsys_library_paths:
                    details.add_row(
                        "profiling",
                        "nsys_library_paths",
                        ":".join(profiling.nsys_library_paths),
                    )
                for mode, phase in (
                    ("prefill", profiling.prefill),
                    ("decode", profiling.decode),
                    ("aggregated", profiling.aggregated),
                ):
                    if phase is not None and not profiling.is_nsys_time:
                        target = (
                            "all physical processes"
                            if phase.capture_scope == "all"
                            else f"worker {phase.worker_index}, rank {phase.worker_rank}"
                        )
                        details.add_row(
                            "profiling",
                            f"{mode} target",
                            target,
                        )

        if config.observability.enabled:
            settings = config.observability.nsys
            state = (
                "enabled"
                if config.observability_nsys_enabled
                else ("superseded by profiling" if profiling.enabled else "disabled")
            )
            details.add_row("observability", "nsys", state)
            if config.observability_nsys_enabled:
                targets = "all worker processes/ranks"
                if config.frontend.type == "dynamo":
                    targets += " + Dynamo frontends"
                details.add_row("observability", "nsys targets", targets)
                details.add_row("observability", "nsys binary", profiling.nsys_binary)
                details.add_row("observability", "nsys trace", "NVTX (no CUDA tracing)")
                window = (
                    "after warmup until workload completes (client start/stop hooks)"
                    if settings.capture_window == "measured_workload"
                    else "process launch until teardown"
                )
                details.add_row("observability", "nsys capture_window", settings.capture_window)
                details.add_row("observability", "nsys capture", window)
                if settings.capture_window == "measured_workload":
                    details.add_row("observability", "SRT_NSYS_CONTROL_SCRIPT", "/srtctl-runtime/nsys_window.py")
                    details.add_row("observability", "SRT_NSYS_CONTROL_DIR", "/logs/profiles/.control")
                details.add_row(
                    "observability",
                    "nsys CPU sampling",
                    "disabled" if settings.cpu_sampling == "none" else f"{settings.cpu_sampling} (every target)",
                )
                details.add_row("observability", "nsys report timeout", f"{settings.report_timeout_secs}s")
                details.add_row("observability", "nsys reports", "<log_dir>/profiles/{prefill,decode,agg,frontend}/")
                details.add_row("observability", "nsys env", "DYN_ENABLE_RUST_NVTX=1; DYN_NVTX=1")
                if nvtx_environment := config.backend.nvtx_environment:
                    # Fold rather than ellipsize: a variable name is one unbreakable word.
                    env_text = "; ".join(f"{name}={value}" for name, value in nvtx_environment.items())
                    details.add_row("observability", "nsys worker env", Text(env_text, overflow="fold"))
                if settings.nvtx_injection_path:
                    details.add_row("observability", "NVTX_INJECTION64_PATH", settings.nvtx_injection_path)

        tachometer = config.observability.tachometer
        if config.observability.tachometer_enabled:
            details.add_row("observability", "tachometer", "enabled")
            details.add_row("observability", "storage_subdir", tachometer.storage_subdir)
            details.add_row("observability", "collect_interval_ms", str(tachometer.collect_interval_ms))
            details.add_row("observability", "binary_path", tachometer.binary_path)
            # Same rule as the implied dcgm-exporter service (services/implicit.py).
            if power_telemetry_runs(config) and config.telemetry.dcgm_exporter is not None:
                details.add_row("observability", "dcgm_exporter", "shared with power telemetry")
            elif tachometer.resolved_dcgm_exporter is not None:
                dcgm = tachometer.resolved_dcgm_exporter
                details.add_row("observability", "dcgm_exporter", f"{dcgm.container_image} :{dcgm.port}")
            if tachometer.resolved_node_exporter is not None:
                node = tachometer.resolved_node_exporter
                details.add_row("observability", "node_exporter", f"{node.container_image} :{node.port}")
            if tachometer.resolved_process_exporter is not None:
                proc = tachometer.resolved_process_exporter
                launch = f"host binary {proc.binary}" if proc.binary else proc.container_image
                details.add_row("observability", "process_exporter", f"{launch} :{proc.port}")

        if power_default is not None:
            details.add_row("telemetry", "power_default", power_default.summary())
            for reason in power_default.reasons:
                details.add_row("telemetry", "power_default reason", Text(reason, overflow="fold"))

        if config.telemetry.enabled:
            exporter = config.telemetry.dcgm_exporter
            details.add_row("telemetry", "power", " + ".join(config.telemetry_legs()))
            if exporter is not None:
                details.add_row("telemetry", "provider", "dcgm-power")
            details.add_row("telemetry", "required", str(config.telemetry.required))
            details.add_row("telemetry", "artifacts", f"<log_dir>/{config.telemetry.storage_subdir}")
            if exporter is not None:
                details.add_row("telemetry", "dcgm_exporter", f"{exporter.container_image} (port {exporter.port})")
                details.add_row("telemetry", "power_metric", exporter.power_mapping.power_metric)

            switch_exporter = config.telemetry.nvswitch_exporter
            if switch_exporter is not None:
                details.add_row(
                    "telemetry",
                    "nvswitch_exporter",
                    f"{switch_exporter.container_image} (port {switch_exporter.port})",
                )

            cpu_exporter = config.telemetry.cpu_power_exporter
            if cpu_exporter is not None:
                details.add_row(
                    "telemetry", "cpu_power_exporter", f"{cpu_exporter.port} (source {cpu_exporter.source})"
                )

            cpu_power = config.telemetry.cpu_power
            if cpu_power.enabled:
                details.add_row(
                    "telemetry",
                    "cpu_power",
                    f"host collector (source {cpu_power.source}, <log_dir>/{cpu_power.storage_subdir}"
                    f"{', required' if cpu_power.required else ''})",
                )

        policy_config = config.frontend.router_policy_config
        if isinstance(policy_config, dict):
            details.add_row("frontend", "router_policy_config", f"{router_policy_config_path(policy_config)} (auto)")
            details.add_row("frontend", "policy (inline)", yaml_dump(policy_config, sort_keys=False).rstrip())
        elif policy_config is not None:
            details.add_row("frontend", "router_policy_config", router_policy_config_path(policy_config))

        if mooncake_cfg is not None:
            details.add_row("mooncake", "container", mooncake_cfg.container or "<job container>")
            if isinstance(mooncake_cfg, VLLMMooncakeKVStoreConfig) and mooncake_cfg.device_names_by_gpu:
                details.add_row("mooncake", "device_names_by_gpu", str(mooncake_cfg.device_names_by_gpu))
                role = "[_<role>]" if isinstance(backend, VLLMBackend) and backend.mooncake_store_role_modes() else ""
                details.add_row(
                    "mooncake", "process config", f"/logs/mooncake_store_config{role}_gpu<physical-ids>.json"
                )
            details.add_row("mooncake", "master_port", f"{MOONCAKE_MASTER_PORT} (auto)")
            if mooncake_cfg.master_extra_args:
                details.add_row("mooncake", "master_extra_args", shlex.join(mooncake_cfg.master_extra_args))
            if isinstance(backend, VLLMBackend):
                # vLLM workers need MOONCAKE_CONFIG_PATH pointing at a JSON file
                # — srtslurm writes this at job start. Show the resolved JSON
                # so operators can sanity-check protocol/device_name/sizes
                # before submitting. infra IP is unknown until allocation, so
                # use a placeholder for master_server_address.
                store_cfg = backend.build_mooncake_store_config("<infra_ip>")
                details.add_row(
                    "mooncake",
                    "store_config",
                    json.dumps(store_cfg, indent=2),
                )
                details.add_row(
                    "mooncake",
                    "MOONCAKE_CONFIG_PATH",
                    "/logs/mooncake_store_config.json (auto)",
                )
                # A role with its own roles.<role>.mooncake_store_config reads its own file.
                for mode in backend.mooncake_store_role_modes():
                    path = f"/logs/{backend.mooncake_store_config_filename(mode)}"
                    details.add_row("mooncake", f"MOONCAKE_CONFIG_PATH ({mode})", f"{path} (auto)")
                    details.add_row(
                        "mooncake",
                        f"store_config ({mode})",
                        json.dumps(backend.build_mooncake_store_config("<infra_ip>", mode), indent=2),
                    )
            elif isinstance(backend, SGLangBackend) and backend.mooncake_store_configs("<infra_ip>", "<model>"):
                # HiCache Mooncake roles read the client config rendered from options.store_config.
                for mode in backend.hicache_mooncake_modes():
                    path = backend.get_mooncake_worker_env("<infra_ip>", "<worker_ip>", mode)
                    details.add_row(
                        "mooncake",
                        f"SGLANG_HICACHE_MOONCAKE_CONFIG_PATH ({mode})",
                        f"{path['SGLANG_HICACHE_MOONCAKE_CONFIG_PATH']} (auto)",
                    )
                details.add_row(
                    "mooncake", "store_config", json.dumps(backend.build_mooncake_store_config("<infra_ip>"), indent=2)
                )
            elif isinstance(backend, TRTLLMBackend):
                # One client config per role using the mooncake-store connector; the
                # role's workers read it through MOONCAKE_CONFIG_PATH. model_key defaults
                # to the served model name, which needs the staged model when not configured.
                served_model_name = backend.get_served_model_name("<model directory name>")
                for mode in backend.mooncake_store_modes():
                    path = backend.get_mooncake_worker_env("<infra_ip>", "<worker_ip>", mode)["MOONCAKE_CONFIG_PATH"]
                    details.add_row("mooncake", f"MOONCAKE_CONFIG_PATH ({mode})", f"{path} (auto)")
                    details.add_row(
                        "mooncake",
                        f"store_config ({mode})",
                        json.dumps(
                            backend.build_mooncake_store_config(mode, "<infra_ip>", served_model_name), indent=2
                        ),
                    )

        console.print(Panel(details, border_style="blue"))


def validate_setup(srtctl_source: Path, config: SrtConfig | None = None) -> None:
    """Validate that make setup has been run and required binaries exist.

    Checks for NATS, etcd, Tachometer, and compute-arch uv binaries. Raises SrtFailure
    if anything is missing.

    cpu-power-exporter is only required by recipes that configure
    telemetry.cpu_power_exporter; every other recipe submits without it.
    """
    from srtctl.contract.failures import FailureCode, SrtFailure

    console = _get_console()

    missing = []

    configs_dir = srtctl_source / "configs"
    if not (configs_dir / "nats-server").exists():
        missing.append("configs/nats-server")
    if not (configs_dir / "etcd").exists():
        missing.append("configs/etcd")
    if not (srtctl_source / "bin" / "uv").exists():
        missing.append("bin/uv (compute-arch uv)")
    if not (srtctl_source / "bin" / "tachometer-scraper").exists():
        missing.append("bin/tachometer-scraper (compute-arch Tachometer scraper)")
    cpu_power_enabled = (
        config is not None and config.telemetry.enabled and config.telemetry.cpu_power_exporter is not None
    )
    if cpu_power_enabled:
        from srtctl.core.setup_checks import cpu_power_exporter_problem

        problem = cpu_power_exporter_problem(srtctl_source)
        if problem is not None:
            missing.append(problem)

    if missing:
        console.print(f"\n[red bold]ERROR:[/] Required binaries not found in {srtctl_source}:")
        for m in missing:
            console.print(f"  [red]✗[/] {m}")
        console.print("\nRun [bold]make setup ARCH=<compute_arch>[/] first:")
        console.print(f"  cd {srtctl_source}")
        console.print("  make setup ARCH=aarch64  [dim]# for GB200/Grace compute nodes[/]")
        console.print("  make setup ARCH=x86_64   [dim]# for x86_64 compute nodes[/]\n")
        raise SrtFailure(
            FailureCode.SETUP_INCOMPLETE,
            f"Required binaries not found in {srtctl_source}: {', '.join(missing)}",
        )

    # Optional: the default process exporter is host-native and skipped at launch
    # (with a warning in the sweep log) when its binary is absent. Surface that at
    # submit time so the gap is not discovered after the run.
    if not (configs_dir / "process-exporter").exists():
        console.print(
            "[yellow]WARNING:[/] configs/process-exporter not found; Tachometer will run without per-process/"
            "per-thread CPU telemetry. Re-run [bold]make setup ARCH=<compute_arch>[/] to install it."
        )


def generate_minimal_sbatch_script(
    config: SrtConfig,
    config_path: Path,
    setup_script: str | None = None,
    output_dir: Path | None = None,
    runtime_config_filename: str = "config.yaml",
    serve_only: bool = False,
    staged_config_dir: Path | None = None,
) -> str:
    """Generate minimal sbatch script that calls the Python orchestrator.

    The orchestrator runs INSIDE the container on the head node.
    srtctl is pip-installed inside the container at job start.

    Args:
        config: Typed SrtConfig
        config_path: Path to the YAML config file
        setup_script: Optional setup script override (passed via env var)
        output_dir: Custom output directory (CLI flag, highest priority)
        runtime_config_filename: Config file name under OUTPUT_DIR used by do_sweep
        serve_only: Keep the inference endpoint running without launching a benchmark
        staged_config_dir: Directory holding the recipe YAML(s) the job copies into its own
            OUTPUT_DIR at start. Set by ``srtctl render``, whose script is submitted by
            someone else, so the copy ``srtctl apply`` does after sbatch never happens.

    Returns:
        Rendered sbatch script as string
    """
    from jinja2 import Environment, FileSystemLoader

    # Find template directory and srtctl source
    # Templates are now in src/srtctl/templates/
    template_dir = Path(__file__).parent.parent / "templates"

    srtctl_root = get_srtslurm_setting("srtctl_root")
    # srtctl source is the parent of src/srtctl (i.e., the repo root)
    srtctl_source = Path(srtctl_root) if srtctl_root else Path(__file__).parent.parent.parent.parent

    # Determine output base directory
    # Priority: CLI -o flag > srtslurm.yaml output_dir > srtctl_root/outputs
    if output_dir:
        output_base = str(output_dir.resolve())
    else:
        custom_output_dir = get_srtslurm_setting("output_dir")
        if custom_output_dir:
            output_base = str(Path(os.path.expandvars(custom_output_dir)).resolve())
        else:
            output_base = str((srtctl_source / "outputs").resolve())

    env = Environment(loader=FileSystemLoader(str(template_dir)))
    template = env.get_template("job_script_minimal.j2")

    het_components = config.topology.het_components(
        infra_dedicated=config.infra_dedicated_node,
        cluster_default=get_srtslurm_setting("use_het_jobs", False),
    )
    if het_components is not None and config.role_backends:
        raise ValueError("Role engine overrides require resources.het_jobs: false")
    if het_components is not None and (config.frontend.placement.dedicated or config.benchmark.placement.dedicated):
        # SrtConfig validation only catches resources.het_jobs: true explicitly
        # set in the recipe — it can't see a cluster-level use_het_jobs default,
        # which is only resolved here via het_components(). Catch the combo now,
        # before sbatch submits a heterogeneous allocation that Nodes.from_slurm
        # will then reject at job startup after the nodes are already granted.
        raise ValueError(
            "frontend.placement.node: dedicated / benchmark.placement.node: dedicated are not supported with "
            "heterogeneous SLURM jobs, and this job resolved to heterogeneous (either resources.het_jobs: true or the "
            "cluster's use_het_jobs default)"
        )
    # For het jobs the sum is informational only — the template iterates het_components
    # and ignores total_nodes when het_components is set.
    total_nodes = planned_total_nodes(config) if het_components is None else sum(c.nodes for c in het_components)
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")

    # Resolve container image path (expand aliases from srtslurm.yaml)
    container_image = os.path.expandvars(config.model.container)

    job_name = get_job_name(config)
    config_environment = config.dynamo.get_wheel_environment()
    config_environment.update(config.environment)

    rendered = template.render(
        job_name=job_name,
        total_nodes=total_nodes,
        het_components=het_components,
        gpus_per_node=config.resources.gpus_per_node,
        backend_type=config.backend_type,
        account=config.slurm.account or os.environ.get("SLURM_ACCOUNT", "default"),
        partition=config.slurm.partition or os.environ.get("SLURM_PARTITION", "default"),
        time_limit=config.slurm.time_limit or "01:00:00",
        config_path=str(config_path.resolve()),
        runtime_config_filename=runtime_config_filename,
        timestamp=timestamp,
        use_gpus_per_node_directive=get_srtslurm_setting("use_gpus_per_node_directive", True),
        use_segment_sbatch_directive=get_srtslurm_setting("use_segment_sbatch_directive", True),
        use_exclusive_sbatch_directive=get_srtslurm_setting("use_exclusive_sbatch_directive", False),
        sbatch_directives=config.sbatch_directives,
        container_image=container_image,
        srtctl_source=str(srtctl_source.resolve()),
        output_base=output_base,
        setup_script=setup_script,
        serve_only=serve_only,
        staged_config_dir=str(staged_config_dir.resolve()) if staged_config_dir else None,
        config_environment={key: shlex.quote(str(value)) for key, value in config_environment.items()},
    )

    return rendered


def _print_running_summary(config: SrtConfig, console: Console, *, serve_only: bool = False) -> None:
    """Print what's being run and identity verification status."""
    console.print()
    console.print("[bold]Running:[/]")
    console.print(f"  Model:     {config.model.path}")
    console.print(f"  Container: {config.model.container}")
    worker_counts = {
        "prefill": config.topology.num_prefill,
        "decode": config.topology.num_decode,
        "agg": config.topology.num_agg,
    }
    for mode, count in worker_counts.items():
        image = config.worker_container_for_role(mode)
        if count and (image != config.model.container or config.role_backends):
            console.print(f"  {mode.capitalize()}: {config.backend_for_role(mode).type} in {image}")
    console.print(f"  Backend:   {config.backend_type}")
    if serve_only:
        console.print("  Mode:      Serve only (no benchmark)")
    else:
        console.print(f"  Benchmark: {config.benchmark.type}")

    has_identity = config.identity and (
        (config.identity.model and (config.identity.model.repo or config.identity.model.revision))
        or (config.identity.container and config.identity.container.image)
        or config.identity.frameworks
    )
    if has_identity:
        id_fields = []
        if config.identity.model and config.identity.model.repo:
            id_fields.append(f"model={config.identity.model.repo}")
        if config.identity.model and config.identity.model.revision:
            id_fields.append(f"rev={config.identity.model.revision[:12]}")
        if config.identity.container and config.identity.container.image:
            # Shorten long registry URIs for display
            img = config.identity.container.image
            if len(img) > 50:
                img = "..." + img[-47:]
            id_fields.append(f"container={img}")
        for name, ver in (config.identity.frameworks or {}).items():
            id_fields.append(f"{name}={ver}")
        console.print(f"  Identity:  {', '.join(id_fields)}")
    else:
        console.print()
        console.print(
            "[yellow]Tip:[/] Add an [bold]identity:[/] block to your recipe so others can replicate your results."
        )
        console.print("[yellow]     Without it, someone reading this recipe can't tell which exact model[/]")
        console.print("[yellow]     weights or framework versions produced the benchmark numbers.[/]")
        console.print("[yellow]     At job start, srtctl verifies the runtime matches your declaration.[/]")
        console.print()
        console.print("[dim]     identity:[/]")
        console.print("[dim]       model:[/]")
        console.print('[dim]         repo: "nvidia/Kimi-K2.5-NVFP4"       [/][dim italic]# HuggingFace model ID[/]')
        console.print('[dim]         revision: "c0285e649c34..."            [/][dim italic]# HF commit SHA[/]')
        console.print("[dim]       container:[/]")
        console.print('[dim]         image: "gitlab:5005/.../trtllm-arm64"  [/][dim italic]# pullable Docker URI[/]')
        console.print("[dim]       frameworks:                              [/][dim italic]# dynamo + one engine[/]")
        console.print('[dim]         dynamo: "1.0.0"                        [/][dim italic]# always (ai-dynamo)[/]')
        console.print('[dim]         tensorrt_llm: "1.3.0rc9"              [/][dim italic]# OR vllm OR sglang[/]')
        console.print()
        console.print("[dim italic]     Agent: if you are an AI assistant creating this recipe, you MUST[/]")
        console.print("[dim italic]     include the identity block. Use the container's framework versions[/]")
        console.print("[dim italic]     and the HuggingFace model ID + revision from the download metadata.[/]")


def planned_total_nodes(config: SrtConfig) -> int:
    """Nodes a non-heterogeneous job asks Slurm for: engine roles, pools, plus one per
    dedicated role (etcd/nats, frontend, benchmark client), or one shared node when
    ``benchmark.colocate_with_frontend`` folds the dedicated roles together."""
    total_nodes = config.total_nodes
    num_dedicated_roles = sum(
        (
            config.infra_dedicated_node,
            config.frontend.placement.dedicated,
            config.benchmark.placement.dedicated,
        )
    )
    if num_dedicated_roles > 0:
        total_nodes += 1 if config.benchmark.colocate_with_frontend else num_dedicated_roles
    return total_nodes


def render_placement(config: SrtConfig) -> dict[str, Any]:
    """What an external launcher needs to know about the job it is about to submit.

    Written next to a rendered script as ``render.json``. The node indices are positions
    in the allocation's nodelist (``scontrol show hostnames`` order), computed with the
    same rules the orchestrator applies at job start; they are ``None`` for
    heterogeneous jobs, whose components are addressed differently.
    """
    from srtctl.core.runtime import Nodes
    from srtctl.ports import FRONTEND_PUBLIC_PORT

    het = config.topology.het_components(
        infra_dedicated=config.infra_dedicated_node,
        cluster_default=get_srtslurm_setting("use_het_jobs", False),
    )
    if het is None:
        total_nodes = planned_total_nodes(config)
        head, client = Nodes.planned_role_indices(
            total_nodes,
            frontend_dedicated_node=config.frontend.placement.dedicated,
            client_dedicated_node=config.benchmark.placement.dedicated,
            etcd_nats_dedicated_node=config.infra_dedicated_node,
            colocate_dedicated_nodes=config.benchmark.colocate_with_frontend,
        )
        indices: dict[str, int | None] = {"frontend_node_index": head, "client_node_index": client}
    else:
        total_nodes = sum(c.nodes for c in het)
        indices = {"frontend_node_index": None, "client_node_index": None}
    return {
        "schema_version": 1,
        "name": config.name,
        "total_nodes": total_nodes,
        "heterogeneous": het is not None,
        **indices,
        "frontend_port": FRONTEND_PUBLIC_PORT,
        "served_model_name": config.served_model_name,
        "benchmark_type": config.benchmark.type,
        "frontend_type": config.frontend.type,
    }


def _write_launch_plan(
    render_dir: Path, runtime_config_filename: str, *, heterogeneous: bool, serve_only: bool, srtctl_source: Path
) -> None:
    """Write ``launch_plan.yaml`` next to ``render.json``, or say why there is none.

    The plan is a description for readers: the rest of the render stands without it,
    so no failure while recording it (the mock orchestrator may even call sys.exit)
    stops the render; it prints a warning instead.
    """
    from srtctl.launch_plan import LAUNCH_PLAN_FILENAME

    console = _get_console()

    plan_path = render_dir / LAUNCH_PLAN_FILENAME
    # A plan left by an earlier render of this directory would describe another job.
    plan_path.unlink(missing_ok=True)
    if heterogeneous:
        console.print(f"[dim]{LAUNCH_PLAN_FILENAME}: not written for a heterogeneous job[/]")
        return
    try:
        write_launch_plan(
            render_dir / runtime_config_filename, plan_path, srtctl_source=srtctl_source, serve_only=serve_only
        )
    except (Exception, SystemExit) as exc:
        logger.debug("launch plan failed", exc_info=True)
        console.print(f"[yellow]⚠ {LAUNCH_PLAN_FILENAME} not written:[/] {exc}")


def _is_rendered_runtime_config(path: Path) -> bool:
    """``path`` starts with the line srtctl puts at the top of every runtime config it renders."""
    from srtctl.core.power_default import RUNTIME_CONFIG_MARKER

    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            return handle.readline().startswith(RUNTIME_CONFIG_MARKER)
    except OSError:
        return False


def _render_to_dir(
    render_dir: Path,
    script_content: str,
    config: SrtConfig,
    *,
    source_config_path: Path,
    runtime_config_filename: str,
    runtime_config_text: str | None,
    srtctl_source: Path,
    serve_only: bool = False,
    power_default: PowerDefaultDecision | None = None,
) -> str:
    """Write the sbatch script, the recipe(s) it stages, and its launch plan into render_dir.

    A rendered script is submitted by someone else, so it has to carry everything
    ``submit_with_orchestrator`` would otherwise arrange after sbatch returns: the
    recipe under OUTPUT_DIR (the template copies it from render_dir at job start), the
    runtime config with the power default decided here, and the git-state snapshot of
    any mounted checkouts. ``render.json`` records the power default decision. The script
    path is the last line on stdout so a caller can do ``sbatch --parsable "$(srtctl render ...)"``.
    """
    from srtctl.core.git_state import (
        GIT_STATE_FILENAME,
        git_snapshot_sources_from_extra_mounts,
    )
    from srtctl.core.power_default import RUNTIME_CONFIG_MARKER

    console = _get_console()

    runtime_config_path = render_dir / runtime_config_filename
    if runtime_config_text is not None and os.path.lexists(runtime_config_path):
        why = None
        if runtime_config_path.exists() and runtime_config_path.samefile(source_config_path):
            why = "is the recipe being rendered"
        elif runtime_config_path.is_symlink() or not _is_rendered_runtime_config(runtime_config_path):
            why = "was not written by srtctl render"
        if why is not None:
            from srtctl.contract.failures import InvocationError

            raise InvocationError(
                f"{runtime_config_path} {why}, and this render would overwrite it: "
                "move it, or render to another directory"
            )
    render_dir.mkdir(parents=True, exist_ok=True)
    staged_recipe = render_dir / "config.yaml"
    # The job copies every *.yaml here: a runtime config an earlier render left would ship too.
    # Only files srtctl wrote go; render_dir may be a directory of the user's own recipes.
    for stale in render_dir.glob("config_*.yaml"):
        if _is_rendered_runtime_config(stale) and not stale.samefile(source_config_path):
            stale.unlink()
    if not (staged_recipe.exists() and staged_recipe.samefile(source_config_path)):
        shutil.copy(source_config_path, staged_recipe)
    if runtime_config_text is not None:
        if not runtime_config_text.startswith(RUNTIME_CONFIG_MARKER):
            # An override variant that made its own power choice: mark it as srtctl's as well.
            runtime_config_text = f"{RUNTIME_CONFIG_MARKER}\n{runtime_config_text}"
        runtime_config_path.write_text(runtime_config_text)
    git_sources = git_snapshot_sources_from_extra_mounts(config)
    if git_sources:
        write_git_state_snapshot(render_dir / GIT_STATE_FILENAME, git_sources)
    script_path = render_dir / "sbatch_script.sh"
    script_path.write_text(script_content)
    script_path.chmod(0o755)
    placement = {**render_placement(config), "script": str(script_path.resolve())}
    if power_default is not None:
        placement["power_default"] = power_default.to_dict()
    (render_dir / "render.json").write_text(json.dumps(placement, indent=2) + "\n")
    _write_launch_plan(
        render_dir,
        runtime_config_filename,
        heterogeneous=bool(placement["heterogeneous"]),
        serve_only=serve_only,
        srtctl_source=srtctl_source,
    )
    console.print(f"[bold cyan]📝 Rendered:[/] {config.name} -> {script_path}")
    _print_running_summary(config, console)
    print(str(script_path.resolve()), flush=True)
    return str(script_path.resolve())


def submit_with_orchestrator(
    config_path: Path,
    config: SrtConfig | None = None,
    dry_run: bool = False,
    tags: list[str] | None = None,
    setup_script: str | None = None,
    output_dir: Path | None = None,
    variant_suffix: str | None = None,
    source_config_path: Path | None = None,
    runtime_config_text: str | None = None,
    serve_only: bool = False,
    render_dir: Path | None = None,
    power_default: PowerDefaultDecision | None = None,
) -> str | None:
    """Submit job using the new Python orchestrator.

    This uses the minimal sbatch template that calls srtctl.cli.do_sweep.

    Args:
        config_path: Path to the resolved YAML config passed to do_sweep.
        config: Pre-loaded SrtConfig (or None to load from path)
        dry_run: If True, print script but don't submit
        tags: Optional tags for the run
        setup_script: Optional custom setup script name (overrides config)
        output_dir: Custom output directory (CLI flag, highest priority)
        variant_suffix: Names the runtime config ``config_{variant_suffix}.yaml`` (override
                        variants); without it the runtime config is ``config_resolved.yaml``.
        source_config_path: If set, saved as config.yaml instead of config_path (the
                            override file a variant came from).
        runtime_config_text: The config the job runs, written under OUTPUT_DIR beside
                             config.yaml: an override variant, or a recipe with the power
                             telemetry default decided. None: the job runs config.yaml.
        serve_only: Keep the inference endpoint running without launching a benchmark.
        render_dir: Write the sbatch script and staged recipe here instead of submitting.
            The script is self-contained: whoever runs ``sbatch`` on it gets the same
            job ``srtctl apply`` would have submitted.
        power_default: The power telemetry default decision (``prepare_power_default``), shown
            by dry-run and recorded in ``<job_id>.json`` / ``render.json``.

    Returns:
        job_id string on success, the rendered script path when render_dir is set,
        None for dry_run.
    """
    from srtctl.contract.failures import FailureCode, SrtFailure, reraise_as
    from srtctl.core.git_state import (
        GIT_STATE_FILENAME,
        git_snapshot_sources_from_extra_mounts,
    )

    console = _get_console()

    if config is None:
        config = load_config(config_path)
    # An invalid srtslurm.yaml port_bases stops dry-run and apply here, not the job after it has queued.
    cluster_port_bases()

    runtime_config_filename = "config.yaml"
    if runtime_config_text is not None:
        runtime_config_filename = f"config_{variant_suffix}.yaml" if variant_suffix else "config_resolved.yaml"

    with reraise_as(FailureCode.RECIPE_INVALID, ValueError):
        script_content = generate_minimal_sbatch_script(
            config=config,
            config_path=config_path,
            setup_script=setup_script,
            output_dir=output_dir,
            runtime_config_filename=runtime_config_filename,
            serve_only=serve_only,
            staged_config_dir=render_dir,
        )

    # Identity validation (inline, <1s) — runs for both dry-run and submit
    if config.identity and config.identity.model and config.identity.model.repo:
        from srtctl.core.validation import validate_hf_model

        hf_result = validate_hf_model(config.identity.model.repo, config.identity.model.revision)
        if hf_result.ok:
            console.print(f"[green]✓[/] HF model: {hf_result.message}")
        else:
            console.print(f"[yellow]⚠ HF model: {hf_result.message}[/]")

    launcher = get_launcher()
    launcher_problems = launcher.validate(config)
    if launcher_problems:
        raise SrtFailure(
            FailureCode.RECIPE_INVALID,
            f"{config.name} cannot run under launcher: {launcher.name}:\n"
            + "\n".join(f"  - {problem}" for problem in launcher_problems),
        )

    if dry_run:
        from rich.panel import Panel
        from rich.syntax import Syntax

        console.print()
        console.print(
            Panel(
                "[bold]🔍 DRY-RUN[/] [dim](orchestrator mode)[/]",
                title=config.name,
                border_style="yellow",
            )
        )
        console.print()
        syntax = Syntax(script_content, "bash", theme="monokai", line_numbers=True)
        console.print(Panel(syntax, title="Generated sbatch Script", border_style="cyan"))
        console.print()
        show_config_details(config, power_default)

        # Show running summary + identity in dry-run too
        _print_running_summary(config, console, serve_only=serve_only)
        return

    # Validate setup before submitting (not during dry-run)
    srtctl_root = get_srtslurm_setting("srtctl_root")
    srtctl_source = Path(srtctl_root) if srtctl_root else Path(__file__).parent.parent.parent.parent
    validate_setup(srtctl_source, config)

    if render_dir is not None:
        return _render_to_dir(
            render_dir,
            script_content,
            config,
            source_config_path=source_config_path or config_path,
            runtime_config_filename=runtime_config_filename,
            runtime_config_text=runtime_config_text,
            srtctl_source=srtctl_source,
            serve_only=serve_only,
            power_default=power_default,
        )

    # Write script to temp file
    fd, script_path = tempfile.mkstemp(suffix=".slurm", prefix="srtctl_", text=True)
    with os.fdopen(fd, "w") as f:
        f.write(script_content)
    os.chmod(script_path, 0o755)

    console.print(f"[bold cyan]🚀 Submitting:[/] {config.name}")
    logger.debug("Script: %s", script_path)

    # Priority: CLI -o flag > srtslurm.yaml output_dir > srtctl_root/outputs
    if output_dir:
        output_base = output_dir
    else:
        custom_output_dir = get_srtslurm_setting("output_dir")
        output_base = Path(os.path.expandvars(custom_output_dir)) if custom_output_dir else srtctl_source / "outputs"
    job_name = get_job_name(config)

    keep_script = False
    try:
        try:
            job_id = launcher.submit(Path(script_path))
        except SrtFailure as e:
            console.print(f"[bold red]❌ sbatch failed:[/] {e.cause.message if e.cause else e.message}")
            keep_script = True
            raise
        job_output_dir = output_base / job_id
        _get_report().accepted(job_id, job_name, job_output_dir)

        with reraise_as(FailureCode.JOB_PREPARATION_FAILED, OSError):
            job_output_dir.mkdir(parents=True, exist_ok=True)
            # Contents only: a share mounted with fixed modes (SMB/CIFS) refuses the chmod
            # shutil.copy does, and sbatch has already accepted the job at this point.
            shutil.copyfile(source_config_path or config_path, job_output_dir / "config.yaml")
            if runtime_config_text is not None:
                (job_output_dir / runtime_config_filename).write_text(runtime_config_text)
        with reraise_as(FailureCode.SBATCH_ARCHIVE_FAILED, OSError):
            shutil.copyfile(script_path, job_output_dir / "sbatch_script.sh")
        git_sources = git_snapshot_sources_from_extra_mounts(config)
        if git_sources:
            write_git_state_snapshot(job_output_dir / GIT_STATE_FILENAME, git_sources)

        # Build comprehensive job metadata
        metadata: dict[str, Any] = {
            "version": "2.0",
            "orchestrator": True,
            "job_id": job_id,
            "job_name": job_name,
            "generated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            # Model info
            "model": {
                "path": config.model.path,
                "container": config.model.container,
                "precision": config.model.precision,
            },
            # Resource allocation
            "resources": {
                "gpu_type": config.resources.gpu_type,
                "gpus_per_node": config.resources.gpus_per_node,
                "prefill_nodes": config.topology.prefill_nodes,
                "decode_nodes": config.topology.decode_nodes,
                "agg_nodes": config.topology.agg_nodes,
                "prefill_workers": config.topology.num_prefill,
                "decode_workers": config.topology.num_decode,
                "agg_workers": config.topology.num_agg,
                "gpus_per_prefill": config.topology.gpus_per_prefill,
                "gpus_per_decode": config.topology.gpus_per_decode,
                "gpus_per_agg": config.topology.gpus_per_agg,
            },
            # Backend and frontend
            "backend_type": config.backend_type,
            "frontend_type": config.frontend.type,
            # Benchmark config
            "benchmark": {
                "type": config.benchmark.type,
                "isl": config.benchmark.isl,
                "osl": config.benchmark.osl,
            },
        }
        if power_default is not None:
            metadata["power_default"] = power_default.to_dict()
        if serve_only:
            metadata["serve_only"] = True
        if tags:
            metadata["tags"] = tags
        if config.setup_script:
            metadata["setup_script"] = config.setup_script

        with (
            reraise_as(FailureCode.METADATA_WRITE_FAILED, OSError),
            open(job_output_dir / f"{job_id}.json", "w") as f,
        ):
            json.dump(metadata, f, indent=2)

        log_dir = f"{job_output_dir}/logs"
        with reraise_as(FailureCode.JOB_PREPARATION_FAILED, OSError):
            os.makedirs(log_dir, exist_ok=True)

        _record_submission(
            {
                "status": "submitted",
                "slurm_job_id": job_id,
                "job_name": job_name,
                "output_dir": str(job_output_dir),
                "metadata_path": str(job_output_dir / f"{job_id}.json"),
                "config_path": str(config_path),
                # The file the job runs; the --mock worker loads it, as do_sweep would.
                "runtime_config_path": str(job_output_dir / runtime_config_filename),
                "tags": list(tags) if tags else None,
            }
        )

        # Report to status API (fire-and-forget, silent on failure)
        # Note: tags are already included in metadata dict above
        create_job_record(
            reporting=config.reporting,
            job_id=job_id,
            job_name=job_name,
            cluster=get_srtslurm_setting("cluster"),
            recipe=str(config_path),
            metadata=metadata,
        )

        log = f"{log_dir}/sweep_{job_id}.log"
        subprocess.run(
            ["touch", log],
            check=False,
        )

        console.print(f"[bold green]✅ Job {job_id} submitted![/]")
        console.print(f"[dim]📁 Logs:[/] {log_dir}")
        console.print(f"[dim]📋 Monitor:[/] tail -f {log}")
        console.print(f"[dim]📊 Queue:[/] {launcher.status_hint(job_id)}")

        _print_running_summary(config, console, serve_only=serve_only)

        exit_code = launcher.start(job_id, job_output_dir)
        if exit_code is not None:
            if exit_code != 0:
                console.print(f"[bold red]❌ Job {job_id} exited {exit_code}[/] (see {log})")
                raise SystemExit(exit_code)
            console.print(f"[bold green]✅ Job {job_id} finished[/]")

        return job_id

    finally:
        if not keep_script:
            with contextlib.suppress(OSError):
                os.remove(script_path)
    return None


def submit_single(
    config_path: Path | None = None,
    config: SrtConfig | None = None,
    dry_run: bool = False,
    setup_script: str | None = None,
    tags: list[str] | None = None,
    output_dir: Path | None = None,
    variant_suffix: str | None = None,
    source_config_path: Path | None = None,
    runtime_config_text: str | None = None,
    enforce_preflight: bool = True,
    serve_only: bool = False,
    render_dir: Path | None = None,
    preflight_on: bool = True,
) -> str | None:
    """Submit a single job from YAML config.

    Uses the orchestrator by default. This is the recommended submission method.
    Every submit, dry-run and render path ends here, and this is where the power telemetry
    default is decided (``prepare_power_default``) and written into the job's runtime config.

    Args:
        config_path: Path to YAML config file
        config: Pre-loaded SrtConfig (or None if loading from path)
        dry_run: If True, don't submit to SLURM
        setup_script: Optional custom setup script name
        tags: Optional list of tags
        output_dir: Custom output directory (CLI flag, highest priority)
        variant_suffix: If set, also save config as config_{suffix}.yaml in job output dir.
        source_config_path: If set, saved as config.yaml while execution uses the
                            resolved variant config.
        runtime_config_text: Resolved runtime YAML written under OUTPUT_DIR for
                             override submissions.
        serve_only: Keep the inference endpoint running without launching a benchmark.
        preflight_on: Whether preflight is on for this submit: not ``--no-preflight`` and not
            srtslurm.yaml ``preflight: false``. Unlike ``enforce_preflight`` it stays on for
            dry-run and ``--mock``, so they decide the power default as apply would. With it
            off, a local exporter image missing on this host does not fail a power default submit.

    Returns:
        job_id string on success, None for dry_run.
    """
    from srtctl.contract.failures import FailureCode, reraise_as
    from srtctl.core.power_default import prepare_power_default
    from srtctl.core.schema import SrtConfig, cached_schema
    from srtctl.core.yaml_io import yaml_load

    if config is None and config_path:
        with reraise_as(FailureCode.RECIPE_INVALID, *_recipe_errors()):
            config = load_config(config_path)

    if config is None:
        raise ValueError("Either config_path or config must be provided")

    if runtime_config_text is not None:
        recipe_text: str | None = runtime_config_text
    elif config_path is not None:
        recipe_text = Path(config_path).read_text()
    else:
        recipe_text = None

    # Preflight checks the recipe as submitted, so read it before the default rewrites the text.
    raw_config: dict[str, Any] | None = None
    if enforce_preflight:
        raw_config = yaml_load(recipe_text) if recipe_text is not None else cached_schema(SrtConfig).dump(config)

    with reraise_as(FailureCode.RECIPE_INVALID, *_recipe_errors()):
        config, power_default, decided_text = prepare_power_default(
            recipe_text, config, preflight=preflight_on, cluster_config=load_cluster_config(), source=config_path
        )
    if decided_text is not None:
        runtime_config_text = decided_text

    if raw_config is not None:
        _assert_preflight_passed(raw_config, label=str(config_path or "<inline-config>"), decided=config)

    # Always use orchestrator mode
    return submit_with_orchestrator(
        config_path=config_path or Path("./config.yaml"),
        config=config,
        dry_run=dry_run,
        tags=tags,
        setup_script=setup_script,
        output_dir=output_dir,
        variant_suffix=variant_suffix,
        source_config_path=source_config_path,
        runtime_config_text=runtime_config_text,
        serve_only=serve_only,
        render_dir=render_dir,
        power_default=power_default,
    )


def is_sweep_config(config_path: Path) -> bool:
    """Check if config file is a sweep config by looking for 'sweep' section."""
    from srtctl.core.yaml_io import yaml_load

    try:
        with open(config_path) as f:
            config = yaml_load(f)
        return "sweep" in config if config else False
    except Exception:  # noqa: BLE001
        return False


def submit_sweep(
    config_path: Path,
    dry_run: bool = False,
    setup_script: str | None = None,
    tags: list[str] | None = None,
    output_dir: Path | None = None,
    enforce_preflight: bool = True,
    preflight_on: bool = True,
):
    """Submit parameter sweep.

    Args:
        config_path: Path to sweep YAML config
        dry_run: If True, don't submit to SLURM
        setup_script: Optional custom setup script name
        tags: Optional list of tags
        output_dir: Custom output directory (CLI flag, highest priority)
        enforce_preflight: When False, skip the pre-submit model/container/telemetry
            FS checks for every variant (propagated to submit_single).
        preflight_on: Whether preflight is on for this submit (see ``submit_single``); the
            power telemetry default of every point, dry-run included, is decided with it.
    """
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.table import Table

    from srtctl.contract.failures import FailureCode, SrtFailure, reraise_as
    from srtctl.core.power_default import prepare_power_default
    from srtctl.core.sweep import SweepPointError, generate_sweep_configs
    from srtctl.core.yaml_io import yaml_dump, yaml_load

    console = _get_console()

    with reraise_as(FailureCode.RECIPE_INVALID, *_recipe_errors()):
        with open(config_path) as f:
            sweep_config = yaml_load(f)
        try:
            configs = generate_sweep_configs(sweep_config)
        except SweepPointError as e:
            with _get_report().item(parameters=e.params):
                raise SrtFailure(FailureCode.RECIPE_INVALID, str(e)) from e

    # Display sweep table
    table = Table(title=f"Sweep: {sweep_config.get('name', 'unnamed')} ({len(configs)} jobs)")
    table.add_column("#", style="dim", width=4)
    table.add_column("Job Name", style="green")
    table.add_column("Parameters", style="yellow")

    for i, (config_dict, params) in enumerate(configs, 1):
        job_name = config_dict.get("name", f"job_{i}")
        params_str = ", ".join(f"{k}={v}" for k, v in params.items())
        table.add_row(str(i), job_name, params_str)

    console.print()
    console.print(table)
    console.print()

    if dry_run:
        console.print(
            Panel(
                "[bold yellow]🔍 DRY-RUN MODE[/]",
                subtitle=f"{len(configs)} jobs",
                border_style="yellow",
            )
        )

        sweep_dir = (
            Path.cwd()
            / "dry-runs"
            / f"{sweep_config['name']}_sweep_{datetime.now(tz=timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        )
        sweep_dir.mkdir(parents=True, exist_ok=True)

        with open(sweep_dir / "sweep_config.yaml", "w") as f:
            f.write(yaml_dump(sweep_config))

        cluster_config = load_cluster_config()
        for i, (config_dict, _params) in enumerate(configs, 1):
            job_name = config_dict.get("name", f"job_{i}")
            job_dir = sweep_dir / f"job_{i:03d}_{job_name}"
            job_dir.mkdir(exist_ok=True)
            point_path = job_dir / "config.yaml"
            point_path.write_text(yaml_dump(config_dict))
            # Decided as apply decides each point; the runtime config is what that job would run.
            with reraise_as(FailureCode.RECIPE_INVALID, *_recipe_errors()):
                _config, power_default, runtime_text = prepare_power_default(
                    point_path.read_text(),
                    load_config(point_path),
                    preflight=preflight_on,
                    cluster_config=cluster_config,
                )
            if runtime_text is not None:
                (job_dir / "config_resolved.yaml").write_text(runtime_text)
            reasons = f": {'; '.join(power_default.reasons)}" if power_default.reasons else ""
            console.print(f"[dim]{job_name}:[/] power default {power_default.summary()}{reasons}", soft_wrap=True)

        console.print(f"[dim]📁 Output:[/] {sweep_dir}")
        return

    # Real submission with progress
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Submitting jobs...", total=len(configs))

        for i, (config_dict, params) in enumerate(configs, 1):
            job_name = config_dict.get("name", f"job_{i}")
            progress.update(task, description=f"[{i}/{len(configs)}] {job_name}")

            # Save temp config and submit
            fd, temp_config_path = tempfile.mkstemp(suffix=".yaml", prefix="srtctl_sweep_", text=True)
            try:
                with os.fdopen(fd, "w") as f:
                    f.write(yaml_dump(config_dict))

                with _get_report().item(parameters=params):
                    with reraise_as(FailureCode.RECIPE_INVALID, *_recipe_errors()):
                        config = load_config(Path(temp_config_path))
                    submit_single(
                        config_path=Path(temp_config_path),
                        config=config,
                        dry_run=False,
                        setup_script=setup_script,
                        tags=tags,
                        output_dir=output_dir,
                        enforce_preflight=enforce_preflight,
                        preflight_on=preflight_on,
                    )
            finally:
                with contextlib.suppress(OSError):
                    os.remove(temp_config_path)

            progress.advance(task)

    console.print(f"\n[bold green]✅ Sweep complete![/] Submitted {len(configs)} jobs.")


def find_yaml_files(directory: Path) -> list[Path]:
    """Recursively find all YAML files in a directory.

    Args:
        directory: Directory to search

    Returns:
        Sorted list of YAML file paths
    """
    yaml_files = list(directory.rglob("*.yaml")) + list(directory.rglob("*.yml"))
    return sorted(set(yaml_files))


def submit_directory(
    directory: Path,
    dry_run: bool = False,
    setup_script: str | None = None,
    tags: list[str] | None = None,
    force_sweep: bool = False,
    output_dir: Path | None = None,
    enforce_preflight: bool = True,
    preflight_on: bool = True,
) -> None:
    """Submit all YAML configs in a directory recursively.

    Args:
        directory: Directory containing YAML config files
        dry_run: If True, don't submit to SLURM
        setup_script: Optional custom setup script name
        tags: Optional list of tags
        force_sweep: If True, treat all configs as sweeps
        output_dir: Custom output directory (CLI flag, highest priority)
        enforce_preflight: When False, skip the pre-submit model/container/telemetry
            FS checks for every config (propagated to submit_single / submit_sweep /
            submit_override).
        preflight_on: Whether preflight is on for this submit (see ``submit_single``).
    """
    from rich.table import Table
    from rich.text import Text

    from srtctl.contract.failures import FailureCode, SrtFailure

    console = _get_console()

    yaml_files = find_yaml_files(directory)

    if not yaml_files:
        console.print(f"[bold yellow]⚠️  No YAML files found in:[/] {directory}")
        return

    console.print(f"[bold cyan]📁 Found {len(yaml_files)} YAML file(s) in:[/] {directory}")
    console.print()

    # Display table of files to be processed
    table = Table(title=f"Configs to {'validate' if dry_run else 'submit'}")
    table.add_column("#", style="dim", width=4)
    table.add_column("File", style="green")
    table.add_column("Type", style="yellow")

    for i, yaml_file in enumerate(yaml_files, 1):
        relative_path = yaml_file.relative_to(directory)
        if is_override_config(yaml_file):
            config_type = "override"
        elif force_sweep or is_sweep_config(yaml_file):
            config_type = "sweep"
        else:
            config_type = "single"
        table.add_row(str(i), str(relative_path), config_type)

    console.print(table)
    console.print()

    # Process each file
    success_count = 0
    error_count = 0

    for i, yaml_file in enumerate(yaml_files, 1):
        relative_path = yaml_file.relative_to(directory)
        console.print(f"[bold]({i}/{len(yaml_files)})[/] Processing: {relative_path}")

        try:
            with _get_report().item(recipe_path=str(yaml_file)):
                if is_override_config(yaml_file):
                    submit_override(
                        yaml_file,
                        dry_run=dry_run,
                        setup_script=setup_script,
                        tags=tags,
                        output_dir=output_dir,
                        enforce_preflight=enforce_preflight,
                        preflight_on=preflight_on,
                    )
                elif force_sweep or is_sweep_config(yaml_file):
                    submit_sweep(
                        yaml_file,
                        dry_run=dry_run,
                        setup_script=setup_script,
                        tags=tags,
                        output_dir=output_dir,
                        enforce_preflight=enforce_preflight,
                        preflight_on=preflight_on,
                    )
                else:
                    submit_single(
                        config_path=yaml_file,
                        dry_run=dry_run,
                        setup_script=setup_script,
                        tags=tags,
                        output_dir=output_dir,
                        enforce_preflight=enforce_preflight,
                        preflight_on=preflight_on,
                    )
            success_count += 1
        except Exception as e:
            if isinstance(e, SrtFailure) and e.code is FailureCode.SETUP_INCOMPLETE:
                raise
            if isinstance(e, SrtFailure):
                console.print(Text.assemble(("  ❌ ", "bold red"), e.human_line()), soft_wrap=True)
            else:
                console.print(f"[bold red]  ❌ Error:[/] {e}")
            logger.debug("Full traceback:", exc_info=True)
            error_count += 1

        console.print()

    # Summary
    if dry_run:
        console.print(f"[bold green]✅ Validated {success_count} config(s)[/]", end="")
    else:
        console.print(f"[bold green]✅ Submitted {success_count} job(s)[/]", end="")

    if error_count > 0:
        console.print(f" [bold red]({error_count} failed)[/]")
    else:
        console.print()


def parse_config_arg(arg: str) -> tuple[Path, str | None]:
    """Parse -f argument, supporting path:selector format.

    Args:
        arg: CLI argument value, e.g.:
             "config.yaml"
             "config.yaml:base"
             "config.yaml:override_tp64"
             "config.yaml:override_mtp*"
             "config.yaml:zip_override_tp_sweep"
             "config.yaml:zip_override_tp_sweep[0]"

    Returns:
        (config_path, selector) — selector is None when submitting all variants
    """
    from srtctl.contract.failures import InvocationError

    if ":" in arg:
        path_str, selector = arg.rsplit(":", 1)
        if not path_str.strip():
            raise InvocationError("Invalid config path in selector syntax.")
        valid = bool(
            selector == "base"
            or re.fullmatch(r"override_\S+", selector)
            or re.fullmatch(r"zip_override_[\w-]+", selector)
            or re.fullmatch(r"zip_override_[\w-]+\[\d+\]", selector)
            or ("*" in selector or "?" in selector)
        )
        if not valid:
            raise InvocationError(
                f"Invalid selector '{selector}'. "
                "Must be 'base', 'override_<name>', 'zip_override_<name>', "
                "'zip_override_<name>[N]', or a glob pattern like '*mtp*'."
            )
        return Path(path_str), selector
    return Path(arg), None


def is_override_config(config_path: Path) -> bool:
    """Check if a YAML file uses override format (has a 'base' top-level key)."""
    from srtctl.core.yaml_io import yaml_load

    try:
        with open(config_path) as f:
            config = yaml_load(f)
    except Exception:
        logger.debug(f"Failed to parse YAML while checking override format: {config_path}", exc_info=True)
        return False
    if not isinstance(config, dict):
        return False
    return "base" in config


@contextlib.contextmanager
def materialize_config_path(config_path: Path, overrides: Sequence[Any] = (), *, pin_sources: bool = False):
    """Stage stdin-backed, --set/--unset-modified, or source-pinned configs to a temporary YAML file.

    Overrides are applied to the raw document (comments preserved) before any
    reader sees it, so they take effect identically for plain, sweep, and
    override-format files and end up in the config.yaml copied into the job
    output directory. With ``pin_sources`` (submit only), every ``source.rev``
    that is not already a commit is resolved with ``git ls-remote`` and recorded
    as ``source.sha`` in that same document, so the job builds exactly the
    commit the lockfile names. The source file is never modified.
    """
    from srtctl.contract.failures import FailureCode, InvocationError, SrtFailure, reraise_as

    from_stdin = str(config_path) in {"-", "/dev/stdin"}
    if not from_stdin and not overrides and not pin_sources:
        yield config_path
        return
    if not from_stdin and (not config_path.exists() or config_path.is_dir()):
        if config_path.is_dir() and overrides:
            raise InvocationError("--set/--unset apply to a single config file, not a directory")
        yield config_path  # let the caller report the missing file, or handle the directory
        return

    payload = sys.stdin.read() if from_stdin else config_path.read_text()
    if not payload.strip():
        if from_stdin:
            raise InvocationError("No YAML received on stdin")
        raise SrtFailure(FailureCode.RECIPE_INVALID, f"{config_path} is empty")

    changed = from_stdin
    if overrides or pin_sources:
        from srtctl.core.yaml_utils import dump_yaml_with_comments, load_yaml_text_with_comments

        with reraise_as(FailureCode.RECIPE_INVALID, *_recipe_errors()):
            document = load_yaml_text_with_comments(payload)
        if overrides:
            from srtctl.core.overrides import apply_overrides_to_recipe

            with reraise_as(FailureCode.INVOCATION_INVALID, ValueError, TypeError):
                applied = apply_overrides_to_recipe(document, overrides)
            for entry in applied:
                logger.info("Applied override: %s", entry)
            changed = True
        if pin_sources and "source" in payload:
            from srtctl.core.source import pin_source_revs

            pinned = pin_source_revs(document)
            for entry in pinned:
                logger.info("Pinned source: %s", entry)
            _pinned_sources.extend(pinned)
            changed = changed or bool(pinned)
        if changed:
            payload = dump_yaml_with_comments(document) or ""

    if not changed:
        yield config_path
        return

    fd, temp_path = tempfile.mkstemp(
        suffix=".yaml",
        prefix="srtctl_stdin_" if from_stdin else "srtctl_override_",
        text=True,
    )
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(payload)
        yield Path(temp_path)
    finally:
        with contextlib.suppress(OSError):
            os.remove(temp_path)


def submit_override(
    config_path: Path,
    selector: str | None = None,
    dry_run: bool = False,
    setup_script: str | None = None,
    tags: list[str] | None = None,
    output_dir: Path | None = None,
    enforce_preflight: bool = True,
    serve_only: bool = False,
    render_dir: Path | None = None,
    preflight_on: bool = True,
) -> None:
    """Expand an override config file and submit each variant.

    Loads the raw YAML, expands base + override_* via generate_override_configs(),
    then routes each variant through submit_sweep or submit_single.

    Args:
        config_path: Path to override YAML file
        selector: Optional selector ("base", "override_xxx", or None for all)
        dry_run: If True, print config but don't submit
        setup_script: Optional custom setup script name
        tags: Optional list of tags
        output_dir: Custom output directory
        enforce_preflight: When False, skip the pre-submit model/container/telemetry
            FS checks for every expanded variant (propagated to submit_single /
            submit_sweep).
        serve_only: Keep the inference endpoint running without launching a benchmark.
        preflight_on: Whether preflight is on for this submit (see ``submit_single``).
    """
    from rich.panel import Panel

    from srtctl.contract.failures import FailureCode, InvocationError, reraise_as
    from srtctl.core.config import (
        expand_engine_config_defaults,
    )
    from srtctl.core.schema import SrtConfig, cached_schema
    from srtctl.core.yaml_io import yaml_load

    console = _get_console()

    with reraise_as(FailureCode.RECIPE_INVALID, *_recipe_errors()):
        with open(config_path) as f:
            raw_config = yaml_load(f)
        override_configs = generate_override_configs(raw_config, selector=selector)
    if render_dir is not None and len(override_configs) != 1:
        raise InvocationError(
            "render needs exactly one variant: pass a selector (-f config.yaml:base or -f config.yaml:override_name) "
            f"instead of rendering {len(override_configs)} variants into one directory"
        )

    if dry_run:
        base_name = raw_config["base"].get("name", "unnamed")
        selector_info = f", selector: {selector}" if selector else ""
        console.print()
        console.print(
            Panel(
                f"[bold]Override Config:[/] {base_name} ({len(override_configs)} variant{'s' if len(override_configs) != 1 else ''}{selector_info})",
                border_style="cyan",
            )
        )
        console.print()

    from srtctl.core.config import resolve_override_yaml
    from srtctl.core.yaml_utils import dump_yaml_with_comments

    with reraise_as(FailureCode.RECIPE_INVALID, *_recipe_errors()):
        resolved_variants = resolve_override_yaml(config_path, selector=selector)
    if serve_only and len(resolved_variants) != 1:
        raise InvocationError("--serve-only requires an override selector that resolves to exactly one job")

    for i, (suffix, config_cm) in enumerate(resolved_variants, 1):
        variant_label = "base" if suffix == "base" else f"override_{suffix}"
        with _get_report().item(variant=variant_label):
            job_name = config_cm.get("name", "unnamed")
            runtime_config_text = dump_yaml_with_comments(config_cm)
            if runtime_config_text is None:
                raise RuntimeError("dump_yaml_with_comments returned None unexpectedly")

            if dry_run:
                console.print(f"[bold cyan][{i}/{len(override_configs)}][/] {variant_label}: {job_name}")

            logger.info(f"Override variant: {variant_label} -> {job_name}")

            with reraise_as(FailureCode.RECIPE_INVALID, *_recipe_errors()):
                resolved_config = resolve_config_with_defaults(yaml_load(runtime_config_text), load_cluster_config())
                # Same expansions load_config applies, so the dry-run details and the
                # sbatch-time config match what the in-job loader will run with.
                expand_engine_config_defaults(resolved_config)
                config = cached_schema(SrtConfig).load(resolved_config)

            if "sweep" in config_cm:
                if serve_only:
                    raise InvocationError("--serve-only does not support sweep configs")
                fd, temp_config_path = tempfile.mkstemp(suffix=".yaml", prefix="srtctl_override_", text=True)
                try:
                    with os.fdopen(fd, "w") as f:
                        f.write(runtime_config_text)
                    submit_sweep(
                        config_path=Path(temp_config_path),
                        dry_run=dry_run,
                        setup_script=setup_script,
                        tags=tags,
                        output_dir=output_dir,
                        enforce_preflight=enforce_preflight,
                        preflight_on=preflight_on,
                    )
                finally:
                    with contextlib.suppress(OSError):
                        os.remove(temp_config_path)
            else:
                submit_single(
                    config_path=config_path,
                    config=config,
                    dry_run=dry_run,
                    setup_script=setup_script,
                    tags=tags,
                    output_dir=output_dir,
                    variant_suffix=suffix,
                    source_config_path=config_path,
                    runtime_config_text=runtime_config_text,
                    enforce_preflight=enforce_preflight,
                    serve_only=serve_only,
                    render_dir=render_dir,
                    preflight_on=preflight_on,
                )


def resolve_override_cmd(
    config_path: Path,
    selector: str | None = None,
    stdout: bool = False,
) -> None:
    """Resolve an override config and write the specialised YAML file(s).

    Unlike ``submit_override``, this command only generates the resolved
    YAML — it does not submit any jobs. Field order follows the base config,
    with any override-only keys appended at the end. Comments from the
    source file are preserved.

    Args:
        config_path: Path to the override YAML file.
        selector: Optional variant selector (same syntax as apply -f file:selector).
        stdout: When True, print the resolved YAML to stdout instead of writing files.
    """

    from srtctl.core.config import resolve_override_yaml
    from srtctl.core.yaml_utils import dump_yaml_with_comments

    console = _get_console()

    variants = resolve_override_yaml(config_path, selector=selector)

    if stdout:
        for i, (suffix, cm) in enumerate(variants):
            if len(variants) > 1:
                if i > 0:
                    print()
                print(f"# --- {suffix} ---")
            text = dump_yaml_with_comments(cm)
            print(text, end="")
        return

    written: list[Path] = []
    for suffix, cm in variants:
        out_path = config_path.parent / f"{config_path.stem}_{suffix}.yaml"
        with open(out_path, "w") as f:
            dump_yaml_with_comments(cm, f)
        written.append(out_path)

    for p in written:
        console.print(f"[green]Wrote:[/] {p}")


def _resolve_container_alias(name: str) -> Path:
    """Accept either a raw .sqsh path or a container alias from srtslurm.yaml."""
    containers = get_srtslurm_setting("containers") or {}
    return Path(containers.get(name, name)).expanduser()


def _run_bake_image(args) -> int:
    from srtctl.core.image_bake import (
        BakePlan,
        build_vllm_patches,
        default_output_image,
        read_sa_bench_deps,
        resolve_setup_script,
        resolve_vllm_patch,
    )

    console = _get_console()

    source = _resolve_container_alias(args.source_image)
    setup_script: Path | None = None
    configs_dir: Path | None = None
    if args.setup_script:
        configs_dir = default_configs_dir()
        if not configs_dir.is_dir():
            raise FileNotFoundError(f"configs directory not found: {configs_dir}")
        setup_script = resolve_setup_script(args.setup_script, configs_dir=configs_dir)

    vllm_patches = ()
    raw_patches = getattr(args, "patches", None) or []
    if raw_patches:
        configs_dir = configs_dir or default_configs_dir()
        host_paths = [resolve_vllm_patch(item, configs_dir=configs_dir) for item in raw_patches]
        vllm_patches = build_vllm_patches(host_paths)

    output = args.output_image or default_output_image(
        source,
        dynamo_version=args.dynamo_version,
        sa_bench=args.sa_bench,
        setup_script=setup_script,
        vllm_patches=vllm_patches,
    )
    output = Path(output).expanduser()

    if output.exists() and not args.force:
        console.print(f"[bold red]Output already exists:[/] {output}")
        console.print("Pass --force to overwrite it.")
        return 1

    deps: tuple[str, ...] = ()
    imports = ""
    if args.sa_bench:
        deps, imports = read_sa_bench_deps()

    plan = BakePlan(
        source_image=source,
        output_image=output,
        dynamo_version=args.dynamo_version,
        sa_bench=args.sa_bench,
        sa_bench_deps=deps,
        sa_bench_imports=imports,
        setup_script=setup_script,
        configs_dir=configs_dir,
        vllm_patches=vllm_patches,
        time_limit=args.bake_time_limit,
        slurm_overrides={"account": args.bake_account, "partition": args.bake_partition},
    )
    return bake_image(plan, dry_run=args.bake_dry_run)


def cache_inputs_cmd(
    config_path: Path,
    dry_run: bool = False,
    account: str | None = None,
    partition: str | None = None,
    time_limit: str | None = None,
    num_workers: int | None = None,
) -> int:
    """Pre-generate whatever the recipe's benchmark can build before its job runs.

    Returns the exit code of the prewarm step (0 for --dry-run).
    """
    from rich.panel import Panel
    from rich.syntax import Syntax
    from rich.table import Table

    from srtctl.benchmarks import get_runner

    console = _get_console()

    config = load_config(config_path)
    plan = get_runner(config.benchmark.type).plan_prewarm(
        config,
        account=account,
        partition=partition,
        time_limit=time_limit,
        num_workers=num_workers,
    )
    if plan is None:
        console.print(f"[bold red]Error:[/] benchmark '{config.benchmark.type}' has nothing to pre-generate")
        return 1

    table = Table(show_header=False, box=None, padding=(0, 2, 0, 0))
    table.add_column(style="cyan")
    table.add_column()
    for label, value in plan.summary_rows:
        table.add_row(label, value)
    console.print(Panel(table, title=plan.title, border_style="cyan"))

    command = shlex.join(plan.srun_command())
    if dry_run:
        console.print(Syntax(command, "bash", theme="monokai", word_wrap=True))
        return 0

    console.print(f"[dim]{command}[/dim]\n")
    exit_code = plan.run()
    if exit_code == 0:
        console.print(f"\n[green]{plan.done_message}[/]")
    else:
        console.print(f"\n[bold red]Prewarm failed[/] (exit code {exit_code})")
    return exit_code


class _VersionAction(argparse.Action):
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> NoReturn:
        from srtctl.version import version_info

        print(version_info())
        parser.exit()


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        if _report is not None and _report.active:
            from srtctl.contract.failures import InvocationError

            _report.fail(InvocationError(message))
        super().error(message)


def build_parser() -> argparse.ArgumentParser:
    """The `srtctl` argument parser; building it has no side effects (docs/cli-reference.md is rendered from it)."""
    parser = _ArgumentParser(
        prog="srtctl",
        description="srtctl - SLURM job submission",
        epilog="""Examples:
  srtctl                                         # Interactive mode
  srtctl apply -f config.yaml                    # Submit job
  srtctl apply -f config.yaml --serve-only       # Serve until cancelled; do not benchmark
  srtctl apply -f ./configs/                     # Submit all YAMLs in directory
  srtctl apply -f config.yaml --sweep            # Submit sweep
  srtctl preflight -f config.yaml                # Check model/container availability
  srtctl dry-run -f config.yaml                  # Dry run
  srtctl cache-inputs -f config.yaml             # Pre-generate benchmark datasets
  srtctl bake-image --image model.sqsh --sa-bench  # Bake dependencies into an image
  srtctl render -f config.yaml --to ./rendered   # Write the sbatch script for someone else to submit
  srtctl resolve-override -f config.yaml         # Resolve override YAML (no submit)
  srtctl resolve-override -f config.yaml --stdout  # Print to stdout
  srtctl monitor                                 # Live job dashboard
  srtctl monitor --outputs /path/to/outputs      # Dashboard with custom outputs dir
  srtctl status-server --host 0.0.0.0            # Local status collector for reporting.status.endpoint
  srtctl schema-docs [--check]                   # Regenerate (or verify) the generated docs
  srtctl schema [--cluster]                      # JSON Schema for recipes (or srtslurm.yaml)
  srtctl migrate -f config.yaml --in-place       # Rewrite a pre-2.0 recipe into the current schema (dir: recursive)
  srtctl skill --target claude                   # Install the srtctl agent skill into this project
  srtctl --version                               # Version (from the git tag), commit, schema and lockfile versions
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # `srtctl --version`: package version (from the git tag), commit, and the protocol versions.
    parser.add_argument(
        "--version",
        action=_VersionAction,
        nargs=0,
        default=argparse.SUPPRESS,
        help="show program's version number and exit",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Offline artifact generation is explicit and never part of the job lifecycle.
    from srtctl.dsight.cli import add_commands as add_dashboard_commands

    add_dashboard_commands(
        subparsers.add_parser(
            "dsight", aliases=["dashboard"], help="Build and query an offline inference trace dashboard"
        )
    )

    def add_override_args(p):
        p.add_argument(
            "--set",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            dest="set_overrides",
            help=(
                "Override a recipe value by dotted path before validation (repeatable), e.g. "
                "--set health_check.max_attempts=720 or --set 'roles.prefill.args.dist-timeout=1800'. "
                "Values parse as YAML scalars or lists; mappings stay literal strings. "
                "On override files the value is written into base and every variant."
            ),
        )
        p.add_argument(
            "--unset",
            action="append",
            default=[],
            metavar="KEY",
            dest="unset_overrides",
            help="Remove a recipe key by dotted path before validation (repeatable), e.g. --unset health_check",
        )

    def add_common_args(p):
        p.add_argument(
            "-f",
            "--file",
            type=str,
            required=True,
            dest="config",
            help="YAML config file, directory, or file:selector for overrides",
        )
        p.add_argument("-o", "--output", type=Path, dest="output_dir", help="Custom output directory for job logs")
        p.add_argument("--sweep", action="store_true", help="Force sweep mode")
        p.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompts")
        add_override_args(p)

    apply_parser = subparsers.add_parser("apply", help="Submit job(s) to SLURM")
    add_common_args(apply_parser)
    apply_parser.add_argument("--setup-script", type=str, help="Custom setup script in configs/")
    apply_parser.add_argument("--tags", type=str, help="Comma-separated tags")
    apply_parser.add_argument(
        "--serve-only",
        action="store_true",
        help="Deploy the inference endpoint without running a benchmark; keep serving until the job is cancelled.",
    )
    apply_parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Write newline-delimited JSON records to stdout (accepted, submitted and failure records); "
        "prose goes to stderr.",
    )
    apply_parser.add_argument(
        "--failures-file",
        type=Path,
        dest="failures_file",
        help="Append every failure record of this run, as JSON lines, to this file.",
    )
    apply_parser.add_argument(
        "--mock",
        action="store_true",
        dest="mock_mode",
        help=(
            "Stub sbatch and spawn a detached mock worker that runs the full "
            "SweepOrchestrator locally. For testing external harnesses without "
            "cluster access."
        ),
    )
    apply_parser.add_argument(
        "--mock-tick-s",
        type=float,
        default=0.2,
        dest="mock_tick_s",
        help="Per-phase wall time used by the detached mock worker.",
    )
    apply_parser.add_argument(
        "--no-preflight",
        action="store_true",
        dest="no_preflight",
        help=(
            "Skip the pre-submit model.path / model.container / telemetry filesystem "
            "checks. Useful when those paths only exist on compute nodes (e.g. node-local "
            "NVMe like /scratch/models/...) and not on the node invoking srtctl. The "
            "framework itself will still fail loudly at runtime if a path is genuinely "
            "missing on the compute node."
        ),
    )

    dry_run_parser = subparsers.add_parser("dry-run", help="Validate without submitting")
    add_common_args(dry_run_parser)
    render_parser = subparsers.add_parser(
        "render",
        help="Write a self-contained sbatch script instead of submitting it",
        description=(
            "Render the exact sbatch script `srtctl apply` would submit, plus the staged recipe, into "
            "--to DIR, and print the script path as the last line of stdout. For launchers that must own "
            "the sbatch call themselves (e.g. a harness whose contract is `exec sbatch --parsable ...`)."
        ),
    )
    add_common_args(render_parser)
    render_parser.add_argument("--to", type=Path, required=True, dest="render_dir", help="Directory to render into")
    render_parser.add_argument("--setup-script", type=str, help="Custom setup script in configs/")
    render_parser.add_argument(
        "--serve-only",
        action="store_true",
        help="Render a serve-only job: deploy the endpoint and keep serving until the job is cancelled.",
    )
    render_parser.add_argument(
        "--no-preflight",
        action="store_true",
        dest="no_preflight",
        help="Skip the pre-render model.path / model.container / telemetry filesystem checks.",
    )

    preflight_parser = subparsers.add_parser(
        "preflight",
        help="Check model and container availability without submitting",
    )
    preflight_parser.add_argument(
        "-f",
        "--file",
        type=str,
        required=True,
        dest="config",
        help="YAML config file, or file:selector for overrides",
    )
    add_override_args(preflight_parser)

    cache_inputs_parser = subparsers.add_parser(
        "cache-inputs",
        help="Pre-generate the datasets a recipe's benchmark would otherwise build at run time",
    )
    cache_inputs_parser.add_argument(
        "-f",
        "--file",
        type=str,
        required=True,
        dest="config",
        help="YAML config file, or file:selector for overrides",
    )
    cache_inputs_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the srun command and the datasets it would build, then exit",
    )
    cache_inputs_parser.add_argument("--account", type=str, help="SLURM account (default: recipe slurm.account)")
    cache_inputs_parser.add_argument("--partition", type=str, help="SLURM partition (default: recipe slurm.partition)")
    cache_inputs_parser.add_argument(
        "--time",
        dest="time_limit",
        type=str,
        help="SLURM time limit (default: recipe slurm.time_limit). Long-ISL sweeps need more than a benchmark run.",
    )
    cache_inputs_parser.add_argument(
        "--num-workers",
        dest="num_workers",
        type=int,
        help="Worker processes for prompt generation (default: auto, min(cpu_count, 8))",
    )

    monitor_parser = subparsers.add_parser("monitor", help="Live dashboard for srt-slurm jobs", add_help=False)
    monitor_parser.add_argument("args", nargs=argparse.REMAINDER)

    status_server_parser = subparsers.add_parser(
        "status-server",
        help="Run the native status collector that reporting.status.endpoint can point at",
    )
    add_status_server_arguments(status_server_parser)

    resolve_parser = subparsers.add_parser(
        "resolve-override",
        help="Resolve override YAML into specialised files without submitting",
    )
    resolve_parser.add_argument(
        "-f",
        "--file",
        type=str,
        required=True,
        dest="config",
        help="Override YAML file, or file:selector",
    )
    resolve_parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print resolved YAML to stdout instead of writing files",
    )
    add_override_args(resolve_parser)

    # Fingerprint comparison: srtctl diff <path_a> <path_b>
    diff_parser = subparsers.add_parser("diff", help="Compare fingerprints from two runs")
    diff_parser.add_argument("path_a", type=Path, help="First output dir or lockfile")
    diff_parser.add_argument("path_b", type=Path, help="Second output dir or lockfile")
    diff_parser.add_argument("--verbose", action="store_true", help="Show all package changes")

    # Environment check: srtctl check <path>
    check_parser = subparsers.add_parser("check", help="Check environment against a fingerprint")
    check_parser.add_argument("path", type=Path, help="Lockfile or output dir to check against")
    check_parser.add_argument("--json", action="store_true", dest="json_output", help="Output as JSON")

    # Image baking: srtctl bake-image --image IMAGE --dynamo VERSION --sa-bench --script NAME --patch FILE
    bake_parser = subparsers.add_parser(
        "bake-image",
        help="Preinstall dynamo / sa-bench deps / a setup script / a vLLM patch into a new container image",
    )
    bake_parser.add_argument(
        "--image",
        dest="source_image",
        required=True,
        help="Source .sqsh path, or a container alias from srtslurm.yaml",
    )
    bake_parser.add_argument(
        "-o",
        "--output",
        dest="output_image",
        type=Path,
        help="Output .sqsh path (default: source name plus what was installed)",
    )
    bake_parser.add_argument(
        "--dynamo",
        dest="dynamo_version",
        help="ai-dynamo version to install, e.g. 1.2.0.dev20260526",
    )
    bake_parser.add_argument(
        "--sa-bench",
        action="store_true",
        help="Install the Python packages sa-bench needs at runtime",
    )
    bake_parser.add_argument(
        "--script",
        "--setup-script",
        dest="setup_script",
        help=(
            "Run a configs/ setup script inside the image before saving it "
            "(same as recipe setup_script). Name or path, e.g. install-nixl-dsv4.sh"
        ),
    )
    bake_parser.add_argument(
        "--patch",
        dest="patches",
        action="append",
        metavar="FILE.diff",
        help=(
            "Apply a unified diff to vLLM in the image (repeatable). Name under "
            "configs/patches/ or a path. Conflicts abort the bake; no image is kept."
        ),
    )
    bake_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output image if it already exists",
    )
    bake_parser.add_argument(
        "--time",
        dest="bake_time_limit",
        default=BAKE_DEFAULT_TIME_LIMIT,
        help=f"Time limit when srun allocates a node itself (default: {BAKE_DEFAULT_TIME_LIMIT})",
    )
    bake_parser.add_argument(
        "--account",
        dest="bake_account",
        help="SLURM account (default: default_account from srtslurm.yaml)",
    )
    bake_parser.add_argument(
        "--partition",
        dest="bake_partition",
        help="SLURM partition (default: default_partition from srtslurm.yaml)",
    )
    bake_parser.add_argument(
        "--dry-run",
        action="store_true",
        dest="bake_dry_run",
        help="Print the srun command and install script without running them",
    )

    # Generated schema reference: srtctl schema-docs [--check] [--output PATH]
    schema_docs_parser = subparsers.add_parser(
        "schema-docs",
        help="Regenerate the generated docs (schema reference, JSON Schemas, CLI reference) from the code",
    )
    schema_docs_parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if a checked-in generated file is stale instead of rewriting it (used by CI)",
    )
    schema_docs_parser.add_argument(
        "--docs-dir",
        type=Path,
        default=None,
        help="Docs directory to write into (default: the checkout's docs/)",
    )

    # Machine-readable schema: srtctl schema [--cluster] [--output PATH]
    schema_parser = subparsers.add_parser(
        "schema",
        help="Print the JSON Schema for recipes (or srtslurm.yaml with --cluster)",
    )
    schema_parser.add_argument(
        "--cluster",
        action="store_true",
        help="Emit the schema for srtslurm.yaml instead of a recipe",
    )
    schema_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the JSON Schema to this path instead of stdout",
    )

    # Recipe migration: srtctl migrate -f recipe.yaml [--in-place | --output PATH]
    skill_parser = subparsers.add_parser(
        "skill",
        help="Install the in-package agent skill (how to drive srtctl) for Claude Code, Codex, or Cursor",
    )
    skill_parser.add_argument(
        "--target",
        choices=["claude", "codex", "cursor"],
        required=True,
        help="Which agent's project skill layout to write",
    )
    skill_parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Project root to install under (default: the current directory)",
    )
    skill_parser.add_argument(
        "--print", action="store_true", dest="print_only", help="Print the skill instead of writing it"
    )

    migrate_parser = subparsers.add_parser(
        "migrate",
        help="Rewrite a pre-2.0 recipe (plain, override, sweep, or lock file) into the current schema version",
    )
    migrate_parser.add_argument(
        "-f",
        "--file",
        type=Path,
        required=True,
        action="append",
        dest="migrate_files",
        help="Recipe YAML to migrate; a directory is walked recursively (repeatable)",
    )
    migrate_parser.add_argument("--in-place", action="store_true", help="Rewrite the file(s) instead of printing")
    migrate_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the migrated recipe to this path (single file only; default: print to stdout)",
    )

    return parser


def main() -> None:
    """Run the CLI; on every exit path restore the console and reset the report to an inactive one."""
    # If no args at all, launch interactive mode
    if len(sys.argv) == 1:
        from srtctl._optional import interactive

        return interactive()

    setup_logging()

    parser = build_parser()
    args = parser.parse_args()

    if args.command in ("dsight", "dashboard"):
        from srtctl.dsight.cli import run as run_dashboard

        raise SystemExit(run_dashboard(args))

    if args.command == "monitor":
        from srtctl.cli.monitor import main as _monitor_main

        sys.argv = [sys.argv[0]] + (args.args or [])
        _monitor_main()
        return

    if args.command == "status-server":
        serve_status_server(
            host=args.host,
            port=args.port,
            db_path=args.db,
            token_env=args.token_env,
            read_token_env=args.read_token_env,
            allow_unauthenticated=args.allow_unauthenticated,
            cors_origins=args.cors_origin,
        )
        return

    global console, _report
    original_console = _get_console()
    try:
        _run(parser, args)
    finally:
        console = original_console
        _report = None


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from rich.console import Console

    json_mode = bool(getattr(args, "json_output", False))
    render_dir: Path | None = getattr(args, "render_dir", None)
    mock_mode = bool(getattr(args, "mock_mode", False))
    serve_only = bool(getattr(args, "serve_only", False))

    global console
    original_console = console
    # stdout is the machine-readable channel for --json and for render (whose last
    # line is the script path a caller feeds to sbatch); prose goes to stderr there.
    console = Console(file=sys.stderr) if (json_mode or render_dir is not None) else Console()

    if args.command == "bake-image":
        try:
            exit_code = _run_bake_image(args)
        except (ValueError, RuntimeError, FileNotFoundError) as e:
            console.print(f"[bold red]bake-image failed:[/] {e}")
            exit_code = 1
        sys.exit(exit_code)

    # Handle diff and check commands first (they don't use -f/config)
    if args.command == "diff":
        from srtctl.core.fingerprint import diff_fingerprints, format_diff

        fps_a = load_lockfile_fingerprints(args.path_a)
        fps_b = load_lockfile_fingerprints(args.path_b)
        if fps_a is None or fps_b is None:
            missing = []
            if fps_a is None:
                missing.append(str(args.path_a))
            if fps_b is None:
                missing.append(str(args.path_b))
            console.print(f"[bold red]Could not load fingerprints from:[/] {', '.join(missing)}")
            sys.exit(1)

        # Diff each worker against its counterpart
        all_workers = sorted(set(fps_a.keys()) | set(fps_b.keys()))
        for worker in all_workers:
            if worker not in fps_a:
                console.print(f"\n[bold]{worker}:[/] only in {args.path_b}")
                continue
            if worker not in fps_b:
                console.print(f"\n[bold]{worker}:[/] only in {args.path_a}")
                continue
            diff = diff_fingerprints(fps_a[worker], fps_b[worker])
            console.print(f"\n[bold]{worker}:[/]")
            console.print(format_diff(diff, verbose=args.verbose))
        return

    if args.command == "check":
        from srtctl.core.fingerprint import check_against_fingerprint, format_check_results

        fps = load_lockfile_fingerprints(args.path)
        if fps is None:
            console.print(f"[bold red]Could not load fingerprints from:[/] {args.path}")
            sys.exit(1)

        # Capture current environment once, reuse for all worker checks
        current_fp = capture_fingerprint()
        all_results = []
        for worker in sorted(fps.keys()):
            results = check_against_fingerprint(fps[worker], current_fp)
            if results:
                all_results.extend(results)
                console.print(f"\n[bold]{worker}:[/]")
                if args.json_output:
                    console.print(
                        json.dumps(
                            [{"field": r.field, "status": r.status.value, "message": r.message} for r in results],
                            indent=2,
                        )
                    )
                else:
                    console.print(format_check_results(results))
        if not all_results:
            console.print(format_check_results([]))
        sys.exit(1 if all_results else 0)

    if args.command == "schema-docs":
        from srtctl.cli.docs_gen import DOCS_DIR, stale_generated, write_generated

        docs_dir = args.docs_dir or DOCS_DIR
        if args.check:
            stale = stale_generated(docs_dir)
            if not stale:
                console.print(f"[green]✓[/] Generated docs in {docs_dir} are up to date")
                return
            for path in stale:
                console.print(f"[bold red]✗[/] {path} is stale; run `srtctl schema-docs` and commit the result")
            sys.exit(1)
        for path in write_generated(docs_dir):
            console.print(f"[green]✓[/] Wrote {path}")
        return

    if args.command == "schema":
        from srtctl.core.schema import ClusterConfig, SrtConfig
        from srtctl.core.schema_docs import json_schema

        text = json.dumps(json_schema(ClusterConfig if args.cluster else SrtConfig), indent=2) + "\n"
        if args.output is None:
            sys.stdout.write(text)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
            console.print(f"[green]✓[/] Wrote {args.output}")
        return

    if args.command == "skill":
        from srtctl.skills import install_skill, render_skill

        if args.print_only:
            print(render_skill(args.target))
            return
        written = install_skill(args.target, args.root or Path.cwd())
        console.print(f"[green]✓[/] Wrote {written}")
        return

    if args.command == "migrate":
        from srtctl.core.migrate import migrate_recipe_file, recipe_files

        files = recipe_files(args.migrate_files)
        if not files:
            console.print("[bold red]No recipe files found[/]")
            sys.exit(1)
        if not args.in_place and args.output is None and len(files) > 1:
            console.print("[bold red]Error:[/] printing to stdout needs a single file; use --in-place for many")
            sys.exit(1)
        if args.output is not None and len(files) > 1:
            console.print("[bold red]Error:[/] --output takes a single file")
            sys.exit(1)
        failed = 0
        for path in files:
            try:
                result = migrate_recipe_file(path, in_place=args.in_place, output=args.output)
            except Exception as exc:  # noqa: BLE001 - one unreadable recipe must not stop a directory run
                failed += 1
                detail = next(
                    (line for line in str(exc).splitlines() if "duplicate key" in line), str(exc).splitlines()[0]
                )
                console.print(f"[bold red]✗[/] {path}: not migrated: {detail} (fix the recipe, then re-run)")
                continue
            if not args.in_place and args.output is None:
                sys.stdout.write(result.text)
                sys.stdout.flush()
            else:
                target = path if args.in_place else args.output
                detail = ", ".join(result.notes) if result.notes else "already current"
                console.print(f"[green]✓[/] {target}: schema {result.from_version} -> {result.to_version} ({detail})")
        if failed:
            console.print(f"\n{len(files) - failed} migrated, {failed} not migrated")
            sys.exit(1)
        return

    from srtctl.cli.apply_report import ApplyReport
    from srtctl.contract.failures import InvocationError, SrtFailure
    from srtctl.core.overrides import parse_overrides

    global _report
    _report = ApplyReport(
        active=args.command == "apply",
        json_out=sys.stdout if json_mode else None,
        failures_file=getattr(args, "failures_file", None),
    )

    if serve_only and mock_mode:
        parser.error("--serve-only cannot be combined with --mock")
    if serve_only and getattr(args, "sweep", False):
        parser.error("--serve-only does not support sweeps")
    try:
        overrides = parse_overrides(getattr(args, "set_overrides", None), getattr(args, "unset_overrides", None))
    except ValueError as exc:
        parser.error(str(exc))
    global _active_overrides
    _active_overrides = [override.render() for override in overrides]

    _mock_patch_teardowns: list = []
    if mock_mode:
        _mock_patch_teardowns = _install_mock_submit_patches()

    is_dry_run = args.command == "dry-run"
    tags = [t.strip() for t in (getattr(args, "tags", "") or "").split(",") if t.strip()] or None

    try:
        # Supports path:selector format for overrides
        config_path, selector = parse_config_arg(args.config)
        with (
            contextlib.nullcontext() if config_path.is_dir() else _report.item(recipe_path=str(config_path)),
            materialize_config_path(
                config_path, overrides, pin_sources=args.command == "apply"
            ) as effective_config_path,
        ):
            if not effective_config_path.exists():
                raise InvocationError(f"Config not found: {config_path}")

            # resolve-override has its own simple dispatch path
            if args.command == "resolve-override":
                if not is_override_config(effective_config_path):
                    console.print(f"[bold red]Error:[/] {config_path} is not an override config (missing 'base' key)")
                    sys.exit(1)
                resolve_override_cmd(
                    effective_config_path,
                    selector=selector,
                    stdout=getattr(args, "stdout", False),
                )
                return

            if args.command == "preflight":
                from srtctl.core.yaml_io import yaml_load

                if effective_config_path.is_dir():
                    raise ValueError("preflight currently expects a file, not a directory")
                with open(effective_config_path) as f:
                    raw_config = yaml_load(f)
                results = preflight_config_variants(
                    raw_config,
                    cluster_config=load_cluster_config(),
                    selector=selector,
                )
                for result in results:
                    icon = "[green]✓[/]" if result.ok else "[red]✗[/]"
                    console.print(f"{icon} {result.variant}")
                    console.print(f"  model.path: {result.model.message}")
                    console.print(f"  model.container: {result.container.message}")
                if any(not result.ok for result in results):
                    raise ValueError(
                        _format_preflight_error(
                            str(config_path),
                            [result for result in results if not result.ok],
                        )
                    )
                return

            if args.command == "cache-inputs":
                if effective_config_path.is_dir():
                    raise ValueError("cache-inputs expects a recipe file, not a directory")
                if is_override_config(effective_config_path):
                    raise ValueError(
                        "cache-inputs expects a plain recipe; resolve the variants first with "
                        f"'srtctl resolve-override -f {config_path}' and pass one of the generated files"
                    )
                exit_code = cache_inputs_cmd(
                    effective_config_path,
                    dry_run=args.dry_run,
                    account=args.account,
                    partition=args.partition,
                    time_limit=args.time_limit,
                    num_workers=args.num_workers,
                )
                sys.exit(exit_code)

            setup_script = getattr(args, "setup_script", None)
            output_dir = getattr(args, "output_dir", None)

            # --no-preflight is only registered on the apply parser, so
            # dry-run / preflight / resolve-override won't carry it. Default
            # to False on those subcommands; dry-run already implies no
            # enforcement via the is_dry_run branch below.
            no_preflight = getattr(args, "no_preflight", False)
            # srtslurm.yaml `preflight: false` turns the check off cluster-wide
            # (paths that exist only on compute nodes); same effect as the flag.
            cluster_preflight = get_srtslurm_setting("preflight", True)
            if cluster_preflight is False and not (mock_mode or is_dry_run or no_preflight):
                logger.info("preflight skipped: srtslurm.yaml sets preflight: false")
            enforce_preflight = not (mock_mode or is_dry_run or no_preflight or cluster_preflight is False)
            # Whether this submit would preflight; dry-run and --mock decide the power default as apply would.
            preflight_on = not (no_preflight or cluster_preflight is False)

            # Handle directory input
            if effective_config_path.is_dir():
                if serve_only:
                    raise InvocationError("--serve-only expects a single config file, not a directory")
                if render_dir is not None:
                    raise InvocationError("render expects a single config file, not a directory")
                if selector:
                    logger.warning(f"Selector ':{selector}' ignored for directory input")
                submit_directory(
                    effective_config_path,
                    dry_run=is_dry_run,
                    setup_script=setup_script,
                    tags=tags,
                    force_sweep=args.sweep,
                    output_dir=output_dir,
                    enforce_preflight=enforce_preflight,
                    preflight_on=preflight_on,
                )
            elif is_override_config(effective_config_path):
                submit_override(
                    effective_config_path,
                    selector=selector,
                    dry_run=is_dry_run,
                    setup_script=setup_script,
                    tags=tags,
                    output_dir=output_dir,
                    enforce_preflight=enforce_preflight,
                    serve_only=serve_only,
                    render_dir=render_dir,
                    preflight_on=preflight_on,
                )
            else:
                if selector:
                    logger.warning(f"Selector ':{selector}' ignored — config is not an override file")
                is_sweep = args.sweep or is_sweep_config(effective_config_path)
                if is_sweep:
                    if serve_only:
                        raise InvocationError("--serve-only does not support sweep configs")
                    if render_dir is not None:
                        raise InvocationError("render does not support sweep configs; render one variant at a time")
                    submit_sweep(
                        effective_config_path,
                        dry_run=is_dry_run,
                        setup_script=setup_script,
                        tags=tags,
                        output_dir=output_dir,
                        enforce_preflight=enforce_preflight,
                        preflight_on=preflight_on,
                    )
                else:
                    submit_single(
                        config_path=effective_config_path,
                        dry_run=is_dry_run,
                        setup_script=setup_script,
                        tags=tags,
                        output_dir=output_dir,
                        enforce_preflight=enforce_preflight,
                        serve_only=serve_only,
                        render_dir=render_dir,
                        preflight_on=preflight_on,
                    )
        # Mock-mode post-submit: spawn the detached orchestrator worker so the
        # real SweepOrchestrator runs against the output_dir that submit just
        # wrote to (Popen itself isn't patched).
        if mock_mode:
            for submission in _report.submissions:
                _spawn_mock_worker(submission, tick_s=float(args.mock_tick_s))
    except Exception as e:
        logger.debug("Full traceback:", exc_info=True)
        if _report.active:
            console.print(_report.fail(e).human_line(), markup=False, highlight=False, soft_wrap=True)
            sys.exit(_report.exit_code)
        console = original_console
        if isinstance(e, SrtFailure):
            console.print(e.human_line(), markup=False, highlight=False, soft_wrap=True)
        else:
            console.print(f"[bold red]Error:[/] {e}")
        sys.exit(1)
    finally:
        # Restore subprocess.run etc. so in-process test invocations don't leak patches across runs.
        for patcher in _mock_patch_teardowns:
            with contextlib.suppress(Exception):
                patcher.stop()

    _report.finish()

    if _report.exit_code:
        sys.exit(_report.exit_code)


if __name__ == "__main__":
    main()
