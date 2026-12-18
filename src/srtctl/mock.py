# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Local mock runtime for srtctl.

Runs the full SweepOrchestrator path — head infra, workers, frontend,
telemetry, benchmark, postprocess — without launching any srun processes or
touching real cluster infrastructure. Every external surface that would
reach slurm, a network port, or a subprocess is swapped for a local fake
while the orchestration code itself runs for real.

Designed for end-to-end tests of upstream harnesses that need to observe
a plausible sequence of artifacts appearing under an output_dir.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from srtctl.core.log_spool import redirect_output
from srtctl.core.power.device_order import GPU_INDEX_ORDER_STEP_PREFIX
from srtctl.core.slurm import AllocationShrink

if TYPE_CHECKING:
    from srtctl.cli.do_sweep import SweepOrchestrator

__all__ = [
    "FakePopen",
    "MockOptions",
    "mock_infrastructure",
    "run_mock_sweep",
]

#: Directory under ``output_dir`` that stands in for the orchestrator node's root filesystem (``output.spool_dir``).
MOCK_NODE_LOCAL = "node-local"


# ---------------------------------------------------------------------------
# Fake subprocess.Popen that drop-in replaces an srun child.
# ---------------------------------------------------------------------------


class FakePopen:
    """subprocess.Popen stand-in for srun children.

    Writes a small banner to the provided output file on construction, sleeps
    `duration_s` in wall time (in the background), then reports exit 0. Fully
    compatible with the subset of the Popen API that srtctl actually uses:
    poll(), wait(), terminate(), kill(), returncode, pid, stdout/stderr/stdin
    as None (since we never open pipes).
    """

    _next_pid = 42000
    _pid_lock = threading.Lock()

    def __init__(self, *, cmd: list[str], output: str | None, duration_s: float) -> None:
        with FakePopen._pid_lock:
            FakePopen._next_pid += 1
            self.pid = FakePopen._next_pid
        self.args = list(cmd)
        self._output = Path(output) if output else None
        self._duration = max(0.0, duration_s)
        # What the child exits with once its duration is up.
        self.planned_exit_code = 0
        self._start = time.monotonic()
        self._returncode: int | None = None
        self.stdout = None
        self.stderr = None
        self.stdin = None

    @property
    def returncode(self) -> int | None:
        # Match subprocess.Popen — .poll() sets returncode as a side effect,
        # so force one poll before the attribute is read.
        self.poll()
        return self._returncode

        if self._output is not None:
            self._output.parent.mkdir(parents=True, exist_ok=True)
            header = (
                f"[mock-srun pid={self.pid}] started at {time.strftime('%H:%M:%S')}\n"
                f"[mock-srun pid={self.pid}] cmd: {' '.join(self.args[:6])}"
                + ("..." if len(self.args) > 6 else "")
                + "\n"
            )
            self._output.write_text(header)

    def _finalize(self) -> None:
        if self._returncode is not None:
            return
        self._returncode = self.planned_exit_code
        if self._output is not None:
            with self._output.open("a") as f:
                f.write(f"[mock-srun pid={self.pid}] exit={self.planned_exit_code}\n")

    def poll(self) -> int | None:
        if self._returncode is not None:
            return self._returncode
        if (time.monotonic() - self._start) >= self._duration:
            self._finalize()
        return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(cmd=self.args, timeout=timeout or 0.0)
            time.sleep(0.02)
        assert self._returncode is not None
        return self._returncode

    def terminate(self) -> None:
        if self._returncode is None:
            self._returncode = -15

    def kill(self) -> None:
        if self._returncode is None:
            self._returncode = -9

    def communicate(self, input: Any = None, timeout: float | None = None):
        self.wait(timeout=timeout)
        return (b"", b"")

    def send_signal(self, sig: int) -> None:
        if self._returncode is None:
            self._returncode = -abs(sig)


# ---------------------------------------------------------------------------
# MockOptions and the fake srun factory.
# ---------------------------------------------------------------------------


# GPUs a mocked node reports to hardware probes; more than any recipe plans on one node.
_MOCK_GPUS_PER_NODE = 64


@dataclass
class MockOptions:
    """Tunables for a single mock run."""

    # How long each fake srun child pretends to run. Kept small for tests.
    child_duration_s: float = 0.4
    # Pause inserted between major phases (head_infra, workers, frontend,
    # benchmark, postprocess) so watchers observe distinct transitions.
    phase_pause_s: float = 0.25
    # Fake nodelist used by RuntimeContext.
    nodelist: tuple[str, ...] = ("mock-node-01",)
    # Fake IP returned for every hostname lookup.
    hostname_ip: str = "127.0.0.1"
    # Optional distinct addresses for tests of traffic between different nodes.
    hostname_ips: dict[str, str] = field(default_factory=dict)
    # Called with the keyword arguments of every srun launch, before the fake child starts,
    # plus ``launched_from``: the module whose ``start_srun_process`` made the call.
    on_srun: Callable[[dict[str, Any]], None] | None = None
    # End a `benchmark.type: manual` hold at its first poll instead of serving until Ctrl+C.
    end_manual_hold: bool = False
    # Run the job the way `--serve-only` does: hold the endpoint, launch no benchmark.
    serve_only: bool = False
    # Called with the orchestrator once it is built, before it runs.
    on_orchestrator: Callable[[SweepOrchestrator], None] | None = None
    # Answers the GPU index order probe on a node: (step log text, exit code). Unset, it
    # reports the node's GPUs already in PCI bus order and exits 0.
    gpu_index_order_probe: Callable[[str], tuple[str, int]] | None = None


# ---------------------------------------------------------------------------
# Status sink: replaces requests.put/post so status reports land on disk.
# ---------------------------------------------------------------------------


@dataclass
class _StatusSink:
    status_file: Path
    events_file: Path
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def write(self, payload: dict) -> None:
        with self._lock:
            self.events_file.parent.mkdir(parents=True, exist_ok=True)
            with self.events_file.open("a") as f:
                f.write(json.dumps(payload) + "\n")

            current: dict = {}
            if self.status_file.exists():
                try:
                    current = json.loads(self.status_file.read_text())
                except Exception:  # noqa: BLE001
                    current = {}
            merged = {**current, **payload}
            # Keep a tally of updates for debugging.
            merged["update_count"] = int(current.get("update_count", 0)) + 1
            self.status_file.write_text(json.dumps(merged, indent=2) + "\n")


class _FakeResponse:
    def __init__(self, status_code: int = 200) -> None:
        self.status_code = status_code

    def json(self) -> dict:
        return {}


# ---------------------------------------------------------------------------
# The infrastructure patch context.
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def mock_infrastructure(*, options: MockOptions, output_dir: Path):
    """Patch every external call so SweepOrchestrator runs fully in-process.

    Parameters
    ----------
    options: MockOptions
        Tunables for the mock run (child durations, phase pauses, nodelist).
    output_dir: Path
        The per-job output directory (.../outputs/<job_id>). The mock writes
        status.json and status_events.jsonl directly under this path so
        external watchers have a canonical source of truth.
    """

    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    status_sink = _StatusSink(
        status_file=output_dir / "status.json",
        events_file=output_dir / "status_events.jsonl",
    )

    # Seed status.json with an initial "pending" row so watchers see a file
    # the moment the mock starts.
    status_sink.write(
        {
            "status": "pending",
            "phase": "created",
            "ts": time.time(),
            "message": "mock sweep starting",
        }
    )

    def _srun_target(module: str) -> tuple[str, Callable[..., FakePopen]]:
        """Patch ``module.start_srun_process`` with a fake that reports which module launched."""

        def _fake_srun(*args, **kwargs) -> FakePopen:
            cmd = kwargs.get("command") or (args[0] if args else [])
            if not isinstance(cmd, list):
                cmd = [str(cmd)]
            # The real start_srun_process sends --output through output.spool_dir; record what srun would get.
            if "output" in kwargs:
                kwargs = {**kwargs, "output": redirect_output(kwargs["output"])}
            if options.on_srun is not None:
                options.on_srun({**kwargs, "command": cmd, "launched_from": module})
            output = kwargs.get("output")
            duration_s = options.child_duration_s
            exit_code = 0
            if output and (kwargs.get("step_name") or "").startswith(GPU_INDEX_ORDER_STEP_PREFIX):
                # The KFD order probe answers at once, whatever the mock tick is; by default
                # with GPUs already in PCI bus order, so planned GPUs keep their indices.
                node = (kwargs.get("nodelist") or [""])[0]
                if options.gpu_index_order_probe is not None:
                    answer, exit_code = options.gpu_index_order_probe(node)
                else:
                    rows = [[0, bus << 8, f"MOCK-GPU-{bus}"] for bus in range(_MOCK_GPUS_PER_NODE)]
                    answer = json.dumps(rows) + "\n"
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                Path(output).write_text(answer)
                duration_s = 0.0
            child = FakePopen(cmd=cmd, output=output, duration_s=duration_s)
            child.planned_exit_code = exit_code
            return child

        return f"{module}.start_srun_process", _fake_srun

    def _fake_wait_for_port(*_args, **_kwargs) -> bool:
        return True

    def _fake_chaos_node_python(_node: str, payload: dict[str, Any], **_kwargs) -> dict[str, Any]:
        """Chaos node helper: one matching PID on discovery; SIGSTOP leaves it stopped (``T``), others running."""
        pids = payload.get("pids")
        if pids is None:
            return {"matches": [{"pid": 4242, "cmd": payload.get("pattern", "")}], "errors": [], "returncode": 0}
        state = "T" if payload.get("signal") == "STOP" else "S"
        return {
            "signalled": list(pids),
            "verified_states": {str(p): state for p in pids},
            "errors": [],
            "returncode": 0,
        }

    def _fake_wait_for_model(*_args, **_kwargs) -> bool:
        return True

    def _fake_hostname_ip(hostname: str, *_args, **_kwargs) -> str:
        return options.hostname_ips.get(hostname, options.hostname_ip)

    def _fake_nodelist() -> list[str]:
        return list(options.nodelist)

    def _fake_batch_host() -> str | None:
        return options.nodelist[0] if options.nodelist else None

    def _fake_shrink(job_id: str, keep: str, **_kwargs) -> AllocationShrink:
        return AllocationShrink(
            requested=True,
            succeeded=True,
            retained=keep,
            released=tuple(node for node in options.nodelist if node != keep),
            verified=True,
            reason=None,
            duration_s=0.0,
        )

    def _fake_put(url, json=None, timeout=None, **_kwargs):
        payload = dict(json or {})
        payload["_sink"] = "put"
        payload["_url"] = url
        status_sink.write(payload)
        return _FakeResponse(200)

    def _fake_post(url, json=None, timeout=None, **_kwargs):
        payload = dict(json or {})
        payload["_sink"] = "post"
        payload["_url"] = url
        status_sink.write(payload)
        return _FakeResponse(201)

    # Patches go onto every module that imported these symbols by name.
    patch_targets: list[tuple[str, Any]] = [
        # srun process starters.
        _srun_target("srtctl.core.slurm"),
        _srun_target("srtctl.cli.do_sweep"),
        _srun_target("srtctl.cli.mixins.worker_stage"),
        _srun_target("srtctl.cli.mixins.frontend_stage"),
        _srun_target("srtctl.cli.mixins.telemetry_stage"),
        ("srtctl.cli.mixins.telemetry_stage.list_step_ids", lambda *args, **kwargs: None),
        _srun_target("srtctl.cli.mixins.benchmark_stage"),
        _srun_target("srtctl.cli.mixins.postprocess_stage"),
        _srun_target("srtctl.cli.mixins.service_stage"),
        _srun_target("srtctl.chaos.actions"),
        ("srtctl.chaos.actions.run_node_python", _fake_chaos_node_python),
        ("srtctl.chaos.actions.list_step_ids", lambda *args, **kwargs: None),
        ("srtctl.chaos.actions.signal_step", lambda *args, **kwargs: False),
        ("srtctl.chaos.targets.scrape_prometheus_text", lambda *args, **kwargs: None),
        # Node release before post-processing (srtslurm.yaml release_nodes_before_postprocess).
        ("srtctl.cli.mixins.postprocess_stage.get_batch_host", _fake_batch_host),
        ("srtctl.cli.mixins.postprocess_stage.shrink_job_allocation", _fake_shrink),
        _srun_target("srtctl.frontends.dynamo"),
        _srun_target("srtctl.frontends.infera"),
        _srun_target("srtctl.frontends.sglang"),
        _srun_target("srtctl.frontends.static_router"),
        _srun_target("srtctl.frontends.trtllm_serve"),
        # Hostname / IP resolution.
        ("srtctl.core.slurm.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.core.slurm.get_slurm_nodelist", _fake_nodelist),
        ("srtctl.core.runtime.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.core.runtime.get_slurm_nodelist", _fake_nodelist),
        ("srtctl.core.telemetry.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.cli.mixins.frontend_stage.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.cli.mixins.benchmark_stage.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.cli.mixins.service_stage.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.frontends.dynamo_direct.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.frontends.infera.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.frontends.sglang.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.frontends.static_router.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.frontends.trtllm_serve.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.cli.mixins.worker_stage.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.chaos.targets.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.core.power.session.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.core.power.cpu_session.get_hostname_ip", _fake_hostname_ip),
        # Port / model readiness checks.
        ("srtctl.core.health.wait_for_port", _fake_wait_for_port),
        ("srtctl.cli.do_sweep.wait_for_port", _fake_wait_for_port),
        ("srtctl.core.health.wait_for_model", _fake_wait_for_model),
        ("srtctl.cli.mixins.benchmark_stage.wait_for_model", _fake_wait_for_model),
        # Fake srun children exit 0 as soon as they have written their banner, long before
        # the readiness wait; a real worker that did that would end the wait as a failure.
        ("srtctl.core.processes.ProcessRegistry.early_exits", lambda _self: []),
        ("srtctl.core.health.wait_for_http_endpoints", _fake_wait_for_port),
        ("srtctl.frontends.static_router.wait_for_http_endpoints", _fake_wait_for_port),
        ("srtctl.frontends.static_router.wait_for_port", _fake_wait_for_port),
        ("srtctl.cli.mixins.worker_stage.wait_for_health", _fake_wait_for_port),
        ("srtctl.frontends.trtllm_serve.wait_for_health", _fake_wait_for_port),
        # Service readiness probes (etcd, NATS, exporters, declared services).
        ("srtctl.cli.mixins.service_stage.wait_until_ready", _fake_wait_for_port),
        # The mock records the collector launch without needing a downloaded binary.
        ("srtctl.services.otel.resolve_host_binary", lambda binary: Path(binary)),
        # The ray kind resolves the head IP itself and gates on the dashboard's node summary.
        ("srtctl.services.ray.get_hostname_ip", _fake_hostname_ip),
        ("srtctl.services.ray.RayService.wait_fleet_ready", lambda *_args, **_kwargs: None),
        # The observability nsys window closes on acknowledgements from the profiled processes,
        # which never run under the mock.
        ("srtctl.cli.mixins.benchmark_stage.finish_nsys_windows", lambda *_args, **_kwargs: None),
        # Status POST/PUT — redirect to the on-disk sink so external watchers
        # have a concrete artifact to poll.
        ("srtctl.core.status.requests.put", _fake_put),
        ("srtctl.core.status.requests.post", _fake_post),
    ]

    if options.end_manual_hold:
        from srtctl.cli import do_sweep

        stop_events: list[threading.Event] = []
        original_signal_handlers = do_sweep.setup_signal_handlers

        def _recording_signal_handlers(stop_event, registry, **kwargs):
            stop_events.append(stop_event)
            original_signal_handlers(stop_event, registry, **kwargs)

        class _EndHoldClock:
            monotonic = staticmethod(time.monotonic)
            time = staticmethod(time.time)

            def sleep(self, _seconds: float) -> None:
                for event in stop_events:
                    event.set()

        patch_targets += [
            ("srtctl.cli.do_sweep.setup_signal_handlers", _recording_signal_handlers),
            ("srtctl.cli.mixins.benchmark_stage.time", _EndHoldClock()),
        ]

    started: list = []
    try:
        for target, replacement in patch_targets:
            try:
                p = patch(target, replacement)
                p.start()
                started.append(p)
            except (AttributeError, ImportError, ModuleNotFoundError):
                # Symbol isn't imported by that module — nothing to patch
                # there, which is fine. Skip quietly.
                continue

        # Make the status reporter believe it is enabled so .report*() paths
        # actually hit our patched requests.put. from_config() is the entry
        # that sets enabled=True iff endpoints are configured.
        from srtctl.core.status import StatusReporter

        original_from_config = StatusReporter.from_config

        def _enabled_from_config(reporting, job_id, _orig=original_from_config):
            reporter = _orig(reporting, job_id)
            if reporter.enabled:
                return reporter
            # Rebuild with a sentinel endpoint so _put fires; requests.put is
            # already patched so the endpoint URL is irrelevant.
            return StatusReporter(
                job_id=job_id,
                api_endpoints=("http://mock-status.local",),
            )

        p = patch.object(StatusReporter, "from_config", _enabled_from_config)
        p.start()
        started.append(p)

        yield status_sink
    finally:
        for p in reversed(started):
            with contextlib.suppress(Exception):
                p.stop()


# ---------------------------------------------------------------------------
# High-level entrypoint: run the full mock sweep.
# ---------------------------------------------------------------------------


def _write_final_result(output_dir: Path, *, job_id: str, exit_code: int) -> None:
    """Write a stable result.json artifact at the end of the mock run."""
    import hashlib

    h = int(hashlib.sha1(f"result-{job_id}".encode()).hexdigest(), 16)
    score = 0.75 + ((h % 100) - 50) / 1000.0
    loss = max(0.01, 1.0 - score + ((h >> 8) % 50) / 2000.0)
    payload = {
        "job_id": job_id,
        "status": "completed" if exit_code == 0 else "failed",
        "exit_code": exit_code,
        "final_loss": round(loss, 4),
        "score": round(score, 4),
        "param_count": 100_000,
        "generated_at": time.time(),
    }
    (output_dir / "result.json").write_text(json.dumps(payload, indent=2) + "\n")


def _set_slurm_env(job_id: str, nodelist: Iterable[str]) -> dict[str, str | None]:
    """Set SLURM_* env vars for the duration of the mock run.

    Returns a snapshot so callers can restore the prior values.
    """
    keys = ["SLURM_JOB_ID", "SLURM_JOBID", "SLURM_NODELIST", "SLURM_NNODES", "SLURM_RESTART_COUNT"]
    prior = {k: os.environ.get(k) for k in keys}
    os.environ["SLURM_RESTART_COUNT"] = "0"
    os.environ["SLURM_JOB_ID"] = job_id
    os.environ["SLURM_JOBID"] = job_id
    nodes_csv = ",".join(nodelist)
    os.environ["SLURM_NODELIST"] = nodes_csv
    os.environ["SLURM_NNODES"] = str(len(nodes_csv.split(",")))
    return prior


def _restore_env(prior: dict[str, str | None]) -> None:
    for k, v in prior.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def run_mock_sweep(
    *,
    config_path: Path,
    output_dir: Path,
    job_id: str,
    options: MockOptions | None = None,
) -> int:
    """Execute `SweepOrchestrator.run()` under the full mock infrastructure.

    Parameters
    ----------
    config_path: Path
        Resolved YAML config. Used via `load_config` exactly like production.
    output_dir: Path
        The per-job output directory. Must match what submit_with_orchestrator
        would have written to so artifacts collocate.
    job_id: str
        SLURM-style job id to pretend is ours.
    options: MockOptions | None
        Tunables; defaults to short waits suitable for tests.

    Returns
    -------
    int
        Exit code from the orchestrator.
    """
    from srtctl.cli.do_sweep import SweepOrchestrator
    from srtctl.core.config import load_config
    from srtctl.core.event_log import EventLog
    from srtctl.core.failure_log import FailureLog
    from srtctl.core.runtime import RuntimeContext

    opts = options or MockOptions()
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # SweepOrchestrator reads SRTCTL_OUTPUT_DIR to place log_dir; point it at
    # the real output_dir so artifacts land where the upstream harness expects.
    prior_output = os.environ.get("SRTCTL_OUTPUT_DIR")
    os.environ["SRTCTL_OUTPUT_DIR"] = str(output_dir)
    prior_slurm = _set_slurm_env(job_id, opts.nodelist)

    try:
        with mock_infrastructure(options=opts, output_dir=output_dir) as sink:
            config = load_config(config_path)
            runtime = RuntimeContext.from_config(config, job_id=job_id)
            if runtime.log_spool_dir is not None:
                # Keep the orchestrator node's local disk inside output_dir; the snapshots print it back as the real path.
                runtime = replace(
                    runtime, log_spool_dir=output_dir / MOCK_NODE_LOCAL / runtime.log_spool_dir.relative_to("/")
                )
            failures = FailureLog(log_dir, slurm_job_id=job_id, restart_count=0)
            failures.configure(config.reporting)
            events = EventLog(failures)
            events.configure(config.reporting)
            orchestrator = SweepOrchestrator(
                config=config, runtime=runtime, serve_only=opts.serve_only, failures=failures, events=events
            )
            if opts.on_orchestrator is not None:
                opts.on_orchestrator(orchestrator)

            # Run the orchestrator in a thread so we can insert explicit phase
            # pauses from the outside (the orchestrator itself is synchronous
            # and would otherwise race through every phase in microseconds).
            # We block on orchestrator.run() normally; the phase pauses happen
            # inside the fake srun children (child_duration_s).
            sink.write(
                {
                    "status": "running",
                    "phase": "orchestrator-starting",
                    "ts": time.time(),
                }
            )
            exit_code = orchestrator.run()
            sink.write(
                {
                    "status": "completed" if exit_code == 0 else "failed",
                    "phase": "orchestrator-exited",
                    "exit_code": exit_code,
                    "ts": time.time(),
                }
            )
        _write_final_result(output_dir, job_id=job_id, exit_code=exit_code)
        return exit_code
    finally:
        _restore_env(prior_slurm)
        if prior_output is None:
            os.environ.pop("SRTCTL_OUTPUT_DIR", None)
        else:
            os.environ["SRTCTL_OUTPUT_DIR"] = prior_output
