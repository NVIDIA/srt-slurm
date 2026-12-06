# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the top-level ``services:`` block: schema, kinds, and the launch stage."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.contract.failures import Cause, FailureCode, SrtFailure
from srtctl.core.readiness import ProcessDied
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import SrtConfig
from srtctl.core.topology import Endpoint
from srtctl.ports import MOONCAKE_HTTP_METADATA_PORT, MOONCAKE_MASTER_PORT
from srtctl.services import (
    FileProbe,
    HttpProbe,
    ServiceConfig,
    ServiceLaunchContext,
    ServiceSourceConfig,
    get_service_kind,
    list_service_types,
)
from srtctl.services.implicit import discovery_env, effective_services, uses_discovery_plane

SRUN = "srtctl.cli.mixins.service_stage.start_srun_process"
WAIT = "srtctl.cli.mixins.service_stage.wait_until_ready"
HOST_IP = "srtctl.cli.mixins.service_stage.get_hostname_ip"

DISAGG_HEAD = """
schema: 2
name: services-test
model:
  path: /model
  container: /job.sqsh
  precision: bf16
resources:
  gpu_type: b200
  gpus_per_node: 8
roles:
  prefill:
    nodes: 1
    workers: 1
    gpus: 8
  decode:
    nodes: 2
    workers: 2
    gpus: 8
benchmark:
  type: manual
observability:
  tachometer:
    enabled: false
"""

# Same cluster, tachometer left at its default (on): the exporters are implied.
TACHOMETER_HEAD = DISAGG_HEAD.replace("observability:\n  tachometer:\n    enabled: false\n", "")
assert TACHOMETER_HEAD != DISAGG_HEAD

# Both roles move KV through Mooncake (the mooncake-master consumers check for it).
MOONCAKE_HEAD = DISAGG_HEAD.replace(
    "    gpus: 8\n", "    gpus: 8\n    args:\n      disaggregation-transfer-backend: mooncake\n"
)
assert MOONCAKE_HEAD.count("disaggregation-transfer-backend") == 2

# DISAGG_HEAD with its engine, for tests that go through the real loader (``_from_yaml``);
# ``_load`` feeds the same document straight to the marshmallow schema.
DISAGG_RECIPE = DISAGG_HEAD + "engine: sglang\n"


def _load(services_yaml: str, head: str = DISAGG_HEAD, engine: str = "engine: sglang\n") -> SrtConfig:
    return SrtConfig.Schema().load(yaml.safe_load(head + engine + services_yaml))


def _runtime(tmp_path: Path) -> RuntimeContext:
    return RuntimeContext(
        job_id="12345",
        run_name="test-run",
        nodes=Nodes(head="node0", bench="node0", infra="node0", worker=("node1", "node2", "node3")),
        head_node_ip="10.0.0.10",
        infra_node_ip="10.0.0.10",
        log_dir=tmp_path,
        model_path=Path("/model"),
        container_image=Path("/job.sqsh"),
        gpus_per_node=8,
        network_interface="eth0",
        container_mounts={},
        environment={},
    )


def _proc(returncode: int = 0) -> MagicMock:
    proc = MagicMock()
    proc.wait.return_value = returncode
    proc.returncode = returncode
    proc.poll.return_value = None
    return proc


def test_file_readiness_clears_stale_markers_and_resolves_each_node(tmp_path: Path) -> None:
    config = _load("""
frontend:
  type: sglang-router
services:
  - name: donor
    command: [python3, -c, "write /logs/donor_{index}.ready"]
    placement: {node: decode}
    start: before_workers
    critical: true
    readiness:
      file: {path: "donor_{index}.ready"}
""")
    runtime = _runtime(tmp_path)
    markers = [tmp_path / f"donor_{index}.ready" for index in range(2)]
    for marker in markers:
        marker.write_text("stale\n")
    launches: list[dict] = []
    probes: list[FileProbe] = []

    def launch(**kwargs):
        index = len(launches)
        assert not markers[index].exists()
        if index == 0:
            assert markers[1].read_text() == "stale\n"
        else:
            assert markers[0].read_text() == "registered\n"
        assert f"/logs/donor_{index}.ready" in kwargs["command"][-1]
        launches.append(kwargs)
        markers[index].write_text("registered\n")
        return _proc()

    def ready(probe, **kwargs):
        assert isinstance(probe, FileProbe)
        marker = kwargs["log_file"].parent / probe.path
        assert marker.read_text() == "registered\n"
        probes.append(probe)
        return True

    orchestrator = SweepOrchestrator(config, runtime)
    with patch(SRUN, side_effect=launch), patch(WAIT, side_effect=ready), patch(HOST_IP, return_value="10.0.0.1"):
        procs = orchestrator.start_services("before_workers")
    assert len(procs) == 2
    assert sorted(probe.path for probe in probes) == ["donor_0.ready", "donor_1.ready"]
    assert config.services[0].readiness.file.path == "donor_{index}.ready"


def test_file_readiness_rejects_a_directory_before_launch(tmp_path: Path) -> None:
    config = _load("""
frontend:
  type: sglang-router
services:
  - name: donor
    command: [/bin/true]
    placement: {node: decode}
    start: before_workers
    readiness:
      file: {path: "donor_{index}.ready"}
""")
    marker = tmp_path / "donor_0.ready"
    marker.mkdir()
    orchestrator = SweepOrchestrator(config, _runtime(tmp_path))
    with patch(SRUN) as launch, patch(HOST_IP, return_value="10.0.0.1"):
        with pytest.raises(RuntimeError, match=r"services\[donor\]\.readiness\.file\.path: .*path is a directory"):
            orchestrator.start_services("before_workers")
    launch.assert_not_called()
    assert marker.is_dir()


# --- schema -------------------------------------------------------------------


def test_registered_kinds() -> None:
    assert list_service_types() == [
        "dcgm-exporter",
        "etcd",
        "generic",
        "gms",
        "llm-d-sidecar",
        "lmcache-server",
        "mooncake-master",
        "mooncake-store",
        "nats",
        "node-exporter",
        "otel-collector",
        "process-exporter",
        "ray",
    ]


def test_generic_service_loads_block_yaml_with_defaults() -> None:
    config = _load(
        """
services:
  - name: files
    command:
      - python3
      - -m
      - http.server
    args:
      - "9911"
    readiness:
      port: 9911
      timeout_seconds: 30
"""
    )
    (svc,) = config.services
    assert svc.type == "generic"
    assert svc.effective_command == ["python3", "-m", "http.server", "9911"]
    assert svc.effective_placement == "head"
    assert svc.effective_start == "after_frontend"
    assert svc.effective_critical is False
    assert svc.inherit_discovery_env is True
    assert svc.readiness is not None and svc.readiness.port == 9911


def test_generic_requires_command() -> None:
    with pytest.raises(ValidationError, match="command is required"):
        _load("services:\n  - name: nothing\n")


def test_unknown_type_rejected() -> None:
    with pytest.raises(ValidationError, match="not a known service type"):
        _load("services:\n  - name: x\n    type: sidecar\n    command: [/bin/true]\n")


def test_duplicate_names_rejected() -> None:
    with pytest.raises(ValidationError, match="must be unique"):
        _load("services:\n  - name: a\n    command: [/bin/true]\n  - name: a\n    command: [/bin/true]\n")


def test_invalid_placement_and_start_rejected() -> None:
    with pytest.raises(ValidationError, match="placement.node must be one of"):
        _load("services:\n  - name: a\n    command: [/bin/true]\n    placement:\n      node: everywhere\n")
    with pytest.raises(ValidationError, match="start must be one of"):
        _load("services:\n  - name: a\n    command: [/bin/true]\n    start: eventually\n")


def test_source_rules() -> None:
    with pytest.raises(ValidationError, match="immutable ref"):
        ServiceSourceConfig(git="https://example.com/r", rev="main")
    with pytest.raises(ValidationError, match="single-node placement"):
        _load(
            """
services:
  - name: router
    command: [python3, -m, router]
    placement:
      node: workers
    source:
      git: https://example.com/r
      rev: refs/pull/1/head
"""
        )


def test_lmcache_server_defaults_and_command() -> None:
    kind = get_service_kind("lmcache-server")
    service = ServiceConfig(name="lmcache", type="lmcache-server", args=["--l1-size-gb", "180"])
    ctx = ServiceLaunchContext.preview()

    assert (service.effective_start, kind.default_critical, kind.default_placement) == (
        "before_workers",
        True,
        "workers",
    )
    assert kind.build_command(service, ctx) == [
        "lmcache",
        "server",
        "--host",
        "0.0.0.0",
        "--port",
        "8750",
        "--http-host",
        "0.0.0.0",
        "--http-port",
        "8751",
        "--l1-size-gb",
        "180",
    ]
    probe = kind.readiness(service, ctx)
    assert probe is not None and probe.http == HttpProbe(port=8751, path="/healthcheck")


def test_mooncake_store_defaults_and_requires_master() -> None:
    with pytest.raises(ValidationError, match="needs a mooncake-master service to register with"):
        _load("services:\n  - name: store\n    type: mooncake-store\n    placement:\n      node: workers\n")

    config = _load(
        """
services:
  - name: store
    type: mooncake-store
    placement:
      node: workers
""",
        head=MOONCAKE_HEAD,
        engine="engine:\n  type: sglang\n  mooncake_kv_store:\n    container: /mooncake.sqsh\n",
    )
    (svc,) = config.services
    assert svc.effective_command == ["python", "-m", "mooncake.mooncake_store_service"]
    assert svc.effective_start == "before_workers"
    assert svc.effective_critical is True


# --- stage ---------------------------------------------------------------------


def _orchestrator(config: SrtConfig, tmp_path: Path) -> SweepOrchestrator:
    return SweepOrchestrator(config=config, runtime=_runtime(tmp_path))


def test_no_matching_services_is_a_noop(tmp_path: Path) -> None:
    orchestrator = _orchestrator(
        _load("frontend:\n  type: sglang-router\nservices:\n  - name: a\n    command: [/bin/true]\n"), tmp_path
    )
    with patch(SRUN) as srun:
        assert orchestrator.start_services("before_workers") == []
    srun.assert_not_called()


def test_generic_launches_on_head_with_discovery_env(tmp_path: Path) -> None:
    config = _load(
        """
services:
  - name: router
    command: [python3, -m, router, --node, "{node}", --infra, "{infra_ip}"]
    env:
      LOG_LEVEL: debug
"""
    )
    orchestrator = _orchestrator(config, tmp_path)
    with patch(SRUN, return_value=_proc()) as srun, patch(HOST_IP, return_value="10.0.0.10"):
        procs = orchestrator.start_services("after_frontend")

    srun.assert_called_once()
    kw = srun.call_args.kwargs
    assert kw["nodelist"] == ["node0"]
    assert kw["command"] == ["python3", "-m", "router", "--node", "node0", "--infra", "10.0.0.10"]
    assert kw["container_image"] == "/job.sqsh"
    assert kw["env_to_set"]["ETCD_ENDPOINTS"] == "http://10.0.0.10:2379"
    assert "NATS_SERVER" not in kw["env_to_set"]  # tcp request plane, direct-ZMQ events: no NATS runs
    assert kw["env_to_set"]["LOG_LEVEL"] == "debug"
    assert kw["bash_preamble"] is None
    (proc,) = procs
    assert proc.name == "service_router"
    assert proc.node == "node0"
    assert proc.critical is False
    assert proc.log_file == tmp_path / "service_router.out"


def test_container_alias_and_no_discovery_env(tmp_path: Path) -> None:
    config = _load(
        "services:\n  - name: s\n    command: [/bin/true]\n    container: /mine.sqsh\n    inherit_discovery_env: false\n"
        "    critical: true\n"
    )
    with patch(SRUN, return_value=_proc()) as srun, patch(HOST_IP, return_value="10.0.0.10"):
        (proc,) = _orchestrator(config, tmp_path).start_services("after_frontend")
    assert srun.call_args.kwargs["container_image"] == "/mine.sqsh"
    assert "ETCD_ENDPOINTS" not in srun.call_args.kwargs["env_to_set"]
    assert proc.critical is True


def test_declared_order_is_launch_order(tmp_path: Path) -> None:
    config = _load(
        "services:\n  - name: b\n    command: [echo, b]\n  - name: a\n    command: [echo, a]\n"
        "  - name: c\n    command: [echo, c]\n"
    )
    with patch(SRUN, return_value=_proc()) as srun, patch(HOST_IP, return_value="10.0.0.10"):
        _orchestrator(config, tmp_path).start_services("after_frontend")
    assert [call.kwargs["command"][1] for call in srun.call_args_list] == ["b", "a", "c"]


def test_readiness_gate_blocks_and_failure_terminates_started(tmp_path: Path) -> None:
    config = _load(
        "services:\n  - name: a\n    command: [/bin/true]\n    critical: true\n"
        "    readiness:\n      port: 9000\n      timeout_seconds: 5\n"
    )
    orchestrator = _orchestrator(config, tmp_path)
    with (
        patch(SRUN, return_value=_proc()),
        patch(HOST_IP, return_value="10.0.0.10"),
        patch(WAIT, return_value=True) as wait,
    ):
        orchestrator.start_services("after_frontend")
    wait.assert_called_once()
    assert wait.call_args.kwargs["host"] == "node0"
    assert wait.call_args.kwargs["timeout"] == 5
    assert wait.call_args.kwargs["log_file"] == tmp_path / "service_a.out"
    assert wait.call_args.args[0].port == 9000

    popen = _proc()
    registry = MagicMock()
    with (
        patch(SRUN, return_value=popen),
        patch(HOST_IP, return_value="10.0.0.10"),
        patch(WAIT, return_value=False),
        pytest.raises(RuntimeError, match="was not ready within 5s"),
    ):
        orchestrator.start_services("after_frontend", registry)
    popen.terminate.assert_called_once()
    # Registered before the readiness wait, so a signal during the wait still finds it.
    (registered,) = [call.args[0] for call in registry.add_process.call_args_list]
    assert registered.popen is popen
    # The monitor must not record the stage's own teardown as the failure.
    registry.set_critical.assert_called_once_with(registered.name, False)


WORKERS_PROBED = (
    "services:\n  - name: a\n    command: [/bin/true]\n    placement: {node: workers}\n"
    "    readiness:\n      port: 9000\n      timeout_seconds: 5\n"
)


def test_instances_launch_together_and_are_probed_concurrently(tmp_path: Path) -> None:
    config = _load(WORKERS_PROBED)
    events: list[str] = []
    # Passes only if all three probes are waiting at once; serial waits break it.
    barrier = threading.Barrier(3, timeout=5)

    def launch(**kwargs):
        events.append(f"launch {kwargs['nodelist'][0]}")
        return _proc()

    def ready(probe, **kwargs):
        events.append(f"wait {kwargs['host']}")
        barrier.wait()
        return True

    with patch(SRUN, side_effect=launch), patch(WAIT, side_effect=ready), patch(HOST_IP, return_value="10.0.0.1"):
        procs = _orchestrator(config, tmp_path).start_services("after_frontend")
    assert [proc.node for proc in procs] == ["node1", "node2", "node3"]
    assert events[:3] == ["launch node1", "launch node2", "launch node3"]
    assert sorted(events[3:]) == ["wait node1", "wait node2", "wait node3"]


def test_one_instance_failing_readiness_terminates_every_instance(tmp_path: Path) -> None:
    config = _load(WORKERS_PROBED)
    popens: list[MagicMock] = []

    def launch(**kwargs):
        popens.append(_proc())
        return popens[-1]

    registry = MagicMock()
    with (
        patch(SRUN, side_effect=launch),
        patch(WAIT, side_effect=lambda probe, **kwargs: kwargs["host"] != "node2"),
        patch(HOST_IP, return_value="10.0.0.1"),
        pytest.raises(RuntimeError, match=r"services\[a\] on node2 was not ready within 5s"),
    ):
        _orchestrator(config, tmp_path).start_services("after_frontend", registry)
    assert len(popens) == 3
    for popen in popens:
        popen.terminate.assert_called_once()
    assert [call.args[0].popen for call in registry.add_process.call_args_list] == popens


@pytest.mark.parametrize(
    ("terminal", "code"), [(False, FailureCode.INFRA_SERVICE_FAILED), (True, FailureCode.BENCHMARK_FAILED)]
)
def test_readiness_fails_fast_when_the_process_dies(tmp_path: Path, terminal: bool, code: FailureCode) -> None:
    config = _load(
        f"services:\n  - name: a\n    command: [/bin/true]\n    terminal: {str(terminal).lower()}\n"
        "    readiness:\n      port: 9000\n      timeout_seconds: 600\n"
    )
    dead = _proc()
    dead.poll.return_value = 127
    with (
        patch(SRUN, return_value=dead),
        patch(HOST_IP, return_value="10.0.0.10"),
        patch(WAIT, side_effect=ProcessDied("gone")),
        pytest.raises(SrtFailure, match="exited with code 127 .* before its readiness probe passed") as excinfo,
    ):
        _orchestrator(config, tmp_path).start_services("after_frontend")
    assert excinfo.value.code is code
    assert excinfo.value.cause == Cause(producer="service_a", return_code=127)


def test_service_processes_carry_their_failure_code(tmp_path: Path) -> None:
    config = _load(
        "services:\n"
        "  - name: train\n    command: [/bin/true]\n    terminal: true\n    critical: true\n"
        "  - name: sidecar\n    command: [/bin/true]\n    critical: true\n"
    )
    with patch(SRUN, side_effect=lambda **kwargs: _proc()), patch(HOST_IP, return_value="10.0.0.10"):
        procs = _orchestrator(config, tmp_path).start_services("after_frontend")
    assert {proc.name: proc.failure_code for proc in procs} == {
        "service_train": FailureCode.BENCHMARK_FAILED,
        "service_sidecar": FailureCode.INFRA_SERVICE_FAILED,
    }


def test_signal_during_readiness_wait_terminates_started(tmp_path: Path) -> None:
    # The SIGTERM handler raises SystemExit inside whatever the orchestrator is doing;
    # the stage must still tear down what it launched.
    config = _load("services:\n  - name: a\n    command: [/bin/true]\n    readiness:\n      port: 9000\n")
    popen = _proc()
    with (
        patch(SRUN, return_value=popen),
        patch(HOST_IP, return_value="10.0.0.10"),
        patch(WAIT, side_effect=SystemExit(1)),
        pytest.raises(SystemExit),
    ):
        _orchestrator(config, tmp_path).start_services("after_frontend")
    popen.terminate.assert_called_once()


def test_source_is_cloned_on_bare_host_and_built_in_container(tmp_path: Path) -> None:
    config = _load(
        """
services:
  - name: router
    command: [python3, -m, router]
    source:
      git: https://example.com/repo
      rev: refs/pull/1/head
      path: lib/router
    build_command: [bash, -lc, "pip install -e ."]
"""
    )
    with patch(SRUN, return_value=_proc()) as srun, patch(HOST_IP, return_value="10.0.0.10"):
        _orchestrator(config, tmp_path).start_services("after_frontend")

    clone, build, launch = srun.call_args_list
    assert clone.kwargs["container_image"] is None
    assert "git -c http.version=HTTP/1.1 clone" in clone.kwargs["command"][-1]
    assert "refs/pull/1/head" in clone.kwargs["command"][-1]
    assert build.kwargs["container_image"] == "/job.sqsh"
    assert build.kwargs["command"] == ["bash", "-lc", "pip install -e ."]
    # Build and launch run inside the container, where log_dir is mounted at /logs.
    assert "/logs/services/router/src/lib/router" in build.kwargs["bash_preamble"]
    assert str(tmp_path) not in build.kwargs["bash_preamble"]
    assert launch.kwargs["command"] == ["python3", "-m", "router"]
    assert "/logs/services/router/src/lib/router" in launch.kwargs["bash_preamble"]


def test_clone_and_build_failures_raise(tmp_path: Path) -> None:
    config = _load(
        """
services:
  - name: router
    command: [/bin/true]
    source:
      git: https://example.com/repo
      rev: abc123
    build_command: [/bin/false]
"""
    )
    orchestrator = _orchestrator(config, tmp_path)
    with patch(SRUN, return_value=_proc(1)), pytest.raises(RuntimeError, match="source clone failed"):
        orchestrator.start_services("after_frontend")
    with (
        patch(SRUN, side_effect=[_proc(0), _proc(2)]),
        pytest.raises(RuntimeError, match="build_command failed"),
    ):
        orchestrator.start_services("after_frontend")


def test_clone_and_build_steps_are_registered_and_bounded(tmp_path: Path) -> None:
    config = _load(
        """
services:
  - name: router
    command: [/bin/true]
    source:
      git: https://example.com/repo
      rev: abc123
    build_command: [make]
    build_timeout_seconds: 7
"""
    )
    registry = MagicMock()
    hung = _proc()
    hung.wait.side_effect = subprocess.TimeoutExpired(cmd="make", timeout=7)
    hung.poll.return_value = None
    with (
        patch(SRUN, side_effect=[_proc(0), hung]),
        patch("srtctl.cli.mixins.service_stage.terminate_and_reap") as reap,
        pytest.raises(RuntimeError, match="build_command timed out after 7s"),
    ):
        _orchestrator(config, tmp_path).start_services("after_frontend", registry)

    hung.wait.assert_called_once_with(timeout=7)
    reap.assert_called_once_with(hung)
    names = [call.args[0].name for call in registry.add_process.call_args_list]
    assert names == ["service_router.clone", "service_router.build"]
    assert all(not call.args[0].critical for call in registry.add_process.call_args_list)


MOONCAKE_ENGINE = """engine:
  type: sglang
  mooncake_kv_store:
    container: /mooncake-master.sqsh
"""

STORES = """
services:
  - name: otel-collector
    type: otel-collector
    enabled: false
  - name: store-prefill
    type: mooncake-store
    placement:
      node: prefill
    args: [--port, "8800", --label, "{role}-{node_id}"]
    env:
      MOONCAKE_PROTOCOL: rdma
      MOONCAKE_MASTER: ignored:9999
      MOONCAKE_EXTRA_CONFIG: '{"prefetch_timeout_base": 4}'
      MOONCAKE_GLOBAL_SEGMENT_SIZE: 100gb
    preamble: |
      ulimit -n 1048576
      echo starting-{role}-on-{node}
    cpus_per_task: 8
    cpu_bind: none
    srun_options:
      exclusive: ""
    readiness:
      port: 8800
      timeout_seconds: 90
  - name: store-decode
    type: mooncake-store
    placement:
      node: decode
    container: /mooncake-store.sqsh
    args: [--port, "8800"]
    env:
      MOONCAKE_GLOBAL_SEGMENT_SIZE: 400gb
    readiness:
      port: 8800
"""


def test_mooncake_stores_launch_once_per_role_node_with_master_env(tmp_path: Path) -> None:
    orchestrator = _orchestrator(_load(STORES, head=MOONCAKE_HEAD, engine=MOONCAKE_ENGINE), tmp_path)
    ips = {"node0": "10.0.0.10", "node1": "10.0.0.11", "node2": "10.0.0.12", "node3": "10.0.0.13"}
    with (
        patch(SRUN, side_effect=lambda **_: _proc()) as srun,
        patch(HOST_IP, side_effect=lambda node, _iface: ips[node]),
        patch(WAIT, return_value=True) as wait,
    ):
        procs = orchestrator.start_services("before_workers")

    # The implied Mooncake master on the infra node first, then 1 prefill node +
    # 2 decode nodes of stores; no store launches for the head.
    assert [p.node for p in procs] == ["node0", "node1", "node2", "node3"]
    assert [p.name for p in procs] == [
        "service_mooncake-master",
        "service_store-prefill",
        "service_store-decode_node2",
        "service_store-decode_node3",
    ]
    assert all(p.critical for p in procs)
    assert all(p.step_name == p.name for p in procs)
    # Master: three default ports gated in turn; stores: one declared probe each.
    assert wait.call_count == 3 + 3

    master = srun.call_args_list[0].kwargs
    assert master["container_image"] == "/mooncake-master.sqsh"
    assert master["command"][0] == "mooncake_master"
    assert master["step_name"] == "service_mooncake-master"

    prefill = srun.call_args_list[1].kwargs
    assert prefill["container_image"] == "/mooncake-master.sqsh"  # falls back to mooncake_kv_store.container
    assert prefill["command"] == [
        "python",
        "-m",
        "mooncake.mooncake_store_service",
        "--port",
        "8800",
        "--label",
        "prefill-0",
    ]
    env = prefill["env_to_set"]
    assert env["MOONCAKE_LOCAL_HOSTNAME"] == "10.0.0.11"
    assert env["MOONCAKE_GLOBAL_SEGMENT_SIZE"] == "100gb"
    assert env["MOONCAKE_EXTRA_CONFIG"] == '{"prefetch_timeout_base": 4}'
    assert env["MOONCAKE_MASTER"] == f"10.0.0.10:{MOONCAKE_MASTER_PORT}"  # srtctl always wins
    assert env["MOONCAKE_TE_META_DATA_SERVER"] == f"http://10.0.0.10:{MOONCAKE_HTTP_METADATA_PORT}/metadata"
    assert prefill["bash_preamble"] == "ulimit -n 1048576\necho starting-prefill-on-node1"
    assert prefill["cpus_per_task"] == 8
    assert prefill["cpu_bind"] == "none"
    assert prefill["srun_options"] == {"exclusive": ""}

    decode = srun.call_args_list[2].kwargs
    assert decode["container_image"] == "/mooncake-store.sqsh"
    assert decode["env_to_set"]["MOONCAKE_GLOBAL_SEGMENT_SIZE"] == "400gb"
    assert decode["env_to_set"]["MOONCAKE_LOCAL_HOSTNAME"] == "10.0.0.12"


def test_colocated_roles_with_same_port_rejected_before_launch(tmp_path: Path) -> None:
    orchestrator = _orchestrator(_load(STORES, head=MOONCAKE_HEAD, engine=MOONCAKE_ENGINE), tmp_path)
    orchestrator.__dict__["endpoints"] = [
        Endpoint(mode="prefill", index=0, nodes=("node1",)),
        Endpoint(mode="decode", index=0, nodes=("node1",)),
    ]
    with patch(SRUN) as srun, pytest.raises(ValueError, match="both listen on port 8800 on node node1"):
        orchestrator.start_services("before_workers")
    srun.assert_not_called()


def test_workers_placement_deduplicates_shared_nodes(tmp_path: Path) -> None:
    config = _load(
        "services:\n  - name: store\n    type: mooncake-store\n    placement:\n      node: workers\n"
        "    readiness:\n      port: 8800\n"
        "  - name: otel-collector\n    type: otel-collector\n    enabled: false\n",
        head=MOONCAKE_HEAD,
        engine=MOONCAKE_ENGINE,
    )
    orchestrator = _orchestrator(config, tmp_path)
    with (
        patch(SRUN, side_effect=lambda **_: _proc()) as srun,
        patch(HOST_IP, return_value="10.0.0.11"),
        patch(WAIT, return_value=True),
    ):
        procs = orchestrator.start_services("before_workers")
    # Implied Mooncake master on node0, then one store per worker node.
    assert srun.call_count == 4
    assert {p.node for p in procs} == {"node0", "node1", "node2", "node3"}


MASTERS_WHERE_THEY_RUN = """
services:
  - name: otel-collector
    type: otel-collector
    enabled: false
  - name: mooncake-master
    type: mooncake-master
    placement: {node: decode}         # one per decode node; each decode store uses its own
  - name: mc-head
    type: mooncake-master
    placement: {node: head}
    options: {rpc_port: 8710, metadata_port: 8711, metrics_port: 8712}
  - name: mc-external
    type: mooncake-master
    external: 10.9.9.9:9700
  - name: decode-store
    type: mooncake-store
    placement: {node: decode}
    options: {master: mooncake-master}
  - name: prefill-store
    type: mooncake-store
    placement: {node: prefill}
    options: {master: mc-head}
  - name: external-store
    type: mooncake-store
    placement: {node: prefill}
    args: [--port, "8081"]
    options: {master: mc-external}
"""


def test_stores_reach_their_master_where_it_runs(tmp_path: Path) -> None:
    """A master's placement, ports and external address are what its stores are pointed at."""
    orchestrator = _orchestrator(_load(MASTERS_WHERE_THEY_RUN, head=MOONCAKE_HEAD), tmp_path)
    ips = {"node0": "10.0.0.10", "node1": "10.0.0.11", "node2": "10.0.0.12", "node3": "10.0.0.13"}
    with (
        patch(SRUN, side_effect=lambda **_: _proc()) as srun,
        patch(HOST_IP, side_effect=lambda node, _iface: ips[node]),
        patch(WAIT, return_value=True) as wait,
    ):
        orchestrator.start_services("before_workers")

    launched = {call.kwargs["step_name"]: call.kwargs for call in srun.call_args_list}
    assert "service_mc-external" not in launched
    assert launched["service_mc-head"]["command"][1] == "--port=8710"
    # Each master gates on its own ports: two decode instances x 3, the head master's 3.
    assert sorted(call.args[0].port for call in wait.call_args_list)[-3:] == [8710, 8711, 8712]
    for node in ("node2", "node3"):
        env = launched[f"service_decode-store_{node}"]["env_to_set"]
        assert env["MOONCAKE_MASTER"] == f"{ips[node]}:8700"
        assert env["MOONCAKE_TE_META_DATA_SERVER"] == f"http://{ips[node]}:8701/metadata"
    env = launched["service_prefill-store"]["env_to_set"]
    assert env["MOONCAKE_MASTER"] == "10.0.0.10:8710"  # the head node, not the infra node's 8700
    assert env["MOONCAKE_TE_META_DATA_SERVER"] == "http://10.0.0.10:8711/metadata"
    env = launched["service_external-store"]["env_to_set"]
    assert env["MOONCAKE_MASTER"] == "10.9.9.9:9700"
    assert env["MOONCAKE_TE_META_DATA_SERVER"] == "http://10.9.9.9:8701/metadata"


def test_store_without_a_local_master_fails_before_launch(tmp_path: Path) -> None:
    config = _load(
        "services:\n  - name: mooncake-master\n    type: mooncake-master\n    placement: {node: decode}\n"
        "  - name: prefill-store\n    type: mooncake-store\n    placement: {node: prefill}\n",
        head=MOONCAKE_HEAD,
    )
    with (
        patch(SRUN) as srun,
        patch(HOST_IP, return_value="10.0.0.11"),
        pytest.raises(ValueError, match=r"services\[prefill-store\] on node node1 has no local instance of "),
    ):
        _orchestrator(config, tmp_path).start_services("infra")
    srun.assert_not_called()


def test_benchmark_service_port_follows_the_master_options(tmp_path: Path) -> None:
    orchestrator = _orchestrator(_load(MASTERS_WHERE_THEY_RUN, head=MOONCAKE_HEAD), tmp_path)
    with patch("srtctl.cli.mixins.benchmark_stage.get_hostname_ip", return_value="10.0.0.10"):
        env = orchestrator._get_service_env()
    assert env["SRT_SERVICE_MC_HEAD_PORT"] == "8710"
    assert env["SRT_SERVICE_MOONCAKE_MASTER_PORT"] == "8700"
    assert "SRT_SERVICE_MC_EXTERNAL_PORT" not in env


def test_service_config_direct_construction() -> None:
    svc = ServiceConfig(name="x", command=["true"], start="before_workers")
    assert svc.effective_start == "before_workers"
    with pytest.raises(ValidationError, match="must not contain empty arguments"):
        ServiceConfig(name="x", command=["python", ""])


@pytest.mark.parametrize("enabled", [False, True])
def test_dynamo_lifecycle_defaults_reach_frontend_and_workers(tmp_path, enabled):
    from types import SimpleNamespace

    from srtctl.frontends.dynamo import DynamoFrontend

    head = DISAGG_HEAD.replace("observability:\n", f"observability:\n  enabled: {str(enabled).lower()}\n")
    config = _load("", head=head)
    orchestrator = _orchestrator(config, tmp_path)
    runtime = orchestrator.runtime
    topology = SimpleNamespace(frontend_nodes=["node0"], frontend_port=8180)
    with patch("srtctl.frontends.dynamo.start_srun_process", return_value=_proc()) as launch:
        DynamoFrontend().start_frontends(topology, runtime, config, config.backend, [])
    envs = [launch.call_args.kwargs["env_to_set"]]
    for mode in ("prefill", "decode"):
        envs.append(orchestrator._worker_environment_defaults(SimpleNamespace(endpoint_mode=mode, sys_port=8081)))
    for env, component in zip(envs, ("frontend", "prefill", "decode"), strict=True):
        assert env["DYN_LIFECYCLE_TRACE_ENABLED"] == "1"
        assert env["OTEL_EXPORT_ENABLED"] == "1"
        assert env["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://10.0.0.10:4317"
        assert env["OTEL_SERVICE_NAME"] == f"dynamo-{component}"


def test_direct_stack_does_not_receive_lifecycle_defaults(tmp_path):
    from types import SimpleNamespace

    config = _load("frontend:\n  type: sglang-router\n")
    env = _orchestrator(config, tmp_path)._worker_environment_defaults(
        SimpleNamespace(endpoint_mode="decode", sys_port=8081)
    )
    assert not any("OTEL" in key or "LIFECYCLE" in key for key in env)
    assert "otel-collector" not in dict(_names(config))


def test_otel_collector_launch_writes_dsight_input_and_survives_worker_shutdown(tmp_path):
    config = _load("services:\n  - name: otel-collector\n    type: otel-collector\n    options:\n      port: 14317\n")
    with (
        patch("srtctl.services.otel.resolve_host_binary", return_value=Path("/srt/configs/otelcol-contrib")),
        patch(SRUN, return_value=_proc()) as launch,
        patch(HOST_IP, return_value="10.0.0.10"),
        patch(WAIT, return_value=True) as wait,
    ):
        (proc,) = _orchestrator(config, tmp_path).start_services("before_workers")
    assert proc.critical and proc.shutdown_tier == 1
    assert launch.call_args.kwargs["container_image"] is None
    assert launch.call_args.kwargs["command"] == [
        "/srt/configs/otelcol-contrib",
        "--config",
        str(tmp_path / "otel-collector.yaml"),
    ]
    assert wait.call_args.args[0].port == 14317
    collector = yaml.safe_load((tmp_path / "otel-collector.yaml").read_text())
    assert collector["exporters"]["file/traces"]["path"] == str(tmp_path / "otel/traces.jsonl")
    assert collector["exporters"]["file/traces"]["flush_interval"] == "1s"
    assert collector["receivers"]["otlp"]["protocols"]["grpc"]["endpoint"] == "0.0.0.0:14317"
    from srtctl.services.otel import lifecycle_otel_env

    assert lifecycle_otel_env(config.services, "10.0.0.10", "decode")["OTEL_EXPORTER_OTLP_ENDPOINT"].endswith(":14317")


def test_otel_collector_missing_binary_fails_with_setup_hint(tmp_path):
    with patch("srtctl.services.otel.resolve_host_binary", return_value=None):
        with pytest.raises(SrtFailure, match="make setup ARCH") as raised:
            _orchestrator(_load(""), tmp_path).start_services("before_workers")
    assert raised.value.code is FailureCode.INFRA_SERVICE_FAILED


def test_explicit_otel_service_opt_out_removes_default_environment():
    from srtctl.services.otel import lifecycle_otel_env

    config = _load("services:\n  - name: otel-collector\n    type: otel-collector\n    enabled: false\n")
    assert "otel-collector" not in dict(_names(config))
    assert lifecycle_otel_env(config.services, "10.0.0.10", "frontend") == {}


# --- implicit services ------------------------------------------------------------


def _from_yaml(tmp_path: Path, text: str) -> SrtConfig:
    """Through the real loader (normalizers included), unlike ``_load``."""
    path = tmp_path / "recipe.yaml"
    path.write_text(text)
    return SrtConfig.from_yaml(path)


def _names(config: SrtConfig) -> list[tuple[str, bool]]:
    return [(entry.service.name, entry.implicit) for entry in effective_services(config)]


def test_dynamo_frontend_implies_etcd_and_nats_on_the_infra_node(tmp_path: Path) -> None:
    config = _load("")  # frontend defaults to dynamo; request plane defaults to tcp
    assert _names(config) == [("etcd", True), ("otel-collector", True)]
    assert uses_discovery_plane(config)
    # NATS is implied only when a plane rides on it.
    for extra in ("dynamo:\n  request_plane: nats\n", "dynamo:\n  event_plane: nats\n"):
        with_nats = _load(extra)
        assert _names(with_nats) == [("etcd", True), ("otel-collector", True), ("nats", True)]
        reasons = {e.service.name: e.reason for e in effective_services(with_nats)}
        assert reasons["nats"].startswith("dynamo.")

    # With a NATS request plane both discovery services launch on the infra node.
    config = _load("dynamo:\n  request_plane: nats\n")
    orchestrator = _orchestrator(config, tmp_path)
    with (
        patch(SRUN, return_value=_proc()) as srun,
        patch(HOST_IP, return_value="10.0.0.10"),
        patch(WAIT, return_value=True) as wait,
    ):
        procs = orchestrator.start_services("infra")

    assert [p.name for p in procs] == ["service_etcd", "service_nats"]
    assert [p.node for p in procs] == ["node0", "node0"]
    assert all(p.critical for p in procs)
    assert [p.step_name for p in procs] == ["service_etcd", "service_nats"]
    etcd, nats = (call.kwargs for call in srun.call_args_list)
    assert etcd["command"] == [
        "/configs/etcd",
        "--data-dir",
        "/tmp/etcd",
        "--listen-client-urls",
        "http://0.0.0.0:2379",
        "--advertise-client-urls",
        "http://10.0.0.10:2379",
    ]
    assert etcd["bash_preamble"] == "rm -rf /tmp/etcd && mkdir -p /tmp/etcd"
    assert etcd["container_image"] == "/job.sqsh"
    assert "ETCD_ENDPOINTS" not in etcd["env_to_set"]  # the plane does not point at itself
    assert nats["command"] == ["/configs/nats-server", "-js", "-sd", "/tmp/nats"]
    # One tcp probe per kind default port, against the node the service runs on.
    assert [call.args[0].port for call in wait.call_args_list] == [2379, 4222]
    assert all(call.kwargs["host"] == "node0" for call in wait.call_args_list)
    assert all(call.kwargs["timeout"] == 300 for call in wait.call_args_list)


def test_static_frontend_implies_no_discovery_plane(tmp_path: Path) -> None:
    config = _load("frontend:\n  type: sglang-router\n")
    assert _names(config) == []
    assert not uses_discovery_plane(config)
    with patch(SRUN) as srun:
        assert _orchestrator(config, tmp_path).start_services("infra") == []
    srun.assert_not_called()


def test_declared_etcd_takes_over_and_external_is_not_launched(tmp_path: Path) -> None:
    config = _load("services:\n  - name: etcd\n    type: etcd\n    external: http://etcd.shared:2379\n")
    assert _names(config) == [("etcd", False), ("otel-collector", True)]
    orchestrator = _orchestrator(config, tmp_path)
    with (
        patch(SRUN, return_value=_proc()) as srun,
        patch(HOST_IP, return_value="10.0.0.10"),
        patch(WAIT, return_value=True),
    ):
        procs = orchestrator.start_services("infra")
    assert procs == []  # external etcd, and no NATS on the default tcp plane
    assert srun.call_count == 0
    assert discovery_env(config, orchestrator.runtime) == {"ETCD_ENDPOINTS": "http://etcd.shared:2379"}


def test_enabled_false_drops_an_implicit_service() -> None:
    config = _load("services:\n  - name: nats\n    type: nats\n    enabled: false\n")
    assert _names(config) == [("etcd", True), ("otel-collector", True)]


def test_nats_max_payload_renders_a_config_file(tmp_path: Path) -> None:
    config = _load("services:\n  - name: nats\n    type: nats\n    options:\n      max_payload_mb: 24\n")
    orchestrator = _orchestrator(config, tmp_path)
    with (
        patch(SRUN, return_value=_proc()) as srun,
        patch(HOST_IP, return_value="10.0.0.10"),
        patch(WAIT, return_value=True),
    ):
        orchestrator.start_services("infra")
    nats = srun.call_args_list[1].kwargs
    assert nats["command"] == ["/configs/nats-server", "-c", "/tmp/nats.conf"]
    assert f"max_payload: {24 * 1024 * 1024}" in nats["bash_preamble"]
    assert "> /tmp/nats.conf" in nats["bash_preamble"]


def test_declared_infra_services_drive_placement_and_payload(tmp_path: Path) -> None:
    config = _from_yaml(
        tmp_path,
        DISAGG_RECIPE
        + "services:\n  - name: etcd\n    type: etcd\n    placement:\n      node: dedicated\n"
        + "  - name: nats\n    type: nats\n    placement:\n      node: dedicated\n    options:\n"
        + "      max_payload_mb: 24\n",
    )
    assert config.infra_dedicated_node is True
    assert config.nats_max_payload_mb == 24
    assert [entry.service.effective_placement for entry in effective_services(config)] == [
        "dedicated",
        "head",
        "dedicated",
    ]


def test_declared_etcd_dedicated_must_agree_with_nats(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="dedicated"):
        _from_yaml(
            tmp_path,
            DISAGG_RECIPE
            + "services:\n  - name: etcd\n    type: etcd\n    placement:\n      node: dedicated\n"
            + "  - name: nats\n    type: nats\n    placement:\n      node: infra\n",
        )


def test_declared_mooncake_master_maps_onto_the_backend(tmp_path: Path) -> None:
    config = _from_yaml(
        tmp_path,
        """
schema: 2
name: services-test
model:
  path: /model
  container: /job.sqsh
  precision: bf16
resources:
  gpu_type: b200
  gpus_per_node: 8
engine: sglang
roles:
  prefill:
    nodes: 1
    workers: 1
    gpus: 8
    args:
      disaggregation-transfer-backend: mooncake
  decode:
    nodes: 2
    workers: 2
    gpus: 8
    args:
      disaggregation-transfer-backend: mooncake
benchmark:
  type: manual
observability:
  tachometer:
    enabled: false
services:
  - name: mooncake-master
    type: mooncake-master
    container: /mm.sqsh
    args: [--nof_eviction_high_watermark_ratio=0.9]
""",
    )
    assert config.backend.mooncake_kv_store is not None
    assert config.backend.mooncake_kv_store.container == "/mm.sqsh"
    assert list(config.backend.mooncake_kv_store.master_extra_args) == ["--nof_eviction_high_watermark_ratio=0.9"]
    assert ("mooncake-master", False) in _names(config)


HOST_BINARY = "srtctl.services.exporters.resolve_host_binary"


def test_tachometer_exporters_are_implied_on_every_worker_node(tmp_path: Path, caplog) -> None:
    config = _load("frontend:\n  type: sglang-router\n", head=TACHOMETER_HEAD)
    assert _names(config) == [("dcgm-exporter", True), ("node-exporter", True), ("process-exporter", True)]
    orchestrator = _orchestrator(config, tmp_path)
    with (
        patch(SRUN, return_value=_proc()) as srun,
        patch(HOST_IP, return_value="10.0.0.11"),
        patch(HOST_BINARY, return_value=None),  # a checkout whose make setup predates the process exporter
        caplog.at_level("WARNING", logger="srtctl.cli.mixins.service_stage"),
    ):
        procs = orchestrator.start_services("after_frontend")

    # The process exporter is skipped with a pointer to make setup; the rest runs as before.
    assert any("configs/process-exporter" in record.getMessage() for record in caplog.records)

    assert [p.name for p in procs] == [
        "service_dcgm-exporter_node1",
        "service_dcgm-exporter_node2",
        "service_dcgm-exporter_node3",
        "service_node-exporter_node1",
        "service_node-exporter_node2",
        "service_node-exporter_node3",
    ]
    # A dead exporter costs its metrics, never the run.
    assert not any(p.critical for p in procs)
    dcgm = srun.call_args_list[0].kwargs
    assert dcgm["container_image"] == "nvcr.io#nvidia/k8s/dcgm-exporter:3.3.9-3.6.1-ubuntu22.04"
    assert dcgm["command"] == ["dcgm-exporter", "--collect-interval=1000", "--address", ":9401"]
    # Distroless image: no bash wrapper, env rides on srun --export instead.
    assert dcgm["use_bash_wrapper"] is False
    assert dcgm["bash_preamble"] is None
    assert dcgm["env_to_set"] is None
    assert "ETCD_ENDPOINTS" in dcgm["srun_export_env"]
    node = srun.call_args_list[3].kwargs
    assert node["container_image"] == "quay.io#prometheus/node-exporter:v1.8.2"
    assert node["command"][:2] == ["/bin/node_exporter", "--web.listen-address=:9101"]


def test_declared_exporter_overrides_the_container(tmp_path: Path) -> None:
    config = _load(
        "frontend:\n  type: sglang-router\nservices:\n  - name: dcgm-exporter\n    type: dcgm-exporter\n"
        "    container: /mirror/dcgm.sqsh\n  - name: node-exporter\n    type: node-exporter\n    enabled: false\n",
        head=TACHOMETER_HEAD,
    )
    assert _names(config) == [("dcgm-exporter", False), ("process-exporter", True)]
    with (
        patch(SRUN, return_value=_proc()) as srun,
        patch(HOST_IP, return_value="10.0.0.11"),
        patch(HOST_BINARY, return_value=None),
    ):
        _orchestrator(config, tmp_path).start_services("after_frontend")
    assert srun.call_count == 3
    assert srun.call_args.kwargs["container_image"] == "/mirror/dcgm.sqsh"


def test_power_telemetry_owns_the_dcgm_exporter() -> None:
    config = _load(
        "frontend:\n  type: sglang-router\nbenchmark:\n  type: sa-bench\n  concurrencies: [4]\ntelemetry:\n  enabled: true\n"
        "  dcgm_exporter:\n    container_image: dcgm-exporter\n    port: 9401\n",
        head=TACHOMETER_HEAD.replace("benchmark:\n  type: manual\n", ""),
    )
    assert _names(config) == [("node-exporter", True), ("process-exporter", True)]


def test_process_exporter_runs_host_native_on_every_allocated_node(tmp_path: Path) -> None:
    """No container, no mounts: the static binary from make setup reads host /proc and the
    group file at its host path. Every node, since the frontend's node hosts no backend rank."""
    config = _load(
        "frontend:\n  type: sglang-router\nservices:\n  - name: dcgm-exporter\n    type: dcgm-exporter\n    enabled: false\n"
        "  - name: node-exporter\n    type: node-exporter\n    enabled: false\n",
        head=TACHOMETER_HEAD,
    )
    assert _names(config) == [("process-exporter", True)]
    orchestrator = _orchestrator(config, tmp_path)
    with (
        patch(SRUN, return_value=_proc()) as srun,
        patch(HOST_IP, return_value="10.0.0.11"),
        patch(HOST_BINARY, return_value=Path("/srt/configs/process-exporter")),
    ):
        procs = orchestrator.start_services("after_frontend")

    # placement `all`: head/infra/bench (node0) once, then the workers.
    assert [p.node for p in procs] == ["node0", "node1", "node2", "node3"]
    assert [p.name for p in procs][:2] == ["service_process-exporter_node0", "service_process-exporter_node1"]
    assert not any(p.critical for p in procs)
    launch = srun.call_args_list[0].kwargs
    assert launch["container_image"] is None
    assert launch["container_mounts"] is None
    assert launch["use_bash_wrapper"] is False
    assert launch["command"][:3] == [
        "/srt/configs/process-exporter",
        "-config.path",
        str(tmp_path / "process-exporter.yml"),
    ]
    assert "-web.listen-address=:9256" in launch["command"]
    assert "-threads=true" in launch["command"]
    # The group file is written once, before the first launch.
    assert "dynamo\\.frontend" in (tmp_path / "process-exporter.yml").read_text()


def test_process_exporter_with_a_declared_container_launches_in_it(tmp_path: Path) -> None:
    config = _load(
        "frontend:\n  type: sglang-router\nservices:\n  - name: process-exporter\n    type: process-exporter\n"
        "    container: pe-with-shell:latest\n    placement:\n      node: head\n",
        head=TACHOMETER_HEAD,
    )
    orchestrator = _orchestrator(config, tmp_path)
    with (
        patch(SRUN, return_value=_proc()) as srun,
        patch(HOST_IP, return_value="10.0.0.10"),
        patch(HOST_BINARY, side_effect=AssertionError("not consulted")),
    ):
        procs = orchestrator.start_services("after_frontend")
    launch = [call.kwargs for call in srun.call_args_list if "process-exporter" in call.kwargs["command"][0]][0]
    assert launch["container_image"] == "pe-with-shell:latest"
    assert launch["container_mounts"] == {}
    assert launch["command"][:3] == ["/bin/process-exporter", "-config.path", "/logs/process-exporter.yml"]
    assert "service_process-exporter" in [p.name for p in procs]


def test_resolve_host_binary(tmp_path: Path, monkeypatch) -> None:
    """Absolute paths verbatim; relative ones against SRTCTL_SOURCE_DIR (the checkout root the
    sbatch script exports); missing or non-executable -> None."""
    from srtctl.services import exporters

    monkeypatch.setenv("SRTCTL_SOURCE_DIR", str(tmp_path))
    # Keep the checkout fallback inside the fixture too: developer machines may
    # already have installed configs/process-exporter via make setup.
    monkeypatch.setattr(exporters, "__file__", str(tmp_path / "src/srtctl/services/exporters.py"))

    assert exporters.resolve_host_binary("configs/process-exporter") is None
    configs = tmp_path / "configs"
    configs.mkdir()
    binary = configs / "process-exporter"
    binary.write_text("#!/bin/sh\n")
    assert exporters.resolve_host_binary("configs/process-exporter") is None  # not executable yet
    binary.chmod(0o755)
    assert exporters.resolve_host_binary("configs/process-exporter") == binary
    assert exporters.resolve_host_binary(str(binary)) == binary
    assert exporters.resolve_host_binary("/nonexistent/process-exporter") is None


def _lmcache_entries(config: SrtConfig) -> list[tuple[str, bool, str, str]]:
    return [
        (entry.service.name, entry.implicit, entry.service.effective_placement, entry.reason)
        for entry in effective_services(config)
        if entry.service.type == "lmcache-server"
    ]


def test_lmcache_mp_connector_implies_lmcache_server_on_the_roles_that_use_it() -> None:
    every_role = _load("", engine="engine:\n  type: vllm\n  connector: lmcache-mp\n")
    assert _lmcache_entries(every_role) == [
        ("lmcache-server", True, "workers", "prefill connector lmcache-mp, decode connector lmcache-mp")
    ]

    # A role override goes through the same resolver: only prefill nodes get a server.
    prefill_only = _load(
        "",
        head=DISAGG_HEAD.replace(
            "    gpus: 8\n  decode:", "    gpus: 8\n    args:\n      connector: lmcache-mp\n  decode:"
        ),
        engine="engine:\n  type: vllm\n  connector: nixl\n",
    )
    assert _lmcache_entries(prefill_only) == [("lmcache-server", True, "prefill", "prefill connector lmcache-mp")]

    assert _lmcache_entries(_load("", engine="engine:\n  type: vllm\n  connector: nixl\n")) == []


def test_declared_lmcache_server_replaces_the_implied_one_under_any_name() -> None:
    engine = "engine:\n  type: vllm\n  connector: lmcache-mp\n"
    declared = _load(
        "services:\n  - name: cache\n    type: lmcache-server\n    placement:\n      node: decode\n", engine=engine
    )
    assert _lmcache_entries(declared) == [("cache", False, "decode", "")]
    disabled = _load(
        "services:\n  - name: lmcache-server\n    type: lmcache-server\n    enabled: false\n", engine=engine
    )
    assert _lmcache_entries(disabled) == []


def test_host_native_service_rejects_container() -> None:
    with pytest.raises(ValidationError, match="host_native: true cannot be combined with container"):
        _load(
            """
frontend:
  type: sglang-router
services:
  - name: sandbox-service
    command: [/usr/bin/sandbox-service]
    host_native: true
    container: ubuntu:24.04
"""
        )


def test_host_native_service_build_and_launch_run_without_container_and_propagate_env(tmp_path: Path) -> None:
    config = _load(
        """
frontend:
  type: sglang-router
services:
  - name: sandbox-service
    command: [./bin/sandbox-service, --upstream, "http://{frontend_ip}:{frontend_port}"]
    host_native: true
    cpus_per_task: 8
    cpu_bind: none
    srun_options:
      exclusive: ""
    source:
      git: https://example.com/sandbox.git
      rev: 2ecbdfdf192c69c02c6d21e931d20d3b4a0bb64a
    build_command: [bash, -lc, "make build NODE={node} FRONTEND={frontend_ip}:{frontend_port}"]
    env:
      CARGO_HOME: /scratch/.cargo
      UPSTREAM_URL: "http://{frontend_ip}:{frontend_port}"
"""
    )
    orchestrator = _orchestrator(config, tmp_path)
    with patch(SRUN, return_value=_proc()) as srun, patch(HOST_IP, return_value="10.0.0.10"):
        orchestrator.start_services("after_frontend")

    assert len(srun.call_args_list) == 3  # clone, build, launch
    _, build_call, launch_call = [call.kwargs for call in srun.call_args_list]

    host_src = str(tmp_path / "services" / "sandbox-service" / "src")
    # Build runs host-native with service env, srun_options, cpu settings, and host work_dir.
    assert build_call["container_image"] is None
    assert build_call["container_mounts"] is None
    assert host_src in build_call["bash_preamble"]
    assert "/logs/services/" not in build_call["bash_preamble"]
    assert build_call["env_to_set"]["CARGO_HOME"] == "/scratch/.cargo"
    assert build_call["env_to_set"]["UPSTREAM_URL"] == "http://10.0.0.10:8000"
    assert build_call["cpus_per_task"] == 8
    assert build_call["cpu_bind"] == "none"
    assert build_call["srun_options"]["exclusive"] == ""
    assert "NODE=node0" in build_call["command"][-1]
    assert "FRONTEND=10.0.0.10:8000" in build_call["command"][-1]

    # Launch also runs host-native, cds into host_src, and expands frontend placeholders.
    assert launch_call["container_image"] is None
    assert launch_call["container_mounts"] is None
    assert host_src in launch_call["bash_preamble"]
    assert launch_call["command"] == ["./bin/sandbox-service", "--upstream", "http://10.0.0.10:8000"]


def test_frontend_placeholders_resolve_non_head_frontend_and_omit_for_frontend_none(tmp_path: Path) -> None:
    config = _load(
        """
frontend:
  type: sglang-router
  enable_multiple_frontends: false
  placement:
    node: first_decode
services:
  - name: gateway
    command: [gateway, --upstream, "http://{frontend_ip}:{frontend_port}", --fe-node, "{frontend_node}"]
    env:
      LLM_API_BASE: "http://{frontend_ip}:{frontend_port}"
"""
    )
    orchestrator = _orchestrator(config, tmp_path)
    ip_map = {"node0": "10.0.0.10", "node2": "10.0.0.12"}
    with (
        patch(SRUN, return_value=_proc()) as srun,
        patch(HOST_IP, side_effect=lambda n, _iface=None: ip_map[n]),
        patch("srtctl.cli.mixins.benchmark_stage.get_hostname_ip", side_effect=lambda n, _iface=None: ip_map[n]),
    ):
        orchestrator.start_services("after_frontend")

    launch = srun.call_args.kwargs
    assert launch["command"] == ["gateway", "--upstream", "http://10.0.0.12:8000", "--fe-node", "node2"]
    assert launch["env_to_set"]["LLM_API_BASE"] == "http://10.0.0.12:8000"

    # enable_multiple_frontends: true resolves to the nginx node (head node0).
    multi_fe = _load(
        """
frontend:
  type: sglang-router
  enable_multiple_frontends: true
  placement:
    node: first_decode
services:
  - name: gateway
    command: [gateway, --upstream, "http://{frontend_ip}:{frontend_port}", --fe-node, "{frontend_node}"]
"""
    )
    multi_orch = _orchestrator(multi_fe, tmp_path)
    with (
        patch(SRUN, return_value=_proc()) as srun,
        patch(HOST_IP, side_effect=lambda n, _iface=None: ip_map[n]),
        patch("srtctl.cli.mixins.benchmark_stage.get_hostname_ip", side_effect=lambda n, _iface=None: ip_map[n]),
    ):
        multi_orch.start_services("after_frontend")
    assert srun.call_args.kwargs["command"] == ["gateway", "--upstream", "http://10.0.0.10:8000", "--fe-node", "node0"]

    # Direct frontend (frontend.type: sglang) resolves to the aggregate worker node (node1).
    direct_cfg = SrtConfig.Schema().load(
        yaml.safe_load(
            """
schema: 2
name: direct-fe-placeholders
model:
  path: /model
  container: /job.sqsh
  precision: bf16
resources:
  gpu_type: b200
  gpus_per_node: 8
frontend:
  type: sglang
  enable_multiple_frontends: false
engine: sglang
roles:
  agg:
    nodes: 1
    workers: 1
    gpus: 8
services:
  - name: gateway
    command: [gateway, --upstream, "http://{frontend_ip}:{frontend_port}", --fe-node, "{frontend_node}"]
observability:
  tachometer:
    enabled: false
"""
        )
    )
    direct_rt = RuntimeContext(
        job_id="12345",
        run_name="direct",
        nodes=Nodes(head="node0", bench="node0", infra="node0", worker=("node1",)),
        head_node_ip="10.0.0.10",
        infra_node_ip="10.0.0.10",
        log_dir=tmp_path,
        model_path=Path("/model"),
        container_image=Path("/job.sqsh"),
        gpus_per_node=8,
        network_interface="eth0",
        container_mounts={},
        environment={},
    )
    direct_orch = SweepOrchestrator(direct_cfg, direct_rt)
    direct_ips = {"node0": "10.0.0.10", "node1": "10.0.0.11"}
    with (
        patch(SRUN, return_value=_proc()) as srun,
        patch(HOST_IP, side_effect=lambda n, _iface=None: direct_ips[n]),
        patch("srtctl.cli.mixins.benchmark_stage.get_hostname_ip", side_effect=lambda n, _iface=None: direct_ips[n]),
    ):
        direct_orch.start_services("after_frontend")
    assert srun.call_args.kwargs["command"] == ["gateway", "--upstream", "http://10.0.0.11:8000", "--fe-node", "node1"]

    # Services-only job (frontend.type: none) leaves unknown frontend placeholders untouched.
    services_only = SrtConfig.Schema().load(
        yaml.safe_load(
            """
schema: 2
name: services-only-placeholders
model:
  path: /model
  container: /job.sqsh
  precision: bf16
resources:
  gpu_type: b200
  gpus_per_node: 8
frontend:
  type: none
engine: sglang
services:
  - name: worker
    nodes: 1
    command: [echo, "{frontend_ip}"]
observability:
  tachometer:
    enabled: false
"""
        )
    )
    rt = RuntimeContext(
        job_id="12345",
        run_name="so",
        nodes=Nodes(head="node0", bench="node0", infra="node0", worker=(), pools={"worker": ("node0",)}),
        head_node_ip="10.0.0.10",
        infra_node_ip="10.0.0.10",
        log_dir=tmp_path,
        model_path=Path("/model"),
        container_image=Path("/job.sqsh"),
        gpus_per_node=8,
        network_interface="eth0",
        container_mounts={},
        environment={},
    )
    orch = SweepOrchestrator(services_only, rt)
    with patch(SRUN, return_value=_proc()) as srun, patch(HOST_IP, return_value="10.0.0.10"):
        orch.start_services("after_frontend")
    assert srun.call_args.kwargs["command"] == ["echo", "{frontend_ip}"]


def test_benchmark_target_service_validation() -> None:
    base = DISAGG_HEAD.replace("benchmark:\n  type: manual\n", "")
    # Unknown service rejected
    with pytest.raises(ValidationError, match="benchmark.target_service 'missing' names no launched service"):
        _load(
            """
frontend:
  type: sglang-router
benchmark:
  type: custom
  command: echo hi
  target_service: missing
""",
            head=base,
        )
    # target_port without target_service rejected
    with pytest.raises(ValidationError, match="benchmark.target_port requires benchmark.target_service"):
        _load(
            """
frontend:
  type: sglang-router
benchmark:
  type: custom
  command: echo hi
  target_port: 18400
""",
            head=base,
        )
    # target_service with manual rejected
    with pytest.raises(
        ValidationError, match="benchmark.target_service is only valid when benchmark.type is not 'manual'"
    ):
        _load(
            """
frontend:
  type: sglang-router
services:
  - name: gateway
    command: [gateway]
    readiness:
      port: 18400
benchmark:
  type: manual
  target_service: gateway
""",
            head=base,
        )
    # target_service without readiness port requires target_port
    with pytest.raises(ValidationError, match="has no tcp/http readiness port.*set benchmark.target_port"):
        _load(
            """
frontend:
  type: sglang-router
services:
  - name: gateway
    command: [gateway]
benchmark:
  type: custom
  command: echo hi
  target_service: gateway
""",
            head=base,
        )
    # target_service naming an enabled: false service is rejected
    with pytest.raises(ValidationError, match="benchmark.target_service 'gateway' names no launched service"):
        _load(
            """
frontend:
  type: sglang-router
services:
  - name: gateway
    command: [gateway]
    enabled: false
    readiness:
      port: 18400
benchmark:
  type: custom
  command: echo hi
  target_service: gateway
""",
            head=base,
        )
    # target_service naming a placement.per: worker service is rejected
    with pytest.raises(ValidationError, match="uses placement.per: worker and has no single node endpoint"):
        _load(
            """
frontend:
  type: sglang-router
services:
  - name: sidecar
    command: [sidecar]
    placement:
      node: decode
      per: worker
benchmark:
  type: custom
  command: echo hi
  target_service: sidecar
  target_port: 18400
""",
            head=base,
        )
    # host_native: true on typed kinds is rejected
    for kind_yaml in (
        "  - name: etcd\n    type: etcd\n    host_native: true\n",
        "  - name: dcgm-exporter\n    type: dcgm-exporter\n    host_native: true\n",
        "  - name: cluster\n    type: ray\n    nodes: 1\n    host_native: true\n",
    ):
        with pytest.raises(ValidationError, match="host_native is only supported for generic services"):
            _load(f"frontend:\n  type: dynamo\nservices:\n{kind_yaml}")


def test_host_native_failing_build_command_raises_with_build_log(tmp_path: Path) -> None:
    config = _load(
        """
frontend:
  type: sglang-router
services:
  - name: sandbox-service
    command: [./bin/sandbox-service]
    host_native: true
    source:
      git: https://example.com/sandbox.git
      rev: 2ecbdfdf192c69c02c6d21e931d20d3b4a0bb64a
    build_command: [bash, -c, "exit 2"]
"""
    )
    orchestrator = _orchestrator(config, tmp_path)
    procs = [_proc(0), _proc(2)]
    with (
        patch(SRUN, side_effect=procs) as srun,
        patch(HOST_IP, return_value="10.0.0.10"),
        pytest.raises(RuntimeError, match=r"services\[sandbox-service\] build_command failed \(exit 2\).*build\.out"),
    ):
        orchestrator.start_services("after_frontend")
    assert len(srun.call_args_list) == 2
    assert srun.call_args_list[1].kwargs["container_image"] is None


def test_benchmark_target_port_override_pool_placement_frontend_none_and_post_eval(tmp_path: Path) -> None:
    from srtctl.mock import MockOptions, run_mock_sweep

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    container = tmp_path / "job.sqsh"
    container.write_text("")

    # 1. target_service placed off head (dedicated pool) + explicit target_port override
    off_head_recipe = tmp_path / "off-head.yaml"
    off_head_recipe.write_text(
        f"""
schema: 2
name: off-head-target
model:
  path: {model_dir}
  container: {container}
  precision: bf16
resources:
  gpu_type: h100
  gpus_per_node: 8
frontend:
  type: sglang-router
  enable_multiple_frontends: false
engine: sglang
roles:
  agg:
    nodes: 1
    workers: 1
    gpus: 1
observability:
  tachometer:
    enabled: false
services:
  - name: gateway
    type: generic
    nodes: 1
    command: [gateway, --upstream, "http://{{frontend_ip}}:{{frontend_port}}"]
    readiness:
      log:
        pattern: "listening"
benchmark:
  type: sa-bench
  target_service: gateway
  target_port: 19400
  isl: 128
  osl: 128
  concurrencies: "4"
"""
    )
    calls: list[dict] = []
    rc = run_mock_sweep(
        config_path=off_head_recipe,
        output_dir=tmp_path / "out-off-head",
        job_id="1003",
        options=MockOptions(
            nodelist=("node-01", "node-02"),
            hostname_ips={"node-01": "10.0.0.1", "node-02": "10.0.0.2"},
            child_duration_s=0.05,
            phase_pause_s=0.0,
            on_srun=calls.append,
        ),
    )
    assert rc == 0
    gw = next(s for s in calls if s.get("step_name") == "service_gateway")
    assert gw["nodelist"] == ["node-02"]
    assert gw["command"] == ["gateway", "--upstream", "http://10.0.0.1:8000"]
    bench = next(s for s in calls if s.get("step_name") == "benchmark")
    assert bench["env_to_set"]["SRT_FRONTEND_HOST"] == "10.0.0.2"
    assert bench["env_to_set"]["SRT_FRONTEND_PORT"] == "19400"
    assert "http://10.0.0.2:19400" in bench["command"]

    # 2. frontend.type: none + benchmark.target_service end-to-end
    services_only_recipe = tmp_path / "services-only-target.yaml"
    services_only_recipe.write_text(
        f"""
schema: 2
name: services-only-target
model:
  path: {model_dir}
  container: {container}
  precision: bf16
resources:
  gpu_type: h100
  gpus_per_node: 8
frontend:
  type: none
engine: sglang
observability:
  tachometer:
    enabled: false
services:
  - name: gateway
    type: generic
    nodes: 1
    command: [gateway]
    readiness:
      http:
        port: 18400
        path: /healthz
benchmark:
  type: custom
  target_service: gateway
  command: "echo $SRT_FRONTEND_HOST:$SRT_FRONTEND_PORT"
"""
    )
    so_calls: list[dict] = []
    so_rc = run_mock_sweep(
        config_path=services_only_recipe,
        output_dir=tmp_path / "out-so",
        job_id="1004",
        options=MockOptions(
            nodelist=("node-01",),
            hostname_ips={"node-01": "10.0.0.5"},
            child_duration_s=0.05,
            phase_pause_s=0.0,
            on_srun=so_calls.append,
        ),
    )
    assert so_rc == 0
    so_bench = next(s for s in so_calls if s.get("step_name") == "benchmark")
    assert so_bench["env_to_set"]["SRT_FRONTEND_HOST"] == "10.0.0.5"
    assert so_bench["env_to_set"]["SRT_FRONTEND_PORT"] == "18400"
    assert so_bench["env_to_set"]["SRT_SERVICE_GATEWAY_PORT"] == "18400"

    # 3. _run_post_eval routes {endpoint}, lm-eval, and wait_for_port through benchmark.target_service
    eval_cfg = SrtConfig.Schema().load(
        yaml.safe_load(
            off_head_recipe.read_text() + "\npost_eval:\n  command: [python3, eval.py, --endpoint, '{endpoint}']\n"
        )
    )
    eval_rt = RuntimeContext(
        job_id="1005",
        run_name="eval-target",
        nodes=Nodes(
            head="node-01", bench="node-01", infra="node-01", worker=("node-01",), pools={"gateway": ("node-02",)}
        ),
        head_node_ip="10.0.0.1",
        infra_node_ip="10.0.0.1",
        log_dir=tmp_path / "eval-logs",
        model_path=model_dir,
        container_image=container,
        gpus_per_node=8,
        network_interface="eth0",
        container_mounts={},
        environment={},
    )
    (tmp_path / "eval-logs").mkdir()
    eval_orch = SweepOrchestrator(eval_cfg, eval_rt)
    eval_proc = _proc(0)
    eval_proc.poll.return_value = 0
    ip_map = {"node-01": "10.0.0.1", "node-02": "10.0.0.2"}
    with (
        patch("srtctl.cli.mixins.benchmark_stage.get_hostname_ip", side_effect=lambda n, _iface=None: ip_map[n]),
        patch("srtctl.cli.do_sweep.wait_for_port", return_value=True) as wait_port,
        patch("srtctl.cli.do_sweep.start_srun_process", return_value=eval_proc) as eval_srun,
    ):
        assert eval_orch._run_post_eval(threading.Event()) == 0
    wait_port.assert_called_once_with("10.0.0.2", 19400, timeout=30)
    assert eval_srun.call_args.kwargs["command"] == ["python3", "eval.py", "--endpoint", "http://10.0.0.2:19400"]


def test_benchmark_target_service_routes_builtin_and_custom_runners(tmp_path: Path) -> None:
    from srtctl.mock import MockOptions, run_mock_sweep

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    container = tmp_path / "job.sqsh"
    container.write_text("")
    recipe = tmp_path / "gateway-bench.yaml"
    recipe.write_text(
        f"""
schema: 2
name: gateway-target-test
model:
  path: {model_dir}
  container: {container}
  precision: bf16
resources:
  gpu_type: h100
  gpus_per_node: 8
frontend:
  type: sglang-router
  enable_multiple_frontends: false
engine: sglang
roles:
  agg:
    nodes: 1
    workers: 1
    gpus: 1
observability:
  tachometer:
    enabled: false
services:
  - name: sandbox-service
    type: generic
    host_native: true
    command: [/usr/bin/sandbox-service]
    readiness:
      log:
        pattern: "ready"
  - name: gateway
    type: generic
    command: [gateway, --upstream, "http://{{frontend_ip}}:{{frontend_port}}"]
    readiness:
      http:
        port: 18400
        path: /healthz
benchmark:
  type: sa-bench
  target_service: gateway
  isl: 128
  osl: 128
  concurrencies: "4"
"""
    )
    calls: list[dict] = []
    exit_code = run_mock_sweep(
        config_path=recipe,
        output_dir=tmp_path / "out",
        job_id="1001",
        options=MockOptions(
            nodelist=("node-01",),
            child_duration_s=0.05,
            phase_pause_s=0.0,
            on_srun=calls.append,
        ),
    )
    assert exit_code == 0

    sandbox_step = next(s for s in calls if s.get("step_name") == "service_sandbox-service")
    assert sandbox_step["container_image"] is None
    assert sandbox_step["container_mounts"] is None

    gw_step = next(s for s in calls if s.get("step_name") == "service_gateway")
    assert gw_step["command"] == ["gateway", "--upstream", "http://127.0.0.1:8000"]

    bench_step = next(s for s in calls if s.get("step_name") == "benchmark")
    assert bench_step["env_to_set"]["SRT_FRONTEND_HOST"] == "127.0.0.1"
    assert bench_step["env_to_set"]["SRT_FRONTEND_PORT"] == "18400"
    assert "http://127.0.0.1:18400" in bench_step["command"]

    # Custom benchmark also gets SRT_SERVICE_GATEWAY_PORT and redirected SRT_FRONTEND_PORT.
    custom_recipe = tmp_path / "gateway-custom.yaml"
    custom_recipe.write_text(
        recipe.read_text().replace(
            'benchmark:\n  type: sa-bench\n  target_service: gateway\n  isl: 128\n  osl: 128\n  concurrencies: "4"',
            'benchmark:\n  type: custom\n  target_service: gateway\n  command: "echo $SRT_FRONTEND_HOST:$SRT_FRONTEND_PORT $SRT_SERVICE_GATEWAY_PORT"',
        )
    )
    custom_calls: list[dict] = []
    custom_exit = run_mock_sweep(
        config_path=custom_recipe,
        output_dir=tmp_path / "out-custom",
        job_id="1002",
        options=MockOptions(
            nodelist=("node-01",),
            child_duration_s=0.05,
            phase_pause_s=0.0,
            on_srun=custom_calls.append,
        ),
    )
    assert custom_exit == 0
    custom_bench = next(s for s in custom_calls if s.get("step_name") == "benchmark")
    assert custom_bench["env_to_set"]["SRT_FRONTEND_HOST"] == "127.0.0.1"
    assert custom_bench["env_to_set"]["SRT_FRONTEND_PORT"] == "18400"
    assert custom_bench["env_to_set"]["SRT_SERVICE_GATEWAY_PORT"] == "18400"
