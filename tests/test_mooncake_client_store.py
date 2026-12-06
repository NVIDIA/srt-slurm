# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``mooncake-store`` ``options.client`` (the ``mooncake_client`` segment owner) and ``options.numa``."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import SrtConfig
from srtctl.services import ServiceLaunchContext, get_service_kind
from srtctl.services.mooncake_store import CLIENT_DEFAULT_ENV, CLIENT_PREAMBLE, MooncakeClientOptions
from srtctl.services.normalize import expand_services

HEAD = """
schema: 2
name: client-test
model:
  path: /model
  container: /job.sqsh
  precision: bf16
resources:
  gpu_type: mi355x
  gpus_per_node: 8
engine: sglang
roles:
  agg:
    nodes: 1
    workers: 1
    gpus: 8
benchmark:
  type: manual
observability:
  tachometer:
    enabled: false
frontend:
  type: sglang-router
"""

OWNERS = """
services:
  - name: mooncake-master
    type: mooncake-master
    placement: {node: head}
    options: {numa: 1}
  - name: owner0
    type: mooncake-store
    placement: {node: head}
    options:
      numa: 0
      client: {port: 8720, device_names: [rdma0, rdma1], global_segment_size: 274877906944}
  - name: owner1
    type: mooncake-store
    placement: {node: head}
    env: {MC_MAX_MR_SIZE: "1073741824"}
    options:
      numa: {node: 1, membind: false}
      client: {port: 8721, protocol: tcp, global_segment_size: 1024}
"""


def _load(services: str = OWNERS) -> SrtConfig:
    return SrtConfig.Schema().load(expand_services(yaml.safe_load(HEAD + services)))


def _service(config: SrtConfig, name: str):
    return next(s for s in config.services if s.name == name)


def _runtime(tmp_path: Path) -> RuntimeContext:
    return RuntimeContext(
        job_id="12345",
        run_name="client-test",
        nodes=Nodes(head="node0", bench="node0", infra="node0", worker=("node0",)),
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


def _proc() -> MagicMock:
    proc = MagicMock()
    proc.poll.return_value = None
    return proc


def test_client_owners_launch_bound_with_flags_env_and_log_readiness(tmp_path: Path) -> None:
    orchestrator = SweepOrchestrator(config=_load(), runtime=_runtime(tmp_path))
    with (
        patch("srtctl.cli.mixins.service_stage.start_srun_process", side_effect=lambda **_: _proc()) as srun,
        patch("srtctl.cli.mixins.service_stage.get_hostname_ip", return_value="10.0.0.10"),
        patch("srtctl.cli.mixins.service_stage.wait_until_ready", return_value=True) as wait,
    ):
        orchestrator.start_services("before_workers")
    launched = {call.kwargs["step_name"]: call.kwargs for call in srun.call_args_list}

    master = launched["service_mooncake-master"]["command"]
    assert master[:4] == ["python3", "/srtctl-runtime/numa_exec.py", "1", "mooncake_master"]
    owner0 = launched["service_owner0"]
    assert owner0["command"] == [
        "python3",
        "/srtctl-runtime/numa_exec.py",
        "0",
        "mooncake_client",
        "--host=10.0.0.10",
        "--port=8720",
        "--master_server_address=10.0.0.10:8700",
        "--metadata_server=http://10.0.0.10:8701/metadata",
        "--protocol=rdma",
        "--device_names=rdma0,rdma1",
        "--global_segment_size=274877906944",
        "--local_buffer_size=0",
        "--threads=4",
    ]
    assert owner0["bash_preamble"] == CLIENT_PREAMBLE
    env = owner0["env_to_set"]
    assert {k: env[k] for k in CLIENT_DEFAULT_ENV} == CLIENT_DEFAULT_ENV
    assert env["MC_TCP_BIND_ADDRESS"] == "10.0.0.10"
    assert "MOONCAKE_MASTER" not in env and "MOONCAKE_LOCAL_HOSTNAME" not in env
    owner1 = launched["service_owner1"]
    assert owner1["command"][:5] == ["python3", "/srtctl-runtime/numa_exec.py", "--no-membind", "1", "mooncake_client"]
    assert "--protocol=tcp" in owner1["command"] and not any("--device_names" in a for a in owner1["command"])
    assert owner1["env_to_set"]["MC_MAX_MR_SIZE"] == "1073741824"  # the recipe wins over the client default

    probes = [call.args[0] for call in wait.call_args_list]
    assert [p.port for p in probes[:3]] == [8700, 8701, 8702]
    assert [p.pattern for p in probes[3:]] == [r"Starting\ real\ client\ service\ on\ "] * 2
    assert all(call.kwargs["timeout"] == 1800 for call in wait.call_args_list[3:])


def test_client_kind_hooks() -> None:
    config = _load()
    kind = get_service_kind("mooncake-store")
    owner = _service(config, "owner0")
    ctx = ServiceLaunchContext.preview(config=config)
    assert kind.forced_environment(owner, ctx) == {}
    assert kind.default_environment(owner, ctx) == {**CLIENT_DEFAULT_ENV, "MC_TCP_BIND_ADDRESS": "<node_ip>"}
    assert kind.preamble(owner, ctx) == CLIENT_PREAMBLE
    assert kind.listen_ports(owner) == (8720,) and owner.effective_port == 8720
    assert kind.option_ports(owner) == {"client.port": 8720}
    probe = kind.readiness(owner, ctx)
    assert probe is not None and probe.timeout_seconds == 1800
    # The dry-run command names the master at its placeholder node.
    assert "--master_server_address=<head_ip>:8700" in owner.preview_command(config)


def test_client_device_names_default_to_the_masters_rdma_device() -> None:
    config = _load(
        "services:\n  - name: mooncake-master\n    type: mooncake-master\n    options: {rdma_device: rdma3}\n"
        "  - name: owner\n    type: mooncake-store\n    options: {client: {global_segment_size: 1024}}\n"
    )
    owner = _service(config, "owner")
    master = _service(config, "mooncake-master")
    assert MooncakeClientOptions.from_service(owner, master) == MooncakeClientOptions(1024, device_names=("rdma3",))
    assert MooncakeClientOptions.from_service(owner, None) == MooncakeClientOptions(1024)


CLIENT_STORE = "  - name: owner\n    type: mooncake-store\n"
MASTER = "services:\n  - name: mooncake-master\n    type: mooncake-master\n"


@pytest.mark.parametrize(
    ("services", "error"),
    [
        (
            MASTER + CLIENT_STORE + "    options: {client: {global_segment_size: 1}, egm: {lend_gib_per_socket: 64}}\n",
            r"services\[owner\].options: client and egm are different store modes; set one",
        ),
        (
            MASTER + CLIENT_STORE + "    options: {numa: 0, egm: {lend_gib_per_socket: 64}}\n",
            r"services\[owner\].options.numa: egm binds each socket itself; drop numa",
        ),
        (
            MASTER
            + CLIENT_STORE
            + "    command: [x]\n    options: {client: {global_segment_size: 1, protocol: tcp}}\n",
            r"services\[owner\]: options.client builds the mooncake_client command; drop command",
        ),
        (
            MASTER
            + CLIENT_STORE
            + "    placement: {node: agg, per: worker}\n    readiness: {log: {pattern: x}}\n"
            + "    options: {client: {global_segment_size: 1, protocol: tcp}}\n",
            r"options.client runs one mooncake_client per node; placement.per: worker is not supported",
        ),
        (
            MASTER + CLIENT_STORE + "    options: {client: {global_segment_size: 1, size: 2}}\n",
            r"options.client has unknown keys \['size'\]",
        ),
        (
            MASTER + CLIENT_STORE + "    options: {client: {protocol: tcp}}\n",
            r"options.client.global_segment_size is required",
        ),
        (
            MASTER + CLIENT_STORE + "    options: {client: {global_segment_size: 1, protocol: ib}}\n",
            r"options.client.protocol must be rdma or tcp; got 'ib'",
        ),
        (
            MASTER + CLIENT_STORE + "    options: {client: {global_segment_size: 1}}\n",
            r"options.client.device_names is required with protocol rdma unless services\[mooncake-master\] "
            r"sets options.rdma_device",
        ),
        (
            MASTER.replace("type: mooncake-master\n", "type: mooncake-master\n    options: {rdma_device: rdma3}\n")
            + CLIENT_STORE
            + "    options: {client: {global_segment_size: 1, device_names: [rdma0]}}\n",
            r"options.client.device_names must include rdma3, the rdma_device of services\[mooncake-master\]",
        ),
        (
            MASTER
            + CLIENT_STORE
            + "    args: [--port=9000]\n    options: {client: {global_segment_size: 1, protocol: tcp}}\n",
            r"services\[owner\].args: --port is set from options.client / the bound master",
        ),
        (
            MASTER.replace("type: mooncake-master\n", "type: mooncake-master\n    options: {numa: -1}\n")
            + CLIENT_STORE,
            r"services\[mooncake-master\].options.numa must be a NUMA node number",
        ),
        (
            MASTER + CLIENT_STORE + "    options: {numa: {node: 0, cpus: all}}\n",
            r"services\[owner\].options.numa must be a NUMA node number",
        ),
        (
            OWNERS.replace("port: 8721", "port: 8720"),
            r"services\[owner0\] and services\[owner1\] both use port 8720 on every node of placement head; "
            r"set options.client.port on one of them",
        ),
        (
            OWNERS.replace("port: 8721", "port: 8400"),
            r"services\[owner1\].options.client.port=8400 is VLLM_DATA_PARALLEL_RPC_PORT in srtctl.ports",
        ),
    ],
    ids=[
        "E16",
        "E17",
        "E18",
        "E19",
        "E20-key",
        "E20-size",
        "E20-protocol",
        "E21",
        "E22",
        "E23",
        "E12",
        "E12-key",
        "clash",
        "fixed",
    ],
)
def test_client_load_errors(services: str, error: str) -> None:
    with pytest.raises((ValidationError, ValueError), match=error):
        _load(services)


def test_python_store_with_numa_wraps_the_default_command() -> None:
    config = _load(MASTER + CLIENT_STORE + "    options: {numa: 1}\n")
    owner = _service(config, "owner")
    command = get_service_kind("mooncake-store").build_command(owner, ServiceLaunchContext.preview(config=config))
    assert command == [
        "python3",
        "/srtctl-runtime/numa_exec.py",
        "1",
        "python",
        "-m",
        "mooncake.mooncake_store_service",
    ]


def test_dry_run_shows_the_owner_command_and_log_readiness(capsys: pytest.CaptureFixture[str]) -> None:
    from srtctl.cli.submit import show_config_details

    show_config_details(_load())
    out = " ".join(capsys.readouterr().out.split())
    assert "python3 /srtctl-runtime/numa_exec.py 0 mooncake_client '--host=<node_ip>' --port=8720" in out
    assert "'--master_server_address=<head_ip>:8700' '--metadata_server=http://<head_ip>:8701/metadata'" in out
    assert "readiness: log matches /Starting\\ real\\ client\\ service\\ on\\ /, timeout=1800s (kind default)" in out


POOLS = """
services:
  - name: mc-a
    type: mooncake-master
    options: {rdma_device: rdma0}
  - name: mc-b
    type: mooncake-master
    options: {rpc_port: 8710, metadata_port: 8711, metrics_port: 8712}
  - name: owner-a
    type: mooncake-store
    options: {master: mc-a, client: {global_segment_size: 1024}}
  - name: owner-b
    type: mooncake-store
    options: {master: mc-b, client: {port: 8721, global_segment_size: 1024, device_names: [rdma1, rdma2]}}
"""


def test_pools_come_from_rdma_device_else_the_owners_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    from srtctl.backends.sglang import SGLangBackend
    from srtctl.services.mooncake import pool_devices, resolve_masters

    config = SrtConfig.Schema().load(yaml.safe_load(HEAD + POOLS))
    assert pool_devices(config) == {"mc-a": ("rdma0",), "mc-b": ("rdma1", "rdma2")}
    # An engine that reads one master sees no pools.
    masters = resolve_masters(config, lambda service: ["node0"], lambda node: "10.0.0.10")
    assert masters is not None and masters.pool_devices == {}
    monkeypatch.setattr(SGLangBackend, "mooncake_multi_master", True)
    masters = resolve_masters(config, lambda service: ["node0"], lambda node: "10.0.0.10")
    assert masters is not None
    # A consumer that does not read the pools does not resolve them.
    assert masters.view("node0", "agg worker").pools == {}
    view = masters.view("node0", "agg worker", pools=True)
    assert view.primary is None
    assert {device: address.master_server_address for device, address in view.pools.items()} == {
        "rdma0": "10.0.0.10:8700",
        "rdma1": "10.0.0.10:8710",
        "rdma2": "10.0.0.10:8710",
    }
    # One master is one shared pool, whatever its owners' devices.
    assert pool_devices(_load()) == {}


def test_pools_resolve_each_device_on_the_consumers_node() -> None:
    from srtctl.services import ServiceConfig
    from srtctl.services.mooncake import MooncakeMasters

    services = {
        "mc-p": ServiceConfig(name="mc-p", type="mooncake-master"),
        "mc-d": ServiceConfig(
            name="mc-d", type="mooncake-master", options={"rpc_port": 8710, "metadata_port": 8711, "metrics_port": 8712}
        ),
    }
    ips = {"p0": "10.0.0.1", "p1": "10.0.0.3", "d0": "10.0.0.2"}
    both = {"mc-p": ("rdma0",), "mc-d": ("rdma0",)}
    masters = MooncakeMasters({"mc-p": ("p0", "p1"), "mc-d": ("d0",)}, ips, services, None, both)
    # The co-located master wins over a single-instance one elsewhere.
    assert masters.view("p1", "prefill worker", pools=True).pools["rdma0"].master_server_address == "10.0.0.3:8700"
    assert masters.view("d0", "decode worker", pools=True).pools["rdma0"].master_server_address == "10.0.0.2:8710"
    # On neither: the single-instance master.
    assert masters.view("x0", "agg worker", pools=True).pools["rdma0"].master_server_address == "10.0.0.2:8710"
    one_each = MooncakeMasters({"mc-p": ("p0",), "mc-d": ("d0",)}, ips, services, None, both)
    with pytest.raises(ValueError, match=r"agg worker on node x0 reaches 2 masters pooling RDMA device rdma0"):
        one_each.view("x0", "agg worker", pools=True)
    spread = MooncakeMasters({"mc-p": ("p0", "p1")}, ips, services, None, {"mc-p": ("rdma0",)})
    with pytest.raises(ValueError, match=r"decode worker on node d0 has no local instance of the masters pooling"):
        spread.view("d0", "decode worker", pools=True)
    assert spread.view("d0", "decode worker").pools == {}


def test_two_masters_may_not_pool_one_device(monkeypatch: pytest.MonkeyPatch) -> None:
    from srtctl.backends.sglang import SGLangBackend

    shared = yaml.safe_load(HEAD + POOLS.replace("[rdma1, rdma2]", "[rdma0, rdma2]"))
    # Pools are read only by an engine that reads several masters at once.
    assert SrtConfig.Schema().load(shared)
    monkeypatch.setattr(SGLangBackend, "mooncake_multi_master", True)
    with pytest.raises(ValidationError, match=r"services\[mc-a\] and services\[mc-b\] both pool RDMA device rdma0"):
        SrtConfig.Schema().load(shared)
