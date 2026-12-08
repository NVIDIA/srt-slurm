# SPDX-FileCopyrightText: Copyright (c) 2026 SemiAnalysis LLC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native ATOM backend and AToMesh frontend contracts."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.backends import AtomBackend
from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.core.config import load_config, resolve_config_with_defaults
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import SrtConfig, RoleConfig
from srtctl.core.topology import Process
from srtctl.frontends import AtomeshFrontend

WORKER_IP = "10.0.0.20"


def _config() -> dict:
    return {
        "schema": 2,
        "engine": "atom",
        "name": "atom-atomesh",
        "model": {
            "path": "hf:Qwen/Qwen3-0.6B",
            "container": "rocm/atom:latest",
            "precision": "bf16",
        },
        "resources": {
            "gpu_type": "mi300x",
            "gpus_per_node": 8,
        },
        "roles": {
            "prefill": {"nodes": 1, "workers": 1},
            "decode": {"nodes": 1, "workers": 1, "args": {"gpu-memory-utilization": 0.9}},
        },
        "frontend": {"type": "atomesh", "enable_multiple_frontends": False},
    }


def _load(data: dict) -> SrtConfig:
    return SrtConfig.Schema().load(resolve_config_with_defaults(data, None))


def _runtime() -> SimpleNamespace:
    return SimpleNamespace(worker_model_arg="/model", network_interface=None)


def _build(backend: AtomBackend, process: Process, runtime=None, **kwargs) -> list[str]:
    with patch("srtctl.core.slurm.get_hostname_ip", return_value=WORKER_IP):
        return backend.build_worker_command(process, [process], runtime or _runtime(), **kwargs)


def test_atomesh_frontend_requires_supported_backend() -> None:
    data = _config()
    data["engine"] = "sglang"

    with pytest.raises(ValidationError, match="frontend.type: atomesh requires backend.type: atom"):
        _load(data)


def test_atom_worker_requires_atomesh_frontend() -> None:
    process = Process("node0", frozenset(range(8)), 7500, 6100, "agg", 0)

    with pytest.raises(ValueError, match="requires frontend.type: atomesh"):
        AtomBackend().build_worker_command(process, [process], _runtime(), frontend_type="dynamo")


def test_v2_atom_roles_build_prefill_decode_workers(tmp_path: Path) -> None:
    """Load a v2 recipe through the real orchestrator topology path."""
    runtime = SimpleNamespace(
        nodes=Nodes(head="node0", bench="node0", infra="node0", worker=("node0", "node1")),
        worker_model_arg="Qwen/Qwen3-0.6B",
        network_interface="hsn0",
        port_bases={},
    )
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(_config()))
    config = load_config(path)
    orchestrator = SweepOrchestrator(config=config, runtime=runtime)

    with patch("srtctl.core.slurm.get_hostname_ip", return_value=WORKER_IP):
        processes = orchestrator.backend_processes
        launches = [config.backend.build_worker_command(process, [process], runtime) for process in processes]

    assert [(process.node, process.endpoint_mode) for process in processes] == [
        ("node0", "prefill"),
        ("node1", "decode"),
    ]
    prefill, decode = launches
    assert json.loads(prefill[prefill.index("--kv-transfer-config") + 1])["kv_role"] == "kv_producer"
    assert decode[decode.index("--gpu-memory-utilization") + 1] == "0.9"
    assert json.loads(decode[decode.index("--kv-transfer-config") + 1])["kv_role"] == "kv_consumer"


@pytest.mark.parametrize("layout", ["hf", "mounted", "staged"])
def test_atom_served_name_matches_worker_model_argument(tmp_path: Path, layout: str) -> None:
    """ATOM advertises its literal --model, so served_model_name must track the runtime's worker_model_arg."""
    data = _config()
    stage_dir = tmp_path / "scratch" / "models"
    if layout == "hf":
        data["model"]["path"] = "hf:deepseek-ai/DeepSeek-V4-Pro"
    else:
        model_dir = tmp_path / "DeepSeek-V4-Pro"
        model_dir.mkdir()
        data["model"]["path"] = str(model_dir)
        if layout == "staged":
            data["model"]["stage_dir"] = str(stage_dir)
    config = _load(data)
    nodes = Nodes(head="node0", bench="node0", infra="node0", worker=("node0",))

    with (
        patch("srtctl.core.runtime.Nodes.from_slurm", return_value=nodes),
        patch("srtctl.core.runtime.get_srtslurm_setting", side_effect=lambda name, default=None: default),
        patch("srtctl.core.runtime.get_hostname_ip", return_value=WORKER_IP),
    ):
        runtime = RuntimeContext.from_config(config, job_id="42", log_dir_base=tmp_path / "outputs")
    process = Process("node0", frozenset(range(8)), 7500, 6100, "prefill", 0, nixl_port=5400)
    command = _build(config.backend, process, runtime)

    expected = {
        "hf": "deepseek-ai/DeepSeek-V4-Pro",
        "mounted": "/model",
        "staged": str(stage_dir / "DeepSeek-V4-Pro"),
    }[layout]
    assert command[command.index("--model") + 1] == expected
    assert config.served_model_name == expected


def test_atom_served_name_follows_served_model_name() -> None:
    """A role's served-model-name is the name ATOM and AToMesh serve, so evals must send it."""
    data = _config()
    for role in ("prefill", "decode"):
        data["roles"][role].setdefault("args", {})["served-model-name"] = "qwen3-served"
    assert _load(data).served_model_name == "qwen3-served"


def test_atom_builds_native_aggregate_command() -> None:
    """Recipe flags keep ATOM's mixed hyphen/underscore spelling and follow the managed arguments."""
    backend = AtomBackend(
        roles={
            "agg": RoleConfig(
                args={
                    "trust-remote-code": True,
                    "gpu-memory-utilization": 0.9,
                    "kv_cache_dtype": "fp8",
                    "no-enable_prefix_caching": True,
                    "disable-log-stats": False,
                }
            )
        }
    )
    process = Process("node0", frozenset(range(8)), 7500, 6100, "agg", 0, nixl_port=5400)

    command = _build(backend, process, SimpleNamespace(worker_model_arg="/model", network_interface="hsn0"))

    assert command == [
        "env",
        f"ATOM_HOST_IP={WORKER_IP}",
        "python3",
        "-m",
        "atom.entrypoints.openai_server",
        "--model",
        "/model",
        "--host",
        "0.0.0.0",
        "--server-port",
        "6100",
        "-tp",
        "8",
        "--gpu-memory-utilization",
        "0.9",
        "--kv_cache_dtype",
        "fp8",
        "--no-enable_prefix_caching",
        "--trust-remote-code",
    ]


@pytest.mark.parametrize("key", ["tensor_parallel_size", "--server-port", "model"])
def test_atom_rejects_recipe_overrides_of_managed_arguments(key: str) -> None:
    """Reserved flags are matched after normalizing dashes and underscores."""
    backend = AtomBackend(roles={"agg": RoleConfig(args={key: 4})})
    process = Process("node0", frozenset(range(8)), 7500, 6100, "agg", 0)

    with pytest.raises(ValueError, match="srtctl-managed argument"):
        _build(backend, process)


@pytest.mark.parametrize(
    ("args", "tp"),
    [
        ({}, "4"),
        ({"pipeline-parallel-size": 4}, "1"),
        ({"pipeline_parallel_size": 2}, "2"),
        ({"pipeline-parallel-size": 2, "prefill-context-parallel-size": 2}, "1"),
        ({"decode-context-parallel-size": 4}, "4"),
        ({"pipeline-parallel-size": None}, "4"),
        ({"pipeline-parallel-size": False, "prefill-context-parallel-size": 2}, "2"),
        ({"pipeline-parallel-size": None, "pipeline_parallel_size": 4}, "1"),
    ],
)
def test_atom_tensor_parallel_size_leaves_out_pipeline_and_prefill_context_stages(args: dict, tp: str) -> None:
    """ATOM runs tp x pp x pcp GPUs, so a 4-GPU PP4 worker gets -tp 1; DCP reuses the TP GPUs."""
    backend = AtomBackend(roles={"agg": RoleConfig(args=args)})
    process = Process("node0", frozenset(range(4)), 7500, 6100, "agg", 0)

    command = _build(backend, process)

    assert command[command.index("-tp") + 1] == tp


def test_atom_rejects_pipeline_parallelism_that_does_not_divide_the_worker_gpus() -> None:
    """Fail before launch instead of letting ATOM size a world the worker's GPUs cannot hold."""
    backend = AtomBackend(roles={"agg": RoleConfig(args={"pipeline-parallel-size": 3})})
    process = Process("node0", frozenset(range(4)), 7500, 6100, "agg", 0)

    with pytest.raises(ValueError, match="does not divide"):
        _build(backend, process)


def test_atom_rejects_both_spellings_of_a_gpu_splitting_argument() -> None:
    """ATOM reads the two spellings as one option, so srtctl would size -tp from a split ATOM never sees."""
    backend = AtomBackend(roles={"agg": RoleConfig(args={"pipeline-parallel-size": 2, "pipeline_parallel_size": 2})})
    process = Process("node0", frozenset(range(4)), 7500, 6100, "agg", 0)

    with pytest.raises(ValueError, match="pipeline-parallel-size more than once"):
        _build(backend, process)


@pytest.mark.parametrize(("protocol", "extra"), [(None, {}), ("tcp", {"protocol": "tcp"})])
def test_atom_pd_worker_emits_mooncake_kv_transfer_config(protocol: str | None, extra: dict) -> None:
    backend = AtomBackend(mooncake_protocol=protocol)
    process = Process("node0", frozenset(range(4)), 7500, 6100, "prefill", 0, nixl_port=6301)

    command = _build(backend, process)

    payload = json.loads(command[command.index("--kv-transfer-config") + 1])
    assert payload == {
        "kv_role": "kv_producer",
        "kv_connector": "mooncake",
        "proxy_ip": WORKER_IP,
        "handshake_port": 6301,
        **extra,
    }


def test_atom_wraps_extra_kv_connectors_with_mooncake_in_multi() -> None:
    """A role's extra-kv-connectors ride next to srtctl's Mooncake connector and never reach the CLI as a flag."""
    offload = {"kv_connector": "lmcache_offload", "kv_role": "offload", "lmcache.max_local_cpu_size": 180}
    backend = AtomBackend(roles={"prefill": RoleConfig(args={"extra-kv-connectors": [offload], "max-model-len": 8})})
    prefill = Process("node0", frozenset(range(8)), 7500, 6100, "prefill", 0, nixl_port=6301)
    decode = Process("node1", frozenset(range(8)), 7500, 6100, "decode", 0, nixl_port=6302)

    prefill_command = _build(backend, prefill)
    decode_command = _build(backend, decode)

    assert json.loads(prefill_command[prefill_command.index("--kv-transfer-config") + 1]) == {
        "kv_connector": "multi",
        "connectors": [
            {"kv_role": "kv_producer", "kv_connector": "mooncake", "proxy_ip": WORKER_IP, "handshake_port": 6301},
            offload,
        ],
    }
    assert "--extra-kv-connectors" not in prefill_command
    assert prefill_command[-2:] == ["--max-model-len", "8"]
    assert json.loads(decode_command[decode_command.index("--kv-transfer-config") + 1])["kv_connector"] == "mooncake"


def test_atom_aggregate_worker_runs_a_single_extra_connector_unwrapped() -> None:
    offload = {"kv_connector": "lmcache_offload", "kv_role": "offload"}
    backend = AtomBackend(roles={"agg": RoleConfig(args={"extra-kv-connectors": [offload]})})
    process = Process("node0", frozenset(range(8)), 7500, 6100, "agg", 0)

    command = _build(backend, process)

    assert json.loads(command[command.index("--kv-transfer-config") + 1]) == offload


@pytest.mark.parametrize(
    ("extra_config", "expected"),
    [
        ({}, {"lmcache.mp.port": 8750}),
        (
            {"lmcache.mp.port": 5555, "lmcache.mp.tp_rank_collapse": True},
            {"lmcache.mp.port": 5555, "lmcache.mp.tp_rank_collapse": True},
        ),
    ],
)
def test_atom_lmcache_mp_defaults_to_the_lmcache_server_port(extra_config: dict, expected: dict) -> None:
    """lmcache_mp dials srtctl's lmcache-server on its own node unless the recipe gave an address."""
    connector = {"kv_connector": "lmcache_mp", "kv_role": "offload", "kv_connector_extra_config": extra_config}
    backend = AtomBackend(roles={"agg": RoleConfig(args={"extra-kv-connectors": [connector]})})
    process = Process("node0", frozenset(range(8)), 7500, 6100, "agg", 0)

    command = _build(backend, process)

    assert json.loads(command[command.index("--kv-transfer-config") + 1])["kv_connector_extra_config"] == expected


def test_atom_rejects_cross_node_model_parallel_endpoint() -> None:
    """ATOM cannot coordinate one logical worker across two Slurm nodes."""
    leader = Process("node0", frozenset(range(4)), 7500, 6100, "prefill", 0, nixl_port=6301)
    peer = Process("node1", frozenset(range(4)), 7501, 6101, "prefill", 0, nixl_port=6302)

    with pytest.raises(ValueError, match="fit on one Slurm node"):
        AtomBackend().build_worker_command(leader, [leader, peer], _runtime())


def test_atom_pd_worker_requires_mooncake_handshake_port() -> None:
    """Fail before launch when the allocated P/D endpoint has no transfer port."""
    process = Process("node0", frozenset(range(4)), 7500, 6100, "decode", 0)

    with pytest.raises(ValueError, match="missing its Mooncake handshake port"):
        _build(AtomBackend(), process)


def test_atomesh_builds_static_pd_command_without_bootstrap_ports() -> None:
    """ATOM publishes transfer topology itself, so no handshake port follows --prefill."""
    frontend = AtomeshFrontend()
    backend = AtomBackend()
    processes = [
        Process("node0", frozenset(range(8)), 7500, 6100, "prefill", 0, nixl_port=6301),
        Process("node1", frozenset(range(8)), 7500, 6101, "decode", 0, nixl_port=6302),
    ]
    config = SimpleNamespace(frontend=SimpleNamespace(args={}))

    with patch("srtctl.frontends.static_router.get_hostname_ip", side_effect=["10.0.0.20", "10.0.0.21"]):
        workers = frontend.collect_workers(backend, processes, "fabric0")
    command = frontend.build_router_command(workers, "0.0.0.0", 8000, backend)
    command.extend(frontend.get_managed_frontend_args(config, backend, processes))

    assert command == [
        "atomesh",
        "launch",
        "--pd-disaggregation",
        "--prefill",
        "http://10.0.0.20:6100",
        "--decode",
        "http://10.0.0.21:6101",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--backend",
        "atom",
    ]


def test_atomesh_rejects_recipe_backend_argument() -> None:
    config = SimpleNamespace(frontend=SimpleNamespace(args={"backend": "vllm"}))

    with pytest.raises(ValueError, match="managed by srtctl"):
        AtomeshFrontend().get_managed_frontend_args(config, AtomBackend(), [])


def test_atomesh_worker_metrics_are_not_scraped() -> None:
    """The frontend owns scrape targets; ATOM has no worker metrics endpoint."""
    process = Process("node0", frozenset(range(8)), 7500, 6100, "agg", 0)
    assert AtomeshFrontend().worker_metrics_path(AtomBackend(), process.endpoint_mode) is None


def test_atom_grpc_mode_serves_grpc_on_the_worker_port() -> None:
    """grpc-mode moves ATOM's HTTP server to grpc_http_port and serves --grpc-port on the advertised worker port."""
    backend = AtomBackend(
        roles={"prefill": RoleConfig(args={"grpc-mode": True}), "decode": RoleConfig(args={"grpc_mode": True})}
    )
    endpoints = backend.allocate_endpoints(1, 1, 0, 8, 8, 0, 8, ["node0", "node1"])
    prefill, decode = backend.endpoints_to_processes(endpoints)

    for process in (prefill, decode):
        assert process.grpc_http_port is not None
        command = _build(backend, process)
        assert command[command.index("--grpc-port") + 1] == str(process.http_port)
        assert command[command.index("--server-port") + 1] == str(process.grpc_http_port)
        assert "--grpc-mode" not in command and "--grpc_mode" not in command

    with patch("srtctl.frontends.static_router.get_hostname_ip", side_effect=["10.0.0.20", "10.0.0.21"]):
        workers = AtomeshFrontend().collect_workers(backend, [prefill, decode])
    assert [worker.url for worker in workers] == [
        f"grpc://10.0.0.20:{prefill.http_port}",
        f"grpc://10.0.0.21:{decode.http_port}",
    ]


def _grpc_config(prefill: object = True, decode: object = True) -> dict:
    data = _config()
    data["roles"]["prefill"]["args"] = {"grpc-mode": prefill}
    data["roles"]["decode"]["args"] = {"grpc-mode": decode}
    return data


@pytest.mark.parametrize(("prefill", "decode"), [(True, False), (False, True), (True, None)])
def test_atomesh_rejects_mixed_grpc_and_http_pd(prefill: object, decode: object) -> None:
    """AToMesh routes all-gRPC once one worker URL is grpc://, so P and D must agree."""
    with pytest.raises(ValidationError, match="set grpc-mode in both roles"):
        _load(_grpc_config(prefill, decode))


@pytest.mark.parametrize("value", ["true", 1])
def test_atom_grpc_mode_accepts_truthy_values(value: object) -> None:
    """Truthiness matches SGLangBackend.is_grpc_mode; a non-bool value is not silently dropped."""
    config = _load(_grpc_config(value, value))
    assert config.backend.is_grpc_mode("prefill") and config.backend.is_grpc_mode("decode")


def test_atom_grpc_mode_http_consumers_use_the_http_server(tmp_path: Path) -> None:
    """Benchmark/profiling endpoints and the relaunch probe target ATOM's HTTP server, not the gRPC listener."""
    runtime = SimpleNamespace(
        nodes=Nodes(head="node0", bench="node0", infra="node0", worker=("node0", "node1")),
        worker_model_arg="Qwen/Qwen3-0.6B",
        network_interface="hsn0",
        port_bases={},
    )
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(_grpc_config()))
    orchestrator = SweepOrchestrator(config=load_config(path), runtime=runtime)
    prefill, decode = orchestrator.backend_processes
    assert prefill.grpc_http_port is not None and decode.grpc_http_port is not None

    with patch("srtctl.cli.mixins.benchmark_stage.get_hostname_ip", side_effect=lambda node, _: f"ip-{node}"):
        logical = orchestrator._logical_worker_endpoints()
        profiling = orchestrator._profiling_worker_endpoints()
    expected = [("prefill", "ip-node0", prefill.grpc_http_port), ("decode", "ip-node1", decode.grpc_http_port)]
    assert logical == expected
    assert profiling == expected

    with patch("srtctl.cli.mixins.worker_stage.get_hostname_ip", return_value="10.0.0.7"):
        assert orchestrator.worker_ready_probe([prefill]) == ("10.0.0.7", prefill.grpc_http_port)
        assert orchestrator.worker_ready_probe([decode]) == ("10.0.0.7", decode.grpc_http_port)


def test_atomesh_http_worker_endpoint_is_the_worker_port() -> None:
    process = Process("node0", frozenset(range(8)), 7500, 6100, "agg", 0)
    assert AtomeshFrontend().worker_endpoint_port(process, None, _runtime()) == 6100


@pytest.mark.parametrize("key", ["api-server-count", "api_server_count"])
def test_atom_grpc_mode_rejects_several_api_servers(key: str) -> None:
    """ATOM serves --grpc-port from the engine process only, so it refuses --api-server-count > 1."""
    backend = AtomBackend(roles={"decode": RoleConfig(args={"grpc-mode": True, key: 4})})
    process = Process("node0", frozenset(range(8)), 7500, 6100, "decode", 0, nixl_port=6302, grpc_http_port=6200)

    with pytest.raises(ValueError, match="api-server-count 1"):
        _build(backend, process)


def test_atom_grpc_mode_validation_rejects_several_api_servers() -> None:
    """srtctl dry-run reports api-server-count > 1 with grpc-mode before any worker is built."""
    data = _grpc_config()
    data["roles"]["decode"]["args"]["api-server-count"] = 2
    with pytest.raises(ValidationError, match="roles.decode: ATOM grpc-mode needs api-server-count 1"):
        _load(data)


def test_atom_rejects_recipe_grpc_port() -> None:
    backend = AtomBackend(roles={"agg": RoleConfig(args={"grpc_port": 9000})})
    process = Process("node0", frozenset(range(8)), 7500, 6100, "agg", 0)

    with pytest.raises(ValueError, match="srtctl-managed argument"):
        _build(backend, process)
