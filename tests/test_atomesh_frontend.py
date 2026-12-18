# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from marshmallow import ValidationError

from srtctl.backends import AtomBackend, VLLMBackend
from srtctl.core.schema import FrontendConfig, ResourceConfig, RestartPolicy, RoleConfig, SrtConfig
from srtctl.core.topology import Endpoint, NodePortAllocator, Process
from srtctl.frontends import AtomeshFrontend


def _config(**overrides) -> SrtConfig:
    fields = {
        "name": "atomesh-vllm",
        "model": {"path": "model", "container": "image", "precision": "bf16"},
        "resources": ResourceConfig(gpu_type="mi355x", gpus_per_node=8),
        "roles": {mode: RoleConfig(nodes=1, workers=1, gpus=1) for mode in ("prefill", "decode")},
        "frontend": FrontendConfig(type="atomesh", enable_multiple_frontends=False),
        "engine": VLLMBackend(connector="mooncake"),
    }
    return SrtConfig(**(fields | overrides))


def _runtime() -> SimpleNamespace:
    return SimpleNamespace(shared_model_arg="/models/qwen", network_interface=None)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"engine": VLLMBackend(connector="nixl")}, "Mooncake on both"),
        ({"health_check": None}, "requires health_check"),
        ({"roles": {"agg": RoleConfig(nodes=1, workers=1, gpus=1)}}, "prefill/decode topology"),
        (
            {"frontend": FrontendConfig(type="atomesh", enable_multiple_frontends=True)},
            "enable_multiple_frontends: false",
        ),
        (
            {"frontend": FrontendConfig(type="atomesh", enable_multiple_frontends=False, args={"backend": "atom"})},
            "managed by srtctl",
        ),
    ],
)
def test_rejects_unsupported_vllm_config(overrides: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _config(**overrides)


@pytest.mark.parametrize(
    ("role", "settings", "message"),
    [
        ("prefill", {"restart": RestartPolicy(policy="on-failure")}, "prefill restart: never"),
        ("prefill", {"args": {"data-parallel-size": 2}}, "data-parallel-external-lb: true"),
        (
            "decode",
            {"args": {"data-parallel-size": 2, "data-parallel-external-lb": True}},
            "decode internal load balancing",
        ),
        ("decode", {"args": {"connector": "nixl"}}, "Mooncake on both"),
    ],
)
def test_rejects_unsafe_worker_topology(role: str, settings: dict, message: str) -> None:
    roles = {mode: RoleConfig(nodes=1, workers=1, gpus=2) for mode in ("prefill", "decode")}
    roles[role] = replace(roles[role], **settings)
    with pytest.raises(ValidationError, match=message):
        _config(roles=roles)


def test_rejects_mixed_atom_and_vllm_roles() -> None:
    roles = {
        "prefill": RoleConfig(nodes=1, workers=1, gpus=1, engine=VLLMBackend()),
        "decode": RoleConfig(nodes=1, workers=1, gpus=1, engine=AtomBackend()),
    }
    with pytest.raises(ValidationError, match="same backend type"):
        _config(engine=None, roles=roles)


def test_mooncake_accepts_colocated_pp_prefill_and_tp_decode() -> None:
    config = _config(
        roles={
            "prefill": RoleConfig(
                nodes=1,
                workers=1,
                gpus=4,
                args={"tensor-parallel-size": 1, "pipeline-parallel-size": 4},
            ),
            "decode": RoleConfig(
                nodes="colocate",
                workers=1,
                gpus=4,
                args={"tensor-parallel-size": 4, "pipeline-parallel-size": 1},
            ),
        }
    )
    assert config.total_nodes == 1
    assert config.backend._get_parallel_size("prefill", "pipeline-parallel-size") == 4
    assert config.backend._get_parallel_size("decode", "tensor-parallel-size") == 4


def test_mooncake_accepts_decode_dp_ep_behind_one_api() -> None:
    config = _config(
        roles={
            "prefill": RoleConfig(nodes=1, workers=1, gpus=4, args={"pipeline-parallel-size": 4}),
            "decode": RoleConfig(
                nodes="colocate",
                workers=1,
                gpus=4,
                args={"data-parallel-size": 4, "enable-expert-parallel": True},
            ),
        }
    )
    assert config.total_nodes == 1
    assert config.backend._get_parallel_size("decode", "data-parallel-size") == 4
    assert not AtomeshFrontend().expands_node_local_dp


def test_vllm_bootstrap_health_and_metrics_follow_allocated_workers() -> None:
    config = _config()
    backend = config.backend
    frontend = AtomeshFrontend()
    processes = [
        Process("p0", frozenset({0}), 7500, 6100, "prefill", 0, bootstrap_port=7303),
        Process("d0", frozenset({1}), 7501, 6101, "decode", 0),
    ]
    with patch("srtctl.frontends.static_router.get_hostname_ip", return_value="10.0.0.1"):
        workers = frontend.collect_workers(backend, processes)
        health = frontend.get_backend_health_urls(backend, processes)
    command = frontend.build_router_command(workers, "0.0.0.0", 8000, backend)
    command.extend(frontend.get_managed_frontend_args(config, backend, processes, _runtime()))
    assert command == [
        "atomesh",
        "launch",
        "--pd-disaggregation",
        "--prefill",
        "http://10.0.0.1:6100",
        "7303",
        "--decode",
        "http://10.0.0.1:6101",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--backend",
        "vllm",
        "--model-path",
        "/models/qwen",
    ]
    assert health == ["http://10.0.0.1:6100/health", "http://10.0.0.1:6101/health"]
    assert frontend.worker_metrics_port(processes[0], SimpleNamespace()) == 6100
    assert frontend.worker_metrics_path(backend, "prefill") == "/metrics"
    with pytest.raises(ValueError, match="allocated Mooncake bootstrap port"):
        frontend.worker_bootstrap_port(backend, replace(processes[0], bootstrap_port=None))


@pytest.mark.parametrize("key", ["model-path", "tokenizer-path"])
def test_recipe_tokenizer_source_replaces_the_managed_model_path(key: str) -> None:
    config = _config(frontend=FrontendConfig(type="atomesh", enable_multiple_frontends=False, args={key: "/tok"}))
    args = AtomeshFrontend().get_managed_frontend_args(config, config.backend, [], _runtime())
    assert args == ["--backend", "vllm"]


def test_mooncake_prefill_dp_runs_one_server_and_bootstrap_port_per_rank() -> None:
    """External-LB prefill ranks each start a bootstrap server, so each gets its own port and router entry."""
    config = _config(
        roles={
            "prefill": RoleConfig(
                nodes=1,
                workers=1,
                gpus=4,
                args={"data-parallel-size": 4, "data-parallel-external-lb": True, "enable-expert-parallel": True},
            ),
            "decode": RoleConfig(nodes=1, workers=1, gpus=8, args={"data-parallel-size": 8}),
        }
    )
    backend = config.backend
    endpoints = [
        Endpoint("prefill", 0, ("n0",), gpu_indices=frozenset(range(4))),
        Endpoint("decode", 0, ("n1",), gpu_indices=frozenset(range(8))),
    ]
    allocator = NodePortAllocator(bases={"bootstrap": 7300})
    processes = backend.endpoints_to_processes(endpoints, port_allocator=allocator, frontend_type="atomesh")
    prefills = [process for process in processes if process.endpoint_mode == "prefill"]
    assert [process.dp_rank for process in prefills] == [0, 1, 2, 3]
    assert [process.bootstrap_port for process in prefills] == [7300, 7301, 7302, 7303]
    with patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"):
        assert [backend.get_process_environment(p)["VLLM_MOONCAKE_BOOTSTRAP_PORT"] for p in prefills] == [
            "7300",
            "7301",
            "7302",
            "7303",
        ]
    frontend = AtomeshFrontend()
    with patch("srtctl.frontends.static_router.get_hostname_ip", side_effect=lambda node, *_: node):
        workers = frontend.collect_workers(backend, processes)
    command = frontend.build_router_command(workers, "0.0.0.0", 8000, backend)
    prefill_args = [command[i + 1 : i + 3] for i, arg in enumerate(command) if arg == "--prefill"]
    assert prefill_args == [[f"http://n0:{p.http_port}", str(p.bootstrap_port)] for p in prefills]
    assert len({p.http_port for p in prefills}) == 4
    assert command.count("--decode") == 1
    # Every rank server is scraped and addressed on its own port, not only DP rank 0.
    assert [frontend.worker_metrics_port(p, _runtime()) for p in prefills] == [p.http_port for p in prefills]
    assert [frontend.worker_endpoint_port(p, config, _runtime()) for p in prefills] == [p.http_port for p in prefills]


def test_internal_lb_prefill_dp_keeps_one_bootstrap_port() -> None:
    """One internal-LB server runs one bootstrap server on its rank 0 (vLLM ``data_parallel_index == 0``)."""
    backend = VLLMBackend(
        connector="mooncake",
        roles={"prefill": RoleConfig(args={"data-parallel-size": 4}), "decode": RoleConfig(args={})},
    )
    endpoints = [Endpoint("prefill", 0, ("n0",), gpu_indices=frozenset(range(4))), Endpoint("decode", 0, ("n1",))]
    processes = backend.endpoints_to_processes(
        endpoints, port_allocator=NodePortAllocator(bases={"bootstrap": 7300}), frontend_type="atomesh"
    )
    prefills = [p for p in processes if p.endpoint_mode == "prefill"]
    assert [p.bootstrap_port for p in prefills] == [7300]
    frontend = AtomeshFrontend()
    assert [frontend.worker_metrics_port(p, _runtime()) for p in prefills] == [prefills[0].http_port]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"dp-aware": True}, "dp-aware need ATOM worker endpoints"),
        ({"dp_aware_prefill_only": True}, "dp-aware-prefill-only"),
        ({"kv-events": True}, "kv-events"),
    ],
)
def test_rejects_router_features_that_need_atom_worker_endpoints(args: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _config(frontend=FrontendConfig(type="atomesh", enable_multiple_frontends=False, args=args))


def test_disabled_atom_only_router_flag_is_accepted() -> None:
    _config(frontend=FrontendConfig(type="atomesh", enable_multiple_frontends=False, args={"dp-aware": False}))


def test_rejects_vllm_kv_events() -> None:
    roles = {mode: RoleConfig(nodes=1, workers=1, gpus=1) for mode in ("prefill", "decode")}
    roles["prefill"] = replace(roles["prefill"], kv_events=True)
    with pytest.raises(ValidationError, match="drop roles.prefill.kv_events"):
        _config(roles=roles)


@pytest.mark.parametrize(("args", "port"), [(None, 29000), ({"prometheus-port": 29100}, 29100)])
def test_router_metrics_are_scraped_on_the_prometheus_listener(args: dict | None, port: int) -> None:
    assert AtomeshFrontend().frontend_metrics_port(args) == port


def test_setup_script_runs_in_the_atomesh_container() -> None:
    """A recipe can install ATOMesh into the model image with its setup script."""
    frontend = AtomeshFrontend()
    assert frontend.build_bash_preamble(SimpleNamespace(setup_script=None)) is None
    preamble = frontend.build_bash_preamble(SimpleNamespace(setup_script="atomesh-router.sh"))
    assert preamble is not None
    assert preamble.startswith("setup_script=atomesh-router.sh && ")
    assert 'bash "${script_path}"' in preamble
