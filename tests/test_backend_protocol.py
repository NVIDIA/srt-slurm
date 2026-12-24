# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every backend answers the Backend questions the stages ask; nothing duck-types a backend.

The stage mixins, schema validators, services, and dry-run read optional
features (Mooncake, failover, batched startup) through the protocol. A backend
without the feature says so with None or an empty dict, so consumers never
probe with getattr or hasattr.
"""

import inspect
import re
from dataclasses import replace
from pathlib import Path

import pytest

from srtctl.backends import (
    AtomBackend,
    Backend,
    LlamaCppBackend,
    MockerBackend,
    MooncakeKVStoreConfig,
    SGLangBackend,
    TileRTBackend,
    TokenSpeedBackend,
    TRTLLMBackend,
    VLLMBackend,
    VLLMFailoverConfig,
)
from srtctl.core.topology import Process
from srtctl.ports import MOONCAKE_MASTER_PORT

BACKENDS = [
    SGLangBackend(),
    TRTLLMBackend(),
    VLLMBackend(),
    MockerBackend(),
    TileRTBackend(),
    TokenSpeedBackend(),
    LlamaCppBackend(model_file="model.gguf"),
]
SRC = Path(__file__).resolve().parents[1] / "src" / "srtctl"
DUCK_TYPED_BACKEND = re.compile(r"\b(getattr|hasattr)\((self\.|config\.|self\.config\.)?backend\b")


def _process() -> Process:
    return Process(
        node="n0",
        gpu_indices=frozenset([0]),
        sys_port=8081,
        http_port=30000,
        endpoint_mode="agg",
        endpoint_index=0,
        node_rank=0,
    )


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda backend: backend.type)
def test_optional_features_read_as_absent_by_default(backend):
    assert backend.mooncake_kv_store is None
    assert backend.failover is None
    assert backend.get_mooncake_worker_env("10.0.0.1", "10.0.0.2") == {}
    assert backend.get_failover_environment(_process(), "12345") == {}
    assert backend.get_srun_config().sequential_node_start == 0
    assert all(not backend.is_grpc_mode(mode) for mode in ("prefill", "decode", "agg"))
    process = _process()
    assert backend.router_worker_address(process, "gateway") == (process.node, process.http_port)
    assert backend.router_worker_address(replace(process, http_port=0), "gateway") is None


def test_vllm_grpc_role_arg_selects_grpc_mode():
    from srtctl.core.schema import RoleConfig

    backend = VLLMBackend(roles={"prefill": RoleConfig(args={"grpc": True}), "decode": RoleConfig(args={})})
    assert backend.is_grpc_mode("prefill")
    assert not backend.is_grpc_mode("decode")
    assert backend.direct_worker_scheme("prefill") == "grpc"
    assert backend.direct_worker_scheme("decode") == "http"


def test_sglang_mooncake_env_reaches_workers_through_the_protocol():
    backend = SGLangBackend(mooncake_kv_store=MooncakeKVStoreConfig(env={"MOONCAKE_PROTOCOL": "rdma"}))
    env = backend.get_mooncake_worker_env("10.0.0.1", "10.0.0.2")
    assert env["MOONCAKE_MASTER"] == f"10.0.0.1:{MOONCAKE_MASTER_PORT}"
    assert env["MOONCAKE_LOCAL_HOSTNAME"] == "10.0.0.2"
    assert env["MOONCAKE_PROTOCOL"] == "rdma"


def test_vllm_failover_env_reaches_workers_through_the_protocol():
    backend = VLLMBackend(failover=VLLMFailoverConfig(shadow_engines=1, shared_dir="/dev/shm"))
    assert backend.failover is not None
    env = backend.get_failover_environment(_process(), "12345")
    assert env["ENGINE_ID"] == "0"
    assert env["GMS_SOCKET_DIR"].startswith("/dev/shm/")


def test_trtllm_batched_startup_rides_on_srun_config():
    assert TRTLLMBackend(sequential_node_start=2).get_srun_config().sequential_node_start == 2


def test_no_module_probes_a_backend_with_getattr_or_hasattr():
    offenders = [
        f"{path.relative_to(SRC.parent.parent)}:{number}"
        for path in SRC.rglob("*.py")
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if DUCK_TYPED_BACKEND.search(line)
    ]
    assert offenders == [], "read the member on Backend instead:\n" + "\n".join(offenders)


ALL_BACKENDS = [*BACKENDS, AtomBackend()]


@pytest.mark.parametrize("backend", ALL_BACKENDS, ids=lambda backend: backend.type)
@pytest.mark.parametrize("hook", ["allocate_endpoints", "endpoints_to_processes", "build_worker_command"])
def test_launch_hooks_accept_every_protocol_argument(backend, hook):
    """Stages pass every argument the base hook declares, so an override that lags behind fails at launch."""
    declared = inspect.signature(getattr(Backend, hook)).parameters
    accepted = inspect.signature(getattr(type(backend), hook)).parameters
    assert set(declared) <= set(accepted)


@pytest.mark.parametrize("backend", ALL_BACKENDS, ids=lambda backend: backend.type)
def test_only_llamacpp_pins_a_frontend_and_reports_launch_inputs(backend):
    if isinstance(backend, LlamaCppBackend):
        assert backend.required_frontend == "llamacpp"
        assert backend.required_model_files() == {"model_file": "model.gguf"}
        assert backend.launch_settings()["model_file"] == "model.gguf"
        assert backend.get_worker_preamble("agg") == 'export PATH="$PATH:/app"'
    else:
        assert backend.required_frontend is None
        assert backend.required_model_files() == {}
        assert backend.launch_settings() == {}
        assert backend.get_worker_preamble("agg") is None
    assert backend.get_metrics_path("agg") == backend.prometheus_metrics_path


LAUNCHER_LINES_THAT_MEAN_THE_ENGINE_IS_GONE = [
    "Rank0 Task exit code: 1",
    "Rank7 Task exit code: 137",
    "[TensorRT-LLM][ERROR] [executor][RANK 0] Failed to initialize executor",
]

LINES_A_HEALTHY_RUN_PRINTS = [
    "Rank0 Task exit code: 0",
    "Rank0 MPI Comm server exit code: 0",
    "Rank0 run mgmn leader node with mpi_world_size: 8",
    # Dynamo logs one of these per request the client cancels at EOS.
    "Traceback (most recent call last):",
    "RuntimeError: response stream is closed",
    # Printed on ordinary teardown.
    "[node:1] MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD",
]


@pytest.mark.parametrize("backend", ALL_BACKENDS, ids=lambda backend: backend.type)
@pytest.mark.parametrize("mode", ["prefill", "decode", "agg"])
def test_every_backend_names_its_fatal_log_patterns(backend, mode):
    patterns = backend.fatal_log_patterns(mode)
    assert isinstance(patterns, tuple)
    for pattern in patterns:
        re.compile(pattern)


@pytest.mark.parametrize(
    "backend",
    [backend for backend in ALL_BACKENDS if not isinstance(backend, TRTLLMBackend)],
    ids=lambda backend: backend.type,
)
def test_engines_whose_step_exits_with_the_engine_watch_nothing(backend):
    assert backend.fatal_log_patterns("decode") == ()
    assert backend.get_srun_config().kill_on_bad_exit is False


@pytest.mark.parametrize("mode", ["prefill", "decode", "agg"])
def test_trtllm_fatal_log_patterns_match_the_launcher_exit_line_but_not_a_clean_run(mode):
    regexes = [re.compile(pattern) for pattern in TRTLLMBackend().fatal_log_patterns(mode)]
    assert regexes, "TRT-LLM must name the lines its launcher prints when the engine dies"

    def matches(line: str) -> bool:
        return any(regex.search(line) for regex in regexes)

    for line in LAUNCHER_LINES_THAT_MEAN_THE_ENGINE_IS_GONE:
        assert matches(line), line
    for line in LINES_A_HEALTHY_RUN_PRINTS:
        assert not matches(line), line


def test_trtllm_endpoint_steps_end_when_any_task_exits_badly():
    assert TRTLLMBackend().get_srun_config().kill_on_bad_exit is True
