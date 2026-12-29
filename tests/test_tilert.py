# SPDX-FileCopyrightText: Copyright (c) 2026 SemiAnalysis LLC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the role dispatch and TileRT wire-facing launch contract."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from marshmallow import ValidationError

from srtctl._toml import tomllib
from srtctl.backends.tilert import TileRTBackend
from srtctl.benchmarks.sa_bench import SABenchRunner
from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.core.config import resolve_config_with_defaults
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import SrtConfig
from srtctl.frontends import TileRTRouterFrontend


def _recipe() -> dict:
    data = yaml.safe_load(Path("examples/tilert/glm5-rocm-mooncake-disagg.yaml").read_text())
    data["model"]["path"] = "/models/GLM-5.3"
    data["model"]["container"] = "decode-image"
    data["roles"]["prefill"]["container"] = "prefill-image"
    data["roles"]["decode"]["container"] = "decode-image"
    return data


def _load(data: dict) -> SrtConfig:
    return SrtConfig.Schema().load(
        resolve_config_with_defaults(
            data,
            {
                "containers": {"decode-image": "/images/decode.sqsh", "prefill-image": "/images/prefill.sqsh"},
            },
        )
    )


def _orchestrator(config: SrtConfig, tmp_path: Path, nodes: tuple[str, ...]) -> SweepOrchestrator:
    return SweepOrchestrator(
        config,
        RuntimeContext(
            job_id="7",
            run_name=config.name,
            nodes=Nodes(head=nodes[0], bench=nodes[0], infra=nodes[0], worker=nodes),
            head_node_ip="10.0.0.1",
            infra_node_ip="10.0.0.1",
            log_dir=tmp_path,
            model_path=Path("/models/GLM-5.3"),
            container_image=Path(config.model.container),
            container_mounts={tmp_path: Path("/logs")},
            gpus_per_node=8,
            network_interface=None,
            visible_devices_env="ROCR_VISIBLE_DEVICES",
        ),
    )


def _flag(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def test_mixed_workers_use_concrete_engines_images_and_gpu_masks(tmp_path: Path) -> None:
    data = _recipe()
    data["roles"]["prefill"]["gpus"] = 4
    data["roles"]["prefill"]["args"]["tensor-parallel-size"] = 4
    data["roles"]["prefill"]["engine"] = {"type": "vllm", "set_visible_devices": True}
    data["roles"]["decode"].update(nodes="colocate", gpus=4)
    config = _load(data)
    orchestrator = _orchestrator(config, tmp_path, ("n0",))
    with (
        patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as srun,
    ):
        orchestrator.start_all_workers()
    prefill, decode = [call.kwargs for call in srun.call_args_list]
    assert prefill["container_image"] == "/images/prefill.sqsh"
    assert decode["container_image"] == "/images/decode.sqsh"
    assert prefill["env_to_set"]["ROCR_VISIBLE_DEVICES"] == "0,1,2,3"
    assert decode["env_to_set"]["ROCR_VISIBLE_DEVICES"] == "4,5,6,7"
    assert prefill["env_to_set"]["VLLM_ROCM_USE_AITER"] == "1"
    assert "VLLM_ROCM_USE_AITER" not in decode["env_to_set"]
    assert decode["env_to_set"]["GLM5_AR_N"] == "2"
    assert "GLM5_AR_N" not in prefill["env_to_set"]
    for worker in (prefill, decode):
        assert not {
            "DYN_LOG",
            "DYN_REQUEST_PLANE",
            "DYN_SYSTEM_PORT",
            "DYN_EVENT_PLANE",
            "DYN_SKIP_SGLANG_LOG_FORMATTING",
            "ETCD_ENDPOINTS",
            "NATS_SERVER",
        }.intersection(worker["env_to_set"])
    assert not any(key.startswith("DYN_") for key in decode["env_to_set"])
    assert prefill["command"][:3] == ["vllm", "serve", "/model"]
    assert decode["command"][:3] == ["python", "-m", "tilert.pd_vllm.decode_server"]
    transfer = json.loads(_flag(prefill["command"], "--kv-transfer-config"))
    assert transfer["kv_connector"] == "TileRTConnector"
    assert transfer["kv_connector_extra_config"]["tilert_transport"] == "mooncake"
    assert _flag(decode["command"], "--transport") == "mooncake"
    assert _flag(decode["command"], "--model-weights-dir") == "/models/GLM-5.3-tilert-tp8"
    assert "--with-mtp" in decode["command"]
    assert _flag(prefill["command"], "--port") != _flag(decode["command"], "--http-port")
    assert _flag(decode["command"], "--ctrl-port") != _flag(decode["command"], "--http-port")


def test_router_advertises_all_decode_control_ports(tmp_path: Path) -> None:
    data = _recipe()
    data["roles"]["decode"].update(nodes=2, workers=2)
    config = _load(data)
    orchestrator = _orchestrator(config, tmp_path, ("p0", "d0", "d1"))
    frontend = TileRTRouterFrontend()
    hosts = {"p0": "10.0.0.10", "d0": "10.0.0.11", "d1": "10.0.0.12"}
    with patch("srtctl.frontends.static_router.get_hostname_ip", side_effect=lambda node, _: hosts[node]):
        workers = frontend.collect_workers(config.backend, orchestrator.backend_processes)
        health = frontend.get_backend_health_urls(config.backend, orchestrator.backend_processes)
    command = frontend.build_router_command(workers, "0.0.0.0", 8000, config.backend)
    command.extend(frontend.get_frontend_args_list(config.frontend.args))
    assert _flag(command, "--model-path") == "/model"
    prefill = next(p for p in orchestrator.backend_processes if p.endpoint_mode == "prefill")
    assert _flag(command, "--vllm-url") == f"http://10.0.0.10:{prefill.http_port}"
    assert command.count("--decode") == 1
    decode_specs = command[command.index("--decode") + 1 : command.index("--host")]
    assert decode_specs == [
        f"{hosts[p.node]}:{p.nixl_port}:{p.http_port}"
        for p in orchestrator.backend_processes
        if p.endpoint_mode == "decode"
    ]
    assert set(health) == {f"http://{hosts[p.node]}:{p.http_port}/health" for p in orchestrator.backend_processes}
    for process in orchestrator.backend_processes:
        assert frontend.worker_metrics_port(process, orchestrator.runtime) == process.http_port


def test_decode_spanning_nodes_requires_multi_node_launch() -> None:
    data = _recipe()
    data["roles"]["decode"].update(nodes=2, gpus=16)
    with pytest.raises(ValidationError, match="unless roles.decode.engine.multi_node_launch is set"):
        _load(data)


@pytest.mark.parametrize("launch", ["node-env", "torchrun"])
def test_multi_node_decode_rejects_a_partial_node(launch) -> None:
    data = _recipe()
    data["resources"]["gpus_per_node"] = 4
    data["roles"]["decode"].update(nodes=2, gpus=6)
    data["roles"]["decode"]["engine"] = {"type": "tilert", "multi_node_launch": launch}
    with pytest.raises(ValidationError, match="whole-node multi-node workers"):
        _load(data)


@pytest.mark.parametrize(
    "launch,expected",
    [
        (
            "node-env",
            lambda rank, rdzv: [
                "env",
                "TILERT_PD_NNODES=2",
                f"TILERT_PD_NODE_RANK={rank}",
                f"TILERT_PD_RDZV={rdzv}",
                "python",
                "-m",
                "tilert.pd_vllm.decode_server",
            ],
        ),
        (
            "torchrun",
            lambda rank, rdzv: [
                "torchrun",
                "--nnodes",
                "2",
                "--nproc-per-node",
                "8",
                "--node-rank",
                str(rank),
                "--master-addr",
                rdzv.split(":")[0],
                "--master-port",
                rdzv.split(":")[1],
                "-m",
                "tilert.pd_vllm.decode_server",
            ],
        ),
    ],
)
def test_multi_node_decode_launches_every_node_and_routes_the_first(tmp_path: Path, launch, expected) -> None:
    data = _recipe()
    data["roles"]["decode"].update(nodes=2, gpus=16)
    data["roles"]["decode"]["engine"] = {"type": "tilert", "multi_node_launch": launch}
    config = _load(data)
    orchestrator = _orchestrator(config, tmp_path, ("p0", "d0", "d1"))
    hosts = {"p0": "10.0.0.10", "d0": "10.0.0.11", "d1": "10.0.0.12"}
    with (
        patch("srtctl.core.slurm.get_hostname_ip", side_effect=lambda node, _=None: hosts[node]),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as srun,
    ):
        orchestrator.start_all_workers()
    decodes = [p for p in orchestrator.backend_processes if p.endpoint_mode == "decode"]
    assert [p.node for p in decodes] == ["d0", "d1"]
    assert decodes[0].dist_init_port == decodes[1].dist_init_port
    assert all(p.http_port > 0 for p in decodes)
    rdzv = f"10.0.0.11:{decodes[0].dist_init_port}"
    commands = [call.kwargs["command"] for call in srun.call_args_list][1:]
    for rank, command in enumerate(commands):
        assert command[: len(expected(rank, rdzv))] == expected(rank, rdzv)

    frontend = TileRTRouterFrontend()
    with patch("srtctl.frontends.static_router.get_hostname_ip", side_effect=lambda node, _: hosts[node]):
        workers = frontend.collect_workers(config.backend, orchestrator.backend_processes)
        health = frontend.get_backend_health_urls(config.backend, orchestrator.backend_processes)
    command = frontend.build_router_command(workers, "0.0.0.0", 8000, config.backend)
    decode_specs = command[command.index("--decode") + 1 : command.index("--host")]
    assert decode_specs == [f"10.0.0.11:{decodes[0].nixl_port}:{decodes[0].http_port}"]
    assert f"http://10.0.0.12:{decodes[1].http_port}/health" not in health
    with patch("srtctl.core.telemetry.get_hostname_ip", side_effect=lambda node, _: hosts[node]):
        tachometer_config = tomllib.loads(orchestrator.tachometer_config_text())
    decode_targets = {
        endpoint["name"]: endpoint["url"]
        for endpoint in tachometer_config["endpoints"]
        if endpoint["name"].startswith("backend_decode")
    }
    assert decode_targets == {"backend_decode0_rank0": "http://10.0.0.11:6100/metrics"}


def test_router_joins_every_prefill_url(tmp_path: Path) -> None:
    data = _recipe()
    data["roles"]["prefill"].update(nodes=2, workers=2)
    config = _load(data)
    orchestrator = _orchestrator(config, tmp_path, ("p0", "p1", "d0"))
    frontend = TileRTRouterFrontend()
    hosts = {"p0": "10.0.0.10", "p1": "10.0.0.13", "d0": "10.0.0.11"}
    with patch("srtctl.frontends.static_router.get_hostname_ip", side_effect=lambda node, _: hosts[node]):
        workers = frontend.collect_workers(config.backend, orchestrator.backend_processes)
    command = frontend.build_router_command(workers, "0.0.0.0", 8000, config.backend)
    prefills = [p for p in orchestrator.backend_processes if p.endpoint_mode == "prefill"]
    urls = ",".join(f"http://{hosts[p.node]}:{p.http_port}" for p in prefills)
    assert _flag(command, "--vllm-url") == urls
    assert command[:2] == ["env", f"TILERT_ROUTER_P_URLS={urls}"]


def test_benchmark_model_matches_prefill_without_a_decode_alias(tmp_path: Path) -> None:
    data = _recipe()
    data["roles"]["prefill"]["args"]["served-model-name"] = "org/model-alias"
    data["benchmark"] = {"type": "sa-bench", "isl": 128, "osl": 128, "concurrencies": "1"}
    config = _load(data)
    orchestrator = _orchestrator(config, tmp_path, ("p0", "d0"))
    command = SABenchRunner().build_command(config, orchestrator.runtime)
    assert command[8] == "org/model-alias"


def test_conflicting_decode_model_alias_is_rejected():
    data = _recipe()
    data["roles"]["decode"]["engine"] = {"type": "tilert", "served_model_name": "wrong-model"}
    with pytest.raises(ValidationError, match="must match the prefill"):
        _load(data)


@pytest.mark.parametrize(
    "prefill,decode,frontend,message",
    [
        ("sglang", "tilert", "tilert-router", "requires vLLM prefill"),
        ("vllm", "vllm", "tilert-router", "requires a TileRT decode engine"),
        ("vllm", "tilert", "vllm-router", "requires backend.type: vllm"),
        ("vllm", "tilert", "dynamo", "engine.dynamo must configure"),
    ],
)
def test_unsupported_engine_frontend_pairing_fails_at_load(prefill, decode, frontend, message):
    data = _recipe()
    data["roles"]["prefill"]["engine"] = prefill
    data["roles"]["decode"]["engine"] = decode
    data["frontend"]["type"] = frontend
    with pytest.raises(ValidationError, match=message):
        _load(data)


def _dynamo_recipe() -> dict:
    """The one role-engine shape the Dynamo frontend supports: vLLM prefill, TileRT decode."""
    data = _recipe()
    data["roles"]["prefill"]["engine"] = {"type": "vllm", "dp_launch_mode": "per_node"}
    data["roles"]["decode"]["engine"] = {
        "type": "tilert",
        "multi_node_launch": "node-env",
        "dynamo": {
            "front_procs": 16,
            "registration_env": {"TILERT_EP_DYN_MODEL_NAME": "org/model", "TILERT_EP_DYN_MODEL_PATH": "/model"},
        },
    }
    data["dynamo"] = {"install": True, "source": {"wheel": "1.7.0"}}
    data["frontend"] = {"type": "dynamo", "enable_multiple_frontends": False}
    return data


def test_dynamo_frontend_loads_the_vllm_prefill_tilert_decode_pairing(tmp_path: Path) -> None:
    config = _load(_dynamo_recipe())
    assert config.frontend.type == "dynamo"
    assert config.backend_for_role("prefill").type == "vllm"
    assert config.backend_for_role("decode").type == "tilert"
    assert config.backend_for_role("decode").dynamo_decode_registrations(1) == 16


def test_dynamo_registration_env_is_injected_and_the_role_env_wins() -> None:
    data = _dynamo_recipe()
    data["roles"]["decode"]["env"] = {"TILERT_EP_DYN_MODEL_NAME": "org/other"}
    config = _load(data)
    env = config.backend_for_role("decode").get_environment_for_mode("decode")
    # The release reads no srtctl-owned registration switch, so only its own variables
    # are injected; roles.decode.env overrides every one of them.
    assert env == {"TILERT_EP_DYN_MODEL_NAME": "org/other", "TILERT_EP_DYN_MODEL_PATH": "/model"}
    assert config.backend_for_role("decode").get_environment_for_mode("prefill") == {}


def test_dynamo_registration_env_stays_off_without_the_block() -> None:
    backend = TileRTBackend()
    assert backend.get_environment_for_mode("decode") == {}
    assert backend.dynamo_decode_registrations(4) == 4


def test_dynamo_registration_block_needs_a_dynamo_frontend() -> None:
    data = _dynamo_recipe()
    data["frontend"] = {"type": "tilert-router", "enable_multiple_frontends": False}
    with pytest.raises(ValidationError, match="needs frontend.type: dynamo"):
        _load(data)


def test_dynamo_frontend_rejects_a_non_vllm_prefill_engine() -> None:
    data = _dynamo_recipe()
    data["roles"]["prefill"]["engine"] = "sglang"
    with pytest.raises(ValidationError, match="vLLM prefill engine and a TileRT decode engine"):
        _load(data)


def test_dynamo_frontend_rejects_the_job_wide_sidecar_mode() -> None:
    data = _dynamo_recipe()
    data["dynamo"]["sidecar"] = True
    with pytest.raises(ValidationError, match="Dynamo sidecars"):
        _load(data)


def _dynamo_handoff_recipe() -> dict:
    """The Dynamo pairing with the release's MultiConnector: the TileRT connector plus a CPU tier."""
    data = _dynamo_recipe()
    data["roles"]["decode"].update(nodes=2, gpus=16)
    data["roles"]["prefill"]["args"]["kv-transfer-config"] = json.dumps(
        {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "TileRTOfficialConnector",
                        "kv_connector_module_path": "tilert.pd_vllm.official_connector",
                        "kv_role": "kv_producer",
                        "kv_connector_extra_config": {"tilert_model": "dsv41", "tilert_transport": "nvlink"},
                    },
                    {"kv_connector": "SimpleCPUOffloadConnector", "kv_role": "kv_both"},
                ]
            },
        }
    )
    return data


def test_dynamo_prefill_connector_is_bound_to_the_decode_leader(tmp_path: Path) -> None:
    config = _load(_dynamo_handoff_recipe())
    orchestrator = _orchestrator(config, tmp_path, ("p0", "d0", "d1"))
    hosts = {"p0": "10.0.0.10", "d0": "10.0.0.11", "d1": "10.0.0.12"}
    with (
        patch("srtctl.core.slurm.get_hostname_ip", side_effect=lambda node, _=None: hosts[node]),
        patch("srtctl.cli.mixins.worker_stage.get_hostname_ip", side_effect=lambda node, _=None: hosts[node]),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as srun,
    ):
        orchestrator.start_all_workers()
    calls = [call.kwargs for call in srun.call_args_list]
    (prefill,) = [c for c in calls if c["nodelist"] == ["p0"]]
    leader = next(c for c in calls if c["nodelist"] == ["d0"])
    # The pairing's prefill starts through the release's Dynamo entry, which registers the
    # TileRT connector names with Dynamo and then runs dynamo.vllm's worker unchanged.
    assert prefill["command"][:3] == ["python3", "-m", "tilert.pd_vllm.dynamo_prefill"]
    assert "dynamo.vllm" not in prefill["command"]
    transfer = json.loads(_flag(prefill["command"], "--kv-transfer-config"))
    tilert, offload = transfer["kv_connector_extra_config"]["connectors"]
    assert tilert["kv_connector_extra_config"] == {
        "tilert_model": "dsv41",
        "tilert_transport": "nvlink",
        "tilert_host": "10.0.0.11",  # the decode worker's first node, not the prefill's or the second
        "tilert_ctrl_port": int(_flag(leader["command"], "--ctrl-port")),
        "tilert_dynamo": True,  # the connector's Dynamo handoff, switched on by the pairing alone
    }
    assert offload == {"kv_connector": "SimpleCPUOffloadConnector", "kv_role": "kv_both"}


@pytest.mark.parametrize(
    "key, value",
    [("tilert_host", "10.0.0.99"), ("tilert_ctrl_port", 5556), ("tilert_dynamo", True)],
)
def test_dynamo_prefill_connector_rejects_a_recipe_handoff_target(key: str, value: object) -> None:
    data = _dynamo_handoff_recipe()
    transfer = json.loads(data["roles"]["prefill"]["args"]["kv-transfer-config"])
    transfer["kv_connector_extra_config"]["connectors"][0]["kv_connector_extra_config"][key] = value
    data["roles"]["prefill"]["args"]["kv-transfer-config"] = json.dumps(transfer)
    with pytest.raises(ValidationError, match=f"sets {key}: srtctl binds"):
        _load(data)


def test_dynamo_prefill_needs_one_tilert_connector() -> None:
    data = _dynamo_handoff_recipe()
    data["roles"]["prefill"]["args"]["kv-transfer-config"] = json.dumps(
        {"kv_connector": "SimpleCPUOffloadConnector", "kv_role": "kv_both"}
    )
    with pytest.raises(ValidationError, match="exactly one TileRT connector"):
        _load(data)


def test_dynamo_prefill_binds_null_connector_extra_config(tmp_path: Path) -> None:
    data = _dynamo_recipe()
    args = data["roles"]["prefill"]["args"]
    transfer = json.loads(args["kv-transfer-config"])
    transfer["kv_connector_extra_config"] = None
    args["kv-transfer-config"] = json.dumps(transfer)
    orchestrator = _orchestrator(_load(data), tmp_path, ("p0", "d0"))
    prefill = orchestrator.backend_processes[0]
    command = ["python3", "-m", "dynamo.vllm", "--kv-transfer-config", json.dumps(transfer)]
    with patch("srtctl.cli.mixins.worker_stage.get_hostname_ip", return_value="10.0.0.11"):
        bound = orchestrator._bind_tilert_prefill_handoff(prefill, command)
    assert json.loads(_flag(bound, "--kv-transfer-config"))["kv_connector_extra_config"] == {
        "tilert_host": "10.0.0.11",
        "tilert_ctrl_port": orchestrator.backend_processes[1].nixl_port,
        "tilert_dynamo": True,
    }


def test_dynamo_prefill_rejects_non_object_connector_extra_config() -> None:
    data = _dynamo_recipe()
    args = data["roles"]["prefill"]["args"]
    transfer = json.loads(args["kv-transfer-config"])
    transfer["kv_connector_extra_config"] = []
    args["kv-transfer-config"] = json.dumps(transfer)
    with pytest.raises(ValidationError, match="kv_connector_extra_config must be an object or null"):
        _load(data)


def test_dynamo_tilert_decode_is_one_worker() -> None:
    data = _dynamo_handoff_recipe()
    data["roles"]["decode"].update(nodes=4, workers=2)
    with pytest.raises(ValidationError, match="one decode worker"):
        _load(data)


def _vllm_dynamo_recipe() -> dict:
    """A vLLM prefill/decode job under the Dynamo frontend without role-specific engines.

    Both roles run the shared vLLM engine (the decode is not a TileRT worker), so this is the
    in-process registration shape every other Dynamo vLLM recipe uses.
    """
    data = _recipe()
    data["roles"]["prefill"].pop("engine")
    data["roles"]["decode"].pop("engine")
    data["engine"] = {"type": "vllm"}
    data["dynamo"] = {"install": True, "source": {"wheel": "1.7.0"}}
    data["frontend"] = {"type": "dynamo", "enable_multiple_frontends": False}
    return data


def test_a_vllm_prefill_with_a_non_tilert_decode_keeps_dynamo_vllm(tmp_path: Path) -> None:
    """Only the TileRT pairing swaps the prefill's entry module.

    A vLLM prefill whose decode is not a TileRT Dynamo worker (here: the shared vLLM engine on
    both roles) keeps ``python3 -m dynamo.vllm`` and its kv-transfer-config untouched.
    """
    config = _load(_vllm_dynamo_recipe())
    orchestrator = _orchestrator(config, tmp_path, ("p0", "d0"))
    with (
        patch("srtctl.core.slurm.get_hostname_ip", return_value="10.0.0.1"),
        patch("srtctl.cli.mixins.worker_stage.get_hostname_ip", return_value="10.0.0.1"),
        patch("srtctl.cli.mixins.worker_stage.start_srun_process") as srun,
    ):
        orchestrator.start_all_workers()
    calls = [call.kwargs for call in srun.call_args_list]
    (prefill,) = [c for c in calls if c["nodelist"] == ["p0"]]
    assert prefill["command"][:3] == ["python3", "-m", "dynamo.vllm"]
    transfer = json.loads(_flag(prefill["command"], "--kv-transfer-config"))
    assert "tilert_host" not in transfer["kv_connector_extra_config"]
    assert "tilert_dynamo" not in transfer["kv_connector_extra_config"]


def test_chaos_main_alias_follows_the_dynamo_prefill_entry() -> None:
    """The chaos ``main`` alias targets the module the prefill actually runs.

    The pairing's prefill runs the release's Dynamo entry instead of ``python3 -m
    dynamo.vllm`` (see test_dynamo_prefill_connector_is_bound_to_the_decode_leader), so the
    vLLM backend's default ``main`` pattern must follow it; every other vLLM recipe keeps it.
    """
    from srtctl.chaos.actions import _resolve_process_pattern
    from srtctl.core.schema import ChaosEventConfig

    event = ChaosEventConfig(type="kill", role="prefill", workers=0, process="main")
    assert _resolve_process_pattern(event, SimpleNamespace(config=_load(_dynamo_recipe()))) == (
        "tilert.pd_vllm.dynamo_prefill"
    )
    assert _resolve_process_pattern(event, SimpleNamespace(config=_load(_vllm_dynamo_recipe()))) == "dynamo.vllm"


def test_dynamo_role_engines_accept_a_cpu_power_exporter() -> None:
    """The exporter-port check expands each role with its own engine.

    A recipe with per-role engines under the Dynamo frontend used to fail this check with
    "TileRT serves decode workers only": it asked the serving decode engine to expand the
    prefill endpoints too. The expansion now goes through the same role-aware path the
    runtime uses.
    """
    data = _dynamo_recipe()
    data["telemetry"] = {
        "enabled": True,
        "required": False,
        "cpu_power_exporter": {"port": 9405, "source": "acpi"},
    }
    config = _load(data)
    assert config.telemetry.cpu_power_exporter is not None
    assert config.telemetry.cpu_power_exporter.port == 9405


def test_decode_cannot_override_allocated_listener(tmp_path: Path) -> None:
    data = _recipe()
    data["roles"]["decode"]["args"]["ctrl-port"] = 8000
    config = _load(data)
    orchestrator = _orchestrator(config, tmp_path, ("p0", "d0"))
    process = orchestrator.backend_processes[-1]
    with pytest.raises(ValueError, match="owned by srtctl"):
        config.backend_for_role("decode").build_worker_command(process, [process], orchestrator.runtime)


def test_router_setup_runs_before_launch_and_failure_stops_launch(tmp_path: Path) -> None:
    setup = tmp_path / "router setup.sh"
    setup.write_text('printf "installed\\n"\nexit "${SETUP_RC:-0}"\n')
    data = _recipe()
    data["setup_script"] = str(setup)
    preamble = TileRTRouterFrontend().build_bash_preamble(_load(data))
    command = f'{preamble} && printf "launched\\n"'
    result = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=False)
    assert result.returncode == 0
    assert result.stdout == "installed\nlaunched\n"
    failed = subprocess.run(
        ["bash", "-c", f"export SETUP_RC=7; {command}"], capture_output=True, text=True, check=False
    )
    assert failed.returncode == 7
    assert failed.stdout == "installed\n"


def test_rust_front_wraps_the_router_and_is_not_a_router_flag(tmp_path: Path) -> None:
    data = _recipe()
    data["frontend"].setdefault("args", {})["rust-front"] = True
    config = _load(data)
    orchestrator = _orchestrator(config, tmp_path, ("p0", "d0"))
    frontend = TileRTRouterFrontend()
    hosts = {"p0": "10.0.0.10", "d0": "10.0.0.11"}
    with patch("srtctl.frontends.static_router.get_hostname_ip", side_effect=lambda node, _: hosts[node]):
        workers = frontend.collect_workers(config.backend, orchestrator.backend_processes)
    plain = frontend.build_router_command(workers, "0.0.0.0", 8000, config.backend)
    assert plain[2:5] == ["python", "-m", "tilert.pd_vllm.pd_router"]
    frontend.rust_front = True
    command = frontend.build_router_command(workers, "0.0.0.0", 8000, config.backend)
    command.extend(frontend.get_frontend_args_list(config.frontend.args))
    assert command[2:8] == ["python", "-m", "tilert.pd_vllm.rs_front_sup", "python", "-m", "tilert.pd_vllm.pd_router"]
    assert command[:2] == plain[:2]
    assert command[5 : 3 + len(plain)] == plain[2:]
    assert "--rust-front" not in command
    assert _flag(command, "--port") == "8000"


SUPERVISOR = ["python", "-m", "tilert.pd_vllm.rs_front_sup"]
ROUTER = ["python", "-m", "tilert.pd_vllm.pd_router"]


def _start_router(data: dict, tmp_path: Path) -> tuple[list[str], list]:
    """The command `start_frontends` hands to srun for this recipe (`start_process` is the seam), and its processes."""
    config = _load(data)
    orchestrator = _orchestrator(config, tmp_path, ("p0", "d0"))
    hosts = {"p0": "10.0.0.10", "d0": "10.0.0.11"}
    with (
        patch("srtctl.frontends.static_router.get_hostname_ip", side_effect=lambda node, _: hosts[node]),
        patch("srtctl.frontends.static_router.wait_for_http_endpoints", return_value=True),
        patch.object(TileRTRouterFrontend, "start_process", return_value=MagicMock()) as start,
    ):
        processes = TileRTRouterFrontend().start_frontends(
            SimpleNamespace(frontend_nodes=["p0"], frontend_port=8000),
            orchestrator.runtime,
            config,
            config.backend,
            orchestrator.backend_processes,
        )
    return start.call_args.kwargs["command"], processes


@pytest.mark.parametrize("args,wrapped", [({"rust-front": True}, True), ({"rust-front": False}, False), ({}, False)])
def test_recipe_rust_front_selects_the_launched_router_command(tmp_path: Path, args, wrapped) -> None:
    """The recipe key, not a hand-set attribute, decides whether the launched router runs under the supervisor."""
    data = _recipe()
    data["frontend"].setdefault("args", {}).update(args)
    command, _ = _start_router(data, tmp_path)
    assert command[0] == "env" and command[1].startswith("TILERT_ROUTER_P_URLS=http://10.0.0.10:")
    expected = SUPERVISOR + ROUTER if wrapped else ROUTER
    assert command[2 : 2 + len(expected)] == expected
    assert "--rust-front" not in command
    # rs_front_sup exits with "the router command has no --port" unless the wrapped command carries one.
    assert command[command.index("--port") + 1] == "8000"


@pytest.mark.parametrize("key", ["rust-front", "rust_front", "--rust-front"])
@pytest.mark.parametrize("value", ["yes", "true", 1, 0, None])
def test_rust_front_rejects_a_non_boolean_under_every_key_spelling(key, value) -> None:
    """A non-boolean must not load under a spelling the launcher would then ignore."""
    data = _recipe()
    data["frontend"].setdefault("args", {})[key] = value
    with pytest.raises(ValidationError, match="rust-front must be true or false"):
        _load(data)


@pytest.mark.parametrize("key", ["vllm-url", "vllm_url", "--vllm-url", "decode", "host", "port", "--port"])
def test_frontend_args_cannot_override_a_router_argument_srtctl_manages(key) -> None:
    """srtctl builds --vllm-url, --decode, --host and --port from the topology; a recipe value would be a second copy."""
    data = _recipe()
    data["frontend"].setdefault("args", {})[key] = "x"
    with pytest.raises(ValidationError, match="cannot override srtctl-managed TileRT router argument"):
        _load(data)


def test_rust_front_spelled_with_an_underscore_is_not_sent_to_the_router(tmp_path: Path) -> None:
    data = _recipe()
    data["frontend"].setdefault("args", {})["rust_front"] = True
    command, _ = _start_router(data, tmp_path)
    assert "--rust-front" not in command
    assert command[2:5] == SUPERVISOR


@pytest.mark.parametrize("rust_front", [True, False])
def test_rust_front_fallback_to_the_python_router_fails_the_run(tmp_path: Path, rust_front: bool) -> None:
    """With the Rust front requested, the supervisor's FALLBACK line marks the running router failed."""
    data = _recipe()
    data["frontend"].setdefault("args", {})["rust-front"] = rust_front
    _, (router,) = _start_router(data, tmp_path)
    # Line shapes printed by the 0.2.0 supervisor (``<time> rs_front_sup <message>`` on stderr, in the router log).
    router.log_file.write_text("1763000000.100 rs_front_sup pd_stream up on :8000\n")
    assert router.scan_log_for_fatal_marker() is None
    with router.log_file.open("a") as log:
        log.write(
            "1763000300.200 rs_front_sup FALLBACK: pd_stream exited with 1; "
            "client port 8000 -> Python router :8001 (8 relay procs)\n"
        )
    marker = router.scan_log_for_fatal_marker()
    assert (marker is not None) is rust_front
    if marker is not None:
        assert "FALLBACK: pd_stream exited with 1" in marker[1]
