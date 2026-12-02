# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang HiCache's Mooncake client config, rendered from the mooncake-master service's ``options.store_config``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.backends import SGLangBackend
from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import SrtConfig
from srtctl.services.normalize import expand_services

STORE_CONFIG = {"metadata_server": "P2PHANDSHAKE", "protocol": "nvlink", "global_segment_size": "0gb"}


def _recipe(store_config: dict | None, prefill_args: dict | None = None, engine: str = "sglang") -> dict:
    master: dict = {"name": "mooncake-master", "type": "mooncake-master"}
    if store_config is not None:
        master["options"] = {"store_config": store_config}
    mooncake = {"disaggregation-transfer-backend": "mooncake"}
    return {
        "schema": 2,
        "name": "hicache-mooncake",
        "model": {"path": "/model", "container": "/job.sqsh", "precision": "bf16"},
        "resources": {"gpu_type": "gb300", "gpus_per_node": 4},
        "engine": engine,
        "roles": {
            "prefill": {
                "nodes": 1,
                "workers": 1,
                "gpus": 4,
                "args": {**mooncake, "hicache-storage-backend": "mooncake", **(prefill_args or {})},
            },
            "decode": {"nodes": 1, "workers": 1, "gpus": 4, "args": dict(mooncake)},
        },
        "frontend": {"type": "sglang-router"},
        "benchmark": {"type": "manual"},
        "services": [master],
    }


def _load(data: dict) -> SrtConfig:
    return SrtConfig.Schema().load(expand_services(data))


def test_hicache_roles_read_the_rendered_client_config() -> None:
    backend = _load(_recipe(STORE_CONFIG)).backend
    assert isinstance(backend, SGLangBackend)
    assert backend.hicache_mooncake_modes() == ("prefill",)
    assert backend.mooncake_store_configs("10.0.0.10", "model") == {
        "mooncake_store_config.json": {**STORE_CONFIG, "master_server_address": "10.0.0.10:8700"}
    }
    prefill = backend.get_mooncake_worker_env("10.0.0.10", "10.0.0.11", "prefill")
    assert prefill["SGLANG_HICACHE_MOONCAKE_CONFIG_PATH"] == "/logs/mooncake_store_config.json"
    # The rest of the worker env is unchanged: the file adds no MOONCAKE_PROTOCOL, which PD transfer also reads.
    assert prefill["MOONCAKE_LOCAL_HOSTNAME"] == "10.0.0.11"
    assert prefill["MOONCAKE_MASTER"] == "10.0.0.10:8700"
    assert "MOONCAKE_PROTOCOL" not in prefill
    decode = backend.get_mooncake_worker_env("10.0.0.10", "10.0.0.12", "decode")
    assert "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH" not in decode


def test_master_address_is_always_the_managed_master() -> None:
    backend = _load(_recipe({**STORE_CONFIG, "master_server_address": "elsewhere:1"})).backend
    assert isinstance(backend, SGLangBackend)
    assert backend.build_mooncake_store_config("10.0.0.10")["master_server_address"] == "10.0.0.10:8700"


def test_omitted_metadata_server_is_the_masters_http_metadata_server() -> None:
    # SGLang's from_file default is the P2P handshake, which cannot find segments that plain stores
    # register over HTTP; the environment path points at the master's HTTP metadata server.
    backend = _load(_recipe({"global_segment_size": "0gb"})).backend
    assert isinstance(backend, SGLangBackend)
    assert backend.build_mooncake_store_config("10.0.0.10") == {
        "global_segment_size": "0gb",
        "metadata_server": "http://10.0.0.10:8701/metadata",
        "master_server_address": "10.0.0.10:8700",
    }


def test_underscore_flag_spelling_counts() -> None:
    data = _recipe(STORE_CONFIG)
    args = data["roles"]["prefill"]["args"]
    args["hicache_storage_backend"] = args.pop("hicache-storage-backend")
    backend = _load(data).backend
    assert isinstance(backend, SGLangBackend)
    assert backend.hicache_mooncake_modes() == ("prefill",)


def test_without_store_config_sglang_keeps_reading_the_environment() -> None:
    backend = _load(_recipe(None)).backend
    assert isinstance(backend, SGLangBackend)
    assert backend.mooncake_store_configs("10.0.0.10", "model") == {}
    assert "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH" not in backend.get_mooncake_worker_env("10.0.0.10", "x", "prefill")


def test_store_config_no_worker_reads_is_refused() -> None:
    data = _recipe(STORE_CONFIG)
    del data["roles"]["prefill"]["args"]["hicache-storage-backend"]
    with pytest.raises(ValidationError, match="sets options.store_config, but no sglang worker reads it"):
        _load(data)


def test_store_config_with_an_external_master_is_refused() -> None:
    # The rendered file would name the job's infra node, where an external master does not run.
    data = _recipe({"global_segment_size": "0gb"})
    data["services"][0]["external"] = "192.0.2.5:8700"
    with pytest.raises(ValidationError, match="external mooncake-master is not supported with options.store_config"):
        _load(data)
    # Without store_config, a role may point SGLANG_HICACHE_MOONCAKE_CONFIG_PATH at its own file.
    data = _recipe(None)
    data["services"][0]["external"] = "192.0.2.5:8700"
    data["roles"]["prefill"]["env"] = {"SGLANG_HICACHE_MOONCAKE_CONFIG_PATH": "/data/mooncake.json"}
    assert isinstance(_load(data).backend, SGLangBackend)


def test_tokenspeed_refuses_store_config() -> None:
    data = _recipe(STORE_CONFIG, engine="tokenspeed")
    data["roles"]["prefill"]["args"] = {"disaggregation-transfer-backend": "mooncake"}
    with pytest.raises(ValidationError, match="no tokenspeed worker reads it"):
        _load(data)


def test_per_role_store_config_stays_refused_on_sglang() -> None:
    data = _recipe(STORE_CONFIG)
    data["roles"]["prefill"]["mooncake_store_config"] = {"global_segment_size": "8gb"}
    with pytest.raises(ValidationError, match="the HiCache client config in the mooncake-master service's"):
        _load(data)


def test_orchestrator_writes_the_client_config(tmp_path: Path) -> None:
    config = _load(_recipe(STORE_CONFIG))
    runtime = RuntimeContext(
        job_id="1",
        run_name="hicache-mooncake",
        nodes=Nodes(head="n0", bench="n0", infra="n0", worker=("n0", "n1")),
        head_node_ip="10.0.0.10",
        infra_node_ip="10.0.0.10",
        log_dir=tmp_path,
        model_path=Path("/model"),
        container_image=Path("/job.sqsh"),
        gpus_per_node=4,
        network_interface="eth0",
        container_mounts={},
        environment={},
    )
    SweepOrchestrator(config=config, runtime=runtime)._write_mooncake_store_config()
    written = json.loads((tmp_path / "mooncake_store_config.json").read_text())
    assert written == {**STORE_CONFIG, "master_server_address": "10.0.0.10:8700"}


def test_example_recipe_loads_with_both_halves() -> None:
    example = Path(__file__).resolve().parent.parent / "examples" / "features" / "mooncake-egm-store.yaml"
    config = _load(yaml.safe_load(example.read_text()))
    assert isinstance(config.backend, SGLangBackend)
    assert config.backend.hicache_mooncake_modes() == ("prefill",)
    store = next(s for s in config.services if s.name == "decode-dram")
    assert store.options["egm"]["lend_gib_per_socket"] == 400
