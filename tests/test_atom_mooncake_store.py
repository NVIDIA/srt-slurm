# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ATOM's Mooncake Store offload on the job's mooncake-master service."""

import copy
import json
from typing import Any

import pytest
from marshmallow import ValidationError

from srtctl.backends import AtomBackend
from srtctl.core.config import resolve_config_with_defaults
from srtctl.core.schema import SrtConfig
from tests.launch_snapshots import REPO_ROOT, render_launch_plan

INFRA_IP = "10.0.0.1"
WORKER_IP = "10.0.0.20"
EXAMPLE = REPO_ROOT / "examples" / "atom" / "atomesh-disagg-mooncake-store.yaml"


def _config(**prefill_env: str) -> dict[str, Any]:
    return {
        "schema": 2,
        "engine": "atom",
        "name": "atom-mooncake-store",
        "model": {"path": "hf:Qwen/Qwen3-0.6B", "container": "rocm/atom:latest", "precision": "bf16"},
        "resources": {"gpu_type": "mi300x", "gpus_per_node": 8},
        "roles": {
            "prefill": {"nodes": 1, "workers": 1, "env": {"ATOM_KV_OFFLOAD": "mooncake_store", **prefill_env}},
            "decode": {"nodes": 1, "workers": 1},
        },
        "frontend": {"type": "atomesh", "enable_multiple_frontends": False},
        "services": [
            {"name": "mooncake-master", "type": "mooncake-master", "options": {"store_config": {"protocol": "rdma"}}}
        ],
    }


def _load(data: dict[str, Any]) -> SrtConfig:
    return SrtConfig.Schema().load(resolve_config_with_defaults(copy.deepcopy(data), None))


def _backend(data: dict[str, Any]) -> AtomBackend:
    backend = _load(data).backend
    assert isinstance(backend, AtomBackend)
    return backend


def _extra(backend: AtomBackend, mode: str, local_hostname: str = WORKER_IP) -> dict[str, Any]:
    env = backend.get_mooncake_worker_env(INFRA_IP, local_hostname, mode)  # type: ignore[arg-type]
    return json.loads(env["ATOM_KV_OFFLOAD_EXTRA_CONFIG"])


def test_offload_role_points_at_the_service_master() -> None:
    backend = _backend(_config())

    assert backend.mooncake_store_modes() == ("prefill",)
    assert _extra(backend, "prefill") == {
        "mooncake_store.protocol": "rdma",
        "mooncake_store.local_hostname": WORKER_IP,
        "mooncake_store.master": f"{INFRA_IP}:8700",
        "mooncake_store.metadata": f"http://{INFRA_IP}:8701/metadata",
    }
    # A role without ATOM_KV_OFFLOAD gets only the shared MOONCAKE_* stamps.
    decode_env = backend.get_mooncake_worker_env(INFRA_IP, WORKER_IP, "decode")
    assert "ATOM_KV_OFFLOAD_EXTRA_CONFIG" not in decode_env
    assert decode_env["MOONCAKE_MASTER"] == f"{INFRA_IP}:8700"


def test_role_extra_config_keys_survive_and_win_over_store_config() -> None:
    user = {
        "mooncake_store.protocol": "tcp",
        "mooncake_store.rdma_devices": "rdma0,rdma1",
        "mooncake_store.local_hostname": "10.9.9.9",
        "mooncake_store.load_pool_mib": 2048,
        "unrelated.key": {"nested": True},
    }
    # Role env is templated, so literal braces are doubled in the recipe.
    escaped = json.dumps(user).replace("{", "{{").replace("}", "}}")
    backend = _backend(_config(ATOM_KV_OFFLOAD_EXTRA_CONFIG=escaped))

    assert _extra(backend, "prefill") == {
        **user,
        "mooncake_store.master": f"{INFRA_IP}:8700",
        "mooncake_store.metadata": f"http://{INFRA_IP}:8701/metadata",
    }


def test_offload_mode_is_matched_like_atom_reads_it() -> None:
    backend = _backend(_config(ATOM_KV_OFFLOAD=" Mooncake_Store "))

    assert backend.mooncake_store_modes() == ("prefill",)


def test_without_the_service_nothing_changes() -> None:
    data = _config(ATOM_KV_OFFLOAD_EXTRA_CONFIG='{{"mooncake_store.master":"127.0.0.1:26051"}}')
    del data["services"]
    backend = _backend(data)

    assert backend.mooncake_kv_store is None
    assert backend.get_mooncake_worker_env(INFRA_IP, WORKER_IP, "prefill") == {}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda d: d["roles"]["prefill"]["env"].pop("ATOM_KV_OFFLOAD"), "no ATOM role sets"),
        (
            lambda d: d["roles"]["prefill"]["env"].update(
                ATOM_KV_OFFLOAD_EXTRA_CONFIG='{{"mooncake_store.master":"127.0.0.1:26051"}}'
            ),
            r"sets \['mooncake_store.master'\]",
        ),
        (
            lambda d: d["roles"]["prefill"]["env"].update(
                ATOM_KV_OFFLOAD_EXTRA_CONFIG='{{"mooncake_store.pools":{{}}}}'
            ),
            r"sets \['mooncake_store.pools'\]",
        ),
        (lambda d: d["roles"]["prefill"]["env"].update(ATOM_KV_OFFLOAD_EXTRA_CONFIG="[1]"), "JSON object"),
        (lambda d: d["roles"]["prefill"]["env"].update(ATOM_KV_OFFLOAD_EXTRA_CONFIG="{{nope"), "not valid JSON"),
        (lambda d: d["services"][0]["options"]["store_config"].update(pools={}), "must not set 'pools'"),
        (lambda d: d["services"][0]["options"]["store_config"].update(local_hostname="x"), "local_hostname"),
        (
            lambda d: d["services"][0]["options"]["store_config"].update({"mooncake_store.protocol": "tcp"}),
            "without the 'mooncake_store.' prefix",
        ),
        (lambda d: d["services"][0].update(external="10.0.0.5:8700"), "external mooncake-master"),
    ],
)
def test_misconfigured_store_is_refused_at_load(change: Any, match: str) -> None:
    data = _config()
    change(data)

    with pytest.raises(ValidationError, match=match):
        _load(data)


def test_example_prefill_workers_share_one_master() -> None:
    """Every prefill worker of the example reads the same master, and an owner runs on each prefill node."""
    plan = render_launch_plan(EXAMPLE)
    steps = {block.split("\n", 1)[0]: block for block in plan.split("\n## ")}
    prefill = [block for name, block in steps.items() if name.startswith("prefill_")]
    owners = [block for name, block in steps.items() if name.startswith("service_store-owner")]

    assert len(prefill) == 2
    assert len(owners) == 2
    configs = []
    for block in prefill:
        line = next(line for line in block.splitlines() if "ATOM_KV_OFFLOAD_EXTRA_CONFIG:" in line)
        configs.append(json.loads(line.split("ATOM_KV_OFFLOAD_EXTRA_CONFIG:", 1)[1].strip()))
    assert {(c["mooncake_store.master"], c["mooncake_store.metadata"]) for c in configs} == {
        (configs[0]["mooncake_store.master"], configs[0]["mooncake_store.metadata"])
    }
    assert configs[0]["mooncake_store.master"].endswith(":8700")
    assert all(c["mooncake_store.load_pool_mib"] == 1024 for c in configs)
    for block in owners:
        assert f"--master_server_address={configs[0]['mooncake_store.master']}" in block
