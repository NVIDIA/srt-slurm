# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ATOM's Mooncake Store offload filled from the ``mooncake-master`` services."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from marshmallow import ValidationError

from srtctl.backends import AtomBackend
from srtctl.core.config import resolve_config_with_defaults
from srtctl.core.schema import SrtConfig
from srtctl.core.topology import Process
from srtctl.services import ServiceLaunchContext, get_service_kind
from srtctl.services.mooncake import MooncakeMasterAddress, MooncakeView, resolve_masters

WORKER_IP = "10.0.0.20"
STORE = {"kv_connector": "mooncake_store", "kv_connector_extra_config": {"mooncake_store.protocol": "rdma"}}


def _master(name: str = "mooncake-master", **options: Any) -> dict[str, Any]:
    master: dict[str, Any] = {"name": name, "type": "mooncake-master", "placement": {"node": "head"}}
    if options:
        master["options"] = options
    return master


def _recipe(prefill: dict[str, Any] | None = None, services: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "schema": 2,
        "name": "atom-store",
        "engine": "atom",
        "model": {"path": "hf:Qwen/Qwen3-0.6B", "container": "rocm/atom:latest", "precision": "bf16"},
        "resources": {"gpu_type": "mi355x", "gpus_per_node": 8},
        "roles": {
            "prefill": {"nodes": 2, "workers": 2, "gpus": 8, **(prefill or {"args": {"extra-kv-connectors": [STORE]}})},
            "decode": {"nodes": 1, "workers": 1, "gpus": 8, "env": {"MC_NUM_QP_PER_EP": "1"}},
        },
        "frontend": {"type": "atomesh", "enable_multiple_frontends": False},
        "services": services if services is not None else [_master(store_config={"mooncake_store.load_pool_mib": 512})],
    }


def _load(data: dict[str, Any]) -> SrtConfig:
    return SrtConfig.Schema().load(resolve_config_with_defaults(copy.deepcopy(data), None))


def _pools(rails: int = 2) -> list[dict[str, Any]]:
    """One master per rail on every prefill node, each with a mooncake_client owner on that rail."""
    services: list[dict[str, Any]] = []
    for rail in range(rails):
        ports = {"rpc_port": 8700 + 3 * rail, "metadata_port": 8701 + 3 * rail, "metrics_port": 8702 + 3 * rail}
        services.append(
            {**_master(f"mc-rdma{rail}", rdma_device=f"rdma{rail}", **ports), "placement": {"node": "prefill"}}
        )
    for rail in range(rails):
        services.append(
            {
                "name": f"owner-rdma{rail}",
                "type": "mooncake-store",
                "placement": {"node": "prefill"},
                "options": {
                    "master": f"mc-rdma{rail}",
                    "client": {"port": 8720 + rail, "global_segment_size": 1 << 30},
                },
            }
        )
    return services


def _process(mode: str, node: str, index: int = 0) -> Process:
    return Process(node, frozenset(range(8)), 7500, 6100, mode, index, nixl_port=5400 + index)


def _command(backend: AtomBackend, process: Process, masters=None) -> list[str]:
    runtime = SimpleNamespace(worker_model_arg="/model", network_interface=None, mooncake_masters=masters)
    with patch("srtctl.core.slurm.get_hostname_ip", return_value=WORKER_IP):
        return backend.build_worker_command(process, [process], runtime)


def _store_connector(command: list[str]) -> dict[str, Any]:
    payload = json.loads(command[command.index("--kv-transfer-config") + 1])
    connectors = payload["connectors"] if payload["kv_connector"] == "multi" else [payload]
    return next(c for c in connectors if c["kv_connector"] == "mooncake_store")


def _masters(config: SrtConfig, ips: dict[str, str] | None = None):
    nodes = {"head": ["n0"], "prefill": ["n0", "n1"], "infra": ["n0"]}
    ips = ips or {"n0": "10.0.0.10", "n1": "10.0.0.11"}
    return resolve_masters(config, lambda service: nodes[service.effective_placement], ips.__getitem__)


def test_connector_fill_with_one_master_keeps_recipe_keys() -> None:
    recipe = copy.deepcopy(STORE)
    recipe["kv_connector_extra_config"]["mooncake_store.load_pool_mib"] = 2048
    config = _load(_recipe({"args": {"extra-kv-connectors": [recipe]}}))
    backend = config.backend
    assert isinstance(backend, AtomBackend) and backend.mooncake_kv_store is not None
    store = _store_connector(_command(backend, _process("prefill", "n1"), _masters(config)))
    assert "kv_role" not in store  # ATOM defaults it to offload
    assert store["kv_connector_extra_config"] == {
        "mooncake_store.load_pool_mib": 2048,  # the recipe wins over the master's store_config
        "mooncake_store.local_hostname": WORKER_IP,
        "mooncake_store.master": "10.0.0.10:8700",
        "mooncake_store.metadata": "http://10.0.0.10:8701/metadata",
        "mooncake_store.protocol": "rdma",
    }


def test_recipe_address_keys_get_no_address_fill() -> None:
    recipe = copy.deepcopy(STORE)
    recipe["kv_connector_extra_config"]["mooncake_store.master"] = "10.9.9.9:26051"
    recipe["kv_connector_extra_config"]["mooncake_store.metadata"] = "http://10.9.9.9:26080/metadata"
    config = _load(_recipe({"args": {"extra-kv-connectors": [recipe]}}))
    extra = _store_connector(_command(config.backend, _process("prefill", "n0"), _masters(config)))[
        "kv_connector_extra_config"
    ]
    assert extra["mooncake_store.master"] == "10.9.9.9:26051"
    assert extra["mooncake_store.local_hostname"] == WORKER_IP


def test_pools_fill_points_each_prefill_node_at_its_own_masters() -> None:
    config = _load(_recipe(services=_pools()))
    masters = _masters(config)
    for node, ip in (("n0", "10.0.0.10"), ("n1", "10.0.0.11")):
        extra = _store_connector(_command(config.backend, _process("prefill", node), masters))[
            "kv_connector_extra_config"
        ]
        assert extra["mooncake_store.pools"] == {
            "rdma0": {"master": f"{ip}:8700", "metadata": f"http://{ip}:8701/metadata"},
            "rdma1": {"master": f"{ip}:8703", "metadata": f"http://{ip}:8704/metadata"},
        }
        assert "mooncake_store.master" not in extra
    # Decode does not opt in: its command does not change, and it needs no master on its node.
    decode = _command(config.backend, _process("decode", "n2"), masters)
    assert "mooncake_store" not in decode[decode.index("--kv-transfer-config") + 1]
    assert not config.backend.reads_mooncake_masters("decode")


def test_env_fill() -> None:
    config = _load(
        _recipe(
            {"env": {"ATOM_KV_OFFLOAD": "mooncake_store", "MC_GID_INDEX": "3"}},
            [_master(store_config={"mooncake_store.protocol": "rdma"})],
        )
    )
    backend = config.backend
    view = MooncakeView(MooncakeMasterAddress("mooncake-master", "10.0.0.10", 8710, 8711))
    env = backend.get_mooncake_worker_env(view, WORKER_IP, "prefill")
    assert env == {
        "MC_NUM_QP_PER_EP": "1",
        "ATOM_KV_OFFLOAD_EXTRA_CONFIG": '{"mooncake_store.local_hostname":"10.0.0.20","mooncake_store.master":'
        '"10.0.0.10:8710","mooncake_store.metadata":"http://10.0.0.10:8711/metadata","mooncake_store.protocol":"rdma"}',
    }
    assert backend.get_mooncake_worker_env(view, WORKER_IP, "decode") == {}
    # The connector path gets the QP default only; ATOM reads no MOONCAKE_* variable.
    connector = _load(_recipe()).backend
    assert connector.get_mooncake_worker_env(view, WORKER_IP, "prefill") == {"MC_NUM_QP_PER_EP": "1"}


def test_recipe_env_wins_and_its_own_extra_config_is_not_overwritten() -> None:
    own = '{"mooncake_store.master":"h:1","mooncake_store.metadata":"http://h:2/metadata"}'
    config = _load(
        _recipe(
            {"env": {"ATOM_KV_OFFLOAD": "mooncake_store", "ATOM_KV_OFFLOAD_EXTRA_CONFIG": own, "MC_NUM_QP_PER_EP": "1"}}
        )
    )
    view = MooncakeView(MooncakeMasterAddress("mooncake-master", "10.0.0.10"))
    assert config.backend.get_mooncake_worker_env(view, WORKER_IP, "prefill") == {}


def test_schema_1_engine_block_is_accepted() -> None:
    data = _recipe({"env": {"ATOM_KV_OFFLOAD": "mooncake_store"}}, services=[])
    data["engine"] = {"type": "atom", "mooncake_kv_store": {"env": {"MC_GID_INDEX": "3"}}}
    config = _load(data)
    assert config.backend.mooncake_kv_store is not None
    view = MooncakeView(MooncakeMasterAddress("mooncake-master", "10.0.0.10"))
    env = config.backend.get_mooncake_worker_env(view, WORKER_IP, "prefill")
    assert env["MC_GID_INDEX"] == "3" and "ATOM_KV_OFFLOAD_EXTRA_CONFIG" in env


def test_no_managed_master_leaves_atom_untouched() -> None:
    config = _load(_recipe(services=[]))
    assert config.backend.mooncake_kv_store is None
    command = _command(config.backend, _process("prefill", "n0"))
    assert _store_connector(command) == STORE
    assert config.backend.get_mooncake_worker_env("10.0.0.10", WORKER_IP, "prefill") == {}


def test_master_and_store_process_env() -> None:
    config = _load(_recipe(services=_pools()))
    ctx = ServiceLaunchContext.preview(config=config)
    master = next(s for s in config.services if s.name == "mc-rdma0")
    assert get_service_kind("mooncake-master").default_environment(master, ctx) == {
        "HIP_VISIBLE_DEVICES": "-1",
        "CUDA_VISIBLE_DEVICES": "-1",
        "MC_NUM_QP_PER_EP": "1",
    }
    sglang = SrtConfig.Schema().load(
        resolve_config_with_defaults(
            {
                **_recipe(services=[_master()]),
                "engine": "sglang",
                "roles": {"agg": {"nodes": 1, "workers": 1, "gpus": 8}},
                "frontend": {"type": "sglang-router"},
            },
            None,
        )
    )
    sglang_master = next(s for s in sglang.services if s.type == "mooncake-master")
    assert (
        get_service_kind("mooncake-master").default_environment(
            sglang_master, ServiceLaunchContext.preview(config=sglang)
        )
        == {}
    )


def test_opt_ins_match_atoms_case_handling() -> None:
    # ATOM lowercases ATOM_KV_OFFLOAD and casefolds kv_connector.
    env = _load(_recipe({"env": {"ATOM_KV_OFFLOAD": " MOONCAKE_STORE"}})).backend
    assert env.mooncake_store_opt_ins("prefill") == ("env",)
    view = MooncakeView(MooncakeMasterAddress("mooncake-master", "10.0.0.10"))
    assert "ATOM_KV_OFFLOAD_EXTRA_CONFIG" in env.get_mooncake_worker_env(view, WORKER_IP, "prefill")
    mixed = {**STORE, "kv_connector": "Mooncake_Store"}
    config = _load(_recipe({"args": {"extra-kv-connectors": [mixed]}}))
    command = _command(config.backend, _process("prefill", "n0"), _masters(config))
    payload = json.loads(command[command.index("--kv-transfer-config") + 1])
    store = next(c for c in payload["connectors"] if c["kv_connector"] == "Mooncake_Store")
    assert store["kv_connector_extra_config"]["mooncake_store.master"] == "10.0.0.10:8700"
    with pytest.raises(ValidationError, match=r"roles.prefill: ATOM_KV_OFFLOAD and extra-kv-connectors"):
        _load(_recipe({"args": {"extra-kv-connectors": [mixed]}, "env": {"ATOM_KV_OFFLOAD": "MOONCAKE_STORE"}}))


def test_a_role_that_names_its_store_resolves_no_pools() -> None:
    own = {"mooncake_store.master": "10.9.9.9:26051", "mooncake_store.metadata": "http://10.9.9.9:26080/metadata"}
    connector = {**STORE, "kv_connector_extra_config": own}
    config = _load(_recipe({"args": {"extra-kv-connectors": [connector]}}, services=_pools()))
    backend = config.backend
    assert backend.reads_mooncake_masters("prefill") and not backend.reads_mooncake_pools("prefill")
    # n9 runs none of the per-node pool masters: only a role that reads the pools needs one there.
    command = _command(backend, _process("prefill", "n9"), _masters(config))
    extra = _store_connector(command)["kv_connector_extra_config"]
    assert extra["mooncake_store.master"] == "10.9.9.9:26051" and "mooncake_store.pools" not in extra
    pooled = _load(_recipe(services=_pools()))
    with pytest.raises(ValueError, match=r"prefill worker on node n9 has no local instance of the masters pooling"):
        _command(pooled.backend, _process("prefill", "n9"), _masters(pooled))
    # The env path with its own ATOM_KV_OFFLOAD_EXTRA_CONFIG: nothing to fill, no primary needed.
    env = {"ATOM_KV_OFFLOAD": "mooncake_store", "ATOM_KV_OFFLOAD_EXTRA_CONFIG": json.dumps(own)}
    backend = _load(_recipe({"env": env}, services=_pools())).backend
    assert not backend.reads_mooncake_pools("prefill")
    assert backend.get_mooncake_worker_env(MooncakeView(None), WORKER_IP, "prefill") == {"MC_NUM_QP_PER_EP": "1"}


def _schema_1(prefill: dict[str, Any], store: dict[str, Any]) -> dict[str, Any]:
    data = _recipe(prefill, services=[])
    data["engine"] = {"type": "atom", "mooncake_kv_store": store}
    return data


def _with(path: str, value: Any, data: dict[str, Any] | None = None) -> dict[str, Any]:
    data = copy.deepcopy(data or _recipe())
    *parents, last = path.split(".")
    node = data
    for part in parents:
        node = node[int(part)] if isinstance(node, list) else node.setdefault(part, {})
    node[last] = value
    return data


@pytest.mark.parametrize(
    ("data", "error"),
    [
        (
            _with("roles.prefill.env", {"ATOM_KV_OFFLOAD": "mooncake_store"}),
            r"roles.prefill: ATOM_KV_OFFLOAD and extra-kv-connectors mooncake_store are two ways",
        ),
        (
            _with(
                "roles.prefill.args",
                {"extra-kv-connectors": [STORE], "dp-load-balance": "share_cache"},
                _recipe(services=_pools()),
            ),
            r"roles.prefill: dp-load-balance share_cache needs one shared Mooncake pool",
        ),
        (
            _with(
                "roles.prefill.args",
                {"extra-kv-connectors": [STORE], "dp-load-balance": "prefix_spread"},
                _recipe(services=_pools()),
            ),
            r"roles.prefill: dp-load-balance prefix_spread needs one shared Mooncake pool",
        ),
        (
            _with("roles.decode.args", {"extra-kv-connectors": [STORE]}),
            r"roles.decode: ATOM refuses a P/D consumer with an offload tier",
        ),
        (
            _with("roles.decode.env", {"ATOM_KV_OFFLOAD": "mooncake_store", "MC_NUM_QP_PER_EP": "1"}),
            r"roles.decode: ATOM refuses a P/D consumer with an offload tier",
        ),
        (
            _with(
                "roles.prefill.args.extra-kv-connectors",
                [{"kv_connector": "mooncake_store", "kv_connector_extra_config": {"mooncake_store.protocol": "tcp"}}],
                _recipe(services=_pools()),
            ),
            r"roles.prefill: mooncake_store.pools requires protocol rdma",
        ),
        (
            _with("roles.prefill.env", {"MC_NUM_QP_PER_EP": "2"}),
            r'roles.prefill.env.MC_NUM_QP_PER_EP must be "1" with ATOM\'s Mooncake store',
        ),
        (
            _with("services.0.env", {"MC_NUM_QP_PER_EP": "2"}),
            r'services\[mooncake-master\].env.MC_NUM_QP_PER_EP must be "1"',
        ),
        (
            _schema_1({"env": {"ATOM_KV_OFFLOAD": "mooncake_store"}}, {"env": {"MC_NUM_QP_PER_EP": "4"}}),
            r'engine.mooncake_kv_store.env.MC_NUM_QP_PER_EP must be "1"',
        ),
        (
            _schema_1({"env": {"ATOM_KV_OFFLOAD": "mooncake_store"}}, {"env": {"MC_MS_AUTO_DISC": "1"}}),
            r"engine.mooncake_kv_store.env.MC_MS_AUTO_DISC=1 is refused",
        ),
        (
            _with("roles.prefill.env", {"MC_MS_AUTO_DISC": "1"}),
            r"roles.prefill.env.MC_MS_AUTO_DISC=1 is refused by ATOM's Mooncake store",
        ),
        (
            _with("services.0.options.store_config", {"mooncake_store.pool_mib": 1}),
            r"services\[mooncake-master\].options.store_config.mooncake_store.pool_mib is not a mooncake_store key",
        ),
        (
            _schema_1({"env": {"ATOM_KV_OFFLOAD": "mooncake_store"}}, {"store_config": {"mooncake_store.bogus": 1}}),
            r"^engine.mooncake_kv_store.store_config.mooncake_store.bogus is not a mooncake_store key",
        ),
        (
            _with("roles.prefill", {"nodes": 2, "workers": 2, "gpus": 8}),
            r"services\[mooncake-master\] \(type mooncake-master\): no atom role reads it",
        ),
        (
            _schema_1({"args": {}}, {}),
            r"^engine.mooncake_kv_store: no atom role reads it",
        ),
        (
            _with("services.0.options.device_names_by_gpu", ["rdma0"] * 8),
            r"services\[mooncake-master\].options.device_names_by_gpu is vLLM-only",
        ),
        (
            _recipe(services=[_master("mc-a"), _master("mc-b", rpc_port=8710, metadata_port=8711, metrics_port=8712)]),
            r"roles.prefill: engine type atom reads one Mooncake master here, and none of \(mc-a, mc-b\) is the primary",
        ),
    ],
    ids=[
        "E24",
        "E25",
        "E25-prefix_spread",
        "decode-connector",
        "decode-env",
        "E26",
        "E27-role",
        "E27-service",
        "E27-engine",
        "E28-engine",
        "E28",
        "E29",
        "E29-engine",
        "E30",
        "E30-engine",
        "E31",
        "no-primary",
    ],
)
def test_atom_load_errors(data: dict[str, Any], error: str) -> None:
    with pytest.raises((ValidationError, ValueError), match=error):
        _load(data)


def test_examples_load(tmp_path: Path) -> None:
    for name in ("atom-mooncake-store-numa", "atomesh-disagg-mooncake-pools"):
        config = SrtConfig.from_yaml(Path("examples/atom") / f"{name}.yaml")
        assert isinstance(config.backend, AtomBackend) and config.backend.mooncake_kv_store is not None


def test_dry_run_shows_each_roles_fill(capsys: pytest.CaptureFixture[str]) -> None:
    from srtctl.cli.submit import show_config_details

    show_config_details(_load(_recipe(services=_pools())))
    out = capsys.readouterr().out
    assert "mooncake_store (prefill)" in out and "mooncake_store (decode)" not in out
    assert '"<prefill_ip>:8703"' in out and "<worker_ip>" in out
