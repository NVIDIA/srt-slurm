# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``roles:`` loads into ``SrtConfig.roles``; the topology and the engine's per-mode settings derive from it."""

from __future__ import annotations

import pytest
from marshmallow import ValidationError

from srtctl.backends import SGLangBackend
from srtctl.core.config import resolve_config_with_defaults
from srtctl.core.schema import RestartPolicy, RoleConfig, SrtConfig


def _roles_sglang_disagg() -> dict:
    return {
        "schema": 2,
        "name": "roles-test",
        "model": {"path": "/m", "container": "/c.sqsh", "precision": "fp8"},
        "resources": {"gpu_type": "h100", "gpus_per_node": 8},
        "engine": "sglang",
        "roles": {
            "prefill": {
                "nodes": 2,
                "workers": 6,
                "gpus": 2,
                "env": {"PYTHONUNBUFFERED": "1"},
                "args": {"tensor-parallel-size": 2, "disaggregation-mode": "prefill"},
            },
            "decode": {
                "nodes": "colocate",
                "workers": 2,
                "gpus": 2,
                "env": {"PYTHONUNBUFFERED": "1"},
                "args": {"tensor-parallel-size": 2, "disaggregation-mode": "decode"},
            },
        },
        "frontend": {"type": "sglang-router", "enable_multiple_frontends": False},
        "benchmark": {"type": "sa-bench", "isl": 128, "osl": 128, "concurrencies": "4"},
    }


def _minimal(**extra) -> dict:
    """The smallest schema document around ``extra`` (no gate, no cluster defaults)."""
    return {
        "name": "roles-test",
        "model": {"path": "/m", "container": "/c.sqsh", "precision": "fp8"},
        "resources": {"gpu_type": "h100", "gpus_per_node": 8},
        **extra,
    }


def _load(recipe: dict) -> SrtConfig:
    return SrtConfig.Schema().load(resolve_config_with_defaults(recipe, None))


def test_roles_load_as_role_configs_and_bind_the_engine() -> None:
    cfg = _load(_roles_sglang_disagg())
    assert set(cfg.roles) == {"prefill", "decode"}
    assert cfg.roles["prefill"] == RoleConfig(
        nodes=2,
        workers=6,
        gpus=2,
        env={"PYTHONUNBUFFERED": "1"},
        args={"tensor-parallel-size": 2, "disaggregation-mode": "prefill"},
    )
    assert cfg.roles["decode"].colocated
    assert isinstance(cfg.engine, SGLangBackend)

    topology = cfg.topology
    assert (topology.num_prefill, topology.num_decode) == (6, 2)
    assert (topology.gpus_per_prefill, topology.gpus_per_decode) == (2, 2)
    assert (topology.prefill_nodes, topology.decode_nodes, topology.total_nodes) == (2, 0, 2)
    assert topology.is_disaggregated and topology.colocated_decode

    # The engine's per-mode fields carry each role's env and args.
    assert cfg.backend.get_config_for_mode("prefill") == {"tensor-parallel-size": 2, "disaggregation-mode": "prefill"}
    assert cfg.backend.get_config_for_mode("decode") == {"tensor-parallel-size": 2, "disaggregation-mode": "decode"}
    assert cfg.backend.get_config_for_mode("agg") == {}
    assert cfg.backend.get_environment_for_mode("decode") == {"PYTHONUNBUFFERED": "1"}
    assert cfg.backend.get_environment_for_mode("agg") == {}


def test_a_dump_is_a_recipe_that_loads_back_to_the_same_config() -> None:
    schema = SrtConfig.Schema()
    cfg = _load(_roles_sglang_disagg())
    dumped = schema.dump(cfg)
    assert set(dumped["roles"]) == {"prefill", "decode"}
    assert "backend" not in dumped
    assert "roles" not in dumped["engine"]  # the bound roles are not engine fields; roles: carries them
    reloaded = schema.load(dumped)
    assert schema.dump(reloaded) == dumped
    assert reloaded.backend.get_config_for_mode("prefill") == cfg.backend.get_config_for_mode("prefill")


def test_the_pre_2_0_layout_is_not_a_recipe() -> None:
    """A recipe that spells the pre-2.0 fields is rejected by the gate, before the schema sees it."""
    v1 = _minimal(
        schema=2,
        resources={"gpu_type": "h100", "gpus_per_node": 8, "prefill_nodes": 2, "prefill_workers": 6},
        backend={"type": "sglang", "sglang_config": {"prefill": {"tensor-parallel-size": 2}}},
    )
    with pytest.raises(ValueError, match=r"pre-2\.0 \(v1\) layout: backend, resources\.prefill_nodes"):
        resolve_config_with_defaults(v1, None)
    # And the schema itself has no such fields.
    with pytest.raises(ValidationError, match="Unknown field"):
        SrtConfig.Schema().load(_minimal(resources={"gpu_type": "h100", "gpus_per_node": 8, "prefill_nodes": 2}))


def test_agg_role_binds_to_the_aggregated_mode() -> None:
    cfg = SrtConfig.Schema().load(
        _minimal(
            engine="vllm",
            roles={
                "agg": {"nodes": 1, "workers": 2, "gpus": 1, "env": {"X": "1"}, "args": {"tensor-parallel-size": 1}}
            },
        )
    )
    assert (cfg.topology.num_agg, cfg.topology.gpus_per_agg, cfg.topology.agg_nodes) == (2, 1, 1)
    assert not cfg.topology.is_disaggregated
    assert cfg.backend.get_environment_for_mode("agg") == {"X": "1"}
    assert cfg.backend.get_config_for_mode("agg") == {"tensor-parallel-size": 1}


def test_role_args_reach_every_engine() -> None:
    for engine_type in ("sglang", "vllm", "trtllm", "mocker", "atom", "tilert", "tokenspeed"):
        cfg = SrtConfig.Schema().load(
            _minimal(engine=engine_type, roles={"agg": {"nodes": 1, "workers": 1, "args": {"a": 1}, "env": {"E": "1"}}})
        )
        assert list(cfg.backend.roles) == ["agg"]
        assert cfg.backend.get_config_for_mode("agg") == {"a": 1}
        assert cfg.backend.get_environment_for_mode("agg")["E"] == "1"  # trtllm adds its own EPLB variable
        assert cfg.backend.get_config_for_mode("prefill") == {}


def test_extra_args_are_trtllm_only() -> None:
    cfg = SrtConfig.Schema().load(
        _minimal(engine="trtllm", roles={"prefill": {"nodes": 1, "workers": 1, "extra_args": ["--x"]}})
    )
    assert cfg.backend.get_extra_args_for_mode("prefill") == ["--x"]
    with pytest.raises(ValidationError, match="extra_args is only supported by the trtllm engine"):
        SrtConfig.Schema().load(
            _minimal(engine="sglang", roles={"prefill": {"nodes": 1, "workers": 1, "extra_args": ["--x"]}})
        )


def test_unknown_role_and_unknown_spec_key_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown role"):
        SrtConfig.Schema().load(_minimal(engine="sglang", roles={"warmup": {"workers": 1}}))
    with pytest.raises(ValidationError, match="Unknown field"):
        SrtConfig.Schema().load(_minimal(engine="sglang", roles={"prefill": {"gpu": 1}}))


def test_decode_colocate_reserves_no_nodes() -> None:
    cfg = SrtConfig.Schema().load(
        _minimal(
            engine="sglang",
            roles={
                "prefill": {"nodes": 1, "workers": 1, "gpus": 4},
                "decode": {"nodes": "colocate", "workers": 2, "gpus": 2},
            },
        )
    )
    assert cfg.roles["decode"].node_count == 0
    assert (cfg.topology.decode_nodes, cfg.topology.num_decode, cfg.topology.gpus_per_decode) == (0, 2, 2)
    assert cfg.topology.total_nodes == 1


def test_colocate_requires_explicit_gpus_on_both_roles() -> None:
    for prefill, decode, missing in (
        ({"nodes": 1, "workers": 1}, {"nodes": "colocate", "workers": 1, "gpus": 2}, "prefill"),
        ({"nodes": 1, "workers": 1, "gpus": 2}, {"nodes": "colocate", "workers": 1}, "decode"),
        ({"nodes": 1, "workers": 1}, {"nodes": "colocate", "workers": 1}, "prefill, decode"),
    ):
        with pytest.raises(
            ValidationError, match=f"explicit gpus: on both prefill and decode \\(missing on {missing}\\)"
        ):
            SrtConfig.Schema().load(_minimal(engine="sglang", roles={"prefill": prefill, "decode": decode}))


def test_roles_reject_the_bare_zero_and_colocate_outside_decode() -> None:
    with pytest.raises(ValidationError, match="nodes: colocate"):
        SrtConfig.Schema().load(_minimal(engine="sglang", roles={"decode": {"nodes": 0, "workers": 2}}))
    with pytest.raises(ValidationError, match="only the decode role can colocate"):
        SrtConfig.Schema().load(_minimal(engine="sglang", roles={"prefill": {"nodes": "colocate", "workers": 1}}))
    with pytest.raises(ValidationError, match="at least 1"):
        SrtConfig.Schema().load(_minimal(engine="sglang", roles={"prefill": {"nodes": -1, "workers": 1}}))
    with pytest.raises(ValidationError, match="at least 1"):
        SrtConfig.Schema().load(_minimal(engine="sglang", roles={"prefill": {"nodes": 0, "workers": 1}}))
    with pytest.raises(ValidationError, match="colocate"):
        SrtConfig.Schema().load(_minimal(engine="sglang", roles={"decode": {"nodes": "shared", "workers": 1}}))
    with pytest.raises(ValidationError, match="positive integer or 'colocate'"):
        RoleConfig(nodes="shared")


def _colocated(
    prefill_nodes: int, prefill_workers: int, prefill_gpus: int, decode_workers: int, decode_gpus: int
) -> dict:
    config = _roles_sglang_disagg()
    config["roles"]["prefill"].update({"nodes": prefill_nodes, "workers": prefill_workers, "gpus": prefill_gpus})
    config["roles"]["decode"].update({"workers": decode_workers, "gpus": decode_gpus})
    return resolve_config_with_defaults(config, None)


def test_colocated_decode_that_fits_loads() -> None:
    # 1 node x 8 GPUs: 1 prefill x 4 + 2 decode x 2 = 8
    cfg = SrtConfig.Schema().load(_colocated(1, 1, 4, 2, 2))
    assert cfg.topology.total_nodes == 1
    assert cfg.topology.decode_nodes == 0


def test_spread_colocated_decode_loads_and_a_misfit_is_rejected() -> None:
    # 2 nodes x 8 GPUs, spread: one TP2 prefill per node, two TP2 decode workers beside them.
    config = _colocated(2, 2, 2, 2, 2)
    config["resources"]["spread_workers"] = True
    cfg = SrtConfig.Schema().load(config)
    assert cfg.topology.total_nodes == 2
    # 2 x 2 + 3 x 4 = 16 GPUs fit the total, but the third TP4 decode finds 2 free GPUs on node0.
    config = _colocated(2, 2, 2, 3, 4)
    config["resources"]["spread_workers"] = True
    with pytest.raises(ValidationError, match="cannot be packed onto the prefill nodes.*Not enough free GPUs"):
        SrtConfig.Schema().load(config)


def test_spread_colocated_decode_ignores_spare_nodes() -> None:
    cfg = SrtConfig.Schema().load(
        _minimal(
            engine="sglang",
            resources={"gpus_per_node": 4, "spread_workers": True},
            roles={
                "prefill": {"nodes": 2, "workers": 2, "gpus": 1},
                "decode": {"nodes": "colocate", "workers": 2, "gpus": 1},
            },
        )
    )
    endpoints = cfg.allocate_worker_endpoints(["n0", "n1"])
    assert cfg.allocate_worker_endpoints(["n0", "n1", "n2", "n3"]) == endpoints
    assert [(e.mode, e.nodes, sorted(e.gpu_indices)) for e in endpoints] == [
        ("prefill", ("n0",), [0]),
        ("prefill", ("n1",), [0]),
        ("decode", ("n0",), [3]),
        ("decode", ("n1",), [3]),
    ]


def test_colocated_decode_continues_past_a_partly_used_prefill_node() -> None:
    # 2 nodes x 8 GPUs: 1 prefill x 1 + 15 decode x 1 (one SGLang engine). The decode workers fill
    # node0 after the prefill and continue onto node1 instead of skipping node0's free GPUs.
    config = _colocated(2, 1, 1, 15, 1)
    cfg = SrtConfig.Schema().load(config)
    endpoints = cfg.allocate_worker_endpoints(["n0", "n1"])
    placed = [(e.mode, e.nodes, tuple(sorted(e.gpu_indices))) for e in endpoints]
    assert placed[0] == ("prefill", ("n0",), (0,))
    decode = [(nodes[0], gpus[0]) for mode, nodes, gpus in placed if mode == "decode"]
    assert decode == [("n0", g) for g in range(1, 8)] + [("n1", g) for g in range(8)]
    # A CPU power exporter beside Dynamo workers places the workers again at load to check its port.
    config["frontend"] = {"type": "dynamo"}
    config["telemetry"] = {"enabled": True, "cpu_power_exporter": {"port": 9405}}
    SrtConfig.Schema().load(config)


def test_vllm_colocation_counts_the_nodes_the_workers_can_use() -> None:
    config = _roles_sglang_disagg()
    config["resources"]["gpus_per_node"] = 4
    config["engine"] = {
        "type": "vllm",
        "allow_prefill_decode_colocation": True,
        "allow_prefill_decode_colocation_across_nodes": True,
    }
    config["frontend"] = {"type": "vllm-router"}

    def load(prefill_nodes: int, decode_nodes: int | str, workers: int = 1, gpus: int = 6) -> SrtConfig:
        config["roles"] = {
            "prefill": {"nodes": prefill_nodes, "workers": 1, "gpus": 1},
            "decode": {"nodes": decode_nodes, "workers": workers, "gpus": gpus},
        }
        return _load(config)

    # Seven GPUs fit in two nodes by count, but the decode needs two fresh nodes of three GPUs each.
    for cfg in (load(1, 2), load(3, "colocate")):
        assert cfg.engine_node_count == 3
        p, d = cfg.allocate_worker_endpoints(["n0", "n1", "n2"])
        assert p.nodes == ("n0",)
        assert d.nodes == ("n1", "n2")
        assert d.gpus_on_node(0) == d.gpus_on_node(1) == {0, 1, 2}

    with pytest.raises(ValidationError, match="cannot be packed onto the prefill nodes"):
        load(2, "colocate")
    with pytest.raises(ValidationError, match="do not fit on the prefill nodes"):
        load(2, "colocate", gpus=8)

    # The engine opt-in still packs workers together where a partial node can be shared.
    assert load(1, 2, workers=7, gpus=1).engine_node_count == 2
    with pytest.raises(ValidationError, match="not an even split"):
        _ = load(1, 2, gpus=5).engine_node_count

    config["resources"]["spread_workers"] = True
    spread = load(1, 2)
    assert spread.engine_node_count == 3
    assert spread.allocate_worker_endpoints(["n0", "n1", "n2"])[1].nodes == ("n1", "n2")
    shared = load(1, 1, gpus=1)
    assert shared.engine_node_count == 1
    assert shared.allocate_worker_endpoints(["n0"])[1].gpu_indices == {3}
    assert shared.allocate_worker_endpoints(["n0", "n1"]) == shared.allocate_worker_endpoints(["n0"])


def test_service_nodes_do_not_add_capacity_to_colocated_decode() -> None:
    config = _colocated(1, 1, 6, 1, 4)
    config["services"] = [{"name": "train", "type": "ray", "nodes": 1}]
    with pytest.raises(ValidationError, match="do not fit on the prefill nodes"):
        SrtConfig.Schema().load(config)


def test_colocated_decode_keeps_the_engine_packer() -> None:
    # 2 nodes x 8 GPUs, one TRT-LLM engine: 1 prefill x 4 + 1 decode x 12. The TRT-LLM packer puts the
    # decode on node1 and on the 4 GPUs the prefill leaves free on node0, full node first.
    config = _roles_sglang_disagg()
    config.update({"engine": "trtllm", "frontend": {"type": "dynamo"}})
    config["roles"]["prefill"].update({"nodes": 2, "workers": 1, "gpus": 4, "args": {}})
    config["roles"]["decode"].update({"workers": 1, "gpus": 12, "args": {}})
    cfg = SrtConfig.Schema().load(resolve_config_with_defaults(config, None))
    endpoints = cfg.allocate_worker_endpoints(["n0", "n1"])
    assert [(e.mode, e.nodes, e.node_gpu_indices) for e in endpoints] == [
        ("prefill", ("n0",), (frozenset(range(4)),)),
        ("decode", ("n1", "n0"), (frozenset(range(8)), frozenset(range(4, 8)))),
    ]


def test_colocated_decode_that_oversubscribes_is_rejected_at_load() -> None:
    # 1 node x 8 GPUs: 1 prefill x 6 + 1 decode x 4 = 10 > 8
    with pytest.raises(ValidationError, match="do not fit on the prefill nodes.*10 GPU"):
        SrtConfig.Schema().load(_colocated(1, 1, 6, 1, 4))
    # 2 nodes x 8 GPUs: 2 prefill x 5 leave 3 free per node; a 4-GPU decode worker cannot be packed
    with pytest.raises(ValidationError, match="cannot be packed onto the prefill nodes"):
        SrtConfig.Schema().load(_colocated(2, 2, 5, 1, 4))


def test_preflight_topology_reads_roles(tmp_path) -> None:
    """A roles: recipe passes topology preflight."""
    import yaml

    from srtctl.core.validation import preflight_config_variants

    recipe = {
        "schema": 2,
        "name": "roles-preflight",
        "model": {"path": "/m", "container": "/c.sqsh", "precision": "fp8"},
        "resources": {"gpu_type": "h100", "gpus_per_node": 8},
        "engine": "sglang",
        "roles": {"agg": {"nodes": 1, "workers": 2, "gpus": 1}},
        "benchmark": {"type": "sa-bench", "isl": 128, "osl": 128, "concurrencies": "4"},
    }
    results = preflight_config_variants(yaml.safe_load(yaml.safe_dump(recipe)), cluster_config=None)
    topo_errors = [issue for result in results for issue in result.errors if issue.field.startswith("roles")]
    assert topo_errors == [], topo_errors


def test_engine_string_and_mapping_and_per_role_engines() -> None:
    assert (
        SrtConfig.Schema().load(_minimal(engine="vllm", roles={"agg": {"nodes": 1, "workers": 1}})).backend.type
        == "vllm"
    )
    cfg = SrtConfig.Schema().load(
        _minimal(engine={"type": "trtllm", "served_model_name": "m"}, roles={"agg": {"nodes": 1, "workers": 1}})
    )
    assert cfg.engine is not None and cfg.engine.type == "trtllm" and cfg.engine.served_model_name == "m"
    assert cfg.backend.served_model_name == "m"

    # No engine at all: SGLang.
    assert SrtConfig.Schema().load(_minimal(roles={"agg": {"nodes": 1, "workers": 1}})).backend.type == "sglang"
    assert not SrtConfig.Schema().load(_minimal(roles={"agg": {"nodes": 1, "workers": 1}})).has_role_backends

    # Every role declares its own engine; the serving role's engine is the job's backend.
    per_role = _minimal(
        roles={
            "prefill": {"engine": "sglang", "nodes": 1, "workers": 1, "gpus": 8, "args": {"tp-size": 8}},
            "decode": {"engine": {"type": "sglang"}, "nodes": 1, "workers": 1, "gpus": 8},
        },
        frontend={"type": "sglang-router", "enable_multiple_frontends": False},
    )
    cfg = SrtConfig.Schema().load(per_role)
    assert cfg.engine is None
    assert set(cfg.role_backends) == {"prefill", "decode"}
    assert cfg.backend is cfg.role_backends["decode"]
    assert cfg.backend_for_role("prefill").get_config_for_mode("prefill") == {"tp-size": 8}
    assert cfg.backend_for_role("decode").get_config_for_mode("prefill") == {}

    with pytest.raises(ValidationError, match="cannot be combined with a top-level engine"):
        SrtConfig.Schema().load(_minimal(engine="vllm", roles={"agg": {"engine": "sglang", "nodes": 1, "workers": 1}}))
    with pytest.raises(ValidationError, match="roles.decode.engine must name a type when no top-level engine is set"):
        SrtConfig.Schema().load(
            _minimal(
                roles={"prefill": {"engine": "sglang", "nodes": 1, "workers": 1}, "decode": {"nodes": 1, "workers": 1}}
            )
        )


def test_engine_mapping_rejects_per_role_settings() -> None:
    """The engine block carries engine-wide knobs only; per-role keys have one spelling, under roles."""
    for key, value in (
        ("sglang_config", {"prefill": {"tp": 1}}),
        ("prefill_environment", {"A": "1"}),
        ("decode_extra_args", ["--x"]),
        ("kv_events_config", True),
    ):
        with pytest.raises(ValidationError, match=f"per-role settings \\({key}\\)"):
            SrtConfig.Schema().load(
                _minimal(engine={"type": "sglang", key: value}, roles={"agg": {"nodes": 1, "workers": 1}})
            )
        with pytest.raises(ValidationError, match=f"per-role settings \\({key}\\)"):
            SrtConfig.Schema().load(
                _minimal(roles={"agg": {"engine": {"type": "sglang", key: value}, "nodes": 1, "workers": 1}})
            )
    # engine-wide knobs are fine
    cfg = SrtConfig.Schema().load(
        _minimal(engine={"type": "vllm", "connector": "nixl"}, roles={"agg": {"nodes": 1, "workers": 1}})
    )
    assert cfg.engine is not None and cfg.engine.connector == "nixl"


def test_per_role_kv_events_and_sidecar() -> None:
    cfg = SrtConfig.Schema().load(
        _minimal(
            engine="sglang",
            roles={
                "prefill": {"nodes": 1, "workers": 1, "kv_events": True, "sidecar": True},
                "decode": {"nodes": 1, "workers": 1, "kv_events": {"publisher": "zmq", "topic": "kv"}, "sidecar": True},
            },
            frontend={"type": "dynamo"},
        )
    )
    assert cfg.backend.get_kv_events_config_for_mode("prefill") == {"publisher": "zmq", "topic": "kv-events"}
    assert cfg.backend.get_kv_events_config_for_mode("decode") == {"publisher": "zmq", "topic": "kv"}
    assert cfg.backend.get_kv_events_config_for_mode("agg") is None
    assert cfg.dynamo.sidecar is True

    with pytest.raises(ValidationError, match="sidecar must agree"):
        SrtConfig.Schema().load(
            _minimal(
                engine="sglang",
                roles={
                    "prefill": {"nodes": 1, "workers": 1, "sidecar": True},
                    "decode": {"nodes": 1, "workers": 1, "sidecar": False},
                },
                frontend={"type": "dynamo"},
            )
        )
    with pytest.raises(ValidationError, match="disagrees with dynamo.sidecar: true"):
        SrtConfig.Schema().load(
            _minimal(
                engine="sglang",
                roles={"agg": {"nodes": 1, "workers": 1, "sidecar": False}},
                dynamo={"sidecar": True},
                frontend={"type": "dynamo"},
            )
        )
    with pytest.raises(ValidationError, match="roles.agg.kv_events is not supported by the tokenspeed engine"):
        SrtConfig.Schema().load(
            _minimal(engine="tokenspeed", roles={"agg": {"nodes": 1, "workers": 1, "kv_events": True}})
        )
    # The engine's roles are bound from the recipe; an engine constructed with roles of its own is refused.
    with pytest.raises(ValidationError, match="engine.roles is bound from the recipe's roles block"):
        SrtConfig(
            name="k",
            model={"path": "/m", "container": "/c.sqsh", "precision": "fp8"},
            resources={"gpu_type": "h100", "gpus_per_node": 8},
            engine=SGLangBackend(roles={"agg": RoleConfig(kv_events=True)}),
            roles={"agg": RoleConfig(nodes=1, workers=1)},
        )


@pytest.mark.parametrize(
    ("engine", "frontend", "sidecar", "warns"),
    [
        ("vllm", "dynamo", None, True),
        ("trtllm", "dynamo", None, True),
        ("sglang", "dynamo", None, True),
        ("tokenspeed", "dynamo", None, False),
        ("vllm", "dynamo", True, False),
        ("trtllm", "dynamo", True, False),
        ("vllm", "vllm", None, False),
    ],
)
def test_python_worker_warns_to_use_a_sidecar(caplog, engine, frontend, sidecar, warns) -> None:
    role = {"nodes": 1, "workers": 1} if sidecar is None else {"nodes": 1, "workers": 1, "sidecar": sidecar}
    frontend_config = {"type": frontend, "enable_multiple_frontends": False}
    with caplog.at_level("WARNING", logger="srtctl.core.schema"):
        SrtConfig.Schema().load(_minimal(engine=engine, roles={"agg": role}, frontend=frontend_config))
    assert ("Sidecar mode will become the default soon" in caplog.text) is warns


def test_per_role_critical_feeds_the_worker_flag() -> None:
    recipe = _roles_sglang_disagg()
    recipe["roles"]["prefill"]["critical"] = False
    loaded = _load(recipe)
    assert loaded.roles["prefill"].critical is False
    assert loaded.topology.worker_critical("prefill") is False
    assert loaded.topology.worker_critical("decode") is True
    assert loaded.topology.worker_critical("agg") is True  # an undeclared role is critical by default

    with pytest.raises(ValidationError, match="Not a valid boolean"):
        SrtConfig.Schema().load(
            _minimal(engine="sglang", roles={"decode": {"nodes": 1, "workers": 1, "critical": "no"}})
        )
    # In a recipe the pre-2.0 spelling is rejected outright, before roles: is even looked at.
    recipe = _roles_sglang_disagg()
    recipe["resources"]["decode_critical"] = False
    with pytest.raises(ValueError, match=r"pre-2\.0 \(v1\) layout: resources\.decode_critical"):
        resolve_config_with_defaults(recipe, None)


@pytest.mark.parametrize("policy", ["never", "on-failure", "always"])
def test_role_restart_shorthand_and_mapping_are_equivalent(policy: str) -> None:
    recipe = _roles_sglang_disagg()
    recipe["roles"]["prefill"]["restart"] = policy
    recipe["roles"]["decode"]["restart"] = {"policy": policy}
    loaded = _load(recipe)
    expected = RestartPolicy(policy=policy)
    assert loaded.roles["prefill"].restart == expected
    assert loaded.roles["decode"].restart == expected
    assert loaded.topology.worker_restart("prefill") == expected
    assert loaded.topology.worker_restart("agg") == RestartPolicy()
    dumped = SrtConfig.Schema().dump(loaded)
    assert dumped["roles"]["prefill"]["restart"]["policy"] == policy
    assert SrtConfig.Schema().load(dumped).roles == loaded.roles


def test_role_restart_options_and_default() -> None:
    recipe = _roles_sglang_disagg()
    recipe["roles"]["decode"]["restart"] = {
        "policy": "on-failure",
        "max_restarts": 5,
        "backoff_seconds": 2,
        "max_backoff_seconds": 20,
    }
    loaded = _load(recipe)
    assert loaded.topology.worker_restart("decode") == RestartPolicy(
        policy="on-failure", max_restarts=5, backoff_seconds=2, max_backoff_seconds=20
    )
    assert loaded.topology.worker_restart("prefill") == RestartPolicy()
    assert "decode_restart" not in SrtConfig.Schema().dump(loaded)["resources"]


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (3, "restart must be a policy name or a mapping"),
        ([], "restart must be a policy name or a mapping"),
        (None, "Field may not be null"),
        ("sometimes", "Must be one of: never, on-failure, always"),
        ({"max_restarts": -1}, "restart.max_restarts"),
        ({"backoff_seconds": -1}, "restart.backoff_seconds"),
        ({"backoff_seconds": 10, "max_backoff_seconds": 5}, "restart.max_backoff_seconds"),
        ({"typo": 1}, "Unknown field"),
    ],
)
def test_role_restart_rejects_invalid_config(value, error: str) -> None:
    recipe = _roles_sglang_disagg()
    recipe["roles"]["decode"]["restart"] = value
    with pytest.raises(ValidationError, match=error):
        _load(recipe)
