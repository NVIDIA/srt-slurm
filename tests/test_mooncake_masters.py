# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Several ``mooncake-master`` services: the resolver (``services/mooncake.py``) and its load-time rules."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from marshmallow import ValidationError

from srtctl.backends.sglang import MooncakeKVStoreConfig, SGLangBackend
from srtctl.backends.trtllm import TRTLLMBackend
from srtctl.backends.vllm import VLLMBackend, VLLMMooncakeKVStoreConfig
from srtctl.core.schema import SrtConfig
from srtctl.services import ServiceConfig, ServicePlacementConfig
from srtctl.services.mooncake import (
    MasterPorts,
    MooncakeMasterAddress,
    MooncakeMasters,
    MooncakeView,
    as_view,
    master_ports,
    primary_master_name,
    resolve_masters,
    store_master_name,
)
from srtctl.services.normalize import expand_services

HEAD = """
schema: 2
name: masters-test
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
"""

TWO_MASTERS = """
services:
  - name: mooncake-master
    type: mooncake-master
  - name: mc-master-b
    type: mooncake-master
    options: {rpc_port: 8710, metadata_port: 8711, metrics_port: 8712}
  - name: pool-b
    type: mooncake-store
    placement: {node: decode}
    options: {master: mc-master-b}
"""


def _load(services: str, head: str = HEAD) -> SrtConfig:
    """Through the pre-schema normalizer, which maps the primary master onto engine.mooncake_kv_store."""
    return SrtConfig.Schema().load(expand_services(yaml.safe_load(head + services)))


def _master(name: str, **kwargs) -> ServiceConfig:
    return ServiceConfig(name=name, type="mooncake-master", **kwargs)


def _store(name: str, master: str | None = None) -> ServiceConfig:
    return ServiceConfig(name=name, type="mooncake-store", options={} if master is None else {"master": master})


# -- the resolver ----------------------------------------------------------------


def test_primary_is_the_only_master_else_the_one_named_mooncake_master() -> None:
    assert primary_master_name([_master("a")]) == "a"
    assert primary_master_name([_master("a"), _master("mooncake-master")]) == "mooncake-master"
    assert primary_master_name([_master("a"), _master("b")]) is None
    assert primary_master_name([_master("a"), _master("b", enabled=False)]) == "a"
    assert primary_master_name([]) is None


def test_store_master_name_rules() -> None:
    assert store_master_name(_store("s"), [_master("a")]) == "a"
    assert store_master_name(_store("s", "b"), [_master("a"), _master("b")]) == "b"
    with pytest.raises(ValidationError, match=r"services\[s\] \(type mooncake-store\) needs a mooncake-master"):
        store_master_name(_store("s"), [])
    with pytest.raises(ValidationError, match=r"options.master: no mooncake-master named 'c' \(declared: a, b\)"):
        store_master_name(_store("s", "c"), [_master("a"), _master("b")])
    with pytest.raises(ValidationError, match=r"options.master: services\[b\] is disabled"):
        store_master_name(_store("s", "b"), [_master("a"), _master("b", enabled=False)])
    with pytest.raises(
        ValidationError, match=r"must set options.master: there are 2 mooncake-master services \(a, b\)"
    ):
        store_master_name(_store("s"), [_master("a"), _master("b")])


def test_master_ports_default_and_override() -> None:
    assert master_ports(_master("a")) == MasterPorts(8700, 8701, 8702)
    ports = master_ports(_master("a", options={"rpc_port": 8710, "metadata_port": 8711, "metrics_port": 8712}))
    assert (ports.rpc, ports.metadata, ports.metrics) == (8710, 8711, 8712)
    for bad in (80, 70000, "8710", True):
        with pytest.raises(ValidationError, match=r"options.rpc_port must be an integer port in 1024-65535"):
            master_ports(_master("a", options={"rpc_port": bad}))


def _masters(*services: ServiceConfig, instances: dict[str, tuple[str, ...]]) -> MooncakeMasters:
    ips = {node: f"10.0.0.{i}" for i, node in enumerate(sorted({n for ns in instances.values() for n in ns}), 1)}
    return MooncakeMasters(instances, ips, {s.name: s for s in services}, primary_master_name(list(services)))


def test_address_external_colocated_single_and_ambiguous() -> None:
    external = _master("ext", external="10.9.9.9:9700", options={"metadata_port": 9701})
    no_port = _master("ext2", external="mc.example")
    per_node = _master("per-node", placement=ServicePlacementConfig(node="prefill"))
    single = _master("single")
    masters = _masters(
        external,
        no_port,
        per_node,
        single,
        instances={"ext": (), "ext2": (), "per-node": ("p0", "p1"), "single": ("infra",)},
    )
    assert masters.address("ext", "p0", "w").master_server_address == "10.9.9.9:9700"
    assert masters.address("ext", "p0", "w").metadata_url == "http://10.9.9.9:9701/metadata"
    assert masters.address("ext2", "p0", "w").master_server_address == "mc.example:8700"
    assert masters.address("per-node", "p1", "w").host == masters.ips["p1"]
    assert masters.address("single", "p1", "w").host == masters.ips["infra"]
    with pytest.raises(ValueError, match=r"prefill worker on node d0 has no local instance of services\[per-node\]"):
        masters.address("per-node", "d0", "prefill worker")


def test_view_and_bare_host_coercion() -> None:
    assert as_view("10.0.0.1") == MooncakeView(MooncakeMasterAddress("mooncake-master", "10.0.0.1", 8700, 8701))
    view = _masters(_master("a"), _master("b"), instances={"a": ("n0",), "b": ("n0",)}).view("n1", "w")
    assert view.primary is None
    with pytest.raises(ValueError, match="engine type sglang reads one Mooncake master"):
        view.require_primary("engine type sglang")


def test_resolve_masters_uses_the_effective_masters() -> None:
    config = _load(TWO_MASTERS)
    masters = resolve_masters(config, lambda service: ["infra-node"], lambda node: "10.0.0.5")
    assert masters is not None
    assert list(masters.services) == ["mooncake-master", "mc-master-b"]
    assert masters.primary_name == "mooncake-master"
    assert masters.address("mc-master-b", "decode-node", "s").master_server_address == "10.0.0.5:8710"


def test_backends_point_at_the_view_primary() -> None:
    view = MooncakeView(MooncakeMasterAddress("mooncake-master", "10.0.0.7", 8710, 8711))
    sglang = SGLangBackend(mooncake_kv_store=MooncakeKVStoreConfig())
    env = sglang.get_mooncake_worker_env(view, "10.0.0.8")
    assert env["MOONCAKE_MASTER"] == "10.0.0.7:8710"
    assert env["MOONCAKE_TE_META_DATA_SERVER"] == "http://10.0.0.7:8711/metadata"
    assert sglang.build_mooncake_store_config(view)["master_server_address"] == "10.0.0.7:8710"
    vllm = VLLMBackend(mooncake_kv_store=VLLMMooncakeKVStoreConfig())
    assert vllm.build_mooncake_store_config(view)["master_server_address"] == "10.0.0.7:8710"
    trtllm = TRTLLMBackend()
    assert trtllm.build_mooncake_store_config("prefill", view, "m")["master_server_address"] == "10.0.0.7:8710"


# -- load time ---------------------------------------------------------------------


def test_two_masters_load_and_map_the_primary_only() -> None:
    config = _load(
        TWO_MASTERS.replace(
            "  - name: mc-master-b\n",
            "    args: [--rpc_thread_num=32]\n    container: /mm.sqsh\n  - name: mc-master-b\n",
            1,
        )
    )
    store = config.backend.mooncake_kv_store
    assert store is not None
    assert store.container == "/mm.sqsh"
    assert list(store.master_extra_args) == ["--rpc_thread_num=32"]
    names = [s.name for s in config.services if s.type == "mooncake-master"]
    assert names == ["mooncake-master", "mc-master-b"]


def test_renamed_master_suppresses_the_implied_one() -> None:
    from srtctl.services.implicit import effective_services

    config = _load("services:\n  - name: mc-master\n    type: mooncake-master\n")
    masters = [e.service.name for e in effective_services(config) if e.service.type == "mooncake-master"]
    assert masters == ["mc-master"]


@pytest.mark.parametrize(
    ("services", "error"),
    [
        (
            TWO_MASTERS.replace("{rpc_port: 8710,", "{rpc_port: 8711,"),
            r"rpc_port, metadata_port and metrics_port must differ; got 8711 twice",
        ),
        (
            TWO_MASTERS.replace("    options: {rpc_port", "    args: [--metrics_port=9000]\n    options: {rpc_port"),
            r"args: --metrics_port is set by srtctl; use options.metrics_port",
        ),
        (
            TWO_MASTERS.replace("    options: {rpc_port", "    external: http://h:8710\n    options: {rpc_port"),
            r"external must be host\[:rpc_port\] for a mooncake-master; got 'http://h:8710'",
        ),
        (
            TWO_MASTERS.replace("    options: {rpc_port: 8710,", "    options: {store_config: {a: 1}, rpc_port: 8710,"),
            r"services\[mc-master-b\].options.store_config only applies to the primary mooncake-master",
        ),
        (
            TWO_MASTERS.replace("    options: {rpc_port", "    container: /b.sqsh\n    options: {rpc_port"),
            r"services\[mc-master-b\].container differs from services\[mooncake-master\]",
        ),
        (
            TWO_MASTERS.replace("    options: {master: mc-master-b}\n", "    options: {master: mooncake-master}\n"),
            r"services\[mc-master-b\] \(type mooncake-master\) has no consumer",
        ),
        (
            TWO_MASTERS.replace("name: mooncake-master\n", "name: mc-master-a\n").replace(
                "    options: {master: mc-master-b}\n", "    options: {master: mc-master-a}\n"
            ),
            r"engine type sglang reads one Mooncake master; name one of \(mc-master-a, mc-master-b\) 'mooncake-master'",
        ),
        (
            TWO_MASTERS.replace("{rpc_port: 8710, metadata_port: 8711, metrics_port: 8712}", "{}"),
            r"services\[mooncake-master\] and services\[mc-master-b\] both use port 8700 on every node of "
            r"placement infra; set options.rpc_port on one of them",
        ),
        (
            TWO_MASTERS.replace("{rpc_port: 8710,", "{rpc_port: 26010,"),
            r"services\[mc-master-b\].options.rpc_port=26010 overlaps srtctl's moriio_handshake worker ports "
            r"\(26000-26063\)",
        ),
        (
            TWO_MASTERS.replace("{rpc_port: 8710,", "{rpc_port: 8000,"),
            r"services\[mc-master-b\].options.rpc_port=8000 is FRONTEND_PUBLIC_PORT in srtctl.ports",
        ),
    ],
    ids=["E2", "E3", "E4", "E5", "E11", "E13", "E10", "clash", "block", "fixed"],
)
def test_master_load_errors(services: str, error: str) -> None:
    with pytest.raises((ValidationError, ValueError), match=error):
        _load(services)


def test_job_wide_store_config_needs_a_single_node_primary() -> None:
    hicache = HEAD.replace(
        "      disaggregation-transfer-backend: mooncake\n  decode:",
        "      disaggregation-transfer-backend: mooncake\n      hicache-storage-backend: mooncake\n  decode:",
    )
    services = (
        "services:\n  - name: mooncake-master\n    type: mooncake-master\n    placement: {node: decode}\n"
        "    options: {store_config: {protocol: rdma}}\n"
    )
    with pytest.raises(ValidationError, match=r"engine type sglang writes one Mooncake store config for the whole job"):
        _load(services, head=hicache)
    # Without store_config every worker resolves its own node's instance.
    assert _load(services.replace("    options: {store_config: {protocol: rdma}}\n", ""), head=hicache)
    # A role placement on a one-node role (prefill here) runs once.
    assert _load(services.replace("{node: decode}", "{node: prefill}"), head=hicache)


def test_declared_masters_start_in_the_implied_slot() -> None:
    from srtctl.services.implicit import effective_services

    # The store is declared first; the masters still start before it, where the implied master would.
    store, masters = TWO_MASTERS.split("services:\n")[1].split("  - name: pool-b\n")[::-1]
    config = _load("services:\n  - name: pool-b\n" + store + masters)
    assert [s.name for s in config.services] == ["pool-b", "mooncake-master", "mc-master-b"]
    launched = [e.service.name for e in effective_services(config)]
    assert launched[-3:] == ["mooncake-master", "mc-master-b", "pool-b"]


def test_default_master_ports_pass_moved_port_bases() -> None:
    from srtctl.ports import validate_port_bases
    from srtctl.services.registry import option_port_problem

    # kv_events moved to 8660 covers 8660-8723: the masters' default ports are still theirs.
    bases = validate_port_bases({"kv_events": 8660})
    moved = TWO_MASTERS.replace(
        "{rpc_port: 8710, metadata_port: 8711, metrics_port: 8712}",
        "{rpc_port: 8730, metadata_port: 8731, metrics_port: 8732}",
    )
    assert option_port_problem(_load(moved), bases) is None
    assert "options.rpc_port=8710 overlaps srtctl's kv_events worker ports" in str(
        option_port_problem(_load(TWO_MASTERS), bases)
    )


def test_listen_and_effective_ports_follow_the_options() -> None:
    from srtctl.services import get_service_kind

    kind = get_service_kind("mooncake-master")
    custom = _master("a", command=["my-master"])
    assert kind.listen_ports(custom) == (8700, 8701, 8702)
    moved = _master("b", options={"rpc_port": 8710, "metadata_port": 8711, "metrics_port": 8712})
    assert kind.listen_ports(moved) == (8710, 8711, 8712)
    assert moved.effective_port == 8710
    assert kind.build_command(moved, None)[1:4:2] == ["--port=8710", "--http_metadata_server_port=8711"]  # type: ignore[arg-type]


def test_dry_run_lists_every_master(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from srtctl.cli.submit import show_config_details

    show_config_details(_load(TWO_MASTERS))
    out = capsys.readouterr().out
    assert "master_port" not in out
    for text in ("master mooncake-master", "<infra>:8700", "(auto, primary)", "master mc-master-b", "<infra>:8710"):
        assert text in out
    assert "master: mc-master-b" in out
