# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Centralized default ports used by srt-slurm runtime components.

Fixed ports are plain constants. Per-process ports are ``PortKind`` ranges at
the bottom of this module, handed out by ``srtctl.core.topology.NodePortAllocator``.
A cluster moves the first port of a kind listed in ``CONFIGURABLE_PORT_KINDS`` with
``port_bases`` in srtslurm.yaml.
"""

from collections.abc import Mapping
from dataclasses import dataclass

# Shared infrastructure services.
ETCD_CLIENT_PORT = 2379
ETCD_PEER_PORT = 2380
NATS_PORT = 4222
OTEL_GRPC_PORT = 4317

# Frontend service ports.
FRONTEND_PUBLIC_PORT = 8000
FRONTEND_INTERNAL_PORT = 8180

# Shared worker endpoint ports.
# SGLang uses this for --kv-events-config; vLLM uses it for
# DYN_VLLM_KV_EVENT_PORT. A cluster moves it with port_bases.kv_events in srtslurm.yaml.
KV_EVENTS_PORT_BASE = 3000

# SGLang backend ports.
SGLANG_HTTP_PORT_BASE = 6100
SGLANG_HTTP_PORT_STRIDE = 32
SGLANG_BOOTSTRAP_PORT_BASE = 7200
SGLANG_DIST_INIT_PORT_BASE = 8300
# One per physical SGLang server process. This is used for SGLang's local TP
# rendezvous; a deterministic assignment avoids concurrent free-port races.
SGLANG_NCCL_PORT_BASE = 17500
# HTTP sidecar of an SGLang gRPC-mode server (--grpc-http-sidecar-port): /metrics and
# the profiler routes, which the gRPC listener does not serve.
SGLANG_GRPC_HTTP_PORT_BASE = 6700
# SGLang Model Gateway (sglang_router) Prometheus listener; the router's own default.
# Only started when --prometheus-port is passed, which srtctl does so tachometer can scrape it.
SGLANG_ROUTER_METRICS_PORT = 29000

# Shepherd Model Gateway (frontend.type: smg) Prometheus listener on each router node,
# passed as --prometheus-port so srtctl, not upstream's default, owns it.
SMG_METRICS_PORT = 29000

# llm-d router-node listeners, passed explicitly; Envoy admin serves /ready.
LLM_D_EPP_GRPC_PORT = 9002
LLM_D_EPP_HEALTH_PORT = 9003
LLM_D_EPP_METRICS_PORT = 9090
LLM_D_ENVOY_ADMIN_PORT = 9901
# EPP binds this ZMQ subscriber; all KV-event publishers connect to it.
LLM_D_EPP_KV_EVENTS_PORT = 5557
# Per-worker proxy listeners, including llm-d decode sidecars; see PROXY_PORTS.
WORKER_PROXY_PORT_BASE = 9600
# llm-d listeners, one per SGLang DP rank the EPP routes to; see LLM_D_DP_RANK_PORTS.
LLM_D_DP_RANK_PORT_BASE = 9700

# TRT-LLM torch.distributed bootstrap, one port per MPI endpoint.
TRTLLM_DIST_INIT_PORT_BASE = 29500

# TokenSpeed --port, one per process: a follower node's health listener and the base
# of the engine's own NCCL free-port scan, which starts 100 to 1000 ports above it.
TOKENSPEED_PORT_BASE = 10000
TOKENSPEED_PORT_STRIDE = 1024
TOKENSPEED_ZMQ_PORT_BASE = 31000
TOKENSPEED_METRICS_PORT_BASE = 6800

# Mooncake transfer-engine ports (shared by SGLang and vLLM backends).
MOONCAKE_MASTER_PORT = 8700
MOONCAKE_HTTP_METADATA_PORT = 8701
# Master's admin HTTP server (Prometheus metrics + /health, /role, /query_key, …).
# Mooncake's compile-time default is 9003; we pass --metrics_port explicitly so
# the master lives entirely inside our consolidated 8700-range.
MOONCAKE_METRICS_PORT = 8702
# A mooncake-store's mooncake_client (options.client) RPC listener; it also names the client's
# abstract socket, so it must differ per node. Upstream's default, 50052, sits in Linux's
# ephemeral range (32768-60999).
MOONCAKE_CLIENT_PORT = 8720

# LMCache multiprocess server (services[].type: lmcache-server), one per worker node,
# reached by that node's vLLM ranks over localhost. LMCache's own defaults (5555, 8080)
# sit inside ranges the NIXL side channel and the frontend can reach.
LMCACHE_SERVER_PORT = 8750
LMCACHE_HTTP_PORT = 8751

# vLLM backend ports.
VLLM_NIXL_PORT_BASE = 5400
# vLLM Router discovery endpoint (frontend.type: vllm-router with a discovery
# connector): the one ZMQ listener on the router node that MoRI-IO workers
# register their HTTP and transfer addresses with (--vllm-discovery-address).
VLLM_DISCOVERY_PORT = 36367
# MoRI-IO adds rank offsets to both bases. Keep these blocks below Linux's
# default ephemeral range (32768-60999), used by its other bind(0) listeners.
VLLM_MORIIO_HANDSHAKE_PORT_BASE = 26000
VLLM_MORIIO_NOTIFY_PORT_BASE = 27000
VLLM_DATA_PARALLEL_RPC_PORT = 8400
VLLM_PORT_BASE = 20000
VLLM_PORT_STRIDE = 50
# torch.distributed rendezvous of a multi-node vLLM engine (--master-port; vLLM's own
# default). Under backend.failover every engine of a worker needs its own TCPStore, so
# shadow engine k listens on BASE + k * STRIDE, the same stagger the Dynamo operator uses.
VLLM_MASTER_PORT_BASE = 29500
VLLM_MASTER_PORT_STRIDE = 100

# Dynamo runtime and connector ports.
DYN_SYSTEM_PORT_BASE = 7500
KVBM_ZMQ_PORT_BASE = 5600

# Ray cluster (services[].type: ray): GCS on the head, dashboard (also the job
# submission API) on the head. Ray's own defaults; options.port / dashboard_port move them.
RAY_GCS_PORT = 6379
RAY_DASHBOARD_PORT = 8265

# Dynamo sidecar gRPC listener next to a native engine (dynamo.sidecar_port), one
# per sidecar process across the job. Keep this block below Linux's default
# ephemeral range (32768-60999): a loopback connect to a port inside it can be
# handed that port as its source and connect to itself, and the TIME_WAIT socket
# it leaves makes the engine's bind fail. 19000 clears SGLang NCCL (17500 + n)
# and TokenSpeed's per-node scans (below 18200 at 8 processes per node), and
# stays under vLLM's scan ranges (20000) for up to 1000 sidecars.
DYNAMO_SIDECAR_GRPC_PORT = 19000


def rank_offset_subscriber_port(port: int, rank: int) -> int:
    """Undo vLLM's global DP-rank offset to reach a shared KV-event subscriber.

    Tested image's offset_endpoint_port:
    https://github.com/vllm-project/vllm/blob/ac7509e2b1db40fec2f03dde1ed4e9dfdc2338c9/vllm/distributed/kv_events.py#L495-L523
    """
    return port - rank


@dataclass(frozen=True)
class PortKind:
    """One kind of listener a worker process binds, allocated by ``NodePortAllocator``.

    ``base`` is the first port handed out, ``stride`` the distance between
    consecutive allocations (more than one when the engine scans or offsets a
    range of its own from the port it is given), and ``per_node`` whether the
    counter restarts on every node (the port is only bound there) or runs
    across the whole job (a side channel that peers on other nodes address).
    Every per-process port is allocated once in ``endpoints_to_processes`` and
    carried on ``Process``; nothing derives a port from another port.
    """

    name: str
    base: int
    stride: int = 1
    per_node: bool = False


# Bound on every worker process.
SYS_PORTS = PortKind("sys", DYN_SYSTEM_PORT_BASE)
HTTP_PORTS = PortKind("http", SGLANG_HTTP_PORT_BASE, SGLANG_HTTP_PORT_STRIDE, per_node=True)
BOOTSTRAP_PORTS = PortKind("bootstrap", SGLANG_BOOTSTRAP_PORT_BASE, per_node=True)
KV_EVENTS_PORTS = PortKind("kv_events", KV_EVENTS_PORT_BASE)
NIXL_PORTS = PortKind("nixl", VLLM_NIXL_PORT_BASE)
DP_RPC_PORTS = PortKind("dp_rpc", VLLM_DATA_PARALLEL_RPC_PORT, per_node=True)
# KVBM leader ZMQ pair: pub at the port, ack at the port + 1.
KVBM_ZMQ_PORTS = PortKind("kvbm_zmq", KVBM_ZMQ_PORT_BASE, 2)
SIDECAR_GRPC_PORTS = PortKind("sidecar_grpc", DYNAMO_SIDECAR_GRPC_PORT)
# Allocated on each worker's node for Frontend.proxied_worker_modes.
PROXY_PORTS = PortKind("proxy", WORKER_PROXY_PORT_BASE, per_node=True)
# Allocated by the llm-d frontend on each SGLang DP server's node (runtime_scripts/llm_d_dp_rank_proxy.py).
LLM_D_DP_RANK_PORTS = PortKind("llm_d_dp_rank", LLM_D_DP_RANK_PORT_BASE, per_node=True)
# Engine-specific: the backend allocates these for its own processes.
NCCL_PORTS = PortKind("nccl", SGLANG_NCCL_PORT_BASE)
DIST_INIT_PORTS = PortKind("dist_init", SGLANG_DIST_INIT_PORT_BASE, per_node=True)
GRPC_HTTP_PORTS = PortKind("grpc_http", SGLANG_GRPC_HTTP_PORT_BASE, per_node=True)
VLLM_SCAN_PORTS = PortKind("vllm_scan", VLLM_PORT_BASE, VLLM_PORT_STRIDE)
# vLLM discovery-connector (MoRI-IO) workers: one port per local rank in each block.
MORIIO_HANDSHAKE_PORTS = PortKind("moriio_handshake", VLLM_MORIIO_HANDSHAKE_PORT_BASE)
MORIIO_NOTIFY_PORTS = PortKind("moriio_notify", VLLM_MORIIO_NOTIFY_PORT_BASE)
TRTLLM_DIST_INIT_PORTS = PortKind("trtllm_dist_init", TRTLLM_DIST_INIT_PORT_BASE)
TOKENSPEED_PORTS = PortKind("tokenspeed", TOKENSPEED_PORT_BASE, TOKENSPEED_PORT_STRIDE, per_node=True)
# SMG binds one handshake per endpoint on the frontend node, including remote workers.
TOKENSPEED_ZMQ_PORTS = PortKind("tokenspeed_zmq", TOKENSPEED_ZMQ_PORT_BASE)
TOKENSPEED_METRICS_PORTS = PortKind("tokenspeed_metrics", TOKENSPEED_METRICS_PORT_BASE, per_node=True)

# Kinds whose first port a cluster may move with ``port_bases`` in srtslurm.yaml, for node
# images where another service already holds the default. A kind qualifies when the job's
# allocator hands out every port of it, no consumer reads its base constant directly, and
# no recipe key already sets its base (tests/test_port_bases.py checks the list). Left out:
# ``sys`` (a recipe validator recomputes the system ports from the default base), ``dp_rpc``
# (a vLLM DP worker whose topology allocates no RPC port falls back to the constant) and
# ``sidecar_grpc`` (``dynamo.sidecar_port`` sets it).
CONFIGURABLE_PORT_KINDS: tuple[PortKind, ...] = (
    HTTP_PORTS,
    BOOTSTRAP_PORTS,
    KV_EVENTS_PORTS,
    NIXL_PORTS,
    KVBM_ZMQ_PORTS,
    PROXY_PORTS,
    LLM_D_DP_RANK_PORTS,
    NCCL_PORTS,
    DIST_INIT_PORTS,
    GRPC_HTTP_PORTS,
    VLLM_SCAN_PORTS,
    MORIIO_HANDSHAKE_PORTS,
    MORIIO_NOTIFY_PORTS,
    TRTLLM_DIST_INIT_PORTS,
    TOKENSPEED_PORTS,
    TOKENSPEED_ZMQ_PORTS,
    TOKENSPEED_METRICS_PORTS,
)


# Processes per node (per job for a kind that is not per node) ``port_kind_ranges`` assumes a block holds.
PORT_BLOCK_SLOTS = 64


def fixed_ports() -> dict[int, str]:
    """Every fixed port this module assigns, by value: the name of its ``*_PORT`` constant."""
    return {
        value: constant
        for constant, value in globals().items()
        if constant.endswith("_PORT") and isinstance(value, int) and not isinstance(value, bool)
    }


def port_kind_ranges(port_bases: Mapping[str, int] | None = None) -> list[tuple[PortKind, range]]:
    """The block each allocator kind hands out from, sorted by first port.

    A block is ``[base, base + stride * PORT_BLOCK_SLOTS)``, cut at the next kind's base. ``port_bases``
    (srtslurm.yaml) moves a kind's first port. A guard for ports chosen next to the allocator's (the
    mooncake services' option ports), not an overlap check: the allocator never hands out past the
    processes a node runs.
    """
    bases = dict(port_bases or {})
    kinds = {value.name: value for value in globals().values() if isinstance(value, PortKind)}
    starts = sorted(
        ((bases.get(name, kind.base), kind) for name, kind in kinds.items()), key=lambda s: (s[0], s[1].name)
    )
    ranges = []
    for i, (start, kind) in enumerate(starts):
        end = start + kind.stride * PORT_BLOCK_SLOTS
        following = [other for other, _ in starts[i + 1 :] if other > start]
        if following:
            end = min(end, following[0])
        ranges.append((kind, range(start, end)))
    return ranges


def validate_port_bases(port_bases: Mapping[str, int]) -> dict[str, int]:
    """Check srtslurm.yaml ``port_bases`` and return it as ``NodePortAllocator`` bases.

    A base must name a configurable kind, lie in 1024-65535, and not be a port this
    module assigns by default to something else: a fixed port, or the first port of
    another kind. Two kinds may not be given the same base. A kind may keep its own
    default.

    This is a guard against an obvious mistake, not an overlap check. It does not look
    at how far a block grows from its base, at ports defined outside this module, or
    at what the node already uses; keeping blocks apart is the allocator's job.
    """
    configurable = {kind.name: kind for kind in CONFIGURABLE_PORT_KINDS}
    assigned = {
        value: constant
        for constant, value in globals().items()
        if constant.endswith(("_PORT", "_PORT_BASE")) and isinstance(value, int)
    }
    for name, base in port_bases.items():
        kind = configurable.get(name)
        if kind is None:
            raise ValueError(
                f"port_bases.{name}: not a configurable port kind; srtslurm.yaml port_bases accepts "
                f"{', '.join(sorted(configurable))}"
            )
        if not 1024 <= base <= 65535:
            raise ValueError(f"port_bases.{name}: {base} is outside 1024-65535")
        if base != kind.base and base in assigned:
            raise ValueError(
                f"port_bases.{name}: {base} is {assigned[base]} in srtctl.ports; "
                "choose a port srtctl does not assign by default"
            )
    if len(set(port_bases.values())) != len(port_bases):
        raise ValueError(f"port_bases: two kinds share a first port: {dict(port_bases)}")
    return dict(port_bases)
