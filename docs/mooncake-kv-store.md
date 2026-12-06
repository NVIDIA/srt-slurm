# Mooncake KV Store

## Per-process vLLM device selection

For nodes with a known physical-GPU-to-HCA mapping, opt in through the v2 `mooncake-master` service options:

```yaml
services:
  - name: mooncake-master
    type: mooncake-master
    options:
      device_names_by_gpu: [mlx5_0, mlx5_1, mlx5_2, mlx5_3]
      store_config:
        metadata_server: P2PHANDSHAKE
        global_segment_size: 150GB
        local_buffer_size: 4GB
        protocol: rdma
```

The same fields are supported under `engine.mooncake_kv_store` (or legacy `backend.mooncake_kv_store`), but do not combine that form with a declared `mooncake-master` service. `srtctl migrate` moves the legacy mapping into the service's `options.device_names_by_gpu` without changing its meaning.

This mapping is indexed by **physical GPU ID on each node**, not by the CUDA ordinal inside a container. A process on GPU 2 receives `device_name: mlx5_2`; two TP2 processes on GPUs `[0,1]` and `[2,3]` receive disjoint device subsets. Only the configs needed by the allocated processes are generated in `/logs`, and each worker receives its own `MOONCAKE_CONFIG_PATH`. Other store settings, including segment capacity and the managed master address, are preserved. When the map is nonempty, it overrides `store_config.device_name` in each process-local JSON; the original shared configuration is not mutated. The map must cover every physical GPU on the node; repeated HCA names are allowed for machines where multiple GPUs share an HCA. Without the option, or with an empty list, the existing shared JSON behavior is unchanged. Config loading (including dry-run) rejects wrong-length maps and entries that are empty, contain whitespace, or contain a comma, before allocating nodes.

This is **process-local**, not nested-rank-local: all TP ranks spawned inside one process still inherit its subset. A one-HCA-per-nested-rank policy requires separate connector support. This option does not patch vLLM, set private vLLM environment variables, or change store capacity. Use homogeneous mappings across nodes, and verify device locality on the target cluster. Restricting a process to its assigned HCAs can avoid unnecessary RDMA registration fanout; performance equivalence to other HCA policies must be measured, not assumed.

First-class support for [Mooncake](https://github.com/kvcache-ai/Mooncake) as the KV transfer backend for prefill-decode disaggregation. A `mooncake-master` entry under `services:` in an SGLang, vLLM, or TensorRT-LLM recipe makes srtslurm launch and configure the mooncake master automatically and wire up worker env vars so peer-to-peer transfers work across multiple nodes.

## Table of Contents

- [Overview](#overview)
- [Quick Start (SGLang)](#quick-start-sglang)
  - [HiCache client config (SGLang)](#hicache-client-config-sglang)
- [Quick Start (vLLM)](#quick-start-vllm)
- [Quick Start (TensorRT-LLM)](#quick-start-tensorrt-llm)
- [ATOM](#atom)
- [What srtslurm Owns vs What You Set](#what-srtslurm-owns-vs-what-you-set)
- [Configuration Reference](#configuration-reference)
- [Standalone Store Services](#standalone-store-services)
  - [Decode-DRAM store (EGM)](#decode-dram-store-egm)
- [Master Metrics Endpoint](#master-metrics-endpoint)
- [Validation](#validation)
- [Common Configurations](#common-configurations)
  - [RDMA / InfiniBand](#rdma-infiniband)
  - [TCP](#tcp)
  - [Custom Master Container](#custom-master-container)
- [Troubleshooting](#troubleshooting)

---

## Overview

SGLang supports several KV transfer backends for prefill-decode disaggregation: `mooncake`, `nixl`, `ascend`, `mori`, and `fake`. Mooncake is the default and uses RDMA/TCP for high-throughput transfers backed by a central master process.

Without first-class support, running mooncake with srtslurm meant:

1. Launching `mooncake_master` somewhere yourself (no integration with the SLURM job)
2. Setting `MOONCAKE_MASTER`, `MOONCAKE_PROTOCOL`, `MOONCAKE_DEVICE`, etc. as env vars on every prefill and decode worker manually
3. Resolving each worker's own IP for `MOONCAKE_LOCAL_HOSTNAME` so multi-node transfers don't fall back to `localhost`
4. Adding `disaggregation-transfer-backend: mooncake` to the prefill and decode `args`

The `mooncake-master` service automates 1 and the srtslurm-owned parts of 2 and 3. The Mooncake tuning env (`MOONCAKE_PROTOCOL`, `MOONCAKE_DEVICE`, ...) goes in each role's `env`. You still set the SGLang flags in step 4 because they're SGLang's CLI surface, not srtslurm's, but srtslurm validates that you did.

The master is a [service](services.md#implicit-services) and the worker-side env lives on the roles. The v1 layout (`backend.mooncake_kv_store`) is documented in [legacy-v1.md](legacy-v1.md); `srtctl migrate` rewrites it.

```yaml
engine: sglang
roles:
  prefill:
    env:
      MOONCAKE_PROTOCOL: rdma
      MOONCAKE_GLOBAL_SEGMENT_SIZE: "4gb"
      MOONCAKE_DEVICE: mlx5_0
    args:
      disaggregation-transfer-backend: mooncake
      disaggregation-ib-device: "mlx5_0,mlx5_1"
  decode:
    env:
      MOONCAKE_PROTOCOL: rdma
      MOONCAKE_GLOBAL_SEGMENT_SIZE: "4gb"
      MOONCAKE_DEVICE: mlx5_0
    args:
      disaggregation-transfer-backend: mooncake
      disaggregation-ib-device: "mlx5_0,mlx5_1"
services:
  - name: mooncake-master
    type: mooncake-master
    container: nvcr.io/nvidia/mooncake:latest   # optional; default: job container
    args: []                                     # appended to mooncake_master
    # options.store_config: ...                  # vLLM, TensorRT-LLM, SGLang HiCache; rendered into /logs
    # placement.node: dedicated                  # share the reserved infra node with etcd/nats
    # external: 10.0.0.5:8700                    # a master that already runs; nothing launches
    # options: {rpc_port: 8700, metadata_port: 8701, metrics_port: 8702}   # the defaults
```

A recipe may run several masters; the engines below read the primary one (the only master, or the one
named `mooncake-master`), and each `mooncake-store` registers with the one its `options.master` names.
See [Several mooncake-master services](services.md#several-mooncake-master-services).

`MOONCAKE_MASTER`, `MOONCAKE_TE_META_DATA_SERVER`, and `MOONCAKE_LOCAL_HOSTNAME` are stamped on every worker. A `MOONCAKE_LOCAL_HOSTNAME` in a role's `env` pins the NIC.

## Quick Start (SGLang)

Minimum config to run mooncake:

```yaml
engine: sglang
roles:
  prefill:
    env:
      MOONCAKE_PROTOCOL: rdma
      MOONCAKE_GLOBAL_SEGMENT_SIZE: "4gb"
    args:
      disaggregation-transfer-backend: mooncake
      disaggregation-ib-device: "mlx5_0,mlx5_1"
  decode:
    env:
      MOONCAKE_PROTOCOL: rdma
      MOONCAKE_GLOBAL_SEGMENT_SIZE: "4gb"
    args:
      disaggregation-transfer-backend: mooncake
      disaggregation-ib-device: "mlx5_0,mlx5_1"
services:
  - name: mooncake-master
    type: mooncake-master
```

Even more minimal, just declare the master and let everything else default:

```yaml
engine: sglang
roles:
  prefill:
    args:
      disaggregation-transfer-backend: mooncake
  decode:
    args:
      disaggregation-transfer-backend: mooncake
services:
  - name: mooncake-master
    type: mooncake-master
```

### HiCache client config (SGLang)

SGLang's HiCache uses Mooncake as its storage tier (L3) with `hicache-storage-backend: mooncake`. That
client reads the `MOONCAKE_*` environment by default, where srtslurm always sets `MOONCAKE_TE_META_DATA_SERVER`
to the master's HTTP metadata server, so it cannot find segments registered through the P2P handshake, such as
those of an [EGM store](#decode-dram-store-egm). To give the HiCache client its own settings, set the master's
`options.store_config`:

```yaml
engine: sglang
roles:
  prefill:
    args:
      disaggregation-transfer-backend: mooncake
      enable-hierarchical-cache: true
      hicache-storage-backend: mooncake
  decode:
    args:
      disaggregation-transfer-backend: mooncake
services:
  - name: mooncake-master
    type: mooncake-master
    options:
      store_config:                 # SGLang MooncakeStoreConfig.from_file keys
        metadata_server: P2PHANDSHAKE
        protocol: nvlink
        global_segment_size: "0gb"  # a pure client: the stores own the segments
        device_name: ""
```

srtslurm writes `store_config` plus the primary master's `master_server_address` (`<infra_node_ip>:8700` by default) to
`/logs/mooncake_store_config.json` before the workers start, and sets
`SGLANG_HICACHE_MOONCAKE_CONFIG_PATH` to it on every role whose `args` set
`hicache-storage-backend: mooncake` (here prefill only). SGLang then loads the HiCache client from that
file instead of the environment. Notes:

- The file applies only to the HiCache client. SGLang's PD transfer engine does not read it: it always uses
  the P2P handshake and takes its transport from `MOONCAKE_PROTOCOL` in the role `env` (or `MC_FORCE_MNNVL`).
- A `hicache-storage-backend-extra-config` that names `master_server_address` takes precedence over the
  file in SGLang; leave it out.
- `MOONCAKE_LOCAL_HOSTNAME`, which srtslurm stamps on every worker, wins over a `local_hostname` in the
  file.
- Keys the file omits take SGLang's defaults, not the role env: `MOONCAKE_DEVICE` and
  `MOONCAKE_GLOBAL_SEGMENT_SIZE` in a role's `env` no longer reach the HiCache client once `store_config` is
  set, and only `protocol` falls back to `MOONCAKE_PROTOCOL`. An omitted `metadata_server` is the master's
  HTTP metadata server (`http://<infra_node_ip>:8701/metadata` by default), which plain `mooncake-store` services and
  the environment path use; an EGM store needs `P2PHANDSHAKE` set explicitly.
- With `protocol: rdma` and `metadata_server: P2PHANDSHAKE`, SGLang may reuse the PD transfer engine for
  HiCache (`SGLANG_HICACHE_MOONCAKE_REUSE_TE`, default on); any other protocol gets its own engine.
- A `store_config` that no role reads is refused at load. Without `store_config`, nothing changes:
  SGLang reads the environment.
- `store_config` is refused with an `external` master. Omit `store_config` and point `SGLANG_HICACHE_MOONCAKE_CONFIG_PATH` in the role's `env`
  at a config file of your own that names the external master.

## Quick Start (vLLM)

vLLM's `MooncakeStoreConnector` reads its configuration from a JSON file pointed to by `MOONCAKE_CONFIG_PATH` rather than directly from env vars, so the vLLM master entry takes an extra `options.store_config:` section that srtslurm renders into that JSON at job start:

```yaml
engine: vllm
roles:
  prefill:
    env:                                  # in-process Mooncake C++ knobs, per role
      MC_ENABLE_DEST_DEVICE_AFFINITY: "1"
      MC_STORE_CLIENT_METRIC: "1"
    args:
      kv-transfer-config: '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_buffer_device":"cuda","kv_connector_extra_config":{"enforce_handshake_compat":false}},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"load_async":true}}]}}'
  decode:
    env:
      MC_ENABLE_DEST_DEVICE_AFFINITY: "1"
      MC_STORE_CLIENT_METRIC: "1"
    args:
      kv-transfer-config: '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_buffer_device":"cuda","kv_connector_extra_config":{"enforce_handshake_compat":false}},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"load_async":true}}]}}'
services:
  - name: mooncake-master
    type: mooncake-master
    options:
      store_config:                       # rendered into the MOONCAKE_CONFIG_PATH JSON
        metadata_server: "P2PHANDSHAKE"
        global_segment_size: "100GB"
        local_buffer_size: "4GB"
        protocol: "rdma"
        device_name: "mlx5_0,mlx5_1"
```

Real-world production form: `MultiConnector` wraps `NixlConnector` (P2P transfer between prefill and decode) **and** `MooncakeStoreConnector` (shared store for cross-instance reuse), both with `kv_role: "kv_both"` so prefill and decode workers run identical connector stacks. srtslurm's validator accepts `MooncakeStoreConnector` standalone or wrapped in `MultiConnector`.

srtslurm stamps `MOONCAKE_MASTER`, `MOONCAKE_TE_META_DATA_SERVER`, `MOONCAKE_LOCAL_HOSTNAME`, and `MOONCAKE_CONFIG_PATH` on every worker; you supply the rest. `master_server_address` in `store_config` is also auto-filled with the primary master's address and ignored if set by hand.

The role `env:` maps are injected on the vLLM workers (not on the standalone `mooncake_master` daemon; the master gets the service entry's own `env`). Use them for in-process Mooncake C++ knobs like `MC_ENABLE_DEST_DEVICE_AFFINITY`, `MC_STORE_CLIENT_METRIC`, `MC_TE_METRIC`.

### Per-role store config (vLLM)

Prefill and decode often need different store settings, most commonly how much host memory each rank lends to the pool. Set those keys in `roles.<role>.mooncake_store_config`; they are layered over the service's `options.store_config` for that role only:

```yaml
roles:
  prefill:
    mooncake_store_config:
      global_segment_size: "64GB"      # each prefill rank lends 64 GiB
  decode:
    mooncake_store_config:
      global_segment_size: "128GB"     # each decode rank lends 128 GiB
services:
  - name: mooncake-master
    type: mooncake-master
    options:
      store_config:                    # shared by every role
        metadata_server: "P2PHANDSHAKE"
        protocol: "rdma"
        device_name: "mlx5_0,mlx5_1"
        local_buffer_size: "4GB"
```

A role with its own keys reads `/logs/mooncake_store_config_<role>.json` (its `MOONCAKE_CONFIG_PATH` points there); a role without them reads the shared `/logs/mooncake_store_config.json` as before, so recipes that set only `options.store_config` render unchanged. With `device_names_by_gpu`, the process-local file of such a role is `/logs/mooncake_store_config_<role>_gpu<physical-ids>.json` and keeps the role's keys. Sizes are read by vLLM's `_parse_size` (`GB`, `MB` and `KB` are powers of 1024). The role must run `MooncakeStoreConnector` (standalone or inside a `MultiConnector`), and keys every client of the pool must agree on (`metadata_server`, `protocol`, `tenant_id`, `master_server_address`) stay in `options.store_config`. See [`examples/vllm/dynamo-disagg-mooncake.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/vllm/dynamo-disagg-mooncake.yaml).

## Quick Start (TensorRT-LLM)

TensorRT-LLM's `mooncake-store` KV connector shares one Mooncake Store pool between context and generation servers. Use a TensorRT-LLM build that supports loading the connector's client JSON through `MOONCAKE_CONFIG_PATH` and the `capacity` role. Every rank reads that file before it looks at `kv_connector_config.mooncake_store`. srtslurm runs the same `mooncake_master` it runs for SGLang and vLLM, and gives each role its own client config:

```yaml
engine: trtllm
roles:
  prefill:
    args:
      kv_cache_config:
        use_kv_cache_manager_v2: true    # the connector needs KV cache manager v2; "auto" may not pick it
      cache_transceiver_config:          # v2 in disaggregated serving needs the Python NIXL transceiver
        backend: NIXL
        transceiver_runtime: PYTHON
      kv_connector_config:
        connector: mooncake-store        # no mooncake_store block
  decode:
    args:
      kv_cache_config:
        use_kv_cache_manager_v2: true
      cache_transceiver_config:
        backend: NIXL
        transceiver_runtime: PYTHON
      kv_connector_config:
        connector: mooncake-store
    mooncake_store_config:               # this role's client config keys, over store_config
      global_segment_size: 32GiB
services:
  - name: mooncake-master
    type: mooncake-master
    options:
      store_config:                       # TensorRT-LLM Mooncake client config keys, every role
        protocol: rdma
        device_name: "mlx5_0,mlx5_1"      # optional; empty lets Mooncake discover RDMA devices
        global_segment_size: 16GiB        # host memory each rank lends; byte counts or binary units
        stage_through_host: true          # copy through host memory; no GPUDirect RDMA needed
```

`global_segment_size` is inherited from the `mooncake-master` service's `options.store_config` unless a role overrides it in `roles.<role>.mooncake_store_config`. In this example, each prefill rank lends **16 GiB** and each decode rank lends **32 GiB**. If the decode override is omitted, both roles inherit **16 GiB per rank**. Use `global_segment_size` in these mappings: `segment_size` belongs to TensorRT-LLM's `kv_connector_config.mooncake_store` block and is rejected here because the client JSON would ignore it.

For every role whose `args` select the connector, srtslurm writes `/logs/mooncake_store_config_<role>.json` before workers start and sets `MOONCAKE_CONFIG_PATH` to it on that role's srun task, so every rank `trtllm-llmapi-launch` starts inherits it. The file layers, later wins: a per-role `role` default and `model_key` (the served model name), the service's `store_config`, then `roles.<role>.mooncake_store_config`; `master_server_address` is always the primary master's (`<infra_node_ip>:8700` by default):

| Role | Default `role` | What the server does with the pool |
| --- | --- | --- |
| `prefill`, `agg` | `both` | Looks up prefixes before computing them and stores what it computed. |
| `decode` | `capacity` | Lends its ranks' segments and never transfers: prompt KV reaches it over the cache transceiver. |

`model_key` names the checkpoint in the pool's keys. TensorRT-LLM gives it no default, so that two checkpoints sharing a pool cannot read each other's KV. An srtslurm pool belongs to one job, so recipes can omit it. All roles receive the same key, chosen in this order:

1. Explicit `services[].options.store_config.model_key` on the `mooncake-master` service.
2. `engine.served_model_name`, when set.
3. The basename of the resolved model path: `/models/checkpoint-revision-42` becomes `checkpoint-revision-42`, and `hf:Qwen/Qwen3-0.6B` becomes `Qwen3-0.6B`. Local paths use the checkpoint directory name before it is mounted at `/model` in workers.

Keys every server of the pool must agree on (`model_key`, `namespace`, `metadata_server`, `protocol`, `master_server_address`) cannot be set per role. The rest of the keys pass through to TensorRT-LLM's reader, which supplies its own defaults (`metadata_server: P2PHANDSHAKE`, `protocol: rdma`, `namespace: trtllm`, ...). Notes:

- The same recipe works with `frontend.type: trtllm_serve` and `frontend.type: dynamo` (remove the roles' `sidecar: true` for `trtllm_serve`). trtllm-serve skips its own pool provisioning when `MOONCAKE_CONFIG_PATH` is already set, and the Dynamo worker, whether `dynamo.trtllm` or the OpenEngine engine beside a sidecar, provisions nothing, so no wrapper is needed around any of them.
- srtslurm launches the native `mooncake_master` binary directly. A `capacity` role's ranks lend the memory, so separate donor processes are unnecessary.
- `global_segment_size` is per rank: a node needs its ranks times the segment size of host memory. TensorRT-LLM refuses `GB`/`MB`, because vLLM's reader of the same file scales them by 1024 and TensorRT-LLM's by 1000; write `GiB` or a byte count.
- Leave `local_hostname` unset so each rank uses its own address; a value in `store_config` would apply to every rank of the role. TensorRT-LLM does not read `MOONCAKE_LOCAL_HOSTNAME`, `MOONCAKE_MASTER`, or `MOONCAKE_TE_META_DATA_SERVER`; srtslurm still stamps them, and they are inert for these workers.
- Engine-side limits depend on the TensorRT-LLM build. These examples select KV cache manager v2 and the Python NIXL transceiver with `cache_transceiver_config: {backend: NIXL, transceiver_runtime: PYTHON}`. Check the installed engine's support before enabling attention DP or speculative decoding. On a cluster without GPUDirect RDMA, set `stage_through_host: true`.

## ATOM

ATOM's native Mooncake Store offload (`mooncake_store`, ROCm/ATOM 6858df15e) reads its client settings
from `mooncake_store.*` keys, not from the `MOONCAKE_*` environment, and its capacity comes from segment
owners: the worker's own client contributes no segment. With `mooncake-master` services in the recipe,
srtctl launches the masters and the owners (`mooncake-store` with
[`options.client`](services.md#per-numa-rdma-owners-optionsclient-optionsnuma)) and fills each opted-in
role's keys. A prefill or aggregated role opts in one of two ways, never both (ATOM refuses both); the
names are matched in any case, as ATOM reads them. A decode role may not opt in: ATOM refuses a P/D
consumer with an offload tier.

- **Connector path**: `roles.<role>.args.extra-kv-connectors` lists `{kv_connector: mooncake_store}`; srtctl
  fills its `kv_connector_extra_config` (`kv_role` stays ATOM's default, `offload`).
- **Env path**: `roles.<role>.env.ATOM_KV_OFFLOAD: mooncake_store`; srtctl writes
  `ATOM_KV_OFFLOAD_EXTRA_CONFIG` (compact JSON), unless the role sets it itself.

The keys are filled only where the recipe leaves them out, later wins:

| Layer | Keys |
| --- | --- |
| The primary master's `options.store_config` | Any `mooncake_store.*` key ATOM knows (`protocol`, `load_pool_mib`, `save_pool_mib`, `chunk_tokens`, ...), for every opted-in role |
| srtctl | `mooncake_store.local_hostname` (the worker's IP); where the Store is: `mooncake_store.pools` when the masters form pools, else `mooncake_store.master` and `mooncake_store.metadata` of the primary master as the worker's node reaches it |
| The recipe | The connector's `kv_connector_extra_config`; a recipe that names `master`, `metadata` or `pools` (there or in `store_config`) keeps its own and gets none from srtctl |

```yaml
roles:
  agg:
    env:
      ATOM_KV_OFFLOAD: mooncake_store     # srtctl writes ATOM_KV_OFFLOAD_EXTRA_CONFIG
services:
  - name: mooncake-master
    type: mooncake-master
    placement: {node: head}
    options:
      numa: 1
      store_config: {mooncake_store.protocol: rdma, mooncake_store.load_pool_mib: 1024}
  - name: mc-owner-numa0
    type: mooncake-store
    placement: {node: head}
    options: {numa: 0, client: {port: 8720, device_names: [rdma0, rdma1, rdma2, rdma3], global_segment_size: 274877906944}}
```

- **Pools.** With two or more masters that have RDMA devices (`options.rdma_device`, else the
  `device_names` of the `mooncake_client` owners registered with them), each opted-in worker gets
  `mooncake_store.pools`: RDMA device -> that master as the worker's node reaches it. A master placed on a
  role (`placement.node: prefill`) runs once per node of it, and each worker gets its own node's masters
  ([`examples/atom/atomesh-disagg-mooncake-pools.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/atom/atomesh-disagg-mooncake-pools.yaml)).
  ATOM requires every worker's NIC to have a pool, which srtctl cannot check: list the rails the workers'
  GPUs use. Pools need `protocol: rdma`, and `dp-load-balance: share_cache` or `prefix_spread` needs one
  shared pool, so both are refused with pools. Only a role that reads the pools (one that names no
  `master`, `metadata` or `pools` itself) resolves them, so only its nodes need a master per device. One master is one shared pool
  ([`examples/atom/atom-mooncake-store-numa.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/atom/atom-mooncake-store-numa.yaml)).
- **`MC_NUM_QP_PER_EP`.** ATOM's Store refuses any value but `1` in every Mooncake process. srtctl sets it
  on opted-in roles, the masters and the stores (with `HIP_VISIBLE_DEVICES=-1` and
  `CUDA_VISIBLE_DEVICES=-1` on the latter two, as ATOM's own launcher does); set it yourself on a P/D peer
  role that does not opt in, such as decode, whose transfer engine must match. Another value, or
  `MC_MS_AUTO_DISC=1`, on an opted-in role (its `env`, or a schema-1 `engine.mooncake_kv_store.env`) is
  refused at load.
- **Validation.** Also refused at load: a `store_config` key ATOM does not know, masters no role reads,
  `options.device_names_by_gpu` (vLLM only), and an opted-in role that needs one master when none is the
  primary and the masters form no pools.
- **Without a `mooncake-master` service** nothing changes: a recipe that launches its own Mooncake
  processes as `generic` services and writes the connector config by hand runs as before.

The InferenceX `dsv41flash` ATOM agentic recipe (`override_dep8_c128`) hand-writes a master and two
NUMA-bound owners as `generic` services plus the worker's `ATOM_KV_OFFLOAD_EXTRA_CONFIG`; the
single-node example above is the same shape with every address left to srtctl. Its ports (26051 and up)
fall in srtctl's MoRI-IO handshake block (26000-26063), which the option ports may not use; the defaults
(8700-8702 for a master, 8720 for an owner) are clear of every block.

## What srtslurm Owns vs What You Set

| Concern                                         | Owner     | Notes                                                                                                |
| ----------------------------------------------- | --------- | ---------------------------------------------------------------------------------------------------- |
| Launching `mooncake_master`                     | srtslurm  | The `mooncake-master` service: runs on the infra node (same node as etcd/nats; `placement.node: dedicated` shares their reserved node) before workers, gated on RPC `8700`, HTTP metadata `8701`, and admin HTTP `8702` (defaults; `options.rpc_port`, `metadata_port`, `metrics_port` move them). Its log is `service_mooncake-master.out`. |
| `MOONCAKE_MASTER` env var on workers            | srtslurm  | Always the primary master as the worker's node reaches it: `<infra_node_ip>:8700` by default. User values in role `env` are overridden. |
| `MOONCAKE_TE_META_DATA_SERVER` env var          | srtslurm  | Always the primary master's metadata server: `http://<infra_node_ip>:8701/metadata` by default.         |
| `MOONCAKE_LOCAL_HOSTNAME` env var               | srtslurm  | Auto-resolved per-worker via `runtime.network_interface`. User can override in role `env` for custom NICs. |
| `SGLANG_HICACHE_MOONCAKE_CONFIG_PATH` (SGLang)   | srtslurm  | With `options.store_config`, points the roles with `hicache-storage-backend: mooncake` at `/logs/mooncake_store_config.json`. |
| `MOONCAKE_CONFIG_PATH` (vLLM, TensorRT-LLM)      | srtslurm  | Always points to the JSON file srtslurm renders from `options.store_config:` (TensorRT-LLM: one file per role, `/logs/mooncake_store_config_<role>.json`; vLLM: that file only for a role with its own `mooncake_store_config`). Mounted under `/logs` in every worker. |
| `master_server_address` in `store_config`       | srtslurm  | (vLLM, TensorRT-LLM, SGLang) Always overridden with the primary master's address (`<infra_node_ip>:8700` by default). User values are ignored. |
| `role` in the TensorRT-LLM client config        | srtslurm  | Defaults to `both` for prefill and agg and `capacity` for decode; set it in `roles.<role>.mooncake_store_config` to override. |
| `model_key` in the TensorRT-LLM client config   | srtslurm  | Defaults to the served model name; set it in `options.store_config` to override. |
| `MOONCAKE_PROTOCOL`, `MOONCAKE_DEVICE`, etc.    | User      | Set in `roles.prefill.env` and `roles.decode.env`.                                                    |
| `disaggregation-transfer-backend: mooncake`     | User      | (SGLang only) Set in `roles.prefill.args` and `roles.decode.args`. srtslurm validates this is present. |
| `disaggregation-ib-device`                      | User      | (SGLang only) Set in `roles.prefill.args` and `roles.decode.args`. Format: `"mlx5_0,mlx5_1"` or JSON map. |
| `kv-transfer-config`                            | User      | (vLLM only) Set in `roles.prefill.args` and `roles.decode.args` to wire vLLM's `MooncakeStoreConnector`. |
| `kv_connector_config: {connector: mooncake-store}` | User   | (TensorRT-LLM only) Set in the `args` of each role that joins the pool, without a `mooncake_store` block. |

## Configuration Reference

### SGLang

```yaml
engine: sglang
roles:
  prefill:
    env:                                        # optional, per role
      MOONCAKE_PROTOCOL: rdma
      MOONCAKE_GLOBAL_SEGMENT_SIZE: "4gb"
      MOONCAKE_DEVICE: mlx5_0
      MOONCAKE_TE_META_DATA_SERVER: P2PHANDSHAKE
      # SGLang-specific staging buffer knobs:
      SGLANG_DISAGG_STAGING_BUFFER: "true"
      SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB: "64"
      SGLANG_DISAGG_STAGING_POOL_SIZE_MB: "4096"
    args:
      disaggregation-transfer-backend: mooncake
  decode:
    env:
      MOONCAKE_PROTOCOL: rdma
      MOONCAKE_GLOBAL_SEGMENT_SIZE: "4gb"
      MOONCAKE_DEVICE: mlx5_0
    args:
      disaggregation-transfer-backend: mooncake
services:
  - name: mooncake-master
    type: mooncake-master
    container: nvcr.io/nvidia/mooncake:latest  # optional, default: job container
    args: []                                    # optional, appended to mooncake_master
```

### vLLM

```yaml
engine: vllm
roles:
  prefill:
    env:                                 # optional, in-process Mooncake C++ knobs on the vLLM workers
      MC_ENABLE_DEST_DEVICE_AFFINITY: "1"
      MC_STORE_CLIENT_METRIC: "1"        # default 1 (enabled)
      MC_TE_METRIC: "0"                  # default 0 (disabled)
    args:
      kv-transfer-config: '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}'
  decode:
    env:
      MC_ENABLE_DEST_DEVICE_AFFINITY: "1"
    args:
      kv-transfer-config: '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}'
services:
  - name: mooncake-master
    type: mooncake-master
    container: ...                       # optional, default: job container
    args: []                             # optional, appended to mooncake_master
    options:
      store_config:                      # required for vLLM; rendered into MOONCAKE_CONFIG_PATH JSON
        metadata_server: "P2PHANDSHAKE"
        global_segment_size: "100GB"
        local_buffer_size: "4GB"
        protocol: "rdma"
        device_name: "mlx5_0,mlx5_1"
```

### Fields

On the `mooncake-master` service entry (the generic service fields such as `placement`, `external`, and `readiness` are in [Services](services.md#configuration-reference)):

- **`container`** (`str`, optional): Container image used for the `mooncake_master` srun. Defaults to the job container if unset. Useful when mooncake needs a different runtime than your worker container.
- **`args`** (`list[str]`, optional): Extra arguments appended to the standalone `mooncake_master` command. Use this for flags supported only by the Mooncake version in the selected container. The RPC, HTTP metadata, and metrics port flags are refused here because srtslurm configures worker endpoints and readiness checks from its own port values; set `options.rpc_port`, `options.metadata_port`, and `options.metrics_port` instead.
- **`options.rpc_port`**, **`options.metadata_port`**, **`options.metrics_port`** (`int`, default 8700, 8701, 8702): The master's ports. Two masters on one node need different ones.
- **`options.store_config`, SGLang**: The HiCache Mooncake client config, rendered for roles with `hicache-storage-backend: mooncake`; see [HiCache client config](#hicache-client-config-sglang).
- **`options.store_config`** (vLLM and TensorRT-LLM, `dict[str, Any]`): Pass-through dict rendered as JSON into the file pointed to by `MOONCAKE_CONFIG_PATH`. For TensorRT-LLM the keys are those of its Mooncake client config (`protocol`, `device_name`, `global_segment_size`, `local_buffer_size`, `namespace`, `metadata_server`, `transfer_batch_size`, `stage_through_host`, and `model_key`, which defaults to the served model name); sizes are byte counts or binary units, `role` defaults per role, and `mooncake_store`-block names (`segment_size`, `pool`, `run_dir`, `master_timeout`) are refused because the client config would ignore them.
- **`options.store_config`, vLLM**: Keys map 1:1 to vLLM's `MooncakeStoreConfig` dataclass, a mix of `str` (e.g. `protocol`), `int` (e.g. `port`), and human-readable size strings (e.g. `"4GB"`). srtslurm does not default these fields; values like `global_segment_size`, `protocol`, and `device_name` are hardware-specific and silently using a srtslurm-picked default is worse than failing loudly, so set them explicitly. `master_server_address` is auto-filled and any user value is ignored.

On the roles:

- **`roles.<role>.mooncake_store_config`** (TensorRT-LLM and vLLM, `dict[str, Any]`, optional): Store config keys for that role's workers, layered over `options.store_config`, for example a larger `global_segment_size` (or TensorRT-LLM's `role`). The role must select the store connector (TensorRT-LLM: `mooncake-store`; vLLM: `MooncakeStoreConnector`), and keys every client of the pool must agree on stay in `options.store_config` (TensorRT-LLM: `model_key`, `namespace`, `metadata_server`, `protocol`, `master_server_address`; vLLM: `metadata_server`, `protocol`, `tenant_id`, `master_server_address`). SGLang takes per-role Mooncake settings in `roles.<role>.env` instead.
- **`roles.<role>.env`** (`dict[str, str]`, optional): Env vars injected on that role's workers.
  - For **SGLang**, keys map directly to mooncake's environment variable names. See the [SGLang server_args.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/environ.py) and [mooncake_store.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py) for the full list.
  - For **vLLM**, this is for in-process Mooncake C++ knobs (`MC_*`) read by the transfer engine / store client. vLLM's connector itself reads configuration from `MOONCAKE_CONFIG_PATH` (the JSON rendered from `options.store_config:`), not from these env vars.
  - Setting `MOONCAKE_MASTER`, `MOONCAKE_TE_META_DATA_SERVER`, or `MOONCAKE_CONFIG_PATH` here is a no-op (srtslurm always wins).

Mooncake `v0.3.11+` adds NoF SSD-tier eviction flags. Enable them only in recipes using a compatible Mooncake image:

```yaml
services:
  - name: mooncake-master
    type: mooncake-master
    args:
      - --nof_eviction_high_watermark_ratio=0.9
```

Older Mooncake versions do not recognize this option, so leave it out of those recipes. The existing `--eviction_high_watermark_ratio` controls memory eviction; the `--nof_...` option independently controls the NVMe-over-Fabrics SSD tier.

## Standalone Store Services

Mooncake can run the Store as a standalone process per node, so workers use embedded clients with `MOONCAKE_GLOBAL_SEGMENT_SIZE=0` while dedicated stores own the DRAM segments. In srtslurm that is a `services:` entry with `type: mooncake-store`: it starts after the master is healthy and before workers, gets `MOONCAKE_MASTER`, `MOONCAKE_TE_META_DATA_SERVER`, and `MOONCAKE_LOCAL_HOSTNAME` from the runtime, and defaults its container to the `mooncake-master` entry's `container`. With several masters, `options.master` names the one it registers with.

```yaml
services:
  - name: mooncake-master
    type: mooncake-master
  - name: store
    type: mooncake-store
    placement:
      node: workers          # or prefill / decode for per-role segment sizes
    args:
      - --port
      - "8800"
    env:
      MOONCAKE_PROTOCOL: rdma
      MOONCAKE_DEVICE: "mlx5_0,mlx5_1"
      MOONCAKE_GLOBAL_SEGMENT_SIZE: 100gb
    readiness:
      port: 8800
```

The worker side stays in the roles' `env` (`roles.prefill.env` / `roles.decode.env`). See [Services](services.md#example-standalone-mooncake-stores) for the full shape, per-role entries, and the co-location rules. `options.client` runs Mooncake's C++ `mooncake_client` as the owner instead, and `options.numa` binds a store or master to one NUMA node; see [Per-NUMA RDMA owners](services.md#per-numa-rdma-owners-optionsclient-optionsnuma).

### Decode-DRAM store (EGM)

On GB200/GB300-class nodes with extended GPU memory (EGM) enabled, decode nodes can lend their host DRAM
to the prefill workers' HiCache as Mooncake segments read and written over NVLink. Prefill nodes keep
their own DRAM for the HiCache host tier (L2), and the decode nodes' DRAM becomes the shared L3:

```yaml
engine: sglang
roles:
  prefill:
    args:
      disaggregation-transfer-backend: mooncake
      enable-hierarchical-cache: true
      hicache-storage-backend: mooncake
  decode:
    args:
      disaggregation-transfer-backend: mooncake
services:
  - name: mooncake-master
    type: mooncake-master
    args: ["--allocation_strategy=free_ratio_first"]
    options:
      store_config:
        metadata_server: P2PHANDSHAKE
        protocol: nvlink
        global_segment_size: "0gb"
        device_name: ""
  - name: decode-dram
    type: mooncake-store
    placement:
      node: decode
    options:
      egm:
        lend_gib_per_socket: 400
```

The `decode-dram` service starts on every decode node before the workers and mounts one EGM segment per
NUMA socket: up to 400 GiB, less a 64 GiB reserve, sized from the socket's free memory and page cache.
It is ready once every socket has mounted, and the job fails when one cannot. The prefill workers read
the [HiCache client config](#hicache-client-config-sglang) rendered from `store_config`, a pure NVLink
client of those segments. [Services](services.md#example-decode-node-dram-as-egm-segments) describes
the options, the launcher, and its requirements on the container and the step.

- `--allocation_strategy=free_ratio_first` makes the master place each put on the segment with the most
  free space instead of a random one (Mooncake's default is `random`), so the sockets fill evenly.
- [`examples/features/mooncake-egm-store.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/features/mooncake-egm-store.yaml) is a runnable version.

## Master Metrics Endpoint

The `mooncake_master` admin HTTP server is always exposed on port `8702` (`options.metrics_port`) on the infra node and starts before workers do (srtslurm waits for it). It serves:

- `GET /metrics`: Prometheus text format (master + transfer-engine counters)
- `GET /metrics/summary`: human-readable summary
- `GET /health`, `/role`, `/ha_status`, `/leader`
- `GET /query_key`: used by Dynamo's KV router shared-cache path

To scrape from outside the cluster, point your collector at `http://<infra_node_ip>:8702/metrics`. The infra node IP is logged at job start.

## Validation

srtslurm rejects disaggregated recipes that declare a `mooncake-master` service without a matching `disaggregation-transfer-backend: mooncake` in `roles.prefill.args` or `roles.decode.args`. This catches the common mistake where the master process launches but workers fall back to default transport:

```text
ValidationError: a mooncake-master service is configured but neither roles.prefill.args
nor roles.decode.args has 'disaggregation-transfer-backend: mooncake'.
Add it to both roles (and 'disaggregation-ib-device') so workers actually
use the mooncake master srtslurm launches for you.
```

Both dash and underscore forms (`disaggregation-transfer-backend`, `disaggregation_transfer_backend`) are accepted. The vLLM check looks for a Mooncake connector in each role's `kv-transfer-config`.

A `store_config` that no worker reads is refused: SGLang reads it only on roles with `hicache-storage-backend: mooncake`, and TokenSpeed not at all. An [EGM store](#decode-dram-store-egm) needs `store_config` to set `metadata_server: P2PHANDSHAKE` and `protocol: nvlink`.

For TensorRT-LLM, srtslurm checks at load what the workers would otherwise reject in every rank after the model has loaded:

- A `mooncake-master` service needs at least one role with `kv_connector_config.connector: mooncake-store`, and those roles must not also set a `mooncake_store` block: TensorRT-LLM would read the srtslurm config instead of it.
- Each rendered config needs a non-empty `model_key` and a known `role`; sizes must be byte counts or binary units (`local_buffer_size` at least 1, `global_segment_size` at least 0), `transfer_batch_size` must be positive, and `stage_through_host` must not be a string (TensorRT-LLM reads `"false"` as true).
- `store_config` and `roles.<role>.mooncake_store_config` must not carry `mooncake_store`-block keys (`segment_size`, `pool`, `run_dir`, `master_timeout`), which the client config would ignore.
- `roles.<role>.mooncake_store_config` needs a `mooncake-master` service and a role that selects the connector, must not set keys the whole pool shares, and is refused on SGLang roles. The same holds for vLLM roles, which must run `MooncakeStoreConnector` and, with `device_names_by_gpu`, must not set `device_name`.
- A role that selects the connector without a `mooncake-master` service must name its pool itself: `MOONCAKE_CONFIG_PATH` in its `env`, or, when trtllm-serve runs the engine (`frontend.type: trtllm_serve`, or a Dynamo sidecar), a `mooncake_store` block with its own `run_dir` and one worker. Every TensorRT-LLM rank runs under `trtllm-llmapi-launch`, so it reads a config trtllm-serve rendered only back from `run_dir`, which one server owns; `dynamo.trtllm` renders none.
- `external` on the `mooncake-master` service is refused for TensorRT-LLM.

## Common Configurations

### RDMA / InfiniBand

The most common production setup:

```yaml
engine: sglang
roles:
  prefill:
    env:
      MOONCAKE_PROTOCOL: rdma
      MOONCAKE_GLOBAL_SEGMENT_SIZE: "4gb"
      MOONCAKE_DEVICE: "mlx5_0,mlx5_1"
    args:
      disaggregation-transfer-backend: mooncake
      disaggregation-ib-device: "mlx5_0,mlx5_1"
  decode:
    env:
      MOONCAKE_PROTOCOL: rdma
      MOONCAKE_GLOBAL_SEGMENT_SIZE: "4gb"
      MOONCAKE_DEVICE: "mlx5_0,mlx5_1"
    args:
      disaggregation-transfer-backend: mooncake
      disaggregation-ib-device: "mlx5_0,mlx5_1"
services:
  - name: mooncake-master
    type: mooncake-master
```

For a per-GPU IB device map, pass JSON to `disaggregation-ib-device`:

```yaml
roles:
  prefill:
    args:
      disaggregation-ib-device: '{"0": "mlx5_0", "1": "mlx5_1", "2": "mlx5_2", "3": "mlx5_3"}'
```

### TCP

For development / clusters without RDMA:

```yaml
engine: sglang
roles:
  prefill:
    env:
      MOONCAKE_PROTOCOL: tcp
      MOONCAKE_GLOBAL_SEGMENT_SIZE: "4gb"
    args:
      disaggregation-transfer-backend: mooncake
  decode:
    env:
      MOONCAKE_PROTOCOL: tcp
      MOONCAKE_GLOBAL_SEGMENT_SIZE: "4gb"
    args:
      disaggregation-transfer-backend: mooncake
services:
  - name: mooncake-master
    type: mooncake-master
```

### Custom Master Container

Pin a specific mooncake build for the master process:

```yaml
services:
  - name: mooncake-master
    type: mooncake-master
    container: nvcr.io/nvidia/mooncake:24.10
```

The workers continue to use the job's main container; only the master process uses the override.

## Troubleshooting

### Master fails to start within 120s

srtslurm waits up to 120 seconds for `mooncake_master` to bind on port 8700. If it times out, check:

- `service_mooncake-master.out` in the run's log directory, which usually shows a binary-not-found or RDMA setup error
- Whether `mooncake_master` is on `$PATH` inside the master container. If you're using a custom container, verify it has the mooncake binaries installed.
- Whether port 8700 is already in use on the infra node from a previous failed run (rare, but can happen if cleanup was interrupted)

### Workers connect but transfers stall

Almost always a `MOONCAKE_LOCAL_HOSTNAME` resolution issue. srtslurm auto-resolves it via `runtime.network_interface`. Verify in the worker log's `Env:` line that each worker has its own node's IP, not `localhost` or another worker's IP.

If your cluster uses a separate RDMA NIC from the primary interface, override it with the right IP. A `MOONCAKE_LOCAL_HOSTNAME` in a role's `env` applies to every worker of that role, so for true per-worker overrides you'd need to set `runtime.network_interface` cluster-wide via `srtslurm.yaml`.

### "Either MOONCAKE_MASTER or MOONCAKE_CLIENT is not set"

This error from SGLang means the worker started before `MOONCAKE_MASTER` was injected. Check that a `mooncake-master` service is declared in the recipe; the env var is only auto-set when that entry exists. Run `srtctl dry-run -f recipe.yaml` and look for `mooncake` in the env table.

### "ValidationError: a mooncake-master service is configured but neither..."

You declared a `mooncake-master` service but forgot `disaggregation-transfer-backend: mooncake` in `roles.prefill.args` and `roles.decode.args`. Add it to both roles; see [Validation](#validation) above.
