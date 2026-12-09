# SGLang Router Mode

This page explains the sglang router mode for prefill-decode (PD) disaggregation, an alternative to the default Dynamo frontend architecture.

## Table of Contents

- [Overview](#overview)
- [Configuration](#configuration)
  - [Router Arguments](#router-arguments)
  - [Frontend Environment Variables](#frontend-environment-variables)
- [Architecture Modes](#architecture-modes)
  - [Single Router](#single-router-enable_multiple_frontends-false)
  - [Multiple Routers](#multiple-routers-enable_multiple_frontends-true-default)
- [How Router Distribution Works](#how-router-distribution-works)
- [Port Configuration](#port-configuration)
  - [Bootstrap Port](#bootstrap-port)
  - [Server Port](#server-port)
- [Complete Example](#complete-example)
- [Troubleshooting](#troubleshooting)
- [Comparison with Dynamo](#comparison-with-dynamo)

---

## Overview

By default, srtctl uses **Dynamo frontends** to coordinate between prefill and decode workers. This requires NATS/ETCD infrastructure and the `dynamo` package.

**SGLang Router** (`frontend.type: sglang-router`) is an alternative that uses sglang's native `sglang_router` (Model Gateway) for aggregated replicas or PD disaggregation. For a single aggregate worker with no router at all, use `frontend.type: sglang`: the worker binds the public port itself (see `examples/sglang/sglang-direct-agg.yaml`). In schema 1 recipes `frontend.type: sglang` meant the router; `srtctl migrate` rewrites it.

| Feature        | Dynamo Frontends           | SGLang Router              |
| -------------- | -------------------------- | -------------------------- |
| Infrastructure | NATS + ETCD + dynamo       | sglang_router only         |
| Routing        | Dynamo's coordination      | sglang's native PD routing |
| Scaling        | nginx + multiple frontends | nginx + multiple routers   |

## Configuration

Enable sglang router in your recipe's `frontend` section:

```yaml
frontend:
  type: sglang-router
```

That's it. The workers will launch with `sglang.launch_server` instead of `dynamo.sglang`, and the router will handle request distribution.

### Router Arguments

Pass extra CLI args to the router:

```yaml
frontend:
  type: sglang-router
  args:
    kv-overlap-score-weight: 1
    router-temperature: 0
    no-kv-events: true # boolean flags (no value)
    router-ttl: 120.0
```

For dynamo frontend, use the same `args` field:

```yaml
frontend:
  type: dynamo
  args:
    router-mode: "kv"
    router-reset-states: true
```

### Frontend Environment Variables

Pass environment variables to frontend processes:

```yaml
frontend:
  type: sglang-router
  env:
    MY_CUSTOM_VAR: "value"
```

## Architecture Modes

### Single Router (`enable_multiple_frontends: false`)

The simplest mode - one router on node 0, no nginx:

```yaml
frontend:
  type: sglang-router
  enable_multiple_frontends: false
```

```mermaid
flowchart LR
    client["Client"] --> router
    subgraph node0["Node 0"]
        router["sglang-router :8000"] --> prefill["Prefill worker"]
        router --> decode["Decode worker"]
    end
```

- Router directly on port 8000
- Good for testing or small deployments
- No load balancing overhead

### Multiple Routers (`enable_multiple_frontends: true`, default)

The default `load_balancer: nginx` proxies traffic to the router replicas. Set
`load_balancer: client` to expose the replicas directly to the benchmark.
[Client-side load balancing](frontends.md#client-side-load-balancing)

```yaml
frontend:
  type: sglang-router
  enable_multiple_frontends: true # default
  num_additional_frontends: 9 # default, total = 1 + 9 = 10 routers
```

```mermaid
flowchart TB
    client["Client"] --> nginx["nginx :8000 (node 0)"]
    nginx --> router0["sglang-router :30080 (node 0)"]
    nginx --> router1["sglang-router :30080 (node 1)"]
    nginx --> router2["sglang-router :30080 (node 2)"]
    router0 & router1 & router2 --> workers
    subgraph workers["Workers"]
        prefill0["Prefill worker 0"]
        prefill1["Prefill worker 1"]
        decode0["Decode worker 0"]
        decode1["Decode worker 1"]
    end
```

- nginx on node 0 listens on port 8000 (public)
- Routers listen on port 30080 (internal)
- nginx round-robins requests to routers
- Routers distributed across nodes using same logic as Dynamo frontends

If the cluster rejects raising open-file limits inside the nginx container, keep the default (`frontend.nginx_raise_ulimit: false` or unset). If you need the previous high-nofile behavior, set `frontend.nginx_raise_ulimit: true` or a cluster default in `srtslurm.yaml` — see [Configuration Reference](frontends.md#frontend).

## How Router Distribution Works

The `num_additional_frontends` setting controls how many additional routers spawn beyond the first:

| Setting                       | Total Routers | Distribution                     |
| ----------------------------- | ------------- | -------------------------------- |
| `num_additional_frontends: 0` | 1             | Node 0 only                      |
| `num_additional_frontends: 4` | 5             | Node 0 + 4 distributed           |
| `num_additional_frontends: 9` | 10            | Node 0 + 9 distributed (default) |

Routers are distributed across available nodes using ceiling division:

```
nodes_per_router = ceil((total_nodes - 1) / num_additional_frontends)
```

## Port Configuration

### Bootstrap Port

The sglang router needs the **disaggregation bootstrap port** to connect to prefill workers. This must match the `disaggregation-bootstrap-port` in your sglang config:

```yaml
roles:
  prefill:
    args:
      disaggregation-bootstrap-port: 30001 # Must match
      # ... other config
  decode:
    args:
      disaggregation-bootstrap-port: 30001 # Must match
      # ... other config
```

The default bootstrap port is `30001` (matching most recipes). If you use a different port, ensure it's consistent across prefill and decode configs.

### Server Port

Workers listen on port `30000` by default. This is standard sglang behavior and doesn't need configuration.

### Metrics

Tachometer (on by default) scrapes this frontend like any other, but the Model Gateway and native
`sglang.launch_server` workers need two flags that srtctl now passes for you:

- The gateway only starts its Prometheus listener when `--prometheus-port` is given. srtctl adds
  `--prometheus-port 29000 --prometheus-host 0.0.0.0` (the router's own default port) unless your
  `frontend.args` set `prometheus-port` / `prometheus-host`, and points tachometer's `frontend*`
  target at that port, not at the routing port.
- Workers serve Prometheus `/metrics` on their HTTP port only with `--enable-metrics`. srtctl adds it
  to every `sglang.launch_server` launch under `frontend.type: sglang-router` unless the role's `args`
  already set `enable-metrics`. Only the leader rank of a multi-node worker binds the HTTP server, so
  followers are not targeted.

Dynamo workers are unaffected: they expose metrics on their system port without either flag.

## Complete Example

Here's a full recipe using sglang router:

```yaml
schema: 2
name: "deepseek-r1-sglang-router"

model:
  path: "deepseek-r1-fp4"
  container: "sglang-latest"
  precision: "fp4"

resources:
  gpu_type: "gb300"
  gpus_per_node: 4

frontend:
  type: sglang-router
  enable_multiple_frontends: true
  num_additional_frontends: 3 # 4 total routers

engine: sglang
roles:
  prefill:
    nodes: 2
    workers: 2
    args:
      model-path: /model/
      tensor-parallel-size: 4
      disaggregation-mode: prefill
      disaggregation-bootstrap-port: 30001
      disaggregation-transfer-backend: nixl
      # ... other prefill settings
  decode:
    nodes: 2
    workers: 2
    args:
      model-path: /model/
      tensor-parallel-size: 4
      disaggregation-mode: decode
      disaggregation-bootstrap-port: 30001
      disaggregation-transfer-backend: nixl
      # ... other decode settings

benchmark:
  type: "sa-bench"
  isl: 128000
  osl: 8000
  concurrencies: "16x32"
```

## Troubleshooting

### Port Conflicts

If you see `bind() to 0.0.0.0:8000 failed (Address already in use)`:

- This means nginx and a router are both trying to use port 8000
- Ensure you're using the latest template (routers use port 30080 internally)

### Router Not Connecting to Workers

Check that:

1. `disaggregation-bootstrap-port` matches in prefill/decode configs
2. Workers are fully started before router tries to connect
3. Network connectivity between router and worker nodes

### Benchmark Can't Reach Endpoint

Check that the target listens on port 8000 and is reachable from the client
node. In client load balancing mode, check each URL in `SRT_FRONTEND_URLS`.

## Comparison with Dynamo

| Aspect         | Dynamo Frontends                    | SGLang Router            |
| -------------- | ----------------------------------- | ------------------------ |
| **Startup**    | Slower (NATS/ETCD + dynamo install) | Faster (just sglang)     |
| **Complexity** | More moving parts                   | Simpler                  |
| **Maturity**   | Production-tested                   | Newer                    |
| **Config**     | Via dynamo.sglang                   | Via sglang.launch_server |
| **Scaling**    | Same nginx approach                 | Same nginx approach      |

Both modes support the same `enable_multiple_frontends` and `num_additional_frontends` settings for horizontal scaling.
