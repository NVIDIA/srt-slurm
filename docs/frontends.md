# Frontends and Dynamo

The `frontend:` block (which router fronts the workers) and the `dynamo:` block (how Dynamo is installed and wired). Router-specific pages: [SGLang Router](sglang-router.md), [sgl-router](sgl-router.md), [Dynamo direct-to-engine](dynamo-direct.md), [vLLM Router](vllm-router.md), [Shepherd Model Gateway](smg.md), [llm-d Router](llm-d.md), [Infera Router](infera.md).

## frontend

Frontend/router configuration.

```yaml
frontend:
  # Frontend type: "dynamo" (default), "infera", "sglang-router", "vllm-router", "smg", "llm-d", direct "sglang", "vllm", "trtllm_serve",
  # or "none" for a services-only job (no router, no OpenAI endpoint, no worker-count health gate; only
  # valid without engine roles, see services[].nodes)
  type: dynamo

  # Where it runs; see placement
  placement:
    node: head

  # Scaling
  enable_multiple_frontends: true     # Enable router replicas on multi-node jobs
  num_additional_frontends: 9         # Additional routers (total = 1 + this)
  load_balancer: nginx               # nginx | client

  # Optional: raise nofile for nginx (shell ulimit + worker_rlimit_nofile in nginx.conf).
  # Default false. Set true on clusters that allow it; can also set nginx_raise_ulimit in srtslurm.yaml.
  # nginx_raise_ulimit: true

  # CLI args passed to the frontend/router
  args:
    router-mode: "kv"                 # dynamo: router-mode
    policy: "cache_aware"             # sglang-router: policy
    no-kv-events: true                # boolean flags

  # Dynamo only: the --router-policy-config document, as a path (under configs/,
  # or absolute in the container) or inline as here.
  router_policy_config:
    worker_selection:
      prefill:
        type: dynamo-two-tier-cost-fn
        parameters:
          cache_threshold: 0.0
          balance_abs_threshold: 1000000000
          balance_rel_threshold: 1000000000.0
      decode: default

  # Environment variables for frontend processes
  env:
    MY_VAR: "value"

  # Optional static-router image; defaults to model.container
  # container_image: vllm-router
```

Fields: [FrontendConfig](schema-reference.md#frontendconfig), [PlacementConfig](schema-reference.md#placementconfig).

#### Frontends on a dedicated node

A single frontend process can become the bottleneck at high request rates, and
replicas on worker nodes compete with the engines for host CPU and memory. With
`placement.node: dedicated` and `enable_multiple_frontends: true`, the Dynamo
frontend (`dynamo` or `dynamo-direct`) runs NGINX and `num_additional_frontends + 1`
replicas on the dedicated node, however many worker nodes the job has. Left unset,
`num_additional_frontends` starts two replicas there and logs a warning; set it to
choose the count. NGINX listens on port 8000 and the replicas on consecutive ports
from 8180; recipe validation rejects a count whose ports would reach another port
srtctl assigns (85 replicas fit). The benchmark client shares the node unless
`benchmark.placement.node` places it elsewhere. The
[Mocker example](https://github.com/NVIDIA/srt-slurm/blob/main/examples/mocker/dynamo-dedicated-frontends.yaml)
runs two replicas.

```yaml
frontend:
  type: dynamo
  placement:
    node: dedicated
  enable_multiple_frontends: true
  num_additional_frontends: 1   # two replicas
  numa_bind: [0, 1]             # replica 0 on NUMA node 0, replica 1 on NUMA node 1
```

`numa_bind: true` binds every frontend process to NUMA node 0
(`numactl --cpunodebind=0 --membind=0`). A list spreads the replicas that share a
node across NUMA nodes: replica `i` binds to entry `i` modulo the list's length.
List NUMA nodes that have CPUs (`numactl --hardware`); some systems expose GPU
memory as extra NUMA nodes without CPUs.

Only Dynamo frontend replicas share a node: their one listener is the HTTP port
(`--http-port`, which also serves metrics), and each replica gets its own. A
listener turned on through `frontend.args` keeps one fixed port in every replica
and collides on the shared node; for example `kserve-grpc-server` binds
`--grpc-metrics-port` (8788), and validation warns about it. Run one replica for
such options. Other routers keep one replica per worker node, behind NGINX on the
dedicated node, and `load_balancer: client` keeps its replicas on worker nodes.
With `enable_multiple_frontends: false` the dedicated node runs a single frontend.

#### NGINX session affinity

On multi-node jobs with multiple frontends behind NGINX, enable consistent
hashing to keep a session on one frontend. The
[Mocker example](https://github.com/NVIDIA/srt-slurm/blob/main/examples/mocker/dynamo-nginx-affinity.yaml) sends a parent
request and a child request through the same public endpoint.

```yaml
frontend:
  type: dynamo
  enable_multiple_frontends: true
  load_balancer: nginx
  nginx_session_affinity: true
  nginx_session_affinity_header: X-Dynamo-Session-ID
  nginx_session_affinity_parent_header: X-Dynamo-Parent-Session-ID
```

The client supplies the headers. For AgentX with a compatible AIPerf client,
set `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID: "true"` in
`benchmark.env`. NGINX hashes the first nonempty value from the optional
parent header, the session header and finally `$request_id`. It forwards both
headers unchanged. Use only ASCII letters, digits and hyphens in header names.

If the parent sends session ID `A`, a child sending session ID `B` and parent
ID `A` also hashes on `A`. Both headers must use the same ID space. For
example, if sessions use `X-Correlation-ID`, the parent value must be the
parent's correlation ID.

A grandchild that names its direct parent `B` hashes on `B` and may reach
another frontend. To keep a whole tree together, configure the affinity
parent header to read a separate root ID supplied by the client on every
descendant. Keep the direct parent header for Dynamo. A few large trees
can concentrate traffic on a single frontend.

NGINX picks the frontend; the Dynamo router then sees each request's own session
header. Set `nginx_tree_affinity: true` to forward a request that carries the
parent header with the parent's ID as its session header, so the router handles
the request as part of its direct parent's session. Requests without the parent
header pass unchanged, and the parent header is forwarded as sent: Dynamo drops a
parent ID equal to the session ID
([`lib/llm/src/protocols/agents.rs`](https://github.com/ai-dynamo/dynamo/blob/v1.7.1/lib/llm/src/protocols/agents.rs#L67-L71),
Dynamo 1.7.1). Tree affinity requires `nginx_session_affinity_parent_header`,
naming a header other than `nginx_session_affinity_header`, and applies wherever
NGINX runs, with or without `nginx_session_affinity`.

```yaml
frontend:
  nginx_session_affinity: true
  nginx_session_affinity_parent_header: X-Dynamo-Parent-Session-ID
  nginx_tree_affinity: true
```

The rewrite is one level deep. If root `A` spawns `B` and `B` spawns `C`, `B`'s
requests reach the router as session `A`, but `C`'s reach it as session `B`, an
ID the router has not seen from `B` itself. To group a deeper tree under its
root, have the client send the root's ID on every descendant in a header of its
own (for example `X-Root-Session-ID`) and name that header in
`nginx_session_affinity_parent_header`; NGINX then hashes and forwards the whole
tree as session `A`, and `X-Dynamo-Parent-Session-ID` still reaches Dynamo with
the direct parent.

The router then treats a parent and its subagents as one session, also for
per-session lifecycle and policy. With `X-Dynamo-Session-ID` as the session
header, NGINX drops `X-Dynamo-Session-Final` from requests that carry the parent
header, so a subagent's end-of-session hint does not end its parent's session.
A router policy that keeps per-session state sees the merged session: Dynamo's
ThunderAgent request classifier, for example, runs one request per session at a
time, so concurrent subagents of one parent would wait for each other.

#### NGINX listen backlog and request buffering

```yaml
frontend:
  nginx_listen_backlog: 16384     # listen 8000 backlog=16384;
  nginx_request_buffering: false  # proxy_request_buffering off;
```

`nginx_listen_backlog` sets the backlog of NGINX's public listen socket. NGINX's
default (511 on Linux) can overflow when many clients connect at once; the kernel
caps the value at `net.core.somaxconn`. `nginx_request_buffering: false` streams
each request body to the frontend as it arrives instead of reading the whole body
first, which NGINX does in a temporary file for bodies above
`client_body_buffer_size` (4 MiB with this option). Both keep NGINX's defaults
unless set.

#### Client-side load balancing

Set `frontend.load_balancer: client` to send requests directly to the frontends. With
`enable_multiple_frontends: true` on a multi-node job, srtctl selects up to
`num_additional_frontends + 1` replicas from worker nodes other than the head. The
replicas listen on port 8000, and each passes its readiness check before the
benchmark starts. For example, two replicas require two eligible worker nodes.
srtctl warns when the recipe sets non-default nginx options, such as session
affinity, in client mode.

The benchmark receives `SRT_FRONTEND_URLS` as comma-separated HTTP base URLs in
replica order. A single-frontend allocation produces one URL. Clients that use a
single endpoint can use `SRT_FRONTEND_HOST` and `SRT_FRONTEND_PORT` for the first
frontend. See [Using multiple frontend URLs](benchmarks.md#using-multiple-frontend-urls).

#### Dynamo router policy

`frontend.router_policy_config` is the file Dynamo's `--router-policy-config` reads, given as a path or written inline. srtctl does not interpret it: Dynamo validates it at startup, so every section Dynamo accepts works.

```yaml
frontend:
  router_policy_config: router-policies/two-tier.yaml   # under configs/, or an absolute container path
```

```yaml
frontend:
  router_policy_config:                                 # the document itself
    worker_selection:
      aggregated: dynamo-two-tier-cost-fn
```

| Value | What the frontend gets |
| --- | --- |
| A relative path | `--router-policy-config /configs/<path>`: a file under srtctl's `configs/` directory, which every container mounts |
| An absolute path | `--router-policy-config <path>`: a file inside the container; mount it with `extra_mount` if it is not already there |
| A mapping | The mapping is written unchanged to `/logs/router_policy_config.yaml` and that path is passed. The run's log directory keeps the file |

The document's sections:

| Top-level key | Configures |
| --- | --- |
| `worker_selection` | The worker-selection policy per role (`aggregated`, `prefill`, `decode`, `encode`): a bare type name, or a mapping with `type` and `parameters` |
| `request_classifier` | Request classifier plugins (admission control) |
| `default_policy_class`, `policy_classes` | Policy-class queues: quantum, TTFT SLO, busy thresholds, queue limits |
| `models` | Per-model policy-class profiles |
| `router` | Process-wide router settings such as `use_kv_events` and `router_ttl_secs` |

The sections are described in Dynamo's [router configuration guide](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md). The policy types Dynamo ships (`dynamo-two-tier-cost-fn`, `dynamo-sticky-min-load`, `kvcr`, `least-loaded`, ...) need no rebuild; to run a policy of your own, see [Custom routing strategies](#custom-routing-strategies).

An inline document is part of the recipe, so it can be overridden and swept like any other field, for example `--set frontend.router_policy_config.worker_selection.aggregated.parameters.cache_threshold=0.5`. A path keeps one policy file shared by several recipes.

`router_policy_config` cannot be combined with `frontend.args.router-policy-config` or a `DYN_ROUTER_POLICY_CONFIG` environment variable.

See [SGLang Router](sglang-router.md) for detailed architecture.

### trtllm_serve frontend

`type: trtllm_serve` runs the `trtllm-serve disaggregated` orchestrator as the router (for `engine: trtllm`). Instead of the dynamo request plane, srtctl collects the prefill/decode worker addresses and writes a static `ser.yaml` (`context_servers` = prefill, `generation_servers` = decode), then launches the orchestrator on the head node. The trtllm workers are started as `trtllm-serve` OpenAI servers rather than `dynamo.trtllm`.

Because the orchestrator is a single process, set `enable_multiple_frontends: false` (the nginx + multi-router path is not supported). A configuration can be switched between the two TRT-LLM serving stacks by changing `frontend.type` between `dynamo` and `trtllm_serve` and, for `trtllm_serve`, removing the roles' `sidecar: true` (sidecar mode requires the Dynamo frontend); start from the `examples/trtllm/dynamo-disagg.yaml` and `examples/trtllm/trtllm-serve-disagg.yaml` examples. To port a trtllm-serve deployment's routing, environment and engine settings to Dynamo and check parity, follow the [trtllm-serve-to-dynamo](https://github.com/NVIDIA/srt-slurm/blob/main/.agents/skills/trtllm-serve-to-dynamo/SKILL.md) skill.

**Worker metrics default.** srtctl sets `return_perf_metrics: true` in the `args` of every role a `trtllm_serve` recipe uses (prefill and decode, or agg), creating the mapping when the recipe has none. This is a setdefault: an explicit `return_perf_metrics: false` in the recipe wins and is warned about. trtllm-serve mounts a worker's `/prometheus/metrics` route only when the engine runs with that flag, and TensorRT-LLM's own default is `false`, so without it Tachometer's `backend_*` endpoints answer HTTP 404 and the capture has no worker-level data. The route carries the per-request series (request latency, TTFT, TPOT, queue/prefill/decode time, token counters); it applies independently of `observability.enabled`, which keeps its own expansion. The same load step also sets `enable_iter_perf_stats: false` unless the recipe or observability says otherwise (see [Iteration statistics default](engines.md#trt-llm-metrics-publication)), so the route carries the per-request series only and the workers skip TensorRT-LLM's per-iteration statistics.

### vllm frontend

`type: vllm` runs aggregate vLLM jobs **without Dynamo**. The OpenAI-compatible HTTP server is the aggregate `vllm serve` worker itself: there is no separate router/frontend process, and srtctl skips NATS/etcd startup.

Use this for aggregate throughput benchmarks where Dynamo orchestration is not needed. Disaggregated prefill/decode layouts still require a real router such as Dynamo (`frontend.type: dynamo`).

**Requirements**

| Constraint | Value |
| ---------- | ----- |
| `engine` | `vllm` |
| Job layout | Aggregate only (`roles.agg`); no prefill/decode roles |
| `roles.agg.workers` | Exactly `1`; scale across nodes with `roles.agg.nodes`, not with replicas |
| `enable_multiple_frontends` | `false` (nginx + multi-router path is unsupported) |

Nothing load-balances between aggregate endpoints here, so `roles.agg.workers: 2` is rejected at load time: the extra replica would either idle behind the single public address or collide on the port. Use `frontend.type: dynamo` when you want several aggregate replicas behind one endpoint.

**Single-node example**

```yaml
frontend:
  type: vllm
  enable_multiple_frontends: false

resources:
  gpus_per_node: 8

engine: vllm
roles:
  agg:
    nodes: 1
    workers: 1
    args:
      tensor-parallel-size: 8
```

**Multi-node example (TP/PP across nodes)**

```yaml
frontend:
  type: vllm
  enable_multiple_frontends: false

resources:
  gpus_per_node: 8

engine: vllm
roles:
  agg:
    nodes: 2
    workers: 1
    args:
      tensor-parallel-size: 8
      pipeline-parallel-size: 2
```

srtctl launches one `vllm serve` process per node. The endpoint leader (`node_rank=0`) binds the public OpenAI port; follower ranks run headless engine workers. Multi-node coordination flags (`--master-addr`, `--nnodes`, `--node-rank`, `--headless`) are derived from the allocated topology: **do not set them in the recipe**.

`master-port` / `master_port` remains an optional recipe override and is passed to every node rank. Set it when jobs may share a leader node and need distinct vLLM rendezvous ports; otherwise vLLM's default is used.

When one `vllm serve` runs a `data-parallel-size` pool with internal load balancing across nodes (this frontend, and routers that address one URL per pool, such as SMG), its engines handshake over vLLM's fixed `--data-parallel-rpc-port` (default 29550) on the leader; vLLM opens that port only when the pool has engines on other nodes, and takes the DP address from `--master-addr` ([vLLM `9c1d45c`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/engine/arg_utils.py#L2560-L2586)). srtctl gives each such pool its own port from the `dp_rpc` port block, so two pools led from one node do not collide. A recipe `data-parallel-rpc-port` is kept as is. Single-node pools keep vLLM's defaults.

**Topology-managed `args` keys**

The following keys are owned by srtctl and are stripped at runtime if present in `roles.<role>.args` for a vLLM role:

- `headless`
- `host`, `port`
- `master-addr` / `master_addr`
- `nnodes`
- `node-rank` / `node_rank`

Existing recipes that still contain these keys generally continue to work because the values are ignored. One exception is `headless` combined with the default `dp_launch_mode: per_node` and `data-parallel-size`: engine validation rejects that combination before direct-vLLM command construction, so remove `headless` from such recipes. `srtctl dry-run` emits a **WARNING** for each accepted key so operators can clean up recipes over time.

Health checks, benchmark clients, and `SRT_FRONTEND_HOST` target the **aggregate endpoint leader** (the node running the public `vllm serve`), not necessarily the Slurm head node.

To use vLLM's Rust OpenAI frontend in managed-engine mode, set `engine.vllm_serve_binary` to `vllm-rs`. An absolute path is also accepted when the executable is installed in the container but is not on `PATH`:

```yaml
frontend:
  type: vllm
  enable_multiple_frontends: false

engine:
  type: vllm
  vllm_serve_binary: /usr/local/lib/python3.12/dist-packages/vllm/vllm-rs
roles:
  agg:
    nodes: 1
    workers: 1
    args:
      tensor-parallel-size: 4
      tokenizer-mode: hf
      reasoning-parser: auto
      tool-call-parser: auto
```

The default remains `vllm`, so existing recipes continue to use the Python frontend. This setting only changes direct `frontend.type: vllm` jobs; Dynamo, sidecar, and `vllm-router` launch paths are unchanged.

Compare with `frontend.type: dynamo` + `engine: vllm`, which keeps Dynamo as the request router and uses `python3 -m dynamo.vllm` workers discovered through etcd.

### vllm-router frontend

`type: vllm-router` launches the official vLLM Router in front of direct `vllm serve` workers. It supports aggregate replicas and disaggregated P/D topologies without Dynamo or NATS/etcd. See [vLLM Router](vllm-router.md) for complete topology examples and the division of responsibility between the upstream vLLM backend topology and Router adapter.

`engine.connector: moriio` (AMD MoRI-IO on ROCm) switches the same frontend to the Router's discovery mode. srtctl launches one Router on the head node with `--kv-connector moriio --vllm-discovery-address 0.0.0.0:36367` and no worker URLs, gives every prefill and decode worker a role-aware `MoRIIOConnector` `--kv-transfer-config` that carries the Router's address, the worker's own routable IP and HTTP port, and the handshake and notify listeners the port allocator reserved for it, and waits on the Router's `/health`, which answers 503 until a prefill and a decode have registered. Both roles must run the connector, the topology must be prefill/decode, and `frontend.enable_multiple_frontends` must be `false`. See [MoRI-IO discovery](vllm-router.md#mori-io-discovery).

## dynamo

Dynamo installation configuration. `source` says where Dynamo comes from; exactly one of `pypi`, `wheel`, or `git` + `rev`.

```yaml
dynamo:
  source:
    git: https://github.com/ai-dynamo/dynamo
    rev: refs/pull/14000/head # a commit, a tag, or a PR head; never a branch name
    # sha: <filled in by srtctl apply>
```

```yaml
dynamo:
  source:
    pypi: "1.4.2"             # a release from PyPI
```

```yaml
dynamo:
  source:
    wheel: "1.5.0.dev20260901" # a staged nightly wheel
```

Fields: [DynamoConfig](schema-reference.md#dynamoconfig), [DynamoSourceConfig](schema-reference.md#dynamosourceconfig).

| `source` key | Meaning |
| --- | --- |
| `pypi` | An `ai-dynamo` release from PyPI, e.g. `"1.4.2"` |
| `wheel` | An exact `ai-dynamo` nightly version installed from staged wheels; the matching `ai-dynamo-runtime` wheel is installed automatically |
| `git` + `rev` | Clone and build with maturin. `git` defaults to the upstream repository when only `rev` is given, so a fork is `git: https://github.com/<you>/dynamo` |
| `patches` | With `git`: Cargo dependency replacements applied tree-wide before the build. Each entry is a full `<crate> = <spec>` TOML line |
| `router_plugin_crate` | With `git`: a Rust crate of router plugins linked into the frontend build. See [Custom routing strategies](#custom-routing-strategies) |
| `sha` | Written by `srtctl apply`; the commit `rev` resolved to |

**Notes**:

- Set `install: false` if your container already has dynamo pre-installed.
- `source.wheel` stages the exact `ai-dynamo` and `ai-dynamo-runtime` wheels, then installs those files with dependency resolution inside the container. Missing Python dependencies are fetched from PyPI and the NVIDIA package index, so compute nodes need access to those indexes. Set `DYNAMO_INDEX_URL` and `DYNAMO_EXTRA_INDEX_URL` in the recipe's top-level `environment:` to override the indexes for both prefetch on the batch host and installation inside worker containers. Overrides under `roles.<role>.env` apply only to installation in that role's worker containers.
- `source` is the same shape `services[].source` uses.
- `rev` must be immutable: a commit SHA, a tag such as `v1.4.2`, or `refs/pull/<n>/head` for an unmerged PR. `main`, `master`, and `HEAD` are rejected; pin the commit you mean.
- `srtctl apply` resolves a non-commit `rev` with `git ls-remote`, writes the commit as `source.sha` into the submitted `config.yaml` (comments preserved, the recipe on disk is untouched), and echoes it as `pinned_sources` in `--json` output. The job builds that commit and the `/configs/dynamo-wheels` cache is keyed by it, so two runs of one recipe cannot silently build different code because the PR moved. If the login node cannot reach the remote, the submit continues with a warning and the compute node fetches the ref by name.
- `srtctl dry-run` prints the resolved Dynamo source.

### Custom routing strategies

Dynamo's frontend picks a worker for each request with a worker-selection policy: a filter, one or more scorers, and a picker, written in Rust against `dynamo_kv_router::plugins` ([Write Custom Routing Strategies](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-worker-selection.mdx)). A policy is compiled into the frontend, so trying one normally means a private Dynamo build. `dynamo.source.router_plugin_crate` does that build inside the job:

```yaml
dynamo:
  source:
    git: https://github.com/ai-dynamo/dynamo
    rev: 08cfa4ff200168975ddb902f2d25ceb02be888fa
    router_plugin_crate: router-plugins/least-active   # under configs/, or an absolute container path

frontend:
  type: dynamo
  router_policy_config:
    worker_selection:
      aggregated:
        type: srtctl-example-least-active              # a type the crate registers
        parameters:
          active_request_weight: 1.0
```

```mermaid
flowchart LR
    Crate["router_plugin_crate<br/>(configs/router-plugins/...)"] --> Copy["copied into the Dynamo checkout<br/>lib/router-plugins/srtctl-plugin"]
    Copy --> Link["cargo add: fills the bindings'<br/>plugin catalog slot"]
    Link --> Build["maturin build<br/>ai-dynamo-runtime wheel"]
    Build --> Cache["/configs/dynamo-wheels/<br/>&lt;rev&gt;-plugin-&lt;crate digest&gt;"]
    Cache --> Frontend["dynamo.frontend<br/>--router-policy-config"]
    WS["frontend.router_policy_config"] --> Frontend
```

The crate:

- is one Rust library crate with `pub fn register(registry: &mut RouterPluginRegistry) -> Result<(), ...>` at its root, registering each policy type (and any request classifier) by name. That is the signature of Dynamo's plugin catalog, so the crate fills the catalog slot directly, and its policies are added beside the ones Dynamo ships.
- depends on `dynamo-kv-router` in whatever way lets it compile where you write it: a `git` + `rev` dependency (as the example does, so `cargo check` and `cargo test` run in the crate directory on their own), or a `path` into a local Dynamo checkout as Dynamo's guide shows. In the job, srtctl replaces that one line in the crate's top-level `Cargo.toml` with the kv-router of the checkout it builds, because a plugin must be built against the same Dynamo as the frontend that links it. Other dependencies are used as written.
- lives under srtctl's `configs/` directory (mounted at `/configs` in every container), or at an absolute container path that the recipe mounts with `extra_mount`.

To write a strategy, copy [`configs/router-plugins/least-active`](https://github.com/NVIDIA/srt-slurm/tree/main/configs/router-plugins/least-active) (one scorer, one picker, one YAML parameter), change the package name, the policy type name and the logic, and point the recipe at the copy. [`examples/features/dynamo-router-plugin.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/features/dynamo-router-plugin.yaml) runs it against two `dynamo.mocker` workers, so a job needs no model weights.

To iterate, edit the crate and resubmit. The build cache directory is `/configs/dynamo-wheels/<rev>-plugin-<digest>`, where the digest covers every file in the crate except `target/` and `.git/` and is computed on the node when the job installs Dynamo. An edited crate therefore builds once, on the first job that sees it, and an unchanged crate reuses its wheel in about ten seconds. Changing only `frontend.router_policy_config` never rebuilds. Each crate version leaves one cache directory behind; delete old `*-plugin-*` directories when they add up.

Limits:

- A git source only (`source.git` + `rev`). The Dynamo at `rev` must have the plugin catalog slot ([ai-dynamo/dynamo#12536](https://github.com/ai-dynamo/dynamo/pull/12536)); the build stops with an error otherwise. The plugin API changed in Dynamo 1.7, so build against the `rev` you wrote the crate for.
- Every rebuild is a full release build of the Python bindings (several minutes); nothing is reused between crate versions.
- A compile error in the crate fails the Dynamo install, so the job fails at frontend start. Run `cargo check` in the crate first.
- An unknown policy type or invalid `parameters` stops the frontend at startup.
- Workers install the same wheel as the frontend; only the frontend uses the plugins.

The v1 spelling of this (`dynamo.version`, `dynamo.hash`, `dynamo.top_of_tree`, `dynamo.wheel`, `dynamo.cargo_patches`) is documented in [legacy-v1.md](legacy-v1.md); `srtctl migrate` rewrites it.

### Native sidecar mode

Native sidecar mode runs each framework's native engine beside a Dynamo sidecar. See [Native Sidecars](sidecars.md) for configuration, worker launch behavior, and [vLLM versions and timeline](sidecars.md#vllm-sidecar-versions-and-timeline).
