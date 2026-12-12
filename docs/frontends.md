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

### Frontend log on node-local disk

The Dynamo frontend writes its log synchronously to stderr, and srun sends that stream to `<log_dir>/<node>_frontend_<i>.out`. When the job's log directory is on a shared filesystem, a write that blocks there blocks the frontend with it, and every request it is serving waits. `frontend.log_dir` moves that file to a directory on the frontend's own node:

```yaml
frontend:
  type: dynamo
  log_dir: /tmp/srtctl-frontend-logs
```

With it set:

- Before the frontends start, srtctl creates `<frontend.log_dir>/<job_id>/` on every frontend node with one bare-host srun per node (the same launcher as `host_setup`; its output is `host_frontend_log_dir_<node>.out`). srun does not create the directory of `--output`, so a node where this fails fails the job.
- Each frontend runs with `srun --output <frontend.log_dir>/<job_id>/<node>_frontend_<i>.out`. srun opens that file on the node that runs the step, so the writes go to local disk.
- On the way out of every job, after the frontends have stopped and before failure details and post-processing, srtctl copies each file to `<log_dir>/<node>_frontend_<i>.out` (the name it has without the option) and removes the node-local copy (`host_frontend_log_copy_<node>.out`). A failed copy is logged with the node, leaves the file where it was, and does not change the job's exit code. If the orchestrator itself is killed before its cleanup runs, nothing is copied.

Readers of the frontend log:

| Reader | With `frontend.log_dir` |
| --- | --- |
| Readiness (`/health`, worker URLs) | Unaffected: it polls HTTP and never reads the log. |
| Failure details at the end of a failed job | Reads `<log_dir>/<node>_frontend_<i>.out` after the copy. |
| Post-processing (log archive and upload, failure analysis) | Runs after the copy and finds the file under its usual name. |
| DSight and other post-run tools that glob `*_frontend_*.out` | Find the copied file. |
| Status log streaming (`reporting.status`) | No live frontend log; the copied file is uploaded by the streamer's remaining flushes during post-processing and its final flush. |
| `srtctl monitor`, the MCP job tools, `tail -f` on the log directory | No live frontend log while the job runs; read it on the frontend node under `<frontend.log_dir>/<job_id>/`, or in the log directory once the job has ended. |

`frontend.log_dir` must be an absolute path and is rejected for every frontend type other than `dynamo` and `dynamo-direct`. `srtctl dry-run` prints where the frontend log goes. When `SRTCTL_OUTPUT_SUFFIX` is set (two orchestrators in one allocation), the per-job directory is `<job_id><suffix>`.

### trtllm_serve frontend

`type: trtllm_serve` runs the `trtllm-serve disaggregated` orchestrator as the router (for `engine: trtllm`). Instead of the dynamo request plane, srtctl collects the prefill/decode worker addresses and writes a static `ser.yaml` (`context_servers` = prefill, `generation_servers` = decode), then launches the orchestrator on the head node. The trtllm workers are started as `trtllm-serve` OpenAI servers rather than `dynamo.trtllm`.

Because the orchestrator is a single process, set `enable_multiple_frontends: false` (the nginx + multi-router path is not supported). A configuration can be switched between the two TRT-LLM serving stacks by changing `frontend.type` between `dynamo` and `trtllm_serve` and, for `trtllm_serve`, removing the roles' `sidecar: true` (sidecar mode requires the Dynamo frontend); start from the `examples/trtllm/dynamo-disagg.yaml` and `examples/trtllm/trtllm-serve-disagg.yaml` examples.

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
