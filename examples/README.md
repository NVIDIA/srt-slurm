# Examples

Small starting points, one per frontend and topology. The matrix examples serve the same model (Qwen3-0.6B) on one node so the files differ only in the frontend and the prefill/decode layout, and a full matrix run finishes in minutes. The feature examples include additional topologies and build prerequisites. They are not performance claims. Copy one, change the model, GPU type, topology, and engine flags to match your target, then `srtctl dry-run -f <config>` before submitting.

## Matrix

| Backend | Dynamo frontend | Native router | Router-free direct |
| --- | --- | --- | --- |
| SGLang | `sglang/dynamo-agg.yaml`, `sglang/dynamo-disagg.yaml` | `sglang/sglang-router-agg.yaml`, `sglang/sglang-router-disagg.yaml`, `sglang/sgl-router-disagg.yaml` (SGLang's Rust `sgl-router`), `sglang/smg-disagg.yaml` (SMG), `sglang/dynamo-direct-disagg.yaml` (Dynamo frontend dialing the engines' native gRPC, no sidecar or etcd), `sglang/llm-d-agg.yaml`, `sglang/llm-d-disagg.yaml`, `sglang/llm-d-dp-ranks.yaml` (llm-d EPP behind Envoy; P/D through the llm-d sidecar; attention-DP per-rank routing through `llm_d_dp_rank_proxy.py`) | `sglang/sglang-direct-agg.yaml` |
| vLLM | `vllm/dynamo-agg.yaml`, `vllm/dynamo-disagg.yaml`, `vllm/dynamo-disagg-mooncake.yaml` (Mooncake Store pool, per-role segment size) | `vllm/vllm-router-agg.yaml`, `vllm/vllm-router-disagg.yaml`, `vllm/vllm-router-moriio-disagg.yaml` (ROCm, MoRI-IO discovery), `vllm/vllm-router-mooncake-disagg.yaml` (MooncakeConnector), `vllm/smg-agg.yaml`, `vllm/smg-dep16.yaml`, `vllm/smg-disagg-grpc.yaml` (SMG; P/D over gRPC with NIXL), `vllm/llm-d-agg.yaml`, `vllm/llm-d-disagg.yaml` (llm-d EPP behind Envoy; P/D through the llm-d sidecar), `vllm/llm-d-dp-ranks.yaml` (llm-d routing to every external-LB DP rank by its KV-cache events) | `vllm/vllm-direct-agg.yaml` |
| TRT-LLM | `trtllm/dynamo-agg.yaml`, `trtllm/dynamo-disagg.yaml`, `trtllm/dynamo-disagg-multinode.yaml` (TP16 decode across two 8-GPU nodes: one srun, one host per rank under `--distribution=arbitrary`), `trtllm/dynamo-disagg-mooncake.yaml` (Mooncake Store pool) | `trtllm/trtllm-serve-disagg.yaml`, `trtllm/trtllm-serve-disagg-mooncake.yaml` (Mooncake Store pool), `trtllm/smg-agg.yaml` (SMG) | `trtllm/trtllm-serve-agg.yaml` |
| TokenSpeed | `tokenspeed/dynamo-agg.yaml`, `tokenspeed/dynamo-disagg.yaml` | `tokenspeed/smg-agg.yaml`, `tokenspeed/smg-disagg.yaml` (SMG, gRPC engines) | |
| Mocker | `mocker/dynamo-agg.yaml` | | |

- **Dynamo frontend**: workers register with etcd and the Dynamo frontend routes (KV-aware here); the request plane is tcp and NATS is not started unless a plane asks for it. Dynamo is installed at job start via `dynamo.source` (`pypi:` here) unless the container ships it (`dynamo.install: false`, as the TRT-LLM examples do).
- **Native router**: the engine's own router in front of plain engine workers. No Dynamo, NATS, or etcd. SGLang uses the Model Gateway (`frontend.type: sglang-router`), vLLM the official vLLM Router (`vllm-router`), TRT-LLM `trtllm-serve disaggregated` with a generated `ser.yaml`. The `smg` examples put the engine-agnostic [Shepherd Model Gateway](../docs/smg.md) (`frontend.type: smg`) in front of the same workers, run from its own image.
- **Router-free direct**: one worker owns the public port. `frontend.type: sglang`, `frontend.type: vllm`, and `frontend.type: trtllm_serve` in aggregate mode launch no router process.
- **Mocker**: `dynamo.mocker` stands in for an engine, so the whole orchestration path runs without loading weights. The fastest way to validate a cluster config.

Aggregated examples run two TP1 workers; disaggregated examples run one TP1 prefill and one TP1 decode worker on the same node (`decode.nodes: colocate` places decode on the prefill node's spare GPUs).

Every example is written in the 2.0 layout: `engine:` names the engine (a string, or a mapping with engine-wide knobs), `roles:` holds everything about each worker role, and there is no `backend:` block. The v1 layout is documented in [../docs/legacy-v1.md](../docs/legacy-v1.md); `srtctl migrate -f <recipe> --in-place` rewrites a v1 recipe.

## Features

| File | Shows |
| --- | --- |
| [features/sglang-sidecar-multinode-dp.yaml](features/sglang-sidecar-multinode-dp.yaml) | One SGLang aggregate worker across two one-GPU nodes, global TP2/attention DP2, one sidecar per node, with KV routing |
| [features/sglang-sidecar-multinode-disagg-dp.yaml](features/sglang-sidecar-multinode-disagg-dp.yaml) | One TP2/attention DP2 prefill worker and one TP2/attention DP2 decode worker across four one-GPU nodes, with one sidecar per node, NIXL transfer, and KV routing |
| `features/sweep.yaml` | `sweep:` plus `{placeholder}` substitution; one job per combination |
| `features/override.yaml` | `base` plus `override_*` and `zip_override_*` variants in one file |
| `features/nsys-extract.yaml` | Nsight capture and default kernel SQLite extract on one SGLang worker |
| `features/profiling.yaml` | `profiling:` torch capture on an aggregated worker |
| `features/observability-vllm.yaml` | `observability.enabled: true` on a TP2 vLLM worker behind the Dynamo frontend: nsys with vLLM's NVTX scopes, tachometer, and the DCGM, node and process exporters. See [../docs/profiling.md](../docs/profiling.md#observability-capture) |
| [`features/amd-power-telemetry.yaml`](features/amd-power-telemetry.yaml) | SGLang on MI300X with AMD device-metrics-exporter power collection. Set the `sglang-rocm` container alias and `visible_devices_env: ROCR_VISIBLE_DEVICES` in `srtslurm.yaml`. See [power telemetry](../docs/power-telemetry.md#amd-amd-device-metrics) |
| [`features/nvswitch-power-telemetry.yaml`](features/nvswitch-power-telemetry.yaml) | SGLang on an HGX node with GPU power plus NVSwitch rail power from a second exporter on the host DCGM hostengine. See [power telemetry](../docs/power-telemetry.md) |
| `features/services.yaml` | `services:` sidecar (an HTTP log browser on the head node) with a `readiness:` port gate |
| [`features/file-readiness.yaml`](features/file-readiness.yaml) | Services publish a marker file per instance; `readiness.file` waits for initialization through the shared logs directory |
| `features/mlperf-client.yaml` | `benchmark.type: custom` driving the MLPerf inference-endpoint client in its own image; placeholder paths, a reference rather than a runnable example |
| `features/infra-services.yaml` | etcd and NATS as declared services on a dedicated node with a NATS payload limit; the implied exporters overridden or switched off |
| `features/dynamo-source.yaml` | `dynamo.source:` building Dynamo from a git tag (or a PR head via `--set dynamo.source.rev=refs/pull/<n>/head`), pinned to a commit at submit |
| `features/dynamo-router-plugin.yaml` | `dynamo.source.router_plugin_crate:` a custom routing strategy (a Rust worker-selection policy crate under `configs/router-plugins/`) built into the Dynamo frontend and selected with `frontend.router_policy_config`, against two mocker workers |
| `features/node-hooks.yaml` | `host_setup:` pre-run and post-run commands on each node's bare host, driven by `configs/node-hooks.sh`: arbitrary shell commands, one per line, from `HOOK_PRE` / `HOOK_POST` block scalars in the recipe environment, with per-command logging and a state snapshot |
| [`features/mooncake-egm-store.yaml`](features/mooncake-egm-store.yaml) | Decode nodes lend each NUMA socket's host DRAM as Mooncake EGM segments (`services[].type: mooncake-store` with `options.egm`), the prefill workers' SGLang HiCache L3 over NVLink through the client config srtctl renders from the master's `options.store_config`. Needs GB200/GB300-class nodes with EGM enabled. See [../docs/mooncake-kv-store.md](../docs/mooncake-kv-store.md#decode-dram-store-egm) |
| `features/lmcache-server.yaml` | `services[].type: lmcache-server` plus `connector: lmcache-mp`: an LMCache DRAM tier, one server per worker node started before the workers and gated on its healthcheck; LMCache flags go under `args`. Needs a vLLM image that ships LMCache (the `vllm-lmcache` alias). See [../docs/services.md](../docs/services.md#service-types) |
| `features/lmcache-server-disagg.yaml` | The same tier on the prefill side only: the server placed on prefill nodes and a hand-written `MultiConnector` (NIXL plus LMCache MP) in the prefill args, which srtctl passes through untouched |
| `features/lmcache-server-sglang.yaml` | The same server next to aggregated SGLang workers: SGLang's `enable-lmcache` flag, with srtctl pointing each worker at the server on its node (`LMCACHE_MP_HOST`/`LMCACHE_MP_PORT`). Needs an SGLang image that ships LMCache (the `sglang-lmcache` alias) |
| `features/vllm-failover.yaml` | `engine.failover:` shadow engine recovery: a GPU Memory Service sidecar and a parked standby engine per vLLM worker, relaunched in place after a crash. Needs a container that ships `gpu_memory_service` (the `dynamo-vllm` alias, an `nvcr.io/nvidia/ai-dynamo/vllm-runtime` image). See [../docs/shadow-engine-recovery.md](../docs/shadow-engine-recovery.md) |
| `docker/vllm-agg-1gpu.yaml` | One vLLM worker on one GPU with direct image and `hf:` model references, for `launcher: docker` on a GPU VM without Slurm. See [../docs/cluster-config.md](../docs/cluster-config.md#launcher) |
| [`features/log-spool.yaml`](features/log-spool.yaml) | `output.spool_dir`: srun writes step logs to the batch host's local disk and srtctl copies them into the log directory every 30 s and at teardown, on two Dynamo mocker workers. See [Step logs on local disk](../docs/config-reference.md#step-logs-on-local-disk-spool_dir) |
| [`mocker/dynamo-dedicated-frontends.yaml`](mocker/dynamo-dedicated-frontends.yaml) | `frontend.placement.node: dedicated` with `enable_multiple_frontends`: NGINX and two Dynamo frontends on a node of their own, each frontend on its own port and NUMA node (`numa_bind: [0, 1]`), NGINX session-tree affinity (`nginx_tree_affinity`), a listen backlog, and unbuffered request bodies, in front of two mocker workers. See [Frontends on a dedicated node](../docs/frontends.md#frontends-on-a-dedicated-node) |
| `host/vllm-agg-1gpu.yaml` | One vLLM worker on one GPU, run from the local `PATH` with no containers, benchmarked by a custom `vllm bench serve` command, for `launcher: host` on a machine without Slurm or Docker. See [../docs/cluster-config.md](../docs/cluster-config.md#launcher-host) |
| [`host/srtslurm-ssh.yaml.example`](host/srtslurm-ssh.yaml.example) | Copyable `targets:` to run this host recipe, or [`docker/vllm-agg-1gpu.yaml`](docker/vllm-agg-1gpu.yaml), entirely on another machine over passwordless SSH, with no checkout there; includes the commands to probe the machine and to follow, stop and copy a job. See [Jobs over SSH](../docs/cluster-config.md#jobs-over-ssh) |
| `features/worker-restart.yaml` | `roles.<role>.restart:` relaunching a killed worker in place with backoff; serves with `benchmark.type: manual` so you can SIGKILL a worker step and watch the sweep log |
| `features/chaos.yaml` | `chaos:` concurrent fault injection timeline (`kill`, `freeze`, `rolling_restart`) on two Dynamo mocker workers; records UTC timestamps and resolved targets in `logs/chaos_events.json` |
| `features/dynamo-fault-tolerance.yaml` | End-to-end Dynamo fault tolerance on SGLang: KV-aware routing with `kv_events`, in-flight request migration (`migration-limit: 5`), automatic worker restart, observability, and a concurrent `chaos:` timeline (`kill`, `freeze`, `rolling_restart` with `wait_ready`) |
| `features/sglang-weight-cache.yaml` | SGLang fast engine recovery on the existing machinery: a generic per-worker service runs SGLang's weight cache daemon (tensors kept in HBM, handed out over CUDA IPC), the engines start with `--weight-cache-mode client` and skip the disk load, and `roles.<role>.restart` relaunches a killed engine in place. Needs SGLang v0.5.19+; see [docs/sglang-weight-cache.md](../docs/sglang-weight-cache.md) |

See [Native sidecar mode](../docs/sidecars.md) for configuration and lifecycle behavior. The [TRT-LLM disaggregated sidecar example](trtllm/dynamo-sidecar-disagg.yaml) runs GLM-5.2 with OpenEngine gRPC and a sidecar for each prefill and decode endpoint. Mount the model's HF cache at `/hf/hub` for offline use. The short `sa-bench` workload checks connectivity. The vLLM and TRT-LLM examples behind the Dynamo frontend set `sidecar: true` on every role, except `features/vllm-failover.yaml`. The [vLLM aggregate sidecar example](vllm/dynamo-sidecar-agg.yaml) runs one TP1 `vllm-rs` worker beside its Dynamo sidecar; Tachometer scrapes both the sidecar's runtime metrics and the engine's `vllm:*` metrics ([Metrics](../docs/sidecars.md#metrics)).

## Cluster aliases

The examples reference two kinds of aliases that `srtslurm.yaml` resolves:

```yaml
model_paths:
  qwen3-0.6b: /path/to/Qwen3-0.6B          # or use path: "hf:Qwen/Qwen3-0.6B" in the recipe

containers:
  sglang: /path/to/sglang.sqsh              # SGLang image; Dynamo examples pip-install ai-dynamo into it
  sglang-rocm: /path/to/sglang-rocm.sqsh    # SGLang ROCm image, for features/amd-power-telemetry.yaml
  vllm: /path/to/vllm.sqsh                  # vLLM image with the vllm-router executable
  trtllm: /path/to/tensorrtllm-runtime.sqsh # Dynamo TRT-LLM runtime image (ships ai-dynamo and trtllm-serve); the trtllm/dynamo-* examples need TensorRT-LLM 1.4.0rc3 or later
  tokenspeed: /path/to/dynamo-tokenspeed.sqsh # TokenSpeed image with ai-dynamo's dynamo.tokenspeed (see ../docs/tokenspeed.md)
  dynamo-vllm: /path/to/vllm-runtime.sqsh   # Dynamo vLLM runtime image (ships ai-dynamo and gpu_memory_service), for features/vllm-failover.yaml
  vllm-lmcache: /path/to/vllm-lmcache.sqsh  # vLLM image with LMCache installed, for features/lmcache-server.yaml and -disagg.yaml
  sglang-lmcache: /path/to/sglang-lmcache.sqsh  # SGLang image with LMCache installed, for features/lmcache-server-sglang.yaml
  sgl-router: /path/to/sgl-router.sqsh      # Optional shell-capable sgl-router image (upstream lmsysorg/sgl-router is distroless; extract its binary to configs/sgl-router instead, see docs/sgl-router.md)
  smg: /path/to/smg.sqsh                    # Shepherd Model Gateway image (lightseekorg/smg), the router for the smg examples
  llm-d-vllm: /path/to/llm-d-vllm.sqsh      # vLLM image with epp, pd-sidecar and envoy on PATH, for the vllm/llm-d-* examples (docs/llm-d.md#images)
  llm-d-sglang: /path/to/llm-d-sglang.sqsh  # SGLang image with epp, pd-sidecar and envoy on PATH, for the sglang/llm-d-* examples (docs/llm-d.md#images)
```

## Optional GPU temperature

To retain temperature with the existing power collector, add this telemetry block
to a NVIDIA example and resolve `dcgm-exporter` to the exporter image in your
cluster configuration:

```yaml
telemetry:
  enabled: true
  provider: dcgm-power
  required: false
  dcgm_exporter:
    container_image: dcgm-exporter
```

The same exporter response supplies `DCGM_FI_DEV_POWER_USAGE` and optional
`DCGM_FI_DEV_GPU_TEMP` (other exporters name theirs in `gpu_metrics.temperature`). Samples v3 retain Celsius in `temperature_c`; an exporter
without that metric leaves the cell empty. No extra sampler is launched.
Temperature does not establish a valid energy measurement: that still requires
benchmark measurement windows and power validation. Deploy v3-compatible readers
before upgrading the collector. See [power telemetry](../docs/power-telemetry.md).

## Validation

CI validates every file under `examples/`, expanding sweep and override files into their variants. Run the same check locally with:

```bash
uv run python -c "
from pathlib import Path
from srtctl.core.config import validate_config_file
for p in sorted(Path('examples').rglob('*.yaml')):
    print(validate_config_file(p) or f'ok {p}')
"
```

### TileRT

[`tilert/glm5-disagg.yaml`](tilert/glm5-disagg.yaml) (B200, NIXL) and
[`tilert/glm5-rocm-mooncake-disagg.yaml`](tilert/glm5-rocm-mooncake-disagg.yaml) (MI355X, Mooncake)
use vLLM prefill and TileRT decode on 8-GPU nodes. See [TileRT setup](../docs/tilert.md)
for image and weight requirements.

### ATOM and AToMesh

[`atom/atomesh-disagg.yaml`](atom/atomesh-disagg.yaml) launches native ATOM prefill
and decode workers with the AToMesh router. Each logical worker fits on one node;
the cluster configuration selects ROCm device visibility.
