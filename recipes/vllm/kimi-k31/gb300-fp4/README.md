# Kimi-K3.1-Pro on GB300 FP4

Standalone srt-slurm recipes converted from [InferenceX PR #5109](https://github.com/SemiAnalysisAI/InferenceX/pull/5109)
at commit `97747ac87c7a0c8a80217a999f1c8508f892c2cd`. Each file expands the
base and selected override and includes the model, container image, worker
count, GPUs per worker and concurrency supplied by `nvidia-master.yaml`.
Only the six active points in the three changed recipe templates are included;
the unchanged DEP16 c352 point and inactive historical overrides are excluded.

| Recipe | Engines | Worker nodes (4 GPUs/node) | Concurrency | Draft tokens |
| --- | --- | ---: | ---: | ---: |
| `agg-tp16-dcp16-c1.yaml` | 1 aggregated TP16/DCP16 | 4 | 1 | 7 |
| `disagg-tp8-dcp8-1p5d-c44.yaml` | 1 prefill + 5 decode, TP8/DCP8 | 12 | 44 | 5 |
| `disagg-tp8-dcp8-1p5d-c104.yaml` | 1 prefill + 5 decode, TP8/DCP8 | 12 | 104 | 4 |
| `disagg-hybrid-2p1d-c256.yaml` | 2 TP8/DCP8 prefill + 1 hybrid EP32 decode | 12 | 256 | 5 |
| `disagg-hybrid-3p1d-c448.yaml` | 3 TP8/DCP8 prefill + 1 hybrid EP32 decode | 14 | 448 | 5 |
| `disagg-dep32-1p1d-c960.yaml` | 1 DEP32 prefill + 1 DEP32 decode | 16 | 960 | 5 |

The c960 benchmark also reserves a dedicated client node.

All points record the `kimi-k31-mc-f4c9618` image digest. They load DSpark from
the shared checkpoint directory. The InferenceX source recipes used
`Inferact/Kimi-K3.1-Pro-DSpark` at revision
`e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f`. EPLB settings, graph sizes, cache
budgets and Mooncake eviction settings come from the expanded source variants.

Dynamo uses TCP for requests, Velo for responses, direct ZMQ for events, and
etcd for discovery. This setup runs without NATS.

## Cluster setup

Configure your account, partition, network, mounts and non-preemptible resource
selection in `srtslurm.yaml` (see [cluster configuration](../../../../docs/cluster-config.md)).
These recipes require four GB300 GPUs per node and the original Python
`dynamo.vllm` worker supported by the pinned image.

The frontend and workers install Dynamo through `install_dynamo_wheel.sh`.
The recipes mount the shared scratch wheel directory at `/dynamo_wheels`.
Update `extra_mount` to point at the wheel set you want to install.
The wheels must support the Velo response plane. For example, use
wheels built from Dynamo `ec06c09e7232e24f6faeec4069acdc61e4379916` for the
container's Python and CPU architecture. The installed version comes from the
mounted wheels.

The recipes use the shared `Kimi-K3.1-Pro` and `Kimi-K3.1-Pro-DSpark` checkpoints,
`vllm-openai-kimi-k31-mc-f4c9618.sqsh` image, `dynamo_wheels` directory,
and `agentx-harness` checkout under
`/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/rihuo`.
srtctl mounts the target checkpoint at `/model` for vLLM and the benchmark
tokenizer. It mounts the draft checkpoint read-only at `/Kimi-K3.1-Pro-DSpark`.

Mooncake uses `rdma_vf_rail0,rdma_vf_rail1,rdma_vf_rail2,rdma_vf_rail3` from
`options.store_config.device_name` on the `mooncake-master` service.
The AgentX client may require network access.

## Run

From the repository root:

```bash
srtctl dry-run -f recipes/vllm/kimi-k31/gb300-fp4/disagg-tp8-dcp8-1p5d-c44.yaml
srtctl apply -f recipes/vllm/kimi-k31/gb300-fp4/disagg-tp8-dcp8-1p5d-c44.yaml
```

The disaggregated recipes enable RC and CUDA on `rdma_vf_rail0:1` through
`rdma_vf_rail3:1` for NIXL KV transfer on prefill and decode. They also allow
TCP on `eth0`, with `UCX_TCP_AF_PRIO: inet`. The c960 decode role names
`cuda_copy` and `cuda_ipc` explicitly. The separate VF and TCP probes
initialized NIXL in the GB300 container. Verify the combined settings with
a GPU transfer between nodes before relying on them for performance runs.
The launcher clears inherited UCX settings before exporting the recipe values.

The benchmark mounts the shared `agentx-harness` checkout at `/agentx-harness`,
installs it into a temporary venv, and runs `aiperf profile` directly. Update
`extra_mount` if the checkout is elsewhere on your cluster. The job uses the
version in that checkout. The client replays `semianalysis_cc_traces_weka_062126`
for 3600 measured seconds at the listed concurrency and scrapes the worker
endpoints provided in `AIPERF_SERVER_METRICS_URLS`. The tokenizer loads from
the mounted checkpoint at `/model`.

The source's four-hour allocation and readiness budgets cover model loading,
compilation, warmup, measurement and drain. DSpark uses synthetic rejection
sampling with the InferenceX golden acceptance lengths for the released draft.
The target lengths are 3.46 for 4 draft tokens, 3.81 for 5, and 4.16 for 7.
AIPerf writes its artifacts under `<run_dir>/logs/agentic/aiperf_artifacts`.

For every actual Slurm run, write
`<run_dir>/logs/perf-analysis.md` on the cluster following
[Per-run Performance Analysis](../../../../docs/perf-analysis.md).
