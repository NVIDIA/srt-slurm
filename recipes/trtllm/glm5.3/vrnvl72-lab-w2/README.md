# GLM-5.3 with Dynamo on Vera Rubin RapLab (wave 2)

These recipes are the RapLab form of the [wave 2 recipes](../vrnvl72-w2/README.md),
which port the second GLM-5.2 BTK `e2e_pareto` frontier (pareto01-07) to
srt-slurm. Topology, engine arguments, worker tuning, routing, concurrency and the
AgentX workload follow wave 2. The DEP16 EGM recipes also enable the
[native EGM optimizations](#optimized-egm-transport) described below; the other
differences are the RapLab settings used by the
[lab recipes](../vrnvl72-lab/README.md), listed below. Update model,
image, cache, Dynamo wheel and AgentX checkout paths for your cluster.

## Recipes

Each node has four GPUs. Node counts include the dedicated Dynamo frontend and
benchmark client, which share one node.

| Recipe | Source | Prefill workers / GPUs each | Decode workers / GPUs each | Concurrency | Nodes |
| --- | --- | --- | --- | --- | --- |
| [TP16 c1](glm5.3-disagg-1p1d-tp4-tp16-c1.yaml) | pareto01 | 1 / 4 | 1 / 16 | 1 | 6 |
| [TP16 c1 trtllm-serve](glm5.3-disagg-1p1d-tp4-tp16-c1-trtllm-serve.yaml) | pareto01 | 1 / 4 | 1 / 16 | 1 | 6 |
| [TP4 c56](glm5.3-disagg-1p3d-tp4-tp4-c56.yaml) | pareto02 | 1 / 4 | 3 / 4 | 56 | 5 |
| [TP8 c50](glm5.3-disagg-1p3d-tp4-tp8-c50.yaml) | pareto03 | 1 / 4 | 3 / 8 | 50 | 8 |
| [TP8 c28](glm5.3-disagg-1p3d-tp4-tp8-c28.yaml) | pareto04 | 1 / 4 | 3 / 8 | 28 | 8 |
| [DEP16 c504 EGM](glm5.3-disagg-3p1d-tp4-dep16-c504-egm-4x256.yaml) | pareto05 | 3 / 4 | 1 / 16 | 504 | 8 |
| [DEP16 c720 EGM](glm5.3-disagg-4p1d-tp4-dep16-c720-egm-4x256.yaml) | pareto06 | 4 / 4 | 1 / 16 | 720 | 9 |
| [DEP16 c920 EGM](glm5.3-disagg-5p1d-tp4-dep16-c920-egm-4x256.yaml) | pareto07 | 5 / 4 | 1 / 16 | 920 | 10 |

See the [wave 2 README](../vrnvl72-w2/README.md) for routing. Every recipe uses
the [optimized EGM image](#optimized-egm-transport), which also carries the
GLM-5 megakernel fix for GLM-5.3-NVFP4; see
[RapLab differences](#raplab-differences).

## EGM over NVLink

The DEP16 recipes keep wave 2's topology and BTK pool sizes but serve the
Mooncake pool from native EGM providers over NVLink instead of RDMA, as the
[lab EGM recipes](../vrnvl72-lab/README.md#egm-over-nvlink) do. Inference
clients copy KV pages directly over NVLink and contribute no Store capacity.

| Recipe | Prefill pools per node | Decode pool per node | Total capacity | Nodes |
| --- | --- | --- | --- | --- |
| [DEP16 c504 EGM](glm5.3-disagg-3p1d-tp4-dep16-c504-egm-4x256.yaml) | 4 × 256GiB | 1050GiB | 7272GiB | 8 |
| [DEP16 c720 EGM](glm5.3-disagg-4p1d-tp4-dep16-c720-egm-4x256.yaml) | 4 × 256GiB | 1050GiB | 8296GiB | 9 |
| [DEP16 c920 EGM](glm5.3-disagg-5p1d-tp4-dep16-c920-egm-4x256.yaml) | 4 × 256GiB | 1050GiB | 9320GiB | 10 |

Each prefill rank's 256GiB BTK segment becomes one of four 256GiB providers per
prefill node; providers expose physical GPUs `0`, `1`, `2`, `3` respectively and
bind their host pools to NUMA nodes `0`, `0`, `1`, `1`. Each decode node runs one
1050GiB provider that exposes all four GPUs and discovers NUMA nodes
automatically. Providers start in `before_workers` and stop after inference
clients; the master starts in `infra` and stops last. Leave `MC_USE_NVLINK_IPC`
unset for inference workers. See
[EGM prerequisites and transport](../../../../docs/mooncake-kv-store.md#egm-host-memory-over-nvlink-tensorrt-llm)
for build, HOST_NUMA, Fabric/IMEX and staging requirements.

### Optimized EGM transport

Every recipe, including the DEP16 EGM recipes, uses
`/home/rihuo/tensorrt-llm-arm64-feat_rubin-glm5-mega-30454-mooncake-egm-optimization-1203.sqsh`,
the `-1203` image InferenceMAX runs these points on; the
[optimized c620 FP8 recipe](../vrnvl72-lab-w2-fp8/README.md#optimized-c620-fp8-egm-recipe)
still uses the unsuffixed `-egm-optimization.sqsh`. It is built from tekit `bcc8ec9e65`, which also carries the GLM-5 megakernel
fixes of the `-glm53mk` image, and supplies the native EGM connector, the
ARM64 CUDA 13 Mooncake `0.3.14rc3` client and the Release sf4 master. Pyxis
reads this image from its host-side path.

The connector's `global_segment_size: 0` leaves all capacity in the external
providers. Keep that value and the existing provider services together. The
image's `store_host_donor` late-lending retry and accounting fixes apply to
worker-owned donations; these fixed-provider recipes do not use that mode.

The native connector implementation is enabled explicitly in `roles.prefill.env`:

| Setting | Value | Effect |
| --- | --- | --- |
| `TRTLLM_EGM_STORE` | `1` | Select native NVLink EGM transport. |
| `TRTLLM_EGM_DISABLE_DIRECT` | `0` | Copy EGM pages directly into KV device pointers without registering GPU pools or staging through host slots. |
| `TRTLLM_EGM_DIRECT_SAVE` | `1` | Keep saves direct as well as loads. |
| `TRTLLM_EGM_GROUPED_LOADS` | `1` | Group reads by source segment. |
| `TRTLLM_EGM_GROUPED_SAVES` | `1` | Group writes by destination segment and prefer node-local allocation. |
| `TRTLLM_EGM_LOAD_STREAMS` | `2` | Use up to two copy streams per asynchronous load; small loads stay on one stream. |
| `TRTLLM_EGM_PRIVATE_LOOP_STREAM` | `1` | Keep executor waits off the legacy default stream so they do not hold up Mooncake's per-thread default streams. |

The `TRTLLM_EGM_*` names require an image built from tekit `a4f056e2fc` or later.
The recipes keep `transfer_batch_size: 512` and, as the FP8 recipe does, run
four asynchronous load workers (BTK: two) with a 300-second object lease (BTK: 60
seconds), so prefixes of AgentX sessions that idle up to 300 seconds stay in the pool.

For a staged comparison, change `TRTLLM_EGM_DISABLE_DIRECT` to `1` in
`roles.prefill.env`. To keep direct loads and stage saves alone, keep that switch
at `0` and set `TRTLLM_EGM_DIRECT_SAVE` to `0`. Both use the configured
`staging_buffer_bytes: 4GiB` per active transfer direction; the native worker
sizes its pools for the selected directions.
`TRTLLM_MOONCAKE_STORE_STAGE_THROUGH_HOST` does not override the native EGM
transport selection.

The master service invokes `mooncake_master` from the image's PATH so it uses the
Release `0.3.14rc3+sf4` binary with four-bit allocator size classes. Its port,
eviction ratio, allocation strategy and 300-second lease remain configured by
the recipe.

## Native trtllm-serve variant

[TP16 c1 trtllm-serve](glm5.3-disagg-1p1d-tp4-tp16-c1-trtllm-serve.yaml) runs
the TP16 c1 workers as native `trtllm-serve` servers behind
`trtllm-serve disaggregated` (`frontend.type: trtllm_serve`), as BTK pareto01
does, instead of Dynamo. Topology, worker env (minus `DYN_*` and
`TRTLLM_SERVE_ENABLE_MSGSPEC`), engine arguments
and the AgentX workload match the Dynamo recipe. The orchestrator follows BTK's
`server_config`: `conversation` routers on both tiers, `gen_strip_message_history`,
`gen_tokids_ctxbytes`, a 3600-second keep-alive, a 3600-second request timeout
and a 45-minute start timeout. Workers pass `--tool_parser glm47` and set BTK's
`num_postprocess_workers` (8 prefill, 4 decode), which native `trtllm-serve`
honors. No Dynamo wheel is installed.

## RapLab differences

- The model is read from the node-local copy at
  `/raid/common-models/glm-5.3-nvfp4`, which must be present on every allocated
  node. The image, flashinfer cache, Dynamo wheels and the AgentX checkout live
  under `/home/rihuo`, which is mounted at the same path; the aiperf mmap cache
  is `/tmp/aiperf-mmap-cache`.
- The image is the optimized EGM image above, not wave 2's. Like the earlier
  `-glm53mk` image, it replaces `glm52_plain_layer.py` and `glm52_plain_layer.cu`
  with a TensorRT-LLM patch that applies the MoE activation global scales in the
  megakernel. The stock megakernel asserts
  `fc31_input_scale == 1`, which holds for GLM-5.2-NVFP4 but not for
  GLM-5.3-NVFP4, so the TP16 c1 decode worker (`TRTLLM_GLM5_MEGAKERNEL=1`) fails
  at startup on the stock image.
- pip is pointed at `pypi.org` and `pypi.nvidia.com`, because the image's
  `/etc/environment` names a package index RapLab cannot resolve.
- Workers pin UCX, MPI and NCCL to the RapLab NICs (`mlx5_0`-`mlx5_2`,
  `mlx5_5`-`mlx5_8`, `mlx5_11`).
- Every recipe gives the job and its helper steps, including the EGM providers,
  all host memory on their nodes (`sbatch_directives.mem: 0`,
  `srun_options.mem: 0`), so they do not depend on the cluster's default step
  memory. As InferenceX binds them, the prefill and decode worker steps are
  capped at the node's available host DRAM, 1389437 MiB on `vrnvl72-nv`
  (`roles.<role>.srun_options.mem: 1389437M`); that still covers the native host
  KV cache. The DEP16 recipes also request exclusive nodes for the EGM pools and
  cap enroot at 8 processors.
- There is no GPU memory-clock host setup, and only the disabled OpenTelemetry
  collector is declared.

## Setup and workload

The recipes install the local Dynamo wheel through
[`configs/install_dynamo_wheel.sh`](../../../../configs/install_dynamo_wheel.sh);
`dynamo.install: false` prevents the built-in installer from replacing that
build. `reuse_container: true` shares one Pyxis container per image on each node
instead of extracting the root filesystem for every step; see
[host memory used by container filesystems](../../../../docs/slurm-faq.md#host-memory-used-by-container-filesystems).
The benchmark installs the AgentX harness checkout at `/home/rihuo/agentx-harness`
(`agentx-v1.0.14`) and runs its `agentx` scenario, as InferenceX's AgentX client
does. The scenario's defaults give wave 2's workload: 3600 measured seconds, 393
traces starting 25-75% into their trajectories, seed 42, 10 warmup requests per
lane and a 300-second idle-gap cap. The recipes pass only the endpoint, model,
concurrency, dataset, context limit, metrics and output settings.

Set account, partition, network interface and allocation policy in
`srtslurm.yaml`, and keep participating nodes in one NVLink domain. Walltime is
inherited from cluster configuration or submission; with no comparable timing
history, the [job-sizing fallback](../../../../src/srtctl/dsight/skills/slurm-job-sizing/SKILL.md)
is two hours for a 60-minute measurement. Dry-run before submitting:

```bash
srtctl dry-run -f recipes/trtllm/glm5.3/vrnvl72-lab-w2/glm5.3-disagg-5p1d-tp4-dep16-c920-egm-4x256.yaml
```

For every actual cluster run, write `<run_dir>/logs/perf-analysis.md` using the
[per-run analysis requirements](../../../../docs/perf-analysis.md).
