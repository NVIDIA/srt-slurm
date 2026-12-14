# GLM-5.3 NVFP4 · GB300 · Dynamo + TRT-LLM disagg · AgentX (NVBP, oci-jhb-slurm-1)

This folder ports [InferenceX PR 5399](https://github.com/SemiAnalysisAI/InferenceX/pull/5399) to NVBP, for
`oci-jhb-slurm-1`. The PR adds config key `glm5.3-fp4-gb300-dynamo-trt-agentic-disagg-mtp-fp8kv`, seven
disaggregated AgentX points from one srt-slurm override recipe.

| File | NVBP kind | Key |
| --- | --- | --- |
| [deployment.yaml](deployment.yaml) | `srt-deployment` | `glm-5-3-nvfp4-gb300-dynamo-trtllm-disagg-agentx-fp8kv` |
| [plan.yaml](plan.yaml) | `deployment-benchmarking-plan` | same key |
| [bundle.yaml](bundle.yaml) | both of the above in one file: the file you submit | same key |

The plan uses the model component `lair-nvidia-glm-5-3-nvfp4-92f3704b:1`, which has already run on oci-jhb, on
partition `batch`. It pins srt-slurm `e2b674a7` (InferenceX's `utils/srt-slurm` submodule) and InferenceX
`8a4bef40`, the PR's merge-base. The PR changes no harness code, so the AgentX client is the same at either commit.

## Points

Each row gets its own allocation and starts its server fresh. The measured traffic is 3600 s. The time limit is 14400 s, the cap on `batch`.

| Row (CONC) | Override variant | Nodes | Layout | MTP | Forced accepted |
| --- | --- | --- | --- | --- | --- |
| c480 | `override_3p1d_dep16_c512_b8_mtp6_pool` | 7 | 3 DEP4 + DEP16, b8 | 6 | 2.7 |
| c720 | `override_4p1d_dep32_c720_b5_mtp6_pool_bounce` | 12 | 4 DEP4 + DEP32, b5, decode bounce | 6 | 2.7 |
| c640 | `override_4p1d_dep32_c720_b5_mtp6_pool` | 12 | 4 DEP4 + DEP32, b5 | 6 | 2.7 |
| c512 | `override_4p1d_dep32_c640_b4_mtp6_pool` | 12 | 4 DEP4 + DEP32, b4 | 6 | 2.7 |
| c384 | `override_4p1d_dep32_c384_b3_mtp6_pool` | 12 | 4 DEP4 + DEP32, b3 | 6 | 2.7 |
| c46 | `override_1p4d_tp8_c46_b2_mtp5` | 9 | 1 DEP4 + 4 TP8, b2, stream interval 20 | 5 | 2.48 |
| c30 | `override_1p4d_tp8_c30_b1_mtp5_si60` | 9 | 1 DEP4 + 4 TP8, b1 | 5 | 2.48 |

The override names come from upstream and do not always match the concurrency. c480 runs the `c512` override,
c640 runs the `c720` override without the bounce, and c512 runs the `c640` override.

The expected results below are the ones the PR reports. They were measured on InferenceX's gb300-nv cluster, not on
oci-jhb. Every measured point had 0 errors. c384 is new in the PR and was never measured, so its numbers are the
PR's estimate.

| Row | 1000 / ITL p90 | tok/s/GPU | TTFT p90 | E2E p90 |
| --- | --- | --- | --- | --- |
| c480 | 161.0 | 90,910 | 7.42 s | 22.27 s |
| c720 | 185.5 | 80,352 | 8.83 s | 21.96 s |
| c640 | 200.0 | 75,409 | 8.11 s | 19.77 s |
| c512 | 210.5 | 61,054 | 7.92 s | 17.93 s |
| c384 | ~220 | ~51,500 | ~8.0 s | ~17.5 s |
| c46 | 408.1 | 9,526 | 3.87 s | 8.92 s |
| c30 | 574.0 | 6,012 | 6.55 s | 10.48 s |

## What differs from the upstream recipe

`deployment.yaml` contains the PR's `dynamo-trt-disagg-variants.yaml` (at `114de015`) unchanged, apart from the
edits listed below. Each edit is marked with a `# NVBP:` comment.

- **Launcher bindings.** The InferenceX launcher sets several values at launch time. Here they are written into
  the recipe: `name`, `model` (the `<<model_path>>` token, container `model`, precision `fp4`), and
  `benchmark: {type: custom, command: /benchmarks/agentx.sh}`.
- **AgentX client env.** `benchmark.env` carries the values InferenceX's workflow exports:
  - model, framework and scenario identity
  - KV offload: `dram` / `native`, with the PR's backend and router metadata
  - topology for the result summary
  - the PR's `AIPERF_*` settings
  - `CONC`, `DURATION` and `AGENTX_INFERENCEX_REF`, taken from the plan
  - a `RESULT_FILENAME` in InferenceX's exp-name format
- **Golden acceptance.** See the next section.
- **Cluster facts as inputs.** The recipe hard-codes gb300-nv's NIC `enP22s22f0np0` and IB rails `mlx5_0..3`.
  These become `<<tcp_iface>>` and `<<rdma_devices>>`. The plan sets them for oci-jhb to `eth0` and
  `rdma_vf_rail0,rdma_vf_rail1,rdma_vf_rail2,rdma_vf_rail3`, the values from an earlier GLM-5.3 AgentX run that
  completed on oci-jhb.
- **`UCX_NET_DEVICES` for oci-jhb.** The base prefill and decode env, and so all seven variants, set
  `UCX_NET_DEVICES: 'rdma_vf_rail0:1,rdma_vf_rail1:1,rdma_vf_rail2:1,rdma_vf_rail3:1,eth0'`. Upstream lists only
  gb300-nv's TCP NIC (`enP22s22f0np0`).
  - With the IB rails listed, the engine's own NIXL agent can use them, not only `cuda_ipc` and TCP. The KV-pool
    variants' `rc,ud` transports therefore find devices.
  - The KV pool's agent is unaffected: NIXL sets its devices from `device_list`, overriding the env var.
  - The same env sets MPI's UCX to `MPI_UCX_TLS: rc,ud,sm,self` and
    `MPI_UCX_NET_DEVICES: 'rdma_vf_rail0:1,rdma_vf_rail2:1'`. Upstream uses `tcp,sm,self` on the TCP NIC.
  - Upstream's `OMPI_MCA_pml: ob1` and `OMPI_MCA_btl: self,tcp` are removed, so Open MPI chooses its own pml and
    btl. `OMPI_MCA_btl_tcp_if_include` stays.
  - These values are written into the deployment instead of coming from plan inputs, so the deployment is specific
    to oci-jhb's device names.
- **`UCX_CUDA_COPY_DMABUF: 'no'` removed** from prefill and decode in the five KV-pool variants, so UCX uses its
  default `try`.
  - With `no`, the InfiniBand NIC can do GPUDirect RDMA into GPU memory only if the nvidia-peermem module is loaded.
  - On oci-jhb the pool's reads of GPU memory were emulated in software (`ucp_get_rep_handler` →
    `ucp_mem_type_unpack`). That suggests no GPUDirect RDMA there; dmabuf may provide it.
- **NUMA.** The engine sets `numa_memory_bind: preferred` alongside the upstream `numa_cpu_bind: true`.
  - Each prefill and decode rank then runs under `numactl --cpunodebind=<node> --preferred=<node>`, where `<node>`
    is its GPU's NUMA node. Allocations fall back to the other node when that one is full.
  - Upstream leaves the setting unset, so on GB300 prefill and decode get srtctl's default `numactl -m 0,1`.
- **Not carried over:**
  - InferenceX's gb300-nv per-role srun memory limits (`bind_memory`)
  - power telemetry

## Golden acceptance (forced MTP AL)

InferenceX runs AgentX throughput points with MTP acceptance forced to a "golden" acceptance length (AL). The
InferenceX launcher injects this at launch time, so the upstream recipe does not contain it. TensorRT-LLM reads
`TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS` and accepts that many drafts per step, which is AL − 1. Every
override sets it on both prefill and decode:

| Draft tokens | Golden AL (`glm-5.3-nvfp4`, MTP, thinking on) | `TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS` |
| --- | --- | --- |
| MTP 6 (c480, c720, c640, c512, c384) | 3.70 | `'2.7'` |
| MTP 5 (c46, c30) | 3.48 | `'2.48'` |

The values come from InferenceX's `infx/golden_al_distribution/glm-5.3-nvfp4__mtp__native__default-default.yaml`
through `infx/srt_slurm/synthetic_acceptance.py`. The PR's changelog gives the same 2.70 and 2.48. The results show
system performance at that fixed acceptance; they say nothing about the model's real draft acceptance.

## Container image: NVBP staging instead of a setup script

You don't need a separate script to turn the image into a `.sqsh`. `containers.model` names the registry image,
pinned by digest:

```
nvcr.io/nvidia/tensorrt-llm/release:glm5.3-1.4.0rc5.dev202612011737@sha256:fb77e228…
```

Before the Slurm job is submitted, NVBP's container staging handles the image in two stages:

- `staging.build_and_distribute.model` imports the image with enroot, trying the digest first and falling back to
  the tag. It stores the result as a JETArt container artifact (a squashfs) and makes it available on the cluster.
- `staging.image_ready.model` then points the recipe's `model` alias at the staged file.

Only after that does the run move to `execution.dispatched`. The frontend, the workers and the AgentX client all
run from the staged squashfs, and no node pulls from nvcr.io when the job starts. Earlier oci-jhb runs of a
GLM-5.3 TRT-LLM deployment went through these same stages (submission `01a25078`).

- This image digest hasn't been staged before. The first submission therefore does a cold import, about 16 GiB,
  and its runs wait in `staging.*` until the import finishes. Later submissions find the staged image and pass
  through in seconds.
- A submission dry-run before that first import warns that the image is not staged yet. The warning is expected.
- The image is a public NGC release, so staging pulls it without credentials. If NGC ever refuses an anonymous pull,
  store your key with `nvbp secret create ngc-api-key`, which prompts for the value. Staging uses that secret when
  it exists.

## Running

Submit [bundle.yaml](bundle.yaml). It is `deployment.yaml` and `plan.yaml` combined into one file. Submitting it
publishes the deployment and the plan to NVBP's catalog, then runs the plan, so there is no separate publish
step. A new version is published only when the content has changed. `--account` takes your Slurm PPP, not the
name of an access list.

```bash
cd recipes-nvbp/glm5.3/trtllm/gb300-fp4/agentx

# Dry run: checks refs, matrix, model sync and image staging. Writes nothing; uses no cluster time.
nvbp submission create --plan bundle.yaml --account <your-ppp> --dry-run

# Submit all seven rows.
nvbp submission create --plan bundle.yaml --account <your-ppp>

# Follow progress: lists each run with its state and failure reason.
nvbp submission status <submission-id>
```

If you edit `deployment.yaml` or `plan.yaml`, make the same edit in `bundle.yaml` (or rebuild it). To run only some
of the points, delete rows from `matrix.parameters` in a copy of the bundle, and give the copy's plan a new `key`.

## Validation done (2026-12-09)

- **Transcription audit.** For each plan row, the variant was resolved with srtctl's own override merge twice: once
  from the upstream file plus the intended edits, and once from `deployment.yaml` with the row's inputs filled in.
  The two match for all seven rows, at srt-slurm `e2b674a7` and at `v2.80.0`.
- **srtctl dry-run.** `srtctl dry-run` passes for all seven filled-in rows, with no warnings, at both commits. Both
  commits produce the same output.
- **NVBP checks.**
  - `nvbp component publish deployment.yaml --dry-run` passes, both `--local` and remote. The remote dry-run
    saves nothing.
  - `nvbp plan publish plan.yaml --dry-run --local` passes.
  - `nvbp plan publish bundle.yaml --dry-run` passes, both `--local` and remote. The remote dry-run checks the plan
    and the inline deployment against the catalog (model, cluster, partition), saves nothing, and reports both
    keys as new at version 1.
  - The submission dry-run needs your PPP, so it has not been run.
- **Cluster runs.**
  - Submission `01a25ce3` (plan v1, 2026-12-09, account `coreai_dlalgo_ci`, `UCX_NET_DEVICES` = `eth0`):
    - c480, c720, c640 and c512 each lost a prefill rank 24–32 minutes in, during AgentX's cache-pressure warmup.
      NIXL's UCX progress thread aborted with `gdr_copy_to_mapping failed. ret:22` → `Fatal: mem type unpack
      failed`, so AgentX recorded no results.
    - c384 (still queued) and the two TP8 rows (still benchmarking) were cancelled.
  - Submission `01a25d59` (2026-12-10, account `coreai_comparch_inferencex`) added
    `UCX_MODULES: '^efa,gdrcopy'` to the KV-pool variants:
    - c46 and c30 (TP8, no KV pool) completed.
    - All five KV-pool rows failed, without the gdrcopy abort. KV-pool loads ran 5–10× slower than in `01a25ce3`.
      In each run one prefill engine stopped making progress right at the cache-pressure burst; its last line
      was `Could not allocate the attention-DP empty-batch padding dummy`. TRT-LLM's health probe removed the
      worker 60 s later, and AgentX aborted on the failed root warmup request.
    - Both failure modes point to the same path. The pool's GETs into GPU memory are emulated in software over
      InfiniBand (`ucp_get_rep_handler` → `ucp_mem_type_unpack`) instead of a direct GPUDirect RDMA read.
  - `UCX_MODULES` was then removed again. `UCX_NET_DEVICES` was set to the rails plus `eth0`, and MPI's UCX was
    moved onto the rails (above).
  - Submission `01a25e3f` (v3: rails for `UCX_NET_DEVICES` and MPI's UCX) was cancelled while still queued. It
    was replaced by submission `01a25e41` (v4), which also removes `OMPI_MCA_pml` and `OMPI_MCA_btl`.
  - `01a25e41` was cancelled while still queued. It was replaced by submission `01a25e44` (v5), which adds
    `numa_memory_bind: preferred`.
  - `01a25e44` was cancelled before any Slurm allocation. It was replaced by submission `01a25e4a` (v6), which also removes
    `UCX_CUDA_COPY_DMABUF: 'no'`.

## Open items and risks

- **`srt_commit_compatibility` warning.** `e2b674a7` is 9 commits past NVBP's tested baseline `v2.80.0`, so the
  plan publish warns, without blocking. NVBP skips its pre-dispatch srtctl check, and the srtctl at the pin checks
  the recipe at run time instead. One of those 9 commits, `cfa732d3`, changes how TRT-LLM sidecars launch. That
  change happens at run time, so dry-run output cannot show it. To use the tested baseline, change `srt_commit` to
  `b1fc65248ff32872fbbe94dfb5c595d99b861bde`. Both commits pass the dry-runs above.
- **KV pool on oci-jhb.** With gdrcopy loaded again, the `gdr_copy_to_mapping` abort seen in `01a25ce3` can come
  back. If the dmabuf path works, the pool reads GPU memory directly and neither gdrcopy nor
  `cuda_copy` is used for it. Check whether GPUDirect RDMA works on the `rdma_vf_rail*` devices: run with `UCX_PROTO_INFO=y`, or ask
  the cluster admins.
- **Interface names.** `eth0` and the `rdma_vf_rail*` names were taken from a previous run on oci-jhb. Confirm them
  on a compute node with `ip -br link` and `ibv_devices` if a run fails during NIXL, UCX or NCCL setup.
- **Host memory.** On each prefill node, the KV pool pins 4 × 192 GiB, about 825 GB, out of about 988 GB per
  oci-jhb node. Decode pins 4 × 176 GiB. Without InferenceX's per-role memory limits, an out-of-memory error is
  most likely on prefill nodes.
- **Large allocations.** The DEP32 rows need 12 nodes within a single 18-node NVL72 block on `batch`.
