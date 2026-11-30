# GLM-5.3 on Vera Rubin (FP8 KV)

These Hecate recipes serve GLM-5.3 NVFP4 weights with FP8 KV and four GPUs per
node. Set the account, partition and network interface in `srtslurm.yaml`.

| Recipe | Source | Frontend | Prefill workers / GPUs each | Decode workers / GPUs each | Concurrency | Nodes |
| --- | --- | --- | --- | --- | --- | --- |
| [DEP16 c900 UniPool FP8 KV](glm5.3-disagg-5p1d-tp4-dep16-c900.yaml) | MR !193 `pareto10-fp8` | `trtllm-serve` | 5 / 4 | 1 / 16 | 900 | 9 |
| [DEP16 c620 EGM FP8 KV](glm5.3-disagg-5p1d-tp4-dep16-c620-egm-4x256.yaml) | pareto05 (FP8 KV) | Dynamo | 5 / 4 | 1 / 16 | 620 | 10 |

## Pareto10 with `trtllm-serve` and UniPool

The first decode node hosts both the `trtllm-serve disaggregated` orchestrator
and the AgentX client. The first worker rank to claim `/logs/kv_pool.addr`
starts the UniPool master. Each prefill rank lends 240 GiB to the pool. Decode
ranks 0–3 lend 180 GiB each and ranks 4–15 lend 264 GiB each.

The recipe expects the Hecate SM107 image built from TRT-LLM `96ed7a7b` with
AgentX `b7b16cf8` baked in, plus the offline Hugging Face and dataset caches
listed in the YAML. Set `default_partition: batch-xdr`,
`use_segment_sbatch_directive: true`, and `use_gpus_per_node_directive: false`
in the Hecate `srtslurm.yaml`. `UCX_CUDA_IPC_ENABLE_MNNVL` requires a single
NVLink domain. The three-hour job limit preserves the source budget for startup,
warmup, the one-hour measured window and drain. AgentX exports to
`logs/agentx/aiperf_results` within the run directory. The benchmark wrapper
preserves the source recipe's request-error and metric-coverage checks.

```bash
srtctl dry-run -f recipes/trtllm/glm5.3/vrnvl72-fp8/glm5.3-disagg-5p1d-tp4-dep16-c900.yaml
```

## EGM over NVLink

The c620 recipe brings the RapLab
[DEP16 c620 EGM FP8 KV load point](../vrnvl72-lab-w2-fp8/glm5.3-disagg-5p1d-tp4-dep16-c620-egm-4x256.yaml)
to Hecate. The Dynamo frontend and benchmark client share a dedicated tenth
node. Cluster settings follow the [wave 2 recipes](../vrnvl72-w2/README.md) and
the [EGM recipes](../vrnvl72/README.md#egm-over-nvlink).

The recipe keeps BTK's pool size but serves the pool from native EGM providers
over NVLink instead of RDMA. Each prefill rank's 256GiB BTK segment becomes one of
four 256GiB providers per prefill node; providers expose physical GPUs `0`, `1`,
`2`, `3` respectively and bind their host pools to NUMA nodes `0`, `0`, `1`, `1`.
Each decode node runs one 1050GiB provider that exposes all four GPUs and
discovers NUMA nodes automatically, for 9320GiB in total. Providers start in
`before_workers` and stop after inference clients; the master starts in `infra`
and stops last. Leave `MC_USE_NVLINK_IPC` unset for inference workers. See
[EGM prerequisites and transport](../../../../docs/mooncake-kv-store.md#egm-host-memory-over-nvlink-tensorrt-llm)
for build, HOST_NUMA and Fabric/IMEX requirements.

Three Mooncake settings differ from BTK:

- **Native direct KV copies** (`TRTLLM_M31_STORE_EGM: '1'`,
  `TRTLLM_M31_DISABLE_EGM_DIRECT: '0'`, `stage_through_host: false`). The connector
  copies between provider host DRAM and raw KV device pointers without registering
  GPU pools or bouncing through host slots. Direct saves, grouped loads and saves,
  two copy streams per load and a private loop stream match the
  [optimized RapLab recipe](../vrnvl72-lab-w2-fp8/README.md#optimized-c620-fp8-egm-recipe).
  For a staged comparison, set `TRTLLM_M31_DISABLE_EGM_DIRECT: '1'` in
  `roles.prefill.env`; to stage saves alone, keep that switch at `0` and set
  `TRTLLM_M31_EGM_DIRECT_SAVE: '0'`. The fallback budget is `4GiB` per active
  transfer direction. Keep `global_segment_size: 0` and the external providers;
  do not add `store_host_donor` capacity.
- **Four async-load workers** (BTK: two). FP8 KV loads (p50 4.7GiB, p90 14.7GiB)
  queued 1.5-2.6s behind two workers.
- **A 300-second object lease** (BTK: 60 seconds). Lookups renew the lease, and
  AgentX sessions sit idle for up to 300 seconds. With a 60-second lease,
  eviction removed idle sessions' prefixes, which they then recomputed.

## Hecate settings

- Model, flashinfer cache, Dynamo wheels, the AgentX checkout and the
  aiperf mmap cache live under `/lustre/fsw/coreai_comparch_inferencex/rihuo`;
  `/lustre` is mounted at the same path.
- The image is
  `/lustre/share/coreai_comparch_inferencex/rihuo/tensorrt-llm-arm64-feat_rubin-glm5-mega-30454-mooncake-egm-optimization.sqsh`.
  It supplies tekit `bcc8ec9e65`, the ARM64 CUDA 13 Mooncake `0.3.14rc3` client
  and Release sf4 master. The master service invokes `mooncake_master` from PATH.
- Worker nodes lock GPU memory clocks to 4752 MHz with
  `sudo -n nvidia-smi -lmc 4752,4752` and reset them during teardown.
- UCX uses every NIC (`UCX_NET_DEVICES: all`) instead of RapLab's NIC, MPI and
  NCCL device lists, and `MC_ENABLE_PARALLEL_REG_MR` is `0` for every step.
- Exclusive nodes with all host memory (`exclusive`, `mem: 0`) hold the EGM
  pools, and `segment: '10'` keeps all ten nodes in one NVLink domain.
- The OpenTelemetry collector and the node, process and DCGM exporters are
  disabled.
- The time limit is 2.5 hours. RapLab runs of this point took 1h55m: about 30
  minutes of startup, 15 minutes of warmup, the 60-minute measurement and 9
  minutes of drain and artifact copy.

## Setup and workload

The recipe installs the local Dynamo wheel through
[`configs/install_dynamo_wheel.sh`](../../../../configs/install_dynamo_wheel.sh);
`dynamo.install: false` prevents the built-in installer from replacing that
build. `reuse_container: true` shares one Pyxis container per image on each node
instead of extracting the root filesystem for every step; see
[host memory used by container filesystems](../../../../docs/slurm-faq.md#host-memory-used-by-container-filesystems).
The benchmark creates a temporary environment from the mounted AgentX checkout,
then runs `inferencex-agentx-mvp` for 3600 measured seconds with BTK's dataset,
concurrency and warmup settings, collecting each logical worker's Prometheus
endpoint through `AIPERF_SERVER_METRICS_URLS`.

Set account, partition and network interface in `srtslurm.yaml`. Dry-run before
submitting:

```bash
srtctl dry-run -f recipes/trtllm/glm5.3/vrnvl72-fp8/glm5.3-disagg-5p1d-tp4-dep16-c620-egm-4x256.yaml
```

For every actual cluster run, write `<run_dir>/logs/perf-analysis.md` using the
[per-run analysis requirements](../../../../docs/perf-analysis.md).
