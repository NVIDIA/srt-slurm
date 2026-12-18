# MuseSpark Open GB300 with trtllm-serve

Eight disaggregated AgentX recipes imported from DSB MR !206, revision
`bd354605b744ab4dd324cf12ba9324171d8ff3f6`. Each uses `trtllm-serve`
workers and the `trtllm-serve disaggregated` frontend, with Atrium directory
and host-daemon services.

Filenames, recipe `name`, and Slurm job names describe the prefill groups,
decode workers, decode batch size (`b`), and AgentX concurrency (`c`):

| Source point | Recipe | Worker GPUs |
| --- | --- | ---: |
| T1v4 | [musespark-gb300-disagg-1xdwdp4-4xtep8-b1-c53.yaml](musespark-gb300-disagg-1xdwdp4-4xtep8-b1-c53.yaml) | 36 |
| T2g | [musespark-gb300-disagg-1xdwdp4-3xtep8-b2-c60.yaml](musespark-gb300-disagg-1xdwdp4-3xtep8-b2-c60.yaml) | 28 |
| E16A | [musespark-gb300-disagg-1xdwdp4-3xtep16-b1-c40.yaml](musespark-gb300-disagg-1xdwdp4-3xtep16-b1-c40.yaml) | 52 |
| P8W2 | [musespark-gb300-disagg-2xdwdp4-4xtep8-shared-ep32-b8-c245.yaml](musespark-gb300-disagg-2xdwdp4-4xtep8-shared-ep32-b8-c245.yaml) | 40 |
| W10VP5 | [musespark-gb300-disagg-2xdwdp4-4xtep8-shared-ep32-b16-c400.yaml](musespark-gb300-disagg-2xdwdp4-4xtep8-shared-ep32-b16-c400.yaml) | 40 |
| GC31X | [musespark-gb300-disagg-4xdwdp4-4xtep8-shared-ep32-b31-c630.yaml](musespark-gb300-disagg-4xdwdp4-4xtep8-shared-ep32-b31-c630.yaml) | 48 |
| C40 | [musespark-gb300-disagg-4xdwdp4-4xtep8-shared-ep32-b40-c665.yaml](musespark-gb300-disagg-4xdwdp4-4xtep8-shared-ep32-b40-c665.yaml) | 48 |
| PB1a | [musespark-gb300-disagg-4xdwdp4-1xdep16-b32-c700.yaml](musespark-gb300-disagg-4xdwdp4-1xdep16-b32-c700.yaml) | 32 |

`NxDWDP4` means N groups of four one-GPU prefill servers sharing and
prefetching MoE weights within each group. `NxTEP8` / `NxTEP16` means N
decode instances with attention TP8 / TP16 and MoE EP8 / EP16.
`shared-ep32` means the four TEP8 instances share one EP32 MoE domain.
`1xDEP16` means one decode instance with attention data parallelism and
MoE EP16. Worker GPU counts exclude any cluster-configured auxiliary nodes.

The recipes preserve the source engine, service, router, client, placement,
and environment settings. Original point labels remain in autotuner inputs,
cache paths, and output paths so the supplied artifacts retain their names.
All points use NVFP4 weights, FP8 KV, DFlash2 with draft length 7 and forced
acceptance 3.05, a 1,048,576-token context limit, and a 3,600-second measured
window. The source three-hour allocation allows for cold compilation,
warmup (up to 1,800 seconds), measurement, and teardown.

## Required runtime and inputs

Use a container built from TensorRT-LLM `feat/musespark-open-agentx` at
`9c12864ed93df1d2485982f3a7235066eb94e75a`, including its bundled
`trtllm-atrium` command. The source MR reports static validation only on
this pin; its performance measurements used earlier builds.

These files retain the source pipeline placeholders. Replace every occurrence
before running them; `srtctl` does not substitute these tokens:

| Placeholder | Required value |
| --- | --- |
| `__MODEL_MUSESPARK_OPEN_NVFP4__` | MuseSpark Open NVFP4 checkpoint directory |
| `__TRTLLM_IMAGE__` | Container image built from the runtime pin above |
| `__MOUNT_SOURCE__`, `__MOUNT_TARGET__` | Shared filesystem source and container mount point |
| `__HF_CACHE__` | Writable cache directory visible to the host and containers |
| `__FLASHINFER_CACHE__` | Writable FlashInfer cache directory inside containers |
| `__PIPELINE__` | Unique invocation identifier for mutable autotuner files |
| `__RESULTS_ROOT__` | Shared results directory |
| `__DATE__` | Output date label |

Also provide the DFlash2 checkpoint and the
`dsb-inputs/musespark-gb300-sol-guard2` bundle containing the chat template
and per-point autotuner seeds. Their source absolute paths are retained in
`host_setup.commands`, both roles' `extra_args` / `speculative_model`, and
the Atrium host-daemon command. Update these paths together when relocating
the inputs. Host setup verifies the supplied template and seeds by SHA256
before copying the autotuner files into the invocation's cache directory.

The Slurm account, partition, four-GPU GB300 node layout, NIC names, and CPU
affinities are the source cluster's settings. Check these and mount coverage
for all inputs and caches when adapting to another cluster. Run
`srtctl dry-run -f <materialized-recipe.yaml>` to inspect the resulting
allocation, mounts, environment, and commands before submitting.
