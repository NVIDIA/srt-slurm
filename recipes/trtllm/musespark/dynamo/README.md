# MuseSpark Open GB300 with Dynamo

These eight configs replicate the resolved variants from
[InferenceMAX PR #2018](https://github.com/NVIDIA/InferenceMAX/pull/2018) at
`44d8ed20821887d157381c7ba9d9451fa722d0e0`.
They retain the PR's Dynamo **Python workers**, engine arguments, per-role
environment, routing, placement, and Atrium services.

Names match the topology labels used by the sibling `trtllm-serve` recipes:
prefill DWDP groups, decode instances and parallelism, shared EP domain where
applicable, decode batch size (`b`), and concurrency (`c`).

| Source point | Config | Worker GPUs |
| --- | --- | ---: |
| T1v4 | [musespark-gb300-disagg-1xdwdp4-4xtep8-b1-c53.yaml](musespark-gb300-disagg-1xdwdp4-4xtep8-b1-c53.yaml) | 36 |
| T2g | [musespark-gb300-disagg-1xdwdp4-3xtep8-b2-c60.yaml](musespark-gb300-disagg-1xdwdp4-3xtep8-b2-c60.yaml) | 28 |
| E16A | [musespark-gb300-disagg-1xdwdp4-3xtep16-b1-c40.yaml](musespark-gb300-disagg-1xdwdp4-3xtep16-b1-c40.yaml) | 52 |
| P8W2 | [musespark-gb300-disagg-2xdwdp4-4xtep8-shared-ep32-b8-c245.yaml](musespark-gb300-disagg-2xdwdp4-4xtep8-shared-ep32-b8-c245.yaml) | 40 |
| W10VP5 | [musespark-gb300-disagg-2xdwdp4-4xtep8-shared-ep32-b16-c400.yaml](musespark-gb300-disagg-2xdwdp4-4xtep8-shared-ep32-b16-c400.yaml) | 40 |
| GC31X | [musespark-gb300-disagg-4xdwdp4-4xtep8-shared-ep32-b31-c630.yaml](musespark-gb300-disagg-4xdwdp4-4xtep8-shared-ep32-b31-c630.yaml) | 48 |
| C40 | [musespark-gb300-disagg-4xdwdp4-4xtep8-shared-ep32-b40-c665.yaml](musespark-gb300-disagg-4xdwdp4-4xtep8-shared-ep32-b40-c665.yaml) | 48 |
| PB1a | [musespark-gb300-disagg-4xdwdp4-1xdep16-b32-c700.yaml](musespark-gb300-disagg-4xdwdp4-1xdep16-b32-c700.yaml) | 32 |

## Runtime and inputs

Use the PR's TensorRT-LLM build from `feat/musespark-open-agentx` at
`9c12864ed93df1d2485982f3a7235066eb94e75a`, including `trtllm-atrium`.
The configs install Dynamo wheel `1.8.0.dev20261119`.

Replace every occurrence of these path placeholders before use:

| Placeholder | Value |
| --- | --- |
| `__MODEL_MUSESPARK_OPEN_NVFP4__` | MuseSpark Open NVFP4 checkpoint directory, mounted automatically at `/model` |
| `__TRTLLM_IMAGE__` | Container image with the pinned TensorRT-LLM build |
| `__HF_HUB_CACHE__` | Hugging Face hub cache, mounted at `/hf_hub_cache` |
| `__MUSESPARK_SOL_DIR__` | Absolute path to this `dynamo` directory, mounted at `/musespark-sol` |

The hub cache must include the DFlash2 snapshot at
`models--RadixArk--Muse-Spark-Open-DFlash2/snapshots/46c90f412549c472941a68382d91a99e5e6372a0`
and the AgentX trace dataset. The source offline Hugging Face settings are
preserved. Workers use `/model/chat_template.jinja`, as in the PR.

The bundled `gb300-sol-autotuner/` and `gb300-sol-rs-sources/` files are copied
byte for byte from the PR, including their `SHA256SUMS` manifests. The seed
service verifies the seeds and copies them into `/logs/autotuner` before
workers start. PB1a also uses
`configs/musespark-gb300-rs-sources.sh` from this repository to supply the
source image's missing rejection-sampling CUDA files. That script retains
the upstream checksums and copy-if-missing behavior.

The source asset directory and container working directory have been relocated
from `/infmax-workspace` to `/musespark-sol`; an InferenceMAX checkout is not
needed inside the container. The setup script's asset path follows this mount.

## Benchmark command

Each config creates an isolated venv using the same pip-install pattern as the
sibling `trtllm-serve` recipes, installs the PR's `agentx-harness==1.0.14`,
and runs `$VENV/bin/aiperf profile` directly. It explicitly selects
`--scenario agentx`: the upstream `agentx profile` executable selects this
scenario automatically, while a direct `aiperf` invocation needs the flag.
This preserves its trajectory range, warmup, streaming, server token counts,
random seed, and other scenario defaults.

The command uses the runtime frontend address and every logical worker's
injected `AIPERF_SERVER_METRICS_URLS`. It keeps the PR's dataset and Dynamo
session-header settings, measures for 3,600 seconds at the named concurrency,
and writes raw AIPerf artifacts to `/logs/agentic/aiperf_artifacts`.
The InferenceMAX wrapper and its CI result postprocessing are omitted.

InferenceMAX normally injects synthetic acceptance at submission. These configs
make that setting explicit on both roles: the pinned golden curve gives an
acceptance length of **4.05** at DFlash2 K=7, which its launcher translates to
`TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=3.05`.

The explicit Slurm account `restricted`, partition `batch_2`, four-GPU nodes,
and four-hour allocation match the PR's runner settings. Its PB1a allocation
can expire during final artifact writing after a long warmup; these configs
retain that budget. Check cluster-specific settings and mounts with
`srtctl dry-run -f <materialized-config.yaml>` before submitting.

The per-point `KV_OFFLOAD_DRAM_SIZE` values are retained source estimates used
for result metadata, rather than measurements or Atrium allocation controls.
No cluster execution or performance parity check has been performed for these
copies.
