---
name: trtllm-serve-to-dynamo
description: Port a TensorRT-LLM disaggregated deployment served by trtllm-serve (context/generation engine YAMLs, the disaggregated-server YAML, worker env, node layout) to an srt-slurm recipe served by Dynamo, then prove the port matches trtllm-serve performance. Use when asked to convert, port or "Dynamo-ize" a trtllm-serve config, to move a Python-worker Dynamo TRT-LLM recipe to sidecar mode, or to pick the Dynamo env vars and parameters for a TRT-LLM recipe.
---

# Port a trtllm-serve deployment to Dynamo

The engine settings carry over almost unchanged. The work is in four places:
choosing the Dynamo worker mode, moving the orchestrator's routing to the Dynamo
frontend, splitting the environment, and proving parity. Do not tune while
porting.

No config-only check proves a port. Most gaps come from settings that only the
trtllm-serve wrapper or orchestrator reads, and from trtllm-serve router features
that need Dynamo code. The configs do not show either. A short matched run at
one point decides. First reproduce the trtllm-serve result behind Dynamo, then optimize.

Read [docs/sidecars.md](../../../docs/sidecars.md), the TRT-LLM sections of
[docs/engines.md](../../../docs/engines.md) and
[docs/frontends.md](../../../docs/frontends.md) before writing the recipe. The
field-by-field mapping is in [references/mapping.md](references/mapping.md).

## 1. Inventory the source

Collect, and record where each item came from. Names in *italics* are harness
files or upstream TRT-LLM, Dynamo and AIPerf names, not files in this repository.

| Source item | Where it usually lives |
| --- | --- |
| Context (prefill) engine args | *ctx_config.yaml* / `worker_config.ctx` / `--extra_llm_api_options` file |
| Generation (decode) engine args | *gen_config.yaml* / `worker_config.gen` |
| Orchestrator config | *server_config.yaml*, the `trtllm-serve disaggregated -c` YAML: `context_servers`, `generation_servers`, their `router` blocks, top-level server keys |
| Orchestrator CLI flags | the `trtllm-serve disaggregated` command line in the launch script: `--request_timeout`, `--server_start_timeout` and others. If you cannot read the script, say so in the report |
| Topology | number of ctx and gen instances, GPUs and nodes per instance, TP/EP/attention DP |
| Environment | per-worker env and orchestrator env, split by process (*env_vars.json*, *worker_env_var* in a harness config, *start_server_cmds.sh*) |
| Image and versions | container image, TRT-LLM version (`pip show tensorrt_llm` in the image) |
| Client | benchmark tool, concurrency, ISL/OSL or dataset, how sessions or conversation IDs are sent |
| Reference result | the trtllm-serve numbers you must match, with their run dir |

If the source is an srt-slurm recipe with `frontend.type: trtllm_serve`, all of
this is already in one file. For an override file, resolve the variant with
`uv run srtctl resolve-override -f FILE:VARIANT --stdout`. CI may inject fields
such as `model` and the benchmark client; take those from the CI config rather
than inventing placeholders. A standalone harness run directory from an earlier
Dynamo run can be converted with
`src/srtctl/benchmarks/scripts/agentperf/port_harness_run.py`. That tool does not
read trtllm-serve orchestrator configs.

A standalone harness point (ctx/gen/server YAMLs plus launch scripts) has no
srt-slurm source recipe. Write one as *source.yaml* with
`frontend.type: trtllm_serve` so [check_port.py](scripts/check_port.py) and the parity A/B have a
baseline, and say in the report that it approximates the harness run.

When writing *source.yaml*, put the orchestrator's CLI flags in
`frontend.args`. `--request_timeout` defaults to 180 s and cancels every
long-context request in flight at once: an AgentX c7000 baseline without it
failed in warmup. If the launch script is unreadable, set it to at least the
client's request timeout (for example `request_timeout: 7200`). Also set every
engine key the harness relied on a default for. srtctl's defaults for `trtllm_serve` roles differ from the
harness's: for example, set `return_perf_metrics: false` if the harness never
set it, or srtctl turns it on. Variables only the harness itself reads (its own
prefixes, client settings with no *agentx.sh* equivalent) go in the report, not
the recipe. If the harness client sent a filesystem path as the model name,
set `engine.served_model_name` to that path or change the client in both runs.

Auth keys (*internal_request_auth_key*, *TRTLLM_INTERNAL_REQUEST_AUTH_KEY* and
similar) are secrets. Never copy their values into a recipe or report; use a
placeholder and note where the value must come from.

## 2. Choose the worker mode

If the user names a worker mode, use it. Otherwise:

| Mode | Recipe | Requires | Use when |
| --- | --- | --- | --- |
| **Sidecar** (default choice) | `sidecar: true` on every role | TRT-LLM with OpenEngine gRPC (1.4.0rc3+), Dynamo 1.7.0+ | The image is new enough. srtctl warns for TRT-LLM Dynamo jobs without it, and it is becoming the default. The engine runs as native `trtllm-serve` OpenEngine gRPC, so engine behavior is closest to the trtllm-serve baseline |
| **Python worker** (`python3 -m dynamo.trtllm`) | omit `sidecar` | a Dynamo wheel the image can import | The image predates TRT-LLM 1.4.0rc3, or you need a Python-worker-only feature (for example shadow-engine failover) |

Version strings do not order dev builds (`1.4.0a0.dev2026...`) against rc
releases. Probe the image instead: `trtllm-serve --help` must list `--grpc`
and `--openengine-metrics-port`, and `python3 -m dynamo.trtllm.sidecar --help`
must run.

In sidecar mode, Dynamo reads only parser, template, tokenizer, request-plane
and `DYN_SIDECAR_*` variables on the workers. Worker `DYN_ROUTER_*` and the
Python worker's `DYN_ENGINE_CONV_AFFINITY*` and `DYN_TRTLLM_*` variables do
nothing there.

**Moving a Python-worker Dynamo recipe to sidecar.** Treat the Python-worker
recipe as the source and its last good run as the reference. The Python worker
publishes each role's `DYN_ROUTER_*` to the frontend; a sidecar does not. Do
not just move each role's variables to the frontend: when prefill and decode
route differently (for example a session TTL on prefill and `least-loaded` on
decode), use
[mapping.md § Sticky prefill, least-loaded decode](references/mapping.md#routing).
Run [check_port.py](scripts/check_port.py) with the Python-worker recipe as
the source and the sidecar recipe as the target; it reports the per-role routing
and Python-worker-only env the sidecar drops.

Sidecar caution: on Dynamo 1.7.0.dev20261110 with TRT-LLM
1.4.0rc5.dev202611240007, a DSv4.1-Flash AgentX c7000 port failed three times
at the warmup cache-pressure burst (zero idle delay, `max_tokens=1`). The
prefill sidecars returned `Generate: CANCELLED`, the frontend dropped every
endpoint as *cannot_connect*, and the client saw thousands of HTTP 500s while
the engines stayed healthy. The Python-worker port of the same recipe passed
and matched trtllm-serve within 1%. If a sidecar port fails this way, rerun
in Python-worker mode before changing engine args.

Python-worker cautions:

- Before ai-dynamo/dynamo#18170 (first nightly `1.7.0.dev20261110`),
  `--publish-metrics` also turns on per-request perf metrics in the engine.
  That has cost 13–40% throughput on agentic runs. Use a wheel with the fix, or
  set `engine.publish_metrics: false`.
- The 1.7.0.dev20261030 wheel enables backend admission control by default,
  with each DP rank capped at the engine's `max_batch_size`. Turns past the cap
  get HTTP 529 instead of queuing in the TRT-LLM scheduler.
  ai-dynamo/dynamo#17481 (merged 2026-10-31) made the gate opt-in. On later
  wheels leave every `DYN_BACKEND_ADMISSION_*` variable unset. Set them high
  (for example 10000) only on a wheel that still returns 529.

Pin the Dynamo version with `dynamo.source.wheel` (nightly) or
`dynamo.source.pypi` (release), and keep `ai-dynamo` and `ai-dynamo-runtime`
matched.

## 3. Write the recipe

Start from `examples/trtllm/dynamo-disagg.yaml` or
`examples/trtllm/dynamo-sidecar-disagg.yaml`, not from a blank file. Both use
sidecars; for a Python worker, remove `sidecar: true` from every role.

1. **Topology.** ctx instances become `roles.prefill.workers`, gen instances
   become `roles.decode.workers`, and each instance's node and GPU count
   becomes the role's `nodes` and `gpus`.
2. **Engine args.** Copy the ctx and gen engine YAMLs verbatim into
   `roles.prefill.args` and `roles.decode.args`. Then apply the changes in
   [mapping.md § Engine args](references/mapping.md#engine-args), and change
   nothing else. Move `roles.<role>.extra_args` to Dynamo env: srtctl drops
   them on Dynamo workers.
3. **Routing.** Translate the orchestrator's `router` blocks to frontend
   settings with [mapping.md § Routing](references/mapping.md#routing). Inspect
   `use_tokens` as well as the router type: `load_balancing` with it false or
   omitted maps to `least-loaded`; for token-weighted prefill, use `kv` routing
   with load-aware selection and prefill-token tracking enabled. Token-weighted
   decode has no verified equivalent. Do not add session affinity unless the
   source pins conversations. Python workers can
   advertise routing per role; sidecars need frontend policy for different
   prefill and decode selection. The orchestrator's server-only keys have no
   Dynamo equivalent. List them in the port report rather than inventing a
   substitute.
4. **Environment.** Copy worker env unchanged. Leave the orchestrator's
   `frontend.env` behind; it never reached the engines. Add the Dynamo env from
   [mapping.md § Environment](references/mapping.md#environment).
5. **Model naming.** Set `engine.served_model_name` to the name clients send. For
   an `hf:` model, set `model.hf_snapshot_path` and `identity.model.revision` to
   the same commit (see docs/sidecars.md).
6. **Placement.** One frontend keeps one session table; add frontends only if
   its CPU saturates. Put the frontend on the node class the orchestrator used:
   `frontend.placement.node` accepts `head`, `first_decode`, `last_decode` or
   `dedicated` (the schema docs omit `last_decode`; `core/topology.py` has it).
   Keep the client on its own node if the source did.
7. **Client.** If the source routed by conversation ID, make the client send
   `X-Dynamo-Session-ID`. For AIPerf, set
   `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID: "true"` and
   *AIPERF_DYNAMO_SESSION_TIMEOUT_SECONDS* to match the frontend TTL. Without the
   header, session affinity does nothing.

Comment every non-obvious value in the recipe with the reason, as the existing
examples do.

## 4. Validate

1. `uv run srtctl dry-run -f <recipe>`. It validates the recipe and shows the
   resolved env and engine-arg values. It does not print the worker commands or
   the per-role engine YAML; read those in the smoke run's logs, or render them
   with the mock run in
   [validate-without-cluster](../validate-without-cluster/SKILL.md).
2. **Static port check.** Run
   `uv run python .agents/skills/trtllm-serve-to-dynamo/scripts/check_port.py SOURCE.yaml recipe.yaml --trtllm-src <TRT-LLM checkout at the image's commit> --dynamo-src <Dynamo checkout at the pinned version>`
   on the resolved source and the port. Fix every ERROR. Explain every WARN in
   the report: each is a known cause of a trtllm-serve vs Dynamo gap (routing
   and affinity, sidecar-ignored env, wrapper-only env, parsers, stats and
   events overhead, version gates, A/B confounds). Passing it does not prove
   parity.
3. A short smoke run, sized with
   [slurm-job-sizing](../../../src/srtctl/dsight/skills/slurm-job-sizing/SKILL.md).
   Confirm every worker registers, the served model name answers (a 404 means a
   pre-1.7 sidecar registered the model path), and every response is HTTP 200.
4. **Parity A/B.** Run the trtllm-serve recipe and the Dynamo recipe on the same
   image, nodes class, client and concurrency. Compare output tokens/s/GPU,
   TTFT and ITL p50/p99, KV cache hit rate on prefill, how often a repeat turn
   lands on the same worker as its session's earlier turns, and the HTTP
   status breakdown. Use the same parsers and chat-template defaults on both. Within about 3% is a faithful port. If Dynamo is slower, work
   through [mapping.md § Parity checklist](references/mapping.md#parity-checklist)
   before changing engine args.
5. Write `<run_dir>/logs/perf-analysis.md` for both runs, as AGENTS.md requires.

## 5. Report

Return the recipe, then a port report that lists:

- every source field and the recipe field it became;
- source fields with no Dynamo equivalent, and what you did instead;
- the [check_port.py](scripts/check_port.py) output, with a line on each WARN;
- version gates checked (TRT-LLM, Dynamo, the PRs above), with how each was
  verified;
- the parity table, or a statement that the A/B has not run.
