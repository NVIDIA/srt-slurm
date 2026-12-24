# Custom Engine

`engine.type: custom` runs an inference server srtctl has no integration for: any image, started by
the command the recipe gives. `frontend.type: custom` goes with it: no router is launched, the server
itself owns the public port, and `frontend.readiness` says how to tell that it is ready. The two types
require each other.

```yaml
schema: 2
name: llama-server

model:
  path: "hf:Qwen/Qwen3-0.6B"
  container: "ghcr.io/ggml-org/llama.cpp:server-cuda"
  precision: "q8_0"

resources:
  gpu_type: l4
  gpus_per_node: 1

engine:
  type: custom
  metrics_path: /metrics
  command: >-
    exec /app/llama-server -hf Qwen/Qwen3-0.6B-GGUF:Q8_0 --alias "$SRT_MODEL_NAME"
    --host "$SRT_HOST" --port "$SRT_PORT" --metrics -ngl 999

frontend:
  type: custom
  enable_multiple_frontends: false

roles:
  agg:
    nodes: 1
    workers: 1
    gpus: 1

benchmark:
  type: manual
```

[`examples/docker/custom-engine-1gpu.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/docker/custom-engine-1gpu.yaml)
is a complete recipe for Ollama. Fields: [CustomBackend](schema-reference.md#custombackend),
[CustomReadinessConfig](schema-reference.md#customreadinessconfig).

## The command

srtctl runs `engine.command` as written and adds no flags. `roles.agg.args` and `roles.agg.extra_args`
are therefore refused; put flags in the command.

- A **string** runs under `bash -c`, so variables, pipes and several lines work. Start the server with
  `exec` so that it receives srtctl's signals itself.
- A **list** is executed as is, without a shell. `$SRT_PORT` in a list is not expanded.

The server must listen on `$SRT_HOST:$SRT_PORT`. srtctl sets these variables in the worker:

| Variable | Value |
| --- | --- |
| `SRT_HOST` | Address to bind: `0.0.0.0` |
| `SRT_PORT` | The job's public port, which benchmarks and the readiness probe connect to |
| `SRT_MODEL_PATH` | The model as the worker sees it: its path in the container, or the Hugging Face ID of an `hf:` model |
| `SRT_MODEL_NAME` | The model name benchmark clients send |
| `SRT_LOG_DIR` | The run's logs directory in the container |
| `SRT_GPUS` | Comma-separated indices of the GPUs assigned to the worker |

`roles.agg.env` and the top-level `environment` are applied on top and win over these values. An override
changes only what the worker sees: setting `SRT_PORT` does not move the port that benchmarks and the
readiness probe connect to, and setting `SRT_MODEL_NAME` does not change the name benchmark clients send.
Use `engine.served_model_name` for the latter.

Serve the model under `SRT_MODEL_NAME`. When the server fixes its own name, as Ollama does with tags
such as `qwen3:0.6b`, set `engine.served_model_name` to that name; clients and `SRT_MODEL_NAME` then use it.

## Readiness

`frontend.readiness` takes one probe. Without the block, the probe is `openai`.

| Probe | Ready when |
| --- | --- |
| `openai: true` | `GET /v1/models` lists a model and a one-token `POST /v1/chat/completions` for `SRT_MODEL_NAME` returns 200 |
| `http: /health` | The path returns 200 |
| `tcp: true` | The public port accepts a connection |
| `log: "listening on"` | The regular expression matches the worker's log |
| `file: ready` | The server created this file under `$SRT_LOG_DIR` |
| `command: ...` | The command exits 0 |

The completion matters because many servers answer HTTP, and list the model, before its weights are
loaded. It passes on an HTTP 200, whatever the body holds, so a reasoning model that returns only
`reasoning_content` passes too. It names the model as benchmark clients do. A server that rejects that name
is not ready, even when it lists another model; srtctl then logs once which models it lists, and
`engine.served_model_name` is the setting to fix.

For a server without a chat route, set `smoke_prompt: false` next to `openai: true` to skip the completion,
or use another probe. A listed model is then enough, unless `engine.served_model_name` is set: that name
must be listed.

`command` runs on the host of the orchestrator, not in the worker's container, with `SRT_FRONTEND_HOST`
and `SRT_FRONTEND_PORT` set and the logs directory as its working directory. Each attempt is killed after
60 seconds. The other probes send no credentials, so use `command` for a server that requires them:

```yaml
frontend:
  type: custom
  enable_multiple_frontends: false
  readiness:
    command: >-
      curl -sf -H "Authorization: Bearer $MY_API_KEY"
      "http://$SRT_FRONTEND_HOST:$SRT_FRONTEND_PORT/v1/models"
```

The command inherits the orchestrator's environment. Set the key there, not in the recipe, which is copied
into the run's logs.

[`health_check`](schema-reference.md#healthcheckconfig) sets the polling interval and the total time allowed.
That time covers the probes as well: one still running when it ends is abandoned, and a late success does
not count. If the server process exits, the run fails at once instead of waiting for that time, unless
[`roles.agg.restart`](topology.md#restart) relaunches it.

## Metrics

With `engine.metrics_path` set, the server's Prometheus endpoint is scraped like any other worker's. Unset,
the server is not scraped. srtctl does not translate metric names.

## Limits

- One aggregate worker on one node. Prefill/decode layouts, replicas and `enable_multiple_frontends: true` are refused.
- `profiling.type: nsys-time` is the only supported profiler, because the others call engine-specific routes.
- After a relaunch by `roles.agg.restart`, srtctl records when `/health` on the public port returns 200. It does
  not repeat `frontend.readiness`, so a server without `/health` is reported as never ready and left running.

`srtctl dry-run -f <recipe>` prints the command, the served model name, the `SRT_*` variables and the
readiness condition. `<assigned GPUs>` stands for a value only the run knows.
