# llama.cpp

`engine.type: llamacpp` and `frontend.type: llamacpp` run one aggregate
`llama-server` process. The worker owns the public OpenAI-compatible endpoint;
SRT does not start a router, nginx, Dynamo, etcd, or NATS for this frontend.
The initial topology is one worker on one node, with one or more GPUs on that
node. GPU visibility uses the existing cluster `visible_devices_env` setting.

## Linux with Docker

Install Docker with the NVIDIA Container Toolkit and the SRT dependencies and
helper binaries described in [Installation](installation.md). Select the
[Docker launcher](cluster-config.md#launcher) in `srtslurm.yaml`:

```yaml
launcher: docker
docker_args: ["--no-healthcheck"]
```

The official image's built-in Docker healthcheck targets port 8080, while SRT
uses its public port 8000. `--no-healthcheck` disables that image-level check;
SRT still waits for `/health` and `/v1/models` on the actual serving port.

Copy [the one-GPU example](https://github.com/NVIDIA/srt-slurm/blob/main/examples/docker/llamacpp-agg-1gpu.yaml).
Set `model.path` to an existing directory containing your GGUF files and
`engine.model_file` to the filename relative to that directory. For split
models, keep all shards together and select the first shard
(`*-00001-of-NNNNN.gguf`); a later shard is rejected at config load, because
`llama-server` only loads a split model from its first file. `srtctl apply` also
checks that `engine.model_file` exists under `model.path` before launch. When the
model exists only on the compute node, `--no-preflight` or `preflight: false` in
`srtslurm.yaml` skips that check. Adjust
`resources.gpu_type`, `resources.gpus_per_node`, and the worker's GPU settings
for the machine. The example pins the official CUDA server image by digest.

```yaml
model:
  path: /models/Qwen3-0.6B-GGUF
  container: ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:ae96e52f8b2106ea82bad786ee2d08bb9b0a8c93403df9c27ae1bf065a118089
  precision: q8_0
engine:
  type: llamacpp
  model_file: Qwen3-0.6B-Q8_0.gguf
frontend:
  type: llamacpp
  enable_multiple_frontends: false
roles:
  agg:
    nodes: 1
    workers: 1
    gpus: 1
    args:
      alias: Qwen3-0.6B
      ctx-size: 4096
      n-gpu-layers: 99
      parallel: 1
benchmark:
  type: manual
```

The directory is mounted using SRT's existing model mount resolution, normally
at `/model`. The generated command selects the GGUF within that mount and
explicitly sets `--host 0.0.0.0` and the SRT public port (8000).

The worker runs `llama-server` from `PATH`, with `/app` appended: the official
images install the server there without adding it to `PATH`, and an executable
already on `PATH` wins. The same recipe therefore works with the official image
under the Docker and Slurm launchers, and in any other environment that has
`llama-server` on `PATH`. Set `engine.binary` only to run a specific build, for example
`binary: /opt/llama.cpp/bin/llama-server`.

```bash
uv run srtctl dry-run -f examples/docker/llamacpp-agg-1gpu.yaml
uv run srtctl apply -f examples/docker/llamacpp-agg-1gpu.yaml --serve-only
```

`manual` runs also keep the server up without a benchmark. Wait for the
readiness message, then send requests to `http://127.0.0.1:8000/v1/chat/completions`
or `/v1/completions`. Ctrl+C uses the existing launcher/process-registry cleanup
to stop the worker container. Logs are written under `outputs/<job_id>/logs/`.

## Arguments and model names

Pass server flags in `roles.agg.args`, using names such as `ctx-size`,
`batch-size`, `threads`, `n-gpu-layers`, `tensor-split`, and `parallel`.
Underscores are normalized to hyphens. For the value-taking options `flash-attn`,
`fit`, `lazy-mode`, `reasoning`, and `log-colors`, YAML booleans are emitted as
explicit `on` or `off` values. This also handles unquoted YAML `on` and `off`;
`auto` is passed through as a string for options that support it.

For every other option except [`metrics`](#metrics), `true` emits a bare flag and
`false` is rejected at config load, because omitting the flag would leave options such as `cache-prompt` and
`warmup` at their enabled default. Turn those off with the flag's own `no-*`
form (`no-cache-prompt: true`, `no-warmup: true`), or omit the key (or set it to
`null`) to keep the server's default.

Values that llama.cpp expects as a comma-separated string, such as `tensor-split`,
`device`, and `lora`, must be quoted strings. YAML lists for these arguments are
rejected at config load with guidance to use the quoted form. The two-token
option `control-vector-layer-range` accepts a list of exactly two values,
`[START, END]`.

The JSON options `chat-template-kwargs`, `json-schema`, `ui-config`, and
`mcp-servers-json` accept a YAML mapping, which SRT passes as compact JSON:

```yaml
roles:
  agg:
    args:
      chat-template-kwargs: {reasoning_effort: low}
```

A quoted JSON string also works. A mapping on any other option is rejected.
`chat-template-kwargs: {enable_thinking: false}` works too, but upstream deprecates
that key in favor of `reasoning: off`.

SRT manages `model`, `host`, and `port`; setting those flags under
`roles.agg.args` is rejected at config load. Model download flags (`hf-repo`,
`hf-file`, `docker-repo`, `model-url`) and endpoint changes (`api-key`,
`api-key-file`, `api-prefix`, `ssl-key-file`, `ssl-cert-file`) are also rejected.
Their llama.cpp environment equivalents, and `LLAMA_ARG_ENDPOINT_METRICS`, are
rejected in both recipe `environment` and `roles.agg.env`, so the selected GGUF,
HTTP readiness checks, and metrics targets remain consistent. Set
`engine.model_file` or `roles.agg.args.metrics` instead. Do not use llama.cpp's preset flags
(`--gpt-oss-20b-default`, `--fim-qwen-*-default` and the other `--*-default`
model presets) with a local GGUF recipe: they override the model and port that
SRT set.

`alias` controls the API model name; without it SRT uses the GGUF filename
without `.gguf`. Separate several aliases with commas; surrounding whitespace and
empty entries are dropped, and an alias with no name left is rejected. SRT clients
use the first alias in the recipe. `llama-server` stores aliases in a sorted set,
so `/v1/models` lists them alphabetically and reports the alphabetically first one
as the model `id`, whatever their order in the recipe. It serves its one model
under any of them.

## Metrics

SRT passes `--metrics` by default, which serves `/metrics` on the same HTTP
port. The existing Tachometer and custom-benchmark metrics discovery use that
endpoint. Setting `metrics: false` under `roles.agg.args` omits the flag and
removes the worker from the metrics targets; health checks and inference still
work. This is engine telemetry, independent of the Slurm-only job monitor.

Field reference: [LlamaCppBackend](schema-reference.md#llamacppbackend).

## Benchmark clients

The official `server-cuda` image is a serving image without a Python benchmark
environment. Use `benchmark.type: custom` with a separate client image and
the existing `SRT_FRONTEND_HOST` / `SRT_FRONTEND_PORT` environment variables.
For example, replace the example's `benchmark` block with this inference smoke
test (it verifies a completion; it does not measure benchmark latency):

```yaml
benchmark:
  type: custom
  container_image: python:3.12-slim
  command: |
    python3 - <<'PY'
    import json
    import os
    from urllib.request import Request, urlopen

    base = "http://" + os.environ["SRT_FRONTEND_HOST"] + ":" + os.environ["SRT_FRONTEND_PORT"]
    with urlopen(base + "/v1/models", timeout=30) as response:
        model = json.load(response)["data"][0]["id"]
    body = {"model": model, "prompt": "Hello", "max_tokens": 16, "stream": False}
    request = Request(base + "/v1/completions", json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    assert result["choices"], result
    print(json.dumps(result, indent=2))
    PY
```

Use a client image containing your actual benchmark and set `benchmark.command`
to that command for performance runs. The GGUF directory is not a Hugging Face
tokenizer directory: built-in clients that expect HF tokenizer files need
appropriate tokenizer inputs and a Python-capable image. SRT does not install
benchmark dependencies into the minimal server image.

## Supported shape and limitations

- Exactly one aggregate worker on one node; no P/D, multiple server replicas,
  Dynamo sidecars, or multi-node/RPC serving.
- `model.path` is a local directory. HF IDs, automatic model downloading, and
  conversion to GGUF are not part of this backend.
- API authentication is not configured by SRT's readiness probe; use the
  default unauthenticated endpoint for this integration.
- Iteration-triggered profiling APIs are not available. Time-based nsys
  profiling can wrap a custom image that provides nsys.
- The Docker launcher's existing foreground lifecycle and Slurm-only monitor
  limitations apply. See [Launcher](cluster-config.md#launcher).

## Upstream contract

The example's multi-architecture image digest was checked against its OCI
labels: build `b12464`, source commit
[`d3c3e242c16b8cbf51400fad410cd69b22d64f35`](https://github.com/ggml-org/llama.cpp/commit/d3c3e242c16b8cbf51400fad410cd69b22d64f35).
The matching [Dockerfile](https://github.com/ggml-org/llama.cpp/blob/d3c3e242c16b8cbf51400fad410cd69b22d64f35/.devops/cuda.Dockerfile)
places the server at `/app/llama-server`. The matching
[server API and CLI reference](https://github.com/ggml-org/llama.cpp/blob/d3c3e242c16b8cbf51400fad410cd69b22d64f35/tools/server/README.md)
documents `--model`, `--alias`, `--metrics`, `/health` (503 while loading, 200
when ready), and `/v1/models`. SRT reuses the direct-server readiness probe:
both `/health` and a nonempty `/v1/models` listing must succeed.
