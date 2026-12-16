# Shepherd Model Gateway (SMG)

`frontend.type: smg` runs the [Shepherd Model Gateway](https://github.com/smg-project/smg)
in front of direct engine workers. SMG is an engine-agnostic Rust gateway with an
OpenAI-compatible API; srtctl hands it the statically allocated worker URLs, the same
way it does for the other static routers. No Dynamo, NATS, or etcd is involved.

Upstream references below are pinned to SMG
[v1.11.0](https://github.com/smg-project/smg/tree/3be823a700fabaff3add8a390cf78f163479d686).

## Supported topologies

| Topology | Backends | What srtctl launches |
| --- | --- | --- |
| Aggregated | any engine whose workers serve HTTP (`sglang`, `vllm`, `trtllm`, ...) | `smg launch --worker-urls <url> ...` |
| Aggregated or prefill/decode | `tokenspeed` | Headless engines dialing gateway-owned TCP ZMQ sockets; see [TokenSpeed](tokenspeed.md#smg) |
| Prefill/decode | `sglang` | `smg launch --pd-disaggregation --prefill <url> <bootstrap-port> --decode <url>` |
| Prefill/decode | `vllm` with `grpc: true` and `connector: nixl` | `smg launch --pd-disaggregation --prefill grpc://<host:port> ... --decode grpc://<host:port>` |

TokenSpeed uses its matching `tokenspeed-smg` build and the TokenSpeed-specific
ZMQ protocol, which supports remote workers over TCP and prefill/decode serving.
See the pinned [TokenSpeed handshake and bootstrap contracts](tokenspeed.md#smg)
for this transport; general ZMQ tables describing local `ipc://` sockets do not
describe that serving mode.

SMG detects each HTTP worker's engine itself (`/v1/models` `owned_by`, then `/version`
and `/server_info`) and reads the served model name from the worker
([`detect_backend.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/workflow/steps/local/detect_backend.rs#L182-L191),
[`discover_metadata.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/workflow/steps/local/discover_metadata.rs#L230-L239)),
so srtctl passes no `--backend` and no model name. SMG routes a request only to workers
serving the model it names
([`router.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/routers/http/router.rs#L249-L252)),
so clients send the workers' served model name, as srtctl's benchmarks do.

A TensorRT-LLM worker is a plain `trtllm-serve` OpenAI server on its allocated port.
Its `/v1/models` reports `owned_by: "tensorrt_llm"`, which SMG does not match, and it
serves `/version`, so SMG records it as `vllm`
([`openai_protocol.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/089dce4f30b36bb979ce157e26eb2ece4b52c7e0/tensorrt_llm/serve/openai_protocol.py#L138),
[`openai_server.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/089dce4f30b36bb979ce157e26eb2ece4b52c7e0/tensorrt_llm/serve/openai_server.py#L918-L919),
[`detect_backend.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/workflow/steps/local/detect_backend.rs#L122-L123),
[fallback](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/workflow/steps/local/detect_backend.rs#L223-L235)).
For an aggregated worker that label only selects the metadata reader, which takes the
served model name from `/v1/models`
([`discover_metadata.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/workflow/steps/local/discover_metadata.rs#L403-L406));
the HTTP router forwards the OpenAI request unchanged. `--backend trtllm` would not
change this: over HTTP and gRPC SMG keeps auto-detection and uses `--backend` only to
pick the routing mode
([`main.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/main.rs#L1840-L1853)). SMG's TRT-LLM runtime is
its gRPC client for `trtllm-serve --grpc`, which srtctl does not launch for this frontend.

SGLang P/D runs over HTTP. SMG's HTTP P/D router hands the KV cache over through
SGLang's bootstrap rendezvous (`bootstrap_host` / `bootstrap_port` / `bootstrap_room`,
[`pd_router.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/routers/http/pd_router.rs#L303-L305)).
A vLLM worker registered by URL carries no KV connector, so SMG sends the request through
and the decode worker recomputes the prompt
([upstream test note](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/e2e_test/router/test_pd_topologies.py#L105-L110)).
srtctl rejects that layout.

vLLM P/D therefore runs over gRPC. With `grpc: true` in both roles' `args` each worker is
`vllm serve --grpc`, vLLM's gRPC server, which the `smg-grpc-servicer` package provides
(vLLM's `grpc` extra), and srtctl advertises it as `grpc://`. The servicer reports the
worker's `kv_transfer_config` connector in `GetServerInfo`
([`servicer.py`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/grpc_servicer/smg_grpc_servicer/vllm/servicer.py#L702-L709)), so for
`NixlConnector` SMG tags the prefill leg with `do_remote_decode` and relays the
`kv_transfer_params` the prefill returns to the decode leg, which pulls the KV cache over
NIXL
([`request_execution.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/routers/grpc/common/stages/request_execution.rs#L962-L1010),
[`kv_transfer.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/routers/common/kv_transfer.rs#L16-L19),
[upstream test](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/e2e_test/router/test_pd_nixl.py#L1-L11)). `engine.connector: nixl`
gives both roles `NixlConnector` and the per-worker NIXL side channel. In gRPC mode SMG
tokenizes and applies the chat template itself; pass `tool-call-parser` /
`reasoning-parser` in `frontend.args` when the model needs them. vLLM's gRPC server
starts no HTTP listener, so these workers serve no Prometheus `/metrics` and srtctl does
not scrape them; SMG's own metrics stay on its Prometheus port. See
[`examples/vllm/smg-disagg-grpc.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/vllm/smg-disagg-grpc.yaml).

TRT-LLM P/D is not available behind SMG: its gRPC P/D table has no TRT-LLM entry
([`pd_protocol.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/routers/grpc/common/stages/pd_protocol.rs#L63-L85)),
and over HTTP SMG relays only vLLM-style `kv_transfer_params`, so srtctl rejects it. Use `trtllm-serve` disaggregated
serving (`frontend.type: trtllm_serve`) or Dynamo for TRT-LLM P/D.

## vLLM data parallel

A vLLM aggregated role with `data-parallel-size` (DP, optionally with
`enable-expert-parallel`) is one `vllm serve` that load-balances its DP ranks itself.
Across nodes, the leader node serves the API and the other nodes run headless engine
ranks (`--nnodes`/`--node-rank`), so SMG receives one worker URL per DP deployment.
This is the layout `frontend.type: vllm` uses, with the API on an allocated port.

SMG's `--dp-aware` rank pinning is not used: it discovers `dp_size` over HTTP only
from SGLang workers and registers any other HTTP worker as a plain worker
([`discover_dp.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/workflow/steps/local/discover_dp.rs#L145-L156));
for vLLM it needs gRPC workers
([`discover_dp.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/workflow/steps/local/discover_dp.rs#L127-L141)),
which srtctl does not configure. See
[`examples/vllm/smg-dep16.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/vllm/smg-dep16.yaml).

## Configuration

```yaml
frontend:
  type: smg
  container_image: smg # an image that ships SMG, e.g. lightseekorg/smg:1.11.0
  enable_multiple_frontends: false
  args:
    policy: cache_aware # any `smg launch` flag
```

- `container_image`: an engine image need not ship SMG. Point this at an image
  with the `smg` command (the official `lightseekorg/smg` image, or any image where
  `pip install smg` was run). Without it the model container is reused.
- `setup_script`: the recipe's setup script also runs in SMG's container before
  `smg launch`, so a script that runs `pip install smg==1.11.0` (a manylinux wheel)
  makes the model image serve as the router image.
- `args`: passed to `smg launch` as `--<key> <value>`; `true` adds a bare flag and a
  list repeats the flag. `prometheus-port` is managed by srtctl and rejected here.
- `enable_multiple_frontends` / `num_additional_frontends`: as for every router,
  several SMG replicas behind nginx, or one SMG on the public port.

See [`examples/vllm/smg-agg.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/vllm/smg-agg.yaml) (vLLM, aggregated),
[`examples/vllm/smg-dep16.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/vllm/smg-dep16.yaml) (vLLM, two-node DP16 with EP),
[`examples/trtllm/smg-agg.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/trtllm/smg-agg.yaml) (TRT-LLM, aggregated)
and [`examples/sglang/smg-disagg.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/sglang/smg-disagg.yaml) (SGLang, P/D).

## Launch and readiness

- **Command.** `smg launch`
  ([subcommand](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/main.rs#L153-L160)) with `--host 0.0.0.0 --port <frontend port>` and the
  workers from the allocated topology: `--worker-urls` for aggregated workers;
  `--pd-disaggregation`, one `--prefill URL BOOTSTRAP_PORT` per prefill worker and one
  `--decode URL` per decode worker for P/D
  ([`main.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/main.rs#L35-L72),
  [CLI arguments](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/main.rs#L213-L237),
  [P/D arguments](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/main.rs#L494-L509)).
  The Python package (what `pip install smg` and the official image install) provides
  the same `smg launch` subcommand and flags
  ([`cli.py`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/bindings/python/src/smg/cli.py#L76-L82),
  [`router_args.py`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/bindings/python/src/smg/router_args.py#L843-L876)).
- **Worker probe before start.** SMG waits at most `--worker-startup-timeout-secs`
  (1800 s by default,
  [`main.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/main.rs#L522-L524))
  for a startup worker to register, and a large model can load for longer, so srtctl
  waits for every advertised worker's `/health` to answer 200 (a gRPC worker: its port to
  accept connections) before it starts SMG.
- **Readiness.** srtctl polls SMG's `GET /workers` and counts entries whose
  `is_healthy` is `true` for each role. For TokenSpeed P/D it expects one registration
  per attention-DP rank of each worker. Setting `prefill-dp-aware: 'false'` or
  `decode-dp-aware: 'false'` makes that role register once per worker.
  Aggregated workers count as `regular`. [SMG role defaults](https://github.com/smg-project/smg/blob/9069996ed667b0f1994408b6ac3d1675b8d97aca/crates/worker/src/settings.rs#L163-L189)
  SMG's `stats` includes pending registrations and cannot establish readiness
  for headless ZMQ engines before their handshakes finish
  ([route](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/server.rs#L993),
  [response](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/worker/service.rs#L204-L241)).
- **Metrics.** SMG serves Prometheus on its own listener. srtctl passes
  `--prometheus-port 29000` (on every interface, SMG's default host) and points
  tachometer's frontend target there
  ([`main.rs`](https://github.com/smg-project/smg/blob/3be823a700fabaff3add8a390cf78f163479d686/model_gateway/src/main.rs#L741-L748)).
  Workers are scraped on their own HTTP ports, as with the other static routers, at
  the engine's Prometheus route (`prometheus_metrics_path`): `/metrics`, or
  `/prometheus/metrics` for trtllm-serve, whose `/metrics` is JSON iteration stats.
  trtllm-serve mounts that route only with `return_perf_metrics: true`
  ([`openai_server.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/089dce4f30b36bb979ce157e26eb2ece4b52c7e0/tensorrt_llm/serve/openai_server.py#L890-L913)),
  which srtctl sets by default for every TRT-LLM role behind a direct-worker frontend.
  An SGLang `grpc-mode: true` worker serves `/metrics` and the profiler routes on an
  HTTP sidecar instead; srtctl allocates its port, passes it as `--grpc-http-sidecar-port`
  (SGLang v0.5.11 or newer) and scrapes it there
  ([`grpc_server.py`](https://github.com/sgl-project/sglang/blob/b99175dc7d8d9632c2646cda1398103c7d092306/python/sglang/srt/entrypoints/grpc_server.py#L1-L10)).
- **Logs.** Each replica writes `<node>_smg_<index>.out` in the job log directory and
  runs as the Slurm step `smg_<index>`.

## Not wired

srtctl advertises a worker over HTTP unless its backend reports gRPC for the role
(`Backend.is_grpc_mode`: SGLang `grpc-mode: true`, vLLM `grpc: true`), and
then as `grpc://`. Before SMG starts, a gRPC worker is probed by connecting to its
port (vLLM's gRPC server binds it only once the engine is up), an HTTP worker on `/health`.
ZMQ workers are supported for TokenSpeed as described above. Encode (EPD), Kubernetes service discovery, mesh, and the cloud-provider, history, MCP
and WASM features are not configured by srtctl; `frontend.args` can still pass any
`smg launch` flag that needs no srtctl-managed process or port.
