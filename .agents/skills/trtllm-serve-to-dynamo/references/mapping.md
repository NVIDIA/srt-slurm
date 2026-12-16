# trtllm-serve → Dynamo field mapping

Values below come from working GB300 recipes (srt-slurm
`examples/trtllm/dynamo-sidecar-disagg.yaml`, and InferenceX AgentX TRT-LLM
recipes for GLM-5.3 and DeepSeek-V4.1-Flash) and from Dynamo source as of
November 2026. Flag and variable names change between Dynamo nightlies, so check
each against the pinned build:
`python3 -m dynamo.frontend --help` and `python3 -m dynamo.trtllm --help`
inside the image.

## Engine args

Copy the ctx and gen engine YAMLs into `roles.prefill.args` and
`roles.decode.args` unchanged. The rows below are the changes a Dynamo port may
need. Apply one only when the port fails without it (the UCX transceiver row),
or apply the same change to the trtllm-serve baseline, so the parity A/B still
compares serving stacks and not engine settings. Record each one in the report.

| Key | Change | Why |
| --- | --- | --- |
| `cache_transceiver_config.backend` | Keep `NIXL`. With TRT-LLM 1.4, also set `transceiver_runtime: PYTHON` | TRT-LLM 1.4's default Python cache transceiver does not support UCX |
| `cache_transceiver_config.max_tokens_in_buffer` | Keep the source's value. If you set it, set it on both stacks | If left at its default, TRT-LLM skips the GEN transfer window |
| `cache_transceiver_config.kv_transfer_timeout_ms` | `600000` for long agentic contexts | The default times out on large KV transfers under load |
| `return_perf_metrics` | `true` on sidecar roles if you need engine metrics; otherwise `false` | The sidecar does not relay engine metrics. The engine serves them only with this key on (TRT-LLM 1.4.0rc3+). A/B the cost on your workload |
| `enable_iter_perf_stats` | Keep the source's value. If the source omits it, srtctl defaults it to `false` on both stacks | Iteration stats add work on every executor loop |
| `attention_dp_config.kv_cache_routing_conversation_affinity` | `true` on attention-DP prefill when the workload is multi-turn | Keeps a conversation on the DP rank that holds its KV. The sidecar forwards the session ID to the engine as `conversation_id`; a Python worker also needs `DYN_ENGINE_CONV_AFFINITY=1` (see Environment) |
| `kv_cache_config.event_buffer_max_size` | `0` unless the frontend uses KV events | Turns off KV event buffering |
| `kv_cache_config.kv_cache_event_hash_algo` | `v2_sha256` when workers publish KV events | With `auto`, re-hashing on the scheduler path cost about 12% on DeepSeek-V4 AgentX. Needs the V2 KV cache manager, which srtctl enables for sidecar `kv_events` |
| `kv_cache_config.block_reuse_config.policy: per_conversation` | Keep it, and make sure every request carries a session ID | The sidecar passes `X-Dynamo-Session-ID` to the engine as `conversation_id`; without the header, nothing is reused |
| `custom_tokenizer` | Keep it, but check the Dynamo tokenizer | Dynamo tokenizes in the frontend from the model path (`DYN_TOKENIZER`), not with the engine's custom tokenizer. Compare token counts in the smoke run |
| `num_serve_frontends` | Sidecar: keep it. Python worker: remove it | TRT-LLM's OpenEngine gRPC server runs that many frontends on one port, and the sidecar opens 32 gRPC connections by default (`DYN_SIDECAR_GRPC_CONNECTIONS`), so it spreads the load. The Python worker runs no serve frontends. Confirm in the smoke run that every frontend starts |
| `internal_request_auth_key` | Sidecar: keep it. Python worker: remove it, and drop `TRTLLM_INTERNAL_REQUEST_AUTH_KEY` | Only `trtllm-serve` reads it. The Python worker passes engine args to the LLM API, which rejects it (`ConfigInputError: ... not supported by the PyTorch backend: ['internal_request_auth_key']`) and the worker exits at startup |
| `prompt_token_cache_config` | Remove; list in the report | trtllm-serve server-layer cache with no Dynamo equivalent. Dynamo's frontend tokenizes and caches prompts itself |
| `max_seq_len` | Keep it. The sidecar derives the context length from it (override with `dynamo.sidecar_context_length`) | — |

Do not copy keys that belong to the orchestrator, such as `hostname`, `port`,
`urls` and `num_instances`. srtctl allocates ports and addresses.

**`roles.<role>.extra_args` are dropped.** srtctl appends them only to
`trtllm-serve` worker commands (`frontend.type: trtllm_serve`). Move each flag
to its Dynamo form:

| trtllm-serve flag | Dynamo worker env |
| --- | --- |
| `--tool_parser X` | `DYN_TOOL_CALL_PARSER: X` |
| `--reasoning_parser X` | `DYN_REASONING_PARSER: X` |
| `--chat_template PATH` | `DYN_CUSTOM_JINJA_TEMPLATE: PATH` |
| `--served_model_name X` | `engine.served_model_name: X` |

Any other flag needs a decision in the report. Add no parser or template the
source did not have: a parser present on one side only changes the client's
token count (see Parity checklist).

## Routing

`trtllm-serve disaggregated` routes with a `router` block under
`context_servers` and under `generation_servers`. In Dynamo, a single frontend
does all routing.

| trtllm-serve router | Dynamo frontend |
| --- | --- |
| `round_robin` (default) | `frontend.args.router-mode: round-robin` |
| `load_balancing` with `use_tokens: false` or omitted | `router-mode: least-loaded` for request-count balancing. In disaggregated mode it skips the prefill bootstrap optimization and uses the synchronous prefill path |
| `load_balancing` with `use_tokens: true` | Prefill: `router-mode: kv` with load-aware selection and prefill-token tracking enabled; no session affinity unless the source also requires it. Decode: no verified equivalent; see below |
| `kv_cache_aware` | `router-mode: kv`, with KV events from the workers: `kv_events: true` on sidecar roles, or `DYN_TRTLLM_PUBLISH_KV_EVENTS: "true"` on Python-worker roles |
| `conversation` (sticky by `conversation_id`, with prefix matching for new turns) | `router-mode: kv`, `router-session-affinity-ttl-secs: "14400"` (or `DYN_ROUTER_SESSION_AFFINITY_TTL_SECS`). Add `no-kv-events: true` when workers publish no events. The client must send `X-Dynamo-Session-ID` |
| `conversation_affinity_header_for_subagents`, `subagent_affinity_scope` (and the subagent auth key) | Places a subagent's first turn on its parent's worker and DP rank. The Dynamo frontend reads `X-Dynamo-Parent-Session-ID` and binds the child's prefill to the parent's worker. **Sidecar:** set `TRTLLM_SUBAGENT_AFFINITY_AUTH_KEY` on the prefill role to the same value as the engine's `internal_request_auth_key` (keep that key in the engine args); the sidecar then sends a signed parent hint and TRT-LLM picks the parent's rank. **Python worker:** `DYN_ENGINE_CONV_AFFINITY_DP_RANK_SOURCE=dynamo` let the KV router place first turns and matched trtllm-serve's subagent first-turn cache hit (0.42) on DSv4.1. Check the client sends the parent header |
| `max_sessions` (conversation router, default 100000) | `router-session-affinity-max-entries` (`DYN_ROUTER_SESSION_AFFINITY_MAX_ENTRIES`, default 65536). Set it to at least the source's value. trtllm-serve evicts the oldest session when full; Dynamo rejects new sessions instead, so a long high-concurrency run with a 4-hour TTL can fill it |

TRT-LLM's [unified cache](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.4.0rc5/tensorrt_llm/_bootstrap.py#L61-L98)
(`TRTLLM_CACHE_DIR`) stores compiled artifacts; it is not a KV cache or a
router setting. Choose Dynamo routing from the source router's policy, not
from whether this cache is enabled.

**Token-weighted load balancing.** Read the source's `use_tokens` setting
(plural; sometimes described as `use_token` in discussion). For a Python-worker
port with token-weighted prefill and request-count decode, use:

```yaml
frontend:
  type: dynamo
  args:
    router-mode: kv
roles:
  prefill:
    env:
      DYN_ROUTER_MODE: kv
      DYN_ROUTER_LOAD_AWARE: "1"
  decode:
    env:
      DYN_ROUTER_MODE: least-loaded
```

The Python workers advertise each role's routing configuration to the frontend.
Keep `router_track_prefill_tokens: true`: do not add
`no-router-track-prefill-tokens` or `DYN_ROUTER_TRACK_PREFILL_TOKENS=false` to
this mapping. With a native policy, verify that its router settings and
worker selector keep selection load-only; explicit policy YAML can override
the load-aware preset. Token-weighted load balancing does not imply conversation
stickiness, so do not add a session-affinity TTL solely for it.

This preset works in Dynamo `1.8.0.dev20261119`
([the pinned implementation](https://github.com/ai-dynamo/dynamo/blob/ec06c09e7232e24f6faeec4069acdc61e4379916/components/src/dynamo/common/configuration/groups/kv_router_args.py#L100)),
although `--load-aware` / `DYN_ROUTER_LOAD_AWARE` are deprecated. Check the
preset and native policy configuration again when changing the Dynamo pin.
The mapping is approximate: TRT-LLM can count prompt characters where Dynamo
counts tokens. It does not reproduce `max_inflight_per_server`, router holds,
or generation-side KV-balance / KV-fit placement.
For token-weighted decode, the pinned Dynamo
[disaggregated decode path](https://github.com/ai-dynamo/dynamo/blob/ec06c09e7232e24f6faeec4069acdc61e4379916/lib/llm/src/kv_router/prefill_router/mod.rs#L739-L753)
[disables prompt-token accounting](https://github.com/ai-dynamo/dynamo/blob/ec06c09e7232e24f6faeec4069acdc61e4379916/lib/llm/src/kv_router/prefill_router/mod.rs#L881-L897)
even with the preset. Treat any decode policy you choose as a change from
the source, not an equivalent.

**Sidecar ports.** Put routing and affinity settings on the frontend: sidecars
ignore `DYN_ROUTER_*` variables on worker roles. A mixed token-weighted-prefill
and request-count-decode source needs a native per-role frontend policy
(`frontend.router_policy_config.worker_selection.prefill` and `.decode`).
Do not apply a frontend-wide load-aware preset and assume both phases then
match the source. On one agentic sidecar workload, leaving affinity on the
workers dropped the cache hit rate from about 90% (trtllm-serve) to 38–47%,
with TTFT p90 above 100 s.

trtllm-serve's conversation router pins a conversation to a worker and then to
an attention-DP rank. In Dynamo, the frontend picks the worker and TRT-LLM picks
the rank. The sidecar forwards the session ID as the engine's `conversation_id`
on every request; the Python worker does so only with
`DYN_ENGINE_CONV_AFFINITY=1`.

**One prefill worker.** If the source has a single context server and a
non-sticky generation router (`load_balancing`, `round_robin`), there is
nothing for session affinity to keep sticky on prefill. A TTL then only pins
sessions to decode workers, which unbalanced small-batch decode on DSv4.1
(max/min requests per worker 1.2–1.4). Use `router-mode: least-loaded` with no
session TTL there; it matched trtllm-serve.

**Sticky prefill, least-loaded decode.** Two sources ask for this split:
a trtllm-serve source that pins context servers by conversation
(`conversation`) but balances generation servers (`load_balancing`,
`round_robin`) with more than one context server, and a Python-worker Dynamo
recipe whose prefill role env sets `DYN_ROUTER_SESSION_AFFINITY_TTL_SECS` while
the decode role env sets `DYN_ROUTER_MODE: least-loaded` and no TTL. The Python
worker publishes each role's `DYN_ROUTER_*` on its model card, so the frontend
routes the two roles differently. A sidecar publishes no router settings, so
both roles share the frontend's one TTL and mode, and in the default `hard`
mode a pinned session skips the selection policy: decode gets pinned too.

On Dynamo 1.7, set:

```yaml
frontend:
  env:
    DYN_ROUTER_SESSION_AFFINITY_TTL_SECS: "14400"
    DYN_ROUTER_SESSION_AFFINITY_MODE: soft   # hard would bypass the decode policy
  router_policy_config:
    worker_selection:
      prefill: default                       # built-in selector: keeps a soft-bound session on its worker
      decode: decode-least-loaded
      instances:
        - name: decode-least-loaded
          type: dynamo-two-tier-cost-fn      # ignores the soft binding: picks by load
          parameters:
            balance_abs_threshold: 1
            balance_rel_threshold: 1.1
```

On one agentic sidecar port, a frontend TTL alone pinned decode and raised
TTFT; this config matched the Python-worker port. GLM-5.3 GB300 sidecar
recipes use the same decode policy.

- **It is a workaround.** It works because the default selector keeps a soft
  binding (exclusive affinity) and two-tier ignores it. Soft prefill sessions
  move only when their worker is down, filtered or past busy thresholds.
- **Name the prefill policy.** Dynamo 1.8 makes `router-mode: kv` default to
  `dynamo-two-tier-cost-fn`, which would silently drop prefill stickiness.
- **Recheck on upgrade.** ai-dynamo/dynamo#18871 (open) makes two-tier keep
  soft bindings, which would pin decode again; an instance with `type: least-loaded` and no
  `parameters` is a pure least-loaded pick to A/B instead. Once per-role
  `session_affinity` in the policy file lands (ai-dynamo/dynamo#19271), use it
  in place of soft mode. Dynamo `main` also deprecates the `instances:` list in
  favor of inline `decode: {type: ..., parameters: ...}`; check `--help` in the
  pinned image.
- **Attention-DP decode is not identical.** The sidecar advertises its DP size,
  so the frontend picks the decode DP rank. The Python worker's least-loaded
  path picked only the worker and left the rank to TRT-LLM. Expect a small
  difference even with one decode worker.

trtllm-serve can route context and generation with different router types.
Dynamo's `router-mode` covers both phases. For a per-phase policy, use
`frontend.router_policy_config.worker_selection.prefill` and `.decode` (see
docs/frontends.md). When one phase has a single worker, its router type
matters only if that worker runs attention DP behind a sidecar, where the
frontend picks the DP rank.

Frontend example for conversation-routed agentic ports:

```yaml
frontend:
  type: dynamo
  env:
    DYN_ROUTER_TEMPERATURE: "0"            # deterministic worker choice
    DYN_ROUTER_QUEUE_THRESHOLD: None       # no frontend queue; engines queue
    DYN_TOKENIZER: fastokens
    DYN_TOKENIZER_CACHE: "1"
    DYN_TOKENIZER_CACHE_BYTES: "8000000000"
    DYN_TCP_REQUEST_TIMEOUT: "30"          # 60 for very long prefills
    ETCD_LEASE_TTL: "120"
    DYN_LOG: warn
  args:
    router-mode: kv
    no-kv-events: true
    router-session-affinity-ttl-secs: "14400"
    active-decode-blocks-threshold: None   # never mark a worker busy
    active-prefill-tokens-threshold: None
    active-prefill-tokens-threshold-frac: None
    no-router-track-prefill-tokens: true   # conversation-routed source only; see below
```

For a conversation-routed source, consider disabling queued prefill-token
tracking: on DeepSeek-V4 AgentX that tracking cut throughput about 50% against
session-aware routing until `--no-router-track-prefill-tokens`
(`DYN_ROUTER_TRACK_PREFILL_TOKENS=false`) was set. Keep tracking enabled when
matching `load_balancing` with `use_tokens: true`, as described above.

`DYN_ROUTER_TEMPERATURE`, `DYN_ROUTER_QUEUE_THRESHOLD` and
`DYN_ROUTER_DECODE_ACTIVE_REQUEST_WEIGHT` still work in Dynamo 1.7 but log a
deprecation warning. Their replacements live in `frontend.router_policy_config`:
`worker_selection.<role>.parameters.router_temperature`,
`.decode_active_request_weight`, and
`policy_classes[].prefill_busy_threshold_frac`. Likewise
`router.router_track_prefill_tokens: false` replaces the flag. Use the policy
file when the pinned build accepts it, and check with `--help` in the image.

Optional, workload-dependent:

- `DYN_ROUTER_SESSION_AFFINITY_MODE: soft` makes a session binding a
  preference, not a hard constraint. The default is `hard`.
- `DYN_ROUTER_DECODE_ACTIVE_REQUEST_WEIGHT: "100000"` makes decode selection
  balance by active requests.
- `frontend.router_policy_config` with `dynamo-two-tier-cost-fn` (see
  docs/frontends.md).
- For very small batches (one or two decode workers, concurrency of a few),
  `router-mode: least-loaded` with no session TTL can beat `kv`. Measure both.
- `frontend.placement.node: dedicated` (or `first_decode`) keeps the frontend's
  CPU off a busy prefill node.

The orchestrator's server-level options and router extras have no one-to-one
Dynamo key: `schedule_style`, `max_retries`, `gen_strip_message_history`,
`gen_tokids_ctxbytes`, `server_keep_alive_timeout`, `conditional_disagg_config`,
`perf_metrics_output_dir`, and on routers `max_inflight_per_server`,
`late_bind` and `hold_timeout_s`. `num_workers` (orchestrator processes) is
closest to `frontend.enable_multiple_frontends` with
`num_additional_frontends`, but each extra frontend keeps its own session
table, so affinity splits across frontends; keep one frontend unless its CPU
is the bottleneck. List each in the port report with what replaces it.
Generation-side holds (`max_inflight_per_server`, `late_bind`) change decode
batching, so expect them to matter for parity.

## Environment

**Copy to both roles:** every engine, NCCL, UCX, NIXL, CUDA and allocator
variable the trtllm-serve workers had (`TRTLLM_*`, `TLLM_*`, `NCCL_*`, `UCX_*`,
`PYTORCH_CUDA_ALLOC_CONF`, ...).

**Check each variable is read where it will run.** A variable that only the
trtllm-serve wrapper reads does nothing in a Dynamo Python worker, and the
configs will not tell you. Search TRT-LLM source for it: if it is read only
under `tensorrt_llm/serve/` or `tensorrt_llm/commands/serve.py`, the Python
worker ignores it. Example: `TRTLLM_SERVER_DISABLE_GC` is read by
`commands/serve.py` and by the OpenEngine gRPC server, so it works in sidecar
mode but not in the Python worker. List every ignored variable in the port report.

**The orchestrator's env stays behind.** In a `trtllm_serve` recipe,
`frontend.env` reaches only the orchestrator process, never the engines, even
when it repeats engine variables. Do not move any of it to the worker roles;
list engine-looking variables you dropped from `frontend.env` (for example
`TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS`) so the reader can see the
baseline never applied them there. The same variable on a worker role did
reach the engine: keep it there.

**Drop:** variables only the orchestrator process read, and the ones srtctl or
the image manage: `CUDA_VISIBLE_DEVICES`, `ETCD_ENDPOINTS`, `PATH`,
`VIRTUAL_ENV`, `NIXL_PLUGIN_DIR`, `HOME`. Keep an `LD_PRELOAD` that loads an
allocator such as tcmalloc; drop one that points at a harness-only library.

**Request plane, job-wide:** `DYN_TOKEN_IDS_AS_BYTES: "1"` packs token IDs into
one binary blob. The frontend writes it and every worker must read it, so set it
in the top-level `environment:`, not on one role.

**Add on worker roles.** In sidecar mode, Dynamo reads only the parser,
template, tokenizer, request-plane and `DYN_SIDECAR_*` variables on workers.
The rows marked *Python worker* do nothing in a sidecar job.

| Variable | Value | Notes |
| --- | --- | --- |
| `DYN_TRTLLM_ENABLE_ATTENTION_DP` | `"1"` on attention-DP roles | *Python worker.* Tells Dynamo the attention-DP size equals `tensor_parallel_size` |
| `DYN_ENGINE_CONV_AFFINITY` | `"1"` with conversation affinity | *Python worker.* Forwards the session ID so TRT-LLM's conversation-affinity ADP routing works |
| `DYN_ENGINE_CONV_AFFINITY_DP_RANK_SOURCE` | `engine` (default) or `dynamo` | *Python worker.* `dynamo` sends the Dynamo router's rank choice to the engine. It needs NVIDIA/TensorRT-LLM#16815 |
| `DYN_TOKENIZER` | `fastokens` | Faster tokenizer |
| `DYN_TOOL_CALL_PARSER`, `DYN_REASONING_PARSER`, `DYN_CUSTOM_JINJA_TEMPLATE` | from the source's `extra_args` only | Set on the worker. The frontend rejects `--dyn-*-parser` flags |
| `DYN_BACKEND_ADMISSION_*` | leave unset | See SKILL.md § 2 for the one Dynamo wheel that needs them |

UCX settings (`UCX_TLS` with `cuda_ipc,cuda_copy`,
`UCX_CUDA_IPC_ENABLE_MNNVL=y`, `UCX_RNDV_SCHEME=put_zcopy`) are tuning that
applies to both stacks. Copy what the source had; add them only to both sides.

`DYN_PUBLISH_KV_EVENTS` appears in some recipes, but Dynamo does not read it as
of November 2026. Control KV events with `kv_events` (sidecar) or
`DYN_TRTLLM_PUBLISH_KV_EVENTS` (Python worker).

**TRT-LLM number-matching mode** (hold-then-burst on the generation worker):
`TLLM_BENCHMARK_REQ_QUEUES_SIZE` and `TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP=1`
are engine variables, so they work on a Dynamo decode role as well. Use them only
when you need to match a TRT-LLM reference number. `gen_only_no_context`
benchmarks need Dynamo support that may not be in your build; check it before
use.

## Parity checklist

Static checks catch known gaps only. A new trtllm-serve router or wrapper
feature, such as forwarding a session ID to the engine, needs Dynamo code and
does not show in the configs. Flag every orchestrator `router` key and wrapper
option with no Dynamo equivalent, and let the matched run decide.

If Dynamo is slower than trtllm-serve at the same point, check these in order:

1. **HTTP status codes.** 529s mean admission control (see SKILL.md § 2); 404s
   mean the served model name is wrong or the sidecar is older than Dynamo 1.7.
2. **Per-request metrics overhead.** Python worker on a wheel before
   `1.7.0.dev20261110`, or `return_perf_metrics: true` on every role. Turn it
   off and rerun one point.
3. **Session affinity.** For a conversation-routed source, lower prefill KV hit
   rate can mean requests are not sticky. Check the client sends
   `X-Dynamo-Session-ID`, the TTL is long enough, and conversation affinity is
   on for attention-DP prefill.
4. **Prefill load tracking.** Keep it enabled for token-weighted
   `load_balancing` (`use_tokens: true`). Consider
   `no-router-track-prefill-tokens` only for a conversation-routed source
   (see Routing).
5. **Stats and events overhead.** `engine.publish_events_and_metrics: true`
   also turns on iteration stats (about 10%). KV events with the default hash
   algorithm cost about 12% (see Engine args).
6. **Routing to busy workers.** Thresholds left at defaults mark workers busy and
   queue at the frontend. Set them to `None`.
7. **KV transfer.** Check `max_tokens_in_buffer`, `transceiver_runtime`, the UCX
   transports, and transfer timeouts in the worker logs.
8. **Frontend CPU.** One frontend near 100% CPU limits throughput. Move it to a
   dedicated node or enable multiple frontends.
9. **Measurement artifacts.** Run both stacks with the same reasoning and
   tool parsers and the same chat-template defaults. With a parser off,
   trtllm-serve returns marker tokens that Dynamo strips, so trtllm-serve looked
   about 5% faster in the client's token count. A default that turns thinking on
   can also break prefix-cache hits.
10. **Known fixed bugs.** A sidecar prefill deadlock from a KV transfer-ID
    collision (fixed by NVIDIA/TensorRT-LLM#21043), and frontend tracing lock
    contention on multi-NUMA hosts that added TTFT (fixed by
    ai-dynamo/dynamo#11820). Use builds that contain both.
11. **Slow nodes.** Rerun an outlier point on different nodes before concluding
    anything. A single slow decode pair can cost several percent.
