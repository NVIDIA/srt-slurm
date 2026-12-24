# Backends

Rules for `src/srtctl/backends/`. Every consumer asks a backend through `Backend` (`backends/base.py`); see the Design Rules in the root `CLAUDE.md`.

## Adding a New Backend

1. Create `backends/<name>.py` with a frozen dataclass inheriting `Backend`. Keep schema fields, including the bound `roles`, on the concrete dataclass.
2. Supply `type` and implement the required abstract launch hooks:
   - `allocate_endpoints()` - Logical worker allocation
   - `endpoints_to_processes()` - Physical process mapping; every port through `NodePortAllocator`
   - `build_worker_command(process, runtime)` - Command construction
3. Inherit optional defaults and override only where the engine needs different behavior:
   - `get_srun_config()` - Defaults to per-process launching without MPI; override MPI settings and launch strategy as needed
   - `get_config_for_mode(mode)` / `get_environment_for_mode(mode)` - Read the bound role's arguments and environment
   - `get_worker_preamble(mode)` - Defaults to `None`; shell run in the worker's step before its command, for setup that must expand on the worker (llama.cpp appends the image's `/app` to `PATH`). Environment values are exported quoted, so `$PATH` in one stays literal
   - `get_process_environment(process)` - Defaults to `{}`; override for per-process env derived from `Process` ports
   - `mooncake_kv_store` / `get_mooncake_worker_env(...)` - Default to `None` / `{}`
   - `failover` / `get_failover_environment(...)` - Default to `None` / `{}`
   - `process_exporter_groups` - Defaults to `()`; the engine's process-exporter groups (handler, launcher, retitled engine children) in first-match order; the process exporter's group file carries them for every engine the recipe runs
   - `should_set_visible_devices()` - Defaults to `True`; override if the engine takes its devices on the command line
   - `get_served_model_name(default)` - Defaults to the supplied model name
   - `required_frontend` - Defaults to `None` (any frontend); the one `frontend.type` an engine with a single serving topology works with. `SrtConfig._validate_frontend` enforces it for every active role, the counterpart of `Frontend.required_backend`
   - `launch_settings()` - Defaults to `{}`; engine-level launch inputs beyond role args and env (binary, model file) that `srtctl dry-run` lists under "Engine Launch Settings"
   - `required_model_files()` - Defaults to `{}`; files the engine opens by name under `model.path`, keyed by the engine field that names each. Preflight (`core/validation.py`) checks they exist, so config load never reads the filesystem and `preflight: false` still covers node-local models
   - `get_metrics_path(mode)` - Defaults to `grpc_metrics_path` for a gRPC mode and `prometheus_metrics_path` otherwise; return `None` when the recipe turns the engine's metrics off. `Frontend.worker_metrics_path` reads it
   - `prometheus_metrics_path` - Defaults to `/metrics`; where the engine's own HTTP server serves Prometheus text (trtllm-serve overrides it with `/prometheus/metrics`)
   - `is_grpc_mode(mode)` - Defaults to `False`; override when the mode's workers serve gRPC (static routers advertise `grpc://` from it)
   - `direct_worker_scheme(mode)` / `router_worker_address(process, frontend_node)` - Default to HTTP/gRPC and a positive worker HTTP port on `process.node`; override for a transport whose listener belongs to the gateway. Static routers consume this address without changing physical worker topology. `Frontend.worker_scheme` selects URL transport independently of `worker_launch`.
   - `runs_dynamo_sidecar(process, endpoint_processes)` / `sidecar_engine_metrics_port(process, endpoint_processes)` - Default to `False` / `None`; in Dynamo sidecar mode, whether the process runs a sidecar (and so serves runtime metrics on its system port) and the allocated port its native engine serves Prometheus on. Answer them from the same helpers the sidecar command builder uses; `core/telemetry.py:sidecar_worker_metrics_targets` turns them into the Tachometer and AIPerf targets (`docs/sidecars.md#metrics`)
   - `nvtx_environment` - Defaults to `{}`; the worker environment the automatic nsys preset (`observability.nsys`) sets so the engine emits its own NVTX ranges and nsys can follow the processes that emit them
   - `fatal_log_patterns(mode)` - Defaults to `()`; override for launchers that survive engine failure
4. Export from `backends/__init__.py`
5. Add polymorphic deserialization in `BackendConfigField` in `schema.py`

**Current backends:**
- **ATOM**: Native ROCm servers behind AToMesh, with one Slurm node per logical worker and allocator-owned Mooncake handshake ports
- **llama.cpp**: One aggregate `llama-server` on one node over a local GGUF (`engine.model_file`), behind the `llamacpp` direct frontend only; the option tables in `backends/llamacpp.py` (`_ON_OFF_FLAGS`, `_JSON_OPTIONS`, `_RESERVED_OPTIONS`) follow the upstream option parser at the commit the example image ships
- **SGLang**: Per-process srun launching, supports prefill/decode/aggregated modes
- **TileRT**: Decode workers behind `tilert-router`, paired with an explicit prefill engine and image.
- **TokenSpeed**: `dynamo.tokenspeed` workers behind the Dynamo frontend, or `tokenspeed.cli serve --headless` dialing SMG over TCP ZMQ, aggregated or prefill/decode; allocator-owned gateway handshake, per-node metrics, `--port` scan base and a dist-init block sized for its control-plane cluster
- **TRTLLM**: MPI-style launching (one srun per endpoint with all nodes), prefill/decode only
- **vLLM**: Per-process srun launching, prefill/decode/aggregated, `per_node` DP; `frontend_type` selects Dynamo registration or a direct `vllm serve` server, and `_CONNECTOR_MAP` owns the KV connector table

## Mooncake KV Store

`docs/mooncake-kv-store.md` is the reference, including the schema 2 recipe shape. Rules for code:

- The master is the `mooncake-master` service (`services/`); `services/normalize.py` maps a declared entry onto the internal `backend.mooncake_kv_store` field before schema load, and `engine.mooncake_kv_store` sets that field directly.
- srtslurm stamps `MOONCAKE_MASTER`, `MOONCAKE_TE_META_DATA_SERVER`, and `MOONCAKE_LOCAL_HOSTNAME` on every worker; `MOONCAKE_LOCAL_HOSTNAME` is the worker's own IP on `runtime.network_interface`. A value in a role's `env` pins the NIC; `MOONCAKE_MASTER` is never set by hand.
- vLLM reads its store config from JSON: `store_config` is rendered into the file `MOONCAKE_CONFIG_PATH` names. A role with its own `roles.<role>.mooncake_store_config` gets `/logs/mooncake_store_config_<role>.json` instead (`VLLMBackend.build_mooncake_store_config(ip, mode)`, `mooncake_store_config_filename(mode)`); roles without one keep the shared file.
- TRT-LLM's `mooncake-store` connector reads JSON too, one file per role: `TRTLLMBackend.build_mooncake_store_config(mode, ...)` renders `store_config` plus `roles.<role>.mooncake_store_config` (read through `role_mooncake_store_config`) over a per-role `role` default and a `model_key` of the served model name, `Backend.mooncake_store_configs` lists the files the orchestrator writes, and `get_mooncake_worker_env(..., mode)` sets that role's `MOONCAKE_CONFIG_PATH` on the srun task so every MPI rank inherits it. Roles select the connector with `kv_connector_config: {connector: mooncake-store}` and no `mooncake_store` block; `trtllm-serve mooncake_master` and donors are not used.
- SGLang's HiCache Mooncake client (`hicache-storage-backend: mooncake`) reads JSON when the master sets `store_config`: `SGLangBackend.build_mooncake_store_config(ip)` renders `/logs/mooncake_store_config.json` and `get_mooncake_worker_env(..., mode)` sets `SGLANG_HICACHE_MOONCAKE_CONFIG_PATH` on the roles `hicache_mooncake_modes()` lists. Without `store_config` SGLang reads the `MOONCAKE_*` env as before. Configure the HiCache client through `store_config`, not the role env: srtslurm overrides every worker's `MOONCAKE_TE_META_DATA_SERVER`, and `MOONCAKE_PROTOCOL` also sets the PD transfer engine's protocol. A `store_config` no worker reads is refused (`backend.mooncake_store_configs(...)` is empty).
- SGLang disaggregated recipes must set `disaggregation-transfer-backend: mooncake` in the prefill and decode `args`; the validator rejects a master without it, because workers would silently fall back to the default transport.
- Consumers read `backend.mooncake_kv_store` / `backend.get_mooncake_worker_env(...)`; a backend without Mooncake returns `None` / `{}`.

## Shadow engine recovery (vLLM, `engine.failover`)

`VLLMBackend.failover` (recipe key `engine.failover`, dataclass `VLLMFailoverConfig` in `backends/vllm.py`) runs Dynamo's shadow engine recovery on SLURM without DRA. It implies the `gms` service (`services/gms.py`, `placement.per: worker`): one GPU Memory Service instance per vLLM worker, in the `before_workers` phase, running one `python3 -m gpu_memory_service --device k` per GPU of the worker and gated on its `GMS ready:` log line. The worker stage then launches `1 + shadow_engines` engine steps per worker and node (`<role>_<index>_<node>` and `..._e<k>`) with `--load-format gms --gms-shadow-mode`. Each engine is its own `Process` (`Process.engine_id`, emitted by `endpoints_to_processes(engines_per_process=...)`) so ports come from the usual allocators; the gms instance and the engines of a worker get the same pinned `CUDA_VISIBLE_DEVICES` (no `--device-ids`) so "device k" is the same GPU for the servers and the engines, and the sockets and `failover.lock` live under `<shared_dir>/srtctl-<job_id>/<role>_<index>` (`/dev/shm`: enroot bind-mounts the host's; `/tmp` is per container). Relaunching a dead engine is `roles.<role>.restart`'s job (the supervisor's unit is one engine, not the worker). Validation (`_validate_vllm_failover`): Dynamo frontend, no sidecar mode, no DP, `load-format` gms or unset. See `docs/shadow-engine-recovery.md`; `tests/test_failover.py` is the acceptance suite.

`placement.per: worker` is the general mechanism behind the gms kind: `ServiceStageMixin.service_instances` attaches one instance to each engine-0 `Process` on the placed nodes, `ServiceLaunchContext.process` / `.config` carry the worker and the recipe to the kind, the stage pins `CUDA_VISIBLE_DEVICES`, and the step is `service_<name>_<role>_<index>_<node>`. `tests/test_service_per_worker.py` covers it for a generic service.
