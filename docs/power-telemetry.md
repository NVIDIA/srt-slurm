# GPU Power Telemetry (`dcgm-power`)

The `dcgm-power` telemetry provider records raw per-GPU watts for every
allocated compute node (engine workers and service pools), the topology needed
to map each GPU to a `prefill`, `decode`, or `agg` role or to the service that
owns its pool node, and the exact formal benchmark window for every
measured concurrency. It never integrates power into energy and never branches
on model, precision, or recipe; consumers integrate watts over the recorded
window themselves. The provider name is historical: the exporter that supplies
the watts is selected per cluster or recipe (see [GPU exporter labels and metrics](#gpu-exporter-labels-and-metrics)).

## How it works

- One GPU power exporter task runs on each allocated worker node, launched
  through the normal SLURM/process-registry path (one `srun` per heterogeneous
  group).
- A collector thread inside the orchestrator polls every exporter concurrently
  from the head node. Sample timestamps come from the orchestrator host and
  window boundaries from the benchmark client host; both are Unix wall-clock
  readings and the cluster's NTP synchronisation is assumed to keep them
  aligned, so the client may run on any node (`benchmark.placement.node`,
  including `dedicated`). Before any server starts, the
  orchestrator probes every allocation node's bare host for a synchronised
  clock (`timedatectl`, then `chronyc`, then `ntpq`, then kernel
  `maxerror < 16_000_000` microseconds read through `adjtimex(2)` with
  `python3`). The fallback follows
  [systemd's synchronization check](https://github.com/systemd/systemd/commit/bca5a0e),
  ignoring `STA_UNSYNC` because chrony can leave it set when RTC synchronization
  is disabled. It supports hosts with no queryable time daemon, such as
  container-rooted Slurm nodes without systemd or D-Bus. Each node's verdict
  is logged (`clock_sync_check: <node> OK (<which source vouched>)`) and the
  probe's output — including the chrony/ntp offset when that path proved it,
  or every probe's stderr when none did — is kept in
  `<log_dir>/clock_sync_<node>.out`. A node that cannot prove
  synchronisation aborts the job under `required: true`; under
  `required: false` the run continues but the manifest records the failing
  hosts in `clock_sync_failures`, carries the `clock_sync_unverified` reason,
  and sets `publication_valid: false` — the exit code stays that of the
  benchmark. Set `clock_sync_check: false` only where none of those sources
  is available on the bare host. These probes check synchronization status;
  the kernel fallback indicates recent clock discipline, not measured clock
  offset. None of the branches guarantees inter-node skew below the
  0.5-second measurement-window tolerance.
- The exporter's power metric (`DCGM_FI_DEV_POWER_USAGE` for DCGM) determines
  which GPUs have power readings; optional utilization and temperature
  readings accompany them. Device identity comes from the exporter's index and identity labels
  (`gpu` and `UUID` for DCGM).
- **No in-tree benchmark stamps measurement windows yet**, so every run is
  currently unpublishable: it records `MEASUREMENT_WINDOW` reason codes, and
  `required: true` exits non-zero. The adapter belongs with the benchmark
  (for the current sa-bench path and its planned replacement alike): the
  benchmark child writes one window file per measured concurrency using the
  standalone `measurement_window.py` module and the windows directory passed
  in via `MEASUREMENT_WINDOW_DIR_ENV`.

## Configuration

```yaml
# NOTE: unsupported end-to-end until a benchmark adapter stamps windows —
# with this exact config every run is unpublishable and `required: true` fails.
benchmark:
  type: sa-bench          # future benchmark-side adapter must stamp the windows
  placement:
    node: head            # any placement is allowed; clocks are assumed NTP-synchronised
  isl: 8192
  osl: 1024
  concurrencies: [4]

telemetry:
  enabled: true
  collect_interval_ms: 1000         # milliseconds between collector cycles; must be <= 3000
  storage_subdir: power             # relative to the run log directory
  required: true                    # exit non-zero when artifacts are unpublishable
  startup_timeout_seconds: 30
  request_timeout_seconds: 2
  collector_join_timeout_seconds: 12
  dcgm_exporter:
    container_image: dcgm-exporter  # alias, path, or registry URI
    port: 9401
```

`dcgm-power` needs **only** `dcgm_exporter`. A recipe that sets
`telemetry.enabled: true` with no `dcgm_exporter` inherits the cluster's
`default_gpu_exporter` block from `srtslurm.yaml`, so one recipe can measure
power on clusters with different GPUs. A CPU power leg (`cpu_power_exporter` or
`cpu_power`) runs alongside it and does not opt out. An inherited `command` replaces the
built-in 100 ms DCGM command, so the exporter samples at whatever rate it sets. There is no `provider` key, and it does
not require the top-level `container_image` or a `node_exporter`, because the
collector runs inside srtctl. Config loading validates the block and rejects
inconsistent values with actionable messages; in particular
`collect_interval_ms` must not exceed the 3-second max sample gap the validator
accepts, or every window would fail `sample_gap_exceeded`. Telemetry is off by
default, except on NVIDIA platforms (see [NVIDIA power default](#nvidia-power-default)).
The collector join timeout must exceed two complete request-cycle budgets
(`2 * (2 * request_timeout_seconds + 1 second)`), covering a scrape already in
flight when shutdown starts plus the final bracketing scrape.

## NVIDIA power default

On NVIDIA platforms srtctl turns on CPU and GPU power telemetry for a recipe that has
not made its own power choice. While resolving cluster defaults it adds this block:

```yaml
telemetry:
  enabled: true
  collect_interval_ms: 1000
  startup_timeout_seconds: 180.0
  storage_subdir: power
  required: false
  cpu_power_exporter:
    port: 9405
    source: auto
```

The GPU exporter is not part of the block: it comes from the cluster
`default_gpu_exporter`, as for any recipe that enables telemetry without one. A cluster
that sets `default_gpu_exporter: null` gets a CPU-only run.

**When it applies.** Only when `srtslurm.yaml` is present (a run without one gets no
default). The cluster key `default_power_telemetry` decides:

- `auto` (the default): the recipe's `resources.gpu_type`, else the cluster
  `default_gpu_type`, must be an NVIDIA type (`NVIDIA_GPU_TYPES` in
  `src/srtctl/core/config.py`: `a100`, `h100`, `h200`, `h20`, `b200`, `b300`, `gb200`,
  `gb300`, `l4`, `l40s`, `rtx5090`, `rtx6000pro`, `vr200`, `vrnvl72`). Other or unset types get
  nothing, with an INFO line for an unrecognised type.
- `enabled`: every recipe gets it, whatever its `gpu_type`.
- `disabled`: no recipe gets it.

**Recipe telemetry wins.** A recipe `telemetry` block that sets any of `enabled`,
`dcgm_exporter`, `cpu_power_exporter` or `cpu_power` is used exactly as written, so
`telemetry: {enabled: false}` opts a recipe out. A block that sets only tuning keys
(`collector_join_timeout_seconds`, `startup_timeout_seconds`, `storage_subdir`, ...) is
merged with the default and its own values win.

**What runs is decided once, at submit.** `srtctl apply`, `srtctl dry-run` and
`srtctl render` decide what of the default can run, on the submitting host; loading a
recipe anywhere else (the job, a sweep's point check) never decides. `srtctl preflight`
decides the same way, with preflight on, only to know which images to check.
Every later step reads that decision: `apply`'s setup check, preflight, the launch. A
default that cannot run never fails a submit; it logs a warning and the run goes ahead
with less power data.

- **Neither leg** (`NVIDIA power default skipped: <reason>`): a Tachometer writing to
  the same `storage_subdir`, or a bad value in a merged tuning key
  (`collect_interval_ms`, the timeouts, `storage_subdir`). The recipe's values are
  kept as written; the run has no power telemetry, as without the default.
- **GPU power only dropped** (`NVIDIA power default: GPU power skipped: <reason>`):
  the cluster `default_gpu_exporter` has no `container_image` (a host-native
  `binary:` exporter), a local image path that does not exist on the submitting host
  (the check preflight makes; only while preflight is on, see below), or a bad port;
  an unsupported `benchmark.type`,
  no `benchmark.concurrencies` or a dedicated infra node (GPU power's own checks, as for
  a recipe that enables it); or the Tachometer configures its own `dcgm_exporter`.
  CPU power still runs.
- **CPU power only dropped** (`NVIDIA power default: CPU power skipped: <reason>`):
  `bin/cpu-power-exporter` is not installed in the srtctl checkout (it is optional in
  `make setup`), or port 9405 is taken on the worker nodes: by the GPU exporter, a
  Tachometer exporter, or a worker port, including ports moved by srtslurm.yaml
  `port_bases`. GPU power still runs.
- With both legs dropped, the default is off (`neither GPU nor CPU power can run`).
  A default that is off has `enabled: false` and neither exporter.

**Preflight off.** With `srtctl apply --no-preflight`, or `preflight: false` in
`srtslurm.yaml` (clusters whose images live only on the compute nodes), a local GPU
exporter image that is missing on the submitting host does not drop the GPU leg. The
telemetry stage checks the image on the node that launches the exporter instead: if
the local path does not exist there, it does not start the exporter, logs a warning,
and records `exporter_image_missing` in the power manifest, without waiting out
`startup_timeout_seconds`. `dry-run` and `--mock` decide as `apply` would with the same
flags.

**The job runs the decision.** Whenever the recipe makes no power choice of its own
(including when the default does not apply: a non-NVIDIA `gpu_type`,
`default_power_telemetry: disabled`, no `srtslurm.yaml`), the submit writes a runtime
config next to `config.yaml`, and that is the file the job runs: `config_resolved.yaml`,
or `config_<variant>.yaml` for an override variant. It is the recipe as submitted, with
comments, and a `telemetry` block srtctl wrote (a header comment says so; the exporter's
other keys are left out here):

```yaml
telemetry:
  enabled: true
  collect_interval_ms: 1000
  startup_timeout_seconds: 180.0
  storage_subdir: power
  required: false
  cpu_power_exporter:       # null when the CPU leg was dropped
    port: 9405
    source: auto
  dcgm_exporter:            # the cluster exporter resolved at submit; null when the GPU leg was dropped
    container_image: nvcr.io#nvidia/k8s/dcgm-exporter:3.3.9-3.6.1-ubuntu22.04
    port: 9401
  origin: nvidia_default
```

It holds only the default's keys, the recipe's own tuning keys, the legs and
`origin: nvidia_default`. A default that does not apply is written as
`telemetry: {enabled: false}` (plus the recipe's tuning keys). The job's loader finds a
power choice in that block and adds nothing, so a different `srtslurm.yaml`, checkout or
image on the compute node cannot change what runs. A recipe that makes its own power
choice runs as written from `config.yaml`.

`origin` is internal. `nvidia_default` marks a block that was decided at submit; the job
and a resubmitted lockfile use it as written and validate it like a recipe's own block. A
recipe or file that spells `origin: nvidia_default_pending` (the in-memory state between
adding the default and deciding it) is rejected. To get the default, leave the power keys
unset.

**The decision record.** `power_default: {applied, gpu, cpu, reasons}` records the
decision: `applied` is whether srtctl added the default, `gpu` and `cpu` which legs run,
`reasons` why a leg or the default was dropped or why it did not apply. It is written to
`<job_id>.json` (copied into the log directory and sent to the status API), to
`render.json` for `srtctl render`, and to `lock.resolved.power_default` in
`recipe.lock.yaml`. `srtctl dry-run` shows it in the Execution Extensions table, and the
job logs it once at start in `sweep_<job_id>.log`. The lockfile embeds the runtime config,
so resubmitting it reproduces the decision; the reproduction report compares the two
runs' `applied`, `gpu` and `cpu`. The warnings are logged once, at submit.

**`EVAL_ONLY=true`.** Eval-only runs skip power telemetry at runtime (there is no
benchmark window to measure). The Tachometer then keeps its own DCGM exporter, so GPU
metrics are still collected. This holds for any enabled telemetry, not only the
default.

## GPU exporter labels and metrics

The collector, parser, manifest and validator do not know which GPU vendor they
are measuring. The exporter config (`telemetry.dcgm_exporter`, or the cluster
`default_gpu_exporter` it inherits) states it explicitly:

- `kind: dcgm` (the default) is NVIDIA dcgm-exporter: the built-in 100 ms
  `dcgm-exporter` command, the DCGM labels and metrics below, and tachometer's
  `dcgm` filter with per-GPU worker labels (endpoint `dcgm_<node>`). Its labels
  are fixed (`gpu_labels` needs `kind: custom`); `gpu_metrics` may still override
  the DCGM metrics (another DCGM power field, say). Nothing is inferred from
  metric names.
- `kind: custom` is any other exporter. It must set `command`, `gpu_labels` and
  `gpu_metrics`, and tachometer keeps its rows as served (`passthrough` filter,
  endpoint `gpu-power_<node>`, no per-GPU worker labels).

Written out, the DCGM defaults and the AMD exporter have the same shape:

```yaml
# NVIDIA dcgm-exporter: the built-in defaults, for reference
gpu_labels:
  index: gpu
  identity: UUID
  instance: [GPU_I_ID, GPU_I_PROFILE]
gpu_metrics:
  power:
    metric: DCGM_FI_DEV_POWER_USAGE
    scope: gpu_device_board_as_reported_by_dcgm
  gpu_util:
    metric: DCGM_FI_DEV_GPU_UTIL
  sm_active:
    metric: DCGM_FI_PROF_SM_ACTIVE
  temperature:
    metric: DCGM_FI_DEV_GPU_TEMP
```

```yaml
# AMD rocm/device-metrics-exporter
kind: custom
gpu_labels:
  index: gpu_id
  identity: serial_number
gpu_metrics:
  power:
    metric: gpu_power_usage
    scope: amd_device_metrics_exporter_gpu_power_usage
  gpu_util:
    metric: gpu_gfx_activity
  temperature:
    metric: gpu_junction_temperature
```

- `gpu_labels.index` must carry the node-local GPU index srt-slurm allocates by;
  `identity` must be stable per physical GPU (it fills `gpu_uuid`); samples
  carrying an `instance` label (MIG instances, partitions) are dropped.
- `gpu_metrics.power` is required and `scope` is recorded as `power_scope`.
  `gpu_util` (percent), `sm_active` (DCGM's SM-active fraction, 0-1; map only a
  metric with that meaning and range) and `temperature` (Celsius) are optional; their
  columns stay empty when unset. Units are fixed by the artifact, not the config.

The artifact layout is identical for every exporter. `manifest.json` records
`source_metric`, `power_scope`, `utilization_metrics` and `temperature_metric`, so a consumer can tell
the measurement boundaries apart without the config.

### Example: a `kind: custom` exporter

Any Prometheus exporter that reports per-GPU power can be used. This example
configures AMD's [rocm/device-metrics-exporter](https://github.com/ROCm/device-metrics-exporter)
`v1.5.2` at the cluster level, so recipes need not change:

```yaml
# srtslurm.yaml
visible_devices_env: ROCR_VISIBLE_DEVICES
default_gpu_exporter:
  container_image: "docker://rocm/device-metrics-exporter:v1.5.2"
  command: "/home/amd/tools/entrypoint.sh"
  port: 5000
  kind: custom
  gpu_labels:
    index: gpu_id
    identity: serial_number
  gpu_metrics:
    power:
      metric: gpu_power_usage
      scope: amd_device_metrics_exporter_gpu_power_usage
    gpu_util:
      metric: gpu_gfx_activity
    temperature:
      metric: gpu_junction_temperature
```

The command, port, label and metric names, and scope are that exporter's, at
that version, not srt-slurm's; check them against the exporter's documentation
for the image you pin. The same block works under `telemetry.dcgm_exporter` in a
recipe, as in the
[single-node example](https://github.com/NVIDIA/srt-slurm/blob/main/examples/features/amd-power-telemetry.yaml).
For any `kind: custom` exporter:

- Pyxis runs `command`, not the image's `ENTRYPOINT`, so `command` must start
  everything the entrypoint would.
- `port` must be the port the exporter serves on; srt-slurm passes it to the
  command only through a `{port}` placeholder.
- The exporter runs with the run's container mounts; mount any device nodes it
  needs.
- `gpu_labels.identity` must be unique per physical GPU. GPUs that share one
  (compute partitions, for example) fail device validation (`gpu_uuid_changed`),
  as MIG instances do on NVIDIA.

## Artifacts

```text
<log_dir>/<storage_subdir>/
├── manifest.json
├── samples.csv
└── windows/
    └── <benchmark-result-stem>.json
```

`samples.csv` has the exact header
`schema_version,timestamp_unix,scrape_seq,hostname,gpu_index,gpu_uuid,power_w,gpu_util_pct,sm_active,temperature_c` (version 3),
one row per observation, `(scrape_seq, hostname, gpu_index)` unique. Rows are
never interpolated, averaged, or role-attributed — role and heterogeneous
group live once in the manifest topology. The collector retains all GPU samples,
including idle GPUs on an exclusive worker node. GPU energy totals include all
planned GPUs (engine workers and service pools) and exclude unplanned idle GPUs
on an exclusive worker node; CPU energy remains whole socket. Per-role rows in
the energy report break out each engine role and service pool separately. A
service pool node (`services[].nodes`) is planned whole: each of the job's
`gpus_per_node` GPUs on it is expected under the service's name (`worker_role`,
with `kind: "pool"` on its manifest assignment; engine assignments omit `kind`
and default to `"engine"`, preserving v1 manifest compatibility), with the
node's ordinal in its pool as `worker_index`. A pool node that reports more
GPUs than planned is `unexpected_device` with no excuse, since no probe records
which GPUs a pool service holds; a GPU on a node that hosts neither a worker
nor a pool is `unexpected_device` too.

Idle GPUs on a worker node are excused only by `worker_identity_proof`: once the
server is healthy, one bare-host step per worker node (DCGM exporters only) joins
`scontrol listpids` with `nvidia-smi --query-compute-apps` to record the GPU UUIDs
each worker step holds, since the plan's `CUDA_VISIBLE_DEVICES` numbering and the exporter's
device index are otherwise joined on index alone. Those UUIDs must equal the
exporter's at the planned indices; a disagreement is `worker_gpu_uuid_mismatch`
and blocks publication even on a fully used node. When the probe cannot run
(other exporter kinds, MPS, no Slurm step listing) the manifest records why, a fully
used node publishes as before, and a partly used node stays `unexpected_device`
with `worker_identity_invalid`.

`manifest.json` records producer identity (version, git commit, exporter image
and its SHA-256), the power metric and scope, the sample interval, expected and observed device sets, the
topology mapping, the expected window list, the SHA-256 of the finalized
`samples.csv` bytes, terminal status, per-window coverage validation, and
reason codes. `status` is the lifecycle outcome;
`publication_valid` is the separate publication gate. Reason codes are stable
machine-readable strings enumerated in `srtctl/core/power/contract.py`.
The digest is required for offline publication validation, so packages created
before `samples_sha256` was recorded cannot be certified by this validator.

A window file records the formal benchmark boundaries on the benchmark client's
Unix clock plus a monotonic `duration`, and points at the SA-Bench result it
brackets; result and window are boundary-identical.

With `required: true`, all artifacts are written first and the job then exits
non-zero whenever the terminal manifest is not publishable. With
`required: false`, measurement invalidity leaves the benchmark exit code
unchanged; an operational failure — a collector that cannot be joined, a
benchmark child that cannot be reaped, or an internal error while finalizing
telemetry — fails the job in either mode.

On `SIGTERM`/`SIGINT` or a critical-process death, the shared process registry
tears processes down before the collector finalizes, so the final scrape sees
dead endpoints. The manifest fails closed (`exporter_exited` /
`collector_interrupted` force `publication_valid=false`); the cost is that a
job that was simply cancelled can record `exporter_exited`.

## Re-validating a retained run

The artifact package is self-describing. The manifest supplies producer
identity, expected topology, runtime-only failure history, and a stored
verdict; the validator does not trust that verdict on its own:

```bash
srtctl-validate-power \
  --power-dir outputs/12345/logs/power \
  --result-root outputs/12345/logs \
  --expect-role prefill=4 --expect-role decode=4 \
  --require-distinct-het-groups
```

It recomputes every disk-derived claim from `samples.csv`, the result files,
and `windows/`, then requires the stored disk-derived reason subset and
`publication_valid` verdict to agree. Runtime-only reasons such as HTTP,
exporter-process, and collector failures cannot be reconstructed after the
live job is gone, so they are checked for a known v1 enum value and lifecycle
consistency instead. Exit status is `0` only when the recomputed package is
publishable, the stored verdict is `true`, and the two agree; otherwise it is
`1` and every failure is printed. The `--expect-*` flags optionally assert an
expected job shape for hardware canaries.

### Cumulative sample coverage

Each expected GPU must also retain at least 95% of the expected sampling
intervals across its nearest bracketing samples. Expected intervals are
`floor((last_bracket - first_bracket) / sample_interval_seconds)`; observed
intervals are the number of distinct sample times in that same span minus one,
so a row written twice counts once. This avoids counting ordinary cadence
jitter as repeated loss or allowing warmup samples to hide missing
measurements. More than 5% missing intervals, more than one sample in twenty,
records `sample_loss_exceeded`, even when every individual gap is below 3
seconds. For example, sampling every 2 seconds with a recorded 1-second cadence
fails. A manifest without a finite positive `sample_interval_seconds` fails this
rule too, alongside the manifest field check.

The 3-second maximum gap and boundary checks still apply, but on short spans
the loss rule is the stricter one. At a 1-second cadence one dropped sample
passes only from 20 intervals, and one 3-second hole (two missing intervals)
only from 40; a shorter window rejects on that single loss by design, because
one lost second is a larger share of it. Formal sa-bench windows run for
minutes, where a single gap at the limit passes both rules. Session
finalization and offline validation use the recorded cadence and the same
coverage rule. Previously accepted sparse packages can fail revalidation; their
files are not rewritten. This limits sample loss, not the numerical error in
energy.

## Diagnosing slow scrapes

The collector writes best-effort `scrape-timings.jsonl` beside `samples.csv`.
Every line carries an `event`: `scrape` per settled endpoint request,
`cycle_write` per collection cycle, and one closing `diagnostic_summary`.
Join a `scrape` record to its GPU rows using `(hostname, scrape_seq)`.
Each records its start/end times, HTTP status or exception, request and parse
durations, sample timestamp, row count and reason codes. Failed HTTP requests
retain timing records, with null parse duration and sample timestamp, without
inventing power samples. Requests still unsettled when the cycle deadline
expires have no timing record.

Instants are unix timestamps; durations come from the monotonic clock.
`schedule_lag_seconds` measures request start against the background cycle's
scheduled slot, which `cycle_write` records as `scheduled_at_unix`; manual and
final bracketing scrapes use null for both. The collector writes a cycle's
endpoints together, so the `cycle_write` record keyed by `scrape_seq` carries
the batch's `writer_lock_wait_seconds`, `sample_write_seconds` and attempted
`row_count` once. Its `sample_write_completed` reports whether the batch was appended and
flushed; when it is false, `sample_write_error` names the exception class if
the append raised, or is null when the session was already finalizing and
refused the batch.

Only a daemon writer performs diagnostic file I/O, outside the sample writer
lock. Its queue holds at most 128 pending records; overflow drops diagnostics,
not power samples. A final `diagnostic_summary` reports `dropped_records`.
Missing summary means diagnostics may be incomplete. Shutdown waits only until
the existing collector deadline. This optional sidecar is not publication
validation evidence, and its absence or write failure does not invalidate power.
