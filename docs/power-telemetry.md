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
built-in 100 ms DCGM command, so the exporter samples at whatever rate it sets (the
[power telemetry default](#power-telemetry-default) samples every `collect_interval_ms`, 1000 ms, instead). There is no `provider` key, and it does
not require the top-level `container_image` or a `node_exporter`, because the
collector runs inside srtctl. Config loading validates the block and rejects
inconsistent values with actionable messages; in particular
`collect_interval_ms` must not exceed the 3-second max sample gap the validator
accepts, or every window would fail `sample_gap_exceeded`. Telemetry is off by
default, except where the [power telemetry default](#power-telemetry-default) applies.
The collector join timeout must exceed two complete request-cycle budgets
(`2 * (2 * request_timeout_seconds + 1 second)`), covering a scrape already in
flight when shutdown starts plus the final bracketing scrape.

## Power telemetry default

srtctl turns power telemetry on for a recipe that has not chosen its power components itself,
using a table of GPU types. The table is data, not code:
[`configs/telemetry-defaults.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/configs/telemetry-defaults.yaml)
in the srtctl checkout (srtslurm.yaml `srtctl_root`, else the checkout srtctl runs from). Each
row names GPU types and the `telemetry` block they get:

```yaml
- name: nvidia            # used in logs only
  gpu_types: [a100, h100, h200, h20, b200, b300, gb200, gb300, vr200, vrnvl72]
  telemetry:
    storage_subdir: power
    startup_timeout_seconds: 180
    dcgm_exporter: {container_image: "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.1-4.8.4-distroless", port: 9401}
    nvswitch_exporter: {container_image: "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.1-4.8.4-distroless", port: 9403}
    cpu_power_exporter: {port: 9405, source: auto}

- name: nvidia-pcie       # PCIe-only cards: the same block without nvswitch_exporter
  gpu_types: [l4, l40s, rtx5090, rtx6000pro]
  telemetry:
    storage_subdir: power
    startup_timeout_seconds: 180
    dcgm_exporter: {container_image: "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.1-4.8.4-distroless", port: 9401}
    cpu_power_exporter: {port: 9405, source: auto}
```

The shipped table is those two rows. `nvidia` gives GPU power, NVSwitch power and CPU power.
`nvidia-pcie` lists the GPU types that only exist as PCIe cards, which have no NVSwitch, and is
the same block without the NVSwitch exporter: GPU power and CPU power. `a100` and `h100` also
ship as PCIe cards but stay in `nvidia`, because the GPU type does not say which form a node
has; a cluster of PCIe `a100` / `h100` nodes turns the leg off with
`default_nvswitch_exporter: null` (below) or a site table.

GPU power on a cluster that sets no `default_gpu_exporter` uses the rows' 4.6.1-4.8.4 exporter
image. srtctl keeps a second, older built-in GPU exporter image (3.3.9-3.6.1) on purpose: the
Tachometer and a recipe that enables telemetry itself (`enabled: true` with its own components)
still inherit that one, so they run exactly what they ran before the default existed. Only a
block the default fills takes the row's image.

**Matching.** The recipe's `resources.gpu_type`, else the cluster `default_gpu_type`, trimmed
and lower-cased, must equal an entry of one row's `gpu_types`. A GPU type in no row, or no GPU
type at all, gets nothing (an INFO line says which and names the table). A GPU type may appear
in one row only, so row order never matters.

**What a row adds.** The row is the base and the recipe's values win: srtctl fills the recipe's
`telemetry` block from the row, adds `enabled: true` and `origin: default`, and keeps every key
the recipe set. A row may set any `telemetry` key except `enabled` and `origin`. A row's
`cpu_power` must pass the checks a recipe's does (a positive `sample_interval_seconds`, no
`required` or `source` without `enabled`, its own `storage_subdir`), and its `storage_subdir`
must be named `cpu` or `cpu_power`, the two directory names the power energy report counts as
CPU power; the table is rejected otherwise.

**The cluster's exporters win over the row's.** For the row's `dcgm_exporter` and
`nvswitch_exporter`, `srtslurm.yaml` has the last word, by what the file itself writes:

| `srtslurm.yaml` | GPU power (`default_gpu_exporter`) | NVSwitch power (`default_nvswitch_exporter`) |
|---|---|---|
| key left out | the row's exporter | the row's exporter |
| an exporter | that exporter, instead of the row's | that exporter, instead of the row's |
| `null` | no GPU power; CPU power still runs | no NVSwitch power |

A cluster that already runs its own GPU exporter (another image, port or `command`) keeps it by
setting `default_gpu_exporter`. A row that names no exporter (a site table) leaves the leg to the
inheritance every enabled recipe gets: the cluster exporter, else the built-in GPU exporter and no
NVSwitch power. Recipes cannot set an exporter and keep the default: naming a component is the
recipe's own power choice (below).

**NVSwitch power is on for every GPU type in the `nvidia` row.** The exporter reads the node's root DCGM
hostengine, and srtctl cannot tell at submit (on a login node) whether a compute node shows
switches. Where it shows none, the leg writes no rows: the job is unaffected and logs one
`NVSwitch power on <node>: ...` WARNING per such node at the end. What is known about platforms:

- GB200 / GB300 NVL72 racks: whether compute nodes show their NVLink switches to DCGM is
  **unverified**. The switches sit in separate switch trays, and DCGM's source names no platforms;
  expect the warning there until a run shows otherwise.
- `b200` / `b300`: DCGM reads their switches through NVSDM, added in DCGM 4.6.0, so the **host's**
  DCGM must be 4.6.0 or later.
- A GPU type does not say whether the node has switches at all: an `h100` or `a100` PCIe server
  has none, yet both types are in the `nvidia` row.

Set `default_nvswitch_exporter: null` on a cluster where the leg can never produce rows. An
NVSwitch exporter that `srtslurm.yaml` writes is used for every GPU type that gets the default,
the `nvidia-pcie` ones included.

**Per cluster.** Only a run with an `srtslurm.yaml` gets the default. The cluster key
`default_telemetry` chooses the table:

- unset: the checkout's `configs/telemetry-defaults.yaml`. Where that file is missing (an older
  checkout, or srtctl installed as a package with no `srtctl_root`, so that there is no checkout
  to look in) there is no default, and every recipe that would have asked the table logs a
  WARNING naming the path srtctl looked at and the ways out: set `srtctl_root` to the checkout
  that holds the table, name a table with `default_telemetry: <path>`, or set
  `default_telemetry: off` to run without the default and without the warning.
- a path: that table, in the same format. A relative path is read against the directory of the
  `srtslurm.yaml` srtctl loaded. It **replaces**
  the shipped one; rows are not merged, so a site table lists every GPU type it wants. The
  file must exist: a path that is missing fails the submit. Any value other than `off` and
  `false` is read as a path.
- `off` (or `false`): no default.

An srtctl older than this key rejects an `srtslurm.yaml` that sets it, and then runs with no
cluster defaults at all; set it only once every srtctl that reads the file knows it.

A table srtctl cannot use fails the submit with an error naming the file: a named table that
does not exist, a file that is not UTF-8 text or not valid YAML, a row without `name`,
`gpu_types` or `telemetry` (or with another key), a row name used twice, a GPU type listed
twice (in one row or in two), or a `telemetry` block that is not a valid recipe block (an
unknown key or a bad value). The table is read only for a recipe that could take a row.

**Recipe telemetry wins.** The `telemetry` keys come in two kinds:

- *Components*: `dcgm_exporter`, `cpu_power_exporter`, `cpu_power`, `nvswitch_exporter`. A
  block that sets any of them (`null` included) is the recipe's own power choice and is used
  exactly as written: srtctl adds nothing from the table and checks it as strictly as any recipe
  that enables telemetry. The cluster exporters are still inherited for components the block
  leaves out, as for any recipe with `enabled: true`.
- *Tuning*: `collect_interval_ms`, `storage_subdir`, `required`, `clock_sync_check` and the
  timeouts. A block with only tuning keys, with or without `enabled: true`, gets the default,
  and its own values win. So `telemetry: {enabled: true}` gets every leg the row and the cluster
  provide.

`telemetry: {enabled: false}` opts a recipe out.

**Sampling.** Without a `command` in the exporter config, the default's GPU exporter samples as
often as it is scraped: every `collect_interval_ms`, 1000 ms unless the recipe tunes it. Sampling
every 100 ms, as a recipe that turns telemetry on itself does, cost about 2% decode ITL p50 on
GB300. A recipe that wants denser power curves sets `telemetry.collect_interval_ms: 100`.

**The recipe as written is checked first.** Before filling the block, srtctl loads the recipe
as written (every cluster default, no telemetry default). A recipe that fails that way gets no
default and fails exactly as it would without one, with the same error: for example
`enabled: true` with `collect_interval_ms: 0`, or `enabled: true` with a Tachometer writing to
the same `storage_subdir`.

**The merged block must be able to run.** The goal is as much power data as possible and no
silent loss, so what happens when the row merged under the recipe cannot run depends on who can
fix it.

*The submit fails, naming the fix*, when the submitter can correct the problem and keep the
telemetry. The error starts `power telemetry default cannot run:` and lists every problem with
its fix:

| Problem | Fix the message names |
|---|---|
| A bad value in a recipe tuning key (`collect_interval_ms: 0`, a timeout, `storage_subdir`, the collector join budget), which was never checked while telemetry was off | set a valid value in the recipe's `telemetry` block |
| `required: true` where GPU power cannot run: one of the cases below, or a cluster `default_gpu_exporter: null`. `required` is enforced on GPU power only, so the job would run without what it demands | change that so GPU power can run, or set `required: false` |
| Duplicate, zero or negative `benchmark.concurrencies` while the default brings a GPU exporter | list each value once, and only positive values |
| The recipe's `telemetry.storage_subdir` is the Tachometer's `storage_subdir`, or the row's `cpu_power.storage_subdir` | set one of them to another directory |
| The recipe sets `observability.tachometer.dcgm_exporter` while the default brings a GPU exporter | remove it; the Tachometer shares the default's GPU exporter |
| The recipe declares a `dcgm-exporter` service while the default brings a GPU exporter: two would run on every worker node | remove the service and name its image in `default_gpu_exporter`, or in the recipe as `telemetry.dcgm_exporter` with `enabled: true` |
| GPU power would be written to a directory named `cpu` or `cpu_power`, which the energy report reads as CPU power, or both CPU collectors would write one file | set `telemetry.storage_subdir` to another directory |
| A default exporter's port (GPU, CPU or NVSwitch) is taken on the worker nodes: by another exporter, a Tachometer exporter, a declared exporter service, a Dynamo system port, or a worker port as srtslurm.yaml `port_bases` lays them out | move the other port, or the exporter's (`default_gpu_exporter`, `default_nvswitch_exporter`, or a site table for the CPU exporter) |
| The cluster GPU or NVSwitch exporter is misconfigured (no image, a port outside 1..65535, an NVSwitch host `binary:` without `command`) | fix that `srtslurm.yaml` key |
| `bin/cpu-power-exporter` is missing from the srtctl checkout, not executable, or built for another architecture | run `make setup ARCH=<compute_arch>` in that checkout |
| A GPU or NVSwitch exporter image is a local path that does not exist on the submitting host (only while preflight is on, see below) | put the image there, name one that exists, or submit with `--no-preflight` |

Every message then asks for the fix first: "To keep power telemetry, apply the fix above."
Only a run that must use that configuration as is should set `telemetry.enabled: false`, and
the message says such a run collects no power data.

*Only GPU power is dropped, with a warning*, when the recipe or cluster shape cannot support it
and no change to the telemetry block would bring it back. CPU and NVSwitch power still run
(with `required: true` the submit fails instead):

- an unsupported `benchmark.type` (GPU power needs `sa-bench`, `agentic`, `agentx`, `custom` or
  `manual`);
- no `benchmark.concurrencies` at all (an empty list);
- a dedicated infra node (an etcd or NATS service with `placement.node: dedicated`);
- a cluster `default_gpu_exporter` that is a host binary (`binary:` with no `container_image`).

The warning is `Power telemetry default: GPU power skipped: <reason>`; `srtctl dry-run` shows the
same reason, and so does the `power_default` record. NVSwitch power does not run alone: with GPU
power dropped and no CPU leg in the row (a site table), the default is off
(`Power telemetry default skipped: neither GPU nor CPU power can run`), with `enabled: false`, no
exporter, and `cpu_power` at its default.

Loading a recipe checks only the config. The checks on the submitting host (a local image, the
exporter binary, `port_bases`) run once, at submit, in `srtctl apply`, `srtctl dry-run` and
`srtctl render`. `srtctl preflight` reports a missing local exporter image as one of its own
findings, and any other problem above as that variant's rejection.

**Preflight off.** With `srtctl apply --no-preflight`, or `preflight: false` in
`srtslurm.yaml` (clusters whose images live only on the compute nodes), a local exporter image
that is missing on the submitting host does not fail the submit. The telemetry stage checks the
exporter images on the node that launches them instead: if a local path does not exist
there, it does not start that exporter and logs a warning. For the GPU exporter it also records
`exporter_image_missing` in the power manifest, without waiting out `startup_timeout_seconds`.
`--mock` runs what the submit decided. `dry-run` has no `--no-preflight`; it follows
`preflight` in `srtslurm.yaml`.

**The job runs the decision.** Whenever the recipe makes no power choice of its own
(including when the default does not apply: a GPU type in no row, `default_telemetry: off`, no
`srtslurm.yaml`), the submit writes a runtime config next to `config.yaml`, and that is the
file the job runs: `config_resolved.yaml`, or `config_<variant>.yaml` for an override variant.
It is the recipe as submitted, with comments, and a `telemetry` block srtctl wrote (a header
comment says so; the exporters' other keys are left out here):

```yaml
telemetry:
  enabled: true
  dcgm_exporter:            # the row's or the cluster's exporter; null when GPU power is off or dropped
    container_image: nvcr.io#nvidia/k8s/dcgm-exporter:4.6.1-4.8.4-distroless
    port: 9401
  startup_timeout_seconds: 180.0
  cpu_power_exporter:
    port: 9405
    source: auto
  nvswitch_exporter:        # the row's or the cluster's exporter; null when srtslurm.yaml turns it off
    container_image: nvcr.io#nvidia/k8s/dcgm-exporter:4.6.1-4.8.4-distroless
    port: 9403
  origin: default
```

It holds the recipe's own keys, every value the row set, `enabled`, each leg and
`origin: default`, so the job never reads a table. A default that does not apply is written as
`telemetry: {enabled: false}` (plus the recipe's tuning keys). For a recipe that wrote
`enabled: true` where the default does not apply, the block is the recipe's own keys plus each
leg as resolved at submit (`dcgm_exporter`, `nvswitch_exporter`, and `cpu_power_exporter: null`),
without `origin`: the recipe's own telemetry, checked as strictly as written. In every case the
job's loader finds a power choice in that block and adds nothing, so a different
`srtslurm.yaml`, table, checkout or image on the compute node cannot change what runs. A recipe
that names a power component or sets `enabled: false` runs as written from `config.yaml`.

Submitting a runtime config or a lockfile again checks its legs again on that host and writes
a new runtime config: a leg the new host cannot run fails that submit as above. A GPU leg
dropped earlier stays dropped.

The reader that keeps the recipe's comments rejects a mapping key written twice, so such a
recipe fails at submit with an error naming the file and the key when it gets the default. Where
the default adds nothing, it is submitted as written, with a warning.

`origin` is internal: `default` marks a block srtctl filled from the table. A block carrying it
is never filled again, and is judged as above when it is loaded again (the job, a resubmitted
lockfile). Writing it by hand gives a block that treatment; to get the default, leave the power
components unset.

**The decision record.** `power_default: {applied, gpu, cpu, nvswitch, reasons}` records the
decision: `applied` is whether srtctl filled the default, `gpu`, `cpu` and `nvswitch` which legs
run, `reasons` why GPU power or the default was dropped or why it did not apply. It is written to
`<job_id>.json` (copied into the log directory and sent to the status API), to `render.json` for
`srtctl render`, and to `lock.resolved.power_default` in `recipe.lock.yaml`. `srtctl dry-run`
shows it in the Execution Extensions table, and the job logs it once at start in
`sweep_<job_id>.log`. The lockfile embeds the runtime config, so resubmitting it reproduces the
decision (a host that cannot run a leg fails the submit); the reproduction report compares the two runs'
`applied`, `gpu`, `cpu` and `nvswitch`. A lockfile written before the power default has no
record: the report says so in one line and counts no difference.

**`EVAL_ONLY=true`.** Eval-only runs skip power telemetry at runtime (there is no benchmark
window to measure). The Tachometer then keeps its own DCGM exporter, so GPU metrics are still
collected. This holds for any enabled telemetry, not only the default.

## GPU exporter labels and metrics

The collector, parser, manifest and validator do not know which GPU vendor they
are measuring. The exporter config (`telemetry.dcgm_exporter`, or the cluster
`default_gpu_exporter` it inherits) states it explicitly:

- `kind: dcgm` (the default) is NVIDIA dcgm-exporter: the built-in
  `dcgm-exporter` command (100 ms sampling, or `collect_interval_ms` under the power
  telemetry default), the DCGM labels and metrics below, and tachometer's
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

### Extra metrics and labels

`extra-metrics.csv` holds further per-GPU series and labels of the same exporter,
as served, one row per `samples.csv` row. Its columns are
`schema_version,timestamp_unix,scrape_seq,hostname,gpu_index,gpu_uuid`, then the
metric names, then the label names. Labels come from the GPU's accepted power
sample; a metric that is missing, duplicated or non-finite leaves an empty cell.

`kind: dcgm` keeps `DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION` and the
`DCGM_FI_DRIVER_VERSION` label, which the image's
[`default-counters.csv`](https://github.com/NVIDIA/dcgm-exporter/blob/b97b7633e3f39f7a537bd77561cc0ec0c2dca3f5/etc/default-counters.csv)
enables; `kind: custom` keeps none. `gpu_extra_metrics` and `gpu_extra_labels`
replace the defaults, and empty lists turn the file off. The exporter must serve
the named series, so further DCGM fields need a counters file passed with `-f`:

```yaml
telemetry:
  enabled: true
  dcgm_exporter:
    container_image: nvcr.io#nvidia/k8s/dcgm-exporter:3.3.9-3.6.1-ubuntu22.04
    port: 9401
    # -f replaces the image's default-counters.csv: copy it to configs/dcgm-counters.csv, then add these fields.
    command: "dcgm-exporter --collect-interval=100 --address :{port} -f /configs/dcgm-counters.csv"
    gpu_extra_metrics: [DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION, DCGM_FI_DEV_POWER_MGMT_LIMIT]
    gpu_extra_labels: [DCGM_FI_DRIVER_VERSION, DCGM_FI_DEV_VBIOS_VERSION]
```

The file is outside the publication contract: a slow or failed write drops its
rows and never changes `samples.csv`, `manifest.json` or the exit code.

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
├── extra-metrics.csv   # unless the exporter block keeps no extra metrics or labels
├── nvswitch_samples.csv   # only when a scrape carried NVSwitch power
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

`nvswitch_samples.csv` holds DCGM NVSwitch rail power (fields 705-707) from `telemetry.nvswitch_exporter` (unset inherits the cluster's `default_nvswitch_exporter`; the [power telemetry default](#power-telemetry-default) brings its own on port 9403), one row per switch per scrape:

- Header `schema_version,timestamp_unix,scrape_seq,hostname,switch,gpu_model,vdd_w,dvdd_w,hvdd_w` (version 1); an unreported or 0 W rail is blank. `scrape_seq` counts this collector's cycles and does not match `scrape_seq` in `samples.csv`; align the two files by `hostname` and nearest `timestamp_unix`.
- `gpu_model` tells NVLink 4 switches (sum VDD, DVDD and HVDD) from NVLink 5 switches (VDD alone).
- With `command` unset the exporter runs `dcgm-exporter --collect-interval=1000 --address :{port} -r localhost:5555 -f /configs/dcgm-counters-nvswitch.csv`:
  - `-r localhost:5555` reads the host's hostengine, because only a root hostengine sees switches. Losing it stops only these rows, never GPU power.
  - [`configs/dcgm-counters-nvswitch.csv`](https://github.com/NVIDIA/srt-slurm/blob/main/configs/dcgm-counters-nvswitch.csv) lists fields 705-707, which no stock counters file has, plus one GPU field to carry `modelName`. The repo's `configs/` is mounted at `/configs` in every exporter container; a host-native exporter (`binary`) gets no mount, so it must set `command` with a host path to this file.
  - `--collect-interval=1000` matches the default `telemetry.collect_interval_ms`; the exporter otherwise samples every 30 s and consecutive rows repeat one reading.
- `switch` is the exporter's `nvswitch` label, which depends on the dcgm-exporter version:
  - up to 4.4.1-4.5.2 (including the built-in GPU exporter 3.3.9-3.6.1): the bare entity id, `0`, `1` ([pipeline.go](https://github.com/NVIDIA/dcgm-exporter/blob/3.3.9-3.6.1/pkg/dcgmexporter/pipeline.go#L312-L317));
  - 4.4.1-4.6.0 through 4.5.3-4.8.2: `nvswitch0` for every switch ([gpu_collector.go](https://github.com/NVIDIA/dcgm-exporter/blob/4.5.3-4.8.2/internal/pkg/collector/gpu_collector.go#L180)), recorded as `nvswitch0#<n>` in the exporter's switch order ([gpu_collector.go](https://github.com/NVIDIA/dcgm-exporter/blob/4.5.3-4.8.2/internal/pkg/collector/gpu_collector.go#L91)):
    - a scrape with fewer repeats than an earlier one records no rows for that host;
    - limit: until a scrape reports every switch, rows can name the wrong switch, and one where two rails each miss a different switch writes a row mixing both;
  - 4.6.0-4.8.3 is not supported: with two or more switches its renderer rejects the repeated label set and every scrape returns HTTP 500 ([render_metrics.go](https://github.com/NVIDIA/dcgm-exporter/blob/4.6.0-4.8.3/internal/pkg/rendermetrics/render_metrics.go#L180-L183));
  - 4.8.4 and later (the power telemetry default's 4.6.1-4.8.4 image): `nvswitch<entity id>`, unique ([gpu_collector.go](https://github.com/NVIDIA/dcgm-exporter/blob/4.8.4/internal/pkg/collector/gpu_collector.go#L750-L755)).
- Fields 705-707 are defined in [dcgm_fields.h](https://github.com/NVIDIA/DCGM/blob/v4.6.1/dcgmlib/dcgm_fields.h#L1972-L1985). On NVLink 5, DCGM maps only VDD, to the NVSDM platform power counter ([DcgmNvsdmManager.cpp](https://github.com/NVIDIA/DCGM/blob/v4.6.1/modules/nvswitch/DcgmNvsdmManager.cpp#L151-L165)). The NvSwitch module needs a root nv-hostengine ([DCGM modularity](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-modularity.html)).
- At finalize, the log names each node's rows written, failed scrapes, and scrapes without switch rows, so a wrong port, missing fields or an unsupported exporter shows up there. A node with no rows says instead whether its address did not resolve or collection never started because the exporter launch failed. A node that wrote rows is logged at INFO; a node with zero rows is a WARNING, since the [power telemetry default](#power-telemetry-default) turns this leg on for every GPU type in its `nvidia` row and a node without visible switches would otherwise pass unnoticed. The job's exit code is never affected.
- The file is outside `samples_sha256` and the validator.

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
