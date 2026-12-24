# Cluster Config (`srtslurm.yaml`)

How srtctl finds `srtslurm.yaml`, what its defaults and aliases do to a recipe, and how to run without one. Every key with its type and default: [Cluster config](schema-reference.md#cluster-config) (generated).

## Cluster Config Discovery

srtctl looks for `srtslurm.yaml` (cluster-wide settings) in this order:

1. **`SRTSLURM_CONFIG` environment variable** (if set) - explicit path to config file
2. Current working directory
3. Parent directory (1 level up)
4. Grandparent directory (2 levels up)

For users working in deep directory structures (e.g., study directories), set `SRTSLURM_CONFIG` in your shell profile:

```bash
# Add to ~/.bashrc or ~/.zshrc
export SRTSLURM_CONFIG="/path/to/srt-slurm/srtslurm.yaml"
```

This allows you to run `srtctl apply -f config.yaml` from anywhere without needing `srtslurm.yaml` nearby.

The job script exports the absolute path of the file `srtctl apply` found as `SRTSLURM_CONFIG`, because the orchestrator runs in the srt-slurm checkout and would search from there. The path must therefore exist where the job runs, and changes to the file apply to jobs that have not started yet.

### Cluster Config Fields

Every field, with its type, default, allowed values, and description: [Cluster config](schema-reference.md#cluster-config) (generated from the code; `srtctl schema --cluster` prints it as JSON Schema). The notes below cover the keys whose behavior needs more than a line.

**reporting.s3**: After a run, a small container on the head node uploads the log directory to `s3://<bucket>/<prefix>/<YYYY-MM-DD>/<job_id>/` (`endpoint_url` for MinIO or another S3-compatible store; credentials only through `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` in the submit shell, since the literal fields would land in the lockfile). Not everything is worth shipping: a benchmark run's directory is 250 MB to 2 GB on lustre, over 95% of it aiperf's per-interval scrape of the worker and DCGM `/metrics` endpoints, the same series tachometer already stores as parquet. The upload therefore follows a policy:

| Shipped as-is | Packed into `bundle.tar.zst` (`archive`) | Skipped (`exclude`) |
|---|---|---|
| config, lockfile, job JSON, sbatch script, git state, fingerprints, resource snapshot; sweep, worker, frontend, service and benchmark logs; results JSON, rollup, `profile_export_aiperf.*`; `tachometer/` parquet | `artifacts/**/profile_export.jsonl`, `sa-bench_*/**/profile_export.jsonl` (aiperf's per-request records, 13 to 40 MB raw, under 1 MB compressed) | `server_metrics_export.jsonl`, `server_metrics_export.json`, `gpu_telemetry_export.jsonl` and `inputs.json` under `artifacts/*/` and `sa-bench_*/*/` (the aiperf artifact roots; a same-named file from another benchmark type is not touched) |

`exclude` uses `aws s3 sync` pattern rules (relative to the log directory, `*` matches across directories); `archive` uses Python glob rules with `**`. Either list replaces its default when set; `exclude: []` ships the whole directory, `archive: []` makes no archive. The archive is built under `/tmp` in the container, so nothing is added to the log directory on the cluster. One caveat: with tachometer disabled, dropping the aiperf scrape leaves no uploaded engine-metrics time series for later analysis; enable tachometer, or override `exclude`.

```yaml
reporting:
  s3:
    bucket: "srt-logs"
    prefix: "sa-b200"
    endpoint_url: "https://minio.example.com"   # omit for AWS
    # exclude: []                                # ship everything
    # archive: ["artifacts/**/profile_export.jsonl", "*.out"]   # also pack the worker logs
```

**release_nodes_before_postprocess**: Off by default. When `true`, post-processing first writes the final lockfile, the lockfile comparison and the energy report (which record the allocation the run used), then shrinks the job to the node running the batch script with `scontrol update JobId=<job_id> NodeList=<batch host>`, so every other node goes back to the scheduler before the S3 upload. By then every worker, frontend and service step has stopped and host teardown has run. The S3 upload and the AI failure analysis then run on that batch host instead of the head node. srtctl checks the result with `squeue -j <job_id>`: a job on the batch host alone is a verified release; a job still on its old nodes is a failure even when scontrol exited 0 (slurmctld accepts an update to the job's submitted `--nodelist` as a no-op); when squeue cannot answer, scontrol's exit code stands and the release is recorded as unverified. If scontrol times out, only a squeue showing the batch host alone counts as a release. After a release srtctl applies the resize script scontrol writes (`SLURM_NODELIST`, `SLURM_JOB_NODELIST`, `SLURM_NNODES`, `SLURM_JOB_NUM_NODES`, `SLURM_JOB_CPUS_PER_NODE`, and unsets `SLURM_NPROCS` / `SLURM_NTASKS` / `SLURM_TASKS_PER_NODE`) to its own environment so later sruns target the one-node allocation; the script is parsed, never executed, and other names in it are ignored. Slurm refuses the shrink when the cluster sets `SchedulerParameters=disable_job_shrink` or the job uses arbitrary task distribution; the refusal is logged as a WARNING and the upload runs on the head node of the full allocation as before. Heterogeneous jobs (`use_het_jobs`, `resources.het_jobs`) are skipped, and so is any job shutting down on SIGTERM or SIGINT: at the time limit or after `scancel` Slurm refuses to resize a job that is already ending, so srtctl does not try for any signal-driven shutdown. A job that stops on a failed worker still releases. A signal that arrives while `scontrol update` is running ends the job as before, and `allocation-release.json` records the interrupted attempt. Every attempt or skip is recorded in `allocation-release.json` in the log directory (`requested`, `succeeded`, `retained`, `released`, `verified`, `reason`, `duration_s`, `job_id`, `timestamp`), which ships with the uploaded logs. `srtctl dry-run` prints a "Node release" line when the setting is on.

**port_bases**: Moves the first port of a per-process port block, for clusters whose nodes already run a service on the default. Example: the KV-events publishers of vLLM and SGLang workers start at 3000. Where a node agent listens there (a Teleport agent, for example), the engine fails after it has loaded the model with `Address already in use (addr='tcp://*:3000')`. With the setting below the publishers start at 3100, and `DYN_VLLM_KV_EVENT_PORT` and a Dynamo sidecar's endpoint carry the same port, because every consumer reads the port the job's allocator handed out.

```yaml
port_bases:
  kv_events: 3100
```

The keys are the port kinds of [Port Allocation Strategy](architecture.md#port-allocation-strategy); its last column says which can be moved. All of them can except `sys`, `dp_rpc` and `sidecar_grpc` (the recipe sets that one with `dynamo.sidecar_port`). The fixed service ports (etcd, NATS, the frontend, Mooncake and the like) are not port kinds and cannot be moved with this setting.

`srtctl dry-run` and `srtctl apply` stop on an unknown kind, one that cannot be moved, a port outside 1024-65535, a port `srtctl/ports.py` assigns by default to something else (a fixed port such as NATS on 4222, or the first port of another kind), or two kinds given the same port. That catches an obvious mistake and nothing more: srtctl does not check how far a block grows, ports defined outside `srtctl/ports.py` (the metrics exporters), or what the nodes already use. So choose the number with the whole block in mind: a kind takes one port per allocation upward from the base, at the kind's stride (for `kv_events` one per worker and DP rank; for `vllm_scan` and `tokenspeed` the engine also scans upward from each port). Every port of the block has to be free on the nodes, clear of the other blocks, and below the nodes' ephemeral range (`net.ipv4.ip_local_port_range`). 3100 leaves about 1100 ports before NATS on 4222.

`srtctl dry-run` prints a "Port bases" line and the sweep log a `Port bases from srtslurm.yaml port_bases` line when the setting is applied. If the line is missing, the setting was not read and the job uses the defaults. A vLLM worker behind `frontend.type: llm-d` connects to the router's subscriber instead of binding a KV-events publisher, so `kv_events` does not apply to it.

**output_dir**: When set, job logs are written to `output_dir/{job_id}/logs` instead of `srtctl_root/outputs/{job_id}/logs`. Useful for CI/CD and ephemeral environments.

**containers**: A map from alias to image path or registry URI. One resolver replaces image aliases in `model.container`, `roles.<role>.container`, frontend/benchmark images, exporter images and `services[].container`. Literal paths and registry URIs pass through untouched. Free-form maps (`environment`, `roles.<role>.env`, `roles.<role>.args`, `services[].env`, `container_mounts`) and the `identity` block are never rewritten.

**default_bash_preamble**: A shell snippet (e.g. `"ulimit -n 1048576 -s unlimited -u 1048576"`) prepended to every container srun launched by srtctl: workers, frontends, telemetry, benchmark, postprocess. Runs before per-call `bash_preamble` and the main command, so cluster-wide ulimits apply to everything downstream. Silently dropped for distroless containers (e.g. `prom/node-exporter`) that bypass the bash wrapper; a WARNING log is emitted in that case.

**default_environment**: Defaults for the recipe's [`environment`](runtime-env.md#environment), which wins per variable. They go where that goes: srtctl sets them for every worker and the benchmark, not for [services](services.md#environment), which have `services[].env`. A [target](#targets) that sets its own replaces them.

**targets**, **default_target**: Named machines to run jobs on with `--target`, and the one commands use without it. See [Targets](#targets).

**default_host_setup**: A [`host_setup`](runtime-env.md#host_setup) block applied to every job on the cluster, for node state that has to be set outside the container, such as locking GPU clocks. A recipe that sets its own `host_setup:` block replaces it entirely; `host_setup: {commands: []}` opts a single run out.

**preflight**: `srtctl apply` normally stats `model.path`, `model.container` and the telemetry images on the submitting node before calling sbatch. On clusters where those live only on compute nodes (node-local NVMe such as `/raid/models`), that check can never pass from the login node; set `preflight: false` and every `apply` behaves as if `--no-preflight` had been passed, with an INFO line saying so. Paths are still resolved at runtime and the framework fails loudly on the compute node if one is genuinely missing. Under `launcher: host`, which runs no container images, `model.container` is optional: preflight still checks `model.path` and the topology, but neither requires `model.container` nor looks for the `model.container` or exporter image files, and the job does not require the image file to exist, so a recipe with no image, or one whose image exists only on a cluster, needs neither `preflight: false` nor `--no-preflight`. `slurm` and `docker` reject a recipe without `model.container` in preflight (`container-missing`), in `srtctl dry-run` and at job start.

**nginx_raise_ulimit**: When set to `true` or `false`, this value is applied to jobs that omit `frontend.nginx_raise_ulimit` in the recipe. Use `true` on clusters where raising the nginx container's open-file limit is allowed; leave unset if each job should rely on the frontend default (`false`). A recipe that sets `frontend.nginx_raise_ulimit` always wins.

### Launcher

`launcher` picks where a job's processes run. `slurm` (the default) runs each process as an `srun` step inside the allocation `sbatch` hands out. `docker` runs the whole job on the machine you type `srtctl apply` on, for a single GPU VM without Slurm. `host` also runs the whole job on that machine, but starts every process straight on the host without containers, for a machine with neither Slurm nor a container runtime (see [`launcher: host`](#launcher-host)). `docker` needs Docker with the NVIDIA Container Toolkit (`docker run --gpus all` must work), `uv` and the binaries the recipe's services run (etcd, NATS and the OTel collector of a Dynamo frontend); `make setup ARCH=x86_64` (or `aarch64`) installs them all, and the Tachometer scraper, without which a job runs but records no metrics (`apply` warns about it):

```yaml
launcher: docker
# docker_args: ["--user", "1000:1000"]   # extra `docker run` arguments for every container
# docker_gpus: "device=2,3,4,5"          # `--gpus` value for every container (default: all)
```

Under `launcher: docker`, `srtctl apply` renders the same job script, stages `outputs/<job_id>/` the same way, and runs the script in the foreground with `SRTCTL_JOB_ID=docker-<timestamp>` in place of `SLURM_JOB_ID`; its output is teed to `logs/sweep_<job_id>.log`. The orchestrator, health checks, benchmarks and postprocessing are unchanged; only the launcher underneath differs:

| | `slurm` | `docker` |
|---|---|---|
| Container launch | `srun --container-image ...` (pyxis/enroot) | `docker run --rm --gpus <docker_gpus or all> --network host --ipc host --cap-add PERFMON --cap-add SYS_NICE -v <mounts> ...` |
| Container working directory | `srun_options: container-workdir` | the same option, as `docker run -w` (other `srun_options` are ignored, unknown ones with a warning) |
| Host command (`host_setup`, no container) | `srun` on each node | `bash` on this machine, in its own process group |
| GPU subset per worker | `CUDA_VISIBLE_DEVICES` from the bash wrapper | same |
| Graceful stop of a named step | `scancel --signal=TERM --full <job>.<step>` | `docker kill --signal=TERM srtctl_<job>_<step>` (or `killpg` for a host command) |
| Node and address | the allocation's nodelist, IP on `network_interface` | this host, `127.0.0.1` |

Every container sees the GPUs `docker_gpus` names (all of them by default) and shares the host network, so the per-worker GPU masks and the ports `NodePortAllocator` already hands out to colocated workers keep processes apart. On a shared or partly faulty machine, `docker_gpus: "device=2,3,4,5"` restricts every container to those devices; docker renumbers them from 0, so a worker's `CUDA_VISIBLE_DEVICES=0,1,2,3` then means physical GPUs 2-5. Containers get `--cap-add SYS_NICE` so engines can pin each rank to its GPU's NUMA node as they do in an srun step (SGLang otherwise logs "User lacks permission to set NUMA affinity" and runs unpinned), and `--cap-add PERFMON` so nsys CPU sampling (`observability.nsys.cpu_sampling`, on by default) works on a host whose `kernel.perf_event_paranoid` refuses performance counters to unprivileged processes, as a Slurm cluster's permissive setting lets it. A mounted directory whose symlinks point outside it, such as a HuggingFace hub snapshot (`models--org--name/snapshots/<rev>`, every file a relative link into the blob store), is handled by mounting the common root of the directory and its link targets at its host path and creating the recipe's container path (`/model`) as a symlink to it, so the links resolve as they do on the host. A sweep runs its points one after another. Ctrl+C stops the orchestrator, which stops its containers the same way it stops Slurm steps.

[`examples/docker/vllm-agg-1gpu.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/docker/vllm-agg-1gpu.yaml) is a one-GPU recipe tested this way.

`launcher: docker` checks the recipe before running it and refuses one that needs more than this machine: more than one node, `resources.het_jobs`, a dedicated frontend, benchmark or infra node, service pools (`services[].nodes`), an engine that launches each endpoint as one multi-task MPI step (TRT-LLM), or a `model.container` / `roles.<role>.container` that is an enroot image file (`.sqsh`) rather than a Docker image name. Enroot URIs such as `nvcr.io#nvidia/x:tag` are rewritten to `nvcr.io/nvidia/x:tag`. Containers run as root unless `docker_args` sets `--user`, so files they write under `outputs/` are root-owned. `srtctl monitor` and the MCP job tools read Slurm and do not see Docker-launcher jobs.

#### `launcher: host`

```yaml
launcher: host
```

`host` runs a job the way `docker` does (the same job script in the foreground, `SRTCTL_JOB_ID=host-<timestamp>`, the same single-machine checks before it starts, one point of a sweep after another), but starts every process as a process group on this machine instead of in a container. It is for a machine with neither Slurm nor a container runtime: a Mac, a workstation, or a VM without the NVIDIA Container Toolkit.

| | `docker` | `host` |
|---|---|---|
| Process launch | `docker run ... <image> bash -c <wrapper>` | `bash -c <wrapper>` on this machine, in its own process group |
| Image (`model.container`, `roles.<role>.container`, the exporter images under `observability.tachometer` and `telemetry`) | the container each process runs in | ignored (logged once), and neither preflight nor the job checks that an image file exists, so a Slurm recipe whose `.sqsh` is only on the cluster runs here unchanged. `model.container` can be left out, which makes the recipe `host`-only; one that names a Docker image (as `examples/host/` does) also runs under `docker` and `slurm`, while `docker` refuses a `.sqsh` |
| Engine, benchmark client, tools | inside the image | on the `PATH` of the shell that ran `srtctl apply`, typically the engine installed in a virtualenv |
| Container mounts (`/logs`, `/model`, `/configs`, `extra_mount`, ...) | bind mounts | container paths in the command line, the exported environment and `container-workdir` are rewritten to the host directories behind them; mount options such as `:ro` are not enforced |
| Graceful stop of a named step | `docker kill --signal=TERM` | `killpg` on the step's process group |
| What a process leaves running when it exits | killed with the container | its process group is SIGKILLed; groups still running when the orchestrator finishes get SIGTERM, then SIGKILL. A child that moved to a session of its own (`setsid`) is outside the group, see below |
| Working directory | the image's `WORKDIR` (or `container-workdir`) | a private scratch directory for the job (or `container-workdir`, when it is a directory on this machine); srtctl's own host commands start in the checkout |
| A binary that is not installed | the step fails | the process fails with exit 127 and `not found` in its log |
| Node and address | this host, `127.0.0.1` | same |

Since nothing is mounted, the launcher rewrites each mount's container path to its host directory wherever it appears as a whole path in an argument (a `bash -c` script included): `--model /model` becomes `--model /data/qwen`, `/logs/sa-bench` becomes `outputs/<job_id>/logs/sa-bench`. A container path inside a longer path segment (`/models`, `/data/logs`) or a URL (`http://host:8000/model`) is left alone. A host directory whose path a shell would split (a space or a quote, as in `~/My Models/qwen`) is reached through a symlink to it in the job's private scratch directory (`$TMPDIR/srtctl-<job_id>-*/`, removed when the orchestrator exits), so the rewritten path stays one word inside `bash -c` scripts; a missing directory is created first, as `docker run -v` does. Paths written inside a script file (rather than on its command line) are not rewritten: a script that hardcodes `/logs` writes there. Most bundled benchmark scripts do (and some install their own tools), so `host` refuses those `benchmark.type` values before the job starts: use `custom`, `manual` or `sglang-bench`. With `--serve-only`, which starts no benchmark, any type is accepted. A `custom` command is taken as is, so one that runs a bundled script which writes to `/logs` (the MLPerf one) is not refused and does not work here.

A `srun_options: container-workdir` that names a directory only the image has, such as `/workspace`, does not stop the job: the process starts where it would without the option and the log says so once. For a container process that is the scratch directory, which is removed when the job ends, so mount a host directory at that path with `extra_mount` if the job writes relative paths there.

Processes are stopped by process group, so a child that starts a session of its own with `setsid` is not signalled with its step and can outlive the job if its parent is killed before stopping it. srtctl's Nsight Systems wrapper (`src/srtctl/core/nsys_keepalive.py`) runs `nsys` and the profiled engine this way: it stops them itself on SIGTERM, but a SIGKILL of the wrapper leaves them running with their GPU memory. After a profiled run that was killed, check for leftovers with `nvidia-smi` or `ps`. A `custom` command or service that calls `setsid` or daemonizes needs the same care.

A container also keeps whatever a step installs off the machine; on the host nothing does, so `host` guards installs instead:

- Every process starts with `PIP_REQUIRE_VIRTUALENV=1` (unless your environment sets it). `pip install`, with `--user` or `--break-system-packages` too, then refuses any Python that is not a virtualenv, and `uv pip install` already refuses one without `--system`. A step can install into the virtualenv its `pip` belongs to (the one active when you ran `srtctl apply`), never into the system or Homebrew Python.
- Every process gets the `PATH` of the shell that ran `srtctl apply`. What the job script and `uv run` put in front of it for the orchestrator (the checkout's `bin/`, `~/.local/bin`, srtctl's own virtualenv) follows it instead, srtctl's virtualenv last. `VIRTUAL_ENV` names your virtualenv: the one that shell had active or, under `uv run srtctl apply` (which replaces it with srtctl's), the virtualenv of the first `python3` on that `PATH`; `UV_PROJECT_ENVIRONMENT` no longer names srtctl's. So `python3` is your engine's interpreter, `pip` and `uv pip` install into the same virtualenv, and a process that would have run in a container starts in the job's scratch directory rather than the checkout.
- Three steps are refused before the job starts. The Dynamo install (`frontend.type: dynamo` with `dynamo.install: true`) marks itself done inside the Python it installed into, so a later job would skip its own install: install `ai-dynamo` where your engine runs and set `dynamo.install: false`. `reporting.ai_analysis` installs Claude Code and the GitHub CLI into your home directory with curl: set `reporting.ai_analysis.enabled: false`. `reporting.s3` runs `pip install awscli` after the benchmark, which would change your engine's virtualenv or fail without one: remove it and upload `outputs/<job_id>/logs` yourself.
- A recipe's `setup_script` and `host_setup` run on this machine as you. `host_setup` starts in the srt-slurm checkout, as it does on a Slurm node, so with no virtualenv active a `uv pip install` there finds srtctl's own `.venv`; activate your engine's virtualenv before `srtctl apply`.

Do not run `make setup` on a Mac: it downloads Linux binaries into `bin/`, which the job script puts first on `PATH`. `srtctl apply` under `host` checks only for `uv` (from Homebrew or the standalone installer, on `PATH` or in `~/.local/bin`), plus the checkout files the recipe's services run, built for this machine: `configs/etcd` and `configs/nats-server` for the etcd/NATS discovery plane and `configs/otelcol-contrib` for the OTel collector (both implied by a Dynamo frontend, unless they are external or disabled). Without the Tachometer scraper, `dcgm-exporter` or `node_exporter`, which are not critical, those processes fail with exit 127 and the run goes ahead without their telemetry; set `observability.tachometer.enabled: false` to skip them. Closing the terminal `srtctl apply` runs in stops the job and its processes; run it under `nohup` to keep the job going after you log out. The job script locks its `uv sync` with `flock` where it exists; macOS has none and syncs without the lock. Under `docker` and `host` it syncs the checkout's `.venv`, the one `uv run srtctl` uses, and keeps that venv's Python version and extra packages; only a Slurm job builds its own `.venv-compute` on Python 3.12.

[`examples/host/vllm-agg-1gpu.yaml`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/host/vllm-agg-1gpu.yaml) is a one-GPU vLLM recipe for `host`, benchmarked with a custom `vllm bench serve` command; it sets nothing launcher-specific, so the same file is a valid `docker` or `slurm` recipe.

#### Jobs over SSH

Give a [target](#targets) an `ssh` block to run the entire job on another machine: the
orchestrator, engine, health checks, benchmark and post-processing all run there, under
`launcher: host` or `launcher: docker`. This is one remote machine, with the same
topology and benchmark limits as that launcher has locally.

```yaml
default_target: gpu-box     # optional: use it without typing --target
targets:
  gpu-box:
    launcher: host          # the default with ssh; or docker
    ssh:
      host: gpu-box
    # launcher: host only, where the target's vllm (or sglang, ...) is installed:
    # a non-interactive SSH session does not find it itself.
    default_bash_preamble: 'export PATH=/path/to/venv/bin:$PATH'
```

The commands below leave out `--target`, as this `default_target` allows.

`host` is an OpenSSH destination (an alias from `~/.ssh/config` or
`user@hostname`). Configure passwordless authentication and the host's known
key before applying: the transport uses `BatchMode=yes` and
`StrictHostKeyChecking=yes`. Ports, identities and jump hosts come from your SSH
config. See [SSHConfig](schema-reference.md#sshconfig) for every setting.

**What the target needs.** A POSIX shell: Linux, macOS, or Windows through WSL2 with
`sshd` running inside the WSL2 distribution. The OpenSSH server of native Windows, which
starts `cmd.exe` or PowerShell, is not supported yet. It also needs Python 3.9 or newer
for supervision, `uv`, and what the launcher needs: the engine and benchmark tools for
`host`, Docker with the NVIDIA Container Toolkit for `docker`. It does not need an srt-slurm checkout.
[`srtctl target probe`](cli.md#srtctl-target) reports most of this. Recipe setup
hooks and dependencies behave as they do for a local job of that launcher.

A non-interactive SSH session reads no login profile, and most `~/.bashrc` files
return early in one, so its `PATH` is often only `/usr/local/bin:/usr/bin:/bin`
(on macOS, `/usr/bin:/bin:/usr/sbin:/sbin`). Three things follow:

- `uv` is looked up on that `PATH`, then in the `bin/` of the srtctl that runs the job,
  in `~/.local/bin`, where its installer puts it, and in `/opt/homebrew/bin`. Set
  `ssh.uv` to a path when it is elsewhere. The executable found runs both `srtctl apply`
  and the job's orchestrator (as `SRTCTL_UV_BIN`), whatever its file name.
- `ssh.python: python3` (the default) runs `/opt/homebrew/bin/python3` if it is there,
  else `/usr/local/bin/python3`, else the `python3` on that `PATH`. On a Mac the last is
  Apple's `/usr/bin/python3`, which fails with "You have not agreed to the Xcode license
  agreements" or asks for the Command Line Tools until those are set up. Set `ssh.python`
  when the one found is missing or older than 3.9: any other value runs as written, with no
  lookup. `~` works in `ssh.uv` and `ssh.workdir`, but not in `ssh.python`: give that an
  absolute path.
- Under `launcher: host`, an engine installed in a virtualenv is not found (`vllm: not
  found`, exit 127) unless `default_bash_preamble` puts it on `PATH`, as above. The
  preamble runs before every process of the job, so the benchmark client finds it too.
  Check what the session sees with `ssh gpu-box 'echo $PATH'`.

**Which srtctl runs there.** With `ssh.bootstrap: auto` (the default), a target without a
checkout runs the srtctl you submit with, uncommitted changes included. The first submission
uploads its source (about 1.5 MB, compressed) to `~/.cache/srtctl/runtime/<hash>/`,
named by the hash of its files; later ones find it there and upload nothing. An upload that
was cut off is never used. `uv` then installs the dependencies into a virtualenv in that
directory, which takes the target's internet access or a configured package index.
The upload holds what git tracks of `src/srtctl` and `configs/`, plus new files there of the kinds
srtctl's source consists of (such as `.py` and `.sh`) that git does not ignore. Outside a git
checkout only those kinds are taken. A symbolic link among them is an error. Every
version of srtctl you submit with leaves such a directory, and nothing removes the old ones:
delete `~/.cache/srtctl/runtime` on the target when no job is running there.

The upload has no binaries of `make setup`: a recipe that runs etcd, NATS or the OTel
collector on the target (`frontend.type: dynamo`) is refused there with
`setup_incomplete` in the job's log, and Tachometer records nothing. For those, and to run
a fixed version, use a checkout:

```yaml
targets:
  gpu-box:
    ssh:
      host: gpu-box
      workdir: /home/user/srt-slurm   # a checkout, with `make setup` done
      bootstrap: checkout             # never upload; fail if workdir is not one
```

When `ssh.workdir` is a checkout with SSH job support, jobs run from it with either setting,
without fetching, resetting or copying source. When it is any other directory, it only holds
the job records.

```bash
srtctl dry-run -f examples/host/vllm-agg-1gpu.yaml
srtctl preflight -f examples/host/vllm-agg-1gpu.yaml
srtctl apply -f examples/host/vllm-agg-1gpu.yaml --json
```

The dry-run prints where the job would go and what would be sent, then the usual
dry-run of the recipe: resolved configuration, mounts, environment and job script.
It neither connects nor creates remote files. The script it shows is rendered with
this machine's source and output paths; the target renders its own. `preflight` checks
the recipe's paths on the target, uploading srtctl first if it has to; it starts no job.
`apply` validates the recipe and the launcher's limits (with `--serve-only` taken into
account) here before it connects, so a typo or an unsupported recipe fails with exit
code 1 and nothing is sent.

Apply transfers that one recipe and the settings of the target (the keys you wrote for it,
and in the rest of `srtslurm.yaml`) into a private remote submission directory. Recipe overrides, selectors, sweeps, tags,
`--serve-only` and `--no-preflight` are forwarded as arguments. Directory and stdin
submissions and `--mock` are not supported. Model resolution, source pinning,
preflight and setup checks take place remotely, so a laptop need not have the
remote model or binary paths. The `render` and `cache-inputs` subcommands always work
on this machine and are refused while an SSH target is selected; with one as
`default_target`, run them as `SRTCTL_TARGET=localhost srtctl render ...`, or with
`SRTCTL_TARGET=` (empty) for the Slurm cluster the rest of `srtslurm.yaml` describes.
Only the recipe, configuration and srtctl are transferred: models, mounts, setup
scripts and other referenced files must already exist on the target. All paths
except the local `-f` recipe refer to the remote machine; relative output paths
are relative to `ssh.workdir`, or `~/.local/share/srtctl` without one.

srtctl does not copy the local process environment or authentication secrets into
the request; your OpenSSH settings still apply. Configure authentication for
gated models or reporting on the target, and keep credentials
out of recipe and cluster YAML, which are saved with the job. The remote copy
of the cluster configuration omits `targets` and `default_target`, so the job is never
sent on to a further machine, and sets
`srtctl_root` to the srtctl that runs the job. That srtctl must load the
copy with the submitted `launcher`. If a checkout's version rejects a key, the job fails
with the reason in its log and never runs under another launcher.

Apply returns an `ssh-<id>` once the detached supervisor starts. This acknowledges
submission, not model readiness or benchmark success; remote preflight or startup
failures are recorded in status and logs. With `--json`, that is one `accepted`
[record](cli.md#machine-readable-output-json) with `ssh_job_id`, `ssh_host` and the
remote `output_dir` and `log_file`. An error during submission also names the ID: when
the connection drops or times out the job may have started, so check
`srtctl remote status <ssh-id>` before you retry. An error without an ID came before
that, and started nothing. Interactive mode (`srtctl` without
arguments) submits to the target as well, and nothing starts a job on the submitting
machine while an SSH target is selected. Jobs continue after the SSH connection
or local terminal closes. Manage them with the `--target` that apply prints, which
`default_target` stands in for:

```bash
srtctl remote list
srtctl remote status ssh-0123456789abcdef0123456789abcdef
srtctl remote logs ssh-0123456789abcdef0123456789abcdef --follow
srtctl remote stop ssh-0123456789abcdef0123456789abcdef
srtctl remote pull ssh-0123456789abcdef0123456789abcdef
```

List and status return JSON with the recipe name, state, exit code and remote
output/log paths. Logs reads the saved apply output; Ctrl+C stops following without
stopping the job. [Pull](cli.md#srtctl-remote) copies the job's files here.

Stop asks the remote supervisor for the graceful shutdown Ctrl+C gives a local job:
the orchestrator stops the engines and services, flushes telemetry and runs
`host_setup.teardown`. The supervisor repeats the signal every two seconds, since an
orchestrator that is still starting ignores it. A job that has not ended after
`ssh.stop_timeout_seconds` (default 900) is forced to: the supervisor terminates the
engines and services first, gives the orchestrator a last few seconds to finish, then
kills it. The job is then `failed` with an error that says so and lists any process
group it could not stop. Raise the timeout when a clean shutdown takes longer, for
example with large Nsight Systems reports. Under `launcher: docker` the supervisor
also removes any container of the job that is left once its processes have ended
(they carry the label `srtctl.ssh-job=<ssh-id>`). When that fails, however the job ended, it
is `failed` with the reason in `error`, since a container may still hold the GPUs; `exit_code` stays
that of the job.

A supervisor whose heartbeat is more than ten seconds old is reported as `unknown`,
never as stopped. Stop then still leaves its request, for a supervisor that was only
slow, but cannot confirm it. It never signals a PID from a stale status file, so
inspect the target for surviving processes.

Each submission starts at once: the points of one sweep run one after another, but
nothing queues separate submissions. Two jobs on the same target at the same time use
the same ports and, unless their recipes name different GPUs, the same GPUs. Check
`srtctl remote list` before you submit another.

A target whose `systemd-logind` sets `KillUserProcesses=yes` (the default is `no`)
kills the job when the submitting connection closes, and its heartbeat goes stale. Have
an administrator add the user to `KillExcludeUsers=` in `logind.conf`;
`loginctl enable-linger` alone does not protect a process an SSH session started. It
does help with `RemoveIPC=yes`, which deletes a user's shared memory, which engines use
between their processes, after the last session ends: run `loginctl enable-linger <user>`
on the target if engines fail after you disconnect.

Submission records and the aggregate log are under
`<ssh.workdir>/outputs/ssh/<ssh-id>/` (`~/.local/share/srtctl/outputs/ssh/<ssh-id>/`
without a `workdir`). By default the underlying jobs write their usual output directories under its `runs/` subdirectory; `--output` or
the cluster's `output_dir` overrides that destination on the remote machine. The target's `srtctl apply`
records where each run went, and `srtctl remote pull` copies those directories and no others.
The Slurm dashboard does not list these submissions, and the MCP job tools answer for
them with the `srtctl remote` command to run; use the `remote` commands. To call the
server from your laptop, use a reachable server address or an SSH port forward; remote benchmarks use the target's loopback
address.

A copyable cluster configuration is in
[`examples/host/srtslurm-ssh.yaml.example`](https://github.com/NVIDIA/srt-slurm/blob/main/examples/host/srtslurm-ssh.yaml.example).

### Targets

A target is a named place to run jobs, selected per command with `--target`. It holds the settings that differ from the rest of `srtslurm.yaml`, under the same names, so one recipe runs on any of them without an edit:

```yaml
default_target: spark            # what commands without --target use
targets:
  spark:
    description: Desktop with unified memory
    launcher: docker
    ssh:
      host: spark                # an alias in ~/.ssh/config
    gpus_per_node: 1
    default_gpu_type: gb10
    model_paths:
      qwen3-0.6b: /home/user/models/Qwen3-0.6B
    containers:
      vllm: vllm/vllm-openai:v0.11.0
  workstation:
    ssh:
      host: user@workstation     # launcher defaults to host with ssh
    default_bash_preamble: 'export PATH=$HOME/vllm/bin:$PATH'
    default_environment:
      HF_HOME: /data/hf
    model_paths:
      qwen3-0.6b: /data/models/Qwen3-0.6B
```

```bash
srtctl target list
srtctl target probe spark
srtctl dry-run -f recipe.yaml                      # on spark, the default_target
srtctl apply -f recipe.yaml --target workstation
srtctl remote logs ssh-<id> --follow --target workstation
```

`--target` takes, in this order:

| Value | Where the job runs |
| --- | --- |
| a name in `targets` | what that entry says: over SSH with `ssh`, otherwise from this machine with its launcher |
| `localhost` | this machine, never over SSH: `launcher: docker` or `host` when `srtslurm.yaml` sets one, else `host`. An entry named `localhost` may add settings, but no `ssh` and no `launcher: slurm`. |
| anything else | an SSH destination, as `ssh.host` would name it, with `launcher: host` and the default `ssh` settings |

A misspelled `--target` is taken for an SSH destination: `dry-run` shows the host, and `apply` fails because it cannot connect.

Without `--target`, the target is the one the environment variable `SRTCTL_TARGET` names, else `default_target`. Both must be `localhost` or a name in `targets`: a misspelled one is an error, and an SSH machine you use without naming it needs an entry. With an empty `SRTCTL_TARGET`, or without any of the three, the rest of `srtslurm.yaml` applies as written, and jobs start from this machine.

A target's keys replace the same keys of `srtslurm.yaml` as a whole: `default_mounts` in a target is all of its mounts, not an addition, and an explicit `null` clears a setting. Everything else in `srtslurm.yaml` still applies, so give a machine with other directories its own `model_paths` and `containers`. The fields are in [TargetConfig](schema-reference.md#targetconfig); all but `description` and `ssh` are the [cluster fields](#cluster-config-fields) of the same name.

Keep your own machines in `~/.config/srtctl/targets.yaml` (or the file `SRTCTL_TARGETS_CONFIG` names). It has the same `targets:` key and nothing else, and works from any directory, with or without an `srtslurm.yaml`. An entry in `srtslurm.yaml` replaces one of the same name there. Targets are not a place for tokens: their settings are saved with each job.

Every entry is a mapping. One without settings is `{}`; an empty value (`spark:` with nothing under it) is an error.

For a target without `ssh`, the job script exports `SRTCTL_TARGET` and the absolute path of the targets file as `SRTCTL_TARGETS_CONFIG`, so the orchestrator resolves the same settings; keep the entry in place while the job runs. A job submitted without a target exports an empty `SRTCTL_TARGET`. Either way, changing `default_target` does not affect a job that is already queued.

### Running without `srtslurm.yaml`

`srtslurm.yaml` is optional, but one that exists must load: srtctl refuses to run with a file that is not valid YAML or has an unknown key, instead of ignoring it and its `launcher`. Without the file, a recipe can be fully self-sustaining as long as it supplies everything the cluster yaml would otherwise provide:

- Set `slurm.account`, `slurm.partition`, and `slurm.time_limit` directly in the recipe (no `default_*` fallback).
- Use absolute paths for `model.path`, `model.container`, and any other container fields; alias resolution is a no-op without the yaml's `containers:` / `model_paths:` maps.
- List every cluster-side mount the job needs in `extra_mount` (e.g. the lustre share that holds your model weights and `.sqsh` files). `default_mounts` is the only `srtslurm.yaml` field with no recipe-level equivalent until you spell mounts out yourself.
- Set `resources.gpus_per_node` explicitly.
- Status reporting and S3 log upload are skipped (their config lives under `reporting:` in the cluster yaml).

Workers' nats and etcd come from the dynamo/sglang container, not the yaml, so disagg/agg topologies still work end-to-end. `srtctl_root` falls back to the package install path automatically.

This is useful for portable recipes that you want to share across clusters or hand to a teammate without dragging cluster config along.
