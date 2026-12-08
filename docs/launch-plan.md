# Launch Plan

`srtctl render --to <dir>` writes `launch_plan.yaml` beside `render.json`. It lists
every process the rendered job launches, with each one's node, GPUs, command,
environment, container paths and ports, so a tool that launches the same recipe its
own way can compare the two process by process. The job does not read it.

The plan records what one srtctl version launches for one recipe; it is not a
stable description of the recipe. `srtctl:` names the version that wrote it, and a
later version may launch the same recipe differently. The plan of every example
recipe is committed under
[`tests/snapshots/launch_plan/`](https://github.com/NVIDIA/srt-slurm/tree/main/tests/snapshots/launch_plan),
and CI fails when a change alters one without regenerating it (`make snapshots`), so a
launch change shows in review as a plan diff.

## How it is made

`render` runs the job's own orchestrator inside the render process, with srun and
every wait faked (`srtctl.mock`, the layer the launch snapshot tests use), on an
allocation of the planned size: `total_nodes` nodes (the value in `render.json`)
named `node0` to `node<N-1>` in allocation order. Each srun step it starts is
recorded. Nothing is submitted and no process starts: while it records, any call
to `srun`, `sbatch`, `salloc`, `scancel`, `scontrol` or `sattach` that the mock
does not replace is refused, and the plan fails instead of starting a real job
step. Recording changes process-wide state (working directory, environment,
signal handlers, logging) and restores it afterwards, so recordings in one
process run one at a time.

- `--serve-only` gives the plan of the serve-only job, which has no benchmark.
- Cluster defaults (`srtslurm.yaml`) apply as they do for the script. A model or
  container path that does not exist on the render host is written as given, as
  `srtctl dry-run` does.
- A heterogeneous job (`resources.het_jobs`) has no plan: its nodes are addressed
  per component, which schema 1 cannot express. `render` says so on stderr.
- If the plan cannot be made, `render` prints a warning on stderr and writes
  everything else; the script does not depend on the plan.
- `render` removes an older `launch_plan.yaml` from `--to <dir>` first, so the
  directory never holds the plan of a different job.

## Format

Part of the plan of `examples/sglang/dynamo-disagg.yaml` (one node: prefill on GPU 0,
decode on GPU 1), with some command items, variables and mounts left out. It was
rendered without `srtslurm.yaml`, so the `sglang` image and `qwen3-0.6b` model aliases
are not resolved:

```yaml
schema_version: 1
srtctl: 3.1.0 (20c8b474b8a8)
job:
  name: qwen3-0.6b-sglang-dynamo-disagg
  total_nodes: 1
processes:
  decode/0/0:
    command:
    - python3 -m dynamo.sglang
    - --context-length 4096
    - --disaggregation-mode decode
    - --host 0.0.0.0
    - --nccl-port 17501
    - --port 6132
    - --served-model-name Qwen/Qwen3-0.6B
    env:
      CUDA_VISIBLE_DEVICES: '1'
      DYN_SYSTEM_PORT: '7501'
      ETCD_ENDPOINTS: http://<ip:node0>:2379
      HEAD_NODE_IP: <ip:node0>
    gpus:
    - 1
    node: node0
    paths:
      container: null
      image: sglang
      mounts:
      - <logs>:/logs
      - <srtctl>/configs:/configs
      - <srtctl>/src/srtctl/runtime_scripts:/srtctl-runtime
      - qwen3-0.6b:/model
    ports:
      env:DYN_SYSTEM_PORT: 7501 (serves, sys)
      env:ETCD_ENDPOINTS: <ip:node0>:2379 -> etcd/0/0 flag:--listen-client-urls (etcd_client)
      flag:--nccl-port: 17501 (serves, nccl)
      flag:--port: 6132 (serves, http)
  etcd/0/0:
    command:
    - /configs/etcd
    - --advertise-client-urls http://<ip:node0>:2379
    - --data-dir /tmp/etcd
    - --listen-client-urls http://0.0.0.0:2379
    env: {}
    gpus: null
    node: node0
    paths:
      container: null
      image: sglang
      mounts:
      - <logs>:/logs
      - <srtctl>/configs:/configs
    ports:
      flag:--advertise-client-urls: <ip:node0>:2379 (etcd_client)
      flag:--listen-client-urls: 2379 (serves, etcd_client)
```

| Field | Content |
| --- | --- |
| `schema_version` | `1`. See [Versioning](#versioning). |
| `srtctl` | The version and commit of the srtctl that wrote the plan, as `srtctl --version` prints them |
| `job.name` | The recipe's `name` |
| `job.total_nodes` | The allocation size the plan was made for, the same as in `render.json` |
| `processes` | One entry per process, keyed as in [Keys](#keys), in natural order (`prefill/2/0` before `prefill/10/0`) |

The fields of each process, in this order:

| Field | Content |
| --- | --- |
| `command` | The command srun runs, written by the [command rule](#commands) |
| `env` | The variables the launch sets for this process, sorted by name: the srun `--export` variables, then the variables the launch's bash wrapper exports, minus the ones it unsets. Variables inherited from the job's environment are not listed. |
| `gpus` | The GPU indices the process gets on its node, sorted. A service attached to a worker lists that worker's GPUs. `null` for a process without GPUs. |
| `node` | `node<i>`, the i-th node of the allocation; `null` for a launch that names no node |
| `paths.image` | The container image as the job resolves it; `null` for a launch without a container |
| `paths.container` | The Pyxis `--container-name`: the `container-name` srun option, or the name `reuse_container` gives; else `null` |
| `paths.mounts` | Every `host:container` mount, sorted, with mount options removed; empty without an image |
| `ports` | Every port in the command's flags and in `env`, keyed by where it was found ([Ports](#ports)) |

## Keys

A key is `<component>/<worker>/<rank>`:

| Process | Key |
| --- | --- |
| Engine worker process | `<mode>/<worker index>/<rank>`: `prefill/3/0`, `decode/0/2`. The worker index counts the role's workers from 0. The rank is the worker's local node index: 0 on the worker's first node, 1 on its second. |
| Dynamo sidecar ([Native Sidecars](sidecars.md)) | `<mode>-sidecar/<worker index>/<rank>`, on each node where a sidecar starts. TRT-LLM starts one only on the worker's first node, unless multi-node attention DP with KV events starts one on every node. |
| Service with `placement.per: worker` ([Services](services.md)) | `<mode>-<service name>/<worker index>/<rank>` of the worker it is attached to: `agg-gms/0/0` |
| Other service instance | `<service name>/0/<instance>`, the instance's position in its placement: `train/0/1` |
| Anything else: frontend, router, benchmark, eval | From the srun step name. `<name>_<n>` gives `<name>/<n>/<rank>`, any other name `<name>/0/<rank>`, where the rank is the node's position in the launch's node list: `frontend/0/0`, `llm-d-epp/0/0` |

Component names come from srtctl's own role, step and service names; they are not a
closed list.

A worker is one of a role's `workers`: one copy of the model, on any number of nodes and
GPUs. A worker that fits on one node has only rank 0. A worker that spans several nodes
has one entry per node, and the entries can differ: for example, SGLang and vLLM get
`--node-rank <rank>`, vLLM runs its API server only on rank 0 (the other ranks are
`--headless`), and ports can differ per node. The rank is a position among the
worker's own nodes, not the node itself, which is in `node`: `decode/0/1` of a worker on
`node4` to `node7` runs on `node5`. It is not a GPU, TP, DP or MPI rank either. A TRT-LLM
worker runs one MPI task per GPU in a single srun step; the tasks on one node run the same
command, so that node has one entry that lists all its GPUs.

When one `<component>/<worker>/<rank>` slot holds several processes, each gets a fourth part:

- `dp<r>` when they run different DP ranks (vLLM `dp_launch_mode: per_gpu`, external DP
  load balancing): `agg/0/1/dp8`
- `e<k>` when they are different engines of one worker
  ([Shadow Engine Recovery](shadow-engine-recovery.md)): `agg/0/0/e0` is the active
  engine, `e1` and up the standbys
- `dp<r>-e<k>` when both differ

Keys are unique; srtctl writes no plan rather than one where two processes share a key.

## Commands

`command` is the argv, written so that the same arguments in a different order give the
same list:

1. A token `--flag=value` is split into `--flag` and `value` at its first `=`.
2. The tokens before the first token that starts with `--` are the head: the first item,
   its tokens joined by single spaces. The rule knows no program, so the head is simply
   what comes first: a wrapper and its arguments (`numactl -N 0`, `env A=B`), the
   program, positional arguments.
3. Each token that starts with `--` begins a group holding it and every following token
   up to the next token that starts with `--`. That includes a wrapper's own flags and a
   bare `--` separator, so a program after them lands in a group:
   `nsys_window.py worker -- python3 -m dynamo.vllm.sidecar --grpc-endpoint 127.0.0.1:19000`
   gives the head `nsys_window.py worker`, then `-- python3 -m dynamo.vllm.sidecar` and
   `--grpc-endpoint 127.0.0.1:19000`.
4. The groups are sorted by their first token. The sort is stable, so a repeated flag keeps
   its order. Each group is one item, its tokens joined by single spaces.

```text
argv:     python3 -m dynamo.sglang --port 6100 --host=0.0.0.0 --tp 1
command:  [python3 -m dynamo.sglang, --host 0.0.0.0, --port 6100, --tp 1]
```

Tokens are joined without quoting, so an item is for comparing, not for running. A short
flag (`-tp 1`) stays in the head or in the group before it, and an empty argument shows as
two adjacent spaces.

A worker launched with a Dynamo sidecar runs one `bash -lc <script>` that starts both
programs ([Native Sidecars](sidecars.md)). The plan writes it as two entries: the engine's
entry has the engine's argv in place of `bash -lc <script>`, the sidecar's entry the
sidecar's argv. Anything before or after it in the launch, such as a wrapper, stays in
both. The two programs run in one task, so the sidecar entry has the engine entry's node,
GPUs, environment and paths, although the sidecar itself uses no GPU. The script's order
(the sidecar starts once the engine's gRPC port is up) and its coupled exit (either
program exiting stops both) are not recorded.

## Ports

`ports` lists the ports in a process's `--flag` values and `env` values. The command head
is not read. The sources are:

- `flag:<flag>`: the values of every group of that flag, together
- `env:<NAME>`: one variable's value
- A value that starts with `{` or `[` and parses as JSON is read leaf by leaf; each leaf
  is its own source, named by its path: `flag:--kv-events-config.endpoint`, with list
  items by index (`.0`)

A source with several ports gets one key per port, numbered in the order written:
`env:SRT_PREFILL_ENDPOINTS[0]`, `env:SRT_PREFILL_ENDPOINTS[1]`.

A value holds a port by one of two rules:

1. **Port name.** When the source's name (the flag, the variable, or the innermost JSON
   key) has the word `port` in it and the whole value is an integer from 1 to 65535, the
   value is a port with no host. Words are split at characters other than letters and
   digits and at camelCase boundaries, and compared case-insensitively: `--nccl-port`,
   `DYN_SYSTEM_PORT` and `kvPort` are port names; `NCCL_GRAPH_MIXING_SUPPORT`,
   `--transport` and `ports` are not.
2. **Addresses.** Otherwise each `host:port` in the value is a port, also inside a URL,
   and so is a `:port` with no host. A port must be from 1 to 65535 and not followed by a
   letter, digit, `_` or `.`, so `:0.5` and `:8b` are not ports. A host has no `_`, so
   `max_split_size_mb:512` is not an address.

The exact rules, as srtctl applies them (`ADDRESS.finditer` over the value):

```python
import re

HOST = r"(?P<host>\d{1,3}(?:\.\d{1,3}){3}|\*|\[::\]|[A-Za-z0-9.-]*[A-Za-z][A-Za-z0-9.-]*)"
PORT = r"(?P<port>\d{1,5})(?![\w.])"
START = r"(?<![\w.:\[\]*-])"
ADDRESS = re.compile(rf"(?:(?<=://)|{START}){HOST}:{PORT}|{START}:(?P<bare>\d{{1,5}})(?![\w.])")


def names_port(name: str) -> bool:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return any(word.lower() == "port" for word in re.split(r"[^A-Za-z0-9]+", spaced))
```

Each port is written one of three ways:

- `<port> (serves, <kind>)` when it has no host, or the host `0.0.0.0`, `*` or `[::]`.
  "Serves" means written without a host, not proof that the process listens: a process
  that joins a rendezvous given only its port also "serves" it.
- `<port> (<kind>)` for a port without a host in the benchmark client. The client only
  connects: such a port belongs to a server whose host it is given separately
  (`SRT_FRONTEND_PORT`). The client serves no port, so no arrow points at it.
- `<host>:<port>`, then ` -> <key> <source>` when it points at a process, then
  ` (<kind>)`.

**Arrow.** The host names a node when it is `localhost` or `127.0.0.1` (the process's own
node), a node name, or a node address. The arrow is drawn when exactly one other process
on that node serves the port, and names that process's key and the source it serves the
port from (the first in natural order if there are several). There is no arrow for an
address outside the allocation, a port nobody serves, or a port several processes serve.
An engine and its sidecar share one environment, so a port in it is listed on both
entries and an address that points at it has no arrow: the plan cannot tell which of the
two programs reads the variable.

**Kind.** srtctl's name for the port, when it has exactly one:

1. A port the process was allocated: the `Process` field without `_port` (`http`, `sys`,
   `bootstrap`, `nccl`, `kv_events`, `nixl`, ...)
2. Else a port any worker process was allocated, when every process that was allocated
   that number got it as the same field
3. Else a fixed port in `src/srtctl/ports.py`: the `<NAME>_PORT` constant with that value,
   in lower case without `_PORT` (`etcd_client`, `nats`, `frontend_public`). A value two
   constants share has no kind: 29000 is both `SGLANG_ROUTER_METRICS_PORT` and
   `SMG_METRICS_PORT`.
4. Else no kind: `6100 (serves)`, or the bare port in the benchmark client

An arrow's kind is looked up for the process it points at.

## Tokens

Values that are only known inside the job are written as tokens, so the plan does not
depend on the machine, the allocation or the job id:

| Token | Stands for |
| --- | --- |
| `node<i>` | The i-th node of the allocation (`scontrol show hostnames` order) |
| `<ip:node<i>>` | That node's address |
| `<job_id>` | The SLURM job id |
| `<logs>` | The job's log directory on the host |
| `<srtctl>` | srtctl's source directory: `srtctl_root` from `srtslurm.yaml`, else the checkout srtctl runs from |
| `<srtctl>/src/srtctl` | The installed `srtctl` package |
| `<random>` | A value made anew for each launch: the MoE shared-memory name (`moe_shared_<random>`), and the nsys control-step id and stop marker of [Profiling](profiling.md) |

Every string is tokenized: command items, `env` values, image, container, mounts and the
hosts in `ports`. A path is replaced only as a whole name, never inside a longer one, and
the longest path first.

## Left out

The plan records what each listed process is started with: its node, GPUs, command,
environment, container paths and ports. Everything else is left out:

- Steps srun starts without a name: one-shot internal steps such as host setup, model
  staging, container preparation and post-processing.
- Telemetry: the steps the telemetry stage starts (GPU and power scrapers) and services
  that only observe the job (metrics exporters, the OTLP collector).
- Relaunches: a worker restarted by `roles.<role>.restart` is listed as first launched,
  and a step name launched twice is listed once.
- External services (`external: true`): srtctl starts no process for them.
- Preambles: the worker preamble (fingerprint script, Dynamo install, `setup_script`), the
  cluster's `default_bash_preamble` and a launch's own preamble run before the command in
  the same task, and are in neither `command` nor `env`.
- What a wrapper does: a wrapper in `command` (`trtllm-llmapi-launch`, `env A=B`,
  `numactl`, the nsys window script) is written as its tokens, like any other argument.
- srun options (`--ntasks`, `--cpu-bind`, `--mpi`, container flags), log paths, timing,
  readiness checks and launch order.
- Ports that are not in a flag or variable: ports in configuration files a process reads
  (nginx, the generated engine configs) and a program's default ports. NATS's command
  names no port, so `NATS_SERVER` has a kind but no arrow.

## Versioning

`schema_version` changes only for a change that breaks a reader: a field renamed or
removed, or a key or value format changed. A new field does not change it; a reader
ignores fields it does not know.

The contents follow the launch: when srtctl changes what it launches, the plan changes
with it. What CI checks is that every single-job example recipe that is not
heterogeneous produces a plan with unique keys, and that the plan matches the committed
one. Keys for features no example uses follow the rules above but are not checked.
