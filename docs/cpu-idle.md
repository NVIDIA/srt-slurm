# CPU Idle States

Deep CPU idle states can add hundreds of microseconds to the moment a serving process notices that
the GPU finished a step. This page shows how to check a node's idle states and how to keep the CPUs
out of the deep ones for a run, with root (`host_setup`) or without it (the `cpu-keepawake` service).

## Table of Contents

- [Why It Matters](#why-it-matters)
- [Checking a Node](#checking-a-node)
- [With Root: Disable the Deep States](#with-root-disable-the-deep-states)
- [Without Root: the Keep-Awake Service](#without-root-the-keep-awake-service)
- [Limitations](#limitations)

---

## Why It Matters

An engine's host thread that waits for GPU work (a blocking-sync CUDA event, a socket read, a futex)
does not poll: the GPU raises an interrupt, and the kernel wakes the threads between that interrupt
and the waiter. Each hop lands on a CPU that was idle. While a CPU is idle, the kernel's cpuidle
governor puts it in one of the states listed under `/sys/devices/system/cpu/cpu<N>/cpuidle/`; each
state declares an exit latency (`latency`, in microseconds) and the shortest idle period worth
entering it for (`residency`). A power-gated state can declare an exit latency of several hundred
microseconds. A step whose wake-up chain crosses such a CPU finishes that much later, and with data
or expert parallelism every rank waits for the latest one at the next collective.

The cost shows up as rare, late wake-ups rather than a shift of the mean, so it is easy to miss in
averages: look at the tail of the gap between a GPU kernel's end and the host's next action, or at
per-step host timings.

## Checking a Node

The idle states and their declared costs, on one CPU (they are normally the same on all):

```bash
grep . /sys/devices/system/cpu/cpu0/cpuidle/state*/{name,latency,residency,disable}
cat /sys/devices/system/cpu/cpuidle/current_governor_ro
```

How often each state is entered, summed over all CPUs (run it twice, a few seconds apart, under
load; the counters are cumulative since boot):

```bash
for s in /sys/devices/system/cpu/cpu0/cpuidle/state*; do
  n=$(basename "$s")
  echo "$n $(cat "$s/name") $(cat /sys/devices/system/cpu/cpu*/cpuidle/"$n"/usage | awk '{s += $1} END {print s}')"
done
```

A state with a large `latency` and a growing `usage` count during a run is the one to keep the CPUs
out of. The [keep-awake service](#without-root-the-keep-awake-service) logs the same counts as
entries per second, every `--report-s` seconds.

## With Root: Disable the Deep States

With passwordless sudo on the nodes, disable the deep states for the job in
[`host_setup`](runtime-env.md#host_setup) and enable them again in its teardown, which runs on
success, failure and cancellation. `cpupower idle-set -D <us>` disables every state whose exit
latency is `<us>` or more, and `-E` enables them all:

<!-- docs-yaml: skip -->
```yaml
host_setup:
  nodes: workers
  commands:
    - "sudo -n cpupower idle-set -D 50"
  teardown:
    - "sudo -n cpupower idle-set -E"
```

Without `cpupower`, write `1` to `/sys/devices/system/cpu/cpu*/cpuidle/state<N>/disable` for the
deep state's index (and `0` in the teardown). The state indexes differ between platforms: read the
names and latencies first. Set it cluster-wide with `default_host_setup` in `srtslurm.yaml` when the
cluster's machines need it for every job.

## Without Root: the Keep-Awake Service

`configs/cpu-keepawake.py` keeps the CPUs out of the deep states with no privilege. It forks one
process per CPU, pinned to that CPU at the `SCHED_IDLE` policy, which sleeps and wakes every
`--period-ms` milliseconds (default 4). The `menu` and `teo` governors do not pick a state whose
target residency is longer than the time to the next timer on that CPU (the *sleep length*): `menu`
takes it as the upper bound of its predicted idle duration and skips states whose target residency
exceeds the prediction, and `teo` starts from the deepest state whose target residency fits in it
(the [kernel's cpuidle guide](https://www.kernel.org/doc/html/v6.12/admin-guide/pm/cpuidle.html#the-menu-governor),
[`menu.c`](https://github.com/torvalds/linux/blob/v6.12/drivers/cpuidle/governors/menu.c#L273-L294),
[`teo.c`](https://github.com/torvalds/linux/blob/v6.12/drivers/cpuidle/governors/teo.c#L453-L462),
Linux v6.12). So a CPU with a timer at most 4 ms away no longer enters a state whose residency is
longer than that. Check the result in the service's log, which reports how often each state is
still entered. A `SCHED_IDLE` task yields to every normal task, and one wake-up costs a few
microseconds of CPU time.

Run it as a `generic` [service](services.md) on every compute node, started before the workers:

```yaml
services:
  - name: cpu-keepawake
    command: ["python3", "/configs/cpu-keepawake.py"]
    placement:
      node: compute               # every engine worker node
    start: before_workers
    srun_options:
      whole: ""                   # srun --whole: the step gets every CPU of the node's allocation
    readiness:
      log:
        pattern: 'waking \d+ CPUs'
      timeout_seconds: 300         # includes the container start
    inherit_discovery_env: false
```

[examples/features/cpu-keepawake.yaml](https://github.com/NVIDIA/srt-slurm/blob/main/examples/features/cpu-keepawake.yaml)
is a complete recipe. Each node's log, `service_cpu-keepawake_<node>.out` (or
`service_cpu-keepawake.out` on a single node), starts with the idle states it found and then reports
the entries per second of each state over the CPUs it covers. Its lines have this shape, with the
platform's state names and numbers in place of the placeholders; once the service runs, the rate of
a deep state whose residency is longer than `--period-ms` drops to about zero:

```text
HH:MM:SS cpu-keepawake: idle states of CPU 0: <shallow> (exit <us> us, residency <us> us), <deep> (exit <us> us, residency <us> us)
HH:MM:SS cpu-keepawake: waking <N> CPUs every 4 ms at SCHED_IDLE
HH:MM:SS cpu-keepawake: idle-state entries over <N> CPUs: <shallow> <rate>/s, <deep> 0/s
```

The service runs until the job stops it. Its options:

| Option | Default | Meaning |
|---|---|---|
| `--period-ms` | `4` | Wake-up period on each CPU. Keep it below the target residency of the states to avoid. |
| `--cpus` | every CPU the process may use | CPU list (`0-3,8`) to cover. |
| `--exclude-cpus` | none | CPU list to leave alone, for example CPUs a busy-polling thread owns. |
| `--report-s` | `60` | Seconds between idle-state reports; `0` turns them off. |

The script covers only the CPUs in its own affinity mask. On a cluster that confines each job step
to the CPUs it asked for (`TaskPlugin=task/cgroup` with `ConstrainCores=yes`), a service step gets
only the CPUs it requests, one task's worth by default, so the example passes `--whole`. Without
`--cpus`, when the script covers fewer CPUs than are online it logs a `WARNING` with the counts; with
`--cpus`, it warns only about listed CPUs outside its affinity mask.

On a node that exposes no cpuidle states (some virtual machines and containers), it logs that, starts
no wakers and waits to be stopped; its `waking 0 CPUs` line still satisfies the readiness pattern.

## Limitations

- Only states whose target residency is longer than `--period-ms` are avoided; shallower states are
  still entered.
- It relies on the governor honoring the next timer (`menu` and `teo` do). The other two governors
  do not: `ladder` moves a CPU to a deeper state after idle periods longer than the current state's
  exit latency, without looking at timers
  ([`ladder.c`](https://github.com/torvalds/linux/blob/v6.12/drivers/cpuidle/governors/ladder.c#L87-L99),
  threshold set at [line 155](https://github.com/torvalds/linux/blob/v6.12/drivers/cpuidle/governors/ladder.c#L155)),
  and `haltpoll`, used in KVM guests, only chooses between polling and halting
  ([`haltpoll.c`](https://github.com/torvalds/linux/blob/v6.12/drivers/cpuidle/governors/haltpoll.c#L49-L77)).
  Under them the service has no effect. Check `current_governor_ro` and the state counts in its log
  rather than assuming it worked.
- The CPUs stay in shallow idle states for the whole run, which draws more power than deep idle. The
  script does not measure it. Where the CPU and the GPU share one power budget, that power can come
  out of the GPU's headroom: compare GPU clocks and power with and without the service.
- A node shared with other jobs is covered only on the CPUs of this job's allocation.
- It needs `python3` in the job container and does not need `/sys` to be writable.
