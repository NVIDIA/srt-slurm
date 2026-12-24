# CLI and orchestrator

`cli/do_sweep.py` is the `SweepOrchestrator` that runs inside the job; its stages are mixins under `cli/mixins/` (services, workers, frontend, benchmark, telemetry, postprocess). Stages hold no frontend- or backend-name branches: they ask `Frontend` or `Backend` (Design Rules in the root `CLAUDE.md`, enforced by `tests/test_design_rules.py`). `cli/submit.py` owns `srtctl apply` / `dry-run`; any config that reaches srun must show up in `show_config_details()`.

Every launch goes through `srtctl.core.slurm.start_srun_process` with a `step_name`. A module that imports it (or `get_hostname_ip`, `wait_for_health`, `wait_for_http_endpoints`) by name must also be patched in `src/srtctl/mock.py`, or the mock orchestrator and the launch snapshots will try to reach a real cluster.

## Targets and SSH jobs

`core/targets.py` resolves `--target`, `SRTCTL_TARGET`, `default_target` and `targets:` into the cluster settings, inside `read_cluster_config` and `load_cluster_config`; every other consumer reads those settings. Only what depends on the machine itself asks `selected_target()` for its name and `ssh`. Every `TargetConfig` field except `description` and `ssh` has the name and type of the `ClusterConfig` field it replaces. A new subcommand that can run on a target takes `remote.add_target_argument` and runs under `select_target`.

With `ssh` on the selected target the whole job runs on that machine: `cli/remote.py` is the client, and `runtime_scripts/ssh_job.py` is sent to the target, where only the standard library (Python 3.9) is available. Every command that starts a job goes through `submit_over_ssh` in `cli/submit.py`, which validates the recipe here before it connects; `submit_with_orchestrator` refuses to start anything on this machine while an SSH target is selected. Send the target only the cluster keys the user wrote (`read_cluster_config`), never the schema's dump: an older srtctl there rejects keys it does not know. Whether a launcher can be sent there is `supports_ssh` on its class. Names inside an archive from a target are untrusted input (`cli/remote_pull.py`), and so is the job's log: what `remote pull` reads outside the job's directory comes only from the runs that apply recorded (`ssh_job.record_run`). A new kind of source file in the package or `configs/` needs an entry in `_SOURCE_KINDS` (`cli/remote_runtime.py`).

## Host Setup

`host_setup` runs commands on each node's **bare host, outside the container**, before any
worker starts — the counterpart to `setup_script`, which runs *inside* the container. Use it
for node state a container cannot reach (GPU clocks, kernel modules).

```yaml
host_setup:
  commands: ["sudo -n nvidia-smi -lmc <min>,<max>"]
  teardown: ["sudo -n nvidia-smi -rmc"]   # runs on the cleanup path, success or failure
  nodes: all                              # all | workers
```

Implemented in `SweepOrchestrator._run_host_setup()` / `._run_host_teardown()` as one
container-less `start_srun_process(container_image=None, ...)` per node. Cluster-wide default
lives in `srtslurm.yaml` as `default_host_setup` (whole-block replace, like
`default_health_check`). Commands run as the submitting user, so privileged ones need
passwordless sudo. Always pair a `commands` entry that sets persistent state with a
`teardown` — otherwise it leaks to the next job on that node.
