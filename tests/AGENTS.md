# Tests

`tests/README.md` describes the suites. Where to add a test:

- Visible config (mounts, env, srun options, services): `test_dry_run.py`.
- Generated `sbatch_script.sh`: `test_render.py`.
- Orchestrator behavior (launch order, readiness, failure, cleanup): the mock orchestrator, `srtctl.mock.run_mock_sweep`, as in `test_mock_sweep.py` and `test_pools.py`.
- A frontend: `test_<type>_frontend.py` with `start_process` as the seam.
- Design Rules: `test_design_rules.py`. Its baselines may only shrink; fix a violation instead of listing it.
  `gpu_type_names` reads data: it flags any string constant in `src/srtctl` equal to a GPU type in `configs/telemetry-defaults.yaml`, so adding a GPU type to that table can fail it over code the change never touched. That finding is real: replace the constant with a table lookup or a `ClusterConfig` field, never a baseline entry.

## Parallel execution and speed

`make test` and CI run `pytest -n auto` (`pytest-xdist`). Keep tests parallel-safe and fast:

- No fixed ports or shared writable paths outside `tmp_path`, and no assertions sensitive to `tmp_path` length (e.g., Rich console wrapping) or checkout root ordering.
- Avoid real `time.sleep()` waits where a fake clock, `threading.Event`, or `proc.wait(timeout=...)` exercises the same transition.
- Structural tests that scan `src/srtctl/` (`test_port_bases.py`, `test_design_rules.py`) parse each source file once per process and cache compact results rather than keeping ASTs in memory.

## Launch snapshots

`test_launch_snapshots.py` runs every single-job recipe under `examples/` through `run_mock_sweep` and compares each srun call (nodes, env, mounts, preamble, command) to `snapshots/launch/<dir>__<recipe>.txt`. `launch_snapshots.py` normalizes paths and random values so the files are stable. After an intended launch change, run `make snapshots` and commit the diff; reviewers read it as "what now runs on the cluster". A new example gets a snapshot the same way. A recipe that fails under the mock (`# exit_code:` other than 0) usually means a module imports a SLURM or network helper that `src/srtctl/mock.py` does not patch yet.

`test_launch_plan.py` does the same for the launch plan that `srtctl render` writes (`src/srtctl/launch_plan.py`, `docs/launch-plan.md`): each example's plan is compared to `snapshots/launch_plan/<dir>__<recipe>.yaml`, recorded from an empty stand-in srtctl source directory so locally installed binaries do not change it, with the version line written as `<version>`. `make snapshots` regenerates both sets. A plan that fails to generate (a key two processes share, a worker step the plan cannot place) fails the test; the rule tests in the same file build plans from hand-made `Recording`s.

`test_launch_default_snapshots.py` covers what the first set cannot show: `snapshots/launch/` renders with no `srtslurm.yaml`, so a default that needs one (the power telemetry default) never appears there. A few examples (`POWER_DEFAULT_EXAMPLES` in `launch_snapshots.py`) are rendered a second time with a cluster config and a stand-in srtctl checkout into `snapshots/launch-default/`; `make snapshots` regenerates them too. A change to what a default-filled recipe launches, or a new cluster-gated default, must show up in that directory's diff. These files sort mounts after paths are replaced by placeholders, so unlike `snapshots/launch/` (whose mount order follows the real paths, and so differs when `TMPDIR` sorts before the checkout) they are the same on every machine.

## Mocking SLURM

Unit tests patch the SLURM environment and `scontrol` directly:

```python
with patch.dict(os.environ, H100Rack.slurm_env()):
    with patch("subprocess.run", H100Rack.mock_scontrol()):
        ...
```

`test_e2e.py` defines the rack fixtures (`GB200NVLRack`, `H100Rack`).
