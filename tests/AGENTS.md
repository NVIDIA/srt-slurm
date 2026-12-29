# Tests

`tests/README.md` describes the suites. Where to add a test:

- Visible config (mounts, env, srun options, services): `test_dry_run.py`.
- Generated `sbatch_script.sh`: `test_render.py`.
- Orchestrator behavior (launch order, readiness, failure, cleanup): the mock orchestrator, `srtctl.mock.run_mock_sweep`, as in `test_mock_sweep.py` and `test_pools.py`.
- A frontend: `test_<type>_frontend.py` with `start_process` as the seam.
- Design Rules: `test_design_rules.py`. Its baselines may only shrink; fix a violation instead of listing it.

## Parallel execution and speed

`make test` and CI run `pytest -n auto` (`pytest-xdist`). Keep tests parallel-safe and fast:

- No fixed ports or shared writable paths outside `tmp_path`, and no assertions sensitive to `tmp_path` length (e.g., Rich console wrapping) or checkout root ordering.
- Avoid real `time.sleep()` waits where a fake clock, `threading.Event`, or `proc.wait(timeout=...)` exercises the same transition.
- Structural tests that scan `src/srtctl/` (`test_port_bases.py`, `test_design_rules.py`) parse each source file once per process and cache compact results rather than keeping ASTs in memory.

## Launch snapshots

`test_launch_snapshots.py` runs every single-job recipe under `examples/` through `run_mock_sweep` and compares each srun call (nodes, env, mounts, preamble, command) to `snapshots/launch/<dir>__<recipe>.txt`. `launch_snapshots.py` normalizes paths and random values so the files are stable. After an intended launch change, run `make snapshots` and commit the diff; reviewers read it as "what now runs on the cluster". A new example gets a snapshot the same way. A recipe that fails under the mock (`# exit_code:` other than 0) usually means a module imports a SLURM or network helper that `src/srtctl/mock.py` does not patch yet.

`test_launch_plan.py` does the same for the launch plan that `srtctl render` writes (`src/srtctl/launch_plan.py`, `docs/launch-plan.md`): each example's plan is compared to `snapshots/launch_plan/<dir>__<recipe>.yaml`, recorded from an empty stand-in srtctl source directory so locally installed binaries do not change it, with the version line written as `<version>`. `make snapshots` regenerates both sets. A plan that fails to generate (a key two processes share, a worker step the plan cannot place) fails the test; the rule tests in the same file build plans from hand-made `Recording`s.

## Mocking SLURM

Unit tests patch the SLURM environment and `scontrol` directly:

```python
with patch.dict(os.environ, H100Rack.slurm_env()):
    with patch("subprocess.run", H100Rack.mock_scontrol()):
        ...
```

`test_e2e.py` defines the rack fixtures (`GB200NVLRack`, `H100Rack`).
