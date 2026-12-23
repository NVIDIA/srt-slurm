# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The power telemetry default is decided once, at submit, and the job runs that decision.

``srtctl apply`` / ``render`` decide (``prepare_power_default``) and write the decided
``telemetry`` block into the runtime config the job runs (``config_resolved.yaml``, or
``config_<variant>.yaml``) plus the record in ``<job_id>.json``. These tests submit, then
load the runtime config the way ``do_sweep`` does on a host that would decide differently,
and check the job keeps the submit decision.
"""

import itertools
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from rich.console import Console

from srtctl.cli import submit
from srtctl.core.config import load_config
from srtctl.core.lockfile import build_lock_section, generate_reproduction_report, write_lockfile
from srtctl.core.power.contract import Reason
from srtctl.core.power_default import RUNTIME_CONFIG_HEADER, PowerDefaultDecision
from srtctl.core.processes import ProcessRegistry
from srtctl.core.schema import TelemetryExporterConfig
from srtctl.core.telemetry_defaults import TABLE_RELATIVE_PATH

REPO_TABLE = Path(__file__).resolve().parents[1] / TABLE_RELATIVE_PATH
SUBMIT_GPU_IMAGE = "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.0-4.8.3-distroless"
JOB_IDS = itertools.count(4000)


def _checkout(root: Path, *, cpu_power_exporter: bool) -> Path:
    """A srtctl checkout after make setup, with or without the optional CPU power exporter."""
    (root / "configs").mkdir(parents=True)
    shutil.copyfile(REPO_TABLE, root / TABLE_RELATIVE_PATH)
    (root / "bin").mkdir()
    for name in ("configs/nats-server", "configs/etcd", "bin/uv", "bin/tachometer-scraper"):
        (root / name).touch()
    if cpu_power_exporter:
        exporter = root / "bin" / "cpu-power-exporter"
        exporter.write_text("#!/bin/sh\n")  # not an ELF, so no architecture is claimed
        exporter.chmod(0o755)
    return root


class Host:
    """The machine srtctl runs on: its srtslurm.yaml (or none) and its srtctl checkout."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.tmp_path = tmp_path
        self.monkeypatch = monkeypatch
        self.with_binary = _checkout(tmp_path / "checkout", cpu_power_exporter=True)
        self.without_binary = _checkout(tmp_path / "bare", cpu_power_exporter=False)
        self.cwd = tmp_path / "cwd"
        self.cwd.mkdir()
        monkeypatch.chdir(self.cwd)

    def configure(self, cluster: dict | None, *, binary: bool = True) -> None:
        """Write srtslurm.yaml (None: no srtslurm.yaml at all)."""
        if cluster is None:
            self.monkeypatch.delenv("SRTSLURM_CONFIG", raising=False)
            return
        root = self.with_binary if binary else self.without_binary
        path = self.tmp_path / "srtslurm.yaml"
        path.write_text(yaml.safe_dump({"srtctl_root": str(root), **cluster}))
        self.monkeypatch.setenv("SRTSLURM_CONFIG", str(path))

    def hostile(self) -> None:
        """A host that would decide otherwise: its own table for every GPU type, no binary, another GPU exporter."""
        table = self.tmp_path / "hostile-table.yaml"
        table.write_text(
            "- name: hostile\n"
            "  gpu_types: [gb300, mi355x]\n"
            "  telemetry:\n"
            "    startup_timeout_seconds: 999\n"
            "    cpu_power_exporter: {port: 9500}\n"
        )
        self.configure(
            {
                "default_telemetry": str(table),
                "default_gpu_type": "gb300",
                "default_gpu_exporter": {"container_image": "nvcr.io#other/dcgm-exporter:9", "port": 9401},
            },
            binary=False,
        )


@pytest.fixture
def host(tmp_path, monkeypatch) -> Host:
    return Host(tmp_path, monkeypatch)


def _recipe(gpu_type="gb300", telemetry=None, benchmark=None, **extra) -> dict:
    recipe = {
        "schema": 2,
        "name": "power",
        "model": {"path": "/model", "container": "/image", "precision": "bf16"},
        "resources": {"gpu_type": gpu_type, "gpus_per_node": 8},
        "roles": {"agg": {"nodes": 1}},
        "benchmark": benchmark or {"type": "sa-bench", "isl": 1024, "osl": 1024, "concurrencies": [8]},
        **extra,
    }
    if telemetry is not None:
        recipe["telemetry"] = telemetry
    return recipe


def _apply(fn, *args, **kwargs) -> list[dict]:
    """Run a submit function with sbatch faked; returns the submission records."""
    real_run = subprocess.run

    def fake_run(cmd, *run_args, **run_kwargs):
        if isinstance(cmd, list) and cmd and str(cmd[0]).endswith("sbatch"):
            return subprocess.CompletedProcess(cmd, 0, stdout=f"Submitted batch job {next(JOB_IDS)}\n", stderr="")
        return real_run(cmd, *run_args, **run_kwargs)

    records: list[dict] = []
    with (
        patch("subprocess.run", side_effect=fake_run),
        patch.object(submit, "validate_setup"),
        patch.object(submit, "create_job_record"),
        patch.object(submit, "_record_submission", side_effect=records.append),
    ):
        fn(*args, enforce_preflight=False, **kwargs)
    return records


def _legs(config) -> tuple[bool, bool, bool]:
    telemetry = config.telemetry
    return (
        telemetry.enabled,
        telemetry.enabled and telemetry.dcgm_exporter is not None,
        telemetry.enabled and telemetry.cpu_power_exporter is not None,
    )


# (cluster, checkout has the binary, recipe overrides, expected (applied, gpu, cpu), reason fragment)
SCENARIOS = {
    "applied": ({}, True, {}, (True, True, True), None),
    "gpu-dropped": (
        {},
        True,
        {"benchmark": {"type": "sglang-bench"}},
        (True, False, True),
        "GPU power skipped: telemetry requires benchmark.type",
    ),
    "cpu-dropped": ({}, False, {}, (True, True, False), "CPU power skipped: bin/cpu-power-exporter"),
    "whole-run-off": (
        {},
        True,
        {"observability": {"tachometer": {"storage_subdir": "power"}}},
        (True, False, False),
        "skipped: observability.tachometer.storage_subdir",
    ),
    "no-row": ({}, True, {"resources": {"gpu_type": "mi355x"}}, (False, False, False), "is in no row of"),
    "off": ({"default_telemetry": False}, True, {}, (False, False, False), "default_telemetry: off"),
    "no-srtslurm-yaml": (None, True, {}, (False, False, False), "no srtslurm.yaml"),
}


def _configure_scenario(host: Host, name: str) -> tuple[dict, tuple[bool, bool, bool], str | None]:
    cluster, binary, overrides, expected, reason = SCENARIOS[name]
    if cluster is not None:
        cluster = {"default_gpu_exporter": {"container_image": SUBMIT_GPU_IMAGE, "port": 9401}, **cluster}
    host.configure(cluster, binary=binary)
    recipe = _recipe()
    for key, value in overrides.items():
        recipe[key] = {**recipe.get(key, {}), **value} if key == "resources" else value
    return recipe, expected, reason


def _assert_job_keeps_the_decision(
    runtime_config: Path, record: dict, host: Host, expected: tuple[bool, bool, bool], reason: str | None
):
    applied, gpu, cpu = expected
    assert record["power_default"]["applied"] == applied
    assert (record["power_default"]["gpu"], record["power_default"]["cpu"]) == (gpu, cpu)
    if reason is not None:
        assert any(reason in line for line in record["power_default"]["reasons"]), record

    text = runtime_config.read_text()
    assert text.startswith(RUNTIME_CONFIG_HEADER)
    block = yaml.safe_load(text)["telemetry"]
    if applied:
        assert block["origin"] == "default"
        # A dropped leg is an explicit null, so the job's loader cannot add the cluster exporter back.
        assert {"dcgm_exporter", "cpu_power_exporter", "nvswitch_exporter"} <= set(block)
        for key in ("dcgm_exporter", "cpu_power_exporter", "nvswitch_exporter"):
            if block[key] is None:
                assert f"\n  {key}: null\n" in text, text  # spelled out, not an empty `key:`
            else:
                # Only the exporter's set fields: no blank `command:` / `binary:` lines.
                assert None not in block[key].values(), block[key]
    else:
        assert block == {"enabled": False}

    host.hostile()
    job_config = load_config(runtime_config)  # what do_sweep runs, on a host that would decide otherwise
    assert _legs(job_config) == (gpu or cpu, gpu, cpu)
    if applied:
        # The row's values are written out: the job never reads a table (the hostile one says 999).
        assert block["startup_timeout_seconds"] == 180
        assert job_config.telemetry.from_default
        assert job_config.telemetry.startup_timeout_seconds == 180.0
    else:
        assert job_config.telemetry.origin is None
    if gpu:
        assert job_config.telemetry.dcgm_exporter.container_image == SUBMIT_GPU_IMAGE


@pytest.mark.parametrize("scenario", list(SCENARIOS))
class TestTheJobRunsTheSubmitDecision:
    def test_plain_submit(self, scenario, host, tmp_path):
        recipe, expected, reason = _configure_scenario(host, scenario)
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(recipe))

        (record,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "out")

        job_dir = Path(record["output_dir"])
        runtime = Path(record["runtime_config_path"])
        assert runtime == job_dir / "config_resolved.yaml"
        # config.yaml stays the recipe; the job runs the runtime config.
        assert yaml.safe_load((job_dir / "config.yaml").read_text()) == recipe
        assert 'do_sweep "${OUTPUT_DIR}/config_resolved.yaml"' in (job_dir / "sbatch_script.sh").read_text()
        metadata = json.loads((job_dir / f"{record['slurm_job_id']}.json").read_text())
        _assert_job_keeps_the_decision(runtime, metadata, host, expected, reason)

    def test_override_variant(self, scenario, host, tmp_path):
        recipe, expected, reason = _configure_scenario(host, scenario)
        base = {key: value for key, value in recipe.items() if key != "schema"}
        path = tmp_path / "override.yaml"
        base_text = yaml.safe_dump({"base": base}).replace("base:\n", "base:\n  # the base recipe\n", 1)
        path.write_text(f"schema: 2\n{base_text}override_small:\n  name: power-small\n")

        (record,) = _apply(submit.submit_override, path, selector="override_small", output_dir=tmp_path / "out")

        job_dir = Path(record["output_dir"])
        runtime = Path(record["runtime_config_path"])
        assert runtime == job_dir / "config_small.yaml"
        assert "# the base recipe" in runtime.read_text()  # comment-preserving splice
        metadata = json.loads((job_dir / f"{record['slurm_job_id']}.json").read_text())
        _assert_job_keeps_the_decision(runtime, metadata, host, expected, reason)

    def test_sweep_point(self, scenario, host, tmp_path):
        recipe, expected, reason = _configure_scenario(host, scenario)
        recipe["benchmark"] = {**recipe["benchmark"], "concurrencies": "{conc}"}
        path = tmp_path / "sweep.yaml"
        path.write_text(yaml.safe_dump({**recipe, "sweep": {"conc": [4, 8]}}))

        records = _apply(submit.submit_sweep, path, output_dir=tmp_path / "out")

        assert len(records) == 2
        for record in records:
            job_dir = Path(record["output_dir"])
            runtime = Path(record["runtime_config_path"])
            # The temp file the point was submitted from is gone; the job dir holds what runs.
            assert runtime == job_dir / "config_resolved.yaml"
            metadata = json.loads((job_dir / f"{record['slurm_job_id']}.json").read_text())
            _assert_job_keeps_the_decision(runtime, metadata, host, expected, reason)

    def test_render(self, scenario, host, tmp_path):
        recipe, expected, reason = _configure_scenario(host, scenario)
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(recipe))
        render_dir = tmp_path / "rendered"
        render_dir.mkdir()
        # Left by an earlier render of this directory; the job would copy them in.
        (render_dir / "config_resolved.yaml").write_text("stale: true\n")
        (render_dir / "config_old.yaml").write_text("stale: true\n")

        _apply(submit.submit_single, config_path=path, render_dir=render_dir)

        assert not (render_dir / "config_old.yaml").exists()
        placement = json.loads((render_dir / "render.json").read_text())
        _assert_job_keeps_the_decision(render_dir / "config_resolved.yaml", placement, host, expected, reason)


class TestRecipeOwnChoice:
    def test_a_recipe_that_chose_runs_as_written(self, host, tmp_path):
        host.configure({})
        recipe = _recipe(telemetry={"enabled": False})
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(recipe))

        (record,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "out")

        job_dir = Path(record["output_dir"])
        assert Path(record["runtime_config_path"]) == job_dir / "config.yaml"
        assert not (job_dir / "config_resolved.yaml").exists()
        metadata = json.loads((job_dir / f"{record['slurm_job_id']}.json").read_text())
        assert metadata["power_default"] == {
            "applied": False,
            "gpu": False,
            "cpu": False,
            "nvswitch": False,
            "reasons": ["recipe telemetry sets enabled: false"],
        }


class TestPreflightOff:
    def test_a_missing_local_image_is_kept_for_the_compute_node(self, host, tmp_path):
        host.configure({"default_gpu_exporter": {"container_image": "/missing/dcgm.sqsh", "port": 9401}})
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(_recipe()))

        (on,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "on")
        (off,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "off", preflight_on=False)

        assert load_config(on["runtime_config_path"]).telemetry.dcgm_exporter is None
        job_config = load_config(off["runtime_config_path"])
        assert job_config.telemetry.dcgm_exporter.container_image == "/missing/dcgm.sqsh"

    def test_the_telemetry_stage_skips_a_missing_image_without_waiting(self, tmp_path):
        from tests.test_telemetry import _dcgm_power, _make_config, _power_harness, _sa_bench, _worker

        harness = _power_harness(tmp_path, [_worker("node-a", range(4))])
        harness.config = _make_config(
            telemetry=_dcgm_power(
                required=False,
                startup_timeout_seconds=600.0,
                dcgm_exporter=TelemetryExporterConfig(container_image=str(tmp_path / "missing.sqsh"), port=9401),
            ),
            benchmark=_sa_bench(),
        )
        with (
            patch("srtctl.cli.mixins.telemetry_stage.start_srun_process") as srun,
            patch("srtctl.core.power.session.PowerTelemetrySession.start_and_wait_for_readiness") as wait,
        ):
            session = harness.start_power_telemetry(ProcessRegistry(job_id="12345"))

        srun.assert_not_called()
        wait.assert_not_called()
        assert harness.power_telemetry_blocks_benchmark() is False
        outcome = session.stop_and_finalize()
        assert Reason.EXPORTER_IMAGE_MISSING in outcome.reason_codes
        manifest = json.loads((tmp_path / "power" / "manifest.json").read_text())
        assert Reason.EXPORTER_IMAGE_MISSING in manifest["reason_codes"]


class TestDryRun:
    def test_a_dropped_gpu_leg_is_shown_and_not_shared_with_the_tachometer(self, host, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr(submit, "console", Console(width=200))
        host.configure({})
        recipe = _recipe(benchmark={"type": "sglang-bench"}, observability={"tachometer": {"enabled": True}})
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(recipe))

        submit.submit_single(config_path=path, dry_run=True, enforce_preflight=False)

        output = " ".join(capsys.readouterr().out.split())
        assert "shared with power telemetry" not in output
        assert "power_default" in output and "GPU power off, CPU power on, NVSwitch power off" in output
        assert "GPU power skipped" in output

    @pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "apply"])
    def test_deciding_does_not_repeat_the_load_warnings(self, dry_run, host, tmp_path, caplog):
        # Both legs dropped: the GPU leg by the benchmark, the CPU leg by the missing binary.
        host.configure({}, binary=False)
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(_recipe(benchmark={"type": "sglang-bench"})))

        with caplog.at_level("WARNING", logger="srtctl.core.schema"):
            if dry_run:
                submit.submit_single(config_path=path, dry_run=True, enforce_preflight=False)
            else:
                (record,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "out")
                metadata = json.loads((Path(record["output_dir"]) / f"{record['slurm_job_id']}.json").read_text())
                assert (metadata["power_default"]["gpu"], metadata["power_default"]["cpu"]) == (False, False)

        sidecar = [r for r in caplog.records if "Sidecar mode is recommended" in r.getMessage()]
        assert len(sidecar) == 1

    def test_a_sweep_dry_run_decides_every_point(self, host, tmp_path, capsys):
        host.configure({}, binary=False)
        recipe = _recipe()
        recipe["benchmark"] = {**recipe["benchmark"], "concurrencies": "{conc}"}
        path = tmp_path / "sweep.yaml"
        path.write_text(yaml.safe_dump({**recipe, "sweep": {"conc": [4, 8]}}))

        submit.submit_sweep(path, dry_run=True)

        output = " ".join(capsys.readouterr().out.split())
        assert output.count("power default applied (GPU power on, CPU power off, NVSwitch power off)") == 2
        written = sorted((host.cwd / "dry-runs").glob("*/job_*/config_resolved.yaml"))
        assert len(written) == 2
        assert yaml.safe_load(written[0].read_text())["telemetry"]["cpu_power_exporter"] is None


class TestLockfile:
    def _job(self, host, tmp_path) -> tuple[Path, Path, dict]:
        host.configure({}, binary=False)
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(_recipe()))
        (record,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "out")
        job_dir = Path(record["output_dir"])
        metadata = json.loads((job_dir / f"{record['slurm_job_id']}.json").read_text())
        return job_dir, Path(record["runtime_config_path"]), metadata["power_default"]

    def test_the_lockfile_embeds_the_decided_block_and_the_record(self, host, tmp_path):
        job_dir, runtime, record = self._job(host, tmp_path)
        config = load_config(runtime)

        assert write_lockfile(job_dir, config, recipe_path=runtime, power_default=record)

        lock_text = (job_dir / "recipe.lock.yaml").read_text()
        lock = yaml.safe_load(lock_text)
        assert lock["lock"]["resolved"]["power_default"] == record
        assert lock["telemetry"]["origin"] == "default"
        # Resubmitting the lockfile on a host that would decide otherwise reproduces the decision.
        host.hostile()
        resubmitted = load_config(job_dir / "recipe.lock.yaml")
        assert _legs(resubmitted) == _legs(config) == (True, True, False)

    def test_the_reproduction_report_flags_a_different_decision(self):
        fingerprints = {"worker": {"arch": "aarch64"}}
        prev = build_lock_section(
            MagicMock(), fingerprints, power_default=PowerDefaultDecision(True, ("GPU", "CPU")).to_dict()
        )
        same = PowerDefaultDecision(True, ("GPU", "CPU"), ("decided at submit",)).to_dict()
        other = PowerDefaultDecision(True, ("GPU",), ("CPU power skipped: no binary",)).to_dict()

        _summary, _report, issues = generate_reproduction_report(prev, fingerprints, new_power_default=same)
        assert not [issue for issue in issues if issue.startswith("power_default")]

        summary, report, issues = generate_reproduction_report(prev, fingerprints, new_power_default=other)
        assert "power_default.cpu: True -> False" in issues
        assert any("!!  cpu: True != False" in line for line in summary)
        assert any("CPU power skipped: no binary" in line for line in report)


class TestTheJobLogsAndLocksTheDecision:
    def test_do_sweep_logs_the_decision_once_and_writes_it_into_the_lockfile(self, host, tmp_path, caplog):
        from srtctl.mock import MockOptions, run_mock_sweep

        host.configure({"default_gpu_exporter": {"container_image": SUBMIT_GPU_IMAGE, "port": 9401}}, binary=False)
        (tmp_path / "model").mkdir()
        (tmp_path / "image.sqsh").touch()
        # A tuning-only block keeps the default; the mock exporters never answer, so do not wait 180 s.
        recipe = _recipe(telemetry={"startup_timeout_seconds": 0.2})
        recipe["model"] = {
            "path": str(tmp_path / "model"),
            "container": str(tmp_path / "image.sqsh"),
            "precision": "bf16",
        }
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(recipe))
        (record,) = _apply(submit.submit_single, config_path=path, output_dir=tmp_path / "out")
        job_dir = Path(record["output_dir"])

        host.hostile()
        with caplog.at_level("INFO", logger="srtctl.cli.do_sweep"):
            run_mock_sweep(
                config_path=Path(record["runtime_config_path"]),
                output_dir=job_dir,
                job_id=record["slurm_job_id"],
                options=MockOptions(child_duration_s=0, phase_pause_s=0),
            )

        logged = [
            r.getMessage()
            for r in caplog.records
            if r.name == "srtctl.cli.do_sweep" and r.getMessage().startswith("Power telemetry default:")
        ]
        assert len(logged) == 1
        assert logged[0].startswith(
            "Power telemetry default: applied (GPU power on, CPU power off, NVSwitch power off); CPU power skipped"
        )
        lock = yaml.safe_load((job_dir / "recipe.lock.yaml").read_text())
        assert lock["lock"]["resolved"]["power_default"]["cpu"] is False
        assert lock["telemetry"]["cpu_power_exporter"] is None
